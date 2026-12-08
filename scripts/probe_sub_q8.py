#!/usr/bin/env python3
"""probe_sub_q8.py — Fast 90s probe testing Q8/FP8 KV bars + Block-Affine Whitening + k_norm gain weighting
+ fp16 scales + 3b/3b & 4b/3b regimes on LFM3-1.7B held-out 6-domain 8K docs!"""
import json, math, sys, time
from typing import Optional
import torch
import torch.nn.functional as F

sys.path.insert(0, "/content")
import mkv_core as mkv
import eval_lfm3_paper as elp

FULL_LAYERS = elp.FULL_LAYERS
BLK, NSINK = 256, 4


def quant_int8_kv(x: torch.Tensor) -> torch.Tensor:
    """Standard per-token symmetric INT8 KV cache (Q8 KV baseline, 2.0x compression = 6,144 B/tok)."""
    xf = x.float()
    sc = (xf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8).to(torch.float16).float()
    q = (xf / sc).round().clamp(-127, 127)
    return q * sc


def quant_fp8_kv(x: torch.Tensor) -> torch.Tensor:
    """Standard E4M3 FP8 KV cache (2.0x compression = 6,144 B/tok)."""
    return x.float().to(torch.float8_e4m3fn).float()


def quant_manifold_v2(
    x: torch.Tensor,
    bits: int = 2,
    blk: int = BLK,
    block_center: bool = True,
    block_whiten: bool = False,
    chan_weight: Optional[torch.Tensor] = None,
    rms_match: bool = True,
    fp16_scales: bool = False,
    fp16_blk: bool = False,
    had_seed: int = 1337,
    exclude_sinks: bool = True,
) -> torch.Tensor:
    """Enhanced ManifoldKV with optional:
      - Block-Affine Whitening (per-256-tok block channel std sigma_b, +0.5 B/tok/head in FP8)
      - Known k_norm gain weighting (chan_weight = |g|^alpha, 0 extra bytes!)
      - Randomized Walsh-Hadamard (had_seed=1337)
      - FP16 per-token or per-block scales
    """
    Hkv, T, D = x.shape
    xf, _ = mkv._pad_blk(x, blk)
    Tc = xf.shape[1]
    G = Tc // blk
    xg = xf.view(Hkv, G, blk, D)

    if block_center:
        mask = torch.ones((1, G, blk, 1), dtype=torch.float32, device=x.device)
        if exclude_sinks:
            mask[:, 0, :NSINK, :] = 0.0
        cnt = mask.sum(dim=2, keepdim=True).clamp_min(1.0)
        mu_blk = mkv._qsc((xg * mask).sum(dim=2, keepdim=True) / cnt, fp16_blk)
        dx = xg - mu_blk
    else:
        mu_blk = 0.0
        dx = xg

    if block_whiten:
        mask = torch.ones((1, G, blk, 1), dtype=torch.float32, device=x.device)
        if exclude_sinks:
            mask[:, 0, :NSINK, :] = 0.0
        cnt = mask.sum(dim=2, keepdim=True).clamp_min(1.0)
        var = ((dx * dx) * mask).sum(dim=2, keepdim=True) / cnt
        sig_blk = mkv._qsc(var.clamp_min(1e-6).sqrt(), fp16_blk).clamp_min(1e-4)
        # Note: if chan_weight is also given (e.g. |g|^alpha), weight whitened channels by chan_weight!
        if chan_weight is not None:
            cw = chan_weight.view(1, 1, 1, D).clamp_min(0.05)
            dx_in = (dx / sig_blk) * cw
        else:
            dx_in = dx / sig_blk
    else:
        sig_blk = None
        if chan_weight is not None:
            cw = chan_weight.view(1, 1, 1, D).clamp_min(0.05)
            dx_in = dx * cw
        else:
            dx_in = dx

    Q = mkv.hadamard(D, x.device, seed=had_seed)
    y = dx_in @ Q
    cb, thr = mkv.get_lm_cb(bits, x.device)
    mu = mkv._qsc(y.mean(dim=-1, keepdim=True), fp16_scales)
    yc = y - mu
    sd = yc.std(dim=-1, keepdim=True).clamp_min(1e-6)
    idx = torch.bucketize(yc / sd, thr)
    q_unit = cb[idx]
    if rms_match:
        s = sd / q_unit.std(dim=-1, keepdim=True).clamp_min(1e-8)
    else:
        s = (q_unit * yc).sum(dim=-1, keepdim=True) / (q_unit * q_unit).sum(dim=-1, keepdim=True).clamp_min(1e-12)
    sq = mkv._qsc(s, fp16_scales)
    dx_hat = (q_unit * sq + mu) @ Q.T
    if chan_weight is not None:
        dx_hat = dx_hat / cw
    if sig_blk is not None:
        dx_hat = dx_hat * sig_blk
    return (dx_hat + mu_blk).reshape(Hkv, Tc, D)[:, :T, :]


def main():
    t0 = time.time()
    elp.apply_transformers_compat()
    from transformers import AutoModelForCausalLM

    model_id = "LiquidAI/LFM3-1.7B-Base"
    use_dtype = torch.float16 if torch.cuda.get_device_capability(0)[0] < 8 else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=use_dtype, trust_remote_code=True, attn_implementation="sdpa"
    ).to("cuda").eval()
    rot = model.model.rotary_emb
    if any(n.endswith("inv_freq") and b.dtype != torch.float32 for n, b in rot.named_buffers()):
        model.model.rotary_emb = type(rot)(model.model.config, device="cuda")

    pack = torch.load("/content/lfm3_paper_pack.pt", map_location="cpu", weights_only=False)
    # 6 held-out docs (1 per domain) for crisp fast screening
    eval_docs = [torch.tensor([pack["eval_8k"][i][:8192]], dtype=torch.long, device="cuda") for i in range(0, 18, 3)]

    hook = elp.LFM3PaperHook(model)
    orig_qk = hook._quant_k
    orig_qv = hook._quant_v

    def qk_v2(a, k_raw, kp, sp):
        m = sp["method"]
        if m == "int8":
            return quant_int8_kv(kp[0].float().transpose(0, 1)).transpose(0, 1).to(kp.dtype)[None]
        if m == "fp8":
            return quant_fp8_kv(kp[0].float().transpose(0, 1)).transpose(0, 1).to(kp.dtype)[None]
        if m == "mv2":
            krf = k_raw[0].float()
            eps = getattr(a.k_norm, "variance_epsilon", getattr(a.k_norm, "eps", 1e-6))
            kx = (krf * torch.rsqrt(krf.pow(2).mean(-1, keepdim=True) + eps)).transpose(0, 1)
            cw = None
            alpha = sp.get("kn_alpha", 0.0)
            if alpha > 0.0:
                cw = a.k_norm.weight.float().abs().pow(alpha)
            ky = quant_manifold_v2(
                kx, bits=sp["k_bits"], block_center=True, block_whiten=sp.get("whiten", False),
                chan_weight=cw, rms_match=False, fp16_scales=sp.get("fp16_sc", False),
                fp16_blk=sp.get("fp16_blk", False), had_seed=sp.get("had_seed", 1337),
            )
            return a.k_norm(ky.transpose(0, 1).to(torch.bfloat16).to(kp.dtype)[None])
        return orig_qk(a, k_raw, kp, sp)

    def qv_v2(v, sp):
        m = sp["method"]
        if m == "int8":
            return quant_int8_kv(v[0].float().transpose(0, 1)).transpose(0, 1).to(v.dtype)[None]
        if m == "fp8":
            return quant_fp8_kv(v[0].float().transpose(0, 1)).transpose(0, 1).to(v.dtype)[None]
        if m == "mv2":
            vx = v[0].float().transpose(0, 1)
            vy = quant_manifold_v2(
                vx, bits=sp["v_bits"], block_center=True, block_whiten=sp.get("whiten_v", False),
                rms_match=True, fp16_scales=sp.get("fp16_sc", False),
                fp16_blk=sp.get("fp16_blk", False), had_seed=sp.get("had_seed", 1337),
            )
            return vy.transpose(0, 1).to(torch.bfloat16).to(v.dtype)[None]
        return orig_qv(v, sp)

    hook._quant_k = qk_v2
    hook._quant_v = qv_v2

    r_lp, r_nll, km, sce, drop_dk = elp.build_ref(model, hook, eval_docs)
    print(f"STOCK 6x8K CE={sce:.4f} | drop_dkCE=+{drop_dk:.4f}", flush=True)

    def all6(sp):
        return {(l, h): sp for l in FULL_LAYERS for h in range(4)}

    def onlyL18w(sp):
        return {(l, h): ({"method": "win", "win": 512} if l == 18 else sp) for l in FULL_LAYERS for h in range(4)}

    arms = [
        ("ref_INT8_Q8_KV (2.0x)", 6240, all6({"method": "int8", "k_bits": 8, "v_bits": 8, "exact_sinks": True})),
        ("ref_FP8_E4M3_KV (2.0x)", 6144, all6({"method": "fp8", "k_bits": 8, "v_bits": 8, "exact_sinks": True})),
        # 2b/2b upgrades
        ("base_2b2b (seed0, fp8sc)", 1656, all6({"method": "mv2", "k_bits": 2, "v_bits": 2, "had_seed": 0, "exact_sinks": True})),
        ("2b2b_randHad", 1656, all6({"method": "mv2", "k_bits": 2, "v_bits": 2, "had_seed": 1337, "exact_sinks": True})),
        ("2b2b_fp16sc", 1752, all6({"method": "mv2", "k_bits": 2, "v_bits": 2, "fp16_sc": True, "exact_sinks": True})),
        ("2b2b_knW0.5 (0 extra B!)", 1656, all6({"method": "mv2", "k_bits": 2, "v_bits": 2, "kn_alpha": 0.5, "exact_sinks": True})),
        ("2b2b_knW1.0 (0 extra B!)", 1656, all6({"method": "mv2", "k_bits": 2, "v_bits": 2, "kn_alpha": 1.0, "exact_sinks": True})),
        ("2b2b_whitenK (+12B)", 1668, all6({"method": "mv2", "k_bits": 2, "v_bits": 2, "whiten": True, "exact_sinks": True})),
        ("2b2b_whitenKV (+24B)", 1680, all6({"method": "mv2", "k_bits": 2, "v_bits": 2, "whiten": True, "whiten_v": True, "exact_sinks": True})),
        ("2b2b_whitenK_knW1.0_fp16", 1764, all6({"method": "mv2", "k_bits": 2, "v_bits": 2, "whiten": True, "kn_alpha": 1.0, "fp16_sc": True, "exact_sinks": True})),
        # 3b/2b, 3b/3b, 4b/3b, 4b/4b -> hunting SUB-Q8 KL!
        ("3b2b_base", 2040, all6({"method": "mv2", "k_bits": 3, "v_bits": 2, "had_seed": 0, "exact_sinks": True})),
        ("3b2b_knW1.0_fp16sc", 2136, all6({"method": "mv2", "k_bits": 3, "v_bits": 2, "kn_alpha": 1.0, "fp16_sc": True, "exact_sinks": True})),
        ("3b3b_knW1.0_fp16sc", 2520, all6({"method": "mv2", "k_bits": 3, "v_bits": 3, "kn_alpha": 1.0, "fp16_sc": True, "exact_sinks": True})),
        ("3b3b_onlyL18w_knW1_fp16", 2100, onlyL18w({"method": "mv2", "k_bits": 3, "v_bits": 3, "kn_alpha": 1.0, "fp16_sc": True, "exact_sinks": True})),
        ("4b3b_knW1.0_fp16sc", 2904, all6({"method": "mv2", "k_bits": 4, "v_bits": 3, "kn_alpha": 1.0, "fp16_sc": True, "exact_sinks": True})),
        ("4b4b_knW1.0_fp16sc", 3288, all6({"method": "mv2", "k_bits": 4, "v_bits": 4, "kn_alpha": 1.0, "fp16_sc": True, "exact_sinks": True})),
    ]
    print(f"{'ARM':<28} {'B/tok':>5} {'Comp':>5} {'dCE':>9} {'KL':>9} {'KeyRec':>7}", flush=True)
    print("-" * 72, flush=True)
    out = {}
    for name, bpt, cfg in arms:
        st = elp.eval_per_doc(model, hook, eval_docs, r_lp, r_nll, km, cfg)
        dm = st["dce_ci"][0]; kv = st["kl_ci"][0]
        kr = 100.0 * (1.0 - st["dkce_pooled"] / max(1e-6, drop_dk))
        out[name] = {"bpt": bpt, "comp": round(12288 / bpt, 2), "dce": dm, "kl": kv, "krec": kr}
        print(f"{name:<28} {bpt:>5} {12288/bpt:>4.1f}x {dm:>+9.5f} {kv:>9.5f} {kr:>6.1f}%", flush=True)
    with open("/content/probe_sub_q8.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"DONE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
