#!/usr/bin/env python3
"""probe_clean_q8_and_lowrank.py — Clean head-to-head on LFM3-1.7B (6 held-out domains x 8K):
  1. Exact Q8 (INT8) & FP8 KV reference bars + Q8_0 weight bar (KL=0.0023).
  2. Clean ManifoldKV (no knW bug!) at 2b/2b, 3b/2b, 3b/3b, 4b/3b, 4b/4b (+ onlyL18w)
     directly vs KIVI, KVQuant (NeurIPS 2024), TurboQuant-MSE, TurboQuant-Prod (+QJL) at EQUAL BYTES!
  3. Block Low-Rank + Residual ManifoldKV (rank r=4, 8 per 256-tok block in FP8 -> +6/+12 B/head)
     to see if block-local SVD breaks past the 1D Lloyd-Max distortion wall!
"""
import json, math, sys, time
import torch
import torch.nn.functional as F

sys.path.insert(0, "/content")
import mkv_core as mkv
import eval_lfm3_paper as elp

FULL_LAYERS = elp.FULL_LAYERS
BLK, NSINK = 256, 4


def quant_manifold_lr(
    x: torch.Tensor,
    bits: int = 2,
    rank: int = 4,
    blk: int = BLK,
    rms_match: bool = True,
    exclude_sinks: bool = True,
    had_seed: int = 1337,
) -> torch.Tensor:
    """Block-mean + Rank-r FP8 block SVD + Hadamard Gaussian Lloyd-Max residual!
    Extra growing bytes/head over ManifoldKV: 1.5 * rank B/head (r=4 -> +6 B/head; r=8 -> +12 B/head).
    """
    Hkv, T, D = x.shape
    xf, _ = mkv._pad_blk(x, blk)
    Tc = xf.shape[1]
    G = Tc // blk
    xg = xf.view(Hkv, G, blk, D)

    mask = torch.ones((1, G, blk, 1), dtype=torch.float32, device=x.device)
    if exclude_sinks:
        mask[:, 0, :NSINK, :] = 0.0
    cnt = mask.sum(dim=2, keepdim=True).clamp_min(1.0)
    mu_blk = mkv._fp8((xg * mask).sum(dim=2, keepdim=True) / cnt)
    dx = (xg - mu_blk) * mask  # zero out sinks for SVD fit

    if rank > 0:
        # Batched SVD over [Hkv * G, blk, D]
        M = dx.reshape(Hkv * G, blk, D)
        # Use randomized / truncated SVD via Gram eigendecomposition on [Hkv*G, D, D] (fast!)
        C = torch.bmm(M.transpose(1, 2), M)  # [B, D, D]
        evals, evecs = torch.linalg.eigh(C)
        V_r = evecs[:, :, -rank:]  # [B, D, r] (orthonormal columns)
        U_r = torch.bmm(M, V_r)    # [B, blk, r]
        # Quantize U_r and V_r to FP8 with per-component FP16 scale (negligible overhead)
        v_sc = (V_r.abs().amax(dim=1, keepdim=True) / 448.0).clamp_min(1e-8)
        V_q = mkv._fp8(V_r / v_sc) * v_sc
        u_sc = (U_r.abs().amax(dim=1, keepdim=True) / 448.0).clamp_min(1e-8)
        U_q = mkv._fp8(U_r / u_sc) * u_sc
        lr_hat = torch.bmm(U_q, V_q.transpose(1, 2)).view(Hkv, G, blk, D)
        res = (xg - mu_blk) - lr_hat
    else:
        lr_hat = 0.0
        res = xg - mu_blk

    Q = mkv.hadamard(D, x.device, seed=had_seed)
    y = res @ Q
    cb, thr = mkv.get_lm_cb(bits, x.device)
    mu = mkv._fp8(y.mean(dim=-1, keepdim=True))
    yc = y - mu
    sd = yc.std(dim=-1, keepdim=True).clamp_min(1e-6)
    idx = torch.bucketize(yc / sd, thr)
    q_unit = cb[idx]
    if rms_match:
        s = sd / q_unit.std(dim=-1, keepdim=True).clamp_min(1e-8)
    else:
        s = (q_unit * yc).sum(dim=-1, keepdim=True) / (q_unit * q_unit).sum(dim=-1, keepdim=True).clamp_min(1e-12)
    sq = mkv._fp8(s)
    res_hat = (q_unit * sq + mu) @ Q.T
    return (mu_blk + lr_hat + res_hat).reshape(Hkv, Tc, D)[:, :T, :]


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
    eval_docs = [torch.tensor([pack["eval_8k"][i][:8192]], dtype=torch.long, device="cuda") for i in range(0, 18, 3)]

    hook = elp.LFM3PaperHook(model)
    orig_qk = hook._quant_k
    orig_qv = hook._quant_v

    def qk_ext(a, k_raw, kp, sp):
        m = sp["method"]
        if m == "int8":
            return mkv.quant_int8_kv(kp[0].float().transpose(0, 1)).transpose(0, 1).to(kp.dtype)[None]
        if m == "fp8":
            return mkv.quant_fp8_kv(kp[0].float().transpose(0, 1)).transpose(0, 1).to(kp.dtype)[None]
        if m == "kvquant":
            return mkv.quant_kvquant_k(kp[0].float().transpose(0, 1), bits=sp["k_bits"]).transpose(0, 1).to(kp.dtype)[None]
        if m == "manifold_lr":
            krf = k_raw[0].float()
            eps = getattr(a.k_norm, "variance_epsilon", getattr(a.k_norm, "eps", 1e-6))
            kx = (krf * torch.rsqrt(krf.pow(2).mean(-1, keepdim=True) + eps)).transpose(0, 1)
            ky = quant_manifold_lr(kx, bits=sp["k_bits"], rank=sp.get("rank", 4), rms_match=False)
            return a.k_norm(ky.transpose(0, 1).to(torch.bfloat16).to(kp.dtype)[None])
        return orig_qk(a, k_raw, kp, sp)

    def qv_ext(v, sp):
        m = sp["method"]
        if m == "int8":
            return mkv.quant_int8_kv(v[0].float().transpose(0, 1)).transpose(0, 1).to(v.dtype)[None]
        if m == "fp8":
            return mkv.quant_fp8_kv(v[0].float().transpose(0, 1)).transpose(0, 1).to(v.dtype)[None]
        if m == "kvquant":
            return mkv.quant_kvquant_v(v[0].float().transpose(0, 1), bits=sp["v_bits"]).transpose(0, 1).to(v.dtype)[None]
        if m == "manifold_lr":
            vx = v[0].float().transpose(0, 1)
            vy = quant_manifold_lr(vx, bits=sp["v_bits"], rank=sp.get("rank_v", 4), rms_match=True)
            return vy.transpose(0, 1).to(torch.bfloat16).to(v.dtype)[None]
        return orig_qv(v, sp)

    hook._quant_k = qk_ext
    hook._quant_v = qv_ext

    r_lp, r_nll, km, sce, drop_dk = elp.build_ref(model, hook, eval_docs)
    print(f"STOCK 6x8K CE={sce:.4f} | drop_dkCE=+{drop_dk:.4f}", flush=True)

    def all6(sp):
        return {(l, h): sp for l in FULL_LAYERS for h in range(4)}

    def onlyL18w(sp):
        return {(l, h): ({"method": "win", "win": 512} if l == 18 else sp) for l in FULL_LAYERS for h in range(4)}

    arms = [
        ("ref_INT8_Q8_KV", 6240, all6({"method": "int8", "k_bits": 8, "v_bits": 8, "exact_sinks": True})),
        ("ref_FP8_E4M3_KV", 6144, all6({"method": "fp8", "k_bits": 8, "v_bits": 8, "exact_sinks": True})),
        # 2b/2b family (~1,656 - 1,944 B/tok)
        ("kvquant_2b2b", 1680, all6({"method": "kvquant", "k_bits": 2, "v_bits": 2, "exact_sinks": True})),
        ("manifold_2b2b", 1656, all6({"method": "manifold", "k_bits": 2, "v_bits": 2, "k_space": "unit_rms", "bc": True, "v_rms": True, "exact_sinks": True, "exclude_sinks": True})),
        ("manifold_lr4_2b2b", 1944, all6({"method": "manifold_lr", "k_bits": 2, "v_bits": 2, "rank": 4, "rank_v": 4, "exact_sinks": True})),
        ("manifold_lr8_2b2b", 2232, all6({"method": "manifold_lr", "k_bits": 2, "v_bits": 2, "rank": 8, "rank_v": 8, "exact_sinks": True})),
        # 3b/3b family (~2,424 B/tok = 5.1x)
        ("kvquant_3b3b", 2448, all6({"method": "kvquant", "k_bits": 3, "v_bits": 3, "exact_sinks": True})),
        ("tq_mse_3b3b", 2400, all6({"method": "tq_mse", "k_bits": 3, "v_bits": 3, "exact_sinks": True})),
        ("tq_prod_3b3b", 2448, all6({"method": "tq_prod", "k_bits": 3, "v_bits": 3, "exact_sinks": True})),
        ("manifold_3b3b", 2424, all6({"method": "manifold", "k_bits": 3, "v_bits": 3, "k_space": "unit_rms", "bc": True, "v_rms": True, "exact_sinks": True, "exclude_sinks": True})),
        ("manifold_3b3b_onlyL18w", 2020, onlyL18w({"method": "manifold", "k_bits": 3, "v_bits": 3, "k_space": "unit_rms", "bc": True, "v_rms": True, "exact_sinks": True, "exclude_sinks": True})),
        ("manifold_lr8_3b2b", 2616, all6({"method": "manifold_lr", "k_bits": 3, "v_bits": 2, "rank": 8, "rank_v": 8, "exact_sinks": True})),
        # 4b/3b & 4b/4b family (~2,808 - 3,192 B/tok = 3.9x - 4.4x, STILL >2x smaller than Q8/FP8 KV!)
        ("tq_mse_4b3b", 2784, all6({"method": "tq_mse", "k_bits": 4, "v_bits": 3, "exact_sinks": True})),
        ("tq_prod_4b3b", 2832, all6({"method": "tq_prod", "k_bits": 4, "v_bits": 3, "exact_sinks": True})),
        ("manifold_4b3b", 2808, all6({"method": "manifold", "k_bits": 4, "v_bits": 3, "k_space": "unit_rms", "bc": True, "v_rms": True, "exact_sinks": True, "exclude_sinks": True})),
        ("manifold_4b3b_onlyL18w", 2340, onlyL18w({"method": "manifold", "k_bits": 4, "v_bits": 3, "k_space": "unit_rms", "bc": True, "v_rms": True, "exact_sinks": True, "exclude_sinks": True})),
        ("kvquant_4b4b", 3216, all6({"method": "kvquant", "k_bits": 4, "v_bits": 4, "exact_sinks": True})),
        ("tq_mse_4b4b", 3168, all6({"method": "tq_mse", "k_bits": 4, "v_bits": 4, "exact_sinks": True})),
        ("tq_prod_4b4b", 3216, all6({"method": "tq_prod", "k_bits": 4, "v_bits": 4, "exact_sinks": True})),
        ("manifold_4b4b", 3192, all6({"method": "manifold", "k_bits": 4, "v_bits": 4, "k_space": "unit_rms", "bc": True, "v_rms": True, "exact_sinks": True, "exclude_sinks": True})),
        ("manifold_4b4b_onlyL18w", 2660, onlyL18w({"method": "manifold", "k_bits": 4, "v_bits": 4, "k_space": "unit_rms", "bc": True, "v_rms": True, "exact_sinks": True, "exclude_sinks": True})),
    ]

    print(f"{'ARM':<26} {'B/tok':>5} {'Comp':>5} {'dCE':>9} {'KL':>9} {'KeyRec':>7}", flush=True)
    print("-" * 70, flush=True)
    out = {}
    for name, bpt, cfg in arms:
        st = elp.eval_per_doc(model, hook, eval_docs, r_lp, r_nll, km, cfg)
        dm = st["dce_ci"][0]; kv = st["kl_ci"][0]
        kr = 100.0 * (1.0 - st["dkce_pooled"] / max(1e-6, drop_dk))
        out[name] = {"bpt": bpt, "comp": round(12288 / bpt, 2), "dce": dm, "kl": kv, "krec": kr, "dce_ci": st["dce_ci"], "kl_ci": st["kl_ci"]}
        print(f"{name:<26} {bpt:>5} {12288/bpt:>4.1f}x {dm:>+9.5f} {kv:>9.5f} {kr:>6.1f}%", flush=True)
    with open("/content/probe_clean_q8_and_lowrank.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"DONE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
