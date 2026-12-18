#!/usr/bin/env python3
"""Phase 5 Direct Head-to-Head: Official SealKV (Dao-AILab/sealkv-kv-quant-inference,
arXiv:2612.02036) vs ManifoldKV v3 (S4D-2b, E8 Voronoi, 4b2b, 4b4b) & TurboQuant
at strictly matched streaming budget (LAG=64, NSINK=4) on Qwen3-8B and Qwen3-30B-A3B.

Uses the exact official `sealkv` Python codec (`sealkv.codebook.load_codebook`,
`sealkv.codec.seal_blocks`/`dequant_blocks` for 4-bit, and
`sealkv.codec3.seal_blocks_k2`/`dequant_blocks_k2` for 2-bit), plus an apples-to-apples
per-token quantization MSE & encode-speed comparison under both clean N(0,1) and
adversarial high-DC (`bias=316`) regimes.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for p in (_ROOT, _HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_phase2_shootout import (
    B_SUB,
    LAG,
    NSINK,
    _ORIG_SDPA,
    _apply_arm_to_kv,
    _cs_precond,
    _streaming_quant_sdpa,
)
from manifold_kv.codec import build_rotation
from manifold_kv.lattice import quantize_s4d_2b_rows


def _import_sealkv(sealkv_repo: str):
    if sealkv_repo not in sys.path:
        sys.path.insert(0, sealkv_repo)
    from sealkv import codebook, codec, codec3

    cb = codebook.load_codebook()
    return codec, codec3, cb


def _quant_sealkv_role(
    x: torch.Tensor,  # (T, H, D=128)
    bits: int,
    R: torch.Tensor,
    codec4,
    codec2_k,
    cb_bf16: torch.Tensor,
) -> torch.Tensor:
    """Official SealKV 16-token block sealing (INT4 block mean + CPTC L=10 Viterbi)."""
    T, H, D = x.shape
    assert D == 128, f"SealKV only supports D=128, got D={D}"
    blk = 16
    n_blks = T // blk
    out = x.clone()
    if n_blks == 0:
        return out
    x_rot = (x[: n_blks * blk].float() @ R.float())  # (n_blks*16, H, 128)
    # SealKV expects [..., 16, 128]
    x_blk = x_rot.view(n_blks, blk, H, D).permute(0, 2, 1, 3).contiguous()  # (n_blks, H, 16, 128)
    cb_dev = cb_bf16.to(x.device)
    if bits == 4:
        res = codec4.seal_blocks(x_blk, cb_dev)
        recon = codec4.dequant_blocks(res["codes"], res["scale"], res["u"], res["mus"], cb_dev)
    elif bits == 2:
        res = codec2_k.seal_blocks_k2(x_blk, cb_dev)
        recon = codec2_k.dequant_blocks_k2(res["codes"], res["scale"], res["u"], res["mus"], cb_dev)
    else:
        raise ValueError(f"Unsupported SealKV bits={bits}")
    recon_thd = recon.permute(0, 2, 1, 3).reshape(n_blks * blk, H, D)
    out[: n_blks * blk] = (recon_thd @ R.float().T).to(x.dtype)
    if NSINK > 0:
        out[:NSINK] = x[:NSINK]
    return out


def _bench_codec_synthetic(codec4, codec2_k, cb_bf16: torch.Tensor, device: torch.device) -> dict:
    """Compare pure N(0,1) + high-DC bias=316 MSE and encode speed: SealKV vs ManifoldKV S4D-2b."""
    torch.manual_seed(123)
    cb_dev = cb_bf16.to(device)
    R = build_rotation(128, seed=1337, device=device)

    from eval_phase2_shootout import _quant_mkv_role
    # Warmup all 4 codecs (ensuring SealKV CUDA extensions are loaded before timing)
    xw = torch.randn((1024, 4, 128), device=device, dtype=torch.float32)
    _quant_sealkv_role(xw, 2, R, codec4, codec2_k, cb_dev)
    _quant_sealkv_role(xw, 4, R, codec4, codec2_k, cb_dev)
    _quant_mkv_role(xw, 2, R, proj_exact=False, use_s4d=True)
    _quant_mkv_role(xw, 4, R, proj_exact=False, use_s4d=False)
    torch.cuda.synchronize()

    # 16 blocks of 64 tokens = 1024 tokens, H=4, D=128
    results = {}
    for regime, bias in (("gaussian_n01", 0.0), ("adversarial_dc316", 316.0)):
        x = torch.randn((1024, 4, 128), device=device, dtype=torch.float32) + bias
        # SealKV 2-bit (CPTC-2 + INT4 block mean, B=16)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        x_s2 = _quant_sealkv_role(x, 2, R, codec4, codec2_k, cb_dev)
        torch.cuda.synchronize()
        t_s2 = (time.perf_counter() - t0) * 1000.0
        mse_s2 = (x[4:] - x_s2[4:]).square().mean().item()

        # SealKV 4-bit (CPTC-4 + INT4 block mean, B=16)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        x_s4 = _quant_sealkv_role(x, 4, R, codec4, codec2_k, cb_dev)
        torch.cuda.synchronize()
        t_s4 = (time.perf_counter() - t0) * 1000.0
        mse_s4 = (x[4:] - x_s4[4:]).square().mean().item()

        # ManifoldKV v3 S4D-2b (FP16 gated DC mean, B=64, O(1) 16-shape 4D VQ)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        x_m2 = _quant_mkv_role(x, 2, R, proj_exact=False, use_s4d=True)
        torch.cuda.synchronize()
        t_m2 = (time.perf_counter() - t0) * 1000.0
        mse_m2 = (x[4:] - x_m2[4:]).square().mean().item()

        # ManifoldKV v2 4-bit scalar (FP16 gated DC mean, B=64)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        x_m4 = _quant_mkv_role(x, 4, R, proj_exact=False, use_s4d=False)
        torch.cuda.synchronize()
        t_m4 = (time.perf_counter() - t0) * 1000.0
        mse_m4 = (x[4:] - x_m4[4:]).square().mean().item()

        results[regime] = {
            "sealkv_2b": {"mse": mse_s2, "encode_ms_1024x4": round(t_s2, 2), "bytes_per_h_t": 77},
            "manifold_s4d_2b": {"mse": mse_m2, "encode_ms_1024x4": round(t_m2, 2), "bytes_per_h_t": 76},
            "sealkv_4b": {"mse": mse_s4, "encode_ms_1024x4": round(t_s4, 2), "bytes_per_h_t": 141},
            "manifold_4b": {"mse": mse_m4, "encode_ms_1024x4": round(t_m4, 2), "bytes_per_h_t": 140},
            "s4d_2b_encode_speedup_vs_sealkv_2b": round(t_s2 / max(t_m2, 1e-6), 2),
        }
        print(f"Synthetic [{regime}]:", json.dumps(results[regime]), flush=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--sealkv-repo", required=True)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--score-len", type=int, default=512)
    ap.add_argument("--num-docs", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", nargs="+", default=[
        "bf16",
        "sealkv_k2v2",
        "sealkv_k4v2",
        "sealkv_k4v4",
        "manifold_s4d_2b2b",
        "manifold_s4d_2b2b_vproj",
        "manifold_e8_2b2b",
        "manifold_4b2b",
        "manifold_4b4b",
    ])
    args = ap.parse_args()

    device = torch.device("cuda")
    codec4, codec2_k, cb_bf16 = _import_sealkv(args.sealkv_repo)
    synth = _bench_codec_synthetic(codec4, codec2_k, cb_bf16, device)

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    print(f"Loading {args.model} on {device} (BF16)...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, trust_remote_code=True, attn_implementation="sdpa", device_map="auto"
    )
    model.eval()

    # Build deterministic real text documents identical to Phase 2 / Phase 4 shootouts
    corpus_parts = []
    wt_path = Path(_ROOT) / "results/eval_sealkv_h2h/wikitext2_test_rows.json"
    if wt_path.exists():
        rows = json.loads(wt_path.read_text())
        corpus_parts.append("\n".join(r for r in rows if isinstance(r, str) and r.strip()))
    for p in (Path(_ROOT) / "paper/main.tex", Path(_ROOT) / "README.md", Path(_ROOT) / "lean/ManifoldKV.lean"):
        if p.exists():
            corpus_parts.append(p.read_text())
    all_ids = tok.encode("\n\n".join(corpus_parts), add_special_tokens=False)
    docs = []
    for d_idx in range(args.num_docs):
        start = d_idx * args.seq_len
        chunk = all_ids[start : start + args.seq_len]
        if len(chunk) < args.seq_len:
            break
        docs.append(torch.tensor([chunk], dtype=torch.long, device=device))
    print(f"Prepared {len(docs)} documents x {args.seq_len} tokens (scoring last {args.score_len})", flush=True)

    layers = getattr(model, "model", model).layers
    attn_mods = []
    for li, layer in enumerate(layers):
        attn = getattr(layer, "self_attn", None)
        if attn is None:
            continue
        D = getattr(attn, "head_dim", None) or getattr(cfg, "head_dim", 128)
        R = build_rotation(D, seed=1337, device=device)
        d_cs = _cs_precond(attn, D, device)
        attn_mods.append((li, attn, D, R, d_cs))

    # Build SDPA monkeypatch supporting SealKV + ManifoldKV arms
    cur_arm = {"name": "bf16"}
    attn_by_id = {}
    for li, attn, D, R, d_cs in attn_mods:
        attn_by_id[id(attn)] = (li, D, R, d_cs)

    # Wrap each attention module forward to track active layer
    active_ctx = {"info": None}
    orig_forwards = {}
    for li, attn, D, R, d_cs in attn_mods:
        orig_fwd = attn.forward
        orig_forwards[id(attn)] = orig_fwd
        def _make_wrap(f, info):
            def _wrapped(*a, **kw):
                prev = active_ctx["info"]
                active_ctx["info"] = info
                try:
                    return f(*a, **kw)
                finally:
                    active_ctx["info"] = prev
            return _wrapped
        attn.forward = _make_wrap(orig_fwd, (li, D, R, d_cs))

    cb_dev_cache: dict[torch.device, torch.Tensor] = {}

    def _patched_sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
        arm = cur_arm["name"]
        info = active_ctx["info"]
        if arm == "bf16" or info is None or k.shape[-2] < B_SUB:
            return _ORIG_SDPA(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa)
        _, D, R, d_cs = info
        R_d = R.to(k.device)
        d_d = d_cs.to(k.device) if d_cs is not None else None
        if arm.startswith("sealkv_"):
            kb, vb = {"sealkv_k2v2": (2, 2), "sealkv_k4v2": (4, 2), "sealkv_k4v4": (4, 4)}[arm]
            kt = k[0].transpose(0, 1).contiguous()
            vt = v[0].transpose(0, 1).contiguous()
            cbd = cb_dev_cache.get(k.device)
            if cbd is None:
                cbd = cb_bf16.to(k.device)
                cb_dev_cache[k.device] = cbd
            kq = _quant_sealkv_role(kt, kb, R_d, codec4, codec2_k, cbd)
            vq = _quant_sealkv_role(vt, vb, R_d, codec4, codec2_k, cbd)
            kq = kq.transpose(0, 1).unsqueeze(0).contiguous()
            vq = vq.transpose(0, 1).unsqueeze(0).contiguous()
        else:
            kq, vq = _apply_arm_to_kv(arm, k, v, R_d, d_d)
        return _streaming_quant_sdpa(q, k, v, kq, vq, scale=scale)

    F.scaled_dot_product_attention = _patched_sdpa

    # Baseline BF16 logits
    ref_logits_list = []
    ref_ce_list = []
    with torch.no_grad():
        for doc in docs:
            ids = doc.to(device)
            out = model(input_ids=ids).logits[0, -args.score_len - 1 : -1].float()
            tgt = ids[0, -args.score_len :]
            ce = F.cross_entropy(out, tgt).item()
            ref_logits_list.append(out.cpu())
            ref_ce_list.append(ce)
    ref_ce = sum(ref_ce_list) / len(ref_ce_list)
    print(f"BF16 ref CE = {ref_ce:.5f}", flush=True)

    arm_results = {}
    for arm in args.arms:
        if arm == "bf16":
            arm_results["bf16"] = {"kl": 0.0, "d_ce": 0.0, "top1": 1.0, "ce": ref_ce}
            continue
        cur_arm["name"] = arm
        t0 = time.perf_counter()
        kls, dces, t1s, ces = [], [], [], []
        with torch.no_grad():
            for di, doc in enumerate(docs):
                ids = doc.to(device)
                logits = model(input_ids=ids).logits[0, -args.score_len - 1 : -1].float()
                tgt = ids[0, -args.score_len :]
                ce = F.cross_entropy(logits, tgt).item()
                ref_l = ref_logits_list[di].to(device)
                p = F.softmax(ref_l, dim=-1)
                log_p = F.log_softmax(ref_l, dim=-1)
                log_q = F.log_softmax(logits, dim=-1)
                kl = (p * (log_p - log_q)).sum(dim=-1).mean().item()
                top1 = (logits.argmax(dim=-1) == ref_l.argmax(dim=-1)).float().mean().item()
                kls.append(kl)
                dces.append(ce - ref_ce_list[di])
                t1s.append(top1)
                ces.append(ce)
        dt = time.perf_counter() - t0
        arm_results[arm] = {
            "kl": round(sum(kls) / len(kls), 6),
            "d_ce": round(sum(dces) / len(dces), 6),
            "top1": round(sum(t1s) / len(t1s), 5),
            "ce": round(sum(ces) / len(ces), 6),
            "elapsed_s": round(dt, 2),
        }
        print(f"  {arm:26s} | KL={arm_results[arm]['kl']:.5f} | dCE={arm_results[arm]['d_ce']:+.5f} | Top1={arm_results[arm]['top1']*100:.2f}% | {dt:.1f}s", flush=True)

    out_obj = {
        "model": args.model,
        "seq_len": args.seq_len,
        "score_len": args.score_len,
        "num_docs": args.num_docs,
        "streaming_budget": {"B_SUB": B_SUB, "LAG": LAG, "NSINK": NSINK},
        "synthetic_codec_benchmark": synth,
        "arms": arm_results,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out_obj, indent=2))
    print(f"SAVED {args.out}", flush=True)


if __name__ == "__main__":
    main()
