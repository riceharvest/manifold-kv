#!/usr/bin/env python3
"""Benchmark the EXACT in-tree vLLM ManifoldKV-v2 planar DC-gated Triton decode kernels
(2b/2b, 4b/4b, 5b/5b_fp16) directly against production vLLM FlashAttention-2 paged split-K decode
(fa_version=2, num_splits=0) on REAL model GQA geometries on CUDA.

Every benchmarked ManifoldKV-v2 kernel includes:
  - Planar head-major 64-token DC sub-blocks
  - Per-sub-block FP8 rotated DC means (k_mu, v_mu)
  - 0-byte sign-bit per-token DC gate g_t in bit 15 of FP16 scale
  - Exact finite-D projection scale s_t* = ||y_t||_2^2 / <q_t, y_t>
  - Fused 0-byte post-RoPE Cauchy-Schwarz query matrix R_q = diag(d_q) @ R
  - Exact BF16 attention sinks (positions 0..3)
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
import types

import torch
from vllm.vllm_flash_attn import flash_attn_varlen_func

# Load exact in-tree ManifoldKV-v2 ops from /mnt/ssd/vllm-manifold-kv without shadowing _vllm_fa2_C
_MKV_OPS_DIR = "/mnt/ssd/vllm-manifold-kv/vllm/v1/attention/ops/manifold"


def _load_mod(full_name: str, path: str):
    spec = importlib.util.spec_from_file_location(full_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[full_name] = mod
    spec.loader.exec_module(mod)
    return mod


# Ensure parent namespace packages exist
for pkg in ("vllm.v1", "vllm.v1.attention", "vllm.v1.attention.ops", "vllm.v1.attention.ops.manifold"):
    if pkg not in sys.modules:
        m = types.ModuleType(pkg)
        m.__path__ = [_MKV_OPS_DIR] if pkg.endswith("manifold") else []
        sys.modules[pkg] = m

fmt = _load_mod("vllm.v1.attention.ops.manifold.format", f"{_MKV_OPS_DIR}/format.py")
st = _load_mod("vllm.v1.attention.ops.manifold.triton_store", f"{_MKV_OPS_DIR}/triton_store.py")
dec = _load_mod("vllm.v1.attention.ops.manifold.triton_decode", f"{_MKV_OPS_DIR}/triton_decode.py")


def bench_ms(fn, warmup=12, iters=40) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        fn()
    ev1.record()
    torch.cuda.synchronize()
    return ev0.elapsed_time(ev1) / iters


def main():
    dev = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu_name} | Benchmarking EXACT in-tree ManifoldKV-v2 vs vLLM FlashAttention-2 paged split-K")

    configs = [
        ("Qwen3-8B/Llama-3.1-8B", 8, 4, 128, 1, 8192),
        ("Qwen3-8B/Llama-3.1-8B", 8, 4, 128, 1, 32768),
        ("Qwen3-8B/Llama-3.1-8B", 8, 4, 128, 1, 65536),
        ("Qwen3-8B/Llama-3.1-8B", 8, 4, 128, 4, 16384),
        ("Qwen3-8B/Llama-3.1-8B", 8, 4, 128, 8, 16384),
        ("Qwen3-8B/Llama-3.1-8B", 8, 4, 128, 16, 16384),
        ("LFM3-1.7B", 4, 8, 128, 1, 32768),
        ("LFM3-1.7B", 4, 8, 128, 1, 131072),
        ("LFM3-1.7B", 4, 8, 128, 8, 32768),
        ("LFM3-1.7B", 4, 8, 128, 16, 32768),
        ("Qwen3.5-4B", 4, 4, 256, 1, 32768),
        ("Qwen3.5-4B", 4, 4, 256, 4, 16384),
        ("Qwen3.5-4B", 4, 4, 256, 8, 16384),
        ("Qwen3.8-27B", 4, 6, 256, 1, 32768),
        ("Qwen3.8-27B", 4, 6, 256, 4, 16384),
        ("Qwen3.8-27B", 4, 6, 256, 8, 16384),
    ]

    block_size = 64
    rows = []

    for model_name, Hk, G, D, B, T in configs:
        Hq = Hk * G
        scale = D ** -0.5
        R = fmt.build_rht_matrix(D, dev)
        q = torch.randn((B, Hq, D), device=dev, dtype=torch.bfloat16)
        n_blks = T // block_size
        bt = torch.arange(B * n_blks, device=dev, dtype=torch.int32).view(B, n_blks)
        sl = torch.full((B,), T, device=dev, dtype=torch.int32)
        sink_k = torch.randn((B, 4, Hk, D), device=dev, dtype=torch.bfloat16)
        sink_v = torch.randn((B, 4, Hk, D), device=dev, dtype=torch.bfloat16)
        blk_to_sink = torch.full((B * n_blks,), -1, device=dev, dtype=torch.int32)
        for b in range(B):
            blk_to_sink[b * n_blks] = b

        res_row = {
            "model": model_name, "Hk": Hk, "G": G, "D": D, "B": B, "T": T,
            "bf16_mb": round(B * T * Hk * D * 4 / 1e6, 1),
        }

        for pname in ("manifold_2b2b", "manifold_4b4b", "manifold_5b5b_fp16"):
            preset = fmt.get_manifold_preset(pname)
            ss = fmt.slot_size(D, preset, block_size=block_size)
            kv = torch.randint(0, 255, (B * n_blks, block_size, Hk, ss), device=dev, dtype=torch.uint8)
            ms = bench_ms(
                lambda: dec.manifold_paged_decode_attention(
                    q, kv, bt, sl, R, preset, scale, max_seq_len=T,
                    R_q_mat=R, exact_sink_k=sink_k, exact_sink_v=sink_v, blk_to_sink=blk_to_sink,
                )
            )
            res_row[f"{pname}_ms"] = round(ms, 4)
            res_row[f"{pname}_mb"] = round(B * T * Hk * ss / 1e6, 1)
            del kv
            torch.cuda.empty_cache()

        # Production vLLM FlashAttention-2 paged split-K baseline
        fa2_ms = None
        try:
            page_size = 16
            n_pages = T // page_size
            k_fa = torch.randn((B * n_pages, page_size, Hk, D), device=dev, dtype=torch.bfloat16)
            v_fa = torch.randn((B * n_pages, page_size, Hk, D), device=dev, dtype=torch.bfloat16)
            cu_q = torch.arange(0, B + 1, device=dev, dtype=torch.int32)
            bt_fa = torch.arange(B * n_pages, device=dev, dtype=torch.int32).view(B, n_pages)
            fa2_ms = bench_ms(
                lambda: flash_attn_varlen_func(
                    q, k_fa, v_fa, max_seqlen_q=1, cu_seqlens_q=cu_q,
                    max_seqlen_k=T, seqused_k=sl, block_table=bt_fa,
                    causal=True, softmax_scale=scale, num_splits=0, fa_version=2,
                )
            )
            del k_fa, v_fa
        except torch.OutOfMemoryError:
            fa2_ms = None
        torch.cuda.empty_cache()

        res_row["fa2_ms"] = round(fa2_ms, 4) if fa2_ms else None
        if fa2_ms:
            for pname in ("manifold_2b2b", "manifold_4b4b", "manifold_5b5b_fp16"):
                res_row[f"sp_{pname}_vs_fa2"] = round(fa2_ms / res_row[f"{pname}_ms"], 2)
        rows.append(res_row)
        print(
            f"  {model_name:22s} Hk={Hk} G={G} D={D} B={B:2d} T={T:6d} | "
            f"FA2={f'{fa2_ms:.3f}ms' if fa2_ms else 'OOM    '} | "
            f"2b={res_row['manifold_2b2b_ms']:.3f}ms ({res_row.get('sp_manifold_2b2b_vs_fa2','-')}x)  "
            f"4b={res_row['manifold_4b4b_ms']:.3f}ms ({res_row.get('sp_manifold_4b4b_vs_fa2','-')}x)  "
            f"5b={res_row['manifold_5b5b_fp16_ms']:.3f}ms ({res_row.get('sp_manifold_5b5b_fp16_vs_fa2','-')}x)",
            flush=True,
        )

    out_path = "/home/dario/manifold-kv/results/mkv_v2_intree_vs_fa2_rtx3060.json"
    with open(out_path, "w") as f:
        json.dump({"gpu": gpu_name, "block_size": block_size, "rows": rows}, f, indent=2)
    print(f"[Saved] {out_path}")


if __name__ == "__main__":
    main()
