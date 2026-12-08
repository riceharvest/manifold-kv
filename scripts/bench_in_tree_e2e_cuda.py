#!/usr/bin/env python3
"""End-to-end CUDA decode-step latency benchmark (store + 64-tok BF16 tail append +
amortized 1/64 online DC flush + fused planar split-K decode) vs production vLLM
FlashAttention-2 paged split-K BF16 decode + 1-token BF16 KV cache scatter write.

Runs on local NVIDIA RTX 3060 (Ampere SM86, 12 GB VRAM). Note: SM86 lacks native
FP8 Tensor Cores (Hopper/Blackwell HBM3e FP8 FlashAttention-3 is not locally available).
"""
from __future__ import annotations

import importlib.util
import json
import sys
import types

import torch
from vllm.vllm_flash_attn import flash_attn_varlen_func

_MKV_OPS_DIR = "/mnt/ssd/vllm-manifold-kv/vllm/v1/attention/ops/manifold"


def _load_mod(full_name: str, path: str):
    spec = importlib.util.spec_from_file_location(full_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[full_name] = mod
    spec.loader.exec_module(mod)
    return mod


for pkg in ("vllm.v1", "vllm.v1.attention", "vllm.v1.attention.ops", "vllm.v1.attention.ops.manifold"):
    if pkg not in sys.modules:
        m = types.ModuleType(pkg)
        m.__path__ = [_MKV_OPS_DIR] if pkg.endswith("manifold") else []
        sys.modules[pkg] = m

fmt = _load_mod("vllm.v1.attention.ops.manifold.format", f"{_MKV_OPS_DIR}/format.py")
st = _load_mod("vllm.v1.attention.ops.manifold.triton_store", f"{_MKV_OPS_DIR}/triton_store.py")
tr = _load_mod("vllm.v1.attention.ops.manifold.tail_ring", f"{_MKV_OPS_DIR}/tail_ring.py")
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
    print(f"GPU: {gpu_name} | End-to-End Decode Step (store + tail + amortized flush + decode) vs FA2 BF16")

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
    tail_slots = 128
    rows = []

    for model_name, Hk, G, D, B, T in configs:
        Hq = Hk * G
        scale = D ** -0.5
        R = fmt.build_rht_matrix(D, dev)
        q = torch.randn((B, Hq, D), device=dev, dtype=torch.bfloat16)
        k_new = torch.randn((B, Hk, D), device=dev, dtype=torch.bfloat16)
        v_new = torch.randn((B, Hk, D), device=dev, dtype=torch.bfloat16)
        n_blks = (T + block_size - 1) // block_size + 1
        bt = torch.arange(B * n_blks, device=dev, dtype=torch.int32).view(B, n_blks)
        # Measure normal decode at T-1 (tail active: 63 tokens) and flush boundary at T (seq_len % 64 == 0)
        sl_mid = torch.full((B,), T - 32, device=dev, dtype=torch.int32)
        sl_flush = torch.full((B,), T, device=dev, dtype=torch.int32)
        slots_1tok = ((bt[:, (T - 33) // block_size].to(torch.int64)) * block_size + ((T - 33) % block_size)).contiguous()

        sink_k = torch.randn((B, 4, Hk, D), device=dev, dtype=torch.bfloat16)
        sink_v = torch.randn((B, 4, Hk, D), device=dev, dtype=torch.bfloat16)
        blk_to_sink = torch.full((B * n_blks,), -1, device=dev, dtype=torch.int32)
        for b in range(B):
            blk_to_sink[b * n_blks] = b

        tail_k = torch.randn((tail_slots, 64, Hk, D), device=dev, dtype=torch.bfloat16)
        tail_v = torch.randn((tail_slots, 64, Hk, D), device=dev, dtype=torch.bfloat16)
        tail_owner = torch.full((tail_slots,), -1, device=dev, dtype=torch.int32)
        tail_vsub = torch.full((tail_slots,), -1, device=dev, dtype=torch.int32)
        # Seed active tail tags for both sl_mid and sl_flush
        for b in range(B):
            pb = int(bt[b, (T - 1) // block_size].item())
            ts = pb & (tail_slots - 1)
            tail_owner[ts] = pb
            tail_vsub[ts] = (T - 1) // 64

        row = {
            "model": model_name, "Hk": Hk, "G": G, "D": D, "B": B, "T": T,
            "bf16_mb": round(B * T * Hk * D * 4 / 1e6, 1),
        }

        for pname in ("manifold_2b2b", "manifold_4b4b", "manifold_5b5b_fp16"):
            preset = fmt.get_manifold_preset(pname)
            ss = fmt.slot_size(D, preset, block_size=block_size)
            kv = torch.randint(0, 255, (B * n_blks, block_size, Hk, ss), device=dev, dtype=torch.uint8)

            dec_ms = bench_ms(
                lambda: dec.manifold_paged_decode_attention(
                    q, kv, bt, sl_mid, R, preset, scale, max_seq_len=T,
                    R_q_mat=R, exact_sink_k=sink_k, exact_sink_v=sink_v, blk_to_sink=blk_to_sink,
                    exact_tail_k=tail_k, exact_tail_v=tail_v,
                    tail_owner_blk=tail_owner, tail_valid_sub=tail_vsub,
                )
            )
            store_ms = bench_ms(
                lambda: st.manifold_store(k_new, v_new, kv, slots_1tok, R, preset, R_k_mat=R)
            )
            tail_append_ms = bench_ms(
                lambda: tr.manifold_tail_update_and_flush(
                    k_new, v_new, kv, bt, sl_mid, tail_k, tail_v, tail_owner, tail_vsub,
                    R, R, preset, blk_to_sink=blk_to_sink, sink_k=sink_k, sink_v=sink_v,
                )
            )
            tail_flush_ms = bench_ms(
                lambda: tr.manifold_tail_update_and_flush(
                    k_new, v_new, kv, bt, sl_flush, tail_k, tail_v, tail_owner, tail_vsub,
                    R, R, preset, blk_to_sink=blk_to_sink, sink_k=sink_k, sink_v=sink_v,
                )
            )
            e2e_ms = store_ms + tail_append_ms + (tail_flush_ms - tail_append_ms) / 64.0 + dec_ms
            row[f"{pname}_dec_ms"] = round(dec_ms, 4)
            row[f"{pname}_store_ms"] = round(store_ms, 4)
            row[f"{pname}_tail_ms"] = round(tail_append_ms + (tail_flush_ms - tail_append_ms) / 64.0, 4)
            row[f"{pname}_e2e_ms"] = round(e2e_ms, 4)
            row[f"{pname}_mb"] = round(B * T * Hk * ss / 1e6, 1)
            del kv
            torch.cuda.empty_cache()

        # Production vLLM FlashAttention-2 BF16 paged split-K + 1-token BF16 cache write
        fa2_dec_ms = None
        fa2_e2e_ms = None
        try:
            page_size = 16
            n_pages = T // page_size
            k_fa = torch.randn((B * n_pages, page_size, Hk, D), device=dev, dtype=torch.bfloat16)
            v_fa = torch.randn((B * n_pages, page_size, Hk, D), device=dev, dtype=torch.bfloat16)
            cu_q = torch.arange(0, B + 1, device=dev, dtype=torch.int32)
            bt_fa = torch.arange(B * n_pages, device=dev, dtype=torch.int32).view(B, n_pages)
            fa_blks = bt_fa[:, -1].to(torch.int64)
            fa2_dec_ms = bench_ms(
                lambda: flash_attn_varlen_func(
                    q, k_fa, v_fa, max_seqlen_q=1, cu_seqlens_q=cu_q,
                    max_seqlen_k=T, seqused_k=sl_flush, block_table=bt_fa,
                    causal=True, softmax_scale=scale, num_splits=0, fa_version=2,
                )
            )
            def _fa2_write():
                k_fa[fa_blks, 0] = k_new
                v_fa[fa_blks, 0] = v_new
            fa2_wr_ms = bench_ms(_fa2_write)
            fa2_e2e_ms = fa2_dec_ms + fa2_wr_ms
            del k_fa, v_fa
        except torch.OutOfMemoryError:
            fa2_dec_ms = None
            fa2_e2e_ms = None
        torch.cuda.empty_cache()

        row["fa2_dec_ms"] = round(fa2_dec_ms, 4) if fa2_dec_ms else None
        row["fa2_e2e_ms"] = round(fa2_e2e_ms, 4) if fa2_e2e_ms else None
        if fa2_e2e_ms:
            for pname in ("manifold_2b2b", "manifold_4b4b", "manifold_5b5b_fp16"):
                row[f"sp_{pname}_dec"] = round(fa2_dec_ms / row[f"{pname}_dec_ms"], 2)
                row[f"sp_{pname}_e2e"] = round(fa2_e2e_ms / row[f"{pname}_e2e_ms"], 2)
        rows.append(row)
        print(
            f"  {model_name:22s} B={B:2d} T={T:6d} | "
            f"FA2_e2e={f'{fa2_e2e_ms:.3f}ms' if fa2_e2e_ms else 'OOM     '} | "
            f"2b_e2e={row['manifold_2b2b_e2e_ms']:.3f}ms ({row.get('sp_manifold_2b2b_e2e','-')}x)  "
            f"4b_e2e={row['manifold_4b4b_e2e_ms']:.3f}ms ({row.get('sp_manifold_4b4b_e2e','-')}x)  "
            f"5b_e2e={row['manifold_5b5b_fp16_e2e_ms']:.3f}ms ({row.get('sp_manifold_5b5b_fp16_e2e','-')}x)",
            flush=True,
        )

    out_path = "/home/dario/manifold-kv/results/mkv_v2_e2e_cuda_rtx3060.json"
    with open(out_path, "w") as f:
        json.dump({"gpu": gpu_name, "block_size": block_size, "rows": rows}, f, indent=2)
    print(f"[Saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()
