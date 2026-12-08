#!/usr/bin/env python3
"""Per-layer CUDA decode-only AND true end-to-end production decode-step microbenchmark
on NVIDIA RTX 3060 (SM86):
  - ManifoldKV-v2 e2e step (zero redundant manifold_store):
      tail_append (1-tok rotated BF16) + 1/64 amortized DC tail_flush + manifold_paged_decode_attention
  - Production vLLM FlashAttention-2 BF16 e2e step:
      1-tok BF16 paged KV write + flash_attn_varlen_func (paged split-K, fa_version=2)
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


def main() -> None:
    dev = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu_name} | True production decode step (NO redundant manifold_store) vs FA2 BF16")

    configs = [
        ("Qwen3 / Llama-8B", 8, 4, 128, 1, 8192),
        ("Qwen3 / Llama-8B", 8, 4, 128, 1, 32768),
        ("Qwen3 / Llama-8B", 8, 4, 128, 4, 16384),
        ("Qwen3 / Llama-8B", 8, 4, 128, 8, 16384),
        ("Qwen3 / Llama-8B", 8, 4, 128, 16, 16384),
        ("LFM3-1.7B", 4, 8, 128, 1, 131072),
        ("LFM3-1.7B", 4, 8, 128, 8, 32768),
        ("LFM3-1.7B", 4, 8, 128, 16, 32768),
        ("Qwen3.5-4B", 4, 4, 256, 8, 16384),
        ("Qwen3.8-27B", 4, 6, 256, 8, 16384),
    ]

    block_size = 64
    rows = []
    for model_name, Hk, G, D, B, T in configs:
        Hq = Hk * G
        scale = D ** -0.5
        R = fmt.build_rht_matrix(D, dev)
        q = torch.randn((B, Hq, D), device=dev, dtype=torch.bfloat16)
        k_new = torch.randn((B, Hk, D), device=dev, dtype=torch.bfloat16)
        v_new = torch.randn((B, Hk, D), device=dev, dtype=torch.bfloat16)
        n_blks = T // block_size
        bt = torch.arange(B * n_blks, device=dev, dtype=torch.int32).view(B, n_blks)
        # Non-flush step (pos % 64 = 17) and flush step (seq_len % 64 = 0)
        sl_mid = torch.full((B,), T - 47, device=dev, dtype=torch.int32)
        sl_fl = torch.full((B,), T, device=dev, dtype=torch.int32)
        ts_ids = torch.arange(B, device=dev, dtype=torch.int32)
        sink_k = torch.randn((B, 4, Hk, D), device=dev, dtype=torch.bfloat16)
        sink_v = torch.randn((B, 4, Hk, D), device=dev, dtype=torch.bfloat16)
        blk_to_sink = torch.full((B * n_blks,), -1, device=dev, dtype=torch.int32)
        for b in range(B):
            blk_to_sink[b * n_blks] = b

        tail_k = torch.randn((B, 64, Hk, D), device=dev, dtype=torch.bfloat16)
        tail_v = torch.randn((B, 64, Hk, D), device=dev, dtype=torch.bfloat16)
        tail_owner = bt[:, -1].contiguous()
        tail_vsub = torch.full((B,), (T - 1) // 64, device=dev, dtype=torch.int32)

        row = {"model": model_name, "Hk": Hk, "G": G, "D": D, "B": B, "T": T}

        for pname in ("manifold_2b2b", "manifold_4b4b", "manifold_5b5b_fp16"):
            preset = fmt.get_manifold_preset(pname)
            ss = fmt.slot_size(D, preset, block_size=block_size)
            kv = torch.randint(0, 255, (B * n_blks, block_size, Hk, ss), device=dev, dtype=torch.uint8)
            dec_ms = bench_ms(
                lambda: dec.manifold_paged_decode_attention(
                    q, kv, bt, sl_mid, R, preset, scale, max_seq_len=T,
                    R_q_mat=R, exact_sink_k=sink_k, exact_sink_v=sink_v, blk_to_sink=blk_to_sink,
                    exact_tail_k=tail_k, exact_tail_v=tail_v,
                    tail_owner_blk=tail_owner, tail_valid_sub=tail_vsub, tail_slot_ids=ts_ids,
                )
            )
            upd_mid_ms = bench_ms(
                lambda: tr.manifold_tail_update_and_flush(
                    k_new, v_new, kv, bt, sl_mid, tail_k, tail_v, tail_owner, tail_vsub,
                    R, R, preset, blk_to_sink=blk_to_sink, sink_k=sink_k, sink_v=sink_v,
                    tail_slot_ids=ts_ids,
                )
            )
            upd_fl_ms = bench_ms(
                lambda: tr.manifold_tail_update_and_flush(
                    k_new, v_new, kv, bt, sl_fl, tail_k, tail_v, tail_owner, tail_vsub,
                    R, R, preset, blk_to_sink=blk_to_sink, sink_k=sink_k, sink_v=sink_v,
                    tail_slot_ids=ts_ids,
                )
            )
            e2e_ms = dec_ms + (63.0 / 64.0) * upd_mid_ms + (1.0 / 64.0) * upd_fl_ms
            row[f"{pname}_dec_ms"] = round(dec_ms, 4)
            row[f"{pname}_e2e_ms"] = round(e2e_ms, 4)
            del kv
            torch.cuda.empty_cache()

        # Production vLLM FlashAttention-2 paged split-K baseline (1-tok KV copy + FA2 decode)
        page_size = 16
        n_pages = T // page_size
        k_fa = torch.randn((B * n_pages, page_size, Hk, D), device=dev, dtype=torch.bfloat16)
        v_fa = torch.randn((B * n_pages, page_size, Hk, D), device=dev, dtype=torch.bfloat16)
        cu_q = torch.arange(0, B + 1, device=dev, dtype=torch.int32)
        bt_fa = torch.arange(B * n_pages, device=dev, dtype=torch.int32).view(B, n_pages)
        last_pages = bt_fa[:, -1].long()

        def fa2_step():
            k_fa[last_pages, 15] = k_new
            v_fa[last_pages, 15] = v_new
            return flash_attn_varlen_func(
                q, k_fa, v_fa, max_seqlen_q=1, cu_seqlens_q=cu_q,
                max_seqlen_k=T, seqused_k=sl_fl, block_table=bt_fa,
                causal=True, softmax_scale=scale, num_splits=0, fa_version=2,
            )

        fa2_dec_ms = bench_ms(
            lambda: flash_attn_varlen_func(
                q, k_fa, v_fa, max_seqlen_q=1, cu_seqlens_q=cu_q,
                max_seqlen_k=T, seqused_k=sl_fl, block_table=bt_fa,
                causal=True, softmax_scale=scale, num_splits=0, fa_version=2,
            )
        )
        fa2_e2e_ms = bench_ms(fa2_step)
        del k_fa, v_fa
        torch.cuda.empty_cache()

        row["fa2_dec_ms"] = round(fa2_dec_ms, 4)
        row["fa2_e2e_ms"] = round(fa2_e2e_ms, 4)
        for pname in ("manifold_2b2b", "manifold_4b4b", "manifold_5b5b_fp16"):
            row[f"sp_{pname}_dec"] = round(fa2_dec_ms / row[f"{pname}_dec_ms"], 2)
            row[f"sp_{pname}_e2e"] = round(fa2_e2e_ms / row[f"{pname}_e2e_ms"], 2)
        rows.append(row)
        print(
            f"  {model_name:18s} ({Hk},{G},{D}) B={B:2d} T={T:6d} | FA2 e2e={fa2_e2e_ms:.3f}ms | "
            f"2b dec={row['manifold_2b2b_dec_ms']:.3f} e2e={row['manifold_2b2b_e2e_ms']:.3f} ({row['sp_manifold_2b2b_dec']}x / {row['sp_manifold_2b2b_e2e']}x) | "
            f"4b e2e={row['manifold_4b4b_e2e_ms']:.3f} ({row['sp_manifold_4b4b_dec']}x / {row['sp_manifold_4b4b_e2e']}x)",
            flush=True,
        )

    out_path = "/home/dario/manifold-kv/results/mkv_v3_e2e_step_vs_fa2_rtx3060.json"
    with open(out_path, "w") as f:
        json.dump({"gpu": gpu_name, "block_size": block_size, "rows": rows}, f, indent=2)
    print(f"[Saved] {out_path}")


if __name__ == "__main__":
    main()
