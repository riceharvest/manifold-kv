#!/usr/bin/env python3
"""Round 7 CUDA-Graph captured per-layer e2e decode-step microbenchmark on RTX 3060 (SM86).

Compares ALL 5 production kernels under identical CUDA-graph capture (zero Python overhead)
across the 9 evaluated-model shapes (Qwen3/Llama-8B, LFM3-1.7B, Qwen3.5-4B — dropping
un-evaluated Qwen3.8-27B):
  - FlashAttention-2 BF16 (paged split-K + 1-tok KV write)
  - In-tree KIVI-2bit (PagedTailPool + fused 2b decode + amortized 1/64 flush)
  - ManifoldKV 2-bit, 4-bit, 5-bit (L1-LUT FP16 codebook gathers + fused Split-K combine + PagedTailPool)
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
kivi = _load_mod("vllm.v1.attention.ops.manifold.kivi_ops", f"{_MKV_OPS_DIR}/kivi_ops.py")


def bench_cg_ms(fn, warmup: int = 8, iters: int = 40) -> float:
    """Capture `fn` inside a CUDA graph and time exact GPU replay latency (ms)."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        fn()
    torch.cuda.synchronize()

    # Warmup replay
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()

    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        g.replay()
    ev1.record()
    torch.cuda.synchronize()
    ms = ev0.elapsed_time(ev1) / float(iters)
    del g
    return ms


def main() -> None:
    dev = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu_name} | Round 7 CUDA-Graph E2E Step (FA2 vs KIVI-2b vs MKV 2b/4b/5b L1-LUT + PagedTailPool)")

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
        sl_mid = torch.full((B,), T - 47, device=dev, dtype=torch.int32)
        sl_fl = torch.full((B,), T, device=dev, dtype=torch.int32)
        ts_ids = torch.arange(B, device=dev, dtype=torch.int32)
        sink_k = torch.randn((B, 4, Hk, D), device=dev, dtype=torch.bfloat16)
        sink_v = torch.randn((B, 4, Hk, D), device=dev, dtype=torch.bfloat16)
        blk_to_sink = torch.full((B * n_blks,), -1, device=dev, dtype=torch.int32)
        for b in range(B):
            blk_to_sink[b * n_blks] = b

        pool = tr.PagedTailPool(max_slots=max(16, B), num_kv_heads=Hk, head_dim=D, device=dev, init_slots=max(16, B))
        pool.owner_blk[:B].copy_(bt[:, -1])
        pool.valid_sub[:B].fill_((T - 1) // 64)

        row = {"model": model_name, "Hk": Hk, "G": G, "D": D, "B": B, "T": T}

        # 1. ManifoldKV 2b / 4b / 5b
        for pname in ("manifold_2b2b", "manifold_4b4b", "manifold_5b5b_fp16"):
            preset = fmt.get_manifold_preset(pname)
            ss = fmt.slot_size(D, preset, block_size=block_size)
            kv = torch.randint(0, 255, (B * n_blks, block_size, Hk, ss), device=dev, dtype=torch.uint8)
            dec_ms = bench_cg_ms(
                lambda: dec.manifold_paged_decode_attention(
                    q, kv, bt, sl_mid, R, preset, scale, max_seq_len=T,
                    R_q_mat=R, exact_sink_k=sink_k, exact_sink_v=sink_v, blk_to_sink=blk_to_sink,
                    exact_tail_k=pool.k_ptrs, exact_tail_v=pool.v_ptrs,
                    tail_owner_blk=pool.owner_blk, tail_valid_sub=pool.valid_sub, tail_slot_ids=ts_ids,
                )
            )
            upd_mid_ms = bench_cg_ms(
                lambda: tr.manifold_tail_update_and_flush(
                    k_new, v_new, kv, bt, sl_mid, pool.k_ptrs, pool.v_ptrs,
                    pool.owner_blk, pool.valid_sub, R, R, preset,
                    blk_to_sink=blk_to_sink, sink_k=sink_k, sink_v=sink_v, tail_slot_ids=ts_ids,
                )
            )
            upd_fl_ms = bench_cg_ms(
                lambda: tr.manifold_tail_update_and_flush(
                    k_new, v_new, kv, bt, sl_fl, pool.k_ptrs, pool.v_ptrs,
                    pool.owner_blk, pool.valid_sub, R, R, preset,
                    blk_to_sink=blk_to_sink, sink_k=sink_k, sink_v=sink_v, tail_slot_ids=ts_ids,
                )
            )
            upd_amort = (63.0 / 64.0) * upd_mid_ms + (1.0 / 64.0) * upd_fl_ms
            e2e_ms = dec_ms + upd_amort
            row[f"{pname}_dec_ms"] = round(dec_ms, 4)
            row[f"{pname}_upd_ms"] = round(upd_amort, 4)
            row[f"{pname}_e2e_ms"] = round(e2e_ms, 4)
            del kv
            torch.cuda.empty_cache()

        # 2. In-tree KIVI-2bit (same PagedTailPool + CUDA graph!)
        ss_kivi = kivi.kivi_slot_size(D, block_size=block_size)
        kv_kivi = torch.randint(0, 255, (B * n_blks, block_size, Hk, ss_kivi), device=dev, dtype=torch.uint8)
        kivi_dec_ms = bench_cg_ms(
            lambda: kivi.kivi_paged_decode_attention(
                q, kv_kivi, bt, sl_mid, scale, max_seq_len=T,
                exact_sink_k=sink_k, exact_sink_v=sink_v, blk_to_sink=blk_to_sink,
                exact_tail_k=pool.k_ptrs, exact_tail_v=pool.v_ptrs,
                tail_owner_blk=pool.owner_blk, tail_valid_sub=pool.valid_sub, tail_slot_ids=ts_ids,
            )
        )
        kivi_upd_mid_ms = bench_cg_ms(
            lambda: kivi.kivi_tail_update_and_flush(
                k_new, v_new, kv_kivi, bt, sl_mid, pool.k_ptrs, pool.v_ptrs,
                pool.owner_blk, pool.valid_sub,
                blk_to_sink=blk_to_sink, sink_k=sink_k, sink_v=sink_v, tail_slot_ids=ts_ids,
            )
        )
        kivi_upd_fl_ms = bench_cg_ms(
            lambda: kivi.kivi_tail_update_and_flush(
                k_new, v_new, kv_kivi, bt, sl_fl, pool.k_ptrs, pool.v_ptrs,
                pool.owner_blk, pool.valid_sub,
                blk_to_sink=blk_to_sink, sink_k=sink_k, sink_v=sink_v, tail_slot_ids=ts_ids,
            )
        )
        kivi_upd_amort = (63.0 / 64.0) * kivi_upd_mid_ms + (1.0 / 64.0) * kivi_upd_fl_ms
        kivi_e2e_ms = kivi_dec_ms + kivi_upd_amort
        row["kivi_2b2b_dec_ms"] = round(kivi_dec_ms, 4)
        row["kivi_2b2b_upd_ms"] = round(kivi_upd_amort, 4)
        row["kivi_2b2b_e2e_ms"] = round(kivi_e2e_ms, 4)
        del kv_kivi, pool
        torch.cuda.empty_cache()

        # 3. Production vLLM FlashAttention-2 BF16 paged split-K baseline (CUDA graph)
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

        fa2_dec_ms = bench_cg_ms(
            lambda: flash_attn_varlen_func(
                q, k_fa, v_fa, max_seqlen_q=1, cu_seqlens_q=cu_q,
                max_seqlen_k=T, seqused_k=sl_fl, block_table=bt_fa,
                causal=True, softmax_scale=scale, num_splits=0, fa_version=2,
            )
        )
        fa2_e2e_ms = bench_cg_ms(fa2_step)
        del k_fa, v_fa
        torch.cuda.empty_cache()

        row["fa2_dec_ms"] = round(fa2_dec_ms, 4)
        row["fa2_e2e_ms"] = round(fa2_e2e_ms, 4)
        for pname in ("kivi_2b2b", "manifold_2b2b", "manifold_4b4b", "manifold_5b5b_fp16"):
            row[f"sp_{pname}_e2e_vs_fa2"] = round(fa2_e2e_ms / row[f"{pname}_e2e_ms"], 2)
        row["sp_2b_vs_kivi"] = round(kivi_e2e_ms / row["manifold_2b2b_e2e_ms"], 2)
        rows.append(row)
        print(
            f"  {model_name:16s} ({Hk},{G},{D}) B={B:2d} T={T:6d} | FA2={fa2_e2e_ms:.3f} | "
            f"KIVI={kivi_e2e_ms:.3f} ({row['sp_kivi_2b2b_e2e_vs_fa2']:.2f}x) | "
            f"2b={row['manifold_2b2b_e2e_ms']:.3f} ({row['sp_manifold_2b2b_e2e_vs_fa2']:.2f}x) | "
            f"4b={row['manifold_4b4b_e2e_ms']:.3f} ({row['sp_manifold_4b4b_e2e_vs_fa2']:.2f}x) | "
            f"5b={row['manifold_5b5b_fp16_e2e_ms']:.3f} ({row['sp_manifold_5b5b_fp16_e2e_vs_fa2']:.2f}x)",
            flush=True,
        )

    out_path = "/home/dario/manifold-kv/results/mkv_r7_e2e_step_vs_fa2_cg_rtx3060.json"
    with open(out_path, "w") as f:
        json.dump({"gpu": gpu_name, "cuda_graph": True, "paged_tail_pool": True, "block_size": block_size, "rows": rows}, f, indent=2)
    print(f"[Saved] {out_path}")


if __name__ == "__main__":
    main()
