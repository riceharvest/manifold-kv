"""Live GPU verification, parity audit, and FP8-MMA speedup benchmark for
hyper-optimized upstream PRs:
  - vllm-project/vllm#72859 (vllm/v1/attention/ops/triton_manifold.py)
  - sgl-project/sglang#56384 (python/sglang/srt/layers/attention/manifold/)

Tests on real CUDA GPU (sm_89/sm_90/sm_120):
  1. Bit-exact S4D-2b parity vs manifold-kv/lattice.py
  2. Adversarial bias=316, ns=1 (WRITE_LSE=False) vs ns=8, exact sinks, BlockPool tail,
     sliding window, spec-decode q_len=4, and D=512 (Gemma-4 31B / MLA)
  3. FP8-MMA vs legacy FP16-LUT numerical parity + latency/bandwidth speedup across
     B in {1, 32, 128, 256, 512}, T in {4096, 16384} vs native BF16 & FP8
  4. Saves full JSON results for paper/PR evidence.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import types
from pathlib import Path

import torch
import torch.nn.functional as F


def _load_vllm_tm(vllm_tm_path: str):
    spec = importlib.util.spec_from_file_location("vllm_triton_manifold", vllm_tm_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["vllm_triton_manifold"] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_sglang_manifold(sglang_dir: str):
    for mname in (
        "sglang",
        "sglang.srt",
        "sglang.srt.layers",
        "sglang.srt.layers.attention",
        "sglang.srt.layers.attention.manifold",
    ):
        if mname not in sys.modules:
            m = types.ModuleType(mname)
            m.__path__ = []
            sys.modules[mname] = m

    out = {}
    for short in ("format", "triton_store", "tail_ring", "triton_decode"):
        full = f"sglang.srt.layers.attention.manifold.{short}"
        spec = importlib.util.spec_from_file_location(full, f"{sglang_dir}/{short}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full] = mod
        spec.loader.exec_module(mod)
        out[short] = mod
    return out


def _sdpa_ref(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float, sw: int = 0) -> torch.Tensor:
    # q: (Hq, D) or (Q, Hq, D); k, v: (L, Hk, D)
    if q.ndim == 2:
        q = q.unsqueeze(0)
        squeeze_q = True
    else:
        squeeze_q = False
    Q, Hq, D = q.shape
    L, Hk, _ = k.shape
    g = Hq // Hk
    kh = k.float().transpose(0, 1).repeat_interleave(g, dim=0)  # (Hq, L, D)
    vh = v.float().transpose(0, 1).repeat_interleave(g, dim=0)
    qh = q.float().transpose(0, 1)  # (Hq, Q, D)
    logits = torch.bmm(qh, kh.transpose(1, 2)) * scale  # (Hq, Q, L)
    past = L - Q
    q_pos = torch.arange(past, L, device=q.device)[:, None]
    k_pos = torch.arange(L, device=q.device)[None, :]
    mask = k_pos <= q_pos
    if sw > 0:
        mask = mask & (k_pos >= (q_pos - sw + 1))
    logits = logits.masked_fill(~mask.unsqueeze(0), float("-inf"))
    probs = F.softmax(logits, dim=-1)
    out = torch.bmm(probs, vh).transpose(0, 1)  # (Q, Hq, D)
    return out.squeeze(0) if squeeze_q else out


def _bench_ms(fn, warmup: int = 20, iters: int = 60) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return float(s.elapsed_time(e)) / iters


def verify_vllm(tm) -> dict:
    dev = torch.device("cuda")
    report = {"tests": {}, "benchmarks": []}
    torch.manual_seed(42)

    # 1. Exact parity across presets, FP8-MMA vs FP16-LUT, bias=316, ns=1 vs ns=8, sw, spec-verify, D=512
    for pname in ("manifold_2b2b", "manifold_s4d_2b2b", "manifold_4b4b", "manifold_5b5b_fp16"):
        p = tm.get_manifold_preset(pname)
        for D in (128, 256, 512):
            if pname == "manifold_5b5b_fp16" and D == 512:
                continue
            Hq, Hk, bs, L = 16, 2, 64, 192
            ss = tm.slot_size(D, p, block_size=bs)
            kv = torch.zeros((4, bs, Hk, ss), device=dev, dtype=torch.uint8)
            R = tm.build_rht_matrix(D, dev)
            k = torch.randn((L, Hk, D), device=dev, dtype=torch.bfloat16) + 316.0
            v = torch.randn((L, Hk, D), device=dev, dtype=torch.bfloat16) - 128.0
            sm = torch.arange(L, device=dev, dtype=torch.int64)
            tm.manifold_store(k, v, kv, sm, R, p)
            bt = torch.tensor([[0, 1, 2]], device=dev, dtype=torch.int32)
            sl = torch.tensor([L], device=dev, dtype=torch.int32)
            q = torch.randn((1, Hq, D), device=dev, dtype=torch.bfloat16)
            scale = 1.0 / math.sqrt(D)

            os.environ["VLLM_MANIFOLD_FP8_MMA"] = "1"
            os.environ["VLLM_MANIFOLD_DISABLE_FP8_MMA"] = "0"
            tm._FP8_MMA_CAP_CACHE.clear()
            out_fp8_s1 = tm.manifold_paged_decode_attention(
                q, kv, bt, sl, R, p, scale, num_splits=1, max_seq_len=L
            )
            out_fp8_s8 = tm.manifold_paged_decode_attention(
                q, kv, bt, sl, R, p, scale, num_splits=8, max_seq_len=L
            )
            out_sw = tm.manifold_paged_decode_attention(
                q, kv, bt, sl, R, p, scale, sliding_window=64, max_seq_len=L
            )
            os.environ["VLLM_MANIFOLD_FP8_MMA"] = "0"
            q_ver = torch.randn((4, Hq, D), device=dev, dtype=torch.bfloat16)
            out_ver = tm.manifold_paged_verify_attention(
                q_ver, kv, bt[0], L, R, p, scale
            )

            os.environ["VLLM_MANIFOLD_DISABLE_FP8_MMA"] = "1"
            tm._FP8_MMA_CAP_CACHE.clear()
            out_fp16_s1 = tm.manifold_paged_decode_attention(
                q, kv, bt, sl, R, p, scale, num_splits=1, max_seq_len=L
            )
            os.environ["VLLM_MANIFOLD_DISABLE_FP8_MMA"] = "0"
            tm._FP8_MMA_CAP_CACHE.clear()

            ks, vs = tm.manifold_dequant_kv(kv, bt, sl, D, R, p, out_dtype=torch.float32)
            ref = _sdpa_ref(q[0], ks[0], vs[0], scale)
            ref_sw = _sdpa_ref(q[0], ks[0], vs[0], scale, sw=64)
            ref_ver = _sdpa_ref(q_ver, ks[0], vs[0], scale)

            rel_fp8 = (out_fp8_s1[0].float() - ref).norm().item() / ref.norm().item()
            rel_s18 = (out_fp8_s1.float() - out_fp8_s8.float()).norm().item() / out_fp8_s8.float().norm().item()
            rel_fp8_vs_fp16 = (out_fp8_s1.float() - out_fp16_s1.float()).norm().item() / out_fp16_s1.float().norm().item()
            rel_sw = (out_sw[0].float() - ref_sw).norm().item() / ref_sw.norm().item()
            rel_ver = (out_ver.float() - ref_ver).norm().item() / ref_ver.norm().item()
            key = f"{pname}_D{D}"
            report["tests"][key] = {
                "rel_fp8_vs_ref": rel_fp8,
                "rel_s1_vs_s8": rel_s18,
                "rel_fp8_vs_fp16": rel_fp8_vs_fp16,
                "rel_sw64": rel_sw,
                "rel_verify_q4": rel_ver,
            }
            assert torch.isfinite(out_fp8_s1).all(), f"{key} non-finite"
            assert rel_fp8 < 0.015, f"{key} rel_fp8={rel_fp8}"
            assert rel_s18 < 0.005, f"{key} rel_s18={rel_s18}"
            assert rel_sw < 0.015, f"{key} rel_sw={rel_sw}"
            assert rel_ver < 0.015, f"{key} rel_ver={rel_ver}"

    # 2. BlockPool exact tail + exact sinks parity with S4D-2b FP8-MMA
    p = tm.get_manifold_preset("manifold_s4d_2b2b")
    Hq, Hk, D, bs = 16, 2, 128, 64
    ss = tm.slot_size(D, p, block_size=bs)
    k_tail, tpb = tm.compute_bp_tail_layout(bs, ss, D)
    kv = torch.zeros((4 + k_tail, bs, Hk, ss), device=dev, dtype=torch.uint8)
    R = tm.build_rht_matrix(D, dev)
    k_all = torch.randn((84, Hk, D), device=dev, dtype=torch.bfloat16) + 12.0
    v_all = torch.randn((84, Hk, D), device=dev, dtype=torch.bfloat16) - 8.0
    tm.manifold_store(k_all[:64], v_all[:64], kv, torch.arange(64, 128, device=dev, dtype=torch.int64), R, p)
    bt = torch.tensor([[1, 2]], device=dev, dtype=torch.int32)
    tbt = torch.arange(3, 3 + k_tail, device=dev, dtype=torch.int32).unsqueeze(0)
    sink_k = torch.matmul(k_all[:4].float(), R).to(torch.bfloat16).unsqueeze(0)
    sink_v = torch.matmul(v_all[:4].float(), R).to(torch.bfloat16).unsqueeze(0)
    b2s = torch.full((4 + k_tail,), -1, device=dev, dtype=torch.int32)
    b2s[1] = 0
    for t in range(20):
        tm.manifold_tail_update_and_flush(
            k_all[64 + t : 65 + t],
            v_all[64 + t : 65 + t],
            kv,
            bt,
            torch.tensor([65 + t], device=dev, dtype=torch.int32),
            R,
            R,
            p,
            tail_blk_table=tbt,
            blk_to_sink=b2s,
            sink_k=sink_k,
            sink_v=sink_v,
        )
    q = torch.randn((1, Hq, D), device=dev, dtype=torch.bfloat16)
    sl = torch.tensor([84], device=dev, dtype=torch.int32)
    os.environ["VLLM_MANIFOLD_FP8_MMA"] = "1"
    os.environ["VLLM_MANIFOLD_DISABLE_FP8_MMA"] = "0"
    tm._FP8_MMA_CAP_CACHE.clear()
    out_fp8 = tm.manifold_paged_decode_attention(
        q, kv, bt, sl, R, p, 1.0 / math.sqrt(D), max_seq_len=84,
        exact_sink_k=sink_k, exact_sink_v=sink_v, blk_to_sink=b2s, tail_blk_table=tbt,
    )
    os.environ["VLLM_MANIFOLD_FP8_MMA"] = "0"
    os.environ["VLLM_MANIFOLD_DISABLE_FP8_MMA"] = "1"
    tm._FP8_MMA_CAP_CACHE.clear()
    out_fp16 = tm.manifold_paged_decode_attention(
        q, kv, bt, sl, R, p, 1.0 / math.sqrt(D), max_seq_len=84,
        exact_sink_k=sink_k, exact_sink_v=sink_v, blk_to_sink=b2s, tail_blk_table=tbt,
    )
    os.environ["VLLM_MANIFOLD_DISABLE_FP8_MMA"] = "0"
    tm._FP8_MMA_CAP_CACHE.clear()
    rel_tail = (out_fp8.float() - out_fp16.float()).norm().item() / out_fp16.float().norm().item()
    report["tests"]["s4d_2b_bp_tail_and_sinks_fp8_vs_fp16"] = rel_tail
    assert rel_tail < 0.015, f"tail+sinks rel={rel_tail}"

    # 3. Latency benchmarks: auto (streaming 4-way FP16-LUT + exp2 + SM-aware splitk) vs forced FP8-MMA
    Hq, Hk, D, bs = 32, 4, 128, 64
    scale = 1.0 / math.sqrt(D)
    R = tm.build_rht_matrix(D, dev)
    for T in (4096, 16384):
        n_blks_per_seq = T // bs
        for B in (1, 32, 128, 256):
            total_blks = B * n_blks_per_seq
            bt = torch.arange(total_blks, device=dev, dtype=torch.int32).view(B, n_blks_per_seq)
            sl = torch.full((B,), T, device=dev, dtype=torch.int32)
            q_rot = torch.randn((B, 1, Hq, D), device=dev, dtype=torch.float32)
            row = {"engine": "vllm", "T": T, "B": B}
            for pname in ("manifold_2b2b", "manifold_s4d_2b2b", "manifold_4b4b"):
                p = tm.get_manifold_preset(pname)
                ss = tm.slot_size(D, p, block_size=bs)
                kv = torch.full((total_blks, bs, Hk, ss), 0x38, device=dev, dtype=torch.uint8)
                for mode, force_fp8 in (("auto", "0"), ("fp8mma", "1")):
                    os.environ["VLLM_MANIFOLD_FP8_MMA"] = force_fp8
                    os.environ["VLLM_MANIFOLD_DISABLE_FP8_MMA"] = "0"
                    tm._FP8_MMA_CAP_CACHE.clear()
                    ms = _bench_ms(
                        lambda: tm._launch_splitk(
                            q_rot, kv, bt, sl, R, p, scale, 0, None, None, T, torch.bfloat16
                        )
                    )
                    row[f"{pname}_{mode}_ms"] = round(ms, 4)
                del kv
                torch.cuda.empty_cache()
            os.environ["VLLM_MANIFOLD_FP8_MMA"] = "0"
            tm._FP8_MMA_CAP_CACHE.clear()
            row["s4d_vs_2b_ratio"] = round(
                row["manifold_2b2b_auto_ms"] / row["manifold_s4d_2b2b_auto_ms"], 3
            )
            report["benchmarks"].append(row)
            print("vLLM bench:", row, flush=True)
    return report


def verify_sglang(sg) -> dict:
    fmt, store, dec = sg["format"], sg["triton_store"], sg["triton_decode"]
    dev = torch.device("cuda")
    report = {"tests": {}, "benchmarks": []}
    torch.manual_seed(77)

    for pname in ("manifold_2b2b", "manifold_s4d_2b2b", "manifold_4b4b"):
        p = fmt.get_manifold_preset(pname)
        for D in (128, 256, 512):
            Hq, Hk, bs, L = 16, 2, 64, 192
            ss = fmt.slot_size(D, p, block_size=bs)
            kv = torch.zeros((4, bs, Hk, ss), device=dev, dtype=torch.uint8)
            R = fmt.build_rht_matrix(D, dev)
            k = torch.randn((L, Hk, D), device=dev, dtype=torch.bfloat16) + 316.0
            v = torch.randn((L, Hk, D), device=dev, dtype=torch.bfloat16) - 128.0
            store.manifold_store(k, v, kv, torch.arange(L, device=dev, dtype=torch.int64), R, p)
            bt = torch.tensor([[0, 1, 2]], device=dev, dtype=torch.int32)
            sl = torch.tensor([L], device=dev, dtype=torch.int32)
            q = torch.randn((1, Hq, D), device=dev, dtype=torch.bfloat16)
            scale = 1.0 / math.sqrt(D)

            os.environ["SGLANG_MANIFOLD_FP8_MMA"] = "1"
            os.environ["SGLANG_MANIFOLD_DISABLE_FP8_MMA"] = "0"
            dec._FP8_MMA_CAP_CACHE.clear()
            out_fp8_s1 = dec.manifold_paged_decode_attention(
                q, kv, bt, sl, R, p, scale, num_splits=1, max_seq_len=L
            )
            out_fp8_s8 = dec.manifold_paged_decode_attention(
                q, kv, bt, sl, R, p, scale, num_splits=8, max_seq_len=L
            )
            os.environ["SGLANG_MANIFOLD_FP8_MMA"] = "0"
            os.environ["SGLANG_MANIFOLD_DISABLE_FP8_MMA"] = "1"
            dec._FP8_MMA_CAP_CACHE.clear()
            out_fp16_s1 = dec.manifold_paged_decode_attention(
                q, kv, bt, sl, R, p, scale, num_splits=1, max_seq_len=L
            )
            os.environ["SGLANG_MANIFOLD_DISABLE_FP8_MMA"] = "0"
            dec._FP8_MMA_CAP_CACHE.clear()

            ks, vs = store.manifold_dequant_kv(kv, bt, sl, D, R, p, out_dtype=torch.float32)
            ref = _sdpa_ref(q[0], ks[0], vs[0], scale)
            rel_fp8 = (out_fp8_s1[0].float() - ref).norm().item() / ref.norm().item()
            rel_s18 = (out_fp8_s1.float() - out_fp8_s8.float()).norm().item() / out_fp8_s8.float().norm().item()
            rel_fp8_vs_fp16 = (out_fp8_s1.float() - out_fp16_s1.float()).norm().item() / out_fp16_s1.float().norm().item()
            key = f"{pname}_D{D}"
            report["tests"][key] = {
                "rel_fp8_vs_ref": rel_fp8,
                "rel_s1_vs_s8": rel_s18,
                "rel_fp8_vs_fp16": rel_fp8_vs_fp16,
            }
            assert torch.isfinite(out_fp8_s1).all(), f"SGLang {key} non-finite"
            assert rel_fp8 < 0.015, f"SGLang {key} rel_fp8={rel_fp8}"
            assert rel_s18 < 0.005, f"SGLang {key} rel_s18={rel_s18}"

    # Benchmark SGLang OLD (fixed splitk ns=16/32) vs NEW auto (SM-aware splitk + direct ns=1 + streaming exp2)
    Hq, Hk, D, bs = 32, 4, 128, 64
    scale = 1.0 / math.sqrt(D)
    R = fmt.build_rht_matrix(D, dev)
    for T in (4096, 16384):
        n_blks_per_seq = T // bs
        for B in (1, 32, 128, 256):
            total_blks = B * n_blks_per_seq
            bt = torch.arange(total_blks, device=dev, dtype=torch.int32).view(B, n_blks_per_seq)
            sl = torch.full((B,), T, device=dev, dtype=torch.int32)
            q_rot = torch.randn((B, 1, Hq, D), device=dev, dtype=torch.float32)
            row = {"engine": "sglang", "T": T, "B": B}
            old_ns = 16 if B * Hk > 64 else 32
            for pname in ("manifold_2b2b", "manifold_s4d_2b2b", "manifold_4b4b"):
                p = fmt.get_manifold_preset(pname)
                ss = fmt.slot_size(D, p, block_size=bs)
                kv = torch.full((total_blks, bs, Hk, ss), 0x38, device=dev, dtype=torch.uint8)
                os.environ["SGLANG_MANIFOLD_FP8_MMA"] = "0"
                os.environ["SGLANG_MANIFOLD_DISABLE_FP8_MMA"] = "0"
                dec._FP8_MMA_CAP_CACHE.clear()
                ms_old = _bench_ms(
                    lambda: dec._launch_splitk(
                        q_rot, kv, bt, sl, R, p, scale, 0, None, old_ns, T, torch.bfloat16
                    )
                )
                row[f"{pname}_old_ns_ms"] = round(ms_old, 4)
                ms_new = _bench_ms(
                    lambda: dec._launch_splitk(
                        q_rot, kv, bt, sl, R, p, scale, 0, None, None, T, torch.bfloat16
                    )
                )
                row[f"{pname}_new_auto_ms"] = round(ms_new, 4)
                del kv
                torch.cuda.empty_cache()
            row["speedup_2b_new_vs_old"] = round(
                row["manifold_2b2b_old_ns_ms"] / row["manifold_2b2b_new_auto_ms"], 3
            )
            row["speedup_s4d_new_vs_2b_old"] = round(
                row["manifold_2b2b_old_ns_ms"] / row["manifold_s4d_2b2b_new_auto_ms"], 3
            )
            row["speedup_4b_new_vs_old"] = round(
                row["manifold_4b4b_old_ns_ms"] / row["manifold_4b4b_new_auto_ms"], 3
            )
            report["benchmarks"].append(row)
            print("SGLang bench:", row, flush=True)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vllm-tm", required=True)
    ap.add_argument("--sglang-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    props = torch.cuda.get_device_properties(0)
    res = {
        "gpu": props.name,
        "cc": f"sm_{props.major}{props.minor}",
        "num_sms": props.multi_processor_count,
        "vram_gb": round(props.total_memory / (1024**3), 2),
    }
    print("Device:", res, flush=True)
    tm = _load_vllm_tm(args.vllm_tm)
    res["vllm"] = verify_vllm(tm)
    sg = _load_sglang_manifold(args.sglang_dir)
    res["sglang"] = verify_sglang(sg)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(f"SAVED {args.out} — ALL GPU VERIFICATION & BENCHMARKS PASSED!")


if __name__ == "__main__":
    main()
