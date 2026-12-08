#!/usr/bin/env python3
"""bench_vllm_prod_b70.py — Production steady-state vLLM benchmark on Intel Arc Pro B70.

Runs with XPU graphs enabled (enforce_eager=False, VLLM_XPU_ENABLE_XPU_GRAPH=1),
runs a full warmup pass BEFORE timing, and separates prefill TTFT from pure
steady-state decode tok/s:
    decode_tok_per_s = B * (N_DEC - 1) / (t_N - t_1)
at both B=1 and B=4 (2K & 8K context).
"""
from __future__ import annotations

import argparse
import json
import os
import time


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/mnt/ssd/b70-prep/b70w4-orca-gptq")
    ap.add_argument("--kv-cache-dtype", default="manifold_2b2b")
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--gpu-mem-util", type=float, default=0.88)
    ap.add_argument("--n-decode", type=int, default=128)
    ap.add_argument("--enforce-eager", action="store_true")
    ap.add_argument("--skip-8k", action="store_true")
    ap.add_argument("--out", default="/home/dario/manifold-kv/results/vllm_prod_qwen38_27b_b70.json")
    args = ap.parse_args()

    from vllm import LLM, SamplingParams
    from vllm.platforms import current_platform

    print(
        f"=== PROD vLLM BENCH: model={args.model} | kv={args.kv_cache_dtype} | "
        f"eager={args.enforce_eager} | platform={current_platform.device_name} ===",
        flush=True,
    )

    t0 = time.perf_counter()
    llm = LLM(
        model=args.model,
        kv_cache_dtype=args.kv_cache_dtype,
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem_util,
        enforce_eager=args.enforce_eager,
        trust_remote_code=True,
        max_num_seqs=8,
        enable_prefix_caching=False,  # Ensure every timed run measures real prefill/decode
    )
    load_s = time.perf_counter() - t0

    # Warmup pass (triggers Triton JIT + XPU graph capture)
    sp_warm = SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True)
    _ = llm.generate(["Warmup prompt: count from 1 to 20."], sp_warm)
    _ = llm.generate(["Warmup batch " + str(i) for i in range(4)], sp_warm)

    filler = (
        "The European Space Agency coordinates Earth observation satellites "
        "monitoring ocean currents, atmospheric chemistry, and polar ice sheets. "
    )
    # ~2K prompt and ~8K prompt
    p2k = "Summarize the following:\n" + (filler * 95) + "\nSummary:"
    p8k = "Summarize the following:\n" + (filler * 380) + "\nSummary:"

    sp1 = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
    spN = SamplingParams(temperature=0.0, max_tokens=args.n_decode, ignore_eos=True)

    cases = [("B1_L2k", p2k, 1), ("B2_L2k", p2k, 2)] if args.skip_8k else [
        ("B1_L2k", p2k, 1),
        ("B4_L2k", p2k, 4),
        ("B1_L8k", p8k, 1),
        ("B4_L8k", p8k, 4),
    ]
    results = {}
    for tag, prompt, batch in cases:
        ps = [f"[req {i}] {prompt}" for i in range(batch)]
        # Measure TTFT (1-token generation)
        t_a = time.perf_counter()
        _ = llm.generate(ps, sp1)
        t_1 = time.perf_counter() - t_a

        # Measure full N-token generation
        t_b = time.perf_counter()
        outs = llm.generate(ps, spN)
        t_n = time.perf_counter() - t_b

        dec_s = max(t_n - t_1, 1e-4)
        dec_toks = batch * (args.n_decode - 1)
        agg_tps = dec_toks / dec_s
        per_req_tps = (args.n_decode - 1) / dec_s
        results[tag] = {
            "ttft_s": round(t_1, 3),
            "total_s": round(t_n, 3),
            "decode_s": round(dec_s, 3),
            "per_req_tok_s": round(per_req_tps, 2),
            "agg_tok_s": round(agg_tps, 2),
            "sample": outs[0].outputs[0].text[:80],
        }
        print(
            f"  [{tag:<6}] TTFT={t_1:.2f}s | decode={dec_s:.2f}s | "
            f"per_req={per_req_tps:.1f} tok/s | agg={agg_tps:.1f} tok/s",
            flush=True,
        )

    data = {}
    if os.path.exists(args.out):
        try:
            data = json.load(open(args.out))
        except Exception:
            data = {}
    data[args.kv_cache_dtype] = {
        "model": args.model,
        "kv_cache_dtype": args.kv_cache_dtype,
        "enforce_eager": args.enforce_eager,
        "load_s": round(load_s, 2),
        "benchmarks": results,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
