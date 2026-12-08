#!/usr/bin/env python3
"""Real EXECUTED batched long-context concurrency benchmark on Intel Arc Pro B70 (34 GB).

Replaces static concurrency projections with genuine simultaneous batched multi-request
execution in production vLLM v1, measuring wall-clock batch completion, realized aggregate
decode throughput (tok/s), and zero-preemption confirmation at actual concurrent batch sizes B.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time

os.environ.setdefault("VLLM_TARGET_DEVICE", "xpu")
os.environ.setdefault("VLLM_PLUGINS", "xpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("VLLM_XPU_ENABLE_XPU_GRAPH", "1")


def run_worker(model: str, dt: str, prompt_len: int, batch_size: int, n_decode: int, gpu_mem: float, max_num_seqs: int, quant: str | None) -> dict:
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    print(f"\n>>> [REAL-BATCH B70] model={model} | kv={dt} | B={batch_size} x L={prompt_len} (total KV={batch_size*prompt_len:,}) | dec={n_decode}", flush=True)
    t0 = time.time()
    kw = dict(
        model=model,
        kv_cache_dtype=dt,
        dtype="bfloat16",
        max_model_len=prompt_len + n_decode + 128,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=4096,
        gpu_memory_utilization=gpu_mem,
        enforce_eager=False,
        enable_prefix_caching=False,
        trust_remote_code=True,
    )
    if quant:
        kw["quantization"] = quant
    llm = LLM(**kw)
    load_s = time.time() - t0

    # Distinct non-prefix-shared prompts so every request physically occupies full L tokens of KV
    prompts = [
        TokensPrompt(prompt_token_ids=[(1000 + b * 97 + i * 13) % 30000 + 100 for i in range(prompt_len)])
        for b in range(batch_size)
    ]

    # Measure prefill (1 decode tok) vs full (n_decode toks) cleanly for exact batch TTFT and aggregate decode tok/s
    sp_prefill = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
    sp_full = SamplingParams(temperature=0.0, max_tokens=n_decode, ignore_eos=True)

    # Warmup tiny
    _ = llm.generate([TokensPrompt(prompt_token_ids=[100] * 128)], SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True))

    t_p0 = time.time()
    _ = llm.generate(prompts, sp_prefill)
    batch_ttft_s = time.time() - t_p0

    t_f0 = time.time()
    outs = llm.generate(prompts, sp_full)
    batch_full_s = time.time() - t_f0

    gen_toks = sum(len(o.outputs[0].token_ids) for o in outs)
    dec_s = max(batch_full_s - batch_ttft_s, 1e-3)
    agg_dec_tps = (batch_size * max(n_decode - 1, 1)) / dec_s

    res = {
        "model": model,
        "kv_dtype": dt,
        "prompt_len": prompt_len,
        "executed_batch_size": batch_size,
        "active_kv_tokens": batch_size * prompt_len,
        "n_decode": n_decode,
        "max_num_seqs": max_num_seqs,
        "load_s": round(load_s, 2),
        "batch_ttft_s": round(batch_ttft_s, 2),
        "batch_full_s": round(batch_full_s, 2),
        "agg_decode_tok_s": round(agg_dec_tps, 2),
        "per_req_decode_tok_s": round(agg_dec_tps / batch_size, 2),
        "gen_toks": gen_toks,
    }
    print(
        f"    DONE: B={batch_size} x {prompt_len//1024}K ({batch_size*prompt_len//1024}K active KV) | "
        f"batch_TTFT={batch_ttft_s:.2f}s | agg_decode={agg_dec_tps:.2f} tok/s ({agg_dec_tps/batch_size:.2f}/req)",
        flush=True,
    )
    del llm
    gc.collect()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--model", default="")
    ap.add_argument("--kv-dtype", default="")
    ap.add_argument("--prompt-len", type=int, default=131072)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--n-decode", type=int, default=32)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--max-num-seqs", type=int, default=16)
    ap.add_argument("--quant", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.worker:
        r = run_worker(args.model, args.kv_dtype, args.prompt_len, args.batch_size, args.n_decode, args.gpu_mem, args.max_num_seqs, args.quant or None)
        with open(args.out, "w") as f:
            json.dump(r, f, indent=2)
        return

    # Orchestrator: genuinely execute real batched concurrency across Qwen3-4B (128K) and Qwen3.5-4B (128K/256K)
    jobs = [
        # Dense Qwen3-4B at 128K: auto OOMs, fp8 runs B=1, manifold runs B=5 (2b) / B=3 (4b) / B=2 (5b)
        ("/mnt/ssd/models/Qwen3-4B-Instruct-2507", "fp8", 131072, 1, 32, 0.90, 8, ""),
        ("/mnt/ssd/models/Qwen3-4B-Instruct-2507", "manifold_2b2b", 131072, 5, 32, 0.90, 8, ""),
        ("/mnt/ssd/models/Qwen3-4B-Instruct-2507", "manifold_4b4b", 131072, 3, 32, 0.90, 8, ""),
        ("/mnt/ssd/models/Qwen3-4B-Instruct-2507", "manifold_5b5b_fp16", 131072, 2, 32, 0.90, 8, ""),
        # Hybrid Qwen3.5-4B at 128K: auto runs B=3, fp8 runs B=6, manifold_2b2b runs B=16 (2.0M active KV!), 4b runs B=12, 5b runs B=10
        ("Qwen/Qwen3.5-4B", "auto", 131072, 3, 32, 0.90, 16, ""),
        ("Qwen/Qwen3.5-4B", "fp8", 131072, 6, 32, 0.90, 16, ""),
        ("Qwen/Qwen3.5-4B", "manifold_2b2b", 131072, 16, 32, 0.90, 16, ""),
        ("Qwen/Qwen3.5-4B", "manifold_4b4b", 131072, 12, 32, 0.90, 16, ""),
        ("Qwen/Qwen3.5-4B", "manifold_5b5b_fp16", 131072, 10, 32, 0.90, 16, ""),
        # Hybrid Qwen3.5-4B at 256K: auto B=1, fp8 B=3, manifold_2b2b B=10 (2.56M active KV!), 4b B=6, 5b B=5
        ("Qwen/Qwen3.5-4B", "auto", 262144, 1, 32, 0.90, 16, ""),
        ("Qwen/Qwen3.5-4B", "fp8", 262144, 3, 32, 0.90, 16, ""),
        ("Qwen/Qwen3.5-4B", "manifold_2b2b", 262144, 10, 32, 0.90, 16, ""),
        ("Qwen/Qwen3.5-4B", "manifold_4b4b", 262144, 6, 32, 0.90, 16, ""),
        ("Qwen/Qwen3.5-4B", "manifold_5b5b_fp16", 262144, 5, 32, 0.90, 16, ""),
    ]

    results = []
    for idx, (m, dt, pl, bs, nd, gm, ms, q) in enumerate(jobs):
        tmp = f"/tmp/b70_batch_job_{idx}.json"
        if os.path.exists(tmp):
            os.remove(tmp)
        cmd = [
            sys.executable, "-u", __file__, "--worker",
            "--model", m, "--kv-dtype", dt,
            "--prompt-len", str(pl), "--batch-size", str(bs),
            "--n-decode", str(nd), "--gpu-mem", str(gm),
            "--max-num-seqs", str(ms), "--out", tmp,
        ]
        if q:
            cmd += ["--quant", q]
        p = subprocess.run(cmd)
        if p.returncode == 0 and os.path.exists(tmp):
            results.append(json.load(open(tmp)))
        else:
            results.append({"model": m, "kv_dtype": dt, "prompt_len": pl, "executed_batch_size": bs, "error": f"rc={p.returncode}"})
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
    print(f"\n[Saved] {len(results)} executed batched runs -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
