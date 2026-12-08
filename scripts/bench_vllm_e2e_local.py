#!/usr/bin/env python3
"""bench_vllm_e2e_local.py — Real end-to-end vLLM v1 inference test on local hardware (B70 XPU / RTX CUDA).

Run one --kv-cache-dtype per invocation so GPU memory is cleanly released between modes.
Must be invoked as a real file (not stdin) for vLLM v1 multiprocessing spawn.
"""
from __future__ import annotations

import argparse
import json
import os
import time


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/mnt/ssd/b70-prep/b70w4-orca-gptq")
    ap.add_argument("--kv-cache-dtype", default="manifold_5b5b_fp16")
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--gpu-mem-util", type=float, default=0.85)
    ap.add_argument("--out", default="/home/dario/manifold-kv/results/vllm_e2e_b70.json")
    args = ap.parse_args()

    import torch
    from vllm import LLM, SamplingParams
    from vllm.platforms import current_platform

    print(
        f"=== vLLM E2E: model={args.model} | kv_cache_dtype={args.kv_cache_dtype} | "
        f"platform={current_platform.device_name} ===",
        flush=True,
    )

    t0 = time.perf_counter()
    llm = LLM(
        model=args.model,
        kv_cache_dtype=args.kv_cache_dtype,
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem_util,
        enforce_eager=True,
        trust_remote_code=True,
        max_num_seqs=4,
    )
    load_s = time.perf_counter() - t0

    # Build a ~2K-token needle-in-a-haystack prompt + 2 short prompts
    filler = (
        "The European Space Agency coordinates Earth observation satellites "
        "monitoring ocean currents, atmospheric chemistry, and polar ice sheets. "
    ) * 45
    needle = "The secret verification passkey for Project Manifold is 7492-DELTA-881. "
    niah_prompt = (
        f"Read the following document carefully and answer the question at the end.\n\n"
        f"{filler}\n{needle}\n{filler}\n\n"
        f"Question: What is the exact secret verification passkey for Project Manifold?\nAnswer:"
    )
    prompts = [
        niah_prompt,
        "Explain in two concise sentences why Hadamard rotation helps low-bit KV cache quantization.",
        "Write a Python one-liner to compute the dot product of two lists a and b:",
    ]

    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    t1 = time.perf_counter()
    outputs = llm.generate(prompts, sp)
    gen_s = time.perf_counter() - t1

    total_gen_toks = sum(len(o.outputs[0].token_ids) for o in outputs)
    niah_text = outputs[0].outputs[0].text.strip()
    niah_pass = "7492-DELTA-881" in niah_text

    entry = {
        "model": args.model,
        "kv_cache_dtype": args.kv_cache_dtype,
        "platform": current_platform.device_name,
        "load_s": round(load_s, 2),
        "gen_s": round(gen_s, 2),
        "total_gen_toks": total_gen_toks,
        "tok_per_s": round(total_gen_toks / max(gen_s, 1e-6), 2),
        "niah_pass": niah_pass,
        "outputs": [o.outputs[0].text.strip() for o in outputs],
    }

    print(
        f"[DONE] kv_cache_dtype={args.kv_cache_dtype} | load={load_s:.1f}s | "
        f"gen={gen_s:.2f}s ({entry['tok_per_s']:.1f} tok/s) | NIAH_PASS={niah_pass}",
        flush=True,
    )
    for i, txt in enumerate(entry["outputs"]):
        print(f"  Prompt {i}: {txt[:160]!r}", flush=True)

    # Merge into JSON file
    data = {}
    if os.path.exists(args.out):
        try:
            data = json.load(open(args.out))
        except Exception:
            data = {}
    data[args.kv_cache_dtype] = entry
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
