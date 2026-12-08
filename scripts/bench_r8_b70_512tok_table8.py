#!/usr/bin/env python3
"""Round 8 B70 Table 8 Realistic 512-Token Wall-Clock Benchmark (subprocess-isolated per row).

Measures REAL executed simultaneous multi-request 128K serving in ONE single-pass
engine.step() loop (zero duplicate 128K prefills, zero prefix-cache sharing, zero
Level Zero cross-engine VRAM retention) at BOTH:
  - 32 decode tokens/req (short QA / routing)
  - 512 decode tokens/req (realistic long-form / CoT generation)
and records exact TTFT, 32-tok wall clock, 512-tok wall clock, and aggregate tok/s.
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


def run_worker(
    model: str,
    kv_dtype: str,
    batch_b: int,
    max_seqs: int,
    ctx_len: int = 131072,
    n_decode: int = 512,
    gpu_mem: float = 0.90,
) -> dict:
    import torch
    from vllm import LLM, SamplingParams

    print(
        f"\n>>> [R8 B70 128K 512tok] {os.path.basename(model)} | kv={kv_dtype} | B={batch_b} x {ctx_len//1024}K",
        flush=True,
    )
    t_load0 = time.time()
    llm = LLM(
        model=model,
        dtype="bfloat16",
        kv_cache_dtype=kv_dtype,
        gpu_memory_utilization=gpu_mem,
        max_model_len=ctx_len + n_decode + 128,
        max_num_seqs=max_seqs,
        max_num_batched_tokens=4096,
        enforce_eager=False,
        enable_prefix_caching=False,
        trust_remote_code=True,
    )
    load_s = time.time() - t_load0

    # Warmup tiny
    _ = llm.generate(
        [{"prompt_token_ids": [100] * 128}],
        SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True),
        use_tqdm=False,
    )

    # Distinct non-prefix-shared prompts so every request physically occupies full L tokens of KV
    engine = llm.llm_engine
    sp = SamplingParams(temperature=0.0, max_tokens=n_decode, ignore_eos=True)
    req_ids = [f"r8_{b}" for b in range(batch_b)]
    t_start = time.perf_counter()
    for b, rid in enumerate(req_ids):
        p_ids = [(1000 + b * 97 + i * 13) % 30000 + 100 for i in range(ctx_len)]
        engine.add_request(rid, {"prompt_token_ids": p_ids}, sp)

    counts = {rid: 0 for rid in req_ids}
    t_ttft = None
    toks_at_ttft: dict[str, int] = {}
    t_32 = None
    toks_at_32: dict[str, int] = {}
    while engine.has_unfinished_requests():
        for ro in engine.step():
            if ro.request_id in counts and ro.outputs:
                counts[ro.request_id] = len(ro.outputs[0].token_ids)
        if t_ttft is None and all(v >= 1 for v in counts.values()):
            t_ttft = time.perf_counter()
            toks_at_ttft = dict(counts)
            print(f"    [TTFT] {t_ttft - t_start:.2f}s ({(t_ttft - t_start)/batch_b:.2f}s/req)", flush=True)
        if t_32 is None and all(v >= 32 for v in counts.values()):
            t_32 = time.perf_counter()
            toks_at_32 = dict(counts)
            gen32 = sum(max(0, toks_at_32[r] - toks_at_ttft.get(r, 0)) for r in req_ids)
            tps32 = gen32 / max(t_32 - t_ttft, 1e-4)
            print(f"    [32tok] full={t_32 - t_start:.2f}s | dec={t_32 - t_ttft:.2f}s | agg={tps32:.2f} tok/s", flush=True)
    t_end = time.perf_counter()

    ttft_s = (t_ttft - t_start) if t_ttft is not None else (t_end - t_start)
    full_32_s = (t_32 - t_start) if t_32 is not None else (t_end - t_start)
    full_512_s = t_end - t_start
    gen32 = sum(max(0, toks_at_32.get(r, 0) - toks_at_ttft.get(r, 0)) for r in req_ids)
    gen512 = sum(max(0, counts[r] - toks_at_ttft.get(r, 0)) for r in req_ids)
    dec32_s = max(full_32_s - ttft_s, 1e-4)
    dec512_s = max(full_512_s - ttft_s, 1e-4)
    tps32 = gen32 / dec32_s
    tps512 = gen512 / dec512_s

    row = {
        "model": os.path.basename(model),
        "kv_dtype": kv_dtype,
        "B": batch_b,
        "ctx_len": ctx_len,
        "load_s": round(load_s, 2),
        "ttft_batch_s": round(ttft_s, 2),
        "ttft_per_req_s": round(ttft_s / batch_b, 2),
        "full_32_s": round(full_32_s, 2),
        "dec_32_s": round(dec32_s, 2),
        "dec_32_tok_s": round(tps32, 2),
        "full_512_s": round(full_512_s, 2),
        "dec_512_s": round(dec512_s, 2),
        "dec_512_tok_s": round(tps512, 2),
        "gen_512_toks": gen512,
    }
    print(
        f"    [512tok] full={full_512_s:.2f}s | dec={dec512_s:.2f}s | agg={tps512:.2f} tok/s ({tps512/batch_b:.2f}/req)",
        flush=True,
    )
    try:
        llm.llm_engine.engine_core.shutdown()
    except Exception:
        pass
    del llm
    gc.collect()
    if torch.xpu.is_available():
        torch.xpu.empty_cache()
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--model", default="")
    ap.add_argument("--kv-dtype", default="")
    ap.add_argument("--batch-b", type=int, default=1)
    ap.add_argument("--max-seqs", type=int, default=8)
    ap.add_argument("--ctx-len", type=int, default=131072)
    ap.add_argument("--n-decode", type=int, default=512)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--out", default="/home/dario/manifold-kv/results/r8_vllm_batched_table8_512tok_b70.json")
    args = ap.parse_args()

    if args.worker:
        row = run_worker(
            args.model, args.kv_dtype, args.batch_b, args.max_seqs,
            ctx_len=args.ctx_len, n_decode=args.n_decode, gpu_mem=args.gpu_mem,
        )
        with open(args.out, "w") as f:
            json.dump(row, f, indent=2)
        return

    results = json.load(open(args.out)) if os.path.exists(args.out) else []
    done = {(r["model"], r["kv_dtype"], r["B"]) for r in results if "error" not in r}

    q3 = "/mnt/ssd/models/Qwen3-4B-Instruct-2507"
    q35 = "Qwen/Qwen3.5-4B"
    plan = [
        # Dense Qwen3-4B (36 layers)
        (q3, "fp8", 1, 8),
        (q3, "manifold_5b5b_fp16", 2, 8),
        (q3, "manifold_4b4b", 3, 8),
        (q3, "manifold_2b2b", 5, 8),
        # Hybrid Qwen3.5-4B (8 global layers + 24 GDN)
        (q35, "auto", 3, 16),
        (q35, "fp8", 6, 16),
        (q35, "manifold_5b5b_fp16", 10, 16),
        (q35, "manifold_4b4b", 12, 16),
        (q35, "manifold_2b2b", 16, 16),
    ]
    for idx, (model, dt, b, ms) in enumerate(plan):
        key = (os.path.basename(model), dt, b)
        if key in done:
            print(f"[Skip] {key}", flush=True)
            continue
        tmp = f"/tmp/r8_b70_512tok_{idx}.json"
        if os.path.exists(tmp):
            os.remove(tmp)
        cmd = [
            sys.executable, "-u", __file__, "--worker",
            "--model", model, "--kv-dtype", dt,
            "--batch-b", str(b), "--max-seqs", str(ms),
            "--ctx-len", str(args.ctx_len), "--n-decode", str(args.n_decode),
            "--gpu-mem", str(args.gpu_mem), "--out", tmp,
        ]
        p = subprocess.run(cmd)
        if p.returncode == 0 and os.path.exists(tmp):
            results.append(json.load(open(tmp)))
        else:
            results.append({"model": os.path.basename(model), "kv_dtype": dt, "B": b, "error": f"rc={p.returncode}"})
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
    print(f"\n[Saved] {len(results)} rows -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
