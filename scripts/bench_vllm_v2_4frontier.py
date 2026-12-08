#!/usr/bin/env python3
"""End-to-end in-tree vLLM v1 benchmark for ManifoldKV-v2 across the 4 2026 frontier models:
  1. LiquidAI/LFM3-1.7B        (D=128, conv + SWA + 6 QK-norm global)
  2. Qwen/Qwen3.5-4B           (D=256, 24 Gated-DeltaNet + 8 QK-norm global)
  3. thinkingmachines/Inkling-2-Mini (D=128, 40 SWA + 8 global looped MoE)
  4. Qwen/Qwen3.8-27B-FP8      (D=256, 48 Gated-DeltaNet + 16 QK-norm global)

Measures real vLLM KV-cache capacity (blocks & max tokens), end-to-end throughput (tok/s),
and output fidelity across auto (BF16), manifold_2b2b, manifold_4b4b, and manifold_5b5b_fp16.
"""
import argparse
import gc
import json
import os
import sys
import time
import torch

os.environ.setdefault("VLLM_TARGET_DEVICE", "xpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

PROMPTS = [
    "Explain in three clear sentences why Hadamard rotation reduces scalar quantization error for heavy-tailed vectors:",
    "Write a concise Python function `binary_search(arr, target)` that returns the index of target or -1:\n```python\n",
    "What is the capital of Japan, and what are two major rivers that flow through the country? Answer concisely:",
    "Solve step by step: If a train travels 180 km in 2.5 hours, what is its average speed in km/h?",
]

MODELS = {
    "lfm3": {
        "id": "LiquidAI/LFM3-1.7B",
        "max_model_len": 8192,
        "gpu_mem": 0.42,
        "extra": {"trust_remote_code": True, "dtype": "bfloat16", "max_num_seqs": 8, "enable_prefix_caching": False},
    },
    "qwen35": {
        "id": "Qwen/Qwen3.5-4B",
        "max_model_len": 8192,
        "gpu_mem": 0.42,
        "extra": {"trust_remote_code": True, "dtype": "bfloat16", "max_num_seqs": 8, "enable_prefix_caching": False},
    },
    "inkling2": {
        "id": "/mnt/ssd/inkling2-workspace/Inkling-2-Mini",
        "max_model_len": 4096,
        "gpu_mem": 0.85,
        "extra": {"trust_remote_code": True, "dtype": "bfloat16", "max_num_seqs": 8, "enable_prefix_caching": False},
    },
    "qwen38": {
        "id": "/mnt/ssd/b70-prep/b70w4-orca-gptq",
        "max_model_len": 8192,
        "gpu_mem": 0.85,
        "extra": {"trust_remote_code": True, "dtype": "bfloat16", "max_num_seqs": 8, "enable_prefix_caching": False},
    },
}


def run_one(model_key: str, kv_dtype: str, max_tokens: int = 128):
    from vllm import LLM, SamplingParams

    cfg = MODELS[model_key]
    print(f"\n>>> [{model_key}] {cfg['id']} | kv_cache_dtype={kv_dtype}", flush=True)
    t0 = time.time()
    llm = LLM(
        model=cfg["id"],
        kv_cache_dtype=kv_dtype,
        max_model_len=cfg["max_model_len"],
        gpu_memory_utilization=cfg["gpu_mem"],
        enforce_eager=True,
        **cfg["extra"],
    )
    load_s = time.time() - t0

    # Extract actual allocated KV cache block count if accessible
    num_gpu_blocks = None
    try:
        cache_cfg = llm.llm_engine.vllm_config.cache_config
        num_gpu_blocks = getattr(cache_cfg, "num_gpu_blocks", None)
    except Exception:
        pass

    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    # Warmup
    _ = llm.generate(PROMPTS[:1], sp, use_tqdm=False)
    # Timed batch
    t1 = time.time()
    outs = llm.generate(PROMPTS, sp, use_tqdm=False)
    gen_s = time.time() - t1

    tot_out_toks = sum(len(o.outputs[0].token_ids) for o in outs)
    tot_in_toks = sum(len(o.prompt_token_ids) for o in outs)
    tok_s = tot_out_toks / max(gen_s, 1e-6)
    samples = [o.outputs[0].text.strip()[:160] for o in outs]

    print(
        f"    load={load_s:.1f}s | gen={gen_s:.2f}s | out_toks={tot_out_toks} "
        f"| {tok_s:.1f} tok/s | gpu_blocks={num_gpu_blocks}",
        flush=True,
    )
    print(f"    sample[0]: {samples[0][:110]!r}", flush=True)

    del llm
    gc.collect()
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model": cfg["id"],
        "kv_cache_dtype": kv_dtype,
        "load_s": load_s,
        "gen_s": gen_s,
        "in_toks": tot_in_toks,
        "out_toks": tot_out_toks,
        "tok_s": tok_s,
        "num_gpu_blocks": num_gpu_blocks,
        "samples": samples,
    }


def main():
    import subprocess

    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["lfm3", "qwen35", "inkling2", "qwen38"])
    ap.add_argument("--dtypes", nargs="+", default=["auto", "manifold_2b2b", "manifold_4b4b", "manifold_5b5b_fp16"])
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--out", default="/home/dario/manifold-kv/results/vllm_v2_4frontier_b70.json")
    ap.add_argument("--single", nargs=2, default=None, help="Internal: run single (model, dtype)")
    args = ap.parse_args()

    if args.single is not None:
        mk, dt = args.single
        res = run_one(mk, dt, max_tokens=args.max_tokens)
        print("__JSON_RESULT__" + json.dumps(res), flush=True)
        return

    all_res = {}
    if os.path.exists(args.out):
        try:
            all_res = json.load(open(args.out))
        except Exception:
            all_res = {}

    for mk in args.models:
        all_res.setdefault(mk, {})
        for dt in args.dtypes:
            cmd = [sys.executable, __file__, "--single", mk, dt, "--max-tokens", str(args.max_tokens)]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            parsed = None
            for line in proc.stdout.splitlines():
                if line.startswith("__JSON_RESULT__"):
                    parsed = json.loads(line[len("__JSON_RESULT__"):])
                elif line.strip().startswith((">>>", "    load=", "    sample[0]:")):
                    print(line, flush=True)
            if parsed is None:
                err_tail = (proc.stderr or proc.stdout)[-400:].strip()
                print(f"  [ERROR] {mk} {dt}: {err_tail}", flush=True)
                parsed = {"error": err_tail}
            all_res[mk][dt] = parsed
            with open(args.out, "w") as f:
                json.dump(all_res, f, indent=2)
    print(f"\nSaved {args.out}", flush=True)


if __name__ == "__main__":
    main()
