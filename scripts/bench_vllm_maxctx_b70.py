#!/usr/bin/env python3
"""True production steady-state Pareto benchmark across context-length tiers (8K -> 32K -> 128K -> 256K)
on Intel Arc Pro B70 XPU with XPU graphs enabled (enforce_eager=False) and 256 output tokens per tier.

Maps exact (context_len, kv_cache_dtype) -> (max_kv_tokens, max_256k_seqs, TTFT, pure steady-state decode tok/s)
in a SINGLE model load per dtype using vLLM v1's exact per-request timing metrics (no double prefill!).
"""
import argparse
import gc
import json
import os
import subprocess
import sys
import time
import torch

os.environ.setdefault("VLLM_TARGET_DEVICE", "xpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("VLLM_XPU_ENABLE_XPU_GRAPH", "1")

TIERS = [8192, 32768, 131072, 256000]

MODELS = {
    "lfm3": {
        "id": "LiquidAI/LFM3-1.7B",
        "repo": "/mnt/ssd/inkling2-workspace/vllm-manifold-kv",
        "max_model_len": 262144,
        "gpu_mem": 0.88,
        "tiers": [8192, 32768, 131072, 256000],
    },
    "qwen35": {
        "id": "Qwen/Qwen3.5-4B",
        "repo": "/mnt/ssd/inkling2-workspace/vllm-manifold-kv",
        "max_model_len": 262144,
        "gpu_mem": 0.88,
        "tiers": [8192, 32768, 131072, 256000],
    },
    "qwen38": {
        "id": "/mnt/ssd/b70-prep/b70w4-orca-gptq",
        "repo": "/mnt/ssd/vllm-manifold-kv",
        "max_model_len": 262144,
        "gpu_mem": 0.90,
        "tiers": [8192, 32768, 131072],
    },
    "qwen38_mtp": {
        "id": "/mnt/ssd/b70-prep/b70w4-orca-gptq",
        "repo": "/mnt/ssd/vllm-manifold-kv",
        "max_model_len": 262144,
        "gpu_mem": 0.90,
        "tiers": [8192, 32768, 131072],
        "speculative_config": {"method": "mtp", "num_speculative_tokens": 4},
    },
    "inkling2": {
        "id": "/mnt/ssd/inkling2-workspace/Inkling-2-Mini",
        "repo": "/mnt/ssd/inkling2-workspace/vllm-manifold-kv",
        "max_model_len": 16384,
        "gpu_mem": 0.90,
        "tiers": [2048, 4096, 8192, 16000],
    },
    "inkling2_dspark": {
        "id": "/mnt/ssd/inkling2-workspace/Inkling-2-Mini",
        "repo": "/mnt/ssd/inkling2-workspace/vllm-manifold-kv",
        "max_model_len": 3072,
        "gpu_mem": 0.92,
        "tiers": [2048],
        "speculative_config": {"method": "dspark", "num_speculative_tokens": 7},
    },
}


def run_one(mk: str, dt: str, n_decode: int = 256):
    import vllm
    from vllm import LLM, SamplingParams
    from pathlib import Path

    vllm_file = vllm.__file__
    repo_root = str(Path(vllm_file).resolve().parents[1])
    try:
        git_sha = subprocess.check_output(
            ["git", "-C", repo_root, "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:
        git_sha = "unknown"

    cfg = MODELS[mk]
    print(f"\n>>> [PARETO {mk}] {cfg['id']} | kv={dt} | n_decode={n_decode} | XPU-graphs=ON", flush=True)
    t0 = time.time()
    # Try full 256K first; if KV cache cannot fit 256K (e.g. BF16 on 27B), record the exact max_len it fits!
    max_len = cfg["max_model_len"]
    llm = None
    fallback_note = None
    fallback_ladder = sorted({max_len, 131072, 65536, 32768, 16384, 8192, 4096}, reverse=True)
    fallback_ladder = [x for x in fallback_ladder if x <= max_len]
    for try_len in fallback_ladder:
        try:
            llm_kwargs = dict(
                model=cfg["id"],
                kv_cache_dtype=dt,
                dtype="bfloat16",
                max_model_len=try_len,
                gpu_memory_utilization=cfg["gpu_mem"],
                enforce_eager=False,
                trust_remote_code=True,
                max_num_seqs=2,
                enable_prefix_caching=False,
            )
            if cfg.get("speculative_config"):
                llm_kwargs["speculative_config"] = cfg["speculative_config"]
            llm = LLM(**llm_kwargs)
            if try_len != max_len:
                fallback_note = f"OOM at {max_len}; capped at {try_len}"
            max_len = try_len
            break
        except Exception as e:
            err_s = str(e)
            if try_len == fallback_ladder[-1]:
                raise
            print(f"    [cap] {mk} {dt} cannot fit max_model_len={try_len} ({err_s[:80]}), trying lower...", flush=True)
            gc.collect()
            if hasattr(torch, "xpu") and torch.xpu.is_available():
                torch.xpu.empty_cache()

    load_s = time.time() - t0
    cache_cfg = llm.llm_engine.vllm_config.cache_config
    num_blocks = int(cache_cfg.num_gpu_blocks)
    block_size = int(cache_cfg.block_size)
    max_kv_toks = num_blocks * block_size
    print(
        f"    LOADED in {load_s:.1f}s | max_model_len={max_len} | "
        f"KV={num_blocks}x{block_size}={max_kv_toks:,} toks ({max_kv_toks/262144:.2f}x 256K)",
        flush=True,
    )

    tok = llm.get_tokenizer()
    filler = tok.encode(
        "The European Space Agency coordinates Earth observation satellites monitoring ocean currents, "
        "atmospheric chemistry, and polar ice sheets across global orbital tracks. ",
        add_special_tokens=False,
    )
    max_prompt = max(cfg["tiers"])
    full_ids = (filler * (max_prompt // len(filler) + 2))[:max_prompt]

    # Warmup XPU graph + Triton JIT
    _ = llm.generate(
        [{"prompt_token_ids": full_ids[:512]}],
        SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True),
        use_tqdm=False,
    )

    tier_res = {}
    for L in cfg["tiers"]:
        eff_L = min(L, max_len - n_decode) if L == max_len else L
        if eff_L + n_decode > max_len or eff_L + n_decode > max_kv_toks or eff_L <= 0:
            tier_res[str(L)] = {"oom": True, "reason": f"exceeds max_len={max_len} or max_kv={max_kv_toks}"}
            print(f"    tier {L:6d}: OOM (max_len={max_len}, max_kv={max_kv_toks:,})", flush=True)
            continue
        sp = SamplingParams(temperature=0.0, max_tokens=n_decode, ignore_eos=True)
        # Single-pass step loop for exact TTFT and pure steady-state decode tok/s (zero prefill jitter!)
        req_id = f"tier_{L}"
        engine = llm.llm_engine
        t_start = time.perf_counter()
        engine.add_request(req_id, {"prompt_token_ids": full_ids[:eff_L]}, sp)
        t_first = None
        toks_at_first = 0
        final_toks = 0
        while engine.has_unfinished_requests():
            step_outs = engine.step()
            for ro in step_outs:
                if ro.request_id == req_id and ro.outputs:
                    n_cur = len(ro.outputs[0].token_ids)
                    if n_cur >= 1 and t_first is None:
                        t_first = time.perf_counter()
                        toks_at_first = n_cur
                    final_toks = n_cur
        t_end = time.perf_counter()
        ttft_s = (t_first - t_start) if t_first is not None else (t_end - t_start)
        dec_s = max(1e-4, t_end - (t_first if t_first is not None else t_start))
        tot_s = t_end - t_start
        dec_tok_s = max(1, final_toks - toks_at_first) / dec_s
        tier_res[str(L)] = {
            "prompt_toks": L,
            "n_decode": n_decode,
            "ttft_s": round(ttft_s, 3),
            "decode_s": round(dec_s, 3),
            "tot_s": round(tot_s, 3),
            "decode_tok_s": round(dec_tok_s, 2),
        }
        print(
            f"    tier {L:6d}: TTFT={ttft_s:6.2f}s | decode({n_decode} tok)={dec_s:6.2f}s -> {dec_tok_s:6.1f} tok/s",
            flush=True,
        )

    del llm
    gc.collect()
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.empty_cache()

    return {
        "git_sha": git_sha,
        "vllm_file": vllm_file,
        "model": cfg["id"],
        "kv_cache_dtype": dt,
        "max_model_len": max_len,
        "fallback_note": fallback_note,
        "num_gpu_blocks": num_blocks,
        "block_size": block_size,
        "max_kv_tokens": max_kv_toks,
        "max_256k_seqs": round(max_kv_toks / 262144.0, 2),
        "load_s": round(load_s, 2),
        "tiers": tier_res,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["lfm3", "qwen35", "qwen38"])
    ap.add_argument("--dtypes", nargs="+", default=["auto", "fp8", "turboquant_3bit_nc", "manifold_2b2b", "manifold_4b4b", "manifold_5b5b_fp16"])
    ap.add_argument("--n-decode", type=int, default=256)
    ap.add_argument("--out", default="/home/dario/manifold-kv/results/vllm_pareto_256k_b70.json")
    ap.add_argument("--single", nargs=2, default=None)
    args = ap.parse_args()

    if args.single is not None:
        mk, dt = args.single
        res = run_one(mk, dt, n_decode=args.n_decode)
        print("__JSON_RESULT__" + json.dumps(res), flush=True)
        return

    all_res = json.load(open(args.out)) if os.path.exists(args.out) else {}
    for mk in args.models:
        all_res.setdefault(mk, {})
        env = os.environ.copy()
        env["PYTHONPATH"] = MODELS[mk]["repo"]
        for dt in args.dtypes:
            cmd = [sys.executable, "-u", __file__, "--single", mk, dt, "--n-decode", str(args.n_decode)]
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, bufsize=1)
            parsed = None
            tail_lines = []
            assert proc.stdout is not None
            for line in proc.stdout:
                s = line.rstrip("\n")
                tail_lines.append(s)
                if len(tail_lines) > 40:
                    tail_lines.pop(0)
                if s.startswith("__JSON_RESULT__"):
                    parsed = json.loads(s[len("__JSON_RESULT__"):])
                elif s.strip().startswith((">>>", "LOADED", "tier", "[cap]")):
                    print(s, flush=True)
            proc.wait()
            if parsed is None:
                err_lines = [l for l in tail_lines if any(k in l for k in ("ValueError", "OutOfMemory", "RuntimeError", "Not enough", "memory"))]
                err = err_lines[-1] if err_lines else "\n".join(tail_lines[-5:])
                print(f"  [OOM/ERR] {mk} {dt}: {err[:140]}", flush=True)
                parsed = {"error": err[:300]}
            all_res[mk][dt] = parsed
            with open(args.out, "w") as f:
                json.dump(all_res, f, indent=2)
    print(f"\nSaved {args.out}", flush=True)


if __name__ == "__main__":
    main()
