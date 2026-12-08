#!/usr/bin/env python3
"""End-to-end vLLM v1 CUDA serving throughput benchmark on NVIDIA RTX 3060 (12 GB).

Compares native FlashAttention-2 BF16 (auto), FP8, KIVI-2b2b, and ManifoldKV-v2
(2b/4b/5b) on dense Qwen2.5-1.5B-Instruct (28 GQA layers, Hq=12, Hk=2, D=128)
across single-stream and batched long-context decode (up to B=32 x 16K = 524K KV tokens).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
import torch

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("HF_HUB_OFFLINE", "1")


def run_one(model_path: str, dt: str, n_decode: int = 64, gpu_mem: float = 0.78, only_regimes: list[str] | None = None) -> dict:
    import vllm
    from vllm import LLM, SamplingParams

    print(f"\n>>> [CUDA-RTX3060] model={model_path} | kv={dt} | n_decode={n_decode}", flush=True)
    t0 = time.time()
    llm = LLM(
        model=model_path,
        kv_cache_dtype=dt,
        dtype="bfloat16",
        max_model_len=32768,
        gpu_memory_utilization=gpu_mem,
        enforce_eager=False,
        trust_remote_code=True,
        max_num_seqs=32,
        enable_prefix_caching=False,
    )
    load_s = time.time() - t0
    cache_cfg = llm.llm_engine.vllm_config.cache_config
    num_blocks = int(cache_cfg.num_gpu_blocks)
    block_size = int(cache_cfg.block_size)
    max_kv_toks = num_blocks * block_size
    print(f"    LOADED in {load_s:.1f}s | KV={num_blocks}x{block_size}={max_kv_toks:,} toks", flush=True)

    tok = llm.get_tokenizer()
    filler = tok.encode(
        "The European Space Agency coordinates Earth observation satellites monitoring ocean currents, "
        "atmospheric chemistry, and polar ice sheets across global orbital tracks. ",
        add_special_tokens=False,
    )
    full_ids = (filler * (32768 // len(filler) + 2))[:32768]

    # Warmup
    _ = llm.generate(
        [{"prompt_token_ids": full_ids[:256]}],
        SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True),
        use_tqdm=False,
    )

    # Regimes: (label, batch_size, prompt_len)
    regimes = [
        ("B1_L16K", 1, 16384),
        ("B8_L8K", 8, 8192),
        ("B8_L16K", 8, 16384),
        ("B16_L16K", 16, 16384),
        ("B32_L16K", 32, 16384),
    ]
    if only_regimes:
        regimes = [r for r in regimes if r[0] in only_regimes]
    results = {}
    for label, B, L in regimes:
        need_toks = B * (L + n_decode + block_size)
        if need_toks > max_kv_toks:
            results[label] = {"oom": True, "batch": B, "prompt_len": L, "need_toks": need_toks}
            print(f"    {label:10s}: OOM (need ~{need_toks:,} > max_kv={max_kv_toks:,})", flush=True)
            continue
        engine = llm.llm_engine
        sp = SamplingParams(temperature=0.0, max_tokens=n_decode, ignore_eos=True)
        req_ids = [f"{label}_{i}" for i in range(B)]
        # Slightly stagger first token so prefix caching (even if enabled) never collapses
        t_start = time.perf_counter()
        for i, rid in enumerate(req_ids):
            p_ids = [full_ids[(i * 7) % len(filler)]] + full_ids[1:L]
            engine.add_request(rid, {"prompt_token_ids": p_ids}, sp)

        # Measure pure decode window: from the step when ALL B requests have generated >= 1 token
        # until all B requests finish!
        seen_first = set()
        t_dec_start = None
        toks_at_dec_start: dict[str, int] = {}
        final_toks: dict[str, int] = {rid: 0 for rid in req_ids}
        while engine.has_unfinished_requests():
            for ro in engine.step():
                if ro.request_id in final_toks and ro.outputs:
                    n_cur = len(ro.outputs[0].token_ids)
                    final_toks[ro.request_id] = n_cur
                    if n_cur >= 1:
                        seen_first.add(ro.request_id)
            if t_dec_start is None and len(seen_first) == B:
                t_dec_start = time.perf_counter()
                toks_at_dec_start = dict(final_toks)
        t_end = time.perf_counter()
        ttft_s = (t_dec_start - t_start) if t_dec_start is not None else (t_end - t_start)
        dec_s = max(1e-4, t_end - (t_dec_start if t_dec_start is not None else t_start))
        gen_in_window = sum(max(0, final_toks[r] - toks_at_dec_start.get(r, 0)) for r in req_ids)
        agg_tok_s = gen_in_window / dec_s
        per_req_tok_s = agg_tok_s / B
        results[label] = {
            "batch": B,
            "prompt_len": L,
            "n_decode": n_decode,
            "ttft_s": round(ttft_s, 3),
            "decode_s": round(dec_s, 3),
            "gen_tokens_in_window": gen_in_window,
            "agg_decode_tok_s": round(agg_tok_s, 2),
            "per_req_decode_tok_s": round(per_req_tok_s, 2),
        }
        print(
            f"    {label:10s}: TTFT={ttft_s:6.2f}s | dec={dec_s:6.2f}s | agg={agg_tok_s:7.1f} tok/s ({per_req_tok_s:5.1f}/req)",
            flush=True,
        )

    try:
        llm.llm_engine.engine_core.shutdown()
    except Exception:
        pass
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "vllm_file": vllm.__file__,
        "device": torch.cuda.get_device_name(0),
        "model": model_path,
        "kv_cache_dtype": dt,
        "gpu_memory_utilization": gpu_mem,
        "num_gpu_blocks": num_blocks,
        "block_size": block_size,
        "max_kv_tokens": max_kv_toks,
        "load_s": round(load_s, 2),
        "regimes": results,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/mnt/ssd/models/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--dtypes", nargs="+", default=["auto", "fp8", "kivi_2b2b", "manifold_2b2b", "manifold_4b4b", "manifold_5b5b_fp16"])
    ap.add_argument("--n-decode", type=int, default=64)
    ap.add_argument("--gpu-mem", type=float, default=0.78)
    ap.add_argument("--out", default="/home/dario/manifold-kv/results/vllm_cuda_rtx3060_serving.json")
    ap.add_argument("--regimes", nargs="+", default=None)
    ap.add_argument("--single", default=None)
    args = ap.parse_args()

    if args.single is not None:
        res = run_one(args.model, args.single, n_decode=args.n_decode, gpu_mem=args.gpu_mem, only_regimes=args.regimes)
        print("__JSON_RESULT__" + json.dumps(res), flush=True)
        return

    all_res = json.load(open(args.out)) if os.path.exists(args.out) else {"runs": {}}
    for dt in args.dtypes:
        cmd = [
            sys.executable, "-u", __file__,
            "--model", args.model, "--single", dt,
            "--n-decode", str(args.n_decode), "--gpu-mem", str(args.gpu_mem),
        ]
        if args.regimes:
            cmd += ["--regimes"] + args.regimes
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        parsed = None
        tail = []
        assert proc.stdout is not None
        for line in proc.stdout:
            s = line.rstrip("\n")
            tail.append(s)
            if len(tail) > 40:
                tail.pop(0)
            if s.startswith("__JSON_RESULT__"):
                parsed = json.loads(s[len("__JSON_RESULT__"):])
            elif s.strip().startswith((">>>", "LOADED", "B1_", "B8_", "B16_", "B32_")):
                print(s, flush=True)
        proc.wait()
        if parsed is None:
            parsed = {"error": "\n".join(tail[-10:])[:500]}
            print(f"    [ERR] {dt}: {parsed['error'][:200]}", flush=True)
        all_res["runs"][dt] = parsed
        with open(args.out, "w") as f:
            json.dump(all_res, f, indent=2)
    print(f"\nSaved {args.out}", flush=True)


if __name__ == "__main__":
    main()
