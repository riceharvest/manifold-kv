#!/usr/bin/env python3
"""End-to-end vLLM serving benchmark for the upgraded full ManifoldKV-v2 backend
(planar 64-token DC sub-blocks, sign-bit gate, exact s*, fused post-RoPE CS, exact sinks,
register-only LUT Triton split-K decode) on Intel Arc Pro B70 XPU.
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

MODELS = {
    "lfm3": {
        "id": "LiquidAI/LFM3-1.7B",
        "max_model_len": 262144,
        "gpu_mem": 0.88,
        "tiers": [32768, 131072, 256000],
    },
    "qwen35": {
        "id": "Qwen/Qwen3.5-4B",
        "max_model_len": 262144,
        "gpu_mem": 0.88,
        "max_num_seqs": 16,
        "tiers": [32768, 131072, 256000],
    },
    "qwen3_4b": {
        "id": "/mnt/ssd/models/Qwen3-4B-Instruct-2507",
        "max_model_len": 131072,
        "gpu_mem": 0.88,
        "max_num_seqs": 8,
        "tiers": [32768, 128000],
    },
    "qwen38": {
        "id": "/mnt/ssd/b70-prep/b70w4-orca-gptq",
        "max_model_len": 131072,
        "gpu_mem": 0.90,
        "max_num_seqs": 8,
        "tiers": [32768, 128000],
    },
}


def run_one(mk: str, dt: str, n_decode: int = 128):
    import vllm
    from vllm import LLM, SamplingParams
    from pathlib import Path

    vllm_file = vllm.__file__
    cfg = MODELS[mk]
    print(f"\n>>> [V2-SERVING {mk}] {cfg['id']} | kv={dt} | n_decode={n_decode}", flush=True)
    t0 = time.time()
    max_len = cfg["max_model_len"]
    llm = None
    fallback_note = None
    for try_len in sorted({max_len, 131072, 65536, 32768}, reverse=True):
        if try_len > max_len:
            continue
        try:
            llm = LLM(
                model=cfg["id"],
                kv_cache_dtype=dt,
                dtype="bfloat16",
                max_model_len=try_len,
                gpu_memory_utilization=cfg["gpu_mem"],
                enforce_eager=False,
                trust_remote_code=True,
                max_num_seqs=cfg.get("max_num_seqs", 8),
                enable_prefix_caching=False,
            )
            if try_len != max_len:
                fallback_note = f"OOM at {max_len}; capped at {try_len}"
            max_len = try_len
            break
        except Exception as e:
            if try_len == 32768:
                raise
            print(f"    [cap] {mk} {dt} cannot fit max_model_len={try_len}: {str(e)[:80]}", flush=True)
            gc.collect()
            if hasattr(torch, "xpu") and torch.xpu.is_available():
                torch.xpu.empty_cache()

    load_s = time.time() - t0
    cache_cfg = llm.llm_engine.vllm_config.cache_config
    num_blocks = int(cache_cfg.num_gpu_blocks)
    block_size = int(cache_cfg.block_size)
    max_kv_toks = num_blocks * block_size
    vllm_kv_toks = getattr(cache_cfg, "kv_cache_size_tokens", None)
    vllm_max_conc = getattr(cache_cfg, "kv_cache_max_concurrency", None)
    import math as _math
    attn_blks_max = _math.ceil(max_len / block_size)
    if vllm_max_conc is not None and vllm_max_conc > 0:
        blks_per_req_max = round(num_blocks / float(vllm_max_conc))
        state_pages_per_req = max(0, blks_per_req_max - attn_blks_max)
    else:
        state_pages_per_req = 0
    true_conc = {}
    for _lbl, _ctx in (("32k", 32768), ("128k", 131072), ("256k", 262144)):
        _req_blks = state_pages_per_req + _math.ceil(_ctx / block_size)
        true_conc[_lbl] = {
            "blocks_per_req": _req_blks,
            "concurrency": round(num_blocks / _req_blks, 2),
            "max_reqs": num_blocks // _req_blks,
        }
    print(
        f"    LOADED in {load_s:.1f}s | max_len={max_len} | KV={num_blocks}x{block_size}={max_kv_toks:,} toks"
        f" | state_pages/req={state_pages_per_req} | vllm_conc@{max_len}={vllm_max_conc}",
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

    # Warmup
    _ = llm.generate(
        [{"prompt_token_ids": full_ids[:512]}],
        SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True),
        use_tqdm=False,
    )

    tier_res = {}
    for L in cfg["tiers"]:
        eff_L = min(L, max_len - n_decode) if L == max_len else L
        if eff_L + n_decode > max_len or eff_L + n_decode > max_kv_toks or eff_L <= 0:
            tier_res[str(L)] = {"oom": True}
            print(f"    tier {L:6d}: OOM (max_kv={max_kv_toks:,})", flush=True)
            continue
        sp = SamplingParams(temperature=0.0, max_tokens=n_decode, ignore_eos=True)
        req_id = f"tier_{L}"
        engine = llm.llm_engine
        t_start = time.perf_counter()
        engine.add_request(req_id, {"prompt_token_ids": full_ids[:eff_L]}, sp)
        t_first = None
        toks_at_first = 0
        final_toks = 0
        while engine.has_unfinished_requests():
            for ro in engine.step():
                if ro.request_id == req_id and ro.outputs:
                    n_cur = len(ro.outputs[0].token_ids)
                    if n_cur >= 1 and t_first is None:
                        t_first = time.perf_counter()
                        toks_at_first = n_cur
                    final_toks = n_cur
        t_end = time.perf_counter()
        ttft_s = (t_first - t_start) if t_first is not None else (t_end - t_start)
        dec_s = max(1e-4, t_end - (t_first if t_first is not None else t_start))
        dec_tok_s = max(1, final_toks - toks_at_first) / dec_s
        tier_res[str(L)] = {
            "prompt_toks": L,
            "n_decode": n_decode,
            "ttft_s": round(ttft_s, 3),
            "decode_s": round(dec_s, 3),
            "decode_tok_s": round(dec_tok_s, 2),
        }
        print(f"    tier {L:6d}: TTFT={ttft_s:6.2f}s | decode({n_decode} tok)={dec_s:6.2f}s -> {dec_tok_s:6.1f} tok/s", flush=True)

    try:
        llm.llm_engine.engine_core.shutdown()
    except Exception:
        pass
    del llm
    gc.collect()
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.empty_cache()

    return {
        "vllm_file": vllm_file,
        "model": cfg["id"],
        "kv_cache_dtype": dt,
        "max_num_seqs": cfg.get("max_num_seqs", 8),
        "max_model_len": max_len,
        "fallback_note": fallback_note,
        "num_gpu_blocks": num_blocks,
        "block_size": block_size,
        "max_kv_tokens": max_kv_toks,
        "vllm_kv_cache_size_tokens": vllm_kv_toks,
        "vllm_kv_cache_max_concurrency": round(float(vllm_max_conc), 3) if vllm_max_conc is not None else None,
        "state_pages_per_req": state_pages_per_req,
        "true_concurrency": true_conc,
        "load_s": round(load_s, 2),
        "tiers": tier_res,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["lfm3", "qwen35", "qwen3_4b"])
    ap.add_argument("--dtypes", nargs="+", default=["auto", "fp8", "manifold_2b2b", "manifold_4b4b", "manifold_5b5b_fp16"])
    ap.add_argument("--n-decode", type=int, default=128)
    ap.add_argument("--out", default="/home/dario/manifold-kv/results/vllm_v2_serving_b70.json")
    ap.add_argument("--single", nargs=2, default=None)
    args = ap.parse_args()

    if args.single is not None:
        res = run_one(args.single[0], args.single[1], n_decode=args.n_decode)
        print("__JSON_RESULT__" + json.dumps(res), flush=True)
        return

    all_res = json.load(open(args.out)) if os.path.exists(args.out) else {}
    for mk in args.models:
        all_res.setdefault(mk, {})
        for dt in args.dtypes:
            cmd = [sys.executable, "-u", __file__, "--single", mk, dt, "--n-decode", str(args.n_decode)]
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            parsed = None
            tail = []
            assert proc.stdout is not None
            for line in proc.stdout:
                s = line.rstrip("\n")
                tail.append(s)
                if len(tail) > 30:
                    tail.pop(0)
                if s.startswith("__JSON_RESULT__"):
                    parsed = json.loads(s[len("__JSON_RESULT__"):])
                elif s.strip().startswith((">>>", "LOADED", "tier", "[cap]")):
                    print(s, flush=True)
            proc.wait()
            if parsed is None:
                parsed = {"error": "\n".join(tail[-5:])[:300]}
                print(f"    [ERR] {mk} {dt}: {parsed['error'][:120]}", flush=True)
            all_res[mk][dt] = parsed
            with open(args.out, "w") as f:
                json.dump(all_res, f, indent=2)
    print(f"\nSaved {args.out}", flush=True)


if __name__ == "__main__":
    main()
