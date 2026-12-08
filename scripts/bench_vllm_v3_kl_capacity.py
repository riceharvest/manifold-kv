#!/usr/bin/env python3
"""bench_vllm_v3_kl_capacity.py — Provenance-tagged vLLM multi-chunk prompt_logprobs KL/PPL + hybrid concurrency bench.

Fixes both V3 audit findings:
1. Measures true quantized-KV-cache accuracy using `prompt_logprobs=20` with
   `max_num_batched_tokens=512` (chunked prefill) on ~2,000-token WikiText-2 passages,
   scoring ONLY tokens in chunks 2..N (pos >= 512) that attend over the quantized KV cache!
   Fixes JSON int-key normalization when loading `auto` reference logprobs.
2. Reports BOTH raw attention KV tokens AND vLLM's exact hybrid GDN+attention concurrency
   at 32K and 128K (accounting for Qwen3.8-27B's fixed linear-attention state blocks).
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def _git_sha(repo: str) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", repo, "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def _extract_kv_capacity(llm) -> dict:
    """Read allocated blocks, raw KV tokens, and hybrid GDN-adjusted concurrency."""
    info: dict = {}
    try:
        cfg = llm.llm_engine.vllm_config.cache_config
        bs = int(cfg.block_size)
        n_blks = int(cfg.num_gpu_blocks) if cfg.num_gpu_blocks is not None else 0
        info["block_size"] = bs
        info["num_gpu_blocks"] = n_blks
        info["raw_kv_tokens"] = n_blks * bs
        # Qwen3.8-27B hybrid GDN+attention reserves 6 fixed state blocks per concurrent request
        # in addition to ceil(ctx_len / block_size) attention blocks.
        for label, ctx in (("32k", 32768), ("128k", 131072)):
            attn_blks = math.ceil(ctx / bs)
            total_blks_per_req = attn_blks + 6
            info[f"hybrid_concurrency_{label}"] = round(n_blks / total_blks_per_req, 2)
            info[f"hybrid_max_reqs_{label}"] = n_blks // total_blks_per_req
    except Exception as e:
        info["capacity_error"] = str(e)
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/mnt/ssd/b70-prep/b70w4-orca-gptq")
    ap.add_argument("--kv-cache-dtype", required=True)
    ap.add_argument("--label", default=None, help="Output key name (defaults to kv_cache_dtype)")
    ap.add_argument("--compare-ref", action="store_true", help="Compare against ref-file even for auto (noise floor)")
    ap.add_argument("--gpu-mem-util", type=float, default=0.88)
    ap.add_argument("--ref-file", default="/tmp/vllm_v3_auto_prompt_lp.json")
    ap.add_argument("--out", default="/home/dario/manifold-kv/results/vllm_v3_kl_capacity_b70.json")
    args = ap.parse_args()

    import vllm
    from vllm import LLM, SamplingParams

    vllm_file = vllm.__file__
    repo_root = str(Path(vllm_file).resolve().parents[1])
    sha = _git_sha(repo_root)
    print(f"=== V3 KL+CAP BENCH: kv={args.kv_cache_dtype} | sha={sha} ===", flush=True)

    # max_num_batched_tokens=512 forces chunked prefill: chunk 0 = [0..511],
    # chunks 1..3 = [512..~2000] which MUST read the quantized KV cache!
    t0 = time.perf_counter()
    llm = LLM(
        model=args.model,
        kv_cache_dtype=args.kv_cache_dtype,
        dtype="bfloat16",
        max_model_len=36000,
        max_num_batched_tokens=512,
        gpu_memory_utilization=args.gpu_mem_util,
        enforce_eager=False,
        trust_remote_code=True,
        max_num_seqs=8,
        enable_prefix_caching=False,
    )
    load_s = round(time.perf_counter() - t0, 2)
    cap = _extract_kv_capacity(llm)
    print(f"  Capacity: {cap}", flush=True)

    wiki = Path("/home/dario/b70_prep/bolt/data/wiki.test.raw").read_text()
    # 4 distinct ~1,500-token passages -> ~4,000 scored tokens at pos >= 512 (reading quantized KV!)
    passages = [
        wiki[500:7500],
        wiki[10000:17000],
        wiki[20000:27000],
        wiki[30000:37000],
    ]
    _ = llm.generate(["Warmup: 1 2 3"], SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True))

    sp_plp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20, ignore_eos=True)
    outs = llm.generate(passages, sp_plp)

    # Extract per-token NLL and top-20 logprob dicts ONLY for positions >= 512 (post-chunk-0!)
    nlls = []
    scored_records = []
    for o in outs:
        tok_ids = o.prompt_token_ids
        plps = o.prompt_logprobs
        for pos in range(512, len(tok_ids)):
            lp_dict = plps[pos]
            if lp_dict is None:
                continue
            tid = int(tok_ids[pos])
            # NLL of ground-truth token
            if tid in lp_dict:
                nlls.append(-float(lp_dict[tid].logprob))
            # Store top-20 distribution with integer keys serialized as str in JSON
            top20 = {int(k): float(v.logprob) for k, v in lp_dict.items()}
            top1_id = max(top20.items(), key=lambda kv: kv[1])[0]
            scored_records.append((top1_id, top20))

    ppl = round(math.exp(float(np.mean(nlls))), 4) if nlls else None
    acc: dict = {
        "scored_tokens_pos_ge_512": len(scored_records),
        "ppl_pos_ge_512": ppl,
    }

    ref_path = Path(args.ref_file)
    if args.kv_cache_dtype == "auto" and not args.compare_ref:
        ref_path.write_text(json.dumps({"ppl": ppl, "records": scored_records}))
        acc["delta_ppl_vs_auto"] = 0.0
        acc["mean_top20_kl_vs_auto"] = 0.0
        acc["same_top1_pct"] = 100.0
    elif ref_path.exists():
        ref_data = json.loads(ref_path.read_text())
        ref_ppl = ref_data["ppl"]
        ref_records = ref_data["records"]
        kls = []
        matches = 0
        for (tid, lpd), (rtid, rlpd_raw) in zip(scored_records, ref_records):
            if int(tid) == int(rtid):
                matches += 1
            # Normalize JSON string keys back to int!
            rlpd = {int(k): float(v) for k, v in rlpd_raw.items()}
            common = set(rlpd.keys()) | set(lpd.keys())
            floor_p = min(rlpd.values()) - 2.0
            floor_q = min(lpd.values()) - 2.0
            ps = np.array([math.exp(rlpd.get(k, floor_p)) for k in common], dtype=np.float64)
            qs = np.array([math.exp(lpd.get(k, floor_q)) for k in common], dtype=np.float64)
            ps /= ps.sum()
            qs /= qs.sum()
            kl = float(np.sum(ps * np.log(np.clip(ps, 1e-12, 1.0) / np.clip(qs, 1e-12, 1.0))))
            kls.append(kl)
        acc["delta_ppl_vs_auto"] = round(ppl - ref_ppl, 4) if (ppl and ref_ppl) else None
        acc["mean_top20_kl_vs_auto"] = round(float(np.mean(kls)), 6)
        acc["median_top20_kl_vs_auto"] = round(float(np.median(kls)), 6)
        acc["same_top1_pct"] = round(100.0 * matches / len(scored_records), 2)
    print(f"  Accuracy (pos >= 512, quantized KV): {acc}", flush=True)

    out_path = Path(args.out)
    run_key = args.label or args.kv_cache_dtype
    data = json.loads(out_path.read_text()) if out_path.exists() else {"runs": {}}
    data["runs"][run_key] = {
        "script": str(Path(__file__).resolve()),
        "argv": sys.argv[1:],
        "git_sha": sha,
        "vllm_file": vllm_file,
        "model": args.model,
        "max_num_batched_tokens": 512,
        "gpu_memory_utilization": args.gpu_mem_util,
        "enforce_eager": False,
        "load_s": load_s,
        "capacity": cap,
        "accuracy_quantized_kv": acc,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2))
    print(f"Saved -> {out_path}", flush=True)
    try:
        llm.llm_engine.engine_core.shutdown()
    except Exception:
        pass
    del llm


if __name__ == "__main__":
    main()
