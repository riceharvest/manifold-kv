#!/usr/bin/env python3
"""Verify K1/K2 spec-decode fix: greedy MTP (k=4) vs non-spec (FULL & PIECEWISE) with acceptance metrics."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("VLLM_TARGET_DEVICE", "xpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("VLLM_XPU_ENABLE_XPU_GRAPH", "1")


def _git_sha(repo: str) -> str:
    return subprocess.check_output(["git", "-C", repo, "rev-parse", "--short", "HEAD"], text=True).strip()


def _read_spec_metrics(llm) -> dict:
    out: dict = {}
    try:
        for m in llm.get_metrics():
            if "spec_decode" in m.name:
                out[m.name] = getattr(m, "value", None)
    except Exception as e:
        out["metrics_error"] = str(e)
    return out


def run_mode(model: str, kv_dtype: str, mode: str, prompt: str, max_tokens: int) -> dict:
    from vllm import LLM, SamplingParams
    import vllm

    repo = str(Path(vllm.__file__).resolve().parents[1])
    kwargs = dict(
        model=model,
        kv_cache_dtype=kv_dtype,
        dtype="bfloat16",
        max_model_len=16384,
        gpu_memory_utilization=0.88,
        enforce_eager=False,
        trust_remote_code=True,
        max_num_seqs=2,
        enable_prefix_caching=False,
        disable_log_stats=False,
    )
    if mode == "mtp":
        kwargs["speculative_config"] = {"method": "mtp", "num_speculative_tokens": 4}
    elif mode == "nospec_piecewise":
        kwargs["compilation_config"] = {"cudagraph_mode": "PIECEWISE"}

    llm = LLM(**kwargs)
    # Warmup on a ~1K-token prompt so all split-K Triton variants are compiled before timing
    _ = llm.generate([prompt], SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True), use_tqdm=False)

    t0 = time.perf_counter()
    outs = llm.generate([prompt], SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True), use_tqdm=False)
    dt = time.perf_counter() - t0
    o = outs[0].outputs[0]
    metrics = _read_spec_metrics(llm) if mode == "mtp" else {}
    drafts = metrics.get("vllm:spec_decode_num_drafts") or 0
    draft_toks = metrics.get("vllm:spec_decode_num_draft_tokens") or 0
    acc_toks = metrics.get("vllm:spec_decode_num_accepted_tokens") or 0
    res = {
        "git_sha": _git_sha(repo),
        "vllm_file": vllm.__file__,
        "mode": mode,
        "kv_cache_dtype": kv_dtype,
        "n_tokens": len(o.token_ids),
        "elapsed_s": round(dt, 3),
        "tok_s": round(len(o.token_ids) / dt, 2),
        "spec_metrics": metrics,
        "acceptance_rate": round(acc_toks / draft_toks, 4) if draft_toks else None,
        "mean_accepted_len": round(1.0 + (acc_toks / drafts), 3) if drafts else None,
        "token_ids": list(o.token_ids),
        "text_prefix": o.text[:200],
    }
    del llm
    return res


def main() -> None:
    if "--worker" in sys.argv:
        mode = sys.argv[sys.argv.index("--worker") + 1]
        wiki = Path("/home/dario/b70_prep/bolt/data/wiki.test.raw").read_text()
        prompt = wiki[500:4500]
        res = run_mode("/mnt/ssd/b70-prep/b70w4-orca-gptq", "manifold_5b5b_fp16", mode, prompt, 128)
        print("__MTP_RES__" + json.dumps(res), flush=True)
        return

    env = os.environ.copy()
    env["PYTHONPATH"] = "/mnt/ssd/vllm-manifold-kv"
    results = {}
    for mode in ("nospec_full", "nospec_piecewise", "mtp"):
        out = subprocess.check_output(
            [sys.executable, "-u", __file__, "--worker", mode],
            text=True, env=env, stderr=subprocess.STDOUT,
        )
        for line in out.splitlines():
            if line.startswith("__MTP_RES__"):
                results[mode] = json.loads(line[len("__MTP_RES__"):])

    a = results["nospec_full"]["token_ids"]
    b = results["nospec_piecewise"]["token_ids"]
    c = results["mtp"]["token_ids"]
    summary = {
        "git_sha": results["mtp"]["git_sha"],
        "exact_match_mtp_vs_full": a == c,
        "exact_match_mtp_vs_piecewise": b == c,
        "exact_match_full_vs_piecewise": a == b,
        "n_tokens": len(a),
        "nospec_full_tok_s": results["nospec_full"]["tok_s"],
        "nospec_piecewise_tok_s": results["nospec_piecewise"]["tok_s"],
        "mtp_tok_s": results["mtp"]["tok_s"],
        "mtp_acceptance_rate": results["mtp"]["acceptance_rate"],
        "mtp_mean_accepted_len": results["mtp"]["mean_accepted_len"],
        "runs": results,
    }
    out_path = Path("/home/dario/manifold-kv/results/vllm_mtp_k1_k2_verify_b70.json")
    out_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "runs"}, indent=2))


if __name__ == "__main__":
    main()
