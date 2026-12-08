#!/usr/bin/env python3
"""bench_vllm_inkling_sim_b70.py — Post-sync Inkling-2-Mini accuracy-simulation check.

IMPORTANT: Inkling2Attention's KV quantization hook is an INTERNAL ACCURACY-SIMULATION
HARNESS (0 KV bytes saved; quantize-then-dequantize into BF16 paged cache).
Every result row is explicitly tagged `simulated_0_kv_bytes_saved: true`.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path


def _git_sha(repo: str) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", repo, "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/mnt/ssd/inkling2-workspace/Inkling-2-Mini")
    ap.add_argument("--kv-cache-dtype", required=True)
    ap.add_argument("--out", default="/home/dario/manifold-kv/results/vllm_prod_inkling_b70.json")
    args = ap.parse_args()

    import vllm
    from vllm import LLM, SamplingParams

    vllm_file = vllm.__file__
    sha = _git_sha(str(Path(vllm_file).resolve().parents[1]))
    print(f"=== INKLING SIM CHECK: kv={args.kv_cache_dtype} | sha={sha} ===", flush=True)

    t0 = time.perf_counter()
    llm = LLM(
        model=args.model,
        kv_cache_dtype=args.kv_cache_dtype,
        dtype="bfloat16",
        max_model_len=3072,
        gpu_memory_utilization=0.90,
        enforce_eager=False,
        trust_remote_code=True,
        max_num_seqs=4,
    )
    load_s = round(time.perf_counter() - t0, 2)

    filler = (
        "The European Space Agency coordinates Earth observation satellites "
        "monitoring ocean currents, atmospheric chemistry, and polar ice sheets. "
    )
    passkey = "749281"
    niah_prompt = (
        "Read the following document carefully and answer the question at the end.\n"
        + (filler * 45)
        + f"\nThe secret verification passkey is {passkey}.\n"
        + (filler * 45)
        + "\nQuestion: What is the exact 6-digit secret verification passkey mentioned above?\nAnswer:"
    )

    sp_warm = SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True)
    _ = llm.generate(["Warmup: 1 2 3"], sp_warm)

    sp = SamplingParams(temperature=0.0, max_tokens=32, ignore_eos=False)
    t1 = time.perf_counter()
    out = llm.generate([niah_prompt], sp)[0]
    elapsed_s = round(time.perf_counter() - t1, 3)
    text = out.outputs[0].text
    recalled = passkey in text
    print(f"  NIAH 2K recalled={recalled} ({elapsed_s}s) | sample={text[:80]!r}", flush=True)

    out_path = Path(args.out)
    data = json.loads(out_path.read_text()) if out_path.exists() else {
        "note": "INTERNAL ACCURACY-SIMULATION HARNESS ONLY (0 KV bytes saved; BF16 paged KV cache).",
        "runs": {},
    }
    data["runs"][args.kv_cache_dtype] = {
        "simulated_0_kv_bytes_saved": True,
        "git_sha": sha,
        "vllm_file": vllm_file,
        "model": args.model,
        "enforce_eager": False,
        "load_s": load_s,
        "niah_2k_passkey": passkey,
        "niah_2k_recalled": recalled,
        "niah_2k_elapsed_s": elapsed_s,
        "sample": text[:100],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2))
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
