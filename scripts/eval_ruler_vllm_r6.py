#!/usr/bin/env python3
"""Well-powered 32K & 64K RULER Multi-Key / Multi-Value NIAH + Variable Tracking
evaluation directly inside production vLLM v1 (n=100 items per context length).

At 32K and 64K context lengths, the 64-token exact BF16 tail covers only 0.10%-0.20%
of the prompt, ensuring every retrieved needle or pointer chain comes strictly from
compressed KV-cache blocks.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import re
import time
from typing import Dict, List, Tuple

os.environ.setdefault("VLLM_TARGET_DEVICE", "xpu")
os.environ.setdefault("VLLM_PLUGINS", "xpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("VLLM_XPU_ENABLE_XPU_GRAPH", "1")

# Standard Paul Graham / essay-style distractor sentences (deterministic, zero external fetch)
_HAYSTACK_SENTENCES = [
    "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again.",
    "Early software systems balanced memory latency against arithmetic density across layered caches.",
    "During autumn harvests, coastal shipping schedules shifted to accommodate tidal channels and fog.",
    "Archival ledgers from nineteenth-century observatories recorded barometric drift alongside star transits.",
    "Modern compilers reorganize loop nests to maximize spatial locality across vector register files.",
    "Alpine rail tunnels required careful ventilation surveys before electric locomotives entered service.",
    "Botanical illustrations documented leaf venation and seed dispersal across arid plateau ecosystems.",
    "Municipal waterworks replaced timber conduits with cast-iron mains during industrial expansion.",
    "Acoustic engineers measure reverberation decay across octave bands inside concert auditoria.",
    "Cartographic expeditions triangulated mountain ridges using optical theodolites and chronometers.",
    "Ceramic glazes depend on kiln atmosphere and trace mineral oxides to produce stable pigments.",
    "Distributed consensus protocols separate leader election from log replication to tolerate partitions.",
]


def _make_filler_tokens(tok, target_tokens: int, rng: random.Random) -> List[int]:
    ids: List[int] = []
    while len(ids) < target_tokens:
        s = _HAYSTACK_SENTENCES[rng.randrange(len(_HAYSTACK_SENTENCES))]
        ids.extend(tok.encode(s + " ", add_special_tokens=False))
    return ids[:target_tokens]


def build_ruler_suite(tok, ctx_len: int, n_mk: int = 40, n_mv: int = 30, n_vt: int = 30, seed: int = 2026) -> List[dict]:
    """Build n=100 deterministic RULER prompts (40 MK-NIAH, 30 MV-NIAH, 30 VT) at exact ctx_len."""
    rng = random.Random(seed + ctx_len)
    items: List[dict] = []
    # Reserve ~180 tokens for instructions, needles, and question so prompt lands cleanly near ctx_len
    body_budget = ctx_len - 220

    # 1. NIAH-MK (Multi-Key: 4 distinct 7-digit needles at stratified depths; retrieve 1 target)
    for i in range(n_mk):
        words = [f"alpha{i}_{k}" for k in range(4)]
        vals = [f"{rng.randint(1000000, 9999999)}" for _ in range(4)]
        target_k = i % 4
        # Stratified insertion fractions in [0.05, 0.90] (guaranteed strictly outside 64-tok BF16 tail!)
        fracs = sorted([0.08 + 0.22 * k + rng.uniform(-0.04, 0.04) for k in range(4)])
        needles = [
            f"\nOne of the special magic numbers for {w} is: {v}.\n"
            for w, v in zip(words, vals)
        ]
        filler = _make_filler_tokens(tok, body_budget, rng)
        parts: List[int] = []
        prev = 0
        for fr, nd in zip(fracs, needles):
            pos = int(fr * len(filler))
            parts.extend(filler[prev:pos])
            parts.extend(tok.encode(nd, add_special_tokens=False))
            prev = pos
        parts.extend(filler[prev:])
        hdr = tok.encode("Some special magic numbers are hidden within the following text. Make sure to memorize them. I will quiz you about the numbers afterwards.\n", add_special_tokens=False)
        q = tok.encode(
            f"\nWhat is the special magic number for {words[target_k]} mentioned in the provided text? "
            f"Answer with only the 7-digit number.\nAnswer:",
            add_special_tokens=False,
        )
        prompt_ids = (hdr + parts + q)[: ctx_len - 64]
        items.append({
            "task": "niah_mk",
            "prompt_token_ids": prompt_ids,
            "targets": [vals[target_k]],
        })

    # 2. NIAH-MV (Multi-Value: 4 distinct 7-digit values for ONE key at stratified depths; retrieve ALL 4)
    for i in range(n_mv):
        key_name = f"beacon_{i}"
        vals = [f"{rng.randint(1000000, 9999999)}" for _ in range(4)]
        fracs = sorted([0.08 + 0.22 * k + rng.uniform(-0.04, 0.04) for k in range(4)])
        needles = [
            f"\nOne of the special magic numbers for {key_name} is: {v}.\n"
            for v in vals
        ]
        filler = _make_filler_tokens(tok, body_budget, rng)
        parts = []
        prev = 0
        for fr, nd in zip(fracs, needles):
            pos = int(fr * len(filler))
            parts.extend(filler[prev:pos])
            parts.extend(tok.encode(nd, add_special_tokens=False))
            prev = pos
        parts.extend(filler[prev:])
        hdr = tok.encode("Some special magic numbers are hidden within the following text. Memorize all of them.\n", add_special_tokens=False)
        q = tok.encode(
            f"\nWhat are ALL the special magic numbers for {key_name} mentioned in the provided text? "
            f"List all four 7-digit numbers separated by commas.\nAnswer:",
            add_special_tokens=False,
        )
        prompt_ids = (hdr + parts + q)[: ctx_len - 64]
        items.append({
            "task": "niah_mv",
            "prompt_token_ids": prompt_ids,
            "targets": vals,
        })

    # 3. VT (Variable Tracking: 4-hop chain spread across haystack; output all 4 variable names)
    for i in range(n_vt):
        val = f"{rng.randint(10000, 99999)}"
        vnames = [f"V{i}_{k}" for k in range(4)]
        stmts = [f"\nVAR {vnames[0]} = {val}\n"] + [
            f"\nVAR {vnames[k]} = VAR {vnames[k-1]}\n" for k in range(1, 4)
        ]
        fracs = sorted([0.08 + 0.22 * k + rng.uniform(-0.03, 0.03) for k in range(4)])
        filler = _make_filler_tokens(tok, body_budget, rng)
        parts = []
        prev = 0
        for fr, st in zip(fracs, stmts):
            pos = int(fr * len(filler))
            parts.extend(filler[prev:pos])
            parts.extend(tok.encode(st, add_special_tokens=False))
            prev = pos
        parts.extend(filler[prev:])
        hdr = tok.encode("Memorize and track the chain(s) of variable assignment hidden in the following text.\n", add_special_tokens=False)
        q = tok.encode(
            f"\nFind all variables that are assigned the value {val} in the text above. "
            f"List the variable names separated by commas.\nAnswer:",
            add_special_tokens=False,
        )
        prompt_ids = (hdr + parts + q)[: ctx_len - 64]
        items.append({
            "task": "vt",
            "prompt_token_ids": prompt_ids,
            "targets": vnames,
        })

    return items


def score_item(task: str, text: str, targets: List[str]) -> float:
    hits = sum(1 for t in targets if t in text)
    return hits / float(len(targets))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--kv-dtype", required=True)
    ap.add_argument("--ctx-len", type=int, required=True)
    ap.add_argument("--gpu-mem", type=float, default=0.88)
    ap.add_argument("--max-num-seqs", type=int, default=8)
    ap.add_argument("--use-cs", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.use_cs:
        os.environ["VLLM_TURBOQUANT_USE_CS"] = "1"
    else:
        os.environ.pop("VLLM_TURBOQUANT_USE_CS", None)

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    items = build_ruler_suite(tok, ctx_len=args.ctx_len)

    t0 = time.time()
    print(f"\n=== RULER-{args.ctx_len//1024}K | model={args.model} | kv={args.kv_dtype} (cs={int(args.use_cs)}) ===", flush=True)
    llm = LLM(
        model=args.model,
        kv_cache_dtype=args.kv_dtype,
        dtype="bfloat16",
        max_model_len=args.ctx_len,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=4096,
        gpu_memory_utilization=args.gpu_mem,
        enforce_eager=False,
        trust_remote_code=True,
    )
    sp = SamplingParams(temperature=0.0, max_tokens=48)
    prompts = [TokensPrompt(prompt_token_ids=it["prompt_token_ids"]) for it in items]
    outs = llm.generate(prompts, sp)
    elapsed = time.time() - t0

    by_task: Dict[str, List[float]] = {"niah_mk": [], "niah_mv": [], "vt": []}
    per_item: List[float] = []
    for it, o in zip(items, outs):
        txt = o.outputs[0].text
        sc = score_item(it["task"], txt, it["targets"])
        by_task[it["task"]].append(sc)
        per_item.append(sc)

    res = {
        "model": args.model,
        "kv_dtype": args.kv_dtype + ("+cs" if args.use_cs else ""),
        "ctx_len": args.ctx_len,
        "n": len(items),
        "overall_pct": round(100.0 * sum(per_item) / len(per_item), 2),
        "niah_mk_pct": round(100.0 * sum(by_task["niah_mk"]) / len(by_task["niah_mk"]), 2),
        "niah_mv_pct": round(100.0 * sum(by_task["niah_mv"]) / len(by_task["niah_mv"]), 2),
        "vt_pct": round(100.0 * sum(by_task["vt"]) / len(by_task["vt"]), 2),
        "elapsed_s": round(elapsed, 1),
        "per_item": [round(x, 4) for x in per_item],
    }
    print(
        f"[RULER-{args.ctx_len//1024}K {res['kv_dtype']}] Overall={res['overall_pct']:.2f}% "
        f"(MK={res['niah_mk_pct']:.2f}%, MV={res['niah_mv_pct']:.2f}%, VT={res['vt_pct']:.2f}%) in {elapsed:.1f}s",
        flush=True,
    )
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    del llm
    gc.collect()


if __name__ == "__main__":
    main()
