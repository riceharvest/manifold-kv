#!/usr/bin/env python3
"""Round 7 Chat-Templated 6-Category RULER Evaluation in Production vLLM v1.

Fixes Round 6's raw-completion verbosity/truncation artifact by:
  1. Formatting every prompt via the model's native chat template (`add_generation_prompt=True`).
  2. Never truncating the question/instruction suffix (`body_budget = ctx_len - 460`,
     verified `len(prompt_ids) <= ctx_len - 160` before generation).
  3. Generating up to `max_tokens=128` at `temperature=0.0` (greedy).
  4. Expanding to 6 standard RULER categories (n=120 items = 20 per category):
     - SK-NIAH (Single-Key Needle-in-a-Haystack)
     - MK-NIAH (Multi-Key Needle-in-a-Haystack, 4 distractors)
     - MV-NIAH (Multi-Value Needle-in-a-Haystack, retrieve all 4 values)
     - MQ-NIAH (Multi-Query Needle-in-a-Haystack, retrieve 2 of 4 keys)
     - VT      (Variable Tracking, 4-hop chain)
     - CWE     (Common Words Extraction, top-10 frequent words among distractors)
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import time
from typing import Dict, List

os.environ.setdefault("HF_HUB_OFFLINE", "1")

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

# 60 unambiguous single-token-ish English nouns for CWE
_CWE_VOCAB = [
    "amber", "anchor", "anvil", "apron", "arrow", "aspen", "atlas", "badge", "banjo", "barge",
    "basil", "beacon", "birch", "bison", "blade", "bloom", "bluff", "bough", "brook", "brush",
    "cabin", "cairn", "camel", "canal", "cedar", "chalk", "cider", "cliff", "cloak", "clover",
    "coral", "crane", "creek", "crest", "crown", "cypress", "daisy", "delta", "depot", "dune",
    "eagle", "easel", "ember", "fable", "falcon", "ferry", "finch", "flint", "flute", "forge",
    "frost", "gavel", "glade", "gleam", "globe", "granite", "grove", "harbor", "hazel", "heron",
]


def _make_filler_text(tok, target_tokens: int, rng: random.Random) -> List[int]:
    ids: List[int] = []
    while len(ids) < target_tokens:
        s = _HAYSTACK_SENTENCES[rng.randrange(len(_HAYSTACK_SENTENCES))]
        ids.extend(tok.encode(s + " ", add_special_tokens=False))
    return ids[:target_tokens]


def _wrap_chat(tok, user_text: str, ctx_len: int) -> List[int]:
    """Wrap prompt in native chat template (disabling Qwen3 thinking if supported)."""
    msgs = [{"role": "user", "content": user_text}]
    try:
        rendered = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok.encode(rendered, add_special_tokens=False)
    if len(ids) > ctx_len - 160:
        raise ValueError(f"Prompt overflowed safe budget: {len(ids)} > {ctx_len - 160}")
    return ids


def _inject_needles_text(tok, body_budget: int, fracs: List[float], needles: List[str], rng: random.Random) -> str:
    filler = _make_filler_text(tok, body_budget, rng)
    parts: List[int] = []
    prev = 0
    for fr, nd in zip(fracs, needles):
        pos = int(fr * len(filler))
        parts.extend(filler[prev:pos])
        parts.extend(tok.encode(nd, add_special_tokens=False))
        prev = pos
    parts.extend(filler[prev:])
    return tok.decode(parts, skip_special_tokens=True)


def build_ruler_r7_suite(tok, ctx_len: int, n_per_task: int = 20, seed: int = 2027) -> List[dict]:
    """Build n = 6 * n_per_task deterministic chat-templated RULER prompts at ctx_len."""
    rng = random.Random(seed + ctx_len)
    items: List[dict] = []
    # Conservative token budget so chat template + needles + question NEVER exceed ctx_len - 160
    body_budget = ctx_len - 520

    # 1. SK-NIAH (Single-Key)
    for i in range(n_per_task):
        key = f"cipher_{i}"
        val = f"{rng.randint(1000000, 9999999)}"
        fr = 0.08 + 0.80 * (i / max(1, n_per_task - 1))
        body = _inject_needles_text(
            tok, body_budget, [fr], [f"\nOne special magic number for {key} is: {val}.\n"], rng
        )
        prompt = (
            "A special magic number is hidden within the following text. Memorize it.\n\n"
            f"{body}\n\n"
            f"What is the special magic number for {key} mentioned in the text? "
            "Reply with ONLY the 7-digit number."
        )
        items.append({"task": "niah_sk", "prompt_token_ids": _wrap_chat(tok, prompt, ctx_len), "targets": [val]})

    # 2. MK-NIAH (Multi-Key: 4 keys, retrieve 1)
    for i in range(n_per_task):
        keys = [f"alpha{i}_{k}" for k in range(4)]
        vals = [f"{rng.randint(1000000, 9999999)}" for _ in range(4)]
        tk = i % 4
        fracs = sorted([0.08 + 0.22 * k + rng.uniform(-0.04, 0.04) for k in range(4)])
        needles = [f"\nOne of the special magic numbers for {w} is: {v}.\n" for w, v in zip(keys, vals)]
        body = _inject_needles_text(tok, body_budget, fracs, needles, rng)
        prompt = (
            "Some special magic numbers are hidden within the following text. Memorize them.\n\n"
            f"{body}\n\n"
            f"What is the special magic number for {keys[tk]} mentioned in the text? "
            "Reply with ONLY the 7-digit number."
        )
        items.append({"task": "niah_mk", "prompt_token_ids": _wrap_chat(tok, prompt, ctx_len), "targets": [vals[tk]]})

    # 3. MV-NIAH (Multi-Value: 4 values for 1 key, retrieve ALL 4)
    for i in range(n_per_task):
        key = f"beacon_{i}"
        vals = [f"{rng.randint(1000000, 9999999)}" for _ in range(4)]
        fracs = sorted([0.08 + 0.22 * k + rng.uniform(-0.04, 0.04) for k in range(4)])
        needles = [f"\nOne of the special magic numbers for {key} is: {v}.\n" for v in vals]
        body = _inject_needles_text(tok, body_budget, fracs, needles, rng)
        prompt = (
            "Some special magic numbers are hidden within the following text. Memorize all of them.\n\n"
            f"{body}\n\n"
            f"What are ALL four special magic numbers for {key} mentioned in the text? "
            "Reply with ONLY the four 7-digit numbers separated by commas."
        )
        items.append({"task": "niah_mv", "prompt_token_ids": _wrap_chat(tok, prompt, ctx_len), "targets": vals})

    # 4. MQ-NIAH (Multi-Query: 4 keys, retrieve 2 specified keys)
    for i in range(n_per_task):
        keys = [f"delta{i}_{k}" for k in range(4)]
        vals = [f"{rng.randint(1000000, 9999999)}" for _ in range(4)]
        k1 = i % 4
        k2 = (i + 2) % 4
        fracs = sorted([0.08 + 0.22 * k + rng.uniform(-0.04, 0.04) for k in range(4)])
        needles = [f"\nOne of the special magic numbers for {w} is: {v}.\n" for w, v in zip(keys, vals)]
        body = _inject_needles_text(tok, body_budget, fracs, needles, rng)
        prompt = (
            "Some special magic numbers are hidden within the following text. Memorize them.\n\n"
            f"{body}\n\n"
            f"What are the special magic numbers for {keys[k1]} and {keys[k2]} mentioned in the text? "
            "Reply with ONLY the two 7-digit numbers separated by a comma."
        )
        items.append({
            "task": "niah_mq",
            "prompt_token_ids": _wrap_chat(tok, prompt, ctx_len),
            "targets": [vals[k1], vals[k2]],
        })

    # 5. VT (Variable Tracking: 4-hop chain)
    for i in range(n_per_task):
        val = f"{rng.randint(10000, 99999)}"
        vnames = [f"V{i}_{k}" for k in range(4)]
        stmts = [f"\nVAR {vnames[0]} = {val}\n"] + [
            f"\nVAR {vnames[k]} = VAR {vnames[k-1]}\n" for k in range(1, 4)
        ]
        fracs = sorted([0.08 + 0.22 * k + rng.uniform(-0.03, 0.03) for k in range(4)])
        body = _inject_needles_text(tok, body_budget, fracs, stmts, rng)
        prompt = (
            "Memorize and track the chain of variable assignments hidden in the following text.\n\n"
            f"{body}\n\n"
            f"Find ALL 4 variables that are assigned the value {val} in the text above. "
            "Reply with ONLY the four variable names separated by commas."
        )
        items.append({"task": "vt", "prompt_token_ids": _wrap_chat(tok, prompt, ctx_len), "targets": vnames})

    # 6. CWE (Common Words Extraction: 10 frequent words repeated 16x vs uncommon words repeated 2x)
    for i in range(n_per_task):
        pool = list(_CWE_VOCAB)
        rng.shuffle(pool)
        common = pool[:10]
        uncommon = pool[10:55]
        # Build numbered word list filling ~body_budget tokens
        words_stream: List[str] = []
        for w in common:
            words_stream.extend([w] * 16)
        # Pad remaining slots with uncommon words (each at most 2-3 times, using synthetic tags if needed)
        # Estimate ~3 tokens per "123. word " -> target around body_budget // 4 entries
        target_entries = max(300, (body_budget - 120) // 4)
        extra_idx = 0
        while len(words_stream) < target_entries:
            if extra_idx < len(uncommon) * 2:
                words_stream.append(uncommon[extra_idx % len(uncommon)])
            else:
                words_stream.append(f"tok{extra_idx:04d}")
            extra_idx += 1
        rng.shuffle(words_stream)
        numbered = " ".join(f"{idx+1}. {w}" for idx, w in enumerate(words_stream))
        # Trim strictly in token space if slightly long, preserving common words by keeping head
        num_ids = tok.encode(numbered, add_special_tokens=False)
        if len(num_ids) > body_budget:
            numbered = tok.decode(num_ids[:body_budget], skip_special_tokens=True)
        prompt = (
            "Below is a numbered list of words. In this list, 10 words appear much more frequently (16 times each) "
            "than all other words.\n\n"
            f"{numbered}\n\n"
            "List the 10 most common words from the list above, separated by commas. Reply with ONLY those 10 words."
        )
        items.append({"task": "cwe", "prompt_token_ids": _wrap_chat(tok, prompt, ctx_len), "targets": common})

    return items


def score_item(task: str, text: str, targets: List[str]) -> float:
    low = text.lower()
    hits = sum(1 for t in targets if t.lower() in low)
    return hits / float(len(targets))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--kv-dtype", required=True)
    ap.add_argument("--ctx-len", type=int, required=True)
    ap.add_argument("--n-per-task", type=int, default=20)
    ap.add_argument("--gpu-mem", type=float, default=0.88)
    ap.add_argument("--max-num-seqs", type=int, default=8)
    ap.add_argument("--max-num-batched-tokens", type=int, default=4096)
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
    items = build_ruler_r7_suite(tok, ctx_len=args.ctx_len, n_per_task=args.n_per_task)
    max_plen = max(len(it["prompt_token_ids"]) for it in items)
    min_plen = min(len(it["prompt_token_ids"]) for it in items)

    t0 = time.time()
    print(
        f"\n=== RULER-R7-{args.ctx_len//1024}K | model={args.model} | kv={args.kv_dtype} (cs={int(args.use_cs)}) | "
        f"n={len(items)} (plen {min_plen}..{max_plen}) ===",
        flush=True,
    )
    llm = LLM(
        model=args.model,
        kv_cache_dtype=args.kv_dtype,
        dtype="bfloat16",
        max_model_len=args.ctx_len,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        gpu_memory_utilization=args.gpu_mem,
        enforce_eager=False,
        trust_remote_code=True,
    )
    sp = SamplingParams(temperature=0.0, max_tokens=128)
    prompts = [TokensPrompt(prompt_token_ids=it["prompt_token_ids"]) for it in items]
    outs = llm.generate(prompts, sp)
    elapsed = time.time() - t0

    tasks = ["niah_sk", "niah_mk", "niah_mv", "niah_mq", "vt", "cwe"]
    by_task: Dict[str, List[float]] = {t: [] for t in tasks}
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
        "n_per_task": args.n_per_task,
        "chat_template": True,
        "max_tokens": 128,
        "overall_pct": round(100.0 * sum(per_item) / len(per_item), 2),
        "by_task_pct": {t: round(100.0 * sum(by_task[t]) / len(by_task[t]), 2) for t in tasks},
        "elapsed_s": round(elapsed, 1),
        "per_item": [round(x, 4) for x in per_item],
        "per_item_tasks": [it["task"] for it in items],
    }
    bt_str = ", ".join(f"{t}={res['by_task_pct'][t]:.1f}%" for t in tasks)
    print(f"[RULER-R7-{args.ctx_len//1024}K {res['kv_dtype']}] Overall={res['overall_pct']:.2f}% ({bt_str}) in {elapsed:.1f}s", flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    try:
        llm.llm_engine.engine_core.shutdown()
    except Exception:
        pass
    del llm
    gc.collect()


if __name__ == "__main__":
    main()
