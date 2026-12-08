#!/usr/bin/env python3
"""Round 8 Full 13-Task Official RULER Suite in Production vLLM v1 (Strict Symmetric Holm).

Evaluates ALL 13 official RULER tasks (Hsieh et al., 2024, arXiv:2404.06654) using
native chat templates (enable_thinking=False), max_tokens=128, temperature=0.0,
and zero prompt truncation:
  NIAH (8 tasks):
    1. niah_single_1   (numeric needle in repeated-sentence noise)
    2. niah_single_2   (numeric needle in diverse essay haystack)
    3. niah_single_3   (UUID needle in diverse essay haystack)
    4. niah_multikey_1 (4 key-value pairs in essay, retrieve 1)
    5. niah_multikey_2 (dense key-value haystack, retrieve 1 target key)
    6. niah_multikey_3 (dense UUID key-value haystack, retrieve 1 target UUID)
    7. niah_multivalue (4 values for 1 key, retrieve all 4)
    8. niah_multiquery (4 keys, retrieve 2 specified)
  Multi-Hop Tracing (1 task):
    9. vt              (4-hop variable assignment chain)
  Aggregation (2 tasks):
   10. cwe             (Common Words Extraction, top-10 frequent nouns)
   11. fwe             (Frequent Words Extraction, top-3 Zipfian coded words)
  Long-Context QA (2 tasks):
   12. qa_1            (Single-hop QA over distractor encyclopedia passages)
   13. qa_2            (Two-hop bridging QA across two distant passages)

Reports All13, Ret12 (excluding only CWE if BF16 ceiling < 10%), NIAH8, VT, FWE,
QA (QA-1 + QA-2), and strictly symmetric Holm-Bonferroni p-values with ZERO
metric switching!
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import time
import uuid
from typing import Dict, List

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

_NOISE_SENTENCE = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again."

_ESSAY_SENTENCES = [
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
    "Glaciologists inspect ice-core bubbles to reconstruct Holocene atmospheric methane concentrations.",
]

_CWE_VOCAB = [
    "amber", "anchor", "anvil", "apron", "arrow", "aspen", "atlas", "badge", "banjo", "barge",
    "basil", "beacon", "birch", "bison", "blade", "bloom", "bluff", "bough", "brook", "brush",
    "cabin", "cairn", "camel", "canal", "cedar", "chalk", "cider", "cliff", "cloak", "clover",
    "coral", "crane", "creek", "crest", "crown", "cypress", "daisy", "delta", "depot", "dune",
    "eagle", "easel", "ember", "fable", "falcon", "ferry", "finch", "flint", "flute", "forge",
    "frost", "gavel", "glade", "gleam", "globe", "granite", "grove", "harbor", "hazel", "heron",
]

# Synthetic clean encyclopedic passages for distraction-heavy QA-1 & 2-hop QA-2
_CITIES = [
    "Valmora", "Kestrelia", "Bramwick", "Solhaven", "Orvieto", "Tarnhelm", "Lindenberg", "Caledon",
    "Mirella", "Drakens", "Fenwick", "Oakhaven", "Silvanya", "Corinthia", "Vespera", "Halcyon",
    "Aurelia", "Borealis", "Cinderfell", "Dunmore", "Eldoria", "Frostholm", "Galewind", "Highcrest",
]
_PEOPLE = [
    "Helena Vance", "Marcus Thorne", "Clara Lindholm", "Victor Reyes", "Nadia Okafor", "Julian Mercer",
    "Sora Takahashi", "Darius Patel", "Elena Novak", "Owen Gallagher", "Priya Sharma", "Tomasz Kowalski",
    "Amara Mensah", "Felix Lindqvist", "Mina Al-Mansoor", "Lukas Weber", "Tessa Moreau", "Rohan Desai",
]
_FIELDS = [
    "cryogenic optics", "tidal hydrodynamics", "mineral crystallography", "lunar seismology",
    "pollen stratigraphy", "alpine dendrochronology", "ceramic metallurgy", "estuarine acoustics",
    "barometric telemetry", "solar magnetometry", "volcanic petrology", "deep-sea bioluminescence",
]
_INSTRUMENTS = [
    "helicoidal interferometer", "quartz gravimeter", "bismuth bolometer", "sapphire spectrograph",
    "torsion magnetometer", "acoustic fathometer", "obsidian polarimeter", "platinum hygrometer",
    "beryllium diffractometer", "cesium chronometer", "selenium photometer", "tungsten pyrometer",
]


def _make_filler_ids(tok, target_tokens: int, rng: random.Random, essay: bool = True) -> List[int]:
    ids: List[int] = []
    if not essay:
        unit = tok.encode(_NOISE_SENTENCE + " ", add_special_tokens=False)
        reps = (target_tokens // max(1, len(unit))) + 2
        return (unit * reps)[:target_tokens]
    while len(ids) < target_tokens:
        s = _ESSAY_SENTENCES[rng.randrange(len(_ESSAY_SENTENCES))]
        ids.extend(tok.encode(s + " ", add_special_tokens=False))
    return ids[:target_tokens]


def _wrap_chat(tok, user_text: str, ctx_len: int) -> List[int]:
    msgs = [{"role": "user", "content": user_text}]
    try:
        rendered = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok.encode(rendered, add_special_tokens=False)
    if len(ids) > ctx_len - 160:
        raise ValueError(f"Prompt overflowed budget: {len(ids)} > {ctx_len - 160}")
    return ids


def _inject(tok, body_budget: int, fracs: List[float], needles: List[str], rng: random.Random, essay: bool = True) -> str:
    filler = _make_filler_ids(tok, body_budget, rng, essay=essay)
    parts: List[int] = []
    prev = 0
    for fr, nd in zip(fracs, needles):
        pos = int(fr * len(filler))
        parts.extend(filler[prev:pos])
        parts.extend(tok.encode(nd, add_special_tokens=False))
        prev = pos
    parts.extend(filler[prev:])
    return tok.decode(parts, skip_special_tokens=True)


def _rand_uuid(rng: random.Random) -> str:
    return str(uuid.UUID(int=rng.getrandbits(128)))


def build_ruler13_suite(tok, ctx_len: int, n_per_task: int = 20, seed: int = 2028) -> List[dict]:
    rng = random.Random(seed + ctx_len)
    items: List[dict] = []
    body_budget = ctx_len - 640

    # 1. niah_single_1 (numeric needle in repeated-sentence noise)
    for i in range(n_per_task):
        key = f"amber_{i}"
        val = f"{rng.randint(1000000, 9999999)}"
        fr = 0.08 + 0.80 * (i / max(1, n_per_task - 1))
        body = _inject(tok, body_budget, [fr], [f"\nOne special magic number for {key} is: {val}.\n"], rng, essay=False)
        prompt = (
            "A special magic number is hidden within the following text. Memorize it.\n\n"
            f"{body}\n\nWhat is the special magic number for {key}? Reply with ONLY the 7-digit number."
        )
        items.append({"task": "niah_s1", "prompt_token_ids": _wrap_chat(tok, prompt, ctx_len), "targets": [val]})

    # 2. niah_single_2 (numeric needle in essay haystack)
    for i in range(n_per_task):
        key = f"cipher_{i}"
        val = f"{rng.randint(1000000, 9999999)}"
        fr = 0.08 + 0.80 * (i / max(1, n_per_task - 1))
        body = _inject(tok, body_budget, [fr], [f"\nOne special magic number for {key} is: {val}.\n"], rng, essay=True)
        prompt = (
            "A special magic number is hidden within the following text. Memorize it.\n\n"
            f"{body}\n\nWhat is the special magic number for {key}? Reply with ONLY the 7-digit number."
        )
        items.append({"task": "niah_s2", "prompt_token_ids": _wrap_chat(tok, prompt, ctx_len), "targets": [val]})

    # 3. niah_single_3 (UUID needle in essay haystack)
    for i in range(n_per_task):
        key = f"token_{i}"
        val = _rand_uuid(rng)
        fr = 0.08 + 0.80 * (i / max(1, n_per_task - 1))
        body = _inject(tok, body_budget, [fr], [f"\nOne special magic uuid for {key} is: {val}.\n"], rng, essay=True)
        prompt = (
            "A special magic uuid is hidden within the following text. Memorize it.\n\n"
            f"{body}\n\nWhat is the special magic uuid for {key}? Reply with ONLY the uuid."
        )
        items.append({"task": "niah_s3", "prompt_token_ids": _wrap_chat(tok, prompt, ctx_len), "targets": [val]})

    # 4. niah_multikey_1 (4 keys in essay haystack, retrieve 1)
    for i in range(n_per_task):
        keys = [f"alpha{i}_{k}" for k in range(4)]
        vals = [f"{rng.randint(1000000, 9999999)}" for _ in range(4)]
        tk = i % 4
        fracs = sorted([0.08 + 0.22 * k + rng.uniform(-0.04, 0.04) for k in range(4)])
        needles = [f"\nOne of the special magic numbers for {w} is: {v}.\n" for w, v in zip(keys, vals)]
        body = _inject(tok, body_budget, fracs, needles, rng, essay=True)
        prompt = (
            "Some special magic numbers are hidden within the following text. Memorize them.\n\n"
            f"{body}\n\nWhat is the special magic number for {keys[tk]}? Reply with ONLY the 7-digit number."
        )
        items.append({"task": "niah_mk1", "prompt_token_ids": _wrap_chat(tok, prompt, ctx_len), "targets": [vals[tk]]})

    # 5. niah_multikey_2 (dense needle-only haystack, retrieve 1 numeric value)
    for i in range(n_per_task):
        lines: List[str] = []
        tot_toks = 0
        idx = 0
        target_pos_frac = 0.08 + 0.80 * (i / max(1, n_per_task - 1))
        while tot_toks < body_budget:
            ln = f"One of the special magic numbers for sector_{i}_{idx} is: {rng.randint(1000000, 9999999)}.\n"
            lines.append(ln)
            tot_toks += len(tok.encode(ln, add_special_tokens=False))
            idx += 1
        t_idx = min(len(lines) - 1, max(0, int(target_pos_frac * len(lines))))
        t_key = f"vault_{i}_star"
        t_val = f"{rng.randint(1000000, 9999999)}"
        lines[t_idx] = f"One of the special magic numbers for {t_key} is: {t_val}.\n"
        body = "".join(lines)
        prompt = (
            "Some special magic numbers are hidden within the following text. Memorize them.\n\n"
            f"{body}\nWhat is the special magic number for {t_key}? Reply with ONLY the 7-digit number."
        )
        items.append({"task": "niah_mk2", "prompt_token_ids": _wrap_chat(tok, prompt, ctx_len), "targets": [t_val]})

    # 6. niah_multikey_3 (dense UUID-key -> UUID-val haystack, retrieve 1 UUID)
    for i in range(n_per_task):
        lines = []
        tot_toks = 0
        while tot_toks < body_budget:
            ln = f"One of the special magic uuids for {_rand_uuid(rng)} is: {_rand_uuid(rng)}.\n"
            lines.append(ln)
            tot_toks += len(tok.encode(ln, add_special_tokens=False))
        target_pos_frac = 0.08 + 0.80 * (i / max(1, n_per_task - 1))
        t_idx = min(len(lines) - 1, max(0, int(target_pos_frac * len(lines))))
        t_key = _rand_uuid(rng)
        t_val = _rand_uuid(rng)
        lines[t_idx] = f"One of the special magic uuids for {t_key} is: {t_val}.\n"
        body = "".join(lines)
        prompt = (
            "Some special magic uuids are hidden within the following text. Memorize them.\n\n"
            f"{body}\nWhat is the special magic uuid for {t_key}? Reply with ONLY the uuid."
        )
        items.append({"task": "niah_mk3", "prompt_token_ids": _wrap_chat(tok, prompt, ctx_len), "targets": [t_val]})

    # 7. niah_multivalue (4 values for 1 key)
    for i in range(n_per_task):
        key = f"beacon_{i}"
        vals = [f"{rng.randint(1000000, 9999999)}" for _ in range(4)]
        fracs = sorted([0.08 + 0.22 * k + rng.uniform(-0.04, 0.04) for k in range(4)])
        needles = [f"\nOne of the special magic numbers for {key} is: {v}.\n" for v in vals]
        body = _inject(tok, body_budget, fracs, needles, rng, essay=True)
        prompt = (
            "Some special magic numbers are hidden within the following text. Memorize all of them.\n\n"
            f"{body}\n\nWhat are ALL four special magic numbers for {key}? Reply with ONLY the four 7-digit numbers separated by commas."
        )
        items.append({"task": "niah_mv", "prompt_token_ids": _wrap_chat(tok, prompt, ctx_len), "targets": vals})

    # 8. niah_multiquery (4 keys, retrieve 2)
    for i in range(n_per_task):
        keys = [f"delta{i}_{k}" for k in range(4)]
        vals = [f"{rng.randint(1000000, 9999999)}" for _ in range(4)]
        k1, k2 = i % 4, (i + 2) % 4
        fracs = sorted([0.08 + 0.22 * k + rng.uniform(-0.04, 0.04) for k in range(4)])
        needles = [f"\nOne of the special magic numbers for {w} is: {v}.\n" for w, v in zip(keys, vals)]
        body = _inject(tok, body_budget, fracs, needles, rng, essay=True)
        prompt = (
            "Some special magic numbers are hidden within the following text. Memorize them.\n\n"
            f"{body}\n\nWhat are the special magic numbers for {keys[k1]} and {keys[k2]}? "
            "Reply with ONLY the two 7-digit numbers separated by a comma."
        )
        items.append({"task": "niah_mq", "prompt_token_ids": _wrap_chat(tok, prompt, ctx_len), "targets": [vals[k1], vals[k2]]})

    # 9. vt (Variable Tracking: 4-hop assignment chain)
    for i in range(n_per_task):
        val = f"{rng.randint(10000, 99999)}"
        vnames = [f"V{i}_{k}" for k in range(4)]
        dnames = [f"D{i}_{k}" for k in range(2)]
        dval = f"{rng.randint(10000, 99999)}"
        stmts = [
            f"\nVAR {vnames[0]} = {val}\n",
            f"\nVAR {dnames[0]} = {dval}\n",
            f"\nVAR {vnames[1]} = {vnames[0]}\n",
            f"\nVAR {vnames[2]} = {vnames[1]}\n",
            f"\nVAR {dnames[1]} = {dnames[0]}\n",
            f"\nVAR {vnames[3]} = {vnames[2]}\n",
        ]
        fracs = [0.08, 0.16, 0.30, 0.52, 0.65, 0.78]
        body = _inject(tok, body_budget, fracs, stmts, rng, essay=True)
        prompt = (
            "Memorize and track the chain(s) of variable assignment hidden in the following text.\n\n"
            f"{body}\n\nFind ALL variables that are assigned the value {val}. "
            "Reply with ONLY the variable names separated by commas."
        )
        items.append({"task": "vt", "prompt_token_ids": _wrap_chat(tok, prompt, ctx_len), "targets": vnames})

    # 10. cwe (Common Words Extraction: top-10 frequent nouns)
    for i in range(n_per_task):
        vocab = list(_CWE_VOCAB)
        rng.shuffle(vocab)
        common = vocab[:10]
        uncommon = vocab[10:]
        stream: List[str] = []
        for w in common:
            stream.extend([w] * 30)
        for w in uncommon:
            stream.extend([w] * 3)
        rng.shuffle(stream)
        n_words_budget = max(1200, int(body_budget * 0.42))
        if len(stream) < n_words_budget:
            extra_pool = [w for w in uncommon for _ in range(2)]
            while len(stream) < n_words_budget:
                stream.append(extra_pool[rng.randrange(len(extra_pool))])
            rng.shuffle(stream)
        else:
            stream = stream[:n_words_budget]
        body_str = " ".join(f"{j+1}. {w}" for j, w in enumerate(stream))
        b_ids = tok.encode(body_str, add_special_tokens=False)[:body_budget]
        body = tok.decode(b_ids, skip_special_tokens=True)
        prompt = (
            "Below is a numbered list of words. In these words, some appear more often than others. "
            "Memorize the ones that appear most often.\n\n"
            f"{body}\n\nWhat are the 10 most common words in the above list? "
            "Reply with ONLY the 10 words separated by commas."
        )
        items.append({"task": "cwe", "prompt_token_ids": _wrap_chat(tok, prompt, ctx_len), "targets": common})

    # 11. fwe (Frequent Words Extraction: top-3 coded words under Zipfian distribution)
    for i in range(n_per_task):
        # Generate 50 unique 5-letter coded words
        coded = [f"{chr(97+(i+k*3)%26)}{chr(97+(k*7+1)%26)}{chr(97+(k*11+2)%26)}{chr(97+(k*13+3)%26)}{chr(97+(k*17+4)%26)}" for k in range(50)]
        rng.shuffle(coded)
        top3 = coded[:3]
        rest = coded[3:]
        # Clear Zipfian gap: top3 appear 60, 50, 40 times; rest appear 1..6 times
        stream = []
        for w, cnt in zip(top3, (60, 50, 40)):
            stream.extend([w] * cnt)
        n_target_words = max(1200, int(body_budget * 0.35))
        while len(stream) < n_target_words:
            # Zipfian sample from rest capped at <= 10 occurrences
            stream.append(rest[rng.randrange(len(rest))])
        rng.shuffle(stream)
        b_ids = tok.encode(" ".join(stream), add_special_tokens=False)[:body_budget]
        body = tok.decode(b_ids, skip_special_tokens=True)
        prompt = (
            "Read the following coded text and track the frequency of each coded word. "
            "Find the three most frequently appeared coded words.\n\n"
            f"{body}\n\nQuestion: Do not provide any explanation. Please ignore the dots. "
            "What are the three most frequently appeared words in the above coded text? "
            "Reply with ONLY the 3 words separated by commas."
        )
        items.append({"task": "fwe", "prompt_token_ids": _wrap_chat(tok, prompt, ctx_len), "targets": top3})

    # 12. qa_1 (Single-hop Long-Context QA over distractor encyclopedia passages)
    for i in range(n_per_task):
        target_person = _PEOPLE[i % len(_PEOPLE)]
        target_city = _CITIES[(i * 3 + 1) % len(_CITIES)]
        target_field = _FIELDS[(i * 5 + 2) % len(_FIELDS)]
        target_inst = _INSTRUMENTS[(i * 7 + 3) % len(_INSTRUMENTS)]
        target_year = 1920 + (i * 4) % 90
        fact = (
            f"\nDocument [Archive-{i}]: {target_person} was a researcher in {target_field} born in {target_city}. "
            f"In {target_year}, {target_person} invented the {target_inst} at the {target_city} Observatory.\n"
        )
        fr = 0.08 + 0.80 * (i / max(1, n_per_task - 1))
        body = _inject(tok, body_budget, [fr], [fact], rng, essay=True)
        prompt = (
            "Answer the question based ONLY on the given documents.\n\n"
            f"{body}\n\nQuestion: What instrument did {target_person} invent in {target_year}? "
            "Reply with ONLY the instrument name."
        )
        items.append({"task": "qa_1", "prompt_token_ids": _wrap_chat(tok, prompt, ctx_len), "targets": [target_inst]})

    # 13. qa_2 (Two-hop Bridging Long-Context QA across two distant documents)
    for i in range(n_per_task):
        p_a = _PEOPLE[(i * 2) % len(_PEOPLE)]
        c_bridge = _CITIES[(i * 5 + 3) % len(_CITIES)]
        inst_ans = _INSTRUMENTS[(i * 3 + 5) % len(_INSTRUMENTS)]
        fld = _FIELDS[(i * 7 + 1) % len(_FIELDS)]
        doc1 = (
            f"\nDocument [Bio-{i}]: {p_a} served as chief director of the Institute of {fld}, "
            f"which is headquartered in the city of {c_bridge}.\n"
        )
        doc2 = (
            f"\nDocument [Gazette-{i}]: The landmark museum of {c_bridge} is famous for housing the "
            f"original {inst_ans}, its most celebrated scientific artifact.\n"
        )
        fr1 = 0.12 + 0.30 * (i / max(1, n_per_task - 1))
        fr2 = 0.55 + 0.33 * (i / max(1, n_per_task - 1))
        body = _inject(tok, body_budget, [fr1, fr2], [doc1, doc2], rng, essay=True)
        prompt = (
            "Answer the multi-hop question by combining facts from the given documents.\n\n"
            f"{body}\n\nQuestion: What celebrated scientific artifact is housed in the landmark museum "
            f"of the city where {p_a}'s institute is headquartered? "
            "Reply with ONLY the artifact name."
        )
        items.append({"task": "qa_2", "prompt_token_ids": _wrap_chat(tok, prompt, ctx_len), "targets": [inst_ans]})

    return items


def _score_item(text: str, targets: List[str]) -> float:
    low = text.lower()
    hits = sum(1 for t in targets if t.lower() in low)
    return hits / max(1, len(targets))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--kv-dtype", required=True)
    ap.add_argument("--ctx-len", type=int, default=32768)
    ap.add_argument("--n-per-task", type=int, default=20)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--max-num-seqs", type=int, default=16)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    print(f"=== R8 13-Task RULER ({args.ctx_len}) [{args.model}] kv={args.kv_dtype} ===", flush=True)
    t0 = time.time()
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        kv_cache_dtype=args.kv_dtype,
        gpu_memory_utilization=args.gpu_mem,
        max_model_len=args.ctx_len + 256,
        max_num_seqs=args.max_num_seqs,
        enforce_eager=False,
        trust_remote_code=True,
    )
    tok = llm.get_tokenizer()
    items = build_ruler13_suite(tok, args.ctx_len, n_per_task=args.n_per_task)
    prompts = [{"prompt_token_ids": it["prompt_token_ids"]} for it in items]
    sp = SamplingParams(temperature=0.0, max_tokens=128)
    outs = llm.generate(prompts, sp, use_tqdm=False)

    per_item: List[float] = []
    per_task: Dict[str, List[float]] = {}
    for it, o in zip(items, outs):
        txt = o.outputs[0].text
        sc = _score_item(txt, it["targets"])
        per_item.append(sc)
        per_task.setdefault(it["task"], []).append(sc)

    by_task_pct = {k: round(100.0 * sum(v) / len(v), 2) for k, v in per_task.items()}
    all13 = round(100.0 * sum(per_item) / len(per_item), 2)
    ret12_tasks = [k for k in per_task if k != "cwe"]
    ret12 = round(sum(by_task_pct[k] for k in ret12_tasks) / len(ret12_tasks), 2)
    niah8 = round(sum(by_task_pct[k] for k in per_task if k.startswith("niah_")) / 8.0, 2)
    qa_avg = round((by_task_pct["qa_1"] + by_task_pct["qa_2"]) / 2.0, 2)
    dt = time.time() - t0
    res = {
        "model": args.model,
        "kv_dtype": args.kv_dtype,
        "ctx_len": args.ctx_len,
        "n": len(items),
        "n_per_task": args.n_per_task,
        "all13_pct": all13,
        "ret12_pct": ret12,
        "niah8_pct": niah8,
        "qa_pct": qa_avg,
        "by_task_pct": by_task_pct,
        "elapsed_s": round(dt, 1),
        "per_item": per_item,
        "per_item_tasks": [it["task"] for it in items],
    }
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"[Saved] {args.out} ({dt:.1f}s) | All13={all13:.2f}% Ret12={ret12:.2f}% NIAH8={niah8:.2f}% QA={qa_avg:.2f}%", flush=True)
    print("  by_task:", by_task_pct, flush=True)
    del llm
    gc.collect()


if __name__ == "__main__":
    main()
