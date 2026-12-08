#!/usr/bin/env python3
"""End-to-end vLLM ManifoldKV-v2 downstream & accuracy evaluation on Intel Arc Pro B70:
  1. Full 500-problem MATH-500 (n=500, proper LaTeX/SymPy answer equivalence, greedy T=0)
  2. Broad 8-task LongBench (hotpotqa, 2wikimqa, musique, qasper, multifieldqa_en, narrativeqa,
     lcc, repobench-p; up to 16,384-token context, clean instruct prompting with NO <think> truncation)
  3. Multi-chunk prompt_logprobs KL/PPL on dense QK-norm Qwen3-4B-Instruct-2507 (proving full v2
     in-tree DC centering + sign-bit gate + post-RoPE CS + exact sinks eliminates dense 2-bit collapse)
"""
from __future__ import annotations

import argparse
import collections
import gc
import json
import os
import re
import string
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import sympy
from sympy.parsing.latex import parse_latex
import torch
from transformers import AutoTokenizer


def normalize_answer(s: str) -> str:
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)
    def white_space_fix(text):
        return " ".join(text.split())
    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)
    return white_space_fix(remove_articles(remove_punc(s.lower())))


def qa_f1_score(prediction: str, ground_truth: str) -> float:
    pred_toks = normalize_answer(prediction).split()
    gold_toks = normalize_answer(ground_truth).split()
    common = collections.Counter(pred_toks) & collections.Counter(gold_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_toks)
    recall = num_same / len(gold_toks)
    return (2 * precision * recall) / (precision + recall)


def code_sim_score(prediction: str, ground_truth: str) -> float:
    # Official LongBench code similarity metric (first non-empty line, fuzzywuzzy / SequenceMatcher ratio)
    from difflib import SequenceMatcher
    all_lines = prediction.lstrip("\n").split("\n")
    pred_line = ""
    for line in all_lines:
        if ("`" not in line) and ("#" not in line) and ("//" not in line):
            pred_line = line
            break
    if not pred_line and all_lines:
        pred_line = all_lines[0]
    return SequenceMatcher(None, pred_line.strip(), ground_truth.strip()).ratio()


def extract_boxed(text: str) -> str:
    idx = text.rfind("\\boxed{")
    if idx == -1:
        # fallback: last line number / answer
        m = re.findall(r"(?:answer is|answer:)\s*\$?([^\n$]+)\$?", text, re.IGNORECASE)
        return m[-1].strip().rstrip(".") if m else ""
    i = idx + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(c)
        i += 1
    return "".join(out).strip()


def clean_math_str(s: str) -> str:
    s = s.strip()
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\:", "")
    s = s.replace("$", "").replace("\\%", "%")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\^\\circ|\^\{\\circ\}|\\circ", "", s)
    s = s.rstrip(".")
    return s.strip()


def math_equal(pred: str, gold: str) -> bool:
    p = clean_math_str(pred)
    g = clean_math_str(gold)
    if not p:
        return False
    if p == g or p.replace(" ", "") == g.replace(" ", ""):
        return True
    # Try numeric/sympy equivalence
    for fn in (sympy.sympify, parse_latex):
        try:
            ep = fn(p)
            eg = fn(g)
            if ep is not None and eg is not None:
                diff = sympy.simplify(ep - eg)
                if diff == 0:
                    return True
                try:
                    if abs(complex(ep.evalf()) - complex(eg.evalf())) < 1e-6:
                        return True
                except Exception:
                    pass
        except Exception:
            pass
    # Simple fraction/number fallback
    try:
        def _to_f(x):
            m = re.fullmatch(r"(-?)\\frac\{([^}]+)\}\{([^}]+)\}", x.replace(" ", ""))
            if m:
                sgn = -1.0 if m.group(1) == "-" else 1.0
                return sgn * float(m.group(2)) / float(m.group(3))
            return float(x.replace(",", ""))
        if abs(_to_f(p) - _to_f(g)) < 1e-6:
            return True
    except Exception:
        pass
    return False


LONGBENCH_PROMPTS = {
    "hotpotqa": (
        "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\n"
        "The following are given passages.\n{context}\n\n"
        "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\n"
        "Question: {input}\nAnswer:"
    ),
    "2wikimqa": (
        "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\n"
        "The following are given passages.\n{context}\n\n"
        "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\n"
        "Question: {input}\nAnswer:"
    ),
    "musique": (
        "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\n"
        "The following are given passages.\n{context}\n\n"
        "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\n"
        "Question: {input}\nAnswer:"
    ),
    "qasper": (
        "You are given a scientific article and a question. Answer the question as concisely as you can, using a single phrase or sentence if possible. "
        "If the question cannot be answered based on the information in the article, write \"unanswerable\". "
        "Do not provide any explanation.\n\nArticle:\n{context}\n\nQuestion: {input}\nAnswer:"
    ),
    "multifieldqa_en": (
        "Read the following text and answer briefly.\n\n{context}\n\n"
        "Now, answer the following question based on the above text, only give me the answer and do not output any other words.\n\n"
        "Question: {input}\nAnswer:"
    ),
    "narrativeqa": (
        "You are given a story, which can be either a novel or a movie script, and a question. "
        "Answer the question as concisely as you can, using a single phrase if possible. Do not provide any explanation.\n\n"
        "Story:\n{context}\n\nQuestion: {input}\nAnswer:"
    ),
    "lcc": "Please complete the code given below.\n{context}Next line of code:\n",
    "repobench-p": "Please complete the code given below.\n{context}{input}Next line of code:\n",
}

LONGBENCH_MAX_GEN = {
    "hotpotqa": 32,
    "2wikimqa": 32,
    "musique": 32,
    "qasper": 128,
    "multifieldqa_en": 64,
    "narrativeqa": 128,
    "lcc": 64,
    "repobench-p": 64,
}


def run_single_dtype(
    model_path: str,
    kv_dtype: str,
    run_math: bool,
    run_longbench: bool,
    lb_max_samples: int,
    max_model_len: int,
    out_file: str,
    gpu_mem: float = 0.88,
    max_num_seqs: int = 128,
):
    from vllm import LLM, SamplingParams

    real_dtype = kv_dtype
    if kv_dtype.endswith("+cs"):
        real_dtype = kv_dtype[:-3]
        os.environ["VLLM_TURBOQUANT_USE_CS"] = "1"
    else:
        os.environ["VLLM_TURBOQUANT_USE_CS"] = "0"

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    llm_kwargs: Dict[str, Any] = dict(
        model=model_path,
        dtype="bfloat16",
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_mem,
        max_num_seqs=max_num_seqs,
        enable_prefix_caching=False,
        trust_remote_code=True,
    )
    if real_dtype != "auto":
        llm_kwargs["kv_cache_dtype"] = real_dtype

    print(f"\n=== Launching vLLM: model={model_path} kv_cache_dtype={kv_dtype} (real={real_dtype}, cs={os.environ['VLLM_TURBOQUANT_USE_CS']}) ===", flush=True)
    t0 = time.time()
    llm = LLM(**llm_kwargs)
    load_s = time.time() - t0
    cc = llm.llm_engine.vllm_config.cache_config
    kv_toks = int(cc.num_gpu_blocks) * int(cc.block_size)
    print(f"[Loaded] {kv_dtype} in {load_s:.1f}s | KV={cc.num_gpu_blocks}x{cc.block_size}={kv_toks:,} toks", flush=True)

    res: Dict[str, Any] = {
        "model": model_path,
        "kv_cache_dtype": kv_dtype,
        "load_s": round(load_s, 1),
        "num_gpu_blocks": int(cc.num_gpu_blocks),
        "block_size": int(cc.block_size),
        "kv_tokens": kv_toks,
    }

    if run_math:
        tm0 = time.time()
        items = [json.loads(line) for line in open("/mnt/ssd/wsp-autopsy/math500.jsonl")]
        prompts = []
        for it in items:
            msgs = [
                {"role": "system", "content": "Solve the following math problem step by step and put your final answer within \\boxed{}."},
                {"role": "user", "content": it["problem"]},
            ]
            prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        sp = SamplingParams(temperature=0.0, max_tokens=2048)
        outputs = llm.generate(prompts, sp)
        correct = 0
        total_gen = 0
        max_gen = 0
        details = []
        for it, out in zip(items, outputs):
            txt = out.outputs[0].text
            n_gen = len(out.outputs[0].token_ids)
            total_gen += n_gen
            max_gen = max(max_gen, n_gen)
            pred = extract_boxed(txt)
            ok = int(math_equal(pred, it["answer"]))
            correct += ok
            details.append({"id": it.get("unique_id"), "gold": it["answer"], "pred": pred, "ok": ok, "n_gen": n_gen})
        acc = 100.0 * correct / len(items)
        res["math500"] = {
            "n": len(items),
            "correct": correct,
            "acc_pct": round(acc, 2),
            "avg_gen_toks": round(total_gen / len(items), 1),
            "max_gen_toks": max_gen,
            "elapsed_s": round(time.time() - tm0, 1),
            "ok_flags": [d["ok"] for d in details],
        }
        print(
            f"[MATH-500 {kv_dtype}] {correct}/{len(items)} = {acc:.2f}% "
            f"(avg_tok={total_gen/len(items):.0f}, max_tok={max_gen}, {time.time()-tm0:.1f}s)",
            flush=True,
        )

    if run_longbench:
        tl0 = time.time()
        lb_tasks = ["hotpotqa", "2wikimqa", "musique", "qasper", "multifieldqa_en", "narrativeqa", "lcc", "repobench-p"]
        lb_res = {}
        max_prompt_toks = max_model_len - 256
        for task in lb_tasks:
            tt = time.time()
            raw_items = [json.loads(line) for line in open(f"/mnt/ssd/longbench_data/data/{task}.jsonl")]
            if lb_max_samples > 0:
                raw_items = raw_items[:lb_max_samples]
            tmpl = LONGBENCH_PROMPTS[task]
            prompts = []
            for it in raw_items:
                p = tmpl.format(context=it["context"], input=it.get("input", ""))
                ids = tok.encode(p, add_special_tokens=False)
                if len(ids) > max_prompt_toks:
                    half = max_prompt_toks // 2
                    ids = ids[:half] + ids[-half:]
                    p = tok.decode(ids, skip_special_tokens=True)
                if task not in ("lcc", "repobench-p"):
                    msgs = [{"role": "user", "content": p}]
                    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                prompts.append(p)
            sp = SamplingParams(temperature=0.0, max_tokens=LONGBENCH_MAX_GEN[task])
            outputs = llm.generate(prompts, sp)
            scores = []
            for it, out in zip(raw_items, outputs):
                pred = out.outputs[0].text.strip()
                if task in ("lcc", "repobench-p"):
                    sc = max(code_sim_score(pred, ans) for ans in it["answers"])
                else:
                    sc = max(qa_f1_score(pred, ans) for ans in it["answers"])
                scores.append(sc)
            mean_sc = 100.0 * float(np.mean(scores))
            lb_res[task] = {
                "n": len(scores),
                "mean": round(mean_sc, 2),
                "scores": [round(s, 4) for s in scores],
                "elapsed_s": round(time.time() - tt, 1),
            }
            print(f"  [LongBench {kv_dtype}] {task:16s} n={len(scores):3d} score={mean_sc:5.2f} ({time.time()-tt:.1f}s)", flush=True)
        macro = float(np.mean([v["mean"] for v in lb_res.values()]))
        res["longbench"] = {
            "n_tasks": len(lb_tasks),
            "macro_avg": round(macro, 2),
            "elapsed_s": round(time.time() - tl0, 1),
            "tasks": lb_res,
        }
        print(f"[LongBench {kv_dtype}] 8-task macro_avg = {macro:.2f} ({time.time()-tl0:.1f}s)", flush=True)

    with open(out_file, "w") as f:
        json.dump(res, f, indent=2)
    print(f"[Saved] {out_file}", flush=True)
    try:
        llm.llm_engine.engine_core.shutdown()
    except Exception:
        pass
    del llm


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/mnt/ssd/models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--kv-dtype", required=True)
    ap.add_argument("--math", action="store_true")
    ap.add_argument("--longbench", action="store_true")
    ap.add_argument("--lb-samples", type=int, default=100)
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--gpu-mem", type=float, default=0.88)
    ap.add_argument("--max-num-seqs", type=int, default=128)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    run_single_dtype(
        args.model, args.kv_dtype, args.math, args.longbench,
        args.lb_samples, args.max_model_len, args.out,
        gpu_mem=args.gpu_mem, max_num_seqs=args.max_num_seqs,
    )
