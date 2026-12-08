#!/usr/bin/env python3
"""True full-vocabulary forward KL (151,936 vocab) + exact PPL + realized KV pool capacity
at both max_num_seqs=8 and max_num_seqs=128 on dense QK-norm Qwen3-4B-Instruct-2507 (B70 XPU).

Runs in-process (VLLM_ENABLE_V1_MULTIPROCESSING=0) and hooks model.compute_logits to record
EXACT full-vocab logits for all prompt tokens at pos >= 512 under 512-token chunked prefill
(every scored token attends over the quantized KV cache).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

os.environ.setdefault("VLLM_TARGET_DEVICE", "xpu")
os.environ.setdefault("VLLM_PLUGINS", "xpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("VLLM_XPU_ENABLE_XPU_GRAPH", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")


def _get_inproc_model(llm):
    ec = llm.llm_engine.engine_core
    core = getattr(ec, "engine_core", ec)
    return core.model_executor.driver_worker.model_runner.model


def run_one(model_path: str, dt: str, max_num_seqs: int, gpu_mem: float, ref_logits_path: str, cap_only: bool = False, max_model_len: int = 32768) -> dict:
    import vllm
    from vllm import LLM, SamplingParams

    real_dt = dt
    if dt.endswith("+cs"):
        real_dt = dt[:-3]
        os.environ["VLLM_TURBOQUANT_USE_CS"] = "1"
    else:
        os.environ["VLLM_TURBOQUANT_USE_CS"] = "0"

    print(f"\n>>> [FULLVOCAB-KL B70] kv={dt} (real={real_dt}, cs={os.environ['VLLM_TURBOQUANT_USE_CS']}) | max_num_seqs={max_num_seqs} | cap_only={cap_only}", flush=True)
    t0 = time.perf_counter()
    llm = LLM(
        model=model_path,
        kv_cache_dtype=real_dt,
        dtype="bfloat16",
        max_model_len=max_model_len,
        max_num_batched_tokens=512,
        gpu_memory_utilization=gpu_mem,
        enforce_eager=False,
        trust_remote_code=True,
        max_num_seqs=max_num_seqs,
        enable_prefix_caching=False,
    )
    load_s = round(time.perf_counter() - t0, 2)
    cfg = llm.llm_engine.vllm_config.cache_config
    bs = int(cfg.block_size)
    n_blks = int(cfg.num_gpu_blocks)
    cap = {"block_size": bs, "num_gpu_blocks": n_blks, "raw_kv_tokens": n_blks * bs}
    print(f"    Loaded in {load_s}s | KV={n_blks}x{bs}={n_blks*bs:,} toks", flush=True)

    acc: dict = {}
    if not cap_only:
        wiki = Path("/home/dario/b70_prep/bolt/data/wiki.test.raw").read_text()
        passages = [
            wiki[500:7500],
            wiki[10000:17000],
            wiki[20000:27000],
            wiki[30000:37000],
        ]
        _ = llm.generate(["Warmup: 1 2 3"], SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True), use_tqdm=False)

        model = _get_inproc_model(llm)
        orig_compute_logits = model.compute_logits
        captured_chunks: list[torch.Tensor] = []
        capturing = [False]

        def wrapped_compute_logits(hidden_states, *a, **kw):
            logits = orig_compute_logits(hidden_states, *a, **kw)
            # Filter out the 1-token sampling call per chunk; keep prompt_logprobs chunk calls
            if capturing[0] and logits is not None and logits.shape[0] > 1:
                captured_chunks.append(logits.detach().to(torch.bfloat16).cpu())
            return logits

        model.compute_logits = wrapped_compute_logits
        sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=1, ignore_eos=True)

        all_scored_logits = []
        all_target_ids = []
        all_nlls = []
        for pidx, text in enumerate(passages):
            captured_chunks.clear()
            capturing[0] = True
            outs = llm.generate([text], sp, use_tqdm=False)
            capturing[0] = False
            tok_ids = outs[0].prompt_token_ids
            plps = outs[0].prompt_logprobs
            full_logits = torch.cat(captured_chunks, dim=0)
            L = len(tok_ids)
            assert full_logits.shape[0] == L, f"passage {pidx}: captured {full_logits.shape[0]} != {L}"
            pred_logits = full_logits[511 : L - 1]  # predicts tok_ids[512..L-1]
            targets = torch.tensor(tok_ids[512:L], dtype=torch.long)
            # Sanity-check exact logprob parity with vLLM's own prompt_logprobs at pos=512 & pos=L-1
            for chk_idx, chk_pos in ((0, 512), (-1, L - 1)):
                lsm_chk = F.log_softmax(pred_logits[chk_idx].float(), dim=-1)[targets[chk_idx]].item()
                vllm_lp_chk = float(plps[chk_pos][int(targets[chk_idx])].logprob)
                if abs(lsm_chk - vllm_lp_chk) > 0.05:
                    raise RuntimeError(
                        f"Logit alignment mismatch on passage {pidx} pos={chk_pos}: "
                        f"hooked={lsm_chk:.4f} vs vllm={vllm_lp_chk:.4f}"
                    )
            for pos in range(512, L):
                tid = int(tok_ids[pos])
                if plps[pos] is not None and tid in plps[pos]:
                    all_nlls.append(-float(plps[pos][tid].logprob))
            all_scored_logits.append(pred_logits)
            all_target_ids.append(targets)

        model.compute_logits = orig_compute_logits
        scored_logits = torch.cat(all_scored_logits, dim=0)  # (N_scored, V) bf16 on CPU
        nlls_np = np.array(all_nlls, dtype=np.float64)
        ppl = round(math.exp(float(nlls_np.mean())), 4)
        acc = {
            "scored_tokens_pos_ge_512": int(scored_logits.shape[0]),
            "vocab_size": int(scored_logits.shape[1]),
            "ppl_pos_ge_512": ppl,
        }
        ref_p = Path(ref_logits_path)
        if dt == "auto":
            torch.save({"logits": scored_logits, "nlls": nlls_np, "ppl": ppl}, ref_p)
            acc["delta_ppl_vs_auto"] = 0.0
            acc["mean_abs_dnll"] = 0.0
            acc["mean_full_kl_vs_auto"] = 0.0
            acc["median_full_kl_vs_auto"] = 0.0
            acc["same_top1_pct"] = 100.0
        else:
            ref = torch.load(ref_p, map_location="cpu", weights_only=False)
            ref_logits = ref["logits"]
            ref_nlls = ref["nlls"]
            ref_ppl = ref["ppl"]
            dev = torch.device(
                "cuda"
                if torch.cuda.is_available()
                else ("xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu")
            )
            kls = []
            top1_match = 0
            N = scored_logits.shape[0]
            step = 128
            for i in range(0, N, step):
                lp_ref = F.log_softmax(ref_logits[i : i + step].to(dev, dtype=torch.float32), dim=-1)
                lp_q = F.log_softmax(scored_logits[i : i + step].to(dev, dtype=torch.float32), dim=-1)
                p_ref = lp_ref.exp()
                kl_chunk = (p_ref * (lp_ref - lp_q)).sum(dim=-1).clamp_min(0.0)
                kls.append(kl_chunk.cpu().numpy())
                top1_match += int((lp_ref.argmax(dim=-1) == lp_q.argmax(dim=-1)).sum().item())
            kl_all = np.concatenate(kls)
            acc["delta_ppl_vs_auto"] = round(ppl - ref_ppl, 4)
            acc["mean_abs_dnll"] = round(float(np.mean(np.abs(nlls_np - ref_nlls))), 5)
            acc["mean_full_kl_vs_auto"] = round(float(np.mean(kl_all)), 6)
            acc["median_full_kl_vs_auto"] = round(float(np.median(kl_all)), 6)
            acc["same_top1_pct"] = round(100.0 * top1_match / N, 2)
        print(f"    Full-vocab accuracy: {acc}", flush=True)

    try:
        llm.llm_engine.engine_core.shutdown()
    except Exception:
        pass
    del llm
    gc.collect()
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.empty_cache()
    return {
        "vllm_file": vllm.__file__,
        "model": model_path,
        "kv_cache_dtype": dt,
        "max_num_seqs": max_num_seqs,
        "load_s": load_s,
        "capacity": cap,
        "accuracy_full_vocab": acc,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/mnt/ssd/models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--dtypes", nargs="+", default=["auto", "fp8", "turboquant_4bit_nc", "turboquant_3bit_nc", "kivi_2b2b", "manifold_5b5b_fp16", "manifold_4b4b", "manifold_2b2b"])
    ap.add_argument("--max-num-seqs", type=int, default=8)
    ap.add_argument("--gpu-mem", type=float, default=0.88)
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--cap-only", action="store_true")
    ap.add_argument("--ref-logits", default="/tmp/qwen3_4b_auto_full_logits.pt")
    ap.add_argument("--out", default="/home/dario/manifold-kv/results/vllm_v7_qwen3_4b_fullvocab_kl_b70.json")
    ap.add_argument("--single", default=None)
    args = ap.parse_args()

    if args.single is not None:
        res = run_one(args.model, args.single, args.max_num_seqs, args.gpu_mem, args.ref_logits, cap_only=args.cap_only, max_model_len=args.max_model_len)
        print("__JSON_RESULT__" + json.dumps(res), flush=True)
        return

    out_p = Path(args.out)
    all_res = json.loads(out_p.read_text()) if out_p.exists() else {"runs": {}}
    for dt in args.dtypes:
        cmd = [
            sys.executable, "-u", __file__,
            "--model", args.model, "--single", dt,
            "--max-num-seqs", str(args.max_num_seqs),
            "--gpu-mem", str(args.gpu_mem),
            "--max-model-len", str(args.max_model_len),
            "--ref-logits", args.ref_logits,
        ]
        if args.cap_only:
            cmd.append("--cap-only")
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
            elif s.strip().startswith((">>>", "Loaded", "Full-vocab")):
                print(s, flush=True)
        proc.wait()
        if parsed is None:
            parsed = {"error": "\n".join(tail[-8:])[:400]}
            print(f"    [ERR] {dt}: {parsed['error'][:200]}", flush=True)
        key = f"{dt}_seqs{args.max_num_seqs}" if args.cap_only else dt
        all_res["runs"][key] = parsed
        out_p.write_text(json.dumps(all_res, indent=2))
    print(f"\nSaved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
