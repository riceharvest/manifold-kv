#!/usr/bin/env python3
"""
Full 7-mode KV quantization Pareto benchmark on SergiioB/Qwen4-35B-A3B-XeBit4.9
via SergiioB/xe-serve on 1x Intel Arc Pro B70 (bmg_g31, 30.30 GiB VRAM).

Modes evaluated:
  Existing xe-serve: bf16 (512 B/h, 1.00x), int8 (260 B/h, 1.97x), int4 (144 B/h, 3.56x)
  ManifoldKV:        manifold_5b (164 B/h, 3.12x), manifold_4b (132 B/h, 3.88x),
                     manifold_3b (100 B/h, 5.12x), manifold_2b (68 B/h, 7.53x)

Computes exact full-vocab (V=248,320) FP32 metrics over S=2 x L=4096 WikiText-2 test tokens
(covering both dense attention pos<2051 and QSA sparse top-512 attention pos>=2051):
  - KL(bf16 || mode) overall, median, p95, dense, sparse
  - Top-1 / Top-5 / Top-10 agreement vs bf16
  - WikiText-2 PPL & delta_PPL vs bf16
  - Full 7x7 pairwise KL(A || B), JSD(A, B), and Top-1 agreement (incl. direct match to int8 & int4)
"""
import argparse
import json
import math
import os
import shutil
import struct
import subprocess
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

MODES = [
    ("bf16",        512, "xe-serve"),
    ("int8",        260, "xe-serve"),
    ("manifold_5b", 164, "ManifoldKV"),
    ("int4",        144, "xe-serve"),
    ("manifold_4b", 132, "ManifoldKV"),
    ("manifold_3b", 100, "ManifoldKV"),
    ("manifold_2b",  68, "ManifoldKV"),
]

# Qwen4-35B-A3B geometry: 10 QSA full-attention layers, Hkv=2, K+V = 2 tensors
N_QSA_LAYERS = 10
HKV = 2
SINK_BYTES_TOTAL = N_QSA_LAYERS * 2 * 4 * HKV * 256 * 2  # 80 KiB total across all 10 layers
QSA_SPARSE_POS = 2051


def build_wikitext_bin(wiki_path: Path, tok_path: Path, out_bin: Path, S: int, L: int) -> np.ndarray:
    tok = Tokenizer.from_file(str(tok_path))
    raw = wiki_path.read_text(encoding="utf-8")
    # Drop empty lines so tokens are dense real WikiText-2 articles
    text = "\n".join(line for line in raw.splitlines() if line.strip())
    ids = tok.encode(text, add_special_tokens=False).ids
    need = S * L
    assert len(ids) >= need, f"WikiText-2 only produced {len(ids)} tokens, need {need}"
    arr = np.asarray(ids[:need], dtype=np.int32).reshape(S, L)
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    with open(out_bin, "wb") as f:
        f.write(struct.pack("<ii", S, L))
        f.write(arr.tobytes())
    return arr


def run_eval_mode(
    xe_bin: Path, model_dir: Path, ngram_bin: Path, kernels_dir: Path,
    mode: str, in_bin: Path, out_bin: Path, max_seq: int
) -> float:
    cmd = [
        str(xe_bin),
        "--model", str(model_dir),
        "--ngram-table", str(ngram_bin),
        "--kernels", str(kernels_dir),
        "--kv-quant", mode,
        "--no-vision", "--no-mtp",
        "--max-seq", str(max_seq),
        "--eval-seq-logits", str(in_bin), str(out_bin),
    ]
    t0 = time.time()
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    dt = time.time() - t0
    if proc.returncode != 0:
        print(proc.stdout)
        raise RuntimeError(f"xe-serve failed for mode={mode} (rc={proc.returncode})")
    for line in proc.stdout.splitlines():
        if any(k in line for k in ("[Qwen4] Loaded", "Total VRAM allocated", "[eval-seq-logits]")):
            print(f"  [{mode:11s}] {line}")
    return dt


def log_softmax_f32(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (log_p, p) in float32 along axis=-1."""
    m = np.max(x, axis=-1, keepdims=True)
    shifted = x - m
    exp_s = np.exp(shifted)
    sum_e = np.sum(exp_s, axis=-1, keepdims=True)
    log_p = shifted - np.log(sum_e)
    p = exp_s / sum_e
    return log_p, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xe-bin", default="/mnt/ssd/xe-serve-manifold-kv/build/xe-serve")
    ap.add_argument("--kernels", default="/mnt/ssd/xe-serve-manifold-kv/kernels")
    ap.add_argument("--model", default="/mnt/ssd/models/Qwen4-35B-A3B-XeBit4.9")
    ap.add_argument("--ngram", default="/mnt/ssd/models/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin")
    ap.add_argument("--wiki", default="/home/dario/b70_prep/bolt/data/wiki.test.raw")
    ap.add_argument("--tmp-dir", default="/mnt/ssd/xe_pareto_tmp")
    ap.add_argument("--out-json", default="/home/dario/manifold-kv/results/xe_serve_qwen4_kv_pareto.json")
    ap.add_argument("--S", type=int, default=2)
    ap.add_argument("--L", type=int, default=4096)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--keep-tmp", action="store_true")
    args = ap.parse_args()

    tmp_dir = Path(args.tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    in_bin = tmp_dir / f"wikitext2_{args.S}x{args.L}.bin"
    tok_path = Path(args.model) / "tokenizer.json"

    print(f"[1/3] Building WikiText-2 eval tensor S={args.S}, L={args.L} ({args.S * args.L} tokens)...")
    ids = build_wikitext_bin(Path(args.wiki), tok_path, in_bin, args.S, args.L)

    print(f"[2/3] Running xe-serve --eval-seq-logits across all {len(MODES)} modes on Arc Pro B70...")
    logit_paths: dict[str, Path] = {}
    eval_wall: dict[str, float] = {}
    max_seq = max(4096, args.L + 64)
    for mode, _, _ in MODES:
        out_bin = tmp_dir / f"logits_{mode}.bin"
        logit_paths[mode] = out_bin
        eval_wall[mode] = run_eval_mode(
            Path(args.xe_bin), Path(args.model), Path(args.ngram), Path(args.kernels),
            mode, in_bin, out_bin, max_seq,
        )

    print("[3/3] Computing exact full-vocab (V=248,320) FP32 KL, pairwise KL, Top-k, and WikiText-2 PPL...")
    mode_names = [m[0] for m in MODES]
    M = len(mode_names)
    files = {}
    S_chk = L_chk = V = None
    for name in mode_names:
        f = open(logit_paths[name], "rb")
        s0, l0, v0 = struct.unpack("<iii", f.read(12))
        if V is None:
            S_chk, L_chk, V = s0, l0, v0
        else:
            assert (s0, l0, v0) == (S_chk, L_chk, V)
        files[name] = f
    assert S_chk == args.S and L_chk == args.L
    N_tot = S_chk * L_chk

    # Accumulators
    kl_bf16_per_tok = np.zeros((M, N_tot), dtype=np.float64)
    kl_pair_sum = np.zeros((M, M), dtype=np.float64)
    jsd_pair_sum = np.zeros((M, M), dtype=np.float64)
    top1_pair_sum = np.zeros((M, M), dtype=np.int64)
    top5_bf16_sum = np.zeros(M, dtype=np.int64)
    top10_bf16_sum = np.zeros(M, dtype=np.int64)
    nll_sum = np.zeros(M, dtype=np.float64)
    nll_cnt = 0

    # Target token IDs for next-token PPL: for each sequence s, pos p predicts ids[s, p+1] for p < L-1
    pos_in_seq = np.tile(np.arange(L_chk, dtype=np.int32), S_chk)
    valid_next = pos_in_seq < (L_chk - 1)
    next_tok = np.zeros(N_tot, dtype=np.int32)
    for s in range(S_chk):
        next_tok[s * L_chk : s * L_chk + L_chk - 1] = ids[s, 1:]

    chunk = args.chunk
    for off in range(0, N_tot, chunk):
        cnt = min(chunk, N_tot - off)
        logps = []
        ps = []
        top1s = []
        raw_logits = []
        for name in mode_names:
            buf = np.fromfile(files[name], dtype=np.float16, count=cnt * V).reshape(cnt, V).astype(np.float32)
            raw_logits.append(buf)
            lp, p = log_softmax_f32(buf)
            logps.append(lp)
            ps.append(p)
            top1s.append(np.argmax(buf, axis=-1))

        # PPL next-token NLL
        vmask = valid_next[off : off + cnt]
        if np.any(vmask):
            v_idx = np.nonzero(vmask)[0]
            tgt = next_tok[off : off + cnt][v_idx]
            for mi in range(M):
                nll_sum[mi] += float(np.sum(-logps[mi][v_idx, tgt], dtype=np.float64))
            nll_cnt += int(len(v_idx))

        # Top-5 / Top-10 agreement vs bf16 (mode 0)
        bf_top1 = top1s[0]
        for mi in range(M):
            if mi == 0:
                top5_bf16_sum[mi] += cnt
                top10_bf16_sum[mi] += cnt
            else:
                # Check if bf16's top-1 token is within top-5 / top-10 of mode mi
                # Faster than full sort: count how many logits strictly exceed logit[bf_top1]
                ref_val = raw_logits[mi][np.arange(cnt), bf_top1][:, None]
                rank = np.sum(raw_logits[mi] > ref_val, axis=-1)
                top5_bf16_sum[mi] += int(np.sum(rank < 5))
                top10_bf16_sum[mi] += int(np.sum(rank < 10))

        # Full 7x7 pairwise KL(A || B), JSD(A, B), and Top-1 match
        for a in range(M):
            pa = ps[a]
            lpa = logps[a]
            t1a = top1s[a]
            for b in range(M):
                if a == b:
                    top1_pair_sum[a, b] += cnt
                    continue
                lpb = logps[b]
                kl_vec = np.sum(pa * (lpa - lpb), axis=-1, dtype=np.float64)
                kl_vec = np.maximum(kl_vec, 0.0)
                kl_pair_sum[a, b] += float(np.sum(kl_vec))
                if a == 0:
                    kl_bf16_per_tok[b, off : off + cnt] = kl_vec
                top1_pair_sum[a, b] += int(np.sum(t1a == top1s[b]))
                if b > a:
                    pm = 0.5 * (pa + ps[b])
                    lpm = np.log(np.maximum(pm, 1e-30))
                    jsd = 0.5 * (
                        np.sum(pa * (lpa - lpm), axis=-1, dtype=np.float64)
                        + np.sum(ps[b] * (logps[b] - lpm), axis=-1, dtype=np.float64)
                    )
                    jsd_val = float(np.sum(np.maximum(jsd, 0.0)))
                    jsd_pair_sum[a, b] += jsd_val
                    jsd_pair_sum[b, a] += jsd_val

    for f in files.values():
        f.close()

    dense_mask = pos_in_seq < QSA_SPARSE_POS
    sparse_mask = pos_in_seq >= QSA_SPARSE_POS
    idx_int8 = mode_names.index("int8")
    idx_int4 = mode_names.index("int4")

    bf16_ppl = math.exp(nll_sum[0] / nll_cnt)
    kl_bf16_means = {mode_names[i]: float(kl_pair_sum[0, i] / N_tot) for i in range(M)}

    summary = []
    for i, (name, bph, family) in enumerate(MODES):
        k_all = kl_bf16_per_tok[i]
        ppl = math.exp(nll_sum[i] / nll_cnt)
        # Bytes per token across all 10 QSA layers (K+V, Hkv=2)
        kv_bytes_per_tok = N_QSA_LAYERS * 2 * HKV * bph
        comp_vs_bf16 = 512.0 / bph
        # Effective max context in 10.04 GiB unified KV pool (excluding small indexer pool ~256 B/tok/layer = 2.56 KiB/tok)
        idx_bytes_per_tok = N_QSA_LAYERS * (128 * 2 // 4)  # 64 B/tok/layer -> 640 B/tok (group-4 pooled FP16/BF16)
        eff_max_ctx_10gib = int((10.04 * (1024**3) - (SINK_BYTES_TOTAL if family == "ManifoldKV" else 0)) / (kv_bytes_per_tok + idx_bytes_per_tok))
        rec = {
            "mode": name,
            "family": family,
            "bytes_per_head": bph,
            "bits_per_elem_eff": round(bph * 8.0 / 256.0, 3),
            "kv_kib_per_tok": round(kv_bytes_per_tok / 1024.0, 3),
            "compression_vs_bf16": round(comp_vs_bf16, 3),
            "max_ctx_10gib_pool": eff_max_ctx_10gib,
            "kl_vs_bf16_mean": round(float(np.mean(k_all)), 6),
            "kl_vs_bf16_median": round(float(np.median(k_all)), 6),
            "kl_vs_bf16_p95": round(float(np.percentile(k_all, 95)), 6),
            "kl_vs_bf16_dense": round(float(np.mean(k_all[dense_mask])), 6),
            "kl_vs_bf16_sparse": round(float(np.mean(k_all[sparse_mask])), 6),
            "top1_vs_bf16_pct": round(100.0 * float(top1_pair_sum[0, i]) / N_tot, 2),
            "top5_vs_bf16_pct": round(100.0 * float(top5_bf16_sum[i]) / N_tot, 2),
            "top10_vs_bf16_pct": round(100.0 * float(top10_bf16_sum[i]) / N_tot, 2),
            "ppl": round(ppl, 4),
            "delta_ppl": round(ppl - bf16_ppl, 4),
            "kl_int8_to_mode": round(float(kl_pair_sum[idx_int8, i] / N_tot), 6),
            "kl_mode_to_int8": round(float(kl_pair_sum[i, idx_int8] / N_tot), 6),
            "jsd_vs_int8": round(float(jsd_pair_sum[idx_int8, i] / N_tot), 6),
            "top1_vs_int8_pct": round(100.0 * float(top1_pair_sum[idx_int8, i]) / N_tot, 2),
            "kl_int4_to_mode": round(float(kl_pair_sum[idx_int4, i] / N_tot), 6),
            "kl_mode_to_int4": round(float(kl_pair_sum[i, idx_int4] / N_tot), 6),
            "jsd_vs_int4": round(float(jsd_pair_sum[idx_int4, i] / N_tot), 6),
            "top1_vs_int4_pct": round(100.0 * float(top1_pair_sum[idx_int4, i]) / N_tot, 2),
            "kl_ratio_int4_over_mode": round(kl_bf16_means["int4"] / kl_bf16_means[name], 3) if kl_bf16_means[name] > 0 else None,
            "kl_ratio_int8_over_mode": round(kl_bf16_means["int8"] / kl_bf16_means[name], 3) if kl_bf16_means[name] > 0 else None,
            "eval_wall_s": round(eval_wall[name], 2),
        }
        summary.append(rec)

    payload = {
        "meta": {
            "engine": "SergiioB/xe-serve (v0.10.0 + ManifoldKV)",
            "model": "SergiioB/Qwen4-35B-A3B-XeBit4.9 + ngram_int8_row128.bin",
            "gpu": "Intel Arc Pro B70 (bmg_g31, 30.30 GiB VRAM)",
            "dataset": "WikiText-2 test (wiki.test.raw)",
            "S": S_chk,
            "L": L_chk,
            "V": V,
            "total_tokens": N_tot,
            "dense_tokens": int(np.sum(dense_mask)),
            "sparse_tokens": int(np.sum(sparse_mask)),
            "qsa_sparse_boundary": QSA_SPARSE_POS,
        },
        "modes": summary,
        "pairwise_kl": {
            mode_names[a]: {mode_names[b]: round(float(kl_pair_sum[a, b] / N_tot), 6) for b in range(M)}
            for a in range(M)
        },
        "pairwise_jsd": {
            mode_names[a]: {mode_names[b]: round(float(jsd_pair_sum[a, b] / N_tot), 6) for b in range(M)}
            for a in range(M)
        },
        "pairwise_top1_pct": {
            mode_names[a]: {mode_names[b]: round(100.0 * float(top1_pair_sum[a, b]) / N_tot, 2) for b in range(M)}
            for a in range(M)
        },
    }

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved full results -> {out_json}\n")

    hdr = f"{'Mode':12s} {'B/h':>4s} {'Comp':>6s} {'KL(bf16)':>9s} {'Dense':>8s} {'Sparse':>8s} {'Top1':>6s} {'PPL':>7s} {'dPPL':>7s} {'KL(i8->m)':>9s} {'KL(i4->m)':>9s}"
    print(hdr)
    print("-" * len(hdr))
    for r in summary:
        print(
            f"{r['mode']:12s} {r['bytes_per_head']:4d} {r['compression_vs_bf16']:5.2f}x "
            f"{r['kl_vs_bf16_mean']:9.5f} {r['kl_vs_bf16_dense']:8.5f} {r['kl_vs_bf16_sparse']:8.5f} "
            f"{r['top1_vs_bf16_pct']:5.2f}% {r['ppl']:7.4f} {r['delta_ppl']:+7.4f} "
            f"{r['kl_int8_to_mode']:9.5f} {r['kl_int4_to_mode']:9.5f}"
        )

    if not args.keep_tmp:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        print(f"\nCleaned temp dir {tmp_dir}")


if __name__ == "__main__":
    main()
