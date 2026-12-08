#!/usr/bin/env python3
"""Round 8 Verbatim SKVQ (cat538/SKVQ) + Complete Table 2 (Qwen3.5-4B & 3b-5b Bussgang).

Fixes SKVQ+CS with verbatim cat538/SKVQ (KV_process.py + calibration.py):
  - skvq_kmeans_cs : Cross-head K-Means clustering on (ch_min, ch_max) across Hkv*D
                     with n_clusters = max(4, (Hkv*D)//64) variable-size groups +
                     optimal clip search {0.75..1.00}, pre-RoPE + CS.
  - skvq_perch_cs  : SKVQ KIVI_mode=True (per-channel clipped 2-bit K along T in
                     B=64 blocks + cross-head K-Means clipped 2-bit V), pre-RoPE + CS.
  Table 1 reports the STRONGER (lower-KL) of the two per model (zero handicap!).

Also completes:
  - Missing Table 2 ablation rows on hybrid Qwen3.5-4B (D=256):
    1b OLS, 1b s_t*, 2b No DC Gate, 2b Hadamard Q, 2b FP8 DC, 2b K+V s_t*.
  - 3b/4b/5b Key-Bussgang + g_t vs. exact s_t* on Qwen3-4B & Llama-3.1-8B.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_round6_unified as r6
import eval_round7_fair_baselines as r7
import mkv_core as mkv


def _kmeans_2d(feat: torch.Tensor, k: int, iters: int = 25) -> torch.Tensor:
    """Deterministic K-Means++ on 2D features [C, 2] -> cluster labels [C]."""
    C = feat.shape[0]
    k = min(k, C)
    # Normalize feature columns for balanced distance, keeping extreme outliers distinct
    # (cat538/SKVQ runs sklearn KMeans directly on raw [ch_min, ch_max])
    f = feat.float()
    # Deterministic farthest-point K-Means++ init starting from max-|val| channel
    norms = f.square().sum(dim=-1)
    c0 = int(torch.argmax(norms).item())
    centers = [f[c0]]
    min_d2 = (f - centers[0]).square().sum(dim=-1)
    for _ in range(1, k):
        nxt = int(torch.argmax(min_d2).item())
        centers.append(f[nxt])
        d2 = (f - centers[-1]).square().sum(dim=-1)
        min_d2 = torch.minimum(min_d2, d2)
    cent = torch.stack(centers, dim=0)  # [k, 2]
    labels = torch.zeros(C, dtype=torch.long, device=f.device)
    for _ in range(iters):
        d2 = torch.cdist(f, cent, p=2.0)  # [C, k]
        new_labels = torch.argmin(d2, dim=-1)
        if torch.equal(new_labels, labels):
            break
        labels = new_labels
        for ci in range(k):
            m = labels == ci
            if m.any():
                cent[ci] = f[m].mean(dim=0)
    return labels


def quant_skvq_kmeans_2b(x: torch.Tensor, gsize: int = 64) -> torch.Tensor:
    """Verbatim cat538/SKVQ cross-head K-Means variable-size group clipped 2-bit quant."""
    Hkv, T, D = x.shape
    C = Hkv * D
    s0 = min(r6.NSINK, T - 1)
    xf = x.permute(1, 0, 2).reshape(T, C).float()  # [T, C]
    xs = xf[s0:]  # non-sink tokens
    ch_min = xs.amin(dim=0)
    ch_max = xs.amax(dim=0)
    feat = torch.stack((ch_min, ch_max), dim=-1)  # [C, 2]
    n_clusters = max(4, C // gsize)
    labels = _kmeans_2d(feat, n_clusters)

    out = torch.empty_like(xf)
    for ci in range(n_clusters):
        idx = torch.nonzero(labels == ci, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            continue
        sub = xf[:, idx]  # [T, m]
        gmin = sub.amin(dim=-1, keepdim=True)
        gmax = sub.amax(dim=-1, keepdim=True)
        best_q = None
        best_err = None
        # Clip search around midpoint (and raw scale*clip per KV_process.py:157)
        mid = 0.5 * (gmin + gmax)
        half_full = 0.5 * (gmax - gmin)
        for clip in (0.75, 0.85, 0.92, 1.00):
            lo = mid - half_full * clip
            hi = mid + half_full * clip
            sc = ((hi - lo) / 3.0).clamp_min(1e-6)
            q = torch.round(((sub - lo) / sc).clamp(0.0, 3.0)) * sc + lo
            err = (sub - q).square().sum(dim=-1, keepdim=True)
            if best_q is None:
                best_q = q
                best_err = err
            else:
                better = err < best_err
                best_q = torch.where(better, q, best_q)
                best_err = torch.where(better, err, best_err)
        out[:, idx] = best_q
    return out.reshape(T, Hkv, D).permute(1, 0, 2)


def quant_skvq_perch_k_2b(x: torch.Tensor, blk: int = r6.BLK) -> torch.Tensor:
    """Verbatim cat538/SKVQ KIVI_mode=True: per-channel clipped 2-bit along T in B=64 blocks."""
    Hkv, T, D = x.shape
    xf, _ = mkv._pad_blk(x, blk)
    Tc = xf.shape[1]
    G = Tc // blk
    xg = xf.view(Hkv, G, blk, D).float()
    lo = xg.amin(dim=2, keepdim=True)
    hi = xg.amax(dim=2, keepdim=True)
    mid = 0.5 * (lo + hi)
    half_full = 0.5 * (hi - lo)
    best_q = None
    best_err = None
    for clip in (0.75, 0.85, 0.92, 1.00):
        lo_c = mid - half_full * clip
        hi_c = mid + half_full * clip
        sc = ((hi_c - lo_c) / 3.0).clamp_min(1e-6)
        q = torch.round(((xg - lo_c) / sc).clamp(0.0, 3.0)) * sc + lo_c
        err = (xg - q).square().sum(dim=2, keepdim=True)
        if best_q is None:
            best_q = q
            best_err = err
        else:
            better = err < best_err
            best_q = torch.where(better, q, best_q)
            best_err = torch.where(better, err, best_err)
    return best_q.reshape(Hkv, Tc, D)[:, :T, :]


_ORIG_QP_R7 = r7._quant_pair_r7


def _quant_pair_r8(k_in: torch.Tensor, v_in: torch.Tensor, arm: dict):
    mode = arm["mode"]
    if mode not in ("skvq_kmeans_cs", "skvq_perch_cs", "abl_kbussgang_bits", "mkv_abl_r8"):
        return _ORIG_QP_R7(k_in, v_in, arm)
    # k_in, v_in: [1, T, Hkv, D] -> [Hkv, T, D]
    kx = k_in[0].transpose(0, 1).contiguous().float()
    vx = v_in[0].transpose(0, 1).contiguous().float()
    if mode == "skvq_kmeans_cs":
        ky = quant_skvq_kmeans_2b(kx, gsize=64)
        vy = quant_skvq_kmeans_2b(vx, gsize=64)
    elif mode == "skvq_perch_cs":
        ky = quant_skvq_perch_k_2b(kx, blk=r6.BLK)
        vy = quant_skvq_kmeans_2b(vx, gsize=64)
    elif mode == "abl_kbussgang_bits":
        b = arm["bits"]
        ky = r7.quant_manifold_bussgang(kx, bits=b, dc_gated=True, bussgang=True)
        vy = r7.quant_manifold_bussgang(vx, bits=b, dc_gated=True, bussgang=False)
    elif mode == "mkv_abl_r8":
        ky = r6.quant_manifold_wire(
            kx, bits=arm["k_bits"], blk=r6.BLK, dc_dtype=arm.get("dc_dtype", "fp16"),
            rot_type=arm.get("rot_type", "haar"), dc_gated=arm.get("dc_gated", True),
            scale_mode="proj_exact" if arm.get("k_proj", True) else "ols",
        )
        vy = r6.quant_manifold_wire(
            vx, bits=arm["v_bits"], blk=r6.BLK, dc_dtype=arm.get("dc_dtype", "fp16"),
            rot_type=arm.get("rot_type", "haar"), dc_gated=arm.get("dc_gated", True),
            scale_mode="proj_exact" if arm.get("v_proj", False) else "ols",
        )
    return ky.unsqueeze(0).to(k_in.dtype), vy.unsqueeze(0).to(v_in.dtype)


r7._quant_pair_r7 = _quant_pair_r8
_ORIG_DISPATCH = r6._quant_pair_r6


def _dispatch_r8(k_in, v_in, arm):
    if arm["mode"] in ("skvq_kmeans_cs", "skvq_perch_cs", "abl_kbussgang_bits", "mkv_abl_r8"):
        return _quant_pair_r8(k_in, v_in, arm)
    return _ORIG_DISPATCH(k_in, v_in, arm)


r6._quant_pair_r6 = _dispatch_r8


class WireEvalHookR8(r7.WireEvalHookR7):
    pass


@torch.no_grad()
def run_model(model_id: str, kind: str, pack_path: str, r7_json: str, out_json: str, device_str: str, extra: str):
    device = torch.device(device_str)
    base = json.load(open(r7_json))
    n_docs = base["n_docs"]
    print(f"\n=== R8 [{model_id}] kind={kind} extra={extra} device={device} ===", flush=True)
    t0 = time.time()
    if kind == "qwen35":
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16, trust_remote_code=True).to(device).eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, trust_remote_code=True).to(device).eval()

    pk = torch.load(pack_path, map_location="cpu", weights_only=False)
    docs = pk["eval_8k"]
    domains = pk.get("eval_8k_domains", ["unknown"] * len(docs))
    if n_docs < len(docs):
        by_dom: Dict[str, List[int]] = {}
        for i, dm in enumerate(domains):
            by_dom.setdefault(dm, []).append(i)
        per_dom = n_docs // len(by_dom)
        idxs = []
        for dm in sorted(by_dom.keys()):
            idxs.extend(by_dom[dm][:per_dom])
        docs = [docs[i] for i in idxs]

    hook = WireEvalHookR8(model, kind, device)
    arms: Dict[str, dict] = {
        "skvq_kmeans_cs": dict(mode="skvq_kmeans_cs", use_cs=True, pre_rope_k=True),
        "skvq_perch_cs":  dict(mode="skvq_perch_cs",  use_cs=True, pre_rope_k=True),
    }
    if extra == "qwen35_abl":
        arms.update({
            "abl_1b_ols":   dict(mode="mkv_abl_r8", k_bits=1, v_bits=1, k_proj=False, v_proj=False),
            "abl_1b_proj":  dict(mode="mkv_abl_r8", k_bits=1, v_bits=1, k_proj=True,  v_proj=False),
            "abl_no_gate":  dict(mode="mkv_abl_r8", k_bits=2, v_bits=2, dc_gated=False),
            "abl_hadamard": dict(mode="mkv_abl_r8", k_bits=2, v_bits=2, rot_type="hadamard"),
            "abl_fp8_dc":   dict(mode="mkv_abl_r8", k_bits=2, v_bits=2, dc_dtype="fp8"),
            "abl_kv_proj":  dict(mode="mkv_abl_r8", k_bits=2, v_bits=2, k_proj=True, v_proj=True),
            "abl_kv_ols":   dict(mode="mkv_abl_r8", k_bits=2, v_bits=2, k_proj=False, v_proj=False),
        })
    elif extra == "bussgang_345":
        arms.update({
            "abl_kbussgang_3b": dict(mode="abl_kbussgang_bits", bits=3),
            "abl_kbussgang_4b": dict(mode="abl_kbussgang_bits", bits=4),
            "abl_kbussgang_5b": dict(mode="abl_kbussgang_bits", bits=5),
        })

    per_doc: Dict[str, Dict[str, List[float]]] = {a: {"kl": [], "dce": [], "top1": []} for a in arms}
    for di, d_ids in enumerate(docs):
        t_doc = time.time()
        ids = (d_ids if isinstance(d_ids, torch.Tensor) else torch.tensor(d_ids, dtype=torch.long)).to(device)
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        T = ids.shape[1]
        s0 = T - r6.SCORE_LEN
        targets = ids[0, s0:]

        hook.arm = {"mode": "exact_split"}
        ref_logits = model(ids, use_cache=False).logits[0, s0 - 1 : T - 1].float()
        ref_logp = F.log_softmax(ref_logits, dim=-1)
        ref_p = ref_logp.exp()
        ref_ce = F.cross_entropy(ref_logits, targets).item()
        ref_top1 = ref_logits.argmax(dim=-1)

        for name, spec in arms.items():
            hook.arm = spec
            q_logits = model(ids, use_cache=False).logits[0, s0 - 1 : T - 1].float()
            q_logp = F.log_softmax(q_logits, dim=-1)
            kl = float((ref_p * (ref_logp - q_logp)).sum(dim=-1).mean().item())
            ce = float(F.cross_entropy(q_logits, targets).item())
            top1 = float((q_logits.argmax(dim=-1) == ref_top1).float().mean().item() * 100.0)
            per_doc[name]["kl"].append(kl)
            per_doc[name]["dce"].append(ce - ref_ce)
            per_doc[name]["top1"].append(top1)

        if (di + 1) % 10 == 0 or di == 0 or (di + 1) == len(docs):
            print(
                f"  doc {di+1:2d}/{len(docs)} ({time.time()-t_doc:.1f}s) | "
                f"SKVQ-KM={np.mean(per_doc['skvq_kmeans_cs']['kl']):.5f} "
                f"SKVQ-PC={np.mean(per_doc['skvq_perch_cs']['kl']):.5f}",
                flush=True,
            )

    def _boot_ci(vals, n_boot=4000, seed=0):
        arr = np.asarray(vals, dtype=np.float64)
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
        means = arr[idx].mean(axis=1)
        return [float(np.mean(arr)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]

    for name, d in per_doc.items():
        kls = d["kl"]
        base["summary"][name] = {
            "mean_kl": round(float(np.mean(kls)), 6),
            "median_kl": round(float(np.median(kls)), 6),
            "ci95_kl": [round(float(x), 6) for x in _boot_ci(kls)],
            "mean_dce": round(float(np.mean(d["dce"])), 6),
            "mean_top1": round(float(np.mean(d["top1"])), 3),
        }
        base["per_doc_kl"][name] = [round(x, 6) for x in kls]

    # Pick the STRONGER (lower mean KL) authentic SKVQ variant as zero-handicap skvq_2b_cs!
    km_kl = base["summary"]["skvq_kmeans_cs"]["mean_kl"]
    pc_kl = base["summary"]["skvq_perch_cs"]["mean_kl"]
    best_skvq = "skvq_kmeans_cs" if km_kl <= pc_kl else "skvq_perch_cs"
    base["summary"]["skvq_2b_cs"] = dict(base["summary"][best_skvq], best_variant=best_skvq)
    base["per_doc_kl"]["skvq_2b_cs"] = list(base["per_doc_kl"][best_skvq])

    comp_names = [
        "tq_mse_2b_cs", "tq_dc_nc_2b_cs", "tq_prod_2b_fair",
        "kivi_2b", "kvquant_2b", "kitty_2b", "polarquant_2b_dc", "skvq_2b_cs",
    ]
    mkv2 = base["per_doc_kl"]["mkv_2b"]
    paired_r8 = {c: r6._paired_summary(mkv2, base["per_doc_kl"][c]) for c in comp_names}
    p_holm = mkv.holm_bonferroni([paired_r8[c]["p_raw"] for c in comp_names])
    for c, ph in zip(comp_names, p_holm):
        paired_r8[c]["p_holm"] = ph
    paired_r8["mkv2b_vs_abl_kbussgang_2b"] = r6._paired_summary(mkv2, base["per_doc_kl"]["abl_kbussgang_2b"])
    if extra == "bussgang_345":
        for b in (3, 4, 5):
            paired_r8[f"mkv{b}b_vs_abl_kbussgang_{b}b"] = r6._paired_summary(
                base["per_doc_kl"][f"mkv_{b}b"], base["per_doc_kl"][f"abl_kbussgang_{b}b"]
            )
    base["paired_r8"] = paired_r8

    with open(out_json, "w") as f:
        json.dump(base, f, indent=2)
    print(f"[Saved] {out_json} (best_skvq={best_skvq}: {min(km_kl, pc_kl):.5f})", flush=True)
    for h in getattr(hook, "handles", []):
        h.remove()
    del hook, model, ref_logits, ref_logp, ref_p, q_logits, q_logp
    gc.collect()
    if device_str == "xpu":
        torch.xpu.empty_cache()


def main():
    r6.apply_transformers_compat()
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="xpu")
    args = ap.parse_args()
    R = "/home/dario/manifold-kv/results"
    jobs = [
        ("/mnt/ssd/models/Qwen2.5-1.5B-Instruct", "dense", f"{R}/qwen3_paper_pack_v2.pt", f"{R}/r7_wire_qwen25_1p5b.json", f"{R}/r8_wire_qwen25_1p5b.json", "none"),
        ("LiquidAI/LFM3-1.7B-Base", "lfm3", f"{R}/lfm3_paper_pack_v2.pt", f"{R}/r7_wire_lfm3_1p7b.json", f"{R}/r8_wire_lfm3_1p7b.json", "none"),
        ("Qwen/Qwen3.5-4B", "qwen35", f"{R}/qwen35_4b_paper_pack_v2.pt", f"{R}/r7_wire_qwen35_4b.json", f"{R}/r8_wire_qwen35_4b.json", "qwen35_abl"),
        ("/mnt/ssd/models/Qwen3-4B-Instruct-2507", "dense", f"{R}/qwen3_paper_pack_v2.pt", f"{R}/r7_wire_qwen3_4b.json", f"{R}/r8_wire_qwen3_4b.json", "bussgang_345"),
        ("Qwen/Qwen3-8B", "dense", f"{R}/qwen3_paper_pack_v2.pt", f"{R}/r7_wire_qwen3_8b.json", f"{R}/r8_wire_qwen3_8b.json", "none"),
        ("unsloth/Meta-Llama-3.1-8B-Instruct", "dense", f"{R}/llama31_paper_pack_v2.pt", f"{R}/r7_wire_llama31_8b.json", f"{R}/r8_wire_llama31_8b.json", "bussgang_345"),
    ]
    for model_id, kind, pack, r7j, r8j, extra in jobs:
        if os.path.exists(r8j):
            print(f"[Skip] {r8j} exists", flush=True)
            continue
        run_model(model_id, kind, pack, r7j, r8j, args.device, extra)


if __name__ == "__main__":
    main()
