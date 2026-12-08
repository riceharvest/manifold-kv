#!/usr/bin/env python3
"""Rigorous statistical analysis for Table 3 (MATH-500 n=500 + 8-task LongBench n=800).

Fixes Round 4 statistical critiques:
  1. Excludes the broken no-tail ablation from the 7-arm auto-comparison Holm-Bonferroni family.
  2. Reports exact two-sided TOST on BOTH LongBench (+/-2.0 pts) and MATH-500 (+/-2.0 & +/-2.5 pts)
     plus one-sided non-inferiority (Delta > -2.0 pts) and exact McNemar discordant counts (b, c),
     never conflating LongBench TOST equivalence with MATH-500.
  3. Applies Holm-Bonferroni symmetrically to planned competitor pairwise comparisons.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> dict:
    b01 = int(np.sum((a == 1) & (b == 0)))
    b10 = int(np.sum((a == 0) & (b == 1)))
    n = b01 + b10
    if n == 0:
        p = 1.0
    else:
        k = min(b01, b10)
        p_tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
        p = min(1.0, 2.0 * p_tail)
    return {"b_a_only": b01, "c_b_only": b10, "discordant": n, "p_exact": p}


def paired_sign_perm_p(diff: np.ndarray, n_perm: int = 20000, seed: int = 42) -> float:
    obs = abs(float(np.mean(diff)))
    if obs == 0.0:
        return 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, diff.shape[0]))
    perm_means = np.abs((signs * diff[None, :]).mean(axis=1))
    return float((np.sum(perm_means >= obs) + 1) / (n_perm + 1))


def paired_tost_and_ni(diff: np.ndarray, margin: float, n_boot: int = 20000, seed: int = 123) -> dict:
    """Two One-Sided Tests (TOST) for [-margin, +margin] + one-sided non-inferiority (>-margin)."""
    n = diff.shape[0]
    mean = float(np.mean(diff))
    se = float(np.std(diff, ddof=1) / math.sqrt(n))
    if se <= 1e-12:
        p_lo = 0.0 if mean > -margin else 1.0
        p_hi = 0.0 if mean < margin else 1.0
    else:
        z_lo = (mean - (-margin)) / se
        z_hi = (margin - mean) / se
        p_lo = 0.5 * math.erfc(z_lo / math.sqrt(2.0))
        p_hi = 0.5 * math.erfc(z_hi / math.sqrt(2.0))
    p_tost = max(p_lo, p_hi)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bmeans = diff[idx].mean(axis=1)
    ci90 = [float(np.percentile(bmeans, 5.0)), float(np.percentile(bmeans, 95.0))]
    ci95 = [float(np.percentile(bmeans, 2.5)), float(np.percentile(bmeans, 97.5))]
    return {
        "delta": round(mean, 3),
        "se": round(se, 3),
        "ci90": [round(ci90[0], 2), round(ci90[1], 2)],
        "ci95": [round(ci95[0], 2), round(ci95[1], 2)],
        "margin": margin,
        "p_noninf_lower": round(p_lo, 5),
        "p_upper": round(p_hi, 5),
        "p_tost": round(p_tost, 5),
        "noninf_at_0p05": bool(p_lo < 0.05),
        "equivalent_at_0p05": bool(p_tost < 0.05),
    }


def holm_bonferroni(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        adj = min(1.0, max(running_max, p * (m - idx)))
        running_max = adj
        out[k] = adj
    return out


def load_lb_flat(d: dict) -> tuple[np.ndarray, dict[str, float]]:
    tasks = ["hotpotqa", "2wikimqa", "musique", "qasper", "multifieldqa_en", "narrativeqa", "lcc", "repobench-p"]
    arrs = []
    tmeans = {}
    for t in tasks:
        sc = np.array(d["longbench"]["tasks"][t]["scores"], dtype=np.float64) * 100.0
        arrs.append(sc)
        tmeans[t] = round(float(sc.mean()), 2)
    return np.concatenate(arrs), tmeans


def main() -> None:
    res_dir = Path("/home/dario/manifold-kv/results")
    files = {
        "auto": res_dir / "vllm_v2_downstream_auto_b70.json",
        "fp8": res_dir / "vllm_v2_downstream_fp8_b70.json",
        "turboquant_4bit_nc": res_dir / "vllm_v2_downstream_turboquant_4bit_nc_b70.json",
        "turboquant_3bit_nc": res_dir / "vllm_v2_downstream_turboquant_3bit_nc_b70.json",
        "kivi_2b2b": res_dir / "vllm_v3_downstream_kivi_2b2b_b70.json",
        "manifold_5b5b_fp16": res_dir / "vllm_v3_downstream_manifold_5b5b_fp16_b70.json",
        "manifold_4b4b": res_dir / "vllm_v3_downstream_manifold_4b4b_b70.json",
        "manifold_2b2b": res_dir / "vllm_v3_downstream_manifold_2b2b_b70.json",
        "manifold_2b2b_notail": res_dir / "vllm_v2_downstream_manifold_2b2b_b70.json",
    }
    data = {k: json.loads(p.read_text()) for k, p in files.items() if p.exists()}

    auto_math = np.array(data["auto"]["math500"]["ok_flags"], dtype=np.int32)
    auto_lb, _ = load_lb_flat(data["auto"])

    # Primary 7-arm Holm family (EXCLUDES broken no-tail ablation!)
    primary_arms = [
        "fp8", "turboquant_4bit_nc", "turboquant_3bit_nc", "kivi_2b2b",
        "manifold_5b5b_fp16", "manifold_4b4b", "manifold_2b2b",
    ]
    math_raw_p = {}
    lb_raw_p = {}
    summary = {}
    for k in data:
        m = np.array(data[k]["math500"]["ok_flags"], dtype=np.int32)
        lb, tmeans = load_lb_flat(data[k])
        entry = {
            "math_acc": round(100.0 * float(m.mean()), 2),
            "math_correct": int(m.sum()),
            "math_avg_toks": data[k]["math500"]["avg_gen_toks"],
            "lb_macro": round(float(lb.mean()), 2),
            "lb_tasks": tmeans,
        }
        if k != "auto":
            mc = mcnemar_exact(m, auto_math)
            pl = paired_sign_perm_p(lb - auto_lb)
            if k in primary_arms:
                math_raw_p[k] = mc["p_exact"]
                lb_raw_p[k] = pl
            entry["math_mcnemar"] = mc
            entry["math_p_raw"] = round(mc["p_exact"], 6)
            entry["math_tost_2p0"] = paired_tost_and_ni((m - auto_math) * 100.0, margin=2.0)
            entry["math_tost_2p5"] = paired_tost_and_ni((m - auto_math) * 100.0, margin=2.5)
            entry["lb_p_raw"] = round(pl, 6)
            entry["lb_tost_2p0"] = paired_tost_and_ni(lb - auto_lb, margin=2.0)
        summary[k] = entry

    math_holm = holm_bonferroni(math_raw_p)
    lb_holm = holm_bonferroni(lb_raw_p)
    for k in primary_arms:
        summary[k]["math_p_holm_7arm"] = round(math_holm[k], 6)
        summary[k]["lb_p_holm_7arm"] = round(lb_holm[k], 6)

    # Symmetric Holm-Bonferroni on planned competitor pairwise comparisons
    planned_pairs = [
        ("manifold_2b2b", "kivi_2b2b"),
        ("manifold_2b2b", "turboquant_3bit_nc"),
        ("manifold_2b2b", "turboquant_4bit_nc"),
        ("manifold_4b4b", "turboquant_4bit_nc"),
        ("manifold_5b5b_fp16", "fp8"),
    ]
    pairwise = {}
    pw_math_p = {}
    pw_lb_p = {}
    for a, b in planned_pairs:
        ma = np.array(data[a]["math500"]["ok_flags"], dtype=np.int32)
        mb = np.array(data[b]["math500"]["ok_flags"], dtype=np.int32)
        la, _ = load_lb_flat(data[a])
        lb_, _ = load_lb_flat(data[b])
        mc = mcnemar_exact(ma, mb)
        pl = paired_sign_perm_p(la - lb_)
        key = f"{a}_vs_{b}"
        pw_math_p[key] = mc["p_exact"]
        pw_lb_p[key] = pl
        pairwise[key] = {
            "math_delta": round(100.0 * float((ma - mb).mean()), 2),
            "math_mcnemar": mc,
            "math_p_raw": round(mc["p_exact"], 6),
            "lb_delta": round(float((la - lb_).mean()), 2),
            "lb_p_raw": round(pl, 6),
        }

    # Apply Holm-Bonferroni within each 5-pair family AND across all 10 pooled tests
    pw_math_holm5 = holm_bonferroni(pw_math_p)
    pw_lb_holm5 = holm_bonferroni(pw_lb_p)
    pooled_all10 = {f"math:{k}": v for k, v in pw_math_p.items()} | {f"lb:{k}": v for k, v in pw_lb_p.items()}
    pw_holm10 = holm_bonferroni(pooled_all10)
    # Also 2-pair 2-bit competitor family on MATH-500 (2b vs kivi, 2b vs tq3)
    pw_2b_math_holm2 = holm_bonferroni({
        "manifold_2b2b_vs_kivi_2b2b": pw_math_p["manifold_2b2b_vs_kivi_2b2b"],
        "manifold_2b2b_vs_turboquant_3bit_nc": pw_math_p["manifold_2b2b_vs_turboquant_3bit_nc"],
    })
    for k in pairwise:
        pairwise[k]["math_p_holm_5pair"] = round(pw_math_holm5[k], 6)
        pairwise[k]["lb_p_holm_5pair"] = round(pw_lb_holm5[k], 6)
        pairwise[k]["math_p_holm_10pooled"] = round(pw_holm10[f"math:{k}"], 6)
        pairwise[k]["lb_p_holm_10pooled"] = round(pw_holm10[f"lb:{k}"], 6)
        if k in pw_2b_math_holm2:
            pairwise[k]["math_p_holm_2b_family"] = round(pw_2b_math_holm2[k], 6)

    out = {"summary": summary, "pairwise": pairwise}
    out_p = res_dir / "table3_unified_stats.json"
    out_p.write_text(json.dumps(out, indent=2))
    print("=== PRIMARY 7-ARM SUMMARY ===")
    for k in primary_arms + ["manifold_2b2b_notail"]:
        s = summary[k]
        m2 = s["math_tost_2p0"]
        l2 = s["lb_tost_2p0"]
        print(
            f"{k:22s} | MATH={s['math_acc']:5.2f}% p={s['math_p_raw']:.4f} pH7={s.get('math_p_holm_7arm', -1):.4f} "
            f"d={m2['delta']:+.2f} CI90={m2['ci90']} pNI2={m2['p_noninf_lower']:.4f} pTOST2={m2['p_tost']:.4f} | "
            f"LB={s['lb_macro']:5.2f} p={s['lb_p_raw']:.4f} pH7={s.get('lb_p_holm_7arm', -1):.4f} "
            f"CI90={l2['ci90']} pTOST2={l2['p_tost']:.5f}"
        )
    print("\n=== PAIRWISE (RAW + HOLM) ===")
    for k, v in pairwise.items():
        print(
            f"{k:38s} | MATH d={v['math_delta']:+.2f} p={v['math_p_raw']:.4f} pH2={v.get('math_p_holm_2b_family', -1):.4f} "
            f"pH5={v['math_p_holm_5pair']:.4f} pH10={v['math_p_holm_10pooled']:.4f} | "
            f"LB d={v['lb_delta']:+.2f} p={v['lb_p_raw']:.4f} pH5={v['lb_p_holm_5pair']:.4f} pH10={v['lb_p_holm_10pooled']:.4f}"
        )


if __name__ == "__main__":
    main()
