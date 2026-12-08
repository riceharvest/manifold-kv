#!/usr/bin/env python3
"""build_numbers.py — Single source of truth compiling verified paper tables, effective bytes,
Student-t / BCa 95% CIs, paired hypothesis tests (with Holm-Bonferroni correction), and
unified head-sensitivity metrics directly from /home/dario/manifold-kv/results/*.json."""
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mkv_core as mkv

ROOT = Path("/home/dario/manifold-kv/results")


def load_if_exists(name: str):
    p = ROOT / name
    if p.exists():
        with open(p) as f:
            return json.load(f)
    return None


def fmt_arm(st: dict, stock_bpt: int) -> dict:
    dm, dl, dh = st["dce_ci"]
    km, kl, kh = st["kl_ci"]
    bpt = st["bpt"]
    eff8 = st.get("eff_bpt_8k", bpt)
    eff32 = st.get("eff_bpt_32k", bpt)
    kr_ci = st.get("krec_ci", [st["krec"], st["krec"], st["krec"]])
    return {
        "bpt": round(float(bpt), 2),
        "comp": round(stock_bpt / max(1e-6, float(bpt)), 2),
        "eff_bpt_8k": round(float(eff8), 2),
        "eff_comp_8k": round(stock_bpt / max(1e-6, float(eff8)), 2),
        "eff_bpt_32k": round(float(eff32), 2),
        "eff_comp_32k": round(stock_bpt / max(1e-6, float(eff32)), 2),
        "dce_mean": round(dm, 5),
        "dce_lo": round(dl, 5),
        "dce_hi": round(dh, 5),
        "kl_mean": round(km, 5),
        "kl_lo": round(kl, 5),
        "kl_hi": round(kh, 5),
        "krec": round(float(st["krec"]), 2),
        "krec_mean": round(float(kr_ci[0]), 2),
        "krec_lo": round(float(kr_ci[1]), 2),
        "krec_hi": round(float(kr_ci[2]), 2),
        "n_docs": len(st["doc_dce"]),
        "total_key_toks": int(sum(st.get("doc_n_key", []))),
    }


def head_dist_stats(ranked):
    if not ranked:
        return None
    sc = np.array([r[2] for r in ranked], dtype=np.float64)
    return {
        "n_heads": len(sc),
        "min": round(float(sc.min()), 5),
        "p25": round(float(np.percentile(sc, 25)), 5),
        "median": round(float(np.median(sc)), 5),
        "p75": round(float(np.percentile(sc, 75)), 5),
        "max": round(float(sc.max()), 5),
        "p25_over_max": round(float(np.percentile(sc, 25) / max(1e-12, sc.max())), 4),
        "min_over_max": round(float(sc.min() / max(1e-12, sc.max())), 4),
        "gini": round(float(np.abs(sc[:, None] - sc[None, :]).mean() / max(1e-12, 2.0 * sc.mean())), 4),
    }


def compute_paired_suite(raw_models: dict) -> dict:
    """Compute paired per-document Student-t tests + Holm-Bonferroni adjusted p-values for all key claims."""
    checks = []
    # Define key comparisons (model_key, split, arm_a, arm_b, metric)
    specs = [
        # LFM3 key comparisons
        ("lfm3", "eval_8k", "all6_manifold_2b2b", "all6_kivi_g256_2b2b", "doc_kl"),
        ("lfm3", "eval_8k", "all6_manifold_2b2b", "all6_kvquant_1pct_2b2b", "doc_kl"),
        ("lfm3", "eval_8k", "all6_manifold_2b2b", "all6_tq_mse_nc_2b2b", "doc_kl"),
        ("lfm3", "eval_8k", "all6_manifold_2b2b", "all6_tq_mse_prekn_2b2b", "doc_kl"),
        ("lfm3", "eval_8k", "all6_manifold_2b2b", "all6_tq_mse_bc_2b2b", "doc_kl"),
        ("lfm3", "eval_8k", "abl_2b2b_vscale_unbiased", "all6_tq_mse_bc_2b2b", "doc_kl"),
        ("lfm3", "eval_8k", "all6_manifold_2b2b", "abl_2b2b_postkn", "doc_kl"),
        ("lfm3", "eval_8k", "all6_manifold_2b2b", "abl_2b2b_nobc", "doc_kl"),
        ("lfm3", "eval_8k", "all6_manifold_2b2b", "abl_2b2b_vscale_ols", "doc_kl"),
        ("lfm3", "eval_8k", "abl_2b2b_vscale_unbiased", "all6_manifold_2b2b", "doc_kl"),
        ("lfm3", "eval_8k", "all6_manifold_2b2b", "abl_2b2b_no_sink_exact", "doc_kl"),
        ("lfm3", "eval_8k", "all6_manifold_2b2b", "abl_2b2b_no_sink_excl", "doc_kl"),
        ("lfm3", "eval_8k", "manifold_828_loh_w1024", "tiered_loh_kivi_12h_w1024", "doc_kl"),
        ("lfm3", "eval_8k", "manifold_828_loh_w1024", "orig_800h_fixed_w1024", "doc_kl"),
        ("lfm3", "eval_8k", "all6_manifold_4b4b", "all6_tq_mse_nc_4b4b", "doc_kl"),
        ("lfm3", "eval_8k", "all6_manifold_4b4b", "ref_fp8_kv", "doc_kl"),
        # Qwen3 key comparisons
        ("qwen3", "eval_8k", "all_manifold_2b2b", "all_kivi_g256_2b2b", "doc_kl"),
        ("qwen3", "eval_8k", "all_manifold_2b2b", "all_kvquant_1pct_2b2b", "doc_kl"),
        ("qwen3", "eval_8k", "all_manifold_2b2b", "all_tq_mse_nc_skipfl_2b2b", "doc_kl"),
        ("qwen3", "eval_8k", "all_manifold_2b2b", "all_tq_mse_prekn_2b2b", "doc_kl"),
        ("qwen3", "eval_8k", "all_manifold_2b2b", "all_tq_mse_bc_2b2b", "doc_kl"),
        ("qwen3", "eval_8k", "all_manifold_2b2b", "abl_2b2b_postkn", "doc_kl"),
        ("qwen3", "eval_8k", "all_manifold_2b2b", "abl_2b2b_nobc", "doc_kl"),
        ("qwen3", "eval_8k", "all_manifold_2b2b", "abl_2b2b_vscale_ols", "doc_kl"),
        ("qwen3", "eval_8k", "all_manifold_2b2b", "abl_2b2b_no_f1_both", "doc_kl"),
        ("qwen3", "eval_8k", "all_manifold_4b4b", "all_tq_mse_nc_skipfl_4b4b", "doc_kl"),
        ("qwen3", "eval_8k", "all_manifold_4b4b", "ref_fp8_kv", "doc_kl"),
        # Llama key comparisons (honest stored fp8 + 0B RMS!)
        ("llama31", "eval_8k", "all_manifold_2b2b", "all_tq_mse_nc_2b2b", "doc_kl"),
        ("llama31", "eval_8k", "all_manifold_2b2b_0b_rms", "all_tq_mse_nc_2b2b", "doc_kl"),
        ("llama31", "eval_8k", "all_manifold_2b2b", "all_kivi_g256_2b2b", "doc_kl"),
        ("llama31", "eval_8k", "all_manifold_2b2b", "abl_2b2b_nobc", "doc_kl"),
        ("llama31", "eval_8k", "all_manifold_2b2b", "abl_2b2b_vscale_ols", "doc_kl"),
        ("llama31", "eval_8k", "all_manifold_4b4b", "all_tq_mse_nc_4b4b", "doc_kl"),
        # Inkling key comparisons (honest 0B!)
        ("inkling", "eval_8k", "manifold_2b1b_0b", "kivi_g256_2b2b", "doc_kl"),
        ("inkling", "eval_8k", "manifold_2b1b_0b", "tq_mse_nc_2b2b", "doc_kl"),
        ("inkling", "eval_8k", "manifold_2b2b_0b", "tq_mse_nc_2b2b", "doc_kl"),
        ("inkling", "eval_8k", "manifold_2b2b_0b", "kivi_g256_2b2b", "doc_kl"),
        ("inkling", "eval_8k", "manifold_2b1b_0b", "abl_2b1b_no_vnorm_keep_vrms", "doc_kl"),
        ("inkling", "eval_8k", "manifold_2b1b_0b", "abl_2b1b_no_bc", "doc_kl"),
        ("inkling", "eval_8k", "manifold_2b1b_0b", "abl_2b1b_loh_win6_w1024", "doc_kl"),
        ("inkling", "eval_8k", "manifold_4b4b_0b", "ref_fp8_kv", "doc_kl"),
        # Aion-1.0-Instruct-2.3B (21 SWA + 7 QK-norm global, D=128)
        ("aion_2p3b", "eval_8k", "all_manifold_2b2b", "all_kivi_g256_2b2b", "doc_kl"),
        ("aion_2p3b", "eval_8k", "all_manifold_2b2b", "all_tq_mse_nc_2b2b", "doc_kl"),
        ("aion_2p3b", "eval_8k", "all_manifold_2b2b", "all_tq_mse_prekn_2b2b", "doc_kl"),
        ("aion_2p3b", "eval_8k", "all_manifold_2b2b", "all_tq_mse_bc_2b2b", "doc_kl"),
        ("aion_2p3b", "eval_8k", "all_manifold_2b2b", "abl_2b2b_postkn", "doc_kl"),
        ("aion_2p3b", "eval_8k", "all_manifold_2b2b", "abl_2b2b_nobc", "doc_kl"),
        ("aion_2p3b", "eval_8k", "all_manifold_4b4b", "all_tq_mse_nc_4b4b", "doc_kl"),
        # Qwen3.8-27B-FP8 (48 DeltaNet + 16 QK-norm global, D=256)
        ("qwen38_27b", "eval_8k", "all_manifold_2b2b", "all_kivi_g256_2b2b", "doc_kl"),
        ("qwen38_27b", "eval_8k", "all_manifold_2b2b", "all_tq_mse_nc_2b2b", "doc_kl"),
        ("qwen38_27b", "eval_8k", "all_manifold_2b2b", "all_tq_mse_prekn_2b2b", "doc_kl"),
        ("qwen38_27b", "eval_8k", "all_manifold_2b2b", "abl_2b2b_postkn", "doc_kl"),
        ("qwen38_27b", "eval_8k", "all_manifold_2b2b", "abl_2b2b_nobc", "doc_kl"),
        ("qwen38_27b", "eval_8k", "all_manifold_4b4b", "all_tq_mse_nc_4b4b", "doc_kl"),
    ]
    out_list = []
    for mk, sp, a, b, metric in specs:
        md = raw_models.get(mk, {}).get(sp, {})
        if a in md and b in md and metric in md[a] and metric in md[b]:
            pt = mkv.paired_test(md[a][metric], md[b][metric], lower_is_better=True)
            pt.update({"model": mk, "split": sp, "arm_a": a, "arm_b": b, "metric": metric})
            out_list.append(pt)
    if out_list:
        adj = mkv.holm_bonferroni([x["p_value"] for x in out_list])
        for x, ap in zip(out_list, adj):
            x["p_holm"] = ap
    return {f"{x['model']}:{x['arm_a']}_vs_{x['arm_b']}": x for x in out_list}


def main():
    out = {"sources": {}, "models": {}, "paired_tests": {}}
    raw_models = {}
    specs = [
        ("lfm3", "lfm3_paper_results.json", 12288),
        ("qwen3", "qwen3_paper_results.json", 147456),
        ("llama31", "llama31_paper_results.json", 131072),
        ("inkling", "inkling_paper_results.json", 32768),
        ("aion_2p3b", "aion_2p3b_paper_results.json", 14336),
        ("qwen38_27b", "qwen38_27b_paper_results.json", 65536),
    ]
    for key, fname, default_bpt in specs:
        d = load_if_exists(fname)
        if d is None:
            print(f"[MISSING] {fname}")
            continue
        raw_models[key] = d
        out["sources"][key] = str(ROOT / fname)
        sbpt = d.get("stock_bpt", default_bpt)
        m = {
            "model": d["model"],
            "dtype": d.get("dtype", "unknown"),
            "stock_bpt": sbpt,
            "eval_tail": d.get("eval_tail", 2048),
            "key_drop_w": d.get("key_drop_w", 256),
            "stock_8k_ce": round(d["stock_8k_ce"], 5),
            "drop_8k_dkce": round(d["drop_8k_dkce"], 5),
            "eval_8k": {k: fmt_arm(v, sbpt) for k, v in d.get("eval_8k", {}).items()},
            "needle_16k": d.get("needle_16k", {}),
            "adversarial": d.get("adversarial", {}),
            "ruler": d.get("ruler", {}),
            "head_stats": {},
        }
        if "eval_32k" in d and d["eval_32k"]:
            m["stock_32k_ce"] = round(d["stock_32k_ce"], 5)
            m["drop_32k_dkce"] = round(d["drop_32k_dkce"], 5)
            m["eval_32k"] = {k: fmt_arm(v, sbpt) for k, v in d["eval_32k"].items()}
        for hfield in ("ranked_heads_proj_w256", "ranked_heads_proj_w1024", "ranked_heads_raw_w256", "ranked_heads_loh_w256", "ranked_heads_loh_w1024"):
            if d.get(hfield):
                m["head_stats"][hfield] = head_dist_stats(d[hfield])
        out["models"][key] = m
        g256 = m["head_stats"].get("ranked_heads_proj_w256", {}).get("gini")
        print(f"[OK] {key} ({m['dtype']}): {len(m['eval_8k'])} 8K arms, {len(m.get('eval_32k', {}))} 32K arms, proj_w256_gini={g256}")

    out["paired_tests"] = compute_paired_suite(raw_models)
    triton_p = load_if_exists("triton_parity.json")
    if triton_p:
        out["triton_parity"] = triton_p

    dst = ROOT / "verified_numbers.json"
    with open(dst, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {dst} ({len(out['paired_tests'])} paired tests with Holm-Bonferroni correction)")


if __name__ == "__main__":
    main()
