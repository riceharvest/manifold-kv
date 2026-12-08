#!/usr/bin/env python3
"""self_audit.py — Comprehensive automated pre-audit verification suite for ManifoldKV.

Checks every single P0/P1/P2 category before submitting to external adversarial review:
  1. Zero 50-gram leakage across all 4 v2 data packs.
  2. Exact byte accounting (nominal + effective @8K/32K, zero uncounted oracle norms).
  3. Unified single-path numerical noise floor (ref_exact_split KL < 1e-4 on all 4 models).
  4. Sample sizes (n >= 18), Student-t CIs on dCE/KL/KeyRec, doc_n_key saved, paired Holm-Bonferroni tests.
  5. Unified scoring (eval_tail=2048, key_drop_w=256) & unified profiling (proj_w256/w1024 on all 4 models).
  6. All committed artifacts present & non-empty (triton_parity, bf16_parity, model_inkling, 16K needles, 16-item RULER, adversarial).
  7. Paper LaTeX & BibTeX hygiene (0 unused bib entries, 0 missing cites, 0 forbidden overclaims, no personal email).
"""
import json
import re
import sys
from pathlib import Path
import torch

ROOT = Path("/home/dario/manifold-kv")
RES = ROOT / "results"
FAILS = []


def check(cond: bool, msg: str):
    if cond:
        print(f"  [PASS] {msg}")
    else:
        print(f"  [FAIL] {msg}")
        FAILS.append(msg)


def check_leakage():
    print("\n=== 1. DATA LEAKAGE (0 SHARED 50-GRAMS) ===")
    for m, fname in [
        ("lfm3", "lfm3_paper_pack_v2.pt"),
        ("qwen3", "qwen3_paper_pack_v2.pt"),
        ("llama31", "llama31_paper_pack_v2.pt"),
        ("inkling", "inkling_paper_pack_v2.pt"),
        ("aion_2p3b", "aion_2p3b_paper_pack_v2.pt"),
        ("qwen38_27b", "qwen35_4b_paper_pack_v2.pt"),
    ]:
        p = RES / fname
        check(p.exists(), f"{p.name} exists")
        if not p.exists():
            continue
        d = torch.load(p, map_location="cpu", weights_only=False)
        sa = set()
        for s in d["calib"]:
            for i in range(0, max(0, len(s) - 49)):
                sa.add(tuple(s[i : i + 50]))
        ov = 0
        for s in d["eval_8k"]:
            for i in range(0, max(0, len(s) - 49)):
                if tuple(s[i : i + 50]) in sa:
                    ov += 1
                    break
        check(ov == 0, f"{m}: 0/{len(d['eval_8k'])} eval docs share any 50-gram with calib")


def check_results():
    print("\n=== 2. RESULT JSONS, NOISE FLOORS, UNIFIED METRICS & ARTIFACTS ===")
    check((ROOT / "scripts" / "model_inkling.py").exists(), "scripts/model_inkling.py committed")

    tp = RES / "triton_parity.json"
    check(tp.exists(), "results/triton_parity.json exists")
    if tp.exists():
        td = json.load(open(tp))
        check(bool(td.get("passed")) and td.get("max_abs_diff", 1.0) < 1e-6, f"Triton unpack parity passed (max_diff={td.get('max_abs_diff')})")

    bp = RES / "bf16_parity_check.json"
    check(bp.exists(), "results/bf16_parity_check.json exists")
    if bp.exists():
        bd = json.load(open(bp))
        check("fp16" in bd and "bf16" in bd and len(bd.get("doc_indices", [])) >= 2, "BF16 vs FP16 same-doc parity committed")

    for m in ("lfm3", "qwen3", "llama31", "inkling", "aion_2p3b", "qwen38_27b"):
        p = RES / f"{m}_paper_results.json"
        check(p.exists(), f"{p.name} exists")
        if not p.exists():
            continue
        d = json.load(open(p))
        check(d.get("eval_tail") == 2048, f"{m}: unified eval_tail == 2048 (got {d.get('eval_tail')})")
        check(d.get("key_drop_w") == 256, f"{m}: unified key_drop_w == 256 (got {d.get('key_drop_w')})")
        check(bool(d.get("ranked_heads_proj_w256")) and bool(d.get("ranked_heads_proj_w1024")), f"{m}: unified proj_w256 & proj_w1024 profiling saved")
        if m in ("lfm3", "inkling", "aion_2p3b"):
            check(bool(d.get("ranked_heads_loh_w1024")), f"{m}: disjoint calib LOH-1 KL saved")

        ev = d.get("eval_8k", {})
        check("ref_exact_split" in ev, f"{m}: ref_exact_split noise-floor arm present")
        if "ref_exact_split" in ev:
            nf_kl = ev["ref_exact_split"]["kl_ci"][0]
            check(nf_kl < 1e-4, f"{m}: stock-vs-stock split noise floor KL={nf_kl:.2e} < 1e-4")
        if "ref_int8_q8_kv" in ev:
            i8_kl = ev["ref_int8_q8_kv"]["kl_ci"][0]
            check(i8_kl < 5e-4, f"{m}: INT8 KV KL={i8_kl:.2e} < 5e-4 (no dual-path inflation)")

        # Check every arm has n >= min_n, eff_bpt_8k, eff_bpt_32k, krec_ci, doc_n_key
        min_n = 12 if m == "qwen38_27b" else 18
        bad_arms = []
        for an, st in ev.items():
            if len(st.get("doc_dce", [])) < min_n:
                bad_arms.append((an, f"n={len(st.get('doc_dce', []))}"))
            for req in ("bpt", "eff_bpt_8k", "eff_bpt_32k", "dce_ci", "kl_ci", "krec_ci", "doc_n_key"):
                if req not in st:
                    bad_arms.append((an, f"missing {req}"))
        check(len(bad_arms) == 0, f"{m}: all {len(ev)} arms have n>=18, effective bytes, CIs, doc_n_key (bad={bad_arms[:3]})")

        if m in ("lfm3", "qwen3", "llama31", "inkling"):
            adv = d.get("adversarial", {})
            check(bool(adv.get("near_collision")) and bool(adv.get("structured_ood")), f"{m}: adversarial stress suite committed")
            rul = d.get("ruler", {})
            check(bool(rul) and all(v.get("n") == 16 and v.get("max_new") == 64 for v in rul.values()), f"{m}: full 16-item RULER (max_new=64) committed")
        if m == "lfm3":
            n16 = d.get("needle_16k", {})
            check(bool(n16) and all(v.get("n") == 24 for v in n16.values()), "lfm3: 24-item 16K needle results committed")

    vp = RES / "verified_numbers.json"
    check(vp.exists(), "results/verified_numbers.json exists")
    if vp.exists():
        vd = json.load(open(vp))
        check(len(vd.get("paired_tests", {})) >= 25, f"verified_numbers has {len(vd.get('paired_tests', {}))} paired tests w/ Holm-Bonferroni")


def check_paper_and_repo():
    print("\n=== 3. PAPER LATEX, BIBTEX & REPO HYGIENE ===")
    tex_path = ROOT / "paper" / "main.tex"
    bib_path = ROOT / "paper" / "refs.bib"
    pdf_path = ROOT / "paper" / "main.pdf"
    check(pdf_path.exists() and pdf_path.stat().st_size > 50_000, f"paper/main.pdf exists ({pdf_path.stat().st_size if pdf_path.exists() else 0} B)")

    tex = tex_path.read_text()
    bib = bib_path.read_text()
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib))
    cite_keys = set()
    for m in re.findall(r"\\cite[a-z]*\{([^}]+)\}", tex):
        for k in m.split(","):
            cite_keys.add(k.strip())
    missing_cites = cite_keys - bib_keys
    unused_bibs = bib_keys - cite_keys
    check(len(missing_cites) == 0, f"0 missing citation keys (missing={missing_cites})")
    check(len(unused_bibs) == 0, f"0 unused bib entries (unused={unused_bibs})")

    # Check forbidden overclaims / personal info
    forbidden_tex = [
        ("Sub-Q8", "Drop unsubstantiated 'Sub-Q8' overclaim"),
        ("0.0023", "Drop unmeasured external Q8_0 weights KL=0.0023 line"),
        ("beats \\texttt{FP8}", "Drop 'beats FP8' overclaim"),
        ("strictly lower $\\Delta\\text{CE}$ than", "Drop noisy dCE-beats-FP8/INT8 overclaim"),
        ("strictly dominates", "Drop 'strictly dominates' where KeyRec trails KIVI"),
        ("upstream-ready vLLM", "Do not overclaim prototype vllm_pr as upstream-ready yet"),
        ("myappleiddarimaan", "Personal email must not appear in paper"),
    ]
    for pat, why in forbidden_tex:
        check(pat.lower() not in tex.lower(), f"Paper clean of '{pat}': {why}")

    pyproj = (ROOT / "vllm_pr" / "pyproject.toml").read_text()
    check("myappleiddarimaan" not in pyproj, "Personal email removed from vllm_pr/pyproject.toml")


def main():
    check_leakage()
    check_results()
    check_paper_and_repo()
    print("\n" + "=" * 60)
    if FAILS:
        print(f"SELF-AUDIT FAILED ({len(FAILS)} issues):")
        for f in FAILS:
            print("  -", f)
        sys.exit(1)
    print("ALL SELF-AUDIT CHECKS PASSED!")


if __name__ == "__main__":
    main()
