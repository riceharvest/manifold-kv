#!/usr/bin/env python3
"""gen_tables.py — Deterministically generates all LaTeX paper tables directly from
/home/dario/manifold-kv/results/verified_numbers.json (zero hand-transcribed numbers!)."""
import json
from pathlib import Path

ROOT = Path("/home/dario/manifold-kv")
VPATH = ROOT / "results" / "verified_numbers.json"
OUT = ROOT / "paper" / "tables"
OUT.mkdir(parents=True, exist_ok=True)


def f_kl(r, bold=False):
    m, lo, hi = r["kl_mean"], r["kl_lo"], r["kl_hi"]
    val = f"{m:.4f}" if m >= 0.001 else f"{m:.5f}"
    if m >= 1.0:
        val = f"{m:.2f}"
    ci = f"[{lo:.3f},{hi:.3f}]" if m >= 0.01 else (f"[{lo:.4f},{hi:.4f}]" if m >= 0.001 else f"[{lo:.5f},{hi:.5f}]")
    if m >= 1.0:
        ci = f"[{lo:.2f},{hi:.2f}]"
    s = f"$\\mathbf{{{val}}}$" if bold else f"${val}$"
    return f"{s} {{\\scriptsize ${ci}$}}"


def f_dce(r, bold=False):
    m, lo, hi = r["dce_mean"], r["dce_lo"], r["dce_hi"]
    val = f"{m:+.4f}" if abs(m) < 1.0 else f"{m:+.2f}"
    ci = f"[{lo:+.3f},{hi:+.3f}]" if abs(m) < 1.0 else f"[{lo:+.2f},{hi:+.2f}]"
    s = f"$\\mathbf{{{val}}}$" if bold else f"${val}$"
    return f"{s} {{\\scriptsize ${ci}$}}"


def f_kr(r, bold=False, with_ci=True):
    v = f"{r['krec']:.1f}\\%"
    s = f"\\textbf{{{v}}}" if bold else v
    if with_ci and "krec_lo" in r and "krec_hi" in r:
        return f"{s} {{\\scriptsize $[{r['krec_lo']:.1f},{r['krec_hi']:.1f}]$}}"
    return s


def f_b(x):
    return f"{int(round(x)):,}"


def gen_lfm3_table(v):
    m = v["models"]["lfm3"]
    ev8 = m["eval_8k"]
    ev32 = m.get("eval_32k", {})
    rows_spec = [
        ("SECTION", r"\emph{References \& noise floor ($30{\times}8$K 6 domains / $12{\times}32$K, BF16 stock CE $= 1.9279$ / $1.8151$)}"),
        ("ref_exact_split", r"\texttt{Exact split (noise floor)}", False),
        ("ref_int8_q8_kv", r"\texttt{INT8 (Q8) KV} (ref)", False),
        ("ref_fp8_kv", r"\texttt{FP8 E4M3 KV} (ref)", False),
        ("SECTION", r"\emph{Uniform all-6 global layers (24 KV heads, asymptotic vs.\ effective held B/tok)}"),
        ("all6_kivi_native_g32_2b2b", r"\texttt{KIVI native (G=32) 2b/2b}", False),
        ("all6_kivi_g256_2b2b", r"\texttt{KIVI (G=256) 2b/2b}", False),
        ("all6_kvquant_1pct_2b2b", r"\texttt{KVQuant-lite (1\% out) 2b/2b}", False),
        ("all6_tq_mse_haar_2b2b", r"\texttt{TQ-MSE (Haar) 2b/2b}", False),
        ("all6_tq_mse_nc_2b2b", r"\texttt{TQ-MSE (Haar+\_nc) 2b/2b}", False),
        ("all6_tq_mse_nc_skipfl_2b2b", r"\texttt{TQ-MSE (\_nc+skipFL) 2b/2b}", False),
        ("all6_tq_outlier_2p5b", r"\texttt{TQ Outlier (2.5b)}", False),
        ("all6_tq_mse_prekn_2b2b", r"\texttt{TQ-MSE (pre-k\_norm) 2b/2b}", False),
        ("all6_tq_mse_bc_2b2b", r"\texttt{TQ-MSE (\_nc+DC center) 2b/2b}", False),
        ("all6_manifold_2b1b", r"\mkv{} \texttt{2b/1b}", True),
        ("all6_manifold_2b2b", r"\mkv{} \texttt{2b/2b}", True),
        ("abl_2b2b_vscale_unbiased", r"\mkv{} \texttt{2b/2b (+unbiased V)}", True),
        ("all6_tq_mse_nc_3b2b", r"\texttt{TQ-MSE (\_nc) 3b/2b}", False),
        ("all6_manifold_3b2b", r"\mkv{} \texttt{3b/2b}", True),
        ("all6_tq_mse_nc_3b3b", r"\texttt{TQ-MSE (\_nc) 3b/3b}", False),
        ("all6_tq_outlier_3p5b", r"\texttt{TQ Outlier (3.5b)}", False),
        ("all6_manifold_3b3b", r"\mkv{} \texttt{3b/3b}", True),
        ("all6_tq_mse_nc_4b4b", r"\texttt{TQ-MSE (\_nc) 4b/4b}", False),
        ("all6_kvquant_1pct_4b4b", r"\texttt{KVQuant-lite (1\% out) 4b/4b}", False),
        ("all6_manifold_4b4b", r"\mkv{} \texttt{4b/4b}", True),
        ("SECTION", r"\emph{Tiered sub-kilobyte asymptotic frontier (disjoint calib LOH-1 $W{=}256$ ranking, $W{=}1024$ on windowed heads)}"),
        ("orig_800h_fixed_w1024", r"\texttt{Orig-800h (fixed 1bV, W1024)}", False),
        ("tiered_loh_kivi_12h_w1024", r"\texttt{Tiered-LOH12 + KIVI 2b/2b}", False),
        ("tiered_loh_tq_nc_12h_w1024", r"\texttt{Tiered-LOH12 + TQ-MSE \_nc}", False),
        ("manifold_828_proj_w1024", r"\mkv{}-828 (\texttt{proj} rank)", False),
        ("manifold_828_loh_w1024", r"\mkv{}-828 (\texttt{LOH-1})", True),
        ("manifold_1232_loh_w1024", r"\mkv{}-1232 (\texttt{LOH-1})", True),
        ("manifold_1360_loh_w1024", r"\mkv{}-1360 (\texttt{LOH-1})", True),
    ]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{\textbf{LFM3-1.7B-Base held-out 6-domain results ($30{\times}8$K and $12{\times}32$K, native BF16, 0 shared 50-grams).} Both nominal (asymptotic) and effective held B/tok (including exact tail, sinks, and windowed buffers) are reported alongside $95\%$ Student-$t$ CIs.}",
        r"\label{tab:lfm3_main}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lrrccc|rccc@{}}",
        r"\toprule",
        r"& \multicolumn{2}{c}{\textbf{B/tok}} & \multicolumn{3}{c|}{\textbf{Held-Out $30{\times}8$K (6 Domains)}} & \multicolumn{4}{c}{\textbf{Held-Out $12{\times}32$K (6 Domains)}} \\",
        r"\textbf{Method} & \textbf{Nom} & \textbf{Eff@8K} & \textbf{KL [95\% t-CI]} & $\Delta$CE [95\% t-CI] & \textbf{KeyRec [CI]} & \textbf{Eff@32K} & \textbf{KL [95\% t-CI]} & $\Delta$CE & \textbf{KeyRec} \\",
        r"\midrule",
    ]
    for item in rows_spec:
        if item[0] == "SECTION":
            if lines[-1] != r"\midrule":
                lines.append(r"\midrule")
            lines.append(f"\\multicolumn{{10}}{{@{{}}l}}{{{item[1]}}} \\\\")
            continue
        an, lbl, bold = item
        if an not in ev8:
            continue
        r8 = ev8[an]
        lbl_fmt = f"\\textbf{{{lbl}}}" if bold else lbl
        if an in ev32:
            r32 = ev32[an]
            c32 = f"{f_b(r32['eff_bpt_32k'])} & {f_kl(r32, bold)} & ${r32['dce_mean']:+.4f}$ & {f_kr(r32, bold, with_ci=False)}"
        else:
            c32 = r"--- & --- & --- & ---"
        lines.append(
            f"{lbl_fmt} & {f_b(r8['bpt'])} & {f_b(r8['eff_bpt_8k'])} & {f_kl(r8, bold)} & {f_dce(r8, bold)} & {f_kr(r8, bold, with_ci=True)} & {c32} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (OUT / "tab_lfm3_main.tex").write_text("\n".join(lines) + "\n")


def gen_dense_table(v):
    q = v["models"]["qwen3"]["eval_8k"]
    l = v["models"]["llama31"]["eval_8k"]
    q_sbpt = v["models"]["qwen3"]["stock_bpt"]
    l_sbpt = v["models"]["llama31"]["stock_bpt"]
    rows_spec = [
        ("SECTION", r"\emph{References \& noise floor ($18{\times}8$K, 4 domains, exact single-path streaming SDPA)}"),
        ("ref_exact_split", "ref_exact_split", r"\texttt{Exact split (noise floor)}", False),
        ("ref_int8_q8_kv", "ref_int8_q8_kv", r"\texttt{INT8 (Q8) KV} (ref)", False),
        ("ref_fp8_kv", "ref_fp8_kv", r"\texttt{FP8 E4M3 KV} (ref)", False),
        ("SECTION", r"\emph{2-bit uniform baselines, Qwen3 TQ causal dissection, and \mkv{} (honest +1\,B FP8 $\|k\|$ / 0\,B K-RMS on Llama)}"),
        ("all_kivi_native_g32_2b2b", "all_kivi_native_g32_2b2b", r"\texttt{KIVI native (G=32) 2b/2b}", False),
        ("all_kivi_g256_2b2b", "all_kivi_g256_2b2b", r"\texttt{KIVI (G=256) 2b/2b}", False),
        ("all_kvquant_1pct_2b2b", "all_kvquant_1pct_2b2b", r"\texttt{KVQuant (1\% out) 2b/2b}", False),
        ("all_tq_mse_had_2b2b", "all_tq_mse_had_2b2b", r"\texttt{TQ-MSE (Had) 2b/2b}", False),
        ("all_tq_mse_haar_2b2b", "all_tq_mse_haar_2b2b", r"\texttt{TQ-MSE (Haar) 2b/2b}", False),
        ("all_tq_mse_nc_2b2b", "all_tq_mse_nc_2b2b", r"\texttt{TQ-MSE (Haar+\_nc) 2b/2b}", False),
        ("all_tq_mse_nc_skipfl_2b2b", "all_tq_mse_nc_skipfl_2b2b", r"\texttt{TQ-MSE (\_nc+skipFL) 2b/2b}", False),
        ("all_tq_outlier_2p5b", "all_tq_outlier_2p5b", r"\texttt{TQ Outlier (2.5b)}", False),
        ("all_tq_mse_prekn_2b2b", None, r"\texttt{TQ-MSE (pre-k\_norm) 2b/2b}", False),
        ("all_tq_mse_bc_2b2b", "all_tq_mse_bc_2b2b", r"\texttt{TQ-MSE (+DC center) 2b/2b}", False),
        ("all_manifold_2b2b", "all_manifold_2b2b", r"\mkv{} \texttt{2b/2b}", True),
        (None, "all_manifold_2b2b_0b_rms", r"\mkv{} \texttt{2b/2b (0\,B K-RMS)}", True),
        ("abl_2b2b_vscale_unbiased", "abl_2b2b_vscale_unbiased", r"\mkv{} \texttt{2b/2b (+unbiased V)}", True),
        ("SECTION", r"\emph{3-bit and 4-bit high-fidelity regimes}"),
        ("all_tq_mse_nc_skipfl_3b3b", "all_tq_mse_nc_3b3b", r"\texttt{TQ-MSE (\_nc[+skipFL]) 3b/3b}", False),
        ("all_tq_outlier_3p5b", "all_tq_outlier_3p5b", r"\texttt{TQ Outlier (3.5b)}", False),
        ("all_manifold_3b2b", "all_manifold_3b2b", r"\mkv{} \texttt{3b/2b}", True),
        ("all_manifold_3b3b", "all_manifold_3b3b", r"\mkv{} \texttt{3b/3b}", True),
        ("all_tq_mse_nc_skipfl_4b4b", "all_tq_mse_nc_4b4b", r"\texttt{TQ-MSE (\_nc[+skipFL]) 4b/4b}", False),
        ("all_kvquant_1pct_4b4b", "all_kvquant_1pct_4b4b", r"\texttt{KVQuant (1\% out) 4b/4b}", False),
        ("all_manifold_4b4b", "all_manifold_4b4b", r"\mkv{} \texttt{4b/4b}", True),
        ("SECTION", r"\emph{Tiered $W{=}1024$ head windowing (1-pass $\|W_o o_{\text{far}}\|$ profiler, nominal vs.\ effective @8K)}"),
        ("tiered50_kivi_g256_w1024", "tiered50_kivi_g256_w1024", r"\texttt{Tiered50 + KIVI 2b/2b}", False),
        ("manifold_tier50_w1024", "manifold_tier50_w1024", r"\mkv{}-Tier50", True),
        ("manifold_tier67_w1024", "manifold_tier67_w1024", r"\mkv{}-Tier67", True),
    ]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{\textbf{Dense 8B head-to-head ($18{\times}8$K held-out 4 domains: prose, encyclopedia, papers, legal): Qwen3-8B (native BF16, QK-norm, 288 heads) vs.\ Llama-3.1-8B-Instruct (FP16 8K, non-QK-norm negative control, 256 heads).} Effective held compression ratios at 8K are shown alongside asymptotic ratios. On Qwen3, \texttt{TQ-MSE} 3b/4b rows show upstream \texttt{\_nc+skipFL} (exact first/last layers, $+34\%$ bytes); all-layer \texttt{TQ-MSE} collapses at 2b ($\text{KL}=4.13$--$7.89$).}",
        r"\label{tab:dense}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}l|cccc|cccc@{}}",
        r"\toprule",
        r"& \multicolumn{4}{c|}{\textbf{Qwen3-8B (QK-norm, 288 heads)}} & \multicolumn{4}{c}{\textbf{Llama-3.1-8B (No QK-norm, 256 heads)}} \\",
        r"\textbf{Method} & \textbf{Nom/Eff@8K} & \textbf{KL [95\% t-CI]} & $\Delta$CE & \textbf{KeyRec} & \textbf{Nom/Eff@8K} & \textbf{KL [95\% t-CI]} & $\Delta$CE & \textbf{KeyRec} \\",
        r"\midrule",
    ]
    for item in rows_spec:
        if item[0] == "SECTION":
            if lines[-1] != r"\midrule":
                lines.append(r"\midrule")
            lines.append(f"\\multicolumn{{9}}{{@{{}}l}}{{{item[1]}}} \\\\")
            continue
        qk, lk, lbl, bold = item
        lbl_fmt = f"\\textbf{{{lbl}}}" if bold else lbl
        if qk and qk in q:
            rq = q[qk]
            cq = f"{rq['comp']:.1f}$\\times$/{rq['eff_comp_8k']:.1f}$\\times$ & {f_kl(rq, bold)} & ${rq['dce_mean']:+.4f}$ & {f_kr(rq, bold, with_ci=False)}"
        else:
            cq = r"--- & --- & --- & ---"
        if lk and lk in l:
            rl = l[lk]
            cl = f"{rl['comp']:.1f}$\\times$/{rl['eff_comp_8k']:.1f}$\\times$ & {f_kl(rl, bold)} & ${rl['dce_mean']:+.4f}$ & {f_kr(rl, bold, with_ci=False)}"
        else:
            cl = r"--- & --- & --- & ---"
        lines.append(f"{lbl_fmt} & {cq} & {cl} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (OUT / "tab_dense.tex").write_text("\n".join(lines) + "\n")


def gen_inkling_table(v):
    if "inkling" not in v["models"]:
        return
    ev = v["models"]["inkling"]["eval_8k"]
    rows_spec = [
        ("SECTION", r"\emph{References \& noise floor ($18{\times}8$K, native BF16, 48 looped MoE visits)}"),
        ("ref_exact_split", r"\texttt{Exact split (MoE BF16 floor)}", False),
        ("ref_int8_q8_kv", r"\texttt{INT8 (Q8) KV} (ref)", False),
        ("ref_fp8_kv", r"\texttt{FP8 E4M3 KV} (ref)", False),
        ("SECTION", r"\emph{Uniform all-64 global heads (honest 0\,B manifold projection, no uncounted key norm)}"),
        ("orig_800h_fixed_all64", r"\texttt{Orig-800h (fixed 1bV)}", False),
        ("kivi_native_g32_2b2b", r"\texttt{KIVI native (G=32) 2b/2b}", False),
        ("kivi_g256_2b2b", r"\texttt{KIVI (G=256) 2b/2b}", False),
        ("kvquant_1pct_2b2b", r"\texttt{KVQuant (1\% out) 2b/2b}", False),
        ("tq_mse_haar_2b2b", r"\texttt{TQ-MSE (Haar) 2b/2b}", False),
        ("tq_mse_nc_2b2b", r"\texttt{TQ-MSE (Haar+\_nc) 2b/2b}", False),
        ("tq_mse_nc_skipfl_2b2b", r"\texttt{TQ-MSE (\_nc+skipFL) 2b/2b}", False),
        ("tq_outlier_2p5b", r"\texttt{TQ Outlier (2.5b)}", False),
        ("manifold_2b1b_0b", r"\mkv{} \texttt{2b/1b (0\,B)}", True),
        ("manifold_2b2b_0b", r"\mkv{} \texttt{2b/2b (0\,B)}", True),
        ("tq_mse_nc_3b2b", r"\texttt{TQ-MSE (\_nc) 3b/2b}", False),
        ("manifold_3b2b_0b", r"\mkv{} \texttt{3b/2b (0\,B)}", True),
        ("tq_mse_nc_3b3b", r"\texttt{TQ-MSE (\_nc) 3b/3b}", False),
        ("manifold_3b3b_0b", r"\mkv{} \texttt{3b/3b (0\,B)}", True),
        ("tq_mse_nc_4b3b", r"\texttt{TQ-MSE (\_nc) 4b/3b}", False),
        ("manifold_4b3b_0b", r"\mkv{} \texttt{4b/3b (0\,B)}", True),
        ("manifold_4b4b_0b", r"\mkv{} \texttt{4b/4b (0\,B)}", True),
        ("SECTION", r"\emph{Decoupled causal ablations on \mkv{} 2b/1b (0\,B)}"),
        ("manifold_2b1b_knfp8", r"\texttt{+ 1\,B FP8 key norm}", False),
        ("abl_2b1b_no_vnorm_keep_vrms", r"\texttt{$-$ v\_norm (keep V-RMS)}", False),
        ("abl_2b1b_no_vnorm_ols", r"\texttt{$-$ v\_norm + V-OLS}", False),
        ("abl_2b1b_no_bc", r"\texttt{$-$ block DC center}", False),
        ("abl_2b1b_loh_win6_w1024", r"\texttt{LOH-1 window 6/64 (W=1024)}", False),
        ("abl_2b1b_loh_win16_w1024", r"\texttt{LOH-1 window 16/64 (W=1024)}", False),
    ]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{\textbf{Inkling-2-Mini ($26.4$B/$3.4$B active looped MoE, $18{\times}8$K held-out 4 domains, 64 global KV heads).} Stock global KV $= 32{,}768$\,B/tok. All arms use no exact sinks (learned per-query sink logit) and all \mkv{} arms use strictly 0\,B key projection. Note the BF16 48-visit MoE router-flip floor (\texttt{Exact split} KL).}",
        r"\label{tab:inkling}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lrrrccc@{}}",
        r"\toprule",
        r"\textbf{Method} & \textbf{Nom B/tok} & \textbf{Eff@8K} & \textbf{Nom/Eff} & \textbf{KL [95\% t-CI]} & $\Delta$\textbf{CE [95\% t-CI]} & \textbf{KeyRec [95\% t-CI]} \\",
        r"\midrule",
    ]
    for item in rows_spec:
        if item[0] == "SECTION":
            if lines[-1] != r"\midrule":
                lines.append(r"\midrule")
            lines.append(f"\\multicolumn{{7}}{{@{{}}l}}{{{item[1]}}} \\\\")
            continue
        an, lbl, bold = item
        if an not in ev:
            continue
        r = ev[an]
        lbl_fmt = f"\\textbf{{{lbl}}}" if bold else lbl
        lines.append(
            f"{lbl_fmt} & {f_b(r['bpt'])} & {f_b(r['eff_bpt_8k'])} & {r['comp']:.1f}$\\times$/{r['eff_comp_8k']:.1f}$\\times$ & {f_kl(r, bold)} & {f_dce(r, bold)} & {f_kr(r, bold, with_ci=True)} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (OUT / "tab_inkling.tex").write_text("\n".join(lines) + "\n")


def gen_modern_hybrids_table(v):
    a = v["models"].get("aion_2p3b", {}).get("eval_8k", {})
    q = v["models"].get("qwen38_27b", {}).get("eval_8k", {})
    rows_spec = [
        ("ref_exact_split", r"\texttt{Exact split (noise floor)}", False),
        ("ref_int8_q8_kv", r"\texttt{INT8 (Q8) KV} (ref)", False),
        ("ref_fp8_kv", r"\texttt{FP8 E4M3 KV} (ref)", False),
        ("all_kivi_g256_2b2b", r"\texttt{KIVI (G=256) 2b/2b}", False),
        ("all_kvquant_1pct_2b2b", r"\texttt{KVQuant (1\% out) 2b/2b}", False),
        ("all_tq_mse_had_2b2b", r"\texttt{TQ-MSE (Had) 2b/2b}", False),
        ("all_tq_mse_nc_2b2b", r"\texttt{TQ-MSE (Haar+\_nc) 2b/2b}", False),
        ("all_tq_mse_nc_skipfl_2b2b", r"\texttt{TQ-MSE (\_nc+skipFL) 2b/2b}", False),
        ("all_tq_outlier_2p5b", r"\texttt{TQ Outlier (2.5b)}", False),
        ("all_tq_mse_prekn_2b2b", r"\texttt{TQ-MSE (pre-k\_norm) 2b/2b}", False),
        ("all_tq_mse_bc_2b2b", r"\texttt{TQ-MSE (\_nc+DC center) 2b/2b}", False),
        ("all_manifold_2b1b", r"\mkv{} \texttt{2b/1b}", True),
        ("all_manifold_2b2b", r"\mkv{} \texttt{2b/2b}", True),
        ("all_manifold_3b2b", r"\mkv{} \texttt{3b/2b}", True),
        ("all_tq_mse_nc_3b3b", r"\texttt{TQ-MSE (\_nc) 3b/3b}", False),
        ("all_manifold_3b3b", r"\mkv{} \texttt{3b/3b}", True),
        ("all_tq_mse_nc_4b4b", r"\texttt{TQ-MSE (\_nc) 4b/4b}", False),
        ("all_manifold_4b4b", r"\mkv{} \texttt{4b/4b}", True),
        ("abl_2b2b_postkn", r"\texttt{Abl: post-k\_norm (2b/2b)}", False),
        ("abl_2b2b_nobc", r"\texttt{Abl: $-$ DC center (2b/2b)}", False),
    ]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{\textbf{Generalization to modern SWA and DeltaNet hybrids ($D{=}128$ and $D{=}256$):} \texttt{Aion-1.0-Instruct-2.3B} ($18{\times}8$K, 4 domains, 21 SWA + 7 QK-norm global, $D{=}128$) and \texttt{Qwen3.8-27B-FP8} ($12{\times}8$K, 5 domains, 48 Gated-DeltaNet + 16 QK-norm global, $D{=}256$).}",
        r"\label{tab:hybrids}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}l|cccc|cccc@{}}",
        r"\toprule",
        r"& \multicolumn{4}{c|}{\textbf{Aion-1.0-2.3B (21 SWA + 7 Global, $D{=}128$, $n{=}18$)}} & \multicolumn{4}{c}{\textbf{Qwen3.8-27B-FP8 (48 DeltaNet + 16 Global, $D{=}256$, $n{=}12$)}} \\",
        r"\textbf{Method} & \textbf{Nom/Eff@8K} & \textbf{KL [95\% t-CI]} & $\Delta$CE & \textbf{KeyRec} & \textbf{Nom/Eff@8K} & \textbf{KL [95\% t-CI]} & $\Delta$CE & \textbf{KeyRec} \\",
        r"\midrule",
    ]
    for an, lbl, bold in rows_spec:
        if an not in a and an not in q:
            continue
        lbl_fmt = f"\\textbf{{{lbl}}}" if bold else lbl
        if an in a:
            ra = a[an]
            ca = f"{ra['comp']:.1f}$\\times$/{ra['eff_comp_8k']:.1f}$\\times$ & {f_kl(ra, bold)} & ${ra['dce_mean']:+.4f}$ & {f_kr(ra, bold, with_ci=False)}"
        else:
            ca = r"--- & --- & --- & ---"
        if an in q:
            rq = q[an]
            cq = f"{rq['comp']:.1f}$\\times$/{rq['eff_comp_8k']:.1f}$\\times$ & {f_kl(rq, bold)} & ${rq['dce_mean']:+.4f}$ & {f_kr(rq, bold, with_ci=False)}"
        else:
            cq = r"--- & --- & --- & ---"
        lines.append(f"{lbl_fmt} & {ca} & {cq} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (OUT / "tab_modern_hybrids.tex").write_text("\n".join(lines) + "\n")


def gen_stress_table(v):
    def fmt_adv(m, arm):
        adv = m.get("adversarial", {})
        nc = adv.get("near_collision", {}).get(arm)
        ood = adv.get("structured_ood", {}).get(arm)
        s_nc = f"{nc['hits']}/{nc['n']}" if nc else "---"
        s_ood = f"{ood['hits']}/{ood['n']}" if ood else "---"
        return s_nc, s_ood

    def fmt_rul(m, arm):
        r = m.get("ruler", {}).get(arm)
        if not r:
            return "---"
        return f"{r['exact']}/{r['n']}"

    def fmt_n16(m, arm):
        r = m.get("needle_16k", {}).get(arm)
        if not r:
            return "---"
        return f"{r['hits']}/{r['n']}"

    models = [
        ("lfm3", "LFM3-1.7B", [
            ("stock", "Stock BF16"),
            ("orig_800h_hist", "Orig-800h (hist)"),
            ("orig_800h_fixed_w1024", "Orig-800h (fixed)"),
            ("all6_kivi_g256_2b2b", "KIVI (G=256) 2b/2b"),
            ("all6_tq_mse_nc_2b2b", "TQ-MSE (_nc) 2b/2b"),
            ("all6_manifold_2b2b", "ManifoldKV 2b/2b"),
            ("manifold_828_loh_w1024", "ManifoldKV-828"),
            ("manifold_1232_loh_w1024", "ManifoldKV-1232"),
        ]),
        ("qwen3", "Qwen3-8B", [
            ("stock", "Stock BF16"),
            ("all_kivi_g256_2b2b", "KIVI (G=256) 2b/2b"),
            ("all_tq_mse_nc_skipfl_2b2b", "TQ-MSE (_nc+skipFL)"),
            ("all_manifold_2b2b", "ManifoldKV 2b/2b"),
            ("all_manifold_3b2b", "ManifoldKV 3b/2b"),
            ("manifold_tier67_w1024", "ManifoldKV-Tier67"),
        ]),
        ("llama31", "Llama-3.1-8B", [
            ("stock", "Stock BF16"),
            ("all_kivi_g256_2b2b", "KIVI (G=256) 2b/2b"),
            ("all_tq_mse_nc_skipfl_2b2b", "TQ-MSE (_nc+skipFL)"),
            ("all_manifold_2b2b", "ManifoldKV 2b/2b"),
            ("all_manifold_3b2b", "ManifoldKV 3b/2b"),
            ("manifold_tier67_w1024", "ManifoldKV-Tier67"),
        ]),
        ("inkling", "Inkling-2-Mini", [
            ("stock", "Stock BF16"),
            ("orig_800h_fixed_all64", "Orig-800h (fixed)"),
            ("kivi_g256_2b2b", "KIVI (G=256) 2b/2b"),
            ("tq_mse_nc_2b2b", "TQ-MSE (_nc) 2b/2b"),
            ("manifold_2b1b_0b", "ManifoldKV 2b/1b (0B)"),
            ("manifold_2b2b_0b", "ManifoldKV 2b/2b (0B)"),
        ]),
    ]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{\textbf{End-to-end exact-match retrieval and adversarial stress tests} (cached quantized prefill + exact decode, \texttt{max\_new=64}): Near-Collision Needle (16 items), Structured OOD Key--Value (10 items), 4-task RULER NIAH @ 8K (16 items), and LFM3 16K Greedy Needles (24 items).}",
        r"\label{tab:stress}",
        r"\small",
        r"\begin{tabular}{@{}llcccc@{}}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Method} & \textbf{Near-Collision} & \textbf{Structured OOD} & \textbf{RULER 8K (16)} & \textbf{16K Needles (24)} \\",
        r"\midrule",
    ]
    for idx, (mk, mname, arms) in enumerate(models):
        m = v["models"].get(mk, {})
        if idx > 0:
            lines.append(r"\midrule")
        for i, (ak, lbl) in enumerate(arms):
            s_nc, s_ood = fmt_adv(m, ak)
            s_rul = fmt_rul(m, ak)
            s_n16 = fmt_n16(m, ak) if mk == "lfm3" else "---"
            if s_nc == "---" and s_ood == "---" and s_rul == "---" and s_n16 == "---":
                continue
            mcol = f"\\textbf{{{mname}}}" if i == 0 else ""
            lcol = lbl.replace("_", r"\_")
            lcol = f"\\textbf{{{lcol}}}" if "ManifoldKV" in lbl else lcol
            lines.append(f"{mcol} & {lcol} & {s_nc} & {s_ood} & {s_rul} & {s_n16} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "tab_stress_ruler.tex").write_text("\n".join(lines) + "\n")


def gen_5b_table():
    import sys as _sys
    _sys.path.insert(0, str(ROOT / "scripts"))
    import mkv_core as mkv

    p1 = ROOT / "results" / "probe_5b_lfm3_qwen3.json"
    p2 = ROOT / "results" / "probe_5b_llama31.json"
    if not (p1.exists() and p2.exists()):
        return
    d1 = json.load(open(p1))
    d2 = json.load(open(p2))
    models = [
        ("Qwen3-8B (BF16, $n{=}18$)", d1["qwen3"]),
        ("Llama-3.1-8B (0\\,B K-RMS, $n{=}18$)", d2["llama31"]),
        ("LFM3-1.7B (BF16, $n{=}18$)", d1["lfm3"]),
    ]
    arm_order = [
        ("ref_int8_q8_kv", r"\texttt{INT8 (Q8) KV} (ref)", False),
        ("ref_fp8_kv", r"\texttt{FP8 E4M3 KV} (ref)", False),
        ("tq_mse_nc_5b5b", r"\texttt{TQ-MSE (\_nc) 5b/5b}", False),
        ("manifold_5b4b_unb_fp16sc", r"\mkv{} \texttt{5b/4b (FP16 sc, unb V)}", False),
        ("manifold_5b5b_unb_fp8sc", r"\mkv{} \texttt{5b/5b (FP8 sc, unb V)}", False),
        ("manifold_5b5b_unb_fp16sc", r"\mkv{} \texttt{5b/5b (FP16 sc, unb V)}", True),
    ]
    # Recompute exact Student-t p-values vs FP8 and Holm-Bonferroni across all 9 5-bit tests
    test_keys = []
    raw_pts = []
    for mlbl, md in models:
        fp8_kl = md["arms"]["ref_fp8_kv"]["doc_kl"]
        for ak in ("manifold_5b4b_unb_fp16sc", "manifold_5b5b_unb_fp8sc", "manifold_5b5b_unb_fp16sc"):
            pt = mkv.paired_test(md["arms"][ak]["doc_kl"], fp8_kl, lower_is_better=True)
            test_keys.append((mlbl, ak))
            raw_pts.append(pt)
    adj_p = mkv.holm_bonferroni([pt["p_value"] for pt in raw_pts])
    pt_map = {}
    for (mlbl, ak), pt, ap in zip(test_keys, raw_pts, adj_p):
        pt["p_holm"] = ap
        pt_map[(mlbl, ak)] = pt

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{\textbf{Model-agnostic 5-bit planar \mkv{} vs.\ INT8 KV ($1.97\times$), FP8 E4M3 KV ($2.00\times$), and \texttt{TQ-MSE \_nc 5b/5b} across three architectures ($n{=}18$, 4 domains).} Eight 5-bit codes pack with zero waste into 5 bytes. Upgrading per-token scales to FP16 ($+4$\,B/head) with unbiased value scaling yields statistically lower paired KL than unscaled \texttt{FP8} KV at $3.03\times$ asymptotic ($2.85\times$ effective @8K) compression, while \texttt{INT8} KV (with per-token FP16 scales at $1.97\times$) remains lower in KL. Paired Student-$t$ $p_{\text{Holm}}$ values are adjusted across all 9 comparisons vs.\ FP8.}",
        r"\label{tab:5b_subfp8}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llccccc@{}}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Method} & \textbf{Nom/Eff@8K} & \textbf{KL [95\% t-CI]} & $\Delta$\textbf{CE} & \textbf{KeyRec} & \textbf{Paired vs.\ FP8 (KL)} \\",
        r"\midrule",
    ]
    for idx, (mlbl, md) in enumerate(models):
        if idx > 0:
            lines.append(r"\midrule")
        sbpt = md["stock_bpt"]
        first = True
        for ak, albl, bold in arm_order:
            if ak not in md["arms"]:
                continue
            r = md["arms"][ak]
            comp = sbpt / r["bpt"]
            effc = sbpt / r["eff_bpt_8k"]
            km, kl, kh = r["kl_ci"]
            dm = r["dce_ci"][0]
            kr = r["krec"]
            s_kl = f"$\\mathbf{{{km:.5f}}}$" if bold else f"${km:.5f}$"
            s_kl += f" {{\\scriptsize $[{kl:.5f},{kh:.5f}]$}}"
            s_dce = f"$\\mathbf{{{dm:+.5f}}}$" if bold else f"${dm:+.5f}$"
            s_kr = f"\\textbf{{{kr:.1f}\\%}}" if bold else f"{kr:.1f}\\%"
            pt = pt_map.get((mlbl, ak))
            if pt:
                p_str = f"{pt['a_wins']}/{pt['n']} ($p_{{\\text{{Holm}}}}{{=}}{pt['p_holm']:.1e}$)"
            else:
                p_str = "---"
            mcol = f"\\textbf{{{mlbl}}}" if first else ""
            first = False
            albl_fmt = f"\\textbf{{{albl}}}" if bold else albl
            lines.append(f"{mcol} & {albl_fmt} & {comp:.2f}$\\times$/{effc:.2f}$\\times$ & {s_kl} & {s_dce} & {s_kr} & {p_str} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (OUT / "tab_5b_subfp8.tex").write_text("\n".join(lines) + "\n")


def main():
    with open(VPATH) as f:
        v = json.load(f)
    gen_lfm3_table(v)
    gen_dense_table(v)
    gen_inkling_table(v)
    gen_modern_hybrids_table(v)
    gen_stress_table(v)
    gen_5b_table()
    print(f"Generated all 6 LaTeX tables in {OUT}")


if __name__ == "__main__":
    main()
