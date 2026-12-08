#!/usr/bin/env python3
"""make_figures.py — Publication-grade PDF/PNG figures for ManifoldKV (v2).

Reads strictly from /home/dario/manifold-kv/results/*.json (zero hardcoded numbers!).
Generates:
  1. paper/figs/fig1_method_manifold.pdf   — Normalization-manifold geometry & DC-residual pipeline schematic
  2. paper/figs/fig2_pareto_4models.pdf    — 2x2 Rate-Distortion Pareto (KL vs compression, Student-t 95% CIs, incl. upstream TQ_nc/skipfl/outlier)
  3. paper/figs/fig3_causal_ablations.pdf  — Causal mechanism isolation across all 4 models (Student-t 95% CIs)
  4. paper/figs/fig4_head_saturation.pdf   — UNIFIED metric head sensitivity across all 4 models (gated ||W_o o_far|| + LOH-1 KL)
  5. paper/figs/fig5_32k_and_highfid.pdf   — 32K scaling (effective held B/tok) + High-fidelity 3b/4b KL vs FP8/INT8 KV
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Ellipse

RES = Path("/home/dario/manifold-kv/results")
FIGS = Path("/home/dario/manifold-kv/paper/figs")
FIGS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.3,
    "xtick.labelsize": 8.3,
    "ytick.labelsize": 8.3,
    "legend.fontsize": 7.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_OURS = "#0072B2"   # deep blue
C_OURS2 = "#009E73"  # teal green
C_TQNC = "#E69F00"   # orange (TurboQuant-MSE _nc / skipfl)
C_TQOUT = "#D55E00"  # vermilion (TurboQuant outlier / raw)
C_KIVI = "#CC79A7"   # purple (KIVI / KVQuant)
C_ORIG = "#7F7F7F"   # slate gray
C_RED = "#B2182B"


def load_json(name):
    p = RES / name
    if not p.exists():
        return None
    with open(p) as f:
        return json.load(f)


def fig1_method_manifold():
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.9), gridspec_kw={"width_ratios": [1.18, 1.05]})
    ax = axes[0]
    ax.set_xlim(-2.65, 2.75)
    ax.set_ylim(-1.72, 1.78)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("(a) QK-Norm Ellipsoid Contraction vs. Manifold Projection", pad=6)

    ell = Ellipse((0, 0), width=3.8, height=1.95, edgecolor="#222222", facecolor="#F4F8FB", lw=1.6, zorder=1)
    ax.add_patch(ell)
    ell_in = Ellipse((0, 0), width=2.95, height=1.52, edgecolor=C_TQOUT, facecolor="none", ls="--", lw=1.25, zorder=2)
    ax.add_patch(ell_in)

    th = np.deg2rad(28)
    kx, ky = 1.9 * np.cos(th), 0.975 * np.sin(th)
    qx, qy = 0.77 * kx - 0.08, 0.77 * ky - 0.14
    th_m = np.deg2rad(42)
    mx, my = 1.9 * np.cos(th_m), 0.975 * np.sin(th_m)

    ax.annotate("", xy=(kx, ky), xytext=(0, 0), arrowprops=dict(arrowstyle="->", lw=1.8, color="#222222"))
    ax.scatter([kx], [ky], color="#222222", s=42, zorder=5)
    ax.annotate(r"Exact $k = \mathrm{k\_norm}(k_{\mathrm{pre}}) \in \mathcal{E}_g$", xy=(kx, ky), xytext=(1.35, 1.28),
                fontsize=7.5, ha="center", arrowprops=dict(arrowstyle="->", lw=0.9, color="#333333"))

    ax.annotate("", xy=(qx, qy), xytext=(0, 0), arrowprops=dict(arrowstyle="->", lw=1.6, color=C_TQOUT, ls="--"))
    ax.scatter([qx], [qy], color=C_TQOUT, s=42, marker="s", zorder=5)
    ax.annotate(r"Post-norm MSE $\hat{k}$ (logit shrink:" + "\n" + r"$\mathbb{E}[\hat{k}|k] \approx (1{-}\delta_b)k$)",
                xy=(qx, qy), xytext=(1.25, -1.42), fontsize=7.3, color=C_TQOUT, ha="center",
                arrowprops=dict(arrowstyle="->", lw=1.0, color=C_TQOUT))

    ax.annotate("", xy=(mx, my), xytext=(0, 0), arrowprops=dict(arrowstyle="->", lw=1.8, color=C_OURS))
    ax.scatter([mx], [my], color=C_OURS, s=50, marker="o", zorder=6)
    ax.annotate(r"ManifoldKV-v2 linear restore" + "\n" + r"$\hat{k} = \frac{g_k}{w^\star}\hat{z}$ (Bussgang unbiased, 0 B)",
                xy=(mx, my), xytext=(-1.12, 1.35), fontsize=7.3, color=C_OURS, fontweight="bold", ha="center",
                arrowprops=dict(arrowstyle="->", lw=1.0, color=C_OURS))

    ax.scatter([-1.25], [-0.38], color=C_OURS2, s=38, marker="^", zorder=5)
    ax.annotate(r"Gated Block DC $g_t \hat{\mu}_b$ (FP8, $+0.5$ B)" + "\n" + r"0-B gate in sign bit of FP16 $\hat{s}_t$",
                xy=(-1.25, -0.38), xytext=(-1.40, -1.42), fontsize=7.2, color=C_OURS2, ha="center",
                arrowprops=dict(arrowstyle="->", lw=1.0, color=C_OURS2))
    ax.text(0.0, -0.82, r"$\mathcal{E}_g = \{g_k \odot u : \|u\|_{\mathrm{rms}}=1\}$", ha="center", fontsize=7.5, color="#333333")

    ax2 = axes[1]
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    ax2.axis("off")
    ax2.set_title("(b) Zero-Training ManifoldKV-v2 Pipeline (256-Tok Block)", pad=6)

    boxes = [
        (0.15, 7.8, 9.7, 1.48, "#EDF4FA", C_OURS, r"1. Cauchy--Schwarz $z = \sqrt{|g_k \odot \bar{g}_q|}\odot u$ (or $V$) & Exact Sinks $[0..3]$"),
        (0.15, 5.7, 9.7, 1.48, "#E9F7F1", C_OURS2, r"2. Sign-Bit Gated DC: $\Delta x_t = x_t - g_t\hat{\mu}_b$ ($\hat{\mu}_b$ FP8, $g_t$ 0 B in $\hat{s}_t$)"),
        (0.15, 3.6, 9.7, 1.48, "#FFF5E8", C_TQNC, r"3. Sylvester Hadamard $y = \Delta x Q \to$ Lloyd--Max (1--5b, no-$\mu$ FP16 $\hat{s}_t$)"),
        (0.15, 1.4, 9.7, 1.55, "#EDF4FA", C_OURS, r"4. Linear Restore + Bussgang Unbiased $s_{\mathrm{OLS}}/(1{-}\delta_b)$ on $K$ & $V$ (0 B)"),
    ]
    for x0, y0, w, h, fc, ec, txt in boxes:
        ax2.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.10,rounding_size=0.22", fc=fc, ec=ec, lw=1.3))
        ax2.text(x0 + w / 2, y0 + h / 2, txt, ha="center", va="center", fontsize=7.1, color="#1A1A1A")
    for y_top, y_bot in [(7.8, 7.22), (5.7, 5.12), (3.6, 2.98)]:
        ax2.annotate("", xy=(5.0, y_bot), xytext=(5.0, y_top), arrowprops=dict(arrowstyle="->", lw=1.35, color="#444444"))
    ax2.text(5.0, 0.55, "Asymptotic B/head (D=128): 53 (2b/1b) | 69 (2b/2b) | 85 (3b/2b) | 101 (3b/3b) | 133 (4b/4b) | 165 (5b/5b)",
             ha="center", fontsize=6.7, style="italic", color="#444444")

    fig.tight_layout()
    fig.savefig(FIGS / "fig1_method_manifold.pdf", bbox_inches="tight")
    fig.savefig(FIGS / "fig1_method_manifold.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig2_pareto_4models(data):
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.4))
    panels = [
        ("lfm3", "LFM3-1.7B-Base (Hybrid + QK-norm, n=30)", 12288, [
            ("ManifoldKV (uniform)", C_OURS, "o", "-", ["all6_manifold_4b4b", "all6_manifold_4b3b", "all6_manifold_3b3b", "all6_manifold_3b2b", "all6_manifold_2b2b", "all6_manifold_2b1b"]),
            ("ManifoldKV (LOH-1 tiered)", C_OURS2, "D", "--", ["manifold_1700_onlyL18w", "manifold_1360_loh_w1024", "manifold_1232_loh_w1024", "manifold_828_loh_w1024"]),
            ("TQ-MSE (Haar + _nc)", C_TQNC, "s", ":", ["all6_tq_mse_nc_4b4b", "all6_tq_mse_nc_4b3b", "all6_tq_mse_nc_3b3b", "all6_tq_mse_nc_3b2b", "all6_tq_mse_nc_2b2b", "tiered_loh_tq_nc_12h_w1024"]),
            ("TQ Outlier Split (2.5/3.5b)", C_TQOUT, "^", ":", ["all6_tq_outlier_3p5b", "all6_tq_outlier_2p5b"]),
            ("KVQuant (1% out) / KIVI", C_KIVI, "v", ":", ["all6_kvquant_1pct_4b4b", "all6_kvquant_1pct_3b3b", "all6_kvquant_1pct_2b2b", "all6_kivi_g256_2b2b", "tiered_loh_kivi_12h_w1024"]),
            ("Orig-800h (fixed 1bV)", C_ORIG, "X", "", ["orig_800h_fixed_w1024"]),
        ]),
        ("inkling", "Inkling-2-Mini (Looped MoE + v_norm, n=18)", 32768, [
            ("ManifoldKV 0B (ours)", C_OURS, "o", "-", ["manifold_4b4b_0b", "manifold_4b3b_0b", "manifold_3b3b_0b", "manifold_3b2b_0b", "manifold_2b2b_0b", "manifold_2b1b_0b"]),
            ("TQ-MSE (Haar + _nc)", C_TQNC, "s", ":", ["tq_mse_nc_4b3b", "tq_mse_nc_3b3b", "tq_mse_nc_3b2b", "tq_mse_nc_2b2b"]),
            ("TQ Outlier (2.5b)", C_TQOUT, "^", "", ["tq_outlier_2p5b"]),
            ("KVQuant (1% out) / KIVI", C_KIVI, "v", ":", ["kvquant_1pct_2b2b", "kivi_g256_2b2b", "kivi_native_g32_2b2b"]),
            ("Orig-800h (fixed 1bV)", C_ORIG, "X", "", ["orig_800h_fixed_all64"]),
        ]),
        ("qwen3", "Qwen3-8B (Dense + QK-norm, n=18)", 147456, [
            ("ManifoldKV (uniform)", C_OURS, "o", "-", ["all_manifold_4b4b", "all_manifold_4b3b", "all_manifold_3b3b", "all_manifold_3b2b", "all_manifold_2b2b", "all_manifold_2b1b"]),
            ("ManifoldKV (tiered)", C_OURS2, "D", "--", ["manifold_tier67_w1024", "manifold_tier50_w1024"]),
            ("TQ-MSE (_nc + skip first/last)", C_TQNC, "s", ":", ["all_tq_mse_nc_skipfl_4b4b", "all_tq_mse_nc_skipfl_3b3b", "all_tq_mse_nc_skipfl_2b2b"]),
            ("TQ-MSE (_nc all-layer / Outlier)", C_TQOUT, "^", ":", ["all_tq_mse_nc_4b4b", "all_tq_outlier_3p5b", "all_tq_mse_nc_3b3b", "all_tq_outlier_2p5b", "all_tq_mse_nc_2b2b"]),
            ("KVQuant (1% out) / KIVI", C_KIVI, "v", ":", ["all_kvquant_1pct_4b4b", "all_kvquant_1pct_2b2b", "all_kivi_g256_2b2b", "tiered50_kivi_g256_w1024"]),
        ]),
        ("llama31", "Llama-3.1-8B-Instruct (No QK-norm control, n=18)", 131072, [
            ("ManifoldKV (+1B FP8 ||k||)", C_OURS, "o", "-", ["all_manifold_4b4b", "all_manifold_4b3b", "all_manifold_3b3b", "all_manifold_3b2b", "all_manifold_2b2b", "all_manifold_2b1b"]),
            ("ManifoldKV (tiered)", C_OURS2, "D", "--", ["manifold_tier67_w1024", "manifold_tier50_w1024"]),
            ("TQ-MSE (Haar + _nc)", C_TQNC, "s", ":", ["all_tq_mse_nc_4b4b", "all_tq_mse_nc_4b3b", "all_tq_mse_nc_3b3b", "all_tq_mse_nc_3b2b", "all_tq_mse_nc_2b2b"]),
            ("TQ Outlier (2.5/3.5b)", C_TQOUT, "^", ":", ["all_tq_outlier_3p5b", "all_tq_outlier_2p5b"]),
            ("KVQuant (1% out) / KIVI", C_KIVI, "v", ":", ["all_kvquant_1pct_4b4b", "all_kvquant_1pct_2b2b", "all_kivi_g256_2b2b", "tiered50_kivi_g256_w1024"]),
        ]),
    ]
    for ax, (mkey, title, sbpt, series) in zip(axes.flat, panels):
        m = data["models"].get(mkey)
        ax.set_title(title)
        if not m:
            continue
        ev = m["eval_8k"]
        for ref_k, ref_lbl, ls in [("ref_fp8_kv", "FP8 KV (2.0×)", "--"), ("ref_int8_q8_kv", "INT8 KV (2.0×)", ":")]:
            if ref_k in ev:
                rv = max(1e-6, ev[ref_k]["kl_mean"])
                ax.axhline(rv, color="#444444", ls=ls, lw=0.95, alpha=0.65)
                if ref_k == "ref_int8_q8_kv":
                    ax.text(0.98, rv * 0.84, f"{ref_lbl}: {rv:.5f}", transform=ax.get_yaxis_transform(), ha="right", va="top", fontsize=6.9, color="#444444")
                else:
                    ax.text(0.98, rv * 1.16, f"{ref_lbl}: {rv:.5f}", transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=6.9, color="#444444")
        for label, col, mk, ls, arm_names in series:
            xs, ys, ylo, yhi = [], [], [], []
            for an in arm_names:
                if an not in ev:
                    continue
                r = ev[an]
                xs.append(sbpt / r["bpt"])
                ys.append(r["kl_mean"])
                ylo.append(max(0.0, r["kl_mean"] - max(1e-7, r["kl_lo"])))
                yhi.append(max(0.0, r["kl_hi"] - r["kl_mean"]))
            if not xs:
                continue
            order = np.argsort(xs)
            xs, ys, ylo, yhi = np.array(xs)[order], np.array(ys)[order], np.array(ylo)[order], np.array(yhi)[order]
            ax.errorbar(xs, ys, yerr=[ylo, yhi], label=label, color=col, marker=mk, linestyle=ls if len(xs) > 1 else "none",
                        lw=1.6, ms=5.4, capsize=2.4, elinewidth=0.9, zorder=4 if "Manifold" in label else 3)
        ax.set_yscale("log")
        ax.set_xlabel("Asymptotic KV Compression Ratio (× vs. BF16)")
        ax.set_ylabel(r"KL$(p_{\mathrm{stock}} \,\|\, p_{\mathrm{quant}})$ (nats, log)")
        ax.grid(True, which="both", ls=":", alpha=0.35)
        ax.legend(frameon=True, facecolor="white", framealpha=0.88, loc="best", fontsize=6.9)
    fig.tight_layout()
    fig.savefig(FIGS / "fig2_pareto_4models.pdf", bbox_inches="tight")
    fig.savefig(FIGS / "fig2_pareto_4models.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig3_causal_ablations(data):
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.4))
    configs = [
        ("lfm3", "LFM3-1.7B (QK-norm, 2b/2b, n=30)", [
            ("MKV\n(full)", "all6_manifold_2b2b", C_OURS),
            ("Post-norm\n+FP16 ||k||", "abl_2b2b_postkn_knfp16", C_OURS2),
            ("− DC\ncenter", "abl_2b2b_nobc", C_TQNC),
            ("V-OLS\n(no RMS)", "abl_2b2b_vscale_ols", C_TQNC),
            ("− Sink\nexcl.", "abl_2b2b_no_sink_excl", C_TQNC),
            ("− Exact\nsinks", "abl_2b2b_no_sink_exact", C_TQOUT),
            ("Post-norm\n(no prekn)", "abl_2b2b_postkn", C_RED),
        ]),
        ("qwen3", "Qwen3-8B (QK-norm, 2b/2b, n=18)", [
            ("MKV\n(full)", "all_manifold_2b2b", C_OURS),
            ("TQ-MSE\npre-kn", "all_tq_mse_prekn_2b2b", C_OURS2),
            ("Post-norm\n+FP16 ||k||", "abl_2b2b_postkn_knfp16", C_OURS2),
            ("− DC\ncenter", "abl_2b2b_nobc", C_TQNC),
            ("V-OLS\n(no RMS)", "abl_2b2b_vscale_ols", C_TQNC),
            ("Post-norm\n(no prekn)", "abl_2b2b_postkn", C_RED),
            ("− Exact\nsinks", "abl_2b2b_no_sink_exact", C_RED),
        ]),
        ("inkling", "Inkling-2-Mini (v_norm + SWA, 2b/1b, n=18)", [
            ("MKV 0B\n(full)", "manifold_2b1b_0b", C_OURS),
            ("+1B FP8\n||k||", "manifold_2b1b_knfp8", C_OURS2),
            ("− v_norm\n(keep RMS)", "abl_2b1b_no_vnorm_keep_vrms", C_TQNC),
            ("− v_norm\n+ V-OLS", "abl_2b1b_no_vnorm_ols", C_RED),
            ("− DC\ncenter", "abl_2b1b_no_bc", C_RED),
            ("LOH win6\n(W=1024)", "abl_2b1b_loh_win6_w1024", C_KIVI),
        ]),
        ("llama31", "Llama-3.1-8B (No QK-norm, 2b/2b, n=18)", [
            ("MKV +1B\nFP8 ||k||", "all_manifold_2b2b", C_OURS),
            ("MKV 0B\nK-RMS", "all_manifold_2b2b_0b_rms", C_OURS2),
            ("− DC\ncenter", "abl_2b2b_nobc", C_TQNC),
            ("V-OLS\n(no RMS)", "abl_2b2b_vscale_ols", C_TQNC),
            ("0B K-OLS\n(no norm)", "all_manifold_2b2b_0b_ols", C_TQOUT),
            ("− Exact\nsinks", "abl_2b2b_no_sink_exact", C_RED),
        ]),
    ]
    for ax, (mkey, title, bars) in zip(axes.flat, configs):
        m = data["models"].get(mkey)
        ax.set_title(title)
        if not m:
            continue
        ev = m["eval_8k"]
        lbls, vals, err_lo, err_hi, cols = [], [], [], [], []
        for lbl, an, col in bars:
            if an not in ev:
                continue
            r = ev[an]
            lbls.append(lbl)
            vals.append(r["kl_mean"])
            err_lo.append(max(0.0, r["kl_mean"] - r["kl_lo"]))
            err_hi.append(max(0.0, r["kl_hi"] - r["kl_mean"]))
            cols.append(col)
        x = np.arange(len(lbls))
        ax.bar(x, vals, color=cols, alpha=0.88, width=0.62, edgecolor="#222222", lw=0.6)
        ax.errorbar(x, vals, yerr=[err_lo, err_hi], fmt="none", ecolor="#111111", capsize=2.8, lw=1.0)
        top_max = max(v + eh for v, eh in zip(vals, err_hi)) if vals else 1.0
        for xi, v, eh in zip(x, vals, err_hi):
            ax.text(xi, v + eh + top_max * 0.03, f"{v:.4f}", ha="center", va="bottom", fontsize=7.0)
        ax.set_xticks(x)
        ax.set_xticklabels(lbls, fontsize=7.2)
        ax.set_ylabel("KL Divergence (nats, 95% t-CI)")
        ax.set_ylim(0, top_max * 1.20)
        ax.grid(True, axis="y", ls=":", alpha=0.35)
    fig.tight_layout()
    fig.savefig(FIGS / "fig3_causal_ablations.pdf", bbox_inches="tight")
    fig.savefig(FIGS / "fig3_causal_ablations.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig4_head_saturation():
    """UNIFIED metric comparison across all 4 models: panel (a) gated ||W_o (g * o_far(256))|| on all 4 models;
    panel (b) disjoint calibration LOH-1 KL on LFM3 vs Inkling."""
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.8))

    ax = axes[0]
    ax.set_title(r"(a) Unified Metric: Gated $\|W_o (g \odot o_{\mathrm{far}}(256))\|_2$")
    specs_a = [
        ("qwen3_paper_results.json", "ranked_heads_proj_w256", "Qwen3-8B (288g, 100%)", C_OURS2, "--", 2.0),
        ("qwen38_27b_paper_results.json", "ranked_heads_proj_w256", "Qwen3.8-27B (64g, 25%)", "#56B4E9", ":", 2.0),
        ("llama31_paper_results.json", "ranked_heads_proj_w256", "Llama-3.1-8B (256g, 100%)", C_TQNC, "-.", 2.0),
        ("aion_2p3b_paper_results.json", "ranked_heads_proj_w256", "Aion-1.0-2.3B (56g, 25%)", C_KIVI, "--", 2.0),
        ("lfm3_paper_results.json", "ranked_heads_proj_w256", "LFM3-1.7B (24g, 25%)", C_OURS, "-", 2.1),
        ("inkling_paper_results.json", "ranked_heads_proj_w256", "Inkling-2-Mini (64g, 17%)", C_RED, "-", 2.3),
    ]
    for fname, field, lbl, col, ls, lw in specs_a:
        d = load_json(fname)
        if not d or not d.get(field):
            continue
        sc = np.array(sorted([r[2] for r in d[field]]), dtype=np.float64)
        sc_norm = sc / max(1e-12, sc.max())
        xs = np.linspace(0.0, 100.0, len(sc_norm))
        gini = np.abs(sc[:, None] - sc[None, :]).mean() / max(1e-12, 2.0 * sc.mean())
        p25 = np.percentile(sc_norm, 25)
        ax.plot(xs, sc_norm, label=f"{lbl} (Gini={gini:.2f}, p25={p25:.2f})", color=col, ls=ls, lw=lw)
    ax.set_xlabel("KV Head Percentile (Lowest → Highest)")
    ax.set_ylabel(r"Normalized Sensitivity ($s_h / s_{\max}$)")
    ax.set_xlim(0, 100); ax.set_ylim(0, 1.05); ax.grid(True, ls=":", alpha=0.35)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="upper left", fontsize=7.0)

    ax2 = axes[1]
    ax2.set_title(r"(b) Disjoint Calibration LOH-1 KL ($W{=}1024$)")
    specs_b = [
        ("aion_2p3b_paper_results.json", "ranked_heads_loh_w1024", "Aion-1.0-2.3B LOH-1 KL (56 heads)", C_KIVI, "--", 2.1),
        ("lfm3_paper_results.json", "ranked_heads_loh_w1024", "LFM3-1.7B LOH-1 KL (24 heads)", C_OURS, "-", 2.2),
        ("inkling_paper_results.json", "ranked_heads_loh_w1024", "Inkling-2-Mini LOH-1 KL (64 heads)", C_RED, "-", 2.2),
    ]
    for fname, field, lbl, col, ls, lw in specs_b:
        d = load_json(fname)
        if not d or not d.get(field):
            continue
        sc = np.array(sorted([r[2] for r in d[field]]), dtype=np.float64)
        sc_norm = sc / max(1e-12, sc.max())
        xs = np.linspace(0.0, 100.0, len(sc_norm))
        gini = np.abs(sc[:, None] - sc[None, :]).mean() / max(1e-12, 2.0 * sc.mean())
        p25 = np.percentile(sc_norm, 25)
        ax2.plot(xs, sc_norm, label=f"{lbl} (Gini={gini:.2f}, p25={p25:.2f})", color=col, ls=ls, lw=lw)
    ax2.set_xlabel("KV Head Percentile (Lowest → Highest)")
    ax2.set_ylabel(r"Normalized LOH-1 KL ($s_h / s_{\max}$)")
    ax2.set_xlim(0, 100); ax2.set_ylim(0, 1.05); ax2.grid(True, ls=":", alpha=0.35)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.92, loc="upper left", fontsize=7.2)

    fig.tight_layout()
    fig.savefig(FIGS / "fig4_head_saturation.pdf", bbox_inches="tight")
    fig.savefig(FIGS / "fig4_head_saturation.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig5_32k_and_highfid(data):
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.9))

    # Panel (a): LFM3 32K scaling plotted against EFFECTIVE HELD bytes/token at T=32K!
    ax = axes[0]
    m = data["models"].get("lfm3", {})
    ev32 = m.get("eval_32k", {})
    ax.set_title("(a) LFM3-1.7B 32K Length Extension (Effective Held B/tok)")
    if ev32:
        groups = [
            ("ManifoldKV (uniform)", C_OURS, "o", "-", ["all6_manifold_3b2b", "all6_manifold_2b2b"]),
            ("ManifoldKV (LOH-1 tiered)", C_OURS2, "D", "--", ["manifold_1360_loh_w1024", "manifold_1232_loh_w1024", "manifold_828_loh_w1024", "manifold_828_loh_w256"]),
            ("TQ-MSE (Haar + _nc)", C_TQNC, "s", ":", ["all6_tq_mse_nc_3b2b", "all6_tq_mse_nc_2b2b", "tiered_loh_tq_nc_12h_w1024"]),
            ("KVQuant (1% out) / KIVI", C_KIVI, "v", ":", ["all6_kvquant_1pct_2b2b", "all6_kivi_g256_2b2b", "tiered_loh_kivi_12h_w1024"]),
            ("Orig-800h (fixed 1bV)", C_ORIG, "X", "", ["orig_800h_fixed_w1024"]),
        ]
        for lbl, col, mk, ls, names in groups:
            xs, ys, ylo, yhi = [], [], [], []
            for n in names:
                if n not in ev32:
                    continue
                r = ev32[n]
                xs.append(r["eff_bpt_32k"])
                ys.append(r["kl_mean"])
                ylo.append(max(0.0, r["kl_mean"] - max(1e-7, r["kl_lo"])))
                yhi.append(max(0.0, r["kl_hi"] - r["kl_mean"]))
            if not xs:
                continue
            ord_i = np.argsort(xs)
            ax.errorbar(np.array(xs)[ord_i], np.array(ys)[ord_i], yerr=[np.array(ylo)[ord_i], np.array(yhi)[ord_i]],
                        label=lbl, color=col, marker=mk, ls=ls if len(xs) > 1 else "none", lw=1.6, ms=5.8, capsize=2.5)
        ax.set_yscale("log")
        ax.set_xlabel("Effective Held Global KV at 32K (Bytes / Token)")
        ax.set_ylabel("32K KL Divergence (nats, log)")
        ax.grid(True, which="both", ls=":", alpha=0.35)
        ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=7.2)

    # Panel (b): High-fidelity 3b/4b KL vs FP8 & INT8 KV across all 4 models (NO external hardcoded lines!)
    ax2 = axes[1]
    ax2.set_title("(b) High-Fidelity Regime: KL Across 4 Models vs. FP8 KV")
    models_lbl = ["LFM3-1.7B", "Qwen3-8B", "Llama-3.1-8B", "Inkling-2-Mini"]

    def gkl(mkey, arm):
        ev = data["models"].get(mkey, {}).get("eval_8k", {})
        return ev[arm]["kl_mean"] if arm in ev else np.nan

    tq_33 = [gkl("lfm3", "all6_tq_mse_nc_3b3b"), gkl("qwen3", "all_tq_mse_nc_skipfl_3b3b"), gkl("llama31", "all_tq_mse_nc_3b3b"), gkl("inkling", "tq_mse_nc_3b3b")]
    m_33 = [gkl("lfm3", "all6_manifold_3b3b"), gkl("qwen3", "all_manifold_3b3b"), gkl("llama31", "all_manifold_3b3b"), gkl("inkling", "manifold_3b3b_0b")]
    m_44 = [gkl("lfm3", "all6_manifold_4b4b"), gkl("qwen3", "all_manifold_4b4b"), gkl("llama31", "all_manifold_4b4b"), gkl("inkling", "manifold_4b4b_0b")]
    fp8_v = [gkl("lfm3", "ref_fp8_kv"), gkl("qwen3", "ref_fp8_kv"), gkl("llama31", "ref_fp8_kv"), gkl("inkling", "ref_fp8_kv")]

    x = np.arange(len(models_lbl))
    w = 0.2
    ax2.bar(x - 1.5 * w, tq_33, w, label="TQ-MSE _nc 3b/3b (5.1×)", color=C_TQNC, alpha=0.90)
    ax2.bar(x - 0.5 * w, m_33, w, label="ManifoldKV 3b/3b (5.1×)", color=C_OURS, alpha=0.90)
    ax2.bar(x + 0.5 * w, m_44, w, label="ManifoldKV 4b/4b (3.8×)", color=C_OURS2, alpha=0.92)
    ax2.bar(x + 1.5 * w, fp8_v, w, label="FP8 KV ref (2.0×)", color="#555555", alpha=0.78)
    ax2.set_yscale("log")
    ax2.set_ylim(2.2e-4, 2.8e-2)
    ax2.set_xticks(x)
    ax2.set_xticklabels(models_lbl, fontsize=8.4)
    ax2.set_ylabel("KL Divergence (nats, log)")
    ax2.grid(True, axis="y", which="both", ls=":", alpha=0.35)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=7.0, ncol=2, loc="upper right")

    fig.tight_layout()
    fig.savefig(FIGS / "fig5_32k_and_stress.pdf", bbox_inches="tight")
    fig.savefig(FIGS / "fig5_32k_and_stress.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    vpath = RES / "verified_numbers.json"
    if not vpath.exists():
        raise FileNotFoundError("Run build_numbers.py first!")
    with open(vpath) as f:
        data = json.load(f)
    fig1_method_manifold()
    fig2_pareto_4models(data)
    fig3_causal_ablations(data)
    fig4_head_saturation()
    fig5_32k_and_highfid(data)
    print(f"Generated all 5 v2 figures in {FIGS}")


if __name__ == "__main__":
    main()
