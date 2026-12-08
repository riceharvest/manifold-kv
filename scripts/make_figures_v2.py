#!/usr/bin/env python3
"""make_figures_v2.py — Publication-grade PDF/PNG figures for ManifoldKV (Round 6 Bit-Exact Wire Format).

Reads:
  - 6-model bit-exact vLLM wire-format (B=64, LAG=64, FP16 DC, frozen Haar Q, K-s_t* + V-OLS) JSONs:
      r6_wire_{llama31_8b,qwen3_8b,qwen3_4b,qwen25_1p5b,lfm3_1p7b,qwen35_4b}.json
  - Matched-VRAM exclusive-GPU CUDA serving:
      vllm_cuda_qwen3_4b_rtx3060_r6.json + vllm_cuda_qwen3_4b_rtx3060_r6_base.json
  - Production vLLM full-vocab KL on dense Qwen3-4B (151K vocab) & dense 8B Meta-Llama-3.1-8B (128K vocab):
      r6_vllm_qwen3_4b_fullvocab_kl_b70.json, vllm_v7_qwen3_4b_fullvocab_kl_b70.json,
      r6_vllm_llama31_8b_fullvocab_kl_b70.json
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
    "font.size": 9.2,
    "axes.titlesize": 9.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.6,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLUE   = "#0072B2"   # ManifoldKV primary
C_TEAL   = "#009E73"   # 4b / Qwen3-4B
C_ORANGE = "#E69F00"   # 5b / TQ-MSE+CS
C_VERM   = "#D55E00"   # MXFP4 / TQ-3b / OLS
C_PURPLE = "#CC79A7"   # TQ+DC+uV / TQ-4b
C_BROWN  = "#A65628"   # KIVI
C_CYAN   = "#33A02C"   # KVQuant
C_GRAY   = "#555555"   # FP8 / FA2 BF16
C_RED    = "#B2182B"   # OOM / Collapse
C_NAVY   = "#2B4C7E"   # Llama-3.1-8B


def load_json(name):
    p = RES / name
    if not p.exists():
        raise FileNotFoundError(p)
    with open(p) as f:
        return json.load(f)


def boot_ci95(arr, n_boot=4000, seed=0):
    arr = np.asarray(arr, dtype=float)
    m = float(arr.mean())
    if len(arr) <= 1:
        return m, 0.0, 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    lo = max(1e-6, float(lo))
    return m, max(0.0, m - lo), max(0.0, float(hi) - m)


def fig1_method_manifold():
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.15), gridspec_kw={"width_ratios": [1.14, 1.14]})
    ax = axes[0]
    ax.set_xlim(-2.75, 2.85)
    ax.set_ylim(-1.85, 2.22)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("(a) Exact Key Projection Hyperplane vs. Value OLS", pad=10)

    ell = Ellipse((0, 0), width=3.70, height=1.90, edgecolor="#222222", facecolor="#F4F8FB", lw=1.6, zorder=1)
    ax.add_patch(ell)
    ell_in = Ellipse((0, 0), width=2.85, height=1.46, edgecolor=C_VERM, facecolor="none", ls="--", lw=1.25, zorder=2)
    ax.add_patch(ell_in)

    th = np.deg2rad(26)
    yx, yy = 1.85 * np.cos(th), 0.95 * np.sin(th)
    q_dir_th = np.deg2rad(43)
    ux, uy = np.cos(q_dir_th), np.sin(q_dir_th)
    qx, qy = 1.24 * ux, 0.78 * uy
    y_norm2 = yx * yx + yy * yy
    dot_qy = qx * yx + qy * yy
    s_star = y_norm2 / dot_qy
    mx, my = s_star * qx, s_star * qy

    nx, ny = yx / np.sqrt(y_norm2), yy / np.sqrt(y_norm2)
    tx, ty = -ny, nx
    hx = [yx - 0.85 * tx, yx + 1.35 * tx]
    hy = [yy - 0.85 * ty, yy + 1.35 * ty]
    ax.plot(hx, hy, color=C_BLUE, ls=":", lw=1.3, alpha=0.88, zorder=3)
    ax.text(yx + 0.88 * tx + 0.16, yy + 0.88 * ty + 0.04,
            r"$\langle \hat{y}_t^\star, y_t \rangle = \|y_t\|_2^2$" + "\n" + r"$(\hat{y}_t^\star - y_t) \perp y_t$",
            fontsize=7.1, color=C_BLUE, ha="left", va="bottom")

    ax.annotate("", xy=(yx, yy), xytext=(0, 0), arrowprops=dict(arrowstyle="->", lw=1.8, color="#222222"))
    ax.scatter([yx], [yy], color="#222222", s=40, zorder=6)
    ax.annotate(r"Rotated residual $y_t = \tilde{x}_t - g_t\tilde{\mu}_b$", xy=(yx, yy), xytext=(2.18, -0.95),
                fontsize=6.9, ha="center", arrowprops=dict(arrowstyle="->", lw=0.9, color="#333333"))

    ax.annotate("", xy=(qx, qy), xytext=(0, 0), arrowprops=dict(arrowstyle="->", lw=1.55, color=C_VERM, ls="--"))
    ax.scatter([qx], [qy], color=C_VERM, s=40, marker="s", zorder=6)
    ax.annotate("OLS scale (used on Values)\n" + r"($c^\star{=}1$ at $\rho_\eta{=}\rho_V$; shrinks $K$ by $1-\delta_b$)",
                xy=(qx, qy), xytext=(0.95, -1.55), fontsize=6.9, color=C_VERM, ha="center",
                arrowprops=dict(arrowstyle="->", lw=1.0, color=C_VERM))

    ax.annotate("", xy=(mx, my), xytext=(0, 0), arrowprops=dict(arrowstyle="->", lw=1.8, color=C_BLUE))
    ax.scatter([mx], [my], color=C_BLUE, s=48, marker="o", zorder=7)
    ax.annotate("Exact projection scale (Keys)\n" + r"$s_t^\star = \|y_t\|_2^2 / \langle q_t, y_t \rangle$ (0 extra bits)",
                xy=(mx, my), xytext=(-1.12, 1.42), fontsize=7.1, color=C_BLUE, fontweight="bold", ha="center",
                arrowprops=dict(arrowstyle="->", lw=1.0, color=C_BLUE))

    ax.scatter([-1.28], [-0.36], color=C_TEAL, s=38, marker="^", zorder=6)
    ax.annotate("Gated block DC $g_t \\tilde{\\mu}_b$ (FP16)\n0-B sign-bit gate in FP16 $\\hat{s}_t$",
                xy=(-1.28, -0.36), xytext=(-1.42, -1.55), fontsize=6.9, color=C_TEAL, ha="center",
                arrowprops=dict(arrowstyle="->", lw=1.0, color=C_TEAL))
    ax.text(-0.28, -0.48, r"Preconditioned frame ($\tilde{x}_t = x_t R_k$)",
            ha="center", fontsize=6.3, color="#333333")

    ax2 = axes[1]
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    ax2.axis("off")
    ax2.set_title("(b) Bit-Exact Deployed Post-RoPE Pipeline (Offline = vLLM v1)", pad=10)

    boxes = [
        (0.05, 7.85, 9.90, 1.54, "#EDF4FA", C_BLUE,
         "1. Frozen Haar $Q \\in O(D)$ + 0-Byte Post-RoPE CS & Exact Sinks [0..3]\n"
         r"Static $R_k = \mathrm{diag}(d^{-1})Q,\; R_q = \mathrm{diag}(d)Q$ ($d_c^\star \in [0.25, 4.0]$); $\langle q R_q, k R_k\rangle = \langle q, k\rangle$"),
        (0.05, 5.75, 9.90, 1.50, "#E9F7F1", C_TEAL,
         "2. Sub-Block FP16 Rotated DC ($B=64$) & 0-Byte Sign-Bit Gate\n"
         r"$y_t = \tilde{x}_t - g_t\tilde{\mu}_b$ ($\tilde{\mu}_b$ FP16/sub-block; 0-B gate $g_t$ in bit 15 of FP16 $\hat{s}_t$)"),
        (0.05, 3.65, 9.90, 1.50, "#FFF5E8", C_ORANGE,
         "3. Key Projection Scaling $s_t^\\star$ + Coherence-Aware Value OLS (2–5 Bits)\n"
         r"Parameter-free $K$ refinement over Bussgang; OLS on $V$ ($c^\star=1$ at $\rho_\eta=\rho_V$)"),
        (0.05, 1.44, 9.90, 1.60, "#EDF4FA", C_BLUE,
         "4. Zero-Unrotation L1-LUT Decode + BlockPool-Backed BF16 Tail (vLLM v1)\n"
         r"Fused Triton DC store, L1-FP16 codebook gather, fused Split-K, 0.00 GiB separate tail VRAM"),
    ]
    for x0, y0, w, h, fc, ec, txt in boxes:
        ax2.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.06,rounding_size=0.20", fc=fc, ec=ec, lw=1.25))
        ax2.text(x0 + w / 2, y0 + h / 2, txt, ha="center", va="center", fontsize=6.45, color="#1A1A1A", linespacing=1.35)
    for y_top, y_bot in [(7.85, 7.28), (5.75, 5.18), (3.65, 3.06)]:
        ax2.annotate("", xy=(5.0, y_bot), xytext=(5.0, y_top), arrowprops=dict(arrowstyle="->", lw=1.35, color="#444444"))
    ax2.text(5.0, 0.56,
             "Bit-exact vLLM B=64 wire format @ D=128:  2b/2b 76 B (6.74×)  |  4b/4b 140 B (3.66×)  |  5b/5b 172 B (2.98×)  [KIVI-2b: 80 B]",
             ha="center", fontsize=6.35, style="italic", color="#444444")

    fig.tight_layout()
    fig.savefig(FIGS / "fig1_method_manifold.pdf", bbox_inches="tight")
    fig.savefig(FIGS / "fig1_method_manifold.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig2_v2_pareto():
    """2x3 Bit-Exact Wire-Format Rate-Distortion across ALL 6 native-BF16 models (Round 8 zero-handicap baselines)."""
    models = [
        ("Meta-Llama-3.1-8B (Dense 8B, No QKN)", 128, load_json("r8_wire_llama31_8b.json")),
        ("Qwen3-8B (Dense 8B, QK-norm)",         128, load_json("r8_wire_qwen3_8b.json")),
        ("Qwen3-4B-Inst (Dense 4B, QK-norm)",    128, load_json("r8_wire_qwen3_4b.json")),
        ("Qwen2.5-1.5B (Dense 1.5B, No QKN)",    128, load_json("r8_wire_qwen25_1p5b.json")),
        ("LFM3-1.7B-Base (Hybrid, QK-norm)",     128, load_json("r8_wire_lfm3_1p7b.json")),
        ("Qwen3.5-4B (Hybrid GDN, D=256)",       256, load_json("r8_wire_qwen35_4b.json")),
    ]

    def comp_ratio(D, b):
        bph = (D / 4.0) * b + 4.0 + 4.0 * (D / 64.0)
        return (4.0 * D) / bph

    fig, axes = plt.subplots(2, 3, figsize=(12.2, 6.85))
    for idx, (title, D, d) in enumerate(models):
        ax = axes.flat[idx]
        ax.set_title(title, fontsize=8.8)
        per_doc = d["per_doc_kl"]

        fp8_v = d["summary"]["fp8_sc"]["mean_kl"]
        ax.axhline(fp8_v, color=C_GRAY, ls="--", lw=1.0, alpha=0.8, label="FP8 scaled (1.97×)" if idx == 0 else None)
        lbl_fp8 = f"FP8 sc: {fp8_v:.2f} (collapse)" if fp8_v > 0.5 else f"FP8 sc: {fp8_v:.4f}"
        ax.text(0.98, fp8_v * (0.68 if fp8_v > 0.5 else 1.15), lbl_fp8,
                transform=ax.get_yaxis_transform(), ha="right",
                va="top" if fp8_v > 0.5 else "bottom", fontsize=6.1, color="#333333")

        xs, ys, ylo, yhi = [], [], [], []
        for k, b in [("mkv_5b", 5), ("mkv_4b", 4), ("mkv_3b", 3), ("mkv_2b", 2)]:
            m, lo, hi = boot_ci95(per_doc[k])
            xs.append(comp_ratio(D, b)); ys.append(m); ylo.append(lo); yhi.append(hi)
        ax.errorbar(xs, ys, yerr=[ylo, yhi], color=C_BLUE, marker="o", ls="-", lw=1.9, ms=5.2,
                    capsize=2.5, elinewidth=1.0, zorder=6, label="ManifoldKV Wire (5b→2b)")

        c2 = comp_ratio(D, 2)
        # Kitty uses +12.5% channels at 4b + per-channel K & group-64 V FP16 meta -> ~88 B/tok (5.82x @ D=128, 6.02x @ D=256)
        c_kitty = 5.82 if D == 128 else 6.02
        for key, xpos, col, mk, lbl in [
            ("tq_mse_2b_cs",     c2 - 0.14, C_ORANGE, "s", "Fair TQ-MSE+CS (2b)"),
            ("tq_dc_nc_2b_cs",   c2 - 0.30, C_PURPLE, "D", "Equal-byte TQ+DC+CS+_nc (2b)"),
            ("kivi_2b",          c2 - 0.46, C_BROWN,  "P", "KIVI (2b, G=64)"),
            ("kvquant_2b",       c2 - 0.62, C_CYAN,   "X", "KVQuant (2b + 1% FP16)"),
            ("kitty_2b",         c_kitty,   "#1B9E77","h", "Kitty MLSys'26 (2.25b)"),
            ("skvq_2b_cs",       c2 + 0.08, "#984EA3","d", "SKVQ+CS (cat538, 2b)"),
            ("polarquant_2b_dc", c2 + 0.24, C_RED,    "*", "PolarQuant+DC+CS (2b)"),
        ]:
            m, lo, hi = boot_ci95(per_doc[key])
            ax.errorbar([xpos], [m], yerr=[[lo], [hi]], color=col, marker=mk, ls="none",
                        ms=5.2, capsize=2.0, zorder=4, label=lbl)

        for key, xr, col, mk, lbl in [
            ("mxfp4", 3.76, C_VERM, "^", "OCP MXFP4 (3.76×)"),
            ("nvfp4", 3.56, C_TEAL, "v", "Blackwell NVFP4 (3.56×)"),
        ]:
            m, lo, hi = boot_ci95(per_doc[key])
            ax.errorbar([xr], [m], yerr=[[lo], [hi]], color=col, marker=mk, ls="none",
                        ms=5.2, capsize=2.0, zorder=4, label=lbl)

        ax.set_yscale("log")
        ax.set_xlim(2.5, max(7.5, c2 + 0.55))
        if idx >= 3:
            ax.set_xlabel("Wire-Format KV Compression (× vs. BF16, B=64)")
        if idx in (0, 3):
            ax.set_ylabel(r"KL$(p_{\mathrm{stock}} \,\|\, p_{\mathrm{quant}})$ (nats, log)")
        ax.grid(True, which="both", ls=":", alpha=0.32)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03),
               ncol=5, frameon=True, facecolor="#F9FBFD", edgecolor="#CCCCCC", fontsize=6.9)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(FIGS / "fig2_v2_pareto.pdf", bbox_inches="tight")
    fig.savefig(FIGS / "fig2_v2_pareto.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig3_v2_ablations_theory():
    """2x2 Round 8 Bit-Exact Ablations (incl. Bussgang ladder & verbatim cat538/SKVQ) & Zero-Handicap 8B Baselines."""
    ll8 = load_json("r8_wire_llama31_8b.json")
    q4  = load_json("r8_wire_qwen3_4b.json")
    q25 = load_json("r8_wire_qwen25_1p5b.json")
    q8  = load_json("r8_wire_qwen3_8b.json")

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 6.9))

    # (a) Full OLS -> TQ+DC+nc -> Key-Bussgang+g_t -> Deployed MKV 2b ladder on Qwen3-4B & Llama-3.1-8B
    ax = axes[0, 0]
    ax.set_title("(a) Bit-Exact B=64 Scaling & Gate Ladder (n=30)")
    arms_a = [
        ("K+V OLS\n(no $s_t^\\star$)", "abl_kvols_2b"),
        ("TQ+DC+_nc\n(no $g_t$)",      "tq_dc_nc_2b_cs"),
        ("Hadamard\n$Q$",              "abl_hadamard_2b"),
        ("K-Buss.\n(+$g_t$)",          "abl_kbussgang_2b"),
        ("Deployed\nMKV 2b",           "mkv_2b"),
    ]
    x = np.arange(len(arms_a))
    w = 0.36
    q_m, q_lo, q_hi, l_m, l_lo, l_hi = [], [], [], [], [], []
    for _, k in arms_a:
        m1, lo1, hi1 = boot_ci95(q4["per_doc_kl"][k])
        m2, lo2, hi2 = boot_ci95(ll8["per_doc_kl"][k])
        q_m.append(m1); q_lo.append(lo1); q_hi.append(hi1)
        l_m.append(m2); l_lo.append(lo2); l_hi.append(hi2)
    b1 = ax.bar(x - w/2, q_m, w, yerr=[q_lo, q_hi], capsize=2.2, color=C_TEAL, label="Qwen3-4B (dense QKN)", edgecolor="#222", lw=0.6)
    b2 = ax.bar(x + w/2, l_m, w, yerr=[l_lo, l_hi], capsize=2.2, color=C_NAVY, label="Llama-3.1-8B (dense)", edgecolor="#222", lw=0.6)
    for bar, val, err in zip(b1, q_m, q_hi):
        ax.text(bar.get_x() + bar.get_width()/2, val + err + 0.001, f"{val:.4f}", ha="center", va="bottom", fontsize=5.8, color="#00664B", fontweight="bold")
    for bar, val, err in zip(b2, l_m, l_hi):
        ax.text(bar.get_x() + bar.get_width()/2, val + err + 0.001, f"{val:.4f}", ha="center", va="bottom", fontsize=5.8, color=C_NAVY, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([a[0] for a in arms_a], fontsize=7.0)
    ax.set_ylabel("Forward KL (nats)")
    ax.set_ylim(0, max(q_m[i] + q_hi[i] for i in range(len(q_m))) * 1.24)
    ax.grid(True, axis="y", ls=":", alpha=0.35)
    ax.legend(frameon=True, facecolor="white", loc="upper right")

    # (b) Why FP16 DC & Uniform-Lag Verification on QKV-Biased Qwen2.5-1.5B (log)
    ax = axes[0, 1]
    ax.set_title("(b) QKV-Bias Collapse & FP16 DC Rescue (Qwen2.5-1.5B, log)")
    arms_b = [
        ("NVFP4\n(lag0)",  "nvfp4_uniform_lag0", C_RED),
        ("MXFP4\n(lag0)",  "mxfp4_uniform_lag0", C_VERM),
        ("FP8 sc\n(lag0)", "fp8_uniform_lag0",   C_GRAY),
        ("MKV 2b\nFP8 DC", "abl_fp8dc_2b",       C_ORANGE),
        ("KIVI\n2b",       "kivi_2b",            C_BROWN),
        ("MKV 2b\nFP16 DC","mkv_2b",             C_BLUE),
        ("MKV 4b\nFP16 DC","mkv_4b",             C_TEAL),
    ]
    xb = np.arange(len(arms_b))
    bm, blo, bhi, bcols = [], [], [], []
    for _, k, col in arms_b:
        m, lo, hi = boot_ci95(q25["per_doc_kl"][k])
        bm.append(m); blo.append(lo); bhi.append(hi); bcols.append(col)
    bars = ax.bar(xb, bm, 0.58, yerr=[blo, bhi], capsize=2.2, color=bcols, edgecolor="#222", lw=0.6)
    for bar, val, err in zip(bars, bm, bhi):
        fmt = f"{val:.2f}" if val >= 0.5 else f"{val:.4f}"
        ax.text(bar.get_x() + bar.get_width()/2, (val + err) * 1.18, fmt, ha="center", va="bottom", fontsize=6.0, fontweight="bold", color="#222")
    ax.annotate("9.1× lower KL\nvs. FP8 DC", xy=(5.0, bm[5] * 2.1), xytext=(5.15, 0.72),
                fontsize=6.3, fontweight="bold", color=C_BLUE, ha="center",
                bbox=dict(facecolor="white", alpha=0.88, edgecolor="none", pad=1.2),
                arrowprops=dict(arrowstyle="->", lw=1.05, color=C_BLUE))
    ax.set_yscale("log")
    ax.set_xticks(xb)
    ax.set_xticklabels([a[0] for a in arms_b], fontsize=6.8)
    ax.set_ylabel("Forward KL (nats, log)")
    ax.set_ylim(0.001, 22.0)
    ax.grid(True, which="both", axis="y", ls=":", alpha=0.32)

    # (c) 1-Bit Architecture Dependence vs. Universal 2-5 Bit Dominance (log)
    ax = axes[1, 0]
    ax.set_title("(c) 1-Bit Tradeoff vs. Universal 2–5 Bit Gains (log)")
    arms_c = [
        ("1b\nOLS",       "abl_1b_ols"),
        ("1b\n$s_t^\\star$", "abl_1b_proj"),
        ("2b\nOLS",       "abl_kvols_2b"),
        ("2b\nMKV",       "mkv_2b"),
        ("3b\nMKV",       "mkv_3b"),
        ("4b\nMKV",       "mkv_4b"),
        ("5b\nMKV",       "mkv_5b"),
    ]
    x3 = np.arange(len(arms_c))
    wc = 0.25
    for idx_m, (mlbl, mdata, col) in enumerate([
        ("Llama-3.1-8B", ll8, C_NAVY),
        ("Qwen3-4B",     q4,  C_TEAL),
        ("Qwen2.5-1.5B", q25, C_ORANGE),
    ]):
        ms, los, his = [], [], []
        for _, k in arms_c:
            m, lo, hi = boot_ci95(mdata["per_doc_kl"][k])
            ms.append(m); los.append(lo); his.append(hi)
        ax.bar(x3 + (idx_m - 1) * wc, ms, wc, yerr=[los, his], capsize=1.6, color=col, label=mlbl, edgecolor="#222", lw=0.45)
    ax.set_yscale("log")
    ax.set_xticks(x3)
    ax.set_xticklabels([a[0] for a in arms_c], fontsize=7.2)
    ax.set_ylabel("Forward KL (nats, log)")
    ax.set_ylim(0.0004, 1.1)
    ax.grid(True, which="both", axis="y", ls=":", alpha=0.32)
    ax.legend(frameon=True, facecolor="white", loc="upper right", fontsize=6.6)

    # (d) Complete 8B Dense Zero-Handicap 2-Bit Baseline Comparison (Llama-3.1-8B & Qwen3-8B)
    ax = axes[1, 1]
    ax.set_title("(d) Dense 8B Zero-Handicap 2-Bit Baselines (n=30, log)")
    arms_d = [
        ("TQ-Prod\nFair", "tq_prod_2b_fair"),
        ("TQ-MSE\n+CS",   "tq_mse_2b_cs"),
        ("Polar\n+DC+CS", "polarquant_2b_dc"),
        ("KIVI\nG=64",    "kivi_2b"),
        ("TQ+DC\n+_nc",   "tq_dc_nc_2b_cs"),
        ("KVQ\n1%FP16",   "kvquant_2b"),
        ("SKVQ\ncat538",  "skvq_2b_cs"),
        ("Kitty\n2.25b",  "kitty_2b"),
        ("MKV\n2b",       "mkv_2b"),
    ]
    x4 = np.arange(len(arms_d))
    wd = 0.36
    l_m, l_lo, l_hi, q_m, q_lo, q_hi = [], [], [], [], [], []
    for _, k in arms_d:
        m1, lo1, hi1 = boot_ci95(ll8["per_doc_kl"][k])
        m2, lo2, hi2 = boot_ci95(q8["per_doc_kl"][k])
        l_m.append(m1); l_lo.append(lo1); l_hi.append(hi1)
        q_m.append(m2); q_lo.append(lo2); q_hi.append(hi2)
    b1 = ax.bar(x4 - wd/2, l_m, wd, yerr=[l_lo, l_hi], capsize=1.6, color=C_NAVY, label="Meta-Llama-3.1-8B", edgecolor="#222", lw=0.5)
    b2 = ax.bar(x4 + wd/2, q_m, wd, yerr=[q_lo, q_hi], capsize=1.6, color=C_BLUE, label="Qwen3-8B", edgecolor="#222", lw=0.5)
    for bar, val, err in zip(b1, l_m, l_hi):
        if val < 0.04:
            ax.text(bar.get_x() + bar.get_width()/2 - 0.04, (val + err) * 1.18, f"{val:.3f}", ha="center", va="bottom", fontsize=4.9, color=C_NAVY, fontweight="bold")
    for bar, val, err in zip(b2, q_m, q_hi):
        if val < 0.04:
            ax.text(bar.get_x() + bar.get_width()/2 + 0.04, (val + err) * 1.18, f"{val:.3f}", ha="center", va="bottom", fontsize=4.9, color=C_BLUE, fontweight="bold")
    ax.set_yscale("log")
    ax.set_xticks(x4)
    ax.set_xticklabels([a[0] for a in arms_d], fontsize=6.1)
    ax.set_ylabel("Forward KL (nats, log)")
    ax.set_ylim(0.008, 0.75)
    ax.grid(True, which="both", axis="y", ls=":", alpha=0.32)
    ax.legend(frameon=True, facecolor="white", loc="upper right", fontsize=6.4)

    fig.tight_layout()
    fig.savefig(FIGS / "fig3_v2_ablations_theory.pdf", bbox_inches="tight")
    fig.savefig(FIGS / "fig3_v2_ablations_theory.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig4_systems_fa2_vllm():
    """Systems figure (Round 8):
      (a) Matched-VRAM Exclusive-GPU RTX 3060 CUDA vLLM serving (Qwen3-4B W8A16, gpu_mem=0.85, L1-LUT + BlockPool tails)
      (b) Multi-Architecture Single-Build True Full-Vocab KL in Production vLLM: Dense Qwen3-4B (151K) & Dense 8B Llama-3.1-8B (128K)
    """
    c_q4 = load_json("vllm_cuda_qwen3_4b_rtx3060_r8_g85.json")["runs"]
    qv_r7 = load_json("r7_vllm_qwen3_4b_fullvocab_kl_b70.json")["runs"]
    ll_v  = load_json("r6_vllm_llama31_8b_fullvocab_kl_b70.json")["runs"]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.75), gridspec_kw={"width_ratios": [1.38, 1.02]})

    # (a) Exclusive-GPU CUDA vLLM serving on RTX 3060 (matched VRAM pool gpu_mem=0.85, L1-LUT + BlockPool tails)
    ax = axes[0]
    ax.set_title("(a) Exclusive-GPU CUDA vLLM Serving: Qwen3-4B (RTX 3060, gpu_mem=0.85)")
    regimes = [
        ("B=1, 16K\n(16K KV)",  "B1_L16K"),
        ("B=2, 8K\n(16K KV)",   "B2_L8K"),
        ("B=4, 8K\n(32K KV)",   "B4_L8K"),
        ("B=8, 8K\n(64K KV)",   "B8_L8K"),
        ("B=8, 12K\n(96K KV)",  "B8_L12K"),
        ("B=8, 16K\n(128K KV)", "B8_L16K"),
    ]
    series = [
        ("FA2 BF16 (1.0×)",     "auto",               "#555555"),
        ("TQ-4b _nc (3.1×)",    "turboquant_4bit_nc", C_PURPLE),
        ("TQ-3b _nc (3.7×)",    "turboquant_3bit_nc", C_VERM),
        ("KIVI-2b fused (6.6×)","kivi_2b2b",          C_BROWN),
        ("MKV 5b/5b (3.1×)",    "manifold_5b5b_fp16", C_ORANGE),
        ("MKV 4b/4b (3.8×)",    "manifold_4b4b",      C_TEAL),
        ("MKV 2b/2b (7.0×)",    "manifold_2b2b",      C_BLUE),
    ]
    x = np.arange(len(regimes))
    w = 0.122
    offsets = (np.arange(len(series)) - (len(series) - 1) / 2.0) * w

    for s_idx, (lbl, key, col) in enumerate(series):
        vals, oom_flags = [], []
        for _, rkey in regimes:
            reg = c_q4[key]["regimes"][rkey]
            if reg.get("oom"):
                vals.append(0.0); oom_flags.append(True)
            else:
                vals.append(reg["agg_decode_tok_s"]); oom_flags.append(False)
        bars = ax.bar(x + offsets[s_idx], vals, w, color=col, label=lbl, edgecolor="#222", lw=0.45)
        for bar, v, is_oom in zip(bars, vals, oom_flags):
            cx = bar.get_x() + bar.get_width() / 2.0
            if is_oom:
                if key in ("auto", "turboquant_4bit_nc"):
                    ax.text(cx, 3.0, "OOM", ha="center", va="bottom", fontsize=4.9,
                            fontweight="bold", color=C_RED, rotation=90)
            else:
                fw = "bold" if key in ("manifold_2b2b", "manifold_4b4b", "kivi_2b2b") else "normal"
                ax.text(cx, v + 3.0, f"{v:.0f}", ha="center", va="bottom", fontsize=4.8,
                        fontweight=fw, color=col if key in ("manifold_2b2b", "manifold_4b4b", "kivi_2b2b") else "#222")

    ax.annotate("4b/4b: 187 tok/s (+22% vs FA2,\n2.64× faster than TQ-4b!)",
                xy=(3 + offsets[-2], c_q4["manifold_4b4b"]["regimes"]["B8_L8K"]["agg_decode_tok_s"] + 11.0),
                xytext=(2.85, 244.0), fontsize=5.6, fontweight="bold", color=C_TEAL, ha="center",
                arrowprops=dict(arrowstyle="->", lw=0.95, color=C_TEAL))
    ax.annotate("1.75× BF16 peak (199.8 tok/s)\nParity w/ KIVI-2b (+5.2% cap)\n5b/4b/2b all > FA2 at B=4, 8K!",
                xy=(3 + offsets[-1] + 0.04, c_q4["manifold_2b2b"]["regimes"]["B8_L8K"]["agg_decode_tok_s"] + 8.0),
                xytext=(4.78, 216.0), fontsize=5.6, fontweight="bold", color=C_BLUE, ha="center",
                arrowprops=dict(arrowstyle="->", lw=1.0, color=C_BLUE))
    ax.set_xticks(x)
    ax.set_xticklabels([r[0] for r in regimes], fontsize=7.0)
    ax.set_ylabel("Aggregate End-to-End Decode (tok/s)")
    ax.set_ylim(0, 278)
    ax.grid(True, axis="y", ls=":", alpha=0.35)
    ax.legend(frameon=True, facecolor="white", loc="upper left", ncol=2, fontsize=5.5)

    # (b) Multi-Architecture Single-Build True Full-Vocab KL vs Capacity in Production vLLM
    ax = axes[1]
    ax.set_title("(b) Single-Build vLLM Full-Vocab KL: Qwen3-4B & Llama-3.1-8B")

    # Curve 1: Qwen3-4B (single-build Round 7, solid markers)
    q3_auto = qv_r7["auto"]["capacity"]["raw_kv_tokens"]
    q3_xs, q3_ys = [], []
    for key in ("manifold_5b5b_fp16", "manifold_4b4b", "manifold_2b2b"):
        q3_xs.append(qv_r7[key]["capacity"]["raw_kv_tokens"] / q3_auto)
        q3_ys.append(qv_r7[key]["accuracy_full_vocab"]["mean_full_kl_vs_auto"])
    ax.plot(q3_xs, q3_ys, color=C_BLUE, marker="o", ms=6.8, lw=1.7, label="Qwen3-4B MKV (5b→2b)", zorder=6)

    # Curve 2: Llama-3.1-8B (solid squares)
    ll_auto = ll_v["auto"]["capacity"]["raw_kv_tokens"]
    ll_xs, ll_ys = [], []
    for key in ("manifold_5b5b_fp16", "manifold_4b4b", "manifold_2b2b"):
        ll_xs.append(ll_v[key]["capacity"]["raw_kv_tokens"] / ll_auto)
        ll_ys.append(ll_v[key]["accuracy_full_vocab"]["mean_full_kl_vs_auto"])
    ax.plot(ll_xs, ll_ys, color=C_TEAL, marker="s", ms=6.4, lw=1.7, ls="-.", label="Llama-3.1-8B MKV (5b→2b)", zorder=6)

    # Qwen3-4B baselines (filled diamonds/triangles, all from same single-build JSON!)
    for lbl, key, col, mk, xy_off in [
        ("Q3 FP8",      "fp8",                   C_GRAY,   "D", (1.85, 0.0086)),
        ("Q3 TQ4+CS",   "turboquant_4bit_nc+cs", C_PURPLE, "D", (2.75, 0.0155)),
        ("Q3 TQ3+CS",   "turboquant_3bit_nc+cs", C_VERM,   "^", (3.65, 0.0480)),
        ("Q3 KIVI-2b",  "kivi_2b2b",             C_BROWN,  "P", (5.55, 0.0285)),
    ]:
        cap = qv_r7[key]["capacity"]["raw_kv_tokens"] / q3_auto
        kl = qv_r7[key]["accuracy_full_vocab"]["mean_full_kl_vs_auto"]
        ax.scatter([cap], [kl], color=col, marker=mk, s=56, zorder=5, edgecolor="#222", lw=0.7)
        ax.annotate(lbl, xy=(cap, kl), xytext=xy_off,
                    fontsize=5.7, ha="center", color="#333" if col == C_GRAY else col,
                    arrowprops=dict(arrowstyle="->", lw=0.7, color="#333" if col == C_GRAY else col, alpha=0.8))

    # Llama-3.1-8B baselines (hollow markers with bold edge)
    for lbl, key, col, mk, xy_txt in [
        ("L8 FP8",     "fp8",                C_GRAY,   "D", (1.95, 0.0014)),
        ("L8 TQ4",     "turboquant_4bit_nc", C_PURPLE, "D", (2.25, 0.0049)),
        ("L8 KIVI-2b", "kivi_2b2b",          C_BROWN,  "P", (5.75, 0.1100)),
    ]:
        cap = ll_v[key]["capacity"]["raw_kv_tokens"] / ll_auto
        kl = ll_v[key]["accuracy_full_vocab"]["mean_full_kl_vs_auto"]
        ax.scatter([cap], [kl], facecolors="white", edgecolors=col, marker=mk, s=62, zorder=5, lw=1.4)
        ax.annotate(lbl, xy=(cap, kl), xytext=xy_txt, fontsize=5.7, ha="center",
                    color="#333" if col == C_GRAY else col, fontweight="bold",
                    arrowprops=dict(arrowstyle="->", lw=0.75, color="#333" if col == C_GRAY else col))

    ax.annotate("7.3× lower KL\nthan L8 KIVI-2b", xy=(ll_xs[-1], ll_ys[-1] * 0.85), xytext=(6.05, 0.0019),
                fontsize=5.8, ha="center", color=C_TEAL, fontweight="bold",
                bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=1.0),
                arrowprops=dict(arrowstyle="->", lw=0.85, color=C_TEAL, ls="--"))
    ax.annotate("5.3× lower KL\nthan Q3 TQ4+CS", xy=(q3_xs[1], q3_ys[1] * 0.88), xytext=(4.45, 0.00046),
                fontsize=5.8, ha="center", color=C_BLUE, fontweight="bold",
                bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=1.0),
                arrowprops=dict(arrowstyle="->", lw=0.85, color=C_BLUE, ls="--"))

    ax.set_yscale("log")
    ax.set_xlim(1.3, 7.2)
    ax.set_ylim(0.00032, 0.17)
    ax.set_xlabel("Realized vLLM KV Capacity (× vs. BF16 auto, @8 seqs)")
    ax.set_ylabel("Full-Vocab Forward KL vs. BF16 auto (log)")
    ax.grid(True, which="both", ls=":", alpha=0.35)
    ax.legend(frameon=True, facecolor="white", loc="lower right", fontsize=6.0)

    fig.tight_layout()
    fig.savefig(FIGS / "fig4_systems_fa2_vllm.pdf", bbox_inches="tight")
    fig.savefig(FIGS / "fig4_systems_fa2_vllm.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig1_method_manifold()
    print("Wrote fig1_method_manifold.{pdf,png}")
    fig2_v2_pareto()
    print("Wrote fig2_v2_pareto.{pdf,png}")
    fig3_v2_ablations_theory()
    print("Wrote fig3_v2_ablations_theory.{pdf,png}")
    fig4_systems_fa2_vllm()
    print("Wrote fig4_systems_fa2_vllm.{pdf,png}")
