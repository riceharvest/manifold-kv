#!/usr/bin/env python3
"""
Generate publication-grade 2x2 Pareto figure for SergiioB/xe-serve
Qwen4-35B-A3B-XeBit4.9 KV quantization choices on 1x Intel Arc Pro B70.

Panels:
  A. KV Compression Ratio vs Mean Full-Vocab KL(BF16 || mode) (Pareto Frontier)
  B. Full 7x7 Pairwise KL Matrix KL(P || Q) (incl. direct match to BF16, INT8, INT4)
  C. Arc Pro B70 Decode Speed (tok/s) from 64 to 256K Context
  D. Measured Mapped KV VRAM at 256K Context (GiB) & Max Context in 10 GiB B70 Pool
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

QUALITY_JSON = Path("/home/dario/manifold-kv/results/xe_serve_qwen4_kv_pareto.json")
SPEED_JSON   = Path("/home/dario/manifold-kv/results/xe_serve_qwen4_kv_speed.json")
OUT_PNG      = Path("/home/dario/manifold-kv/results/xe_serve_qwen4_kv_pareto.png")


def main():
    q = json.loads(QUALITY_JSON.read_text())
    s = json.loads(SPEED_JSON.read_text())
    modes = q["modes"]
    by_mode = {m["mode"]: m for m in modes}

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "grid.color": "#cbd5e1",
        "grid.linestyle": "--",
        "grid.alpha": 0.55,
    })

    fig, axes = plt.subplots(2, 2, figsize=(17.6, 12.2), dpi=220, facecolor="#ffffff")
    plt.subplots_adjust(left=0.055, right=0.975, top=0.905, bottom=0.095, wspace=0.22, hspace=0.30)
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    order = ["bf16", "int8", "manifold_5b", "int4", "manifold_4b", "manifold_3b", "manifold_2b"]

    # ------------------------------------------------------------------
    # Panel A: Pareto Frontier (Compression Ratio vs Mean KL to BF16)
    # ------------------------------------------------------------------
    ax_a.set_facecolor("#f8fafc")
    frontier_names = ["bf16", "int8", "manifold_5b", "manifold_4b", "manifold_3b", "manifold_2b"]
    fx = [by_mode[n]["compression_vs_bf16"] for n in frontier_names]
    fy = [by_mode[n]["kl_vs_bf16_mean"] for n in frontier_names]
    ax_a.plot(fx, fy, color="#0f766e", linestyle="--", linewidth=1.9, alpha=0.80, zorder=2, label="Pareto frontier")
    ax_a.fill_between(fx, fy, 0.098, color="#e2e8f0", alpha=0.25, zorder=1)

    for m in modes:
        name = m["mode"]
        x, y = m["compression_vs_bf16"], m["kl_vs_bf16_mean"]
        is_mf = m["family"] == "ManifoldKV"
        color = "#0ea5e9" if is_mf else ("#dc2626" if name == "int4" else "#475569")
        marker = "o" if is_mf else ("X" if name == "int4" else "s")
        ax_a.scatter(x, y, s=135 if is_mf else 125, c=color, marker=marker,
                     edgecolors="#0f172a", linewidths=1.1, zorder=5)

    ax_a.scatter([], [], s=100, c="#475569", marker="s", edgecolors="#0f172a", label="xe-serve built-in (bf16, int8)")
    ax_a.scatter([], [], s=100, c="#dc2626", marker="X", edgecolors="#0f172a", label="xe-serve built-in int4 (dominated)")
    ax_a.scatter([], [], s=100, c="#0ea5e9", marker="o", edgecolors="#0f172a", label="ManifoldKV (CS + FWHT-256 + LM + 4-tok sinks)")

    annots = {
        "bf16":        (0.88,  0.0115, "bf16 (1.00x)\n512 B/h | PPL 7.142", "#334155"),
        "int8":        (1.05,  0.0365, "int8 (1.97x)\nKL 0.0169 | ΔPPL +0.005", "#334155"),
        "manifold_5b": (2.30,  0.0005, "manifold_5b (3.12x)\nKL 0.0203 | KL(i8->m) 0.0202\n-37% KV vs int8", "#0369a1"),
        "int4":        (2.75,  0.0490, "int4 g32 (3.56x)\nKL 0.0278 | ΔPPL +0.027\n(dominated by manifold_4b)", "#b91c1c"),
        "manifold_4b": (4.70,  0.0110, "manifold_4b (3.88x)\nKL 0.0250 | ΔPPL +0.005\n-8.3% KV & -10.1% KL vs int4", "#0369a1"),
        "manifold_3b": (5.45,  0.0345, "manifold_3b (5.12x)\nKL 0.0387 | ΔPPL +0.052\n-31% KV vs int4", "#0369a1"),
        "manifold_2b": (4.95,  0.0815, "manifold_2b (7.53x)\nKL 0.0867 | ΔPPL +0.136\n3.21M ctx in 10 GiB pool", "#0369a1"),
    }
    for name, (tx, ty, txt, col) in annots.items():
        m = by_mode[name]
        x, y = m["compression_vs_bf16"], m["kl_vs_bf16_mean"]
        ax_a.annotate(
            txt, xy=(x, y), xytext=(tx, ty),
            fontsize=8.2, fontweight="bold" if name in ("manifold_4b", "manifold_5b", "int4") else "normal",
            color=col,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#ffffff", edgecolor=col, alpha=0.95, linewidth=0.85),
            arrowprops=dict(arrowstyle="-|>", color=col, lw=0.95, shrinkA=2, shrinkB=5),
            zorder=6,
        )

    ax_a.set_title("A. KV Compression vs Full-Vocab KL (Pareto Frontier)", fontsize=11.8, fontweight="bold", pad=10, color="#0f172a")
    ax_a.set_xlabel("KV Compression Ratio vs BF16 (higher is better →)", fontsize=9.8, fontweight="bold", color="#1e293b")
    ax_a.set_ylabel("Mean Full-Vocab KL(BF16 || mode) (lower is better ↓)", fontsize=9.8, fontweight="bold", color="#1e293b")
    ax_a.set_xlim(0.7, 8.2)
    ax_a.set_ylim(-0.008, 0.097)
    ax_a.grid(True)
    ax_a.legend(loc="upper left", fontsize=8.2, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    # ------------------------------------------------------------------
    # Panel B: 7x7 Pairwise KL Matrix (KL(P || Q))
    # ------------------------------------------------------------------
    labels = ["bf16\n(1.0x)", "int8\n(2.0x)", "mf_5b\n(3.1x)", "int4\n(3.6x)", "mf_4b\n(3.9x)", "mf_3b\n(5.1x)", "mf_2b\n(7.5x)"]
    mat = np.array([[q["pairwise_kl"][r][c] for c in order] for r in order], dtype=float)
    im = ax_b.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=0.095, aspect="auto")
    ax_b.set_xticks(range(len(order)))
    ax_b.set_yticks(range(len(order)))
    ax_b.set_xticklabels(labels, fontsize=8.5, fontweight="bold")
    ax_b.set_yticklabels(labels, fontsize=8.5, fontweight="bold")
    ax_b.set_xlabel("Target KV Mode (Q)", fontsize=9.8, fontweight="bold", color="#1e293b")
    ax_b.set_ylabel("Reference KV Mode (P)", fontsize=9.8, fontweight="bold", color="#1e293b")
    ax_b.set_title("B. Pairwise Full-Vocab KL(P || Q) vs BF16, INT8 & INT4", fontsize=11.8, fontweight="bold", pad=10, color="#0f172a")

    for i in range(len(order)):
        for j in range(len(order)):
            v = mat[i, j]
            txt = "0" if i == j else f"{v:.4f}"
            tc = "#ffffff" if v > 0.050 else "#0f172a"
            fw = "bold" if (i in (0, 1, 3) and i != j) else "normal"
            ax_b.text(j, i, txt, ha="center", va="center", fontsize=8.1, color=tc, fontweight=fw)

    for r_idx, rc in [(0, "#0f172a"), (1, "#0284c7"), (3, "#dc2626")]:
        rect = plt.Rectangle((-0.5, r_idx - 0.5), len(order), 1.0, fill=False, edgecolor=rc, linewidth=1.7, zorder=4)
        ax_b.add_patch(rect)

    cb = fig.colorbar(im, ax=ax_b, fraction=0.044, pad=0.03)
    cb.ax.tick_params(labelsize=8.2)
    cb.set_label("KL Divergence (nats)", fontsize=8.8)

    # ------------------------------------------------------------------
    # Panel C: Arc Pro B70 Decode Throughput (64 .. 256K) — 4 honest headline lines
    # ------------------------------------------------------------------
    ax_c.set_facecolor("#f8fafc")
    depths = [str(d) for d in s["depths"]]
    depth_labels = ["64", "2K\n(dense)", "8K\n(QSA)", "32K", "64K", "128K", "256K"]
    x_idx = np.arange(len(depths))
    headline_c = ["bf16", "int4", "manifold_4b", "manifold_2b"]
    style = {
        "bf16":        ("#334155", "s", "--", 2.2, "bf16 (1.0x)"),
        "int4":        ("#dc2626", "X", ":",  2.2, "int4 g32 (3.6x, xe-serve fastest)"),
        "manifold_4b": ("#0284c7", "o", "-",  2.7, "manifold_4b (3.9x, beats int4 @256K)"),
        "manifold_2b": ("#059669", "D", "-",  2.7, "manifold_2b (7.5x, 0.92 GiB @256K)"),
    }
    ax_c.axvspan(5.65, 6.35, color="#e0f2fe", alpha=0.45, zorder=1)
    for name in headline_c:
        ys = [s["modes"][name][d]["decode_tok_s"] for d in depths]
        col, mk, ls, lw, lbl = style[name]
        ax_c.plot(x_idx, ys, color=col, marker=mk, linestyle=ls, linewidth=lw,
                  markersize=7.2, label=lbl, zorder=4)

    # Clean direct end labels at 256K (non-overlapping)
    end_offsets = {
        "manifold_2b": (6.25, 102.5, "mf_2b: 99.0 tok/s (+19%)"),
        "manifold_4b": (6.25,  97.2, "mf_4b: 97.1 tok/s (+16%)"),
        "int4":        (6.25,  91.8, "int4:  96.8 tok/s (+16%)"),
        "bf16":        (6.25,  83.5, "bf16:  83.5 tok/s"),
    }
    for name in headline_c:
        y_val = s["modes"][name]["262144"]["decode_tok_s"]
        col = style[name][0]
        tx, ty, txt = end_offsets[name]
        ax_c.annotate(
            txt,
            xy=(6.06, y_val), xytext=(tx, ty),
            fontsize=8.4, fontweight="bold", color=col, va="center", ha="left",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.85, alpha=0.8),
            zorder=6,
        )

    ax_c.set_xticks(x_idx)
    ax_c.set_xticklabels(depth_labels, fontsize=8.8, fontweight="bold")
    ax_c.set_xlim(-0.25, 8.55)
    ax_c.set_xlabel("Context Depth (tokens)", fontsize=9.8, fontweight="bold", color="#1e293b")
    ax_c.set_ylabel("Decode Throughput (tok/s, M=1, B70)", fontsize=9.8, fontweight="bold", color="#1e293b")
    ax_c.set_title("C. Decode Speed Scaling — Key Tiers + Fastest Built-in (64 → 256K)", fontsize=11.4, fontweight="bold", pad=10, color="#0f172a")
    ax_c.set_ylim(78, 123)
    ax_c.grid(True)
    ax_c.legend(loc="upper center", fontsize=8.0, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", ncol=2, columnspacing=1.0)

    # ------------------------------------------------------------------
    # Panel D: Mapped KV VRAM at 256K (GiB) & Max Context on 1x B70
    # ------------------------------------------------------------------
    ax_d.set_facecolor("#f8fafc")
    y_pos = np.arange(len(order))
    vram_256k_gib = [s["modes"][n]["262144"]["kv_vram_mib"] / 1024.0 for n in order]
    bar_colors = ["#0ea5e9" if by_mode[n]["family"] == "ManifoldKV" else ("#dc2626" if n == "int4" else "#475569") for n in order]
    bars = ax_d.barh(y_pos, vram_256k_gib, height=0.62, color=bar_colors, edgecolor="#0f172a", linewidth=0.9, alpha=0.90)
    ax_d.set_yticks(y_pos)
    ax_d.set_yticklabels([f"{n}" for n in order], fontsize=9.0, fontweight="bold")
    ax_d.invert_yaxis()
    ax_d.set_xlabel("Measured Physical GPU KV VRAM Mapped at 256K Context (GiB, incl. QSA indexer)", fontsize=9.4, fontweight="bold", color="#1e293b")
    ax_d.set_title("D. Physical KV VRAM at 256K & Max Context in 10 GiB B70 Pool", fontsize=11.8, fontweight="bold", pad=10, color="#0f172a")
    xmax = max(vram_256k_gib) * 1.72
    ax_d.set_xlim(0, xmax)
    ax_d.grid(True, axis="x")

    for i, (bar, gib, name) in enumerate(zip(bars, vram_256k_gib, order)):
        max_ctx_k = by_mode[name]["max_ctx_10gib_pool"] / 1000.0
        max_ctx_str = f"{max_ctx_k/1000.0:.2f}M" if max_ctx_k >= 1000.0 else f"{max_ctx_k:.0f}K"
        dec_256 = s["modes"][name]["262144"]["decode_tok_s"]
        ax_d.text(
            gib + 0.08, bar.get_y() + bar.get_height() / 2.0,
            f"{gib:.2f} GiB  |  max {max_ctx_str} ctx  |  {dec_256:.1f} tok/s @256K",
            va="center", ha="left", fontsize=8.3,
            fontweight="bold" if name in ("manifold_4b", "manifold_5b", "int4", "bf16") else "normal",
            color="#0f172a",
        )

    fig.suptitle(
        "SergiioB/xe-serve · Qwen4-35B-A3B-XeBit4.9 (1× Intel Arc Pro B70, 30.3 GiB) — KV Quantization Pareto Frontier",
        fontsize=14.2, fontweight="bold", y=0.962, color="#0f172a",
    )
    fig.text(
        0.5, 0.016,
        "Quality: WikiText-2 test (8,192 tokens: S=2 × L=4096, full V=248,320 FP32 logits; dense pos<2051 + QSA sparse pos≥2051).  "
        "Speed & VRAM: warm M=1 decode across 64..256K mapped 2 MiB GPU pages. All ManifoldKV decode/store kernels: 128 GRF, 0 spills.",
        ha="center", fontsize=8.8, color="#475569",
    )

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, bbox_inches="tight", dpi=220)
    print(f"Saved 2x2 Pareto chart -> {OUT_PNG}")


if __name__ == "__main__":
    main()
