#!/usr/bin/env python3
"""make_v3_paper_figures.py — Publication-grade PDF/PNG figures for ManifoldKV v3.

Generates:
  1. paper/figs/fig5_v3_6model_pareto.{pdf,png}
     2x3 grid across 6 modern 2025-2026 architectures (1.7B -> 31.3B, D in {128, 256, 512}):
     LFM3-1.7B, Qwen3-8B, Qwen3-30B-A3B, Qwen3.5-4B, Qwen3.8-27B, Gemma-4-31B-it.
     Plots ManifoldKV v3 (E8 + 5b), ManifoldKV v3 S4D-2b, ManifoldKV v2 Scalar,
     TurboQuant (+CS, _nc), official SealKV (D=128 only), FP8, and INT8.

  2. paper/figs/fig6_v3_highbatch_roofline.{pdf,png}
     1x3 systems figure:
       (a) NVIDIA L4 (sm_89, 24 GB) high-batch T=16K decode latency (B=8..512)
       (b) NVIDIA RTX PRO 6000 Blackwell (sm_120, 96 GB) T=16K decode latency (B=128..1024)
           including vLLM/SGLang 4-way planar S4D-2b & BF16 OOM boundary
       (c) Static bias=316 MSE resilience (SealKV vs ManifoldKV S4D-2b / 4b) &
           cross-engine hyper-optimization speedups across 5 upstream PRs.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path("/home/dario/manifold-kv/results")
FIGS = Path("/home/dario/manifold-kv/paper/figs")
FIGS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 8.8,
        "axes.titlesize": 9.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.4,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 7.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

# Okabe-Ito colorblind-safe palette (matching make_figures_v2.py)
C_BLUE = "#0072B2"
C_SKY = "#56B4E9"
C_TEAL = "#009E73"
C_ORANGE = "#E69F00"
C_VERM = "#D55E00"
C_PURPLE = "#882255"
C_GOLD = "#D9A300"
C_GRAY = "#555555"
C_RED = "#B2182B"


def _load_shootout(fname: str) -> dict[str, dict]:
    p = RES / fname
    if not p.exists():
        return {}
    d = json.loads(p.read_text())
    return {r["arm"]: r for r in d.get("results", [])}


def _load_sealkv(fname: str) -> dict[str, dict]:
    p = RES / fname
    if not p.exists():
        return {}
    return json.loads(p.read_text()).get("arms", {})


def _comp_ratio(D: int, bits_k: int, bits_v: int, is_sealkv: bool = False) -> float:
    bf16_b = 4 * D
    if is_sealkv:
        # SealKV: (bits_k + bits_v)*D/8 + scales/meta (~13 B/h/t at D=128 -> 77/109/141 B)
        b = (bits_k + bits_v) * D / 8.0 + 13.0
    else:
        b = (bits_k + bits_v) * D / 8.0 + 4.0 + (4.0 * D) / 64.0
    return bf16_b / b


def make_fig5_pareto():
    panels = [
        ("LFM3-1.7B (Hybrid, D=128)", 128, "phase2_shootout_lfm3_1.7b.json", None, None),
        (
            "Qwen3-8B (Dense 36L, D=128)",
            128,
            "phase2_shootout_qwen3_8b.json",
            "phase4_s4d_qwen3_8b.json",
            "phase5_sealkv_vs_mkv_qwen3_8b.json",
        ),
        (
            "Qwen3-30B-A3B (MoE 48L, D=128)",
            128,
            "phase4_shootout_qwen3_30b_a3b.json",
            None,
            "phase5_sealkv_vs_mkv_qwen3_30b_a3b.json",
        ),
        ("Qwen3.5-4B (Hybrid, D=256)", 256, "phase2_shootout_qwen35_4b.json", None, None),
        (
            "Qwen3.8-27B (Hybrid 16L, D=256)",
            256,
            "phase4_shootout_qwen38_27b.json",
            "phase5_s4d_qwen38_27b.json",
            None,
        ),
        (
            "Gemma-4-31B-it (Hybrid 10L, D=512)",
            512,
            "phase4_shootout_gemma4_31b.json",
            "phase5_s4d_gemma4_31b.json",
            None,
        ),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.2), dpi=300)
    axes = axes.ravel()

    legend_handles = {}

    for ax, (title, D, main_fn, s4d_fn, seal_fn) in zip(axes, panels):
        arms = _load_shootout(main_fn)
        s4d_arms = _load_shootout(s4d_fn) if s4d_fn else {}
        seal_arms = _load_sealkv(seal_fn) if seal_fn else {}

        # Merge S4D from seal_arms if not in s4d_arms
        def get_s4d_kl():
            cands = []
            for src in (s4d_arms, arms):
                for k in ("manifold_s4d_2b2b", "manifold_s4d_2b2b_vproj"):
                    if k in src:
                        cands.append((src[k]["compression_vs_bf16"], src[k]["mean_kl"]))
            for k in ("manifold_s4d_2b2b", "manifold_s4d_2b2b_vproj"):
                if k in seal_arms:
                    cands.append((_comp_ratio(D, 2, 2), seal_arms[k]["kl"]))
            if not cands:
                return None
            return min(cands, key=lambda t: t[1])

        # 1. ManifoldKV v2 scalar curve
        v2_order = ["manifold_5b5b_fp16", "manifold_4b4b", "manifold_3b3b", "manifold_2b2b"]
        v2_pts = [
            (arms[k]["compression_vs_bf16"], arms[k]["mean_kl"])
            for k in v2_order
            if k in arms and arms[k]["mean_kl"] > 0
        ]
        if v2_pts:
            xs, ys = zip(*v2_pts)
            (h,) = ax.plot(
                xs, ys, "--o", color=C_SKY, lw=1.3, ms=4.2, alpha=0.9, label="MKV v2 Scalar"
            )
            legend_handles.setdefault("MKV v2 Scalar", h)

        # 2. ManifoldKV v3 E8 curve (5b -> e8_4b4b -> e8_3b3b -> best e8_2b2b)
        v3_pts = []
        if "manifold_5b5b_fp16" in arms:
            v3_pts.append(
                (arms["manifold_5b5b_fp16"]["compression_vs_bf16"], arms["manifold_5b5b_fp16"]["mean_kl"])
            )
        for k in ("manifold_e8_4b4b", "manifold_e8_3b3b"):
            if k in arms:
                v3_pts.append((arms[k]["compression_vs_bf16"], arms[k]["mean_kl"]))
        e8_2b = [
            (arms[k]["compression_vs_bf16"], arms[k]["mean_kl"])
            for k in ("manifold_e8_2b2b", "manifold_e8_2b2b_vproj")
            if k in arms
        ]
        if e8_2b:
            v3_pts.append(min(e8_2b, key=lambda t: t[1]))
        if v3_pts:
            xs, ys = zip(*v3_pts)
            (h,) = ax.plot(
                xs, ys, "-o", color=C_BLUE, lw=2.1, ms=5.4, zorder=5, label="MKV v3 (E8 + 5b)"
            )
            legend_handles.setdefault("MKV v3 (E8 + 5b)", h)

        # 3. ManifoldKV v3 S4D-2b (hardware-fast 1-KB L1 LUT)
        s4d_pt = get_s4d_kl()
        if s4d_pt is not None:
            h = ax.scatter(
                [s4d_pt[0]],
                [s4d_pt[1]],
                marker="D",
                s=46,
                color=C_TEAL,
                edgecolor="black",
                linewidth=0.6,
                zorder=7,
                label="MKV v3 S4D-2b (1-KB LUT)",
            )
            legend_handles.setdefault("MKV v3 S4D-2b (1-KB LUT)", h)

        # 4. TurboQuant (+CS, _nc) curve
        tq_order = ["tq_k8v4", "tq_4bit_nc", "tq_k3v4_nc", "tq_3bit_nc", "tq_2bit_nc"]
        tq_pts = [
            (arms[k]["compression_vs_bf16"], arms[k]["mean_kl"])
            for k in tq_order
            if k in arms and arms[k]["mean_kl"] > 0
        ]
        if tq_pts:
            xs, ys = zip(*tq_pts)
            (h,) = ax.plot(
                xs, ys, "-^", color=C_VERM, lw=1.6, ms=5.0, zorder=4, label="TurboQuant (+CS, _nc)"
            )
            legend_handles.setdefault("TurboQuant (+CS, _nc)", h)

        # 5. Official SealKV (CPTC Viterbi) on D=128
        if seal_arms:
            seal_map = [
                ("sealkv_k4v4", _comp_ratio(D, 4, 4, is_sealkv=True)),
                ("sealkv_k4v2", _comp_ratio(D, 4, 2, is_sealkv=True)),
                ("sealkv_k2v2", _comp_ratio(D, 2, 2, is_sealkv=True)),
            ]
            s_pts = [(cr, seal_arms[k]["kl"]) for k, cr in seal_map if k in seal_arms and seal_arms[k]["kl"] > 0]
            if s_pts:
                xs, ys = zip(*s_pts)
                (h,) = ax.plot(
                    xs,
                    ys,
                    ":s",
                    color=C_PURPLE,
                    lw=1.7,
                    ms=5.0,
                    zorder=6,
                    label="SealKV (CPTC Viterbi, D=128 only)",
                )
                legend_handles.setdefault("SealKV (CPTC Viterbi, D=128 only)", h)
        elif D > 128:
            ax.text(
                0.97,
                0.06,
                f"SealKV unsupported\n(hardcodes D=128)",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=6.6,
                color=C_PURPLE,
                style="italic",
                bbox=dict(boxstyle="round,pad=0.2", fc="#f9f2f6", ec=C_PURPLE, lw=0.5, alpha=0.85),
            )

        # 6. FP8 & INT8 hardware baselines
        if "fp8" in arms:
            h = ax.scatter(
                [arms["fp8"]["compression_vs_bf16"]],
                [arms["fp8"]["mean_kl"]],
                marker="X",
                s=44,
                color=C_GRAY,
                zorder=6,
                label="FP8 (E4M3)",
            )
            legend_handles.setdefault("FP8 (E4M3)", h)
        if "int8" in arms:
            h = ax.scatter(
                [arms["int8"]["compression_vs_bf16"]],
                [arms["int8"]["mean_kl"]],
                marker="P",
                s=40,
                color="#222222",
                zorder=6,
                label="INT8",
            )
            legend_handles.setdefault("INT8", h)

        # Callout on Qwen3-30B-A3B 2-bit TQ collapse
        if "Qwen3-30B-A3B" in title and "tq_2bit_nc" in arms and "manifold_e8_2b2b" in arms:
            tq2 = arms["tq_2bit_nc"]
            ax.annotate(
                "19.6x lower KL\nvs TQ-2b",
                xy=(arms["manifold_e8_2b2b"]["compression_vs_bf16"], arms["manifold_e8_2b2b"]["mean_kl"]),
                xytext=(4.35, 0.14),
                fontsize=6.8,
                fontweight="bold",
                color=C_BLUE,
                arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.9),
            )

        ax.set_yscale("log")
        ax.set_xlim(1.6, 8.2)
        ax.grid(True, which="both", ls=":", lw=0.45, alpha=0.55)
        ax.set_title(title, pad=5)
        if ax in axes[3:]:
            ax.set_xlabel("KV Compression Ratio vs. BF16 (×)")
        if ax in (axes[0], axes[3]):
            ax.set_ylabel("Forward KL vs. BF16 (log, lower is better)")

    order = [
        "MKV v3 (E8 + 5b)",
        "MKV v3 S4D-2b (1-KB LUT)",
        "MKV v2 Scalar",
        "TurboQuant (+CS, _nc)",
        "SealKV (CPTC Viterbi, D=128 only)",
        "FP8 (E4M3)",
        "INT8",
    ]
    handles = [legend_handles[k] for k in order if k in legend_handles]
    labels = [k for k in order if k in legend_handles]
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        frameon=True,
        framealpha=0.95,
        edgecolor="#cccccc",
        bbox_to_anchor=(0.5, 0.995),
    )
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    for ext in ("pdf", "png"):
        fig.savefig(FIGS / f"fig5_v3_6model_pareto.{ext}", dpi=300)
    plt.close(fig)
    print("Wrote paper/figs/fig5_v3_6model_pareto.{pdf,png}")


def make_fig6_roofline():
    l4 = json.loads((RES / "phase3_fp8mma_e8_l4.json").read_text())
    bw = json.loads((RES / "phase3_fp8mma_e8_blackwell_sm120.json").read_text())
    eng_p = RES / "phase5_engine_prs_blackwell_sm120.json"
    eng = json.loads(eng_p.read_text()) if eng_p.exists() else {}
    seal_p = RES / "phase5_sealkv_vs_mkv_qwen3_8b.json"
    seal = json.loads(seal_p.read_text()) if seal_p.exists() else {}

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.6), dpi=300)

    # Panel (a): Ada L4 (sm_89) T=16K, B=8..512
    ax = axes[0]
    rows_l4 = [r for r in l4["benchmarks"] if r["T"] == 16384 and r["B"] >= 8]
    Bs = [r["B"] for r in rows_l4]
    x = np.arange(len(Bs))
    bf16_y = [r["bf16_ms"] if r["bf16_ms"] is not None else np.nan for r in rows_l4]
    fp8_y = [r["fp8_ms"] for r in rows_l4]
    m42_y = [r["mkv_4b2b_ms"] for r in rows_l4]
    m22_y = [r["mkv_2b2b_ms"] for r in rows_l4]
    ax.plot(x, bf16_y, "--s", color=C_RED, lw=1.5, ms=4.5, label="BF16 SDPA (OOM ≥256)")
    ax.plot(x, fp8_y, "-^", color=C_GRAY, lw=1.6, ms=4.8, label="Native FP8 KV")
    ax.plot(x, m42_y, "-o", color=C_ORANGE, lw=1.8, ms=4.8, label="MKV 4b2b FP8-MMA")
    ax.plot(x, m22_y, "-D", color=C_BLUE, lw=2.0, ms=5.0, label="MKV 2b2b FP8-MMA")
    for i, r in enumerate(rows_l4):
        if r["bf16_ms"] is None:
            ax.annotate("OOM", (x[i], fp8_y[i] * 1.48), ha="center", fontsize=6.6, color=C_RED, fontweight="bold")
    ax.annotate(
        f"{fp8_y[-1]/m22_y[-1]:.2f}× vs FP8",
        xy=(x[-1], m22_y[-1]),
        xytext=(x[-2] - 0.15, m22_y[-1] * 0.25),
        fontsize=7.0,
        fontweight="bold",
        color=C_BLUE,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.9),
    )
    ax.set_yscale("log")
    ax.set_ylim(0.3, 85.0)
    ax.set_xticks(x)
    ax.set_xticklabels([str(b) for b in Bs])
    ax.set_xlabel("Batch Size B (T = 16,384)")
    ax.set_ylabel("Decode Attention Latency (ms, log)")
    ax.set_title("(a) NVIDIA L4 (sm_89, 24 GB)")
    ax.grid(True, which="both", ls=":", lw=0.45, alpha=0.55)
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)

    # Panel (b): Blackwell (sm_120, 96 GB) T=16K, B=128..1024 + PR S4D-2b
    ax = axes[1]
    rows_bw = [r for r in bw["benchmarks"] if r["T"] == 16384 and r["B"] >= 128]
    Bs_b = [r["B"] for r in rows_bw]
    xb = np.arange(len(Bs_b))
    bf16_b = [r["bf16_ms"] if r["bf16_ms"] is not None else np.nan for r in rows_bw]
    fp8_b = [r["fp8_ms"] for r in rows_bw]
    m42_b = [r["mkv_4b2b_ms"] for r in rows_bw]
    m22_b = [r["mkv_2b2b_ms"] for r in rows_bw]
    ax.plot(xb, bf16_b, "--s", color=C_RED, lw=1.5, ms=4.5, label="BF16 SDPA (OOM @1024)")
    ax.plot(xb, fp8_b, "-^", color=C_GRAY, lw=1.6, ms=4.8, label="Native FP8 KV")
    ax.plot(xb, m42_b, "-o", color=C_ORANGE, lw=1.8, ms=4.8, label="MKV 4b2b FP8-MMA")
    ax.plot(xb, m22_b, "-D", color=C_BLUE, lw=2.0, ms=5.0, label="MKV 2b2b FP8-MMA")

    # Overlay vLLM/SGLang 4-way planar S4D-2b at B=128, 256 if present
    sgl_benches = eng.get("sglang", {}).get("benchmarks", [])
    s4d_xs, s4d_ys = [], []
    for idx_b, bval in enumerate(Bs_b):
        for r in sgl_benches:
            if r["T"] == 16384 and r["B"] == bval:
                val = r.get("manifold_s4d_2b2b_new_auto_ms") or r.get("manifold_s4d_2b2b_old_fp16lut_ms")
                if val is not None:
                    s4d_xs.append(idx_b)
                    s4d_ys.append(val)
    if s4d_xs:
        ax.plot(
            s4d_xs,
            s4d_ys,
            "-*",
            color=C_TEAL,
            lw=2.0,
            ms=8.0,
            zorder=7,
            label="PR 4-Way S4D-2b (L1 LUT)",
        )
        sp_s4d = fp8_b[s4d_xs[-1]] / s4d_ys[-1]
        ax.annotate(
            f"{sp_s4d:.2f}× vs FP8",
            xy=(s4d_xs[-1], s4d_ys[-1]),
            xytext=(s4d_xs[-1] + 0.45, s4d_ys[-1] * 0.56),
            fontsize=6.9,
            fontweight="bold",
            color=C_TEAL,
            arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.9),
        )

    ax.annotate("OOM\n(16.8M KV)", (xb[-1], fp8_b[-1] * 1.32), ha="center", fontsize=6.5, color=C_RED, fontweight="bold")
    ax.set_yscale("log")
    ax.set_ylim(0.75, 24.0)
    ax.set_xticks(xb)
    ax.set_xticklabels([str(b) for b in Bs_b])
    ax.set_xlabel("Batch Size B (T = 16,384)")
    ax.set_title("(b) RTX PRO 6000 Blackwell (sm_120, 96 GB)")
    ax.grid(True, which="both", ls=":", lw=0.45, alpha=0.55)
    ax.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=6.5)

    # Panel (c): Static bias=316 MSE resilience (SealKV INT4 mean collapse vs MKV FP16 gated DC)
    ax = axes[2]
    synth = seal.get("synthetic_codec_benchmark", {})
    dc316 = synth.get("adversarial_dc316", {})
    if dc316:
        labels_c = ["SealKV\n2b (INT4 μ)", "SealKV\n4b (INT4 μ)", "MKV v3\nS4D-2b", "MKV v2\n4b Scalar"]
        vals_c = [
            dc316["sealkv_2b"]["mse"],
            dc316["sealkv_4b"]["mse"],
            dc316["manifold_s4d_2b"]["mse"],
            dc316["manifold_4b"]["mse"],
        ]
        cols_c = [C_RED, C_PURPLE, C_TEAL, C_BLUE]
        bars = ax.bar(np.arange(len(labels_c)), vals_c, color=cols_c, width=0.58, edgecolor="black", lw=0.6)
        ax.set_yscale("log")
        ax.set_ylim(3e-3, 600.0)
        for bar, v in zip(bars, vals_c):
            lbl = f"{v:.1f}" if v >= 1.0 else f"{v:.4f}"
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v * 1.35,
                lbl,
                ha="center",
                va="bottom",
                fontsize=7.2,
                fontweight="bold",
            )
        ratio_2b = dc316["sealkv_2b"]["mse"] / dc316["manifold_s4d_2b"]["mse"]
        ax.annotate(
            f"{ratio_2b:,.0f}× lower MSE\n(Theorem 5)",
            xy=(2, vals_c[2]),
            xytext=(1.75, 18.0),
            ha="center",
            fontsize=7.0,
            fontweight="bold",
            color=C_TEAL,
            arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0),
        )
        ax.set_xticks(np.arange(len(labels_c)))
        ax.set_xticklabels(labels_c, fontsize=7.0)
        ax.set_ylabel("Reconstruction MSE at μ=+316 (log)")
        ax.set_title("(c) Qwen2.5 Bias=+316 Collapse Audit")
        ax.grid(True, axis="y", which="both", ls=":", lw=0.45, alpha=0.55)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIGS / f"fig6_v3_highbatch_roofline.{ext}", dpi=300)
    plt.close(fig)
    print("Wrote paper/figs/fig6_v3_highbatch_roofline.{pdf,png}")


def make_fig7_xeserve_batch_scaling():
    """Live 35B MoE (Qwen4-35B-A3B) empirical multi-slot batch decode scaling
    at 64K, 128K, and 256K on 1x Intel Arc Pro B70 (30.30 GiB VRAM) in xe-serve.
    """
    d = json.loads((RES / "xe_serve_qwen4_kv_batch.json").read_text())
    modes_data = d["modes"]

    # Style specs (Okabe-Ito + crisp hierarchy: MKV solid, baselines dashed)
    styles = [
        ("manifold_2b", "MKV 2b", C_BLUE, "-", "o", 2.1, 4.8),
        ("manifold_3b", "MKV 3b", C_SKY, "-", "D", 1.8, 4.2),
        ("manifold_4b", "MKV 4b", C_TEAL, "-", "s", 2.0, 4.6),
        ("manifold_5b", "MKV 5b", C_PURPLE, "-", "^", 1.8, 4.6),
        ("int4", "INT4 KV", C_ORANGE, "--", "v", 1.5, 4.3),
        ("int8", "INT8 KV", C_GRAY, "--", "P", 1.5, 4.3),
        ("bf16", "BF16 KV", C_RED, ":", "X", 1.7, 5.2),
    ]

    depths = [
        ("65536", "(a) 64K Context / User (65,536 tok)", 29, 645),
        ("131072", "(b) 128K Context / User (131,072 tok)", 20, 520),
        ("262144", "(c) 256K Context / User (262,144 tok)", 11.4, 385),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.85), dpi=300)

    for ax, (depth_key, title, xmax, ymax) in zip(axes, depths):
        bf16_info = modes_data["bf16"][depth_key]
        bf16_peak = max(p["agg_tok_s"] for p in bf16_info["points"])
        bf16_bmax = bf16_info["B_max"]

        # Shaded VRAM-exceeded zone beyond BF16 B_max
        ax.axvspan(bf16_bmax + 0.35, xmax, color="#f4f8fc", alpha=0.85, zorder=0)
        ax.axvline(bf16_bmax, color=C_RED, ls=":", lw=1.0, alpha=0.65, zorder=1)

        for key, label, col, ls, mk, lw, ms in styles:
            if key not in modes_data or depth_key not in modes_data[key]:
                continue
            pts = modes_data[key][depth_key]["points"]
            xs = [p["B"] for p in pts]
            ys = [p["agg_tok_s"] for p in pts]
            ax.plot(
                xs,
                ys,
                linestyle=ls,
                marker=mk,
                color=col,
                lw=lw,
                ms=ms,
                label=label,
                zorder=5 if key.startswith("manifold") else 3,
            )

        # Clean callouts per panel
        m2_pts = modes_data["manifold_2b"][depth_key]["points"]
        m2_peak = max(m2_pts, key=lambda p: p["agg_tok_s"])
        m2_bmax = modes_data["manifold_2b"][depth_key]["B_max"]
        m4_pts = modes_data["manifold_4b"][depth_key]["points"]
        m4_peak = max(m4_pts, key=lambda p: p["agg_tok_s"])
        m4_bmax = modes_data["manifold_4b"][depth_key]["B_max"]

        if depth_key == "65536":
            ax.annotate(
                f"BF16 wall\nB={bf16_bmax} ({bf16_peak:.0f} t/s)",
                xy=(bf16_bmax, bf16_peak),
                xytext=(bf16_bmax + 1.4, bf16_peak - 95),
                fontsize=6.7,
                fontweight="bold",
                color=C_RED,
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.85),
            )
            ax.annotate(
                f"MKV 2b: {m2_peak['agg_tok_s']:.0f} t/s\n({m2_peak['agg_tok_s']/bf16_peak:.2f}×, B={m2_bmax})",
                xy=(m2_peak["B"], m2_peak["agg_tok_s"]),
                xytext=(13.5, 565),
                fontsize=6.9,
                fontweight="bold",
                color=C_BLUE,
                arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.9),
            )
            ax.annotate(
                f"MKV 4b: {m4_peak['agg_tok_s']:.0f} t/s\n({m4_peak['agg_tok_s']/bf16_peak:.2f}×, B={m4_bmax})",
                xy=(m4_peak["B"], m4_peak["agg_tok_s"]),
                xytext=(19.2, 260),
                fontsize=6.7,
                fontweight="bold",
                color=C_TEAL,
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.85),
            )
        elif depth_key == "131072":
            ax.annotate(
                f"BF16 wall\nB={bf16_bmax} ({bf16_peak:.0f} t/s)",
                xy=(bf16_bmax, bf16_peak),
                xytext=(bf16_bmax + 1.5, 85),
                fontsize=6.7,
                fontweight="bold",
                color=C_RED,
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.85),
            )
            ax.annotate(
                f"MKV 2b: {m2_peak['agg_tok_s']:.0f} t/s\n({m2_peak['agg_tok_s']/bf16_peak:.2f}×, $B_{{\\max}}$={m2_bmax})",
                xy=(m2_peak["B"], m2_peak["agg_tok_s"]),
                xytext=(6.2, 452),
                fontsize=6.9,
                fontweight="bold",
                color=C_BLUE,
                arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.9),
            )
            ax.annotate(
                f"MKV 4b: {m4_peak['agg_tok_s']:.0f} t/s\n(B={m4_bmax})",
                xy=(m4_peak["B"], m4_peak["agg_tok_s"]),
                xytext=(12.2, 195),
                fontsize=6.7,
                fontweight="bold",
                color=C_TEAL,
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.85),
            )
        else:  # 262144
            ax.annotate(
                f"BF16 wall\nB=1 ({bf16_peak:.1f} t/s)",
                xy=(1, bf16_peak),
                xytext=(2.6, 42),
                fontsize=6.7,
                fontweight="bold",
                color=C_RED,
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.85),
            )
            ax.annotate(
                f"MKV 2b: {m2_peak['agg_tok_s']:.1f} t/s\n({m2_peak['agg_tok_s']/bf16_peak:.1f}× BF16, $B_{{\\max}}$={m2_bmax})",
                xy=(m2_peak["B"], m2_peak["agg_tok_s"]),
                xytext=(1.55, 344),
                fontsize=6.8,
                fontweight="bold",
                color=C_BLUE,
                arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.9),
            )
            ax.annotate(
                f"MKV 4b: {m4_peak['agg_tok_s']:.0f} t/s\n({m4_peak['agg_tok_s']/bf16_peak:.1f}×, B={m4_bmax})",
                xy=(m4_peak["B"], m4_peak["agg_tok_s"]),
                xytext=(6.6, 148),
                fontsize=6.7,
                fontweight="bold",
                color=C_TEAL,
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.85),
            )

        ax.set_xlim(0.5, xmax)
        ax.set_ylim(0, ymax + (15 if depth_key == "262144" else 0))
        ax.set_xlabel("Concurrent Batch Size B (up to real 30.3 GiB $B_{\\max}$)")
        if ax is axes[0]:
            ax.set_ylabel("Aggregate Decode Throughput (tok/s)")
        ax.set_title(title, pad=6)
        ax.grid(True, ls=":", lw=0.45, alpha=0.55)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=7,
        frameon=True,
        framealpha=0.96,
        edgecolor="#cccccc",
        bbox_to_anchor=(0.5, 0.995),
    )
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    for ext in ("pdf", "png"):
        fig.savefig(FIGS / f"fig7_v3_batch_scaling_xeserve.{ext}", dpi=300)
    plt.close(fig)
    print("Wrote paper/figs/fig7_v3_batch_scaling_xeserve.{pdf,png}")


def make_fig8_live_engines_e2e():
    """3-panel cross-engine production verification & scaling figure:
      (a) Live vLLM v1 (#72859) & SGLang 1.0 (#56384) E2E serving on L4 (sm_89)
          across all 4 modes (5b5b, 4b4b, 2b2b, s4d_2b2b) vs BF16
      (b) Blackwell sm_120 (96 GB) T=16K high-batch speedup vs Native FP8
          across B=32, 128, 256 for vLLM & SGLang PR kernels
      (c) TensorFold (#7178) sm_89 all-bit-width (2b, s4d_2b, 3b, 4b, 5b)
          HBM decode bandwidth (GB/s) & SQNR (dB) at 262K x 256D (0 spills).
    """
    vllm_live = json.loads((RES / "pr_e2e_vllm_qwen25_opt.json").read_text())
    sgl_live = json.loads((RES / "pr_e2e_sglang_qwen25.json").read_text())["arms"]
    bw = json.loads((RES / "phase3_fp8mma_e8_blackwell_sm120.json").read_text())
    eng = json.loads((RES / "phase5_engine_prs_blackwell_sm120.json").read_text())

    vmap = {r["mode"]: r["decode_tok_s"] for r in vllm_live}
    smap = {r["mode"]: r["decode_tok_s"] for r in sgl_live}

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.85), dpi=300)

    # ── Panel (a): Live vLLM & SGLang E2E serving (Qwen2.5-1.5B, B=32, L=2048) ──
    ax = axes[0]
    modes = [
        ("auto", "BF16\n(1.0× pool)"),
        ("manifold_5b5b_fp16", "MKV 5b\n(3.0×)"),
        ("manifold_4b4b", "MKV 4b\n(3.7×)"),
        ("manifold_2b2b", "MKV 2b\n(6.8×)"),
        ("manifold_s4d_2b2b", "S4D-2b\n(6.8×)"),
    ]
    x = np.arange(len(modes))
    w = 0.36
    v_vals = [vmap[m[0]] for m in modes]
    s_vals = [smap[m[0]] for m in modes]

    b1 = ax.bar(x - w / 2, v_vals, width=w, color=C_BLUE, edgecolor="black", lw=0.55, label="vLLM v1 (#72859)")
    b2 = ax.bar(x + w / 2, s_vals, width=w, color=C_TEAL, edgecolor="black", lw=0.55, label="SGLang 1.0 (#56384)")

    ax.axhline(v_vals[0], color=C_BLUE, ls="--", lw=0.85, alpha=0.55)
    ax.axhline(s_vals[0], color=C_TEAL, ls=":", lw=0.95, alpha=0.65)

    for i in range(1, len(modes)):
        vp = (v_vals[i] / v_vals[0] - 1.0) * 100.0
        sp = (s_vals[i] / s_vals[0] - 1.0) * 100.0
        ax.text(
            x[i] - w / 2 - 0.04,
            v_vals[i] + 15,
            f"+{vp:.1f}%",
            ha="center",
            va="bottom",
            fontsize=6.1,
            fontweight="bold",
            color=C_BLUE,
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.80),
        )
        ax.text(
            x[i] + w / 2 + 0.04,
            s_vals[i] + 15,
            f"+{sp:.1f}%",
            ha="center",
            va="bottom",
            fontsize=6.1,
            fontweight="bold",
            color=C_TEAL,
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.80),
        )

    ax.text(x[0] - w / 2, v_vals[0] + 14, f"{v_vals[0]:.0f}", ha="center", va="bottom", fontsize=6.1, color="#333333")
    ax.text(x[0] + w / 2, s_vals[0] + 14, f"{s_vals[0]:.0f}", ha="center", va="bottom", fontsize=6.1, color="#333333")

    ax.set_xticks(x)
    ax.set_xticklabels([m[1] for m in modes], fontsize=6.8)
    ax.set_ylim(1000, 1740)
    ax.set_ylabel("Live Decode Throughput (tok/s)")
    ax.set_title("(a) Live E2E Serving (L4, B=32, L=2K)", pad=6)
    ax.grid(True, axis="y", ls=":", lw=0.45, alpha=0.55)
    ax.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=6.8)

    # ── Panel (b): Blackwell sm_120 T=16K High-Batch Speedup vs Native FP8 ──
    ax = axes[1]
    fp8_by_b = {r["B"]: r["fp8_ms"] for r in bw["benchmarks"] if r["T"] == 16384}
    bf16_by_b = {r["B"]: r["bf16_ms"] for r in bw["benchmarks"] if r["T"] == 16384}
    v_by_b = {r["B"]: r for r in eng["vllm"]["benchmarks"] if r["T"] == 16384}
    s_by_b = {r["B"]: r for r in eng["sglang"]["benchmarks"] if r["T"] == 16384}

    bs = [32, 128, 256]
    xb = np.arange(len(bs))
    wb = 0.20

    sp_v2b = [fp8_by_b[b] / v_by_b[b]["manifold_2b2b_auto_ms"] for b in bs]
    sp_vs4d = [fp8_by_b[b] / v_by_b[b]["manifold_s4d_2b2b_auto_ms"] for b in bs]
    sp_ss4d = [fp8_by_b[b] / s_by_b[b]["manifold_s4d_2b2b_new_auto_ms"] for b in bs]
    sp_v4b = [fp8_by_b[b] / v_by_b[b]["manifold_4b4b_auto_ms"] for b in bs]

    series = [
        (-1.5 * wb, sp_v2b, C_BLUE, "vLLM 2b2b"),
        (-0.5 * wb, sp_vs4d, C_TEAL, "vLLM S4D-2b"),
        (0.5 * wb, sp_ss4d, C_SKY, "SGLang S4D-2b"),
        (1.5 * wb, sp_v4b, C_PURPLE, "vLLM 4b4b"),
    ]
    for off, vals, col, lbl in series:
        ax.bar(xb + off, vals, width=wb, color=col, edgecolor="black", lw=0.5, label=lbl)
        for xi, v in zip(xb, vals):
            ax.text(xi + off, v + 0.03, f"{v:.2f}×", ha="center", va="bottom", fontsize=5.8, fontweight="bold", rotation=90)

    ax.axhline(1.0, color=C_GRAY, ls="--", lw=1.1, label="Native FP8 (1.00×)")
    ax.set_xticks(xb)
    ax.set_xticklabels([f"B={b}\n({b*16//1000 if b*16>=1000 else b*16}{'M' if b*16>=1000 else 'K'} KV)" if b < 100 else f"B={b}\n({b*16/1000:.1f}M KV)" for b in bs], fontsize=6.9)
    ax.set_ylim(0, 2.25)
    ax.set_ylabel("Decode Speedup vs. Native FP8 (×)")
    ax.set_title("(b) Blackwell sm_120 PR Kernels (T=16K)", pad=6)
    ax.grid(True, axis="y", ls=":", lw=0.45, alpha=0.55)
    ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.93, fontsize=6.2)

    # ── Panel (c): TensorFold (#7178) sm_89 All-Bit-Width HBM Bandwidth & SQNR ──
    ax = axes[2]
    tf_labels = ["2b\n(64B)", "S4D-2b\n(64B)", "3b\n(96B)", "4b\n(128B)", "5b\n(160B)"]
    tf_bw = [247.7, 224.0, 245.3, 243.6, 242.9]
    tf_sqnr = [8.80, 9.49, 14.53, 20.26, 26.09]
    tf_cols = [C_SKY, C_TEAL, C_BLUE, C_ORANGE, C_PURPLE]
    xt = np.arange(len(tf_labels))

    bars = ax.bar(xt, tf_bw, width=0.56, color=tf_cols, alpha=0.88, edgecolor="black", lw=0.55, label="HBM Decode BW (GB/s)")
    for xi, v in zip(xt, tf_bw):
        y_lbl = v - 14 if xi < 3 else (v - 14 if xi == 3 else 198)
        ax.text(xi, y_lbl, f"{v:.0f}", ha="center", va="top", fontsize=6.6, fontweight="bold", color="white")
    ax.set_ylim(0, 318)
    ax.set_xticks(xt)
    ax.set_xticklabels(tf_labels, fontsize=6.8)
    ax.set_ylabel("Sustained HBM Bandwidth (GB/s)")
    ax.set_title("(c) TensorFold sm_89 (262K×256D, 0 Spills)", pad=6)
    ax.grid(True, axis="y", ls=":", lw=0.45, alpha=0.55)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax2.plot(xt, tf_sqnr, "-o", color=C_RED, lw=2.0, ms=5.2, zorder=6, label="SQNR (dB)")
    for xi, sq in zip(xt, tf_sqnr):
        dy = 1.45 if xi != 3 else -2.35
        va = "bottom" if dy > 0 else "top"
        ax2.text(
            xi,
            sq + dy,
            f"{sq:.1f} dB",
            ha="center",
            va=va,
            fontsize=6.3,
            fontweight="bold",
            color=C_RED,
            zorder=7,
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.86),
        )
    ax2.set_ylim(0, 33.5)
    ax2.set_ylabel("Reconstruction SQNR (dB)", color=C_RED)
    ax2.tick_params(axis="y", labelcolor=C_RED)

    # Combined legend for dual-axis panel (c)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.93, fontsize=6.4)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIGS / f"fig8_v3_live_engines_e2e.{ext}", dpi=300)
    plt.close(fig)
    print("Wrote paper/figs/fig8_v3_live_engines_e2e.{pdf,png}")


if __name__ == "__main__":
    make_fig5_pareto()
    make_fig6_roofline()
    make_fig7_xeserve_batch_scaling()
    make_fig8_live_engines_e2e()
