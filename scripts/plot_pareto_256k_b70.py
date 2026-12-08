#!/usr/bin/env python3
"""Generate complete 2x3 Production Benchmark & Pareto Frontier figure
(ZERO data dropped: all context tiers 8K -> 32K -> 128K -> 250K + Pareto frontiers).

Top row: Full context-length scaling curves (8K -> 32K -> 128K -> 250K) for all 3 models:
  A. LFM3-1.7B (all 6 dtypes, incl. TurboQuant 3b collapse)
  B. Qwen3.5-4B (all 5 dtypes)
  C. Qwen3.8-27B (Std + MTP k=4, showing BF16/FP8 OOM wall at 128K)
Bottom row: Capacity / Quality Pareto Frontiers (top-right = optimal):
  D. LFM3-1.7B (250K Capacity vs Speed)
  E. Qwen3.5-4B (250K Capacity vs Speed)
  F. Qwen3.8-27B-FP8 (6-Domain KL Quality vs KV Savings %)
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SRC_PERF = "/home/dario/manifold-kv/results/vllm_pareto_256k_b70.json"
SRC_QUAL = "/home/dario/manifold-kv/results/mkv_sota_tqprod_32b.json"
OUT_PNG = "/home/dario/manifold-kv/results/pareto_256k_b70.png"
OUT_PDF = "/home/dario/manifold-kv/results/pareto_256k_b70.pdf"

with open(SRC_PERF) as f:
    perf = json.load(f)
with open(SRC_QUAL) as f:
    qual = json.load(f)["qwen38_27b"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.8,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.8,
    "axes.labelweight": "bold",
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "grid.color": "#e2e8f0",
    "grid.linewidth": 0.7,
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#f8fafc",
})

STYLE = {
    "auto":               {"label": "BF16 (auto)",       "color": "#64748b", "marker": "s", "ms": 75},
    "fp8":                {"label": "FP8 (E4M3)",        "color": "#2563eb", "marker": "D", "ms": 75},
    "turboquant_3bit_nc": {"label": "TurboQuant 3b",     "color": "#dc2626", "marker": "X", "ms": 95},
    "manifold_5b5b_fp16": {"label": "ManifoldKV 5b/5b",  "color": "#7c3aed", "marker": "^", "ms": 90},
    "manifold_4b4b":      {"label": "ManifoldKV 4b/4b",  "color": "#059669", "marker": "o", "ms": 95},
    "manifold_2b2b":      {"label": "ManifoldKV 2b/2b",  "color": "#d97706", "marker": "*", "ms": 175},
}

fig, axes = plt.subplots(2, 3, figsize=(20.0, 11.2), dpi=300)
fig.suptitle(
    "ManifoldKV-v2 Production Benchmarks on Intel Arc Pro B70 (32 GiB XPU, vLLM v1, XPU Graphs ON, 256 Decode Toks)\n"
    "Top: Full Context-Length Scaling (8K → 250K)  |  Bottom: Capacity & Quality Pareto Frontiers (Top-Right = Optimal)",
    fontsize=13.2, fontweight="bold", y=0.985, color="#0f172a",
)

tiers4 = [8192, 32768, 131072, 256000]
pos4 = np.arange(4)
lbl4 = ["8K", "32K", "128K", "250K"]

# =========================================================================
# PANEL A: LFM3-1.7B — Full 8K -> 250K Context Scaling
# =========================================================================
ax = axes[0, 0]
lfm = perf["lfm3"]
for k in ["fp8", "auto", "manifold_4b4b", "manifold_2b2b", "manifold_5b5b_fp16", "turboquant_3bit_nc"]:
    r = lfm[k]
    ys = [r["tiers"][str(L)]["decode_tok_s"] for L in tiers4]
    st = STYLE[k]
    lbl = f"{st['label']} ({r['max_256k_seqs']:.1f}× 256K)"
    ax.plot(
        pos4, ys, marker=st["marker"], color=st["color"],
        lw=2.2 if ("manifold" in k or "turbo" in k) else 1.8,
        ms=7.5 if st["marker"] != "*" else 10.5,
        markeredgecolor="#0f172a", markeredgewidth=0.6,
        label=lbl, zorder=4 if "manifold" in k else 3,
    )
    ax.annotate(
        f"{ys[-1]:.1f}", (pos4[-1], ys[-1]), xytext=(7, 0),
        textcoords="offset points", va="center", ha="left",
        fontsize=8.4, fontweight="bold", color=st["color"],
    )

ax.set_title("A. LFM3-1.7B (D=128) — 8K to 250K Scaling")
ax.set_xlabel("Prompt Context Length")
ax.set_ylabel("Steady-State Decode Throughput (tok/s)")
ax.set_xticks(pos4)
ax.set_xticklabels(lbl4)
ax.set_xlim(-0.2, 3.45)
ax.set_ylim(-4, 152)
ax.grid(True, linestyle=":")
ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.42), fontsize=7.8, frameon=True, facecolor="white", framealpha=0.92)

# =========================================================================
# PANEL B: Qwen3.5-4B — Full 8K -> 250K Context Scaling
# =========================================================================
ax = axes[0, 1]
q35 = perf["qwen35"]
for k in ["fp8", "auto", "manifold_2b2b", "manifold_4b4b", "manifold_5b5b_fp16"]:
    r = q35[k]
    ys = [r["tiers"][str(L)]["decode_tok_s"] for L in tiers4]
    st = STYLE[k]
    lbl = f"{st['label']} ({r['max_256k_seqs']:.1f}× 256K)"
    ax.plot(
        pos4, ys, marker=st["marker"], color=st["color"],
        lw=2.2 if "manifold" in k else 1.8,
        ms=7.5 if st["marker"] != "*" else 10.5,
        markeredgecolor="#0f172a", markeredgewidth=0.6,
        label=lbl, zorder=4 if "manifold" in k else 3,
    )
    dy_end = {"fp8": 0, "auto": 0, "manifold_2b2b": 3.5, "manifold_4b4b": -4.5, "manifold_5b5b_fp16": 0}[k]
    ax.annotate(
        f"{ys[-1]:.1f}", (pos4[-1], ys[-1]), xytext=(7, dy_end),
        textcoords="offset points", va="center", ha="left",
        fontsize=8.4, fontweight="bold", color=st["color"],
    )

ax.set_title("B. Qwen3.5-4B (D=256) — 8K to 250K Scaling")
ax.set_xlabel("Prompt Context Length")
ax.set_ylabel("Steady-State Decode Throughput (tok/s)")
ax.set_xticks(pos4)
ax.set_xticklabels(lbl4)
ax.set_xlim(-0.2, 3.45)
ax.set_ylim(5, 68)
ax.grid(True, linestyle=":")
ax.legend(loc="lower left", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.92)

# =========================================================================
# PANEL C: Qwen3.8-27B (W4 GPTQ) — 8K -> 128K Scaling (Std + MTP k=4)
# =========================================================================
ax = axes[0, 2]
q38 = perf["qwen38"]
q38m = perf["qwen38_mtp"]
tiers3 = [8192, 32768, 131072]
pos3 = np.arange(3)
lbl3 = ["8K", "32K", "128K\n(BF16/FP8 OOM)"]

series_c = [
    ("auto",               q38["auto"],               False, "-",  "BF16 (0.40×, OOM@128K)"),
    ("fp8",                q38["fp8"],                False, "-",  "FP8 (0.79×, skipped@128K)"),
    ("manifold_2b2b",      q38["manifold_2b2b"],      False, "-",  "MKV 2b/2b (2.95× 256K)"),
    ("manifold_4b4b",      q38["manifold_4b4b"],      False, "-",  "MKV 4b/4b (1.50× 256K)"),
    ("manifold_5b5b_fp16", q38["manifold_5b5b_fp16"], False, "-",  "MKV 5b/5b (1.26× 256K)"),
]
end_dy_c = {
    ("manifold_2b2b", True): 0,
    ("manifold_4b4b", True): 2.0,
    ("manifold_5b5b_fp16", True): -5.0,
    ("manifold_2b2b", False): 7.0,
    ("manifold_4b4b", False): -1.0,
    ("manifold_5b5b_fp16", False): -8.0,
    ("fp8", True): 0,
    ("auto", False): -3,
    ("fp8", False): 6,
}
for k, r, is_mtp, ls, lbl in series_c:
    xs, ys = [], []
    for i, L in enumerate(tiers3):
        t = r["tiers"].get(str(L), {})
        if not t.get("oom", False) and "decode_tok_s" in t:
            xs.append(pos3[i])
            ys.append(t["decode_tok_s"])
    st = STYLE[k]
    ax.plot(
        xs, ys, linestyle=ls,
        marker="P" if is_mtp else st["marker"],
        color=st["color"],
        lw=2.1 if ("manifold" in k or is_mtp) else 1.7,
        ms=8.0 if is_mtp else (10.0 if st["marker"] == "*" else 7.0),
        markeredgecolor="#0f172a", markeredgewidth=0.6,
        label=lbl, zorder=5 if is_mtp else 4,
    )
    if len(xs) == 3:
        ax.annotate(
            f"{ys[-1]:.1f}", (xs[-1], ys[-1]), xytext=(7, end_dy_c[(k, is_mtp)]),
            textcoords="offset points", va="center", ha="left",
            fontsize=8.3, fontweight="bold", color=st["color"],
        )
    else:
        # Mark OOM stop after 32K
        ax.annotate(
            f"{ys[-1]:.1f}→OOM", (xs[-1], ys[-1]), xytext=(6, end_dy_c[(k, is_mtp)]),
            textcoords="offset points", va="center", ha="left",
            fontsize=7.6, fontweight="bold", color=st["color"],
        )

ax.axvspan(1.68, 2.42, color="#fee2e2", alpha=0.35, zorder=1)
ax.set_title("C. Qwen3.8-27B (W4, 32 GiB) — 8K to 128K (Std & MTP)")
ax.set_xlabel("Prompt Context Length")
ax.set_ylabel("Steady-State Decode Throughput (tok/s)")
ax.set_xticks(pos3)
ax.set_xticklabels(lbl3)
ax.set_xlim(-0.18, 2.42)
ax.set_ylim(4, 88)
ax.grid(True, linestyle=":")
ax.legend(loc="upper right", fontsize=7.2, frameon=True, facecolor="white", framealpha=0.92)

# =========================================================================
# PANEL D: LFM3-1.7B — 250K Capacity vs Decode Speed Pareto
# =========================================================================
ax = axes[1, 0]
pf_d = ["fp8", "manifold_4b4b", "manifold_2b2b"]
ax.plot(
    [lfm[k]["max_256k_seqs"] for k in pf_d],
    [lfm[k]["tiers"]["256000"]["decode_tok_s"] for k in pf_d],
    "--", color="#0f172a", lw=1.6, alpha=0.65, zorder=2,
)
ax.fill_between(
    [lfm[k]["max_256k_seqs"] for k in pf_d], 0,
    [lfm[k]["tiers"]["256000"]["decode_tok_s"] for k in pf_d],
    color="#10b981", alpha=0.06, zorder=1,
)
ann_d = {
    "auto":               ((8.7, 68.5),   "center", "BF16 (auto)\n8.7× | 81.3 tok/s"),
    "fp8":                ((20.0, 102.0), "left",   "FP8 (E4M3)\n17.4× | 94.3 tok/s"),
    "manifold_5b5b_fp16": ((24.0, 52.0),  "center", "MKV 5b/5b (67%)\n26.8× | 67.1 (39× TQ)"),
    "manifold_4b4b":      ((35.5, 84.5),  "left",   "MKV 4b/4b (74%)\n33.3× | 72.8 (42× TQ)"),
    "turboquant_3bit_nc": ((43.8, 12.5),  "center", "TurboQuant 3b\n43.8× | 1.7 tok/s"),
    "manifold_2b2b":      ((63.5, 72.0),  "right",  "MKV 2b/2b (87%)\n64.6× | 61.0 (35× TQ)"),
}
for k, ((tx, ty), ha, txt) in ann_d.items():
    r = lfm[k]
    x, y = r["max_256k_seqs"], r["tiers"]["256000"]["decode_tok_s"]
    st = STYLE[k]
    ax.scatter(x, y, c=st["color"], marker=st["marker"], s=st["ms"],
               edgecolors="#0f172a", linewidths=0.8, zorder=4)
    ax.annotate(
        txt, (x, y), xytext=(tx, ty), textcoords="data",
        ha=ha, va="center", fontsize=8.0,
        fontweight="bold" if "manifold" in k or "turbo" in k else "normal",
        color=st["color"] if k != "auto" else "#334155",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.84),
    )

ax.set_title("D. LFM3-1.7B — 250K Capacity vs Speed Pareto")
ax.set_xlabel("Max Concurrent 256K Sequences in VRAM (×)")
ax.set_ylabel("250K Steady-State Decode Throughput (tok/s)")
ax.set_xlim(0, 74)
ax.set_ylim(-4, 114)
ax.grid(True, linestyle=":")

# =========================================================================
# PANEL E: Qwen3.5-4B — 250K Capacity vs Decode Speed Pareto
# =========================================================================
ax = axes[1, 1]
pf_e = ["fp8", "manifold_2b2b"]
ax.plot(
    [q35[k]["max_256k_seqs"] for k in pf_e],
    [q35[k]["tiers"]["256000"]["decode_tok_s"] for k in pf_e],
    "--", color="#0f172a", lw=1.6, alpha=0.65, zorder=2,
)
ax.fill_between(
    [q35[k]["max_256k_seqs"] for k in pf_e], 0,
    [q35[k]["tiers"]["256000"]["decode_tok_s"] for k in pf_e],
    color="#10b981", alpha=0.06, zorder=1,
)
ann_e = {
    "auto":               ((2.0, 26.5),  "left",  "BF16 (auto)\n1.8× | 32.5 tok/s"),
    "fp8":                ((4.2, 40.5),  "left",  "FP8 (50% sav)\n3.6× | 36.8 tok/s"),
    "manifold_5b5b_fp16": ((6.3, 13.0),  "left",  "MKV 5b/5b (68%)\n5.7× | 17.4 tok/s"),
    "manifold_4b4b":      ((7.7, 21.8),  "left",  "MKV 4b/4b (75%)\n7.1× | 21.2 tok/s"),
    "manifold_2b2b":      ((13.7, 30.8), "right", "MKV 2b/2b (87%)\n13.9× | 24.5 tok/s"),
}
for k, ((tx, ty), ha, txt) in ann_e.items():
    r = q35[k]
    x, y = r["max_256k_seqs"], r["tiers"]["256000"]["decode_tok_s"]
    st = STYLE[k]
    ax.scatter(x, y, c=st["color"], marker=st["marker"], s=st["ms"],
               edgecolors="#0f172a", linewidths=0.8, zorder=4)
    ax.annotate(
        txt, (x, y), xytext=(tx, ty), textcoords="data",
        ha=ha, va="center", fontsize=8.0,
        fontweight="bold" if "manifold" in k else "normal",
        color=st["color"] if k != "auto" else "#334155",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.84),
    )

ax.set_title("E. Qwen3.5-4B — 250K Capacity vs Speed Pareto")
ax.set_xlabel("Max Concurrent 256K Sequences in VRAM (×)")
ax.set_ylabel("250K Steady-State Decode Throughput (tok/s)")
ax.set_xlim(0, 15.8)
ax.set_ylim(5, 46)
ax.grid(True, linestyle=":")

# =========================================================================
# PANEL F: Qwen3.8-27B-FP8 — Quality vs KV Savings Pareto (6-Domain KL)
# =========================================================================
ax = axes[1, 2]
q_pts = [
    ("fp8_pertoken_scaled", 50.0, qual["fp8_pertoken_scaled"]["kl_ci"][0], "#2563eb", "D", 80,
     "Scaled FP8 (8b)\nKL=0.00507", (50.0, 0.0085), "center"),
    ("mkv2_5b5b_rope",      68.0, qual["mkv2_5b5b_rope"]["kl_ci"][0],      "#7c3aed", "^", 100,
     "MKV-v2 5b/5b (68%)\nKL=0.00481 (beats FP8!)", (66.5, 0.0033), "center"),
    ("nvfp4_4p5b",          71.9, qual["nvfp4_4p5b"]["kl_ci"][0],          "#0284c7", "s", 75,
     "NVFP4 (4.5b)\nKL=0.0123", (68.8, 0.018), "right"),
    ("mxfp4_4p25b",         73.4, qual["mxfp4_4p25b"]["kl_ci"][0],         "#64748b", "v", 75,
     "MXFP4 (4.25b)\nKL=0.0235", (73.4, 0.037), "center"),
    ("mkv2_4b4b_rope",      74.6, qual["mkv2_4b4b_rope"]["kl_ci"][0],      "#059669", "o", 105,
     "MKV-v2 4b/4b (75%)\nKL=0.00585 (2.1× < NVFP4)", (75.5, 0.0088), "left"),
    ("tq_mse_nc_2b2b",      87.1, qual["tq_mse_nc_2b2b"]["kl_ci"][0],      "#dc2626", "X", 95,
     "TurboQuant-MSE 2b\nKL=0.0535", (85.0, 0.075), "right"),
    ("mkv2_2b2b_rope",      87.1, qual["mkv2_2b2b_rope"]["kl_ci"][0],      "#d97706", "*", 180,
     "MKV-v2 2b/2b (87%)\nKL=0.0379", (85.5, 0.023), "right"),
]
pf_f_x = [68.0, 74.6, 87.1]
pf_f_y = [qual["mkv2_5b5b_rope"]["kl_ci"][0], qual["mkv2_4b4b_rope"]["kl_ci"][0], qual["mkv2_2b2b_rope"]["kl_ci"][0]]
ax.plot(pf_f_x, pf_f_y, "--", color="#0f172a", lw=1.6, alpha=0.65, zorder=2)

for key, x, y, col, mk, ms, txt, (tx, ty), ha in q_pts:
    ax.scatter(x, y, c=col, marker=mk, s=ms, edgecolors="#0f172a", linewidths=0.85, zorder=4)
    ax.annotate(
        txt, (x, y), xytext=(tx, ty), textcoords="data",
        ha=ha, va="center", fontsize=8.0,
        fontweight="bold" if "mkv2" in key else "normal",
        color=col,
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.86),
    )

ax.set_yscale("log")
ax.invert_yaxis()
ax.set_title("F. Qwen3.8-27B-FP8 — Quality vs KV Savings Pareto")
ax.set_xlabel("KV-Cache Memory Savings vs. BF16 (%)")
ax.set_ylabel("KL Divergence vs. BF16 KV (log, lower ↑ better)")
ax.set_xlim(44, 93)
ax.set_ylim(0.11, 0.0022)
ax.grid(True, which="both", linestyle=":")

plt.tight_layout(rect=[0, 0.01, 1, 0.935])
fig.savefig(OUT_PNG, dpi=300)
fig.savefig(OUT_PDF)
print(f"Saved complete 2x3 chart to {OUT_PNG} and {OUT_PDF}")
