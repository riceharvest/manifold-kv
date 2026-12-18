#!/usr/bin/env python3
"""Phase 2 Shootout on live Dec-2026 model (`LiquidAI/LFM3-1.7B` or any HF model):
head-to-head full-vocabulary KL, dCE, and Top-1 agreement at strictly matched
streaming budget (B=64, LAG=64, NSINK=4) across:
  - BF16, INT8, FP8 E4M3
  - Full TurboQuant suite (k8v4, 4bit_nc, k3v4_nc, 3bit_nc, 2bit_nc — zero-handicap CS)
  - Full ManifoldKV v2 scalar ladder (2b2b, 3b2b, 3b3b, 4b2b, 4b3b, 4b4b, 5b4b, 5b5b + vproj)
  - ManifoldKV v3 Algebraic E8 Voronoi (e8_2b2b, e8_3b2b, e8_3b3b, e8_4b2b, e8_4b4b + vproj)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for p in (_ROOT, _HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from manifold_kv.codec import (
    build_rotation,
    dc_gate_decision,
    dc_subblock_mean,
    lloyd_max_codebook,
    quantize_lloyd_max,
)
from manifold_kv.lattice import quantize_lattice_rows, quantize_s4d_2b_rows

B_SUB = 64
LAG = 64
NSINK = 4


def _apply_lfm3_compat() -> None:
    try:
        from eval_lfm3_paper import apply_transformers_compat
        apply_transformers_compat()
    except Exception:
        pass


def _quant_int8(x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    sc = (xf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8).to(torch.float16).float()
    q = (xf / sc).round().clamp(-127, 127)
    return (q * sc).to(x.dtype)


def _quant_fp8(x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    sc = (xf.abs().amax(dim=-1, keepdim=True) / 448.0).clamp_min(1e-8).to(torch.float16).float()
    if hasattr(torch, "float8_e4m3fn"):
        q = (xf / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    else:
        q = (xf / sc).clamp(-448.0, 448.0)
    return (q * sc).to(x.dtype)


def _quant_tq_role(
    x: torch.Tensor, bits: int, R: torch.Tensor, norm_corr: bool
) -> torch.Tensor:
    """TurboQuant-MSE (with optional Bussgang norm correction _nc, no DC centering)."""
    if bits == 8:
        return _quant_int8(x)
    xf = x.float() @ R.float()  # (T, H, D)
    rms = xf.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)
    cb, _ = lloyd_max_codebook(bits, x.device)
    idx = quantize_lloyd_max(xf / rms, bits)
    q = cb[idx.long()]
    # OLS scale (+ optional Bussgang 1/(1-delta_b) for Keys)
    deltas = {1: 0.36338, 2: 0.11748, 3: 0.03454, 4: 0.009497, 5: 0.002499}
    sc = (q * xf).sum(dim=-1, keepdim=True) / q.square().sum(dim=-1, keepdim=True).clamp_min(1e-12)
    if norm_corr:
        sc = sc / (1.0 - deltas[bits])
    sc = sc.clamp(0.0, 65504.0).to(torch.float16).float()
    x_hat = (q * sc) @ R.float().T
    return x_hat.to(x.dtype)


def _quant_mkv_role(
    x: torch.Tensor,
    bits: int,
    R: torch.Tensor,
    proj_exact: bool,
    use_e8: bool = False,
    use_s4d: bool = False,
    compand: bool = False,
) -> torch.Tensor:
    """Vectorized bit-exact ManifoldKV v2 scalar or v3 E8 Voronoi over all B=64 sub-blocks."""
    T, H, D = x.shape
    n_blks = T // B_SUB
    out = x.clone()
    if n_blks == 0:
        return out
    x_rot = x[: n_blks * B_SUB].float() @ R.float()  # (n_blks*B, H, D)
    x_blks = x_rot.view(n_blks, B_SUB, H, D)

    # Vectorized sub-block FP16 rotated DC mean (excluding sinks 0..NSINK-1 in block 0)
    keep = torch.ones((n_blks, B_SUB, 1, 1), dtype=torch.float32, device=x.device)
    if NSINK > 0:
        keep[0, :NSINK] = 0.0
    mu = ((x_blks * keep).sum(dim=1) / keep.sum(dim=1).clamp_min(1.0)).clamp(-65504.0, 65504.0).to(torch.float16)
    mu_f = mu.float().unsqueeze(1)  # (n_blks, 1, H, D)

    # Vectorized 0-byte sign-bit DC gate g_t = 1[||x - mu||^2 < ||x||^2]
    diff = x_blks - mu_f
    gate = (diff.square().sum(dim=-1) < x_blks.square().sum(dim=-1)).float().unsqueeze(-1)  # (n_blks, B, H, 1)
    res = x_blks - gate * mu_f  # (n_blks, B, H, D)

    if use_s4d and bits == 2:
        _, _, y_hat = quantize_s4d_2b_rows(res, proj_exact=proj_exact)
    elif use_e8:
        _, _, y_hat = quantize_lattice_rows(
            res, bits=bits, lattice="e8", compand=compand, proj_exact=proj_exact
        )
    else:
        rms = res.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)
        cb, _ = lloyd_max_codebook(bits, x.device)
        idx = quantize_lloyd_max(res / rms, bits)
        q = cb[idx.long()]
        r2 = res.square().sum(dim=-1)
        q2 = q.square().sum(dim=-1)
        qr = (q * res).sum(dim=-1)
        if proj_exact:
            sc = torch.where(
                (r2 > 1e-12) & (qr > 1e-12),
                (r2 / qr.clamp_min(1e-12)).clamp(0.0, 65504.0),
                torch.zeros_like(r2),
            )
        else:
            sc = torch.where(
                q2 > 1e-12,
                (qr / q2.clamp_min(1e-12)).clamp(0.0, 65504.0),
                torch.zeros_like(q2),
            )
        sc_fp16 = sc.to(torch.float16).float()
        y_hat = q * sc_fp16.unsqueeze(-1)

    recon = y_hat + gate * mu_f
    x_unrot = recon.view(n_blks * B_SUB, H, D) @ R.float().T
    out[: n_blks * B_SUB] = x_unrot.to(x.dtype)
    if NSINK > 0:
        out[:NSINK] = x[:NSINK]
    return out


def _cs_precond(attn_mod, D: int, device: torch.device) -> Optional[torch.Tensor]:
    """Post-RoPE Cauchy-Schwarz diagonal d* = clip(sqrt(g_k_bar / g_q_bar), 0.25, 4.0)."""
    kn = getattr(attn_mod, "k_layernorm", None) or getattr(attn_mod, "k_norm", None)
    qn = getattr(attn_mod, "q_layernorm", None) or getattr(attn_mod, "q_norm", None)
    if kn is None or qn is None:
        return None
    gk = kn.weight.detach().float().to(device)
    gq = qn.weight.detach().float().to(device)
    if gk.numel() != D or gq.numel() != D:
        return None
    # Pairwise RMS over RoPE pairs (safe for full & partial RoPE)
    half = D // 2
    gk_pair = torch.sqrt(0.5 * (gk[:half] ** 2 + gk[half:] ** 2))
    gq_pair = torch.sqrt(0.5 * (gq[:half] ** 2 + gq[half:] ** 2))
    gk_bar = torch.cat([gk_pair, gk_pair], dim=0)
    gq_bar = torch.cat([gq_pair, gq_pair], dim=0)
    return torch.sqrt(gk_bar.clamp_min(1e-6) / gq_bar.clamp_min(1e-6)).clamp(0.25, 4.0)


_ORIG_SDPA = F.scaled_dot_product_attention


def _streaming_quant_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_q: torch.Tensor,
    v_q: torch.Tensor,
    scale: Optional[float] = None,
) -> torch.Tensor:
    """Exact streaming SDPA: token i sees exact BF16 for j < NSINK and recent LAG tokens,
    and quantized (k_q, v_q) for all completed B=64 sub-blocks strictly older than LAG."""
    Bsz, Hq, T, D = q.shape
    Hkv = k.shape[1]
    if Hq != Hkv:
        rep = Hq // Hkv
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        k_q = k_q.repeat_interleave(rep, dim=1)
        v_q = v_q.repeat_interleave(rep, dim=1)

    # Concatenate [exact, quant] along key length 2T with exact streaming boolean mask
    k_cat = torch.cat([k, k_q], dim=-2)
    v_cat = torch.cat([v, v_q], dim=-2)
    outs = []
    chunk = 512
    j = torch.arange(T, device=q.device)[None, :]
    for s in range(0, T, chunk):
        e = min(s + chunk, T)
        i = torch.arange(s, e, device=q.device)[:, None]
        vis = j <= i
        cutoff = ((i + 1 - LAG).clamp_min(0) // B_SUB) * B_SUB
        use_q = vis & (j >= NSINK) & (j < cutoff)
        use_ex = vis & ~use_q
        mask = torch.cat([use_ex, use_q], dim=-1)[None, None]
        o = _ORIG_SDPA(
            q[:, :, s:e, :], k_cat, v_cat, attn_mask=mask, is_causal=False, scale=scale
        )
        outs.append(o)
    return torch.cat(outs, dim=-2)


def _bytes_per_head(arm: str, D: int = 128) -> float:
    if arm == "bf16":
        return 4.0 * D
    if arm == "int8":
        return 2.0 * D + 4.0
    if arm == "fp8":
        return 2.0 * D
    if arm.startswith("tq_"):
        spec = {
            "tq_k8v4": (8, 4),
            "tq_4bit_nc": (4, 4),
            "tq_k3v4_nc": (3, 4),
            "tq_3bit_nc": (3, 3),
            "tq_2bit_nc": (2, 2),
        }[arm]
        kb, vb = spec
        return (D * (kb + vb)) / 8.0 + 4.0
    # manifold_[e8_|s4d_]<k>b<v>b[_fp16][_vproj]
    parts = arm.replace("manifold_", "").replace("e8_", "").replace("s4d_", "").replace("_fp16", "").replace("_vproj", "")
    kb, vb = int(parts[0]), int(parts[2])
    return (D * (kb + vb)) / 8.0 + 4.0 + (4.0 * D) / B_SUB


ARMS = [
    ("bf16", "ref"),
    ("int8", "hw"),
    ("fp8", "hw"),
    ("tq_k8v4", "tq"),
    ("tq_4bit_nc", "tq"),
    ("tq_k3v4_nc", "tq"),
    ("tq_3bit_nc", "tq"),
    ("tq_2bit_nc", "tq"),
    ("manifold_5b5b_fp16", "mkv_v2"),
    ("manifold_5b4b_fp16", "mkv_v2"),
    ("manifold_4b4b", "mkv_v2"),
    ("manifold_4b3b", "mkv_v2"),
    ("manifold_4b2b", "mkv_v2"),
    ("manifold_3b3b", "mkv_v2"),
    ("manifold_3b2b", "mkv_v2"),
    ("manifold_2b2b", "mkv_v2"),
    ("manifold_2b2b_vproj", "mkv_v2"),
    ("manifold_e8_4b4b", "mkv_v3_e8"),
    ("manifold_e8_4b2b", "mkv_v3_e8"),
    ("manifold_e8_3b3b", "mkv_v3_e8"),
    ("manifold_e8_3b2b", "mkv_v3_e8"),
    ("manifold_e8_2b2b", "mkv_v3_e8"),
    ("manifold_e8_2b2b_vproj", "mkv_v3_e8"),
    ("manifold_s4d_2b2b", "mkv_v3_s4d"),
    ("manifold_s4d_2b2b_vproj", "mkv_v3_s4d"),
]


def _apply_arm_to_kv(
    arm: str,
    k: torch.Tensor,
    v: torch.Tensor,
    R: torch.Tensor,
    d_cs: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """k, v have shape (1, Hkv, T, D) -> returns quantized (k_q, v_q) same shape."""
    if arm == "bf16":
        return k, v
    # Convert to (T, Hkv, D)
    kt = k[0].transpose(0, 1).contiguous()
    vt = v[0].transpose(0, 1).contiguous()

    if arm == "int8":
        kq, vq = _quant_int8(kt), _quant_int8(vt)
    elif arm == "fp8":
        kq, vq = _quant_fp8(kt), _quant_fp8(vt)
    elif arm.startswith("tq_"):
        spec = {
            "tq_k8v4": (8, 4, False),
            "tq_4bit_nc": (4, 4, True),
            "tq_k3v4_nc": (3, 4, True),
            "tq_3bit_nc": (3, 3, True),
            "tq_2bit_nc": (2, 2, True),
        }[arm]
        kb, vb, nc = spec
        if d_cs is not None:
            k_in = (kt.float() / d_cs.view(1, 1, -1)).to(kt.dtype)
            kq = (_quant_tq_role(k_in, kb, R, norm_corr=nc).float() * d_cs.view(1, 1, -1)).to(kt.dtype)
        else:
            kq = _quant_tq_role(kt, kb, R, norm_corr=nc)
        vq = _quant_tq_role(vt, vb, R, norm_corr=False)
    else:
        use_e8 = "e8_" in arm
        use_s4d = "s4d_" in arm
        v_proj = arm.endswith("_vproj")
        core = arm.replace("manifold_", "").replace("e8_", "").replace("s4d_", "").replace("_fp16", "").replace("_vproj", "")
        kb, vb = int(core[0]), int(core[2])
        k_comp = use_e8 and (kb >= 3)
        v_comp = use_e8 and (vb >= 3)
        if d_cs is not None:
            k_in = (kt.float() / d_cs.view(1, 1, -1)).to(kt.dtype)
            kq = (
                _quant_mkv_role(k_in, kb, R, proj_exact=True, use_e8=use_e8, use_s4d=use_s4d, compand=k_comp).float()
                * d_cs.view(1, 1, -1)
            ).to(kt.dtype)
        else:
            kq = _quant_mkv_role(kt, kb, R, proj_exact=True, use_e8=use_e8, use_s4d=use_s4d, compand=k_comp)
        vq = _quant_mkv_role(vt, vb, R, proj_exact=v_proj, use_e8=use_e8, use_s4d=use_s4d, compand=v_comp)

    return kq.transpose(0, 1).unsqueeze(0).contiguous(), vq.transpose(0, 1).unsqueeze(0).contiguous()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="LiquidAI/LFM3-1.7B")
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--score-len", type=int, default=512)
    ap.add_argument("--num-docs", type=int, default=3)
    ap.add_argument("--out", default="results/phase2_lattice_shootout_lfm3.json")
    ap.add_argument("--local-only", action="store_true")
    ap.add_argument("--arms", nargs="*", default=None, help="Optional subset of arm names to run")
    ap.add_argument("--device-map", default=None, help="Optional HF device_map (e.g. 'auto')")
    args = ap.parse_args()

    _apply_lfm3_compat()
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {args.model} on {device} (BF16)...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, local_files_only=args.local_only)
    cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=True, local_files_only=args.local_only)
    text_cfg = getattr(cfg, "text_config", cfg)

    load_kw = dict(
        dtype=torch.bfloat16,
        trust_remote_code=True,
        local_files_only=args.local_only,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    )
    if args.device_map:
        load_kw["device_map"] = args.device_map
    elif device.type == "cuda":
        load_kw["device_map"] = {"": 0}
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, **load_kw)
    except Exception:
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(args.model, **load_kw)
    if not args.device_map and device.type != "cuda":
        model = model.to(device)
    model = model.eval()

    # Support both plain CausalLM (`model.model.layers`) and VLM-wrapped (`model.model.language_model.layers`)
    base_model = getattr(model, "model", model)
    if hasattr(base_model, "language_model"):
        lm_backbone = base_model.language_model
    else:
        lm_backbone = base_model
    layers = lm_backbone.layers
    lm_head = getattr(model, "lm_head", None) or getattr(base_model, "lm_head", None)

    # Build deterministic real text documents from local repo + cached wikitext rows
    corpus_parts = []
    wt_path = Path(_ROOT) / "results/eval_sealkv_h2h/wikitext2_test_rows.json"
    if wt_path.exists():
        rows = json.loads(wt_path.read_text())
        corpus_parts.append("\n".join(r for r in rows if isinstance(r, str) and r.strip()))
    for p in (Path(_ROOT) / "paper/main.tex", Path(_ROOT) / "README.md", Path(_ROOT) / "lean/ManifoldKV.lean"):
        if p.exists():
            corpus_parts.append(p.read_text())
    all_ids = tok.encode("\n\n".join(corpus_parts), add_special_tokens=False)
    docs = []
    for d_idx in range(args.num_docs):
        start = d_idx * args.seq_len
        chunk = all_ids[start : start + args.seq_len]
        if len(chunk) < args.seq_len:
            break
        docs.append(torch.tensor([chunk], dtype=torch.long, device=device))
    print(f"Prepared {len(docs)} documents x {args.seq_len} tokens (scoring last {args.score_len})", flush=True)

    # Identify all global attention layers automatically (supports hybrid DeltaNet, SWA, Gemma-4 D=512 global)
    global_layers = []
    layer_dims: Dict[int, int] = {}
    per_layer_cfg = getattr(text_cfg, "per_layer_config", None)
    try:
        default_D = getattr(text_cfg, "head_dim", None) or (
            text_cfg.hidden_size // text_cfg.num_attention_heads
        )
    except Exception:
        default_D = text_cfg.hidden_size // text_cfg.num_attention_heads
    try:
        global_D = getattr(text_cfg, "global_head_dim", None) or default_D
    except Exception:
        global_D = default_D
    layer_types = getattr(text_cfg, "layer_types", None)
    for li, layer in enumerate(layers):
        attn = getattr(layer, "self_attn", None)
        if attn is None or not (hasattr(attn, "q_proj") and hasattr(attn, "k_proj")):
            continue
        lcfg = per_layer_cfg[li] if (per_layer_cfg is not None and li < len(per_layer_cfg)) else None
        is_swa = getattr(attn, "sliding_window", None) is not None
        if lcfg is not None and hasattr(lcfg, "sliding_window"):
            is_swa = getattr(lcfg, "sliding_window", None) is not None
        if layer_types is not None and li < len(layer_types):
            lt = str(layer_types[li]).lower()
            if "sliding" in lt or "linear" in lt or "conv" in lt or "mamba" in lt or "deltanet" in lt:
                is_swa = True
            elif "full" in lt or "global" in lt:
                is_swa = False
        if not is_swa:
            global_layers.append(li)
            d_li = (
                getattr(attn, "head_dim", None)
                or (getattr(lcfg, "head_dim", None) if lcfg is not None else None)
                or global_D
            )
            layer_dims[li] = int(d_li)
    D = layer_dims[global_layers[0]] if global_layers else int(default_D)
    print(f"Global attention layers ({len(global_layers)}, D={D}): {global_layers}", flush=True)

    # Precompute frozen Haar Q per unique head_dim and per-layer CS diagonal d*
    R_map: Dict[int, torch.Tensor] = {}
    for d_val in sorted(set(layer_dims.values())):
        R_map[d_val] = build_rotation(d_val, seed=1337, device=device)
    d_cs_map = {
        li: _cs_precond(layers[li].self_attn, layer_dims[li], device)
        for li in global_layers
    }

    # Track per-layer true H_kv directly from k_proj.out_features // head_dim (handles Gemma-4 global_head_dim=512!)
    layer_hkv: Dict[int, int] = {}
    for li in global_layers:
        attn = layers[li].self_attn
        d_li = layer_dims[li]
        lcfg = per_layer_cfg[li] if (per_layer_cfg is not None and li < len(per_layer_cfg)) else None
        k_out = getattr(getattr(attn, "k_proj", None), "out_features", None)
        if k_out is not None and k_out % d_li == 0:
            layer_hkv[li] = int(k_out // d_li)
        elif lcfg is not None and hasattr(lcfg, "num_key_value_heads"):
            layer_hkv[li] = int(lcfg.num_key_value_heads)
        else:
            try:
                layer_hkv[li] = int(getattr(text_cfg, "num_key_value_heads", 1))
            except Exception:
                layer_hkv[li] = 1

    # Patch F.scaled_dot_product_attention cleanly per global-layer call
    active_state = {"arm": "bf16", "layer_idx": -1}
    orig_sdpa = F.scaled_dot_product_attention

    def hooked_sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kw):
        arm = active_state["arm"]
        li = active_state["layer_idx"]
        if arm == "bf16" or li not in d_cs_map or k.shape[-2] < B_SUB + LAG:
            return orig_sdpa(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, **kw)
        # Note: HF GQA may pass repeated K/V (Hq == Hkv); deduplicate back to unique KV heads if repeated
        Hkv = layer_hkv[li] if li in layer_hkv else k.shape[1]
        Hq = k.shape[1]
        if Hq != Hkv and Hq % Hkv == 0:
            step = Hq // Hkv
            k_uniq = k[:, ::step, :, :]
            v_uniq = v[:, ::step, :, :]
        else:
            k_uniq, v_uniq = k, v
        d_cur = k_uniq.shape[-1]
        if d_cur not in R_map:
            R_map[d_cur] = build_rotation(d_cur, seed=1337, device=k_uniq.device)
        R_cur = R_map[d_cur].to(k_uniq.device)
        d_cs = d_cs_map[li]
        if d_cs is not None and (d_cs.numel() != d_cur or d_cs.device != k_uniq.device):
            d_cs = d_cs.to(k_uniq.device) if d_cs.numel() == d_cur else None
        kq, vq = _apply_arm_to_kv(arm, k_uniq, v_uniq, R_cur, d_cs)
        return _streaming_quant_sdpa(q, k_uniq, v_uniq, kq, vq, scale=scale)

    # Track current layer via forward pre-hooks on layers[li].self_attn
    handles = []
    for li in global_layers:
        def _pre(_m, _inp, idx=li):
            active_state["layer_idx"] = idx
        def _post(_m, _inp, _out):
            active_state["layer_idx"] = -1
        handles.append(layers[li].self_attn.register_forward_pre_hook(_pre))
        handles.append(layers[li].self_attn.register_forward_hook(_post))

    F.scaled_dot_product_attention = hooked_sdpa
    torch.nn.functional.scaled_dot_product_attention = hooked_sdpa

    def _scored_logits(doc_ids: torch.Tensor) -> torch.Tensor:
        try:
            out = model(input_ids=doc_ids, use_cache=False, logits_to_keep=args.score_len + 1)
            return out.logits[:, :-1, :].float()
        except TypeError:
            out = lm_backbone(doc_ids, use_cache=False)
            hidden = out.last_hidden_state[:, -args.score_len - 1 : -1, :]
            return lm_head(hidden).float()

    run_arms = ARMS if not args.arms else [(a, f) for a, f in ARMS if a in set(args.arms)]

    try:
        # 1. Exact BF16 reference log-probs on scored slice
        ref_logps = []
        ref_ces = []
        active_state["arm"] = "bf16"
        with torch.no_grad():
            for doc in docs:
                logits = _scored_logits(doc)
                targets = doc[:, -args.score_len :]
                lp = F.log_softmax(logits, dim=-1)
                ce = F.nll_loss(lp.reshape(-1, lp.size(-1)), targets.reshape(-1)).item()
                ref_logps.append(lp.cpu())
                ref_ces.append(ce)
                del logits, lp
        if device.type == "cuda":
            torch.cuda.empty_cache()
        ref_ce_mean = sum(ref_ces) / len(ref_ces)

        results = []
        print(f"\n{'Arm':<26} {'Family':<10} {'B/h/t':>6} {'xBF16':>6} {'Mean KL':>10} {'dCE':>9} {'Top-1%':>8} {'Time':>6}", flush=True)
        print("-" * 89, flush=True)

        for arm, fam in run_arms:
            t0 = time.perf_counter()
            active_state["arm"] = arm
            kls, dces, top1s = [], [], []
            with torch.no_grad():
                for di, doc in enumerate(docs):
                    logits = _scored_logits(doc)
                    targets = doc[:, -args.score_len :]
                    lp_q = F.log_softmax(logits, dim=-1)
                    lp_ref = ref_logps[di].to(device)
                    p_ref = lp_ref.exp()
                    kl = (p_ref * (lp_ref - lp_q)).sum(dim=-1).mean().item()
                    ce_q = F.nll_loss(lp_q.reshape(-1, lp_q.size(-1)), targets.reshape(-1)).item()
                    top1 = (lp_q.argmax(dim=-1) == lp_ref.argmax(dim=-1)).float().mean().item() * 100.0
                    kls.append(kl)
                    dces.append(ce_q - ref_ces[di])
                    top1s.append(top1)
                    del logits, lp_q, lp_ref, p_ref
            dt = time.perf_counter() - t0
            bpt = _bytes_per_head(arm, D)
            ratio = (4.0 * D) / bpt
            row = {
                "arm": arm,
                "family": fam,
                "bytes_per_head_per_token": bpt,
                "compression_vs_bf16": round(ratio, 3),
                "mean_kl": sum(kls) / len(kls),
                "mean_dce": sum(dces) / len(dces),
                "top1_pct": sum(top1s) / len(top1s),
                "elapsed_s": round(dt, 2),
            }
            results.append(row)
            print(
                f"{arm:<26} {fam:<10} {bpt:6.1f} {ratio:5.2f}x {row['mean_kl']:10.6f} "
                f"{row['mean_dce']:+9.5f} {row['top1_pct']:7.2f}% {dt:5.1f}s",
                flush=True,
            )

        out_path = Path(_ROOT) / args.out
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(
                {
                    "model": args.model,
                    "seq_len": args.seq_len,
                    "score_len": args.score_len,
                    "num_docs": len(docs),
                    "sub_block": B_SUB,
                    "lag": LAG,
                    "nsink": NSINK,
                    "ref_ce": ref_ce_mean,
                    "results": results,
                },
                indent=2,
            )
        )
        print(f"\nSaved {out_path}", flush=True)
    finally:
        F.scaled_dot_product_attention = orig_sdpa
        torch.nn.functional.scaled_dot_product_attention = orig_sdpa
        for h in handles:
            h.remove()


if __name__ == "__main__":
    main()
