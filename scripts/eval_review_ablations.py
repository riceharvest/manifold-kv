#!/usr/bin/env python3
"""Controlled ablations addressing peer-review theoretical & baseline critiques:
  1. Prop 1(1): Exact projection scale s_t* = ||y_t||_2^2 / <q_t, y_t> vs Bussgang s_OLS/(1-delta_b) vs OLS vs RMS.
  2. Prop 1(3): Per-token sign dithering (independent vs deterministic Rademacher xi) + direct measurement of
     cross-token quantization error correlation on real value residuals.
  3. Prop 2(3): Fair apples-to-apples TurboQuant-Prod (with identical DC centering + Cauchy-Schwarz / pre-k_norm
     geometry) vs uncentered TQ-Prod vs ManifoldKV-v2.
  4. Causal decomposition of why TQ+DC+uV edges ManifoldKV-v2 2b in KL on Llama-3.1-8B (K scale vs Haar vs gate).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mkv_core as mkv

BLK, LAG, NSINK = 256, 128, 4
SCORE_LEN = 2048
_ORIG_SDPA = F.scaled_dot_product_attention


def apply_transformers_compat():
    try:
        import transformers.configuration_utils as cu
        from transformers.modeling_rope_utils import RotaryEmbeddingConfigMixin
    except ImportError:
        return
    remap = getattr(cu, "_LEGACY_LAYER_TYPE_REMAP", None)
    if isinstance(remap, dict):
        remap.pop("conv", None)
    allowed = getattr(cu, "ALLOWED_ATTN_LAYER_TYPES", None)
    if isinstance(allowed, tuple) and "conv" not in allowed:
        cu.ALLOWED_ATTN_LAYER_TYPES = allowed + ("conv",)
    if getattr(RotaryEmbeddingConfigMixin, "_kv800_compat", False) or not hasattr(
        RotaryEmbeddingConfigMixin, "convert_rope_params_to_dict"
    ):
        return
    orig = RotaryEmbeddingConfigMixin.convert_rope_params_to_dict

    def convert(self, **kw):
        rp = getattr(self, "rope_parameters", None)
        if isinstance(rp, dict) and any(isinstance(v, dict) for v in rp.values()):
            self._rope_type_labels = getattr(
                self, "_rope_type_labels", getattr(self, "_attention_layer_types", None)
            )
            self.standardize_rope_params()
            return kw
        return orig(self, **kw)

    RotaryEmbeddingConfigMixin.convert_rope_params_to_dict = convert
    RotaryEmbeddingConfigMixin._kv800_compat = True


def _rope_pair_gq(gq: torch.Tensor, rotary_dim: int) -> torch.Tensor:
    """RoPE-invariant pair-RMS query gain bar{g}_{q,c}."""
    D = gq.shape[-1]
    out = gq.abs().float().clone()
    if rotary_dim > 0:
        half = rotary_dim // 2
        g0 = gq[:half].float()
        g1 = gq[half:rotary_dim].float()
        bar = torch.sqrt(0.5 * (g0 * g0 + g1 * g1))
        out[:half] = bar
        out[half:rotary_dim] = bar
    return out


def _cs_weights(gk: torch.Tensor, gq: torch.Tensor, rotary_dim: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute RoPE-invariant Cauchy-Schwarz w* = sqrt(|g_k * bar{g}_q|) and linear restore factor g_k / w*."""
    bar_gq = _rope_pair_gq(gq, rotary_dim)
    gkf = gk.float()
    prod = (gkf.abs() * bar_gq)
    w = torch.sqrt(prod)
    restore = torch.where(w > 1e-12, gkf / w.clamp_min(1e-12), torch.zeros_like(gkf))
    return w, restore


def _postrope_cs_precond(gk: torch.Tensor, gq: torch.Tensor, rotary_dim: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Post-RoPE Cauchy-Schwarz diagonal preconditioner d_c* = sqrt(bar{g}_{k,c} / bar{g}_{q,c}).
    Since <d * q, d^{-1} * k> = <q, k> identically for EVERY RoPE angle, we quantize d^{-1} * k_postrope
    and scale q_postrope by d at 0 extra bytes and 0 per-token unrotation!"""
    bar_gk = _rope_pair_gq(gk, rotary_dim)
    bar_gq = _rope_pair_gq(gq, rotary_dim)
    # Guard dead channels: if bar_gk == 0, k_c == 0 already so d_inv = 0; clamp ratio safely
    d = torch.sqrt(bar_gk.clamp_min(1e-6) / bar_gq.clamp_min(1e-6)).clamp(1e-3, 1e3)
    d_inv = torch.where(bar_gk > 1e-8, 1.0 / d, torch.zeros_like(d))
    return d, d_inv


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rotary_dim: int) -> torch.Tensor:
    """Apply half-split RoPE to [1, H, T, D] tensor."""
    if rotary_dim <= 0:
        return x
    half = rotary_dim // 2
    xr = x[..., :rotary_dim]
    rot = torch.cat((-xr[..., half:], xr[..., :half]), dim=-1)
    c = cos[..., :rotary_dim].unsqueeze(1)
    s = sin[..., :rotary_dim].unsqueeze(1)
    out = xr * c + rot * s
    if rotary_dim < x.shape[-1]:
        return torch.cat((out, x[..., rotary_dim:]), dim=-1)
    return out


def _sdpa_quant_stream(q, k_ex, v_ex, k_qu, v_qu, scale, chunk=256):
    """Exact streaming flush mask: tokens in flushed blocks (< floor((i+1-LAG)/BLK)*BLK and >= NSINK) use quantized KV."""
    T = q.shape[-2]
    dev = q.device
    K_cat = torch.cat((k_ex, k_qu), dim=2)
    V_cat = torch.cat((v_ex, v_qu), dim=2)
    j_all = torch.arange(T, device=dev)[None]
    outs = []
    for s in range(0, T, chunk):
        e = min(s + chunk, T)
        i_c = torch.arange(s, e, device=dev)[:, None]
        vis = j_all <= i_c
        qm = vis & (j_all < ((i_c + 1 - LAG).clamp_min(0) // BLK * BLK)) & (j_all >= NSINK)
        m = torch.cat((vis & ~qm, qm), dim=1)[None, None]
        outs.append(_ORIG_SDPA(q[:, :, s:e], K_cat, V_cat, attn_mask=m, scale=scale))
    return torch.cat(outs, dim=-2)


def _sdpa_drop256(q, k, v, scale, chunk=512):
    T = q.shape[-2]
    dev = q.device
    j_all = torch.arange(T, device=dev)[None]
    outs = []
    for s in range(0, T, chunk):
        e = min(s + chunk, T)
        i_c = torch.arange(s, e, device=dev)[:, None]
        d = i_c - j_all
        m = ((d >= 0) & ((d < 256) | (j_all < NSINK)))[None, None]
        outs.append(_ORIG_SDPA(q[:, :, s:e], k, v, attn_mask=m, scale=scale))
    return torch.cat(outs, dim=-2)


def _quant_pair(
    k_raw: torch.Tensor,  # [1, T, Hkv, D] pre-norm
    k_normed: torch.Tensor,  # [1, T, Hkv, D] post-norm (pre-RoPE)
    v_in: torch.Tensor,  # [1, T, Hkv, D]
    arm: dict,
    k_norm_w: Optional[torch.Tensor],
    q_norm_w: Optional[torch.Tensor],
    k_norm_eps: float,
    rotary_dim: int,
    diag_stats: Optional[dict] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize pre-RoPE K and V, returning [1, Hkv, T, D] in k_normed.dtype."""
    Hkv, T, D = k_normed.shape[2], k_normed.shape[1], k_normed.shape[3]
    mode = arm["mode"]
    k_bits = arm.get("k_bits", 2)
    v_bits = arm.get("v_bits", 2)
    use_cs = arm.get("use_cs", k_norm_w is not None and q_norm_w is not None)

    if use_cs and k_norm_w is not None and q_norm_w is not None:
        krf = k_raw[0].float()
        u = (krf * torch.rsqrt(krf.pow(2).mean(-1, keepdim=True) + k_norm_eps)).transpose(0, 1)  # [Hkv, T, D]
        w_cs, restore = _cs_weights(k_norm_w, q_norm_w, rotary_dim)
        kx = u * w_cs.view(1, 1, D)
    else:
        kx = k_normed[0].float().transpose(0, 1)
        restore = None

    vx = v_in[0].float().transpose(0, 1)

    if mode == "manifold":
        ky = mkv.quant_manifold(
            kx,
            bits=k_bits,
            blk=BLK,
            block_center=arm.get("bc", True),
            dc_gated=arm.get("dc_gated", True),
            drop_mu=arm.get("drop_mu", True),
            scale_mode=arm.get("k_scale", "unbiased"),
            fp16_scales=True,
            had_seed=arm.get("seed", 1337),
            rot_type=arm.get("rot_type", "hadamard"),
            per_token_dither=arm.get("per_token_dither", False),
        )
        vy = mkv.quant_manifold(
            vx,
            bits=v_bits,
            blk=BLK,
            block_center=arm.get("bc", True),
            dc_gated=arm.get("dc_gated", True),
            drop_mu=arm.get("drop_mu", True),
            scale_mode=arm.get("v_scale", "unbiased"),
            fp16_scales=True,
            had_seed=arm.get("seed", 1337),
            rot_type=arm.get("rot_type", "hadamard"),
            per_token_dither=arm.get("per_token_dither", False),
        )
    elif mode == "tq_dc_uv":
        # Equal-byte TQ-MSE (_nc + DC) on K + unbiased V (using Haar + Beta + nc on K, unbiased Hadamard/Haar on V)
        ky = mkv.quant_turboquant_mse(
            kx, bits=k_bits, rot_type=arm.get("rot_type", "haar"),
            nc=arm.get("nc", True), use_beta_cb=arm.get("use_beta_cb", True),
            block_center=True, exclude_sinks=True, blk=BLK,
        )
        vy = mkv.quant_manifold(
            vx, bits=v_bits, blk=BLK, block_center=True, dc_gated=False,
            drop_mu=True, scale_mode="unbiased", fp16_scales=True,
            rot_type=arm.get("rot_type", "haar"),
        )
    elif mode == "tq_prod":
        ky = mkv.quant_turboquant_prod(
            kx, bits=k_bits, rot_type="haar", use_beta_cb=True,
            block_center=arm.get("bc", False), dc_gated=arm.get("dc_gated", False),
            exclude_sinks=True, blk=BLK,
        )
        # Match V with same centering/unbiased or TQ-MSE depending on arm
        if arm.get("v_match_mkv", False):
            vy = mkv.quant_manifold(
                vx, bits=v_bits, blk=BLK, block_center=arm.get("bc", True),
                dc_gated=arm.get("dc_gated", True), drop_mu=True,
                scale_mode="unbiased", fp16_scales=True,
            )
        else:
            vy = mkv.quant_turboquant_mse(
                vx, bits=v_bits, rot_type="haar", nc=True, use_beta_cb=True,
                block_center=arm.get("bc", False), exclude_sinks=True, blk=BLK,
            )
    else:
        raise ValueError(mode)

    if diag_stats is not None:
        # Measure cross-token quantization error correlation on flushed value residuals (Prop 1(3) diagnostic)
        # Take block 1 (tokens 256..512) to avoid sinks
        if T >= 512:
            vb = vx[:, 256:512, :]  # [Hkv, 256, D]
            mu_b = mkv._fp8(vb.mean(dim=1, keepdim=True))
            dv = vb - mu_b
            # OLS residual error eta_j = v_ols_hat - (1 - delta_b) dv
            dv_ols = mkv.quant_manifold(
                vx, bits=v_bits, blk=BLK, block_center=True, dc_gated=False,
                drop_mu=True, scale_mode="ols", fp16_scales=True,
                per_token_dither=arm.get("per_token_dither", False),
            )[:, 256:512, :] - mu_b
            eta = dv_ols - (1.0 - mkv.LM_DELTA[v_bits]) * dv  # [Hkv, 256, D]
            # Average pairwise cosine / correlation across tokens in block:
            # ||sum_j eta_j||^2 / sum_j ||eta_j||^2 = 1 + (B-1) * rho_eff
            sum_sq = eta.sum(dim=1).square().sum(dim=-1)  # [Hkv]
            indiv_sq = eta.square().sum(dim=(1, 2)).clamp_min(1e-12)  # [Hkv]
            ratio_eta = (sum_sq / indiv_sq).mean().item()
            rho_eta = (ratio_eta - 1.0) / 255.0
            # Same for raw signal dv on subsets of size 32 (simulating positively correlated proper subset)
            sub_dv = dv[:, :32, :]
            sub_eta = eta[:, :32, :]
            r_dv32 = (sub_dv.sum(dim=1).square().sum(dim=-1) / sub_dv.square().sum(dim=(1, 2)).clamp_min(1e-12)).mean().item()
            r_eta32 = (sub_eta.sum(dim=1).square().sum(dim=-1) / sub_eta.square().sum(dim=(1, 2)).clamp_min(1e-12)).mean().item()
            diag_stats["rho_eta_256"].append(rho_eta)
            diag_stats["ratio_eta_32"].append(r_eta32)
            diag_stats["ratio_dv_32"].append(r_dv32)

    if restore is not None:
        ky = ky * restore.view(1, 1, D)

    return ky.unsqueeze(0).to(k_normed.dtype), vy.unsqueeze(0).to(v_in.dtype)


class GenericEvalHook:
    """Works for both LFM3 (hybrid conv/SWA/global) and Llama-3.1 / Qwen3 (dense)."""

    def __init__(self, model, model_kind: str, device: torch.device):
        self.model = model
        self.lm = model.model
        self.kind = model_kind
        self.device = device
        self.arm: Optional[dict] = None
        self.drop256 = False
        self.diag_stats: Optional[dict] = None
        self._orig = {}

        if model_kind == "lfm3":
            self.layers_to_hook = (2, 6, 10, 14, 18, 22)
        else:
            self.layers_to_hook = tuple(range(len(self.lm.layers)))

        for l in self.layers_to_hook:
            a = self.lm.layers[l].self_attn
            self._orig[l] = a.forward
            a.forward = self._make_fwd(a, l)

    def _make_fwd(self, a, l):
        orig_fwd = self._orig[l]
        M = sys.modules[type(a).__module__]
        rope_fn = getattr(M, "apply_rotary_pos_emb", None)
        has_qk_norm = hasattr(a, "k_norm") and a.k_norm is not None
        has_gate = hasattr(a, "gate_proj") and a.gate_proj is not None

        def fwd(hidden_states, position_embeddings=None, attention_mask=None, past_key_values=None, **kw):
            if self.arm is None and not self.drop256:
                return orig_fwd(
                    hidden_states,
                    position_embeddings=position_embeddings,
                    attention_mask=attention_mask,
                    past_key_values=past_key_values,
                    **kw,
                )
            B, T, _ = hidden_states.shape
            assert B == 1
            D = a.head_dim
            Hq = a.config.num_attention_heads
            Hkv = a.config.num_key_value_heads
            g = Hq // Hkv

            q = a.q_proj(hidden_states).view(1, T, Hq, D)
            k_raw = a.k_proj(hidden_states).view(1, T, Hkv, D)
            v_in = a.v_proj(hidden_states).view(1, T, Hkv, D)

            if has_qk_norm:
                q_n = a.q_norm(q)
                k_n = a.k_norm(k_raw)
                k_norm_w = a.k_norm.weight.detach()
                q_norm_w = a.q_norm.weight.detach()
                k_norm_eps = getattr(a.k_norm, "variance_epsilon", getattr(a.k_norm, "eps", 1e-6))
            else:
                q_n = q
                k_n = k_raw
                k_norm_w = None
                q_norm_w = None
                k_norm_eps = 1e-6

            cos, sin = position_embeddings
            rotary_dim = cos.shape[-1]
            p_rot = getattr(a.config, "partial_rotary_factor", 1.0)
            if p_rot < 1.0 and rotary_dim == D:
                rotary_dim = int(round(D * p_rot))

            if rope_fn is not None:
                q_h, k_ex = rope_fn(q_n.transpose(1, 2), k_n.transpose(1, 2), cos, sin)
            else:
                q_h = _apply_rope(q_n.transpose(1, 2), cos, sin, rotary_dim)
                k_ex = _apply_rope(k_n.transpose(1, 2), cos, sin, rotary_dim)
            v_ex = v_in.transpose(1, 2)
            scale = getattr(a, "scaling", D ** -0.5)

            if self.drop256:
                k_rep = k_ex.repeat_interleave(g, dim=1) if g > 1 else k_ex
                v_rep = v_ex.repeat_interleave(g, dim=1) if g > 1 else v_ex
                o = _sdpa_drop256(q_h, k_rep, v_rep, scale=scale)
            elif self.arm.get("mode") == "exact_split":
                k_ex_r = k_ex.repeat_interleave(g, dim=1) if g > 1 else k_ex
                v_ex_r = v_ex.repeat_interleave(g, dim=1) if g > 1 else v_ex
                o = _sdpa_quant_stream(q_h, k_ex_r, v_ex_r, k_ex_r, v_ex_r, scale=scale)
            else:
                if self.arm.get("post_rope", False):
                    k_post = k_ex.transpose(1, 2)  # [1, T, Hkv, D]
                    if self.arm.get("use_cs", False) and k_norm_w is not None and q_norm_w is not None:
                        d_q, d_k_inv = _postrope_cs_precond(k_norm_w, q_norm_w, rotary_dim)
                        k_in = (k_post.float() * d_k_inv.view(1, 1, 1, D)).to(k_post.dtype)
                        k_q_pre, v_q = _quant_pair(
                            k_in, k_in, v_in, {**self.arm, "use_cs": False}, None, None, k_norm_eps, rotary_dim,
                            diag_stats=self.diag_stats,
                        )
                        k_q = (k_q_pre.float() * d_q.view(1, 1, 1, D)).to(k_ex.dtype)
                    else:
                        k_q, v_q = _quant_pair(
                            k_post, k_post, v_in, {**self.arm, "use_cs": False}, None, None, k_norm_eps, rotary_dim,
                            diag_stats=self.diag_stats,
                        )
                else:
                    k_q_pre, v_q = _quant_pair(
                        k_raw, k_n, v_in, self.arm, k_norm_w, q_norm_w, k_norm_eps, rotary_dim,
                        diag_stats=self.diag_stats,
                    )
                    if rope_fn is not None:
                        _, k_q = rope_fn(q_n.transpose(1, 2), k_q_pre, cos, sin)
                    else:
                        k_q = _apply_rope(k_q_pre, cos, sin, rotary_dim)
                k_ex_r = k_ex.repeat_interleave(g, dim=1) if g > 1 else k_ex
                v_ex_r = v_ex.repeat_interleave(g, dim=1) if g > 1 else v_ex
                k_q_r = k_q.repeat_interleave(g, dim=1) if g > 1 else k_q
                v_q_r = v_q.repeat_interleave(g, dim=1) if g > 1 else v_q
                o = _sdpa_quant_stream(q_h, k_ex_r, v_ex_r, k_q_r, v_q_r, scale=scale)

            if has_gate:
                gate_full = torch.sigmoid(a.gate_proj(hidden_states))
                o_t = (o.transpose(1, 2) * gate_full.unsqueeze(-1)).reshape(1, T, Hq * D)
            else:
                o_t = o.transpose(1, 2).contiguous().view(1, T, Hq * D)
            out = a.o_proj(o_t)
            return out, None

        return fwd


@torch.no_grad()
def eval_model(model_id: str, model_kind: str, pack_path: str, n_docs: int, device_str: str, out_path: str):
    apply_transformers_compat()
    device = torch.device(device_str)
    print(f"[Load] {model_id} on {device_str} (n_docs={n_docs})...", flush=True)
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, trust_remote_code=True
    ).to(device).eval()

    pk = torch.load(pack_path, map_location="cpu", weights_only=False)
    docs = pk["eval_8k"]
    domains = pk.get("eval_8k_domains", ["unknown"] * len(docs))
    # Stratified subsample if n_docs < len(docs) (matches v2 protocol: 3/domain for n=18, all 30 for LFM3)
    if n_docs < len(docs):
        by_dom: Dict[str, List[int]] = {}
        for i, dm in enumerate(domains):
            by_dom.setdefault(dm, []).append(i)
        per_dom = n_docs // len(by_dom)
        idxs = []
        for dm in sorted(by_dom.keys()):
            idxs.extend(by_dom[dm][:per_dom])
        docs = [docs[i] for i in idxs]
    print(f"[Loaded] in {time.time() - t0:.1f}s, evaluating {len(docs)} docs", flush=True)

    hook = GenericEvalHook(model, model_kind, device)

    has_qkn = (model_kind != "llama31")
    arms: Dict[str, dict] = {
        # --- Prop 1(1): Exact projection scale vs Bussgang vs RMS vs OLS ---
        "mkv_v2_2b2b_bussgang": dict(mode="manifold", k_bits=2, v_bits=2, k_scale="unbiased", v_scale="unbiased", dc_gated=True, use_cs=has_qkn),
        "mkv_v2_2b2b_proj_exact": dict(mode="manifold", k_bits=2, v_bits=2, k_scale="proj_exact", v_scale="proj_exact", dc_gated=True, use_cs=has_qkn),
        "mkv_v2_2b2b_kproj_vbuss": dict(mode="manifold", k_bits=2, v_bits=2, k_scale="proj_exact", v_scale="unbiased", dc_gated=True, use_cs=has_qkn),
        "mkv_v2_2b2b_krms_vbuss": dict(mode="manifold", k_bits=2, v_bits=2, k_scale="rms", v_scale="unbiased", dc_gated=True, use_cs=has_qkn),
        "mkv_v2_2b2b_kols_vbuss": dict(mode="manifold", k_bits=2, v_bits=2, k_scale="ols", v_scale="unbiased", dc_gated=True, use_cs=has_qkn),
        "mkv_v2_2b2b_krms_vbuss_nogate": dict(mode="manifold", k_bits=2, v_bits=2, k_scale="rms", v_scale="unbiased", dc_gated=False, use_cs=has_qkn),
        "mkv_v2_2b2b_haar_krms_vbuss": dict(mode="manifold", k_bits=2, v_bits=2, k_scale="rms", v_scale="unbiased", dc_gated=False, rot_type="haar", use_cs=has_qkn),
        # --- Prop 1(3): Per-token sign dithering vs fixed deterministic Rademacher xi ---
        "mkv_v2_2b2b_dither": dict(mode="manifold", k_bits=2, v_bits=2, k_scale="unbiased", v_scale="unbiased", dc_gated=True, per_token_dither=True, use_cs=has_qkn),
        # --- Prop 2(3): Fair centered + CS TQ-Prod vs uncentered TQ-Prod ---
        "tq_prod_2b2b_uncentered": dict(mode="tq_prod", k_bits=2, v_bits=2, bc=False, dc_gated=False, use_cs=False, v_match_mkv=False),
        "tq_prod_2b2b_fair_dc_cs": dict(mode="tq_prod", k_bits=2, v_bits=2, bc=True, dc_gated=True, use_cs=has_qkn, v_match_mkv=True),
        "tq_prod_3b3b_fair_dc_cs": dict(mode="tq_prod", k_bits=3, v_bits=3, bc=True, dc_gated=True, use_cs=has_qkn, v_match_mkv=True),
        # --- Post-RoPE: naive vs Post-RoPE Cauchy-Schwarz preconditioning (zero unrotation!) ---
        "mkv_v2_2b2b_postrope_raw": dict(mode="manifold", k_bits=2, v_bits=2, k_scale="unbiased", v_scale="unbiased", dc_gated=True, post_rope=True, use_cs=False),
        "mkv_v2_2b2b_postrope_cs": dict(mode="manifold", k_bits=2, v_bits=2, k_scale="unbiased", v_scale="unbiased", dc_gated=True, post_rope=True, use_cs=has_qkn),
        "mkv_v2_2b2b_postrope_cs_proj": dict(mode="manifold", k_bits=2, v_bits=2, k_scale="proj_exact", v_scale="proj_exact", dc_gated=True, post_rope=True, use_cs=has_qkn),
        # --- 4-bit exact projection vs Bussgang ---
        "mkv_v2_4b4b_bussgang": dict(mode="manifold", k_bits=4, v_bits=4, k_scale="unbiased", v_scale="unbiased", dc_gated=True, use_cs=has_qkn),
        "mkv_v2_4b4b_proj_exact": dict(mode="manifold", k_bits=4, v_bits=4, k_scale="proj_exact", v_scale="proj_exact", dc_gated=True, use_cs=has_qkn),
        "mkv_v2_4b4b_postrope_cs": dict(mode="manifold", k_bits=4, v_bits=4, k_scale="unbiased", v_scale="unbiased", dc_gated=True, post_rope=True, use_cs=has_qkn),
        # --- Equal-byte TQ+DC+uV reference ---
        "tq_dc_uv_2b2b": dict(mode="tq_dc_uv", k_bits=2, v_bits=2, use_cs=False),
    }

    # Outer loop over docs so peak RAM for stock_logp is O(1 doc) (~0.5 GB) instead of O(n_docs)!
    arm_doc_kl: Dict[str, List[float]] = {k: [] for k in arms}
    arm_doc_dce: Dict[str, List[float]] = {k: [] for k in arms}
    arm_q_dkce_num: Dict[str, float] = {k: 0.0 for k in arms}
    diag_acc: Dict[str, Dict[str, List[float]]] = {
        "mkv_v2_2b2b_bussgang": {"rho_eta_256": [], "ratio_eta_32": [], "ratio_dv_32": []},
        "mkv_v2_2b2b_dither": {"rho_eta_256": [], "ratio_eta_32": [], "ratio_dv_32": []},
    }
    drop_dkce_num = 0.0
    total_keys = 0

    for i, tok_ids in enumerate(docs):
        td = time.time()
        t = torch.as_tensor(tok_ids, dtype=torch.long)
        x = (t.unsqueeze(0) if t.dim() == 1 else t).to(device)
        T = x.shape[1]
        s0 = T - SCORE_LEN - 1
        targets = x[0, s0 + 1 : T]

        # Stock reference
        hook.arm = None
        hook.drop256 = False
        hook.diag_stats = None
        logits = model(x, use_cache=False).logits[0, s0 : T - 1].float()
        lp = F.log_softmax(logits, dim=-1)
        p = lp.exp()
        nll_s = -lp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        del logits

        # Sanity check ref_exact_split on Doc 0 to guarantee zero hook bugs!
        if i == 0:
            hook.arm = {"mode": "exact_split"}
            logits_ref = model(x, use_cache=False).logits[0, s0 : T - 1].float()
            lq_ref = F.log_softmax(logits_ref, dim=-1)
            ref_kl = (p * (lp - lq_ref)).sum(dim=-1).mean().item()
            del logits_ref, lq_ref
            print(f"[Sanity] ref_exact_split Doc 0 KL = {ref_kl:.3e}", flush=True)
            assert ref_kl < 1e-3, f"Hook mismatch! ref_exact_split KL={ref_kl}"

        # Drop-256 reference for KeyRec
        hook.drop256 = True
        logits_d = model(x, use_cache=False).logits[0, s0 : T - 1].float()
        nll_d = F.cross_entropy(logits_d, targets, reduction="none")
        del logits_d
        hook.drop256 = False

        km = (nll_d - nll_s) > 1.0
        drop_dkce_num += (nll_d - nll_s)[km].sum().item()
        total_keys += int(km.sum().item())

        for name, arm in arms.items():
            hook.arm = arm
            hook.diag_stats = diag_acc[name] if (i < 3 and name in diag_acc) else None
            logits_q = model(x, use_cache=False).logits[0, s0 : T - 1].float()
            lq = F.log_softmax(logits_q, dim=-1)
            kl = (p * (lp - lq)).sum(dim=-1).mean().item()
            nll_q = -lq.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            dce = (nll_q - nll_s).mean().item()
            arm_doc_kl[name].append(kl)
            arm_doc_dce[name].append(dce)
            arm_q_dkce_num[name] += (nll_q - nll_s)[km].sum().item()
            del logits_q, lq

        del lp, p, nll_s, nll_d, km, x
        if device.type == "cuda":
            torch.cuda.empty_cache()
        elif device.type == "xpu":
            torch.xpu.empty_cache()
        print(
            f"[Doc {i+1:02d}/{len(docs)}] {time.time()-td:.1f}s | "
            f"buss={arm_doc_kl['mkv_v2_2b2b_bussgang'][-1]:.4f} "
            f"proj={arm_doc_kl['mkv_v2_2b2b_proj_exact'][-1]:.4f} "
            f"post_cs={arm_doc_kl['mkv_v2_2b2b_postrope_cs'][-1]:.4f} "
            f"tqprod_fair={arm_doc_kl['tq_prod_2b2b_fair_dc_cs'][-1]:.4f}",
            flush=True,
        )

    results = {
        "model": model_id,
        "model_kind": model_kind,
        "n_docs": len(docs),
        "total_keys": total_keys,
        "arms": {},
        "error_corr_diag": {},
    }
    print("\n=== SUMMARY ===", flush=True)
    for name in arms:
        mean_kl = float(np.mean(arm_doc_kl[name]))
        mean_dce = float(np.mean(arm_doc_dce[name]))
        krec = 100.0 * (1.0 - arm_q_dkce_num[name] / max(1e-12, drop_dkce_num))
        results["arms"][name] = {
            "mean_kl": mean_kl,
            "mean_dce": mean_dce,
            "keyrec_pct": krec,
            "doc_kl": arm_doc_kl[name],
            "doc_dce": arm_doc_dce[name],
        }
        print(f"  {name:32s} KL={mean_kl:.5f} dCE={mean_dce:+.5f} KeyRec={krec:6.2f}%", flush=True)

    for name, d in diag_acc.items():
        if d["rho_eta_256"]:
            results["error_corr_diag"][name] = {
                "mean_rho_eta_256": float(np.mean(d["rho_eta_256"])),
                "mean_ratio_eta_32": float(np.mean(d["ratio_eta_32"])),
                "mean_ratio_dv_32": float(np.mean(d["ratio_dv_32"])),
            }
            print(f"  [ErrorCorr {name}] {results['error_corr_diag'][name]}", flush=True)

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[Saved] {out_path}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--kind", choices=["lfm3", "llama31", "qwen3"], required=True)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--n-docs", type=int, default=18)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    eval_model(args.model, args.kind, args.pack, args.n_docs, args.device, args.out)
