#!/usr/bin/env python3
"""Round 5 Unified Evaluation Suite (Deployed Post-RoPE Primary + Fair Baselines + Theory Probes).

Eliminates ALL Pre-RoPE vs Post-RoPE bait-and-switch, ALL recycled archives, ALL vanishing
baselines (KIVI, KVQuant-no-Fisher, fair CS-preconditioned TurboQuant), and ALL unbounded
KeyRec artifacts (replacing KeyRec with bounded Top-1 Agreement %).

Also runs deployed-pipeline ablations (g_t sign-bit gate on/off on final Post-RoPE + s_t*,
2-pass outlier-masked mu_b vs 1-pass mu_b, and 1-bit..4-bit s_t* vs OLS orthogonal softmax
noise probe).
"""
from __future__ import annotations

import argparse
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


def _effective_rmsnorm_gain(norm_mod: torch.nn.Module, D: int, device: torch.device) -> torch.Tensor:
    ones = torch.ones((1, 1, D), device=device, dtype=norm_mod.weight.dtype)
    with torch.no_grad():
        g = norm_mod(ones).view(D).float().detach()
    return g


def _rope_pair_rms(g: torch.Tensor, rotary_dim: int) -> torch.Tensor:
    out = g.abs().float().clone()
    if rotary_dim > 0:
        half = rotary_dim // 2
        g0 = g[:half].float()
        g1 = g[half:rotary_dim].float()
        bar = torch.sqrt(0.5 * (g0 * g0 + g1 * g1))
        out[:half] = bar
        out[half:rotary_dim] = bar
    return out


def _cs_weights(gk: torch.Tensor, gq: torch.Tensor, rotary_dim: int) -> Tuple[torch.Tensor, torch.Tensor]:
    bar_gq = _rope_pair_rms(gq, rotary_dim)
    gkf = gk.float()
    w = torch.sqrt(gkf.abs() * bar_gq)
    restore = torch.where(w > 1e-12, gkf / w.clamp_min(1e-12), torch.zeros_like(gkf))
    return w, restore


def _postrope_cs_precond(
    gk: torch.Tensor, gq: torch.Tensor, rotary_dim: int, clamp_max: float = 4.0
) -> Tuple[torch.Tensor, torch.Tensor]:
    bar_gk = _rope_pair_rms(gk, rotary_dim)
    bar_gq = _rope_pair_rms(gq, rotary_dim)
    ratio = torch.sqrt(bar_gk.clamp_min(1e-6) / bar_gq.clamp_min(1e-6))
    d = ratio.clamp(1.0 / clamp_max, clamp_max)
    d_inv = torch.where(bar_gk > 1e-8, 1.0 / d, torch.zeros_like(d))
    return d, d_inv


def quant_manifold_trimmed_mu(
    x: torch.Tensor,
    bits: int = 2,
    blk: int = BLK,
    scale_mode: str = "proj_exact",
) -> torch.Tensor:
    """2-pass outlier-masked block DC mean: pass 1 flags gated-out outlier tokens (g_t=0),
    pass 2 recomputes mu_b exclusively over inlier tokens (g_t=1) so outliers never pollute mu_b."""
    Hkv, T, D = x.shape
    xf, _ = mkv._pad_blk(x, blk)
    Tc = xf.shape[1]
    G = Tc // blk
    xg = xf.view(Hkv, G, blk, D)

    mask = torch.ones((1, G, blk, 1), dtype=torch.float32, device=x.device)
    mask[:, 0, :NSINK, :] = 0.0
    cnt1 = mask.sum(dim=2, keepdim=True).clamp_min(1.0)
    mu1 = mkv._qsc((xg * mask).sum(dim=2, keepdim=True) / cnt1, False)
    inlier = ((xg - mu1).square().sum(dim=-1, keepdim=True) < xg.square().sum(dim=-1, keepdim=True)).float() * mask
    cnt2 = inlier.sum(dim=2, keepdim=True).clamp_min(1.0)
    mu_blk = mkv._qsc((xg * inlier).sum(dim=2, keepdim=True) / cnt2, False)

    dx_c = xg - mu_blk
    use_dc = dx_c.square().sum(dim=-1, keepdim=True) < xg.square().sum(dim=-1, keepdim=True)
    dx = torch.where(use_dc, dx_c, xg)
    mu_add = torch.where(use_dc, mu_blk, torch.zeros_like(mu_blk))

    # Quantize residual using identical Sylvester Hadamard + exact projection scale
    R = mkv.get_rotation(D, x.device, rot_type="hadamard", seed=1337)
    y = dx @ R
    sc = y.pow(2).mean(dim=-1, keepdim=True).clamp_min(1e-12).sqrt()
    z = y / sc
    cb, thr = mkv.get_lm_cb(bits, x.device)
    q = cb[torch.bucketize(z, thr)]
    if scale_mode == "proj_exact":
        y_e = y.pow(2).sum(dim=-1, keepdim=True)
        qy = (q * y).sum(dim=-1, keepdim=True)
        s_hat = torch.where(qy > 1e-8 * y_e.clamp_min(1e-12), y_e / qy.clamp_min(1e-12), sc)
    else:
        s_hat = (q * y).sum(dim=-1, keepdim=True) / q.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-12)
    s_hat = s_hat.abs().clamp(0.0, 65504.0).to(torch.float16).float()
    yq = q * s_hat
    res = (yq @ R.T) + mu_add
    return res.reshape(Hkv, Tc, D)[:, :T, :]


def _sdpa_quant_stream(q, k_ex, v_ex, k_qu, v_qu, scale, chunk=256):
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


def _quant_pair(
    k_raw: torch.Tensor,
    k_normed: torch.Tensor,
    v_in: torch.Tensor,
    arm: dict,
    gk: Optional[torch.Tensor],
    gq: Optional[torch.Tensor],
    k_norm_eps: float,
    rotary_dim: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    D = k_normed.shape[-1]
    mode = arm["mode"]
    k_bits = arm.get("k_bits", 2)
    v_bits = arm.get("v_bits", 2)
    use_cs = arm.get("use_cs", False) and (gk is not None) and (gq is not None)

    if use_cs:
        krf = k_raw[0].float()
        u = (krf * torch.rsqrt(krf.pow(2).mean(-1, keepdim=True) + k_norm_eps)).transpose(0, 1)
        w_cs, restore = _cs_weights(gk, gq, rotary_dim)
        kx = u * w_cs.view(1, 1, D)
    else:
        kx = k_normed[0].float().transpose(0, 1)
        restore = None

    vx = v_in[0].float().transpose(0, 1)

    if mode == "manifold":
        dc_g = arm.get("dc_gated", True)
        ky = mkv.quant_manifold(
            kx, bits=k_bits, blk=BLK, block_center=True, dc_gated=dc_g,
            drop_mu=True, scale_mode=arm.get("scale_mode", "proj_exact"),
            fp16_scales=True, had_seed=1337, rot_type="hadamard",
            per_token_dither=False,
        )
        vy = mkv.quant_manifold(
            vx, bits=v_bits, blk=BLK, block_center=True, dc_gated=dc_g,
            drop_mu=True, scale_mode=arm.get("scale_mode", "proj_exact"),
            fp16_scales=True, had_seed=1337, rot_type="hadamard",
            per_token_dither=False,
        )
    elif mode == "manifold_trimmed_mu":
        ky = quant_manifold_trimmed_mu(kx, bits=k_bits, blk=BLK, scale_mode=arm.get("scale_mode", "proj_exact"))
        vy = quant_manifold_trimmed_mu(vx, bits=v_bits, blk=BLK, scale_mode=arm.get("scale_mode", "proj_exact"))
    elif mode == "tq_mse_nc":
        ky = mkv.quant_turboquant_mse(
            kx, bits=k_bits, rot_type="haar", nc=True, use_beta_cb=True,
            block_center=False, exclude_sinks=True, blk=BLK,
        )
        vy = mkv.quant_turboquant_mse(
            vx, bits=v_bits, rot_type="haar", nc=True, use_beta_cb=True,
            block_center=False, exclude_sinks=True, blk=BLK,
        )
    elif mode == "tq_dc_uv":
        ky = mkv.quant_turboquant_mse(
            kx, bits=k_bits, rot_type="haar", nc=True, use_beta_cb=True,
            block_center=True, exclude_sinks=True, blk=BLK,
        )
        vy = mkv.quant_manifold(
            vx, bits=v_bits, blk=BLK, block_center=True, dc_gated=False,
            drop_mu=True, scale_mode="unbiased", fp16_scales=True,
            rot_type="haar", per_token_dither=False,
        )
    elif mode == "tq_prod":
        bc = arm.get("bc", True)
        ky = mkv.quant_turboquant_prod(
            kx, bits=k_bits, rot_type="haar", use_beta_cb=True,
            block_center=bc, dc_gated=arm.get("dc_gated", True),
            exclude_sinks=True, blk=BLK,
        )
        vy = mkv.quant_manifold(
            vx, bits=v_bits, blk=BLK, block_center=True, dc_gated=True,
            drop_mu=True, scale_mode="proj_exact", fp16_scales=True,
            per_token_dither=False,
        )
    elif mode == "kivi":
        grp = min(64, D)
        ky = mkv.quant_kivi_k(kx, bits=k_bits, blk=64, exclude_sinks=True)
        vy = mkv.quant_kivi_v(vx, bits=v_bits, group=grp)
    elif mode == "kvquant":
        ky = mkv.quant_kvquant_k(kx, bits=k_bits, blk=BLK, exclude_sinks=True, outlier_frac=0.01)
        vy = mkv.quant_kvquant_v(vx, bits=v_bits, outlier_frac=0.01)
    elif mode == "mxfp4":
        ky = mkv.quant_mxfp4_kv(kx, block_size=32)
        vy = mkv.quant_mxfp4_kv(vx, block_size=32)
    elif mode == "nvfp4":
        ky = mkv.quant_nvfp4_kv(kx, block_size=16)
        vy = mkv.quant_nvfp4_kv(vx, block_size=16)
    elif mode == "fp8_sc":
        ky = mkv.quant_fp8_scaled_kv(kx)
        vy = mkv.quant_fp8_scaled_kv(vx)
    else:
        raise ValueError(mode)

    if restore is not None:
        ky = ky * restore.view(1, 1, D)
    return ky.unsqueeze(0).to(k_normed.dtype), vy.unsqueeze(0).to(v_in.dtype)


class UnifiedEvalHook:
    def __init__(self, model, kind: str, device: torch.device):
        self.model = model
        self.kind = kind
        self.device = device
        self.arm: Optional[dict] = None
        self.capture_qk: bool = False
        self.captured_qk: List[Tuple[int, torch.Tensor, torch.Tensor]] = []
        self._orig = {}

        if hasattr(model, "model") and hasattr(model.model, "language_model"):
            self.lm = model.model.language_model
        else:
            self.lm = model.model

        self.layers_to_hook: List[int] = []
        for idx, layer in enumerate(self.lm.layers):
            a = getattr(layer, "self_attn", None)
            if a is None:
                continue
            if kind == "lfm3":
                if idx not in (2, 6, 10, 14, 18, 22):
                    continue
            elif kind in ("qwen35", "aion"):
                lt = getattr(layer, "layer_type", getattr(a, "layer_type", "full_attention"))
                if lt != "full_attention":
                    continue
            self.layers_to_hook.append(idx)
            self._orig[idx] = a.forward
            a.forward = self._make_fwd(a, idx)
        print(f"[UnifiedEvalHook:{kind}] hooked {len(self.layers_to_hook)} layers", flush=True)

    def _make_fwd(self, a, idx):
        orig_fwd = self._orig[idx]
        M = sys.modules[type(a).__module__]
        rope_fn = getattr(M, "apply_rotary_pos_emb", None)
        has_qk_norm = hasattr(a, "k_norm") and a.k_norm is not None
        has_gate_proj = hasattr(a, "gate_proj") and a.gate_proj is not None
        is_qwen35 = self.kind == "qwen35"
        D = a.head_dim
        gk_cached = _effective_rmsnorm_gain(a.k_norm, D, self.device) if has_qk_norm else None
        gq_cached = _effective_rmsnorm_gain(a.q_norm, D, self.device) if has_qk_norm else None
        k_eps = getattr(a.k_norm, "variance_epsilon", getattr(a.k_norm, "eps", 1e-6)) if has_qk_norm else 1e-6

        def fwd(hidden_states, position_embeddings=None, attention_mask=None, past_key_values=None, **kw):
            if self.arm is None and not self.capture_qk:
                return orig_fwd(
                    hidden_states, position_embeddings=position_embeddings,
                    attention_mask=attention_mask, past_key_values=past_key_values, **kw,
                )
            input_shape = hidden_states.shape[:-1]
            B, T = input_shape[0], input_shape[1]
            assert B == 1
            hidden_shape = (*input_shape, -1, D)

            if is_qwen35:
                q_raw, gate = torch.chunk(a.q_proj(hidden_states).view(*input_shape, -1, D * 2), 2, dim=-1)
                gate_flat = torch.sigmoid(gate.reshape(*input_shape, -1))
                q_proj_out = q_raw.view(hidden_shape)
            else:
                gate_flat = None
                q_proj_out = a.q_proj(hidden_states).view(hidden_shape)

            k_raw = a.k_proj(hidden_states).view(hidden_shape)
            v_in = a.v_proj(hidden_states).view(hidden_shape)
            Hq = q_proj_out.shape[2]
            Hkv = k_raw.shape[2]
            g = Hq // Hkv

            q_n = a.q_norm(q_proj_out) if has_qk_norm else q_proj_out
            k_n = a.k_norm(k_raw) if has_qk_norm else k_raw

            cos, sin = position_embeddings
            rotary_dim = cos.shape[-1]
            p_rot = getattr(a.config, "partial_rotary_factor", 1.0)
            if p_rot is not None and p_rot < 1.0 and rotary_dim == D:
                rotary_dim = int(round(D * p_rot))

            q_h, k_ex = rope_fn(q_n.transpose(1, 2), k_n.transpose(1, 2), cos, sin)
            v_ex = v_in.transpose(1, 2)
            scale = getattr(a, "scaling", D ** -0.5)

            if self.capture_qk:
                if idx in (self.layers_to_hook[len(self.layers_to_hook) // 4],
                           self.layers_to_hook[len(self.layers_to_hook) // 2],
                           self.layers_to_hook[(3 * len(self.layers_to_hook)) // 4]):
                    if gk_cached is not None and gq_cached is not None:
                        d_q, d_k_inv = _postrope_cs_precond(gk_cached, gq_cached, rotary_dim, clamp_max=4.0)
                        q_s = (q_h.float() * d_q.view(1, 1, 1, D)).cpu()
                        k_s = (k_ex.float() * d_k_inv.view(1, 1, 1, D)).cpu()
                    else:
                        q_s = q_h.float().cpu()
                        k_s = k_ex.float().cpu()
                    self.captured_qk.append((idx, q_s, k_s))
                return orig_fwd(
                    hidden_states, position_embeddings=position_embeddings,
                    attention_mask=attention_mask, past_key_values=past_key_values, **kw,
                )

            if self.arm.get("mode") == "exact_split":
                k_ex_r = k_ex.repeat_interleave(g, dim=1) if g > 1 else k_ex
                v_ex_r = v_ex.repeat_interleave(g, dim=1) if g > 1 else v_ex
                o = _sdpa_quant_stream(q_h, k_ex_r, v_ex_r, k_ex_r, v_ex_r, scale=scale)
            else:
                if self.arm.get("post_rope", False):
                    k_post = k_ex.transpose(1, 2)
                    if self.arm.get("use_cs", False) and gk_cached is not None and gq_cached is not None:
                        d_q, d_k_inv = _postrope_cs_precond(gk_cached, gq_cached, rotary_dim, clamp_max=4.0)
                        k_in = (k_post.float() * d_k_inv.view(1, 1, 1, D)).to(k_post.dtype)
                        k_q_pre, v_q = _quant_pair(k_in, k_in, v_in, {**self.arm, "use_cs": False}, None, None, k_eps, rotary_dim)
                        k_q = (k_q_pre.float() * d_q.view(1, 1, 1, D)).to(k_ex.dtype)
                    else:
                        k_q, v_q = _quant_pair(k_post, k_post, v_in, {**self.arm, "use_cs": False}, None, None, k_eps, rotary_dim)
                else:
                    k_q_pre, v_q = _quant_pair(k_raw, k_n, v_in, self.arm, gk_cached, gq_cached, k_eps, rotary_dim)
                    _, k_q = rope_fn(q_n.transpose(1, 2), k_q_pre, cos, sin)
                k_ex_r = k_ex.repeat_interleave(g, dim=1) if g > 1 else k_ex
                v_ex_r = v_ex.repeat_interleave(g, dim=1) if g > 1 else v_ex
                k_q_r = k_q.repeat_interleave(g, dim=1) if g > 1 else k_q
                v_q_r = v_q.repeat_interleave(g, dim=1) if g > 1 else v_q
                o = _sdpa_quant_stream(q_h, k_ex_r, v_ex_r, k_q_r, v_q_r, scale=scale)

            if is_qwen35:
                o_t = o.transpose(1, 2).reshape(*input_shape, -1).contiguous() * gate_flat
            elif has_gate_proj:
                gate_full = torch.sigmoid(a.gate_proj(hidden_states))
                o_t = (o.transpose(1, 2) * gate_full.unsqueeze(-1)).reshape(1, T, Hq * D)
            else:
                o_t = o.transpose(1, 2).contiguous().view(1, T, Hq * D)
            return a.o_proj(o_t), None

        return fwd


@torch.no_grad()
def run_softmax_noise_probe(captured_qk: List[Tuple[int, torch.Tensor, torch.Tensor]], device: torch.device) -> dict:
    """Measure exact orthogonal non-attended logit variance inflation and off-target softmax
    false-positive mass for s_t* vs OLS at b in {1, 2, 3, 4} on real post-RoPE CS-preconditioned Q/K."""
    out = {}
    for bits in (1, 2, 3, 4):
        orth_var_ratios = []
        fp_mass_ols_list = []
        fp_mass_proj_list = []
        att_bias_ols_list = []
        att_bias_proj_list = []
        for _lidx, q_h, k_ex in captured_qk:
            # q_h: [1, Hq, T, D], k_ex: [1, Hkv, T, D]
            q_d = q_h[0].to(device)  # [Hq, T, D]
            k_d = k_ex[0].to(device)  # [Hkv, T, D]
            Hq, T, D = q_d.shape
            Hkv = k_d.shape[0]
            g = Hq // Hkv
            # Evaluate on queries in the last 512 positions attending to compressed keys [4..4096)
            kc = k_d[:, :4096, :]
            k_ols = mkv.quant_manifold(
                kc, bits=bits, blk=BLK, block_center=True, dc_gated=True,
                drop_mu=True, scale_mode="ols", fp16_scales=True,
                had_seed=1337, rot_type="hadamard",
            )
            k_proj = mkv.quant_manifold(
                kc, bits=bits, blk=BLK, block_center=True, dc_gated=True,
                drop_mu=True, scale_mode="proj_exact", fp16_scales=True,
                had_seed=1337, rot_type="hadamard",
            )
            # Slice compressed keys [4..3840) and queries [4096..4608)
            q_sl = q_d[:, 4096:4608, :].view(Hkv, g, 512, D)
            k_true = kc[:, 4:3840, :].unsqueeze(1)
            ko = k_ols[:, 4:3840, :].unsqueeze(1)
            kp = k_proj[:, 4:3840, :].unsqueeze(1)
            scale = D ** -0.5

            l_true = torch.matmul(q_sl, k_true.transpose(-1, -2)) * scale  # [Hkv, g, 512, 3836]
            l_ols = torch.matmul(q_sl, ko.transpose(-1, -2)) * scale
            l_proj = torch.matmul(q_sl, kp.transpose(-1, -2)) * scale

            p_true = F.softmax(l_true, dim=-1)
            p_ols = F.softmax(l_ols, dim=-1)
            p_proj = F.softmax(l_proj, dim=-1)

            # Non-attended keys: true attention weight < 1e-4
            non_att = p_true < 1e-4
            # Attended keys: true attention weight > 0.05
            att = p_true > 0.05

            err_ols_na = (l_ols - l_true)[non_att]
            err_proj_na = (l_proj - l_true)[non_att]
            orth_var_ratios.append(float((err_proj_na.var() / err_ols_na.var().clamp_min(1e-12)).item()))

            # Off-target false-positive softmax mass on non-attended keys (sum over non_att per query)
            fp_ols = (p_ols * non_att.float()).sum(dim=-1).mean().item()
            fp_proj = (p_proj * non_att.float()).sum(dim=-1).mean().item()
            fp_mass_ols_list.append(float(fp_ols))
            fp_mass_proj_list.append(float(fp_proj))

            if bool(att.any()):
                att_bias_ols_list.append(float((l_ols - l_true)[att].mean().item()))
                att_bias_proj_list.append(float((l_proj - l_true)[att].mean().item()))

        delta_b = {1: 0.3633802, 2: 0.1174896, 3: 0.0345491, 4: 0.0094972}[bits]
        out[f"{bits}b"] = {
            "theory_orth_var_ratio": round(1.0 / ((1.0 - delta_b) ** 2), 3),
            "emp_orth_var_ratio": round(float(np.mean(orth_var_ratios)), 3),
            "non_att_fp_mass_ols": round(float(np.mean(fp_mass_ols_list)), 5),
            "non_att_fp_mass_proj": round(float(np.mean(fp_mass_proj_list)), 5),
            "att_logit_bias_ols": round(float(np.mean(att_bias_ols_list)), 4) if att_bias_ols_list else 0.0,
            "att_logit_bias_proj": round(float(np.mean(att_bias_proj_list)), 4) if att_bias_proj_list else 0.0,
        }
    return out


@torch.no_grad()
def run_eval(
    model_id: str,
    kind: str,
    pack_path: str,
    n_docs: int,
    device_str: str,
    out_path: str,
    include_ablations: bool = False,
):
    apply_transformers_compat()
    device = torch.device(device_str)
    print(f"\n[Round5-Unified] {model_id} (kind={kind}, n_docs={n_docs}) on {device_str}...", flush=True)
    t0 = time.time()
    if kind == "qwen35":
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(
            model_id, dtype=torch.bfloat16, trust_remote_code=True
        ).to(device).eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.bfloat16, trust_remote_code=True
        ).to(device).eval()

    pk = torch.load(pack_path, map_location="cpu", weights_only=False)
    docs = pk["eval_8k"]
    domains = pk.get("eval_8k_domains", ["unknown"] * len(docs))
    sel_domains = list(domains)
    if n_docs < len(docs):
        by_dom: Dict[str, List[int]] = {}
        for i, dm in enumerate(domains):
            by_dom.setdefault(dm, []).append(i)
        per_dom = n_docs // len(by_dom)
        idxs = []
        for dm in sorted(by_dom.keys()):
            idxs.extend(by_dom[dm][:per_dom])
        docs = [docs[i] for i in idxs]
        sel_domains = [domains[i] for i in idxs]
    print(f"[Loaded] in {time.time() - t0:.1f}s, evaluating {len(docs)} docs", flush=True)

    hook = UnifiedEvalHook(model, kind, device)

    # All primary arms run DEPLOYED Post-RoPE; Pre-RoPE arms are clearly separated as upper-bound refs
    arms: Dict[str, dict] = {
        # Deployed Post-RoPE ManifoldKV (exact vLLM algorithm: [0.25, 4.0] CS, s_t*, gated DC, fixed xi)
        "mkv_post_2b":      dict(mode="manifold", k_bits=2, v_bits=2, scale_mode="proj_exact", use_cs=True, post_rope=True, dc_gated=True),
        "mkv_post_3b":      dict(mode="manifold", k_bits=3, v_bits=3, scale_mode="proj_exact", use_cs=True, post_rope=True, dc_gated=True),
        "mkv_post_4b":      dict(mode="manifold", k_bits=4, v_bits=4, scale_mode="proj_exact", use_cs=True, post_rope=True, dc_gated=True),
        "mkv_post_5b":      dict(mode="manifold", k_bits=5, v_bits=5, scale_mode="proj_exact", use_cs=True, post_rope=True, dc_gated=True),
        # Pre-RoPE Upper-Bound Reference (same s_t*, gated DC, fixed xi)
        "mkv_pre_2b":       dict(mode="manifold", k_bits=2, v_bits=2, scale_mode="proj_exact", use_cs=True, post_rope=False, dc_gated=True),
        "mkv_pre_4b":       dict(mode="manifold", k_bits=4, v_bits=4, scale_mode="proj_exact", use_cs=True, post_rope=False, dc_gated=True),
        "mkv_pre_5b":       dict(mode="manifold", k_bits=5, v_bits=5, scale_mode="proj_exact", use_cs=True, post_rope=False, dc_gated=True),
        # Complete Non-Handicapped Post-RoPE Baselines
        "tq_mse_2b":        dict(mode="tq_mse_nc", k_bits=2, v_bits=2, use_cs=False, post_rope=True),
        "tq_mse_2b_cs":     dict(mode="tq_mse_nc", k_bits=2, v_bits=2, use_cs=True,  post_rope=True),
        "tq_dc_uv_2b_cs":   dict(mode="tq_dc_uv",  k_bits=2, v_bits=2, use_cs=True,  post_rope=True),
        "tq_prod_2b_fair":  dict(mode="tq_prod",   k_bits=2, v_bits=2, use_cs=True,  post_rope=True, bc=True, dc_gated=True),
        "kivi_2b":          dict(mode="kivi",      k_bits=2, v_bits=2, use_cs=False, post_rope=True),
        "kvquant_2b":       dict(mode="kvquant",   k_bits=2, v_bits=2, use_cs=False, post_rope=True),
        "mxfp4":            dict(mode="mxfp4",     use_cs=False, post_rope=True),
        "nvfp4":            dict(mode="nvfp4",     use_cs=False, post_rope=True),
        "fp8_sc":           dict(mode="fp8_sc",    use_cs=False, post_rope=True),
    }

    if include_ablations:
        arms.update({
            "mkv_post_2b_nogate":     dict(mode="manifold", k_bits=2, v_bits=2, scale_mode="proj_exact", use_cs=True, post_rope=True, dc_gated=False),
            "mkv_post_2b_trimmed_mu": dict(mode="manifold_trimmed_mu", k_bits=2, v_bits=2, scale_mode="proj_exact", use_cs=True, post_rope=True),
            "mkv_post_2b_ols":        dict(mode="manifold", k_bits=2, v_bits=2, scale_mode="ols", use_cs=True, post_rope=True, dc_gated=True),
            "mkv_post_1b_proj":       dict(mode="manifold", k_bits=1, v_bits=1, scale_mode="proj_exact", use_cs=True, post_rope=True, dc_gated=True),
            "mkv_post_1b_ols":        dict(mode="manifold", k_bits=1, v_bits=1, scale_mode="ols", use_cs=True, post_rope=True, dc_gated=True),
            "kivi_2b_cs":             dict(mode="kivi", k_bits=2, v_bits=2, use_cs=True, post_rope=True),
        })

    arm_doc_kl: Dict[str, List[float]] = {k: [] for k in arms}
    arm_doc_dce: Dict[str, List[float]] = {k: [] for k in arms}
    arm_doc_top1: Dict[str, List[float]] = {k: [] for k in arms}
    softmax_probe = None

    for i, tok_ids in enumerate(docs):
        td = time.time()
        t = torch.as_tensor(tok_ids, dtype=torch.long)
        x = (t.unsqueeze(0) if t.dim() == 1 else t).to(device)
        T = x.shape[1]
        s0 = T - SCORE_LEN - 1
        targets = x[0, s0 + 1 : T]

        if i == 0 and include_ablations:
            hook.arm = None
            hook.capture_qk = True
            hook.captured_qk = []
            _ = model(x, use_cache=False)
            hook.capture_qk = False
            softmax_probe = run_softmax_noise_probe(hook.captured_qk, device)
            hook.captured_qk = []
            print(f"[SoftmaxNoiseProbe] {json.dumps(softmax_probe)}", flush=True)

        hook.arm = {"mode": "exact_split"}
        logits = model(x, use_cache=False).logits[0, s0 : T - 1].float()
        lp = F.log_softmax(logits, dim=-1)
        p = lp.exp()
        top1_ref = logits.argmax(dim=-1)
        nll_s = -lp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        del logits

        for aname, arm in arms.items():
            hook.arm = arm
            lq = model(x, use_cache=False).logits[0, s0 : T - 1].float()
            lp_q = F.log_softmax(lq, dim=-1)
            kl = (p * (lp - lp_q)).sum(dim=-1).mean().item()
            nll_q = -lp_q.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            dce = (nll_q - nll_s).mean().item()
            top1 = (lq.argmax(dim=-1) == top1_ref).float().mean().item() * 100.0
            del lq, lp_q
            arm_doc_kl[aname].append(float(kl))
            arm_doc_dce[aname].append(float(dce))
            arm_doc_top1[aname].append(float(top1))

        if (i + 1) % 5 == 0 or i == 0 or (i + 1) == len(docs):
            print(
                f"  doc {i+1:2d}/{len(docs)} ({sel_domains[i]:12s}) [{time.time()-td:.1f}s] | "
                f"post2b={arm_doc_kl['mkv_post_2b'][-1]:.5f} pre2b={arm_doc_kl['mkv_pre_2b'][-1]:.5f} "
                f"tq2bCS={arm_doc_kl['tq_mse_2b_cs'][-1]:.5f} kivi={arm_doc_kl['kivi_2b'][-1]:.5f} "
                f"kvq={arm_doc_kl['kvquant_2b'][-1]:.5f} post4b={arm_doc_kl['mkv_post_4b'][-1]:.5f}",
                flush=True,
            )

    summary = {}
    for aname in arms:
        kls = arm_doc_kl[aname]
        dces = arm_doc_dce[aname]
        t1s = arm_doc_top1[aname]
        m_kl, lo_kl, hi_kl = mkv.t_ci(kls)
        summary[aname] = {
            "kl_mean": round(m_kl, 6),
            "kl_median": round(float(np.median(kls)), 6),
            "kl_ci95": [round(lo_kl, 6), round(hi_kl, 6)],
            "dce_mean": round(float(np.mean(dces)), 6),
            "top1_pct": round(float(np.mean(t1s)), 2),
            "doc_kls": [round(v, 6) for v in kls],
        }

    # Pre-specified paired Wilcoxon + Holm-Bonferroni family (6 primary Post-RoPE comparisons)
    pairs = [
        ("mkv_post_2b_vs_tq_mse_2b",      "mkv_post_2b", "tq_mse_2b"),
        ("mkv_post_2b_vs_tq_mse_2b_cs",   "mkv_post_2b", "tq_mse_2b_cs"),
        ("mkv_post_2b_vs_tq_dc_uv_2b_cs", "mkv_post_2b", "tq_dc_uv_2b_cs"),
        ("mkv_post_2b_vs_tq_prod_fair",   "mkv_post_2b", "tq_prod_2b_fair"),
        ("mkv_post_2b_vs_kivi_2b",        "mkv_post_2b", "kivi_2b"),
        ("mkv_post_2b_vs_kvquant_2b",     "mkv_post_2b", "kvquant_2b"),
        ("mkv_post_4b_vs_nvfp4",          "mkv_post_4b", "nvfp4"),
        ("mkv_post_4b_vs_mxfp4",          "mkv_post_4b", "mxfp4"),
        ("mkv_post_5b_vs_fp8_sc",         "mkv_post_5b", "fp8_sc"),
    ]
    if include_ablations:
        pairs.extend([
            ("mkv_post_2b_vs_nogate",     "mkv_post_2b", "mkv_post_2b_nogate"),
            ("mkv_post_2b_vs_trimmed_mu", "mkv_post_2b", "mkv_post_2b_trimmed_mu"),
        ])

    def _paired_wilcoxon(a_vals: List[float], b_vals: List[float]) -> dict:
        diffs = np.asarray(a_vals, dtype=np.float64) - np.asarray(b_vals, dtype=np.float64)
        n = len(diffs)
        wins = int(np.sum(diffs < 0.0))
        nz = diffs[np.abs(diffs) > 1e-15]
        m = len(nz)
        if m == 0:
            p_val = 1.0
        else:
            abs_d = np.abs(nz)
            order = np.argsort(abs_d)
            ranks = np.empty(m, dtype=np.float64)
            i = 0
            while i < m:
                j = i
                while j + 1 < m and abs_d[order[j + 1]] == abs_d[order[i]]:
                    j += 1
                avg_r = 0.5 * (i + j) + 1.0
                ranks[order[i : j + 1]] = avg_r
                i = j + 1
            w_pos = float(np.sum(ranks[nz > 0]))
            w_neg = float(np.sum(ranks[nz < 0]))
            w_min = min(w_pos, w_neg)
            if m <= 20:
                # Exact DP distribution of signed-rank sum for small m
                max_s = m * (m + 1) // 2
                dp = np.zeros(max_s + 1, dtype=np.int64)
                dp[0] = 1
                for r in range(1, m + 1):
                    dp[r:] += dp[:-r]
                p_val = min(1.0, 2.0 * float(dp[: int(math.floor(w_min)) + 1].sum()) / float(1 << m))
            else:
                mu_w = m * (m + 1) / 4.0
                sd_w = math.sqrt(m * (m + 1) * (2 * m + 1) / 24.0)
                z = (abs(w_min - mu_w) - 0.5) / max(sd_w, 1e-12)
                p_val = min(1.0, math.erfc(max(z, 0.0) / math.sqrt(2.0)))
        return {
            "n": n,
            "wins": wins,
            "mean_diff": round(float(np.mean(diffs)), 6),
            "wilcoxon_p": float(p_val),
        }

    tests = {}
    p_raws = []
    for pname, a, b in pairs:
        r = _paired_wilcoxon(arm_doc_kl[a], arm_doc_kl[b])
        tests[pname] = r
        p_raws.append(r["wilcoxon_p"])
    p_holm = mkv.holm_bonferroni(p_raws)
    for (pname, _, _), ph in zip(pairs, p_holm):
        tests[pname]["p_holm"] = ph

    out = {
        "model": model_id,
        "kind": kind,
        "n_docs": len(docs),
        "domains": sel_domains,
        "summary": summary,
        "paired_tests": tests,
        "softmax_noise_probe": softmax_probe,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_path}", flush=True)
    for aname, st in summary.items():
        print(f"  {aname:24s}: KL={st['kl_mean']:.5f} (med={st['kl_median']:.5f}) dCE={st['dce_mean']:+.5f} Top1={st['top1_pct']:5.2f}%", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--kind", required=True, choices=["lfm3", "aion", "qwen3", "qwen35", "qwen25"])
    ap.add_argument("--pack", required=True)
    ap.add_argument("--n-docs", type=int, default=30)
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ablations", action="store_true")
    args = ap.parse_args()
    run_eval(args.model, args.kind, args.pack, args.n_docs, args.device, args.out, include_ablations=args.ablations)


if __name__ == "__main__":
    main()
