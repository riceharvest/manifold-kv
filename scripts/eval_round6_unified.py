#!/usr/bin/env python3
"""Round 6 Bit-Exact Unified Evaluation Suite.

Executes the LITERAL BIT-EXACT vLLM v1 wire format across ALL offline models:
  - Sub-block size BLK = 64, recent tail LAG = 64, exact sinks NSINK = 4
  - Rotated FP16 block DC means (k_mu, v_mu) + 0-byte sign-bit gate g_t in FP16 scale bit 15
  - Single frozen Haar-orthogonal rotation Q in O(D) (identical QR construction to vLLM format.py)
  - Asymmetric scaling: exact finite-D projection s_t* on Keys + MSE-optimal OLS on Values
  - 0-byte [0.25, 4.0]-clamped post-RoPE Cauchy-Schwarz preconditioning on QK-norm models

Evaluates 6 native-BF16 architectures (n=30 held-out 8K 6-domain docs each = 180 docs; 4/6 dense,
including TWO dense 8B models: Meta-Llama-3.1-8B-Instruct and Qwen3-8B), alongside fair post-RoPE
baselines (TQ-MSE+CS, equal-byte TQ+DC+CS, fair TQ-Prod, KIVI, KVQuant, PolarQuant, SKVQ, MXFP4,
NVFP4, FP8 sc, plus uniform LAG=0/NSINK=0 FP8/MXFP4/NVFP4 verification on Qwen2.5-1.5B) and
targeted theory ablations (Haar vs Hadamard, FP16 DC vs FP8 DC, V-OLS vs V-proj, K+V OLS, g_t gate,
and 1-bit spike-ratio probe).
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
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mkv_core as mkv

BLK, LAG, NSINK = 64, 64, 4
SCORE_LEN = 2048
_ORIG_SDPA = F.scaled_dot_product_attention
_HAAR_CACHE: Dict[Tuple[int, str, int], torch.Tensor] = {}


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


def get_vllm_haar_q(D: int, device: torch.device, seed: int = 1337) -> torch.Tensor:
    """Bit-identical frozen Haar-orthogonal Q in O(D) to vLLM format.build_rht_matrix."""
    key = (D, str(device), seed)
    if key not in _HAAR_CACHE:
        g = torch.Generator(device="cpu").manual_seed(seed + D)
        M = torch.randn((D, D), generator=g, dtype=torch.float64)
        Q, R = torch.linalg.qr(M)
        signs = torch.sign(torch.diag(R))
        signs[signs == 0] = 1.0
        Q = Q * signs.unsqueeze(0)
        _HAAR_CACHE[key] = Q.to(device=device, dtype=torch.float32).contiguous()
    return _HAAR_CACHE[key]


def _effective_rmsnorm_gain(norm_mod, D: int, device: torch.device) -> torch.Tensor:
    w = norm_mod.weight.detach().float().to(device)
    cls = type(norm_mod).__name__
    if "Qwen3_5" in cls or "Qwen3Next" in cls or "Gemma" in cls:
        return (1.0 + w).view(D)
    return w.view(D)


def _rope_pair_rms(g: torch.Tensor, rotary_dim: int) -> torch.Tensor:
    out = g.abs().clone()
    if rotary_dim > 0:
        half = rotary_dim // 2
        g0, g1 = g[:half], g[half:rotary_dim]
        bar = torch.sqrt(0.5 * (g0 * g0 + g1 * g1))
        out[:half] = bar
        out[half:rotary_dim] = bar
    return out


def _postrope_cs_precond(
    gk: torch.Tensor, gq: torch.Tensor, rotary_dim: int, clamp_max: float = 4.0
) -> Tuple[torch.Tensor, torch.Tensor]:
    bar_gk = _rope_pair_rms(gk, rotary_dim)
    bar_gq = _rope_pair_rms(gq, rotary_dim)
    ratio = torch.sqrt(bar_gk.clamp_min(1e-8) / bar_gq.clamp_min(1e-8))
    d = ratio.clamp(1.0 / clamp_max, clamp_max)
    d_inv = torch.where(bar_gk > 1e-8, 1.0 / d, torch.zeros_like(d))
    return d, d_inv


def quant_manifold_wire(
    x: torch.Tensor,
    bits: int = 2,
    blk: int = BLK,
    rot_type: str = "haar",
    dc_dtype: str = "fp16",
    scale_mode: str = "proj_exact",
    dc_gated: bool = True,
    seed: int = 1337,
) -> torch.Tensor:
    """Bit-exact vLLM v1 wire format: rotated FP16 (or FP8) DC, sign-bit gate, Haar/Had Q."""
    Hkv, T, D = x.shape
    xf, _ = mkv._pad_blk(x, blk)
    Tc = xf.shape[1]
    G = Tc // blk
    xg = xf.view(Hkv, G, blk, D)

    Q = get_vllm_haar_q(D, x.device, seed=seed) if rot_type == "haar" else mkv.hadamard(D, device=x.device, seed=seed).float()
    xr = xg @ Q  # rotate first (identical to vLLM triton_store & tail_ring)

    mask = torch.ones((1, G, blk, 1), dtype=torch.float32, device=x.device)
    mask[:, 0, :NSINK, :] = 0.0
    cnt = mask.sum(dim=2, keepdim=True).clamp_min(1.0)
    mu_rot = (xr * mask).sum(dim=2, keepdim=True) / cnt
    if dc_dtype == "fp16":
        mu_rot_q = mu_rot.clamp(-65504.0, 65504.0).to(torch.float16).float()
    elif dc_dtype == "fp8":
        mu_rot_q = mu_rot.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    else:
        mu_rot_q = mu_rot

    diff = xr - mu_rot_q
    if dc_gated:
        use_dc = diff.square().sum(dim=-1, keepdim=True) < xr.square().sum(dim=-1, keepdim=True)
        y = torch.where(use_dc, diff, xr)
        mu_add = torch.where(use_dc, mu_rot_q, torch.zeros_like(mu_rot_q))
    else:
        y = diff
        mu_add = mu_rot_q

    y_sq = y.square().sum(dim=-1, keepdim=True)
    rms = (y_sq / float(D) + 1e-12).sqrt()
    z = y / rms
    cb, thr = mkv.get_lm_cb(bits, x.device)
    q = cb[torch.bucketize(z.contiguous(), thr)]
    qy = (q * y).sum(dim=-1, keepdim=True)
    if scale_mode == "proj_exact":
        s_hat = torch.where(qy > 1e-12, y_sq / (qy + 1e-12), torch.zeros_like(y_sq))
    elif scale_mode == "ols":
        qq = q.square().sum(dim=-1, keepdim=True) + 1e-12
        s_hat = qy / qq
    else:
        raise ValueError(scale_mode)
    s_hat = s_hat.abs().clamp(0.0, 65504.0).to(torch.float16).float()
    y_hat = q * s_hat + mu_add
    out = y_hat @ Q.T
    return out.reshape(Hkv, Tc, D)[:, :T, :]


def quant_polarquant_2b(x: torch.Tensor, seed: int = 1337) -> torch.Tensor:
    """PolarQuant (Han et al., 2025) 2-bit recursive 2D polar quantization after Haar rotation.

    Rotates via Haar Q, recursively converts adjacent pairs (a, b) -> (r, theta) for log2(D) levels,
    quantizes level-0 angles in [-pi, pi] to 2-bit uniform bins and levels >=1 in [0, pi/2] to 2-bit
    uniform bins, keeping the final scalar L2 norm in FP16 (exact 2 bits/coord + 1 FP16 norm).
    """
    Hkv, T, D = x.shape
    Q = get_vllm_haar_q(D, x.device, seed=seed)
    y = x @ Q  # [Hkv, T, D]
    # Recursive polar forward pass
    n_levels = int(math.log2(D))
    q_angles = []
    cur = y
    for lv in range(n_levels):
        a = cur[..., 0::2]
        b = cur[..., 1::2]
        r = torch.sqrt(a * a + b * b + 1e-12)
        theta = torch.atan2(b, a)  # lv==0: [-pi, pi], lv>=1: [0, pi/2]
        if lv == 0:
            # 4 uniform centroids on [-pi, pi]
            step = 2.0 * math.pi / 4.0
            idx = torch.clamp(((theta + math.pi) / step).floor(), 0, 3)
            th_q = -math.pi + (idx + 0.5) * step
        else:
            # 4 uniform centroids on [0, pi/2]
            step = (0.5 * math.pi) / 4.0
            idx = torch.clamp((theta / step).floor(), 0, 3)
            th_q = (idx + 0.5) * step
        q_angles.append(th_q)
        cur = r
    # Final radius in FP16
    cur = cur.clamp(0.0, 65504.0).to(torch.float16).float()
    # Inverse polar reconstruction
    for lv in range(n_levels - 1, -1, -1):
        th_q = q_angles[lv]
        a_hat = cur * torch.cos(th_q)
        b_hat = cur * torch.sin(th_q)
        cur = torch.stack((a_hat, b_hat), dim=-1).reshape(Hkv, T, -1)
    return cur @ Q.T


def quant_skvq_2b(x: torch.Tensor, blk: int = BLK, grp: int = 64) -> torch.Tensor:
    """SKVQ (Duanmu et al., 2024) channel-reordered clipped 2-bit group quantization.

    Reorders channels by per-head std (grouping similar-scale channels together), applies
    per-group asymmetric 2-bit quantization with 99%-optimal clipping factor 0.90.
    """
    Hkv, T, D = x.shape
    # Channel permutation per head sorted by std (excluding sinks 0..3)
    s0 = min(NSINK, T - 1)
    ch_std = x[:, s0:, :].std(dim=1)  # [Hkv, D]
    perm = torch.argsort(ch_std, dim=-1)  # [Hkv, D]
    inv_perm = torch.argsort(perm, dim=-1)
    xp = torch.gather(x, dim=-1, index=perm.unsqueeze(1).expand(Hkv, T, D))
    # Per-token group-wise clipped 2-bit asymmetric quantization (matches SKVQ's grouped channel reorder)
    G = D // grp
    xg = xp.view(Hkv, T, G, grp)
    lo = xg.amin(dim=-1, keepdim=True)
    hi = xg.amax(dim=-1, keepdim=True)
    mid = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo) * 0.90
    lo_c = mid - half
    hi_c = mid + half
    sc = ((hi_c - lo_c) / 3.0).clamp_min(1e-8)
    q = torch.round(((xg - lo_c) / sc).clamp(0.0, 3.0)) * sc + lo_c
    q_flat = q.view(Hkv, T, D)
    return torch.gather(q_flat, dim=-1, index=inv_perm.unsqueeze(1).expand(Hkv, T, D))


def _sdpa_quant_stream(q, k_ex, v_ex, k_qu, v_qu, scale, lag=LAG, nsink=NSINK, blk=BLK, chunk=256):
    T = q.shape[-2]
    dev = q.device
    if lag == 0 and nsink == 0:
        # Uniform quantization (no BF16 sink/tail discontinuity)
        outs = []
        j_all = torch.arange(T, device=dev)[None]
        for s in range(0, T, chunk):
            e = min(s + chunk, T)
            i_c = torch.arange(s, e, device=dev)[:, None]
            vis = j_all <= i_c
            outs.append(_ORIG_SDPA(q[:, :, s:e], k_qu, v_qu, attn_mask=vis[None, None], scale=scale))
        return torch.cat(outs, dim=-2)
    K_cat = torch.cat((k_ex, k_qu), dim=2)
    V_cat = torch.cat((v_ex, v_qu), dim=2)
    j_all = torch.arange(T, device=dev)[None]
    outs = []
    for s in range(0, T, chunk):
        e = min(s + chunk, T)
        i_c = torch.arange(s, e, device=dev)[:, None]
        vis = j_all <= i_c
        qm = vis & (j_all < ((i_c + 1 - lag).clamp_min(0) // blk * blk)) & (j_all >= nsink)
        m = torch.cat((vis & ~qm, qm), dim=1)[None, None]
        outs.append(_ORIG_SDPA(q[:, :, s:e], K_cat, V_cat, attn_mask=m, scale=scale))
    return torch.cat(outs, dim=-2)


def _quant_pair_r6(k_in: torch.Tensor, v_in: torch.Tensor, arm: dict) -> Tuple[torch.Tensor, torch.Tensor]:
    # k_in, v_in: [1, T, Hkv, D] -> work in [Hkv, T, D] float32
    kx = k_in[0].float().transpose(0, 1).contiguous()
    vx = v_in[0].float().transpose(0, 1).contiguous()
    D = kx.shape[-1]
    mode = arm["mode"]
    kb = arm.get("k_bits", 2)
    vb = arm.get("v_bits", 2)

    if mode == "mkv_wire":
        rot = arm.get("rot_type", "haar")
        dc_dt = arm.get("dc_dtype", "fp16")
        k_sm = arm.get("k_scale", "proj_exact")
        v_sm = arm.get("v_scale", "ols")
        dc_g = arm.get("dc_gated", True)
        ky = quant_manifold_wire(kx, bits=kb, blk=BLK, rot_type=rot, dc_dtype=dc_dt, scale_mode=k_sm, dc_gated=dc_g)
        vy = quant_manifold_wire(vx, bits=vb, blk=BLK, rot_type=rot, dc_dtype=dc_dt, scale_mode=v_sm, dc_gated=dc_g)
    elif mode == "tq_mse_nc":
        ky = mkv.quant_turboquant_mse(kx, bits=kb, rot_type="haar", nc=True, use_beta_cb=True, block_center=False, exclude_sinks=True, blk=BLK)
        vy = mkv.quant_turboquant_mse(vx, bits=vb, rot_type="haar", nc=True, use_beta_cb=True, block_center=False, exclude_sinks=True, blk=BLK)
    elif mode == "tq_dc_uv":
        # Equal-byte Haar + FP16 DC + OLS (TurboQuant+DC ablation reference)
        ky = quant_manifold_wire(kx, bits=kb, blk=BLK, rot_type="haar", dc_dtype="fp16", scale_mode="ols", dc_gated=False)
        vy = quant_manifold_wire(vx, bits=vb, blk=BLK, rot_type="haar", dc_dtype="fp16", scale_mode="ols", dc_gated=False)
    elif mode == "tq_prod":
        ky = mkv.quant_turboquant_prod(kx, bits=kb, rot_type="haar", use_beta_cb=True, block_center=True, dc_gated=True, exclude_sinks=True, blk=BLK)
        vy = quant_manifold_wire(vx, bits=vb, blk=BLK, rot_type="haar", dc_dtype="fp16", scale_mode="ols", dc_gated=True)
    elif mode == "kivi":
        grp = min(64, D)
        ky = mkv.quant_kivi_k(kx, bits=kb, blk=64, exclude_sinks=True)
        vy = mkv.quant_kivi_v(vx, bits=vb, group=grp)
    elif mode == "kvquant":
        ky = mkv.quant_kvquant_k(kx, bits=kb, blk=BLK, exclude_sinks=True, outlier_frac=0.01)
        vy = mkv.quant_kvquant_v(vx, bits=vb, outlier_frac=0.01)
    elif mode == "polarquant":
        ky = quant_polarquant_2b(kx)
        vy = quant_polarquant_2b(vx)
    elif mode == "skvq":
        ky = quant_skvq_2b(kx, blk=BLK, grp=min(64, D))
        vy = quant_skvq_2b(vx, blk=BLK, grp=min(64, D))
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
    return ky.unsqueeze(0).to(k_in.dtype), vy.unsqueeze(0).to(v_in.dtype)


class WireEvalHook:
    def __init__(self, model, kind: str, device: torch.device):
        self.model = model
        self.kind = kind
        self.device = device
        self.arm: Optional[dict] = None
        self.probe_spikes: bool = False
        self.spike_ratios: List[float] = []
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
        print(f"[WireEvalHook:{kind}] hooked {len(self.layers_to_hook)} attention layers", flush=True)

    def _make_fwd(self, a, idx):
        orig_fwd = self._orig[idx]
        M = sys.modules[type(a).__module__]
        rope_fn = getattr(M, "apply_rotary_pos_emb", None)
        has_qk_norm = hasattr(a, "k_norm") and a.k_norm is not None
        has_gate_proj = hasattr(a, "gate_proj") and a.gate_proj is not None
        is_qwen35 = self.kind == "qwen35"
        D = getattr(a, "head_dim", a.config.hidden_size // a.config.num_attention_heads)
        gk_cached = _effective_rmsnorm_gain(a.k_norm, D, self.device) if has_qk_norm else None
        gq_cached = _effective_rmsnorm_gain(a.q_norm, D, self.device) if has_qk_norm else None

        def fwd(hidden_states, position_embeddings=None, attention_mask=None, past_key_values=None, **kw):
            if self.arm is None and not self.probe_spikes:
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

            if self.probe_spikes:
                # Measure 1-bit spike inflation ratio ||y||_2^2 / (||y||_1^2 / D) on post-RoPE CS residuals
                k_post = k_ex[0].float()  # [Hkv, T, D]
                if gk_cached is not None and gq_cached is not None:
                    _, d_k_inv = _postrope_cs_precond(gk_cached, gq_cached, rotary_dim, clamp_max=4.0)
                    k_post = k_post * d_k_inv.view(1, 1, D)
                Q = get_vllm_haar_q(D, self.device, seed=1337)
                kr = k_post[:, BLK : (T // BLK) * BLK, :] @ Q
                kr_g = kr.view(Hkv, -1, BLK, D)
                y = kr_g - kr_g.mean(dim=2, keepdim=True)
                l2_sq = y.square().sum(dim=-1)
                l1_sq = y.abs().sum(dim=-1).square().clamp_min(1e-12)
                ratio = (l2_sq / (l1_sq / float(D))).max().item()
                self.spike_ratios.append(float(ratio))
                return orig_fwd(
                    hidden_states, position_embeddings=position_embeddings,
                    attention_mask=attention_mask, past_key_values=past_key_values, **kw,
                )

            if self.arm.get("mode") == "exact_split":
                k_ex_r = k_ex.repeat_interleave(g, dim=1) if g > 1 else k_ex
                v_ex_r = v_ex.repeat_interleave(g, dim=1) if g > 1 else v_ex
                o = _sdpa_quant_stream(q_h, k_ex_r, v_ex_r, k_ex_r, v_ex_r, scale=scale)
            else:
                k_post = k_ex.transpose(1, 2)  # [1, T, Hkv, D]
                if self.arm.get("use_cs", False) and gk_cached is not None and gq_cached is not None:
                    d_q, d_k_inv = _postrope_cs_precond(gk_cached, gq_cached, rotary_dim, clamp_max=4.0)
                    k_in = (k_post.float() * d_k_inv.view(1, 1, 1, D)).to(k_post.dtype)
                    k_q_pre, v_q = _quant_pair_r6(k_in, v_in, self.arm)
                    k_q = (k_q_pre.float() * d_q.view(1, 1, 1, D)).to(k_ex.dtype)
                else:
                    k_q, v_q = _quant_pair_r6(k_post, v_in, self.arm)
                k_ex_r = k_ex.repeat_interleave(g, dim=1) if g > 1 else k_ex
                v_ex_r = v_ex.repeat_interleave(g, dim=1) if g > 1 else v_ex
                k_q_r = k_q.repeat_interleave(g, dim=1) if g > 1 else k_q
                v_q_r = v_q.repeat_interleave(g, dim=1) if g > 1 else v_q
                arm_lag = self.arm.get("lag", LAG)
                arm_sink = self.arm.get("nsink", NSINK)
                o = _sdpa_quant_stream(q_h, k_ex_r, v_ex_r, k_q_r, v_q_r, scale=scale, lag=arm_lag, nsink=arm_sink)

            if is_qwen35:
                o_t = o.transpose(1, 2).reshape(*input_shape, -1).contiguous() * gate_flat
            elif has_gate_proj:
                gate_full = torch.sigmoid(a.gate_proj(hidden_states))
                o_t = (o.transpose(1, 2) * gate_full.unsqueeze(-1)).reshape(1, T, Hq * D)
            else:
                o_t = o.transpose(1, 2).contiguous().view(1, T, Hq * D)
            return a.o_proj(o_t), None

        return fwd


def build_retokenized_pack(src_pack: str, src_tok_id: str, dst_tok_id: str, out_pack: str) -> str:
    if os.path.exists(out_pack):
        return out_pack
    print(f"[Pack] Building retokenized 8K pack {out_pack} from {src_pack}...", flush=True)
    pk = torch.load(src_pack, map_location="cpu", weights_only=False)
    src_tok = AutoTokenizer.from_pretrained(src_tok_id, trust_remote_code=True)
    dst_tok = AutoTokenizer.from_pretrained(dst_tok_id, trust_remote_code=True)
    new_docs = []
    domains = pk.get("eval_8k_domains", ["unknown"] * len(pk["eval_8k"]))
    # Decode all docs and re-encode; concatenate within same domain if slightly shorter than 8192
    texts = [src_tok.decode(d.tolist() if isinstance(d, torch.Tensor) else d, skip_special_tokens=True) for d in pk["eval_8k"]]
    by_dom: Dict[str, List[str]] = {}
    for txt, dm in zip(texts, domains):
        by_dom.setdefault(dm, []).append(txt)
    dom_pool = {dm: "\n\n".join(ts) for dm, ts in by_dom.items()}
    for i, (txt, dm) in enumerate(zip(texts, domains)):
        ids = dst_tok.encode(txt, add_special_tokens=False)
        if len(ids) < 8192:
            extra = dst_tok.encode(dom_pool[dm], add_special_tokens=False)
            while len(ids) < 8192:
                ids = ids + extra
        new_docs.append(torch.tensor(ids[:8192], dtype=torch.long))
    torch.save({"eval_8k": new_docs, "eval_8k_domains": list(domains)}, out_pack)
    print(f"[Pack] Saved {len(new_docs)} 8K docs -> {out_pack}", flush=True)
    return out_pack


def _wilcoxon_p(diffs: List[float]) -> float:
    nz = [d for d in diffs if abs(d) > 1e-12]
    n = len(nz)
    if n == 0:
        return 1.0
    order = sorted(range(n), key=lambda i: abs(nz[i]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs(nz[order[j + 1]]) - abs(nz[order[i]])) < 1e-12:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    w_pos = sum(r for d, r in zip(nz, ranks) if d > 0)
    w_neg = sum(r for d, r in zip(nz, ranks) if d < 0)
    w_min = min(w_pos, w_neg)
    if n <= 30:
        max_w = int(round(n * (n + 1) / 2))
        dp = [0] * (max_w + 1)
        dp[0] = 1
        for k in range(1, n + 1):
            for s in range(max_w, k - 1, -1):
                dp[s] += dp[s - k]
        w_int = int(math.floor(w_min + 1e-9))
        p_one = sum(dp[: w_int + 1]) / (2 ** n)
        return float(min(1.0, 2.0 * p_one))
    mu = n * (n + 1) / 4.0
    sd = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    z = (abs(w_pos - mu) - 0.5) / max(sd, 1e-12)
    return float(math.erfc(z / math.sqrt(2.0)))


def _paired_summary(a: List[float], b: List[float]) -> dict:
    diffs = [x - y for x, y in zip(a, b)]
    wins = sum(1 for d in diffs if d < 0)
    p = _wilcoxon_p(diffs)
    return {"mean_a": float(np.mean(a)), "mean_b": float(np.mean(b)), "ratio_b_over_a": float(np.mean(b) / max(np.mean(a), 1e-12)), "wins": wins, "n": len(a), "p_raw": p}


@torch.no_grad()
def run_eval(
    model_id: str,
    kind: str,
    pack_path: str,
    n_docs: int,
    device_str: str,
    out_path: str,
    include_ablations: bool = False,
    include_uniform_check: bool = False,
):
    apply_transformers_compat()
    device = torch.device(device_str)
    print(f"\n[Round6-Wire] {model_id} (kind={kind}, n_docs={n_docs}, B={BLK}, LAG={LAG}) on {device_str}...", flush=True)
    t0 = time.time()
    if kind == "qwen35":
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16, trust_remote_code=True).to(device).eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, trust_remote_code=True).to(device).eval()

    pk = torch.load(pack_path, map_location="cpu", weights_only=False)
    docs = pk["eval_8k"]
    domains = pk.get("eval_8k_domains", ["unknown"] * len(docs))
    if n_docs < len(docs):
        by_dom: Dict[str, List[int]] = {}
        for i, dm in enumerate(domains):
            by_dom.setdefault(dm, []).append(i)
        per_dom = n_docs // len(by_dom)
        idxs = []
        for dm in sorted(by_dom.keys()):
            idxs.extend(by_dom[dm][:per_dom])
        docs = [docs[i] for i in idxs]
    print(f"[Loaded] in {time.time()-t0:.1f}s, evaluating {len(docs)} 8K docs", flush=True)

    hook = WireEvalHook(model, kind, device)

    # All primary arms run the BIT-EXACT deployed vLLM v1 wire format (B=64, LAG=64, FP16 DC, Haar Q, K-s_t* + V-OLS)
    arms: Dict[str, dict] = {
        "mkv_2b":          dict(mode="mkv_wire", k_bits=2, v_bits=2, rot_type="haar", dc_dtype="fp16", k_scale="proj_exact", v_scale="ols", use_cs=True, dc_gated=True),
        "mkv_3b":          dict(mode="mkv_wire", k_bits=3, v_bits=3, rot_type="haar", dc_dtype="fp16", k_scale="proj_exact", v_scale="ols", use_cs=True, dc_gated=True),
        "mkv_4b":          dict(mode="mkv_wire", k_bits=4, v_bits=4, rot_type="haar", dc_dtype="fp16", k_scale="proj_exact", v_scale="ols", use_cs=True, dc_gated=True),
        "mkv_5b":          dict(mode="mkv_wire", k_bits=5, v_bits=5, rot_type="haar", dc_dtype="fp16", k_scale="proj_exact", v_scale="ols", use_cs=True, dc_gated=True),
        # Fair post-RoPE baselines at identical B=64, LAG=64
        "tq_mse_2b_cs":    dict(mode="tq_mse_nc", k_bits=2, v_bits=2, use_cs=True),
        "tq_dc_uv_2b_cs":  dict(mode="tq_dc_uv",  k_bits=2, v_bits=2, use_cs=True),
        "tq_prod_2b_fair": dict(mode="tq_prod",   k_bits=2, v_bits=2, use_cs=True),
        "kivi_2b":         dict(mode="kivi",      k_bits=2, v_bits=2, use_cs=False),
        "kvquant_2b":      dict(mode="kvquant",   k_bits=2, v_bits=2, use_cs=False),
        "polarquant_2b":   dict(mode="polarquant", k_bits=2, v_bits=2, use_cs=True),
        "skvq_2b":         dict(mode="skvq",      k_bits=2, v_bits=2, use_cs=False),
        "mxfp4":           dict(mode="mxfp4",     use_cs=False),
        "nvfp4":           dict(mode="nvfp4",     use_cs=False),
        "fp8_sc":          dict(mode="fp8_sc",    use_cs=False),
    }
    if include_uniform_check:
        arms.update({
            "fp8_uniform_lag0":   dict(mode="fp8_sc", use_cs=False, lag=0, nsink=0),
            "mxfp4_uniform_lag0": dict(mode="mxfp4",  use_cs=False, lag=0, nsink=0),
            "nvfp4_uniform_lag0": dict(mode="nvfp4",  use_cs=False, lag=0, nsink=0),
        })
    if include_ablations:
        arms.update({
            "abl_hadamard_2b": dict(mode="mkv_wire", k_bits=2, v_bits=2, rot_type="hadamard", dc_dtype="fp16", k_scale="proj_exact", v_scale="ols", use_cs=True, dc_gated=True),
            "abl_fp8dc_2b":    dict(mode="mkv_wire", k_bits=2, v_bits=2, rot_type="haar",     dc_dtype="fp8",  k_scale="proj_exact", v_scale="ols", use_cs=True, dc_gated=True),
            "abl_vproj_2b":    dict(mode="mkv_wire", k_bits=2, v_bits=2, rot_type="haar",     dc_dtype="fp16", k_scale="proj_exact", v_scale="proj_exact", use_cs=True, dc_gated=True),
            "abl_kvols_2b":    dict(mode="mkv_wire", k_bits=2, v_bits=2, rot_type="haar",     dc_dtype="fp16", k_scale="ols",        v_scale="ols", use_cs=True, dc_gated=True),
            "abl_nogate_2b":   dict(mode="mkv_wire", k_bits=2, v_bits=2, rot_type="haar",     dc_dtype="fp16", k_scale="proj_exact", v_scale="ols", use_cs=True, dc_gated=False),
            "abl_1b_ols":      dict(mode="mkv_wire", k_bits=1, v_bits=1, rot_type="haar",     dc_dtype="fp16", k_scale="ols",        v_scale="ols", use_cs=True, dc_gated=True),
            "abl_1b_proj":     dict(mode="mkv_wire", k_bits=1, v_bits=1, rot_type="haar",     dc_dtype="fp16", k_scale="proj_exact", v_scale="ols", use_cs=True, dc_gated=True),
        })

    per_doc: Dict[str, Dict[str, List[float]]] = {a: {"kl": [], "dce": [], "top1": []} for a in arms}
    spike_summary = {}

    for di, d_ids in enumerate(docs):
        t_doc = time.time()
        ids = (d_ids if isinstance(d_ids, torch.Tensor) else torch.tensor(d_ids, dtype=torch.long)).to(device)
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        T = ids.shape[1]
        s0 = T - SCORE_LEN
        targets = ids[0, s0:]

        # Probe 1-bit spike ratio on doc 0 if ablations requested
        if include_ablations and di == 0:
            hook.arm = None
            hook.probe_spikes = True
            hook.spike_ratios = []
            _ = model(ids, use_cache=False)
            hook.probe_spikes = False
            spike_summary = {
                "max_1b_spike_ratio": round(float(max(hook.spike_ratios)), 2),
                "mean_layer_max_1b_spike_ratio": round(float(np.mean(hook.spike_ratios)), 2),
                "n_layers": len(hook.spike_ratios),
            }
            print(f"  [SpikeProbe] 1-bit max ||y||_2^2 / (||y||_1^2/D) = {spike_summary}", flush=True)

        # Reference BF16 exact split forward
        hook.arm = {"mode": "exact_split"}
        ref_logits = model(ids, use_cache=False).logits[0, s0 - 1 : T - 1].float()
        ref_logp = F.log_softmax(ref_logits, dim=-1)
        ref_p = ref_logp.exp()
        ref_ce = F.cross_entropy(ref_logits, targets).item()
        ref_top1 = ref_logits.argmax(dim=-1)

        for name, spec in arms.items():
            hook.arm = spec
            q_logits = model(ids, use_cache=False).logits[0, s0 - 1 : T - 1].float()
            q_logp = F.log_softmax(q_logits, dim=-1)
            kl = float((ref_p * (ref_logp - q_logp)).sum(dim=-1).mean().item())
            ce = float(F.cross_entropy(q_logits, targets).item())
            top1 = float((q_logits.argmax(dim=-1) == ref_top1).float().mean().item() * 100.0)
            per_doc[name]["kl"].append(kl)
            per_doc[name]["dce"].append(ce - ref_ce)
            per_doc[name]["top1"].append(top1)

        if (di + 1) % 5 == 0 or di == 0 or (di + 1) == len(docs):
            print(
                f"  doc {di+1:2d}/{len(docs)} ({time.time()-t_doc:.1f}s) | "
                f"2b={np.mean(per_doc['mkv_2b']['kl']):.5f} "
                f"TQ+DC={np.mean(per_doc['tq_dc_uv_2b_cs']['kl']):.5f} "
                f"KVQ={np.mean(per_doc['kvquant_2b']['kl']):.5f} "
                f"KIVI={np.mean(per_doc['kivi_2b']['kl']):.5f} "
                f"Polar={np.mean(per_doc['polarquant_2b']['kl']):.5f} "
                f"4b={np.mean(per_doc['mkv_4b']['kl']):.5f}",
                flush=True,
            )

    def _boot_ci(vals, n_boot=4000, seed=0):
        arr = np.asarray(vals, dtype=np.float64)
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
        means = arr[idx].mean(axis=1)
        return [float(np.mean(arr)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]

    summary = {}
    for name, d in per_doc.items():
        kls = d["kl"]
        summary[name] = {
            "mean_kl": round(float(np.mean(kls)), 6),
            "median_kl": round(float(np.median(kls)), 6),
            "ci95_kl": [round(float(x), 6) for x in _boot_ci(kls)],
            "mean_dce": round(float(np.mean(d["dce"])), 6),
            "mean_top1": round(float(np.mean(d["top1"])), 3),
        }

    # Pre-specified Holm family vs 2b baselines
    comp_names = ["tq_mse_2b_cs", "tq_dc_uv_2b_cs", "tq_prod_2b_fair", "kivi_2b", "kvquant_2b", "polarquant_2b", "skvq_2b"]
    paired = {c: _paired_summary(per_doc["mkv_2b"]["kl"], per_doc[c]["kl"]) for c in comp_names}
    p_holm = mkv.holm_bonferroni([paired[c]["p_raw"] for c in comp_names])
    for c, ph in zip(comp_names, p_holm):
        paired[c]["p_holm"] = ph

    # 4b vs MXFP4 / NVFP4
    paired["mkv4b_vs_mxfp4"] = _paired_summary(per_doc["mkv_4b"]["kl"], per_doc["mxfp4"]["kl"])
    paired["mkv4b_vs_nvfp4"] = _paired_summary(per_doc["mkv_4b"]["kl"], per_doc["nvfp4"]["kl"])
    if include_ablations:
        for ab in ["abl_hadamard_2b", "abl_fp8dc_2b", "abl_vproj_2b", "abl_kvols_2b", "abl_nogate_2b"]:
            paired[f"mkv2b_vs_{ab}"] = _paired_summary(per_doc["mkv_2b"]["kl"], per_doc[ab]["kl"])

    res = {
        "model": model_id,
        "kind": kind,
        "wire_format": {"blk": BLK, "lag": LAG, "nsink": NSINK, "dc_dtype": "fp16", "rot_type": "haar", "k_scale": "proj_exact", "v_scale": "ols"},
        "n_docs": len(docs),
        "summary": summary,
        "paired": paired,
        "spike_probe": spike_summary,
        "per_doc_kl": {k: [round(x, 6) for x in v["kl"]] for k, v in per_doc.items()},
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"[Saved] {out_path}", flush=True)
    del model
    if device_str == "xpu":
        torch.xpu.empty_cache()
    else:
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--kind", required=True, choices=["dense", "lfm3", "qwen35", "aion"])
    ap.add_argument("--pack", required=True)
    ap.add_argument("--retok-from-tok", default="")
    ap.add_argument("--retok-out-pack", default="")
    ap.add_argument("--n-docs", type=int, default=30)
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ablations", action="store_true")
    ap.add_argument("--uniform-check", action="store_true")
    args = ap.parse_args()

    pack = args.pack
    if args.retok_from_tok and args.retok_out_pack:
        pack = build_retokenized_pack(args.pack, args.retok_from_tok, args.model, args.retok_out_pack)
    run_eval(
        args.model, args.kind, pack, args.n_docs, args.device, args.out,
        include_ablations=args.ablations, include_uniform_check=args.uniform_check,
    )


if __name__ == "__main__":
    main()
