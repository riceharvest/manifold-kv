#!/usr/bin/env python3
"""Unified Table 1 evaluation for the single frozen ManifoldKV algorithm:
  - Exact finite-D projection scale s_t* = ||y_t||_2^2 / <q_t, y_t>
  - Single frozen orthogonal RHT rotation Q = diag(xi) H_D (NO per-token dithering)
  - Per-block FP8 DC centering with 0-byte sign-bit gate g_t (excluding sinks 0..3)
  - RoPE-invariant Cauchy-Schwarz channel preconditioning (both pre-RoPE and fused post-RoPE)
  - Exact BF16 sinks (positions 0..3), streaming flush (B=256, LAG=128)
  - Paired Wilcoxon signed-rank tests with Holm-Bonferroni family-wise correction.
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
    """Architecture-agnostic RMSNorm channel gain (handles both `w` and `1 + w` norms)."""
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
    """Exact post-RoPE CS preconditioner matching vLLM's compute_postrope_cs_precond."""
    bar_gk = _rope_pair_rms(gk, rotary_dim)
    bar_gq = _rope_pair_rms(gq, rotary_dim)
    ratio = torch.sqrt(bar_gk.clamp_min(1e-6) / bar_gq.clamp_min(1e-6))
    d = ratio.clamp(1.0 / clamp_max, clamp_max)
    d_inv = torch.where(bar_gk > 1e-8, 1.0 / d, torch.zeros_like(d))
    return d, d_inv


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
    k_raw: torch.Tensor,     # [1, T, Hkv, D] pre-norm
    k_normed: torch.Tensor,  # [1, T, Hkv, D] post-norm (or post-RoPE)
    v_in: torch.Tensor,      # [1, T, Hkv, D]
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
        ky = mkv.quant_manifold(
            kx, bits=k_bits, blk=BLK, block_center=True, dc_gated=True,
            drop_mu=True, scale_mode=arm.get("scale_mode", "proj_exact"),
            fp16_scales=True, had_seed=1337, rot_type="hadamard",
            per_token_dither=False,
        )
        vy = mkv.quant_manifold(
            vx, bits=v_bits, blk=BLK, block_center=True, dc_gated=True,
            drop_mu=True, scale_mode=arm.get("scale_mode", "proj_exact"),
            fp16_scales=True, had_seed=1337, rot_type="hadamard",
            per_token_dither=False,
        )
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
        bc = arm.get("bc", False)
        ky = mkv.quant_turboquant_prod(
            kx, bits=k_bits, rot_type="haar", use_beta_cb=True,
            block_center=bc, dc_gated=arm.get("dc_gated", False),
            exclude_sinks=True, blk=BLK,
        )
        if arm.get("v_match_mkv", False):
            vy = mkv.quant_manifold(
                vx, bits=v_bits, blk=BLK, block_center=True, dc_gated=True,
                drop_mu=True, scale_mode="proj_exact", fp16_scales=True,
                per_token_dither=False,
            )
        else:
            vy = mkv.quant_turboquant_mse(
                vx, bits=v_bits, rot_type="haar", nc=True, use_beta_cb=True,
                block_center=bc, exclude_sinks=True, blk=BLK,
            )
    elif mode == "mxfp4":
        ky = mkv.quant_mxfp4_kv(kx, block_size=32)
        vy = mkv.quant_mxfp4_kv(vx, block_size=32)
    elif mode == "nvfp4":
        ky = mkv.quant_nvfp4_kv(kx, block_size=16)
        vy = mkv.quant_nvfp4_kv(vx, block_size=16)
    elif mode == "fp8_sc":
        ky = mkv.quant_fp8_scaled_kv(kx)
        vy = mkv.quant_fp8_scaled_kv(vx)
    elif mode == "int8":
        ky = mkv.quant_int8_kv(kx)
        vy = mkv.quant_int8_kv(vx)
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
        self.drop256 = False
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
        print(f"[UnifiedEvalHook:{kind}] hooked {len(self.layers_to_hook)} layers: {self.layers_to_hook}", flush=True)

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
            if self.arm is None and not self.drop256:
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
def run_eval(model_id: str, kind: str, pack_path: str, n_docs: int, device_str: str, out_path: str):
    apply_transformers_compat()
    device = torch.device(device_str)
    print(f"\n[Load] {model_id} (kind={kind}) on {device_str} (n_docs={n_docs})...", flush=True)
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

    arms: Dict[str, dict] = {
        "mkv_2b2b":               dict(mode="manifold", k_bits=2, v_bits=2, scale_mode="proj_exact", use_cs=True),
        "mkv_2b2b_postrope":      dict(mode="manifold", k_bits=2, v_bits=2, scale_mode="proj_exact", use_cs=True, post_rope=True),
        "mkv_3b2b":               dict(mode="manifold", k_bits=3, v_bits=2, scale_mode="proj_exact", use_cs=True),
        "mkv_3b3b":               dict(mode="manifold", k_bits=3, v_bits=3, scale_mode="proj_exact", use_cs=True),
        "mkv_4b4b":               dict(mode="manifold", k_bits=4, v_bits=4, scale_mode="proj_exact", use_cs=True),
        "mkv_4b4b_postrope":      dict(mode="manifold", k_bits=4, v_bits=4, scale_mode="proj_exact", use_cs=True, post_rope=True),
        "mkv_5b5b":               dict(mode="manifold", k_bits=5, v_bits=5, scale_mode="proj_exact", use_cs=True),
        "tq_mse_nc_2b2b":         dict(mode="tq_mse_nc", k_bits=2, v_bits=2, use_cs=False),
        "tq_dc_uv_2b2b":          dict(mode="tq_dc_uv", k_bits=2, v_bits=2, use_cs=False),
        "tq_prod_2b2b_uncentered":dict(mode="tq_prod", k_bits=2, v_bits=2, bc=False, dc_gated=False, use_cs=False, v_match_mkv=False),
        "tq_prod_2b2b_fair":      dict(mode="tq_prod", k_bits=2, v_bits=2, bc=True, dc_gated=True, use_cs=True, v_match_mkv=True),
        "tq_mse_nc_3b3b":         dict(mode="tq_mse_nc", k_bits=3, v_bits=3, use_cs=False),
        "mxfp4_4p25b":            dict(mode="mxfp4", use_cs=False),
        "nvfp4_4p5b":             dict(mode="nvfp4", use_cs=False),
        "fp8_sc":                 dict(mode="fp8_sc", use_cs=False),
        "int8":                   dict(mode="int8", use_cs=False),
    }

    arm_doc_kl: Dict[str, List[float]] = {k: [] for k in arms}
    arm_doc_dce: Dict[str, List[float]] = {k: [] for k in arms}
    arm_q_dkce_num: Dict[str, float] = {k: 0.0 for k in arms}
    drop_dkce_num = 0.0
    total_keys = 0

    for i, tok_ids in enumerate(docs):
        td = time.time()
        t = torch.as_tensor(tok_ids, dtype=torch.long)
        x = (t.unsqueeze(0) if t.dim() == 1 else t).to(device)
        T = x.shape[1]
        s0 = T - SCORE_LEN - 1
        targets = x[0, s0 + 1 : T]

        if i == 0:
            hook.arm = None
            hook.drop256 = False
            logits_orig = model(x, use_cache=False).logits[0, s0 : T - 1].float()
            lp_orig = F.log_softmax(logits_orig, dim=-1)
            p_orig = lp_orig.exp()
            del logits_orig

        # Exact stock reference through the same masked streaming SDPA kernel (eliminates Flash-vs-Math BF16 floor)
        hook.arm = {"mode": "exact_split"}
        hook.drop256 = False
        logits = model(x, use_cache=False).logits[0, s0 : T - 1].float()
        lp = F.log_softmax(logits, dim=-1)
        p = lp.exp()
        nll_s = -lp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        del logits

        if i == 0:
            ref_kl = (p_orig * (lp_orig - lp)).sum(dim=-1).mean().item()
            del lp_orig, p_orig
            print(f"[Sanity] ref_exact_split vs orig_fwd Doc 0 KL = {ref_kl:.3e}", flush=True)
            assert ref_kl < 5e-3, f"Hook mismatch! ref_exact_split KL={ref_kl}"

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
            f"[Doc {i+1:02d}/{len(docs)} ({sel_domains[i]:12s})] {time.time()-td:.1f}s | "
            f"2b={arm_doc_kl['mkv_2b2b'][-1]:.5f} post2b={arm_doc_kl['mkv_2b2b_postrope'][-1]:.5f} "
            f"tq_dc={arm_doc_kl['tq_dc_uv_2b2b'][-1]:.5f} 4b={arm_doc_kl['mkv_4b4b'][-1]:.5f} "
            f"fp8={arm_doc_kl['fp8_sc'][-1]:.5f} 5b={arm_doc_kl['mkv_5b5b'][-1]:.5f}",
            flush=True,
        )

    # Pure-NumPy paired Wilcoxon signed-rank + bootstrap CI + Holm-Bonferroni (no scipy needed)
    def _wilcoxon_p(diffs_arr: np.ndarray) -> float:
        nz = diffs_arr[np.abs(diffs_arr) > 1e-12]
        n = len(nz)
        if n == 0:
            return 1.0
        order = np.argsort(np.abs(nz))
        ranks = np.arange(1, n + 1, dtype=np.float64)
        w_plus = float(ranks[nz[order] > 0].sum())
        w_minus = float(ranks[nz[order] < 0].sum())
        w = min(w_plus, w_minus)
        if n <= 20:
            # Exact DP for distribution of sum of subset of {1..n}
            max_s = n * (n + 1) // 2
            dp = np.zeros(max_s + 1, dtype=np.int64)
            dp[0] = 1
            for r in range(1, n + 1):
                dp[r:] += dp[:-r]
            tail = int(dp[: int(round(w)) + 1].sum())
            return float(min(1.0, 2.0 * tail / (1 << n)))
        mu = n * (n + 1) / 4.0
        sd = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
        z = (abs(w - mu) - 0.5) / max(sd, 1e-12)
        return float(min(1.0, math.erfc(max(z, 0.0) / math.sqrt(2.0))))

    def _boot_ci(vals: List[float], n_boot: int = 10000, seed: int = 0) -> Tuple[float, float, float]:
        arr = np.asarray(vals, dtype=np.float64)
        mean = float(arr.mean())
        if len(arr) < 2:
            return mean, mean, mean
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
        means = arr[idx].mean(axis=1)
        lo, hi = np.percentile(means, [2.5, 97.5])
        return mean, float(lo), float(hi)

    comparisons = [
        ("mkv_2b2b", "tq_mse_nc_2b2b"),
        ("mkv_2b2b", "tq_dc_uv_2b2b"),
        ("mkv_2b2b", "tq_prod_2b2b_uncentered"),
        ("mkv_2b2b", "tq_prod_2b2b_fair"),
        ("mkv_2b2b_postrope", "tq_mse_nc_2b2b"),
        ("mkv_3b3b", "tq_mse_nc_3b3b"),
        ("mkv_4b4b", "mxfp4_4p25b"),
        ("mkv_4b4b", "nvfp4_4p5b"),
        ("mkv_5b5b", "fp8_sc"),
    ]
    raw_tests = {}
    p_list = []
    for a_name, b_name in comparisons:
        a_arr = np.asarray(arm_doc_kl[a_name], dtype=np.float64)
        b_arr = np.asarray(arm_doc_kl[b_name], dtype=np.float64)
        diff = a_arr - b_arr
        wins = int((diff < 0).sum())
        wp = _wilcoxon_p(diff)
        m_d, lo_d, hi_d = _boot_ci(diff.tolist())
        raw_tests[f"{a_name}_vs_{b_name}"] = {
            "n": int(len(diff)),
            "wins": wins,
            "mean_diff": m_d,
            "diff_ci95": [lo_d, hi_d],
            "wilcoxon_p": wp,
        }
        p_list.append(wp)
    adj_p = mkv.holm_bonferroni(p_list)
    for (a_name, b_name), pa in zip(comparisons, adj_p):
        raw_tests[f"{a_name}_vs_{b_name}"]["holm_p"] = float(pa)

    results = {
        "model": model_id,
        "kind": kind,
        "algorithm": "unified_proj_exact_fixed_xi_gated_dc_cs",
        "n_docs": len(docs),
        "domains": sel_domains,
        "total_keys": total_keys,
        "arms": {},
        "paired_tests": raw_tests,
    }
    print("\n=== UNIFIED TABLE 1 SUMMARY ===", flush=True)
    for name in arms:
        kls = arm_doc_kl[name]
        dces = arm_doc_dce[name]
        mean_kl, lo_kl, hi_kl = _boot_ci(kls)
        mean_dce = float(np.mean(dces))
        med_kl = float(np.median(kls))
        krec = 100.0 * (1.0 - arm_q_dkce_num[name] / max(1e-12, drop_dkce_num))
        results["arms"][name] = {
            "mean_kl": float(mean_kl),
            "median_kl": med_kl,
            "kl_bca_ci": [float(lo_kl), float(hi_kl)],
            "mean_dce": mean_dce,
            "keyrec_pct": float(krec),
            "doc_kl": kls,
            "doc_dce": dces,
        }
        print(f"  {name:26s} KL={mean_kl:.5f} (med={med_kl:.5f}) dCE={mean_dce:+.5f} KeyRec={krec:6.2f}%", flush=True)
    print("\n=== PAIRED WILCOXON + HOLM-BONFERRONI ===", flush=True)
    for k, v in raw_tests.items():
        print(f"  {k:44s} wins={v['wins']}/{v['n']} p={v['wilcoxon_p']:.4g} holm_p={v['holm_p']:.4g}", flush=True)

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[Saved] {out_path}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--kind", choices=["lfm3", "aion", "qwen35", "qwen3"], required=True)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--n-docs", type=int, default=18)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    run_eval(args.model, args.kind, args.pack, args.n_docs, args.device, args.out)
