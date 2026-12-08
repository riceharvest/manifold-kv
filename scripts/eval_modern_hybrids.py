#!/usr/bin/env python3
"""Paper-grade evaluation suite for 2026 frontier hybrid architectures:
  - Qwen/Qwen3.5-4B (24 Gated DeltaNet + 8 QK-norm global layers, Hkv=4, head_dim=256, output gate)
  - google/gemma-4-E4B-it (35 SWA + 7 global layers w/ KV sharing, Hkv=2, global_head_dim=512, BOTH QK-norm AND v_norm!)

Tests ManifoldKV generalization across head dimensions D in {256, 512}, DeltaNet & KV-sharing hybrids,
and simultaneous QK-norm + v_norm geometry, with unified eval_tail=2048, key_drop_w=256,
unified gated ||W_o o_far|| + disjoint calib LOH-1 KL profiling, and upstream-faithful baselines."""
import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/content")
import mkv_core as mkv

BLK, LAG, NSINK = 256, 128, 4
_ORIG_SDPA = F.scaled_dot_product_attention


def _sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, chunk=512, **kw):
    Tq = q.shape[-2]
    if Tq <= chunk:
        return _ORIG_SDPA(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, **kw)
    outs = []
    Tk = k.shape[-2]
    for s in range(0, Tq, chunk):
        e = min(s + chunk, Tq)
        if is_causal and attn_mask is None:
            i = torch.arange(s, e, device=q.device)[:, None] + (Tk - Tq)
            m = (torch.arange(Tk, device=q.device)[None] <= i)[None, None]
            o = _ORIG_SDPA(q[..., s:e, :], k, v, attn_mask=m, dropout_p=dropout_p, is_causal=False, scale=scale, **kw)
        else:
            m = attn_mask[..., s:e, :] if (attn_mask is not None and attn_mask.dim() >= 2 and attn_mask.shape[-2] == Tq) else attn_mask
            o = _ORIG_SDPA(q[..., s:e, :], k, v, attn_mask=m, dropout_p=dropout_p, is_causal=False, scale=scale, **kw)
        outs.append(o)
    return torch.cat(outs, dim=-2)


def get_text_backbone_and_head(model):
    """Handle both CausalLM (model.model) and Multimodal/ConditionalGeneration (model.model.language_model)."""
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        lm = model.model.language_model
    elif hasattr(model, "language_model"):
        lm = model.language_model
    else:
        lm = model.model
    lm_head = model.lm_head
    return lm, lm_head


class ModernHybridHook:
    """Hooks all unshared full-attention layers in Qwen3.5 or Gemma-4."""

    def __init__(self, model, arch: str):
        self.model = model
        self.lm, self.lm_head = get_text_backbone_and_head(model)
        self.arch = arch  # "qwen35" or "gemma4"
        self.cfg = None
        self.profile_ws: Optional[Tuple[int, ...]] = None
        self.head_scores_proj: Dict[Tuple[int, int, int], List[float]] = {}
        self.head_scores_raw: Dict[Tuple[int, int, int], List[float]] = {}
        self._orig = {}
        self._masks = {}
        self.global_layers: List[int] = []
        self.shared_global_layers: List[int] = []
        self.Hkv = None
        self.D = None

        for idx, layer in enumerate(self.lm.layers):
            a = getattr(layer, "self_attn", None)
            if a is None:
                continue
            lt = getattr(layer, "layer_type", getattr(a, "layer_type", "full_attention"))
            if lt != "full_attention":
                continue
            if getattr(a, "is_kv_shared_layer", False):
                self.shared_global_layers.append(idx)
                # Also hook shared layers so they attend over the quantized shared KV!
                self._orig[idx] = a.forward
                a.forward = self._make_gemma4_shared_fwd(a, idx)
                continue
            self.global_layers.append(idx)
            self.D = a.head_dim
            self.Hkv = a.k_proj.out_features // self.D
            self._orig[idx] = a.forward
            if arch == "qwen35":
                a.forward = self._make_qwen35_fwd(a, idx)
            elif arch == "gemma4":
                a.forward = self._make_gemma4_fwd(a, idx)
            elif arch == "aion":
                a.forward = self._make_aion_fwd(a, idx)
            else:
                raise ValueError(arch)
        self._shared_kv_quant: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]] = {}
        print(f"[ModernHybridHook:{arch}] global_kv_layers={self.global_layers} (shared={self.shared_global_layers}), Hkv={self.Hkv}, D={self.D}", flush=True)

    def _get_mask(self, T, kind, device, win_sz=1024, exact_sinks=True):
        key = (T, kind, win_sz, exact_sinks, str(device))
        if key not in self._masks:
            if len(self._masks) > 8:
                self._masks.clear()
            i = torch.arange(T, device=device)[:, None]
            j = torch.arange(T, device=device)[None]
            d = i - j
            vis = d >= 0
            if kind == "win":
                m = (vis & ((d < win_sz) | (j < NSINK)))[None, None]
            elif kind == "quant":
                q = vis & (j < (i + 1 - LAG).clamp_min(0) // BLK * BLK)
                if exact_sinks:
                    q = q & (j >= NSINK)
                m = torch.cat((vis & ~q, q), 1)[None, None]
            else:
                raise ValueError(kind)
            self._masks[key] = m
        return self._masks[key]

    def _quant_k(self, a, k_raw, kp, sp):
        method = sp["method"]
        if method == "exact_split":
            return kp
        k_bits = sp.get("k_bits", 2)
        k_space = sp.get("k_space", "unit_rms" if method == "manifold" else "postkn")
        if k_space == "unit_rms":
            krf = k_raw[0].float()
            eps = getattr(a.k_norm, "eps", getattr(a.k_norm, "variance_epsilon", 1e-6))
            kx = (krf * torch.rsqrt(krf.pow(2).mean(-1, keepdim=True) + eps)).transpose(0, 1)  # [Hkv, T, D]
        else:
            kx = kp[0].float().transpose(0, 1)

        if method == "int8":
            ky = mkv.quant_int8_kv(kx)
        elif method == "fp8":
            ky = mkv.quant_fp8_kv(kx)
        elif method == "kivi":
            ky = mkv.quant_kivi_k(kx, bits=k_bits, blk=sp.get("k_blk", BLK), exclude_sinks=sp.get("exclude_sinks", True))
        elif method == "kvquant":
            ky = mkv.quant_kvquant_k(kx, bits=k_bits, blk=BLK, exclude_sinks=sp.get("exclude_sinks", True), outlier_frac=sp.get("outlier_frac", 0.01))
        elif method == "tq_mse":
            ky = mkv.quant_turboquant_mse(
                kx, bits=k_bits, rot_type=sp.get("rot_type", "haar"), seed=sp.get("seed", 1337),
                nc=sp.get("nc", False), use_beta_cb=sp.get("use_beta_cb", True),
                block_center=sp.get("bc", False), exclude_sinks=sp.get("exclude_sinks", True),
            )
        elif method == "tq_outlier":
            ky = mkv.quant_turboquant_outlier(
                kx, base_bits=k_bits, n_outlier=sp.get("n_outlier", self.D // 4), blk=BLK,
                rot_type=sp.get("rot_type", "haar"), seed=sp.get("seed", 1337),
                nc=sp.get("nc", True), use_beta_cb=sp.get("use_beta_cb", True),
                exclude_sinks=sp.get("exclude_sinks", True),
            )
        elif method == "manifold":
            ky = mkv.quant_manifold(
                kx, bits=k_bits, blk=BLK,
                block_center=sp.get("bc", True),
                scale_mode=sp.get("k_scale_mode", "ols"),
                stored_knorm=sp.get("stored_knorm", None),
                exclude_sinks=sp.get("exclude_sinks", True),
                had_seed=sp.get("seed", 1337),
                rot_type=sp.get("rot_type", "hadamard"),
            )
        else:
            raise ValueError(method)

        ky = ky.transpose(0, 1).to(kp.dtype)[None]
        return a.k_norm(ky) if k_space == "unit_rms" else ky

    def _quant_v(self, a, v_post, sp):
        method = sp["method"]
        if method == "exact_split":
            return v_post
        v_bits = sp.get("v_bits", 2)
        vx = v_post[0].float().transpose(0, 1)  # [Hkv, T, D]
        has_vnorm = (self.arch == "gemma4") and hasattr(a, "v_norm") and (a.v_norm is not None)
        if method == "int8":
            vy = mkv.quant_int8_kv(vx)
        elif method == "fp8":
            vy = mkv.quant_fp8_kv(vx)
        elif method == "kivi":
            vy = mkv.quant_kivi_v(vx, bits=v_bits, group=sp.get("v_group", self.D))
        elif method == "kvquant":
            vy = mkv.quant_kvquant_v(vx, bits=v_bits, outlier_frac=sp.get("outlier_frac", 0.01))
        elif method == "tq_mse":
            vy = mkv.quant_turboquant_mse(
                vx, bits=v_bits, rot_type=sp.get("rot_type", "haar"), seed=sp.get("seed", 1337),
                nc=sp.get("nc", False), use_beta_cb=sp.get("use_beta_cb", True),
                block_center=sp.get("bc", False), exclude_sinks=sp.get("exclude_sinks", True),
            )
        elif method == "tq_outlier":
            vy = mkv.quant_turboquant_outlier(
                vx, base_bits=v_bits, n_outlier=sp.get("n_outlier", self.D // 4), blk=BLK,
                rot_type=sp.get("rot_type", "haar"), seed=sp.get("seed", 1337),
                nc=sp.get("nc", True), use_beta_cb=sp.get("use_beta_cb", True),
                exclude_sinks=sp.get("exclude_sinks", True),
            )
        elif method == "manifold":
            vy = mkv.quant_manifold(
                vx, bits=v_bits, blk=BLK,
                block_center=sp.get("bc", True),
                scale_mode=sp.get("v_scale_mode", "rms"),
                post_vnorm=sp.get("post_vnorm", has_vnorm),
                exclude_sinks=sp.get("exclude_sinks", True),
                had_seed=sp.get("seed", 1337),
                rot_type=sp.get("rot_type", "hadamard"),
            )
        else:
            raise ValueError(method)
        vy = vy.transpose(0, 1).to(v_post.dtype)[None]
        return vy

    def _run_unified_sdpa(self, a, l, qr, k_raw, kp, k_exact, v_post, v_exact, cos, sin, apply_rope_fn, rope_kw, gate_flat=None):
        B, Hq, T, D = qr.shape
        Hkv = k_exact.shape[1]
        g = Hq // Hkv
        dev = qr.device

        if self.profile_ws is not None:
            o = _sdpa(qr, k_exact.repeat_interleave(g, 1).to(qr.dtype), v_exact.repeat_interleave(g, 1).to(qr.dtype), is_causal=True, scale=a.scaling)
            prof_ws = self.profile_ws
            q_tail_s = max(max(prof_ws), T - 2048)
            j_all = torch.arange(T, device=dev)[None]
            wo_w = a.o_proj.weight.float()
            for kh in range(Hkv):
                q_h = qr[0, kh * g : (kh + 1) * g, q_tail_s:]
                k_h = k_exact[0, kh : kh + 1]
                v_h = v_exact[0, kh : kh + 1]
                wo_blk = wo_w[:, kh * g * D : (kh + 1) * g * D]
                acc_proj = {w: 0.0 for w in prof_ws}
                acc_raw = {w: 0.0 for w in prof_ws}
                cnt = 0
                for s in range(0, q_h.shape[1], 256):
                    e = min(s + 256, q_h.shape[1])
                    i_c = torch.arange(q_tail_s + s, q_tail_s + e, device=dev)[:, None]
                    sc = torch.matmul(q_h[:, s:e].float(), k_h.float().transpose(-1, -2)) * a.scaling
                    sc.masked_fill_((j_all > i_c).unsqueeze(0), float("-inf"))
                    p = torch.softmax(sc, dim=-1)
                    g_sl = gate_flat[0, q_tail_s + s : q_tail_s + e, kh * g * D : (kh + 1) * g * D].float() if gate_flat is not None else None
                    for w in prof_ws:
                        far = ((i_c - j_all >= w) & (j_all >= NSINK)).unsqueeze(0)
                        o_far = torch.matmul(p.masked_fill(~far, 0.0), v_h.float())
                        acc_raw[w] += float(o_far.norm(dim=-1).mean(dim=0).sum().item())
                        o_flat = o_far.transpose(0, 1).reshape(e - s, g * D)
                        if g_sl is not None:
                            o_flat = o_flat * g_sl
                        acc_proj[w] += float(F.linear(o_flat, wo_blk).norm(dim=-1).sum().item())
                    cnt += (e - s)
                for w in prof_ws:
                    self.head_scores_proj.setdefault((w, l, kh), []).append(acc_proj[w] / max(1, cnt))
                    self.head_scores_raw.setdefault((w, l, kh), []).append(acc_raw[w] / max(1, cnt))
            return o, k_exact, v_exact

        cfg = self.cfg
        head_specs = [cfg.get((l, kh), {"method": "exact"}) for kh in range(Hkv)] if cfg is not None else [{"method": "exact"}] * Hkv
        sp0 = head_specs[0]
        if all(sp == sp0 for sp in head_specs):
            mth = sp0["method"]
            if mth == "exact":
                k_ex = k_exact.repeat_interleave(g, 1).to(qr.dtype)
                v_ex = v_exact.repeat_interleave(g, 1).to(qr.dtype)
                o = mkv.sdpa_streaming_quant(qr, k_ex, v_ex, None, None, blk=BLK, lag=LAG, nsink=NSINK, scale=a.scaling, sdpa_fn=_ORIG_SDPA)
                return o, k_exact, v_exact
            if mth == "win":
                m = self._get_mask(T, "win", dev, win_sz=sp0.get("win", 1024))
                o = _sdpa(qr, k_exact.repeat_interleave(g, 1).to(qr.dtype), v_exact.repeat_interleave(g, 1).to(qr.dtype), attn_mask=m, scale=a.scaling)
                return o, k_exact, v_exact
            kq_all = self._quant_k(a, k_raw, kp, sp0)
            k_qu = apply_rope_fn(kq_all, cos, sin, **rope_kw)
            v_qu = self._quant_v(a, v_post, sp0).transpose(1, 2)
            k_ex = k_exact.repeat_interleave(g, 1).to(qr.dtype)
            v_ex = v_exact.repeat_interleave(g, 1).to(qr.dtype)
            k_qu_r = k_qu.repeat_interleave(g, 1).to(qr.dtype)
            v_qu_r = v_qu.repeat_interleave(g, 1).to(qr.dtype)
            o = mkv.sdpa_streaming_quant(qr, k_ex, v_ex, k_qu_r, v_qu_r, blk=BLK, lag=LAG, nsink=NSINK, exact_sinks=sp0.get("exact_sinks", True), scale=a.scaling, sdpa_fn=_ORIG_SDPA)
            return o, k_qu, v_qu

        # Mixed-head path (for LOH-1 / tiered)
        qcache_k, qcache_v = {}, {}
        outs = []
        k_qu_out = k_exact.clone()
        v_qu_out = v_exact.clone()
        for kh, sp in enumerate(head_specs):
            q_h = qr[:, kh * g : (kh + 1) * g]
            mth = sp["method"]
            if mth == "exact":
                k_ex = k_exact[:, kh:kh+1].expand(-1, g, -1, -1).to(qr.dtype)
                v_ex = v_exact[:, kh:kh+1].expand(-1, g, -1, -1).to(qr.dtype)
                outs.append(mkv.sdpa_streaming_quant(q_h, k_ex, v_ex, None, None, blk=BLK, lag=LAG, nsink=NSINK, scale=a.scaling, sdpa_fn=_ORIG_SDPA))
            elif mth == "win":
                m = self._get_mask(T, "win", dev, win_sz=sp.get("win", 1024))
                outs.append(_sdpa(q_h, k_exact[:, kh:kh+1].expand(-1, g, -1, -1).to(qr.dtype), v_exact[:, kh:kh+1].expand(-1, g, -1, -1).to(qr.dtype), attn_mask=m, scale=a.scaling))
            else:
                kk = tuple(sorted(sp.items()))
                if kk not in qcache_k:
                    kq_all = self._quant_k(a, k_raw, kp, sp)
                    qcache_k[kk] = apply_rope_fn(kq_all, cos, sin, **rope_kw)
                    qcache_v[kk] = self._quant_v(a, v_post, sp).transpose(1, 2)
                k_qu_out[:, kh] = qcache_k[kk][:, kh]
                v_qu_out[:, kh] = qcache_v[kk][:, kh]
                k_ex = k_exact[:, kh:kh+1].expand(-1, g, -1, -1).to(qr.dtype)
                v_ex = v_exact[:, kh:kh+1].expand(-1, g, -1, -1).to(qr.dtype)
                k_qu_h = qcache_k[kk][:, kh:kh+1].expand(-1, g, -1, -1).to(qr.dtype)
                v_qu_h = qcache_v[kk][:, kh:kh+1].expand(-1, g, -1, -1).to(qr.dtype)
                outs.append(mkv.sdpa_streaming_quant(q_h, k_ex, v_ex, k_qu_h, v_qu_h, blk=BLK, lag=LAG, nsink=NSINK, exact_sinks=sp.get("exact_sinks", True), scale=a.scaling, sdpa_fn=_ORIG_SDPA))
        return torch.cat(outs, dim=1), k_qu_out, v_qu_out

    def _make_qwen35_fwd(self, a, l):
        M = sys.modules[type(a).__module__]
        rope_pair = M.apply_rotary_pos_emb
        hook = self

        def rope_k_only(k_bthd, cos, sin):
            _, kr = rope_pair(k_bthd.transpose(1, 2), k_bthd.transpose(1, 2), cos, sin)
            return kr

        def forward(hidden_states, position_embeddings, attention_mask=None, past_key_values=None, **kw):
            if hook.cfg is None and hook.profile_ws is None:
                return hook._orig[l](hidden_states, position_embeddings=position_embeddings, attention_mask=attention_mask, past_key_values=past_key_values, **kw)
            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, a.head_dim)
            q_raw, gate = torch.chunk(a.q_proj(hidden_states).view(*input_shape, -1, a.head_dim * 2), 2, dim=-1)
            gate_flat = torch.sigmoid(gate.reshape(*input_shape, -1))
            q = a.q_norm(q_raw.view(hidden_shape)).transpose(1, 2)
            k_raw = a.k_proj(hidden_states).view(hidden_shape)
            kp = a.k_norm(k_raw)
            v_post = a.v_proj(hidden_states).view(hidden_shape)
            cos, sin = position_embeddings
            qr, k_exact = rope_pair(q, kp.transpose(1, 2), cos, sin)
            v_exact = v_post.transpose(1, 2)
            o, _, _ = hook._run_unified_sdpa(a, l, qr, k_raw, kp, k_exact, v_post, v_exact, cos, sin, rope_k_only, {}, gate_flat=gate_flat)
            o_out = o.transpose(1, 2).reshape(*input_shape, -1).contiguous() * gate_flat
            return a.o_proj(o_out), None

        return forward

    def _make_aion_fwd(self, a, l):
        M = sys.modules[type(a).__module__]
        rope_pair = M.apply_rotary_pos_emb
        hook = self

        def rope_k_only(k_bthd, cos, sin):
            _, kr = rope_pair(k_bthd.transpose(1, 2), k_bthd.transpose(1, 2), cos, sin)
            return kr

        def forward(hidden_states, position_embeddings, attention_mask=None, past_key_values=None, **kw):
            if hook.cfg is None and hook.profile_ws is None:
                return hook._orig[l](hidden_states, position_embeddings=position_embeddings, attention_mask=attention_mask, past_key_values=past_key_values, **kw)
            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, a.head_dim)
            q = a.q_norm(a.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
            k_raw = a.k_proj(hidden_states).view(hidden_shape)
            kp = a.k_norm(k_raw)
            v_post = a.v_proj(hidden_states).view(hidden_shape)
            cos, sin = position_embeddings
            qr, k_exact = rope_pair(q, kp.transpose(1, 2), cos, sin)
            v_exact = v_post.transpose(1, 2)
            o, _, _ = hook._run_unified_sdpa(a, l, qr, k_raw, kp, k_exact, v_post, v_exact, cos, sin, rope_k_only, {})
            return a.o_proj(o.transpose(1, 2).reshape(*input_shape, -1).contiguous()), None

        return forward

    def _make_gemma4_fwd(self, a, l):
        M = sys.modules[type(a).__module__]
        rope_one = M.apply_rotary_pos_emb
        hook = self

        def rope_k_only(k_bthd, cos, sin):
            return rope_one(k_bthd, cos, sin, unsqueeze_dim=2).transpose(1, 2)

        def forward(hidden_states, position_embeddings, attention_mask=None, past_key_values=None, shared_kv_states=None, **kw):
            if hook.cfg is None and hook.profile_ws is None:
                return hook._orig[l](hidden_states, position_embeddings=position_embeddings, attention_mask=attention_mask, past_key_values=past_key_values, shared_kv_states=shared_kv_states, **kw)
            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, a.head_dim)
            cos, sin = position_embeddings
            q = rope_one(a.q_norm(a.q_proj(hidden_states).view(hidden_shape)), cos, sin, unsqueeze_dim=2).transpose(1, 2)
            k_raw = a.k_proj(hidden_states).view(hidden_shape)
            v_raw = a.v_proj(hidden_states).view(hidden_shape) if a.v_proj is not None else k_raw
            kp = a.k_norm(k_raw)
            k_exact = rope_one(kp, cos, sin, unsqueeze_dim=2).transpose(1, 2)
            v_post = a.v_norm(v_raw)
            v_exact = v_post.transpose(1, 2)

            o, k_qu, v_qu = hook._run_unified_sdpa(a, l, q, k_raw, kp, k_exact, v_post, v_exact, cos, sin, rope_k_only, {})
            if getattr(a, "store_full_length_kv", False):
                if shared_kv_states is not None:
                    shared_kv_states[a.layer_type] = (k_exact, v_exact)
                hook._shared_kv_quant[a.layer_type] = (k_exact, v_exact, k_qu, v_qu, l)
            return a.o_proj(o.transpose(1, 2).reshape(*input_shape, -1).contiguous()), None

        return forward

    def _make_gemma4_shared_fwd(self, a, l):
        M = sys.modules[type(a).__module__]
        rope_one = M.apply_rotary_pos_emb
        hook = self

        def forward(hidden_states, position_embeddings, attention_mask=None, past_key_values=None, shared_kv_states=None, **kw):
            if hook.cfg is None and hook.profile_ws is None:
                return hook._orig[l](hidden_states, position_embeddings=position_embeddings, attention_mask=attention_mask, past_key_values=past_key_values, shared_kv_states=shared_kv_states, **kw)
            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, a.head_dim)
            cos, sin = position_embeddings
            qr = rope_one(a.q_norm(a.q_proj(hidden_states).view(hidden_shape)), cos, sin, unsqueeze_dim=2).transpose(1, 2)
            k_exact, v_exact, k_qu, v_qu, src_l = hook._shared_kv_quant[a.layer_type]
            B, Hq, T, D = qr.shape
            Hkv = k_exact.shape[1]
            g = Hq // Hkv
            dev = qr.device
            cfg = hook.cfg
            if cfg is None:
                o = _sdpa(qr, k_exact.repeat_interleave(g, 1).to(qr.dtype), v_exact.repeat_interleave(g, 1).to(qr.dtype), is_causal=True, scale=a.scaling)
                return a.o_proj(o.transpose(1, 2).reshape(*input_shape, -1).contiguous()), None
            head_specs = [cfg.get((src_l, kh), {"method": "exact"}) for kh in range(Hkv)]
            sp0 = head_specs[0]
            if all(sp == sp0 for sp in head_specs):
                mth = sp0["method"]
                if mth == "exact":
                    o = _sdpa(qr, k_exact.repeat_interleave(g, 1).to(qr.dtype), v_exact.repeat_interleave(g, 1).to(qr.dtype), is_causal=True, scale=a.scaling)
                elif mth == "win":
                    m = hook._get_mask(T, "win", dev, win_sz=sp0.get("win", 1024))
                    o = _sdpa(qr, k_exact.repeat_interleave(g, 1).to(qr.dtype), v_exact.repeat_interleave(g, 1).to(qr.dtype), attn_mask=m, scale=a.scaling)
                else:
                    K_cat = torch.cat((k_exact, k_qu), dim=2).repeat_interleave(g, 1).to(qr.dtype)
                    V_cat = torch.cat((v_exact, v_qu), dim=2).repeat_interleave(g, 1).to(qr.dtype)
                    m = hook._get_mask(T, "quant", dev, exact_sinks=sp0.get("exact_sinks", True))
                    o = _sdpa(qr, K_cat, V_cat, attn_mask=m, scale=a.scaling)
                    del K_cat, V_cat
                return a.o_proj(o.transpose(1, 2).reshape(*input_shape, -1).contiguous()), None
            outs = []
            for kh, sp in enumerate(head_specs):
                q_h = qr[:, kh * g : (kh + 1) * g]
                mth = sp["method"]
                if mth == "exact":
                    outs.append(_sdpa(q_h, k_exact[:, kh:kh+1].expand(-1, g, -1, -1).to(qr.dtype), v_exact[:, kh:kh+1].expand(-1, g, -1, -1).to(qr.dtype), is_causal=True, scale=a.scaling))
                elif mth == "win":
                    m = hook._get_mask(T, "win", dev, win_sz=sp.get("win", 1024))
                    outs.append(_sdpa(q_h, k_exact[:, kh:kh+1].expand(-1, g, -1, -1).to(qr.dtype), v_exact[:, kh:kh+1].expand(-1, g, -1, -1).to(qr.dtype), attn_mask=m, scale=a.scaling))
                else:
                    K_cat = torch.cat((k_exact[:, kh:kh+1], k_qu[:, kh:kh+1]), dim=2).expand(-1, g, -1, -1).to(qr.dtype)
                    V_cat = torch.cat((v_exact[:, kh:kh+1], v_qu[:, kh:kh+1]), dim=2).expand(-1, g, -1, -1).to(qr.dtype)
                    m = hook._get_mask(T, "quant", dev, exact_sinks=sp.get("exact_sinks", True))
                    outs.append(_sdpa(q_h, K_cat, V_cat, attn_mask=m, scale=a.scaling))
                    del K_cat, V_cat
            return a.o_proj(torch.cat(outs, dim=1).transpose(1, 2).reshape(*input_shape, -1).contiguous()), None

        return forward


def forward_last_hidden(hook: ModernHybridHook, x: torch.Tensor) -> torch.Tensor:
    out = hook.lm(input_ids=x, use_cache=False)
    return out.last_hidden_state


def compute_logits(hook: ModernHybridHook, h_slice: torch.Tensor) -> torch.Tensor:
    lg = hook.lm_head(h_slice).float()
    cap = getattr(hook.lm.config, "final_logit_softcapping", None)
    if cap is not None:
        lg = torch.tanh(lg / cap) * cap
    return lg


def build_ref(hook: ModernHybridHook, docs, eval_tail=2048):
    hook.cfg = {(l, kh): {"method": "exact"} for l in hook.global_layers for kh in range(hook.Hkv)}
    hook.profile_ws = None
    ref_lps, ref_nlls = [], []
    with torch.no_grad():
        for x in docs:
            T = x.shape[1]
            h = forward_last_hidden(hook, x)[0, T - eval_tail - 1 : T - 1]
            tgt = x[0, T - eval_tail :]
            lps, nlls = [], []
            for s in range(0, eval_tail, 256):
                e = min(s + 256, eval_tail)
                lp = F.log_softmax(compute_logits(hook, h[s:e]), dim=-1)
                nlls.append(-lp.gather(1, tgt[s:e, None])[:, 0].cpu())
                lps.append(lp.half().cpu())
                del lp
            ref_nlls.append(torch.cat(nlls)); ref_lps.append(torch.cat(lps))
            del h; torch.cuda.empty_cache()

    hook.cfg = {(l, kh): {"method": "win", "win": 256} for l in hook.global_layers for kh in range(hook.Hkv)}
    key_masks, drop_nlls, drop_dkces_per_doc = [], [], []
    with torch.no_grad():
        for idx, x in enumerate(docs):
            T = x.shape[1]
            h = forward_last_hidden(hook, x)[0, T - eval_tail - 1 : T - 1]
            tgt = x[0, T - eval_tail :]
            nlls = []
            for s in range(0, eval_tail, 256):
                e = min(s + 256, eval_tail)
                lp = F.log_softmax(compute_logits(hook, h[s:e]), dim=-1)
                nlls.append(-lp.gather(1, tgt[s:e, None])[:, 0].cpu())
                del lp
            nll = torch.cat(nlls)
            drop_nlls.append(nll)
            km = (nll - ref_nlls[idx]) > 1.0
            key_masks.append(km)
            drop_dkces_per_doc.append(float((nll[km] - ref_nlls[idx][km]).mean().item()) if int(km.sum()) > 0 else 1.0)
            del h; torch.cuda.empty_cache()
    drop_dkce = float(torch.cat([d[m] - r[m] for d, r, m in zip(drop_nlls, ref_nlls, key_masks)]).mean().item())
    return ref_lps, ref_nlls, key_masks, drop_dkces_per_doc, float(torch.cat(ref_nlls).mean().item()), drop_dkce


def eval_per_doc(hook: ModernHybridHook, docs, ref_lps, ref_nlls, key_masks, drop_dkces_per_doc, cfg, eval_tail=2048):
    hook.cfg = cfg
    hook.profile_ws = None
    doc_dce, doc_kl, doc_dkce, doc_krec, doc_n_key = [], [], [], [], []
    tot_kce = tot_ref_kce = 0.0
    tot_k = 0
    with torch.no_grad():
        for idx, x in enumerate(docs):
            T = x.shape[1]
            h = forward_last_hidden(hook, x)[0, T - eval_tail - 1 : T - 1]
            tgt = x[0, T - eval_tail :]
            nlls, kls = [], []
            for s in range(0, eval_tail, 256):
                e = min(s + 256, eval_tail)
                lp = F.log_softmax(compute_logits(hook, h[s:e]), dim=-1)
                nll = -lp.gather(1, tgt[s:e, None])[:, 0]
                rlp = ref_lps[idx][s:e].to(lp.device, dtype=torch.float32)
                kl = (rlp.exp() * (rlp - lp)).sum(dim=-1)
                nlls.append(nll.cpu()); kls.append(kl.cpu())
                del lp, nll, kl
            del h; torch.cuda.empty_cache()
            nll_all = torch.cat(nlls); kl_all = torch.cat(kls)
            km = key_masks[idx]
            nk = int(km.sum().item())
            doc_n_key.append(nk)
            doc_dce.append(float((nll_all - ref_nlls[idx]).mean().item()))
            doc_kl.append(float(kl_all.mean().item()))
            if nk > 0:
                dk = float((nll_all[km] - ref_nlls[idx][km]).mean().item())
                doc_dkce.append(dk)
                doc_krec.append(100.0 * (1.0 - dk / max(1e-6, drop_dkces_per_doc[idx])))
                tot_kce += float(nll_all[km].sum().item())
                tot_ref_kce += float(ref_nlls[idx][km].sum().item())
                tot_k += nk
    pooled_dkce = (tot_kce - tot_ref_kce) / max(1, tot_k)
    return {
        "doc_dce": doc_dce, "doc_kl": doc_kl, "doc_dkce": doc_dkce, "doc_krec": doc_krec, "doc_n_key": doc_n_key,
        "dce_ci": mkv.t_ci(doc_dce), "dce_bca": mkv.bootstrap_ci(doc_dce),
        "kl_ci": mkv.t_ci(doc_kl), "kl_bca": mkv.bootstrap_ci(doc_kl),
        "dkce_pooled": pooled_dkce, "dkce_ci": mkv.t_ci(doc_dkce), "krec_ci": mkv.t_ci(doc_krec),
    }


def cfg_bytes_all(hook: ModernHybridHook, cfg):
    specs = [cfg.get((l, kh), {"method": "exact"}) for l in hook.global_layers for kh in range(hook.Hkv)]
    nom, eff8 = mkv.effective_bytes(specs, 8192, head_dim=hook.D)
    _, eff32 = mkv.effective_bytes(specs, 32768, head_dim=hook.D)
    return round(nom, 2), round(eff8, 2), round(eff32, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["qwen35", "gemma4", "aion"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-eval", type=int, default=18)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    from transformers import AutoModelForCausalLM

    cc = torch.cuda.get_device_capability(0)
    use_dtype = torch.bfloat16 if cc[0] >= 8 else torch.float16
    print(f"Loading {args.model} ({args.arch}) in {use_dtype}...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=use_dtype, trust_remote_code=True, attn_implementation="sdpa", low_cpu_mem_usage=True
    ).to("cuda").eval()
    hook = ModernHybridHook(model, args.arch)
    n_heads = len(hook.global_layers) * hook.Hkv
    stock_bpt = n_heads * (4 * hook.D)

    pack = torch.load(args.pack, map_location="cpu", weights_only=False)
    calib_docs = [torch.tensor([d[:8192]], dtype=torch.long, device="cuda") for d in pack["calib"]]
    stride = max(1, len(pack["eval_8k"]) // args.n_eval)
    eval_8k = [torch.tensor([pack["eval_8k"][i][:8192]], dtype=torch.long, device="cuda") for i in range(0, len(pack["eval_8k"]), stride)][: args.n_eval]
    eval_8k_doms = [pack["eval_8k_domains"][i] for i in range(0, len(pack["eval_8k"]), stride)][: args.n_eval]

    # Finiteness check (important for Gemma-4 on T4 FP16 — switch to BF16 if overflow!)
    with torch.no_grad():
        ht = forward_last_hidden(hook, calib_docs[0][:, :1024])
        lt = compute_logits(hook, ht[0, -16:])
        if not (torch.isfinite(ht).all() and torch.isfinite(lt).all()):
            print(f"[WARN] Non-finite in {use_dtype}; switching to torch.bfloat16!", flush=True)
            use_dtype = torch.bfloat16
            model.to(dtype=torch.bfloat16)
            torch.cuda.empty_cache()
        else:
            print(f"[OK] Finiteness verified in {use_dtype} (max |logit|={lt.abs().max().item():.2f})", flush=True)
        del ht, lt

    existing = {}
    if args.resume and os.path.exists(args.out):
        with open(args.out) as f:
            existing = json.load(f)

    # 1. Unified Disjoint Profiling on 6 calib docs
    if existing.get("ranked_heads_proj_w256"):
        ranked_proj_w256 = existing["ranked_heads_proj_w256"]
        ranked_proj_w1024 = existing["ranked_heads_proj_w1024"]
        ranked_loh_w1024 = existing.get("ranked_heads_loh_w1024", [])
    else:
        print(f"=== STEP 1: PROFILING ({len(calib_docs)} calib docs x 8K, {n_heads} global KV heads, D={hook.D}) ===", flush=True)
        hook.cfg = None; hook.profile_ws = (256, 1024); hook.head_scores_proj = {}; hook.head_scores_raw = {}
        with torch.no_grad():
            for x in calib_docs:
                _ = forward_last_hidden(hook, x)
        hook.profile_ws = None
        ranked_proj_w256 = sorted([(l, kh, float(np.mean(hook.head_scores_proj[(256, l, kh)]))) for l in hook.global_layers for kh in range(hook.Hkv)], key=lambda r: r[2])
        ranked_proj_w1024 = sorted([(l, kh, float(np.mean(hook.head_scores_proj[(1024, l, kh)]))) for l in hook.global_layers for kh in range(hook.Hkv)], key=lambda r: r[2])
        # Disjoint LOH-1 KL on 3 calib docs (only n_heads <= 32, very fast!)
        c_sub = calib_docs[:3]
        c_lp, c_nll, c_km, c_dd, _, _ = build_ref(hook, c_sub, eval_tail=1024)
        loh = []
        for l in hook.global_layers:
            for kh in range(hook.Hkv):
                cfg_1 = {(ll, hh): ({"method": "win", "win": 1024} if (ll == l and hh == kh) else {"method": "exact"}) for ll in hook.global_layers for hh in range(hook.Hkv)}
                st1 = eval_per_doc(hook, c_sub, c_lp, c_nll, c_km, c_dd, cfg_1, eval_tail=1024)
                loh.append((l, kh, float(st1["kl_ci"][0])))
        ranked_loh_w1024 = sorted(loh, key=lambda r: r[2])
        del c_lp, c_nll, c_km

    def all_h(sp):
        return {(l, kh): sp for l in hook.global_layers for kh in range(hook.Hkv)}

    def skip_fl(sp):
        return {(l, kh): ({"method": "exact"} if l in (hook.global_layers[0], hook.global_layers[-1]) else sp) for l in hook.global_layers for kh in range(hook.Hkv)}

    has_vnorm = (args.arch == "gemma4")
    S_EXACT_SPLIT = {"method": "exact_split", "exact_sinks": True}
    S_INT8 = {"method": "int8", "k_bits": 8, "v_bits": 8, "exact_sinks": True}
    S_FP8 = {"method": "fp8", "k_bits": 8, "v_bits": 8, "exact_sinks": True}
    S_KIVI_G256 = {"method": "kivi", "k_bits": 2, "v_bits": 2, "k_blk": 256, "v_group": hook.D, "exact_sinks": True, "exclude_sinks": True}
    S_KVQ_1P = {"method": "kvquant", "k_bits": 2, "v_bits": 2, "outlier_frac": 0.01, "exact_sinks": True, "exclude_sinks": True}
    S_TQM_HAD_22 = {"method": "tq_mse", "k_bits": 2, "v_bits": 2, "rot_type": "hadamard", "nc": False, "use_beta_cb": False, "exact_sinks": True}
    S_TQM_HAAR_22 = {"method": "tq_mse", "k_bits": 2, "v_bits": 2, "rot_type": "haar", "nc": False, "exact_sinks": True}
    S_TQM_NC_22 = {"method": "tq_mse", "k_bits": 2, "v_bits": 2, "rot_type": "haar", "nc": True, "exact_sinks": True}
    S_TQ_OUT_25 = {"method": "tq_outlier", "k_bits": 2, "v_bits": 2, "n_outlier": hook.D // 4, "rot_type": "haar", "nc": True, "exact_sinks": True}
    S_TQM_NC_33 = {"method": "tq_mse", "k_bits": 3, "v_bits": 3, "rot_type": "haar", "nc": True, "exact_sinks": True}
    S_TQM_NC_44 = {"method": "tq_mse", "k_bits": 4, "v_bits": 4, "rot_type": "haar", "nc": True, "exact_sinks": True}
    S_M21 = {"method": "manifold", "k_bits": 2, "v_bits": 1, "k_space": "unit_rms", "bc": True, "k_scale_mode": "ols", "v_scale_mode": "rms", "post_vnorm": has_vnorm, "exact_sinks": True, "exclude_sinks": True}
    S_M22 = {**S_M21, "v_bits": 2}
    S_M32 = {**S_M21, "k_bits": 3, "v_bits": 2}
    S_M33 = {**S_M21, "k_bits": 3, "v_bits": 3}
    S_M43 = {**S_M21, "k_bits": 4, "v_bits": 3}
    S_M44 = {**S_M21, "k_bits": 4, "v_bits": 4}

    print(f"\n=== STEP 2: HELD-OUT {len(eval_8k)} x 8K (6 DOMAINS, D={hook.D}) ===", flush=True)
    r_lp8, r_nll8, km8, dd8, sce8, drop_dk8 = build_ref(hook, eval_8k, eval_tail=2048)
    print(f"STOCK 8K CE={sce8:.4f} | key_toks={sum(int(m.sum()) for m in km8)} | drop_dkCE=+{drop_dk8:.4f}", flush=True)

    arms = [
        ("ref_exact_split", all_h(S_EXACT_SPLIT)),
        ("ref_int8_q8_kv", all_h(S_INT8)),
        ("ref_fp8_kv", all_h(S_FP8)),
        ("all_kivi_g256_2b2b", all_h(S_KIVI_G256)),
        ("all_kvquant_1pct_2b2b", all_h(S_KVQ_1P)),
        ("all_tq_mse_had_2b2b", all_h(S_TQM_HAD_22)),
        ("all_tq_mse_haar_2b2b", all_h(S_TQM_HAAR_22)),
        ("all_tq_mse_nc_2b2b", all_h(S_TQM_NC_22)),
        ("all_tq_mse_nc_skipfl_2b2b", skip_fl(S_TQM_NC_22)),
        ("all_tq_outlier_2p5b", all_h(S_TQ_OUT_25)),
        ("all_tq_mse_prekn_2b2b", all_h({**S_TQM_NC_22, "k_space": "unit_rms"})),
        ("all_tq_mse_bc_2b2b", all_h({**S_TQM_NC_22, "bc": True})),
        ("all_manifold_2b1b", all_h(S_M21)),
        ("all_manifold_2b2b", all_h(S_M22)),
        ("all_manifold_3b2b", all_h(S_M32)),
        ("all_tq_mse_nc_3b3b", all_h(S_TQM_NC_33)),
        ("all_manifold_3b3b", all_h(S_M33)),
        ("all_manifold_4b3b", all_h(S_M43)),
        ("all_tq_mse_nc_4b4b", all_h(S_TQM_NC_44)),
        ("all_manifold_4b4b", all_h(S_M44)),
        # Causal ablations
        ("abl_2b2b_postkn", all_h({**S_M22, "k_space": "postkn"})),
        ("abl_2b2b_nobc", all_h({**S_M22, "bc": False})),
        ("abl_2b2b_vscale_ols", all_h({**S_M22, "v_scale_mode": "ols", "post_vnorm": False})),
    ]
    if has_vnorm:
        arms.append(("abl_2b1b_no_vnorm_keep_vrms", all_h({**S_M21, "post_vnorm": False, "v_scale_mode": "rms"})))

    res = {
        "model": args.model, "arch": args.arch, "dtype": str(use_dtype),
        "global_layers": hook.global_layers, "shared_global_layers": hook.shared_global_layers,
        "Hkv": hook.Hkv, "head_dim": hook.D, "stock_bpt": stock_bpt,
        "eval_tail": 2048, "key_drop_w": 256, "n_calib": len(calib_docs),
        "ranked_heads_proj_w256": ranked_proj_w256,
        "ranked_heads_proj_w1024": ranked_proj_w1024,
        "ranked_heads_loh_w1024": ranked_loh_w1024,
        "eval_8k_domains": eval_8k_doms, "stock_8k_ce": sce8, "drop_8k_dkce": drop_dk8,
        "eval_8k": existing.get("eval_8k", {}),
    }

    print(f"{'ARM':<30} {'NomB':>7} {'Eff8K':>7} {'KL [95% t-CI]':>24} {'dCE':>8} {'KeyRec':>7}", flush=True)
    print("-" * 90, flush=True)
    for name, cfg in arms:
        if name in res["eval_8k"]:
            continue
        nom, eff8, eff32 = cfg_bytes_all(hook, cfg)
        st = eval_per_doc(hook, eval_8k, r_lp8, r_nll8, km8, dd8, cfg, eval_tail=2048)
        km_v, kl_v, kh_v = st["kl_ci"]
        krec = 100.0 * (1.0 - st["dkce_pooled"] / max(1e-6, drop_dk8))
        st["bpt"] = nom; st["eff_bpt_8k"] = eff8; st["eff_bpt_32k"] = eff32; st["krec"] = krec
        res["eval_8k"][name] = st
        print(f"{name:<30} {nom:>7.0f} {eff8:>7.0f} {km_v:>7.5f} [{kl_v:.5f},{kh_v:.5f}] {st['dce_ci'][0]:>+8.4f} {krec:>6.1f}%", flush=True)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)

    print(f"\nDONE in {time.time()-t0:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
