#!/usr/bin/env python3
"""Paper-grade dense-model evaluation suite (v2 — L4 BF16 / T4 FP16, n=18 held-out 8K, 6x32K,
strictly byte-accounted Llama key norms, upstream-faithful TurboQuant with Haar-QR / _nc /
skip-first-last / Sec 4.3 outlier split / pre-k_norm & centering ablations, native KIVI G=32,
1%-outlier KVQuant, unified ||W_o o_far|| profiling at W=256 & 1024, RULER NIAH & stress suite)."""
import argparse
import gc
import json
import os
import random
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


def _apply_rope_pair(q, k, cos, sin):
    def rot_half(x):
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    cos_u = cos.unsqueeze(1)
    sin_u = sin.unsqueeze(1)
    q_e = (q * cos_u) + (rot_half(q) * sin_u) if q is not None else None
    k_e = (k * cos_u) + (rot_half(k) * sin_u) if k is not None else None
    return q_e, k_e


class DenseModelRunner:
    def __init__(self, model, n_gpu_layers: Optional[int] = None):
        self.model = model
        self.lm = model.model
        self.L = len(self.lm.layers)
        self.Hkv = model.config.num_key_value_heads
        self.Hq = model.config.num_attention_heads
        self.D = getattr(model.config, "head_dim", model.config.hidden_size // self.Hq)
        self.g = self.Hq // self.Hkv
        self.has_qk_norm = hasattr(self.lm.layers[0].self_attn, "k_norm") and (self.lm.layers[0].self_attn.k_norm is not None)

        total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if n_gpu_layers is None:
            n_gpu_layers = self.L if total_gb >= 21.0 else min(self.L, 22)
        self.n_gpu_layers = n_gpu_layers
        self.full_gpu = (n_gpu_layers >= self.L)
        print(f"[Runner] L={self.L}, Hkv={self.Hkv}, Hq={self.Hq}, D={self.D}, has_qk_norm={self.has_qk_norm}, VRAM={total_gb:.1f}GB -> pinned={n_gpu_layers}/{self.L}", flush=True)

        self.lm.embed_tokens.to("cuda")
        self.lm.rotary_emb.to("cuda")
        for l in range(self.L):
            self.lm.layers[l].to("cuda" if l < self.n_gpu_layers else "cpu")
        self.lm.norm.to("cuda")
        self.model.lm_head.to("cuda" if self.full_gpu else "cpu")

        self.cfg = None
        self.profile_ws: Optional[Tuple[int, ...]] = None
        self.head_scores_proj: Dict[Tuple[int, int, int], List[float]] = {}
        self.head_scores_raw: Dict[Tuple[int, int, int], List[float]] = {}
        self._masks = {}

    def _get_mask(self, T, kind, device, win_sz=1024, exact_sinks=True):
        key = (T, kind, win_sz, exact_sinks)
        if key not in self._masks:
            if len(self._masks) > 6:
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

    def _sdpa_quant_long(self, q_h, k_ex, v_ex, k_qu, v_qu, ex_sinks, scale, chunk=256):
        T = q_h.shape[-2]
        dev = q_h.device
        K_cat = torch.cat((k_ex, k_qu), dim=2)
        V_cat = torch.cat((v_ex, v_qu), dim=2)
        ch_outs = []
        j_all = torch.arange(T, device=dev)[None]
        for s in range(0, T, chunk):
            e = min(s + chunk, T)
            i_c = torch.arange(s, e, device=dev)[:, None]
            vis = j_all <= i_c
            qm = vis & (j_all < (i_c + 1 - LAG).clamp_min(0) // BLK * BLK)
            if ex_sinks:
                qm = qm & (j_all >= NSINK)
            m = torch.cat((vis & ~qm, qm), dim=1)[None, None]
            ch_outs.append(_ORIG_SDPA(q_h[:, :, s:e], K_cat, V_cat, attn_mask=m, scale=scale))
        del K_cat, V_cat
        return torch.cat(ch_outs, dim=-2)

    def _sdpa_win_long(self, q_h, k_h, v_h, win_sz, scale, chunk=512):
        T = q_h.shape[-2]
        dev = q_h.device
        ch_outs = []
        j_all = torch.arange(T, device=dev)[None]
        for s in range(0, T, chunk):
            e = min(s + chunk, T)
            i_c = torch.arange(s, e, device=dev)[:, None]
            d = i_c - j_all
            m = ((d >= 0) & ((d < win_sz) | (j_all < NSINK)))[None, None]
            ch_outs.append(_ORIG_SDPA(q_h[:, :, s:e], k_h, v_h, attn_mask=m, scale=scale))
        return torch.cat(ch_outs, dim=-2)

    def _quant_k(self, a, k_raw, kp, sp):
        method = sp["method"]
        if method == "exact_split":
            return kp
        k_bits = sp.get("k_bits", 2)
        k_space = sp.get("k_space", "unit_rms" if (method == "manifold" and self.has_qk_norm) else "postkn")
        if k_space == "unit_rms" and self.has_qk_norm:
            krf = k_raw[0].float()
            eps = getattr(a.k_norm, "variance_epsilon", getattr(a.k_norm, "eps", 1e-6))
            kx = (krf * torch.rsqrt(krf.pow(2).mean(-1, keepdim=True) + eps)).transpose(0, 1)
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
                kx, base_bits=k_bits, n_outlier=sp.get("n_outlier", 32), blk=BLK,
                rot_type=sp.get("rot_type", "haar"), seed=sp.get("seed", 1337),
                nc=sp.get("nc", True), use_beta_cb=sp.get("use_beta_cb", True),
                exclude_sinks=sp.get("exclude_sinks", True),
            )
        elif method == "tq_prod":
            ky = mkv.quant_turboquant_prod(kx, bits=k_bits, rot_type=sp.get("rot_type", "haar"), seed=sp.get("seed", 1337))
        elif method == "manifold":
            ky = mkv.quant_manifold(
                kx, bits=k_bits, blk=BLK,
                block_center=sp.get("bc", True),
                scale_mode=sp.get("k_scale_mode", "ols"),
                stored_knorm=sp.get("stored_knorm", None),
                exclude_sinks=sp.get("exclude_sinks", True),
                fp16_scales=sp.get("fp16_scales", False),
                fp16_blk=sp.get("fp16_blk", False),
                had_seed=sp.get("seed", 1337),
                rot_type=sp.get("rot_type", "hadamard"),
            )
        else:
            raise ValueError(method)

        ky = ky.transpose(0, 1).to(kp.dtype)[None]
        return a.k_norm(ky) if (k_space == "unit_rms" and self.has_qk_norm) else ky

    def _quant_v(self, v, sp):
        method = sp["method"]
        if method == "exact_split":
            return v
        v_bits = sp.get("v_bits", 2)
        vx = v[0].float().transpose(0, 1)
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
                vx, base_bits=v_bits, n_outlier=sp.get("n_outlier", 32), blk=BLK,
                rot_type=sp.get("rot_type", "haar"), seed=sp.get("seed", 1337),
                nc=sp.get("nc", True), use_beta_cb=sp.get("use_beta_cb", True),
                exclude_sinks=sp.get("exclude_sinks", True),
            )
        elif method == "tq_prod":
            vy = mkv.quant_turboquant_mse(vx, bits=v_bits, rot_type=sp.get("rot_type", "haar"), seed=sp.get("seed", 1337))
        elif method == "manifold":
            vy = mkv.quant_manifold(
                vx, bits=v_bits, blk=BLK,
                block_center=sp.get("bc", True),
                scale_mode=sp.get("v_scale_mode", "rms"),
                exclude_sinks=sp.get("exclude_sinks", True),
                fp16_scales=sp.get("fp16_scales", False),
                fp16_blk=sp.get("fp16_blk", False),
                had_seed=sp.get("seed", 1337),
                rot_type=sp.get("rot_type", "hadamard"),
            )
        else:
            raise ValueError(method)
        return vy.transpose(0, 1).to(v.dtype)[None]

    def _run_attn(self, layer, l, h_norm, cos, sin, kv_cache=None, pos_offset=0):
        a = layer.self_attn
        B, T, _ = h_norm.shape
        dev = h_norm.device
        q = a.q_proj(h_norm).view(B, T, self.Hq, self.D)
        k_raw = a.k_proj(h_norm).view(B, T, self.Hkv, self.D)
        v = a.v_proj(h_norm).view(B, T, self.Hkv, self.D)
        if self.has_qk_norm:
            q = a.q_norm(q)
            kp = a.k_norm(k_raw)
        else:
            kp = k_raw
        qr, k_exact = _apply_rope_pair(q.transpose(1, 2), kp.transpose(1, 2), cos, sin)
        v_exact = v.transpose(1, 2)
        scale = getattr(a, "scaling", self.D ** -0.5)

        if kv_cache is not None and pos_offset > 0:
            kc_prev, vc_prev = kv_cache[l]
            kc = torch.cat((kc_prev, k_exact), dim=2)
            vc = torch.cat((vc_prev, v_exact), dim=2)
            kv_cache[l] = (kc, vc)
            cfg = self.cfg
            if cfg is None:
                o = _ORIG_SDPA(qr, kc.repeat_interleave(self.g, 1).to(qr.dtype), vc.repeat_interleave(self.g, 1).to(qr.dtype), is_causal=False, scale=scale)
            else:
                Tk = kc.shape[2]
                head_specs = [cfg.get((l, kh), {"method": "exact"}) for kh in range(self.Hkv)]
                if all(sp["method"] != "win" for sp in head_specs):
                    o = _ORIG_SDPA(qr, kc.repeat_interleave(self.g, 1).to(qr.dtype), vc.repeat_interleave(self.g, 1).to(qr.dtype), is_causal=False, scale=scale)
                else:
                    outs = []
                    j_all = torch.arange(Tk, device=dev)
                    for kh in range(self.Hkv):
                        sp = head_specs[kh]
                        q_h = qr[:, kh * self.g : (kh + 1) * self.g]
                        k_h = kc[:, kh : kh + 1].expand(-1, self.g, -1, -1).to(qr.dtype)
                        v_h = vc[:, kh : kh + 1].expand(-1, self.g, -1, -1).to(qr.dtype)
                        if sp["method"] == "win":
                            w = sp.get("win", 1024)
                            m = ((j_all >= Tk - w) | (j_all < NSINK))[None, None, None, :]
                            outs.append(_ORIG_SDPA(q_h, k_h, v_h, attn_mask=m, scale=scale))
                        else:
                            outs.append(_ORIG_SDPA(q_h, k_h, v_h, is_causal=False, scale=scale))
                    o = torch.cat(outs, dim=1)
            return a.o_proj(o.transpose(1, 2).reshape(B, T, -1))

        if kv_cache is not None and pos_offset == 0:
            cfg = self.cfg
            q_end = max(0, (T - LAG) // BLK * BLK)
            if cfg is None or q_end == 0:
                kv_cache[l] = (k_exact, v_exact)
                o = _sdpa(qr, k_exact.repeat_interleave(self.g, 1).to(qr.dtype), v_exact.repeat_interleave(self.g, 1).to(qr.dtype), is_causal=True, scale=scale)
                return a.o_proj(o.transpose(1, 2).reshape(B, T, -1))
            k_store = k_exact.clone()
            v_store = v_exact.clone()
            qcache_k, qcache_v = {}, {}
            head_specs = [cfg.get((l, kh), {"method": "exact"}) for kh in range(self.Hkv)]
            for kh, sp in enumerate(head_specs):
                mth = sp["method"]
                if mth in ("exact", "win"):
                    continue
                kk = tuple(sorted(sp.items()))
                if kk not in qcache_k:
                    kq = self._quant_k(a, k_raw[:, :q_end], kp[:, :q_end], sp)
                    _, qcache_k[kk] = _apply_rope_pair(None, kq.transpose(1, 2), cos[:, :q_end], sin[:, :q_end])
                    qcache_v[kk] = self._quant_v(v[:, :q_end], sp).transpose(1, 2)
                s0 = NSINK if sp.get("exact_sinks", True) else 0
                k_store[:, kh, s0:q_end] = qcache_k[kk][:, kh, s0:q_end]
                v_store[:, kh, s0:q_end] = qcache_v[kk][:, kh, s0:q_end]
            kv_cache[l] = (k_store, v_store)
            if all(sp["method"] != "win" for sp in head_specs):
                o = _sdpa(qr, k_store.repeat_interleave(self.g, 1).to(qr.dtype), v_store.repeat_interleave(self.g, 1).to(qr.dtype), is_causal=True, scale=scale)
            else:
                outs = []
                for kh, sp in enumerate(head_specs):
                    q_h = qr[:, kh * self.g : (kh + 1) * self.g]
                    k_h = k_store[:, kh : kh + 1].expand(-1, self.g, -1, -1).to(qr.dtype)
                    v_h = v_store[:, kh : kh + 1].expand(-1, self.g, -1, -1).to(qr.dtype)
                    if sp["method"] == "win":
                        m = self._get_mask(T, "win", dev, win_sz=sp.get("win", 1024))
                        outs.append(_sdpa(q_h, k_h, v_h, attn_mask=m, scale=scale))
                    else:
                        outs.append(_sdpa(q_h, k_h, v_h, is_causal=True, scale=scale))
                o = torch.cat(outs, dim=1)
            return a.o_proj(o.transpose(1, 2).reshape(B, T, -1))

        if self.profile_ws is not None:
            o = _sdpa(qr, k_exact.repeat_interleave(self.g, 1).to(qr.dtype), v_exact.repeat_interleave(self.g, 1).to(qr.dtype), is_causal=True, scale=scale)
            prof_ws = self.profile_ws
            q_tail_s = max(max(prof_ws), T - 2048)
            j_all = torch.arange(T, device=dev)[None]
            wo_w = a.o_proj.weight.float()
            for kh in range(self.Hkv):
                q_h = qr[0, kh * self.g : (kh + 1) * self.g, q_tail_s:]
                k_h = k_exact[0, kh : kh + 1]
                v_h = v_exact[0, kh : kh + 1]
                wo_blk = wo_w[:, kh * self.g * self.D : (kh + 1) * self.g * self.D]
                acc_proj = {w: 0.0 for w in prof_ws}
                acc_raw = {w: 0.0 for w in prof_ws}
                cnt = 0
                for s in range(0, q_h.shape[1], 256):
                    e = min(s + 256, q_h.shape[1])
                    i_c = torch.arange(q_tail_s + s, q_tail_s + e, device=dev)[:, None]
                    sc = torch.matmul(q_h[:, s:e].float(), k_h.float().transpose(-1, -2)) * scale
                    sc.masked_fill_((j_all > i_c).unsqueeze(0), float("-inf"))
                    p = torch.softmax(sc, dim=-1)
                    for w in prof_ws:
                        far = ((i_c - j_all >= w) & (j_all >= NSINK)).unsqueeze(0)
                        o_far = torch.matmul(p.masked_fill(~far, 0.0), v_h.float())
                        acc_raw[w] += float(o_far.norm(dim=-1).mean(dim=0).sum().item())
                        o_flat = o_far.transpose(0, 1).reshape(e - s, self.g * self.D)
                        acc_proj[w] += float(F.linear(o_flat, wo_blk).norm(dim=-1).sum().item())
                    cnt += (e - s)
                for w in prof_ws:
                    self.head_scores_proj.setdefault((w, l, kh), []).append(acc_proj[w] / max(1, cnt))
                    self.head_scores_raw.setdefault((w, l, kh), []).append(acc_raw[w] / max(1, cnt))
            return a.o_proj(o.transpose(1, 2).reshape(B, T, -1))

        cfg = self.cfg
        if cfg is None:
            o = _sdpa(qr, k_exact.repeat_interleave(self.g, 1).to(qr.dtype), v_exact.repeat_interleave(self.g, 1).to(qr.dtype), is_causal=True, scale=scale)
            return a.o_proj(o.transpose(1, 2).reshape(B, T, -1))

        head_specs = [cfg.get((l, kh), {"method": "exact"}) for kh in range(self.Hkv)]
        first_sp = head_specs[0]
        if all(sp == first_sp for sp in head_specs):
            mth = first_sp["method"]
            if mth == "exact":
                k_ex = k_exact.repeat_interleave(self.g, 1).to(qr.dtype)
                v_ex = v_exact.repeat_interleave(self.g, 1).to(qr.dtype)
                o = mkv.sdpa_streaming_quant(qr, k_ex, v_ex, None, None, blk=BLK, lag=LAG, nsink=NSINK, scale=scale, sdpa_fn=_ORIG_SDPA)
            elif mth == "win":
                win_sz = first_sp.get("win", 1024)
                k_h = k_exact.repeat_interleave(self.g, 1).to(qr.dtype)
                v_h = v_exact.repeat_interleave(self.g, 1).to(qr.dtype)
                if T > 12000:
                    o = self._sdpa_win_long(qr, k_h, v_h, win_sz, scale)
                else:
                    o = _sdpa(qr, k_h, v_h, attn_mask=self._get_mask(T, "win", dev, win_sz=win_sz), scale=scale)
            else:
                kq_all = self._quant_k(a, k_raw, kp, first_sp)
                _, k_qu = _apply_rope_pair(None, kq_all.transpose(1, 2), cos, sin)
                v_qu = self._quant_v(v, first_sp).transpose(1, 2)
                k_ex = k_exact.repeat_interleave(self.g, 1).to(qr.dtype)
                v_ex = v_exact.repeat_interleave(self.g, 1).to(qr.dtype)
                k_qu = k_qu.repeat_interleave(self.g, 1).to(qr.dtype)
                v_qu = v_qu.repeat_interleave(self.g, 1).to(qr.dtype)
                ex_sinks = first_sp.get("exact_sinks", True)
                o = mkv.sdpa_streaming_quant(qr, k_ex, v_ex, k_qu, v_qu, blk=BLK, lag=LAG, nsink=NSINK, exact_sinks=ex_sinks, scale=scale, sdpa_fn=_ORIG_SDPA)
                del k_qu, v_qu
            return a.o_proj(o.transpose(1, 2).reshape(B, T, -1))

        qcache_k, qcache_v = {}, {}
        outs = []
        for kh, sp in enumerate(head_specs):
            q_h = qr[:, kh * self.g : (kh + 1) * self.g]
            mth = sp["method"]
            if mth == "exact":
                k_h = k_exact[:, kh : kh + 1].expand(-1, self.g, -1, -1).to(qr.dtype)
                v_h = v_exact[:, kh : kh + 1].expand(-1, self.g, -1, -1).to(qr.dtype)
                outs.append(mkv.sdpa_streaming_quant(q_h, k_h, v_h, None, None, blk=BLK, lag=LAG, nsink=NSINK, scale=scale, sdpa_fn=_ORIG_SDPA))
            elif mth == "win":
                win_sz = sp.get("win", 1024)
                k_h = k_exact[:, kh : kh + 1].expand(-1, self.g, -1, -1).to(qr.dtype)
                v_h = v_exact[:, kh : kh + 1].expand(-1, self.g, -1, -1).to(qr.dtype)
                if T > 12000:
                    outs.append(self._sdpa_win_long(q_h, k_h, v_h, win_sz, scale))
                else:
                    outs.append(_sdpa(q_h, k_h, v_h, attn_mask=self._get_mask(T, "win", dev, win_sz=win_sz), scale=scale))
            else:
                kk = tuple(sorted(sp.items()))
                if kk not in qcache_k:
                    kq_all = self._quant_k(a, k_raw, kp, sp)
                    _, qcache_k[kk] = _apply_rope_pair(None, kq_all.transpose(1, 2), cos, sin)
                    qcache_v[kk] = self._quant_v(v, sp).transpose(1, 2)
                k_ex = k_exact[:, kh : kh + 1].expand(-1, self.g, -1, -1).to(qr.dtype)
                v_ex = v_exact[:, kh : kh + 1].expand(-1, self.g, -1, -1).to(qr.dtype)
                k_qu = qcache_k[kk][:, kh : kh + 1].expand(-1, self.g, -1, -1).to(qr.dtype)
                v_qu = qcache_v[kk][:, kh : kh + 1].expand(-1, self.g, -1, -1).to(qr.dtype)
                ex_sinks = sp.get("exact_sinks", True)
                outs.append(mkv.sdpa_streaming_quant(q_h, k_ex, v_ex, k_qu, v_qu, blk=BLK, lag=LAG, nsink=NSINK, exact_sinks=ex_sinks, scale=scale, sdpa_fn=_ORIG_SDPA))
        o = torch.cat(outs, dim=1)
        return a.o_proj(o.transpose(1, 2).reshape(B, T, -1))

    def forward_hidden(self, input_ids: torch.Tensor, kv_cache=None, pos_offset: int = 0) -> torch.Tensor:
        B, T = input_ids.shape
        h = self.lm.embed_tokens(input_ids)
        pos_ids = torch.arange(pos_offset, pos_offset + T, device=h.device).unsqueeze(0)
        cos, sin = self.lm.rotary_emb(h, pos_ids)
        for l in range(self.L):
            layer = self.lm.layers[l]
            offloaded = (l >= self.n_gpu_layers)
            if offloaded:
                layer.to("cuda", non_blocking=True)
            residual = h
            h_norm = layer.input_layernorm(h)
            attn_out = self._run_attn(layer, l, h_norm, cos, sin, kv_cache=kv_cache, pos_offset=pos_offset)
            h = residual + attn_out
            residual = h
            h_norm2 = layer.post_attention_layernorm(h)
            if T > 2048:
                h = residual + torch.cat([layer.mlp(h_norm2[:, s : min(s + 2048, T)]) for s in range(0, T, 2048)], dim=1)
            else:
                h = residual + layer.mlp(h_norm2)
            if offloaded:
                layer.to("cpu", non_blocking=True)
        return self.lm.norm(h)

    def lm_head_logits(self, h_slice: torch.Tensor) -> torch.Tensor:
        if not self.full_gpu:
            self.model.lm_head.to("cuda", non_blocking=True)
        out = self.model.lm_head(h_slice).float()
        if not self.full_gpu:
            self.model.lm_head.to("cpu", non_blocking=True)
        return out


def build_ref(runner: DenseModelRunner, docs, eval_tail=2048):
    runner.cfg = {(l, kh): {"method": "exact"} for l in range(runner.L) for kh in range(runner.Hkv)}
    runner.profile_ws = None
    ref_lps, ref_nlls = [], []
    with torch.no_grad():
        for x in docs:
            T = x.shape[1]
            h = runner.forward_hidden(x)[0, T - eval_tail - 1 : T - 1]
            tgt = x[0, T - eval_tail :]
            lps, nlls = [], []
            for s in range(0, eval_tail, 256):
                e = min(s + 256, eval_tail)
                lp = F.log_softmax(runner.lm_head_logits(h[s:e]), dim=-1)
                nlls.append(-lp.gather(1, tgt[s:e, None])[:, 0].cpu())
                lps.append(lp.half().cpu())
                del lp
            ref_nlls.append(torch.cat(nlls)); ref_lps.append(torch.cat(lps))
            del h
    runner.cfg = {(l, kh): {"method": "win", "win": 256} for l in range(runner.L) for kh in range(runner.Hkv)}
    key_masks, drop_nlls, drop_dkces_per_doc = [], [], []
    with torch.no_grad():
        for idx, x in enumerate(docs):
            T = x.shape[1]
            h = runner.forward_hidden(x)[0, T - eval_tail - 1 : T - 1]
            tgt = x[0, T - eval_tail :]
            nlls = []
            for s in range(0, eval_tail, 256):
                e = min(s + 256, eval_tail)
                lp = F.log_softmax(runner.lm_head_logits(h[s:e]), dim=-1)
                nlls.append(-lp.gather(1, tgt[s:e, None])[:, 0].cpu())
                del lp
            nll = torch.cat(nlls)
            drop_nlls.append(nll)
            km = (nll - ref_nlls[idx]) > 1.0
            key_masks.append(km)
            drop_dkces_per_doc.append(float((nll[km] - ref_nlls[idx][km]).mean().item()) if int(km.sum()) > 0 else 1.0)
            del h
    drop_dkce = float(torch.cat([d[m] - r[m] for d, r, m in zip(drop_nlls, ref_nlls, key_masks)]).mean().item())
    return ref_lps, ref_nlls, key_masks, drop_dkces_per_doc, float(torch.cat(ref_nlls).mean().item()), drop_dkce


def eval_per_doc(runner: DenseModelRunner, docs, ref_lps, ref_nlls, key_masks, drop_dkces_per_doc, cfg, eval_tail=2048):
    runner.cfg = cfg
    runner.profile_ws = None
    doc_dce, doc_kl, doc_dkce, doc_krec, doc_n_key = [], [], [], [], []
    tot_kce = tot_ref_kce = 0.0
    tot_k = 0
    with torch.no_grad():
        for idx, x in enumerate(docs):
            T = x.shape[1]
            h = runner.forward_hidden(x)[0, T - eval_tail - 1 : T - 1]
            tgt = x[0, T - eval_tail :]
            nlls, kls = [], []
            for s in range(0, eval_tail, 256):
                e = min(s + 256, eval_tail)
                lp = F.log_softmax(runner.lm_head_logits(h[s:e]), dim=-1)
                nll = -lp.gather(1, tgt[s:e, None])[:, 0]
                rlp = ref_lps[idx][s:e].to(lp.device, dtype=torch.float32)
                kl = (rlp.exp() * (rlp - lp)).sum(dim=-1)
                nlls.append(nll.cpu()); kls.append(kl.cpu())
                del lp, nll, kl
            del h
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
        "doc_dce": doc_dce,
        "doc_kl": doc_kl,
        "doc_dkce": doc_dkce,
        "doc_krec": doc_krec,
        "doc_n_key": doc_n_key,
        "dce_ci": mkv.t_ci(doc_dce),
        "dce_bca": mkv.bootstrap_ci(doc_dce),
        "kl_ci": mkv.t_ci(doc_kl),
        "kl_bca": mkv.bootstrap_ci(doc_kl),
        "dkce_pooled": pooled_dkce,
        "dkce_ci": mkv.t_ci(doc_dkce),
        "krec_ci": mkv.t_ci(doc_krec),
    }


def cached_generate(runner: DenseModelRunner, pids: List[int], max_new: int) -> List[int]:
    kv_cache = [None] * runner.L
    x = torch.tensor([pids], dtype=torch.long, device="cuda")
    with torch.no_grad():
        h = runner.forward_hidden(x, kv_cache=kv_cache, pos_offset=0)
        nxt = int(runner.lm_head_logits(h[0, -1:]).argmax(-1).item())
        gen = [nxt]
        pos = len(pids)
        for _ in range(max_new - 1):
            t1 = torch.tensor([[nxt]], dtype=torch.long, device="cuda")
            h1 = runner.forward_hidden(t1, kv_cache=kv_cache, pos_offset=pos)
            nxt = int(runner.lm_head_logits(h1[0, -1:]).argmax(-1).item())
            gen.append(nxt)
            pos += 1
    del kv_cache
    return gen


def eval_adversarial_dense(runner: DenseModelRunner, tok, arm_cfgs):
    NOISE = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
    nc_items = []
    for idx in range(16):
        rng = random.Random(7000 + idx)
        codes = [f"{rng.randint(1000, 9999)}" for _ in range(16)]
        lines = [f"Record vault-A7X{k+1:02d} has verification pin {codes[k]}." for k in range(16)]
        tk = rng.randrange(16)
        prompt = f"{NOISE * 120}\n" + "\n".join(lines) + f"\n{NOISE * 360}\n\nQuestion: What is the verification pin of vault-A7X{tk+1:02d}?\nAnswer: The verification pin of vault-A7X{tk+1:02d} is"
        nc_items.append((tok(prompt)["input_ids"], codes[tk], set(codes) - {codes[tk]}))
    ood_items = []
    for idx in range(10):
        rng = random.Random(8000 + idx)
        recs = []
        ti = rng.randrange(20, 140)
        tkey = tval = ""
        for j in range(180):
            k = f"node_{rng.randrange(16**6):06x}"
            v = f"{rng.randrange(16**8):08x}"
            if j == ti:
                tkey, tval = k, v
            recs.append(json.dumps({"id": j, "key": k, "token": v, "crc": f"{rng.randrange(16**4):04x}"}))
        prompt = "[\n" + ",\n".join(recs) + f"\n]\n\nQuestion: For key \"{tkey}\", what is the exact \"token\" value?\nAnswer: \""
        ood_items.append((tok(prompt)["input_ids"], tval))

    out = {"near_collision": {}, "structured_ood": {}}
    for name, cfg in arm_cfgs:
        runner.cfg = cfg
        runner.profile_ws = None
        nc_hit = nc_coll = 0
        for pids, ans, distractors in nc_items:
            gen = tok.decode(cached_generate(runner, pids, max_new=8))
            if ans in gen:
                nc_hit += 1
            elif any(d in gen for d in distractors):
                nc_coll += 1
        ood_hit = 0
        for pids, ans in ood_items:
            gen = tok.decode(cached_generate(runner, pids, max_new=14))
            if ans in gen:
                ood_hit += 1
        out["near_collision"][name] = {"hits": nc_hit, "collisions": nc_coll, "n": len(nc_items)}
        out["structured_ood"][name] = {"hits": ood_hit, "n": len(ood_items)}
        print(f"  ADV {name:<28}: near-coll={nc_hit}/{len(nc_items)} (coll={nc_coll}) | struct-OOD={ood_hit}/{len(ood_items)}", flush=True)
    return out


def eval_ruler_cached(runner: DenseModelRunner, tok, ruler_items, arm_cfgs, max_new=64):
    out = {}
    for name, cfg in arm_cfgs:
        runner.cfg = cfg
        runner.profile_ws = None
        by_task = {}
        tot_exact = 0
        tot_rec = 0.0
        for it in ruler_items:
            gen_ids = cached_generate(runner, it["ids"], max_new=max_new)
            txt = tok.decode(gen_ids)
            ans_list = [str(a) for a in it["answers"]]
            rec = sum(1 for a in ans_list if a in txt) / max(1, len(ans_list))
            exact = int(rec == 1.0)
            tot_exact += exact; tot_rec += rec
            t = it["task"]
            by_task.setdefault(t, [0, 0])
            by_task[t][0] += exact; by_task[t][1] += 1
        out[name] = {"exact": tot_exact, "mean_recall": tot_rec / len(ruler_items), "n": len(ruler_items), "max_new": max_new, "by_task": by_task}
        print(f"  RULER {name:<28}: {tot_exact}/{len(ruler_items)} (rec={100*tot_rec/len(ruler_items):.1f}%) | {by_task}", flush=True)
    return out


def cfg_bytes_all(runner: DenseModelRunner, cfg):
    specs = [cfg.get((l, kh), {"method": "exact"}) for l in range(runner.L) for kh in range(runner.Hkv)]
    nom, eff8 = mkv.effective_bytes(specs, 8192)
    _, eff32 = mkv.effective_bytes(specs, 32768)
    return round(nom, 2), round(eff8, 2), round(eff32, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ruler", default=None)
    ap.add_argument("--n-eval", type=int, default=18)
    ap.add_argument("--n-32k", type=int, default=6)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    cc = torch.cuda.get_device_capability(0)
    use_dtype = torch.bfloat16 if cc[0] >= 8 else torch.float16
    print(f"Loading {args.model} in {use_dtype} (cc={cc})...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=use_dtype, trust_remote_code=True, attn_implementation="sdpa", low_cpu_mem_usage=True
    ).eval()
    runner = DenseModelRunner(model)

    pack = torch.load(args.pack, map_location="cpu", weights_only=False)
    calib_docs = [torch.tensor([d[:8192]], dtype=torch.long, device="cuda") for d in pack["calib"]]
    stride = max(1, len(pack["eval_8k"]) // args.n_eval)
    eval_8k = [torch.tensor([pack["eval_8k"][i][:8192]], dtype=torch.long, device="cuda") for i in range(0, len(pack["eval_8k"]), stride)][: args.n_eval]
    eval_8k_doms = [pack["eval_8k_domains"][i] for i in range(0, len(pack["eval_8k"]), stride)][: args.n_eval]
    eval_32k, eval_32k_doms = [], []
    if args.n_32k > 0 and pack.get("eval_32k"):
        stride32 = max(1, len(pack["eval_32k"]) // args.n_32k)
        eval_32k = [torch.tensor([pack["eval_32k"][i][:32768]], dtype=torch.long, device="cuda") for i in range(0, len(pack["eval_32k"]), stride32)][: args.n_32k]
        eval_32k_doms = [pack["eval_32k_domains"][i] for i in range(0, len(pack["eval_32k"]), stride32)][: args.n_32k]

    n_heads = runner.L * runner.Hkv
    stock_bpt = n_heads * 512

    existing = {}
    if args.resume and os.path.exists(args.out):
        with open(args.out) as f:
            existing = json.load(f)
        print(f"[RESUME] Loaded {args.out}: {len(existing.get('eval_8k', {}))} 8K arms", flush=True)

    # 1. Unified Disjoint Profiling on 6 calib docs (W=256 and W=1024)
    if existing.get("ranked_heads_proj_w256"):
        ranked_proj_w256 = existing["ranked_heads_proj_w256"]
        ranked_proj_w1024 = existing["ranked_heads_proj_w1024"]
        ranked_raw_w256 = existing["ranked_heads_raw_w256"]
    else:
        print(f"\n=== STEP 1: DISJOINT 1-PASS PROFILING ({len(calib_docs)} calib docs x 8K, {n_heads} heads) ===", flush=True)
        runner.cfg = None; runner.profile_ws = (256, 1024); runner.head_scores_proj = {}; runner.head_scores_raw = {}
        with torch.no_grad():
            for x in calib_docs:
                _ = runner.forward_hidden(x)
        runner.profile_ws = None
        ranked_proj_w256 = sorted([(l, kh, float(np.mean(runner.head_scores_proj[(256, l, kh)]))) for l in range(runner.L) for kh in range(runner.Hkv)], key=lambda r: r[2])
        ranked_proj_w1024 = sorted([(l, kh, float(np.mean(runner.head_scores_proj[(1024, l, kh)]))) for l in range(runner.L) for kh in range(runner.Hkv)], key=lambda r: r[2])
        ranked_raw_w256 = sorted([(l, kh, float(np.mean(runner.head_scores_raw[(256, l, kh)]))) for l in range(runner.L) for kh in range(runner.Hkv)], key=lambda r: r[2])

    def all_h(sp):
        return {(l, kh): sp for l in range(runner.L) for kh in range(runner.Hkv)}

    def skip_fl(sp):
        return {(l, kh): ({"method": "exact"} if l in (0, runner.L - 1) else sp) for l in range(runner.L) for kh in range(runner.Hkv)}

    def tiered(order, n3, s3, n2, s2, n1, s1, win_sz=1024):
        cfg = {(l, kh): {"method": "win", "win": win_sz, "exact_sinks": True} for l in range(runner.L) for kh in range(runner.Hkv)}
        idx = n_heads
        for _ in range(n3):
            idx -= 1; l, kh, _ = order[idx]; cfg[(l, kh)] = s3
        for _ in range(n2):
            idx -= 1; l, kh, _ = order[idx]; cfg[(l, kh)] = s2
        for _ in range(n1):
            idx -= 1; l, kh, _ = order[idx]; cfg[(l, kh)] = s1
        return cfg

    S_EXACT_SPLIT = {"method": "exact_split", "exact_sinks": True}
    S_INT8 = {"method": "int8", "k_bits": 8, "v_bits": 8, "exact_sinks": True}
    S_FP8 = {"method": "fp8", "k_bits": 8, "v_bits": 8, "exact_sinks": True}
    S_KIVI_G32 = {"method": "kivi", "k_bits": 2, "v_bits": 2, "k_blk": 32, "v_group": 32, "exact_sinks": True, "exclude_sinks": True}
    S_KIVI_G256 = {"method": "kivi", "k_bits": 2, "v_bits": 2, "k_blk": 256, "v_group": 128, "exact_sinks": True, "exclude_sinks": True}
    S_KVQ_1P_22 = {"method": "kvquant", "k_bits": 2, "v_bits": 2, "outlier_frac": 0.01, "exact_sinks": True, "exclude_sinks": True}
    S_KVQ_0P_22 = {"method": "kvquant", "k_bits": 2, "v_bits": 2, "outlier_frac": 0.0, "exact_sinks": True, "exclude_sinks": True}
    S_TQM_HAD_22 = {"method": "tq_mse", "k_bits": 2, "v_bits": 2, "rot_type": "hadamard", "nc": False, "use_beta_cb": False, "exact_sinks": True}
    S_TQM_HAAR_22 = {"method": "tq_mse", "k_bits": 2, "v_bits": 2, "rot_type": "haar", "nc": False, "exact_sinks": True}
    S_TQM_NC_22 = {"method": "tq_mse", "k_bits": 2, "v_bits": 2, "rot_type": "haar", "nc": True, "exact_sinks": True}
    S_TQ_OUT_25 = {"method": "tq_outlier", "k_bits": 2, "v_bits": 2, "n_outlier": 32, "rot_type": "haar", "nc": True, "exact_sinks": True}
    S_TQP_22 = {"method": "tq_prod", "k_bits": 2, "v_bits": 2, "rot_type": "haar", "exact_sinks": True}
    S_TQM_NC_32 = {"method": "tq_mse", "k_bits": 3, "v_bits": 2, "rot_type": "haar", "nc": True, "exact_sinks": True}
    S_TQM_NC_33 = {"method": "tq_mse", "k_bits": 3, "v_bits": 3, "rot_type": "haar", "nc": True, "exact_sinks": True}
    S_TQ_OUT_35 = {"method": "tq_outlier", "k_bits": 3, "v_bits": 3, "n_outlier": 32, "rot_type": "haar", "nc": True, "exact_sinks": True}
    S_TQM_NC_43 = {"method": "tq_mse", "k_bits": 4, "v_bits": 3, "rot_type": "haar", "nc": True, "exact_sinks": True}
    S_TQM_NC_44 = {"method": "tq_mse", "k_bits": 4, "v_bits": 4, "rot_type": "haar", "nc": True, "exact_sinks": True}

    # Strictly honest ManifoldKV specs:
    #   - QK-norm (Qwen3): pre-k_norm unit_rms + re-apply k_norm (0 extra B -> 69 B/head @ 2b/2b)
    #   - Non-QK-norm (Llama): primary uses explicitly stored fp8 key norm (+1 B -> 70 B/head @ 2b/2b, exact parity with KIVI/TQ-Prod)
    #     AND we also evaluate 0-extra-B k_rms_match (69 B/head) and stored fp16 key norm (+2 B -> 71 B/head)!
    k_sp = "unit_rms" if runner.has_qk_norm else "postkn"
    k_sc_mode = "ols" if runner.has_qk_norm else "rms"
    k_stored = None if runner.has_qk_norm else "fp8"
    S_M21 = {"method": "manifold", "k_bits": 2, "v_bits": 1, "k_space": k_sp, "k_scale_mode": k_sc_mode, "stored_knorm": k_stored, "bc": True, "v_scale_mode": "rms", "exact_sinks": True, "exclude_sinks": True}
    S_M22 = {"method": "manifold", "k_bits": 2, "v_bits": 2, "k_space": k_sp, "k_scale_mode": k_sc_mode, "stored_knorm": k_stored, "bc": True, "v_scale_mode": "rms", "exact_sinks": True, "exclude_sinks": True}
    S_M32 = {"method": "manifold", "k_bits": 3, "v_bits": 2, "k_space": k_sp, "k_scale_mode": k_sc_mode, "stored_knorm": k_stored, "bc": True, "v_scale_mode": "rms", "exact_sinks": True, "exclude_sinks": True}
    S_M33 = {"method": "manifold", "k_bits": 3, "v_bits": 3, "k_space": k_sp, "k_scale_mode": k_sc_mode, "stored_knorm": k_stored, "bc": True, "v_scale_mode": "rms", "exact_sinks": True, "exclude_sinks": True}
    S_M43 = {"method": "manifold", "k_bits": 4, "v_bits": 3, "k_space": k_sp, "k_scale_mode": k_sc_mode, "stored_knorm": k_stored, "bc": True, "v_scale_mode": "rms", "exact_sinks": True, "exclude_sinks": True}
    S_M44 = {"method": "manifold", "k_bits": 4, "v_bits": 4, "k_space": k_sp, "k_scale_mode": k_sc_mode, "stored_knorm": k_stored, "bc": True, "v_scale_mode": "rms", "exact_sinks": True, "exclude_sinks": True}

    print(f"\n=== STEP 2: HELD-OUT {len(eval_8k)} x 8K (6 DOMAINS) ===", flush=True)
    r_lp8, r_nll8, km8, dd8, sce8, drop_dk8 = build_ref(runner, eval_8k, eval_tail=2048)
    print(f"STOCK 8K ({len(eval_8k)} docs) CE={sce8:.4f} | key_toks={sum(int(m.sum()) for m in km8)} | drop_dkCE=+{drop_dk8:.4f}", flush=True)

    n50 = n_heads // 2
    n25 = n_heads // 4
    n33 = n_heads // 3

    arms_8k = [
        ("ref_exact_split", all_h(S_EXACT_SPLIT)),
        ("ref_int8_q8_kv", all_h(S_INT8)),
        ("ref_fp8_kv", all_h(S_FP8)),
        # 2-bit family
        ("all_kivi_native_g32_2b2b", all_h(S_KIVI_G32)),
        ("all_kivi_g256_2b2b", all_h(S_KIVI_G256)),
        ("all_kvquant_1pct_2b2b", all_h(S_KVQ_1P_22)),
        ("all_tq_mse_had_2b2b", all_h(S_TQM_HAD_22)),
        ("all_tq_mse_haar_2b2b", all_h(S_TQM_HAAR_22)),
        ("all_tq_mse_nc_2b2b", all_h(S_TQM_NC_22)),
        ("all_tq_mse_nc_skipfl_2b2b", skip_fl(S_TQM_NC_22)),
        ("all_tq_outlier_2p5b", all_h(S_TQ_OUT_25)),
        ("all_tq_mse_bc_2b2b", all_h({**S_TQM_NC_22, "bc": True})),
        ("all_manifold_2b1b", all_h(S_M21)),
        ("all_manifold_2b2b", all_h(S_M22)),
        ("all_manifold_2b2b_seed2026", all_h({**S_M22, "seed": 2026})),
        ("all_manifold_2b2b_seed9999", all_h({**S_M22, "seed": 9999})),
        # 3-bit & 4-bit family
        ("all_manifold_3b2b", all_h(S_M32)),
        ("all_tq_mse_nc_3b3b", all_h(S_TQM_NC_33)),
        ("all_tq_mse_nc_skipfl_3b3b", skip_fl(S_TQM_NC_33)),
        ("all_tq_outlier_3p5b", all_h(S_TQ_OUT_35)),
        ("all_manifold_3b3b", all_h(S_M33)),
        ("all_manifold_4b3b", all_h(S_M43)),
        ("all_tq_mse_nc_4b4b", all_h(S_TQM_NC_44)),
        ("all_tq_mse_nc_skipfl_4b4b", skip_fl(S_TQM_NC_44)),
        ("all_kvquant_1pct_4b4b", all_h({**S_KVQ_1P_22, "k_bits": 4, "v_bits": 4})),
        ("all_manifold_4b4b", all_h(S_M44)),
    ]
    if runner.has_qk_norm:
        arms_8k += [
            # Deciding mechanism ablations on QK-norm (Qwen3)!
            ("all_tq_mse_prekn_2b2b", all_h({**S_TQM_NC_22, "k_space": "unit_rms"})),
            ("all_kivi_g256_prekn_2b2b", all_h({**S_KIVI_G256, "k_space": "unit_rms"})),
            ("abl_2b2b_postkn", all_h({**S_M22, "k_space": "postkn", "stored_knorm": None})),
            ("abl_2b2b_postkn_knfp16", all_h({**S_M22, "k_space": "postkn", "stored_knorm": "fp16"})),
        ]
    else:
        arms_8k += [
            # Honest key-norm accounting ablations on non-QK-norm (Llama)!
            ("all_manifold_2b2b_0b_rms", all_h({**S_M22, "stored_knorm": None, "k_scale_mode": "rms"})),
            ("all_manifold_2b2b_0b_ols", all_h({**S_M22, "stored_knorm": None, "k_scale_mode": "ols"})),
            ("all_manifold_2b2b_knfp16", all_h({**S_M22, "stored_knorm": "fp16"})),
            ("all_manifold_3b3b_0b_rms", all_h({**S_M33, "stored_knorm": None, "k_scale_mode": "rms"})),
            ("all_manifold_4b4b_0b_rms", all_h({**S_M44, "stored_knorm": None, "k_scale_mode": "rms"})),
        ]
    arms_8k += [
        ("abl_2b2b_nobc", all_h({**S_M22, "bc": False})),
        ("abl_2b2b_vscale_ols", all_h({**S_M22, "v_scale_mode": "ols"})),
        ("abl_2b2b_vscale_unbiased", all_h({**S_M22, "v_scale_mode": "unbiased"})),
        ("abl_2b2b_no_sink_exact", all_h({**S_M22, "exact_sinks": False, "exclude_sinks": True})),
        ("abl_2b2b_no_sink_excl", all_h({**S_M22, "exact_sinks": True, "exclude_sinks": False})),
        ("abl_2b2b_no_f1_both", all_h({**S_M22, "exact_sinks": False, "exclude_sinks": False})),
        # Tiered 50% & 67%
        ("tiered50_kivi_g256_w1024", tiered(ranked_proj_w256, n50, S_KIVI_G256, 0, S_KIVI_G256, 0, S_KIVI_G256, win_sz=1024)),
        ("tiered50_tq_nc_w1024", tiered(ranked_proj_w256, n50, S_TQM_NC_22, 0, S_TQM_NC_22, 0, S_TQM_NC_22, win_sz=1024)),
        ("manifold_tier50_w1024", tiered(ranked_proj_w256, n25, S_M32, 0, S_M22, n50 - n25, S_M21, win_sz=1024)),
        ("manifold_tier67_w1024", tiered(ranked_proj_w256, n33, S_M32, n33, S_M22, 0, S_M21, win_sz=1024)),
    ]

    res = {
        "model": args.model,
        "dtype": str(use_dtype),
        "L": runner.L,
        "Hkv": runner.Hkv,
        "has_qk_norm": runner.has_qk_norm,
        "stock_bpt": stock_bpt,
        "eval_tail": 2048,
        "key_drop_w": 256,
        "n_calib": len(calib_docs),
        "ranked_heads_proj_w256": ranked_proj_w256,
        "ranked_heads_proj_w1024": ranked_proj_w1024,
        "ranked_heads_raw_w256": ranked_raw_w256,
        "eval_8k_domains": eval_8k_doms,
        "eval_32k_domains": eval_32k_doms,
        "stock_8k_ce": sce8,
        "drop_8k_dkce": drop_dk8,
        "eval_8k": {},
        "eval_32k": {},
        "adversarial": {},
        "ruler": {},
    }

    res["eval_8k"] = existing.get("eval_8k", {})
    res["eval_32k"] = existing.get("eval_32k", {})
    res["adversarial"] = existing.get("adversarial", {})
    res["ruler"] = existing.get("ruler", {})

    print(f"{'ARM':<30} {'NomB':>7} {'Eff8K':>7} {'KL [95% t-CI]':>24} {'dCE':>8} {'KeyRec':>7}", flush=True)
    print("-" * 90, flush=True)
    for name, cfg in arms_8k:
        if name in res["eval_8k"]:
            continue
        nom, eff8, eff32 = cfg_bytes_all(runner, cfg)
        st = eval_per_doc(runner, eval_8k, r_lp8, r_nll8, km8, dd8, cfg, eval_tail=2048)
        km_v, kl_v, kh_v = st["kl_ci"]
        krec = 100.0 * (1.0 - st["dkce_pooled"] / max(1e-6, drop_dk8))
        st["bpt"] = nom; st["eff_bpt_8k"] = eff8; st["eff_bpt_32k"] = eff32; st["krec"] = krec
        res["eval_8k"][name] = st
        print(f"{name:<30} {nom:>7.0f} {eff8:>7.0f} {km_v:>7.5f} [{kl_v:.5f},{kh_v:.5f}] {st['dce_ci'][0]:>+8.4f} {krec:>6.1f}%", flush=True)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)
    print(f"[CKPT] Saved Step 2 ({time.time()-t0:.1f}s)", flush=True)

    # 3. Dense 32K evaluation (6 x 32K, 1/domain)
    if eval_32k:
        print(f"\n=== STEP 3: HELD-OUT {len(eval_32k)} x 32K ({eval_32k_doms}) ===", flush=True)
        r_lp32, r_nll32, km32, dd32, sce32, drop_dk32 = build_ref(runner, eval_32k, eval_tail=2048)
        res["stock_32k_ce"] = sce32; res["drop_32k_dkce"] = drop_dk32
        arms_32k = [
            ("all_kivi_g256_2b2b", all_h(S_KIVI_G256)),
            ("all_tq_mse_nc_skipfl_2b2b", skip_fl(S_TQM_NC_22)),
            ("all_manifold_2b2b", all_h(S_M22)),
            ("all_manifold_3b2b", all_h(S_M32)),
            ("manifold_tier50_w1024", tiered(ranked_proj_w256, n25, S_M32, 0, S_M22, n50 - n25, S_M21, win_sz=1024)),
            ("manifold_tier67_w1024", tiered(ranked_proj_w256, n33, S_M32, n33, S_M22, 0, S_M21, win_sz=1024)),
        ]
        for name, cfg in arms_32k:
            if name in res["eval_32k"]:
                continue
            nom, eff8, eff32 = cfg_bytes_all(runner, cfg)
            st = eval_per_doc(runner, eval_32k, r_lp32, r_nll32, km32, dd32, cfg, eval_tail=2048)
            krec = 100.0 * (1.0 - st["dkce_pooled"] / max(1e-6, drop_dk32))
            st["bpt"] = nom; st["eff_bpt_8k"] = eff8; st["eff_bpt_32k"] = eff32; st["krec"] = krec
            res["eval_32k"][name] = st
            print(f"32K {name:<28} {nom:>7.0f} {eff32:>7.0f} KL={st['kl_ci'][0]:.5f} dCE={st['dce_ci'][0]:+.4f} KeyRec={krec:>5.1f}%", flush=True)
            with open(args.out, "w") as f:
                json.dump(res, f, indent=2)

    # 4. Adversarial Stress Suite & 16-item RULER NIAH
    gen_arms = [
        ("stock", None),
        ("all_kivi_g256_2b2b", all_h(S_KIVI_G256)),
        ("all_tq_mse_nc_skipfl_2b2b", skip_fl(S_TQM_NC_22)),
        ("all_manifold_2b2b", all_h(S_M22)),
        ("all_manifold_3b2b", all_h(S_M32)),
        ("manifold_tier67_w1024", tiered(ranked_proj_w256, n33, S_M32, n33, S_M22, 0, S_M21, win_sz=1024)),
    ]
    if not res["adversarial"]:
        print("\n=== STEP 4: ADVERSARIAL STRESS SUITE (cached exact decode) ===", flush=True)
        res["adversarial"] = eval_adversarial_dense(runner, tok, gen_arms)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)

    if args.ruler and os.path.exists(args.ruler) and not res["ruler"]:
        print("\n=== STEP 5: RULER NIAH (16 items @ 8K, max_new=64) ===", flush=True)
        r_raw = torch.load(args.ruler, map_location="cpu", weights_only=False)
        r_sub = r_raw["items"] if (isinstance(r_raw, dict) and "items" in r_raw) else r_raw
        res["ruler"] = eval_ruler_cached(runner, tok, r_sub, gen_arms, max_new=64)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)

    print(f"\nDONE in {time.time()-t0:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
