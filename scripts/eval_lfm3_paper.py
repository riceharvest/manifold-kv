#!/usr/bin/env python3
"""Paper-grade LFM3-1.7B evaluation suite (v2 — A100 BF16, n=30 held-out 8K, 12x32K,
unified gated ||W_o o_far|| + 6-doc LOH-1 profiling, upstream-faithful TurboQuant/KIVI/KVQuant,
multi-seed Hadamard, 16K 24-item needle, 16-item RULER NIAH, and adversarial stress suite)."""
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

FULL_LAYERS = (2, 6, 10, 14, 18, 22)
QUANT_LAYERS = (6, 10, 14, 22)
BLK, LAG, NSINK = 256, 128, 4
STOCK_BPT = 24 * 512  # 12,288 B/tok across 6 global layers x 4 KV heads

_ORIG_SDPA = F.scaled_dot_product_attention


def _sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, chunk=1024, **kw):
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


F.scaled_dot_product_attention = _sdpa
torch.nn.functional.scaled_dot_product_attention = _sdpa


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


class LFM3PaperHook:
    def __init__(self, model):
        self.lm = model.model
        self.cfg = None
        self.profile_ws: Optional[Tuple[int, ...]] = None
        self.head_scores_raw: Dict[Tuple[int, int, int], List[float]] = {}
        self.head_scores_proj: Dict[Tuple[int, int, int], List[float]] = {}
        self._orig = {}
        self._masks = {}
        for l in FULL_LAYERS:
            a = self.lm.layers[l].self_attn
            self._orig[l] = a.forward
            a.forward = self._make_fwd(a, l)

    def _get_mask(self, T, kind, device, win_sz=256, exact_sinks=True):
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
        elif method in ("orig800h", "orig800h_fixed"):
            ky = mkv.quant_orig800h_k(kx, blk=BLK)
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
        return a.k_norm(ky) if k_space == "unit_rms" else ky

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
            vy = mkv.quant_kivi_v(vx, bits=v_bits, group=sp.get("v_group", 128))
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
        elif method == "orig800h":
            vy = mkv.quant_orig800h_v(vx)
        elif method == "orig800h_fixed":
            vy = mkv.quant_orig800h_v_fixed(vx)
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

    def _sdpa_quant_long(self, q_h, k_ex, v_ex, k_qu, v_qu, ex_sinks, scale, chunk=512):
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

    def _sdpa_win_long(self, q_h, k_h, v_h, win_sz, scale, chunk=1024):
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

    def _make_fwd(self, a, l):
        M = sys.modules[type(a).__module__]
        rope = M.apply_rotary_pos_emb
        hook = self

        def forward(hidden_states, position_embeddings=None, attention_mask=None, past_key_values=None, **kw):
            cfg = hook.cfg
            prof_ws = hook.profile_ws
            if cfg is None and prof_ws is None:
                return hook._orig[l](hidden_states, position_embeddings=position_embeddings, attention_mask=attention_mask, past_key_values=past_key_values, **kw)
            # If past_key_values is used (cached generation!), handle prefill quantization cleanly
            if past_key_values is not None:
                return hook._orig[l](hidden_states, position_embeddings=position_embeddings, attention_mask=attention_mask, past_key_values=past_key_values, **kw)

            B, T, _ = hidden_states.shape
            dev = hidden_states.device
            hsh = (B, T, -1, a.head_dim)
            cos, sin = position_embeddings
            q = a.q_norm(a.q_proj(hidden_states).view(hsh)).transpose(1, 2)
            k_raw = a.k_proj(hidden_states).view(hsh)
            kp = a.k_norm(k_raw)
            v = a.v_proj(hidden_states).view(hsh)
            qr, k_exact = rope(q, kp.transpose(1, 2), cos, sin)
            v_exact = v.transpose(1, 2)
            g = a.num_key_value_groups
            gate_full = torch.sigmoid(a.gate_proj(hidden_states))  # [B, T, Hq]

            if prof_ws is not None:
                o = _sdpa(qr, k_exact.repeat_interleave(g, 1).to(qr.dtype), v_exact.repeat_interleave(g, 1).to(qr.dtype), is_causal=True, scale=a.scaling)
                q_tail_s = max(max(prof_ws), T - 2048)
                j_all = torch.arange(T, device=dev)[None]
                wo_w = a.o_proj.weight.float()
                gate_f = gate_full[0].float()  # [T, Hq]
                for kh in range(4):
                    q_h = qr[0, kh * g : (kh + 1) * g, q_tail_s:]
                    k_h = k_exact[0, kh : kh + 1]
                    v_h = v_exact[0, kh : kh + 1]
                    wo_blk = wo_w[:, kh * g * a.head_dim : (kh + 1) * g * a.head_dim]
                    acc_raw = {w: 0.0 for w in prof_ws}
                    acc_proj = {w: 0.0 for w in prof_ws}
                    cnt = 0
                    for s in range(0, q_h.shape[1], 256):
                        e = min(s + 256, q_h.shape[1])
                        i_c = torch.arange(q_tail_s + s, q_tail_s + e, device=dev)[:, None]
                        sc = torch.matmul(q_h[:, s:e].float(), k_h.float().transpose(-1, -2)) * a.scaling
                        sc.masked_fill_((j_all > i_c).unsqueeze(0), float("-inf"))
                        p = torch.softmax(sc, dim=-1)
                        g_slice = gate_f[q_tail_s + s : q_tail_s + e, kh * g : (kh + 1) * g]  # [Cq, g]
                        for w in prof_ws:
                            far = ((i_c - j_all >= w) & (j_all >= NSINK)).unsqueeze(0)
                            o_far = torch.matmul(p.masked_fill(~far, 0.0), v_h.float())  # [g, Cq, D]
                            acc_raw[w] += float(o_far.norm(dim=-1).mean(dim=0).sum().item())
                            o_gated = (o_far.transpose(0, 1) * g_slice.unsqueeze(-1)).reshape(e - s, g * a.head_dim)
                            proj_far = F.linear(o_gated, wo_blk)
                            acc_proj[w] += float(proj_far.norm(dim=-1).sum().item())
                        cnt += (e - s)
                    for w in prof_ws:
                        hook.head_scores_raw.setdefault((w, l, kh), []).append(acc_raw[w] / max(1, cnt))
                        hook.head_scores_proj.setdefault((w, l, kh), []).append(acc_proj[w] / max(1, cnt))
                return a.o_proj((o.transpose(1, 2) * gate_full.unsqueeze(-1)).reshape(B, T, -1)), None

            head_specs = [cfg.get((l, kh), {"method": "exact"}) for kh in range(4)]
            sp0 = head_specs[0]
            if all(sp == sp0 for sp in head_specs):
                mth = sp0["method"]
                if mth == "exact":
                    k_ex = k_exact.repeat_interleave(g, 1).to(qr.dtype)
                    v_ex = v_exact.repeat_interleave(g, 1).to(qr.dtype)
                    o = mkv.sdpa_streaming_quant(qr, k_ex, v_ex, None, None, blk=BLK, lag=LAG, nsink=NSINK, scale=a.scaling, sdpa_fn=_ORIG_SDPA)
                elif mth == "win":
                    win_sz = sp0.get("win", 256)
                    k_h = k_exact.repeat_interleave(g, 1).to(qr.dtype)
                    v_h = v_exact.repeat_interleave(g, 1).to(qr.dtype)
                    if T > 12000:
                        o = hook._sdpa_win_long(qr, k_h, v_h, win_sz, a.scaling)
                    else:
                        o = _sdpa(qr, k_h, v_h, attn_mask=hook._get_mask(T, "win", dev, win_sz=win_sz), scale=a.scaling)
                else:
                    kq_all = hook._quant_k(a, k_raw, kp, sp0)
                    _, k_qu = rope(q, kq_all.transpose(1, 2), cos, sin)
                    v_qu = hook._quant_v(v, sp0).transpose(1, 2)
                    k_ex = k_exact.repeat_interleave(g, 1).to(qr.dtype)
                    v_ex = v_exact.repeat_interleave(g, 1).to(qr.dtype)
                    k_qu = k_qu.repeat_interleave(g, 1).to(qr.dtype)
                    v_qu = v_qu.repeat_interleave(g, 1).to(qr.dtype)
                    ex_sinks = sp0.get("exact_sinks", True)
                    o = mkv.sdpa_streaming_quant(qr, k_ex, v_ex, k_qu, v_qu, blk=BLK, lag=LAG, nsink=NSINK, exact_sinks=ex_sinks, scale=a.scaling, sdpa_fn=_ORIG_SDPA)
                    del k_qu, v_qu
                return a.o_proj((o.transpose(1, 2) * gate_full.unsqueeze(-1)).reshape(B, T, -1)), None

            qcache_k, qcache_v = {}, {}
            outs = []
            for kh in range(4):
                sp = head_specs[kh]
                q_h = qr[:, kh * g : (kh + 1) * g]
                mth = sp["method"]
                if mth == "exact":
                    k_h = k_exact[:, kh : kh + 1].expand(-1, g, -1, -1).to(qr.dtype)
                    v_h = v_exact[:, kh : kh + 1].expand(-1, g, -1, -1).to(qr.dtype)
                    outs.append(mkv.sdpa_streaming_quant(q_h, k_h, v_h, None, None, blk=BLK, lag=LAG, nsink=NSINK, scale=a.scaling, sdpa_fn=_ORIG_SDPA))
                elif mth == "win":
                    win_sz = sp.get("win", 256)
                    k_h = k_exact[:, kh : kh + 1].expand(-1, g, -1, -1).to(qr.dtype)
                    v_h = v_exact[:, kh : kh + 1].expand(-1, g, -1, -1).to(qr.dtype)
                    if T > 12000:
                        outs.append(hook._sdpa_win_long(q_h, k_h, v_h, win_sz, a.scaling))
                    else:
                        outs.append(_sdpa(q_h, k_h, v_h, attn_mask=hook._get_mask(T, "win", dev, win_sz=win_sz), scale=a.scaling))
                else:
                    kk = tuple(sorted(sp.items()))
                    if kk not in qcache_k:
                        kq_all = hook._quant_k(a, k_raw, kp, sp)
                        _, qcache_k[kk] = rope(q, kq_all.transpose(1, 2), cos, sin)
                        qcache_v[kk] = hook._quant_v(v, sp).transpose(1, 2)
                    k_ex = k_exact[:, kh : kh + 1].expand(-1, g, -1, -1).to(qr.dtype)
                    v_ex = v_exact[:, kh : kh + 1].expand(-1, g, -1, -1).to(qr.dtype)
                    k_qu = qcache_k[kk][:, kh : kh + 1].expand(-1, g, -1, -1).to(qr.dtype)
                    v_qu = qcache_v[kk][:, kh : kh + 1].expand(-1, g, -1, -1).to(qr.dtype)
                    ex_sinks = sp.get("exact_sinks", True)
                    outs.append(mkv.sdpa_streaming_quant(q_h, k_ex, v_ex, k_qu, v_qu, blk=BLK, lag=LAG, nsink=NSINK, exact_sinks=ex_sinks, scale=a.scaling, sdpa_fn=_ORIG_SDPA))
            o = torch.cat(outs, dim=1)
            return a.o_proj((o.transpose(1, 2) * gate_full.unsqueeze(-1)).reshape(B, T, -1)), None

        return forward


def eval_per_doc(model, hook, docs, ref_lps, ref_nlls, key_masks, drop_dkces_per_doc, cfg, eval_tail=2048):
    hook.cfg = cfg
    hook.profile_ws = None
    doc_dce, doc_kl, doc_dkce, doc_krec, doc_n_key = [], [], [], [], []
    tot_kce = tot_ref_kce = 0.0
    tot_k = 0
    with torch.no_grad():
        for idx, x in enumerate(docs):
            T = x.shape[1]
            h = model.model(input_ids=x, use_cache=False).last_hidden_state[0, T - eval_tail - 1 : T - 1]
            tgt = x[0, T - eval_tail :]
            nlls, kls = [], []
            for s in range(0, eval_tail, 512):
                e = min(s + 512, eval_tail)
                lp = F.log_softmax(model.lm_head(h[s:e]).float(), dim=-1)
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


def build_ref(model, hook, docs, eval_tail=2048):
    # Use hook's exact path so stock ref and quantized arms share identical attention path!
    hook.cfg = {(l, h): {"method": "exact"} for l in FULL_LAYERS for h in range(4)}
    hook.profile_ws = None
    ref_lps, ref_nlls = [], []
    with torch.no_grad():
        for x in docs:
            T = x.shape[1]
            h = model.model(input_ids=x, use_cache=False).last_hidden_state[0, T - eval_tail - 1 : T - 1]
            tgt = x[0, T - eval_tail :]
            lps, nlls = [], []
            for s in range(0, eval_tail, 512):
                e = min(s + 512, eval_tail)
                lp = F.log_softmax(model.lm_head(h[s:e]).float(), dim=-1)
                nlls.append(-lp.gather(1, tgt[s:e, None])[:, 0].cpu())
                lps.append(lp.half().cpu())
                del lp
            ref_nlls.append(torch.cat(nlls)); ref_lps.append(torch.cat(lps))
            del h
    hook.cfg = {(l, h): {"method": "win", "win": 256} for l in FULL_LAYERS for h in range(4)}
    key_masks, drop_nlls, drop_dkces_per_doc = [], [], []
    with torch.no_grad():
        for idx, x in enumerate(docs):
            T = x.shape[1]
            h = model.model(input_ids=x, use_cache=False).last_hidden_state[0, T - eval_tail - 1 : T - 1]
            tgt = x[0, T - eval_tail :]
            nlls = []
            for s in range(0, eval_tail, 512):
                e = min(s + 512, eval_tail)
                lp = F.log_softmax(model.lm_head(h[s:e]).float(), dim=-1)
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


def greedy_generate_lfm3(model, hook, pids: List[int], cfg, max_new: int) -> List[int]:
    """Exact autoregressive greedy decode for LFM3 under hook.cfg (with exact streaming flush semantics)."""
    hook.cfg = cfg
    hook.profile_ws = None
    seq = list(pids)
    with torch.no_grad():
        for _ in range(max_new):
            x = torch.tensor([seq], dtype=torch.long, device="cuda")
            h = model.model(input_ids=x, use_cache=False).last_hidden_state[0, -1:]
            nxt = int(model.lm_head(h).argmax(-1).item())
            seq.append(nxt)
            del x, h
    return seq[len(pids):]


def eval_16k_needles(model, hook, tok, arm_cfgs):
    """24-item 16K greedy needle retrieval (seeds 3..14 x {25%, 75%} depth)."""
    NOISE = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
    noise_ids = tok(NOISE, add_special_tokens=False)["input_ids"]
    items = []
    for seed in range(3, 15):
        rng = random.Random(seed)
        pin = f"{rng.randint(100000, 999999)}"
        needle = tok(f"\nThe special magic passkey number is {pin}.\n", add_special_tokens=False)["input_ids"]
        q = tok("\nQuestion: What is the special magic passkey number?\nAnswer: The special magic passkey number is", add_special_tokens=False)["input_ids"]
        for frac in (0.25, 0.75):
            target_len = 16000
            n_pre = int(target_len * frac)
            n_post = target_len - n_pre - len(needle) - len(q)
            pre = (noise_ids * ((n_pre // len(noise_ids)) + 2))[:n_pre]
            post = (noise_ids * ((n_post // len(noise_ids)) + 2))[:n_post]
            pids = ([tok.bos_token_id] if tok.bos_token_id is not None else []) + pre + needle + post + q
            items.append((pids, pin, seed, frac))
    out = {}
    for name, cfg in arm_cfgs:
        hits = 0
        for pids, pin, _, _ in items:
            gen = tok.decode(greedy_generate_lfm3(model, hook, pids, cfg, max_new=8))
            hits += int(pin in gen)
        out[name] = {"hits": hits, "n": len(items)}
        print(f"  NEEDLE16K {name:<26}: {hits}/{len(items)}", flush=True)
    return out


def eval_ruler_lfm3(model, hook, tok, ruler_items, arm_cfgs, max_new=64):
    out = {}
    for name, cfg in arm_cfgs:
        by_task = {}
        tot_exact = 0
        tot_rec = 0.0
        for it in ruler_items:
            gen_ids = greedy_generate_lfm3(model, hook, it["ids"], cfg, max_new=max_new)
            txt = tok.decode(gen_ids)
            ans_list = [str(a) for a in it["answers"]]
            rec = sum(1 for a in ans_list if a in txt) / max(1, len(ans_list))
            exact = int(rec == 1.0)
            tot_exact += exact; tot_rec += rec
            t = it["task"]
            by_task.setdefault(t, [0, 0])
            by_task[t][0] += exact; by_task[t][1] += 1
        out[name] = {"exact": tot_exact, "mean_recall": tot_rec / len(ruler_items), "n": len(ruler_items), "max_new": max_new, "by_task": by_task}
        print(f"  RULER {name:<26}: {tot_exact}/{len(ruler_items)} (rec={100*tot_rec/len(ruler_items):.1f}%) | {by_task}", flush=True)
    return out


def eval_adversarial_lfm3(model, hook, tok, arm_cfgs):
    NOISE = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
    out = {"near_collision": {}, "structured_ood": {}}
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

    for name, cfg in arm_cfgs:
        nc_hit = nc_coll = 0
        for pids, ans, distractors in nc_items:
            gen = tok.decode(greedy_generate_lfm3(model, hook, pids, cfg, max_new=6))
            if ans in gen:
                nc_hit += 1
            elif any(d in gen for d in distractors):
                nc_coll += 1
        ood_hit = 0
        for pids, ans in ood_items:
            gen = tok.decode(greedy_generate_lfm3(model, hook, pids, cfg, max_new=12))
            if ans in gen:
                ood_hit += 1
        out["near_collision"][name] = {"hits": nc_hit, "collisions": nc_coll, "n": len(nc_items)}
        out["structured_ood"][name] = {"hits": ood_hit, "n": len(ood_items)}
        print(f"  ADV {name:<26}: near-coll={nc_hit}/{len(nc_items)} (coll={nc_coll}) | struct-OOD={ood_hit}/{len(ood_items)}", flush=True)
    return out


def cfg_bytes_all(cfg):
    specs = [cfg.get((l, h), {"method": "exact"}) for l in FULL_LAYERS for h in range(4)]
    nom, eff8 = mkv.effective_bytes(specs, 8192)
    _, eff32 = mkv.effective_bytes(specs, 32768)
    return round(nom, 2), round(eff8, 2), round(eff32, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default="/content/lfm3_paper_pack_v2.pt")
    ap.add_argument("--ruler", default="/content/ruler_lfm3_sub.pt")
    ap.add_argument("--out", default="/content/lfm3_paper_results.json")
    ap.add_argument("--n-eval", type=int, default=30)
    ap.add_argument("--n-32k", type=int, default=12)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    apply_transformers_compat()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = "LiquidAI/LFM3-1.7B-Base"
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    cc = torch.cuda.get_device_capability(0)
    use_dtype = torch.bfloat16 if cc[0] >= 8 else torch.float16
    print(f"Loading {model_id} in {use_dtype} (cc={cc})...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=use_dtype, trust_remote_code=True, attn_implementation="sdpa"
    ).to("cuda").eval()
    rot = model.model.rotary_emb
    if any(n.endswith("inv_freq") and b.dtype != torch.float32 for n, b in rot.named_buffers()):
        model.model.rotary_emb = type(rot)(model.model.config, device="cuda")

    pack = torch.load(args.pack, map_location="cpu", weights_only=False)
    calib_docs = [torch.tensor([d[:8192]], dtype=torch.long, device="cuda") for d in pack["calib"]]
    stride = max(1, len(pack["eval_8k"]) // args.n_eval)
    eval_8k = [torch.tensor([pack["eval_8k"][i][:8192]], dtype=torch.long, device="cuda") for i in range(0, len(pack["eval_8k"]), stride)][: args.n_eval]
    eval_8k_doms = [pack["eval_8k_domains"][i] for i in range(0, len(pack["eval_8k"]), stride)][: args.n_eval]
    if args.n_32k > 0 and pack.get("eval_32k"):
        stride32 = max(1, len(pack["eval_32k"]) // args.n_32k)
        eval_32k = [torch.tensor([pack["eval_32k"][i][:32768]], dtype=torch.long, device="cuda") for i in range(0, len(pack["eval_32k"]), stride32)][: args.n_32k]
        eval_32k_doms = [pack["eval_32k_domains"][i] for i in range(0, len(pack["eval_32k"]), stride32)][: args.n_32k]
    else:
        eval_32k, eval_32k_doms = [], []

    hook = LFM3PaperHook(model)

    existing = {}
    if args.resume and os.path.exists(args.out):
        with open(args.out) as f:
            existing = json.load(f)
        print(f"[RESUME] Loaded {args.out}: {len(existing.get('eval_8k', {}))} 8K arms, {len(existing.get('eval_32k', {}))} 32K arms", flush=True)

    # 1. Unified Disjoint Profiling on ALL 6 calib docs (raw ||o_far||, gated ||W_o o_far||, and LOH-1 KL at W=256 & W=1024)
    if existing.get("ranked_heads_loh_w256"):
        ranked_raw_w256 = existing["ranked_heads_raw_w256"]
        ranked_proj_w256 = existing["ranked_heads_proj_w256"]
        ranked_proj_w1024 = existing["ranked_heads_proj_w1024"]
        ranked_loh = {256: existing["ranked_heads_loh_w256"], 1024: existing["ranked_heads_loh_w1024"]}
    else:
        print(f"=== STEP 1: DISJOINT HEAD PROFILING ({len(calib_docs)} calib docs x 8K) ===", flush=True)
        hook.cfg = None; hook.profile_ws = (256, 1024); hook.head_scores_raw = {}; hook.head_scores_proj = {}
        with torch.no_grad():
            for x in calib_docs:
                _ = model.model(input_ids=x, use_cache=False)
        hook.profile_ws = None
        ranked_raw_w256 = sorted([(l, h, float(np.mean(hook.head_scores_raw[(256, l, h)]))) for l in FULL_LAYERS for h in range(4)], key=lambda r: r[2])
        ranked_proj_w256 = sorted([(l, h, float(np.mean(hook.head_scores_proj[(256, l, h)]))) for l in FULL_LAYERS for h in range(4)], key=lambda r: r[2])
        ranked_proj_w1024 = sorted([(l, h, float(np.mean(hook.head_scores_proj[(1024, l, h)]))) for l in FULL_LAYERS for h in range(4)], key=lambda r: r[2])
        print("  1a. Gated ||W_o o_far(256)||:", [(f"L{l}h{h}", round(s, 3)) for l, h, s in ranked_proj_w256[:6]], "...", [(f"L{l}h{h}", round(s, 3)) for l, h, s in ranked_proj_w256[-4:]], flush=True)

        c_lp, c_nll, c_km, c_dd, _, _ = build_ref(model, hook, calib_docs, eval_tail=1024)
        ranked_loh = {}
        for w_loh in (256, 1024):
            sc_list = []
            for l in FULL_LAYERS:
                for h in range(4):
                    cfg_1 = {(ll, hh): ({"method": "win", "win": w_loh} if (ll == l and hh == h) else {"method": "exact"}) for ll in FULL_LAYERS for hh in range(4)}
                    st1 = eval_per_doc(model, hook, calib_docs, c_lp, c_nll, c_km, c_dd, cfg_1, eval_tail=1024)
                    sc_list.append((l, h, float(st1["kl_ci"][0])))
            ranked_loh[w_loh] = sorted(sc_list, key=lambda r: r[2])
            print(f"  1b. 6-doc calib LOH-1 KL (W={w_loh}):", [(f"L{l}h{h}", round(s, 5)) for l, h, s in ranked_loh[w_loh][:5]], "...", [(f"L{l}h{h}", round(s, 5)) for l, h, s in ranked_loh[w_loh][-4:]], flush=True)
        del c_lp, c_nll, c_km

    def all6(sp):
        return {(l, h): sp for l in FULL_LAYERS for h in range(4)}

    def skip_fl(sp):
        return {(l, h): ({"method": "exact"} if l in (FULL_LAYERS[0], FULL_LAYERS[-1]) else sp) for l in FULL_LAYERS for h in range(4)}

    def tiered(order, n3, s3, n2, s2, n1, s1, win_sz=1024):
        cfg = {(l, h): {"method": "win", "win": win_sz, "exact_sinks": True} for l in FULL_LAYERS for h in range(4)}
        idx = 24
        for _ in range(n3):
            idx -= 1; l, h, _ = order[idx]; cfg[(l, h)] = s3
        for _ in range(n2):
            idx -= 1; l, h, _ = order[idx]; cfg[(l, h)] = s2
        for _ in range(n1):
            idx -= 1; l, h, _ = order[idx]; cfg[(l, h)] = s1
        return cfg

    S_EXACT_SPLIT = {"method": "exact_split", "exact_sinks": True}
    S_INT8 = {"method": "int8", "k_bits": 8, "v_bits": 8, "exact_sinks": True}
    S_FP8 = {"method": "fp8", "k_bits": 8, "v_bits": 8, "exact_sinks": True}
    S_KIVI_G32 = {"method": "kivi", "k_bits": 2, "v_bits": 2, "k_blk": 32, "v_group": 32, "exact_sinks": True, "exclude_sinks": True}
    S_KIVI_G256 = {"method": "kivi", "k_bits": 2, "v_bits": 2, "k_blk": 256, "v_group": 128, "exact_sinks": True, "exclude_sinks": True}
    S_KVQ_1P_22 = {"method": "kvquant", "k_bits": 2, "v_bits": 2, "outlier_frac": 0.01, "exact_sinks": True, "exclude_sinks": True}
    S_KVQ_0P_22 = {"method": "kvquant", "k_bits": 2, "v_bits": 2, "outlier_frac": 0.0, "exact_sinks": True, "exclude_sinks": True}
    S_TQM_HAAR_22 = {"method": "tq_mse", "k_bits": 2, "v_bits": 2, "rot_type": "haar", "nc": False, "exact_sinks": True}
    S_TQM_NC_22 = {"method": "tq_mse", "k_bits": 2, "v_bits": 2, "rot_type": "haar", "nc": True, "exact_sinks": True}
    S_TQ_OUT_25 = {"method": "tq_outlier", "k_bits": 2, "v_bits": 2, "n_outlier": 32, "rot_type": "haar", "nc": True, "exact_sinks": True}
    S_TQP_22 = {"method": "tq_prod", "k_bits": 2, "v_bits": 2, "rot_type": "haar", "exact_sinks": True}
    S_TQM_NC_32 = {"method": "tq_mse", "k_bits": 3, "v_bits": 2, "rot_type": "haar", "nc": True, "exact_sinks": True}
    S_TQM_NC_33 = {"method": "tq_mse", "k_bits": 3, "v_bits": 3, "rot_type": "haar", "nc": True, "exact_sinks": True}
    S_TQ_OUT_35 = {"method": "tq_outlier", "k_bits": 3, "v_bits": 3, "n_outlier": 32, "rot_type": "haar", "nc": True, "exact_sinks": True}
    S_TQM_NC_43 = {"method": "tq_mse", "k_bits": 4, "v_bits": 3, "rot_type": "haar", "nc": True, "exact_sinks": True}
    S_TQM_NC_44 = {"method": "tq_mse", "k_bits": 4, "v_bits": 4, "rot_type": "haar", "nc": True, "exact_sinks": True}
    S_TQP_44 = {"method": "tq_prod", "k_bits": 4, "v_bits": 4, "rot_type": "haar", "exact_sinks": True}

    S_M21 = {"method": "manifold", "k_bits": 2, "v_bits": 1, "k_space": "unit_rms", "bc": True, "k_scale_mode": "ols", "v_scale_mode": "rms", "exact_sinks": True, "exclude_sinks": True}
    S_M22 = {"method": "manifold", "k_bits": 2, "v_bits": 2, "k_space": "unit_rms", "bc": True, "k_scale_mode": "ols", "v_scale_mode": "rms", "exact_sinks": True, "exclude_sinks": True}
    S_M32 = {"method": "manifold", "k_bits": 3, "v_bits": 2, "k_space": "unit_rms", "bc": True, "k_scale_mode": "ols", "v_scale_mode": "rms", "exact_sinks": True, "exclude_sinks": True}
    S_M33 = {"method": "manifold", "k_bits": 3, "v_bits": 3, "k_space": "unit_rms", "bc": True, "k_scale_mode": "ols", "v_scale_mode": "rms", "exact_sinks": True, "exclude_sinks": True}
    S_M43 = {"method": "manifold", "k_bits": 4, "v_bits": 3, "k_space": "unit_rms", "bc": True, "k_scale_mode": "ols", "v_scale_mode": "rms", "exact_sinks": True, "exclude_sinks": True}
    S_M44 = {"method": "manifold", "k_bits": 4, "v_bits": 4, "k_space": "unit_rms", "bc": True, "k_scale_mode": "ols", "v_scale_mode": "rms", "exact_sinks": True, "exclude_sinks": True}

    S_ORIG_HIST = {"method": "orig800h", "k_bits": 2, "v_bits": 1, "exact_sinks": False}
    S_ORIG_FIXED = {"method": "orig800h_fixed", "k_bits": 2, "v_bits": 1, "exact_sinks": True}
    ORIG_HIST = {(l, h): (S_ORIG_HIST if l in QUANT_LAYERS else {"method": "win", "win": 256, "exact_sinks": False}) for l in FULL_LAYERS for h in range(4)}
    ORIG_FIXED = {(l, h): (S_ORIG_FIXED if l in QUANT_LAYERS else {"method": "win", "win": 1024, "exact_sinks": True}) for l in FULL_LAYERS for h in range(4)}

    # 2. Held-out 30 x 8K
    print(f"\n=== STEP 2: HELD-OUT {len(eval_8k)} x 8K (6 DOMAINS) ===", flush=True)
    r_lp8, r_nll8, km8, dd8, sce8, drop_dk8 = build_ref(model, hook, eval_8k, eval_tail=2048)
    print(f"STOCK 8K ({len(eval_8k)} docs) CE={sce8:.4f} | key_toks={sum(int(m.sum()) for m in km8)} | drop_dkCE=+{drop_dk8:.4f}", flush=True)

    res = {
        "model": model_id,
        "dtype": str(use_dtype),
        "stock_bpt": STOCK_BPT,
        "eval_tail": 2048,
        "key_drop_w": 256,
        "n_calib": len(calib_docs),
        "ranked_heads_raw_w256": ranked_raw_w256,
        "ranked_heads_proj_w256": ranked_proj_w256,
        "ranked_heads_proj_w1024": ranked_proj_w1024,
        "ranked_heads_loh_w256": ranked_loh[256],
        "ranked_heads_loh_w1024": ranked_loh[1024],
        "eval_8k_domains": eval_8k_doms,
        "eval_32k_domains": eval_32k_doms,
        "eval_32k_note": "Length extension (32K, scored [30720..32768]) of 12 held-out eval docs (2/domain)",
        "stock_8k_ce": sce8,
        "drop_8k_dkce": drop_dk8,
        "eval_8k": {},
        "eval_32k": {},
        "needle_16k": {},
        "ruler": {},
        "adversarial": {},
    }

    arms_8k = [
        ("ref_exact_split", all6(S_EXACT_SPLIT)),
        ("ref_int8_q8_kv", all6(S_INT8)),
        ("ref_fp8_kv", all6(S_FP8)),
        # 2-bit family
        ("all6_kivi_native_g32_2b2b", all6(S_KIVI_G32)),
        ("all6_kivi_g256_2b2b", all6(S_KIVI_G256)),
        ("all6_kivi_g256_prekn_2b2b", all6({**S_KIVI_G256, "k_space": "unit_rms"})),
        ("all6_kvquant_1pct_2b2b", all6(S_KVQ_1P_22)),
        ("all6_kvquant_noout_2b2b", all6(S_KVQ_0P_22)),
        ("all6_tq_mse_haar_2b2b", all6(S_TQM_HAAR_22)),
        ("all6_tq_mse_nc_2b2b", all6(S_TQM_NC_22)),
        ("all6_tq_mse_nc_skipfl_2b2b", skip_fl(S_TQM_NC_22)),
        ("all6_tq_outlier_2p5b", all6(S_TQ_OUT_25)),
        ("all6_tq_mse_prekn_2b2b", all6({**S_TQM_NC_22, "k_space": "unit_rms"})),
        ("all6_tq_mse_bc_2b2b", all6({**S_TQM_NC_22, "bc": True})),
        ("all6_tq_prod_2b2b", all6(S_TQP_22)),
        ("all6_manifold_2b1b", all6(S_M21)),
        ("all6_manifold_2b2b", all6(S_M22)),
        ("all6_manifold_2b2b_seed2026", all6({**S_M22, "seed": 2026})),
        ("all6_manifold_2b2b_seed9999", all6({**S_M22, "seed": 9999})),
        ("all6_manifold_2b2b_haar", all6({**S_M22, "rot_type": "haar"})),
        # 3-bit & 4-bit family
        ("all6_tq_mse_nc_3b2b", all6(S_TQM_NC_32)),
        ("all6_manifold_3b2b", all6(S_M32)),
        ("all6_tq_mse_nc_3b3b", all6(S_TQM_NC_33)),
        ("all6_tq_outlier_3p5b", all6(S_TQ_OUT_35)),
        ("all6_kvquant_1pct_3b3b", all6({**S_KVQ_1P_22, "k_bits": 3, "v_bits": 3})),
        ("all6_manifold_3b3b", all6(S_M33)),
        ("all6_tq_mse_nc_4b3b", all6(S_TQM_NC_43)),
        ("all6_manifold_4b3b", all6(S_M43)),
        ("all6_manifold_4b3b_fp16blk", all6({**S_M43, "fp16_blk": True})),
        ("all6_tq_mse_nc_4b4b", all6(S_TQM_NC_44)),
        ("all6_tq_prod_4b4b", all6(S_TQP_44)),
        ("all6_kvquant_1pct_4b4b", all6({**S_KVQ_1P_22, "k_bits": 4, "v_bits": 4})),
        ("all6_manifold_4b4b", all6(S_M44)),
        ("all6_manifold_4b4b_fp16blk", all6({**S_M44, "fp16_blk": True})),
        # Cleanly split causal ablations on 2b/2b
        ("abl_2b2b_postkn", all6({**S_M22, "k_space": "postkn"})),
        ("abl_2b2b_postkn_knfp16", all6({**S_M22, "k_space": "postkn", "stored_knorm": "fp16"})),
        ("abl_2b2b_nobc", all6({**S_M22, "bc": False})),
        ("abl_2b2b_vscale_ols", all6({**S_M22, "v_scale_mode": "ols"})),
        ("abl_2b2b_vscale_unbiased", all6({**S_M22, "v_scale_mode": "unbiased"})),
        ("abl_2b2b_no_sink_exact", all6({**S_M22, "exact_sinks": False, "exclude_sinks": True})),
        ("abl_2b2b_no_sink_excl", all6({**S_M22, "exact_sinks": True, "exclude_sinks": False})),
        ("abl_2b2b_no_f1_both", all6({**S_M22, "exact_sinks": False, "exclude_sinks": False})),
        # Tiered frontier (fair controlled comparisons!)
        ("orig_800h_hist", ORIG_HIST),
        ("orig_800h_fixed_w1024", ORIG_FIXED),
        ("tiered_loh_kivi_12h_w1024", tiered(ranked_loh[256], 12, S_KIVI_G256, 0, S_KIVI_G256, 0, S_KIVI_G256, win_sz=1024)),
        ("tiered_loh_tq_nc_12h_w1024", tiered(ranked_loh[256], 12, S_TQM_NC_22, 0, S_TQM_NC_22, 0, S_TQM_NC_22, win_sz=1024)),
        ("manifold_828_raw_ofar_w1024", tiered(ranked_raw_w256, 6, S_M32, 0, S_M22, 6, S_M21, win_sz=1024)),
        ("manifold_828_proj_w1024", tiered(ranked_proj_w256, 6, S_M32, 0, S_M22, 6, S_M21, win_sz=1024)),
        ("manifold_828_loh_w1024", tiered(ranked_loh[256], 6, S_M32, 0, S_M22, 6, S_M21, win_sz=1024)),
        ("manifold_828_loh_w256", tiered(ranked_loh[256], 6, S_M32, 0, S_M22, 6, S_M21, win_sz=256)),
        ("manifold_1232_loh_w1024", tiered(ranked_loh[256], 8, S_M32, 8, S_M22, 0, S_M21, win_sz=1024)),
        ("manifold_1360_loh_w1024", tiered(ranked_loh[256], 16, S_M32, 0, S_M22, 0, S_M21, win_sz=1024)),
        ("manifold_1700_onlyL18w", {(l, h): ({"method": "win", "win": 512, "exact_sinks": True} if l == 18 else S_M32) for l in FULL_LAYERS for h in range(4)}),
    ]

    res["eval_8k"] = existing.get("eval_8k", {})
    res["eval_32k"] = existing.get("eval_32k", {})
    res["needle_16k"] = existing.get("needle_16k", {})
    res["ruler"] = existing.get("ruler", {})
    res["adversarial"] = existing.get("adversarial", {})

    print(f"{'ARM':<30} {'NomB':>6} {'Eff8K':>6} {'KL [95% t-CI]':>24} {'dCE':>8} {'KeyRec':>7}", flush=True)
    print("-" * 88, flush=True)
    for name, cfg in arms_8k:
        if name in res["eval_8k"]:
            continue
        nom, eff8, eff32 = cfg_bytes_all(cfg)
        st = eval_per_doc(model, hook, eval_8k, r_lp8, r_nll8, km8, dd8, cfg, eval_tail=2048)
        km_v, kl_v, kh_v = st["kl_ci"]
        dm = st["dce_ci"][0]
        krec = 100.0 * (1.0 - st["dkce_pooled"] / max(1e-6, drop_dk8))
        st["bpt"] = nom; st["eff_bpt_8k"] = eff8; st["eff_bpt_32k"] = eff32; st["krec"] = krec
        res["eval_8k"][name] = st
        print(f"{name:<30} {nom:>6.0f} {eff8:>6.0f} {km_v:>7.5f} [{kl_v:.5f},{kh_v:.5f}] {dm:>+8.4f} {krec:>6.1f}%", flush=True)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"[CKPT] Saved Step 2 ({time.time()-t0:.1f}s)", flush=True)

    # 3. Held-out 12 x 32K
    print(f"\n=== STEP 3: HELD-OUT {len(eval_32k)} x 32K (6 DOMAINS) ===", flush=True)
    r_lp32, r_nll32, km32, dd32, sce32, drop_dk32 = build_ref(model, hook, eval_32k, eval_tail=2048)
    res["stock_32k_ce"] = sce32; res["drop_32k_dkce"] = drop_dk32
    arms_32k = [
        ("ref_fp8_kv", all6(S_FP8)),
        ("orig_800h_hist", ORIG_HIST),
        ("orig_800h_fixed_w1024", ORIG_FIXED),
        ("all6_kivi_g256_2b2b", all6(S_KIVI_G256)),
        ("all6_kvquant_1pct_2b2b", all6(S_KVQ_1P_22)),
        ("all6_tq_mse_nc_2b2b", all6(S_TQM_NC_22)),
        ("all6_manifold_2b2b", all6(S_M22)),
        ("all6_tq_mse_nc_3b2b", all6(S_TQM_NC_32)),
        ("all6_manifold_3b2b", all6(S_M32)),
        ("tiered_loh_kivi_12h_w1024", tiered(ranked_loh[256], 12, S_KIVI_G256, 0, S_KIVI_G256, 0, S_KIVI_G256, win_sz=1024)),
        ("tiered_loh_tq_nc_12h_w1024", tiered(ranked_loh[256], 12, S_TQM_NC_22, 0, S_TQM_NC_22, 0, S_TQM_NC_22, win_sz=1024)),
        ("manifold_828_loh_w1024", tiered(ranked_loh[256], 6, S_M32, 0, S_M22, 6, S_M21, win_sz=1024)),
        ("manifold_828_loh_w256", tiered(ranked_loh[256], 6, S_M32, 0, S_M22, 6, S_M21, win_sz=256)),
        ("manifold_1232_loh_w1024", tiered(ranked_loh[256], 8, S_M32, 8, S_M22, 0, S_M21, win_sz=1024)),
        ("manifold_1360_loh_w1024", tiered(ranked_loh[256], 16, S_M32, 0, S_M22, 0, S_M21, win_sz=1024)),
    ]
    for name, cfg in arms_32k:
        if name in res["eval_32k"]:
            continue
        nom, eff8, eff32 = cfg_bytes_all(cfg)
        st = eval_per_doc(model, hook, eval_32k, r_lp32, r_nll32, km32, dd32, cfg, eval_tail=2048)
        km_v, kl_v, kh_v = st["kl_ci"]
        krec = 100.0 * (1.0 - st["dkce_pooled"] / max(1e-6, drop_dk32))
        st["bpt"] = nom; st["eff_bpt_8k"] = eff8; st["eff_bpt_32k"] = eff32; st["krec"] = krec
        res["eval_32k"][name] = st
        print(f"32K {name:<28} {nom:>6.0f} {eff32:>6.0f} KL={km_v:.5f} dCE={st['dce_ci'][0]:+.4f} KeyRec={krec:>5.1f}%", flush=True)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)
    print(f"[CKPT] Saved Step 3 ({time.time()-t0:.1f}s)", flush=True)

    # 4. 16K 24-item Greedy Needles + 16-item RULER + Adversarial Stress Suite
    gen_arms = [
        ("stock", all6({"method": "exact"})),
        ("orig_800h_hist", ORIG_HIST),
        ("all6_kivi_g256_2b2b", all6(S_KIVI_G256)),
        ("all6_tq_mse_nc_2b2b", all6(S_TQM_NC_22)),
        ("all6_manifold_2b2b", all6(S_M22)),
        ("manifold_828_loh_w1024", tiered(ranked_loh[256], 6, S_M32, 0, S_M22, 6, S_M21, win_sz=1024)),
        ("manifold_1232_loh_w1024", tiered(ranked_loh[256], 8, S_M32, 8, S_M22, 0, S_M21, win_sz=1024)),
    ]
    if not res["needle_16k"]:
        print("\n=== STEP 4A: 16K GREEDY NEEDLE RETRIEVAL (24 items) ===", flush=True)
        res["needle_16k"] = eval_16k_needles(model, hook, tok, gen_arms)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)

    if args.ruler and os.path.exists(args.ruler) and not res["ruler"]:
        print("\n=== STEP 4B: RULER NIAH (16 items @ 8K, max_new=64) ===", flush=True)
        r_items = torch.load(args.ruler, map_location="cpu", weights_only=False)
        res["ruler"] = eval_ruler_lfm3(model, hook, tok, r_items, gen_arms[:5], max_new=64)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)

    if not res["adversarial"]:
        print("\n=== STEP 4C: ADVERSARIAL STRESS SUITE ===", flush=True)
        res["adversarial"] = eval_adversarial_lfm3(model, hook, tok, gen_arms[:5])
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)
    print(f"\nDONE in {time.time()-t0:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
