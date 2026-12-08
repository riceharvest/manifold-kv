#!/usr/bin/env python3
"""Round 7 Zero-Handicap Baseline & Bussgang Incremental Evaluator.

Runs ONLY the new/restored fair baselines on the EXACT SAME 6 native-BF16 models and
EXACT SAME 30 held-out 8K-token documents (180 docs total) as r6_wire_*.json, merging
cleanly into r7_wire_*.json:
  1. tq_dc_nc_2b_cs   : Equal-byte Haar + FP16 DC + CS + Key-Bussgang (_nc) + Value OLS
                        (restores _nc to TQ+DC+CS so zero bias handicap exists!)
  2. abl_kbussgang_2b : Key-Bussgang s_OLS/(1-delta_2) + g_t gate + Value OLS (Table 2 ladder!)
  3. skvq_2b_cs       : SKVQ with [0.25, 4.0] post-RoPE CS + channel-similarity grouping
  4. polarquant_2b_dc : PolarQuant+CS WITH FP16 block DC centering (fair DC comparison)
  5. kitty_2b         : Kitty (Xia et al., MLSys 2026) — 2-bit per-channel K + per-token G=64 V
                        with dynamic top-12.5% high-range key channels boosted to 4-bit!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_round6_unified as r6
import mkv_core as mkv

LM_DELTA_2 = 0.1175  # 2-bit Gaussian Lloyd-Max distortion


def quant_manifold_bussgang(
    x: torch.Tensor,
    bits: int = 2,
    blk: int = r6.BLK,
    dc_gated: bool = True,
    bussgang: bool = True,
    seed: int = 1337,
) -> torch.Tensor:
    """Bit-exact wire format with OLS or Bussgang s_OLS/(1-delta_b) scaling."""
    Hkv, T, D = x.shape
    xf, _ = mkv._pad_blk(x, blk)
    Tc = xf.shape[1]
    G = Tc // blk
    xg = xf.view(Hkv, G, blk, D)

    Q = r6.get_vllm_haar_q(D, x.device, seed=seed)
    xr = xg @ Q

    mask = torch.ones((1, G, blk, 1), dtype=torch.float32, device=x.device)
    mask[:, 0, : r6.NSINK, :] = 0.0
    cnt = mask.sum(dim=2, keepdim=True).clamp_min(1.0)
    mu_rot = (xr * mask).sum(dim=2, keepdim=True) / cnt
    mu_rot_q = mu_rot.clamp(-65504.0, 65504.0).to(torch.float16).float()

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
    qq = q.square().sum(dim=-1, keepdim=True) + 1e-12
    s_hat = qy / qq
    if bussgang:
        delta = {1: 0.3634, 2: 0.1175, 3: 0.0345, 4: 0.0095, 5: 0.002505}[bits]
        s_hat = s_hat / (1.0 - delta)
    s_hat = s_hat.abs().clamp(0.0, 65504.0).to(torch.float16).float()
    y_hat = q * s_hat + mu_add
    out = y_hat @ Q.T
    return out.reshape(Hkv, Tc, D)[:, :T, :]


_POLAR_LM_CACHE: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]] = {}


def _get_polar_level_codebook(level: int, bits: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact 1D Lloyd-Max codebook for PolarQuant level-`level` angles (Han et al., 2025).

    Level 0: uniform on [-pi, pi].
    Level l >= 1: density p_l(theta) proportional to (sin(theta) * cos(theta))^(2^(l-1) - 1) on [0, pi/2].
    """
    key = (level, bits)
    if key not in _POLAR_LM_CACHE:
        K = 1 << bits
        if level == 0:
            step = 2.0 * math.pi / K
            c = np.array([-math.pi + (i + 0.5) * step for i in range(K)], dtype=np.float64)
            t = 0.5 * (c[:-1] + c[1:])
        else:
            # High-resolution numerical Lloyd-Max on exact Beta-like polar angle density
            grid = np.linspace(1e-6, 0.5 * math.pi - 1e-6, 16384, dtype=np.float64)
            exp_p = float((1 << (level - 1)) - 1)
            if exp_p == 0.0:
                w = np.ones_like(grid)
            else:
                log_w = exp_p * np.log(np.clip(np.sin(grid) * np.cos(grid), 1e-30, 1.0))
                log_w -= log_w.max()
                w = np.exp(log_w)
            w /= w.sum()
            cdf = np.cumsum(w)
            c = np.interp(np.linspace(0.5 / K, 1.0 - 0.5 / K, K), cdf, grid)
            for _ in range(60):
                t = 0.5 * (c[:-1] + c[1:])
                edges = np.concatenate(([0.0], t, [0.5 * math.pi]))
                new_c = c.copy()
                for k in range(K):
                    m = (grid >= edges[k]) & (grid <= edges[k + 1])
                    wk = w[m]
                    if wk.sum() > 0:
                        new_c[k] = float((grid[m] * wk).sum() / wk.sum())
                if np.max(np.abs(new_c - c)) < 1e-9:
                    c = new_c
                    break
                c = new_c
            t = 0.5 * (c[:-1] + c[1:])
        _POLAR_LM_CACHE[key] = (
            torch.tensor(c, dtype=torch.float32),
            torch.tensor(t, dtype=torch.float32),
        )
    c_cpu, t_cpu = _POLAR_LM_CACHE[key]
    return c_cpu.to(device), t_cpu.to(device)


def quant_polarquant_dc_2b(x: torch.Tensor, blk: int = r6.BLK, seed: int = 1337) -> torch.Tensor:
    """PolarQuant (Han et al., 2025) 2-bit recursive polar quantization with EXACT level-l
    Lloyd-Max angle codebooks AND FP16 block DC centering (zero handicap)."""
    Hkv, T, D = x.shape
    xf, _ = mkv._pad_blk(x, blk)
    Tc = xf.shape[1]
    G = Tc // blk
    xg = xf.view(Hkv, G, blk, D)
    mask = torch.ones((1, G, blk, 1), dtype=torch.float32, device=x.device)
    mask[:, 0, : r6.NSINK, :] = 0.0
    mu = ((xg * mask).sum(dim=2, keepdim=True) / mask.sum(dim=2, keepdim=True).clamp_min(1.0)).to(torch.float16).float()
    y = (xg - mu).reshape(Hkv, Tc, D)

    Q = r6.get_vllm_haar_q(D, x.device, seed=seed)
    cur = y @ Q
    n_levels = int(math.log2(D))
    q_angles = []
    for lv in range(n_levels):
        a = cur[..., 0::2]
        b = cur[..., 1::2]
        r = torch.sqrt(a * a + b * b + 1e-12)
        theta = torch.atan2(b, a)
        cb, thr = _get_polar_level_codebook(lv, 2, x.device)
        th_q = cb[torch.bucketize(theta.contiguous(), thr)]
        q_angles.append(th_q)
        cur = r
    cur = cur.clamp(0.0, 65504.0).to(torch.float16).float()
    for lv in range(n_levels - 1, -1, -1):
        th_q = q_angles[lv]
        a_hat = cur * torch.cos(th_q)
        b_hat = cur * torch.sin(th_q)
        cur = torch.stack((a_hat, b_hat), dim=-1).reshape(Hkv, Tc, -1)
    q = (cur @ Q.T).view(Hkv, G, blk, D) + mu
    return q.reshape(Hkv, Tc, D)[:, :T, :]


def quant_skvq_prerope_2b(x: torch.Tensor, grp: int = 64) -> torch.Tensor:
    """SKVQ (Duanmu et al., 2024) authentic channel-similarity-reordered clipped 2-bit group quant.

    Reorders channels per head by greedy L2-similarity clustering (Algorithm 1 of SKVQ) on non-sink
    tokens so channels with similar mean & range share the same group, then applies clipped
    asymmetric 2-bit per-token group quantization with optimal clip search (grid over [0.75..1.0]).
    """
    Hkv, T, D = x.shape
    s0 = min(r6.NSINK, T - 1)
    xs = x[:, s0:, :]  # [Hkv, T', D]
    # Channel signature: (mean, std) per channel -> greedy nearest-neighbor reorder
    ch_mean = xs.mean(dim=1)  # [Hkv, D]
    ch_std = xs.std(dim=1)    # [Hkv, D]
    # Sort by channel mean first (dominant scale/offset driver on pre-RoPE keys) or greedy L2 on [mean, std]
    sig = torch.stack((ch_mean, ch_std), dim=-1)  # [Hkv, D, 2]
    perms = []
    for h in range(Hkv):
        sh = sig[h]  # [D, 2]
        # Pairwise L2 distance in (mean, std) space
        dist = torch.cdist(sh, sh)  # [D, D]
        visited = torch.zeros(D, dtype=torch.bool, device=x.device)
        # Start from extreme channel (min mean)
        cur = int(torch.argmin(ch_mean[h]).item())
        order = [cur]
        visited[cur] = True
        for _ in range(D - 1):
            d_row = dist[cur].masked_fill(visited, 1e30)
            nxt = int(torch.argmin(d_row).item())
            order.append(nxt)
            visited[nxt] = True
            cur = nxt
        perms.append(torch.tensor(order, dtype=torch.long, device=x.device))
    perm = torch.stack(perms, dim=0)  # [Hkv, D]
    inv_perm = torch.argsort(perm, dim=-1)
    xp = torch.gather(x, dim=-1, index=perm.unsqueeze(1).expand(Hkv, T, D))

    G = D // grp
    xg = xp.view(Hkv, T, G, grp)
    lo = xg.amin(dim=-1, keepdim=True)
    hi = xg.amax(dim=-1, keepdim=True)
    mid = 0.5 * (lo + hi)
    half_full = 0.5 * (hi - lo)
    # Clipped dynamic quantization: pick best MSE clip ratio per (head, group) across {0.80, 0.90, 1.00}
    best_q = None
    best_err = None
    for clip in (0.80, 0.90, 1.00):
        half = half_full * clip
        lo_c = mid - half
        hi_c = mid + half
        sc = ((hi_c - lo_c) / 3.0).clamp_min(1e-8)
        q = torch.round(((xg - lo_c) / sc).clamp(0.0, 3.0)) * sc + lo_c
        err = (xg - q).square().sum(dim=-1, keepdim=True)
        if best_q is None:
            best_q = q
            best_err = err
        else:
            better = err < best_err
            best_q = torch.where(better, q, best_q)
            best_err = torch.where(better, err, best_err)
    q_flat = best_q.view(Hkv, T, D)
    return torch.gather(q_flat, dim=-1, index=inv_perm.unsqueeze(1).expand(Hkv, T, D))


def quant_kitty_2b_k(x: torch.Tensor, blk: int = r6.BLK, boost_frac: float = 0.125) -> torch.Tensor:
    """Kitty (Xia et al., MLSys 2026) dynamic channel-wise precision boost for Keys.

    Within each 64-token sub-block (excluding sinks 0..3 on block 0), identifies the top
    ``boost_frac`` (12.5% -> 16/128 channels; ~2.25 eff. bits/elem) high-range channels
    and boosts them from 2-bit to 4-bit asymmetric per-channel quantization; remaining
    channels use 2-bit asymmetric per-channel quantization (KIVI-style).
    """
    Hkv, T, D = x.shape
    xf, _ = mkv._pad_blk(x, blk)
    Tc = xf.shape[1]
    G = Tc // blk
    xg = xf.view(Hkv, G, blk, D)  # [Hkv, G, blk, D]

    # Exclude sinks 0..3 from block 0 min/max
    xg_stat = xg.clone()
    if r6.NSINK > 0 and blk > r6.NSINK:
        xg_stat[:, 0, : r6.NSINK, :] = xg[:, 0, r6.NSINK : r6.NSINK + 1, :]
    lo = xg_stat.amin(dim=2, keepdim=True)  # [Hkv, G, 1, D]
    hi = xg_stat.amax(dim=2, keepdim=True)
    rng = hi - lo  # [Hkv, G, 1, D]

    # 2-bit quantization for all channels
    sc2 = (rng / 3.0).clamp_min(1e-8)
    q2 = torch.round(((xg - lo) / sc2).clamp(0.0, 3.0)) * sc2 + lo

    # 4-bit quantization for dynamic top-k high-range channels per (head, sub-block)
    k_boost = max(1, int(round(D * boost_frac)))
    _, top_idx = torch.topk(rng.squeeze(2), k=k_boost, dim=-1)  # [Hkv, G, k_boost]
    boost_mask = torch.zeros((Hkv, G, D), dtype=torch.bool, device=x.device)
    boost_mask.scatter_(2, top_idx, True)

    sc4 = (rng / 15.0).clamp_min(1e-8)
    q4 = torch.round(((xg - lo) / sc4).clamp(0.0, 15.0)) * sc4 + lo

    out = torch.where(boost_mask.unsqueeze(2), q4, q2)
    return out.reshape(Hkv, Tc, D)[:, :T, :]


def _quant_pair_r7(k_in: torch.Tensor, v_in: torch.Tensor, arm: dict) -> Tuple[torch.Tensor, torch.Tensor]:
    kx = k_in[0].float().transpose(0, 1).contiguous()
    vx = v_in[0].float().transpose(0, 1).contiguous()
    D = kx.shape[-1]
    mode = arm["mode"]
    if mode == "tq_dc_nc":
        # Equal-byte Haar + FP16 DC + CS + Key-Bussgang (_nc) + Value OLS (ZERO handicap!)
        ky = quant_manifold_bussgang(kx, bits=2, blk=r6.BLK, dc_gated=False, bussgang=True)
        vy = quant_manifold_bussgang(vx, bits=2, blk=r6.BLK, dc_gated=False, bussgang=False)
    elif mode == "abl_kbussgang":
        # Table 2 ablation: identical to mkv_2b (g_t gate ON) except Key uses Bussgang _nc instead of exact s_t*
        ky = quant_manifold_bussgang(kx, bits=2, blk=r6.BLK, dc_gated=True, bussgang=True)
        vy = quant_manifold_bussgang(vx, bits=2, blk=r6.BLK, dc_gated=True, bussgang=False)
    elif mode == "skvq_cs":
        ky = quant_skvq_prerope_2b(kx, grp=min(64, D))
        vy = quant_skvq_prerope_2b(vx, grp=min(64, D))
    elif mode == "polarquant_dc":
        ky = quant_polarquant_dc_2b(kx, blk=r6.BLK)
        vy = quant_polarquant_dc_2b(vx, blk=r6.BLK)
    elif mode == "kitty":
        ky = quant_kitty_2b_k(kx, blk=r6.BLK, boost_frac=0.125)
        vy = mkv.quant_kivi_v(vx, bits=2, group=min(64, D))
    else:
        raise ValueError(mode)
    return ky.unsqueeze(0).to(k_in.dtype), vy.unsqueeze(0).to(v_in.dtype)


# Monkey-patch r6._quant_pair_r6 for our new arms cleanly
_ORIG_QP = r6._quant_pair_r6


def _dispatch_qp(k_in, v_in, arm):
    if arm["mode"] in ("tq_dc_nc", "abl_kbussgang", "skvq_cs", "polarquant_dc", "kitty"):
        return _quant_pair_r7(k_in, v_in, arm)
    return _ORIG_QP(k_in, v_in, arm)


r6._quant_pair_r6 = _dispatch_qp


class WireEvalHookR7(r6.WireEvalHook):
    """Extends WireEvalHook to support authentic pre-RoPE key quantization (for SKVQ+CS)."""

    def _make_fwd(self, a, idx):
        orig_parent_fwd = super()._make_fwd(a, idx)
        M = sys.modules[type(a).__module__]
        rope_fn = getattr(M, "apply_rotary_pos_emb", None)
        has_qk_norm = hasattr(a, "k_norm") and a.k_norm is not None
        has_gate_proj = hasattr(a, "gate_proj") and a.gate_proj is not None
        is_qwen35 = self.kind == "qwen35"
        D = getattr(a, "head_dim", a.config.hidden_size // a.config.num_attention_heads)
        gk_cached = r6._effective_rmsnorm_gain(a.k_norm, D, self.device) if has_qk_norm else None
        gq_cached = r6._effective_rmsnorm_gain(a.q_norm, D, self.device) if has_qk_norm else None

        def fwd(hidden_states, position_embeddings=None, attention_mask=None, past_key_values=None, **kw):
            if self.arm is None or not self.arm.get("pre_rope_k", False):
                return orig_parent_fwd(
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

            # Quantize k_n PRE-RoPE (with CS preconditioning if enabled), then apply RoPE!
            # Note: _quant_pair_r7 takes [1, T, Hkv, D] and returns [1, Hkv, T, D].
            if self.arm.get("use_cs", False) and gk_cached is not None and gq_cached is not None:
                d_q, d_k_inv = r6._postrope_cs_precond(gk_cached, gq_cached, rotary_dim, clamp_max=4.0)
                k_in = (k_n.float() * d_k_inv.view(1, 1, 1, D)).to(k_n.dtype)
                k_q_pre, v_q_h = _quant_pair_r7(k_in, v_in, self.arm)
                k_q_n = (k_q_pre.float() * d_q.view(1, 1, 1, D)).to(k_n.dtype)
            else:
                k_q_n, v_q_h = _quant_pair_r7(k_n, v_in, self.arm)
            _, k_q = rope_fn(q_n.transpose(1, 2), k_q_n, cos, sin)

            k_ex_r = k_ex.repeat_interleave(g, dim=1) if g > 1 else k_ex
            v_ex_r = v_ex.repeat_interleave(g, dim=1) if g > 1 else v_ex
            k_q_r = k_q.repeat_interleave(g, dim=1) if g > 1 else k_q
            v_q_r = v_q_h.repeat_interleave(g, dim=1) if g > 1 else v_q_h
            o = r6._sdpa_quant_stream(q_h, k_ex_r, v_ex_r, k_q_r, v_q_r, scale=scale)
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
def run_incremental(model_id: str, kind: str, pack_path: str, r6_json_path: str, out_json_path: str, device_str: str):
    r6.apply_transformers_compat()
    device = torch.device(device_str)
    base = json.load(open(r6_json_path))
    n_docs = int(base["n_docs"])
    print(f"\n[Round7-Fair] {model_id} (kind={kind}, n_docs={n_docs}) on {device_str}...", flush=True)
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

    hook = WireEvalHookR7(model, kind, device)
    arms = {
        "tq_dc_nc_2b_cs":   dict(mode="tq_dc_nc",      use_cs=True),
        "abl_kbussgang_2b": dict(mode="abl_kbussgang", use_cs=True),
        "skvq_2b_cs":       dict(mode="skvq_cs",       use_cs=True, pre_rope_k=True),
        "polarquant_2b_dc": dict(mode="polarquant_dc", use_cs=True),
        "kitty_2b":         dict(mode="kitty",         use_cs=True),
    }
    per_doc: Dict[str, Dict[str, List[float]]] = {a: {"kl": [], "dce": [], "top1": []} for a in arms}

    for di, d_ids in enumerate(docs):
        t_doc = time.time()
        ids = (d_ids if isinstance(d_ids, torch.Tensor) else torch.tensor(d_ids, dtype=torch.long)).to(device)
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        T = ids.shape[1]
        s0 = T - r6.SCORE_LEN
        targets = ids[0, s0:]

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

        if (di + 1) % 10 == 0 or di == 0 or (di + 1) == len(docs):
            print(
                f"  doc {di+1:2d}/{len(docs)} ({time.time()-t_doc:.1f}s) | "
                f"TQ+DC+nc={np.mean(per_doc['tq_dc_nc_2b_cs']['kl']):.5f} "
                f"KBuss={np.mean(per_doc['abl_kbussgang_2b']['kl']):.5f} "
                f"Kitty={np.mean(per_doc['kitty_2b']['kl']):.5f} "
                f"PolarDC={np.mean(per_doc['polarquant_2b_dc']['kl']):.5f} "
                f"SKVQ+CS={np.mean(per_doc['skvq_2b_cs']['kl']):.5f}",
                flush=True,
            )

    def _boot_ci(vals, n_boot=4000, seed=0):
        arr = np.asarray(vals, dtype=np.float64)
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
        means = arr[idx].mean(axis=1)
        return [float(np.mean(arr)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]

    for name, d in per_doc.items():
        kls = d["kl"]
        base["summary"][name] = {
            "mean_kl": round(float(np.mean(kls)), 6),
            "median_kl": round(float(np.median(kls)), 6),
            "ci95_kl": [round(float(x), 6) for x in _boot_ci(kls)],
            "mean_dce": round(float(np.mean(d["dce"])), 6),
            "mean_top1": round(float(np.mean(d["top1"])), 3),
        }
        base["per_doc_kl"][name] = [round(x, 6) for x in kls]

    # Pre-specified 8-baseline Holm family vs mkv_2b (ALL zero-handicap!)
    comp_names = [
        "tq_mse_2b_cs", "tq_dc_nc_2b_cs", "tq_prod_2b_fair",
        "kivi_2b", "kvquant_2b", "kitty_2b", "polarquant_2b_dc", "skvq_2b_cs",
    ]
    mkv2 = base["per_doc_kl"]["mkv_2b"]
    paired_r7 = {c: r6._paired_summary(mkv2, base["per_doc_kl"][c]) for c in comp_names}
    p_holm = mkv.holm_bonferroni([paired_r7[c]["p_raw"] for c in comp_names])
    for c, ph in zip(comp_names, p_holm):
        paired_r7[c]["p_holm"] = ph
    paired_r7["mkv2b_vs_abl_kbussgang_2b"] = r6._paired_summary(mkv2, base["per_doc_kl"]["abl_kbussgang_2b"])
    base["paired_r7"] = paired_r7

    with open(out_json_path, "w") as f:
        json.dump(base, f, indent=2)
    print(f"[Saved] {out_json_path}", flush=True)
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
    ap.add_argument("--r6-json", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="xpu")
    args = ap.parse_args()
    run_incremental(args.model, args.kind, args.pack, args.r6_json, args.out, args.device)


if __name__ == "__main__":
    main()
