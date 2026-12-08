#!/usr/bin/env python3
"""Paper-grade Inkling-2-Mini evaluation suite (v2 — A100 BF16, unified single attention code path
eliminating stock/quant noise floor, unified eval_tail=2048 & W=256 key mask, unified gated
||W_o (gate_attn * o_far)|| + 64-head LOH-1 KL profiling, strictly byte-accounted K norm,
split no_vnorm ablation, n=18 held-out 8K docs, full 16-item RULER NIAH max_new=64, stress suite)."""
import argparse
import json
import os
import random
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/content")
import mkv_core as mkv
import model_inkling as mi

GLOBAL_VISITS = [5, 11, 17, 23, 29, 35, 41, 47]
BLK, LAG = 256, 128
STOCK_BPT = 64 * 512  # 32,768 B/tok across 64 global KV heads


class InklingPaperEngine(mi.Inkling2LoopEngine):
    def __init__(self, path: str, device: torch.device, dtype=torch.bfloat16, gpu_moe_layers: int = 24):
        self.gpu_moe_layers = gpu_moe_layers
        self.kv_cfg = None
        self.profile_ws: Optional[Tuple[int, ...]] = None
        self.head_scores_raw: Dict[Tuple[int, int, int], List[float]] = {}
        self.head_scores_proj: Dict[Tuple[int, int, int], List[float]] = {}
        super().__init__(path=path, device=device, dtype=dtype)

    def _load_weights(self):
        sf_path = self.path / "model-00001-of-00001.safetensors"
        dev, dt = self.device, self.dtype
        with safe_open(str(sf_path), framework="pt", device="cpu") as f:
            get_bf = lambda k: f.get_tensor(k).to(device=dev, dtype=dt)
            get_f32 = lambda k: f.get_tensor(k).to(device=dev, dtype=torch.float32)

            self.embed_w = get_bf("model.llm.embed.weight")
            self.embed_norm_w = get_bf("model.llm.embed_norm.weight")
            self.final_norm_w = get_bf("model.llm.norm.weight")
            self.final_query = get_f32("model.llm.attn_res.output_query")
            self.lm_head_w = f.get_tensor("model.llm.unembed.weight")[: self.unpadded_vocab].to(device=dev, dtype=dt).contiguous()

            q_qm = f.get_tensor("model.llm.middle_cycle_cross_pass_queries").float().unflatten(0, (-1, 2))
            q_kv = f.get_tensor("model.llm.middle_cycle_cross_pass_kv_queries").float().unflatten(0, (-1, 2))
            self.msg_queries = torch.cat([q_qm[:, :1], q_kv, q_qm[:, 1:]], dim=1).to(dev).contiguous()

            self.W = []
            for i in range(self.n_phys):
                p = f"model.llm.layers.{i}."
                is_sl = self.phys_is_sliding[i]
                is_lp = self.loop_start <= i < self.loop_end
                moe_dev = dev if (self.gpu_moe_layers >= 24 or (6 <= i < 6 + self.gpu_moe_layers)) else torch.device("cpu")
                w = dict(
                    is_sliding=is_sl,
                    is_loop=is_lp,
                    is_boundary=(i % self.n_block == 0),
                    moe_dev=moe_dev,
                    attn_query=get_f32(f"model.llm.attn_res.attn_queries.{i - 1}") if i > 0 else None,
                    mlp_query=get_f32(f"model.llm.attn_res.mlp_queries.{i}"),
                    wq=get_bf(p + "attn.wq_du.weight"),
                    wk=get_bf(p + "attn.wk_dv.weight"),
                    wv=get_bf(p + "attn.wv_dv.weight"),
                    wo=get_bf(p + "attn.wo_ud.weight"),
                    gate_attn=get_bf(p + "attn.gate_attn.weight"),
                    sink_proj=get_bf(p + "attn.attn_sink_proj.weight"),
                    wr=get_bf(p + "attn.wr_du.weight"),
                    rel_proj=get_bf(p + "attn.rel_logits_proj.proj"),
                    q_scale=get_f32(p + "attn.q_l2_clip.scale"),
                    rel_scale=get_f32(p + "attn.rel_l2_clip.scale"),
                    attn_sconv=get_f32(p + "attn_sconv.weight"),
                    mlp_sconv=get_f32(p + "mlp_sconv.weight"),
                    mlp_norm=get_bf(p + "mlp_norm.weight"),
                    router_w=get_f32(p + "mlp.gate.weight"),
                    router_b=get_f32(p + "mlp.gate.bias"),
                )
                if is_sl:
                    w["attn_norm"] = get_bf(p + "attn_norm.weight")
                    w["k_sconv"] = get_f32(p + "attn.k_sconv.weight")
                    w["v_sconv"] = get_f32(p + "attn.v_sconv.weight")
                else:
                    w["q_norm"] = get_bf(p + "q_input_norm.weight")
                    w["k_norm"] = get_bf(p + "k_input_norm.weight")
                    w["v_norm"] = get_bf(p + "v_input_norm.weight")
                    w["k_sconv_static"] = get_f32(p + "attn.k_sconv.static_w")
                    w["k_sconv_proj"] = get_bf(p + "attn.k_sconv.weight_proj")
                    w["v_sconv_static"] = get_f32(p + "attn.v_sconv.static_w")
                    w["v_sconv_proj"] = get_bf(p + "attn.v_sconv.weight_proj")
                if is_lp:
                    for ks, kd in [("attn", "q_ctrl"), ("k", "k_ctrl"), ("v", "v_ctrl"), ("mlp", "m_ctrl")]:
                        w[kd] = (
                            get_bf(p + f"controllers.{ks}.down_weight"),
                            get_f32(p + f"controllers.{ks}.forget_weight"),
                            get_f32(p + f"controllers.{ks}.gain_weight"),
                        )
                has_amax = (p + "mlp.experts.w13_weight_amax") in f.keys()
                w["moe_quant"] = "nvfp4" if has_amax else "mxfp8"
                w["w13_q"] = f.get_tensor(p + "mlp.experts.w13_weight").view(torch.uint8).to(moe_dev)
                w["w13_s"] = f.get_tensor(p + "mlp.experts.w13_weight_scale").view(torch.uint8).to(moe_dev)
                w["w2_q"] = f.get_tensor(p + "mlp.experts.w2_weight").view(torch.uint8).to(moe_dev)
                w["w2_s"] = f.get_tensor(p + "mlp.experts.w2_weight_scale").view(torch.uint8).to(moe_dev)
                if has_amax:
                    w["w13_ef"] = (
                        f.get_tensor(p + "mlp.experts.w13_weight_amax").float()
                        / f.get_tensor(p + "mlp.experts.w13_weight_outer_scale_denominator").float()
                    ).to(dev)
                    w["w2_ef"] = (
                        f.get_tensor(p + "mlp.experts.w2_weight_amax").float()
                        / f.get_tensor(p + "mlp.experts.w2_weight_outer_scale_denominator").float()
                    ).to(dev)
                self.W.append(w)

    def _quant_k(self, k_exact: torch.Tensor, sp: dict) -> torch.Tensor:
        mth = sp["method"]
        if mth == "exact_split":
            return k_exact
        kb = sp.get("k_bits", 2)
        if mth == "int8":
            out = mkv.quant_int8_kv(k_exact)
        elif mth == "fp8":
            out = mkv.quant_fp8_kv(k_exact)
        elif mth == "kivi":
            out = mkv.quant_kivi_k(k_exact, bits=kb, blk=sp.get("k_blk", BLK), exclude_sinks=False)
        elif mth == "kvquant":
            out = mkv.quant_kvquant_k(k_exact, bits=kb, blk=BLK, exclude_sinks=False, outlier_frac=sp.get("outlier_frac", 0.01))
        elif mth == "tq_mse":
            out = mkv.quant_turboquant_mse(
                k_exact, bits=kb, rot_type=sp.get("rot_type", "haar"), seed=sp.get("seed", 1337),
                nc=sp.get("nc", False), use_beta_cb=sp.get("use_beta_cb", True),
                block_center=sp.get("bc", False), exclude_sinks=False,
            )
        elif mth == "tq_outlier":
            out = mkv.quant_turboquant_outlier(
                k_exact, base_bits=kb, n_outlier=sp.get("n_outlier", 32), blk=BLK,
                rot_type=sp.get("rot_type", "haar"), seed=sp.get("seed", 1337),
                nc=sp.get("nc", True), use_beta_cb=sp.get("use_beta_cb", True), exclude_sinks=False,
            )
        elif mth == "tq_prod":
            out = mkv.quant_turboquant_prod(k_exact, bits=kb, rot_type=sp.get("rot_type", "haar"), seed=sp.get("seed", 1337))
        elif mth in ("orig800h", "orig800h_fixed"):
            out = mkv.quant_orig800h_k(k_exact, blk=BLK)
        elif mth == "manifold":
            out = mkv.quant_manifold(
                k_exact, bits=kb, blk=BLK,
                block_center=sp.get("bc", True),
                scale_mode=sp.get("k_scale_mode", "rms"),
                stored_knorm=sp.get("stored_knorm", None),
                exclude_sinks=False,
                had_seed=sp.get("seed", 1337),
                rot_type=sp.get("rot_type", "hadamard"),
            )
        else:
            raise ValueError(mth)
        return out.to(k_exact.dtype)

    def _quant_v(self, v_exact: torch.Tensor, sp: dict) -> torch.Tensor:
        mth = sp["method"]
        if mth == "exact_split":
            return v_exact
        vb = sp.get("v_bits", 2)
        if mth == "int8":
            out = mkv.quant_int8_kv(v_exact)
        elif mth == "fp8":
            out = mkv.quant_fp8_kv(v_exact)
        elif mth == "kivi":
            out = mkv.quant_kivi_v(v_exact, bits=vb, group=sp.get("v_group", v_exact.shape[-1]))
        elif mth == "kvquant":
            out = mkv.quant_kvquant_v(v_exact, bits=vb, outlier_frac=sp.get("outlier_frac", 0.01))
        elif mth == "tq_mse":
            out = mkv.quant_turboquant_mse(
                v_exact, bits=vb, rot_type=sp.get("rot_type", "haar"), seed=sp.get("seed", 1337),
                nc=sp.get("nc", False), use_beta_cb=sp.get("use_beta_cb", True),
                block_center=sp.get("bc", False), exclude_sinks=False,
            )
        elif mth == "tq_outlier":
            out = mkv.quant_turboquant_outlier(
                v_exact, base_bits=vb, n_outlier=sp.get("n_outlier", 32), blk=BLK,
                rot_type=sp.get("rot_type", "haar"), seed=sp.get("seed", 1337),
                nc=sp.get("nc", True), use_beta_cb=sp.get("use_beta_cb", True), exclude_sinks=False,
            )
        elif mth == "tq_prod":
            out = mkv.quant_turboquant_mse(v_exact, bits=vb, rot_type=sp.get("rot_type", "haar"), seed=sp.get("seed", 1337))
        elif mth == "orig800h":
            out = mkv.quant_orig800h_v(v_exact)
        elif mth == "orig800h_fixed":
            out = mkv.quant_orig800h_v_fixed(v_exact)
        elif mth == "manifold":
            out = mkv.quant_manifold(
                v_exact, bits=vb, blk=BLK,
                block_center=sp.get("bc", True),
                scale_mode=sp.get("v_scale_mode", "rms"),
                post_vnorm=sp.get("post_vnorm", True),
                exclude_sinks=False,
                had_seed=sp.get("seed", 1337),
                rot_type=sp.get("rot_type", "hadamard"),
            )
        else:
            raise ValueError(mth)
        return out.to(v_exact.dtype)

    def _tiled_kv_compressed_attention(
        self, visit_idx, phys_idx, q, k_exact, v_exact, rel_s, rel_proj, sinks, q_pos, k_pos, gate_o=None, q_chunk=128
    ):
        """Unified single code path used for BOTH stock reference AND all quantized/windowed arms
        (eliminating any dual-path floating-point noise floor!)."""
        Hq, Tq, d = q.shape
        Hkv, Tk, _ = k_exact.shape
        n_rep = Hq // Hkv
        dt, dev = q.dtype, q.device
        rel_proj_f = rel_proj.float()
        cfg = self.kv_cfg
        prof_ws = self.profile_ws

        if cfg is not None:
            k_qu = k_exact.clone()
            v_qu = v_exact.clone()
            qcache_k, qcache_v = {}, {}
            for kh in range(Hkv):
                sp = cfg.get((visit_idx, kh), {"method": "exact"})
                mth = sp["method"]
                if mth in ("exact", "win"):
                    continue
                kk = tuple(sorted(sp.items()))
                if kk not in qcache_k:
                    qcache_k[kk] = self._quant_k(k_exact, sp)
                    qcache_v[kk] = self._quant_v(v_exact, sp)
                k_qu[kh] = qcache_k[kk][kh]
                v_qu[kh] = qcache_v[kk][kh]

        out = torch.empty((Hq, Tq, d), dtype=dt, device=dev)
        if prof_ws is not None:
            acc_raw = {w: torch.zeros(Hkv, dtype=torch.float64, device=dev) for w in prof_ws}
            acc_proj = {w: torch.zeros(Hkv, dtype=torch.float64, device=dev) for w in prof_ws}
            score_cnt = 0
            wo_w = self.W[phys_idx]["wo"].float()  # [H_out, Hq*d]
            q_prof_start = max(max(prof_ws), Tq - 2048)

        for qs in range(0, Tq, q_chunk):
            qe = min(Tq, qs + q_chunk)
            qc = q[:, qs:qe, :]
            qp = q_pos[qs:qe]
            sk = sinks[:, qs:qe, :].float()
            rl = torch.matmul(rel_s[qs:qe].float(), rel_proj_f).transpose(0, 1)
            q_max = int(qp[-1].item())
            k_end = min(Tk, q_max + 1)
            kp = k_pos[:k_end]
            dist = qp[:, None] - kp[None, :]
            r_valid = (dist >= 0) & (dist < self.rel_extent)
            r_idx = dist.clamp(0, self.rel_extent - 1).unsqueeze(0).expand(Hq, -1, -1)
            r_bias = rl.gather(-1, r_idx)
            r_bias.masked_fill_(~r_valid.unsqueeze(0), 0.0)
            del rl, r_idx, r_valid

            q_bound = ((qp + 1 - LAG).clamp_min(0) // BLK) * BLK
            is_q_pos = kp[None, :] < q_bound[:, None]
            causal_mask = dist < 0

            for kh in range(Hkv):
                qh_s, qh_e = kh * n_rep, (kh + 1) * n_rep
                q_g = qc[qh_s:qh_e]
                sk_g = sk[qh_s:qh_e]
                rb_g = r_bias[qh_s:qh_e]
                ke = k_exact[kh : kh + 1, :k_end]
                ve = v_exact[kh : kh + 1, :k_end]

                sp = None if cfg is None else cfg.get((visit_idx, kh), {"method": "exact"})
                if sp is None or sp["method"] == "exact":
                    sc = torch.matmul(q_g, ke.transpose(-1, -2)).float() * self.scale + rb_g
                    sc.masked_fill_(causal_mask.unsqueeze(0), float("-inf"))
                    m = torch.maximum(sc.max(dim=-1, keepdim=True).values, sk_g)
                    p = torch.exp(sc - m)
                    p = p / (p.sum(dim=-1, keepdim=True) + torch.exp(sk_g - m))
                    out[qh_s:qh_e, qs:qe] = torch.matmul(p.to(dt), ve)
                    if prof_ws is not None and int(qp[0].item()) >= q_prof_start:
                        wo_blk = wo_w[:, qh_s * d : qh_e * d]
                        g_slice = gate_o[qs:qe, qh_s * d : qh_e * d].float()  # [Cq, n_rep*d]
                        for w in prof_ws:
                            far = (dist >= w).unsqueeze(0)
                            o_far = torch.matmul(p.masked_fill(~far, 0.0).to(dt), ve).float()  # [n_rep, Cq, d]
                            acc_raw[w][kh] += o_far.norm(dim=-1).mean(dim=0).sum().double()
                            o_gated = o_far.transpose(0, 1).reshape(qe - qs, n_rep * d) * g_slice
                            acc_proj[w][kh] += F.linear(o_gated, wo_blk).norm(dim=-1).sum().double()
                        if kh == 0:
                            score_cnt += (qe - qs)
                elif sp["method"] == "win":
                    win_sz = sp.get("win", 1024)
                    sc = torch.matmul(q_g, ke.transpose(-1, -2)).float() * self.scale + rb_g
                    sc.masked_fill_((causal_mask | (dist >= win_sz)).unsqueeze(0), float("-inf"))
                    m = torch.maximum(sc.max(dim=-1, keepdim=True).values, sk_g)
                    p = torch.exp(sc - m)
                    p = p / (p.sum(dim=-1, keepdim=True) + torch.exp(sk_g - m))
                    out[qh_s:qh_e, qs:qe] = torch.matmul(p.to(dt), ve)
                else:
                    kq = k_qu[kh : kh + 1, :k_end]
                    vq = v_qu[kh : kh + 1, :k_end]
                    sc_ex = torch.matmul(q_g, ke.transpose(-1, -2)).float()
                    sc_qu = torch.matmul(q_g, kq.transpose(-1, -2)).float()
                    sc = torch.where(is_q_pos.unsqueeze(0), sc_qu, sc_ex) * self.scale + rb_g
                    sc.masked_fill_(causal_mask.unsqueeze(0), float("-inf"))
                    m = torch.maximum(sc.max(dim=-1, keepdim=True).values, sk_g)
                    p = torch.exp(sc - m)
                    p = p / (p.sum(dim=-1, keepdim=True) + torch.exp(sk_g - m))
                    p_ex = p.masked_fill(is_q_pos.unsqueeze(0), 0.0).to(dt)
                    p_qu = p.masked_fill(~is_q_pos.unsqueeze(0), 0.0).to(dt)
                    out[qh_s:qh_e, qs:qe] = torch.matmul(p_ex, ve) + torch.matmul(p_qu, vq)
            del r_bias, dist, causal_mask, is_q_pos

        if prof_ws is not None and score_cnt > 0:
            for w in prof_ws:
                for kh in range(Hkv):
                    self.head_scores_raw.setdefault((w, visit_idx, kh), []).append(float((acc_raw[w][kh] / score_cnt).item()))
                    self.head_scores_proj.setdefault((w, visit_idx, kh), []).append(float((acc_proj[w][kh] / score_cnt).item()))

        if cfg is not None:
            del k_qu, v_qu, qcache_k, qcache_v
        return out.transpose(0, 1).reshape(Tq, Hq * d).contiguous()

    def layer_forward(self, visit_idx, phys_idx, h, block_states, pos, messages=None, vcache=None, prefix_kv=None, kv_hook=None, q_chunk=128):
        w = self.W[phys_idx]
        # CRITICAL FIX: ALL global layers ALWAYS use this single unified path (both stock & quantized!)
        # Only SWA layers or cached-decode calls (vcache is not None) delegate to super().
        if w["is_sliding"] or (vcache is not None):
            return super().layer_forward(visit_idx, phys_idx, h, block_states, pos, messages, vcache, prefix_kv, kv_hook, q_chunk)
        dt, T = h.dtype, h.shape[0]
        block_residual = h
        if w["attn_query"] is None:
            q_in = k_in = v_in = h
        else:
            qkv_in = mi.block_attn_res(w["attn_query"], block_states, h, self.eps)
            q_in, k_in, v_in = qkv_in[:, 0, :], qkv_in[:, 1, :], qkv_in[:, 2, :]
        if messages is not None:
            q_m, k_m, v_m, mlp_m = messages.unbind(-2)
            q_in = mi.message_gate(q_in, q_m, *w["q_ctrl"], self.eps)
            k_in = mi.message_gate(k_in, k_m, *w["k_ctrl"], self.eps)
            v_in = mi.message_gate(v_in, v_m, *w["v_ctrl"], self.eps)
        q_h = mi.weighted_rms_norm(q_in, w["q_norm"], self.eps).to(dt)
        k_h = mi.weighted_rms_norm(k_in, w["k_norm"], self.eps).to(dt)
        v_h = mi.weighted_rms_norm(v_in, w["v_norm"], self.eps).to(dt)

        q = F.linear(q_h, w["wq"]).view(T, self.n_heads, self.head_dim)
        q = mi.l2_clip(q.float() * w["q_scale"].unsqueeze(0), self.qk_clip)
        tau = mi.log_scale_factor(pos, self.log_floor, self.log_alpha)
        q = (q.float() * tau[:, None, None]).to(dt).transpose(0, 1).contiguous()

        k, v, _, _, _, _ = self.project_global_kv_from_inputs(phys_idx, k_h, v_h, None, None)
        rel_s = F.linear(q_h, w["wr"]).view(T, self.n_heads, self.d_rel)
        rel_s = mi.l2_clip(rel_s.float() * w["rel_scale"].unsqueeze(0), self.rel_clip).float() * tau[:, None, None]
        sinks = F.linear(q_h, w["sink_proj"]).transpose(0, 1).unsqueeze(-1).contiguous()
        gate_o = torch.sigmoid(F.linear(q_h, w["gate_attn"]).float())

        attn_out = self._tiled_kv_compressed_attention(
            visit_idx, phys_idx, q, k, v, rel_s, w["rel_proj"], sinks, pos, pos, gate_o=gate_o, q_chunk=q_chunk
        )
        attn_out = F.linear((attn_out.float() * gate_o).to(dt), w["wo"])
        attn_out, _ = mi.short_conv1d(attn_out, w["attn_sconv"], conv_state=None)

        res = attn_out.float()
        if w["is_boundary"]:
            bs_next = torch.cat([block_states, block_residual.unsqueeze(-2)], dim=-2)
        else:
            bs_next = block_states
            res = block_residual.float() + res

        mlp_in = mi.block_attn_res(w["mlp_query"], bs_next, res, self.eps)
        if messages is not None:
            mlp_in = mi.message_gate(mlp_in, mlp_m, *w["m_ctrl"], self.eps)
        mlp_out = self._run_moe(phys_idx, mi.weighted_rms_norm(mlp_in, w["mlp_norm"], self.eps).to(dt))
        mlp_out, _ = mi.short_conv1d(mlp_out, w["mlp_sconv"], conv_state=None)
        return (res + mlp_out.float()).to(dt), bs_next

    def eval_tail_nll_kl(self, input_ids: torch.Tensor, eval_tail: int, ref_lp_cpu=None):
        T = input_ids.shape[0]
        pos = torch.arange(T, device=self.device, dtype=torch.long)
        h = mi.weighted_rms_norm(F.embedding(input_ids, self.embed_w), self.embed_norm_w, self.eps).to(self.dtype)
        bs = h.new_zeros((T, 0, self.hidden))
        v = 0
        for phys in range(self.loop_start):
            h, bs = self.layer_forward(v, phys, h, bs, pos, messages=None, q_chunk=128); v += 1
        pre_loop_h, pre_loop_bs = h, bs
        num_pre_blocks = pre_loop_bs.shape[-2]
        for phys in range(self.loop_start, self.loop_end):
            h, bs = self.layer_forward(v, phys, h, bs, pos, messages=None, q_chunk=128); v += 1
        for lp in range(1, self.loop_passes):
            prev_bs = bs[:, num_pre_blocks + 1 :, :]
            prev_h = h
            h, bs = pre_loop_h, pre_loop_bs
            for k, phys in enumerate(range(self.loop_start, self.loop_end)):
                msgs = mi.block_attn_res(self.msg_queries[k], prev_bs, prev_h, self.eps)
                h, bs = self.layer_forward(v, phys, h, bs, pos, messages=msgs, q_chunk=128); v += 1
        del pre_loop_h, pre_loop_bs
        for phys in range(self.loop_end, self.n_phys):
            h, bs = self.layer_forward(v, phys, h, bs, pos, messages=None, q_chunk=128); v += 1
        bs_t = bs[-(eval_tail + 1) : -1]
        h_t = h[-(eval_tail + 1) : -1]
        out_f = mi.weighted_rms_norm(mi.block_attn_res(self.final_query, bs_t, h_t, self.eps), self.final_norm_w, self.eps).to(self.dtype)
        del bs, h, bs_t, h_t
        tgt = input_ids[T - eval_tail :]
        lps_out, nlls_out, kls_out = [], [], []
        for s in range(0, eval_tail, 256):
            e = min(s + 256, eval_tail)
            lg = F.linear(out_f[s:e], self.lm_head_w).float()
            lg = torch.tanh(lg / self.logit_cap) * self.logit_cap
            lp = F.log_softmax(lg, dim=-1)
            nll = -lp.gather(1, tgt[s:e, None])[:, 0]
            nlls_out.append(nll.cpu())
            if ref_lp_cpu is None:
                lps_out.append(lp.half().cpu())
            else:
                rlp = ref_lp_cpu[s:e].to(lp.device, dtype=torch.float32)
                kls_out.append((rlp.exp() * (rlp - lp)).sum(dim=-1).cpu())
            del lg, lp, nll
        del out_f
        if ref_lp_cpu is None:
            return torch.cat(lps_out), torch.cat(nlls_out)
        return torch.cat(nlls_out), torch.cat(kls_out)


def cached_generate_ink(eng: InklingPaperEngine, pids: List[int], kv_cfg, max_new: int = 64) -> List[int]:
    dev = eng.device
    T = len(pids)
    caches = eng.new_caches()
    eng.kv_cfg = None
    eng.profile_ws = None
    with torch.no_grad():
        x_pre = torch.tensor(pids[:-1], dtype=torch.long, device=dev)
        _ = eng.forward_exact(x_pre, caches=caches, pos_offset=0, keep_last=1, q_chunk=128)
        q_end = max(0, ((T - 1 - LAG) // BLK) * BLK)
        if kv_cfg is not None and q_end > 0:
            for v_idx in GLOBAL_VISITS:
                vc = caches[v_idx]
                ke = vc.k[:, :q_end, :]
                ve = vc.v[:, :q_end, :]
                qcache_k, qcache_v = {}, {}
                for kh in range(eng.n_kv):
                    sp = kv_cfg.get((v_idx, kh), {"method": "exact"})
                    mth = sp["method"]
                    if mth in ("exact", "win"):
                        continue
                    kk = tuple(sorted(sp.items()))
                    if kk not in qcache_k:
                        qcache_k[kk] = eng._quant_k(ke, sp)
                        qcache_v[kk] = eng._quant_v(ve, sp)
                    vc.k[kh, :q_end, :] = qcache_k[kk][kh]
                    vc.v[kh, :q_end, :] = qcache_v[kk][kh]
                del qcache_k, qcache_v
        cur = torch.tensor([pids[-1]], dtype=torch.long, device=dev)
        pos = T - 1
        gen = []
        for _ in range(max_new):
            lg = eng.forward_exact(cur, caches=caches, pos_offset=pos, keep_last=1, q_chunk=128)[0]
            nxt = int(lg.argmax(-1).item())
            gen.append(nxt)
            cur = torch.tensor([nxt], dtype=torch.long, device=dev)
            pos += 1
    del caches
    return gen


def eval_per_doc_ink(eng, docs, ref_lps, ref_nlls, key_masks, drop_dkces_per_doc, cfg, eval_tail=2048):
    eng.kv_cfg = cfg
    eng.profile_ws = None
    doc_dce, doc_kl, doc_dkce, doc_krec, doc_n_key = [], [], [], [], []
    tot_kce = tot_ref_kce = 0.0
    tot_k = 0
    with torch.no_grad():
        for idx, ids in enumerate(docs):
            nll_all, kl_all = eng.eval_tail_nll_kl(ids, eval_tail, ref_lps[idx])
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


def cfg_bytes_all(cfg):
    specs = [cfg.get((v, kh), {"method": "exact"}) for v in GLOBAL_VISITS for kh in range(8)]
    nom, eff8 = mkv.effective_bytes(specs, 8192)
    _, eff32 = mkv.effective_bytes(specs, 32768)
    return round(nom, 2), round(eff8, 2), round(eff32, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default="/content/inkling_paper_pack_v2.pt")
    ap.add_argument("--ruler", default="/content/ruler_inkling_sub.pt")
    ap.add_argument("--out", default="/content/inkling_paper_results.json")
    ap.add_argument("--n-eval", type=int, default=18)
    ap.add_argument("--n-loh-calib", type=int, default=2)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    snap = snapshot_download(
        "thinkingmachines/Inkling-2-Mini",
        allow_patterns=["config.json", "model-00001-of-00001.safetensors", "tokenizer*", "*.json"],
    )
    tok = AutoTokenizer.from_pretrained(snap)
    cc = torch.cuda.get_device_capability(0)
    use_dtype = torch.bfloat16 if cc[0] >= 8 else torch.float16
    total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    gpu_moe = 24 if total_gb >= 22.0 else 8
    eng = InklingPaperEngine(snap, device=torch.device("cuda"), dtype=use_dtype, gpu_moe_layers=gpu_moe)
    print(f"Loaded Inkling-2-Mini in {time.time()-t0:.1f}s (dtype={use_dtype}, gpu_moe={gpu_moe}, VRAM={total_gb:.1f}GB)", flush=True)

    pack = torch.load(args.pack, map_location="cpu", weights_only=False)
    calib_docs = [torch.tensor(d[:8192], dtype=torch.long, device="cuda") for d in pack["calib"]]
    stride = max(1, len(pack["eval_8k"]) // args.n_eval)
    eval_docs = [torch.tensor(pack["eval_8k"][i][:8192], dtype=torch.long, device="cuda") for i in range(0, len(pack["eval_8k"]), stride)][: args.n_eval]
    eval_doms = [pack["eval_8k_domains"][i] for i in range(0, len(pack["eval_8k"]), stride)][: args.n_eval]

    def all64(sp):
        return {(v, kh): sp for v in GLOBAL_VISITS for kh in range(8)}

    def skip_fl(sp):
        return {(v, kh): ({"method": "exact"} if v in (GLOBAL_VISITS[0], GLOBAL_VISITS[-1]) else sp) for v in GLOBAL_VISITS for kh in range(8)}

    existing = {}
    if args.resume and os.path.exists(args.out):
        with open(args.out) as f:
            existing = json.load(f)
        print(f"[RESUME] Loaded {args.out}: {len(existing.get('eval_8k', {}))} 8K arms", flush=True)

    # 1. Unified Disjoint Profiling: gated ||W_o (gate_attn * o_far)|| at W=256 & 1024 + 64-head LOH-1 KL!
    if existing.get("ranked_heads_loh_w1024"):
        ranked_raw_w256 = existing["ranked_heads_raw_w256"]
        ranked_raw_w1024 = existing["ranked_heads_raw_w1024"]
        ranked_proj_w256 = existing["ranked_heads_proj_w256"]
        ranked_proj_w1024 = existing["ranked_heads_proj_w1024"]
        ranked_loh_w1024 = existing["ranked_heads_loh_w1024"]
    else:
        print(f"\n=== STEP 1: UNIFIED PROFILING ({len(calib_docs)} calib docs x 8K, 64 global heads) ===", flush=True)
        eng.kv_cfg = all64({"method": "exact"})
        eng.profile_ws = (256, 1024)
        eng.head_scores_raw = {}; eng.head_scores_proj = {}
        with torch.no_grad():
            for ids in calib_docs:
                _ = eng.eval_tail_nll_kl(ids, 256)
        eng.profile_ws = None
        ranked_raw_w256 = sorted([(v, kh, float(np.mean(eng.head_scores_raw[(256, v, kh)]))) for v in GLOBAL_VISITS for kh in range(8)], key=lambda r: r[2])
        ranked_raw_w1024 = sorted([(v, kh, float(np.mean(eng.head_scores_raw[(1024, v, kh)]))) for v in GLOBAL_VISITS for kh in range(8)], key=lambda r: r[2])
        ranked_proj_w256 = sorted([(v, kh, float(np.mean(eng.head_scores_proj[(256, v, kh)]))) for v in GLOBAL_VISITS for kh in range(8)], key=lambda r: r[2])
        ranked_proj_w1024 = sorted([(v, kh, float(np.mean(eng.head_scores_proj[(1024, v, kh)]))) for v in GLOBAL_VISITS for kh in range(8)], key=lambda r: r[2])
        print("  1a. Gated ||W_o o_far(256)||:", [(f"v{v}h{kh}", round(s, 3)) for v, kh, s in ranked_proj_w256[:5]], "...", [(f"v{v}h{kh}", round(s, 3)) for v, kh, s in ranked_proj_w256[-4:]], flush=True)

        c_sub = calib_docs[: args.n_loh_calib]
        eng.kv_cfg = all64({"method": "exact"})
        c_lps, c_nlls = [], []
        with torch.no_grad():
            for ids in c_sub:
                lp_c, nll_c = eng.eval_tail_nll_kl(ids, 1024)
                c_lps.append(lp_c); c_nlls.append(nll_c)
        loh_scores = []
        for v_idx in GLOBAL_VISITS:
            for kh in range(8):
                cfg_1 = {(vv, hh): ({"method": "win", "win": 1024, "exact_sinks": False} if (vv == v_idx and hh == kh) else {"method": "exact"}) for vv in GLOBAL_VISITS for hh in range(8)}
                eng.kv_cfg = cfg_1
                kls = []
                with torch.no_grad():
                    for idx_c, ids in enumerate(c_sub):
                        _, kl_c = eng.eval_tail_nll_kl(ids, 1024, c_lps[idx_c])
                        kls.append(float(kl_c.mean().item()))
                loh_scores.append((v_idx, kh, float(np.mean(kls))))
        ranked_loh_w1024 = sorted(loh_scores, key=lambda r: r[2])
        print("  1b. Calib LOH-1 KL (W=1024):", [(f"v{v}h{kh}", round(s, 5)) for v, kh, s in ranked_loh_w1024[:5]], "...", [(f"v{v}h{kh}", round(s, 5)) for v, kh, s in ranked_loh_w1024[-4:]], flush=True)
        del c_lps, c_nlls

    # 2. Stock ref + unified W=256 key mask on eval_tail=2048!
    eval_tail = 2048
    print(f"\n=== STEP 2: HELD-OUT {len(eval_docs)} x 8K (eval_tail={eval_tail}, W=256 key mask) ===", flush=True)
    eng.kv_cfg = all64({"method": "exact"})
    ref_lps, ref_nlls = [], []
    with torch.no_grad():
        for ids in eval_docs:
            lp_c, nll_c = eng.eval_tail_nll_kl(ids, eval_tail)
            ref_lps.append(lp_c); ref_nlls.append(nll_c)
    sce = float(torch.cat(ref_nlls).mean().item())

    eng.kv_cfg = all64({"method": "win", "win": 256, "exact_sinks": False})
    key_masks, drop_nlls, drop_dkces_per_doc = [], [], []
    with torch.no_grad():
        for idx, ids in enumerate(eval_docs):
            nll, _ = eng.eval_tail_nll_kl(ids, eval_tail, ref_lps[idx])
            drop_nlls.append(nll)
            km = (nll - ref_nlls[idx]) > 1.0
            key_masks.append(km)
            drop_dkces_per_doc.append(float((nll[km] - ref_nlls[idx][km]).mean().item()) if int(km.sum()) > 0 else 1.0)
    drop_dkce = float(torch.cat([d[m] - r[m] for d, r, m in zip(drop_nlls, ref_nlls, key_masks)]).mean().item())
    print(f"STOCK 8K CE={sce:.4f} | key_toks={sum(int(m.sum()) for m in key_masks)} | drop_dkCE=+{drop_dkce:.4f}", flush=True)

    S_EXACT_SPLIT = {"method": "exact_split", "exact_sinks": False}
    S_INT8 = {"method": "int8", "k_bits": 8, "v_bits": 8, "exact_sinks": False}
    S_FP8 = {"method": "fp8", "k_bits": 8, "v_bits": 8, "exact_sinks": False}
    S_ORIG_HIST = {"method": "orig800h", "k_bits": 2, "v_bits": 1, "exact_sinks": False}
    S_ORIG_FIXED = {"method": "orig800h_fixed", "k_bits": 2, "v_bits": 1, "exact_sinks": False}
    S_KIVI_G32 = {"method": "kivi", "k_bits": 2, "v_bits": 2, "k_blk": 32, "v_group": 32, "exact_sinks": False}
    S_KIVI_G256 = {"method": "kivi", "k_bits": 2, "v_bits": 2, "k_blk": 256, "v_group": 128, "exact_sinks": False}
    S_KVQ_1P_22 = {"method": "kvquant", "k_bits": 2, "v_bits": 2, "outlier_frac": 0.01, "exact_sinks": False}
    S_KVQ_0P_22 = {"method": "kvquant", "k_bits": 2, "v_bits": 2, "outlier_frac": 0.0, "exact_sinks": False}
    S_TQM_HAAR_22 = {"method": "tq_mse", "k_bits": 2, "v_bits": 2, "rot_type": "haar", "nc": False, "exact_sinks": False}
    S_TQM_NC_22 = {"method": "tq_mse", "k_bits": 2, "v_bits": 2, "rot_type": "haar", "nc": True, "exact_sinks": False}
    S_TQ_OUT_25 = {"method": "tq_outlier", "k_bits": 2, "v_bits": 2, "n_outlier": 32, "rot_type": "haar", "nc": True, "exact_sinks": False}
    S_TQP_22 = {"method": "tq_prod", "k_bits": 2, "v_bits": 2, "rot_type": "haar", "exact_sinks": False}
    S_TQM_NC_32 = {"method": "tq_mse", "k_bits": 3, "v_bits": 2, "rot_type": "haar", "nc": True, "exact_sinks": False}
    S_TQM_NC_33 = {"method": "tq_mse", "k_bits": 3, "v_bits": 3, "rot_type": "haar", "nc": True, "exact_sinks": False}
    S_TQM_NC_43 = {"method": "tq_mse", "k_bits": 4, "v_bits": 3, "rot_type": "haar", "nc": True, "exact_sinks": False}

    # Strictly honest 0-extra-byte Inkling ManifoldKV (stored_knorm=None, k_scale_mode="rms", post_vnorm=True!)
    # PLUS explicit stored_knorm="fp8" (+1 B/head) comparison!
    S_M21 = {"method": "manifold", "k_bits": 2, "v_bits": 1, "bc": True, "k_scale_mode": "rms", "stored_knorm": None, "v_scale_mode": "rms", "post_vnorm": True, "exact_sinks": False}
    S_M22 = {"method": "manifold", "k_bits": 2, "v_bits": 2, "bc": True, "k_scale_mode": "rms", "stored_knorm": None, "v_scale_mode": "rms", "post_vnorm": True, "exact_sinks": False}
    S_M32 = {"method": "manifold", "k_bits": 3, "v_bits": 2, "bc": True, "k_scale_mode": "rms", "stored_knorm": None, "v_scale_mode": "rms", "post_vnorm": True, "exact_sinks": False}
    S_M33 = {"method": "manifold", "k_bits": 3, "v_bits": 3, "bc": True, "k_scale_mode": "rms", "stored_knorm": None, "v_scale_mode": "rms", "post_vnorm": True, "exact_sinks": False}
    S_M43 = {"method": "manifold", "k_bits": 4, "v_bits": 3, "bc": True, "k_scale_mode": "rms", "stored_knorm": None, "v_scale_mode": "rms", "post_vnorm": True, "exact_sinks": False}
    S_M44 = {"method": "manifold", "k_bits": 4, "v_bits": 4, "bc": True, "k_scale_mode": "rms", "stored_knorm": None, "v_scale_mode": "rms", "post_vnorm": True, "exact_sinks": False}

    bottom6_loh = {(v, kh) for v, kh, _ in ranked_loh_w1024[:6]}
    bottom16_loh = {(v, kh) for v, kh, _ in ranked_loh_w1024[:16]}
    arms = [
        ("ref_exact_split", all64(S_EXACT_SPLIT)),
        ("ref_int8_q8_kv", all64(S_INT8)),
        ("ref_fp8_kv", all64(S_FP8)),
        ("orig_800h_hist_all64", all64(S_ORIG_HIST)),
        ("orig_800h_fixed_all64", all64(S_ORIG_FIXED)),
        ("kivi_native_g32_2b2b", all64(S_KIVI_G32)),
        ("kivi_g256_2b2b", all64(S_KIVI_G256)),
        ("kvquant_1pct_2b2b", all64(S_KVQ_1P_22)),
        ("kvquant_noout_2b2b", all64(S_KVQ_0P_22)),
        ("tq_mse_haar_2b2b", all64(S_TQM_HAAR_22)),
        ("tq_mse_nc_2b2b", all64(S_TQM_NC_22)),
        ("tq_mse_nc_skipfl_2b2b", skip_fl(S_TQM_NC_22)),
        ("tq_outlier_2p5b", all64(S_TQ_OUT_25)),
        ("tq_prod_2b2b", all64(S_TQP_22)),
        ("manifold_2b1b_0b", all64(S_M21)),
        ("manifold_2b1b_knfp8", all64({**S_M21, "stored_knorm": "fp8"})),
        ("manifold_2b2b_0b", all64(S_M22)),
        ("manifold_2b2b_knfp8", all64({**S_M22, "stored_knorm": "fp8"})),
        ("manifold_2b2b_seed2026", all64({**S_M22, "seed": 2026})),
        ("manifold_2b2b_seed9999", all64({**S_M22, "seed": 9999})),
        ("tq_mse_nc_3b2b", all64(S_TQM_NC_32)),
        ("manifold_3b2b_0b", all64(S_M32)),
        ("tq_mse_nc_3b3b", all64(S_TQM_NC_33)),
        ("manifold_3b3b_0b", all64(S_M33)),
        ("tq_mse_nc_4b3b", all64(S_TQM_NC_43)),
        ("manifold_4b3b_0b", all64(S_M43)),
        ("manifold_4b4b_0b", all64(S_M44)),
        # Cleanly split causal ablations on manifold_2b1b_0b
        ("abl_2b1b_no_vnorm_keep_vrms", all64({**S_M21, "post_vnorm": False, "v_scale_mode": "rms"})),
        ("abl_2b1b_no_vnorm_ols", all64({**S_M21, "post_vnorm": False, "v_scale_mode": "ols"})),
        ("abl_2b1b_no_bc", all64({**S_M21, "bc": False})),
        # LOH-1 ranked head windowing sweep (fair SWA-saturation test!)
        ("abl_2b1b_loh_win6_w256", {(v, kh): ({"method": "win", "win": 256, "exact_sinks": False} if (v, kh) in bottom6_loh else S_M21) for v in GLOBAL_VISITS for kh in range(8)}),
        ("abl_2b1b_loh_win6_w1024", {(v, kh): ({"method": "win", "win": 1024, "exact_sinks": False} if (v, kh) in bottom6_loh else S_M21) for v in GLOBAL_VISITS for kh in range(8)}),
        ("abl_2b1b_loh_win6_w2048", {(v, kh): ({"method": "win", "win": 2048, "exact_sinks": False} if (v, kh) in bottom6_loh else S_M21) for v in GLOBAL_VISITS for kh in range(8)}),
        ("abl_2b1b_loh_win16_w1024", {(v, kh): ({"method": "win", "win": 1024, "exact_sinks": False} if (v, kh) in bottom16_loh else S_M21) for v in GLOBAL_VISITS for kh in range(8)}),
    ]

    res = {
        "model": "thinkingmachines/Inkling-2-Mini",
        "dtype": str(use_dtype),
        "stock_bpt": STOCK_BPT,
        "swa_fixed_bytes_per_seq_bf16": 40 * 1024 * 8 * 512,  # 40 SWA visits x W=1024 x 8 heads x 512 B = 167,772,160 B (~160 MiB)
        "eval_tail": eval_tail,
        "key_drop_w": 256,
        "n_calib": len(calib_docs),
        "ranked_heads_raw_w256": ranked_raw_w256,
        "ranked_heads_raw_w1024": ranked_raw_w1024,
        "ranked_heads_proj_w256": ranked_proj_w256,
        "ranked_heads_proj_w1024": ranked_proj_w1024,
        "ranked_heads_loh_w1024": ranked_loh_w1024,
        "eval_8k_domains": eval_doms,
        "stock_8k_ce": sce,
        "drop_8k_dkce": drop_dkce,
        "eval_8k": {},
        "ruler": {},
        "adversarial": {},
    }

    res["eval_8k"] = existing.get("eval_8k", {})
    res["ruler"] = existing.get("ruler", {})
    res["adversarial"] = existing.get("adversarial", {})

    print(f"{'ARM':<30} {'NomB':>6} {'Eff8K':>6} {'KL [95% t-CI]':>24} {'dCE':>8} {'KeyRec':>7}", flush=True)
    print("-" * 88, flush=True)
    for name, cfg in arms:
        if name in res["eval_8k"]:
            continue
        nom, eff8, eff32 = cfg_bytes_all(cfg)
        st = eval_per_doc_ink(eng, eval_docs, ref_lps, ref_nlls, key_masks, drop_dkces_per_doc, cfg, eval_tail=eval_tail)
        km_v, kl_v, kh_v = st["kl_ci"]
        krec = 100.0 * (1.0 - st["dkce_pooled"] / max(1e-6, drop_dkce))
        st["bpt"] = nom; st["eff_bpt_8k"] = eff8; st["eff_bpt_32k"] = eff32; st["krec"] = krec
        res["eval_8k"][name] = st
        print(f"{name:<30} {nom:>6.0f} {eff8:>6.0f} {km_v:>7.5f} [{kl_v:.5f},{kh_v:.5f}] {st['dce_ci'][0]:>+8.4f} {krec:>6.1f}%", flush=True)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)

    # 3. Full 16-item RULER NIAH (max_new=64 across all 6 arms!)
    r_items = torch.load(args.ruler, map_location="cpu", weights_only=False)
    print(f"\n=== STEP 3: CACHED RULER NIAH ({len(r_items)} x 8K, max_new=64) ===", flush=True)
    eval_gen_arms = [
        ("stock", None),
        ("orig_800h_fixed_all64", all64(S_ORIG_FIXED)),
        ("kivi_g256_2b2b", all64(S_KIVI_G256)),
        ("tq_mse_nc_2b2b", all64(S_TQM_NC_22)),
        ("manifold_2b1b_0b", all64(S_M21)),
        ("manifold_2b2b_0b", all64(S_M22)),
    ]
    for name, cfg in eval_gen_arms:
        by_task = {}
        tot_exact = 0
        tot_rec = 0.0
        for it in r_items:
            gen_ids = cached_generate_ink(eng, it["ids"], cfg, max_new=64)
            txt = tok.decode(gen_ids)
            ans_list = [str(a) for a in it["answers"]]
            rec = sum(1 for a in ans_list if a in txt) / max(1, len(ans_list))
            exact = int(rec == 1.0)
            tot_exact += exact; tot_rec += rec
            t = it["task"]
            by_task.setdefault(t, [0, 0])
            by_task[t][0] += exact; by_task[t][1] += 1
        res["ruler"][name] = {"exact": tot_exact, "mean_recall": tot_rec / len(r_items), "n": len(r_items), "max_new": 64, "by_task": by_task}
        print(f"  RULER {name:<24}: {tot_exact}/{len(r_items)} (rec={100*tot_rec/len(r_items):.1f}%) | {by_task}", flush=True)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)

    # 4. Adversarial Stress Suite (12 near-coll + 8 struct JSON/hex OOD)
    print("\n=== STEP 4: ADVERSARIAL STRESS SUITE ===", flush=True)
    NOISE = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
    nc_items = []
    for idx in range(12):
        rng = random.Random(7000 + idx)
        codes = [f"{rng.randint(1000, 9999)}" for _ in range(16)]
        lines = [f"Record vault-A7X{k+1:02d} has verification pin {codes[k]}." for k in range(16)]
        tk = rng.randrange(16)
        prompt = f"{NOISE * 120}\n" + "\n".join(lines) + f"\n{NOISE * 360}\n\nQuestion: What is the verification pin of vault-A7X{tk+1:02d}?\nAnswer: The verification pin of vault-A7X{tk+1:02d} is"
        nc_items.append((tok(prompt)["input_ids"], codes[tk], set(codes) - {codes[tk]}))
    ood_items = []
    for idx in range(8):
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

    res["adversarial"] = {"near_collision": {}, "structured_ood": {}}
    for name, cfg in eval_gen_arms:
        nc_hit = nc_coll = 0
        for pids, ans, distractors in nc_items:
            txt = tok.decode(cached_generate_ink(eng, pids, cfg, max_new=10))
            if ans in txt:
                nc_hit += 1
            elif any(d in txt for d in distractors):
                nc_coll += 1
        ood_hit = 0
        for pids, ans in ood_items:
            txt = tok.decode(cached_generate_ink(eng, pids, cfg, max_new=16))
            if ans in txt:
                ood_hit += 1
        res["adversarial"]["near_collision"][name] = {"hits": nc_hit, "collisions": nc_coll, "n": len(nc_items)}
        res["adversarial"]["structured_ood"][name] = {"hits": ood_hit, "n": len(ood_items)}
        print(f"  ADV {name:<24}: near-coll={nc_hit}/{len(nc_items)} (coll={nc_coll}) | struct-OOD={ood_hit}/{len(ood_items)}", flush=True)

    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nDONE in {time.time()-t0:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
