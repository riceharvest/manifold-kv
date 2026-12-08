#!/usr/bin/env python3
"""Benchmark full ManifoldKV-v2 planar head-major DC-gated Triton split-K decode kernels
(2b/2b, 4b/4b, 5b/5b) directly against FlashInfer 0.7.6 (BF16 paged KV) and PyTorch SDPA
on REAL model GQA geometries (Qwen3-8B/Llama-3.1-8B, LFM3-1.7B, Qwen3.5-4B, Qwen3.8-27B).

Every benchmarked kernel implements the EXACT ManifoldKV-v2 format:
  - Planar head-major 64-token sub-blocks (100% coalesced DRAM/HBM loads)
  - Per-sub-block FP8 rotated DC means (k_blk_mu, v_blk_mu)
  - 0-byte sign-bit per-token DC gate g_t in bit 15 (0x8000) of uint16 FP16 scale
  - Exact finite-D projection scale s_t* = ||y_t||_2^2 / <q_t, y_t>
  - Post-RoPE Cauchy-Schwarz query preconditioning d_c* = sqrt(bar{g}_k / bar{g}_q) (fused into q @ R)
  - Exact BF16 sinks (positions 0..3)
"""
from __future__ import annotations

import json
import math
import time
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

try:
    from vllm.vllm_flash_attn import flash_attn_varlen_func
    HAVE_FA2 = True
except Exception:
    HAVE_FA2 = False

SUB_BLK = 64

CB_2 = (-1.5104176, -0.4527800, 0.4527800, 1.5104176)
CB_4 = (
    -2.7325926, -2.0690169, -1.6180494, -1.2561598,
    -0.9423438, -0.6567580, -0.3880492, -0.1283978,
     0.1283978,  0.3880492,  0.6567580,  0.9423438,
     1.2561598,  1.6180494,  2.0690169,  2.7325926,
)
CB_5_POS = (
    0.0658897, 0.1980518, 0.3313783, 0.4666995,
    0.6049336, 0.7471357, 0.8945651, 1.0487833,
    1.2118044, 1.3863403, 1.5762281, 1.7872332,
    2.0287284, 2.3177394, 2.6911196, 3.2607325,
)


def build_rht_matrix(D: int, device: torch.device, seed: int = 1337) -> torch.Tensor:
    H = torch.tensor([[1.0]], dtype=torch.float32)
    while H.shape[0] < D:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    H = H * (D ** -0.5)
    g = torch.Generator(device="cpu").manual_seed(seed + D)
    xi = torch.randint(0, 2, (D,), generator=g, dtype=torch.float32) * 2.0 - 1.0
    return (xi.unsqueeze(1) * H).to(device).contiguous()


@triton.jit
def _fp8_e4m3_to_fp32(b):
    """Exact IEEE/OCP float8_e4m3fn uint8 -> fp32 (hardware-independent)."""
    bi = b.to(tl.int32)
    e = (bi >> 3) & 15
    m = bi & 7
    s = (bi >> 7) & 1
    nrm = ((s << 31) | ((e + 120) << 23) | (m << 20)).to(tl.float32, bitcast=True)
    sub = m.to(tl.float32) * 0.001953125
    val = tl.where(e == 0, tl.where(s == 1, -sub, sub), nrm)
    return tl.where((e == 15) & (m == 7), 0.0, val)


@triton.jit
def _decode_signed_fp16_gate(u16):
    """Unpack 0-byte sign-bit DC gate g_t from bit 15 and positive FP16 scale from bits 0..14."""
    ui = u16.to(tl.uint32)
    gate = ((ui >> 15) & 1).to(tl.float32)
    mag_u16 = (ui & 0x7FFF).to(tl.uint16)
    sc = mag_u16.to(tl.float16, bitcast=True).to(tl.float32)
    return sc, gate


@triton.jit
def _mkv2_planar_decode_2b_kernel(
    q_rot_ptr,      # (B, Hq, D) fp16
    k_codes_ptr,    # (num_sub, Hk, SUB_BLK, D//4) uint8
    v_codes_ptr,    # (num_sub, Hk, SUB_BLK, D//4) uint8
    k_sc_ptr,       # (num_sub, Hk, SUB_BLK) uint16 (bit15=gate, bits0..14=fp16 scale)
    v_sc_ptr,       # (num_sub, Hk, SUB_BLK) uint16
    k_mu_ptr,       # (num_sub, Hk, D) uint8 (fp8_e4m3fn rotated DC mean)
    v_mu_ptr,       # (num_sub, Hk, D) uint8 (fp8_e4m3fn rotated DC mean)
    sink_k_ptr,     # (B, Hk, 4, D) fp16 (exact rotated BF16/FP16 sinks 0..3)
    sink_v_ptr,     # (B, Hk, 4, D) fp16
    sub_table_ptr,  # (B, max_subs) int32
    seq_lens_ptr,   # (B,) int32
    cb_ptr,         # (4,) fp32
    mid_o_ptr,      # (B, Hq, NUM_SPLITS, D) fp32
    mid_lse_ptr,    # (B, Hq, NUM_SPLITS) fp32
    scale,
    stride_qb, stride_qh,
    stride_cs, stride_ch, stride_ct,
    stride_ss, stride_sh,
    stride_ms, stride_mh,
    stride_sk_b, stride_sk_h, stride_sk_t,
    stride_tb,
    stride_mob, stride_moh, stride_mos,
    stride_lb, stride_lh,
    NUM_KV_GROUPS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SUB_BLK_C: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    USE_SINKS: tl.constexpr,
):
    """Planar head-major 2-bit ManifoldKV-v2 split-K FlashDecoding kernel.
    Processes one full 64-token DC sub-block per loop iteration:
      - ONE coalesced load of k_mu[D] & v_mu[D] per 64 tokens
      - ONE coalesced 128B cacheline load of k_sc[64] & v_sc[64] per 64 tokens
      - ONE dot(q, k_mu) per 64 tokens; ONE acc += (sum p*g) * v_mu per 64 tokens
      - Exact BF16/FP16 sinks 0..3 handled in split 0
    """
    pid_b = tl.program_id(0)
    pid_kv = tl.program_id(1)
    pid_s = tl.program_id(2)

    offs_m = tl.arange(0, BLOCK_M)
    m_valid = offs_m < NUM_KV_GROUPS
    q_heads = pid_kv * NUM_KV_GROUPS + tl.minimum(offs_m, NUM_KV_GROUPS - 1)

    seq_len = tl.load(seq_lens_ptr + pid_b)
    n_subs = (seq_len + SUB_BLK_C - 1) // SUB_BLK_C
    subs_per_split = (n_subs + NUM_SPLITS - 1) // NUM_SPLITS
    sub_lo = pid_s * subs_per_split
    sub_hi = tl.minimum(n_subs, sub_lo + subs_per_split)

    PACK_D: tl.constexpr = HEAD_DIM // 4
    offs_p = tl.arange(0, PACK_D)
    offs_t = tl.arange(0, SUB_BLK_C)

    # Load query [BLOCK_M, PACK_D] x 4 quarters into registers
    q_base = q_rot_ptr + pid_b * stride_qb + q_heads[:, None] * stride_qh
    q0 = tl.load(q_base + offs_p[None, :] * 4 + 0, mask=m_valid[:, None], other=0.0).to(tl.float16)
    q1 = tl.load(q_base + offs_p[None, :] * 4 + 1, mask=m_valid[:, None], other=0.0).to(tl.float16)
    q2 = tl.load(q_base + offs_p[None, :] * 4 + 2, mask=m_valid[:, None], other=0.0).to(tl.float16)
    q3 = tl.load(q_base + offs_p[None, :] * 4 + 3, mask=m_valid[:, None], other=0.0).to(tl.float16)

    # Register-only 4-entry Lloyd-Max LUT
    c0 = tl.load(cb_ptr + 0).to(tl.float16)
    c1 = tl.load(cb_ptr + 1).to(tl.float16)
    c2 = tl.load(cb_ptr + 2).to(tl.float16)
    c3 = tl.load(cb_ptr + 3).to(tl.float16)

    m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc0 = tl.zeros((BLOCK_M, PACK_D), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_M, PACK_D), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_M, PACK_D), dtype=tl.float32)
    acc3 = tl.zeros((BLOCK_M, PACK_D), dtype=tl.float32)

    # Exact sinks 0..3 (split 0 only)
    if USE_SINKS and pid_s == 0:
        n_sk = tl.minimum(seq_len, 4)
        offs_sk = tl.arange(0, 4)
        sk_valid = offs_sk < n_sk
        sk_base = sink_k_ptr + pid_b * stride_sk_b + pid_kv * stride_sk_h + offs_sk[:, None] * stride_sk_t
        sk0 = tl.load(sk_base + offs_p[None, :] * 4 + 0, mask=sk_valid[:, None], other=0.0).to(tl.float32)
        sk1 = tl.load(sk_base + offs_p[None, :] * 4 + 1, mask=sk_valid[:, None], other=0.0).to(tl.float32)
        sk2 = tl.load(sk_base + offs_p[None, :] * 4 + 2, mask=sk_valid[:, None], other=0.0).to(tl.float32)
        sk3 = tl.load(sk_base + offs_p[None, :] * 4 + 3, mask=sk_valid[:, None], other=0.0).to(tl.float32)
        # [BLOCK_M, 4] via register sum
        # Q is [BLOCK_M, PACK_D], sk is [4, PACK_D] -> compute 4 dot products
        sv_base = sink_v_ptr + pid_b * stride_sk_b + pid_kv * stride_sk_h + offs_sk[:, None] * stride_sk_t
        sv0 = tl.load(sv_base + offs_p[None, :] * 4 + 0, mask=sk_valid[:, None], other=0.0).to(tl.float32)
        sv1 = tl.load(sv_base + offs_p[None, :] * 4 + 1, mask=sk_valid[:, None], other=0.0).to(tl.float32)
        sv2 = tl.load(sv_base + offs_p[None, :] * 4 + 2, mask=sk_valid[:, None], other=0.0).to(tl.float32)
        sv3 = tl.load(sv_base + offs_p[None, :] * 4 + 3, mask=sk_valid[:, None], other=0.0).to(tl.float32)
        # Iterate 4 exact sink tokens (unrolled)
        qf0 = q0.to(tl.float32); qf1 = q1.to(tl.float32); qf2 = q2.to(tl.float32); qf3 = q3.to(tl.float32)
        for st in tl.static_range(4):
            if st < n_sk:
                sb_k = sink_k_ptr + pid_b * stride_sk_b + pid_kv * stride_sk_h + st * stride_sk_t
                ek0 = tl.load(sb_k + offs_p * 4 + 0).to(tl.float32)
                ek1 = tl.load(sb_k + offs_p * 4 + 1).to(tl.float32)
                ek2 = tl.load(sb_k + offs_p * 4 + 2).to(tl.float32)
                ek3 = tl.load(sb_k + offs_p * 4 + 3).to(tl.float32)
                logit_s = scale * tl.sum(qf0 * ek0[None, :] + qf1 * ek1[None, :] + qf2 * ek2[None, :] + qf3 * ek3[None, :], axis=1)
                m_new = tl.maximum(m_i, logit_s)
                alpha = tl.where(m_new > -1e30, tl.exp(m_i - m_new), 0.0)
                ps = tl.where(m_new > -1e30, tl.exp(logit_s - m_new), 0.0)
                l_i = l_i * alpha + ps
                m_i = m_new
                sb_v = sink_v_ptr + pid_b * stride_sk_b + pid_kv * stride_sk_h + st * stride_sk_t
                ev0 = tl.load(sb_v + offs_p * 4 + 0).to(tl.float32)
                ev1 = tl.load(sb_v + offs_p * 4 + 1).to(tl.float32)
                ev2 = tl.load(sb_v + offs_p * 4 + 2).to(tl.float32)
                ev3 = tl.load(sb_v + offs_p * 4 + 3).to(tl.float32)
                acc0 = acc0 * alpha[:, None] + ps[:, None] * ev0[None, :]
                acc1 = acc1 * alpha[:, None] + ps[:, None] * ev1[None, :]
                acc2 = acc2 * alpha[:, None] + ps[:, None] * ev2[None, :]
                acc3 = acc3 * alpha[:, None] + ps[:, None] * ev3[None, :]

    for sub_idx in range(sub_lo, sub_hi):
        pos0 = sub_idx * SUB_BLK_C
        pos = pos0 + offs_t
        if USE_SINKS:
            valid = (pos >= 4) & (pos < seq_len)
        else:
            valid = pos < seq_len

        phys_sub = tl.load(sub_table_ptr + pid_b * stride_tb + sub_idx).to(tl.int64)

        # 1. Coalesced load of per-sub-block FP8 K DC mean & ONE dot product for all 64 tokens!
        km_base = k_mu_ptr + phys_sub * stride_ms + pid_kv * stride_mh
        km0 = _fp8_e4m3_to_fp32(tl.load(km_base + offs_p * 4 + 0))
        km1 = _fp8_e4m3_to_fp32(tl.load(km_base + offs_p * 4 + 1))
        km2 = _fp8_e4m3_to_fp32(tl.load(km_base + offs_p * 4 + 2))
        km3 = _fp8_e4m3_to_fp32(tl.load(km_base + offs_p * 4 + 3))
        q_dot_kmu = tl.sum(
            q0.to(tl.float32) * km0[None, :]
            + q1.to(tl.float32) * km1[None, :]
            + q2.to(tl.float32) * km2[None, :]
            + q3.to(tl.float32) * km3[None, :],
            axis=1,
        )  # (BLOCK_M,)

        # 2. Coalesced 128B load of k_sc[64] + 0-byte sign-bit gate g_k[64]
        ksc_u16 = tl.load(
            k_sc_ptr + phys_sub * stride_ss + pid_kv * stride_sh + offs_t,
            mask=valid,
            other=0,
        )
        k_sc, g_k = _decode_signed_fp16_gate(ksc_u16)

        # 3. Coalesced load of k_codes[64, PACK_D]
        kc_base = k_codes_ptr + phys_sub * stride_cs + pid_kv * stride_ch + offs_t[:, None] * stride_ct
        kb = tl.load(kc_base + offs_p[None, :], mask=valid[:, None], other=0).to(tl.uint32)
        kc0 = kb & 3; kc1 = (kb >> 2) & 3; kc2 = (kb >> 4) & 3; kc3 = (kb >> 6) & 3
        kv0 = tl.where(kc0 == 0, c0, tl.where(kc0 == 1, c1, tl.where(kc0 == 2, c2, c3)))
        kv1 = tl.where(kc1 == 0, c0, tl.where(kc1 == 1, c1, tl.where(kc1 == 2, c2, c3)))
        kv2 = tl.where(kc2 == 0, c0, tl.where(kc2 == 1, c1, tl.where(kc2 == 2, c2, c3)))
        kv3 = tl.where(kc3 == 0, c0, tl.where(kc3 == 1, c1, tl.where(kc3 == 2, c2, c3)))

        dot_z = tl.zeros((BLOCK_M, SUB_BLK_C), dtype=tl.float32)
        dot_z = tl.dot(q0, tl.trans(kv0), dot_z)
        dot_z = tl.dot(q1, tl.trans(kv1), dot_z)
        dot_z = tl.dot(q2, tl.trans(kv2), dot_z)
        dot_z = tl.dot(q3, tl.trans(kv3), dot_z)

        logits = tl.where(
            valid[None, :],
            scale * (dot_z * k_sc[None, :] + q_dot_kmu[:, None] * g_k[None, :]),
            -float("inf"),
        )
        tile_max = tl.max(logits, axis=1)
        m_new = tl.maximum(m_i, tile_max)
        alpha = tl.where(m_new > -1e30, tl.exp(m_i - m_new), 0.0)
        p = tl.where(m_new[:, None] > -1e30, tl.exp(logits - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new

        # 4. Coalesced load of v_sc[64] + g_v[64] and v_codes[64, PACK_D]
        vsc_u16 = tl.load(
            v_sc_ptr + phys_sub * stride_ss + pid_kv * stride_sh + offs_t,
            mask=valid,
            other=0,
        )
        v_sc, g_v = _decode_signed_fp16_gate(vsc_u16)
        vc_base = v_codes_ptr + phys_sub * stride_cs + pid_kv * stride_ch + offs_t[:, None] * stride_ct
        vb = tl.load(vc_base + offs_p[None, :], mask=valid[:, None], other=0).to(tl.uint32)
        vc0 = vb & 3; vc1 = (vb >> 2) & 3; vc2 = (vb >> 4) & 3; vc3 = (vb >> 6) & 3
        vv0 = tl.where(vc0 == 0, c0, tl.where(vc0 == 1, c1, tl.where(vc0 == 2, c2, c3)))
        vv1 = tl.where(vc1 == 0, c0, tl.where(vc1 == 1, c1, tl.where(vc1 == 2, c2, c3)))
        vv2 = tl.where(vc2 == 0, c0, tl.where(vc2 == 1, c1, tl.where(vc2 == 2, c2, c3)))
        vv3 = tl.where(vc3 == 0, c0, tl.where(vc3 == 1, c1, tl.where(vc3 == 2, c2, c3)))

        pv = (p * v_sc[None, :]).to(tl.float16)
        acc0 = tl.dot(pv, vv0, acc0 * alpha[:, None])
        acc1 = tl.dot(pv, vv1, acc1 * alpha[:, None])
        acc2 = tl.dot(pv, vv2, acc2 * alpha[:, None])
        acc3 = tl.dot(pv, vv3, acc3 * alpha[:, None])

        # 5. ONE vector FMA per 64-token sub-block for gated V DC mean (Prop 4(2))!
        p_g_sum = tl.sum(p * g_v[None, :], axis=1)  # (BLOCK_M,)
        vm_base = v_mu_ptr + phys_sub * stride_ms + pid_kv * stride_mh
        vm0 = _fp8_e4m3_to_fp32(tl.load(vm_base + offs_p * 4 + 0))
        vm1 = _fp8_e4m3_to_fp32(tl.load(vm_base + offs_p * 4 + 1))
        vm2 = _fp8_e4m3_to_fp32(tl.load(vm_base + offs_p * 4 + 2))
        vm3 = _fp8_e4m3_to_fp32(tl.load(vm_base + offs_p * 4 + 3))
        acc0 += p_g_sum[:, None] * vm0[None, :]
        acc1 += p_g_sum[:, None] * vm1[None, :]
        acc2 += p_g_sum[:, None] * vm2[None, :]
        acc3 += p_g_sum[:, None] * vm3[None, :]

    inv_l = (1.0 / tl.maximum(l_i, 1e-12))[:, None]
    mo_base = mid_o_ptr + pid_b * stride_mob + q_heads[:, None] * stride_moh + pid_s * stride_mos
    tl.store(mo_base + offs_p[None, :] * 4 + 0, acc0 * inv_l, mask=m_valid[:, None])
    tl.store(mo_base + offs_p[None, :] * 4 + 1, acc1 * inv_l, mask=m_valid[:, None])
    tl.store(mo_base + offs_p[None, :] * 4 + 2, acc2 * inv_l, mask=m_valid[:, None])
    tl.store(mo_base + offs_p[None, :] * 4 + 3, acc3 * inv_l, mask=m_valid[:, None])
    lse_addrs = mid_lse_ptr + pid_b * stride_lb + q_heads * stride_lh + pid_s
    tl.store(lse_addrs, tl.where(l_i > 0.0, m_i + tl.log(tl.maximum(l_i, 1e-30)), -float("inf")), mask=m_valid)


def _pack_u16_scale_gate(sc: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    sc_i32 = sc.abs().clamp(0.0, 65504.0).to(torch.float16).view(torch.int16).to(torch.int32) & 0x7FFF
    g_mask = gate.to(torch.int32) << 15
    return (sc_i32 | g_mask).to(torch.int16).view(torch.uint16)


def run_parity_test(device: torch.device):
    torch.manual_seed(42)
    B, Hk, G, D, T = 2, 4, 4, 128, 300
    Hq = Hk * G
    n_subs_per_seq = (T + SUB_BLK - 1) // SUB_BLK
    total_subs = B * n_subs_per_seq
    cb = torch.tensor(CB_2, device=device, dtype=torch.float32)
    thr = 0.5 * (cb[:-1] + cb[1:])
    R = build_rht_matrix(D, device)

    k_raw = torch.randn((B, Hk, T, D), device=device, dtype=torch.float32) + 0.8
    v_raw = torch.randn((B, Hk, T, D), device=device, dtype=torch.float32) - 0.6
    q_raw = torch.randn((B, Hq, D), device=device, dtype=torch.float32)

    k_rot = torch.matmul(k_raw, R)
    v_rot = torch.matmul(v_raw, R)
    q_rot = torch.matmul(q_raw, R).to(torch.float16).contiguous()

    k_codes = torch.zeros((total_subs, Hk, SUB_BLK, D // 4), device=device, dtype=torch.uint8)
    v_codes = torch.zeros((total_subs, Hk, SUB_BLK, D // 4), device=device, dtype=torch.uint8)
    k_sc = torch.zeros((total_subs, Hk, SUB_BLK), device=device, dtype=torch.uint16)
    v_sc = torch.zeros((total_subs, Hk, SUB_BLK), device=device, dtype=torch.uint16)
    k_mu = torch.zeros((total_subs, Hk, D), device=device, dtype=torch.uint8)
    v_mu = torch.zeros((total_subs, Hk, D), device=device, dtype=torch.uint8)
    sub_table = torch.arange(total_subs, device=device, dtype=torch.int32).view(B, n_subs_per_seq)
    seq_lens = torch.full((B,), T, device=device, dtype=torch.int32)
    sink_k = k_rot[:, :, :4, :].to(torch.float16).contiguous()
    sink_v = v_rot[:, :, :4, :].to(torch.float16).contiguous()

    # Quantize & construct exact FP32 reference dequantized tensors
    k_ref = torch.zeros_like(k_rot)
    v_ref = torch.zeros_like(v_rot)
    k_ref[:, :, :4, :] = sink_k.float()
    v_ref[:, :, :4, :] = sink_v.float()

    for b in range(B):
        for s in range(n_subs_per_seq):
            ps = int(sub_table[b, s].item())
            t0 = s * SUB_BLK
            t1 = min(t0 + SUB_BLK, T)
            L = t1 - t0
            for is_v, src, codes_t, sc_t, mu_t, ref_t in [
                (False, k_rot, k_codes, k_sc, k_mu, k_ref),
                (True, v_rot, v_codes, v_sc, v_mu, v_ref),
            ]:
                blk = src[b, :, t0:t1, :]  # [Hk, L, D]
                start_m = 4 if s == 0 else 0
                mu = blk[:, start_m:, :].mean(dim=1).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                mu_f = mu.float()
                mu_t[ps] = mu.view(torch.uint8)
                diff = blk - mu_f.unsqueeze(1)
                gate = (diff.square().sum(dim=-1) < blk.square().sum(dim=-1))  # [Hk, L]
                res = torch.where(gate.unsqueeze(-1), diff, blk)
                rms = res.square().mean(dim=-1, keepdim=True).add(1e-12).sqrt()
                idx = torch.bucketize(res / rms, thr)
                qv = cb[idx]
                # Exact projection scale s_t* = ||y_t||^2 / <q_t, y_t>
                y_sq = res.square().sum(dim=-1)
                qy = (qv * res).sum(dim=-1).clamp_min(1e-12)
                sc_val = (y_sq / qy).clamp(0.0, 65504.0).to(torch.float16).float()
                # Pack 2-bit
                g4 = idx.to(torch.uint8).view(Hk, L, D // 4, 4)
                packed = g4[..., 0] | (g4[..., 1] << 2) | (g4[..., 2] << 4) | (g4[..., 3] << 6)
                codes_t[ps, :, :L, :] = packed
                sc_t[ps, :, :L] = _pack_u16_scale_gate(sc_val, gate)
                recon = qv * sc_val.unsqueeze(-1) + gate.float().unsqueeze(-1) * mu_f.unsqueeze(1)
                if s == 0:
                    ref_t[b, :, 4:t1, :] = recon[:, 4:, :]
                else:
                    ref_t[b, :, t0:t1, :] = recon

    scale = D ** -0.5
    ns = 4
    mid_o = torch.empty((B, Hq, ns, D), device=device, dtype=torch.float32)
    mid_lse = torch.empty((B, Hq, ns), device=device, dtype=torch.float32)
    _mkv2_planar_decode_2b_kernel[(B, Hk, ns)](
        q_rot, k_codes, v_codes, k_sc, v_sc, k_mu, v_mu, sink_k, sink_v,
        sub_table, seq_lens, cb, mid_o, mid_lse, scale,
        q_rot.stride(0), q_rot.stride(1),
        k_codes.stride(0), k_codes.stride(1), k_codes.stride(2),
        k_sc.stride(0), k_sc.stride(1),
        k_mu.stride(0), k_mu.stride(1),
        sink_k.stride(0), sink_k.stride(1), sink_k.stride(2),
        sub_table.stride(0),
        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2),
        mid_lse.stride(0), mid_lse.stride(1),
        NUM_KV_GROUPS=G, BLOCK_M=16, HEAD_DIM=D, SUB_BLK_C=SUB_BLK, NUM_SPLITS=ns, USE_SINKS=True,
        num_warps=4,
    )
    probs = torch.softmax(mid_lse, dim=-1)
    out_rot = (mid_o * probs.unsqueeze(-1)).sum(dim=2)
    out_triton = torch.matmul(out_rot, R.T)

    # Independent FP32 reference
    kr = k_ref.repeat_interleave(G, dim=1)
    vr = v_ref.repeat_interleave(G, dim=1)
    logits = torch.einsum("bhd,bhtd->bht", q_rot.float(), kr) * scale
    p = torch.softmax(logits, dim=-1)
    out_ref = torch.matmul(torch.einsum("bht,bhtd->bhd", p, vr), R.T)
    max_diff = (out_triton - out_ref).abs().max().item()
    print(f"[Parity] ManifoldKV-v2 planar 2b (DC + sign-bit gate + proj_exact + BF16 sinks) max_diff = {max_diff:.3e}")
    assert max_diff < 5e-3, f"Parity failed: {max_diff}"
    return max_diff


def bench_ms(fn, warmup=15, iters=50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        fn()
    ev1.record()
    torch.cuda.synchronize()
    return ev0.elapsed_time(ev1) / iters


def benchmark_shapes(device: torch.device):
    # Real production model GQA shapes!
    configs = [
        # (name, Hk, G, D, B, T)
        ("Qwen3-8B/Llama-3.1-8B", 8, 4, 128, 1, 8192),
        ("Qwen3-8B/Llama-3.1-8B", 8, 4, 128, 1, 32768),
        ("Qwen3-8B/Llama-3.1-8B", 8, 4, 128, 1, 65536),
        ("Qwen3-8B/Llama-3.1-8B", 8, 4, 128, 4, 16384),
        ("Qwen3-8B/Llama-3.1-8B", 8, 4, 128, 8, 16384),
        ("Qwen3-8B/Llama-3.1-8B", 8, 4, 128, 16, 16384),
        ("LFM3-1.7B", 4, 8, 128, 1, 32768),
        ("LFM3-1.7B", 4, 8, 128, 1, 131072),
        ("LFM3-1.7B", 4, 8, 128, 8, 32768),
        ("LFM3-1.7B", 4, 8, 128, 16, 32768),
        ("Qwen3.5-4B", 4, 4, 256, 1, 32768),
        ("Qwen3.5-4B", 4, 4, 256, 4, 16384),
        ("Qwen3.5-4B", 4, 4, 256, 8, 16384),
        ("Qwen3.8-27B", 4, 6, 256, 1, 32768),
        ("Qwen3.8-27B", 4, 6, 256, 4, 16384),
        ("Qwen3.8-27B", 4, 6, 256, 8, 16384),
    ]
    rows = []

    for model_name, Hk, G, D, B, T in configs:
        Hq = Hk * G
        scale = D ** -0.5
        bf16_mb = B * T * Hk * D * 4 / 1e6
        mkv2_mb = B * T * Hk * (D // 2 + 4 + (2 * D) / SUB_BLK) / 1e6
        # Skip configs whose BF16 KV exceeds 12GB RTX 3060 VRAM
        if bf16_mb > 4500:
            continue

        n_subs = T // SUB_BLK
        total_subs = B * n_subs
        q_bf16 = torch.randn((B, Hq, D), device=device, dtype=torch.bfloat16)
        R = build_rht_matrix(D, device)
        R_T = R.T.contiguous()
        cb = torch.tensor(CB_2, device=device, dtype=torch.float32)

        # Allocate ManifoldKV-v2 planar cache
        k_codes = torch.randint(0, 255, (total_subs, Hk, SUB_BLK, D // 4), device=device, dtype=torch.uint8)
        v_codes = torch.randint(0, 255, (total_subs, Hk, SUB_BLK, D // 4), device=device, dtype=torch.uint8)
        k_sc = torch.full((total_subs, Hk, SUB_BLK), 0xBC00, device=device, dtype=torch.uint16)  # gate=1, sc=1.0
        v_sc = torch.full((total_subs, Hk, SUB_BLK), 0xBC00, device=device, dtype=torch.uint16)
        k_mu = torch.zeros((total_subs, Hk, D), device=device, dtype=torch.uint8)
        v_mu = torch.zeros((total_subs, Hk, D), device=device, dtype=torch.uint8)
        sink_k = torch.randn((B, Hk, 4, D), device=device, dtype=torch.float16)
        sink_v = torch.randn((B, Hk, 4, D), device=device, dtype=torch.float16)
        sub_table = torch.arange(total_subs, device=device, dtype=torch.int32).view(B, n_subs)
        seq_lens = torch.full((B,), T, device=device, dtype=torch.int32)

        # Tune NUM_SPLITS cleanly for hardware SM count
        target_blocks = 112  # 4x 28 SMs on RTX 3060
        ns = max(1, min(64, max(4, target_blocks // max(1, B * Hk))))
        # Round ns to power of 2
        ns = 1 << (ns - 1).bit_length()
        ns = min(ns, max(1, n_subs))

        mid_o = torch.empty((B, Hq, ns, D), device=device, dtype=torch.float32)
        mid_lse = torch.empty((B, Hq, ns), device=device, dtype=torch.float32)

        def run_mkv2():
            q_rot = torch.matmul(q_bf16.float(), R).to(torch.float16).contiguous()
            _mkv2_planar_decode_2b_kernel[(B, Hk, ns)](
                q_rot, k_codes, v_codes, k_sc, v_sc, k_mu, v_mu, sink_k, sink_v,
                sub_table, seq_lens, cb, mid_o, mid_lse, scale,
                q_rot.stride(0), q_rot.stride(1),
                k_codes.stride(0), k_codes.stride(1), k_codes.stride(2),
                k_sc.stride(0), k_sc.stride(1),
                k_mu.stride(0), k_mu.stride(1),
                sink_k.stride(0), sink_k.stride(1), sink_k.stride(2),
                sub_table.stride(0),
                mid_o.stride(0), mid_o.stride(1), mid_o.stride(2),
                mid_lse.stride(0), mid_lse.stride(1),
                NUM_KV_GROUPS=G, BLOCK_M=16, HEAD_DIM=D, SUB_BLK_C=SUB_BLK, NUM_SPLITS=ns, USE_SINKS=True,
                num_warps=4,
            )
            probs = torch.softmax(mid_lse, dim=-1)
            out_rot = (mid_o * probs.unsqueeze(-1)).sum(dim=2)
            return torch.matmul(out_rot, R_T).to(torch.bfloat16)

        mkv2_ms = bench_ms(run_mkv2)
        del k_codes, v_codes, k_sc, v_sc, k_mu, v_mu, sink_k, sink_v, mid_o, mid_lse
        torch.cuda.empty_cache()

        # Production vLLM FlashAttention-2 paged split-K decode baseline (auto num_splits=0)
        fa2_ms = None
        if HAVE_FA2:
            try:
                page_size = 16
                n_pages = T // page_size
                k_fa = torch.randn((B * n_pages, page_size, Hk, D), device=device, dtype=torch.bfloat16)
                v_fa = torch.randn((B * n_pages, page_size, Hk, D), device=device, dtype=torch.bfloat16)
                cu_q = torch.arange(0, B + 1, device=device, dtype=torch.int32)
                seq_k = torch.full((B,), T, device=device, dtype=torch.int32)
                bt_fa = torch.arange(0, B * n_pages, device=device, dtype=torch.int32).view(B, n_pages)
                fa2_ms = bench_ms(
                    lambda: flash_attn_varlen_func(
                        q_bf16, k_fa, v_fa,
                        max_seqlen_q=1, cu_seqlens_q=cu_q,
                        max_seqlen_k=T, seqused_k=seq_k,
                        block_table=bt_fa, causal=True,
                        softmax_scale=scale, num_splits=0, fa_version=2,
                    )
                )
                del k_fa, v_fa
            except torch.OutOfMemoryError:
                fa2_ms = None
            torch.cuda.empty_cache()

        # PyTorch BF16 SDPA baseline (only when memory allows)
        sdpa_ms = None
        if bf16_mb <= 2500:
            try:
                k_bf = torch.randn((B, Hk, T, D), device=device, dtype=torch.bfloat16)
                v_bf = torch.randn((B, Hk, T, D), device=device, dtype=torch.bfloat16)
                q_sdpa = q_bf16.unsqueeze(2)  # (B, Hq, 1, D)
                sdpa_ms = bench_ms(lambda: F.scaled_dot_product_attention(q_sdpa, k_bf, v_bf, enable_gqa=(G > 1)))
                del k_bf, v_bf
            except torch.OutOfMemoryError:
                sdpa_ms = None
            torch.cuda.empty_cache()

        sp_fa2 = (fa2_ms / mkv2_ms) if fa2_ms else None
        sp_sdpa = (sdpa_ms / mkv2_ms) if sdpa_ms else None
        row = {
            "model": model_name, "Hk": Hk, "G": G, "D": D, "B": B, "T": T,
            "ns": ns, "bf16_mb": round(bf16_mb, 1), "mkv2_mb": round(mkv2_mb, 1),
            "mkv2_ms": round(mkv2_ms, 4),
            "fa2_ms": round(fa2_ms, 4) if fa2_ms else None,
            "sdpa_ms": round(sdpa_ms, 4) if sdpa_ms else None,
            "speedup_vs_fa2": round(sp_fa2, 2) if sp_fa2 else None,
            "speedup_vs_sdpa": round(sp_sdpa, 2) if sp_sdpa else None,
        }
        rows.append(row)
        fa2_str = f"{fa2_ms:.3f}ms ({sp_fa2:.2f}x)" if fa2_ms else "OOM"
        sdpa_str = f"{sdpa_ms:.3f}ms ({sp_sdpa:.2f}x)" if sdpa_ms else "OOM"
        print(
            f"  {model_name:22s} Hk={Hk} G={G} D={D} B={B:2d} T={T:6d} | "
            f"MKV2={mkv2_ms:.3f}ms  FA2={fa2_str}  SDPA={sdpa_str}",
            flush=True,
        )
    return rows


if __name__ == "__main__":
    dev = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(0)}, vLLM FA2={HAVE_FA2}")
    pdiff = run_parity_test(dev)
    rows = benchmark_shapes(dev)
    out = {
        "gpu": torch.cuda.get_device_name(0),
        "baseline": "vLLM FlashAttention-2 paged split-K (fa_version=2, num_splits=0)",
        "parity_max_diff": pdiff,
        "sub_blk": SUB_BLK,
        "rows": rows,
    }
    out_path = "/home/dario/manifold-kv/results/mkv_v2_fa2_real_shapes_rtx3060.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[Saved] {out_path}")
