"""FROZEN v1 layout & quantizer (BLK=256, LAG=128, FP8 scales) — reproduction only.

This file is a verbatim copy of the deleted ``vllm_pr/manifold_kv/layout.py``.  It is
kept under ``scripts/`` for exactly one purpose: so that
``scripts/bench_4models_gpu.py`` and ``scripts/bench_4models_quant_weights.py`` can
still reproduce the committed ``results/bench_4models_*.json`` numbers, which were
measured against the v1 wire format.

It is **not** the ManifoldKV codec.  The shipped format is v2 (sub-block B=64, FP16
rotated DC mean, 0-byte sign-bit gate in bit 15 of the FP16 scale) and lives in
``manifold_kv/layout.py`` + ``manifold_kv/codec.py``; nothing in the package imports
this module.  Do not extend it, do not port it forward, and do not use its byte
counts to describe the package.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch

BLK = 256
LAG = 128
NSINK = 4
F8 = torch.float8_e4m3fn
F8_MAX = 448.0  # Max finite E4M3FN value (prevents NaN 0x7F/0xFF codes)

LM_DELTA: Dict[int, float] = {
    1: 0.36338023,
    2: 0.11748021,
    3: 0.03454184,
    4: 0.00949744,
    5: 0.00250467,
}


def _to_fp8(t: torch.Tensor) -> torch.Tensor:
    return t.clamp(-F8_MAX, F8_MAX).to(F8)


def _to_scale(t: torch.Tensor, fp16_scales: bool) -> torch.Tensor:
    if fp16_scales:
        return t.clamp(-65504.0, 65504.0).to(torch.float16)
    return _to_fp8(t)

_HAD_CACHE: Dict[Tuple[int, str, int], torch.Tensor] = {}
_LM_CACHE: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}


@dataclass(frozen=True)
class ManifoldKVConfig:
    name: str
    k_bits: int
    v_bits: int
    head_dim: int = 128
    block_size: int = BLK
    lag: int = LAG
    num_sinks: int = NSINK
    had_seed: int = 1337
    # Manifold geometry mode:
    #   qk_norm=True       -> quantize pre-k_norm unit-RMS keys and re-apply exact k_norm on dequant (0 extra B)
    #   qk_norm=False      -> match per-token RMS energy on K (0 extra B) or store quantized K norm (+1 B fp8 / +2 B fp16)
    #   v_norm=True        -> re-apply unweighted RMSNorm on V after dequant (Inkling-style, 0 extra B)
    qk_norm: bool = True
    v_norm: bool = False
    v_rms_match: bool = True
    v_scale_mode: Optional[str] = None  # None -> ("rms" if v_rms_match else "ols"), or "unbiased"
    fp16_scales: bool = False  # True -> 4 B/tok/head for (mu, sc) instead of 2 B (required for sub-FP8 5-bit!)
    rotary_dim: Optional[int] = None  # None -> full head_dim; 0 -> no RoPE (Inkling); 64 -> 0.25 partial RoPE (Qwen3.8)
    stored_knorm: Optional[str] = None  # None (0 B), "fp8" (+1 B/head), or "fp16" (+2 B/head)

    @property
    def bytes_per_head_per_token(self) -> float:
        kn_b = 2.0 if self.stored_knorm == "fp16" else (1.0 if self.stored_knorm == "fp8" else 0.0)
        sc_b = 4.0 if self.fp16_scales else 2.0
        kb = (self.head_dim * self.k_bits) / 8.0 + sc_b + self.head_dim / self.block_size + kn_b
        vb = (self.head_dim * self.v_bits) / 8.0 + sc_b + self.head_dim / self.block_size
        return kb + vb

    @property
    def compression_ratio(self) -> float:
        return (4.0 * self.head_dim) / self.bytes_per_head_per_token


PRESETS: Dict[str, ManifoldKVConfig] = {
    "manifold_2b1b": ManifoldKVConfig("manifold_2b1b", k_bits=2, v_bits=1),
    "manifold_2b2b": ManifoldKVConfig("manifold_2b2b", k_bits=2, v_bits=2),
    "manifold_3b2b": ManifoldKVConfig("manifold_3b2b", k_bits=3, v_bits=2),
    "manifold_3b3b": ManifoldKVConfig("manifold_3b3b", k_bits=3, v_bits=3),
    "manifold_4b3b": ManifoldKVConfig("manifold_4b3b", k_bits=4, v_bits=3),
    "manifold_4b4b": ManifoldKVConfig("manifold_4b4b", k_bits=4, v_bits=4),
    "manifold_5b4b_fp16": ManifoldKVConfig("manifold_5b4b_fp16", k_bits=5, v_bits=4, fp16_scales=True, v_scale_mode="unbiased"),
    "manifold_5b5b_fp16": ManifoldKVConfig("manifold_5b5b_fp16", k_bits=5, v_bits=5, fp16_scales=True, v_scale_mode="unbiased"),
}


def hadamard(n: int = 128, device=None, seed: int = 1337) -> torch.Tensor:
    """Orthonormal randomized Walsh-Hadamard matrix Q = diag(signs) @ H_n."""
    key = (n, str(device), seed)
    if key not in _HAD_CACHE:
        H = torch.ones(1, 1, dtype=torch.float32)
        while H.shape[0] < n:
            H = torch.cat((torch.cat((H, H), 1), torch.cat((H, -H), 1)), 0)
        H = H / math.sqrt(n)
        if seed != 0:
            g = torch.Generator().manual_seed(seed)
            signs = torch.randint(0, 2, (n,), generator=g, dtype=torch.float32) * 2.0 - 1.0
            H = signs[:, None] * H
        _HAD_CACHE[key] = H.to(device).contiguous()
    return _HAD_CACHE[key]


def lloyd_max_codebook(bits: int, device=None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact zero-mean unit-variance Gaussian Lloyd-Max centroids & thresholds."""
    key = (bits, str(device))
    if key not in _LM_CACHE:
        if bits == 1:
            vals = [-0.79788456, 0.79788456]
            thr = [0.0]
        elif bits == 2:
            vals = [-1.51041761, -0.45278004, 0.45278004, 1.51041761]
            thr = [-0.98159883, 0.0, 0.98159883]
        elif bits == 3:
            vals = [
                -2.15194566, -1.34390927, -0.75600525, -0.24509416,
                0.24509416, 0.75600525, 1.34390927, 2.15194566,
            ]
            thr = [
                -1.74792746, -1.04995726, -0.50054971, 0.0,
                0.50054971, 1.04995726, 1.74792746,
            ]
        elif bits == 4:
            vals = [
                -2.7326, -2.0690, -1.6180, -1.2562, -0.9424, -0.6568, -0.3881, -0.1284,
                0.1284, 0.3881, 0.6568, 0.9424, 1.2562, 1.6180, 2.0690, 2.7326,
            ]
            thr = [0.5 * (vals[i] + vals[i + 1]) for i in range(15)]
        elif bits == 5:
            pos = [
                0.066181, 0.198920, 0.332808, 0.468662, 0.607393, 0.750044, 0.897868, 1.052418,
                1.215702, 1.390427, 1.580424, 1.791455, 2.032889, 2.321743, 2.694854, 3.264026,
            ]
            vals = [-x for x in reversed(pos)] + pos
            thr = [0.5 * (vals[i] + vals[i + 1]) for i in range(31)]
        else:
            raise ValueError(f"Unsupported bits={bits}; expected 1, 2, 3, 4, or 5")
        _LM_CACHE[key] = (
            torch.tensor(vals, dtype=torch.float32, device=device),
            torch.tensor(thr, dtype=torch.float32, device=device),
        )
    return _LM_CACHE[key]


def subblock_offsets(num_kv_heads: int, cfg: ManifoldKVConfig) -> Dict[str, Tuple[int, int]]:
    """Exact byte slice [start, end) for each field inside one 256-token sub-block."""
    B, H, D = cfg.block_size, num_kv_heads, cfg.head_dim
    assert (D * cfg.k_bits) % 8 == 0 and (D * cfg.v_bits) % 8 == 0
    sc_elem = 2 if cfg.fp16_scales else 1
    sizes = [
        ("k_codes", B * H * (D * cfg.k_bits // 8)),
        ("v_codes", B * H * (D * cfg.v_bits // 8)),
        ("k_mu", B * H * sc_elem),
        ("k_sc", B * H * sc_elem),
        ("v_mu", B * H * sc_elem),
        ("v_sc", B * H * sc_elem),
        ("k_blk_mu", H * D),
        ("v_blk_mu", H * D),
    ]
    if cfg.stored_knorm == "fp8":
        sizes.append(("k_norm_stored", B * H))
    elif cfg.stored_knorm == "fp16":
        sizes.append(("k_norm_stored", 2 * B * H))
    pos = 0
    out: Dict[str, Tuple[int, int]] = {}
    for name, sz in sizes:
        out[name] = (pos, pos + sz)
        pos += sz
    out["total"] = (0, pos)
    return out


def subblock_nbytes(num_kv_heads: int, cfg: ManifoldKVConfig) -> int:
    return subblock_offsets(num_kv_heads, cfg)["total"][1]


def pack_codes(idx: torch.Tensor, bits: int) -> torch.Tensor:
    """Bit-pack uint8 indices [..., D] (values in 0..2^bits-1) -> [..., D*bits//8] uint8.
    Exact bit-level packing with zero wasted bits for bits in {1, 2, 3, 4}!
    """
    prefix = idx.shape[:-1]
    D = idx.shape[-1]
    u = idx.to(torch.uint8)
    if bits == 1:
        u = u.view(*prefix, 8, D // 8)
        out = torch.zeros(*prefix, D // 8, dtype=torch.uint8, device=idx.device)
        for i in range(8):
            out |= u[..., i, :] << i
        return out
    if bits == 2:
        u = u.view(*prefix, 4, D // 4)
        return u[..., 0, :] | (u[..., 1, :] << 2) | (u[..., 2, :] << 4) | (u[..., 3, :] << 6)
    if bits == 4:
        u = u.view(*prefix, 2, D // 2)
        return u[..., 0, :] | (u[..., 1, :] << 4)
    if bits == 3:
        # Pack 8 x 3-bit values (= 24 bits) into 3 uint8 bytes! D must be multiple of 8.
        assert D % 8 == 0
        g = u.view(*prefix, D // 8, 8).to(torch.int32)
        packed24 = (
            g[..., 0]
            | (g[..., 1] << 3)
            | (g[..., 2] << 6)
            | (g[..., 3] << 9)
            | (g[..., 4] << 12)
            | (g[..., 5] << 15)
            | (g[..., 6] << 18)
            | (g[..., 7] << 21)
        )
        b0 = (packed24 & 0xFF).to(torch.uint8)
        b1 = ((packed24 >> 8) & 0xFF).to(torch.uint8)
        b2 = ((packed24 >> 16) & 0xFF).to(torch.uint8)
        return torch.stack((b0, b1, b2), dim=-1).reshape(*prefix, (D * 3) // 8)
    if bits == 5:
        # Pack 8 x 5-bit values (= 40 bits) into 5 uint8 bytes with ZERO wasted bits!
        assert D % 8 == 0
        g = u.view(*prefix, D // 8, 8).to(torch.int64)
        p40 = torch.zeros_like(g[..., 0])
        for i in range(8):
            p40 |= g[..., i] << (5 * i)
        bs = [((p40 >> (8 * b)) & 0xFF).to(torch.uint8) for b in range(5)]
        return torch.stack(bs, dim=-1).reshape(*prefix, (D * 5) // 8)
    raise ValueError(f"Unsupported bits={bits}")


def unpack_codes(buf: torch.Tensor, bits: int, head_dim: int = 128) -> torch.Tensor:
    """Inverse of pack_codes: [..., D*bits//8] uint8 -> [..., D] long indices."""
    prefix = buf.shape[:-1]
    if bits == 1:
        return torch.stack([(buf >> i) & 1 for i in range(8)], dim=-2).reshape(*prefix, head_dim).long()
    if bits == 2:
        return torch.stack([(buf >> (2 * i)) & 3 for i in range(4)], dim=-2).reshape(*prefix, head_dim).long()
    if bits == 4:
        return torch.stack([buf & 15, (buf >> 4) & 15], dim=-2).reshape(*prefix, head_dim).long()
    if bits == 3:
        b = buf.view(*prefix, head_dim // 8, 3).to(torch.int32)
        p24 = b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16)
        return torch.stack([(p24 >> (3 * i)) & 7 for i in range(8)], dim=-1).reshape(*prefix, head_dim).long()
    if bits == 5:
        b = buf.view(*prefix, head_dim // 8, 5).to(torch.int64)
        p40 = b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16) | (b[..., 3] << 24) | (b[..., 4] << 32)
        return torch.stack([(p40 >> (5 * i)) & 31 for i in range(8)], dim=-1).reshape(*prefix, head_dim).long()
    raise ValueError(f"Unsupported bits={bits}")


def _quant_tensor_block(
    x: torch.Tensor,
    bits: int,
    Q: torch.Tensor,
    rms_match: bool,
    sink_mask: Optional[torch.Tensor] = None,
    scale_mode: Optional[str] = None,
    fp16_scales: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """x: [M, BLK, Hkv, D] fp32 -> (packed_codes, mu, sc, blk_mu8)."""
    if scale_mode is None:
        scale_mode = "rms" if rms_match else "ols"
    M, B, H, D = x.shape
    if sink_mask is not None:
        cnt = sink_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        blk_mu8 = _to_fp8((x * sink_mask).sum(dim=1, keepdim=True) / cnt)
    else:
        blk_mu8 = _to_fp8(x.mean(dim=1, keepdim=True))
    dx = x - blk_mu8.float()
    y = dx @ Q  # [M, BLK, Hkv, D]
    cb, thr = lloyd_max_codebook(bits, x.device)
    mu_q = _to_scale(y.mean(dim=-1, keepdim=True), fp16_scales)
    yc = y - mu_q.float()
    sd = yc.std(dim=-1, keepdim=True).clamp_min(1e-6)
    idx = torch.bucketize((yc / sd).contiguous(), thr)
    q_unit = cb[idx]
    if scale_mode == "rms":
        s = sd / q_unit.std(dim=-1, keepdim=True).clamp_min(1e-8)
    elif scale_mode == "ols":
        s = (q_unit * yc).sum(dim=-1, keepdim=True) / (q_unit * q_unit).sum(dim=-1, keepdim=True).clamp_min(1e-12)
    elif scale_mode == "unbiased":
        s_ols = (q_unit * yc).sum(dim=-1, keepdim=True) / (q_unit * q_unit).sum(dim=-1, keepdim=True).clamp_min(1e-12)
        s = s_ols / (1.0 - LM_DELTA[bits])
    else:
        raise ValueError(f"Unknown scale_mode={scale_mode}")
    sc_q = _to_scale(s, fp16_scales)
    packed = pack_codes(idx, bits)
    return packed, mu_q.squeeze(-1), sc_q.squeeze(-1), blk_mu8.squeeze(1)


def quantize_subblocks(
    k: torch.Tensor,
    v: torch.Tensor,
    cfg: ManifoldKVConfig,
    is_first_block: Optional[torch.Tensor] = None,
    k_norm_eps: float = 1e-6,
) -> torch.Tensor:
    """Pack M 256-token blocks of (K, V) into ManifoldKV uint8 sub-blocks.

    Args:
      k: [M, BLK, Hkv, D] — pre-k_norm pre-RoPE K if ``cfg.qk_norm=True``, else pre-RoPE K.
      v: [M, BLK, Hkv, D] — unrotated V.
      cfg: ManifoldKVConfig.
      is_first_block: optional [M] bool tensor indicating block-0 (excludes positions 0..NSINK-1 from DC mean).
    Returns:
      sb: [M, subblock_nbytes] uint8 tensor ready to write into paged vLLM cache.
    """
    M, B, H, D = k.shape
    assert B == cfg.block_size and D == cfg.head_dim
    offs = subblock_offsets(H, cfg)
    out = torch.empty((M, offs["total"][1]), dtype=torch.uint8, device=k.device)
    Q = hadamard(D, k.device, seed=cfg.had_seed)

    sink_mask = None
    if is_first_block is not None and cfg.num_sinks > 0:
        sink_mask = torch.ones((M, B, 1, 1), dtype=torch.float32, device=k.device)
        sink_mask[is_first_block, : cfg.num_sinks] = 0.0

    kf = k.float()
    if cfg.qk_norm:
        # Project pre-k_norm K onto unit-RMS sphere before quantization!
        kf = kf * torch.rsqrt(kf.square().mean(dim=-1, keepdim=True) + k_norm_eps)

    # For non-QK-norm models, matching RMS preserves radial key energy without storing an extra norm!
    k_rms_match = (not cfg.qk_norm)
    kc, kmu, ksc, kbmu = _quant_tensor_block(
        kf, cfg.k_bits, Q, rms_match=k_rms_match, sink_mask=sink_mask, fp16_scales=cfg.fp16_scales
    )
    vc, vmu, vsc, vbmu = _quant_tensor_block(
        v.float(), cfg.v_bits, Q, rms_match=cfg.v_rms_match, sink_mask=sink_mask,
        scale_mode=cfg.v_scale_mode, fp16_scales=cfg.fp16_scales,
    )

    out[:, offs["k_codes"][0] : offs["k_codes"][1]] = kc.reshape(M, -1)
    out[:, offs["v_codes"][0] : offs["v_codes"][1]] = vc.reshape(M, -1)
    out[:, offs["k_mu"][0] : offs["k_mu"][1]] = kmu.view(torch.uint8).reshape(M, -1)
    out[:, offs["k_sc"][0] : offs["k_sc"][1]] = ksc.view(torch.uint8).reshape(M, -1)
    out[:, offs["v_mu"][0] : offs["v_mu"][1]] = vmu.view(torch.uint8).reshape(M, -1)
    out[:, offs["v_sc"][0] : offs["v_sc"][1]] = vsc.view(torch.uint8).reshape(M, -1)
    out[:, offs["k_blk_mu"][0] : offs["k_blk_mu"][1]] = kbmu.view(torch.uint8).reshape(M, -1)
    out[:, offs["v_blk_mu"][0] : offs["v_blk_mu"][1]] = vbmu.view(torch.uint8).reshape(M, -1)
    if cfg.stored_knorm == "fp8":
        kn = _to_fp8(kf.norm(dim=-1))
        out[:, offs["k_norm_stored"][0] : offs["k_norm_stored"][1]] = kn.view(torch.uint8).reshape(M, -1)
    elif cfg.stored_knorm == "fp16":
        kn = kf.norm(dim=-1).clamp(-65504.0, 65504.0).to(torch.float16)
        out[:, offs["k_norm_stored"][0] : offs["k_norm_stored"][1]] = kn.view(torch.uint8).reshape(M, -1)
    return out


def dequantize_subblocks(
    sb: torch.Tensor,
    num_kv_heads: int,
    cfg: ManifoldKVConfig,
    k_norm_weight: Optional[torch.Tensor] = None,
    k_norm_eps: float = 1e-6,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Unpack [M, subblock_nbytes] uint8 sub-blocks -> (k_hat, v_hat) each [M, BLK, Hkv, D]."""
    M = sb.shape[0]
    B, H, D = cfg.block_size, num_kv_heads, cfg.head_dim
    offs = subblock_offsets(H, cfg)
    Q = hadamard(D, sb.device, seed=cfg.had_seed)
    kcb, _ = lloyd_max_codebook(cfg.k_bits, sb.device)
    vcb, _ = lloyd_max_codebook(cfg.v_bits, sb.device)

    kc_raw = sb[:, offs["k_codes"][0] : offs["k_codes"][1]].reshape(M, B, H, D * cfg.k_bits // 8)
    vc_raw = sb[:, offs["v_codes"][0] : offs["v_codes"][1]].reshape(M, B, H, D * cfg.v_bits // 8)
    k_idx = unpack_codes(kc_raw, cfg.k_bits, D)
    v_idx = unpack_codes(vc_raw, cfg.v_bits, D)

    sc_dt = torch.float16 if cfg.fp16_scales else F8
    kmu = sb[:, offs["k_mu"][0] : offs["k_mu"][1]].contiguous().view(sc_dt).float().view(M, B, H, 1)
    ksc = sb[:, offs["k_sc"][0] : offs["k_sc"][1]].contiguous().view(sc_dt).float().view(M, B, H, 1)
    vmu = sb[:, offs["v_mu"][0] : offs["v_mu"][1]].contiguous().view(sc_dt).float().view(M, B, H, 1)
    vsc = sb[:, offs["v_sc"][0] : offs["v_sc"][1]].contiguous().view(sc_dt).float().view(M, B, H, 1)
    kbmu = sb[:, offs["k_blk_mu"][0] : offs["k_blk_mu"][1]].contiguous().view(F8).float().view(M, 1, H, D)
    vbmu = sb[:, offs["v_blk_mu"][0] : offs["v_blk_mu"][1]].contiguous().view(F8).float().view(M, 1, H, D)

    k_hat = (kcb[k_idx] * ksc + kmu) @ Q.T + kbmu
    if cfg.qk_norm:
        k_hat = k_hat * torch.rsqrt(k_hat.square().mean(dim=-1, keepdim=True) + k_norm_eps)
        if k_norm_weight is not None:
            k_hat = k_hat * k_norm_weight.float().view(1, 1, 1, D)
    elif cfg.stored_knorm == "fp8":
        kn = sb[:, offs["k_norm_stored"][0] : offs["k_norm_stored"][1]].contiguous().view(F8).float().view(M, B, H, 1)
        k_hat = k_hat * (kn / k_hat.norm(dim=-1, keepdim=True).clamp_min(1e-8))
    elif cfg.stored_knorm == "fp16":
        kn = sb[:, offs["k_norm_stored"][0] : offs["k_norm_stored"][1]].contiguous().view(torch.float16).float().view(M, B, H, 1)
        k_hat = k_hat * (kn / k_hat.norm(dim=-1, keepdim=True).clamp_min(1e-8))

    v_hat = (vcb[v_idx] * vsc + vmu) @ Q.T + vbmu
    if cfg.v_norm:
        v_hat = v_hat * torch.rsqrt(v_hat.square().mean(dim=-1, keepdim=True) + k_norm_eps)

    return k_hat.to(out_dtype), v_hat.to(out_dtype)


def quantize_mla_subblocks(
    c_kv_pre: torch.Tensor,
    k_pe: torch.Tensor,
    bits: int = 5,
    fp16_scales: bool = True,
    had_seed: int = 1337,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """MLA latent KV compressor (for tencent/Hy4-flash & DeepSeek-V3/V4: kv_lora_rank=512, k_pe=64).
    Projects pre-kv_a_layernorm c_kv [M, BLK, 1, 512] onto unit-RMS sphere, removes FP8 block DC mean,
    rotates with H_512, and packs b-bit Lloyd-Max codes while retaining k_pe [M, BLK, 1, 64] exact BF16.
    """
    M, B, H, D = c_kv_pre.shape
    Q = hadamard(D, c_kv_pre.device, seed=had_seed)
    u = c_kv_pre.float()
    u = u * torch.rsqrt(u.square().mean(dim=-1, keepdim=True) + eps)
    codes, mu, sc, blk_mu = _quant_tensor_block(u, bits, Q, rms_match=False, fp16_scales=fp16_scales)
    return codes, mu, sc, blk_mu, k_pe.to(torch.bfloat16)


def dequantize_mla_subblocks(
    codes: torch.Tensor,
    mu: torch.Tensor,
    sc: torch.Tensor,
    blk_mu: torch.Tensor,
    k_pe: torch.Tensor,
    bits: int = 5,
    head_dim: int = 512,
    had_seed: int = 1337,
    kv_a_ln_weight: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Inverse of quantize_mla_subblocks -> (c_kv_hat [M, BLK, 1, 512], k_pe [M, BLK, 1, 64])."""
    Q = hadamard(head_dim, codes.device, seed=had_seed)
    cb, _ = lloyd_max_codebook(bits, codes.device)
    idx = unpack_codes(codes, bits, head_dim)
    u_hat = (cb[idx] * sc.float().unsqueeze(-1) + mu.float().unsqueeze(-1)) @ Q.T + blk_mu.float().unsqueeze(1)
    u_hat = u_hat * torch.rsqrt(u_hat.square().mean(dim=-1, keepdim=True) + eps)
    if kv_a_ln_weight is not None:
        u_hat = u_hat * kv_a_ln_weight.float().view(1, 1, 1, head_dim)
    return u_hat.to(out_dtype), k_pe.to(out_dtype)
