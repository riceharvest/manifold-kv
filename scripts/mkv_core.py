"""mkv_core.py — Unified, mathematically verified KV-cache quantizers, baselines,
byte accounting (asymptotic + effective held bytes at context T), and paired statistics.

All quantizers strictly account for EVERY stored byte:
  - ManifoldKV (ours):
      * Block-mean DC-residual decomposition (fp8 or fp16 per 256-token block)
      * Randomized Walsh-Hadamard (or Haar-QR) rotation + Gaussian Lloyd-Max (1..4 bit)
      * Manifold projection:
          - QK-norm models (LFM3, Qwen3): quantize unit_rms(k_pre), re-apply exact k_norm (0 extra B)
          - Non-QK-norm models (Llama, Inkling K): either zero-extra-byte k_rms_match (0 B) OR
            explicitly stored quantized key norm stored_knorm="fp8" (+1 B/head) / "fp16" (+2 B/head)
          - v_norm models (Inkling V): re-apply exact unweighted_rms_norm on V (0 extra B)
          - Unnormalized V (LFM3, Qwen3, Llama): scale_mode in {"rms", "ols", "unbiased"} (0 extra B)
      * Exact sink isolation (positions 0..3 exact BF16, excluded from block-0 DC mean)
  - Fair SOTA Baselines:
      * INT8 (Q8) KV (per-token symmetric INT8 + fp16 scale, 260 B/head)
      * FP8 (E4M3) KV (unscaled E4M3, 256 B/head)
      * KIVI (ICML 2024): both native G=32 (96 B/head @ 2b/2b) and matched-byte G=256/128 (70 B/head)
      * KVQuant (NeurIPS 2024): per-channel non-uniform Lloyd-Max + top-1% dense-and-sparse fp16 outliers
        (exact outlier CSR bytes counted) AND no-outlier variant
      * TurboQuant-MSE (ICLR 2026): Haar-random Gaussian-QR (or Hadamard) rotation + exact Beta-marginal
        Lloyd-Max codebook on S^{d-1}, with optional upstream vLLM norm correction (nc=True),
        Sec. 4.3 32-channel outlier split (2.5b / 3.5b), block centering, and pre-k_norm ablation
      * TurboQuant-Prod (+1-bit QJL, secondary/appendix baseline): (b-1)-bit MSE + 1-bit i.i.d. N(0,1) QJL
      * Orig-800h (historical lfm3-kv800) AND Orig-800h-fixed1bV (optimal 1-bit Lloyd-Max V)
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

BLK = 256
LAG = 128
NSINK = 4
F8 = torch.float8_e4m3fn
F8_MAX = 448.0  # Max finite E4M3FN value (avoids NaN code 0x7F/0xFF)

# Gaussian Lloyd-Max normalized distortion delta_b = E[(Z - Q_b(Z))^2] for Z ~ N(0,1)
LM_DELTA = {
    1: 0.36338023,
    2: 0.11748021,
    3: 0.03454184,
    4: 0.00949744,
    5: 0.00250467,
}

_HAD_CACHE: Dict[Tuple[int, str, int], torch.Tensor] = {}
_HAAR_CACHE: Dict[Tuple[int, str, int], torch.Tensor] = {}
_LM_CACHE: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}
_BETA_LM_CACHE: Dict[Tuple[int, int, str], Tuple[torch.Tensor, torch.Tensor]] = {}
_QJL_CACHE: Dict[Tuple[int, str, int], torch.Tensor] = {}


def hadamard(n: int = 128, device=None, seed: int = 1337) -> torch.Tensor:
    """Orthonormal Walsh-Hadamard matrix (seed=0 -> Sylvester; seed>0 -> diag(signs) @ H_n)."""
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


def haar_orthogonal(n: int = 128, device=None, seed: int = 1337) -> torch.Tensor:
    """Exact Haar-random orthogonal matrix via QR of i.i.d. Gaussian matrix (TurboQuant Sec. 3.1)."""
    key = (n, str(device), seed)
    if key not in _HAAR_CACHE:
        g = torch.Generator().manual_seed(seed)
        A = torch.randn((n, n), generator=g, dtype=torch.float32)
        Q, R = torch.linalg.qr(A)
        d_sign = torch.sign(torch.diag(R))
        d_sign = torch.where(d_sign == 0, torch.ones_like(d_sign), d_sign)
        Q = Q * d_sign.unsqueeze(0)
        _HAAR_CACHE[key] = Q.to(device).contiguous()
    return _HAAR_CACHE[key]


def get_rotation(n: int, device, rot_type: str = "hadamard", seed: int = 1337) -> torch.Tensor:
    if rot_type == "hadamard":
        return hadamard(n, device=device, seed=seed)
    if rot_type == "haar":
        return haar_orthogonal(n, device=device, seed=seed)
    raise ValueError(f"Unknown rot_type={rot_type}")


def qjl_matrix(d: int = 128, device=None, seed: int = 42) -> torch.Tensor:
    """Gaussian JL projection matrix S in R^{d x d} with i.i.d. N(0, 1) entries (NOT orthogonalized;
    yields exact unbiased inner-product estimator sqrt(pi/2)*(||r||/d)*<q, sign(r@S)@S.T> per QJL/TurboQuant)."""
    key = (d, str(device), seed)
    if key not in _QJL_CACHE:
        g = torch.Generator().manual_seed(seed)
        S = torch.randn((d, d), generator=g, dtype=torch.float32)
        _QJL_CACHE[key] = S.to(device).contiguous()
    return _QJL_CACHE[key]


def get_lm_cb(bits: int, device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact MSE-optimal zero-mean unit-variance Gaussian Lloyd-Max centroids & decision thresholds."""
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
            raise ValueError(f"Unsupported bits={bits}")
        _LM_CACHE[key] = (
            torch.tensor(vals, dtype=torch.float32, device=device),
            torch.tensor(thr, dtype=torch.float32, device=device),
        )
    return _LM_CACHE[key]


def get_beta_lm_cb(bits: int, d: int = 128, device=None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact MSE-optimal Lloyd-Max codebook for a scaled coordinate sqrt(d)*u_1 of a uniform
    unit-sphere vector u ~ Unif(S^{d-1}), whose density is p(x) propto (1 - x^2/d)^((d-3)/2)
    on [-sqrt(d), sqrt(d)] (TurboQuant Lemma 1 / Sec. 3.1)."""
    key = (bits, d, str(device))
    if key not in _BETA_LM_CACHE:
        # High-precision numerical Lloyd-Max on dense grid over [-sqrt(d), sqrt(d)]
        bound = math.sqrt(float(d))
        n_grid = 20001
        xs = np.linspace(-bound, bound, n_grid, dtype=np.float64)
        # Log-density avoids underflow for large d
        u2 = np.clip((xs * xs) / float(d), 0.0, 1.0 - 1e-15)
        logw = 0.5 * (d - 3.0) * np.log(1.0 - u2)
        logw -= logw.max()
        w = np.exp(logw)
        w /= w.sum()
        # Initialize from Gaussian Lloyd-Max centroids
        g_vals, _ = get_lm_cb(bits, "cpu")
        c = g_vals.numpy().astype(np.float64).copy()
        for _ in range(200):
            thr = 0.5 * (c[:-1] + c[1:])
            idx = np.searchsorted(thr, xs)
            c_new = c.copy()
            for k in range(len(c)):
                m = idx == k
                wk = w[m].sum()
                if wk > 0:
                    c_new[k] = (w[m] * xs[m]).sum() / wk
            if np.max(np.abs(c_new - c)) < 1e-11:
                c = c_new
                break
            c = c_new
        # Symmetrize exactly
        c = 0.5 * (c - c[::-1])
        thr = 0.5 * (c[:-1] + c[1:])
        _BETA_LM_CACHE[key] = (
            torch.tensor(c, dtype=torch.float32, device=device),
            torch.tensor(thr, dtype=torch.float32, device=device),
        )
    return _BETA_LM_CACHE[key]


def _fp8(t: torch.Tensor) -> torch.Tensor:
    return t.clamp(-F8_MAX, F8_MAX).to(F8).float()


def _qsc(t: torch.Tensor, use_fp16: bool) -> torch.Tensor:
    if use_fp16:
        return t.clamp(-65504.0, 65504.0).to(torch.float16).float()
    return _fp8(t)


def _pad_blk(x: torch.Tensor, blk: int = BLK) -> Tuple[torch.Tensor, int]:
    """x: [Hkv, T, D] -> padded [Hkv, Tc, D] fp32, original T."""
    Hkv, T, D = x.shape
    Tc = -(-T // blk) * blk
    xf = x.float()
    if Tc != T:
        xf = F.pad(xf, (0, 0, 0, Tc - T))
    return xf, T


# ==============================================================================
# OUR METHOD: ManifoldKV (Strictly Byte-Accounted!)
# ==============================================================================
def quant_manifold(
    x: torch.Tensor,
    bits: int = 2,
    blk: int = BLK,
    block_center: bool = True,
    dc_gated: bool = False,
    drop_mu: bool = False,
    block_whiten: bool = False,
    chan_weight: Optional[torch.Tensor] = None,
    rms_match: bool = True,
    scale_mode: Optional[str] = None,
    stored_knorm: Optional[str] = None,
    oracle_norm_match: bool = False,
    post_vnorm: bool = False,
    exclude_sinks: bool = True,
    fp16_scales: bool = False,
    fp16_blk: bool = False,
    had_seed: int = 1337,
    rot_type: str = "hadamard",
    per_token_dither: bool = False,
) -> torch.Tensor:
    """Quantize x: [Hkv, T, D] -> dequantized [Hkv, T, D] in fp32.

    Every stored value is quantized to its exact wire precision and counted by `head_bytes`:
      - codes: (D/8)*bits B/head
      - per-token scale:
          * v1 (drop_mu=False): (mu, s) = 2 B (fp8) or 4 B (fp16_scales=True)
          * v2 (drop_mu=True): single positive scale s = 2 B (fp16_scales=True) or 1 B (fp8);
            when dc_gated=True, the unused sign bit of s encodes the 1-bit per-token DC gate (0 extra B).
      - per-block DC mean: (D/blk) B (fp8) or 2*(D/blk) B (fp16_blk=True) (0 if block_center=False)
      - optional stored_knorm: None (0 B), "fp8" (+1 B/head), or "fp16" (+2 B/head)
      - scale_mode: None -> ("rms" if rms_match else "ols"), or explicit "ols" / "rms" / "unbiased"
        where "unbiased" uses s_OLS / (1 - delta_b) (0 extra B).
    """
    if scale_mode is None:
        scale_mode = "rms" if rms_match else "ols"

    Hkv, T, D = x.shape
    xf, _ = _pad_blk(x, blk)
    Tc = xf.shape[1]
    G = Tc // blk
    xg = xf.view(Hkv, G, blk, D)

    if block_center:
        mask = torch.ones((1, G, blk, 1), dtype=torch.float32, device=x.device)
        if exclude_sinks:
            mask[:, 0, :NSINK, :] = 0.0
        cnt = mask.sum(dim=2, keepdim=True).clamp_min(1.0)
        mu_blk = _qsc((xg * mask).sum(dim=2, keepdim=True) / cnt, fp16_blk)
        dx_c = xg - mu_blk
        if dc_gated:
            # 1-bit per-token gate encoded in the unused sign bit of the positive FP16 scale s_t (0 extra B)
            use_dc = dx_c.square().sum(dim=-1, keepdim=True) < xg.square().sum(dim=-1, keepdim=True)
            dx = torch.where(use_dc, dx_c, xg)
            mu_add = torch.where(use_dc, mu_blk, torch.zeros_like(mu_blk))
        else:
            dx = dx_c
            mu_add = mu_blk
    else:
        mu_add = 0.0
        dx = xg

    if block_whiten:
        mask = torch.ones((1, G, blk, 1), dtype=torch.float32, device=x.device)
        if exclude_sinks:
            mask[:, 0, :NSINK, :] = 0.0
        cnt = mask.sum(dim=2, keepdim=True).clamp_min(1.0)
        var = ((dx * dx) * mask).sum(dim=2, keepdim=True) / cnt
        sig_blk = _qsc(var.clamp_min(1e-6).sqrt(), fp16_blk).clamp_min(1e-4)
        dx_in = dx / sig_blk
    else:
        sig_blk = None
        dx_in = dx

    if chan_weight is not None:
        cw = chan_weight.view(1, 1, 1, D).clamp_min(0.05)
        dx_in = dx_in * cw
    else:
        cw = None

    Q = get_rotation(D, x.device, rot_type=rot_type, seed=had_seed)
    if per_token_dither:
        g_dith = torch.Generator(device="cpu").manual_seed(had_seed + 7919)
        t_signs = (torch.randint(0, 2, (1, 1, blk, D), generator=g_dith, dtype=torch.float32) * 2.0 - 1.0).to(x.device)
        y = (dx_in * t_signs) @ Q  # [Hkv, G, blk, D]
    else:
        t_signs = None
        y = dx_in @ Q  # [Hkv, G, blk, D]
    cb, thr = get_lm_cb(bits, x.device)

    if drop_mu:
        mu = 0.0
        yc = y
        sd = yc.square().mean(dim=-1, keepdim=True).clamp_min(1e-12).sqrt()
    else:
        mu = _qsc(y.mean(dim=-1, keepdim=True), fp16_scales)
        yc = y - mu
        sd = yc.std(dim=-1, keepdim=True).clamp_min(1e-6)
    idx = torch.bucketize(yc / sd, thr)
    q_unit = cb[idx]

    if scale_mode == "rms":
        q_den = q_unit.square().mean(dim=-1, keepdim=True).clamp_min(1e-12).sqrt() if drop_mu else q_unit.std(dim=-1, keepdim=True).clamp_min(1e-8)
        s = sd / q_den
    elif scale_mode == "ols":
        s = (q_unit * yc).sum(dim=-1, keepdim=True) / (q_unit * q_unit).sum(dim=-1, keepdim=True).clamp_min(1e-12)
    elif scale_mode == "unbiased":
        s_ols = (q_unit * yc).sum(dim=-1, keepdim=True) / (q_unit * q_unit).sum(dim=-1, keepdim=True).clamp_min(1e-12)
        s = s_ols / (1.0 - LM_DELTA[bits])
    elif scale_mode == "proj_exact":
        # Exact finite-D projection scale s_t* = ||y_t||_2^2 / <q_t, y_t>
        # Guarantees <s_t* q_t, y_t> = ||y_t||_2^2 identically on every token with 0 extra bits.
        y_sq = (yc * yc).sum(dim=-1, keepdim=True)
        qy = (q_unit * yc).sum(dim=-1, keepdim=True)
        s = torch.where(qy > 1e-12, y_sq / qy.clamp_min(1e-12), torch.zeros_like(y_sq))
    else:
        raise ValueError(f"Unknown scale_mode={scale_mode}")
    sq = _qsc(s, fp16_scales)

    dx_hat = (q_unit * sq + mu) @ Q.T
    if t_signs is not None:
        dx_hat = dx_hat * t_signs
    if cw is not None:
        dx_hat = dx_hat / cw
    if sig_blk is not None:
        dx_hat = dx_hat * sig_blk
    xh = (dx_hat + mu_add).reshape(Hkv, Tc, D)[:, :T, :]

    if post_vnorm:
        xh = xh * torch.rsqrt(xh.square().mean(dim=-1, keepdim=True) + 1e-6)
    elif stored_knorm is not None:
        nt_raw = x.float().norm(dim=-1, keepdim=True)
        if stored_knorm == "fp8":
            nt = _fp8(nt_raw)
        elif stored_knorm == "fp16":
            nt = nt_raw.clamp(-65504.0, 65504.0).to(torch.float16).float()
        else:
            raise ValueError(f"Unknown stored_knorm={stored_knorm}")
        nh = xh.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        xh = xh * (nt / nh)
    elif oracle_norm_match:
        # Diagnostic oracle ONLY (never counted as 0 B in honest arms!)
        nt = x.float().norm(dim=-1, keepdim=True)
        nh = xh.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        xh = xh * (nt / nh)
    return xh


# ==============================================================================
# REFERENCE BARS: INT8 (Q8) KV & FP8 (E4M3) KV
# ==============================================================================
def quant_int8_kv(x: torch.Tensor) -> torch.Tensor:
    """Per-token symmetric INT8 KV cache (260 B/head K+V)."""
    xf = x.float()
    sc = (xf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8).to(torch.float16).float()
    return (xf / sc).round().clamp(-127, 127) * sc


def quant_fp8_kv(x: torch.Tensor) -> torch.Tensor:
    """IEEE/OCP E4M3 FP8 KV cache (unscaled, 256 B/head K+V at D=128)."""
    return _fp8(x.float())


def quant_fp8_scaled_kv(x: torch.Tensor) -> torch.Tensor:
    """Per-token FP16-scaled E4M3 FP8 KV cache (production dynamic-scaled FP8, 260 B/head K+V at D=128)."""
    xf = x.float()
    sc = (xf.abs().amax(dim=-1, keepdim=True) / F8_MAX).clamp_min(1e-8).to(torch.float16).float()
    return _fp8(xf / sc) * sc


_FP4_E2M1_LEVELS = [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def _round_e2m1(x: torch.Tensor) -> torch.Tensor:
    """Exact nearest-even / nearest-level rounding to OCP FP4 E2M1 levels."""
    lv = torch.tensor(_FP4_E2M1_LEVELS, dtype=torch.float32, device=x.device)
    thr = 0.5 * (lv[:-1] + lv[1:])
    idx = torch.bucketize(x.clamp(-6.0, 6.0), thr)
    return lv[idx]


def quant_nvfp4_kv(x: torch.Tensor, block_size: int = 16) -> torch.Tensor:
    """NVIDIA NVFP4 (Blackwell E2M1, 16-element FP8 E4M3 micro-scales + FP32 tensor global scale).
    Exact rate: 4.5 bits/elem (144 B/head K+V at D=128 -> 3.56x compression)."""
    Hkv, T, D = x.shape
    xf = x.float()
    g_scale = (xf.abs().amax() / (6.0 * F8_MAX)).clamp_min(1e-12)
    xg = xf.view(Hkv, T, D // block_size, block_size)
    blk_max = xg.abs().amax(dim=-1, keepdim=True)
    # Micro-scale stored in FP8 E4M3 relative to g_scale
    sc_fp8 = _fp8((blk_max / (6.0 * g_scale)).clamp_min(1e-8))
    sc_eff = (sc_fp8 * g_scale).clamp_min(1e-12)
    q = _round_e2m1(xg / sc_eff) * sc_eff
    return q.view(Hkv, T, D)


def quant_mxfp4_kv(x: torch.Tensor, block_size: int = 32) -> torch.Tensor:
    """OCP MXFP4 (E2M1, 32-element power-of-2 E8M0 shared exponent scale).
    Exact rate: 4.25 bits/elem (136 B/head K+V at D=128 -> 3.76x compression)."""
    Hkv, T, D = x.shape
    xf = x.float()
    xg = xf.view(Hkv, T, D // block_size, block_size)
    blk_max = xg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    # E8M0 power-of-2 scale so max/scale <= 6.0 (ceil(log2(max/6)))
    exp = torch.ceil(torch.log2(blk_max / 6.0)).clamp(-127.0, 127.0)
    sc = torch.pow(2.0, exp)
    q = _round_e2m1(xg / sc) * sc
    return q.view(Hkv, T, D)


# ==============================================================================
# BASELINE: KVQuant (Hooper et al., NeurIPS 2024) — Dense + Sparse 1% Outliers
# ==============================================================================
def quant_kvquant_k(
    x: torch.Tensor,
    bits: int = 2,
    blk: int = BLK,
    exclude_sinks: bool = True,
    outlier_frac: float = 0.01,
) -> torch.Tensor:
    """KVQuant per-channel non-uniform Gaussian Lloyd-Max K with optional top-p% dense-and-sparse
    exact FP16 outliers per block (outlier_frac=0.01 -> top 1% per block stored in exact FP16)."""
    Hkv, T, D = x.shape
    xf, _ = _pad_blk(x, blk)
    Tc = xf.shape[1]
    G = Tc // blk
    xg = xf.view(Hkv, G, blk, D)
    mask = torch.ones((1, G, blk, 1), dtype=torch.float32, device=x.device)
    if exclude_sinks:
        mask[:, 0, :NSINK, :] = 0.0
    cnt = mask.sum(dim=2, keepdim=True).clamp_min(1.0)
    mu = ((xg * mask).sum(dim=2, keepdim=True) / cnt).to(torch.float16).float()
    dx = xg - mu

    if outlier_frac > 0.0:
        # Per-block top-p% largest-magnitude elements stored as exact fp16 sparse outliers
        flat_abs = dx.abs().reshape(Hkv, G, blk * D)
        k_out = max(1, int(round(outlier_frac * blk * D)))
        thr_val = torch.kthvalue(flat_abs, blk * D - k_out + 1, dim=-1).values  # [Hkv, G]
        is_out = dx.abs() >= thr_val[:, :, None, None]
        dense_mask = mask * (~is_out).float()
        dcnt = dense_mask.sum(dim=2, keepdim=True).clamp_min(1.0)
        sd = (((dx * dx) * dense_mask).sum(dim=2, keepdim=True) / dcnt).clamp_min(1e-8).sqrt().to(torch.float16).float()
        cb, thr = get_lm_cb(bits, x.device)
        idx = torch.bucketize(dx / sd.clamp_min(1e-6), thr)
        dense_q = cb[idx] * sd + mu
        out_fp16 = xg.to(torch.float16).float()
        res = torch.where(is_out, out_fp16, dense_q)
        return res.reshape(Hkv, Tc, D)[:, :T, :]

    sd = (((dx * dx) * mask).sum(dim=2, keepdim=True) / cnt).clamp_min(1e-8).sqrt().to(torch.float16).float()
    cb, thr = get_lm_cb(bits, x.device)
    idx = torch.bucketize(dx / sd.clamp_min(1e-6), thr)
    return (cb[idx] * sd + mu).reshape(Hkv, Tc, D)[:, :T, :]


def quant_kvquant_v(x: torch.Tensor, bits: int = 2, outlier_frac: float = 0.01) -> torch.Tensor:
    """KVQuant per-token non-uniform Gaussian Lloyd-Max V with optional top-p% exact FP16 outliers."""
    xf = x.float()
    mu = xf.mean(dim=-1, keepdim=True).to(torch.float16).float()
    dx = xf - mu
    if outlier_frac > 0.0:
        D = xf.shape[-1]
        k_out = max(1, int(round(outlier_frac * D)))
        thr_val = torch.kthvalue(dx.abs(), D - k_out + 1, dim=-1, keepdim=True).values
        is_out = dx.abs() >= thr_val
        dense_mask = (~is_out).float()
        dcnt = dense_mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
        sd = (((dx * dx) * dense_mask).sum(dim=-1, keepdim=True) / dcnt).clamp_min(1e-8).sqrt().to(torch.float16).float()
        cb, thr = get_lm_cb(bits, x.device)
        idx = torch.bucketize(dx / sd.clamp_min(1e-6), thr)
        dense_q = cb[idx] * sd + mu
        return torch.where(is_out, xf.to(torch.float16).float(), dense_q)
    sd = dx.std(dim=-1, keepdim=True).clamp_min(1e-6).to(torch.float16).float()
    cb, thr = get_lm_cb(bits, x.device)
    idx = torch.bucketize(dx / sd.clamp_min(1e-6), thr)
    return cb[idx] * sd + mu


# ==============================================================================
# BASELINE: KIVI (Liu et al., ICML 2024) — Native G=32 AND Matched-Byte G=256/128
# ==============================================================================
def quant_kivi_k(x: torch.Tensor, bits: int = 2, blk: int = BLK, exclude_sinks: bool = False) -> torch.Tensor:
    """KIVI per-channel asymmetric min/max K over `blk`-token groups (fp16 lo/scale).
    Native KIVI uses blk=32 (48 B/head @ 2b); matched-byte KIVI-G256 uses blk=256 (34 B/head @ 2b)."""
    Hkv, T, D = x.shape
    xf, _ = _pad_blk(x, blk)
    Tc = xf.shape[1]
    G = Tc // blk
    xg = xf.view(Hkv, G, blk, D)
    fit = xg
    if exclude_sinks:
        fit = xg.clone()
        ns = min(NSINK, blk // 2)
        fit[:, 0, :ns, :] = fit[:, 0, ns : 2 * ns, :]
    lo = fit.amin(dim=2, keepdim=True)
    hi = fit.amax(dim=2, keepdim=True)
    qmax = (1 << bits) - 1
    loq = lo.to(torch.float16).float()
    scq = ((hi - lo) / qmax).clamp_min(1e-8).to(torch.float16).float()
    c = ((xg - loq) / scq.clamp_min(1e-8)).round().clamp(0, qmax)
    return (c * scq + loq).reshape(Hkv, Tc, D)[:, :T, :]


def quant_kivi_v(x: torch.Tensor, bits: int = 2, group: int = 128) -> torch.Tensor:
    """KIVI per-token asymmetric min/max V across `group` dims (fp16 lo/scale).
    Native KIVI uses group=32 (48 B/head @ 2b); matched-byte KIVI-G256 uses group=128 (36 B/head @ 2b)."""
    Hkv, T, D = x.shape
    xf = x.float().view(Hkv, T, D // group, group)
    lo = xf.amin(dim=-1, keepdim=True)
    hi = xf.amax(dim=-1, keepdim=True)
    qmax = (1 << bits) - 1
    loq = lo.to(torch.float16).float()
    scq = ((hi - lo) / qmax).clamp_min(1e-8).to(torch.float16).float()
    c = ((xf - loq) / scq.clamp_min(1e-8)).round().clamp(0, qmax)
    return (c * scq + loq).reshape(Hkv, T, D)


# ==============================================================================
# BASELINE: TurboQuant (Zandieh et al., ICLR 2026) — Full Upstream Suite!
#   - Haar-QR rotation (Sec. 3.1) + exact Beta Lloyd-Max codebook
#   - Upstream vLLM norm correction (nc=True)
#   - Sec. 4.3 32-outlier-channel split (2.5-bit / 3.5-bit)
#   - Deciding mechanism ablations: block_center=True, pre-k_norm space
#   - Secondary/appendix TQ-Prod (+1-bit QJL)
# ==============================================================================
def quant_turboquant_mse(
    x: torch.Tensor,
    bits: int = 2,
    rot_type: str = "haar",
    seed: int = 1337,
    nc: bool = False,
    use_beta_cb: bool = True,
    block_center: bool = False,
    exclude_sinks: bool = True,
    blk: int = BLK,
) -> torch.Tensor:
    """TurboQuant-MSE (arXiv:2504.19874) with optional upstream vLLM norm correction (`nc=True`),
    exact Beta-marginal spherical Lloyd-Max codebook, and optional block DC centering ablation."""
    Hkv, T, D = x.shape
    if block_center:
        xf_pad, _ = _pad_blk(x, blk)
        Tc = xf_pad.shape[1]
        G = Tc // blk
        xg = xf_pad.view(Hkv, G, blk, D)
        mask = torch.ones((1, G, blk, 1), dtype=torch.float32, device=x.device)
        if exclude_sinks:
            mask[:, 0, :NSINK, :] = 0.0
        cnt = mask.sum(dim=2, keepdim=True).clamp_min(1.0)
        mu_blk = _fp8((xg * mask).sum(dim=2, keepdim=True) / cnt)
        xf = (xg - mu_blk).reshape(Hkv, Tc, D)[:, :T, :]
        mu_add = mu_blk.expand(Hkv, G, blk, D).reshape(Hkv, Tc, D)[:, :T, :]
    else:
        xf = x.float()
        mu_add = None

    norm = xf.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    normq = norm.clamp(-65504.0, 65504.0).to(torch.float16).float()
    u = xf / norm
    Q = get_rotation(D, x.device, rot_type=rot_type, seed=seed)
    y = u @ Q
    cb, thr = get_beta_lm_cb(bits, D, x.device) if use_beta_cb else get_lm_cb(bits, x.device)
    inv_sd = math.sqrt(float(D))
    idx = torch.bucketize(y * inv_sd, thr)
    y_hat = cb[idx] / inv_sd
    if nc:
        # Upstream vLLM TurboQuant norm correction: restore unit norm after Lloyd-Max contraction
        y_hat = y_hat / y_hat.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    out = (y_hat @ Q.T) * normq
    if mu_add is not None:
        out = out + mu_add
    return out


def quant_turboquant_outlier(
    x: torch.Tensor,
    base_bits: int = 2,
    n_outlier: int = 32,
    blk: int = BLK,
    rot_type: str = "haar",
    seed: int = 1337,
    nc: bool = False,
    use_beta_cb: bool = True,
    exclude_sinks: bool = True,
) -> torch.Tensor:
    """TurboQuant Sec. 4.3 outlier-channel split (2.5-bit = 32 ch @ 3b + 96 ch @ 2b;
    3.5-bit = 32 ch @ 4b + 96 ch @ 3b). Selects top `n_outlier` RMS-energy channels per 256-tok block
    (16-byte channel bitmask per block = 0.0625 B/tok/head + two fp16 subvector norms = 4 B/tok/head)."""
    Hkv, T, D = x.shape
    D_hi = n_outlier
    D_lo = D - n_outlier
    xf, _ = _pad_blk(x, blk)
    Tc = xf.shape[1]
    G = Tc // blk
    xg = xf.view(Hkv, G, blk, D)

    mask = torch.ones((1, G, blk, 1), dtype=torch.float32, device=x.device)
    if exclude_sinks:
        mask[:, 0, :NSINK, :] = 0.0
    ch_energy = ((xg * xg) * mask).sum(dim=2)  # [Hkv, G, D]
    order = torch.argsort(ch_energy, dim=-1, descending=True)  # [Hkv, G, D]
    hi_idx = order[:, :, :D_hi]   # [Hkv, G, D_hi]
    lo_idx = order[:, :, D_hi:]   # [Hkv, G, D_lo]

    hi_x = torch.gather(xg, -1, hi_idx.unsqueeze(2).expand(-1, -1, blk, -1)).reshape(Hkv * G, blk, D_hi)
    lo_x = torch.gather(xg, -1, lo_idx.unsqueeze(2).expand(-1, -1, blk, -1)).reshape(Hkv * G, blk, D_lo)

    hi_q = quant_turboquant_mse(hi_x, bits=base_bits + 1, rot_type=rot_type, seed=seed, nc=nc, use_beta_cb=use_beta_cb)
    lo_q = quant_turboquant_mse(lo_x, bits=base_bits, rot_type=rot_type, seed=seed + 17, nc=nc, use_beta_cb=use_beta_cb)

    out_g = torch.empty_like(xg)
    out_g.scatter_(-1, hi_idx.unsqueeze(2).expand(-1, -1, blk, -1), hi_q.view(Hkv, G, blk, D_hi))
    out_g.scatter_(-1, lo_idx.unsqueeze(2).expand(-1, -1, blk, -1), lo_q.view(Hkv, G, blk, D_lo))
    return out_g.reshape(Hkv, Tc, D)[:, :T, :]


def quant_turboquant_prod(
    x: torch.Tensor,
    bits: int = 3,
    rot_type: str = "haar",
    seed: int = 1337,
    qjl_seed: int = 42,
    use_beta_cb: bool = True,
    block_center: bool = False,
    dc_gated: bool = False,
    exclude_sinks: bool = True,
    blk: int = BLK,
) -> torch.Tensor:
    """TurboQuant-Prod (arXiv:2504.19874): (bits-1)-bit TQ-MSE + 1-bit i.i.d. N(0,1) QJL sketch.
    Supports optional block DC centering / sign-bit gating for fair apples-to-apples QJL vs Bussgang isolation."""
    assert bits >= 2, "TQ-Prod requires bits >= 2"
    Hkv, T, D = x.shape
    if block_center:
        xf_pad, _ = _pad_blk(x, blk)
        Tc = xf_pad.shape[1]
        G = Tc // blk
        xg = xf_pad.view(Hkv, G, blk, D)
        mask = torch.ones((1, G, blk, 1), dtype=torch.float32, device=x.device)
        if exclude_sinks:
            mask[:, 0, :NSINK, :] = 0.0
        cnt = mask.sum(dim=2, keepdim=True).clamp_min(1.0)
        mu_blk = _fp8((xg * mask).sum(dim=2, keepdim=True) / cnt)
        dx_c = xg - mu_blk
        if dc_gated:
            use_dc = dx_c.square().sum(dim=-1, keepdim=True) < xg.square().sum(dim=-1, keepdim=True)
            xf = torch.where(use_dc, dx_c, xg).reshape(Hkv, Tc, D)[:, :T, :]
            mu_add = torch.where(use_dc, mu_blk, torch.zeros_like(mu_blk)).reshape(Hkv, Tc, D)[:, :T, :]
        else:
            xf = dx_c.reshape(Hkv, Tc, D)[:, :T, :]
            mu_add = mu_blk.expand(Hkv, G, blk, D).reshape(Hkv, Tc, D)[:, :T, :]
    else:
        xf = x.float()
        mu_add = None

    k_mse = quant_turboquant_mse(xf, bits=bits - 1, rot_type=rot_type, seed=seed, nc=False, use_beta_cb=use_beta_cb)
    r = xf - k_mse
    r_norm = r.norm(dim=-1, keepdim=True).clamp(-65504.0, 65504.0).to(torch.float16).float()
    S = qjl_matrix(D, x.device, seed=qjl_seed)
    z = torch.where((r @ S) >= 0.0, 1.0, -1.0)
    k_qjl = math.sqrt(math.pi / 2.0) * (r_norm / float(D)) * (z @ S.T)
    out = k_mse + k_qjl
    if mu_add is not None:
        out = out + mu_add
    return out


# ==============================================================================
# BASELINE: Orig-800h (historical lfm3-kv800) + Fixed 1-bit Lloyd-Max V Control
# ==============================================================================
def quant_orig800h_k(x: torch.Tensor, blk: int = BLK) -> torch.Tensor:
    Hkv, T, D = x.shape
    xf, _ = _pad_blk(x, blk)
    Tc = xf.shape[1]
    xg = xf.view(Hkv, Tc // blk, blk, D)
    lo, hi = xg.amin(dim=2, keepdim=True), xg.amax(dim=2, keepdim=True)
    lo8, sc8 = _fp8(lo), _fp8(((hi - lo) / 3.0).clamp_min(1e-8))
    c = ((xg - lo8) / sc8.clamp_min(1e-8)).round().clamp(0, 3)
    return (c * sc8 + lo8).reshape(Hkv, Tc, D)[:, :T, :]


def quant_orig800h_v(x: torch.Tensor) -> torch.Tensor:
    """Exact historical lfm3-kv800 1-bit Hadamard V (min/max 2-head group, fp8 scales)."""
    Hkv, T, D = x.shape
    H = hadamard(D, x.device, seed=0)
    y = (x.float() @ H).transpose(0, 1).reshape(T, Hkv // 2, 2 * D)
    lo, hi = y.amin(dim=-1, keepdim=True), y.amax(dim=-1, keepdim=True)
    lo8, sc8 = _fp8(lo), _fp8((hi - lo).clamp_min(1e-8))
    b = ((y - lo8) / sc8.clamp_min(1e-8)).round().clamp(0, 1)
    return (b * sc8 + lo8).reshape(T, Hkv, D).transpose(0, 1) @ H


def quant_orig800h_v_fixed(x: torch.Tensor) -> torch.Tensor:
    """Controlled 1-bit Hadamard V with proper Gaussian Lloyd-Max centroids (fixes historical min/max bug)."""
    Hkv, T, D = x.shape
    H = hadamard(D, x.device, seed=0)
    y = (x.float() @ H).transpose(0, 1).reshape(T, Hkv // 2, 2 * D)
    mu = _fp8(y.mean(dim=-1, keepdim=True))
    yc = y - mu
    sd = _fp8(yc.std(dim=-1, keepdim=True).clamp_min(1e-6))
    cb, thr = get_lm_cb(1, x.device)
    idx = torch.bucketize(yc / sd.clamp_min(1e-6), thr)
    return (cb[idx] * sd + mu).reshape(T, Hkv, D).transpose(0, 1) @ H


# ==============================================================================
# EXACT BYTE ACCOUNTING (Asymptotic + Effective Held Bytes at Context T)
# ==============================================================================
def head_bytes(
    method: str,
    k_bits: int = 0,
    v_bits: int = 0,
    blk: int = BLK,
    k_blk: Optional[int] = None,
    v_group: int = 128,
    fp16_scales: bool = False,
    fp16_blk: bool = False,
    drop_mu: bool = False,
    block_center: bool = True,
    block_whiten: bool = False,
    stored_knorm: Optional[str] = None,
    outlier_frac: float = 0.0,
    n_outlier: int = 32,
    head_dim: int = 128,
) -> float:
    """Exact asymptotic growing KV bytes per token for ONE KV head (default head_dim=128)."""
    D = float(head_dim)
    b_per_bit = D / 8.0
    if method in ("exact", "exact_split"):
        return 4.0 * D  # 512.0 B for D=128 BF16 K+V
    if method == "win":
        return 0.0
    if method == "int8":
        return 2.0 * (D + 2.0)  # 260.0 B
    if method == "fp8":
        return 2.0 * D  # 256.0 B
    if method == "fp8_scaled":
        return 2.0 * (D + 2.0)  # 260.0 B
    if method == "nvfp4":
        return 2.0 * (0.5 * D + D / 16.0)  # 144.0 B @ D=128 (4.5 bpw, 3.56x)
    if method == "mxfp4":
        return 2.0 * (0.5 * D + D / 32.0)  # 136.0 B @ D=128 (4.25 bpw, 3.76x)
    if method == "kivi":
        kb_blk = float(k_blk if k_blk is not None else blk)
        kb = b_per_bit * k_bits + (4.0 * D / kb_blk)       # fp16 lo + sc per channel per k_blk
        vb = b_per_bit * v_bits + 4.0 * (D / float(v_group))  # fp16 lo + sc per v_group
        return kb + vb
    if method == "kvquant":
        kb_blk = float(k_blk if k_blk is not None else blk)
        # Per-channel fp16 mu+sd per blk + optional sparse fp16 outliers (2B val + 2B idx each)
        out_b = 4.0 * outlier_frac * D
        kb = b_per_bit * k_bits + (4.0 * D / kb_blk) + out_b
        vb = b_per_bit * v_bits + 4.0 + out_b
        return kb + vb
    if method == "tq_mse":
        bc_b = (D / float(blk)) if block_center else 0.0
        return (b_per_bit * k_bits + 2.0 + bc_b) + (b_per_bit * v_bits + 2.0 + bc_b)
    if method == "tq_outlier":
        # Sec. 4.3: n_outlier channels @ (b+1) bits + (D - n_outlier) @ b bits, 2 fp16 norms + 16B blk mask
        mask_b = (D / 8.0) / float(blk)
        kb = ((n_outlier * (k_bits + 1) + (D - n_outlier) * k_bits) / 8.0) + 4.0 + mask_b
        vb = ((n_outlier * (v_bits + 1) + (D - n_outlier) * v_bits) / 8.0) + 4.0 + mask_b
        return kb + vb
    if method == "tq_prod":
        return (b_per_bit * k_bits + 4.0) + (b_per_bit * v_bits + 2.0)
    if method in ("orig800h", "orig800h_fixed"):
        return (b_per_bit * k_bits + 1.0) + (b_per_bit * v_bits + 1.0)
    if method == "manifold":
        if drop_mu:
            sc_b = 2.0 if fp16_scales else 1.0
        else:
            sc_b = 4.0 if fp16_scales else 2.0
        bc_b = ((2.0 if fp16_blk else 1.0) * D / float(blk)) if block_center else 0.0
        wh_b = ((2.0 if fp16_blk else 1.0) * D / float(blk)) if block_whiten else 0.0
        kn_b = 2.0 if stored_knorm == "fp16" else (1.0 if stored_knorm == "fp8" else 0.0)
        return (b_per_bit * k_bits + sc_b + bc_b + wh_b + kn_b) + (b_per_bit * v_bits + sc_b + bc_b)
    raise ValueError(f"Unknown method={method}")


def spec_head_bytes(sp: dict, head_dim: int = 128) -> float:
    """Compute exact asymptotic growing bytes/head/tok directly from a head spec dict."""
    mth = sp["method"]
    return head_bytes(
        method=mth,
        k_bits=sp.get("k_bits", 0),
        v_bits=sp.get("v_bits", 0),
        blk=sp.get("blk", BLK),
        k_blk=sp.get("k_blk", None),
        v_group=sp.get("v_group", head_dim),
        fp16_scales=sp.get("fp16_scales", False),
        fp16_blk=sp.get("fp16_blk", False),
        drop_mu=sp.get("drop_mu", False),
        block_center=sp.get("bc", True if mth == "manifold" else False),
        block_whiten=sp.get("block_whiten", False),
        stored_knorm=sp.get("stored_knorm", None),
        outlier_frac=sp.get("outlier_frac", 0.0),
        n_outlier=sp.get("n_outlier", 32),
        head_dim=head_dim,
    )


def effective_bytes(
    head_specs: Iterable[dict],
    T: int,
    blk: int = BLK,
    lag: int = LAG,
    nsink: int = NSINK,
    head_dim: int = 128,
) -> Tuple[float, float]:
    """Return (nominal_asymptotic_bpt, effective_held_bpt_at_T) across all global KV heads.

    Accounts for EVERY byte actually held in the global KV cache at sequence length T:
      - Quantized heads: q_end = max(0, (T - lag) // blk * blk);
        n_quant = max(0, q_end - (nsink if exact_sinks else 0)) at quantized rate;
        n_exact = T - n_quant at full BF16 (512 B/head for D=128).
      - Windowed heads: min(T, W + (nsink if exact_sinks else 0)) tokens in full BF16.
      - Exact heads: T tokens in full BF16.
    """
    bf16_b = 4.0 * head_dim
    q_end = max(0, (T - lag) // blk * blk)
    nom_tot = 0.0
    eff_tot = 0.0
    for sp in head_specs:
        mth = sp["method"]
        if mth in ("exact", "exact_split"):
            nom_tot += bf16_b
            eff_tot += T * bf16_b
        elif mth == "win":
            w = int(sp.get("win", 1024))
            ex_s = bool(sp.get("exact_sinks", True))
            n_held = min(T, w + (nsink if ex_s else 0))
            eff_tot += n_held * bf16_b
        else:
            b_head = spec_head_bytes(sp, head_dim=head_dim)
            nom_tot += b_head
            ex_s = bool(sp.get("exact_sinks", True))
            n_q = max(0, q_end - (nsink if ex_s else 0))
            n_e = T - n_q
            eff_tot += n_q * b_head + n_e * bf16_b
    return nom_tot, eff_tot / float(T)


# ==============================================================================
# RIGOROUS STATISTICS: Student-t CIs, BCa Bootstrap CIs, Paired Tests, Holm-Bonferroni
# ==============================================================================
def _t_crit_95(df: int) -> float:
    """Two-sided 95% Student-t critical value t_{0.975, df}."""
    try:
        from scipy.stats import t as _t
        return float(_t.ppf(0.975, df))
    except Exception:
        # Exact table for df=1..30 + Cornish-Fisher asymptotic for df > 30
        tbl = {
            1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706,
            6: 2.4469, 7: 2.3646, 8: 2.3060, 9: 2.2622, 10: 2.2281,
            11: 2.2010, 12: 2.1788, 13: 2.1604, 14: 2.1448, 15: 2.1314,
            16: 2.1199, 17: 2.1098, 18: 2.1009, 19: 2.0930, 20: 2.0860,
            21: 2.0796, 22: 2.0739, 23: 2.0687, 24: 2.0639, 25: 2.0595,
            26: 2.0555, 27: 2.0518, 28: 2.0484, 29: 2.0452, 30: 2.0423,
        }
        if df in tbl:
            return tbl[df]
        z = 1.959963984540054
        return z + (z**3 + z) / (4.0 * df) + (5.0 * z**5 + 16.0 * z**3 + 3.0 * z) / (96.0 * df * df)


def _t_two_sided_p(t_stat: float, df: int) -> float:
    from scipy.stats import t as _t
    return float(2.0 * _t.sf(abs(t_stat), df))


def t_ci(vals: Sequence[float]) -> Tuple[float, float, float]:
    """Mean and exact two-sided 95% Student-t CI over per-document values."""
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    mean = float(arr.mean())
    if n <= 1:
        return mean, mean, mean
    se = float(arr.std(ddof=1) / math.sqrt(n))
    hw = _t_crit_95(n - 1) * se
    return mean, mean - hw, mean + hw


def bootstrap_ci(vals: Sequence[float], n_boot: int = 10000, seed: int = 0) -> Tuple[float, float, float]:
    """Mean and 95% BCa (bias-corrected and accelerated) bootstrap CI; falls back cleanly to t_ci on degenerate data."""
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    mean = float(arr.mean())
    if n <= 1 or np.all(arr == arr[0]):
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    from scipy.stats import norm
    prop = float(np.clip(np.mean(means < mean), 1e-6, 1.0 - 1e-6))
    z0 = float(norm.ppf(prop))
    # Jackknife acceleration
    jack = np.array([(arr.sum() - arr[i]) / (n - 1) for i in range(n)], dtype=np.float64)
    j_diff = jack.mean() - jack
    denom = 6.0 * (np.sum(j_diff**2) ** 1.5)
    a = float(np.sum(j_diff**3) / denom) if denom > 1e-18 else 0.0
    z_lo, z_hi = -1.959963984540054, 1.959963984540054
    a1 = float(norm.cdf(z0 + (z0 + z_lo) / max(1e-6, 1.0 - a * (z0 + z_lo))))
    a2 = float(norm.cdf(z0 + (z0 + z_hi) / max(1e-6, 1.0 - a * (z0 + z_hi))))
    lo, hi = np.percentile(means, [100.0 * np.clip(a1, 0.001, 0.999), 100.0 * np.clip(a2, 0.001, 0.999)])
    return mean, float(lo), float(hi)


def paired_test(a_vals: Sequence[float], b_vals: Sequence[float], lower_is_better: bool = True) -> dict:
    """Paired per-document comparison (A - B) with exact Student-t 95% CI, BCa CI, p-value, and win count."""
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    assert len(a) == len(b), f"Mismatched lengths {len(a)} vs {len(b)}"
    diff = a - b
    n = len(diff)
    mu, t_lo, t_hi = t_ci(diff)
    _, bca_lo, bca_hi = bootstrap_ci(diff)
    se = float(diff.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    t_stat = (mu / se) if se > 0 else (0.0 if mu == 0.0 else math.copysign(float("inf"), mu))
    p_val = _t_two_sided_p(t_stat, n - 1) if n > 1 else 1.0
    wins = int((diff < 0).sum()) if lower_is_better else int((diff > 0).sum())
    return {
        "n": n,
        "mean_diff": mu,
        "t_ci95": [t_lo, t_hi],
        "bca_ci95": [bca_lo, bca_hi],
        "t_stat": float(t_stat),
        "p_value": float(p_val),
        "a_wins": wins,
    }


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Holm-Bonferroni step-down adjusted p-values preserving input order."""
    m = len(p_values)
    order = np.argsort(p_values)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(p_values[idx]) * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(x) for x in adj]


# ==============================================================================
# EXACT-ORDER STREAMING-FLUSH SDPA (0.0 BF16 noise floor & ~3x faster than 2*T!)
# ==============================================================================
def sdpa_streaming_quant(
    q: torch.Tensor,
    k_ex: torch.Tensor,
    v_ex: torch.Tensor,
    k_qu: Optional[torch.Tensor] = None,
    v_qu: Optional[torch.Tensor] = None,
    blk: int = BLK,
    lag: int = LAG,
    nsink: int = NSINK,
    exact_sinks: bool = True,
    scale: Optional[float] = None,
    sdpa_fn=None,
) -> torch.Tensor:
    """Exact-order streaming-flush causal SDPA aligned at m*blk + lag - 1.
    For every query i in chunk m, floor((i + 1 - lag) / blk) * blk == m * blk is CONSTANT,
    so K_eff = [k_ex[:nsink], k_qu[nsink:cut], k_ex[cut:e]] has length e <= T in exact monotonic
    token order! Using the identical chunk loop for BOTH stock (k_qu=None) and quantized arms
    makes ref_exact_split literally 0.000000 KL even in BF16 and runs ~3x faster than 2*T K_cat."""
    if sdpa_fn is None:
        sdpa_fn = F.scaled_dot_product_attention
    T = q.shape[-2]
    dev = q.device
    bounds = [(0, min(T, blk + lag - 1), 0)]
    m_idx = 1
    while m_idx * blk + lag - 1 < T:
        s = m_idx * blk + lag - 1
        e = min(T, (m_idx + 1) * blk + lag - 1)
        bounds.append((s, e, m_idx * blk))
        m_idx += 1
    outs = []
    for s, e, cut in bounds:
        if k_qu is None or cut == 0:
            K_e = k_ex[:, :, :e]
            V_e = v_ex[:, :, :e]
        elif exact_sinks and nsink > 0:
            K_e = torch.cat((k_ex[:, :, :nsink], k_qu[:, :, nsink:cut], k_ex[:, :, cut:e]), dim=2)
            V_e = torch.cat((v_ex[:, :, :nsink], v_qu[:, :, nsink:cut], v_ex[:, :, cut:e]), dim=2)
        else:
            K_e = torch.cat((k_qu[:, :, :cut], k_ex[:, :, cut:e]), dim=2)
            V_e = torch.cat((v_qu[:, :, :cut], v_ex[:, :, cut:e]), dim=2)
        if s == 0:
            o = sdpa_fn(q[:, :, s:e], K_e, V_e, is_causal=True, scale=scale)
        else:
            qi = torch.arange(s, e, device=dev)[:, None]
            kj = torch.arange(e, device=dev)[None]
            cm = (kj <= qi)[None, None]
            o = sdpa_fn(q[:, :, s:e], K_e, V_e, attn_mask=cm, scale=scale)
        outs.append(o)
    return torch.cat(outs, dim=2)
