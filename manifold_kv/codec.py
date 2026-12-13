"""ManifoldKV **v2** codec: rotate, centre per sub-block, Lloyd-Max quantise.

This is the pure-PyTorch reference implementation of the v2 wire format declared in
:mod:`manifold_kv.layout`.  It is the arithmetic the Triton kernels in
:mod:`manifold_kv.kernels` must reproduce, and it is deliberately written to run on
CPU so parity tests do not need a GPU.

Encoder, in order, per ``(sub_block, kv_head)`` buffer
======================================================
Let ``x`` be one 64-token sub-block of rotated Key (or Value) rows, shape
``(B=64, D)``, in float32.

1. **Rotate.**  ``x_rot = x @ R`` with ``R`` the frozen Haar-orthogonal matrix
   ``build_rotation(D, seed)``.  ``R`` is derived, never stored: the decoder rebuilds
   it from ``(head_dim, rotation_seed)``, so it costs 0 bytes.
2. **Sub-block DC mean.**  ``mu_b = FP16(mean_{t in B, t not sink} x_rot[t])``, one
   vector per sub-block per head (``2*D`` B, i.e. ``4`` B/token at ``D=128,
   B=64``).  Tokens at positions 0..3 (attention sinks) and, when no mask is given,
   tokens with ``||x_rot|| > 3 * median||x_rot||`` are excluded from the mean so a
   massive activation cannot drag the block centre with it.
3. **0-byte DC gate.**  ``g_t = 1[ ||x_rot[t] - mu_b||^2 < ||x_rot[t]||^2 ]`` and the
   quantised residual is ``y = x_rot - g_t * mu_b``.  ``g_t`` is stored in bit 15 of
   the per-token FP16 scale, which is free because a magnitude scale is
   non-negative.
4. **Lloyd-Max quantisation.**  ``y`` is normalised by its own RMS, matched against
   the fixed ``N(0, 1)`` Lloyd-Max codebook and stored as a ``k_bits``/``v_bits``
   index (see :mod:`manifold_kv.layout` for the packing).
5. **Scale.**  One FP16 magnitude per token per head.  Two estimators, both 0 extra
   bits, selected by the preset:

   * *exact projection* (Keys): ``s_t* = ||y||^2 / <y, c>`` — the value that makes
     ``<q, s_t* c> = <q, y>`` for the query direction the block was encoded for.
   * *OLS / debiased* (Values): ``s_t = <y, c> / ||c||^2``, optionally divided by
     ``1 - delta_bits`` to undo Lloyd-Max MSE shrinkage.

Decode is the exact inverse::

    x_rot = codebook[code] * scale + gate * mu_b        # in rotated space
    x     = x_rot @ R.T                                 # unrotate

``mu_b`` is FP16 on the wire, and the encoder also uses the *rounded* value for the
gate decision and the residual, so encode/decode agree bit-for-bit.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .layout import (
    DEFAULT_HEAD_DIM,
    ManifoldKVConfig,
    SUB_BLOCK,
    pack_indices,
    subblock_layout,
    unpack_indices,
)

__all__ = [
    "LLOYD_MAX_CENTROIDS",
    "LM_DELTA",
    "SubblockEncoding",
    "build_rotation",
    "dc_gate_decision",
    "dc_subblock_mean",
    "decode",
    "decode_subblock",
    "dequant_torch",
    "dequantize_lloyd_max",
    "encode",
    "encode_subblock",
    "lloyd_max_codebook",
    "pack_scale_with_gate",
    "quantize_lloyd_max",
    "rotate",
    "subblock_from_bytes",
    "subblock_to_bytes",
    "unpack_scale_with_gate",
    "unrotate",
]

#: Symmetric ``N(0, 1)`` Lloyd-Max centroids, ascending, as ``2**bits`` floats.
#:
#: Widths 1-4 are bit-identical to the values the v2 reference and the upstream
#: portable kernels carry (the 2-bit pair ``+-1.51041761`` / ``+-0.45278003`` is also
#: the constant baked into the zero-LUT algebraic 2-bit reconstruction, so changing a
#: digit here silently breaks Triton parity).  The 5-bit table is the published
#: 32-level Max-1960 solution (``+-0.0658897 ... +-3.2607325``); the rounded
#: transcription in ``mkv_superopt/reference.py`` (``+-0.0150 ... +-3.2630``) is *not*
#: used because it is a hand-rounded copy whose near-zero levels are ~2.4x off and
#: measurably worse.
LLOYD_MAX_CENTROIDS: Dict[int, Tuple[float, ...]] = {
    1: (-0.79788456, 0.79788456),
    2: (-1.51041761, -0.45278003, 0.45278003, 1.51041761),
    3: (
        -2.15194567,
        -1.34390927,
        -0.75600525,
        -0.24509416,
        0.24509416,
        0.75600525,
        1.34390927,
        2.15194567,
    ),
    4: (
        -2.73257845,
        -2.06901715,
        -1.61804917,
        -1.25623596,
        -0.94234389,
        -0.65675776,
        -0.38804775,
        -0.12839784,
        0.12839784,
        0.38804775,
        0.65675776,
        0.94234389,
        1.25623596,
        1.61804917,
        2.06901715,
        2.73257845,
    ),
    5: (
        -3.2607325,
        -2.6911196,
        -2.3177394,
        -2.0287284,
        -1.7872332,
        -1.5762281,
        -1.3863403,
        -1.2118044,
        -1.0487833,
        -0.8945651,
        -0.7471357,
        -0.6049336,
        -0.4666995,
        -0.3313783,
        -0.1980518,
        -0.0658897,
        0.0658897,
        0.1980518,
        0.3313783,
        0.4666995,
        0.6049336,
        0.7471357,
        0.8945651,
        1.0487833,
        1.2118044,
        1.3863403,
        1.5762281,
        1.7872332,
        2.0287284,
        2.3177394,
        2.6911196,
        3.2607325,
    ),
}

#: ``delta_b = E[(Z - Q_b(Z))^2]`` for ``Z ~ N(0, 1)``: the MSE a b-bit Lloyd-Max
#: quantiser cannot avoid, i.e. the shrinkage factor the OLS scale must undo.
LM_DELTA: Dict[int, float] = {
    1: 0.36338023,
    2: 0.11748021,
    3: 0.03454184,
    4: 0.00949744,
    5: 0.00250467,
}

_CB_CACHE: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}
_ROT_CACHE: Dict[Tuple[int, int], torch.Tensor] = {}

_SCALE_CLAMP = 65504.0  # max finite FP16


# ------------------------------------------------------------------- codebooks
def lloyd_max_codebook(
    bits: int, device: Optional[torch.device] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return ``(centroids, thresholds)`` for a ``bits``-wide Lloyd-Max quantiser.

    Args:
        bits: 1..5.
        device: target device of the returned float32 tensors.

    Returns:
        ``centroids`` of shape ``(2**bits,)``, ascending; ``thresholds`` of shape
        ``(2**bits - 1,)``, the midpoints between neighbours.  Code ``i`` is the
        interval containing the value, so ``centroids[i]`` is its reconstruction.
    """
    bits = int(bits)
    if bits not in LLOYD_MAX_CENTROIDS:
        raise ValueError(
            f"unsupported bit width {bits}; expected {sorted(LLOYD_MAX_CENTROIDS)}"
        )
    key = (bits, str(device))
    if key not in _CB_CACHE:
        centroids = torch.tensor(LLOYD_MAX_CENTROIDS[bits], dtype=torch.float32)
        thresholds = 0.5 * (centroids[:-1] + centroids[1:])
        _CB_CACHE[key] = (centroids.contiguous(), thresholds.contiguous())
    cb, thr = _CB_CACHE[key]
    dev = torch.device("cpu") if device is None else torch.device(device)
    return cb.to(dev), thr.to(dev)


def quantize_lloyd_max(values: torch.Tensor, bits: int) -> torch.Tensor:
    """Nearest-centroid Lloyd-Max code for ``values`` (any shape) in ``0..2**bits-1``."""
    _, thr = lloyd_max_codebook(bits, values.device)
    return torch.bucketize(values.contiguous(), thr)


def dequantize_lloyd_max(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Reconstruct the centroid of each code."""
    cb, _ = lloyd_max_codebook(bits, codes.device)
    return cb[codes.long()]


# -------------------------------------------------------------------- rotation
def build_rotation(
    head_dim: int = DEFAULT_HEAD_DIM,
    seed: int = 1337,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Frozen Haar-orthogonal rotation ``R`` of shape ``(D, D)``, float32.

    Built once from a seeded float64 QR of a Gaussian matrix with the column signs
    fixed (so it is deterministic across BLAS/LAPACK builds), then cached.  Applying
    it costs ``2 * D**2`` flops per token per head on CPU; the GPU path fuses it into
    the codec kernels and 0 bytes are stored.

    Args:
        head_dim: power of two >= 8.
        seed: ``config.rotation_seed``; the decoder must use the same value.
        device: target device.
    """
    D = int(head_dim)
    if D < 8 or (D & (D - 1)) != 0:
        raise ValueError(f"head_dim must be a power of two >= 8, got {D}")
    key = (D, int(seed))
    if key not in _ROT_CACHE:
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + D)
        m = torch.randn((D, D), generator=gen, dtype=torch.float64)
        q, r = torch.linalg.qr(m)
        signs = torch.sign(torch.diagonal(r))
        signs[signs == 0] = 1.0
        q = q * signs.unsqueeze(0)
        _ROT_CACHE[key] = q.to(torch.float32).contiguous()
    dev = torch.device("cpu") if device is None else torch.device(device)
    return _ROT_CACHE[key].to(dev)


def rotate(x: torch.Tensor, rotation: torch.Tensor) -> torch.Tensor:
    """``x @ R`` — row-vector rotation into the codec basis."""
    return torch.matmul(x.float(), rotation.to(x.device))


def unrotate(x_rot: torch.Tensor, rotation: torch.Tensor) -> torch.Tensor:
    """``x_rot @ R.T`` — inverse of :func:`rotate`."""
    return torch.matmul(x_rot.float(), rotation.to(x_rot.device).T)


# ---------------------------------------------------------------- DC mean / gate
def dc_subblock_mean(
    x_rot: torch.Tensor,
    sink_mask: Optional[torch.Tensor] = None,
    outlier_factor: Optional[float] = 3.0,
) -> torch.Tensor:
    """FP16 sub-block DC mean over ``dim=0`` of ``x_rot`` ``(B, H, D)`` -> ``(H, D)``.

    Args:
        x_rot: rotated sub-block rows, ``(B, H, D)`` float.
        sink_mask: optional bool ``(B,)``, True for attention-sink positions that must
            not contribute to the mean.
        outlier_factor: when no ``sink_mask`` is given, drop rows whose L2 norm
            exceeds ``outlier_factor * median`` norm (the reference's massive-activation
            guard).  ``None`` disables it.
    """
    if x_rot.dim() != 3:
        raise ValueError(f"expected (B, H, D), got {tuple(x_rot.shape)}")
    x = x_rot.float()
    B = x.shape[0]
    if sink_mask is not None:
        keep = (~sink_mask.to(x.device).bool()).float().view(B, 1, 1)
    elif outlier_factor:
        norms = x.square().sum(dim=-1).sqrt()  # (B, H)
        med = norms.median(dim=0, keepdim=True).values.clamp_min(1e-6)
        keep = (norms <= float(outlier_factor) * med).float().unsqueeze(-1)  # (B, H, 1)
    else:
        keep = torch.ones((B, 1, 1), dtype=x.dtype, device=x.device)
    count = keep.sum(dim=0).clamp_min(1.0)  # (H, 1)
    mu = (x * keep).sum(dim=0) / count
    return mu.clamp(-_SCALE_CLAMP, _SCALE_CLAMP).to(torch.float16)


def dc_gate_decision(x_rot: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    """``g_t = 1[||x - mu||^2 < ||x||^2]`` as ``uint8``, shape ``x_rot.shape[:-1]``.

    The comparison is per token per head, exactly as in the v2 reference
    (Prop. 2): the DC mean only helps when removing it shrinks the residual.
    """
    x = x_rot.float()
    residual = x - mu.float()  # mu broadcasts (H, D) over the token dim
    use = residual.square().sum(dim=-1) < x.square().sum(dim=-1)
    return use.to(torch.uint8)


# ------------------------------------------------------------------ scale packing
def pack_scale_with_gate(
    scale: torch.Tensor, gate: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Pack a positive FP16 scale and a 1-bit gate into one ``uint16`` per token.

    Bit 15 carries the gate, bits 0..14 the FP16 magnitude.  Total cost: 0 extra
    bytes — this is what makes the per-token DC gate free.

    Args:
        scale: float tensor; only ``|scale|`` is stored (clamped to FP16 range).
        gate: 0/1 tensor broadcastable to ``scale``; ``None`` means all zero.
    """
    mag = (
        scale.detach().float().abs().clamp(0.0, _SCALE_CLAMP).to(torch.float16)
    ).view(torch.int16).to(torch.int32) & 0x7FFF
    if gate is None:
        packed = mag
    else:
        packed = mag | ((gate.to(torch.int32) & 1) << 15)
    return packed.to(torch.int16).view(torch.uint16)


def unpack_scale_with_gate(packed: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Inverse of :func:`pack_scale_with_gate` -> ``(float32 scale, float32 gate)``."""
    ui = packed.contiguous().view(torch.int16).to(torch.int32)
    gate = ((ui >> 15) & 1).to(torch.float32)
    magnitude = (ui & 0x7FFF).to(torch.int16).view(torch.float16).float()
    return magnitude, gate


# --------------------------------------------------------------------- quantiser
def _row_scale(
    residual: torch.Tensor,
    quantized: torch.Tensor,
    bits: int,
    use_proj_exact: bool,
    unbiased: bool,
) -> torch.Tensor:
    """Per-row (last-dim) reconstruction scale, shape ``residual.shape[:-1] + (1,)``."""
    energy = residual.square().sum(dim=-1, keepdim=True)
    inner = (residual * quantized).sum(dim=-1, keepdim=True)
    if use_proj_exact:
        return torch.where(
            inner > 1e-12, energy / inner.clamp_min(1e-12), torch.zeros_like(energy)
        )
    denom = quantized.square().sum(dim=-1, keepdim=True).clamp_min(1e-12)
    scale = inner / denom
    if unbiased:
        scale = scale / (1.0 - LM_DELTA[bits])
    return scale


def _quantize_rows(
    residual: torch.Tensor,
    bits: int,
    use_proj_exact: bool,
    unbiased: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Lloyd-Max quantise ``(B, H, D)`` rows -> ``(codes (B,H,D) long, scale (B,H) f32)``."""
    cb, _ = lloyd_max_codebook(bits, residual.device)
    energy = residual.square().sum(dim=-1, keepdim=True)
    rms = (energy / float(residual.shape[-1]) + 1e-12).sqrt()
    normalized = residual / rms
    codes = quantize_lloyd_max(normalized, bits)
    scale = _row_scale(residual, cb[codes], bits, use_proj_exact, unbiased)
    return codes, scale.squeeze(-1)


def dequant_torch(
    codes: torch.Tensor,
    scales: torch.Tensor,
    bits: Optional[int] = None,
    mu: Optional[torch.Tensor] = None,
    gates: Optional[torch.Tensor] = None,
    codebook: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Reconstruct rotated coordinates from codes, in float32.

    ``x_rot = codebook[codes] * scale + gate * mu`` — the arithmetic every decode
    kernel must match.  Unrotation is the caller's job (:func:`unrotate`).

    Args:
        codes: integer code tensor, last dim = head_dim.
        scales: per-row scale, shape ``codes.shape[:-1]``.
        bits: needed when ``codebook`` is not supplied.
        mu: optional FP16/F32 DC mean broadcast against ``codes`` (``(..., D)``).
        gates: optional 0/1 tensor shaped like ``scales``.
        codebook: optional pre-built centroid table (e.g. uploaded to a kernel).
    """
    if codebook is None:
        if bits is None:
            raise ValueError("dequant_torch needs either bits or codebook")
        codebook, _ = lloyd_max_codebook(bits, codes.device)
    out = codebook.to(codes.device)[codes.long()] * scales.to(torch.float32).unsqueeze(-1)
    if mu is not None and gates is not None:
        out = out + mu.to(torch.float32) * gates.to(torch.float32).unsqueeze(-1)
    return out


# ---------------------------------------------------------------- sub-block codec
@dataclass
class SubblockEncoding:
    """One encoded ``(sub_block, kv_head)`` pair, in wire form.

    Attributes:
        k_codes / v_codes: ``(B, H, D*bits//8)`` uint8 packed indices.
        k_sc / v_sc: ``(B, H)`` uint16, FP16 magnitude + sign-bit gate.
        k_mu / v_mu: ``(H, D)`` float16 rotated DC means, shared by the whole block.
        length: tokens actually encoded (``B`` for every complete sub-block).
    """

    k_codes: torch.Tensor
    v_codes: torch.Tensor
    k_sc: torch.Tensor
    v_sc: torch.Tensor
    k_mu: torch.Tensor
    v_mu: torch.Tensor
    length: int = SUB_BLOCK

    @property
    def num_heads(self) -> int:
        return int(self.k_sc.shape[1])

    @property
    def byte_size(self) -> int:
        """Bytes this sub-block occupies per head (codes + scales + DC means)."""
        codes = (int(self.k_codes.numel()) + int(self.v_codes.numel())) // self.num_heads
        scales = 4 * int(self.k_sc.shape[0])  # k_sc + v_sc, 2 B each, uint16 per token
        dc = 4 * int(self.k_mu.shape[-1])  # k_mu + v_mu, 2 B each, FP16 per element
        return codes + scales + dc


def _sink_mask_for(
    sink_mask: Optional[torch.Tensor], length: int, device: torch.device
) -> Optional[torch.Tensor]:
    """Validate and move a caller-supplied sink mask."""
    if sink_mask is None:
        return None
    mask = sink_mask.to(device).bool().flatten()
    if mask.numel() != length:
        raise ValueError(f"sink_mask must have {length} entries, got {mask.numel()}")
    return mask


def encode_subblock(
    k_block: torch.Tensor,
    v_block: torch.Tensor,
    config: ManifoldKVConfig,
    rotation: Optional[torch.Tensor] = None,
    sink_mask: Optional[torch.Tensor] = None,
) -> SubblockEncoding:
    """Encode one sub-block of Keys and Values into the v2 wire form.

    Args:
        k_block: ``(B, H, D)`` Keys in the serving layer's key basis (post-RoPE is
            fine: the codec rotation is applied on top of whatever arrives), any
            float dtype.
        v_block: ``(B, H, D)`` Values.
        config: preset; ``k_bits`` and ``v_bits`` may differ (e.g. ``manifold_4b2b``).
        rotation: optional pre-built ``(D, D)`` matrix; defaults to
            ``build_rotation(D, config.rotation_seed)``.
        sink_mask: optional bool ``(B,)`` of attention-sink rows to exclude from the
            DC mean.

    Returns:
        A :class:`SubblockEncoding`.  Round trip through
        :func:`decode_subblock` reproduces the input up to Lloyd-Max error.
    """
    if k_block.shape != v_block.shape:
        raise ValueError(
            f"K and V shapes differ: {tuple(k_block.shape)} vs {tuple(v_block.shape)}"
        )
    if k_block.dim() != 3:
        raise ValueError(f"expected (B, H, D), got {tuple(k_block.shape)}")
    B, H, D = k_block.shape
    if B != config.sub_block:
        raise ValueError(
            f"sub-block must hold {config.sub_block} tokens, got {B}"
        )
    if D != config.head_dim:
        raise ValueError(f"config head_dim={config.head_dim} but tensors have D={D}")

    R = (
        build_rotation(D, config.rotation_seed, device=k_block.device)
        if rotation is None
        else rotation.to(k_block.device)
    )
    mask = _sink_mask_for(sink_mask, B, k_block.device)

    k_rot = rotate(k_block, R)
    v_rot = rotate(v_block, R)

    k_mu = dc_subblock_mean(k_rot, mask)
    v_mu = dc_subblock_mean(v_rot, mask)
    if config.use_dc_gate:
        k_gate = dc_gate_decision(k_rot, k_mu)
        v_gate = dc_gate_decision(v_rot, v_mu)
    else:
        k_gate = torch.zeros((B, H), dtype=torch.uint8, device=k_rot.device)
        v_gate = k_gate.clone()
    k_res = k_rot - k_gate.to(torch.float32).unsqueeze(-1) * k_mu.float()
    v_res = v_rot - v_gate.to(torch.float32).unsqueeze(-1) * v_mu.float()

    k_codes, k_scale = _quantize_rows(
        k_res, config.k_bits, config.use_proj_exact, config.k_unbiased
    )
    v_codes, v_scale = _quantize_rows(
        v_res, config.v_bits, config.v_use_proj_exact, config.v_unbiased
    )

    return SubblockEncoding(
        k_codes=pack_indices(k_codes, config.k_bits),
        v_codes=pack_indices(v_codes, config.v_bits),
        k_sc=pack_scale_with_gate(k_scale, k_gate),
        v_sc=pack_scale_with_gate(v_scale, v_gate),
        k_mu=k_mu,
        v_mu=v_mu,
        length=B,
    )


def decode_subblock(
    encoded: SubblockEncoding,
    config: ManifoldKVConfig,
    rotation: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Inverse of :func:`encode_subblock` -> ``(K, V)`` each ``(B, H, D)``."""
    k_codes = unpack_indices(encoded.k_codes, config.k_bits, config.head_dim)
    v_codes = unpack_indices(encoded.v_codes, config.v_bits, config.head_dim)
    k_scale, k_gate = unpack_scale_with_gate(encoded.k_sc)
    v_scale, v_gate = unpack_scale_with_gate(encoded.v_sc)
    n = encoded.length
    if k_codes.shape[0] != n or v_codes.shape[0] != n:
        raise ValueError(
            f"sub-block holds {n} tokens but carries {k_codes.shape[0]}/"
            f"{v_codes.shape[0]} code rows"
        )
    k_rot = dequant_torch(
        k_codes, k_scale, config.k_bits, mu=encoded.k_mu, gates=k_gate
    )
    v_rot = dequant_torch(
        v_codes, v_scale, config.v_bits, mu=encoded.v_mu, gates=v_gate
    )
    R = (
        build_rotation(config.head_dim, config.rotation_seed, device=k_rot.device)
        if rotation is None
        else rotation.to(k_rot.device)
    )
    return unrotate(k_rot, R).to(out_dtype), unrotate(v_rot, R).to(out_dtype)


def encode(
    k: torch.Tensor,
    v: torch.Tensor,
    config: ManifoldKVConfig,
    rotation: Optional[torch.Tensor] = None,
    sink_mask: Optional[torch.Tensor] = None,
) -> List[SubblockEncoding]:
    """Encode a whole sequence ``(T, H, D)`` into ``T / sub_block`` sub-blocks.

    ``T`` must be a multiple of ``config.sub_block`` (64 by default); serving pads a
    partial block, and a sub-block that mixes padded zeros with real tokens would bias
    its DC mean.
    """
    if k.shape != v.shape:
        raise ValueError(f"K and V shapes differ: {tuple(k.shape)} vs {tuple(v.shape)}")
    if k.dim() != 3:
        raise ValueError(f"expected (T, H, D), got {tuple(k.shape)}")
    T, H, D = k.shape
    B = config.sub_block
    if T % B:
        raise ValueError(
            f"sequence length {T} is not a multiple of the sub-block size {B}; "
            "pad to a full sub-block (block_size) before encoding"
        )
    if D != config.head_dim:
        raise ValueError(f"config head_dim={config.head_dim} but tensors have D={D}")
    R = (
        build_rotation(D, config.rotation_seed, device=k.device)
        if rotation is None
        else rotation.to(k.device)
    )
    mask = _sink_mask_for(sink_mask, T, k.device)
    out: List[SubblockEncoding] = []
    for start in range(0, T, B):
        chunk_mask = None if mask is None else mask[start : start + B]
        out.append(
            encode_subblock(
                k[start : start + B],
                v[start : start + B],
                config,
                rotation=R,
                sink_mask=chunk_mask,
            )
        )
    return out


def decode(
    blocks: Sequence[SubblockEncoding],
    config: ManifoldKVConfig,
    rotation: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Inverse of :func:`encode` -> ``(K, V)`` each ``(T, H, D)``."""
    if not blocks:
        empty = torch.zeros((0, 0, config.head_dim), dtype=out_dtype)
        return empty, empty.clone()
    R = (
        build_rotation(
            config.head_dim,
            config.rotation_seed,
            device=blocks[0].k_codes.device,
        )
        if rotation is None
        else rotation.to(blocks[0].k_codes.device)
    )
    ks: List[torch.Tensor] = []
    vs: List[torch.Tensor] = []
    for block in blocks:
        k_b, v_b = decode_subblock(block, config, rotation=R, out_dtype=out_dtype)
        ks.append(k_b[: block.length])
        vs.append(v_b[: block.length])
    return torch.cat(ks, dim=0), torch.cat(vs, dim=0)


def subblock_to_bytes(
    encoded: SubblockEncoding, config: ManifoldKVConfig
) -> torch.Tensor:
    """Serialise one sub-block to its exact planar wire bytes, ``(H, sub_bytes)``.

    Offsets come from :func:`manifold_kv.layout.subblock_layout`, so this is the
    executable statement of the byte layout: a decoder that reads those offsets must
    agree with it byte for byte.
    """
    D = config.head_dim
    B = config.sub_block
    layout = subblock_layout(D, config, sub_blk=B)
    buf = torch.zeros(
        (encoded.num_heads, layout["total"][1]),
        dtype=torch.uint8,
        device=encoded.k_codes.device,
    )
    n = encoded.num_heads

    def flat(tensor: torch.Tensor) -> torch.Tensor:
        """(token, head, ...) -> (head, token * ...) bytes, the wire order."""
        return tensor.permute(1, 0, *range(2, tensor.dim())).reshape(n, -1)

    fields = {
        "k_codes": flat(encoded.k_codes),
        "v_codes": flat(encoded.v_codes),
        "k_sc": flat(encoded.k_sc).contiguous().view(torch.uint8).reshape(n, -1),
        "v_sc": flat(encoded.v_sc).contiguous().view(torch.uint8).reshape(n, -1),
        "k_mu": encoded.k_mu.contiguous().view(torch.uint8).reshape(n, -1),
        "v_mu": encoded.v_mu.contiguous().view(torch.uint8).reshape(n, -1),
    }
    for name, data in fields.items():
        start, end = layout[name]
        if data.shape[-1] != end - start:
            raise ValueError(
                f"{name}: field is {data.shape[-1]} B but layout reserves {end - start} B"
            )
        buf[:, start:end] = data.to(torch.uint8)
    return buf


def subblock_from_bytes(
    buf: torch.Tensor, config: ManifoldKVConfig, length: Optional[int] = None
) -> SubblockEncoding:
    """Inverse of :func:`subblock_to_bytes` for one ``(H, sub_bytes)`` buffer."""
    D = config.head_dim
    B = config.sub_block if length is None else int(length)
    layout = subblock_layout(D, config, sub_blk=B)
    if buf.shape[-1] < layout["total"][1]:
        raise ValueError(
            f"buffer has {buf.shape[-1]} B, layout needs {layout['total'][1]} B"
        )
    k_pack = (D * config.k_bits) // 8
    v_pack = (D * config.v_bits) // 8
    H = buf.shape[0]

    def cut(name: str) -> torch.Tensor:
        start, end = layout[name]
        return buf[:, start:end].contiguous()

    return SubblockEncoding(
        k_codes=cut("k_codes").reshape(H, B, k_pack).permute(1, 0, 2).contiguous(),
        v_codes=cut("v_codes").reshape(H, B, v_pack).permute(1, 0, 2).contiguous(),
        k_sc=cut("k_sc").view(torch.uint16).reshape(H, B).permute(1, 0).contiguous(),
        v_sc=cut("v_sc").view(torch.uint16).reshape(H, B).permute(1, 0).contiguous(),
        k_mu=cut("k_mu").view(torch.float16).reshape(H, D),
        v_mu=cut("v_mu").view(torch.float16).reshape(H, D),
        length=B,
    )
