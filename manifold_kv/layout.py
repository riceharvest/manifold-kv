"""ManifoldKV **v2** (B=64 sub-block) paged KV-cache layout, presets and bit-packing.

This module is the single source of truth for *where the bytes go*.  It contains no
quantiser math (that is :mod:`manifold_kv.codec`) and no GPU code (that is
:mod:`manifold_kv.kernels`).

Physical layout
===============
The vLLM KV cache is a ``uint8`` tensor of shape ``(num_blocks, block_size,
num_kv_heads, slot_size)``.  It is viewed zero-copy as ``(num_blocks * n_sub,
num_kv_heads, sub_bytes)`` with ``sub_block = 64`` (v2 always uses ``B = 64``) and
``sub_bytes = sub_block * slot_size``.  Every byte below is *per KV head*; the v2
layout is head-major and planar inside one ``(physical_sub_block, kv_head)``
buffer::

    offset 0                              field
    -------------------------------------------------------  -------------------------------
    k_codes : sub_block * (D * k_bits // 8) B    ``[sub_block, D*k_bits//8]`` uint8 code rows
    v_codes : sub_block * (D * v_bits // 8) B    ``[sub_block, D*v_bits//8]`` uint8 code rows
    k_sc    : sub_block * 2 B                    uint16 per token: bit 15 = DC gate g_t^K,
                                                 bits 0..14 = positive FP16 scale s_t^K
    v_sc    : sub_block * 2 B                    same, for V
    k_mu    : D * 2 B                            FP16 rotated sub-block DC mean mu_b^K
    v_mu    : D * 2 B                            FP16 rotated sub-block DC mean mu_b^V
    -------------------------------------------------------  -------------------------------
    total   : sub_block * (k_pack + v_pack + 4) + 4 * D bytes

Note what is *not* there, and why that is the whole point of v2:

* **No per-token mean.**  ``mu_b`` is one FP16 vector per 64-token sub-block, i.e.
  ``2*D/sub_block`` B per token per side instead of the 2 B (FP16) or 1 B (FP8) of a
  per-token mean.  At ``D=128, B=64`` that is 4 B/head/token per side.
* **No extra gate byte.**  The per-token 1-bit DC gate ``g_t`` rides in the sign bit
  of the FP16 scale, which is free because a magnitude scale is non-negative.  A
  reader that ignores bit 15 therefore sees ``|s_t|`` only and degrades gracefully.
* **No FP8 anything.**  Scales and DC means are FP16, which is what makes 5-bit
  presets feasible at all (FP8 E4M3 cannot represent the sub-0.01 scales of a
  5-bit Lloyd-Max residual).

Byte accounting (BF16 baseline is ``4 * D`` B per head per token = 512 B at D=128)::

    preset              D=128 B/head/tok   bpw     vs BF16   D=256 B/head/tok
    manifold_1b1b             44.0         1.375    11.636x         84.0
    manifold_2b1b             60.0         1.875     8.533x        116.0
    manifold_2b2b             76.0         2.375     6.737x        148.0
    manifold_3b2b             92.0         2.875     5.565x        180.0
    manifold_3b3b            108.0         3.375     4.741x        212.0
    manifold_4b2b            108.0         3.375     4.741x        212.0
    manifold_4b3b            124.0         3.875     4.129x        244.0
    manifold_4b4b            140.0         4.375     3.657x        276.0
    manifold_5b4b_fp16       156.0         4.875     3.282x        308.0
    manifold_5b5b_fp16       172.0         5.375     2.977x        340.0

``manifold_4b2b`` is the headline asymmetric preset: 4-bit Keys, 2-bit Values,
**108.0 B/head/token at D=128 = 3.375 bpw = 4.7407x** over BF16 KV.

Code packing
============
``k_codes`` / ``v_codes`` store Lloyd-Max indices (ascending codebook order,
``0 .. 2**bits - 1``) with **no wasted bits**:

* ``bits in {1, 2, 3, 4}``: contiguous LSB-first bit stream, code ``i`` occupies bits
  ``[i*bits, (i+1)*bits)`` of the row.  For 2 and 4 bits this is exactly the upstream
  nibble layout (``c0 | c1<<2 | c2<<4 | c3<<6`` and ``c0 | c1<<4``).
* ``bits == 5``: magnitude/sign split, ``mag4[D/2] | sgn1[D/8]``, where the low four
  bits of a code index are its magnitude *rank* and bit 4 is the sign
  (``c < 16`` negative, ``c >= 16`` positive).  Same byte count as the bit stream
  (``D*5/8``) but keeps 5-bit decode nibble-addressable, matching the upstream v2
  kernels.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, Optional, Tuple

import torch

__all__ = [
    "CODEC_VERSION",
    "DEFAULT_HEAD_DIM",
    "NUM_EXACT_SINKS",
    "SCALE_BYTES",
    "SUB_BLOCK",
    "ManifoldKVConfig",
    "PRESETS",
    "bytes_per_head_per_token",
    "dc_subblock_size",
    "get_preset",
    "is_symmetric",
    "pack_indices",
    "packed_bytes",
    "slot_size",
    "subblock_layout",
    "subblock_nbytes",
    "unpack_indices",
    # v1 spellings kept so older call sites keep importing; identical semantics for
    # 1..4-bit widths (see the module docstring for the 5-bit layout difference).
    "pack_codes",
    "unpack_codes",
]

CODEC_VERSION = "manifoldkv-v2"
SUB_BLOCK = 64          # v2 sub-block size: fixed, not a tuning knob
NUM_EXACT_SINKS = 4     # positions 0..3 stay exact BF16 in the serving layer
SCALE_BYTES = 2         # FP16 magnitude + 1 sign-bit DC gate
DEFAULT_HEAD_DIM = 128
SUPPORTED_BITS = (1, 2, 3, 4, 5)


@dataclass(frozen=True)
class ManifoldKVConfig:
    """One ManifoldKV v2 preset: bit widths, geometry and scale-estimator flags.

    The first three fields are positional so a preset reads like
    ``ManifoldKVConfig("manifold_4b2b", 4, 2)``.

    Attributes:
        name: preset / KV-cache dtype name, e.g. ``"manifold_4b2b"``.
        k_bits: Lloyd-Max bits per Key coordinate (1..5).
        v_bits: Lloyd-Max bits per Value coordinate (1..5); may differ from
            ``k_bits`` — that is what "asymmetric" means here.
        head_dim: attention head width ``D`` in elements.  Powers of two >= 8.
        sub_block: tokens per DC sub-block.  v2 fixes this at 64; smaller values
            only exist for unit tests with tiny blocks.
        num_exact_sinks: leading tokens kept in exact BF16 by the serving layer.
            Costs no bytes here, it is bookkeeping for the caller.
        use_dc_gate: store the 0-byte sign-bit DC gate ``g_t`` per token.
        use_proj_exact: Key scale from Prop. 1, ``s_t* = ||y||^2 / <q, y>``.
        v_use_proj_exact: Value scale from Prop. 3, ``<q, y> / ||q||^2`` (OLS).
        k_unbiased / v_unbiased: divide the OLS scale by ``1 - delta_bits`` to
            cancel Lloyd-Max MSE shrinkage.  Only consulted on the OLS branch —
            an exact projection scale needs no debiasing, so the default preset
            sets ``use_proj_exact=True`` *and* ``k_unbiased=True`` without the two
            interacting.
        rotation_seed: seed of the frozen Haar rotation; the decoder must agree.
    """

    name: str
    k_bits: int
    v_bits: int
    head_dim: int = DEFAULT_HEAD_DIM
    sub_block: int = SUB_BLOCK
    num_exact_sinks: int = NUM_EXACT_SINKS
    use_dc_gate: bool = True
    use_proj_exact: bool = True
    v_use_proj_exact: bool = False
    k_unbiased: bool = True
    v_unbiased: bool = False
    rotation_seed: int = 1337

    def __post_init__(self) -> None:
        for field_name, bits in (("k_bits", self.k_bits), ("v_bits", self.v_bits)):
            if bits not in SUPPORTED_BITS:
                raise ValueError(
                    f"{field_name}={bits} unsupported; ManifoldKV v2 supports "
                    f"{SUPPORTED_BITS}"
                )
        D = self.head_dim
        if D < 8 or (D & (D - 1)) != 0:
            raise ValueError(f"head_dim must be a power of two >= 8, got {D}")
        sb = self.sub_block
        if sb < 1 or (sb & (sb - 1)) != 0:
            raise ValueError(f"sub_block must be a power of two, got {sb}")
        if self.name != self.name.lower():
            raise ValueError(f"preset name must be lower case, got {self.name!r}")

    # ---------------------------------------------------------------- geometry
    @property
    def k_pack_bytes(self) -> int:
        """Bytes of packed Key codes per token per head."""
        return (self.head_dim * self.k_bits) // 8

    @property
    def v_pack_bytes(self) -> int:
        """Bytes of packed Value codes per token per head."""
        return (self.head_dim * self.v_bits) // 8

    @property
    def dc_bytes_per_subblock(self) -> int:
        """4 * D: FP16 mu_b for K and V, one vector each per sub-block."""
        return 4 * self.head_dim

    @property
    def scale_bytes(self) -> int:
        """2 B per side per token: FP16 magnitude + sign-bit gate."""
        return SCALE_BYTES

    @property
    def bytes_per_head_per_token(self) -> float:
        """Grown bytes per KV head per token, DC means amortised over ``sub_block``.

        At ``head_dim=128, sub_block=64`` this is 108.0 for ``manifold_4b2b``.
        """
        return float(self.bytes_per_head_per_token_at(self.head_dim, self.sub_block))

    @property
    def bits_per_weight(self) -> float:
        """Payload bits per stored KV element (K and V together)."""
        return self.bytes_per_head_per_token * 8.0 / (2.0 * self.head_dim)

    @property
    def compression_ratio(self) -> float:
        """Bytes saved vs BF16 K+V (``4 * head_dim`` B) at this geometry."""
        return (4.0 * self.head_dim) / self.bytes_per_head_per_token

    @property
    def is_symmetric(self) -> bool:
        return self.k_bits == self.v_bits

    def bytes_per_head_per_token_at(
        self, head_dim: Optional[int] = None, sub_block: Optional[int] = None
    ) -> int:
        """Integer byte count at an explicit ``(D, B)`` geometry."""
        D = self.head_dim if head_dim is None else int(head_dim)
        B = self.sub_block if sub_block is None else int(sub_block)
        if D % 8:
            raise ValueError(f"head_dim must be a multiple of 8, got {D}")
        per_token = (
            (D * self.k_bits) // 8
            + (D * self.v_bits) // 8
            + 2 * self.scale_bytes
        )
        dc_per_token = -(-(4 * D) // B)  # ceil(4D / B): FP16 K and V DC means
        return per_token + dc_per_token

    def bytes_per_head_per_token_float(
        self, head_dim: Optional[int] = None, sub_block: Optional[int] = None
    ) -> float:
        """Same as :meth:`bytes_per_head_per_token_at` without the ceil on DC bytes."""
        D = self.head_dim if head_dim is None else int(head_dim)
        B = self.sub_block if sub_block is None else int(sub_block)
        per_token = (D * self.k_bits) // 8 + (D * self.v_bits) // 8 + 2 * self.scale_bytes
        return float(per_token) + 4.0 * D / B

    def subblock_bytes(
        self, head_dim: Optional[int] = None, sub_block: Optional[int] = None
    ) -> int:
        """Total bytes of one ``(physical_sub_block, kv_head)`` buffer."""
        layout = self.subblock_layout(head_dim=head_dim, sub_block=sub_block)
        return layout["total"][1]

    def subblock_layout(
        self, head_dim: Optional[int] = None, sub_block: Optional[int] = None
    ) -> Dict[str, Tuple[int, int]]:
        """Byte ``[start, end)`` of every field inside one planar sub-block buffer."""
        D = self.head_dim if head_dim is None else int(head_dim)
        B = self.sub_block if sub_block is None else int(sub_block)
        return subblock_layout(D, self, sub_blk=B)

    def slot_size(self, block_size: int = 256, head_dim: Optional[int] = None) -> int:
        """Per-(token, head) bytes a paged cache must reserve, 4-byte aligned."""
        return slot_size(self.head_dim if head_dim is None else head_dim, self, block_size)

    def with_geometry(
        self, head_dim: Optional[int] = None, sub_block: Optional[int] = None
    ) -> "ManifoldKVConfig":
        """Return a copy pinned to a concrete ``(D, B)`` geometry."""
        upd: Dict[str, int] = {}
        if head_dim is not None:
            upd["head_dim"] = int(head_dim)
        if sub_block is not None:
            upd["sub_block"] = int(sub_block)
        return replace(self, **upd) if upd else self


#: Shipped presets.  Every name maps to a KV-cache dtype accepted by the plugin.
PRESETS: Dict[str, ManifoldKVConfig] = {
    "manifold_1b1b": ManifoldKVConfig("manifold_1b1b", 1, 1),
    "manifold_2b1b": ManifoldKVConfig("manifold_2b1b", 2, 1),
    "manifold_2b2b": ManifoldKVConfig("manifold_2b2b", 2, 2),
    "manifold_3b2b": ManifoldKVConfig("manifold_3b2b", 3, 2),
    "manifold_3b3b": ManifoldKVConfig("manifold_3b3b", 3, 3),
    "manifold_4b2b": ManifoldKVConfig("manifold_4b2b", 4, 2),
    "manifold_4b3b": ManifoldKVConfig("manifold_4b3b", 4, 3),
    "manifold_4b4b": ManifoldKVConfig("manifold_4b4b", 4, 4),
    "manifold_5b4b_fp16": ManifoldKVConfig("manifold_5b4b_fp16", 5, 4),
    "manifold_5b5b_fp16": ManifoldKVConfig("manifold_5b5b_fp16", 5, 5),
}


def get_preset(name: str) -> ManifoldKVConfig:
    """Look up a preset by KV-cache dtype name (case-insensitive)."""
    key = str(name).lower()
    try:
        return PRESETS[key]
    except KeyError:
        raise ValueError(
            f"unknown ManifoldKV dtype {name!r}; valid presets: {sorted(PRESETS)}"
        ) from None


def is_symmetric(config: "ManifoldKVConfig | str") -> bool:
    """True when K and V use the same bit width."""
    cfg = get_preset(config) if isinstance(config, str) else config
    return cfg.k_bits == cfg.v_bits


# --------------------------------------------------------------------- geometry
def dc_subblock_size(block_size: int) -> int:
    """Largest v2 DC sub-block (<= 64) that divides ``block_size``.

    64 for every production block size (64, 128, 256, ...); 32/16 only for the tiny
    blocks used in unit tests.
    """
    for sb in (64, 32, 16):
        if block_size >= sb and block_size % sb == 0:
            return sb
    return int(block_size)


def subblock_layout(
    head_dim: int, config: "ManifoldKVConfig", sub_blk: int = SUB_BLOCK
) -> Dict[str, Tuple[int, int]]:
    """Byte ``[start, end)`` offsets inside ONE planar ``(phys_sub, kv_head)`` buffer.

    Field order is code-first so that a decode kernel reads four contiguous
    ``k_codes`` rows per stride; ``k_mu``/``v_mu`` come last because they are shared
    by all 64 tokens of the sub-block.
    """
    if head_dim % 8:
        raise ValueError(f"ManifoldKV requires head_dim % 8 == 0, got {head_dim}")
    k_pack = (head_dim * config.k_bits) // 8
    v_pack = (head_dim * config.v_bits) // 8
    out: Dict[str, Tuple[int, int]] = {}
    offset = 0
    for field, size in (
        ("k_codes", sub_blk * k_pack),
        ("v_codes", sub_blk * v_pack),
        ("k_sc", sub_blk * config.scale_bytes),
        ("v_sc", sub_blk * config.scale_bytes),
        ("k_mu", 2 * head_dim),
        ("v_mu", 2 * head_dim),
    ):
        out[field] = (offset, offset + size)
        offset += size
    out["total"] = (0, offset)
    return out


def subblock_nbytes(
    head_dim: int, config: "ManifoldKVConfig", sub_blk: int = SUB_BLOCK
) -> int:
    """Bytes of one planar ``(phys_sub, kv_head)`` buffer, i.e. ``B * slot_size``."""
    return subblock_layout(head_dim, config, sub_blk=sub_blk)["total"][1]


def bytes_per_head_per_token(
    config: "ManifoldKVConfig",
    head_dim: Optional[int] = None,
    sub_block: Optional[int] = None,
) -> float:
    """Module-level form of :attr:`ManifoldKVConfig.bytes_per_head_per_token`."""
    return float(
        config.bytes_per_head_per_token_at(head_dim=head_dim, sub_block=sub_block)
    )


def slot_size(
    head_dim: int,
    config: "ManifoldKVConfig",
    block_size: int = 256,
) -> int:
    """Per-(token, head) byte reservation of a paged cache, rounded up to 4 B.

    ``block_size`` only selects the DC sub-block (``dc_subblock_size``); the v2
    layout itself is always ``B = 64`` for production block sizes.
    """
    sub_blk = dc_subblock_size(block_size)
    raw = subblock_layout(head_dim, config, sub_blk=sub_blk)["total"][1]
    per_token = -(-raw // sub_blk)
    return ((per_token + 3) // 4) * 4


# ------------------------------------------------------------------- bit packing
def packed_bytes(count: int, bits: int) -> int:
    """Byte length of ``count`` codes at ``bits`` each (``ceil(count*bits/8)``)."""
    return -(-(int(count) * int(bits)) // 8)


def _check_bits(bits: int) -> int:
    bits = int(bits)
    if bits not in SUPPORTED_BITS:
        raise ValueError(f"unsupported bit width {bits}; expected {SUPPORTED_BITS}")
    return bits


def _mag_sign_split(bits: int, count: int) -> Tuple[int, int]:
    """(magnitude nibble bytes, sign bit bytes) of the 5-bit split layout."""
    if bits != 5:
        return 0, 0
    if count % 8:
        raise ValueError(
            f"5-bit magnitude/sign packing needs count % 8 == 0, got {count}"
        )
    return count // 2, count // 8


def pack_indices(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Bit-pack integer codes ``[..., count]`` into ``[..., count*bits//8]`` uint8.

    No wasted bits, no padding bits for any ``count`` that is a multiple of 8 (which
    every ``head_dim`` here is).  Layout as documented in the module docstring:
    LSB-first contiguous for 1..4 bits, magnitude/sign split for 5 bits.

    Args:
        codes: integer tensor, values in ``0 .. 2**bits - 1``, last dim = ``count``.
        bits: 1..5.

    Returns:
        ``uint8`` tensor of shape ``codes.shape[:-1] + (packed_bytes(count, bits),)``.
    """
    bits = _check_bits(bits)
    if codes.shape[-1] == 0:
        return torch.zeros(
            (*codes.shape[:-1], 0), dtype=torch.uint8, device=codes.device
        )
    count = int(codes.shape[-1])
    if bits == 5 and count % 8:
        raise ValueError(
            f"5-bit magnitude/sign packing needs count % 8 == 0, got {count}"
        )
    mask = (1 << bits) - 1
    c = codes.to(torch.int64) & mask
    if bits == 5:
        # code index is ascending: c < 16 negative, c >= 16 positive. Re-express as
        # (rank, sign) so the sign nibble is byte-addressable.
        is_neg = c < 16
        mag = torch.where(is_neg, 15 - c, c - 16).to(torch.int64)
        mag_pairs = mag.reshape(*mag.shape[:-1], count // 2, 2)
        mag4 = (mag_pairs[..., 0] | (mag_pairs[..., 1] << 4)).to(torch.uint8)
        sign_groups = is_neg.to(torch.int64).reshape(*is_neg.shape[:-1], count // 8, 8)
        sgn1 = torch.zeros(
            (*sign_groups.shape[:-1],), dtype=torch.int64, device=codes.device
        )
        for i in range(8):
            sgn1 = sgn1 | (sign_groups[..., i] << i)
        return torch.cat([mag4, sgn1.to(torch.uint8)], dim=-1).contiguous()

    nbytes = packed_bytes(count, bits)
    out = torch.zeros((*c.shape[:-1], nbytes), dtype=torch.int64, device=codes.device)
    if out.numel() == 0:
        return out.to(torch.uint8)
    flat = out.reshape(-1, nbytes)  # view: in-place index_add_ writes through
    bit_pos = torch.arange(count, device=codes.device, dtype=torch.int64) * bits
    for j in range(bits):
        global_bit = bit_pos + j
        byte_idx = global_bit // 8
        value = ((c >> j) & 1).reshape(-1, count) << (global_bit % 8)
        flat.index_add_(1, byte_idx, value)
    return out.to(torch.uint8).contiguous()


def unpack_indices(
    packed: torch.Tensor, bits: int, count: Optional[int] = None
) -> torch.Tensor:
    """Inverse of :func:`pack_indices` -> ``[..., count]`` int64 codes.

    Args:
        packed: ``uint8`` tensor, last dim = ``count * bits // 8``.
        bits: 1..5.
        count: number of codes; defaults to ``packed.shape[-1] * 8 // bits``.
    """
    bits = _check_bits(bits)
    count = (int(packed.shape[-1]) * 8) // bits if count is None else int(count)
    if count == 0:
        return torch.zeros(
            (*packed.shape[:-1], 0), dtype=torch.int64, device=packed.device
        )
    p = packed.to(torch.int64)
    if bits == 5:
        mag_n, sgn_n = _mag_sign_split(bits, count)
        if p.shape[-1] < mag_n + sgn_n:
            raise ValueError(
                f"5-bit split needs {mag_n + sgn_n} bytes for {count} codes, "
                f"got {p.shape[-1]}"
            )
        mag4 = p[..., :mag_n]
        sgn1 = p[..., mag_n : mag_n + sgn_n]
        pairs = torch.stack((mag4 & 0x0F, (mag4 >> 4) & 0x0F), dim=-1)
        mag = pairs.reshape(*mag4.shape[:-1], count)
        sign_groups = torch.stack([(sgn1 >> i) & 1 for i in range(8)], dim=-1)
        is_neg = sign_groups.reshape(*sgn1.shape[:-1], count).to(torch.bool)
        return torch.where(is_neg, 15 - mag, 16 + mag)

    nbytes = packed_bytes(count, bits)
    if p.shape[-1] < nbytes:
        raise ValueError(
            f"{bits}-bit stream needs {nbytes} bytes for {count} codes, "
            f"got {p.shape[-1]}"
        )
    bit_pos = torch.arange(count, device=p.device, dtype=torch.int64) * bits
    out = torch.zeros((*p.shape[:-1], count), dtype=torch.int64, device=p.device)
    for j in range(bits):
        global_bit = bit_pos + j
        byte_idx = global_bit // 8
        shift = global_bit % 8
        gathered = p.index_select(-1, byte_idx.clamp_(max=p.shape[-1] - 1))
        out = out | (((gathered >> shift) & 1) << j)
    return out


# v1 spellings, same semantics for 1..4-bit widths; `unpack_codes` keeps the old
# (buf, bits, head_dim) argument order.
pack_codes = pack_indices


def unpack_codes(buf: torch.Tensor, bits: int, head_dim: int = DEFAULT_HEAD_DIM) -> torch.Tensor:
    """Deprecated alias of :func:`unpack_indices` with the v1 argument order."""
    return unpack_indices(buf, bits, count=int(head_dim))
