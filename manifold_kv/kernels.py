"""ManifoldKV **v2** portable Triton decode kernels + pure-PyTorch reference paths.

This module ports the *existing* portable Triton v2 ManifoldKV decode from
``mkv_superopt/vllm_pr_portable_v2.py`` (plus the 4+1-bit-sliced 5-bit unpack from
``baselines/vllm_pr/{format,triton_decode}.py``) into a clean, importable library
module.  Nothing here is a new kernel design: no PTX, no ``mma``/``wgmma``, no
``cp.async`` and no SMEM micro-optimisation.  The three portable mechanisms that were
measured on the RTX 3060 are kept verbatim:

1. **Exact-GQA zero-padding** -- one program owns ``GPB`` query heads of a single KV
   head and reduces with register-wide ``tl.sum`` over the head dimension, so no
   ``BLOCK_M=16`` ``tl.dot`` dead rows are ever paid for;
2. **Zero-LUT algebraic 2-bit Lloyd-Max reconstruction** (``_deq_2b_alg_f32``);
3. **Pre-scaled Q * (scale * log2 e)** with native ``tl.math.exp2`` split-K
   FlashDecoding, a 2D-vectorised split combine and a fused ``out_rot @ R_v.T``
   unrotation.

What *is* new is only generality: the record geometry (``k_bits``/``v_bits``/
``head_dim``/``sub_blk``) and the GQA group size are compile-time parameters, so the
same kernel serves ``manifold_2b2b``, ``manifold_4b2b`` (asymmetric K/V),
``manifold_4b4b`` and the 5-bit presets.

v2 wire format (one planar ``(phys_sub, kv_head)`` record)
----------------------------------------------------------
Byte offsets, in order -- ``sub_blk`` = 64 tokens per sub-block, ``D`` = head_dim::

    k_codes   sub_blk * D * k_bits // 8 B   contiguous [sub_blk, D*k_bits/8]
    v_codes   sub_blk * D * v_bits // 8 B   contiguous [sub_blk, D*v_bits/8]
    k_sc      sub_blk * 2 B  uint16: bit 15 = 0-byte DC gate g_t^K, bits 0..14 = +FP16 scale
    v_sc      sub_blk * 2 B  uint16: bit 15 = 0-byte DC gate g_t^V, bits 0..14 = +FP16 scale
    k_mu      2 * D B        FP16 rotated sub-block DC mean  mu_{b,rot}^K
    v_mu      2 * D B        FP16 rotated sub-block DC mean  mu_{b,rot}^V

so ``manifold_4b2b`` costs ``64 + 32 + 2 + 2 + 8 = 108`` bytes per head per token at
``D=128`` (3.375 bpw, 4.7407x vs 512 B BF16) -- that asymmetry is the point of the
kernel parameterisation here: the K lane reads 4-bit codes, the V lane reads 2-bit
codes, and both share the same FP16-DC + bit-15-gate unpack.

Code bit-packing
----------------
``k_bits``/``v_bits`` in ``{1, 2, 4}`` are byte-aligned (``8 // bits`` codes per byte,
LSB first) and are bit-identical to the upstream ``pack_bits`` helpers.  Other widths
(``3``, ``5``, ``6``, ``7``) use one of two layouts:

* ``"bitstream"`` -- a contiguous little-endian bit stream along the head dimension,
  ``d`` occupying bits ``[d*bits, (d+1)*bits)`` of the token row; no wasted bits.
* ``"sliced5"`` -- the **shipped** 5-bit layout: ``D/2`` bytes of 4-bit magnitudes
  followed by ``D/8`` bytes of sign bits (the ``4+1`` bit-sliced form of
  ``format.pack_bits(codes, 5)``), decoded as ``code = 15 - mag`` when the sign bit is
  set else ``16 + mag`` so that it indexes the symmetric 32-entry Lloyd-Max table
  directly.

``pack_mode="auto"`` (the default) picks ``"sliced5"`` for 5-bit -- the shipped
layout of ``reference.py``, ``baselines/vllm_pr/format.py`` and
``manifold_kv.layout.pack_indices`` -- and ``"bitstream"`` otherwise, which is
byte-identical to ``layout.pack_indices`` for 1..4 bits.  ``tests/test_triton_parity.py``
cross-checks both against ``layout.pack_indices`` whenever that module is importable,
and ``record_layout`` raises if ``layout.subblock_layout`` ever reports different
offsets, so this module cannot drift from the format authority.

The Lloyd-Max table is FP32 by default (``codec.lloyd_max_codebook`` is FP32), which
makes the LUT path exactly equal to the zero-LUT algebraic 2-bit path; pass
``dtype=torch.float16`` for the upstream prototype's half-precision table.

Everything degrades gracefully: with no GPU and no Triton the module imports fine,
``HAVE_TRITON`` is ``False`` and every kernel entry point falls back to the
pure-PyTorch reference in this file.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import torch

try:  # pragma: no cover - exercised by the import-without-triton test
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except Exception:  # ImportError, or a triton build that cannot find a driver
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAVE_TRITON = False

# The v2 format authority lives in ``manifold_kv.layout`` / ``manifold_kv.codec``
# (owned by another worker).  Import them when present so codebooks, scale/gate
# packing and the record layout have exactly one definition, but never require them:
# this module must import and fall back cleanly on its own.
try:  # pragma: no cover - depends on sibling modules existing
    from . import codec as _codec
except Exception:  # pragma: no cover
    _codec = None  # type: ignore[assignment]
try:  # pragma: no cover
    from . import layout as _layout
except Exception:  # pragma: no cover
    _layout = None  # type: ignore[assignment]

LOG2E = 1.4426950408889634

#: Bytes of one FP16 per-token scale (the sign bit doubles as the DC gate).
SCALE_BYTES = 2
#: Bytes of one FP16 per-head DC mean element.
MU_BYTES = 2
#: Number of unpack lanes the decode kernel splits the head dimension into.  Fixed at
#: 4 so that K and V share one accumulator geometry regardless of bit width.
LANES = 4

__all__ = [
    "HAVE_TRITON",
    "LOG2E",
    "LANES",
    "RecordSpec",
    "record_layout",
    "unpack_scale_gate_torch",
    "default_codebook",
    "unpack_codes_torch",
    "unpack_subblock_codes_torch",
    "dequant_subblocks_torch",
    "decode_manifold_v2",
    "decode_manifold_v2_torch",
    "scatter_exact_tokens",
    "scatter_exact_tokens_torch",
    "apply_rope_single_head",
    "decode_manifold_torch",
    "triton_unpack_2bit",
    "triton_unpack_5bit",
]

# --------------------------------------------------------------------------------------
# Record geometry
# --------------------------------------------------------------------------------------


def _default_pack_mode(bits: int) -> str:
    return "sliced5" if bits == 5 else "bitstream"


@dataclass(frozen=True)
class RecordSpec:
    """Compile-time geometry of a v2 sub-block record.

    A record is one planar ``(phys_sub, kv_head)`` slab: ``sub_blk`` tokens of packed
    K codes, packed V codes, ``uint16`` scale+gate words each, then the two FP16
    per-head DC means.  ``block_size`` is the vLLM paged block size (tokens per
    physical block); ``sub_blk`` must divide it.
    """

    head_dim: int = 128
    k_bits: int = 2
    v_bits: int = 2
    sub_blk: int = 64
    block_size: int = 64
    k_pack: str = "auto"
    v_pack: str = "auto"

    # -- derived geometry -------------------------------------------------------------
    @property
    def k_row_bytes(self) -> int:
        return self.head_dim * self.k_bits // 8

    @property
    def v_row_bytes(self) -> int:
        return self.head_dim * self.v_bits // 8

    @property
    def n_sub(self) -> int:
        if self.block_size % self.sub_blk:
            raise ValueError(
                f"sub_blk={self.sub_blk} must divide block_size={self.block_size}"
            )
        return self.block_size // self.sub_blk

    @property
    def k_mode(self) -> str:
        return _default_pack_mode(self.k_bits) if self.k_pack == "auto" else self.k_pack

    @property
    def v_mode(self) -> str:
        return _default_pack_mode(self.v_bits) if self.v_pack == "auto" else self.v_pack

    @property
    def record_bytes(self) -> int:
        """Bytes of one ``(phys_sub, kv_head)`` record (codes + scales + DC means)."""
        return (
            self.sub_blk * self.k_row_bytes
            + self.sub_blk * self.v_row_bytes
            + 2 * self.sub_blk * SCALE_BYTES
            + 2 * self.head_dim * MU_BYTES
        )

    @property
    def bytes_per_head_per_token(self) -> float:
        """Amortised record cost of one token of one head."""
        return self.record_bytes / self.sub_blk

    # -- construction -----------------------------------------------------------------
    def validate(self) -> "RecordSpec":
        D = self.head_dim
        if D % 8:
            raise ValueError(f"head_dim must be a multiple of 8, got {D}")
        if D % LANES:
            raise ValueError(f"head_dim must be a multiple of {LANES}, got {D}")
        if D & (D - 1):
            raise ValueError(
                f"head_dim must be a power of two (tl.arange over D/{LANES} lanes), got {D}"
            )
        for bits in (self.k_bits, self.v_bits):
            if not 1 <= bits <= 8:
                raise ValueError(f"bit width must be in 1..8, got {bits}")
        if self.sub_blk % 8:
            raise ValueError(f"sub_blk must be a multiple of 8, got {self.sub_blk}")
        return self

    @classmethod
    def from_config(cls, cfg: object = None, **overrides) -> "RecordSpec":
        """Build a spec from a preset/ManifoldKVConfig object (duck-typed) or defaults.

        ``cfg`` may be a :class:`RecordSpec`, a ``manifold_kv.layout.ManifoldKVConfig``
        (anything exposing ``k_bits``/``v_bits`` and optionally ``head_dim``,
        ``block_size``/``sub_blk``), or a preset name such as ``"manifold_4b2b"``.
        """
        if isinstance(cfg, RecordSpec):
            base: Dict[str, object] = {
                f: getattr(cfg, f)
                for f in ("head_dim", "k_bits", "v_bits", "sub_blk", "block_size", "k_pack", "v_pack")
            }
        elif isinstance(cfg, str):
            base = cls._preset_kwargs(cfg)
        elif cfg is None:
            base = {}
        else:
            base = {}
            for name, attr in (
                ("k_bits", "k_bits"),
                ("v_bits", "v_bits"),
                ("head_dim", "head_dim"),
                ("sub_blk", "sub_blk"),
                ("sub_blk", "sub_block"),  # manifold_kv.layout.ManifoldKVConfig
                ("block_size", "block_size"),
            ):
                if hasattr(cfg, attr) and name not in base:
                    base[name] = getattr(cfg, attr)
            if "block_size" in base and "sub_blk" not in base:
                base["sub_blk"] = min(64, int(base["block_size"]))
            for name in ("k_pack", "v_pack"):
                if hasattr(cfg, name):
                    base[name] = getattr(cfg, name)
            if not base:
                raise TypeError(
                    "RecordSpec.from_config() needs a RecordSpec, a preset name or a "
                    f"config exposing k_bits/v_bits; got {type(cfg).__name__}"
                )
        base.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**base).validate()  # type: ignore[arg-type]

    @staticmethod
    def _preset_kwargs(name: str) -> Dict[str, object]:
        """Parse ``manifold_<k>b<v>b[_fp16]`` names without importing the presets."""
        key = name.strip().lower()
        if key.startswith("manifold_"):
            key = key[len("manifold_") :]
        key = key.split("_")[0]
        try:
            k_str, v_str = key.split("b")[:2]
            return {"k_bits": int(k_str), "v_bits": int(v_str.rstrip("b"))}
        except Exception as exc:  # pragma: no cover - defensive
            raise ValueError(f"cannot parse preset name {name!r}") from exc


def _local_layout(spec: RecordSpec) -> Dict[str, Tuple[int, int]]:
    """Compute the ``{field: (start, end)}`` offsets without any cross-check."""
    o = 0
    out: Dict[str, Tuple[int, int]] = {}
    sizes = (
        ("k_codes", spec.sub_blk * spec.k_row_bytes),
        ("v_codes", spec.sub_blk * spec.v_row_bytes),
        ("k_sc", spec.sub_blk * SCALE_BYTES),
        ("v_sc", spec.sub_blk * SCALE_BYTES),
        ("k_mu", spec.head_dim * MU_BYTES),
        ("v_mu", spec.head_dim * MU_BYTES),
    )
    for name, size in sizes:
        out[name] = (o, o + size)
        o += size
    return out


def record_layout(spec: RecordSpec) -> Dict[str, Tuple[int, int]]:
    """``{field: (start, end)}`` byte offsets inside one planar v2 record.

    Mirrors ``format.subblock_layout`` exactly; when ``manifold_kv.layout`` exposes its
    own ``subblock_layout`` the two are cross-checked so the package can never drift
    from the format authority.
    """
    spec.validate()
    out = _local_layout(spec)
    note = _crosscheck_layout(spec, out)
    if note is not None:
        raise ValueError(f"ManifoldKV record layout drift: {note}")
    return out


def _crosscheck_layout(spec: RecordSpec, ours: Optional[Dict[str, Tuple[int, int]]] = None) -> Optional[str]:
    """Return a human-readable mismatch note if ``manifold_kv.layout`` disagrees, else None.

    Keeps this module and the format authority (``layout.subblock_layout``) from
    drifting apart without importing it as a hard dependency.
    """
    mod = _layout
    fn = getattr(mod, "subblock_layout", None) if mod is not None else None
    if fn is None:
        return None
    if ours is None:
        ours = {k: v for k, v in _local_layout(spec).items()}
    else:
        ours = dict(ours)
    for call in (
        lambda: fn(spec.head_dim, spec, sub_blk=spec.sub_blk),
        lambda: fn(spec.head_dim, k_bits=spec.k_bits, v_bits=spec.v_bits, sub_blk=spec.sub_blk),
        lambda: fn(spec),
    ):
        try:
            theirs = call()
        except Exception:
            continue
        if dict(theirs) != ours:
            return f"layout mismatch: manifest={ours} authority={dict(theirs)}"
        return None
    return None


# --------------------------------------------------------------------------------------
# Codebooks, scale+gate words (pure PyTorch)
# --------------------------------------------------------------------------------------

#: Exact symmetric N(0, 1) Lloyd-Max centroids, identical to the format authority.
_FALLBACK_CENTROIDS: Dict[int, Tuple[float, ...]] = {
    2: (-1.5104176, -0.4527800, 0.4527800, 1.5104176),
    4: (
        -2.7325926, -2.0690169, -1.6180494, -1.2561598,
        -0.9423438, -0.6567580, -0.3880492, -0.1283978,
        0.1283978, 0.3880492, 0.6567580, 0.9423438,
        1.2561598, 1.6180494, 2.0690169, 2.7325926,
    ),
    5: (
        -3.2607325, -2.6911196, -2.3177394, -2.0287284, -1.7872332, -1.5762281,
        -1.3863403, -1.2118044, -1.0487833, -0.8945651, -0.7471357, -0.6049336,
        -0.4666995, -0.3313783, -0.1980518, -0.0658897,
        0.0658897, 0.1980518, 0.3313783, 0.4666995, 0.6049336, 0.7471357,
        0.8945651, 1.0487833, 1.2118044, 1.3863403, 1.5762281, 1.7872332,
        2.0287284, 2.3177394, 2.6911196, 3.2607325,
    ),
}


def lloyd_max_centroids(bits: int) -> Tuple[float, ...]:
    """Centroids for ``bits`` (2/4/5 shipped) as an ascending symmetric tuple."""
    if bits in _FALLBACK_CENTROIDS:
        return _FALLBACK_CENTROIDS[bits]
    # 3-bit (and any other width) has no shipped table; use optimal Gaussian
    # Lloyd-Max by fixed-point iteration so the codec's table can replace it.
    return _gaussian_lloyd_max(bits)


def _gaussian_lloyd_max(bits: int, iters: int = 200) -> Tuple[float, ...]:
    """Unit-Gaussian Lloyd-Max centroids by fixed-point iteration (fallback only)."""
    n = 1 << bits
    pdf = lambda x: math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)  # noqa: E731
    cdf = lambda x: 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))  # noqa: E731
    c = [(-4.0 + 8.0 * (i + 0.5) / n) for i in range(n)]
    for _ in range(iters):
        thr = [0.5 * (c[i] + c[i + 1]) for i in range(n - 1)]
        edges = [-math.inf] + thr + [math.inf]
        new = list(c)
        for i in range(n):
            a, b = edges[i], edges[i + 1]
            denom = cdf(b) - cdf(a)
            num = pdf(a) - pdf(b)
            new[i] = num / denom if denom > 1e-12 else 0.5 * (a + b)
        if max(abs(x - y) for x, y in zip(new, c)) < 1e-12:
            c = new
            break
        c = new
    return tuple(c)


def default_codebook(
    bits: int,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Lloyd-Max lookup table ``[2**bits]`` for the v2 decode kernels.

    Prefers ``manifold_kv.codec.lloyd_max_codebook`` so the package has a single
    source of truth for the centroids, and defaults to **float32** because the
    authority's table is float32 (``1.51041761``/``0.45278003`` for 2-bit).  A float32
    table makes the LUT path exactly equal to the zero-LUT algebraic 2-bit path
    (``_deq_2b_alg_f32``); pass ``dtype=torch.float16`` to reproduce the upstream
    prototype's half-precision LUT instead.
    """
    getter = getattr(_codec, "lloyd_max_codebook", None) if _codec is not None else None
    if callable(getter):
        try:
            cb = getter(bits, torch.device(device))
        except TypeError:
            cb = getter(bits)
        except Exception:
            cb = None
        if cb is not None:
            cb = cb[0] if isinstance(cb, (tuple, list)) else cb
            return cb.to(device=device, dtype=dtype).contiguous().reshape(-1)
    table = getattr(_codec, "LLOYD_MAX_CENTROIDS", None) if _codec is not None else None
    if isinstance(table, dict) and bits in table:
        return torch.tensor(table[bits], device=device, dtype=dtype).contiguous()
    return torch.tensor(lloyd_max_centroids(bits), device=device, dtype=dtype).contiguous()


def unpack_scale_gate_torch(u16: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """``uint16`` scale+gate word -> ``(positive FP32 scale, 0/1 gate)``.

    Bit 15 carries the 0-byte DC gate ``g_t``; bits 0..14 are the positive FP16
    magnitude of the per-token scale.
    """
    u = u16.to(torch.int32)
    gate = ((u >> 15) & 1).to(torch.float32)
    scale = (u & 0x7FFF).to(torch.int16).view(torch.float16).to(torch.float32)
    return scale, gate


def pack_scale_gate_torch(scale: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`unpack_scale_gate_torch` (test/round-trip helper)."""
    mag = scale.abs().clamp(0.0, 65504.0).to(torch.float16).view(torch.int16).to(torch.int32)
    packed = (mag & 0x7FFF) | (gate.to(torch.int32) << 15)
    return packed.to(torch.int16).view(torch.uint16)


# --------------------------------------------------------------------------------------
# Pure-PyTorch unpack / dequant reference
# --------------------------------------------------------------------------------------


def _resolve_mode(bits: int, mode: str) -> str:
    mode = _default_pack_mode(bits) if mode in (None, "auto") else mode
    if mode not in ("bitstream", "sliced5"):
        raise ValueError(f"unknown pack mode {mode!r}")
    if mode == "sliced5" and bits != 5:
        raise ValueError(f"pack mode 'sliced5' is 5-bit only, got bits={bits}")
    return mode


def unpack_codes_torch(
    packed: torch.Tensor, bits: int, head_dim: int, pack_mode: str = "auto"
) -> torch.Tensor:
    """Unpack ``[..., head_dim * bits // 8]`` uint8 rows into ``[..., head_dim]`` codes.

    Pure PyTorch reference for the bit extraction the decode kernel performs; see the
    module docstring for the two supported layouts.
    """
    mode = _resolve_mode(bits, pack_mode)
    row_bytes = head_dim * bits // 8
    p = packed if packed.dtype == torch.uint8 else packed.to(torch.uint8)
    p = p.contiguous()
    if p.shape[-1] != row_bytes:
        raise ValueError(f"expected {row_bytes} packed bytes per row, got {p.shape[-1]}")
    d = torch.arange(head_dim, device=p.device, dtype=torch.int64)
    if mode == "sliced5":
        half = head_dim // 2
        mag4 = p[..., :half]
        sgn1 = p[..., half : half + head_dim // 8]
        mag = (mag4[..., d // 2].to(torch.int32) >> ((d % 2) * 4)) & 0xF
        sign = (sgn1[..., d // 8].to(torch.int32) >> (d % 8)) & 1
        return torch.where(sign != 0, 15 - mag, 16 + mag).to(torch.int64)
    bit = d * bits
    byte = bit // 8
    shift = bit % 8
    lo = p[..., byte].to(torch.int32)
    hi = p[..., torch.clamp_max(byte + 1, row_bytes - 1)].to(torch.int32)
    code = ((lo | (hi << 8)) >> shift) & ((1 << bits) - 1)
    return code.to(torch.int64)


def _slice_bytes(block: torch.Tensor, span: Tuple[int, int], shape: Sequence[int]) -> torch.Tensor:
    """Contiguous ``[start:end)`` byte slice of the last axis, reshaped."""
    out = block[..., span[0] : span[1]].contiguous()
    return out.reshape(*shape)


def unpack_subblock_codes_torch(
    kv_sub: torch.Tensor, spec: RecordSpec
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split v2 records into ``(k_codes, v_codes, k_scale, k_gate, v_scale, v_gate)``.

    ``kv_sub`` is ``[..., n_heads, record_bytes]`` uint8.  Returned code tensors are
    ``[..., n_heads, sub_blk, head_dim]`` ``int64``; scales/gates are
    ``[..., n_heads, sub_blk]``.
    """
    spec = spec.validate()
    if kv_sub.dtype != torch.uint8:
        kv_sub = kv_sub.view(torch.uint8) if kv_sub.element_size() == 1 else kv_sub.to(torch.uint8)
    kv_sub = kv_sub.contiguous()
    if kv_sub.shape[-1] != spec.record_bytes:
        raise ValueError(
            f"record must be {spec.record_bytes} B for {spec}, got {kv_sub.shape[-1]}"
        )
    lead = kv_sub.shape[:-1]
    H = lead[-1] if len(lead) else 1
    off = record_layout(spec)
    k_codes = unpack_codes_torch(
        _slice_bytes(kv_sub, off["k_codes"], (*lead[:-1], H, spec.sub_blk, spec.k_row_bytes)),
        spec.k_bits,
        spec.head_dim,
        spec.k_mode,
    )
    v_codes = unpack_codes_torch(
        _slice_bytes(kv_sub, off["v_codes"], (*lead[:-1], H, spec.sub_blk, spec.v_row_bytes)),
        spec.v_bits,
        spec.head_dim,
        spec.v_mode,
    )
    k_sc, k_gate = unpack_scale_gate_torch(
        _slice_bytes(kv_sub, off["k_sc"], (*lead[:-1], H, spec.sub_blk, SCALE_BYTES)).view(torch.uint16)
        .reshape(*lead[:-1], H, spec.sub_blk)
    )
    v_sc, v_gate = unpack_scale_gate_torch(
        _slice_bytes(kv_sub, off["v_sc"], (*lead[:-1], H, spec.sub_blk, SCALE_BYTES)).view(torch.uint16)
        .reshape(*lead[:-1], H, spec.sub_blk)
    )
    return k_codes, v_codes, k_sc, k_gate, v_sc, v_gate


#: Exact fp32 centroids used by the zero-LUT algebraic 2-bit path (``_deq_2b_alg_f32``).
ALG_2B_MAG_INNER = 0.45278003
ALG_2B_MAG_OUTER = 1.51041761


def _deq_2b_alg_torch(codes: torch.Tensor) -> torch.Tensor:
    """PyTorch twin of the kernel's zero-LUT 2-bit Lloyd-Max reconstruction."""
    c = codes.to(torch.int64)
    is_inner = ((c ^ (c >> 1)) & 1) != 0
    mag = torch.where(is_inner, ALG_2B_MAG_INNER, ALG_2B_MAG_OUTER)
    return torch.where((c & 2) != 0, mag, -mag).float()


def dequant_subblocks_torch(
    kv_sub: torch.Tensor,
    spec: RecordSpec,
    codebooks: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    alg_2b: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dequantise v2 records to ``(k, v)`` in rotated space, ``[..., n_heads, sub_blk, D]``.

    Applies the FP16 sub-block DC mean only where the bit-15 gate is set, exactly as
    the decode kernel does, and returns FP32.  With ``alg_2b=True`` a 2-bit K or V
    plane is reconstructed with the same exact fp32 centroid constants as the kernel's
    zero-LUT path (``_deq_2b_alg_f32``) instead of the lookup table.
    """
    spec = spec.validate()
    cbk, cbv = codebooks if codebooks is not None else (None, None)
    device = kv_sub.device
    if cbk is None:
        cbk = default_codebook(spec.k_bits, device)
    if cbv is None:
        cbv = default_codebook(spec.v_bits, device)
    off = record_layout(spec)
    lead = kv_sub.shape[:-1]
    H = lead[-1]
    k_codes, v_codes, k_sc, k_gate, v_sc, v_gate = unpack_subblock_codes_torch(kv_sub, spec)
    k_mu = _slice_bytes(
        kv_sub, off["k_mu"], (*lead[:-1], H, spec.head_dim, MU_BYTES)
    ).view(torch.float16).reshape(*lead[:-1], H, spec.head_dim).float()
    v_mu = _slice_bytes(
        kv_sub, off["v_mu"], (*lead[:-1], H, spec.head_dim, MU_BYTES)
    ).view(torch.float16).reshape(*lead[:-1], H, spec.head_dim).float()
    kv_codes = _deq_2b_alg_torch(k_codes) if (alg_2b and spec.k_bits == 2) else cbk.float()[k_codes]
    vv_codes = _deq_2b_alg_torch(v_codes) if (alg_2b and spec.v_bits == 2) else cbv.float()[v_codes]
    k = kv_codes * k_sc.unsqueeze(-1) + k_gate.unsqueeze(-1) * k_mu.unsqueeze(-2)
    v = vv_codes * v_sc.unsqueeze(-1) + v_gate.unsqueeze(-1) * v_mu.unsqueeze(-2)
    return k, v


# --------------------------------------------------------------------------------------
# Pure-PyTorch decode reference / fallback
# --------------------------------------------------------------------------------------


def _gqa_group(Hq: int, Hkv: int) -> int:
    if Hkv <= 0 or Hq % Hkv:
        raise ValueError(f"Hq={Hq} must be a multiple of Hkv={Hkv}")
    return Hq // Hkv


def _subs_to_tokens(per_sub: torch.Tensor) -> torch.Tensor:
    """``[..., n_heads, sub_blk, D]`` sub-block slab -> ``[T, n_heads, D]`` tokens.

    Sub-blocks inside one physical block are token-contiguous, so the token order is
    sub-major then in-sub-block index.
    """
    Hkv, sub_blk, D = per_sub.shape[-3], per_sub.shape[-2], per_sub.shape[-1]
    x = per_sub.reshape(-1, Hkv, sub_blk, D)
    return x.permute(0, 2, 1, 3).reshape(-1, Hkv, D)


def _tokens_from_blocks(
    per_sub: torch.Tensor, block_table: torch.Tensor, seq_len: int, spec: RecordSpec
) -> torch.Tensor:
    """Gather ``[T, H, D]`` dequantised tokens for one sequence from its block table.

    ``per_sub`` is the ``[nsub_total, n_heads, sub_blk, D]`` dequantised record slab.
    """
    n_blocks = (seq_len + spec.block_size - 1) // spec.block_size
    phys = block_table[:n_blocks].to(torch.int64)
    subs = (phys[:, None] * spec.n_sub + torch.arange(spec.n_sub, device=phys.device)).reshape(-1)
    gathered = per_sub.index_select(0, subs)
    toks = _subs_to_tokens(gathered)
    return toks[:seq_len]


def decode_manifold_v2_torch(
    q_rot: torch.Tensor,
    kv_sub: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    spec: Optional[RecordSpec] = None,
    *,
    codebooks: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    rv_t: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    out_dtype: Optional[torch.dtype] = torch.bfloat16,
    alg_2b: bool = False,
) -> torch.Tensor:
    """Pure-PyTorch reference for :func:`decode_manifold_v2` (no Triton, any device).

    ``q_rot`` is ``[B, Hq, D]`` (already RoPE'd and in the rotated basis, pre-scaled by
    ``1/sqrt(D)`` unless ``scale`` is given); ``kv_sub`` is
    ``[num_blocks * n_sub, Hkv, record_bytes]`` uint8, the vLLM zero-copy view of the
    paged cache.  Returns ``[B, Hq, D]`` in ``out_dtype``.
    """
    spec = RecordSpec.from_config(spec)
    if q_rot.dim() == 4:
        if q_rot.shape[1] != 1:
            raise ValueError("q_rot must be [B, Hq, D] or [B, 1, Hq, D]")
        q_rot = q_rot[:, 0]
    B, Hq, D = q_rot.shape
    if D != spec.head_dim:
        raise ValueError(f"q_rot head_dim={D} does not match spec {spec.head_dim}")
    Hkv = kv_sub.shape[-2]
    g = _gqa_group(Hq, Hkv)
    sc = (1.0 / math.sqrt(D)) if scale is None else float(scale)
    # The kernel has one ALG_2B switch covering both planes, so it only fires when K
    # and V are both 2-bit; mirror that here so the two paths stay comparable.
    alg = bool(alg_2b) and spec.k_bits == 2 and spec.v_bits == 2
    k_all, v_all = dequant_subblocks_torch(kv_sub, spec, codebooks, alg_2b=alg)
    sub_blk = k_all.shape[-2]
    k_all = k_all.reshape(-1, Hkv, sub_blk, D)  # [nsub_total, Hkv, sub_blk, D]
    v_all = v_all.reshape(-1, Hkv, sub_blk, D)
    qf = q_rot.float().reshape(B, Hkv, g, D)
    outs = []
    for b in range(B):
        L = int(seq_lens.reshape(-1)[b].item())
        if L == 0:
            outs.append(torch.zeros(Hq, D, device=q_rot.device, dtype=torch.float32))
            continue
        k = _tokens_from_blocks(k_all, block_table[b], L, spec)
        v = _tokens_from_blocks(v_all, block_table[b], L, spec)
        logits = torch.einsum("hgd,thd->hgt", qf[b], k) * sc  # [Hkv, g, T]
        p = torch.softmax(logits, dim=-1)
        out_rot = torch.einsum("hgt,thd->hgd", p, v)  # [Hkv, g, D]
        out_rot = out_rot.reshape(Hq, D)
        if rv_t is not None:
            out_rot = out_rot @ rv_t.to(torch.float32)
        outs.append(out_rot)
    out = torch.stack(outs, dim=0)
    return out if out_dtype is None else out.to(out_dtype)


def apply_rope_single_head(
    k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rotary_dim: Optional[int] = None
) -> torch.Tensor:
    """Apply half-split RoPE (full or partial ``rotary_dim``) to ``k [..., T, Hkv, D]``.

    Kept from the v1 module so old call sites keep importing; v2 codes are stored
    post-RoPE, so this only applies to exact (unquantised) sinks and tail tokens.
    """
    D = k.shape[-1]
    rd = D if rotary_dim is None else rotary_dim
    if rd == 0:
        return k.float()
    kf = k.float()
    k_rot = kf[..., :rd]
    half = rd // 2
    c = cos[..., :rd].float().unsqueeze(-2)
    s = sin[..., :rd].float().unsqueeze(-2)
    rot = torch.cat((-k_rot[..., half:], k_rot[..., :half]), dim=-1)
    out_rot = k_rot * c + rot * s
    if rd < D:
        return torch.cat((out_rot, kf[..., rd:]), dim=-1)
    return out_rot


def decode_manifold_torch(
    q: torch.Tensor,
    quant_subblocks: Optional[torch.Tensor],
    exact_k: torch.Tensor,
    exact_v: torch.Tensor,
    exact_pos: Optional[torch.Tensor],
    cfg: Optional[object] = None,
    sink_k: Optional[torch.Tensor] = None,
    sink_v: Optional[torch.Tensor] = None,
    cos_table: Optional[torch.Tensor] = None,
    sin_table: Optional[torch.Tensor] = None,
    k_norm_weight: Optional[torch.Tensor] = None,
    k_norm_eps: float = 1e-6,
    scale: Optional[float] = None,
    *,
    spec: Optional[RecordSpec] = None,
    rv_t: Optional[torch.Tensor] = None,
    codebooks: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> torch.Tensor:
    """Single-sequence v2 reference decode: packed sub-blocks + exact sinks + exact tail.

    Keeps the v1 call shape (``q``, packed sub-blocks, exact K/V/positions, sinks) but
    reads the **v2** record layout.  ``quant_subblocks`` is ``[M, block_size, Hkv,
    record_bytes]`` uint8 (one entry per paged block); ``q`` is ``[Hq, D]`` and is
    assumed already in the rotated basis.  ``cos_table``/``sin_table`` are applied to
    the exact (unquantised) regions only -- v2 stores quantised K post-RoPE.
    ``k_norm_weight``/``k_norm_eps`` are accepted and ignored for the same reason.
    """
    del k_norm_weight, k_norm_eps  # v2 stores post-norm, post-RoPE codes
    rspec = RecordSpec.from_config(spec if spec is not None else cfg)
    qq = q.float().reshape(-1, q.shape[-1])
    Hq, D = qq.shape
    Hkv = exact_k.shape[1] if exact_k is not None and exact_k.numel() else sink_k.shape[1]
    g = _gqa_group(Hq, Hkv)
    sc = (1.0 / math.sqrt(D)) if scale is None else float(scale)
    qf = qq.reshape(Hkv, g, D)

    m_i = torch.full((Hkv, g, 1), -1e30, dtype=torch.float32, device=qq.device)
    l_i = torch.zeros((Hkv, g, 1), dtype=torch.float32, device=qq.device)
    acc = torch.zeros((Hkv, g, D), dtype=torch.float32, device=qq.device)

    def _update(scores: torch.Tensor, v_mat: torch.Tensor) -> None:
        nonlocal m_i, l_i, acc
        m_new = torch.maximum(m_i, scores.max(dim=-1, keepdim=True).values)
        alpha = torch.exp(m_i - m_new)
        p = torch.exp(scores - m_new)
        l_i = l_i * alpha + p.sum(dim=-1, keepdim=True)
        acc = acc * alpha + torch.bmm(p, v_mat)
        m_i = m_new

    if sink_k is not None and sink_v is not None and sink_k.shape[0]:
        sk = sink_k.float()
        if cos_table is not None and sin_table is not None:
            ns = sk.shape[0]
            sk = apply_rope_single_head(sk, cos_table[:ns], sin_table[:ns], rotary_dim=rspec.head_dim)
        scores = torch.einsum("hgd,thd->hgt", qf, sk) * sc
        _update(scores, sink_v.float().transpose(0, 1))

    if quant_subblocks is not None and quant_subblocks.numel():
        blocks = quant_subblocks.reshape(-1, rspec.n_sub, Hkv, rspec.record_bytes)
        subs = blocks.reshape(-1, Hkv, rspec.record_bytes)
        k_q, v_q = dequant_subblocks_torch(subs, rspec, codebooks)
        k_q = k_q.reshape(-1, Hkv, D)[: quant_subblocks.shape[0] * rspec.block_size]
        v_q = v_q.reshape(-1, Hkv, D)[: quant_subblocks.shape[0] * rspec.block_size]
        _update(torch.einsum("hgd,thd->hgt", qf, k_q) * sc, v_q.transpose(0, 1))

    if exact_k is not None and exact_k.numel():
        ek = exact_k.float()
        if cos_table is not None and sin_table is not None:
            ek = apply_rope_single_head(
                ek, cos_table[exact_pos], sin_table[exact_pos], rotary_dim=rspec.head_dim
            )
        scores = torch.einsum("hgd,thd->hgt", qf, ek) * sc
        _update(scores, exact_v.float().transpose(0, 1))

    out = acc / l_i.clamp_min(1e-12)
    out = out.reshape(Hq, D)
    if rv_t is not None:
        out = out @ rv_t.to(torch.float32)
    return out.to(q.dtype)


# --------------------------------------------------------------------------------------
# Triton kernels
# --------------------------------------------------------------------------------------

if HAVE_TRITON:

    @triton.jit
    def _decode_scale_gate(sc_i16):
        """Unpack the FP16 scale magnitude (bits 0..14) and the 0-byte DC gate (bit 15)."""
        u16 = sc_i16.to(tl.uint16, bitcast=True)
        gate = ((u16 >> 15) & 1).to(tl.float32)
        sc = (u16 & 0x7FFF).to(tl.float16, bitcast=True).to(tl.float32)
        return sc, gate

    @triton.jit
    def _deq_2b_alg_f32(c):
        """Pure portable Triton 2-bit symmetric Lloyd-Max reconstruction (zero LUT loads)."""
        is_inner = (c ^ (c >> 1)) & 1
        mag = tl.where(is_inner != 0, 0.45278003, 1.51041761)
        return tl.where((c & 2) != 0, mag, -mag)

    @triton.jit
    def _load_codes(
        base_ptr,
        offs_t,
        valid,
        offs_c,
        LANE: tl.constexpr,
        BITS: tl.constexpr,
        ROW_BYTES: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        PACK_MODE: tl.constexpr,
        HAS_HI: tl.constexpr,
    ):
        """Read one register lane of packed codes: dims ``d = 4*offs_c + LANE``.

        ``base_ptr`` addresses byte 0 of the sub-block's code plane for the token at
        ``sub_off0``; ``offs_t`` walks the token tile.  Returns ``[TILE_T, NC]`` int32
        codes.  Layout handling matches :func:`unpack_codes_torch` exactly.
        """
        d = offs_c * 4 + LANE
        row = offs_t[:, None] * ROW_BYTES
        if PACK_MODE == 1:
            # 4+1-bit-sliced 5-bit: D/2 bytes of magnitude nibbles, then D/8 sign bytes.
            HALF_D: tl.constexpr = HEAD_DIM // 2
            mag_byte = d // 2
            mag_shift = (d % 2) * 4
            mb = tl.load(base_ptr + row + mag_byte[None, :], mask=valid[:, None], other=0).to(tl.int32)
            mag = (mb >> mag_shift[None, :]) & 0x0F
            sg_byte = HALF_D + d // 8
            sg_bit = d % 8
            sb = tl.load(base_ptr + row + sg_byte[None, :], mask=valid[:, None], other=0).to(tl.int32)
            sign = (sb >> sg_bit[None, :]) & 1
            code = tl.where(sign != 0, 15 - mag, 16 + mag)
        else:
            bit = d * BITS
            byte = bit // 8
            shift = bit % 8
            lo = tl.load(base_ptr + row + byte[None, :], mask=valid[:, None], other=0).to(tl.int32)
            if HAS_HI:
                cross = (shift + BITS) > 8
                hi = tl.load(
                    base_ptr + row + byte[None, :] + 1,
                    mask=valid[:, None] & cross[None, :],
                    other=0,
                ).to(tl.int32)
                raw = lo | (hi << 8)
            else:
                raw = lo
            code = (raw >> shift[None, :]) & ((1 << BITS) - 1)
        return code

    @triton.jit
    def _key_group(
        q_ptr,
        k_base,
        cbk_ptr,
        kmu_p,
        valid,
        offs_t,
        offs_c,
        scale_log2,
        LANE: tl.constexpr,
        BITS: tl.constexpr,
        ROW_BYTES: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        PACK_MODE: tl.constexpr,
        HAS_HI: tl.constexpr,
        ALG_2B: tl.constexpr,
    ):
        """One lane of QK^T: returns ``(q . c, q . mu_b)`` for ``logits = dot*s_t + mu*g_t``.

        The two terms are returned separately because the DC mean is *gated*, never
        scaled by the per-token scale -- folding it in before the scale multiply would
        bias every logit (the bug this split exists to prevent).
        """
        code = _load_codes(
            k_base, offs_t, valid, offs_c, LANE, BITS, ROW_BYTES, HEAD_DIM, PACK_MODE, HAS_HI
        )
        if ALG_2B == 1:
            kv = _deq_2b_alg_f32(code)
        else:
            kv = tl.load(cbk_ptr + code).to(tl.float32)
        d = offs_c * 4 + LANE
        q = tl.load(q_ptr + d[None, :]) * scale_log2  # [GPB, NC], pre-scaled by scale*log2(e)
        mu = tl.load(kmu_p + d).to(tl.float32)  # [NC] FP16 rotated sub-block DC mean
        part = tl.sum(q[:, None, :] * kv[None, :, :], axis=2)  # [GPB, TILE_T]
        return part, tl.sum(q * mu[None, :], axis=1)  # ([GPB, TILE_T], [GPB])

    @triton.jit
    def _value_group(
        acc,
        p,
        alpha,
        v_sc,
        v_gate,
        cbv_ptr,
        vm_p,
        v_base,
        valid,
        offs_t,
        offs_c,
        LANE: tl.constexpr,
        BITS: tl.constexpr,
        ROW_BYTES: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        PACK_MODE: tl.constexpr,
        HAS_HI: tl.constexpr,
        ALG_2B: tl.constexpr,
    ):
        """One lane of the PV term: ``p * s_t^V * c + (sum p) * g_t^V * mu_b``."""
        code = _load_codes(
            v_base, offs_t, valid, offs_c, LANE, BITS, ROW_BYTES, HEAD_DIM, PACK_MODE, HAS_HI
        )
        if ALG_2B == 1:
            vv = _deq_2b_alg_f32(code)
        else:
            vv = tl.load(cbv_ptr + code).to(tl.float32)
        pv = p * v_sc[None, :]
        acc = acc * alpha[:, None] + tl.sum(pv[:, :, None] * vv[None, :, :], axis=1)
        d = offs_c * 4 + LANE
        mu = tl.load(vm_p + d).to(tl.float32)
        p_gate = tl.sum(p * v_gate[None, :], axis=1)
        return acc + p_gate[:, None] * mu[None, :]

    @triton.jit
    def _mkv_v2_decode_kernel(
        q_rot_ptr,        # (B, Hq, D) fp32, rotated basis, unscaled q
        kv_sub_ptr,       # (nsub_total, Hk, record_bytes) uint8
        block_table_ptr,  # (B, max_num_blocks) int32
        seq_lens_ptr,     # (B,) int32
        cbk_ptr,          # (2**k_bits,) fp16 Lloyd-Max table
        cbv_ptr,          # (2**v_bits,) fp16 Lloyd-Max table
        mid_o_ptr,        # (B, Hq, NUM_SPLITS, D) fp32
        mid_lse_ptr,      # (B, Hq, NUM_SPLITS) fp32 (log2 domain)
        scale_log2,
        stride_qb, stride_qh,
        stride_cb, stride_cs, stride_ch,
        stride_btb,
        stride_mob, stride_moh, stride_mos,
        stride_lb, stride_lh,
        K_OFF: tl.constexpr,
        V_OFF: tl.constexpr,
        KSC_OFF: tl.constexpr,
        VSC_OFF: tl.constexpr,
        KMU_OFF: tl.constexpr,
        VMU_OFF: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        TILE_T: tl.constexpr,
        GPB: tl.constexpr,
        G_PER_KV: tl.constexpr,
        NQ_GROUPS: tl.constexpr,
        K_BITS: tl.constexpr,
        V_BITS: tl.constexpr,
        K_MODE: tl.constexpr,
        V_MODE: tl.constexpr,
        K_HAS_HI: tl.constexpr,
        V_HAS_HI: tl.constexpr,
        ALG_2B: tl.constexpr,
        EVICT_FIRST: tl.constexpr,
    ):
        """Split-K FlashDecoding over v2 records with exact-GQA zero padding.

        Ported from ``_portable_decode_2b2b_g4_kernel`` / ``_portable_decode_4b4b_g4_kernel``
        with (a) ``GPB`` query heads per program instead of a hard-wired 4, and (b)
        ``k_bits``/``v_bits`` as compile-time parameters, so ``manifold_4b2b`` runs the
        4-bit K lane and the 2-bit V lane in the same program.
        """
        NC: tl.constexpr = HEAD_DIM // 4
        K_ROW: tl.constexpr = HEAD_DIM * K_BITS // 8
        V_ROW: tl.constexpr = HEAD_DIM * V_BITS // 8

        pid_b = tl.program_id(0)
        pid_hg = tl.program_id(1)
        pid_s = tl.program_id(2)
        pid_kv = pid_hg // NQ_GROUPS
        pid_g = pid_hg % NQ_GROUPS

        seq_len = tl.load(seq_lens_ptr + pid_b)
        n_tiles_tot = (seq_len + TILE_T - 1) // TILE_T
        tiles_per_split = (n_tiles_tot + NUM_SPLITS - 1) // NUM_SPLITS
        tile_lo = pid_s * tiles_per_split
        tile_hi = tl.minimum(tile_lo + tiles_per_split, n_tiles_tot)

        offs_c = tl.arange(0, NC)
        offs_t = tl.arange(0, TILE_T)
        q_heads = pid_kv * G_PER_KV + pid_g * GPB + tl.arange(0, GPB)

        m_i = tl.full((GPB,), -1.0e30, dtype=tl.float32)
        l_i = tl.zeros((GPB,), dtype=tl.float32)
        acc0 = tl.zeros((GPB, NC), dtype=tl.float32)
        acc1 = tl.zeros((GPB, NC), dtype=tl.float32)
        acc2 = tl.zeros((GPB, NC), dtype=tl.float32)
        acc3 = tl.zeros((GPB, NC), dtype=tl.float32)

        q_base = q_rot_ptr + pid_b * stride_qb + q_heads[:, None] * stride_qh

        for tile_idx in range(tile_lo, tile_hi):
            pos0 = tile_idx * TILE_T
            pos = pos0 + offs_t
            valid = pos < seq_len

            blk_idx = pos0 // BLOCK_SIZE
            blk_off0 = pos0 - blk_idx * BLOCK_SIZE
            sub_in_blk = blk_off0 // SUB_BLK
            sub_off0 = blk_off0 - sub_in_blk * SUB_BLK
            phys_blk = tl.load(block_table_ptr + pid_b * stride_btb + blk_idx).to(tl.int64)
            sub_base = kv_sub_ptr + phys_blk * stride_cb + sub_in_blk * stride_cs + pid_kv * stride_ch

            if EVICT_FIRST == 1:
                ksc_ptr = tl.load(
                    (sub_base + KSC_OFF).to(tl.pointer_type(tl.int16)) + sub_off0 + offs_t,
                    mask=valid,
                    other=0,
                    eviction_policy="evict_first",
                )
                vsc_ptr = tl.load(
                    (sub_base + VSC_OFF).to(tl.pointer_type(tl.int16)) + sub_off0 + offs_t,
                    mask=valid,
                    other=0,
                    eviction_policy="evict_first",
                )
            else:
                ksc_ptr = tl.load(
                    (sub_base + KSC_OFF).to(tl.pointer_type(tl.int16)) + sub_off0 + offs_t,
                    mask=valid,
                    other=0,
                )
                vsc_ptr = tl.load(
                    (sub_base + VSC_OFF).to(tl.pointer_type(tl.int16)) + sub_off0 + offs_t,
                    mask=valid,
                    other=0,
                )
            k_sc, k_gate = _decode_scale_gate(ksc_ptr)
            v_sc, v_gate = _decode_scale_gate(vsc_ptr)

            # Byte 0 of the code plane for tile token 0; _load_codes walks offs_t itself.
            k_base = sub_base + K_OFF + sub_off0 * K_ROW
            kmu_p = (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16))

            dot0, mu0 = _key_group(q_base, k_base, cbk_ptr, kmu_p, valid, offs_t, offs_c,
                                   scale_log2, 0, K_BITS, K_ROW, HEAD_DIM, K_MODE, K_HAS_HI, ALG_2B)
            dot1, mu1 = _key_group(q_base, k_base, cbk_ptr, kmu_p, valid, offs_t, offs_c,
                                   scale_log2, 1, K_BITS, K_ROW, HEAD_DIM, K_MODE, K_HAS_HI, ALG_2B)
            dot2, mu2 = _key_group(q_base, k_base, cbk_ptr, kmu_p, valid, offs_t, offs_c,
                                   scale_log2, 2, K_BITS, K_ROW, HEAD_DIM, K_MODE, K_HAS_HI, ALG_2B)
            dot3, mu3 = _key_group(q_base, k_base, cbk_ptr, kmu_p, valid, offs_t, offs_c,
                                   scale_log2, 3, K_BITS, K_ROW, HEAD_DIM, K_MODE, K_HAS_HI, ALG_2B)
            dot_z = dot0 + dot1 + dot2 + dot3          # [GPB, TILE_T]: q . codes
            mu_z = mu0 + mu1 + mu2 + mu3               # [GPB]: q . mu_b
            logits = tl.where(
                valid[None, :],
                dot_z * k_sc[None, :] + mu_z[:, None] * k_gate[None, :],
                -1.0e30,
            )

            m_new = tl.maximum(m_i, tl.max(logits, axis=1))
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(logits - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new

            v_base = sub_base + V_OFF + sub_off0 * V_ROW
            vmu_p = (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16))
            acc0 = _value_group(acc0, p, alpha, v_sc, v_gate, cbv_ptr, vmu_p, v_base, valid,
                                offs_t, offs_c, 0, V_BITS, V_ROW, HEAD_DIM, V_MODE, V_HAS_HI, ALG_2B)
            acc1 = _value_group(acc1, p, alpha, v_sc, v_gate, cbv_ptr, vmu_p, v_base, valid,
                                offs_t, offs_c, 1, V_BITS, V_ROW, HEAD_DIM, V_MODE, V_HAS_HI, ALG_2B)
            acc2 = _value_group(acc2, p, alpha, v_sc, v_gate, cbv_ptr, vmu_p, v_base, valid,
                                offs_t, offs_c, 2, V_BITS, V_ROW, HEAD_DIM, V_MODE, V_HAS_HI, ALG_2B)
            acc3 = _value_group(acc3, p, alpha, v_sc, v_gate, cbv_ptr, vmu_p, v_base, valid,
                                offs_t, offs_c, 3, V_BITS, V_ROW, HEAD_DIM, V_MODE, V_HAS_HI, ALG_2B)

        inv_l = (1.0 / tl.maximum(l_i, 1e-12))[:, None]
        mo_base = mid_o_ptr + pid_b * stride_mob + q_heads[:, None] * stride_moh + pid_s * stride_mos
        tl.store(mo_base + (offs_c * 4 + 0)[None, :], acc0 * inv_l)
        tl.store(mo_base + (offs_c * 4 + 1)[None, :], acc1 * inv_l)
        tl.store(mo_base + (offs_c * 4 + 2)[None, :], acc2 * inv_l)
        tl.store(mo_base + (offs_c * 4 + 3)[None, :], acc3 * inv_l)
        lse_addrs = mid_lse_ptr + pid_b * stride_lb + q_heads * stride_lh + pid_s
        tl.store(
            lse_addrs,
            tl.where(l_i > 0.0, m_i + tl.math.log2(tl.maximum(l_i, 1e-30)), -1.0e30),
        )

    @triton.jit
    def _mkv_v2_combine_unrot_kernel(
        mid_o_ptr,     # (B, Hq, NUM_SPLITS, D) fp32
        mid_lse_ptr,   # (B, Hq, NUM_SPLITS) fp32 (log2 domain)
        rv_t_ptr,      # (D, D) fp16: multiplied on the right, i.e. out = out_rot @ rv_t
        out_ptr,       # (B, Hq, D)
        stride_mob, stride_moh, stride_mos,
        stride_lb, stride_lh,
        stride_ob, stride_oh,
        NUM_SPLITS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        OUT_FP32: tl.constexpr,
    ):
        """Single-head 2D-vectorised split-K combine + fused ``out_rot @ rv_t``."""
        pid_b = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs_s = tl.arange(0, NUM_SPLITS)
        offs_d = tl.arange(0, HEAD_DIM)

        lse = tl.load(mid_lse_ptr + pid_b * stride_lb + pid_h * stride_lh + offs_s)
        m_max = tl.max(lse, axis=0)
        w = tl.math.exp2(lse - m_max)
        w = w / tl.maximum(tl.sum(w, axis=0), 1e-12)

        o_all = tl.load(
            mid_o_ptr
            + pid_b * stride_mob
            + pid_h * stride_moh
            + offs_s[:, None] * stride_mos
            + offs_d[None, :]
        )
        out_rot = tl.sum(o_all * w[:, None], axis=0)  # [D] fp32
        rv_t = tl.load(rv_t_ptr + offs_d[:, None] * HEAD_DIM + offs_d[None, :]).to(tl.float32)
        out = tl.sum(out_rot[:, None] * rv_t, axis=0)
        if OUT_FP32 == 1:
            tl.store(out_ptr + pid_b * stride_ob + pid_h * stride_oh + offs_d, out)
        else:
            tl.store(
                out_ptr + pid_b * stride_ob + pid_h * stride_oh + offs_d, out.to(tl.bfloat16)
            )

    @triton.jit
    def _mkv_v2_scatter_exact_kernel(
        src_k_ptr, src_v_ptr,
        dst_k_ptr, dst_v_ptr,
        positions_ptr, batch_ptr, block_table_ptr,
        stride_sk_t, stride_sk_h,
        stride_sv_t, stride_sv_h,
        stride_dk_b, stride_dk_t, stride_dk_h,
        stride_dv_b, stride_dv_t, stride_dv_h,
        stride_btb,
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        """Scatter exact BF16 sink/window tokens into the paged KV buffer (one row each)."""
        pid_t = tl.program_id(0)
        pid_h = tl.program_id(1)
        pos = tl.load(positions_ptr + pid_t)
        pid_b = tl.load(batch_ptr + pid_t)
        blk = pos // BLOCK_SIZE
        off = pos - blk * BLOCK_SIZE
        phys = tl.load(block_table_ptr + pid_b * stride_btb + blk).to(tl.int64)
        d = tl.arange(0, HEAD_DIM)
        k = tl.load(src_k_ptr + pid_t * stride_sk_t + pid_h * stride_sk_h + d)
        tl.store(dst_k_ptr + phys * stride_dk_b + off * stride_dk_t + pid_h * stride_dk_h + d, k)
        v = tl.load(src_v_ptr + pid_t * stride_sv_t + pid_h * stride_sv_h + d)
        tl.store(dst_v_ptr + phys * stride_dv_b + off * stride_dv_t + pid_h * stride_dv_h + d, v)

    @triton.jit
    def _mkv_legacy_unpack_2bit_row(
        KC_PTR, KMU_PTR, KSC_PTR, CB_PTR, OUT_PTR,
        M_TOT,
        D: tl.constexpr,
        STRIDE_P: tl.constexpr,
        GATED: tl.constexpr,
        EVICT_FIRST: tl.constexpr,
    ):
        """v1-compatible 2-bit interleaved row unpack (kept for old call sites)."""
        pid = tl.program_id(0)
        if pid >= M_TOT:
            return
        offs = tl.arange(0, STRIDE_P)
        if EVICT_FIRST == 1:
            packed = tl.load(KC_PTR + pid * STRIDE_P + offs, eviction_policy="evict_first").to(tl.int32)
        else:
            packed = tl.load(KC_PTR + pid * STRIDE_P + offs).to(tl.int32)
        sc_i16 = tl.load(KSC_PTR + pid)
        sc, gate = _decode_scale_gate(sc_i16)
        if GATED == 0:
            gate = 1.0
        mu = tl.load(KMU_PTR + pid).to(tl.float32)
        for p in tl.static_range(4):
            idx = (packed >> (2 * p)) & 3
            val = tl.load(CB_PTR + idx).to(tl.float32) * sc + gate * mu
            tl.store(OUT_PTR + pid * D + p * STRIDE_P + offs, val)

    @triton.jit
    def _mkv_legacy_unpack_5bit_row(
        KC_PTR, KMU_PTR, KSC_PTR, CB_PTR, OUT_PTR,
        M_TOT,
        D: tl.constexpr,
        NG: tl.constexpr,
        GATED: tl.constexpr,
        EVICT_FIRST: tl.constexpr,
    ):
        """v1-compatible 5-bit contiguous-stream row unpack (kept for old call sites)."""
        pid = tl.program_id(0)
        if pid >= M_TOT:
            return
        g = tl.arange(0, NG)
        base = KC_PTR + pid * (NG * 5) + g * 5
        if EVICT_FIRST == 1:
            b0 = tl.load(base + 0, eviction_policy="evict_first").to(tl.int64)
            b1 = tl.load(base + 1, eviction_policy="evict_first").to(tl.int64)
            b2 = tl.load(base + 2, eviction_policy="evict_first").to(tl.int64)
            b3 = tl.load(base + 3, eviction_policy="evict_first").to(tl.int64)
            b4 = tl.load(base + 4, eviction_policy="evict_first").to(tl.int64)
        else:
            b0 = tl.load(base + 0).to(tl.int64)
            b1 = tl.load(base + 1).to(tl.int64)
            b2 = tl.load(base + 2).to(tl.int64)
            b3 = tl.load(base + 3).to(tl.int64)
            b4 = tl.load(base + 4).to(tl.int64)
        stream = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24) | (b4 << 32)
        sc_i16 = tl.load(KSC_PTR + pid)
        sc, gate = _decode_scale_gate(sc_i16)
        if GATED == 0:
            gate = 1.0
        mu = tl.load(KMU_PTR + pid).to(tl.float32)
        for i in tl.static_range(8):
            idx = ((stream >> (5 * i)) & 31).to(tl.int32)
            val = tl.load(CB_PTR + idx).to(tl.float32) * sc + gate * mu
            tl.store(OUT_PTR + pid * D + g * 8 + i, val)


# --------------------------------------------------------------------------------------
# Kernel launch helpers / public entry points
# --------------------------------------------------------------------------------------


def _mode_code(mode: str) -> int:
    return 1 if mode == "sliced5" else 0


def _needs_hi(bits: int) -> bool:
    """Whether a code can straddle a byte boundary in the ``bitstream`` layout."""
    return bits not in (1, 2, 4, 8)


def triton_usable() -> bool:
    """True when a Triton kernel can actually be launched here (Triton + CUDA)."""
    if not HAVE_TRITON:
        return False
    try:
        return bool(torch.cuda.is_available())
    except Exception:  # pragma: no cover - torch without CUDA bindings
        return False


def _as_fp16(x: torch.Tensor) -> torch.Tensor:
    """Coerce a FP8/FP16/FP32/BF16 scale or mean tensor to contiguous FP16."""
    if x.dtype == torch.uint8:  # v1 FP8-E4M3 payloads
        try:
            return x.view(torch.float8_e4m3fn).to(torch.float16).contiguous()
        except Exception as exc:  # pragma: no cover - ancient torch
            raise TypeError(
                "cannot reinterpret uint8 FP8 scales on this torch build; "
                "pass FP16 scales (v2 always stores FP16)"
            ) from exc
    return x.to(torch.float16).contiguous()


def _as_lut(cb: torch.Tensor) -> torch.Tensor:
    """Keep a codebook in FP32 (exact) or FP16, contiguous and addressable."""
    cb = cb.reshape(-1).contiguous()
    if cb.dtype not in (torch.float16, torch.float32):
        cb = cb.float()
    return cb.contiguous()


def _scale_word(x: torch.Tensor) -> Tuple[torch.Tensor, bool]:
    """Return ``(int16 view of the FP16 scale/gate word, already_gated)``."""
    if x.dtype in (torch.int16, torch.uint16):
        return x.contiguous().view(torch.int16), True
    return _as_fp16(x).view(torch.int16), False


def decode_manifold_v2(
    q_rot: torch.Tensor,
    kv_sub: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    cfg: Optional[object] = None,
    *,
    spec: Optional[RecordSpec] = None,
    codebooks: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    rv_t: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    tile_t: int = 64,
    num_splits: Optional[int] = None,
    num_warps: int = 4,
    num_stages: int = 2,
    combine_warps: int = 4,
    alg_2b: int = 1,
    evict_first: bool = True,
    out_dtype: Optional[torch.dtype] = torch.bfloat16,
    force_torch: bool = False,
) -> torch.Tensor:
    """Split-K FlashDecoding decode over v2 ManifoldKV records.

    This is the entry point the vLLM plugin calls for the **quantised region** of the
    cache; exact BF16 attention sinks and the recent window are written by
    :func:`scatter_exact_tokens` into their own buffers and composed by the caller.

    Args:
      q_rot: ``[B, Hq, D]`` (or ``[B, 1, Hq, D]``) FP32 query, already RoPE'd, in the
        rotated basis and **not** pre-scaled (``scale`` is applied inside).
      kv_sub: ``[num_blocks, n_sub, Hkv, record_bytes]`` or ``[num_blocks*n_sub, Hkv,
        record_bytes]`` uint8 -- the zero-copy view of the paged cache.
      block_table: ``[B, max_num_blocks]`` int tensor (physical block ids).
      seq_lens: ``[B]`` number of cached (quantised) tokens per sequence.
      cfg/spec: preset name, :class:`RecordSpec` or a ``ManifoldKVConfig``.
      codebooks: optional ``(cbk, cbv)`` Lloyd-Max tables (FP32 or FP16); defaults
        to :func:`default_codebook`, i.e. ``codec.lloyd_max_codebook`` in FP32.
      rv_t: optional ``[D, D]`` matrix multiplied on the right of the accumulated
        rotated-space output (``out = out_rot @ rv_t``); ``None`` means identity, which
        is what a Hadamard-basis V rotation needs.
      scale: softmax scale; defaults to ``1/sqrt(D)``.

    Returns:
      ``[B, Hq, D]`` in ``out_dtype`` (``None`` keeps FP32).  Falls back to
      :func:`decode_manifold_v2_torch` when Triton or CUDA is unavailable.
    """
    rspec = RecordSpec.from_config(spec if spec is not None else cfg)
    if q_rot.dim() == 4:
        if q_rot.shape[1] != 1:
            raise ValueError("q_rot must be [B, Hq, D] or [B, 1, Hq, D]")
        q_rot = q_rot[:, 0]
    if force_torch or not triton_usable() or not q_rot.is_cuda:
        return decode_manifold_v2_torch(
            q_rot, kv_sub, block_table, seq_lens, rspec,
            codebooks=codebooks, rv_t=rv_t, scale=scale, out_dtype=out_dtype,
            alg_2b=bool(alg_2b),
        )

    B, Hq, D = q_rot.shape
    if D != rspec.head_dim:
        raise ValueError(f"q_rot head_dim={D} does not match spec {rspec.head_dim}")
    Hkv = kv_sub.shape[-2]
    g = _gqa_group(Hq, Hkv)
    dev = q_rot.device

    kv8 = kv_sub if kv_sub.dtype == torch.uint8 else kv_sub.contiguous().view(torch.uint8)
    if kv8.shape[-1] != rspec.record_bytes:
        raise ValueError(
            f"record must be {rspec.record_bytes} B for {rspec}, got {kv8.shape[-1]}"
        )
    if kv8.dim() == 4:
        stride_cb, stride_cs, stride_ch = kv8.stride(0), kv8.stride(1), kv8.stride(2)
    elif kv8.dim() == 3:
        s_sub, s_h = kv8.stride(0), kv8.stride(1)
        stride_cs, stride_cb, stride_ch = s_sub, s_sub * rspec.n_sub, s_h
    else:
        raise ValueError(f"kv_sub must be 3D or 4D uint8, got shape {tuple(kv8.shape)}")

    cbk, cbv = codebooks if codebooks is not None else (None, None)
    if cbk is None:
        cbk = default_codebook(rspec.k_bits, dev)
    if cbv is None:
        cbv = default_codebook(rspec.v_bits, dev)
    cbk = _as_lut(cbk)
    cbv = _as_lut(cbv)
    if cbk.numel() < (1 << rspec.k_bits) or cbv.numel() < (1 << rspec.v_bits):
        raise ValueError("codebook shorter than 2**bits")

    if rv_t is None:
        rv = torch.eye(D, device=dev, dtype=torch.float16).contiguous()
    else:
        rv = _as_fp16(rv_t.reshape(D, D))

    qf = q_rot if q_rot.dtype == torch.float32 else q_rot.float()
    qf = qf.contiguous()
    bt = block_table.to(torch.int32).contiguous()
    sl = seq_lens.reshape(-1).to(torch.int32).contiguous()

    if tile_t <= 0 or (tile_t & (tile_t - 1)):
        raise ValueError(f"tile_t must be a power of two (tl.arange), got {tile_t}")
    if rspec.sub_blk % tile_t:
        raise ValueError(
            f"tile_t={tile_t} must divide sub_blk={rspec.sub_blk} (a tile never straddles "
            "a sub-block boundary)"
        )
    max_len = int(sl.max().item()) if sl.numel() else 0
    n_tiles = max(1, (max_len + tile_t - 1) // tile_t)
    if num_splits is None:
        num_splits = max(1, min(16, max_len // 1024 or 1))
    # The combine kernel walks splits with tl.arange, so the count is rounded up to a
    # power of two; splits with no tiles simply contribute weight 0.
    ns = 1
    while ns < max(1, int(num_splits)):
        ns *= 2
    ns = min(ns, 1 << max(0, n_tiles).bit_length())

    gpb = 4 if g % 4 == 0 else (2 if g % 2 == 0 else 1)
    nq_groups = g // gpb

    out_fp32 = 1 if out_dtype == torch.float32 else 0
    out = torch.empty(
        (B, Hq, D), device=dev, dtype=torch.float32 if out_fp32 else torch.bfloat16
    )
    mid_o = torch.empty((B, Hq, ns, D), device=dev, dtype=torch.float32)
    mid_lse = torch.empty((B, Hq, ns), device=dev, dtype=torch.float32)

    off = record_layout(rspec)
    sc = (1.0 / math.sqrt(D)) if scale is None else float(scale)
    k_mode, v_mode = _mode_code(rspec.k_mode), _mode_code(rspec.v_mode)

    _mkv_v2_decode_kernel[(B, Hkv * nq_groups, ns)](
        qf, kv8, bt, sl, cbk, cbv, mid_o, mid_lse,
        sc * LOG2E,
        qf.stride(0), qf.stride(1),
        stride_cb, stride_cs, stride_ch,
        bt.stride(0),
        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2),
        mid_lse.stride(0), mid_lse.stride(1),
        K_OFF=off["k_codes"][0],
        V_OFF=off["v_codes"][0],
        KSC_OFF=off["k_sc"][0],
        VSC_OFF=off["v_sc"][0],
        KMU_OFF=off["k_mu"][0],
        VMU_OFF=off["v_mu"][0],
        BLOCK_SIZE=rspec.block_size,
        SUB_BLK=rspec.sub_blk,
        HEAD_DIM=D,
        NUM_SPLITS=ns,
        TILE_T=tile_t,
        GPB=gpb,
        G_PER_KV=g,
        NQ_GROUPS=nq_groups,
        K_BITS=rspec.k_bits,
        V_BITS=rspec.v_bits,
        K_MODE=k_mode,
        V_MODE=v_mode,
        K_HAS_HI=1 if _needs_hi(rspec.k_bits) and k_mode == 0 else 0,
        V_HAS_HI=1 if _needs_hi(rspec.v_bits) and v_mode == 0 else 0,
        ALG_2B=1 if (alg_2b and rspec.k_bits == 2 and rspec.v_bits == 2) else 0,
        EVICT_FIRST=1 if evict_first else 0,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    _mkv_v2_combine_unrot_kernel[(B, Hq)](
        mid_o, mid_lse, rv, out,
        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2),
        mid_lse.stride(0), mid_lse.stride(1),
        out.stride(0), out.stride(1),
        NUM_SPLITS=ns,
        HEAD_DIM=D,
        OUT_FP32=out_fp32,
        num_warps=combine_warps,
    )
    return out


def scatter_exact_tokens_torch(
    src_k: torch.Tensor,
    src_v: torch.Tensor,
    dst_k: torch.Tensor,
    dst_v: torch.Tensor,
    block_table: torch.Tensor,
    positions: torch.Tensor,
    batch_ids: Optional[torch.Tensor] = None,
    block_size: Optional[int] = None,
) -> None:
    """Pure-PyTorch reference for :func:`scatter_exact_tokens` (writes in place)."""
    pos = positions.reshape(-1).to(torch.int64)
    if pos.numel() == 0:
        return
    bs = dst_k.shape[1] if block_size is None else int(block_size)
    b = (
        torch.zeros_like(pos)
        if batch_ids is None
        else batch_ids.reshape(-1).to(torch.int64)
    )
    blk = torch.div(pos, bs, rounding_mode="floor")
    off = pos - blk * bs
    phys = block_table.to(torch.int64)[b, blk]
    dst_k[phys, off] = src_k
    dst_v[phys, off] = src_v


def scatter_exact_tokens(
    src_k: torch.Tensor,
    src_v: torch.Tensor,
    dst_k: torch.Tensor,
    dst_v: torch.Tensor,
    block_table: torch.Tensor,
    positions: torch.Tensor,
    batch_ids: Optional[torch.Tensor] = None,
    block_size: Optional[int] = None,
    *,
    force_torch: bool = False,
) -> None:
    """Scatter exact BF16 tokens (sinks / recent window) into a paged BF16 KV cache.

    ``src_k``/``src_v`` are ``[N, Hkv, D]``; ``dst_k``/``dst_v`` are
    ``[num_blocks, block_size, Hkv, D]``; ``positions``/``batch_ids`` are ``[N]``.
    Writes in place, with no return value.
    """
    pos = positions.reshape(-1)
    if pos.numel() == 0:
        return
    bs = dst_k.shape[1] if block_size is None else int(block_size)
    b = (
        torch.zeros_like(pos, dtype=torch.int32)
        if batch_ids is None
        else batch_ids.reshape(-1).to(torch.int32)
    )
    if force_torch or not triton_usable() or not src_k.is_cuda:
        scatter_exact_tokens_torch(src_k, src_v, dst_k, dst_v, block_table, pos, b, bs)
        return
    dev = src_k.device
    bt = block_table.to(device=dev, dtype=torch.int32).contiguous()
    n, Hkv, D = src_k.shape
    _mkv_v2_scatter_exact_kernel[(n, Hkv)](
        src_k.contiguous(), src_v.contiguous(),
        dst_k, dst_v,
        pos.to(device=dev, dtype=torch.int32).contiguous(),
        b.to(device=dev).contiguous(),
        bt,
        src_k.stride(0), src_k.stride(1),
        src_v.stride(0), src_v.stride(1),
        dst_k.stride(0), dst_k.stride(1), dst_k.stride(2),
        dst_v.stride(0), dst_v.stride(1), dst_v.stride(2),
        bt.stride(0),
        BLOCK_SIZE=bs,
        HEAD_DIM=D,
        num_warps=1,
    )


# --------------------------------------------------------------------------------------
# Legacy (v1) entry points -- kept importable for the existing scripts
# --------------------------------------------------------------------------------------


def _legacy_inputs(
    kc_raw: torch.Tensor,
    k_mu: torch.Tensor,
    k_sc: torch.Tensor,
    cb: torch.Tensor,
    row_bytes: int,
    gated: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Tuple[int, ...], int, bool]:
    prefix = kc_raw.shape[:-1]
    if kc_raw.shape[-1] != row_bytes:
        raise ValueError(f"expected {row_bytes} packed bytes per row, got {kc_raw.shape[-1]}")
    m_tot = int(kc_raw.numel() // row_bytes)
    kc = kc_raw.contiguous().view(m_tot, row_bytes)
    mu_f16 = _as_fp16(k_mu).reshape(-1)
    sc_i16, already = _scale_word(k_sc.reshape(-1))
    if mu_f16.numel() != m_tot or sc_i16.numel() != m_tot:
        raise ValueError(
            f"per-token mu/scale must hold {m_tot} values, got {mu_f16.numel()}/{sc_i16.numel()}"
        )
    cb_f = cb.reshape(-1).float().contiguous()  # v1 passed an FP32 table
    return kc, mu_f16, sc_i16, cb_f, tuple(prefix), m_tot, (gated or already)


def triton_unpack_2bit(
    kc_raw: torch.Tensor,
    k_mu: torch.Tensor,
    k_sc: torch.Tensor,
    cb: torch.Tensor,
    *,
    gated: bool = False,
    evict_first: bool = True,
) -> torch.Tensor:
    """Dequantise v1-style 2-bit interleaved rows to ``[..., D]`` FP32.

    Kept for the existing call sites (``scripts/run_triton_parity.py``,
    ``scripts/bench_4models_gpu.py``), which use the **v1 bit-plane layout** of
    ``layout.py``: ``kc_raw`` is ``[..., D//4]`` uint8 and byte ``b`` carries the 2-bit
    lanes of dimensions ``d = p*(D//4) + b`` for ``p`` in ``0..3`` -- *not* the
    byte-major layout of the v2 records, which the v2 entry points use instead.
    ``k_mu``/``k_sc`` are one value per row (FP8-E4M3 ``uint8``, FP16 or FP32).  With
    ``gated=True`` -- automatically on when an ``int16`` scale word is passed -- bit 15
    of the scale is read as the v2 DC gate.
    """
    d_pack = kc_raw.shape[-1]
    D = d_pack * 4
    kc, mu, sc, cb_f, prefix, m_tot, use_gate = _legacy_inputs(
        kc_raw, k_mu, k_sc, cb, d_pack, gated
    )
    if triton_usable() and kc_raw.is_cuda:
        out = torch.empty((m_tot, D), dtype=torch.float32, device=kc_raw.device)
        _mkv_legacy_unpack_2bit_row[(m_tot,)](
            kc, mu, sc, cb_f, out, m_tot,
            D=D, STRIDE_P=d_pack, GATED=1 if use_gate else 0,
            EVICT_FIRST=1 if evict_first else 0,
        )
    else:  # pure-PyTorch fallback: same bit-plane layout as the kernel
        p = kc.to(torch.int32)
        j = torch.arange(4, device=kc.device, dtype=torch.int32)
        idx = (p[..., None] >> (2 * j)) & 3  # [M, D/4] x 4 lanes
        codes = idx.transpose(1, 2).reshape(m_tot, D).to(torch.int64)  # d = lane*(D/4)+b
        sc_f, gate_f = unpack_scale_gate_torch(sc.view(torch.uint16))
        if not use_gate:
            gate_f = torch.ones_like(gate_f)
        out = cb_f.float()[codes] * sc_f[:, None] + gate_f[:, None] * mu.float()[:, None]
    return out.view(*prefix, D)


def triton_unpack_5bit(
    kc_raw: torch.Tensor,
    k_mu: torch.Tensor,
    k_sc: torch.Tensor,
    cb: torch.Tensor,
    fp16_scales: bool = True,
    *,
    gated: bool = False,
    evict_first: bool = True,
) -> torch.Tensor:
    """Dequantise v1-style 5-bit contiguous-stream rows to ``[..., D]`` FP32.

    ``kc_raw`` is ``[..., NG*5]`` uint8 with ``NG = D//8`` five-byte groups (values
    0..7 of each group packed little-endian at 5 bits each).  ``fp16_scales=False``
    reads the v1 FP8-E4M3 payloads; the parameter is otherwise ignored because v2
    stores FP16 scale words.
    """
    del fp16_scales  # v2 always stores FP16 scale words; FP8 payloads are converted
    pack = kc_raw.shape[-1]
    if pack % 5:
        raise ValueError(f"5-bit rows must be a multiple of 5 bytes, got {pack}")
    ng = pack // 5
    D = ng * 8
    kc, mu, sc, cb_f, prefix, m_tot, use_gate = _legacy_inputs(
        kc_raw, k_mu, k_sc, cb, pack, gated
    )
    if triton_usable() and kc_raw.is_cuda:
        out = torch.empty((m_tot, D), dtype=torch.float32, device=kc_raw.device)
        _mkv_legacy_unpack_5bit_row[(m_tot,)](
            kc, mu, sc, cb_f, out, m_tot,
            D=D, NG=ng, GATED=1 if use_gate else 0,
            EVICT_FIRST=1 if evict_first else 0,
        )
    else:  # pure-PyTorch fallback: same little-endian 5-byte stream
        p = kc.reshape(m_tot, ng, 5).to(torch.int64)
        stream = (
            p[..., 0]
            | (p[..., 1] << 8)
            | (p[..., 2] << 16)
            | (p[..., 3] << 24)
            | (p[..., 4] << 32)
        )
        i = torch.arange(8, device=kc.device, dtype=torch.int64)
        codes = ((stream[..., None] >> (5 * i)) & 31).reshape(m_tot, D)
        sc_f, gate_f = unpack_scale_gate_torch(sc.view(torch.uint16))
        if not use_gate:
            gate_f = torch.ones_like(gate_f)
        out = cb_f.float()[codes] * sc_f[:, None] + gate_f[:, None] * mu.float()[:, None]
    return out.view(*prefix, D)
