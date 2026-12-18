"""vLLM-facing scaffolding for ManifoldKV (out-of-tree, vLLM V1).

This module is the *only* place in the package that talks to vLLM internals.  It is
importable with no vLLM installed: every vLLM symbol is resolved behind
`HAVE_VLLM`, and the byte-accounting / page-geometry helpers used by the plugin and
by the tests are pure Python (they only need :mod:`manifold_kv.layout`).

What the plugin advertises to vLLM, per `kv_cache_dtype`
--------------------------------------------------------
ManifoldKV stores K and V for one (head, token) in a single packed region, so the
authoritative number is :attr:`ManifoldKVConfig.bytes_per_head_per_token` from
`manifold_kv.layout` (K and V combined, including the FP16 per-token scale, the
FP16 rotated DC `mu_b` per 64-token sub-block and the 0-byte sign gate `g_t`
packed into bit 15 of the scale).  This module never re-derives the wire format;
it only multiplies that number by the head count and by the number of tokens, so
the package cannot drift away from `manifold_kv.codec`.

Reference point (`D=128`, `B=64`): BF16 K+V is `2 * 128 * 2 = 512`
B/head/token; `manifold_4b2b` is `108.0` B/head/token = `3.375` bpw =
`4.7407x`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch

from .layout import PRESETS, ManifoldKVConfig

try:  # pragma: no cover - exercised only where vLLM is installed
    from vllm.v1.attention.backend import (  # type: ignore
        AttentionBackend,
        AttentionCGSupport,
        AttentionMetadataBuilder,
        MultipleOf,
    )
    from vllm.v1.kv_cache_interface import (  # type: ignore
        FullAttentionSpec,
        SlidingWindowSpec,
    )

    HAVE_VLLM = True
    VLLM_IMPORT_ERROR: Optional[BaseException] = None
except Exception as exc:  # noqa: BLE001 - no vLLM is the normal case for pip users
    HAVE_VLLM = False
    VLLM_IMPORT_ERROR = exc
    AttentionBackend = object  # type: ignore[assignment,misc]
    AttentionMetadataBuilder = object  # type: ignore[assignment,misc]
    AttentionCGSupport = None  # type: ignore[assignment]
    MultipleOf = None  # type: ignore[assignment]
    FullAttentionSpec = None  # type: ignore[assignment]
    SlidingWindowSpec = None  # type: ignore[assignment]

#: Storage dtype of the packed ManifoldKV region.  The packed payload is opaque
#: bytes: scales, DC means, packed code indices and gates all live inside it.
PACKED_TORCH_DTYPE = torch.uint8

#: How many 64-token v2 sub-blocks a single vLLM page holds.  4 * 64 = 256 tokens
#: matches vLLM's native page size, so paged attention block tables need no change.
SUB_BLOCKS_PER_PAGE = 4

#: Exact BF16 tokens at the head of every sequence (positions 0..3).
DEFAULT_NUM_EXACT_SINKS = 4

#: Tokens at the tail of a sequence that stay exact BF16 (or FP8) rather than packed.
DEFAULT_EXACT_TAIL = 64

#: Supported uncompressed recent-tail dtypes for unified BlockPool tail slots.
#: `"bf16"` is bit-exact default; `"fp8"` halves `k_tail` on 70B+ at B >= 512 (Theorem 9a).
SUPPORTED_TAIL_DTYPES: Tuple[str, ...] = ("bf16", "fp8")

#: Environment variable selecting the recent-tail dtype when not passed explicitly.
TAIL_DTYPE_ENV_VAR = "VLLM_MANIFOLD_TAIL_DTYPE"


def resolve_tail_dtype(tail_dtype: Optional[str] = None) -> str:
    """Resolve recent-tail storage dtype (`"bf16"` default or `"fp8"` for high-batch 70B+)."""
    import os

    raw = (tail_dtype if tail_dtype is not None else os.environ.get(TAIL_DTYPE_ENV_VAR, "bf16"))
    norm = raw.strip().lower()
    if norm not in SUPPORTED_TAIL_DTYPES:
        raise ValueError(
            f"unsupported tail_dtype {raw!r}; expected one of {', '.join(SUPPORTED_TAIL_DTYPES)}"
        )
    return norm


def tail_torch_dtype(tail_dtype: Optional[str] = None) -> torch.dtype:
    """Map resolved `tail_dtype` (`"bf16"` / `"fp8"`) to its torch dtype."""
    norm = resolve_tail_dtype(tail_dtype)
    if norm == "fp8":
        return getattr(torch, "float8_e4m3fn", torch.uint8)
    return torch.bfloat16


def tail_blocks_per_seq(
    dtype: str,
    tail_dtype: Optional[str] = None,
    head_dim: Optional[int] = None,
) -> int:
    """Exact minimum unified-BlockPool blocks (`k_tail`) checked out per active sequence.

    Matches Theorem 9a: each quantized sub-block of `B=64` tokens occupies
    `B * bytes_per_head_per_token` bytes per head. Storing unsplit recent-tail tokens
    (`4 * D` B/tok in BF16 vs `2 * D` B/tok in FP8) inside checked-out blocks requires
    `ceil(exact_tail / floor(block_bytes / tail_tok_bytes))` blocks.
    """
    h = handler_for(dtype)
    cfg = h.cfg
    D = int(cfg.head_dim) if head_dim is None else int(head_dim)
    B = _cfg_sub_block(cfg)
    tail_tokens = _cfg_exact_tail(cfg)
    norm_tail = resolve_tail_dtype(tail_dtype)

    if D == int(cfg.head_dim):
        block_bytes_per_head = int(round(h.bytes_per_head_per_token() * B))
    else:
        from dataclasses import replace as _replace

        cfg_d = _replace(cfg, head_dim=D)
        block_bytes_per_head = int(round(cfg_d.bytes_per_head_per_token * B))

    tail_bytes_per_tok = (2 * D) if norm_tail == "fp8" else (4 * D)
    toks_per_block = block_bytes_per_head // tail_bytes_per_tok
    if toks_per_block < 1:
        raise ValueError(
            f"quantized block ({block_bytes_per_head} B/head) smaller than 1 {norm_tail} token ({tail_bytes_per_tok} B)"
        )
    return math.ceil(tail_tokens / toks_per_block)


def net_active_tokens(
    total_blocks: int,
    active_seqs: int,
    dtype: str,
    tail_dtype: Optional[str] = None,
    head_dim: Optional[int] = None,
) -> int:
    """Exact net active KV tokens under unified BlockPool admission (Theorem 9a)."""
    h = handler_for(dtype)
    B = _cfg_sub_block(h.cfg)
    k_tail = tail_blocks_per_seq(dtype, tail_dtype=tail_dtype, head_dim=head_dim)
    reserved = active_seqs * k_tail
    if reserved > total_blocks:
        raise ValueError(
            f"active_seqs={active_seqs} * k_tail={k_tail} ({reserved}) exceeds total_blocks={total_blocks}"
        )
    return (total_blocks - active_seqs * (k_tail - 1)) * B


def _cfg_sub_block(cfg: ManifoldKVConfig) -> int:
    """Tokens per DC sub-block (the v2 `sub_block` field; older names tolerated)."""
    for attr in ("sub_block", "sub_block_size", "block_size"):
        value = getattr(cfg, attr, None)
        if isinstance(value, int) and value > 0:
            return value
    return 64


def _cfg_exact_sinks(cfg: ManifoldKVConfig) -> int:
    """Leading BF16 tokens the serving layer keeps exact."""
    for attr in ("num_exact_sinks", "num_sinks", "n_sinks"):
        value = getattr(cfg, attr, None)
        if isinstance(value, int) and value >= 0:
            return value
    return DEFAULT_NUM_EXACT_SINKS


def _cfg_exact_tail(cfg: ManifoldKVConfig) -> int:
    """Trailing BF16 tokens kept out of the codec."""
    for attr in ("exact_tail", "tail_tokens", "lag"):
        value = getattr(cfg, attr, None)
        if isinstance(value, int) and value > 0:
            return value
    return DEFAULT_EXACT_TAIL


@dataclass(frozen=True)
class ManifoldKVDTypeHandler:
    """The object upstream vLLM's pluggable `kv_cache_dtype` registry receives.

    Deliberately duck-typed and dependency-free: upstream hook signatures move
    between vLLM releases, so the handler exposes the attributes/behaviours every
    published variant of the hook has asked for (`torch_dtype`, `is_quantized`,
    `bytes_per_head_per_token`, `kv_quant_mode` when `KVQuantMode.CUSTOM` exists)
    and nothing else.
    """

    dtype: str
    cfg: ManifoldKVConfig

    @property
    def preset(self) -> str:
        """Canonical preset name (`manifold_4b2b`)."""
        return self.dtype

    # -- what vLLM asks of a custom KV cache dtype -------------------------
    def torch_dtype(self) -> torch.dtype:
        """Physical dtype of the KV cache allocation (opaque packed bytes)."""
        return PACKED_TORCH_DTYPE

    def is_quantized(self) -> bool:
        return True

    def bytes_per_head_per_token(self) -> float:
        """Advertised K+V bytes per (head, token); K and V are interleaved in one region."""
        return float(self.cfg.bytes_per_head_per_token)

    @property
    def num_bits_key(self) -> int:
        return int(self.cfg.k_bits)

    @property
    def num_bits_value(self) -> int:
        return int(self.cfg.v_bits)

    @property
    def bits_per_coordinate(self) -> float:
        """Average bits per stored K-or-V coordinate, overhead included.

        `3.375` for `manifold_4b2b` at `D=128`; mirrors
        `ManifoldKVConfig.bits_per_weight` when the layout exposes it.
        """
        declared = getattr(self.cfg, "bits_per_weight", None)
        if isinstance(declared, (int, float)):
            return float(declared)
        return 8.0 * self.bytes_per_head_per_token() / (2.0 * float(self.cfg.head_dim))

    @property
    def compression_ratio(self) -> float:
        return float(self.cfg.compression_ratio)

    def bytes_per_token(self, num_kv_heads: int) -> float:
        return self.bytes_per_head_per_token() * float(num_kv_heads)

    def describe(self, num_kv_heads: int = 0) -> Dict[str, Any]:
        """One machine-readable row per `kv_cache_dtype`, used by docs and tests."""
        row: Dict[str, Any] = {
            "dtype": self.dtype,
            "name": self.cfg.name if hasattr(self.cfg, "name") else self.dtype,
            "k_bits": self.num_bits_key,
            "v_bits": self.num_bits_value,
            "asymmetric": self.num_bits_key != self.num_bits_value,
            "head_dim": int(self.cfg.head_dim),
            "sub_block": _cfg_sub_block(self.cfg),
            "num_exact_sinks": _cfg_exact_sinks(self.cfg),
            "bytes_per_head_per_token": self.bytes_per_head_per_token(),
            "bits_per_coordinate": self.bits_per_coordinate,
            "compression_ratio": self.compression_ratio,
        }
        if num_kv_heads:
            row["num_kv_heads"] = int(num_kv_heads)
            row["bytes_per_token"] = self.bytes_per_token(num_kv_heads)
        return row


def handler_for(dtype: str) -> ManifoldKVDTypeHandler:
    """Build a handler for a canonical preset name (no vLLM required)."""
    try:
        cfg = PRESETS[dtype]
    except KeyError:
        raise ValueError(
            "unknown ManifoldKV preset %r; expected one of %s"
            % (dtype, ", ".join(sorted(PRESETS)))
        ) from None
    return ManifoldKVDTypeHandler(dtype=dtype, cfg=cfg)


def page_geometry(
    num_kv_heads: int,
    dtype: str,
    sub_blocks_per_page: int = SUB_BLOCKS_PER_PAGE,
    num_sinks: Optional[int] = None,
    tail_dtype: Optional[str] = None,
) -> Dict[str, Any]:
    """Exact page geometry for one ManifoldKV page, in bytes.

    One page holds `sub_blocks_per_page` v2 sub-blocks of `cfg.sub_block_size`
    tokens, packed at the advertised rate, plus the exact BF16 sink rows that live
    outside the packed region.
    """
    h = handler_for(dtype)
    cfg = h.cfg
    sub_block = _cfg_sub_block(cfg)
    sinks = _cfg_exact_sinks(cfg) if num_sinks is None else int(num_sinks)
    resolved_tail = resolve_tail_dtype(tail_dtype)
    k_tail = tail_blocks_per_seq(dtype, tail_dtype=resolved_tail)
    tokens_per_page = sub_block * sub_blocks_per_page
    packed_bytes = h.bytes_per_token(num_kv_heads) * tokens_per_page
    sink_bytes = sinks * 2 * num_kv_heads * int(cfg.head_dim) * 2  # K+V in BF16
    total = packed_bytes + sink_bytes
    # vLLM unifies page sizes across attention groups; round up to 4 KiB.
    padded = math.ceil(total / 4096.0) * 4096
    return {
        "num_kv_heads": int(num_kv_heads),
        "sub_block_size": sub_block,
        "sub_blocks_per_page": int(sub_blocks_per_page),
        "block_size": tokens_per_page,
        "num_exact_sinks": sinks,
        "tail_dtype": resolved_tail,
        "tail_blocks_per_seq": k_tail,
        "packed_bytes": packed_bytes,
        "sink_bytes": float(sink_bytes),
        "page_bytes": total,
        "page_bytes_padded": float(padded),
        "effective_bytes_per_token": padded / tokens_per_page,
    }


if HAVE_VLLM:  # pragma: no cover - requires a vLLM install

    def make_kv_cache_specs(
        num_kv_heads: int,
        dtype: str,
        exact_block_size: int = 16,
        exact_dtype: Optional[torch.dtype] = None,
        tail_dtype: Optional[str] = None,
    ) -> Tuple[Any, Any]:
        """(packed full-attention spec, recent-tail spec) for the V1 cache manager.

        The recent 64-token tail defaults to exact BF16, or FP8 (`tail_dtype="fp8"`)
        for high-concurrency 70B+ serving (`k_tail` halved, Theorem 9a).
        """
        h = handler_for(dtype)
        resolved_tail = resolve_tail_dtype(tail_dtype)
        geom = page_geometry(num_kv_heads, dtype, tail_dtype=resolved_tail)
        resolved_torch_tail = (
            tail_torch_dtype(resolved_tail) if exact_dtype is None else exact_dtype
        )
        packed_spec = FullAttentionSpec(
            block_size=geom["block_size"],
            num_kv_heads=num_kv_heads,
            head_size=int(h.cfg.head_dim),
            head_size_v=int(h.cfg.head_dim),
            dtype=PACKED_TORCH_DTYPE,
            page_size_padded=geom["page_bytes_padded"],
        )
        tail_spec = SlidingWindowSpec(
            block_size=exact_block_size,
            num_kv_heads=num_kv_heads,
            head_size=int(h.cfg.head_dim),
            head_size_v=int(h.cfg.head_dim),
            dtype=resolved_torch_tail,
            sliding_window=int(geom["sub_block_size"]) + _cfg_exact_tail(h.cfg) + 256,
        )
        return packed_spec, tail_spec

    class ManifoldKVAttentionBackend(AttentionBackend):  # type: ignore[misc]
        """V1 attention backend stub for the packed ManifoldKV page format.

        Present so `--attention-backend MANIFOLD_KV` can resolve; the forward pass
        is dispatched to `manifold_kv.kernels`.
        """

        @staticmethod
        def get_name() -> str:
            return "MANIFOLD_KV"

        @classmethod
        def get_supported_head_sizes(cls) -> List[int]:
            return [128, 256, 512]

        @staticmethod
        def get_builder_cls() -> Any:
            return None

        @classmethod
        def get_supported_kernel_block_sizes(cls, kv_cache_spec: Any = None) -> List[Any]:
            if MultipleOf is None:  # pragma: no cover - defensive
                return []
            return [MultipleOf(SUB_BLOCKS_PER_PAGE * 64)]

else:

    def make_kv_cache_specs(*args: Any, **kwargs: Any) -> Any:  # noqa: D103
        raise RuntimeError(
            "make_kv_cache_specs() needs vLLM installed: pip install 'manifold-kv[vllm]'"
        )

    ManifoldKVAttentionBackend = None  # type: ignore[assignment]


__all__ = [
    "HAVE_VLLM",
    "VLLM_IMPORT_ERROR",
    "PACKED_TORCH_DTYPE",
    "SUB_BLOCKS_PER_PAGE",
    "DEFAULT_NUM_EXACT_SINKS",
    "DEFAULT_EXACT_TAIL",
    "SUPPORTED_TAIL_DTYPES",
    "TAIL_DTYPE_ENV_VAR",
    "resolve_tail_dtype",
    "tail_torch_dtype",
    "tail_blocks_per_seq",
    "net_active_tokens",
    "ManifoldKVDTypeHandler",
    "handler_for",
    "page_geometry",
    "make_kv_cache_specs",
    "ManifoldKVAttentionBackend",
]
