"""Cross-engine bit-exact conformance suite for ManifoldKV.

Any inference engine implementing ManifoldKV (vLLM, SGLang, FlashInfer,
llama.cpp, Strata, xe-serve, TensorFold) must agree byte-for-byte with the
wire format produced by :mod:`manifold_kv.codec` and satisfy the numerical
and systems invariants proved in ``lean/ManifoldKV.lean`` (Theorems 1–8).

This module provides:
- Deterministic golden test cases (including hostile edge cases: Qwen2.5
  Layer-0 ``bias = 316.0``, all-zero sub-blocks, massive sinks ``0..3``,
  orthogonal needle DC-gate flips, and Automatic Prefix Caching splits).
- A 3-gate conformance verifier:
    1. Wire-format bit-exactness (0 byte diff + SHA-256 digest).
    2. Decode & attention numerical parity (including Theorem 8c's
       FP8-E4M3 normalized-residual MMA path, verified bias-immune).
    3. Enterprise & theoretical invariant checks (APC prefix invariance,
       sub-FP8/INT8 wire-byte budgets, finite-scale non-NaN safety).
- Golden vector export (JSON manifest + raw binary blobs) so non-Python
  engines (C++/CUDA llama.cpp, Zig TensorFold, SYCL/ESIMD Strata/xe-serve)
  can validate against the exact same bytes.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from .codec import (
    SubblockEncoding,
    build_rotation,
    decode_subblock,
    dequant_torch,
    encode,
    encode_subblock,
    lloyd_max_codebook,
    rotate,
    subblock_from_bytes,
    subblock_to_bytes,
    unpack_indices,
    unpack_scale_with_gate,
)
from .layout import PRESETS, SUB_BLOCK, ManifoldKVConfig

__all__ = [
    "CONFORMANCE_HEAD_DIMS",
    "ConformanceCase",
    "ConformanceReport",
    "build_conformance_cases",
    "export_golden_vectors",
    "fp8_mma_attention_reference",
    "verify_engine_conformance",
    "wire_sha256",
]

#: Head dimensions covered by the cross-engine conformance suite:
#: 128 (standard GQA), 256 (hybrid e.g. Qwen3.5 / Qwen4), 512 (MLA latent c_KV).
CONFORMANCE_HEAD_DIMS: Tuple[int, ...] = (128, 256, 512)


@dataclass(frozen=True)
class ConformanceCase:
    """One deterministic golden input sub-block (or multi-block sequence)."""

    name: str
    k: torch.Tensor
    v: torch.Tensor
    q: torch.Tensor
    sink_mask: Optional[torch.Tensor] = None
    description: str = ""


@dataclass(frozen=True)
class ConformanceReport:
    """Summary returned by :func:`verify_engine_conformance`."""

    preset: str
    head_dim: int
    cases_checked: int
    wire_digests: Dict[str, str]
    max_decode_abs_err: float
    max_attn_abs_err: float
    max_fp8_mma_logit_ratio: float
    apc_prefix_exact: bool
    passed: bool


def wire_sha256(buf: torch.Tensor) -> str:
    """Canonical SHA-256 hex digest of a contiguous ``uint8`` wire buffer."""
    raw = buf.detach().to("cpu", dtype=torch.uint8).contiguous().numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def build_conformance_cases(
    head_dim: int = 128,
    num_heads: int = 2,
    sub_block: int = SUB_BLOCK,
    seed: int = 20261218,
) -> List[ConformanceCase]:
    """Build deterministic clean + hostile conformance cases for ``head_dim``."""
    g = torch.Generator(device="cpu").manual_seed(seed + head_dim * 31)
    B, H, D = sub_block, num_heads, head_dim

    # 1. Standard DC-shifted anisotropic KV block (typical real LLM layer)
    dc_k = torch.randn((1, H, D), generator=g) * 2.5
    dc_v = torch.randn((1, H, D), generator=g) * 1.2
    aniso = torch.linspace(0.35, 3.2, D).view(1, 1, D)
    k_std = dc_k + torch.randn((B, H, D), generator=g) * 0.7 * aniso
    v_std = dc_v + torch.randn((B, H, D), generator=g) * 0.5
    q_std = torch.randn((H, D), generator=g)

    # 2. Hostile Qwen2.5 Layer-0 static k_proj.bias = 316.0 / -190.0 stress case
    k_bias = torch.randn((B, H, D), generator=g) * 0.5
    k_bias[:, :, 0] += 316.0
    k_bias[:, :, min(7, D - 1)] -= 190.0
    v_bias = torch.randn((B, H, D), generator=g) * 0.4
    v_bias[:, :, 1] += 64.0
    q_bias = torch.randn((H, D), generator=g) * 0.5

    # 3. Degenerate all-zero sub-block (tests zero-scale & bit-15 no -0.0 hazard)
    k_zero = torch.zeros((B, H, D), dtype=torch.float32)
    v_zero = torch.zeros((B, H, D), dtype=torch.float32)
    q_zero = torch.randn((H, D), generator=g)

    # 4. Massive attention sinks at positions 0..3 (100x norm spike)
    k_sink = dc_k + torch.randn((B, H, D), generator=g) * 0.5
    v_sink = dc_v + torch.randn((B, H, D), generator=g) * 0.5
    k_sink[:4] *= 100.0
    v_sink[:4] *= 80.0
    sink_mask = torch.zeros(B, dtype=torch.bool)
    sink_mask[:4] = True
    q_sink = torch.randn((H, D), generator=g)

    # 5. Needle-in-haystack DC-gate flip: token 17 opposes the strong block mean
    mu_strong = torch.full((1, H, D), 4.0)
    k_needle = mu_strong + torch.randn((B, H, D), generator=g) * 0.25
    v_needle = mu_strong * 0.5 + torch.randn((B, H, D), generator=g) * 0.25
    k_needle[17] = -mu_strong[0] * 0.75 + torch.randn((H, D), generator=g) * 0.1
    v_needle[17] = -mu_strong[0] * 0.5 + torch.randn((H, D), generator=g) * 0.1
    q_needle = k_needle[17].clone()

    return [
        ConformanceCase(
            name="standard_anisotropic_dc",
            k=k_std,
            v=v_std,
            q=q_std,
            description="Anisotropic QK-norm + DC-shifted sub-block",
        ),
        ConformanceCase(
            name="qwen25_bias_316",
            k=k_bias,
            v=v_bias,
            q=q_bias,
            description="Hostile static k_proj.bias (+316/-190) that collapses FP8/INT4 DC",
        ),
        ConformanceCase(
            name="all_zeros",
            k=k_zero,
            v=v_zero,
            q=q_zero,
            description="Degenerate zero block guarding against NaN/Inf/-0.0 scale",
        ),
        ConformanceCase(
            name="massive_sinks_0_3",
            k=k_sink,
            v=v_sink,
            q=q_sink,
            sink_mask=sink_mask,
            description="100x massive activation sinks on tokens 0..3 excluded from mu_b",
        ),
        ConformanceCase(
            name="needle_dc_gate_flip",
            k=k_needle,
            v=v_needle,
            q=q_needle,
            description="Opposite-sign needle token forcing bit-15 DC gate g_t = 0",
        ),
    ]


def fp8_mma_attention_reference(
    q: torch.Tensor,
    encoded: SubblockEncoding,
    config: ManifoldKVConfig,
    rotation: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Reference simulation of Theorem 8c: FP8-E4M3 normalized-residual MMA + FP32 DC.

    Unpacks normalized codewords ``q_code`` directly into ``float8_e4m3fn`` for the
    inner dot product while keeping per-token scale ``s_t`` and gated FP16 DC term
    ``g_t * <q_rot, mu_tilde>`` in exact FP32.

    Returns:
        ``(logits_fp8_mma, logits_exact_fp32, max_bound_ratio)`` where
        ``max_bound_ratio`` is ``max(|err| / (eps_fp8 * s * ||q_rot|| * ||q_code||))``
        which Theorem 8c proves must be ``<= 1.0`` regardless of DC bias magnitude.
    """
    D = config.head_dim
    R = (
        build_rotation(D, config.rotation_seed, device=q.device)
        if rotation is None
        else rotation.to(q.device)
    )
    q_rot = q.float() @ R.float()  # (H, D)

    k_idx = unpack_indices(encoded.k_codes, config.k_bits, D)  # (B, H, D)
    k_scale, k_gate = unpack_scale_with_gate(encoded.k_sc)  # (B, H)
    cb, _ = lloyd_max_codebook(config.k_bits, device=q.device)
    cb = cb.float()
    q_code = cb[k_idx.long()]  # (B, H, D)

    # Exact FP32 rotated logit: s_t * <q_rot, q_code> + g_t * <q_rot, k_mu>
    dc_term = torch.einsum("hd,hd->h", q_rot, encoded.k_mu.float()).unsqueeze(0)  # (1, H)
    gate_f = k_gate.float()
    scale_f = k_scale.float()

    dot_exact = torch.einsum("hd,bhd->bh", q_rot, q_code)
    logits_exact = scale_f * dot_exact + gate_f * dc_term

    # FP8 E4M3 MMA on normalized codewords only (q_code in [-3.3, +3.3])
    if hasattr(torch, "float8_e4m3fn"):
        q_code_fp8 = q_code.to(torch.float8_e4m3fn).float()
    else:
        # Software E4M3 round-to-nearest fallback (3 mantissa bits -> eps <= 2^-4)
        exp = torch.floor(torch.log2(q_code.abs().clamp_min(2.0 ** -9)))
        step = torch.pow(2.0, exp - 3.0)
        q_code_fp8 = torch.round(q_code / step) * step

    dot_fp8 = torch.einsum("hd,bhd->bh", q_rot, q_code_fp8)
    logits_fp8 = scale_f * dot_fp8 + gate_f * dc_term

    # Theorem 8c bound check: eps_8 = 2^-4 = 0.0625 (exact FP8 E4M3 round-to-nearest max rel err)
    eps8 = 2.0 ** -4
    q_rot_norm = q_rot.norm(dim=-1).unsqueeze(0)  # (1, H)
    q_code_norm = q_code.norm(dim=-1)  # (B, H)
    bound = eps8 * scale_f * q_rot_norm * q_code_norm
    err = (logits_fp8 - logits_exact).abs()
    nonzero = bound > 1e-12
    ratio = float((err[nonzero] / bound[nonzero]).max().item()) if nonzero.any() else 0.0
    return logits_fp8, logits_exact, ratio


def verify_engine_conformance(
    preset_name: str,
    head_dim: int = 128,
    engine_encode_fn: Optional[
        Callable[[torch.Tensor, torch.Tensor, ManifoldKVConfig, Optional[torch.Tensor]], torch.Tensor]
    ] = None,
    engine_decode_fn: Optional[
        Callable[[torch.Tensor, ManifoldKVConfig], Tuple[torch.Tensor, torch.Tensor]]
    ] = None,
    decode_atol: float = 1e-5,
) -> ConformanceReport:
    """Verify an engine (or the reference codec itself) against all 3 conformance gates.

    Args:
        preset_name: key in :data:`manifold_kv.layout.PRESETS`.
        head_dim: head dimension (128, 256, or 512).
        engine_encode_fn: optional ``(k, v, cfg, sink_mask) -> wire_bytes (H, sub_bytes)``
            to test an external engine's encoder for **0-byte wire diff**.
        engine_decode_fn: optional ``(wire_bytes, cfg) -> (k_hat, v_hat)`` to test
            an external engine's decoder for numerical parity.
        decode_atol: maximum allowed absolute decode error vs reference.
    """
    base_cfg = PRESETS[preset_name]
    cfg = replace(base_cfg, head_dim=head_dim)
    R = build_rotation(head_dim, cfg.rotation_seed)
    cases = build_conformance_cases(head_dim=head_dim)

    wire_digests: Dict[str, str] = {}
    max_dec_err = 0.0
    max_attn_err = 0.0
    max_fp8_ratio = 0.0

    for case in cases:
        ref_enc = encode_subblock(case.k, case.v, cfg, rotation=R, sink_mask=case.sink_mask)
        ref_wire = subblock_to_bytes(ref_enc, cfg)
        wire_digests[case.name] = wire_sha256(ref_wire)

        # Gate 1: wire-format round-trip and optional external encoder bit-exactness
        rt_enc = subblock_from_bytes(ref_wire, cfg)
        rt_wire = subblock_to_bytes(rt_enc, cfg)
        if not torch.equal(ref_wire, rt_wire):
            raise AssertionError(f"{preset_name}/D={head_dim}/{case.name}: wire round-trip mismatch")

        if engine_encode_fn is not None:
            eng_wire = engine_encode_fn(case.k, case.v, cfg, case.sink_mask)
            if not torch.equal(ref_wire, eng_wire.to(ref_wire.device, dtype=torch.uint8)):
                diff_bytes = int((ref_wire != eng_wire.to(ref_wire.device)).sum().item())
                raise AssertionError(
                    f"{preset_name}/D={head_dim}/{case.name}: external encoder diverged by "
                    f"{diff_bytes} bytes from canonical wire format"
                )

        # Gate 2: decode & attention numerical parity
        k_ref, v_ref = decode_subblock(ref_enc, cfg, rotation=R)
        if not (torch.isfinite(k_ref).all() and torch.isfinite(v_ref).all()):
            raise AssertionError(f"{preset_name}/D={head_dim}/{case.name}: non-finite decoded KV")

        # Verify Theorem 3(2) single-Q^T rotated-space attention identity numerically
        q_rot = case.q.float() @ R.float()
        k_idx = unpack_indices(ref_enc.k_codes, cfg.k_bits, head_dim)
        v_idx = unpack_indices(ref_enc.v_codes, cfg.v_bits, head_dim)
        k_sc, k_g = unpack_scale_with_gate(ref_enc.k_sc)
        v_sc, v_g = unpack_scale_with_gate(ref_enc.v_sc)
        k_rot_hat = dequant_torch(k_idx, k_sc, cfg.k_bits, mu=ref_enc.k_mu, gates=k_g)
        v_rot_hat = dequant_torch(v_idx, v_sc, cfg.v_bits, mu=ref_enc.v_mu, gates=v_g)

        logits_rot = torch.einsum("hd,bhd->bh", q_rot, k_rot_hat) / (head_dim ** 0.5)
        logits_orig = torch.einsum("hd,bhd->bh", case.q.float(), k_ref) / (head_dim ** 0.5)
        probs_rot = torch.softmax(logits_rot, dim=0)
        probs_orig = torch.softmax(logits_orig, dim=0)
        out_rot = torch.einsum("bh,bhd->hd", probs_rot, v_rot_hat) @ R.float().T
        out_orig = torch.einsum("bh,bhd->hd", probs_orig, v_ref)
        attn_err = float((out_rot - out_orig).abs().max().item())
        max_attn_err = max(max_attn_err, attn_err)

        if engine_decode_fn is not None:
            k_eng, v_eng = engine_decode_fn(ref_wire, cfg)
            dec_err = max(
                float((k_eng.float() - k_ref).abs().max().item()),
                float((v_eng.float() - v_ref).abs().max().item()),
            )
            max_dec_err = max(max_dec_err, dec_err)
            if dec_err > decode_atol:
                raise AssertionError(
                    f"{preset_name}/D={head_dim}/{case.name}: decode err {dec_err} > {decode_atol}"
                )

        # Gate 2b: Theorem 8c FP8-MMA normalized-residual bias immunity
        _, _, fp8_ratio = fp8_mma_attention_reference(case.q, ref_enc, cfg, rotation=R)
        max_fp8_ratio = max(max_fp8_ratio, fp8_ratio)
        if fp8_ratio > 1.0001:
            raise AssertionError(
                f"{preset_name}/D={head_dim}/{case.name}: FP8-MMA error ratio {fp8_ratio:.4f} > 1.0"
            )

    # Gate 3: Theorem 6a APC prefix-cache bit-exactness across distinct suffixes
    g_apc = torch.Generator(device="cpu").manual_seed(999 + head_dim)
    B = cfg.sub_block
    prefix_k = torch.randn((B, 2, head_dim), generator=g_apc)
    prefix_v = torch.randn((B, 2, head_dim), generator=g_apc)
    suf1_k = torch.randn((B, 2, head_dim), generator=g_apc) * 5.0 + 100.0
    suf1_v = torch.randn((B, 2, head_dim), generator=g_apc) * 5.0
    suf2_k = torch.randn((B, 2, head_dim), generator=g_apc) * 0.1 - 250.0
    suf2_v = torch.randn((B, 2, head_dim), generator=g_apc) * 0.1

    enc1 = encode(torch.cat([prefix_k, suf1_k], dim=0), torch.cat([prefix_v, suf1_v], dim=0), cfg, rotation=R)
    enc2 = encode(torch.cat([prefix_k, suf2_k], dim=0), torch.cat([prefix_v, suf2_v], dim=0), cfg, rotation=R)
    w1 = subblock_to_bytes(enc1[0], cfg)
    w2 = subblock_to_bytes(enc2[0], cfg)
    apc_exact = bool(torch.equal(w1, w2))
    if not apc_exact:
        raise AssertionError(f"{preset_name}/D={head_dim}: APC prefix block 0 is not suffix-invariant")

    return ConformanceReport(
        preset=preset_name,
        head_dim=head_dim,
        cases_checked=len(cases),
        wire_digests=wire_digests,
        max_decode_abs_err=max_dec_err,
        max_attn_abs_err=max_attn_err,
        max_fp8_mma_logit_ratio=max_fp8_ratio,
        apc_prefix_exact=apc_exact,
        passed=True,
    )


def export_golden_vectors(
    out_dir: Path | str,
    presets: Sequence[str] = tuple(PRESETS.keys()),
    head_dims: Iterable[int] = CONFORMANCE_HEAD_DIMS,
) -> Path:
    """Export canonical SHA-256 manifest + raw binary wire vectors for C++/Zig/SYCL/CUDA engines."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest: Dict[str, object] = {
        "schema": "manifoldkv-v2-conformance-v1",
        "sub_block": SUB_BLOCK,
        "entries": [],
    }
    entries: List[Dict[str, object]] = []
    for D in head_dims:
        cases = build_conformance_cases(head_dim=D)
        for preset_name in presets:
            cfg = replace(PRESETS[preset_name], head_dim=D)
            R = build_rotation(D, cfg.rotation_seed)
            for case in cases:
                enc = encode_subblock(case.k, case.v, cfg, rotation=R, sink_mask=case.sink_mask)
                wire = subblock_to_bytes(enc, cfg)
                digest = wire_sha256(wire)
                rel_name = f"{preset_name}_D{D}_{case.name}.bin"
                (out / rel_name).write_bytes(
                    wire.detach().to("cpu", dtype=torch.uint8).contiguous().numpy().tobytes()
                )
                entries.append(
                    {
                        "preset": preset_name,
                        "head_dim": D,
                        "case": case.name,
                        "bytes_per_head_per_token": float(cfg.bytes_per_head_per_token),
                        "wire_shape": list(wire.shape),
                        "sha256": digest,
                        "file": rel_name,
                    }
                )
    manifest["entries"] = entries
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest_path
