"""Cross-engine golden conformance & adversarial invariant tests for ManifoldKV."""
from __future__ import annotations

import json
from dataclasses import replace

import pytest
import torch

from manifold_kv.codec import (
    build_rotation,
    decode_subblock,
    encode_subblock,
    subblock_from_bytes,
    subblock_to_bytes,
    unpack_scale_with_gate,
)
from manifold_kv.conformance import (
    CONFORMANCE_HEAD_DIMS,
    build_conformance_cases,
    export_golden_vectors,
    fp8_mma_attention_reference,
    verify_engine_conformance,
    wire_sha256,
)
from manifold_kv.layout import PRESETS


@pytest.mark.parametrize("preset_name", list(PRESETS.keys()))
def test_conformance_all_presets_d128(preset_name: str) -> None:
    """All 10 shipped presets pass all 3 conformance gates at D=128."""
    report = verify_engine_conformance(preset_name, head_dim=128)
    assert report.passed
    assert report.cases_checked == 5
    assert report.apc_prefix_exact
    assert report.max_attn_abs_err < 1e-3
    assert report.max_fp8_mma_logit_ratio <= 1.0001


@pytest.mark.parametrize("head_dim", CONFORMANCE_HEAD_DIMS)
@pytest.mark.parametrize("preset_name", ["manifold_2b2b", "manifold_4b2b", "manifold_4b4b", "manifold_5b5b_fp16"])
def test_conformance_multidim_gqa_hybrid_mla(preset_name: str, head_dim: int) -> None:
    """Headline presets pass conformance across D=128 (GQA), D=256 (hybrid), D=512 (MLA)."""
    report = verify_engine_conformance(preset_name, head_dim=head_dim)
    assert report.passed
    assert report.apc_prefix_exact
    assert report.max_fp8_mma_logit_ratio <= 1.0001


def test_qwen25_bias_316_fp8_mma_bias_immunity() -> None:
    """Theorem 8c: FP8-E4M3 MMA on normalized residuals stays immune to bias=316.0."""
    cfg = PRESETS["manifold_4b2b"]
    R = build_rotation(cfg.head_dim, cfg.rotation_seed)
    cases = {c.name: c for c in build_conformance_cases(head_dim=128)}
    case = cases["qwen25_bias_316"]
    enc = encode_subblock(case.k, case.v, cfg, rotation=R)
    logits_fp8, logits_exact, ratio = fp8_mma_attention_reference(case.q, enc, cfg, rotation=R)
    assert ratio <= 1.0001
    # Bias=316 shifts raw logits by ~150+; FP8-MMA error must stay sub-0.25 (purely residual-scale)
    max_abs_diff = float((logits_fp8 - logits_exact).abs().max().item())
    assert max_abs_diff < 0.25, f"FP8-MMA leaked DC bias: diff={max_abs_diff}"


def test_needle_dc_gate_flips_on_opposite_sign_token() -> None:
    """Hostile needle opposing strong block DC flips bit-15 gate g_t = 0 while background stays 1."""
    cfg = PRESETS["manifold_2b2b"]
    R = build_rotation(cfg.head_dim, cfg.rotation_seed)
    cases = {c.name: c for c in build_conformance_cases(head_dim=128)}
    case = cases["needle_dc_gate_flip"]
    enc = encode_subblock(case.k, case.v, cfg, rotation=R)
    _, k_gate = unpack_scale_with_gate(enc.k_sc)
    assert int(k_gate[17, 0].item()) == 0
    assert int(k_gate[0, 0].item()) == 1


def test_all_zero_block_no_nan_no_negative_zero_gate() -> None:
    """Degenerate all-zero sub-block produces finite outputs and zero scales cleanly."""
    for name in ("manifold_1b1b", "manifold_2b2b", "manifold_4b2b", "manifold_5b5b_fp16"):
        cfg = PRESETS[name]
        R = build_rotation(cfg.head_dim, cfg.rotation_seed)
        cases = {c.name: c for c in build_conformance_cases(head_dim=128)}
        case = cases["all_zeros"]
        enc = encode_subblock(case.k, case.v, cfg, rotation=R)
        k_hat, v_hat = decode_subblock(enc, cfg, rotation=R)
        assert torch.isfinite(k_hat).all() and torch.isfinite(v_hat).all()
        assert float(k_hat.abs().max().item()) == 0.0
        assert float(v_hat.abs().max().item()) == 0.0


def test_external_engine_hook_catches_single_bit_corruption() -> None:
    """Adversarial check: verify_engine_conformance MUST reject even a 1-bit wire mismatch."""
    def corrupt_encoder(k, v, cfg, sink_mask):
        enc = encode_subblock(k, v, cfg, sink_mask=sink_mask)
        buf = subblock_to_bytes(enc, cfg).clone()
        buf[0, 0] ^= 1  # flip 1 single bit in k_codes
        return buf

    with pytest.raises(AssertionError, match="diverged by 1 bytes"):
        verify_engine_conformance("manifold_4b2b", head_dim=128, engine_encode_fn=corrupt_encoder)


def test_external_engine_hook_accepts_exact_roundtrip_engine() -> None:
    """A compliant external engine passing through wire bytes passes all 3 gates."""
    def exact_encoder(k, v, cfg, sink_mask):
        return subblock_to_bytes(encode_subblock(k, v, cfg, sink_mask=sink_mask), cfg)

    def exact_decoder(wire, cfg):
        return decode_subblock(subblock_from_bytes(wire, cfg), cfg)

    report = verify_engine_conformance(
        "manifold_4b2b",
        head_dim=128,
        engine_encode_fn=exact_encoder,
        engine_decode_fn=exact_decoder,
    )
    assert report.passed
    assert report.max_decode_abs_err == 0.0


def test_all_presets_strictly_smaller_than_fp8_and_int8() -> None:
    """Theorem 8b byte budget invariant: every shipped preset is strictly < FP8 (256 B) and INT8 (260 B)."""
    for name, cfg in PRESETS.items():
        b_tok = cfg.bytes_per_head_per_token
        assert b_tok < 256.0, f"{name}: {b_tok} B/head/tok not smaller than FP8 (256 B)"
        assert b_tok < 260.0, f"{name}: {b_tok} B/head/tok not smaller than INT8 (260 B)"
        assert cfg.compression_ratio > 2.9, f"{name}: ratio {cfg.compression_ratio} too low"


def test_export_golden_vectors_deterministic(tmp_path) -> None:
    """Golden binary export produces deterministic SHA-256 digests readable by C++/Zig/SYCL engines."""
    m1 = export_golden_vectors(
        tmp_path / "run1",
        presets=("manifold_2b2b", "manifold_4b2b", "manifold_4b4b"),
        head_dims=(128, 256),
    )
    m2 = export_golden_vectors(
        tmp_path / "run2",
        presets=("manifold_2b2b", "manifold_4b2b", "manifold_4b4b"),
        head_dims=(128, 256),
    )
    d1 = json.loads(m1.read_text())
    d2 = json.loads(m2.read_text())
    assert d1 == d2
    assert len(d1["entries"]) == 3 * 2 * 5
    for entry in d1["entries"]:
        raw = (tmp_path / "run1" / entry["file"]).read_bytes()
        t = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        assert wire_sha256(t) == entry["sha256"]
