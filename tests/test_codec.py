"""Codec correctness tests for ManifoldKV v2.

Covers the three things that can silently break a KV codec: the codebook, the
scale/gate packing, and the encoder/decoder agreeing byte for byte on the v2 layout.
CPU only, no Triton, no vLLM.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, pre-install

import pytest  # noqa: E402
import torch  # noqa: E402

from manifold_kv import codec
from manifold_kv.layout import ManifoldKVConfig, PRESETS, subblock_layout

HEAD_DIM = 128
SUB_BLOCK = 64
NUM_HEADS = 2


def rel_mse(reference: torch.Tensor, approx: torch.Tensor) -> float:
    return float((reference - approx).square().sum() / reference.square().sum())


@pytest.fixture(scope="module")
def kv_pair() -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(3)
    k = torch.randn(2 * SUB_BLOCK, NUM_HEADS, HEAD_DIM)
    v = torch.randn(2 * SUB_BLOCK, NUM_HEADS, HEAD_DIM)
    return k, v


# ---------------------------------------------------------------------- codebook
@pytest.mark.parametrize("bits", [1, 2, 3, 4, 5])
def test_codebook_shape_symmetry_and_ordering(bits):
    cb, thr = codec.lloyd_max_codebook(bits)
    assert cb.shape == (1 << bits,)
    assert thr.shape == ((1 << bits) - 1,)
    assert cb.dtype == thr.dtype == torch.float32
    # Symmetric, strictly increasing, zero-mean.
    assert torch.allclose(cb, -cb.flip(0), atol=1e-9)
    assert bool((cb[1:] > cb[:-1]).all())
    assert float(cb.mean()) == pytest.approx(0.0, abs=1e-6)
    assert float(thr.mean()) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("bits", [1, 2, 3, 4, 5])
def test_thresholds_are_midpoints(bits):
    cb, thr = codec.lloyd_max_codebook(bits)
    expected = 0.5 * (cb[:-1] + cb[1:])
    assert torch.allclose(thr, expected, atol=0.0)


@pytest.mark.parametrize("bits", [1, 2, 3, 4, 5])
def test_codebook_achieves_theoretical_lloyd_max_distortion(bits):
    """The table must be the optimal N(0,1) quantiser for its width.

    This is what catches a mistyped centroid: a single-digit error shows up as a
    measurably worse MSE than ``LM_DELTA[bits]``, since no quantiser can beat it.
    """
    torch.manual_seed(0)
    z = torch.randn(200_000)
    cb, thr = codec.lloyd_max_codebook(bits)
    mse = float((z - cb[torch.bucketize(z, thr)]).square().mean())
    assert mse >= codec.LM_DELTA[bits] * 0.995
    assert mse <= codec.LM_DELTA[bits] * 1.02


def test_two_bit_centroids_match_the_kernel_zero_lut_constants():
    """The algebraic 2-bit reconstruction in the Triton kernels hard-codes these."""
    cb, _ = codec.lloyd_max_codebook(2)
    expected = [-1.51041761, -0.45278003, 0.45278003, 1.51041761]
    assert cb.tolist() == pytest.approx(expected, abs=1e-6)


def test_codebook_rejects_unsupported_widths():
    with pytest.raises(ValueError, match="unsupported bit width"):
        codec.lloyd_max_codebook(6)


def test_quantize_dequantize_agree():
    cb, _ = codec.lloyd_max_codebook(3)
    values = torch.linspace(-4, 4, 101)
    codes = codec.quantize_lloyd_max(values, 3)
    assert int(codes.min()) >= 0 and int(codes.max()) <= 7
    assert torch.allclose(codec.dequantize_lloyd_max(codes, 3), cb[codes])


# ---------------------------------------------------------------------- rotation
def test_rotation_is_orthonormal():
    r = codec.build_rotation(HEAD_DIM, 1337)
    assert r.shape == (HEAD_DIM, HEAD_DIM) and r.dtype == torch.float32
    ident = r @ r.T
    assert torch.allclose(ident, torch.eye(HEAD_DIM), atol=1e-4)


def test_rotation_is_deterministic_and_seeded():
    a = codec.build_rotation(64, 1337)
    b = codec.build_rotation(64, 1337)
    c = codec.build_rotation(64, 4242)
    assert torch.equal(a, b), "rotation must be reproducible from (head_dim, seed)"
    assert not torch.equal(a, c)


def test_rotation_rejects_non_power_of_two():
    with pytest.raises(ValueError, match="power of two"):
        codec.build_rotation(96)


def test_rotate_unrotate_roundtrip():
    r = codec.build_rotation(HEAD_DIM, 1337)
    x = torch.randn(8, NUM_HEADS, HEAD_DIM)
    assert torch.allclose(codec.unrotate(codec.rotate(x, r), r), x, atol=1e-4)
    # The rotation is energy preserving, so a DC mean stays a DC mean.
    assert codec.rotate(x, r).square().sum(dim=-1) == pytest.approx(
        x.square().sum(dim=-1), rel=1e-5
    )


# ------------------------------------------------------------------ scale + gate
def test_pack_scale_with_gate_roundtrip():
    torch.manual_seed(0)
    scale = torch.rand(32, NUM_HEADS) * 4 + 1e-3
    gate = torch.randint(0, 2, (32, NUM_HEADS), dtype=torch.int32)
    packed = codec.pack_scale_with_gate(scale, gate)
    assert packed.shape == scale.shape
    assert packed.dtype == torch.uint16
    got_scale, got_gate = codec.unpack_scale_with_gate(packed)
    assert torch.equal(got_gate, gate.to(torch.float32))
    # Exact FP16 round trip of the magnitude, not the float32 input.
    assert torch.equal(
        got_scale, scale.to(torch.float16).float()
    ), "scale must survive as the FP16 value that is actually on the wire"


def test_gate_occupies_only_bit_15():
    scale = torch.tensor([[0.5, 3.0]])
    zero = codec.pack_scale_with_gate(scale, torch.zeros((1, 2), dtype=torch.int32))
    one = codec.pack_scale_with_gate(scale, torch.ones((1, 2), dtype=torch.int32))
    z = zero.to(torch.int32)
    o = one.to(torch.int32)
    assert int(z.max()) < (1 << 15)
    assert int(o.min()) >= (1 << 15)
    assert int((o ^ z).max()) == 1 << 15
    # A reader that ignores the gate still gets the right magnitude.
    assert torch.equal((z & 0x7FFF), (o & 0x7FFF))


def test_fp16_scale_sign_bit_is_free_for_the_gate():
    """A negative input still occupies 0 extra bytes: only |scale| is stored."""
    packed = codec.pack_scale_with_gate(torch.tensor([[-2.0]]), torch.tensor([[1]]))
    magnitude, gate = codec.unpack_scale_with_gate(packed)
    assert float(magnitude) == 2.0
    assert float(gate) == 1.0


def test_scale_is_clamped_to_the_fp16_range():
    packed = codec.pack_scale_with_gate(torch.tensor([[1e9]]))
    magnitude, gate = codec.unpack_scale_with_gate(packed)
    assert float(magnitude) == 65504.0
    assert float(gate) == 0.0


# --------------------------------------------------------------------- DC mean/gate
def test_dc_gate_decision_matches_bruteforce():
    torch.manual_seed(1)
    mu = torch.randn(NUM_HEADS, HEAD_DIM)
    # First half is DC-dominated (gate on), second half is not (gate off).
    x = mu.unsqueeze(0) + torch.randn(8, NUM_HEADS, HEAD_DIM) * 0.5
    x = torch.cat([x, torch.randn(8, NUM_HEADS, HEAD_DIM) * 6.0], dim=0)
    got = codec.dc_gate_decision(x, mu)
    assert got.shape == (16, NUM_HEADS) and got.dtype == torch.uint8
    expected = (
        (x - mu).square().sum(-1) < x.square().sum(-1)
    ).to(torch.uint8)
    assert torch.equal(got, expected)
    # Someone must actually be using the DC mean, or the gate is dead code.
    assert int(got.min()) == 0 and int(got.max()) == 1


def test_dc_subblock_mean_excludes_sink_rows():
    x = torch.randn(SUB_BLOCK, NUM_HEADS, HEAD_DIM)
    sink = torch.zeros(SUB_BLOCK, dtype=torch.bool)
    sink[:4] = True
    x[:4] += 40.0  # massive activations that must not move the block centre
    got = codec.dc_subblock_mean(x, sink)
    expected = x[4:].mean(dim=0).to(torch.float16)
    assert torch.equal(got, expected)


def test_dc_subblock_mean_median_guard_drops_outliers():
    torch.manual_seed(2)
    x = torch.randn(SUB_BLOCK, NUM_HEADS, HEAD_DIM)
    x[7] *= 25.0
    guarded = codec.dc_subblock_mean(x, None, outlier_factor=3.0)
    keep = torch.ones(SUB_BLOCK, dtype=torch.bool)
    keep[7] = False
    reference = x[keep].mean(dim=0).to(torch.float16)
    assert torch.equal(guarded, reference)
    plain = codec.dc_subblock_mean(x, None, outlier_factor=None)
    assert not torch.equal(plain, guarded)


def test_dc_subblock_mean_is_fp16_on_the_wire():
    x = torch.randn(SUB_BLOCK, NUM_HEADS, HEAD_DIM)
    mu = codec.dc_subblock_mean(x)
    assert mu.dtype == torch.float16 and mu.shape == (NUM_HEADS, HEAD_DIM)
    assert torch.equal(mu.float(), mu.float().to(torch.float16).float())


# ------------------------------------------------------------------- scale estimators
def test_projection_scale_satisfies_prop1_identity():
    """s_t* = ||y||^2 / <y, c> must satisfy <y, s_t* c> = ||y||^2 exactly."""
    torch.manual_seed(4)
    residual = torch.randn(8, NUM_HEADS, HEAD_DIM)
    codes, scale = codec._quantize_rows(residual, 4, use_proj_exact=True, unbiased=False)
    cb, _ = codec.lloyd_max_codebook(4)
    lhs = (residual * cb[codes]).sum(-1) * scale
    rhs = residual.square().sum(-1)
    assert torch.allclose(lhs, rhs, rtol=1e-5)


def test_ols_unbiased_scale_is_exactly_the_debiased_ols():
    """Same codes, same direction, scale only differs by 1/(1 - delta_bits)."""
    torch.manual_seed(5)
    residual = torch.randn(8, NUM_HEADS, HEAD_DIM)
    codes_a, scale_a = codec._quantize_rows(residual, 2, False, False)
    codes_b, scale_b = codec._quantize_rows(residual, 2, False, True)
    assert torch.equal(codes_a, codes_b), "the scale estimator must not change the codes"
    expected = scale_a / (1.0 - codec.LM_DELTA[2])
    assert torch.allclose(scale_b, expected, rtol=1e-5)


# ---------------------------------------------------------------- encode / decode
def test_4b2b_roundtrip_shapes_dtypes_and_error(kv_pair):
    k, v = kv_pair
    cfg = PRESETS["manifold_4b2b"]
    blocks = codec.encode(k, v, cfg)
    assert len(blocks) == 2
    b = blocks[0]
    assert b.k_codes.shape == (SUB_BLOCK, NUM_HEADS, HEAD_DIM * 4 // 8)
    assert b.v_codes.shape == (SUB_BLOCK, NUM_HEADS, HEAD_DIM * 2 // 8)
    assert b.k_codes.dtype == b.v_codes.dtype == torch.uint8
    assert b.k_sc.shape == (SUB_BLOCK, NUM_HEADS)
    assert b.k_sc.dtype == b.v_sc.dtype == torch.uint16
    assert b.k_mu.shape == (NUM_HEADS, HEAD_DIM)
    assert b.k_mu.dtype == b.v_mu.dtype == torch.float16

    k_dq, v_dq = codec.decode(blocks, cfg)
    assert k_dq.shape == k.shape and v_dq.shape == v.shape
    err_k = rel_mse(k, k_dq)
    err_v = rel_mse(v, v_dq)
    assert err_k < 0.02, f"4-bit keys should be near the 0.0095 distortion, got {err_k}"
    assert err_v < 0.20, f"2-bit values should be near the 0.1175 distortion, got {err_v}"
    # The asymmetric preset must actually be asymmetric on the wire.
    assert err_v > 4 * err_k


def test_asymmetric_bit_allocation_is_independent(kv_pair):
    """4 bits on K leave V untouched: 4b2b/2b4b errors are cross-equal per side."""
    k, v = kv_pair
    cfg_4b2b = PRESETS["manifold_4b2b"]
    cfg_2b4b = ManifoldKVConfig("manifold_2b4b", 2, 4)
    k_a, v_a = codec.decode(codec.encode(k, v, cfg_4b2b), cfg_4b2b)
    k_b, v_b = codec.decode(codec.encode(k, v, cfg_2b4b), cfg_2b4b)
    err_k4, err_v2 = rel_mse(k, k_a), rel_mse(v, v_a)
    err_k2, err_v4 = rel_mse(k, k_b), rel_mse(v, v_b)
    # Spending the bits on the side that needs them is the whole point.
    assert err_k4 < err_k2
    assert err_v4 < err_v2
    # Cross-side errors match to within the scale-estimator gap (K uses the exact
    # projection scale, V the OLS one, so they are close but not identical).
    assert err_k4 == pytest.approx(err_v4, rel=0.2)
    assert err_k2 == pytest.approx(err_v2, rel=0.2)


def test_more_bits_never_hurt_the_roundtrip(kv_pair):
    k, v = kv_pair
    errors = {}
    for name in ("manifold_2b2b", "manifold_3b3b", "manifold_4b4b", "manifold_5b5b_fp16"):
        cfg = PRESETS[name]
        k_dq, v_dq = codec.decode(codec.encode(k, v, cfg), cfg)
        errors[name] = rel_mse(k, k_dq)
    ordered = ["manifold_2b2b", "manifold_3b3b", "manifold_4b4b", "manifold_5b5b_fp16"]
    values = [errors[n] for n in ordered]
    assert values == sorted(values, reverse=True), errors


@pytest.mark.parametrize("name", sorted(PRESETS))
def test_every_preset_roundtrips_within_its_distortion_budget(name, kv_pair):
    k, v = kv_pair
    cfg = PRESETS[name]
    k_dq, v_dq = codec.decode(codec.encode(k, v, cfg), cfg)
    for side, reference, approx, bits in (
        ("K", k, k_dq, cfg.k_bits),
        ("V", v, v_dq, cfg.v_bits),
    ):
        err = rel_mse(reference, approx)
        assert 0.0 < err < codec.LM_DELTA[bits] * 2.0, (
            f"{name} {side}: relative MSE {err:.5f} is outside the "
            f"{bits}-bit Lloyd-Max budget"
        )
        assert torch.isfinite(approx).all()


def test_use_dc_gate_false_stores_zero_gates(kv_pair):
    k, v = kv_pair
    cfg = ManifoldKVConfig("manifold_4b2b_nogate", 4, 2, use_dc_gate=False)
    blocks = codec.encode(k, v, cfg)
    _, k_gate = codec.unpack_scale_with_gate(blocks[0].k_sc)
    assert float(k_gate.abs().sum()) == 0.0
    k_dq, _ = codec.decode(blocks, cfg)
    assert rel_mse(k, k_dq) < 0.05


def test_dc_gate_is_used_on_dc_heavy_data():
    """A shared DC component must drive the gate on, otherwise it is dead code."""
    torch.manual_seed(6)
    dc = torch.randn(1, NUM_HEADS, HEAD_DIM)
    k = dc + torch.randn(SUB_BLOCK, NUM_HEADS, HEAD_DIM) * 0.7
    v = dc + torch.randn(SUB_BLOCK, NUM_HEADS, HEAD_DIM) * 0.7
    cfg = PRESETS["manifold_4b2b"]
    blocks = codec.encode(k, v, cfg)
    _, k_gate = codec.unpack_scale_with_gate(blocks[0].k_sc)
    assert float(k_gate.mean()) > 0.9
    k_dq, v_dq = codec.decode(blocks, cfg)
    # Centring a shared DC is what makes the 2-bit Values tolerable here.
    assert rel_mse(v, v_dq) < codec.LM_DELTA[2]


def test_float16_and_bfloat16_inputs_are_accepted():
    torch.manual_seed(7)
    k = torch.randn(SUB_BLOCK, NUM_HEADS, HEAD_DIM)
    v = torch.randn(SUB_BLOCK, NUM_HEADS, HEAD_DIM)
    cfg = PRESETS["manifold_2b2b"]
    k_ref, v_ref = codec.decode(codec.encode(k, v, cfg), cfg)
    err_ref = rel_mse(k, k_ref)
    for dtype in (torch.float16, torch.bfloat16):
        blocks = codec.encode(k.to(dtype), v.to(dtype), cfg)
        assert blocks[0].k_codes.dtype == torch.uint8
        k_dq, _ = codec.decode(blocks, cfg)
        # Casting the input costs a rounding step, not a different format.
        assert rel_mse(k, k_dq) == pytest.approx(err_ref, rel=0.15)


def test_head_dim_256_geometry():
    torch.manual_seed(8)
    D = 256
    cfg = PRESETS["manifold_4b2b"].with_geometry(D)
    k = torch.randn(SUB_BLOCK, NUM_HEADS, D)
    v = torch.randn(SUB_BLOCK, NUM_HEADS, D)
    blocks = codec.encode(k, v, cfg)
    assert blocks[0].k_codes.shape == (SUB_BLOCK, NUM_HEADS, D * 4 // 8)
    assert blocks[0].byte_size == cfg.subblock_bytes() == 64 * 212
    k_dq, v_dq = codec.decode(blocks, cfg)
    assert rel_mse(k, k_dq) < 0.02 and rel_mse(v, v_dq) < 0.20


# ------------------------------------------------------------------- wire bytes
def test_subblock_byte_size_matches_declared_layout(kv_pair):
    k, v = kv_pair
    for name, cfg in PRESETS.items():
        block = codec.encode(k[:SUB_BLOCK], v[:SUB_BLOCK], cfg)[0]
        assert block.byte_size == cfg.subblock_bytes(), name
        assert block.byte_size == subblock_layout(HEAD_DIM, cfg, SUB_BLOCK)["total"][1]


def test_wire_bytes_roundtrip_is_bit_exact(kv_pair):
    k, v = kv_pair
    cfg = PRESETS["manifold_4b2b"]
    block = codec.encode(k[:SUB_BLOCK], v[:SUB_BLOCK], cfg)[0]
    buf = codec.subblock_to_bytes(block, cfg)
    assert buf.dtype == torch.uint8
    assert buf.shape == (NUM_HEADS, cfg.subblock_bytes())
    restored = codec.subblock_from_bytes(buf, cfg)
    assert torch.equal(restored.k_codes, block.k_codes)
    assert torch.equal(restored.v_codes, block.v_codes)
    assert torch.equal(restored.k_sc, block.k_sc)
    assert torch.equal(restored.v_sc, block.v_sc)
    assert torch.equal(restored.k_mu, block.k_mu)
    assert torch.equal(restored.v_mu, block.v_mu)
    k_ref, v_ref = codec.decode_subblock(block, cfg)
    k_got, v_got = codec.decode_subblock(restored, cfg)
    assert torch.equal(k_got, k_ref) and torch.equal(v_got, v_ref)


def test_wire_fields_sit_at_the_declared_offsets(kv_pair):
    k, v = kv_pair
    cfg = PRESETS["manifold_4b2b"]
    block = codec.encode(k[:SUB_BLOCK], v[:SUB_BLOCK], cfg)[0]
    buf = codec.subblock_to_bytes(block, cfg)
    offs = subblock_layout(HEAD_DIM, cfg, SUB_BLOCK)
    k_pack = HEAD_DIM * cfg.k_bits // 8
    head = 0
    # First code row of head 0 lives at the head of the k_codes field.
    assert torch.equal(
        buf[head, :k_pack], block.k_codes[0, head]
    )
    start, end = offs["k_sc"]
    assert torch.equal(
        buf[head, start:end].view(torch.uint16), block.k_sc[:, head]
    )
    start, end = offs["k_mu"]
    assert torch.equal(
        buf[head, start:end].view(torch.float16), block.k_mu[head]
    )
    # Nothing outside the declared fields is written.
    assert offs["total"][1] == buf.shape[-1]


def test_gate_bit_changes_the_decoded_value_by_mu(kv_pair):
    """Decode must add mu * gate: flipping bit 15 adds exactly the DC mean."""
    k, v = kv_pair
    cfg = PRESETS["manifold_4b2b"]
    block = codec.encode(k[:SUB_BLOCK], v[:SUB_BLOCK], cfg)[0]
    _, gate = codec.unpack_scale_with_gate(block.k_sc)
    assert float(gate.mean()) > 0, "test needs at least one gated token"

    flipped = codec.SubblockEncoding(
        k_codes=block.k_codes,
        v_codes=block.v_codes,
        k_sc=block.k_sc ^ torch.tensor(1 << 15, dtype=torch.uint16),
        v_sc=block.v_sc,
        k_mu=block.k_mu,
        v_mu=block.v_mu,
        length=block.length,
    )
    rotation = codec.build_rotation(HEAD_DIM, cfg.rotation_seed)
    k_a, _ = codec.decode_subblock(block, cfg, rotation=rotation)
    k_b, _ = codec.decode_subblock(flipped, cfg, rotation=rotation)
    delta = k_a - k_b
    # Flipping bit 15 maps gate -> 1 - gate, so the decode difference is exactly
    # (2g - 1) * mu expressed back in the original basis.
    sign = (2.0 * gate.unsqueeze(-1) - 1.0).to(torch.float32)
    expected = sign * codec.unrotate(block.k_mu.float(), rotation).unsqueeze(0)
    assert torch.allclose(delta, expected, atol=1e-4)


def test_dequant_torch_matches_the_manual_formula():
    torch.manual_seed(9)
    bits = 3
    cb, _ = codec.lloyd_max_codebook(bits)
    codes = torch.randint(0, 1 << bits, (4, NUM_HEADS, HEAD_DIM))
    scales = torch.rand(4, NUM_HEADS) + 0.1
    gates = torch.randint(0, 2, (4, NUM_HEADS))
    mu = torch.randn(NUM_HEADS, HEAD_DIM).to(torch.float16)
    got = codec.dequant_torch(codes, scales, bits, mu=mu, gates=gates)
    expected = cb[codes] * scales.unsqueeze(-1) + (
        gates.unsqueeze(-1).float() * mu.float()
    )
    assert torch.allclose(got, expected)
    # Without mu/gates it is the plain scaled centroid.
    plain = codec.dequant_torch(codes, scales, codebook=cb)
    assert torch.allclose(plain, cb[codes] * scales.unsqueeze(-1))


def test_dequant_torch_requires_bits_or_codebook():
    codes = torch.zeros((1, 1, 8), dtype=torch.int64)
    with pytest.raises(ValueError, match="bits or codebook"):
        codec.dequant_torch(codes, torch.ones((1, 1)))


# --------------------------------------------------------------------- validation
def test_encode_requires_whole_subblocks():
    k = torch.randn(SUB_BLOCK + 1, NUM_HEADS, HEAD_DIM)
    v = torch.randn(SUB_BLOCK + 1, NUM_HEADS, HEAD_DIM)
    with pytest.raises(ValueError, match="multiple of the sub-block size"):
        codec.encode(k, v, PRESETS["manifold_2b2b"])


def test_encode_rejects_shape_and_head_dim_mismatches():
    cfg = PRESETS["manifold_2b2b"]
    k = torch.randn(SUB_BLOCK, NUM_HEADS, HEAD_DIM)
    with pytest.raises(ValueError, match="K and V shapes differ"):
        codec.encode(k, torch.randn(SUB_BLOCK, NUM_HEADS, HEAD_DIM // 2), cfg)
    with pytest.raises(ValueError, match="expected \\(T, H, D\\)"):
        codec.encode(k[0], k[0], cfg)
    with pytest.raises(ValueError, match="config head_dim"):
        wrong = torch.randn(SUB_BLOCK, NUM_HEADS, 64)
        codec.encode(wrong, wrong, cfg)


def test_encode_rejects_wrong_sink_mask_length():
    cfg = PRESETS["manifold_2b2b"]
    k = torch.randn(SUB_BLOCK, NUM_HEADS, HEAD_DIM)
    with pytest.raises(ValueError, match="sink_mask must have"):
        codec.encode(k, k, cfg, sink_mask=torch.zeros(3, dtype=torch.bool))


def test_sink_mask_keeps_block_zero_exact_ish():
    torch.manual_seed(10)
    k = torch.randn(SUB_BLOCK, NUM_HEADS, HEAD_DIM)
    v = k.clone()
    k[:4] += 1.5  # big enough to matter, small enough to survive the median guard
    sink = torch.zeros(SUB_BLOCK, dtype=torch.bool)
    sink[:4] = True
    cfg = PRESETS["manifold_4b2b"]
    masked = codec.encode(k, v, cfg, sink_mask=sink)[0]
    unmasked = codec.encode(k, v, cfg)[0]
    assert not torch.equal(masked.k_mu, unmasked.k_mu)
    # A sink mask means positions 0..3 do not drag the block centre.
    assert float((masked.k_mu - v.mean(dim=0)).abs().max()) < float(
        (unmasked.k_mu - v.mean(dim=0)).abs().max()
    )


def test_decode_is_deterministic(kv_pair):
    k, v = kv_pair
    cfg = PRESETS["manifold_4b2b"]
    a = codec.decode(codec.encode(k, v, cfg), cfg)
    b = codec.decode(codec.encode(k, v, cfg), cfg)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_multi_block_sequence_stitches_in_order(kv_pair):
    k, v = kv_pair
    cfg = PRESETS["manifold_4b2b"]
    blocks = codec.encode(k, v, cfg)
    k_all, v_all = codec.decode(blocks, cfg)
    k0, v0 = codec.decode_subblock(blocks[0], cfg)
    k1, v1 = codec.decode_subblock(blocks[1], cfg)
    assert torch.equal(k_all[:SUB_BLOCK], k0)
    assert torch.equal(k_all[SUB_BLOCK:], k1)
    assert torch.equal(v_all[:SUB_BLOCK], v0)
    assert torch.equal(v_all[SUB_BLOCK:], v1)


def test_decode_empty_sequence():
    cfg = PRESETS["manifold_4b2b"]
    k, v = codec.decode([], cfg)
    assert k.shape == (0, 0, HEAD_DIM) and v.shape == k.shape
