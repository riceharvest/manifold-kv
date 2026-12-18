"""Tests for algebraic D4 / E8 Conway–Sloane fixed-rate lattice quantizers."""
from __future__ import annotations

import pytest
import torch

from manifold_kv.codec import lloyd_max_codebook, quantize_lloyd_max
from manifold_kv.lattice import (
    nearest_d4,
    nearest_e8,
    quantize_lattice_rows,
    quantize_s4d_2b_rows,
    s4d_2b_lut_fp8,
    s4d_decode,
    s4d_encode,
    voronoi_decode,
    voronoi_encode,
)


def test_conway_sloane_d4_e8_membership_and_idempotence() -> None:
    """Every output of nearest_d4/nearest_e8 lies strictly in D4/E8 and is idempotent."""
    g = torch.Generator(device="cpu").manual_seed(123)
    x4 = torch.randn((512, 4), generator=g) * 3.0
    p4 = nearest_d4(x4)
    # Integer coords with even sum
    assert torch.allclose(p4, torch.round(p4))
    assert ((torch.round(p4).to(torch.int64).sum(dim=-1)) % 2 == 0).all()
    assert torch.allclose(nearest_d4(p4), p4)

    x8 = torch.randn((512, 8), generator=g) * 3.0
    p8 = nearest_e8(x8)
    # Either all integers with even sum, OR all half-integers with even sum
    is_int = (p8 - torch.round(p8)).abs().amax(dim=-1) < 1e-5
    is_half = (p8 - 0.5 - torch.round(p8 - 0.5)).abs().amax(dim=-1) < 1e-5
    assert (is_int | is_half).all()
    even_int = (torch.round(p8).to(torch.int64).sum(dim=-1) % 2) == 0
    even_half = (torch.round(p8 - 0.5).to(torch.int64).sum(dim=-1) % 2) == 0
    assert (torch.where(is_int, even_int, even_half)).all()
    assert torch.allclose(nearest_e8(p8), p8)


@pytest.mark.parametrize("lattice,n", [("d4", 4), ("e8", 8)])
@pytest.mark.parametrize("bits", [2, 3, 4])
def test_voronoi_encode_decode_fixed_rate_range_and_idempotence(lattice: str, n: int, bits: int) -> None:
    """Voronoi codes stay strictly inside [0, 2^b) and decode->encode is idempotent."""
    g = torch.Generator(device="cpu").manual_seed(456 + bits)
    y = torch.randn((256, n), generator=g) * (0.4 * (1 << bits))
    codes = voronoi_encode(y, bits=bits, lattice=lattice)
    assert codes.dtype == torch.uint8
    assert int(codes.max().item()) < (1 << bits)
    q = voronoi_decode(codes, bits=bits, lattice=lattice)
    codes2 = voronoi_encode(q, bits=bits, lattice=lattice)
    assert torch.equal(codes, codes2)


@pytest.mark.parametrize("bits,compand,max_ratio_vs_scalar", [(2, False, 0.90), (3, True, 0.82), (4, True, 0.80)])
def test_e8_strictly_beats_scalar_lloyd_max_on_gaussian(
    bits: int, compand: bool, max_ratio_vs_scalar: float
) -> None:
    """Empirical verification of Theorem 4: algebraic E8 beats 1D scalar by >10-20% MSE at identical bits."""
    g = torch.Generator(device="cpu").manual_seed(999 + bits)
    x = torch.randn((1024, 128), generator=g)
    cb, _ = lloyd_max_codebook(bits, torch.device("cpu"))
    rms = x.square().mean(dim=-1, keepdim=True).sqrt()
    idx = quantize_lloyd_max(x / rms, bits)
    q_sc = cb[idx.long()]
    sc_ols = (q_sc * x).sum(-1) / q_sc.square().sum(-1).clamp_min(1e-12)
    mse_scalar = float((x - q_sc * sc_ols.unsqueeze(-1)).square().mean().item())

    _, _, y_e8 = quantize_lattice_rows(x, bits=bits, lattice="e8", compand=compand, proj_exact=False)
    mse_e8 = float((x - y_e8).square().mean().item())
    assert mse_e8 / mse_scalar < max_ratio_vs_scalar


def test_lattice_all_zeros_and_hostile_outliers_finite() -> None:
    """Degenerate zero rows and 316.0 spikes never produce NaN or Inf."""
    z = torch.zeros((16, 128))
    _, sc, yhat = quantize_lattice_rows(z, bits=2, lattice="e8", compand=False, proj_exact=True)
    assert torch.isfinite(sc).all() and torch.isfinite(yhat).all()
    assert float(yhat.abs().max().item()) == 0.0

    hostile = torch.randn((16, 128))
    hostile[:, 0] += 316.0
    _, sc_h, yhat_h = quantize_lattice_rows(hostile, bits=4, lattice="e8", compand=True, proj_exact=True)
    assert torch.isfinite(sc_h).all() and torch.isfinite(yhat_h).all()


def test_s4d_2b_1kb_fp8_lut_matches_e8_distortion_and_idempotence() -> None:
    """Signed-4D 16-shape (1 KB FP8 LUT) matches 8D E8 distortion (-13% vs scalar) and round-trips."""
    g = torch.Generator(device="cpu").manual_seed(2026)
    x = torch.randn((1024, 128), generator=g)

    # Scalar 2-bit baseline
    cb, _ = lloyd_max_codebook(2, torch.device("cpu"))
    rms = x.square().mean(dim=-1, keepdim=True).sqrt()
    q_sc = cb[quantize_lloyd_max(x / rms, 2).long()]
    sc_ols = (q_sc * x).sum(-1) / q_sc.square().sum(-1).clamp_min(1e-12)
    mse_scalar = float((x - q_sc * sc_ols.unsqueeze(-1)).square().mean().item())

    # S4D-2b exact + 1KB FP8 LUT
    byte_codes, sc_s4d, y_s4d = quantize_s4d_2b_rows(x, proj_exact=False)
    assert byte_codes.shape == (1024, 32) and byte_codes.dtype == torch.uint8
    mse_s4d = float((x - y_s4d).square().mean().item())
    assert mse_s4d / mse_scalar < 0.88

    lut_fp8 = s4d_2b_lut_fp8()
    assert lut_fp8.shape == (256, 4) and lut_fp8.numel() == 1024
    y_lut = lut_fp8.float()[byte_codes.long()].reshape_as(x) * sc_s4d.float().unsqueeze(-1)
    mse_lut = float((x - y_lut).square().mean().item())
    assert mse_lut / mse_scalar < 0.89

    # Decode -> encode idempotence on all 256 codewords
    all_b = torch.arange(256, dtype=torch.uint8)
    assert torch.equal(s4d_encode(s4d_decode(all_b)), all_b)

    # All-zeros finite safety
    z_codes, z_sc, z_hat = quantize_s4d_2b_rows(torch.zeros((8, 128)), proj_exact=True)
    assert torch.isfinite(z_sc).all() and float(z_hat.abs().max().item()) == 0.0
