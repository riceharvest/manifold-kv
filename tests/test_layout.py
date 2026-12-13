"""Byte-layout, preset and bit-packing contract tests for ManifoldKV v2.

Nothing here touches a GPU, Triton, or vLLM: this pins the wire format itself, which
is what everything else (kernels, plugin, eval) has to agree with.
"""
from __future__ import annotations

import dataclasses

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, pre-install

import pytest  # noqa: E402
import torch  # noqa: E402

from manifold_kv import layout
from manifold_kv.layout import (
    ManifoldKVConfig,
    PRESETS,
    bytes_per_head_per_token,
    dc_subblock_size,
    get_preset,
    is_symmetric,
    pack_indices,
    packed_bytes,
    slot_size,
    subblock_layout,
    subblock_nbytes,
    unpack_codes,
    unpack_indices,
)

REQUIRED_PRESETS = [
    "manifold_2b1b",
    "manifold_2b2b",
    "manifold_3b2b",
    "manifold_3b3b",
    "manifold_4b2b",
    "manifold_4b3b",
    "manifold_4b4b",
    "manifold_5b4b_fp16",
    "manifold_5b5b_fp16",
]

# Pinned byte counts: (preset, B/head/token at D=128, B/head/token at D=256).
# D=128/B=64 numbers are the shipped contract; the D=256 column must agree with the
# upstream v2 format docstring (148 / 276 / 340 for 2b2b / 4b4b / 5b5b).
PINNED_BYTES = [
    ("manifold_1b1b", 44, 84),
    ("manifold_2b1b", 60, 116),
    ("manifold_2b2b", 76, 148),
    ("manifold_3b2b", 92, 180),
    ("manifold_3b3b", 108, 212),
    ("manifold_4b2b", 108, 212),
    ("manifold_4b3b", 124, 244),
    ("manifold_4b4b", 140, 276),
    ("manifold_5b4b_fp16", 156, 308),
    ("manifold_5b5b_fp16", 172, 340),
]


def test_all_required_presets_present():
    for name in REQUIRED_PRESETS:
        assert name in PRESETS, f"missing preset {name}"
        assert PRESETS[name].name == name


def test_preset_table_is_consistent():
    for name, cfg in PRESETS.items():
        assert cfg.name == name
        assert cfg.sub_block == 64
        assert 1 <= cfg.k_bits <= 5 and 1 <= cfg.v_bits <= 5
        assert cfg.head_dim == 128


def test_get_preset_is_case_insensitive_and_validates():
    assert get_preset("MANIFOLD_4B2B") is PRESETS["manifold_4b2b"]
    with pytest.raises(ValueError, match="unknown ManifoldKV dtype"):
        get_preset("manifold_7b7b")


@pytest.mark.parametrize("name,b128,b256", PINNED_BYTES)
def test_bytes_per_head_per_token_pinned(name, b128, b256):
    cfg = PRESETS[name]
    assert cfg.bytes_per_head_per_token == float(b128)
    assert cfg.bytes_per_head_per_token_at(128, 64) == b128
    assert cfg.bytes_per_head_per_token_at(256, 64) == b256
    assert bytes_per_head_per_token(cfg) == float(b128)


def test_manifold_4b2b_headline_numbers():
    """The number the whole asymmetric preset exists for."""
    cfg = PRESETS["manifold_4b2b"]
    assert cfg.k_bits == 4 and cfg.v_bits == 2
    assert cfg.bytes_per_head_per_token == 108.0
    assert cfg.bits_per_weight == pytest.approx(3.375)
    # 512 B BF16 K+V at D=128
    assert cfg.compression_ratio == pytest.approx(512.0 / 108.0)
    assert round(cfg.compression_ratio, 4) == 4.7407
    # 3b3b carries the same 6 payload bits, so it ties on bytes and loses on error.
    assert PRESETS["manifold_3b3b"].bytes_per_head_per_token == 108.0


def test_bits_per_weight_and_ratio_agree_with_byte_count():
    for cfg in PRESETS.values():
        bpw = cfg.bytes_per_head_per_token * 8.0 / (2 * cfg.head_dim)
        assert cfg.bits_per_weight == pytest.approx(bpw)
        expected = 4 * cfg.head_dim / cfg.bytes_per_head_per_token
        assert cfg.compression_ratio == pytest.approx(expected)
        assert cfg.bytes_per_head_per_token * cfg.compression_ratio == pytest.approx(
            4 * cfg.head_dim
        )


def test_compression_is_monotone_in_total_bits():
    ordered = sorted(PRESETS.values(), key=lambda c: (c.k_bits + c.v_bits, c.name))
    sizes = [c.bytes_per_head_per_token for c in ordered]
    assert sizes == sorted(sizes), sizes


def test_subblock_layout_is_contiguous_and_sized_exactly():
    for cfg in PRESETS.values():
        for D in (128, 256):
            offs = subblock_layout(D, cfg, sub_blk=64)
            k_pack = D * cfg.k_bits // 8
            v_pack = D * cfg.v_bits // 8
            assert offs["k_codes"] == (0, 64 * k_pack)
            assert offs["v_codes"][0] == offs["k_codes"][1]
            assert offs["v_codes"][1] == 64 * (k_pack + v_pack)
            assert offs["k_sc"] == (offs["v_codes"][1], offs["v_codes"][1] + 128)
            assert offs["v_sc"] == (offs["k_sc"][1], offs["k_sc"][1] + 128)
            assert offs["k_mu"] == (offs["v_sc"][1], offs["v_sc"][1] + 2 * D)
            assert offs["v_mu"] == (offs["k_mu"][1], offs["k_mu"][1] + 2 * D)
            total = 64 * (k_pack + v_pack + 4) + 4 * D
            assert offs["total"] == (0, total)
            assert subblock_nbytes(D, cfg) == total
            assert cfg.subblock_bytes(D, 64) == total


def test_subblock_bytes_is_64_times_the_per_token_rate():
    for cfg in PRESETS.values():
        for D in (128, 256):
            per_token = cfg.bytes_per_head_per_token_at(D, 64)
            assert cfg.subblock_bytes(D, 64) == 64 * per_token


def test_slot_size_is_aligned_and_covers_the_payload():
    for cfg in PRESETS.values():
        for block_size in (64, 128, 256):
            slot = slot_size(128, cfg, block_size)
            assert slot % 4 == 0
            assert slot >= cfg.bytes_per_head_per_token
            assert cfg.slot_size(block_size) == slot
            # A paged block must hold exactly all sub-blocks of that block.
            n_sub = block_size // dc_subblock_size(block_size)
            assert block_size * slot >= n_sub * cfg.subblock_bytes()


def test_dc_subblock_size_picks_64_in_production():
    assert dc_subblock_size(256) == 64
    assert dc_subblock_size(128) == 64
    assert dc_subblock_size(64) == 64
    assert dc_subblock_size(32) == 32
    assert dc_subblock_size(16) == 16


def test_config_is_frozen_and_validating():
    cfg = PRESETS["manifold_2b2b"]
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.k_bits = 3  # type: ignore[misc]
    with pytest.raises(ValueError, match="unsupported"):
        ManifoldKVConfig("bad", 6, 2)
    with pytest.raises(ValueError, match="power of two"):
        ManifoldKVConfig("bad", 2, 2, head_dim=96)
    with pytest.raises(ValueError, match="power of two"):
        ManifoldKVConfig("bad", 2, 2, sub_block=48)
    with pytest.raises(ValueError, match="lower case"):
        ManifoldKVConfig("BAD", 2, 2)


def test_with_geometry_is_a_pure_rebind():
    cfg = PRESETS["manifold_4b2b"]
    d256 = cfg.with_geometry(head_dim=256)
    assert d256.head_dim == 256 and cfg.head_dim == 128
    assert d256.bytes_per_head_per_token == 212.0
    assert d256.with_geometry() is d256


def test_is_symmetric():
    assert is_symmetric("manifold_4b4b")
    assert not is_symmetric("manifold_4b2b")
    assert not is_symmetric(PRESETS["manifold_2b1b"])


# --------------------------------------------------------------------- bit packing
@pytest.mark.parametrize("bits", [1, 2, 3, 4, 5])
def test_pack_unpack_roundtrip_all_widths(bits):
    torch.manual_seed(0)
    code_count = 128
    codes = torch.randint(0, 1 << bits, (3, 5, code_count))
    packed = pack_indices(codes, bits)
    expected_bytes = code_count * bits // 8
    assert packed.shape == (3, 5, expected_bytes)
    assert packed.dtype == torch.uint8
    assert packed_bytes(code_count, bits) == expected_bytes
    # No wasted bits: exactly code_count * bits of payload, no padding.
    assert packed.numel() * 8 == codes.numel() * bits
    back = unpack_indices(packed, bits, code_count)
    assert back.dtype == torch.int64
    assert torch.equal(back, codes)


def _reference_bit_stream(codes, bits):
    """Independent LSB-first bit-stream packer (code i -> bits [i*bits, (i+1)*bits))."""
    n = codes.shape[-1]
    out = torch.zeros((n * bits + 7) // 8, dtype=torch.int64)
    for i, code in enumerate(codes.tolist()):
        value = int(code) << ((i * bits) % 8)
        byte = (i * bits) // 8
        out[byte] |= value & 0xFF
        if value > 0xFF:
            out[byte + 1] |= value >> 8
    return out


@pytest.mark.parametrize("bits", [1, 2, 3, 4])
def test_pack_matches_documented_bit_stream(bits):
    codes = torch.tensor([list(range(1 << bits))], dtype=torch.int64)
    got = pack_indices(codes, bits)
    assert torch.equal(got[0].to(torch.int64), _reference_bit_stream(codes[0], bits))


def test_pack_two_and_four_bit_nibble_layouts_match_upstream():
    # c0 | c1<<2 | c2<<4 | c3<<6, exactly the upstream 2-bit nibble packing.
    two = torch.tensor([[3, 2, 1, 0, 0, 1, 2, 3, 1, 2, 3, 3, 0, 1, 0, 0]])
    assert pack_indices(two, 2)[0].tolist() == [27, 228, 249, 4]
    # 3 | 2<<2 | 1<<4 | 0<<6
    assert pack_indices(torch.tensor([[3, 2, 1, 0]]), 2)[0].tolist() == [27]
    # c0 | c1<<4, exactly the upstream 4-bit nibble packing.
    four = torch.tensor([[0x0, 0xF, 0xA, 0x3]])
    assert pack_indices(four, 4)[0].tolist() == [0xF0, 0x3A]


def test_pack_one_bit_packs_eight_codes_per_byte():
    codes = torch.tensor([[1, 0, 0, 1, 1, 1, 0, 1]])
    assert pack_indices(codes, 1)[0].tolist() == [0b10111001]


def test_pack_three_bit_straddles_byte_boundaries():
    # 8 codes x 3 bits = 24 bits = 3 bytes, little-endian within the group.
    codes = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7]])
    p = pack_indices(codes, 3)[0].tolist()
    packed24 = sum(c << (3 * i) for i, c in enumerate(range(8)))
    assert p == [packed24 & 0xFF, (packed24 >> 8) & 0xFF, (packed24 >> 16) & 0xFF]
    assert unpack_indices(torch.tensor([p], dtype=torch.uint8), 3, 8)[0].tolist() == list(range(8))


def test_pack_five_bit_magnitude_sign_split():
    """5-bit is nibble-addressable: mag4[D/2] | sgn1[D/8], code index ascending."""
    codes = torch.arange(32, dtype=torch.int64).unsqueeze(0).expand(1, 32)
    packed = pack_indices(codes, 5)
    assert packed.shape == (1, 20)
    mag_n = 16
    mag_byte = packed[0, :mag_n].tolist()
    sgn_byte = packed[0, mag_n:].tolist()
    expected_mag = []
    expected_sign = []
    for i in range(0, 32, 2):
        m0 = 15 - i if i < 16 else i - 16
        j = i + 1
        m1 = 15 - j if j < 16 else j - 16
        expected_mag.append(m0 | (m1 << 4))
    for g in range(0, 32, 8):
        byte = 0
        for k in range(8):
            if g + k < 16:
                byte |= 1 << k
        expected_sign.append(byte)
    assert mag_byte == expected_mag
    assert sgn_byte == expected_sign
    assert torch.equal(unpack_indices(packed, 5, 32), codes)


def test_five_bit_rejects_non_multiple_of_eight():
    with pytest.raises(ValueError, match="count % 8 == 0"):
        pack_indices(torch.zeros((1, 12), dtype=torch.int64), 5)


@pytest.mark.parametrize("bits", [1, 2, 3, 4])
def test_pack_handles_counts_that_are_not_a_multiple_of_eight(bits):
    torch.manual_seed(7)
    codes = torch.randint(0, 1 << bits, (1, 13))
    packed = pack_indices(codes, bits)
    assert packed.shape == (1, packed_bytes(codes.shape[-1], bits))
    assert torch.equal(unpack_indices(packed, bits, codes.shape[-1]), codes)


def test_pack_rejects_unsupported_widths():
    with pytest.raises(ValueError, match="unsupported bit width"):
        pack_indices(torch.zeros((1, 8), dtype=torch.int64), 6)
    with pytest.raises(ValueError, match="unsupported bit width"):
        unpack_indices(torch.zeros((1, 6), dtype=torch.uint8), 0)


def test_unpack_defaults_count_from_buffer_length():
    codes = torch.randint(0, 16, (2, 128))
    packed = pack_indices(codes, 4)
    assert torch.equal(unpack_indices(packed, 4), codes)


def test_legacy_aliases_keep_v1_semantics():
    codes = torch.randint(0, 4, (2, 128))
    assert torch.equal(layout.pack_codes(codes, 2), pack_indices(codes, 2))
    packed = layout.pack_codes(codes, 2)
    assert torch.equal(unpack_codes(packed, 2, 128), codes)
