"""Triton <-> pure-PyTorch parity for the ManifoldKV v2 decode kernels.

What is checked
---------------
1. **Bit layout** (CPU): the vectorised gather unpack in ``kernels.unpack_codes_torch``
   against a naive per-value reference for every bit width 1..5, in both the
   ``bitstream`` and the shipped ``sliced5`` layouts, plus pack/unpack round trips and
   the FP16 scale + bit-15 DC-gate word.
2. **Record accounting** (CPU): byte counts per preset, pinning
   ``manifold_4b2b == 108 B/head/token == 3.375 bpw == 4.7407x`` at ``D=128, B=64``.
3. **Decode math** (CPU): ``decode_manifold_v2`` (Triton path unavailable -> torch
   fallback) against an independent naive loop implementation of paged attention over
   the dequantised records.
4. **GPU parity** (RTX 3060, skipped cleanly when unavailable): the real Triton
   split-K kernel against the same pure-PyTorch reference, for ``2b2b``, ``4b2b``,
   ``4b4b`` and the 5-bit case, at several split counts and GQA group sizes.

Run with a CUDA/Triton interpreter for the GPU half, e.g.::

    /home/dario/probe-venv/bin/python -m pytest tests/test_triton_parity.py -v

and with a CPU-only interpreter to exercise the fallbacks and the layout half::

    /home/dario/rankk-venv/bin/python -m pytest tests/test_triton_parity.py -v
"""
from __future__ import annotations

import math
import pathlib
import sys

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from manifold_kv import kernels as K  # noqa: E402

PRESETS = ["manifold_2b2b", "manifold_4b2b", "manifold_4b4b", "manifold_5b5b_fp16"]

CUDA = torch.cuda.is_available()
TRITON = K.triton_usable()
needs_triton = pytest.mark.skipif(
    not TRITON, reason="needs triton + CUDA (module still imports and falls back)"
)


# --------------------------------------------------------------------------------------
# Test-side encoders (inverse of the kernels' unpack), written from the format spec
# --------------------------------------------------------------------------------------


def pack_codes(codes: torch.Tensor, bits: int, head_dim: int, mode: str) -> torch.Tensor:
    """Pack ``[..., head_dim]`` codes into ``[..., head_dim*bits//8]`` uint8."""
    codes = codes.to(torch.int64)
    row_bytes = head_dim * bits // 8
    d = torch.arange(head_dim, dtype=torch.int64)
    out = torch.zeros(*codes.shape[:-1], row_bytes, dtype=torch.int64)
    if mode == "sliced5":
        assert bits == 5, "sliced5 is the 5-bit 4+1 bit-sliced layout"
        neg = codes < 16
        mag = torch.where(neg, 15 - codes, codes - 16)
        out.scatter_add_(-1, (d // 2).expand(codes.shape), mag << ((d % 2) * 4))
        sign_off = head_dim // 2
        out.scatter_add_(
            -1, (sign_off + d // 8).expand(codes.shape), neg.to(torch.int64) << (d % 8)
        )
        return out.to(torch.uint8)
    bit = d * bits
    for s in range(bits):
        pos = bit + s  # global bit position: may straddle a byte boundary
        idx = (pos // 8).expand(codes.shape)
        vals = ((codes >> s) & 1) << (pos % 8)
        out.scatter_add_(-1, idx, vals)
    return out.to(torch.uint8)


def pack_codes_bitplane(codes: torch.Tensor, bits: int, head_dim: int) -> torch.Tensor:
    """Pack with the v1 ``layout.pack_codes`` bit-plane order: ``d = lane*(D/n)+byte``."""
    nlanes = 8 // bits
    u = codes.to(torch.int64).reshape(*codes.shape[:-1], nlanes, head_dim // nlanes)
    out = torch.zeros(*codes.shape[:-1], head_dim // nlanes, dtype=torch.int64)
    for p in range(nlanes):
        out += u[..., p, :] << (bits * p)
    return out.to(torch.uint8)


def naive_unpack_codes(packed: torch.Tensor, bits: int, head_dim: int, mode: str) -> torch.Tensor:
    """Element-by-element reference unpack (no vectorised gather tricks)."""
    row_bytes = head_dim * bits // 8
    p = packed.to(torch.int64).reshape(-1, row_bytes)
    out = torch.zeros(p.shape[0], head_dim, dtype=torch.int64)
    if mode == "sliced5":
        half = head_dim // 2
        for dd in range(head_dim):
            byte = p[:, dd // 2]
            mag = (byte >> (4 * (dd % 2))) & 0xF
            sign = (p[:, half + dd // 8] >> (dd % 8)) & 1
            out[:, dd] = torch.where(sign.bool(), 15 - mag, 16 + mag)
        return out.reshape(*packed.shape[:-1], head_dim)
    for dd in range(head_dim):
        acc = torch.zeros(p.shape[0], dtype=torch.int64)
        for s in range(bits):
            bit = dd * bits + s
            acc |= ((p[:, bit // 8] >> (bit % 8)) & 1) << s
        out[:, dd] = acc
    return out.reshape(*packed.shape[:-1], head_dim)


def pack_record(
    k_codes: torch.Tensor,
    v_codes: torch.Tensor,
    k_scale: torch.Tensor,
    k_gate: torch.Tensor,
    v_scale: torch.Tensor,
    v_gate: torch.Tensor,
    k_mu: torch.Tensor,
    v_mu: torch.Tensor,
    spec: K.RecordSpec,
) -> torch.Tensor:
    """Build ``[nsub, Hkv, record_bytes]`` uint8 records from code/scale/mu tensors."""
    nsub, Hkv, sub_blk, D = k_codes.shape
    assert (nsub, Hkv, sub_blk, D) == v_codes.shape
    off = K.record_layout(spec)
    rec = torch.zeros(nsub, Hkv, spec.record_bytes, dtype=torch.uint8)
    for name, codes, bits, mode in (
        ("k_codes", k_codes, spec.k_bits, spec.k_mode),
        ("v_codes", v_codes, spec.v_bits, spec.v_mode),
    ):
        packed = pack_codes(codes, bits, D, mode).reshape(nsub, Hkv, sub_blk, bits * D // 8)
        rec[..., off[name][0] : off[name][1]] = packed.reshape(
            nsub, Hkv, off[name][1] - off[name][0]
        )
    for name, scale, gate in (
        ("k_sc", k_scale, k_gate),
        ("v_sc", v_scale, v_gate),
    ):
        word = K.pack_scale_gate_torch(scale, gate).reshape(nsub, Hkv, sub_blk)
        rec[..., off[name][0] : off[name][1]] = word.contiguous().view(torch.uint8).reshape(
            nsub, Hkv, 2 * sub_blk
        )
    for name, mu in (("k_mu", k_mu), ("v_mu", v_mu)):
        rec[..., off[name][0] : off[name][1]] = (
            mu.to(torch.float16).contiguous().view(torch.uint8).reshape(nsub, Hkv, 2 * D)
        )
    return rec


def make_random_records(
    spec: K.RecordSpec,
    nsub: int,
    Hkv: int,
    *,
    gate_prob: float = 0.5,
    seed: int = 0,
    device: str = "cpu",
):
    """Random-but-valid v2 records plus the ground-truth tensors used to build them."""
    g = torch.Generator().manual_seed(seed)
    D, sub_blk = spec.head_dim, spec.sub_blk
    shape = (nsub, Hkv, sub_blk, D)
    k_codes = torch.randint(0, 1 << spec.k_bits, shape, generator=g)
    v_codes = torch.randint(0, 1 << spec.v_bits, shape, generator=g)
    k_scale = torch.rand(nsub, Hkv, sub_blk, generator=g) * 0.05 + 1e-3
    v_scale = torch.rand(nsub, Hkv, sub_blk, generator=g) * 0.05 + 1e-3
    k_gate = (torch.rand(nsub, Hkv, sub_blk, generator=g) < gate_prob).to(torch.int64)
    v_gate = (torch.rand(nsub, Hkv, sub_blk, generator=g) < gate_prob).to(torch.int64)
    k_mu = torch.randn(nsub, Hkv, D, generator=g) * 0.1
    v_mu = torch.randn(nsub, Hkv, D, generator=g) * 0.1
    rec = pack_record(k_codes, v_codes, k_scale, k_gate, v_scale, v_gate, k_mu, v_mu, spec)
    rec = rec.to(device)
    meta = dict(
        k_codes=k_codes.to(device),
        v_codes=v_codes.to(device),
        k_scale=k_scale.to(device),
        k_gate=k_gate.to(device),
        v_scale=v_scale.to(device),
        v_gate=v_gate.to(device),
        k_mu=k_mu.to(device),
        v_mu=v_mu.to(device),
    )
    return rec, meta


def make_hadamard(head_dim: int, device="cpu") -> torch.Tensor:
    """Orthonormal Walsh-Hadamard matrix (symmetric, so ``rv_t == rv``)."""
    H = torch.ones(1, 1)
    while H.shape[0] < head_dim:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return (H / math.sqrt(head_dim)).to(torch.float32).to(device)


def naive_paged_attention(
    q_rot: torch.Tensor,
    k_tokens: torch.Tensor,
    v_tokens: torch.Tensor,
    rv_t: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Loop-based paged attention over already-dequantised ``[T, Hkv, D]`` tokens."""
    Hq, D = q_rot.shape
    Hkv = k_tokens.shape[1]
    g = Hq // Hkv
    T = k_tokens.shape[0]
    out = torch.zeros(Hq, D, dtype=torch.float32)
    for h in range(Hq):
        kv = h // g
        qh = q_rot[h].float()
        logits = torch.stack([torch.dot(qh, k_tokens[t, kv].float()) for t in range(T)]) * scale
        logits = logits - logits.max()
        p = torch.exp(logits)
        p = p / p.sum()
        for dd in range(D):
            out[h, dd] = float((p * v_tokens[:, kv, dd].float()).sum())
    return out @ rv_t


# --------------------------------------------------------------------------------------
# 1. Bit layout
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("bits", [1, 2, 3, 4, 5])
def test_unpack_codes_matches_naive_bitstream(bits: int):
    head_dim = 32
    codes = torch.randint(0, 1 << bits, (7, head_dim))
    packed = pack_codes(codes, bits, head_dim, "bitstream")
    assert packed.shape[-1] == head_dim * bits // 8  # no wasted bits
    got = K.unpack_codes_torch(packed, bits, head_dim, "bitstream")
    assert torch.equal(got, codes)
    assert torch.equal(naive_unpack_codes(packed, bits, head_dim, "bitstream"), codes)


def test_unpack_codes_matches_naive_sliced5():
    head_dim = 32
    codes = torch.randint(0, 32, (5, head_dim))
    packed = pack_codes(codes, 5, head_dim, "sliced5")
    assert packed.shape[-1] == head_dim * 5 // 8 == head_dim // 2 + head_dim // 8
    assert torch.equal(K.unpack_codes_torch(packed, 5, head_dim, "sliced5"), codes)
    assert torch.equal(naive_unpack_codes(packed, 5, head_dim, "sliced5"), codes)


def test_sliced5_is_default_for_five_bits_and_bitstream_otherwise():
    assert K.RecordSpec(k_bits=5, v_bits=5).k_mode == "sliced5"
    assert K.RecordSpec(k_bits=3, v_bits=2).k_mode == "bitstream"
    assert K.RecordSpec(k_bits=4, v_bits=2).v_mode == "bitstream"


def test_scale_gate_word_roundtrip():
    scale = torch.tensor([1.0, 0.03125, 1234.5, 0.0009765625])
    gate = torch.tensor([0, 1, 1, 0])
    word = K.pack_scale_gate_torch(scale, gate)
    got_scale, got_gate = K.unpack_scale_gate_torch(word)
    assert torch.equal(got_gate, gate.float())
    # Magnitude is FP16-exact by construction; the sign bit is the gate, not a sign.
    assert torch.equal(got_scale, scale.to(torch.float16).float())
    # Bit 15 is the gate and bits 0..14 are exactly the positive FP16 magnitude bits.
    bits = word.view(torch.int16).to(torch.int32)
    assert torch.equal((bits >> 15) & 1, gate.to(torch.int32))
    assert torch.equal(
        bits & 0x7FFF, scale.to(torch.float16).view(torch.int16).to(torch.int32) & 0x7FFF
    )


# --------------------------------------------------------------------------------------
# 2. Record accounting
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "preset,expected_bytes",
    [
        ("manifold_2b2b", 76.0),
        ("manifold_4b2b", 108.0),
        ("manifold_4b4b", 140.0),
        ("manifold_5b5b_fp16", 172.0),
    ],
)
def test_record_bytes_pinned(preset: str, expected_bytes: float):
    spec = K.RecordSpec.from_config(preset)
    assert spec.bytes_per_head_per_token == pytest.approx(expected_bytes, abs=1e-9)
    off = K.record_layout(spec)
    assert off["v_mu"][1] == spec.record_bytes
    assert spec.record_bytes == spec.sub_blk * int(expected_bytes)


def test_manifold_4b2b_is_asymmetric_108_bytes():
    spec = K.RecordSpec(head_dim=128, k_bits=4, v_bits=2, sub_blk=64, block_size=64)
    bf16 = 512.0  # D=128 at 2 B/element for K and V
    assert spec.bytes_per_head_per_token == 108.0
    # bpw counts both K and V bits per head per token -> 2 * head_dim values.
    bpw = spec.bytes_per_head_per_token * 8 / (2 * spec.head_dim)
    assert bpw == pytest.approx(3.375)
    assert bf16 / spec.bytes_per_head_per_token == pytest.approx(4.7407407407, rel=1e-9)


def test_dequant_applies_gate_only_when_set():
    spec = K.RecordSpec(head_dim=32, k_bits=2, v_bits=2, sub_blk=8, block_size=8)
    rec, meta = make_random_records(spec, nsub=1, Hkv=1, gate_prob=0.0, seed=1)
    k, v = K.dequant_subblocks_torch(rec, spec)
    cb = K.default_codebook(2).float()
    # The record stores FP16 scale words and FP16 DC means: compare against those.
    sc16 = meta["k_scale"].half().float()
    expect = cb[meta["k_codes"]] * sc16.unsqueeze(-1)
    assert torch.allclose(k, expect, atol=1e-6), "gate=0 must not add the DC mean"
    rec2, meta2 = make_random_records(spec, nsub=1, Hkv=1, gate_prob=1.0, seed=1)
    k2, _ = K.dequant_subblocks_torch(rec2, spec)
    expect2 = cb[meta2["k_codes"]] * meta2["k_scale"].half().float().unsqueeze(-1) + meta2[
        "k_mu"
    ].half().float().unsqueeze(-2)
    assert torch.allclose(k2, expect2, atol=1e-6), "gate=1 must add the DC mean"


# --------------------------------------------------------------------------------------
# 3. Decode math (CPU, torch fallback)
# --------------------------------------------------------------------------------------


def _decode_case(preset: str, *, Hq=8, Hkv=2, D=128, seq_lens=(200, 137), device="cpu", seed=0):
    base = K.RecordSpec.from_config(preset)
    spec = K.RecordSpec(
        head_dim=D,
        k_bits=base.k_bits,
        v_bits=base.v_bits,
        sub_blk=64,
        block_size=64,
    ).validate()
    max_blocks = max((L + spec.block_size - 1) // spec.block_size for L in seq_lens)
    n_blocks = max_blocks * len(seq_lens)
    rec, meta = make_random_records(
        spec, nsub=n_blocks, Hkv=Hkv, seed=seed, device=device
    )
    rec = rec.reshape(n_blocks, spec.n_sub, Hkv, spec.record_bytes)
    g = torch.Generator().manual_seed(seed + 1)
    q = torch.randn(len(seq_lens), Hq, D, generator=g).to(device)
    rows = []
    for i, L in enumerate(seq_lens):
        nb = (L + spec.block_size - 1) // spec.block_size
        row = torch.zeros(max_blocks, dtype=torch.int64)
        row[:nb] = torch.arange(i * max_blocks, i * max_blocks + nb)
        rows.append(row)  # trailing entries are never read (seq_len bounds the gather)
    bt = torch.stack(rows).to(device)
    rv = make_hadamard(D, device)
    return spec, rec, meta, q, bt, torch.tensor(seq_lens, device=device), rv


@pytest.mark.parametrize("preset", PRESETS)
def test_decode_fallback_matches_naive_attention(preset: str):
    spec, rec, meta, q, bt, sl, rv = _decode_case(preset)
    scale = 1.0 / math.sqrt(spec.head_dim)
    out = K.decode_manifold_v2(q, rec, bt, sl, spec, rv_t=rv, out_dtype=torch.float32)

    assert spec.n_sub == 1, "the naive gather below assumes one sub-block per block"
    Hkv = rec.shape[-2]
    k_all, v_all = K.dequant_subblocks_torch(
        rec.reshape(-1, Hkv, spec.record_bytes), spec
    )  # [nsub, Hkv, sub_blk, D]
    # token-major rows: one sub-block of 64 tokens per physical block (n_sub == 1)
    k_tok = k_all.permute(0, 2, 1, 3).reshape(-1, Hkv, spec.head_dim)
    v_tok = v_all.permute(0, 2, 1, 3).reshape(-1, Hkv, spec.head_dim)
    want = []
    for b, L in enumerate([int(x) for x in sl]):
        nb = (L + spec.block_size - 1) // spec.block_size
        toks, vtoks = [], []
        for i in range(nb):
            p = int(bt[b, i])
            toks.append(k_tok[p * spec.sub_blk : (p + 1) * spec.sub_blk])
            vtoks.append(v_tok[p * spec.sub_blk : (p + 1) * spec.sub_blk])
        toks = torch.cat(toks)[:L]
        vtoks = torch.cat(vtoks)[:L]
        want.append(naive_paged_attention(q[b], toks, vtoks, rv, scale))
    want = torch.stack(want)
    assert torch.allclose(out, want, atol=2e-3, rtol=2e-3), (
        (out - want).abs().max().item()
    )


def test_decode_ignores_tokens_past_seq_len():
    spec = K.RecordSpec(head_dim=32, k_bits=2, v_bits=2, sub_blk=8, block_size=8)
    rec, _ = make_random_records(spec, nsub=2, Hkv=1, seed=3)
    rec = rec.reshape(2, spec.n_sub, 1, spec.record_bytes)
    q = torch.randn(1, 1, 32)
    bt = torch.zeros(1, 2, dtype=torch.long)
    short = K.decode_manifold_v2(q, rec, bt, torch.tensor([3]), spec, out_dtype=None)
    full_rec = rec.clone()
    full_rec[1] = 0  # blank the block that the short sequence never reads
    short2 = K.decode_manifold_v2(q, full_rec, bt, torch.tensor([3]), spec, out_dtype=None)
    assert torch.allclose(short, short2, atol=1e-6)


def test_decode_accepts_preset_name_and_config_object():
    spec, rec, meta, q, bt, sl, rv = _decode_case("manifold_4b2b")

    class Cfg:  # duck-typed ManifoldKVConfig
        k_bits, v_bits, head_dim, block_size, sub_blk = 4, 2, 128, 64, 64

    a = K.decode_manifold_v2(q, rec, bt, sl, Cfg(), rv_t=rv, out_dtype=None)
    b = K.decode_manifold_v2(q, rec, bt, sl, spec, rv_t=rv, out_dtype=None)
    c = K.decode_manifold_v2(q, rec, bt, sl, "manifold_4b2b", rv_t=rv, out_dtype=None)
    assert torch.allclose(a, b, atol=1e-6) and torch.allclose(b, c, atol=1e-6)


def test_decode_manifold_torch_keeps_v1_call_shape():
    """The v1 entry point still runs: packed blocks + exact sinks + exact tail."""
    spec = K.RecordSpec(head_dim=32, k_bits=2, v_bits=2, sub_blk=8, block_size=8)
    rec, _ = make_random_records(spec, nsub=2, Hkv=1, seed=5)
    blocks = rec.reshape(2, spec.n_sub, 1, spec.record_bytes)
    q = torch.randn(2, 32)
    tail_k = torch.zeros(2, 1, 32)
    tail_v = torch.zeros(2, 1, 32)
    out = K.decode_manifold_torch(
        q,
        blocks,
        tail_k,
        tail_v,
        torch.tensor([0, 1]),
        spec,
        rv_t=torch.eye(32),
    )
    assert out.shape == (2, 32)
    assert torch.isfinite(out).all()


def test_apply_rope_single_head_is_identity_at_zero_angle():
    k = torch.randn(1, 4, 2, 8)
    cos = torch.ones(4, 8)
    sin = torch.zeros(4, 8)
    assert torch.allclose(K.apply_rope_single_head(k, cos, sin, rotary_dim=8), k, atol=1e-6)


# --------------------------------------------------------------------------------------
# 4. GPU: Triton vs pure PyTorch
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("num_splits", [1, 4])
def test_triton_decode_matches_torch(preset: str, num_splits: int):
    if not TRITON:
        pytest.skip("needs triton + CUDA")
    spec, rec, meta, q_cpu, bt_cpu, sl_cpu, rv_cpu = _decode_case(
        preset, Hq=8, Hkv=2, seq_lens=(300, 137), seed=7
    )
    q, bt, sl, rv = (
        q_cpu.cuda().float().contiguous(),
        bt_cpu.cuda().int(),
        sl_cpu.cuda().int(),
        rv_cpu.cuda().half(),
    )
    torch_ref = K.decode_manifold_v2_torch(
        q, rec.cuda(), bt, sl, spec, rv_t=rv.float(), out_dtype=torch.float32, alg_2b=True
    )
    tri_f32 = K.decode_manifold_v2(
        q, rec.cuda(), bt, sl, spec, rv_t=rv, num_splits=num_splits,
        out_dtype=torch.float32, tile_t=64,
    )
    torch.cuda.synchronize()
    assert torch.isfinite(tri_f32).all()
    err = (tri_f32 - torch_ref).abs().max().item()
    scale = torch_ref.abs().max().item()
    assert err <= 2e-3 * max(1.0, scale), f"{preset} splits={num_splits} max_err={err}"

    tri_bf16 = K.decode_manifold_v2(
        q, rec.cuda(), bt, sl, spec, rv_t=rv, num_splits=num_splits,
        out_dtype=torch.bfloat16,
    )
    want_bf16 = torch_ref.to(torch.bfloat16).float()
    err16 = (tri_bf16.float() - want_bf16).abs().max().item()
    assert err16 <= 2e-2 * max(1.0, scale), f"{preset} bf16 max_err={err16}"
@needs_triton
@pytest.mark.parametrize("preset", PRESETS)
def test_triton_v_lane_dequant_is_bit_exact(preset: str):
    """A one-token sequence makes the decode output *equal* the dequantised V row.

    That pins the Triton V path -- code unpack, FP16 scale + bit-15 gate, and the
    FP16 DC mean -- against :func:`dequant_subblocks_torch` at FP32 bit closeness.
    """
    spec = K.RecordSpec.from_config(preset, head_dim=128, sub_blk=64, block_size=64)
    rec, _ = make_random_records(spec, nsub=1, Hkv=1, seed=11, gate_prob=0.5)
    alg = spec.k_bits == 2 and spec.v_bits == 2  # the kernel's single ALG_2B switch
    _, v_ref = K.dequant_subblocks_torch(rec, spec, alg_2b=alg)  # [1, 1, 64, 128]
    q = torch.randn(1, 1, spec.head_dim, device="cuda", dtype=torch.float32)
    sl = torch.tensor([1], device="cuda", dtype=torch.int32)
    bt = torch.zeros(1, 1, device="cuda", dtype=torch.int32)
    out = K.decode_manifold_v2(
        q, rec.cuda(), bt, sl, spec, rv_t=None, out_dtype=torch.float32,
        num_splits=1, num_warps=1,
    )
    want = v_ref[0, 0, 0].cuda()  # token 0 of the only sub-block / head
    assert torch.allclose(out[0, 0], want, atol=1e-6), (
        (out[0, 0] - want).abs().max().item()
    )


@needs_triton
@pytest.mark.parametrize("preset", PRESETS)
def test_triton_k_lane_dequant_matches_dequant_torch(preset: str):
    """Probe the Triton K path via the logit difference of two tokens.

    The record is arranged so V is exactly ``0`` for token 0 (zero scale, gate 0) and
    exactly ``e_j`` for token 1 (zero scale, gate 1, ``v_mu = e_j``); the single split
    output is then ``sigma_2(delta_log2) * e_j`` and inverting it recovers
    ``q . (k_1 - k_0)``, which is compared with the PyTorch dequantised K codes.
    """
    spec = K.RecordSpec.from_config(preset, head_dim=128, sub_blk=64, block_size=64)
    D = spec.head_dim
    g = torch.Generator().manual_seed(77)
    nsub, Hkv, sub_blk = 1, 1, spec.sub_blk
    k_codes = torch.randint(0, 1 << spec.k_bits, (nsub, Hkv, sub_blk, D), generator=g)
    v_codes = torch.zeros(nsub, Hkv, sub_blk, D, dtype=torch.long)
    k_scale = torch.rand(nsub, Hkv, sub_blk, generator=g) * 0.05 + 1e-3
    v_scale = torch.zeros(nsub, Hkv, sub_blk)
    k_gate = (torch.rand(nsub, Hkv, sub_blk, generator=g) < 0.5).long()
    v_gate = torch.zeros(nsub, Hkv, sub_blk, dtype=torch.long)
    v_gate[:, :, 1] = 1  # only token 1 sees the DC mean
    k_mu = torch.randn(nsub, Hkv, D, generator=g) * 0.1
    v_mu = torch.zeros(nsub, Hkv, D)
    v_mu[:, :, 17] = 1.0  # e_j probe coordinate
    rec = pack_record(k_codes, v_codes, k_scale, k_gate, v_scale, v_gate, k_mu, v_mu, spec)

    alg = spec.k_bits == 2 and spec.v_bits == 2  # the kernel's single ALG_2B switch
    k_ref, v_ref = K.dequant_subblocks_torch(rec, spec, alg_2b=alg)
    assert float(v_ref[0, 0, 0].abs().max()) == 0.0  # token 0 V is exactly zero
    assert torch.equal(v_ref[0, 0, 1], v_mu[0, 0])  # token 1 V is exactly v_mu

    q = torch.ones(1, 1, D, device="cuda", dtype=torch.float32)
    sl = torch.tensor([2], device="cuda", dtype=torch.int32)
    bt = torch.zeros(1, 1, device="cuda", dtype=torch.int32)
    scale = 0.01
    out = K.decode_manifold_v2(
        q, rec.cuda(), bt, sl, spec, rv_t=None, out_dtype=torch.float32,
        num_splits=1, num_warps=1, scale=scale,
    )
    ratio = float(out[0, 0, 17])
    assert 0.0 < ratio < 1.0, f"probe coordinate saturated: {ratio}"
    delta_log2 = math.log2(ratio / (1.0 - ratio))
    got = delta_log2 / (scale * K.LOG2E)
    want = float((k_ref[0, 0, 1] - k_ref[0, 0, 0]).sum())
    assert abs(got - want) <= 1e-4 * max(1.0, abs(want)), f"{preset}: got={got} want={want}"



@needs_triton
@pytest.mark.parametrize("Hq,Hkv", [(4, 1), (8, 2), (12, 2), (8, 8)])
def test_triton_decode_gqa_group_sizes(Hq: int, Hkv: int):
    """GPB=4 for G=4, GPB=2 for G=6, GPB=1 for G=1 -- all must match the reference."""
    spec, rec, meta, q, bt, sl, rv = _decode_case(
        "manifold_2b2b", Hq=Hq, Hkv=Hkv, seq_lens=(150, 64), seed=13
    )
    q, bt, sl, rv = q.cuda(), bt.cuda().int(), sl.cuda().int(), rv.cuda().half()
    want = K.decode_manifold_v2_torch(
        q, rec.cuda(), bt, sl, spec, rv_t=rv.float(), out_dtype=None, alg_2b=True
    )
    got = K.decode_manifold_v2(q, rec.cuda(), bt, sl, spec, rv_t=rv, out_dtype=None, num_splits=2)
    err = (got - want).abs().max().item()
    assert err <= 2e-3 * max(1.0, want.abs().max().item()), f"Hq={Hq} Hkv={Hkv} err={err}"


@needs_triton
def test_triton_decode_matches_torch_with_tile_t_sweep():
    spec, rec, meta, q, bt, sl, rv = _decode_case("manifold_4b2b", seq_lens=(256,), seed=17)
    q, bt, sl, rv = q.cuda(), bt.cuda().int(), sl.cuda().int(), rv.cuda().half()
    want = K.decode_manifold_v2_torch(
        q, rec.cuda(), bt, sl, spec, rv_t=rv.float(), out_dtype=None, alg_2b=True
    )
    for tile_t, splits in ((16, 1), (32, 2), (64, 2)):
        got = K.decode_manifold_v2(
            q, rec.cuda(), bt, sl, spec, rv_t=rv, out_dtype=None,
            tile_t=tile_t, num_splits=splits,
        )
        err = (got - want).abs().max().item()
        assert err <= 2e-3 * max(1.0, want.abs().max().item()), (
            f"tile_t={tile_t} splits={splits} err={err}"
        )


@needs_triton
def test_triton_decode_alg_2b_matches_lut_path():
    """The zero-LUT algebraic 2-bit reconstruction must match the 32-entry LUT path."""
    spec, rec, meta, q, bt, sl, rv = _decode_case("manifold_2b2b", seq_lens=(128,), seed=19)
    q, bt, sl, rv = q.cuda(), bt.cuda().int(), sl.cuda().int(), rv.cuda().half()
    alg = K.decode_manifold_v2(q, rec.cuda(), bt, sl, spec, rv_t=rv, alg_2b=1, out_dtype=None)
    lut = K.decode_manifold_v2(q, rec.cuda(), bt, sl, spec, rv_t=rv, alg_2b=0, out_dtype=None)
    assert torch.allclose(alg, lut, atol=2e-3 * max(1.0, lut.abs().max().item()))


# --------------------------------------------------------------------------------------
# 5. Scatter (exact sinks / recent window)
# --------------------------------------------------------------------------------------


def test_scatter_exact_tokens_torch_layout():
    nb, bs, Hkv, D = 4, 8, 2, 16
    dst_k = torch.zeros(nb, bs, Hkv, D, dtype=torch.bfloat16)
    dst_v = torch.zeros(nb, bs, Hkv, D, dtype=torch.bfloat16)
    bt = torch.tensor([[2, 0], [3, 1]])
    pos = torch.tensor([0, 1, 8, 9, 3])
    b = torch.tensor([0, 0, 0, 1, 1])
    src_k = torch.randn(5, Hkv, D, dtype=torch.bfloat16)
    src_v = torch.randn(5, Hkv, D, dtype=torch.bfloat16)
    K.scatter_exact_tokens(src_k, src_v, dst_k, dst_v, bt, pos, b, block_size=bs)
    assert torch.equal(dst_k[2, 0], src_k[0])  # batch 0, pos 0 -> phys block 2, slot 0
    assert torch.equal(dst_k[2, 1], src_k[1])
    assert torch.equal(dst_k[0, 0], src_k[2])  # batch 0, pos 8 -> phys block 0, slot 0
    assert torch.equal(dst_k[1, 1], src_k[3])  # batch 1, pos 9 -> phys block 1, slot 1
    assert torch.equal(dst_k[3, 3], src_k[4])  # batch 1, pos 3 -> phys block 3, slot 3
    assert torch.equal(dst_v[2, 1], src_v[1])


@needs_triton
def test_scatter_exact_tokens_triton_matches_torch():
    nb, bs, Hkv, D = 6, 16, 2, 128
    bt = torch.tensor([[0, 5, 2], [4, 3, 1]], device="cuda", dtype=torch.int32)
    pos = torch.tensor([0, 5, 16, 31, 40], device="cuda")
    b = torch.tensor([0, 0, 1, 1, 0], device="cuda")
    g = torch.Generator().manual_seed(23)
    src_k = torch.randn(5, Hkv, D, generator=g).to(torch.bfloat16).cuda()
    src_v = torch.randn(5, Hkv, D, generator=g).to(torch.bfloat16).cuda()
    ref_k = torch.zeros(nb, bs, Hkv, D, dtype=torch.bfloat16, device="cuda")
    ref_v = torch.zeros(nb, bs, Hkv, D, dtype=torch.bfloat16, device="cuda")
    got_k = ref_k.clone()
    got_v = ref_v.clone()
    K.scatter_exact_tokens(src_k, src_v, ref_k, ref_v, bt, pos, b, bs, force_torch=True)
    K.scatter_exact_tokens(src_k, src_v, got_k, got_v, bt, pos, b, bs)
    assert torch.equal(got_k, ref_k)
    assert torch.equal(got_v, ref_v)


# --------------------------------------------------------------------------------------
# 6. Legacy (v1) entry points
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("gated", [False, True])
def test_legacy_unpack_2bit_matches_torch(gated: bool):
    D, M = 128, 16
    g = torch.Generator().manual_seed(29)
    codes = torch.randint(0, 4, (M, D), generator=g)
    packed = pack_codes_bitplane(codes, 2, D)
    cb = K.default_codebook(2)
    mu = torch.randn(M, generator=g) * 0.1
    sc = torch.rand(M, generator=g) * 0.05 + 1e-3
    gate = torch.randint(0, 2, (M,), generator=g)
    sc_word = K.pack_scale_gate_torch(sc, gate)
    k_mu = mu.to(torch.float16)
    k_sc = sc_word if gated else sc.to(torch.float16)
    out = K.triton_unpack_2bit(packed, k_mu, k_sc, cb, gated=gated)
    eff_gate = gate.float() if gated else torch.ones(M)
    want = (
        cb.float()[codes] * sc.half().float()[:, None]
        + eff_gate[:, None] * mu.half().float()[:, None]  # record stores FP16 mu
    )
    assert torch.allclose(out, want, atol=1e-6), (out - want).abs().max().item()


def test_legacy_unpack_5bit_matches_torch():
    D, M = 64, 8
    g = torch.Generator().manual_seed(31)
    codes = torch.randint(0, 32, (M, D), generator=g)
    ng = D // 8
    groups = codes.reshape(M, ng, 8)
    streams = torch.zeros(M, ng, dtype=torch.int64)
    for i in range(8):
        streams |= groups[..., i] << (5 * i)
    packed = torch.zeros(M, ng, 5, dtype=torch.int64)
    for byte in range(5):
        packed[..., byte] = (streams >> (8 * byte)) & 0xFF
    cb = K.default_codebook(5)
    mu = torch.randn(M, generator=g) * 0.1
    sc = torch.rand(M, generator=g) * 0.05 + 1e-3
    out = K.triton_unpack_5bit(packed.reshape(M, ng * 5).to(torch.uint8), mu.half(), sc.half(), cb)
    want = cb.float()[codes] * sc.half().float()[:, None] + mu.half().float()[:, None]
    assert torch.allclose(out, want, atol=1e-6), (out - want).abs().max().item()


@needs_triton
def test_legacy_unpack_matches_torch_on_gpu():
    D, M = 128, 32
    g = torch.Generator().manual_seed(37)
    codes = torch.randint(0, 4, (M, D), generator=g)
    packed = pack_codes_bitplane(codes, 2, D)
    cb = K.default_codebook(2)
    mu = torch.randn(M, generator=g) * 0.1
    sc = torch.rand(M, generator=g) * 0.05 + 1e-3
    gate = torch.randint(0, 2, (M,), generator=g)
    word = K.pack_scale_gate_torch(sc, gate)
    got = K.triton_unpack_2bit(packed.cuda(), mu.half().cuda(), word.cuda(), cb.cuda(), gated=True)
    want = (
        cb.float().cuda()[codes.cuda()] * sc.half().cuda().float()[:, None]
        + gate.float().cuda()[:, None] * mu.half().cuda().float()[:, None]  # FP16 mu
    )
    assert torch.allclose(got, want, atol=1e-6), (got - want).abs().max().item()


# --------------------------------------------------------------------------------------
# 7. Import / fallback hygiene
# --------------------------------------------------------------------------------------


def test_module_exports_legacy_names():
    for name in (
        "HAVE_TRITON",
        "decode_manifold_torch",
        "apply_rope_single_head",
        "triton_unpack_2bit",
        "triton_unpack_5bit",
        "decode_manifold_v2",
        "scatter_exact_tokens",
        "record_layout",
        "RecordSpec",
    ):
        assert hasattr(K, name), name


def test_fallback_is_taken_without_triton():
    spec = K.RecordSpec(head_dim=32, k_bits=2, v_bits=2, sub_blk=8, block_size=8)
    rec, _ = make_random_records(spec, nsub=1, Hkv=1, seed=41)
    rec = rec.reshape(1, spec.n_sub, 1, spec.record_bytes)
    q = torch.randn(1, 1, 32)
    bt = torch.zeros(1, 1, dtype=torch.long)
    sl = torch.tensor([5])
    out = K.decode_manifold_v2(q, rec, bt, sl, spec, out_dtype=None, alg_2b=0)
    ref = K.decode_manifold_v2_torch(q, rec, bt, sl, spec, out_dtype=None, alg_2b=0)
    assert torch.allclose(out, ref, atol=1e-6)
    if not TRITON:
        assert K.HAVE_TRITON is False or not torch.cuda.is_available()


def test_bad_record_size_is_rejected():
    spec = K.RecordSpec(head_dim=32, k_bits=2, v_bits=2, sub_blk=8, block_size=8)
    bad = torch.zeros(1, 1, spec.record_bytes - 1, dtype=torch.uint8)
    with pytest.raises(ValueError):
        K.unpack_subblock_codes_torch(bad, spec)


# --------------------------------------------------------------------------------------
# 8. Cross-checks against the format authority (manifold_kv.layout / .codec)
# --------------------------------------------------------------------------------------

try:  # populated once @codec's modules are on the path (they are in the merged tree)
    from manifold_kv import codec as AUTHORITY_CODEC
except Exception:  # pragma: no cover - kernels.py must stand alone
    AUTHORITY_CODEC = None
try:
    from manifold_kv import layout as AUTHORITY_LAYOUT
except Exception:  # pragma: no cover
    AUTHORITY_LAYOUT = None

needs_authority = pytest.mark.skipif(
    AUTHORITY_LAYOUT is None or AUTHORITY_CODEC is None,
    reason="manifold_kv.layout/codec not importable (pre-merge tree); cross-checks skipped",
)


@needs_authority
@pytest.mark.parametrize(
    "preset",
    ["manifold_1b1b", "manifold_2b1b", "manifold_2b2b", "manifold_3b2b", "manifold_3b3b",
     "manifold_4b2b", "manifold_4b3b", "manifold_4b4b", "manifold_5b4b_fp16",
     "manifold_5b5b_fp16"],
)
def test_record_layout_matches_format_authority(preset: str):
    """Our record offsets, record size and B/head/token must equal ``layout``'s."""
    cfg = AUTHORITY_LAYOUT.PRESETS[preset]
    spec = K.RecordSpec.from_config(cfg)
    assert spec.k_bits == cfg.k_bits and spec.v_bits == cfg.v_bits
    assert spec.head_dim == cfg.head_dim and spec.sub_blk == cfg.sub_block
    theirs = cfg.subblock_layout()
    ours = K.record_layout(spec)
    for field in ("k_codes", "v_codes", "k_sc", "v_sc", "k_mu", "v_mu"):
        assert tuple(ours[field]) == tuple(theirs[field]), f"{preset}/{field}"
    assert spec.record_bytes == theirs["total"][1] == cfg.subblock_bytes()
    assert spec.bytes_per_head_per_token == pytest.approx(
        cfg.bytes_per_head_per_token, abs=1e-9
    )


@needs_authority
@pytest.mark.parametrize("bits", [1, 2, 3, 4, 5])
def test_unpack_matches_layout_pack_indices(bits: int):
    """Our bit layout must be byte-identical to ``layout.pack_indices``."""
    head_dim = 128
    codes = torch.randint(0, 1 << bits, (3, head_dim))
    theirs = AUTHORITY_LAYOUT.pack_indices(codes, bits)
    assert torch.equal(K.unpack_codes_torch(theirs, bits, head_dim), codes)
    ours = pack_codes(codes, bits, head_dim, "sliced5" if bits == 5 else "bitstream")
    assert torch.equal(ours, theirs), f"{bits}-bit packing differs from the authority"


@needs_authority
def test_codebook_matches_authority_and_alg_path():
    """2-bit LUT centroids must be exactly the algebraic-path constants."""
    for bits in (1, 2, 3, 4, 5):
        ours = K.default_codebook(bits)
        theirs, _ = AUTHORITY_CODEC.lloyd_max_codebook(bits)
        assert torch.equal(ours, theirs.float().reshape(-1)), f"{bits}-bit codebook"
    # The kernel's zero-LUT literals are FP32 constants, so they must equal the FP32
    # table entries exactly (not merely to double precision).
    f32 = lambda x: torch.tensor(x, dtype=torch.float32).item()  # noqa: E731
    assert K.default_codebook(2)[0].item() == f32(-K.ALG_2B_MAG_OUTER)
    assert K.default_codebook(2)[1].item() == f32(-K.ALG_2B_MAG_INNER)
    assert K.default_codebook(2)[2].item() == f32(K.ALG_2B_MAG_INNER)
    assert K.default_codebook(2)[3].item() == f32(K.ALG_2B_MAG_OUTER)


def _authority_decode_case(preset: str, *, Hq=8, Hkv=2, seq_lens=(140, 70), seed=1):
    """Encode real K/V with ``codec.encode_subblock`` and put it in a paged cache."""
    cfg = AUTHORITY_LAYOUT.PRESETS[preset]
    spec = K.RecordSpec.from_config(cfg)
    D, B, H = cfg.head_dim, cfg.sub_block, Hkv
    max_blocks = max((L + B - 1) // B for L in seq_lens)
    n_blocks = max_blocks * len(seq_lens)
    R = AUTHORITY_CODEC.build_rotation(D, cfg.rotation_seed)
    g = torch.Generator().manual_seed(seed)
    records, k_unrot, v_unrot = [], [], []
    for _ in range(n_blocks):
        k_blk = torch.randn(B, H, D, generator=g)
        v_blk = torch.randn(B, H, D, generator=g)
        enc = AUTHORITY_CODEC.encode_subblock(k_blk, v_blk, cfg, rotation=R)
        records.append(AUTHORITY_CODEC.subblock_to_bytes(enc, cfg))
        kd, vd = AUTHORITY_CODEC.decode_subblock(enc, cfg, rotation=R)
        k_unrot.append(kd)
        v_unrot.append(vd)
    rec = torch.stack(records)  # [n_blocks, Hkv, record_bytes]
    q = torch.randn(len(seq_lens), Hq, D, generator=g)
    rows = []
    for i, L in enumerate(seq_lens):
        nb = (L + B - 1) // B
        row = torch.zeros(max_blocks, dtype=torch.long)
        row[:nb] = torch.arange(i * max_blocks, i * max_blocks + nb)
        rows.append(row)
    bt = torch.stack(rows)
    rv = R.T.contiguous()  # kernel does out = out_rot @ rv_t == unrotate
    q_rot = AUTHORITY_CODEC.rotate(q, R)
    return spec, rec, q_rot, q, bt, torch.tensor(seq_lens), rv, k_unrot, v_unrot


@needs_authority
@pytest.mark.parametrize("preset", ["manifold_2b2b", "manifold_4b2b", "manifold_4b4b", "manifold_5b5b_fp16"])
def test_codec_encoded_records_decode_like_the_codec(preset: str):
    """End to end: codec bytes -> our torch decode must equal attention on codec's K/V.

    Attention is computed in the *unrotated* basis from
    ``codec.decode_subblock`` (i.e. what the codec believes it stored), while our
    decoder works in the rotated basis and unrotates at the end with ``rv_t = R.T``.
    Agreement to Lloyd-Max noise proves the wire layout, scale/gate unpack and the
    rotation convention all line up.
    """
    spec, rec, q_rot, q, bt, sl, rv, k_unrot, v_unrot = _authority_decode_case(preset)
    scale = 1.0 / math.sqrt(spec.head_dim)
    got = K.decode_manifold_v2(
        q_rot, rec, bt, sl, spec, rv_t=rv, scale=scale, out_dtype=torch.float32
    )
    B, Hkv = rec.shape[0], rec.shape[1]
    Hq = q.shape[1]
    g = Hq // Hkv
    want = []
    for b, L in enumerate([int(x) for x in sl]):
        nb = (L + spec.block_size - 1) // spec.block_size
        k_tok = torch.cat([k_unrot[int(bt[b, i])] for i in range(nb)])[:L]  # [T, Hkv, D]
        v_tok = torch.cat([v_unrot[int(bt[b, i])] for i in range(nb)])[:L]
        want.append(naive_paged_attention(q[b], k_tok, v_tok, torch.eye(spec.head_dim), scale))
    want = torch.stack(want)
    err = (got - want).abs().max().item()
    assert err <= 5e-3 * max(1.0, want.abs().max().item()), f"{preset} err={err}"


@needs_authority
@needs_triton
@pytest.mark.parametrize("preset", ["manifold_2b2b", "manifold_4b2b", "manifold_4b4b", "manifold_5b5b_fp16"])
def test_codec_encoded_records_triton_matches_torch(preset: str):
    """Same records, but through the Triton kernel on the GPU."""
    spec, rec, q_rot, q, bt, sl, rv, k_unrot, v_unrot = _authority_decode_case(preset, seed=4)
    ref = K.decode_manifold_v2(
        q_rot, rec, bt, sl, spec, rv_t=rv, out_dtype=torch.float32
    )
    got = K.decode_manifold_v2(
        q_rot.cuda(), rec.cuda(), bt.cuda().int(), sl.cuda().int(), spec,
        rv_t=rv.cuda(), out_dtype=torch.float32, num_splits=2,
    )
    assert torch.isfinite(got).all()
    err = (got.cpu() - ref).abs().max().item()
    assert err <= 2e-3 * max(1.0, ref.abs().max().item()), f"{preset} err={err}"
