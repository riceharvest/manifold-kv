"""Unit tests for Hopper/Ada FP8-MMA fused ManifoldKV v2 & v3 E8 Voronoi kernels."""
from __future__ import annotations

import pytest
import torch

from manifold_kv.codec import (
    build_rotation,
    dc_gate_decision,
    dc_subblock_mean,
    encode_subblock,
    pack_scale_with_gate,
    subblock_to_bytes,
)
from manifold_kv.kernels import decode_manifold_v2_torch
from manifold_kv.kernels_hopper import (
    HAVE_TRITON,
    decode_manifold_e8_hopper_fp8mma,
    decode_manifold_hopper_fp8mma,
    decode_manifold_s4d_hopper_fp8mma,
)
from manifold_kv.lattice import quantize_lattice_rows, quantize_s4d_2b_rows
from manifold_kv.layout import PRESETS, SUB_BLOCK, pack_codes, subblock_layout


def _has_fp8_tensor_cores() -> bool:
    if not (HAVE_TRITON and torch.cuda.is_available()):
        return False
    major, minor = torch.cuda.get_device_capability(0)
    return (major, minor) >= (8, 9)


pytestmark = pytest.mark.skipif(
    not _has_fp8_tensor_cores(),
    reason="Requires Triton + CUDA GPU with native FP8 Tensor Cores (sm_89+)",
)


@pytest.mark.parametrize("preset_name", ["manifold_2b2b", "manifold_4b2b", "manifold_4b4b"])
@pytest.mark.parametrize("hostile_bias", [False, True])
def test_hopper_fp8mma_scalar_parity_and_bias_immunity(preset_name: str, hostile_bias: bool) -> None:
    device = torch.device("cuda")
    D, H_kv, G, B_sub = 128, 4, 8, SUB_BLOCK
    cfg = PRESETS[preset_name]
    R = build_rotation(D, cfg.rotation_seed)
    g = torch.Generator(device="cpu").manual_seed(2026)

    kb = torch.randn((B_sub, H_kv, D), generator=g) * 0.6 + 1.1
    vb = torch.randn((B_sub, H_kv, D), generator=g) * 0.5 - 0.7
    if hostile_bias:
        kb[:, :, 0] += 316.0
        kb[:, :, 7] -= 190.0
        vb[:, :, 1] += 120.0

    enc = encode_subblock(kb, vb, cfg, rotation=R)
    wire = subblock_to_bytes(enc, cfg)
    q_orig = torch.randn((1, H_kv, G, D), generator=g)
    q_rot = (q_orig.float() @ R.float()).to(torch.float16)

    q_ref_in = q_rot.permute(0, 2, 1, 3).reshape(G, H_kv, D)
    out_ref = decode_manifold_v2_torch(
        q_ref_in,
        wire.unsqueeze(0),
        torch.zeros((G, 1), dtype=torch.int32),
        torch.full((G,), B_sub, dtype=torch.int32),
        cfg,
        scale=D ** -0.5,
    ).reshape(1, G, H_kv, D).permute(0, 2, 1, 3)

    out_gpu = decode_manifold_hopper_fp8mma(
        q_rot.to(device),
        wire.unsqueeze(0).to(device),
        torch.zeros((1, 1), dtype=torch.int32, device=device),
        torch.tensor([B_sub], dtype=torch.int32, device=device),
        cfg,
        scale=D ** -0.5,
        num_splits=1,
    ).cpu()

    assert torch.isfinite(out_gpu).all()
    rel = float((out_gpu.float() - out_ref.float()).norm() / out_ref.float().norm().clamp_min(1e-6))
    assert rel < 0.025


@pytest.mark.parametrize("hostile_bias", [False, True])
def test_hopper_fp8mma_e8_voronoi_2b_parity_and_bias_immunity(hostile_bias: bool) -> None:
    device = torch.device("cuda")
    D, H_kv, G, B_sub = 128, 4, 8, SUB_BLOCK
    cfg = PRESETS["manifold_2b2b"]
    R = build_rotation(D, cfg.rotation_seed)
    g = torch.Generator(device="cpu").manual_seed(2027)

    kb = torch.randn((B_sub, H_kv, D), generator=g) * 0.6 + 1.1
    vb = torch.randn((B_sub, H_kv, D), generator=g) * 0.5 - 0.7
    if hostile_bias:
        kb[:, :, 0] += 316.0
        kb[:, :, 7] -= 190.0
        vb[:, :, 1] += 120.0

    k_rot = kb.float() @ R.float()
    v_rot = vb.float() @ R.float()
    k_mu = dc_subblock_mean(k_rot)
    v_mu = dc_subblock_mean(v_rot)
    k_gate = dc_gate_decision(k_rot, k_mu)
    k_res = k_rot - k_gate.float().unsqueeze(-1) * k_mu.float().unsqueeze(0)
    v_gate = dc_gate_decision(v_rot, v_mu)
    v_res = v_rot - v_gate.float().unsqueeze(-1) * v_mu.float().unsqueeze(0)

    k_codes, k_sc, k_yhat = quantize_lattice_rows(k_res, bits=2, lattice="e8", compand=False, proj_exact=True)
    v_codes, v_sc, v_yhat = quantize_lattice_rows(v_res, bits=2, lattice="e8", compand=False, proj_exact=False)
    k_recon = k_yhat + k_gate.float().unsqueeze(-1) * k_mu.float().unsqueeze(0)
    v_recon = v_yhat + v_gate.float().unsqueeze(-1) * v_mu.float().unsqueeze(0)

    layout = subblock_layout(D, cfg, sub_blk=B_sub)
    wire = torch.zeros((H_kv, layout["total"][1]), dtype=torch.uint8)
    for key, t in (
        ("k_codes", pack_codes(k_codes.transpose(0, 1).contiguous(), 2)),
        ("v_codes", pack_codes(v_codes.transpose(0, 1).contiguous(), 2)),
        ("k_sc", pack_scale_with_gate(k_sc.transpose(0, 1).contiguous(), k_gate.transpose(0, 1).contiguous())),
        ("v_sc", pack_scale_with_gate(v_sc.transpose(0, 1).contiguous(), v_gate.transpose(0, 1).contiguous())),
        ("k_mu", k_mu.contiguous()),
        ("v_mu", v_mu.contiguous()),
    ):
        s, e = layout[key]
        wire[:, s:e] = t.contiguous().view(H_kv, -1).view(torch.uint8)

    q_orig = torch.randn((1, H_kv, G, D), generator=g)
    q_rot = (q_orig.float() @ R.float()).to(torch.float16)
    qf = q_rot[0].float()
    logits = torch.einsum("hgd,htd->hgt", qf, k_recon.transpose(0, 1).float()) * (D ** -0.5)
    out_ref = torch.einsum("hgt,htd->hgd", torch.softmax(logits, dim=-1), v_recon.transpose(0, 1).float()).unsqueeze(0)

    out_gpu = decode_manifold_e8_hopper_fp8mma(
        q_rot.to(device),
        wire.unsqueeze(0).to(device),
        torch.zeros((1, 1), dtype=torch.int32, device=device),
        torch.tensor([B_sub], dtype=torch.int32, device=device),
        cfg,
        scale=D ** -0.5,
        num_splits=1,
    ).cpu()

    assert torch.isfinite(out_gpu).all()
    rel = float((out_gpu.float() - out_ref.float()).norm() / out_ref.float().norm().clamp_min(1e-6))
    assert rel < 0.025


@pytest.mark.parametrize("hostile_bias", [False, True])
def test_hopper_fp8mma_s4d_1kb_lut_2b_parity_and_bias_immunity(hostile_bias: bool) -> None:
    device = torch.device("cuda")
    D, H_kv, G, B_sub = 128, 4, 8, SUB_BLOCK
    cfg = PRESETS["manifold_2b2b"]
    R = build_rotation(D, cfg.rotation_seed)
    g = torch.Generator(device="cpu").manual_seed(2028)

    kb = torch.randn((B_sub, H_kv, D), generator=g) * 0.6 + 1.1
    vb = torch.randn((B_sub, H_kv, D), generator=g) * 0.5 - 0.7
    if hostile_bias:
        kb[:, :, 0] += 316.0
        kb[:, :, 7] -= 190.0
        vb[:, :, 1] += 120.0

    k_rot = kb.float() @ R.float()
    v_rot = vb.float() @ R.float()
    k_mu = dc_subblock_mean(k_rot)
    v_mu = dc_subblock_mean(v_rot)
    k_gate = dc_gate_decision(k_rot, k_mu)
    k_res = k_rot - k_gate.float().unsqueeze(-1) * k_mu.float().unsqueeze(0)
    v_gate = dc_gate_decision(v_rot, v_mu)
    v_res = v_rot - v_gate.float().unsqueeze(-1) * v_mu.float().unsqueeze(0)

    k_bytes, k_sc, k_yhat = quantize_s4d_2b_rows(k_res, proj_exact=True)
    v_bytes, v_sc, v_yhat = quantize_s4d_2b_rows(v_res, proj_exact=False)
    k_recon = k_yhat + k_gate.float().unsqueeze(-1) * k_mu.float().unsqueeze(0)
    v_recon = v_yhat + v_gate.float().unsqueeze(-1) * v_mu.float().unsqueeze(0)

    layout = subblock_layout(D, cfg, sub_blk=B_sub)
    wire = torch.zeros((H_kv, layout["total"][1]), dtype=torch.uint8)
    for key, t in (
        ("k_codes", k_bytes.transpose(0, 1).contiguous()),
        ("v_codes", v_bytes.transpose(0, 1).contiguous()),
        ("k_sc", pack_scale_with_gate(k_sc.transpose(0, 1).contiguous(), k_gate.transpose(0, 1).contiguous())),
        ("v_sc", pack_scale_with_gate(v_sc.transpose(0, 1).contiguous(), v_gate.transpose(0, 1).contiguous())),
        ("k_mu", k_mu.contiguous()),
        ("v_mu", v_mu.contiguous()),
    ):
        s, e = layout[key]
        wire[:, s:e] = t.contiguous().view(H_kv, -1).view(torch.uint8)

    q_orig = torch.randn((1, H_kv, G, D), generator=g)
    q_rot = (q_orig.float() @ R.float()).to(torch.float16)
    qf = q_rot[0].float()
    logits = torch.einsum("hgd,htd->hgt", qf, k_recon.transpose(0, 1).float()) * (D ** -0.5)
    out_ref = torch.einsum("hgt,htd->hgd", torch.softmax(logits, dim=-1), v_recon.transpose(0, 1).float()).unsqueeze(0)

    out_gpu = decode_manifold_s4d_hopper_fp8mma(
        q_rot.to(device),
        wire.unsqueeze(0).to(device),
        torch.zeros((1, 1), dtype=torch.int32, device=device),
        torch.tensor([B_sub], dtype=torch.int32, device=device),
        cfg,
        scale=D ** -0.5,
        num_splits=1,
    ).cpu()

    assert torch.isfinite(out_gpu).all()
    rel = float((out_gpu.float() - out_ref.float()).norm() / out_ref.float().norm().clamp_min(1e-6))
    assert rel < 0.025


def test_hopper_fp8mma_cuda_graph_capture() -> None:
    device = torch.device("cuda")
    B, H_kv, G, D, T = 1, 4, 8, 128, 256
    cfg = PRESETS["manifold_2b2b"]
    sub_bytes = int(round(cfg.bytes_per_head_per_token * SUB_BLOCK))
    q = torch.randn((B, H_kv, G, D), device=device, dtype=torch.float16)
    kv = torch.randint(0, 256, (T // SUB_BLOCK, H_kv, sub_bytes), device=device, dtype=torch.uint8)
    # Write finite FP16 scales/means so random uint8 bytes don't create IEEE-754 NaN/Inf
    layout = subblock_layout(D, cfg, sub_blk=SUB_BLOCK)
    kv[:, :, layout["k_sc"][0] : layout["v_mu"][1]] = 0x38  # finite ~0.5 in FP16
    bt = torch.arange(T // SUB_BLOCK, device=device, dtype=torch.int32).unsqueeze(0)
    sl = torch.tensor([T], device=device, dtype=torch.int32)

    # Warmup then capture CUDA graph with explicit num_splits (zero host sync!)
    for _ in range(3):
        out_eager = decode_manifold_e8_hopper_fp8mma(q, kv, bt, sl, cfg, num_splits=4)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_graph = decode_manifold_e8_hopper_fp8mma(q, kv, bt, sl, cfg, num_splits=4)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.allclose(out_eager, out_graph, atol=1e-3, rtol=1e-3)
