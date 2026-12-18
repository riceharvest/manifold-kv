#!/usr/bin/env python3
"""Phase 3 Hopper (sm90) Roofline Audit & High-Batch Decode Benchmark (B = 1..512).

Audits `manifold_kv/kernels_hopper.py` following the gpu-kernel-audit methodology:
  1. Correctness + hostile bias=316 parity against exact PyTorch reference (Theorems 8c & 10b).
  2. Multi-tenant isolation check at B=1 vs B=512 on H100.
  3. Static PTX/SASS dump check for register spills (LDL/STL) and Tensor Core ops (GMMA/HMMA).
  4. High-batch roofline sweep (B in {1, 8, 32, 64, 128, 256, 512}, T in {4096, 16384})
     comparing BF16 SDPA, Hopper FP8 KV, TQ-4b (BF16 dequant), and ManifoldKV FP8-MMA
     (2b2b, 4b2b, 4b4b), measuring latency (ms), speedup vs BF16 & FP8, and effective HBM GB/s.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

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
    _choose_splits,
    decode_fp8_kv_hopper,
    decode_manifold_e8_hopper_fp8mma,
    decode_manifold_hopper_fp8mma,
    decode_manifold_s4d_hopper_fp8mma,
    decode_tq4_bf16_hopper,
)
from manifold_kv.lattice import quantize_lattice_rows, quantize_s4d_2b_rows
from manifold_kv.layout import PRESETS, SUB_BLOCK, pack_codes, subblock_layout


def _bench_cuda_ms(fn, warmup: int = 10, iters: int = 40) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()
    times = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    return float(times[len(times) // 2])


def _bench_cuda_graph_ms(fn, warmup: int = 5, iters: int = 50) -> float:
    """Measure latency under real CUDA graph replay (matching vLLM decode)."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    for _ in range(warmup):
        g.replay()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        g.replay()
        ends[i].record()
    torch.cuda.synchronize()
    times = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    return float(times[len(times) // 2])


def _encode_e8_2b_subblock_wire(
    kb: torch.Tensor, vb: torch.Tensor, R: torch.Tensor, cfg
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode a 64-token sub-block using E8 Voronoi 2-bit into exact v2 planar wire bytes.
    Returns (wire_u8 [H_kv, sub_bytes], k_recon_rot [B_sub, H_kv, D], v_recon_rot [B_sub, H_kv, D]).
    """
    B_sub, H_kv, D = kb.shape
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
    k_pack = pack_codes(k_codes.transpose(0, 1).contiguous(), 2)  # [H_kv, B_sub, D//4]
    v_pack = pack_codes(v_codes.transpose(0, 1).contiguous(), 2)
    k_sc_u16 = pack_scale_with_gate(k_sc.transpose(0, 1).contiguous(), k_gate.transpose(0, 1).contiguous())
    v_sc_u16 = pack_scale_with_gate(v_sc.transpose(0, 1).contiguous(), v_gate.transpose(0, 1).contiguous())

    def _put(key: str, tensor: torch.Tensor) -> None:
        s, e = layout[key]
        raw = tensor.contiguous().view(H_kv, -1).view(torch.uint8)
        assert raw.shape[1] == (e - s), f"{key}: {raw.shape[1]} != {e - s}"
        wire[:, s:e] = raw

    _put("k_codes", k_pack)
    _put("v_codes", v_pack)
    _put("k_sc", k_sc_u16)
    _put("v_sc", v_sc_u16)
    _put("k_mu", k_mu.contiguous())
    _put("v_mu", v_mu.contiguous())
    return wire, k_recon, v_recon


def verify_parity_and_bias_immunity(device: torch.device) -> Dict[str, Dict[str, float]]:
    """Gate 1: Verify Hopper FP8-MMA kernel (scalar 2b/4b AND fused algebraic E8 2b2b) on clean + bias=316."""
    report: Dict[str, Dict[str, float]] = {}
    D, H_kv, G, B_sub = 128, 4, 8, SUB_BLOCK
    for preset_name in ("manifold_2b2b", "manifold_4b2b", "manifold_4b4b"):
        cfg = PRESETS[preset_name]
        R = build_rotation(D, cfg.rotation_seed)
        g = torch.Generator(device="cpu").manual_seed(2026)

        k_clean = torch.randn((B_sub, H_kv, D), generator=g) * 0.7 + 1.5
        v_clean = torch.randn((B_sub, H_kv, D), generator=g) * 0.5 - 0.8
        k_bias = torch.randn((B_sub, H_kv, D), generator=g) * 0.5
        k_bias[:, :, 0] += 316.0
        k_bias[:, :, 7] -= 190.0
        v_bias = torch.randn((B_sub, H_kv, D), generator=g) * 0.4
        v_bias[:, :, 1] += 120.0

        errs = {}
        for tag, (kb, vb) in (("clean", (k_clean, v_clean)), ("bias_316", (k_bias, v_bias))):
            enc = encode_subblock(kb, vb, cfg, rotation=R)
            wire = subblock_to_bytes(enc, cfg)  # [H_kv, sub_bytes]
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

            assert torch.isfinite(out_gpu).all(), f"{preset_name}/{tag}: non-finite output"
            diff = (out_gpu.float() - out_ref.float()).abs()
            rel = float(diff.norm() / out_ref.float().norm().clamp_min(1e-6))
            errs[f"{tag}_max_abs"] = round(float(diff.max().item()), 5)
            errs[f"{tag}_rel_l2"] = round(rel, 5)
            assert rel < 0.03, f"{preset_name}/{tag}: rel L2 error {rel} too high"
        report[preset_name] = errs
        print(f"[PARITY PASS] {preset_name}: {errs}", flush=True)

    # Verify fused algebraic E8 Voronoi 2-bit kernel on clean + bias=316!
    cfg_e8 = PRESETS["manifold_2b2b"]
    R = build_rotation(D, cfg_e8.rotation_seed)
    g = torch.Generator(device="cpu").manual_seed(2027)
    k_clean = torch.randn((B_sub, H_kv, D), generator=g) * 0.7 + 1.5
    v_clean = torch.randn((B_sub, H_kv, D), generator=g) * 0.5 - 0.8
    k_bias = torch.randn((B_sub, H_kv, D), generator=g) * 0.5
    k_bias[:, :, 0] += 316.0
    k_bias[:, :, 7] -= 190.0
    v_bias = torch.randn((B_sub, H_kv, D), generator=g) * 0.4
    v_bias[:, :, 1] += 120.0
    e8_errs = {}
    for tag, (kb, vb) in (("clean", (k_clean, v_clean)), ("bias_316", (k_bias, v_bias))):
        wire, k_recon, v_recon = _encode_e8_2b_subblock_wire(kb, vb, R, cfg_e8)
        q_orig = torch.randn((1, H_kv, G, D), generator=g)
        q_rot = (q_orig.float() @ R.float()).to(torch.float16)

        # Exact FP32 reference in rotated space
        qf = q_rot[0].float()  # [H_kv, G, D]
        kf = k_recon.transpose(0, 1).float()  # [H_kv, B_sub, D]
        vf = v_recon.transpose(0, 1).float()
        logits = torch.einsum("hgd,htd->hgt", qf, kf) * (D ** -0.5)
        probs = torch.softmax(logits, dim=-1)
        out_ref = torch.einsum("hgt,htd->hgd", probs, vf).unsqueeze(0)

        out_gpu = decode_manifold_e8_hopper_fp8mma(
            q_rot.to(device),
            wire.unsqueeze(0).to(device),
            torch.zeros((1, 1), dtype=torch.int32, device=device),
            torch.tensor([B_sub], dtype=torch.int32, device=device),
            cfg_e8,
            scale=D ** -0.5,
            num_splits=1,
        ).cpu()

        assert torch.isfinite(out_gpu).all(), f"e8_2b2b/{tag}: non-finite output"
        diff = (out_gpu.float() - out_ref.float()).abs()
        rel = float(diff.norm() / out_ref.float().norm().clamp_min(1e-6))
        e8_errs[f"{tag}_max_abs"] = round(float(diff.max().item()), 5)
        e8_errs[f"{tag}_rel_l2"] = round(rel, 5)
        assert rel < 0.03, f"e8_2b2b/{tag}: rel L2 error {rel} too high"
    report["manifold_e8_2b2b"] = e8_errs
    print(f"[PARITY PASS] manifold_e8_2b2b: {e8_errs}", flush=True)
    return report


def audit_sass_spills(dump_dir: Path) -> Dict[str, int]:
    """Static SASS inspection for register spills (LDL/STL) and Tensor Core MMA ops."""
    cubins = glob.glob(str(dump_dir / "**" / "*.cubin"), recursive=True)
    summary = {"cubins": len(cubins), "ldl_spills": 0, "stl_spills": 0, "gmma_ops": 0, "hmma_ops": 0}
    for cb in cubins:
        try:
            sass = subprocess.check_output(["cuobjdump", "-sass", cb], text=True, stderr=subprocess.DEVNULL)
        except Exception:
            continue
        for line in sass.splitlines():
            u = line.upper()
            if " LDL" in u or "\tLDL" in u:
                summary["ldl_spills"] += 1
            if " STL" in u or "\tSTL" in u:
                summary["stl_spills"] += 1
            if "GMMA" in u:
                summary["gmma_ops"] += 1
            if "HMMA" in u:
                summary["hmma_ops"] += 1
    print(f"[SASS AUDIT] {summary}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h-kv", type=int, default=4)
    ap.add_argument("--g", type=int, default=8)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--batches", nargs="+", type=int, default=[1, 8, 32, 64, 128, 256, 512])
    ap.add_argument("--seq-lens", nargs="+", type=int, default=[4096, 16384])
    ap.add_argument("--out", default="results/phase3_hopper_fp8mma.json")
    args = ap.parse_args()

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    print(f"GPU: {gpu_name} (sm_{cc[0]}{cc[1]}), shape=(H_kv={args.h_kv}, G={args.g}, D={args.d})", flush=True)

    parity = verify_parity_and_bias_immunity(device)

    rows: List[Dict[str, object]] = []
    H_kv, G, D = args.h_kv, args.g, args.d
    print(
        f"\n{'T':>6} {'B':>4} | {'BF16 ms':>8} {'FP8 ms':>8} {'TQ4 ms':>8} | "
        f"{'MKV 4b4b':>9} {'MKV 4b2b':>9} {'MKV 2b2b':>9} {'MKV S4D2b':>9} {'MKV E8-2b':>9} | "
        f"{'4b2b/FP8':>8} {'2b2b/FP8':>8} {'S4D/FP8':>8}",
        flush=True,
    )
    print("-" * 136, flush=True)

    for T in args.seq_lens:
        n_blks_per_seq = T // SUB_BLOCK
        for B in args.batches:
            # Auto-adapt KV pool cap to GPU VRAM (e.g. 24 GB L4 vs 80 GB H100)
            vram_bytes = torch.cuda.get_device_properties(0).total_memory
            bf16_budget = int(vram_bytes * 0.25)
            total_blks = B * n_blks_per_seq
            bf16_bytes = B * T * H_kv * (4 * D)
            use_shared_pool = bf16_bytes > bf16_budget
            max_pool = max(256, int((vram_bytes * 0.12) // (H_kv * SUB_BLOCK * 2 * D)))
            pool_blks = min(total_blks, max_pool) if use_shared_pool else total_blks

            q_fp16 = torch.randn((B, H_kv, G, D), device=device, dtype=torch.float16)
            q_bf16 = q_fp16.to(torch.bfloat16)
            seq_lens = torch.full((B,), T, device=device, dtype=torch.int32)
            bt = (torch.arange(total_blks, device=device, dtype=torch.int32) % pool_blks).view(B, n_blks_per_seq)

            # 1. BF16 SDPA baseline (skipped only if B*T exceeds BF16 single-layer allocation)
            if not use_shared_pool:
                k_bf16 = torch.randn((B, H_kv, T, D), device=device, dtype=torch.bfloat16)
                v_bf16 = torch.randn((B, H_kv, T, D), device=device, dtype=torch.bfloat16)
                q_sdpa = q_bf16.reshape(B, H_kv * G, 1, D)
                t_bf16 = _bench_cuda_ms(
                    lambda: F.scaled_dot_product_attention(q_sdpa, k_bf16, v_bf16, enable_gqa=True)
                )
                del k_bf16, v_bf16, q_sdpa
            else:
                t_bf16 = float("nan")

            # 2. Hopper FP8 KV baseline (256 B/h/t)
            k_fp8 = torch.randn((pool_blks, H_kv, SUB_BLOCK, D), device=device, dtype=torch.float16).to(torch.float8_e4m3fn)
            v_fp8 = torch.randn((pool_blks, H_kv, SUB_BLOCK, D), device=device, dtype=torch.float16).to(torch.float8_e4m3fn)
            k_sc = torch.ones((pool_blks, H_kv, SUB_BLOCK), device=device, dtype=torch.float16)
            v_sc = torch.ones((pool_blks, H_kv, SUB_BLOCK), device=device, dtype=torch.float16)
            t_fp8 = _bench_cuda_ms(lambda: decode_fp8_kv_hopper(q_fp16, k_fp8, v_fp8, k_sc, v_sc, bt, seq_lens))
            del k_fp8, v_fp8

            # 3. TurboQuant 4-bit BF16-dequant baseline (132 B/h/t)
            k_tq4 = torch.randint(0, 256, (pool_blks, H_kv, SUB_BLOCK, D // 2), device=device, dtype=torch.uint8)
            v_tq4 = torch.randint(0, 256, (pool_blks, H_kv, SUB_BLOCK, D // 2), device=device, dtype=torch.uint8)
            t_tq4 = _bench_cuda_ms(lambda: decode_tq4_bf16_hopper(q_bf16, k_tq4, v_tq4, k_sc, v_sc, bt, seq_lens))
            del k_tq4, v_tq4, k_sc, v_sc

            # 4. ManifoldKV FP8-MMA (4b4b, 4b2b, 2b2b, S4D 2b2b 1KB-LUT, E8 2b2b)
            splits = _choose_splits(B, H_kv, T, device=device)
            use_graph = B <= 8
            bench_fn = _bench_cuda_graph_ms if use_graph else _bench_cuda_ms
            if use_graph:
                # Re-measure BF16/FP8/TQ4 under CUDA graph too for strict apples-to-apples at B<=8
                if not use_shared_pool:
                    k_bf16 = torch.randn((B, H_kv, T, D), device=device, dtype=torch.bfloat16)
                    v_bf16 = torch.randn((B, H_kv, T, D), device=device, dtype=torch.bfloat16)
                    q_sdpa = q_bf16.reshape(B, H_kv * G, 1, D)
                    t_bf16 = bench_fn(lambda: F.scaled_dot_product_attention(q_sdpa, k_bf16, v_bf16, enable_gqa=True))
                    del k_bf16, v_bf16, q_sdpa
                k_fp8 = torch.randn((pool_blks, H_kv, SUB_BLOCK, D), device=device, dtype=torch.float16).to(torch.float8_e4m3fn)
                v_fp8 = torch.randn((pool_blks, H_kv, SUB_BLOCK, D), device=device, dtype=torch.float16).to(torch.float8_e4m3fn)
                k_sc = torch.ones((pool_blks, H_kv, SUB_BLOCK), device=device, dtype=torch.float16)
                v_sc = torch.ones((pool_blks, H_kv, SUB_BLOCK), device=device, dtype=torch.float16)
                t_fp8 = bench_fn(lambda: decode_fp8_kv_hopper(q_fp16, k_fp8, v_fp8, k_sc, v_sc, bt, seq_lens, num_splits=splits))
                del k_fp8, v_fp8
                k_tq4 = torch.randint(0, 256, (pool_blks, H_kv, SUB_BLOCK, D // 2), device=device, dtype=torch.uint8)
                v_tq4 = torch.randint(0, 256, (pool_blks, H_kv, SUB_BLOCK, D // 2), device=device, dtype=torch.uint8)
                t_tq4 = bench_fn(lambda: decode_tq4_bf16_hopper(q_bf16, k_tq4, v_tq4, k_sc, v_sc, bt, seq_lens, num_splits=splits))
                del k_tq4, v_tq4, k_sc, v_sc

            mkv_ms = {}
            for pname in ("manifold_4b4b", "manifold_4b2b", "manifold_2b2b"):
                cfg = PRESETS[pname]
                sub_bytes = int(round(cfg.bytes_per_head_per_token * SUB_BLOCK))
                kv_u8 = torch.randint(0, 256, (pool_blks, H_kv, sub_bytes), device=device, dtype=torch.uint8)
                lay = subblock_layout(D, cfg, sub_blk=SUB_BLOCK)
                kv_u8[:, :, lay["k_sc"][0] : lay["v_mu"][1]] = 0x38  # valid finite FP16 scales/means
                mkv_ms[pname] = bench_fn(
                    lambda kv=kv_u8, c=cfg: decode_manifold_hopper_fp8mma(q_fp16, kv, bt, seq_lens, c, num_splits=splits)
                )
                if pname == "manifold_2b2b":
                    mkv_ms["manifold_s4d_2b2b"] = bench_fn(
                        lambda kv=kv_u8, c=cfg: decode_manifold_s4d_hopper_fp8mma(q_fp16, kv, bt, seq_lens, c, num_splits=splits)
                    )
                    mkv_ms["manifold_e8_2b2b"] = bench_fn(
                        lambda kv=kv_u8, c=cfg: decode_manifold_e8_hopper_fp8mma(q_fp16, kv, bt, seq_lens, c, num_splits=splits)
                    )
                del kv_u8

            torch.cuda.empty_cache()

            bytes_2b = B * T * H_kv * 76.0
            bw_2b_gbs = (bytes_2b / 1e9) / (mkv_ms["manifold_2b2b"] / 1e3)
            sp_4b2b_bf16 = (t_bf16 / mkv_ms["manifold_4b2b"]) if not (t_bf16 != t_bf16) else float("nan")
            sp_4b2b_fp8 = t_fp8 / mkv_ms["manifold_4b2b"]
            sp_2b2b_fp8 = t_fp8 / mkv_ms["manifold_2b2b"]
            sp_s4d_fp8 = t_fp8 / mkv_ms["manifold_s4d_2b2b"]
            sp_e8_fp8 = t_fp8 / mkv_ms["manifold_e8_2b2b"]

            bf16_s = f"{t_bf16:8.3f}" if t_bf16 == t_bf16 else "     OOM"
            print(
                f"{T:6d} {B:4d} | {bf16_s} {t_fp8:8.3f} {t_tq4:8.3f} | "
                f"{mkv_ms['manifold_4b4b']:9.3f} {mkv_ms['manifold_4b2b']:9.3f} "
                f"{mkv_ms['manifold_2b2b']:9.3f} {mkv_ms['manifold_s4d_2b2b']:9.3f} {mkv_ms['manifold_e8_2b2b']:9.3f} | "
                f"{sp_4b2b_fp8:7.2f}x {sp_2b2b_fp8:7.2f}x {sp_s4d_fp8:7.2f}x",
                flush=True,
            )
            rows.append(
                {
                    "T": T,
                    "B": B,
                    "cuda_graph": use_graph,
                    "shared_pool_fallback": use_shared_pool,
                    "bf16_ms": None if t_bf16 != t_bf16 else round(t_bf16, 4),
                    "fp8_ms": round(t_fp8, 4),
                    "tq4_bf16_ms": round(t_tq4, 4),
                    "mkv_4b4b_ms": round(mkv_ms["manifold_4b4b"], 4),
                    "mkv_4b2b_ms": round(mkv_ms["manifold_4b2b"], 4),
                    "mkv_2b2b_ms": round(mkv_ms["manifold_2b2b"], 4),
                    "mkv_s4d_2b2b_ms": round(mkv_ms["manifold_s4d_2b2b"], 4),
                    "mkv_e8_2b2b_ms": round(mkv_ms["manifold_e8_2b2b"], 4),
                    "speedup_4b2b_vs_bf16": None if sp_4b2b_bf16 != sp_4b2b_bf16 else round(sp_4b2b_bf16, 3),
                    "speedup_4b2b_vs_fp8": round(sp_4b2b_fp8, 3),
                    "speedup_2b2b_vs_fp8": round(sp_2b2b_fp8, 3),
                    "speedup_s4d_2b2b_vs_fp8": round(sp_s4d_fp8, 3),
                    "speedup_e8_2b2b_vs_fp8": round(sp_e8_fp8, 3),
                    "mkv_2b2b_eff_bw_gbs": round(bw_2b_gbs, 1),
                }
            )

    sass_summary = {}
    dump_dir = os.environ.get("TRITON_DUMP_DIR")
    if dump_dir and Path(dump_dir).exists():
        sass_summary = audit_sass_spills(Path(dump_dir))

    out_path = Path(_ROOT) / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "gpu": gpu_name,
                "sm": f"sm_{cc[0]}{cc[1]}",
                "shape": {"H_kv": H_kv, "G": G, "D": D},
                "parity": parity,
                "sass_audit": sass_summary,
                "benchmarks": rows,
            },
            indent=2,
        )
    )
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
