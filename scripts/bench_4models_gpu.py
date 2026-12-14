#!/usr/bin/env python3
"""bench_4models_gpu.py — Multi-GPU (RTX 3060 CUDA, Intel Arc Pro B70 XPU, Colab L4 CUDA)
benchmark & parity suite for all 4 target production architectures:
  1. Qwen/Qwen3.8-27B-FP8      (16 global GQA, Hkv=4, D=256, QK-norm, partial RoPE 0.25)
  2. Qwen/Qwen3.8-Flash-Next   (12 global GQA, Hkv=2, D=256, QK-norm, partial RoPE 0.25)
  3. thinkingmachines/Inkling-2-Mini (8 global GQA, Hkv=8, D=128, 0B K-RMS, no RoPE)
  4. tencent/Hy4-flash         (12 global MLA/DSA, kv_lora_rank=512 kv_a_layernorm + k_pe=64)

Compares BF16 vs FP8 E4M3 vs TurboQuant-MSE (_nc) vs ManifoldKV (2b/2b & 5b/5b FP16-sc).
"""
import json
import math
import os
import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import mkv_core as mkv

# This harness reproduces the committed v1 artifacts (BLK=256, LAG=128, FP8 scales),
# so it runs on the frozen v1 layout kept in scripts/mkv_layout_v1.py.  The shipped
# codec is v2 (sub-block B=64, FP16 DC mean, sign-bit gate) and lives in
# manifold_kv/layout.py + manifold_kv/codec.py — bench_v2_* cover that one.
from mkv_layout_v1 import (
    BLK,
    F8,
    ManifoldKVConfig,
    dequantize_mla_subblocks,
    dequantize_subblocks,
    lloyd_max_codebook,
    pack_codes,
    quantize_mla_subblocks,
    quantize_subblocks,
    subblock_nbytes,
    subblock_offsets,
    unpack_codes,
)

try:  # v1 Triton unpack helpers (FP8-scale signature); optional, GPU-only
    from manifold_kv.kernels import HAVE_TRITON, triton_unpack_2bit, triton_unpack_5bit
except ImportError:  # pragma: no cover - the v2 kernels do not carry the v1 API
    HAVE_TRITON = False
    triton_unpack_2bit = None
    triton_unpack_5bit = None

HAS_V1_TRITON_UNPACK = triton_unpack_2bit is not None and triton_unpack_5bit is not None


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda"), torch.cuda.get_device_name(0)
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu"), torch.xpu.get_device_name(0)
    return torch.device("cpu"), "CPU"


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "xpu":
        torch.xpu.synchronize()


def test_triton_parity(dev):
    if not (dev.type == "cuda" and HAS_V1_TRITON_UNPACK):
        return {"skipped": f"device={dev.type}, HAVE_TRITON={HAVE_TRITON}, v1_unpack={HAS_V1_TRITON_UNPACK}"}
    res = {}
    torch.manual_seed(0)
    for D in (128, 256, 512):
        # 2-bit parity
        idx2 = torch.randint(0, 4, (64, 4, D), device=dev, dtype=torch.long)
        pk2 = pack_codes(idx2, 2)
        mu8 = torch.randn((64, 4), device=dev).clamp(-10, 10).to(F8)
        sc8 = torch.rand((64, 4), device=dev).clamp(0.05, 4.0).to(F8)
        cb2, _ = lloyd_max_codebook(2, dev)
        ref2 = cb2[unpack_codes(pk2, 2, D)] * sc8.float().unsqueeze(-1) + mu8.float().unsqueeze(-1)
        got2 = triton_unpack_2bit(pk2, mu8, sc8, cb2)
        diff2 = float((ref2 - got2).abs().max().item())

        # 5-bit FP16-scale parity
        idx5 = torch.randint(0, 32, (64, 4, D), device=dev, dtype=torch.long)
        pk5 = pack_codes(idx5, 5)
        mu16 = torch.randn((64, 4), device=dev).to(torch.float16)
        sc16 = torch.rand((64, 4), device=dev).clamp(0.05, 4.0).to(torch.float16)
        cb5, _ = lloyd_max_codebook(5, dev)
        ref5 = cb5[unpack_codes(pk5, 5, D)] * sc16.float().unsqueeze(-1) + mu16.float().unsqueeze(-1)
        got5 = triton_unpack_5bit(pk5, mu16, sc16, cb5, fp16_scales=True)
        diff5 = float((ref5 - got5).abs().max().item())
        res[f"D{D}"] = {"2bit_max_diff": diff2, "5bit_fp16_max_diff": diff5, "passed": (diff2 < 1e-6 and diff5 < 1e-6)}
        print(f"  [TRITON PARITY D={D}] 2-bit max_diff={diff2:.2e} | 5-bit FP16 max_diff={diff5:.2e}", flush=True)
    return res


def bench_gqa_model(name, L_glob, Hq, Hkv, D, qk_norm, rotary_dim, dev):
    print(f"\n=== {name} (L_glob={L_glob}, Hq={Hq}, Hkv={Hkv}, D={D}, qk_norm={qk_norm}, rope={rotary_dim}) ===", flush=True)
    torch.manual_seed(42)
    T = 4096  # 16 blocks of 256
    M = T // BLK
    # Realistic anisotropic QK-norm + DC-coherent KV distribution (rho_DC ~ 0.45, anisotropic gain ~ 8x)
    dc_k = torch.randn(1, 1, Hkv, D, device=dev) * 0.9
    dc_v = torch.randn(1, 1, Hkv, D, device=dev) * 0.8
    k_pre = dc_k + torch.randn(M, BLK, Hkv, D, device=dev) * 0.8
    v_ref = dc_v + torch.randn(M, BLK, Hkv, D, device=dev) * 0.8
    g_gain = torch.exp(torch.linspace(-1.2, 1.2, D, device=dev)) if qk_norm else None
    if qk_norm:
        k_exact = (k_pre * torch.rsqrt(k_pre.square().mean(dim=-1, keepdim=True) + 1e-6)) * g_gain.view(1, 1, 1, D)
    else:
        k_exact = k_pre
    q = torch.randn(1, Hq, 64, D, device=dev) * (1.0 / math.sqrt(D))

    def attn_out(k_t, v_t):
        # k_t, v_t: [T, Hkv, D] -> [1, Hq, T, D]
        g = Hq // Hkv
        kh = k_t.permute(1, 0, 2).repeat_interleave(g, dim=0).unsqueeze(0).float()
        vh = v_t.permute(1, 0, 2).repeat_interleave(g, dim=0).unsqueeze(0).float()
        return F.scaled_dot_product_attention(q.float(), kh, vh)

    o_ref = attn_out(k_exact.reshape(T, Hkv, D), v_ref.reshape(T, Hkv, D))
    results = {"stock_global_bpt": L_glob * Hkv * 4 * D, "methods": {}}

    # 1. FP8 E4M3 KV (2.0x)
    k_fp8 = k_exact.clamp(-448, 448).to(F8)
    v_fp8 = v_ref.clamp(-448, 448).to(F8)
    o_fp8 = attn_out(k_fp8.float().reshape(T, Hkv, D), v_fp8.float().reshape(T, Hkv, D))
    err_fp8 = float((o_ref - o_fp8).square().mean().item() / o_ref.square().mean().item())
    sync(dev)
    t0 = time.perf_counter()
    for _ in range(30):
        _ = k_fp8.float(); _ = v_fp8.float()
    sync(dev)
    ms_fp8 = (time.perf_counter() - t0) * 1000.0 / 30.0
    results["methods"]["fp8_kv"] = {"bpt": L_glob * Hkv * 2 * D, "comp": 2.0, "attn_rel_mse": err_fp8, "deq_ms_4k_1layer": ms_fp8}

    # 2. TurboQuant-MSE _nc 2b/2b & 5b/5b
    for bits in (2, 5):
        kh_tq = mkv.quant_turboquant_mse(k_exact.reshape(T, Hkv, D).transpose(0, 1), bits=bits, rot_type="haar", nc=True, use_beta_cb=False).transpose(0, 1)
        vh_tq = mkv.quant_turboquant_mse(v_ref.reshape(T, Hkv, D).transpose(0, 1), bits=bits, rot_type="haar", nc=True, use_beta_cb=False).transpose(0, 1)
        o_tq = attn_out(kh_tq, vh_tq)
        err_tq = float((o_ref - o_tq).square().mean().item() / o_ref.square().mean().item())
        b_head = 2.0 * (D * bits / 8.0 + 2.0)
        results["methods"][f"tq_mse_nc_{bits}b{bits}b"] = {"bpt": L_glob * Hkv * b_head, "comp": round((4 * D) / b_head, 2), "attn_rel_mse": err_tq}

    # 3. ManifoldKV 2b/2b & 5b/5b (FP16 scales, unbiased V)
    for tag, bits, fp16_sc in [("mkv_2b2b", 2, False), ("mkv_5b5b_fp16", 5, True)]:
        cfg = ManifoldKVConfig(
            tag, k_bits=bits, v_bits=bits, head_dim=D, qk_norm=qk_norm,
            v_scale_mode="unbiased", fp16_scales=fp16_sc, rotary_dim=rotary_dim,
            num_sinks=(0 if rotary_dim == 0 else 4),
        )
        sb = quantize_subblocks(k_pre if qk_norm else k_exact, v_ref, cfg)
        kh, vh = dequantize_subblocks(sb, Hkv, cfg, k_norm_weight=g_gain, out_dtype=torch.float32)
        o_m = attn_out(kh.reshape(T, Hkv, D), vh.reshape(T, Hkv, D))
        err_m = float((o_ref - o_m).square().mean().item() / o_ref.square().mean().item())

        # Benchmark Triton unpack speed on CUDA (or PyTorch dequant on XPU)
        offs = subblock_offsets(Hkv, cfg)
        kc_raw = sb[:, offs["k_codes"][0] : offs["k_codes"][1]].reshape(M * BLK, Hkv, D * bits // 8)
        sc_dt = torch.float16 if fp16_sc else F8
        kmu = sb[:, offs["k_mu"][0] : offs["k_mu"][1]].contiguous().view(sc_dt).view(M * BLK, Hkv)
        ksc = sb[:, offs["k_sc"][0] : offs["k_sc"][1]].contiguous().view(sc_dt).view(M * BLK, Hkv)
        cb, _ = lloyd_max_codebook(bits, dev)
        sync(dev)
        t0 = time.perf_counter()
        for _ in range(30):
            if dev.type == "cuda" and HAS_V1_TRITON_UNPACK:
                if bits == 2:
                    _ = triton_unpack_2bit(kc_raw, kmu, ksc, cb)
                else:
                    _ = triton_unpack_5bit(kc_raw, kmu, ksc, cb, fp16_scales=fp16_sc)
            else:
                _ = cb[unpack_codes(kc_raw, bits, D)] * ksc.float().unsqueeze(-1) + kmu.float().unsqueeze(-1)
        sync(dev)
        ms_unpack = (time.perf_counter() - t0) * 1000.0 / 30.0
        b_head = cfg.bytes_per_head_per_token
        results["methods"][tag] = {
            "bpt": L_glob * Hkv * b_head, "comp": round(cfg.compression_ratio, 2),
            "attn_rel_mse": err_m, "triton_or_xpu_unpack_ms_4k_1layer": round(ms_unpack, 3),
        }

    for k, v in results["methods"].items():
        ms_s = f" | unpack={v.get('triton_or_xpu_unpack_ms_4k_1layer', v.get('deq_ms_4k_1layer', 0)):.3f}ms" if ('triton_or_xpu_unpack_ms_4k_1layer' in v or 'deq_ms_4k_1layer' in v) else ""
        print(f"  {k:<18} {v['bpt']:>7.0f} B/tok ({v['comp']:>4.2f}x) | attn_rel_MSE={v['attn_rel_mse']:.6f}{ms_s}", flush=True)
    return results


def bench_hy4_mla(dev):
    print("\n=== tencent/Hy4-flash (MLA: 12 DSA layers, kv_lora_rank=512 kv_a_layernorm + k_pe=64) ===", flush=True)
    torch.manual_seed(42)
    L_glob, T, D_lat, D_pe = 12, 4096, 512, 64
    M = T // BLK
    dc_lat = torch.randn(1, 1, 1, D_lat, device=dev) * 0.9
    c_pre = dc_lat + torch.randn(M, BLK, 1, D_lat, device=dev) * 0.8
    k_pe = torch.randn(M, BLK, 1, D_pe, device=dev) * 0.5
    ln_w = torch.exp(torch.linspace(-1.0, 1.0, D_lat, device=dev))
    c_exact = (c_pre * torch.rsqrt(c_pre.square().mean(dim=-1, keepdim=True) + 1e-6)) * ln_w.view(1, 1, 1, D_lat)

    out = {"stock_global_bpt": L_glob * (D_lat + D_pe) * 2, "methods": {}}
    # FP8 E4M3 MLA
    c_fp8 = c_exact.clamp(-448, 448).to(F8).float()
    err_fp8 = float((c_exact - c_fp8).square().mean().item() / c_exact.square().mean().item())
    out["methods"]["fp8_mla"] = {"bpt": L_glob * (D_lat + D_pe * 2), "comp": round((D_lat + D_pe) * 2 / (D_lat + D_pe * 2), 2), "latent_rel_mse": err_fp8}

    # TQ-MSE _nc on post-LN c_kv
    for bits in (2, 5):
        c_tq = mkv.quant_turboquant_mse(c_exact.reshape(T, 1, D_lat).transpose(0, 1), bits=bits, rot_type="haar", nc=True, use_beta_cb=False).transpose(0, 1).reshape(M, BLK, 1, D_lat)
        err_tq = float((c_exact - c_tq).square().mean().item() / c_exact.square().mean().item())
        b_l = D_lat * bits / 8.0 + 2.0 + D_pe * 2.0
        out["methods"][f"tq_mse_nc_{bits}b"] = {"bpt": L_glob * b_l, "comp": round((D_lat + D_pe) * 2 / b_l, 2), "latent_rel_mse": err_tq}

    # ManifoldKV MLA (pre-kv_a_layernorm unit-RMS + block DC + H_512)
    for tag, bits, fp16_sc in [("mkv_mla_2b", 2, False), ("mkv_mla_5b_fp16", 5, True)]:
        codes, mu, sc, bmu, kpe_q = quantize_mla_subblocks(c_pre, k_pe, bits=bits, fp16_scales=fp16_sc)
        c_hat, _ = dequantize_mla_subblocks(codes, mu, sc, bmu, kpe_q, bits=bits, head_dim=D_lat, kv_a_ln_weight=ln_w, out_dtype=torch.float32)
        err_m = float((c_exact - c_hat).square().mean().item() / c_exact.square().mean().item())
        sc_b = 4.0 if fp16_sc else 2.0
        b_l = D_lat * bits / 8.0 + sc_b + D_lat / BLK + D_pe * 2.0
        out["methods"][tag] = {"bpt": L_glob * b_l, "comp": round((D_lat + D_pe) * 2 / b_l, 2), "latent_rel_mse": err_m}

    for k, v in out["methods"].items():
        print(f"  {k:<18} {v['bpt']:>7.0f} B/tok ({v['comp']:>4.2f}x) | latent_rel_MSE={v['latent_rel_mse']:.6f}", flush=True)
    return out


def main():
    dev, dev_name = get_device()
    print(f"Running 4-model Phase-3 benchmark on {dev_name} ({dev}, torch={torch.__version__})", flush=True)
    report = {"device": dev_name, "torch": torch.__version__, "triton": HAVE_TRITON}
    report["triton_parity"] = test_triton_parity(dev)
    report["qwen38_27b"] = bench_gqa_model("Qwen/Qwen3.8-27B-FP8", 16, 24, 4, 256, True, 64, dev)
    report["qwen38_flash_next"] = bench_gqa_model("Qwen/Qwen3.8-Flash-Next", 12, 24, 2, 256, True, 64, dev)
    report["inkling_2_mini"] = bench_gqa_model("thinkingmachines/Inkling-2-Mini", 8, 24, 8, 128, False, 0, dev)
    report["hy4_flash_mla"] = bench_hy4_mla(dev)

    out_path = os.environ.get("BENCH_OUT", str(ROOT / "results" / f"bench_4models_{dev.type}.json"))
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
