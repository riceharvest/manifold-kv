#!/usr/bin/env python3
"""bench_4models_quant_weights.py — Compound Quantized-Weights + Quantized-KV benchmark
for local-AI deployments across the 4 target modern production architectures:

  1. Qwen/Qwen3.8-27B          (popular local quants: UD-Q4_K_XL / AWQ-INT4 / FP8)
  2. Qwen/Qwen3.8-Flash-Next   (popular local quants: UD-Q4_K_XL / Q4_K_M)
  3. thinkingmachines/Inkling-2-Mini (popular local quants: UD-Q4_K_M / NF4)
  4. tencent/Hy4-flash (MLA)   (popular local quants: Q4_K_M / FP8)

For each architecture, applies realistic weight quantization to the attention projections
(W_q, W_k, W_v for GQA; W_kv_a, W_k_pe for MLA):
  - BF16 (full-precision reference)
  - FP8 E4M3 (per-channel W8A16, matching Qwen3.8-27B-FP8 / Hy4-flash-FP8)
  - AWQ-INT4 (group-128 asymmetric 4-bit, matching AWQ-INT4 / MLX-4bit)
  - Q4_K_M (group-32 super-block 4-bit with 6-bit sub-scales, matching GGUF Q4_K_M / UD-Q4_K_XL)

Then measures BOTH:
  - kv_only_rel_mse: attention output MSE vs the SAME quantized-weight model with exact FP16 KV
  - total_rel_mse:   compound MSE vs full BF16 weights + exact BF16 KV

Comparing: FP16 KV (exact), FP8 E4M3 KV, TurboQuant-MSE (_nc) 2b/5b, ManifoldKV 2b/5b FP16-sc.
"""
import json
import math
import os
import sys
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import mkv_core as mkv

# Reproduces the committed v1 artifacts (BLK=256, FP8 scales) via the frozen v1
# layout in scripts/mkv_layout_v1.py; the shipped codec is v2 (manifold_kv/codec.py).
from mkv_layout_v1 import (
    ManifoldKVConfig,
    dequantize_mla_subblocks,
    dequantize_subblocks,
    quantize_mla_subblocks,
    quantize_subblocks,
)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda"), torch.cuda.get_device_name(0)
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu"), torch.xpu.get_device_name(0)
    return torch.device("cpu"), "CPU"


def quantize_weight(W: torch.Tensor, mode: str) -> torch.Tensor:
    """Simulate popular local-AI weight quantization formats on a [out, in] linear weight."""
    if mode == "bf16":
        return W.to(torch.bfloat16).float()
    if mode == "fp8_e4m3":
        # Per-output-channel FP8 E4M3 (matches vLLM / HF FP8 checkpoints)
        scale = W.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 448.0
        q = (W / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
        return q * scale
    if mode == "awq_int4_g128":
        # Asymmetric 4-bit group-128 (matches AWQ-INT4 / GPTQ-4bit / MLX-4bit)
        out_f, in_f = W.shape
        g = 128
        Wg = W.view(out_f, in_f // g, g)
        wmin = Wg.amin(dim=-1, keepdim=True)
        wmax = Wg.amax(dim=-1, keepdim=True)
        scale = (wmax - wmin).clamp(min=1e-8) / 15.0
        zp = (-wmin / scale).round().clamp(0, 15)
        q = (Wg / scale + zp).round().clamp(0, 15)
        return ((q - zp) * scale).view(out_f, in_f)
    if mode == "q4_k_m_g32":
        # Group-32 asymmetric 4-bit with 6-bit quantized sub-block scales (matches GGUF Q4_K_M)
        out_f, in_f = W.shape
        g = 32
        Wg = W.view(out_f, in_f // g, g)
        wmin = Wg.amin(dim=-1, keepdim=True)
        wmax = Wg.amax(dim=-1, keepdim=True)
        raw_scale = (wmax - wmin).clamp(min=1e-8) / 15.0
        # 6-bit super-block scale quantization across 8 sub-blocks (= 256 weights)
        sb = raw_scale.view(out_f, -1, 8, 1)
        sb_max = sb.amax(dim=2, keepdim=True).clamp(min=1e-8)
        q_scale = ((sb / sb_max * 63.0).round().clamp(1, 63) / 63.0 * sb_max).view_as(raw_scale)
        q = ((Wg - wmin) / q_scale).round().clamp(0, 15)
        return (q * q_scale + wmin).view(out_f, in_f)
    raise ValueError(mode)


def bench_gqa_quant_weights(
    dev,
    name: str,
    Hkv: int,
    D: int,
    d_model: int,
    has_qk_norm: bool,
    rotary_dim: int,
    weight_modes: list,
    T: int = 2048,
):
    torch.manual_seed(42)
    # Realistic hidden states with channel outliers + persistent DC drift (typical of Qwen3.8 / Inkling)
    x = torch.randn(1, T, d_model, device=dev, dtype=torch.float32) * 0.5
    x[:, :, :16] *= 4.0  # activation outlier channels
    x += torch.randn(1, 1, d_model, device=dev) * 0.35  # persistent DC bias

    # True BF16 projection weights
    W_q = torch.randn(Hkv * D, d_model, device=dev) / math.sqrt(d_model)
    W_k = torch.randn(Hkv * D, d_model, device=dev) / math.sqrt(d_model)
    W_v = torch.randn(Hkv * D, d_model, device=dev) / math.sqrt(d_model)
    # Query at final 64 positions
    x_q = x[:, -64:, :]

    def project(Wq, Wk, Wv):
        q = F.linear(x_q, Wq).view(1, 64, Hkv, D).transpose(1, 2)
        k = F.linear(x, Wk).view(1, T, Hkv, D).transpose(1, 2)
        v = F.linear(x, Wv).view(1, T, Hkv, D).transpose(1, 2)
        if has_qk_norm:
            q = q * torch.rsqrt(q.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            k = k * torch.rsqrt(k.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        else:
            # Non-QK-norm: persistent key channel bias + scale variation
            k = k * 1.4 + 0.6
        return q, k, v

    # Full-precision reference (BF16 weights + exact KV)
    q_bf, k_bf, v_bf = project(
        quantize_weight(W_q, "bf16"),
        quantize_weight(W_k, "bf16"),
        quantize_weight(W_v, "bf16"),
    )
    ref_bf16 = F.scaled_dot_product_attention(q_bf, k_bf, v_bf)
    ref_bf16_norm = ref_bf16.pow(2).mean().item()

    out = {"arch": name, "Hkv": Hkv, "D": D, "d_model": d_model, "weight_modes": {}}
    for wm in weight_modes:
        Wq = quantize_weight(W_q, wm)
        Wk = quantize_weight(W_k, wm)
        Wv = quantize_weight(W_v, wm)
        q, k, v = project(Wq, Wk, Wv)

        ref_w = F.scaled_dot_product_attention(q, k, v)
        ref_w_norm = ref_w.pow(2).mean().item()

        def eval_kv(kh, vh):
            o = F.scaled_dot_product_attention(q, kh, vh)
            kv_mse = (o - ref_w).pow(2).mean().item() / ref_w_norm
            tot_mse = (o - ref_bf16).pow(2).mean().item() / ref_bf16_norm
            return {"kv_only_rel_mse": round(kv_mse, 7), "total_rel_mse": round(tot_mse, 7)}

        mres = {
            "exact_fp16_kv": eval_kv(k, v),
            "fp8_kv": eval_kv(k.to(torch.float8_e4m3fn).float(), v.to(torch.float8_e4m3fn).float()),
        }

        # TurboQuant-MSE (_nc) 2b & 5b
        for b in (2, 5):
            kh_t = mkv.quant_turboquant_mse(k[0], bits=b, rot_type="haar", nc=True, use_beta_cb=False).unsqueeze(0)
            vh_t = mkv.quant_turboquant_mse(v[0], bits=b, rot_type="haar", nc=True, use_beta_cb=False).unsqueeze(0)
            mres[f"tq_mse_nc_{b}b{b}b"] = eval_kv(kh_t, vh_t)

        # ManifoldKV 2b/2b & 5b/5b FP16-sc
        M = T // 256
        for label, b, fp16_sc in [("mkv_2b2b", 2, False), ("mkv_5b5b_fp16", 5, True)]:
            cfg = ManifoldKVConfig(
                name=label,
                k_bits=b,
                v_bits=b,
                head_dim=D,
                qk_norm=has_qk_norm,
                rotary_dim=rotary_dim,
                fp16_scales=fp16_sc,
                v_scale_mode="unbiased",
            )
            k_blk = k[0].transpose(0, 1).contiguous().view(M, 256, Hkv, D)
            v_blk = v[0].transpose(0, 1).contiguous().view(M, 256, Hkv, D)
            sb = quantize_subblocks(k_blk, v_blk, cfg)
            kh_b, vh_b = dequantize_subblocks(sb, Hkv, cfg, out_dtype=torch.float32)
            kh_m = kh_b.reshape(T, Hkv, D).transpose(0, 1).unsqueeze(0)
            vh_m = vh_b.reshape(T, Hkv, D).transpose(0, 1).unsqueeze(0)
            mres[label] = eval_kv(kh_m, vh_m)

        out["weight_modes"][wm] = mres
    return out


def bench_mla_quant_weights(dev, weight_modes: list, T: int = 2048):
    """Hy4-flash MLA: W_kv_a projects d_model -> kv_lora_rank=512 (pre-kv_a_layernorm) + k_pe=64."""
    torch.manual_seed(77)
    d_model = 4096
    c_dim = 512
    x = torch.randn(1, T, d_model, device=dev, dtype=torch.float32) * 0.5
    x[:, :, :16] *= 4.0
    x += torch.randn(1, 1, d_model, device=dev) * 0.35

    W_kv_a = torch.randn(c_dim, d_model, device=dev) / math.sqrt(d_model)
    c_bf = F.linear(x, quantize_weight(W_kv_a, "bf16"))[0]  # [T, 512]
    c_bf = c_bf * torch.rsqrt(c_bf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    c_bf_norm = c_bf.pow(2).mean().item()

    out = {"arch": "tencent/Hy4-flash (MLA)", "kv_lora_rank": 512, "k_pe": 64, "weight_modes": {}}
    for wm in weight_modes:
        Wa = quantize_weight(W_kv_a, wm)
        c_w = F.linear(x, Wa)[0]
        c_w = c_w * torch.rsqrt(c_w.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        c_w_norm = c_w.pow(2).mean().item()

        def eval_c(ch):
            kv_mse = (ch - c_w).pow(2).mean().item() / c_w_norm
            tot_mse = (ch - c_bf).pow(2).mean().item() / c_bf_norm
            return {"kv_only_rel_mse": round(kv_mse, 7), "total_rel_mse": round(tot_mse, 7)}

        mres = {
            "exact_fp16_mla": eval_c(c_w),
            "fp8_mla": eval_c(c_w.to(torch.float8_e4m3fn).float()),
        }
        for b in (2, 5):
            ch_t = mkv.quant_turboquant_mse(c_w.unsqueeze(0), bits=b, rot_type="haar", nc=True, use_beta_cb=False)[0]
            mres[f"tq_mse_nc_{b}b"] = eval_c(ch_t)

        M = T // 256
        k_pe_dummy = torch.zeros(M, 256, 1, 64, device=dev, dtype=torch.float32)
        for label, b, fp16_sc in [("mkv_mla_2b", 2, False), ("mkv_mla_5b_fp16", 5, True)]:
            codes, mu, sc, bmu, kpe_q = quantize_mla_subblocks(c_w.view(M, 256, 1, c_dim), k_pe_dummy, bits=b, fp16_scales=fp16_sc)
            ch_m, _ = dequantize_mla_subblocks(codes, mu, sc, bmu, kpe_q, bits=b, head_dim=c_dim, out_dtype=torch.float32)
            mres[label] = eval_c(ch_m.reshape(T, c_dim))

        out["weight_modes"][wm] = mres
    return out


def main():
    dev, dev_name = get_device()
    print(f"=== Quantized-Weights + Quantized-KV Benchmark on {dev_name} ({dev}) ===", flush=True)
    res = {"device": dev_name, "torch": torch.__version__, "models": {}}

    res["models"]["qwen38_27b"] = bench_gqa_quant_weights(
        dev, "Qwen/Qwen3.8-27B", Hkv=4, D=256, d_model=5120,
        has_qk_norm=True, rotary_dim=64,
        weight_modes=["bf16", "fp8_e4m3", "awq_int4_g128", "q4_k_m_g32"],
    )
    res["models"]["qwen38_flash_next"] = bench_gqa_quant_weights(
        dev, "Qwen/Qwen3.8-Flash-Next", Hkv=2, D=256, d_model=4096,
        has_qk_norm=True, rotary_dim=64,
        weight_modes=["bf16", "q4_k_m_g32"],
    )
    res["models"]["inkling_2_mini"] = bench_gqa_quant_weights(
        dev, "thinkingmachines/Inkling-2-Mini", Hkv=8, D=128, d_model=2560,
        has_qk_norm=False, rotary_dim=0,
        weight_modes=["bf16", "q4_k_m_g32", "awq_int4_g128"],
    )
    res["models"]["hy4_flash_mla"] = bench_mla_quant_weights(
        dev, weight_modes=["bf16", "fp8_e4m3", "q4_k_m_g32"],
    )

    out_path = os.environ.get("BENCH_OUT", str(ROOT / "results" / "bench_4models_quant_weights.json"))
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Saved -> {out_path}", flush=True)

    for mkey, mdata in res["models"].items():
        print(f"\n--- {mdata['arch']} ---")
        for wm, arms in mdata["weight_modes"].items():
            print(f"  [Weights: {wm}]")
            for a, v in arms.items():
                print(f"    {a:<18} kv_only_mse={v['kv_only_rel_mse']:.6f}  total_vs_bf16={v['total_rel_mse']:.6f}")


if __name__ == "__main__":
    main()
