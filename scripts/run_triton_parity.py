#!/usr/bin/env python3
"""Committed CUDA Triton 2-bit planar unpack parity test -> saves verified JSON artifact."""
import json
import os
import sys
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "vllm_pr")))
sys.path.insert(0, "/content/vllm_pr")
from manifold_kv import layout, kernels


def main():
    assert torch.cuda.is_available(), "CUDA required for Triton parity check"
    dev = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    torch.manual_seed(42)

    cfg = layout.PRESETS["manifold_2b2b"]
    Hkv, T, D = 8, 256, 128
    k = torch.randn(1, T, Hkv, D, device=dev, dtype=torch.bfloat16)
    v = torch.randn(1, T, Hkv, D, device=dev, dtype=torch.bfloat16)
    sb = layout.quantize_subblocks(k, v, cfg)
    offs = layout.subblock_offsets(Hkv, cfg)

    kc_raw = sb[0, offs["k_codes"][0] : offs["k_codes"][1]].reshape(T, Hkv, D * 2 // 8)
    k_mu = sb[0, offs["k_mu"][0] : offs["k_mu"][1]].contiguous().view(layout.F8).reshape(T, Hkv)
    k_sc = sb[0, offs["k_sc"][0] : offs["k_sc"][1]].contiguous().view(layout.F8).reshape(T, Hkv)

    # Independent PyTorch dequant of K codes in rotated space: (cb[idx] * sc + mu)
    idx = layout.unpack_codes(kc_raw, 2, D)  # [256, Hkv, D]
    cb, _ = layout.lloyd_max_codebook(2, dev)
    ref = cb[idx.long()] * k_sc.float().unsqueeze(-1) + k_mu.float().unsqueeze(-1)
    tri = kernels.triton_unpack_2bit(kc_raw, k_mu, k_sc, cb)

    max_diff = float((ref - tri).abs().max().item())
    mean_diff = float((ref - tri).abs().mean().item())
    out = {
        "gpu": gpu_name,
        "triton_available": kernels.HAVE_TRITON,
        "shape": [T, Hkv, D],
        "bits": 2,
        "max_abs_diff": max_diff,
        "mean_abs_diff": mean_diff,
        "passed": max_diff < 1e-6,
    }
    dst = sys.argv[1] if len(sys.argv) > 1 else "/content/triton_parity.json"
    with open(dst, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    assert out["passed"], f"Triton parity failed: {max_diff}"


if __name__ == "__main__":
    main()
