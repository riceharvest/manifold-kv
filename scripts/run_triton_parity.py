#!/usr/bin/env python3
"""ManifoldKV **v2** Triton-vs-PyTorch decode parity check -> JSON artifact.

Encodes a fake KV sequence with the v2 codec (``manifold_kv.codec``), serialises it
into the exact planar sub-block layout (``manifold_kv.layout``), then checks that the
Triton unpack reproduces the pure-PyTorch dequant bit for bit.

The PyTorch reference half always runs, so the script is useful on a CPU box.  The
Triton half needs CUDA *and* a Triton decode entry point; when either is missing the
artifact records ``"skipped"`` instead of pretending to have compared anything.

Usage::

    python scripts/run_triton_parity.py [out.json] [--preset manifold_4b2b]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from manifold_kv import codec  # noqa: E402 - after the sys.path fix-up
from manifold_kv.layout import PRESETS, subblock_layout  # noqa: E402

#: Entry points a v2 ``manifold_kv.kernels`` may expose for planar sub-block decode.
#: Probed in order; the first one that exists is used.
KERNEL_ENTRY_CANDIDATES = (
    "decode_manifold_v2",
    "triton_decode_manifold_v2",
    "decode_subblock_planar_v2",
    "triton_unpack_planar",
    "triton_unpack_2bit",
)


def _load_kernels():
    try:
        from manifold_kv import kernels  # noqa: PLC0415 - optional at runtime
    except Exception as exc:  # pragma: no cover - import must never crash the script
        return None, f"manifold_kv.kernels import failed: {exc}"
    return kernels, None


def _invoke(entry_name, entry, block, cfg) -> torch.Tensor:
    """Call whichever decode entry the kernels module exposes, one shape each."""
    if entry_name == "triton_unpack_2bit":  # legacy v1 signature: codes, mu, sc, cb
        cb, _ = codec.lloyd_max_codebook(cfg.k_bits, block.k_codes.device)
        return entry(block.k_codes, block.k_mu, block.k_sc, cb)
    return entry(
        block.k_codes,
        block.k_mu,
        block.k_sc,
        block.v_codes,
        block.v_mu,
        block.v_sc,
        cfg,
    )


def torch_reference(block, cfg) -> torch.Tensor:
    """Rotated-space K dequant, straight from the codec's own primitives."""
    codes = codec.unpack_indices(block.k_codes, cfg.k_bits, cfg.head_dim)
    scale, gate = codec.unpack_scale_with_gate(block.k_sc)
    return codec.dequant_torch(
        codes, scale, cfg.k_bits, mu=block.k_mu, gates=gate
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", nargs="?", default=None, help="JSON artifact path")
    ap.add_argument("--preset", default="manifold_4b2b", choices=sorted(PRESETS))
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--heads", type=int, default=8)
    args = ap.parse_args(argv)

    cfg = PRESETS[args.preset]
    D, H = cfg.head_dim, args.heads
    torch.manual_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    k = torch.randn(args.tokens, H, D, device=device, dtype=torch.bfloat16)
    v = torch.randn(args.tokens, H, D, device=device, dtype=torch.bfloat16)
    blocks = codec.encode(k, v, cfg)

    block = blocks[0]
    buf = codec.subblock_to_bytes(block, cfg)
    restored = codec.subblock_from_bytes(buf, cfg)
    reference = torch_reference(restored, cfg)
    offs = subblock_layout(D, cfg, cfg.sub_block)

    result = {
        "preset": cfg.name,
        "k_bits": cfg.k_bits,
        "v_bits": cfg.v_bits,
        "shape": {"tokens": args.tokens, "heads": H, "head_dim": D},
        "device": str(device),
        "subblock_bytes": cfg.subblock_bytes(),
        "layout_offsets": {k_: list(v_) for k_, v_ in offs.items()},
        "wire_roundtrip_exact": bool(
            torch.equal(restored.k_codes, block.k_codes)
            and torch.equal(restored.k_sc, block.k_sc)
            and torch.equal(restored.k_mu, block.k_mu)
        ),
    }

    kernels, kernel_error = _load_kernels()
    entry_name = None
    entry = None
    if kernels is not None and getattr(kernels, "HAVE_TRITON", False):
        for name in KERNEL_ENTRY_CANDIDATES:
            candidate = getattr(kernels, name, None)
            if callable(candidate):
                entry_name, entry = name, candidate
                break

    if entry is None or device.type != "cuda":
        result["skipped"] = (
            kernel_error
            or (
                "no Triton decode entry on manifold_kv.kernels "
                f"(tried {', '.join(KERNEL_ENTRY_CANDIDATES)})"
                if device.type == "cuda"
                else "CUDA not available"
            )
        )
        result["triton_available"] = bool(
            kernels is not None and getattr(kernels, "HAVE_TRITON", False)
        )
        status = 0
    else:
        tri = _invoke(entry_name, entry, restored, cfg).float()
        max_abs = float((reference - tri).abs().max().item())
        mean_abs = float((reference - tri).abs().mean().item())
        result.update(
            {
                "triton_available": True,
                "kernel_entry": entry_name,
                "max_abs_diff": max_abs,
                "mean_abs_diff": mean_abs,
                "passed": max_abs < 1e-6,
            }
        )
        status = 0 if result["passed"] else 1

    text = json.dumps(result, indent=2)
    out_path = args.out
    if out_path:
        with open(out_path, "w") as handle:
            handle.write(text + "\n")
    print(text)
    if result.get("skipped"):
        print(f"\n[skip] {result['skipped']}")
    return status


if __name__ == "__main__":
    sys.exit(main())
