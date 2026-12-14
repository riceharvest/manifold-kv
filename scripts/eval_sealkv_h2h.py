#!/usr/bin/env python3
"""eval_sealkv_h2h.py -- ONE offline harness that runs SealKV and ManifoldKV through the
same document set, the same attention path and the same metrics, so a reader can see which
codec wins instead of comparing two papers measured on different GPUs and tasks.

What is compared
----------------
Three arms families, one shared evaluation loop:

  bf16                 the uncompressed reference (4 B/value = 512 B/head/token at D=128)
  sealkv_{k2v2,k4v2,k4v4}   SealKV's block codec (`sealkv.codec` / `codec2` / `codec3`):
                       RHT-rotated 16-token block, INT4 per-channel block mean (BMS),
                       per-token CPTC trellis code (L=10) + bf16 residual scale
  manifold_{2b2b,4b2b,4b4b} ManifoldKV's v2 wire format (`mkv_core.quant_manifold` with the
                       v2 flags: B=64 sub-block, rotated FP16 DC, 0-byte sign-bit gate g_t in
                       bit 15 of the fp16 per-token scale, exact finite-D projection scale)

Both families keep the first `sink` and the newest `window` tokens in BF16 and quantize the
middle; that retained budget is a CLI parameter, so the same two methods can be run at a
**matched** budget (identical BF16 sink+window for both) and at their **native** published
budget (ManifoldKV 4+64 = 68 tokens, SealKV 128+256 = 384 tokens).

Metrics (adopted from scripts/eval_round6_unified.py, the v2 wire-format suite -- see
`--docs-source` below for what could and could not be reused):
  * mean KL( BF16 || arm ), per document, over the last `--score-len` positions,
  * mean dCE = CE(arm) - CE(BF16) (negative is better than the BF16 reference),
  * KeyRec%: fraction of the "middle matters" signal (positions where dropping the whole
    quantizable middle costs more than 1 nat) that the arm recovers.

Honest bookkeeping
------------------
Every byte is counted: codes + per-token scales + block-mean records, for both roles. The
schema keeps an explicit `status` per (model, budget, arm) cell, so an arm that could not be
run appears as `missing:<reason>` or `failed:<reason>` in the JSON and as MISSING/FAILED in
the markdown -- never as a silently dropped column.

SealKV encoder
--------------
SealKV's reference tail-biting Viterbi (`sealkv.trellis_ref`) is exact but costs ~13 ms per
128-value row at K=2 and ~1.4 ms at K=4 on CPU, which makes a full-layer evaluation of a
1.5B model take hours. `--sealkv-encoder fast` (default) uses an arithmetically identical
reformulation of the same DP: the per-step segmented min over the 2**(L-K) candidate cuts is
a strided reshape (group index == flat index mod S), so the S-way Python loop collapses into
one `torch.min`. It is verified bit-identical against `sealkv.trellis_ref` on the first batch
of real rows of every run (`encoder_parity` in the JSON); `--sealkv-encoder reference` uses
SealKV's own encoder unchanged. Neither path changes SealKV's format.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import mkv_core as mkv  # noqa: E402  (v1, stable: the implementation of record for this run)

# --------------------------------------------------------------------------------------------
# SealKV checkout (read-only, never modified). Import guarded so the harness still runs
# ManifoldKV arms when SealKV is absent.
# --------------------------------------------------------------------------------------------
DEFAULT_SEALKV_ROOT = (
    "/home/dario/.gemini/antigravity-cli/brain/"
    "00b26c7d-edce-4377-bd9a-af12622217e4/scratch/sealkv"
)
SEALKV_ROOT = os.environ.get("SEALKV_ROOT", DEFAULT_SEALKV_ROOT)

SEALKV_ERR: Optional[str] = None
try:  # pragma: no cover - depends on the checkout being present
    if SEALKV_ROOT not in sys.path:
        sys.path.insert(0, SEALKV_ROOT)
    from sealkv import codec as sk_codec  # type: ignore
    from sealkv import codec2 as sk_codec2  # type: ignore
    from sealkv import codec3 as sk_codec3  # type: ignore
    from sealkv import pack as sk_pack  # type: ignore
    from sealkv import rotation as sk_rotation  # type: ignore
    from sealkv import trellis as sk_trellis  # type: ignore
    from sealkv import trellis_ref as sk_trellis_ref  # type: ignore
    from sealkv.bits import SLOT_B as SK_SLOT_B  # type: ignore
    from sealkv.bits import bytes_per_token_head as sk_bytes_per_token_head  # type: ignore
    from sealkv.bits import rate_bits as sk_rate_bits  # type: ignore
    from sealkv.codebook import load_codebook as sk_load_codebook  # type: ignore

    SEALKV_OK = True
except Exception as exc:  # noqa: BLE001 - any import problem means "SealKV unavailable"
    SEALKV_OK = False
    SEALKV_ERR = f"{type(exc).__name__}: {exc}"

# SealKV's shipped format constants (sealkv/frame.py, sealkv/bits.py).
SK_BLOCK = 16          # tokens per sealed block
SK_SINK = 128          # BF16 prefix (never sealed)
SK_WINDOW = 256        # BF16 dense tail ring
SK_HEAD_DIM = 128      # sealkv.codec hard-codes D = 128

# ManifoldKV v2 wire-format constants (mkv_core v2 flags / reference.py).
MKV_BLOCK = 64         # sub-block size B
MKV_SINK = 4           # exact BF16 sinks, excluded from block-0 DC
MKV_WINDOW = 64        # BF16 streaming window (LAG)

HF_BYTES_PER_VALUE = 2.0   # bf16


# ============================================================================================
# 1. Arms, budgets and byte accounting
# ============================================================================================
@dataclass(frozen=True)
class Arm:
    """One quantizer configuration, independent of the sink/window budget it runs at."""

    name: str
    family: str            # "bf16" | "sealkv" | "manifold"
    k_bits: int = 0
    v_bits: int = 0

    @property
    def block(self) -> int:
        if self.family == "sealkv":
            return SK_BLOCK
        if self.family == "manifold":
            return MKV_BLOCK
        return 1

    @property
    def is_quantized(self) -> bool:
        return self.family != "bf16"


ARMS: Dict[str, Arm] = {
    "bf16": Arm("bf16", "bf16"),
    "sealkv_k2v2": Arm("sealkv_k2v2", "sealkv", 2, 2),
    "sealkv_k4v2": Arm("sealkv_k4v2", "sealkv", 4, 2),
    "sealkv_k4v4": Arm("sealkv_k4v4", "sealkv", 4, 4),
    "manifold_2b2b": Arm("manifold_2b2b", "manifold", 2, 2),
    "manifold_4b2b": Arm("manifold_4b2b", "manifold", 4, 2),
    "manifold_4b4b": Arm("manifold_4b4b", "manifold", 4, 4),
}
ARM_ORDER: List[str] = list(ARMS)


@dataclass(frozen=True)
class Budget:
    """A (sink, window) pair, per family. `matched` gives both families the same retained
    BF16 span; `native` gives each family its published one."""

    name: str
    sealkv: Tuple[int, int]
    manifold: Tuple[int, int]

    def retained(self, arm: Arm) -> Tuple[int, int]:
        return self.sealkv if arm.family == "sealkv" else self.manifold


BUDGETS: Dict[str, Budget] = {
    # 68 retained BF16 tokens for both codecs (ManifoldKV's native budget).
    "matched": Budget("matched", sealkv=(4, MKV_WINDOW), manifold=(MKV_SINK, MKV_WINDOW)),
    # Each method as published: ManifoldKV 4+64 = 68, SealKV 128+256 = 384.
    "native": Budget("native", sealkv=(SK_SINK, SK_WINDOW), manifold=(MKV_SINK, MKV_WINDOW)),
}
BUDGET_ORDER = ["matched", "native"]


def bytes_per_head_token(arm: Arm, head_dim: int = 128) -> float:
    """Exact asymptotic stored bytes per (token, KV head) for one arm, i.e. steady-state
    bytes of the quantized region, counting codes, scales and block-mean records of BOTH
    roles. No cached constants: SealKV's number comes from sealkv.bits, ManifoldKV's from
    mkv_core.head_bytes with the v2 flags.
    """
    if arm.family == "bf16":
        return 2.0 * HF_BYTES_PER_VALUE * head_dim
    if arm.family == "sealkv":
        if not SEALKV_OK:
            raise RuntimeError(f"SealKV unavailable: {SEALKV_ERR}")
        n = float(sk_bytes_per_token_head(arm.k_bits, arm.v_bits, D=head_dim, B=SK_BLOCK))
        want = SK_SLOT_B.get((arm.k_bits, arm.v_bits))
        if want is not None and n != want:
            raise AssertionError(f"SealKV byte accounting drift for K{arm.k_bits}V{arm.v_bits}: {n} != {want}")
        return n
    if arm.family == "manifold":
        return float(
            mkv.head_bytes(
                "manifold",
                k_bits=arm.k_bits,
                v_bits=arm.v_bits,
                blk=MKV_BLOCK,
                fp16_scales=True,     # fp16 per-token scale, sign bit 15 carries the DC gate
                fp16_blk=True,        # fp16 rotated DC mean per 64-token sub-block
                drop_mu=True,         # v2: no separate per-token mean
                block_center=True,
                head_dim=head_dim,
            )
        )
    raise ValueError(arm.family)


def bits_per_value(arm: Arm, head_dim: int = 128) -> float:
    """Stored bits per scalar. There are 2*head_dim scalars per (token, head): K and V."""
    return bytes_per_head_token(arm, head_dim) * 8.0 / (2.0 * head_dim)


def compression_ratio(arm: Arm, head_dim: int = 128) -> float:
    """x vs uncompressed BF16 KV (2 roles * 2 B * head_dim)."""
    return 2.0 * HF_BYTES_PER_VALUE * head_dim / bytes_per_head_token(arm, head_dim)


def quantized_span(arm: Arm, budget: Budget, n_tokens: int) -> Tuple[int, int]:
    """[start, end) of the positions a codec actually stores compressed at length T.

    Mirrors the streaming mask used in `_sdpa_quant_stream`: positions before `sink` are
    exact BF16, the newest `window` tokens are exact BF16, and the boundary is rounded down
    to a whole codec block (a partially filled block is never sealed).
    """
    sink, window = budget.retained(arm)
    if not arm.is_quantized:
        return (0, 0)
    start = min(sink, n_tokens)
    if sink + window >= n_tokens:
        return (start, start)
    end = ((n_tokens - window) // arm.block) * arm.block
    return (start, max(start, end))


def retained_tokens(arm: Arm, budget: Budget, n_tokens: int) -> int:
    """Number of positions held in BF16 (sink + sliding window, block-rounded)."""
    s, e = quantized_span(arm, budget, n_tokens)
    return n_tokens - (e - s)


def effective_bytes_per_token(arm: Arm, budget: Budget, n_tokens: int, head_dim: int = 128) -> float:
    """Average held bytes/token/head at context length `n_tokens`, i.e. the quantized middle
    at its codec rate plus the BF16 sink+window at 4*head_dim bytes."""
    s, e = quantized_span(arm, budget, n_tokens)
    n_q = max(0, e - s)
    n_b = n_tokens - n_q
    bpt = bytes_per_head_token(arm, head_dim)
    return (n_q * bpt + n_b * 2.0 * HF_BYTES_PER_VALUE * head_dim) / float(n_tokens)


def accounting_table(head_dim: int = 128, n_tokens: int = 512) -> List[dict]:
    """Byte accounting for every arm at both budgets (used by the tests and the markdown)."""
    rows = []
    for name in ARM_ORDER:
        arm = ARMS[name]
        row = {
            "arm": name,
            "family": arm.family,
            "k_bits": arm.k_bits,
            "v_bits": arm.v_bits,
            "blocksize": arm.block,
            "bytes_per_head_token": bytes_per_head_token(arm, head_dim),
            "bits_per_value": bits_per_value(arm, head_dim),
            "compression_ratio": compression_ratio(arm, head_dim),
            "effective_bytes_per_token": {},
            "retained_tokens": {},
            "sink_window": {},
        }
        for bname in BUDGET_ORDER:
            b = BUDGETS[bname]
            row["effective_bytes_per_token"][bname] = effective_bytes_per_token(arm, b, n_tokens, head_dim)
            row["retained_tokens"][bname] = retained_tokens(arm, b, n_tokens)
            row["sink_window"][bname] = list(b.retained(arm))
        rows.append(row)
    return rows


# ============================================================================================
# 2. SealKV codec adapter
# ============================================================================================
_VITERBI_L = 10


@torch.no_grad()
def viterbi_quantize_fast(W: torch.Tensor, codebook: torch.Tensor, K: int, T: int) -> torch.Tensor:
    """`sealkv.trellis_ref.quantize`, reformulated with one vectorised segmented min per step.

    Identical arithmetic and identical tie-breaking (lowest flat branch index wins) as
    `sealkv.trellis_ref.quantize`, which it is verified against bit-for-bit; see the module
    docstring. Returns [N, T] uint8 symbols in [0, 2**K).
    """
    L = _VITERBI_L
    assert W.dim() == 2 and W.shape[1] == T, tuple(W.shape)
    assert 1 <= K <= 8 and K * T >= L
    dev = W.device
    N = W.shape[0]
    Wf = W.to(torch.float32)
    cb = codebook.to(torch.float32).to(dev)

    P = 1 << K
    S = 1 << max(0, L - K)
    ctx = torch.arange(S, device=dev, dtype=torch.int64)
    p_idx = torch.arange(P, device=dev, dtype=torch.int64)
    # cbv[r, p] = codebook[p | (r << K)] on the tail-biting state rule of sealkv.codec.
    cbv = cb[(p_idx[None, :] | (ctx[:, None] << K)) & ((1 << L) - 1)]

    # a[n, s0, r]: best cost of a path that started in cut state s0 and now sits in r.
    a = torch.full((N, S, S), float("inf"), device=dev)
    a[:, ctx, ctx] = 0.0

    # back[i, n, s0, nc] = which of the S stride groups won for new state nc. The branch
    # (predecessor state, symbol) is recoverable from (winner, nc): f = winner*S + nc,
    # r_prev = f // P, sym = f % P.
    back = torch.empty(T, N, S, S, dtype=torch.uint8, device=dev)
    for i in range(T):
        d = T - 1 - i                      # state[d] sees symbols d, d+1, ... (mod T)
        diff = Wf[:, d][:, None, None, None] - cbv[None, None, :, :]        # [N,1,S,P]
        step = diff * diff + a[:, :, :, None]                               # [N,S0,R,P]
        # flat index f = r*P + p; the group of f is f mod S == nc, so reshaping the (R,P)
        # pair to (P,S) makes every group a column and the S-way loop one min.
        mval, mloc = step.reshape(N, S, P, S).min(dim=2)                    # [N,S0,nc]
        back[i] = mloc.to(torch.uint8)
        a = mval

    best = torch.argmin(a[:, ctx, ctx], dim=-1)                             # [N], lowest on ties
    ar = torch.arange(N, device=dev)
    sym = torch.empty(N, T, dtype=torch.uint8, device=dev)
    r = best.clone()
    s0 = best
    for i in range(T - 1, -1, -1):
        d = T - 1 - i
        f = back[i][ar, s0, r].to(torch.int64) * S + r
        sym[:, d] = (f % P).to(torch.uint8)
        r = (f // P) % S
    return sym


def sealkv_encode_residual(
    residual: torch.Tensor,
    codebook: torch.Tensor,
    bits: int,
    role: str,
    encoder: str = "fast",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-token CPTC encode of the mean-subtracted residual `[..., 128]`.

    Same protocol as SealKV's `sealkv.trellis._naive_encode` (per-token fp32 std over the
    head dim, rescale to the codebook's N(0,4) target, Viterbi, bf16 scale = std/2); only the
    Viterbi implementation and the role-specific packer differ:
      * role "k", 4-bit: sealkv.pack.pack_nibbles_to_int32  (natural nibble order)
      * role "k", 2-bit: sealkv.codec3.pack_k2              (natural 2-bit order)
      * role "v", 2-bit: sealkv.codec2.pack_v2              (kernel storage order)
      * role "v", 4-bit: sealkv.pack.pack_nibbles_to_int32  (same as K)
    """
    if encoder == "reference":
        if bits == 4:
            return sk_trellis.encode_residual_k4(residual, codebook, T=SK_HEAD_DIM)
        pack_fn = sk_codec3.pack_k2 if role == "k" else sk_codec2.pack_v2
        return sk_trellis.encode_residual_2bit(residual, codebook, T=SK_HEAD_DIM, pack_fn=pack_fn)

    if bits == 4:
        pack_fn = sk_pack.pack_nibbles_to_int32
    elif bits == 2:
        pack_fn = sk_codec3.pack_k2 if role == "k" else sk_codec2.pack_v2
    else:
        raise ValueError(f"SealKV has no {bits}-bit trellis code path")
    orig = residual.shape
    xf = residual.reshape(-1, orig[-1]).to(torch.float32)
    std = xf.std(dim=-1, unbiased=False).clamp_min(1e-12)
    xn = (xf * (2.0 / std).unsqueeze(-1)).to(torch.float16).contiguous()
    cb16 = sk_trellis._fp16_codebook(codebook.to(xn.device))
    # The DP holds an [N, S, S] cost matrix and an [N, S, S] back-pointer plane per step, so
    # the row batch is capped to keep the working set cache-resident -- this is also where the
    # throughput peaks (measured: K=2 ~85 rows/s at N=8, K=4 ~650 rows/s at N=32, 16 threads;
    # a larger batch only adds memory traffic).
    S = 1 << max(0, _VITERBI_L - bits)
    rows = max(4, min(xn.shape[0], 2048 // S))
    sym = torch.empty(xn.shape[0], orig[-1], dtype=torch.uint8, device=xn.device)
    for s in range(0, xn.shape[0], rows):
        e = min(s + rows, xn.shape[0])
        sym[s:e] = viterbi_quantize_fast(xn[s:e], cb16, K=bits, T=orig[-1])
    codes = pack_fn(sym).reshape(*orig[:-1], -1)
    scale = (std / 2.0).to(torch.bfloat16).reshape(orig[:-1])
    return codes, scale


def sealkv_dequant_blocks(codes, scale, u, mus, bits: int, role: str, codebook) -> torch.Tensor:
    """Golden fp32 dequant of one 16-token block, per role: `cb[state] * scale + mu_hat`."""
    if bits == 4:
        return sk_codec.dequant_blocks(codes, scale, u, mus, codebook)
    if role == "k":
        return sk_codec3.dequant_blocks_k2(codes, scale, u, mus, codebook)
    return sk_codec2.dequant_blocks_v2(codes, scale, u, mus, codebook)


def sealkv_roundtrip_kv(
    k: torch.Tensor,
    v: torch.Tensor,
    k_bits: int,
    v_bits: int,
    qend: int,
    codebook: torch.Tensor,
    encoder: str = "fast",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize K and V independently with SealKV's codec. `[Hkv, T, D]` fp32 in/out.

    This is SealKV's `seal_blocks` / `seal_blocks_v2` / `seal_blocks_k2` path, role by role,
    exactly as `sealkv_hf`/`sealkv_vllm` apply it: rotate -> INT4 per-channel block mean (over
    the 16-token block) -> trellis-code the mean-subtracted residual per token -> unrotate.
    The block partition is SealKV's own, 16-token blocks aligned at position 0; their shipped
    frame starts the sealed region at 128 (also a block multiple), and a shorter sink simply
    shares block 0, which their `int4_block_mean` averages over. Rows >= qend are untouched.
    """
    H, T, D = k.shape
    out_k = k.clone()
    out_v = v.clone()
    nblk = int(qend) // SK_BLOCK
    if nblk <= 0:
        return out_k, out_v
    n = nblk * SK_BLOCK
    rot_k = sk_rotation.rotate(k[:, :n, :].to(torch.float32), seed=0)
    rot_v = sk_rotation.rotate(v[:, :n, :].to(torch.float32), seed=0)

    def one(rot: torch.Tensor, bits: int, role: str) -> torch.Tensor:
        blocks = rot.reshape(H, nblk, SK_BLOCK, D)
        u, mus, mu_hat = sk_codec.int4_block_mean(blocks)
        residual = blocks - mu_hat.unsqueeze(-2)
        codes, scale = sealkv_encode_residual(residual, codebook, bits, role, encoder=encoder)
        deq = sealkv_dequant_blocks(codes, scale, u, mus, bits, role, codebook)
        return sk_rotation.unrotate(deq.reshape(H, n, D), seed=0)

    out_k[:, :n, :] = one(rot_k, k_bits, "k")
    out_v[:, :n, :] = one(rot_v, v_bits, "v")
    return out_k, out_v


# ============================================================================================
# 3. ManifoldKV codec adapter (v2 wire format, ported from eval_round6_unified.py)
# ============================================================================================
_HAAR_CACHE: Dict[Tuple[int, str, int], torch.Tensor] = {}


def get_vllm_haar_q(D: int, device: torch.device, seed: int = 1337) -> torch.Tensor:
    """Frozen Haar-orthogonal rotation Q, bit-identical to the vLLM v2 format builder."""
    key = (D, str(device), seed)
    if key not in _HAAR_CACHE:
        g = torch.Generator(device="cpu").manual_seed(seed + D)
        M = torch.randn((D, D), generator=g, dtype=torch.float64)
        Q, R = torch.linalg.qr(M)
        signs = torch.sign(torch.diag(R))
        signs[signs == 0] = 1.0
        Q = Q * signs.unsqueeze(0)
        _HAAR_CACHE[key] = Q.to(device=device, dtype=torch.float32).contiguous()
    return _HAAR_CACHE[key]


def quant_manifold_wire(
    x: torch.Tensor,
    bits: int = 2,
    blk: int = MKV_BLOCK,
    sink: int = MKV_SINK,
    rot_type: str = "haar",
    dc_dtype: str = "fp16",
    scale_mode: str = "proj_exact",
    dc_gated: bool = True,
    seed: int = 1337,
) -> torch.Tensor:
    """ManifoldKV v2 wire format round trip of `x [Hkv, T, D]` in fp32.

    Rotated FP16 per-sub-block DC mean, 0-byte sign-bit gate g_t in fp16 scale bit 15, exact
    finite-D projection scale for K / OLS for V, Gaussian Lloyd-Max codes.
    """
    Hkv, T, D = x.shape
    xf, _ = mkv._pad_blk(x, blk)
    Tc = xf.shape[1]
    G = Tc // blk
    xg = xf.view(Hkv, G, blk, D)

    Q = get_vllm_haar_q(D, x.device, seed=seed) if rot_type == "haar" else mkv.hadamard(D, device=x.device, seed=seed).float()
    xr = xg @ Q

    mask = torch.ones((1, G, blk, 1), dtype=torch.float32, device=x.device)
    mask[:, 0, :sink, :] = 0.0
    cnt = mask.sum(dim=2, keepdim=True).clamp_min(1.0)
    mu_rot = (xr * mask).sum(dim=2, keepdim=True) / cnt
    if dc_dtype == "fp16":
        mu_rot_q = mu_rot.clamp(-65504.0, 65504.0).to(torch.float16).float()
    elif dc_dtype == "fp8":
        mu_rot_q = mu_rot.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    else:
        mu_rot_q = mu_rot

    diff = xr - mu_rot_q
    if dc_gated:
        use_dc = diff.square().sum(dim=-1, keepdim=True) < xr.square().sum(dim=-1, keepdim=True)
        y = torch.where(use_dc, diff, xr)
        mu_add = torch.where(use_dc, mu_rot_q, torch.zeros_like(mu_rot_q))
    else:
        y = diff
        mu_add = mu_rot_q

    y_sq = y.square().sum(dim=-1, keepdim=True)
    rms = (y_sq / float(D) + 1e-12).sqrt()
    z = y / rms
    cb, thr = mkv.get_lm_cb(bits, x.device)
    q = cb[torch.bucketize(z.contiguous(), thr)]
    qy = (q * y).sum(dim=-1, keepdim=True)
    if scale_mode == "proj_exact":
        s_hat = torch.where(qy > 1e-12, y_sq / (qy + 1e-12), torch.zeros_like(y_sq))
    elif scale_mode == "ols":
        qq = q.square().sum(dim=-1, keepdim=True) + 1e-12
        s_hat = qy / qq
    else:
        raise ValueError(f"unknown scale_mode {scale_mode!r}")
    s_hat = s_hat.abs().clamp(0.0, 65504.0).to(torch.float16).float()
    y_hat = q * s_hat + mu_add
    out = y_hat @ Q.T
    return out.reshape(Hkv, Tc, D)[:, :T, :]


# ============================================================================================
# 4. Document sources
# ============================================================================================
_REPO_ROOT = os.path.dirname(_HERE)


def _local_texts() -> Iterator[Tuple[str, str]]:
    """Deterministic offline corpus built from this checkout: prose (README), LaTeX (paper)
    and Python (scripts). Three domains, no network, byte-identical between runs."""
    specs = [
        ("prose", [os.path.join(_REPO_ROOT, "README.md")]),
        ("latex", [os.path.join(_REPO_ROOT, "paper", "main.tex"),
                   os.path.join(_REPO_ROOT, "paper", "refs.bib")]),
        ("code", sorted(
            os.path.join(_HERE, f) for f in os.listdir(_HERE)
            if f.endswith(".py") and not f.startswith("eval_sealkv_h2h")
        )),
    ]
    for domain, paths in specs:
        buf = []
        for p in paths:
            try:
                with open(p, "r", encoding="utf-8", errors="replace") as fh:
                    buf.append(fh.read())
            except OSError:
                continue
        text = "\n\n".join(buf)
        if text.strip():
            yield domain, text


def _wikitext_texts(cache_dir: str, n_rows: int = 64) -> Iterator[Tuple[str, str]]:
    """wikitext-2-raw-v1 (test split) rows, fetched once from the HF datasets-server and then
    cached to disk so later runs are offline and reproducible."""
    import urllib.request

    cache = os.path.join(cache_dir, "wikitext2_test_rows.json")
    rows: Optional[List[str]] = None
    if os.path.exists(cache):
        try:
            with open(cache, "r", encoding="utf-8") as fh:
                rows = json.load(fh)
        except (OSError, json.JSONDecodeError):
            rows = None
    if rows is None:
        url = ("https://datasets-server.huggingface.co/rows?dataset=Salesforce%2Fwikitext"
               f"&config=wikitext-2-raw-v1&split=test&offset=0&length={n_rows}")
        with urllib.request.urlopen(url, timeout=30) as r:  # noqa: S310 - fixed HF endpoint
            payload = json.loads(r.read().decode("utf-8"))
        rows = [row["row"]["text"] for row in payload["rows"]]
        os.makedirs(cache_dir, exist_ok=True)
        with open(cache, "w", encoding="utf-8") as fh:
            json.dump(rows, fh)
    yield "wikitext", "".join(rows)


def _pack_texts(path: str) -> Iterator[Tuple[str, str]]:
    """An eval pack with `eval_8k` token-id documents (the layout eval_round6_unified.py
    consumes). Token ids are emitted as text via a private marker and pass through verbatim."""
    pk = torch.load(path, map_location="cpu", weights_only=False)
    docs = pk["eval_8k"]
    domains = pk.get("eval_8k_domains", ["unknown"] * len(docs))
    for ids, dm in zip(docs, domains):
        yield f"pack:{dm}", ids


def load_texts(sources: Sequence[str], cache_dir: str) -> List[Tuple[str, object]]:
    out: List[Tuple[str, object]] = []
    for src in sources:
        src = src.strip()
        if not src:
            continue
        if src == "local":
            out.extend(_local_texts())
        elif src == "wikitext":
            out.extend(_wikitext_texts(cache_dir))
        elif src.startswith("pack:"):
            out.extend(_pack_texts(src[len("pack:"):]))
        else:
            raise SystemExit(f"unknown --docs-source entry {src!r} (local | wikitext | pack:<path>)")
    return out


def build_docs(
    texts: Sequence[Tuple[str, object]],
    tokenizer,
    max_tokens: int,
    limit: int,
) -> List[dict]:
    """Cut every source into non-overlapping `max_tokens`-token documents, then take `limit`
    of them round-robin across domains so a small run still spans the domains."""
    per_domain: Dict[str, List[dict]] = {}
    for domain, payload in texts:
        if isinstance(payload, list):        # pre-tokenized ids from a pack
            ids_all = list(payload)
            if len(ids_all) < max_tokens // 2:
                continue
        else:
            # Tokenize in bounded chunks: a single 1.5 MB string trips the tokenizer's
            # "sequence longer than max length" warning for no reason.
            ids_all = []
            chunk = 16384
            for s in range(0, len(payload), chunk):
                ids_all.extend(tokenizer(payload[s:s + chunk], add_special_tokens=False)["input_ids"])
        windows = [ids_all[i:i + max_tokens]
                   for i in range(0, max(0, len(ids_all) - max_tokens + 1), max_tokens)]
        if not windows and len(ids_all) >= min(max_tokens, 64):
            windows = [ids_all]
        keep = []
        for w in windows:
            if len(w) >= min(max_tokens, 64):
                keep.append({"tokens": w, "domain": domain, "ntok": len(w)})
        if keep:
            per_domain.setdefault(domain, []).extend(keep)

    docs: List[dict] = []
    doms = list(per_domain)   # source order, so `--docs-source wikitext,local` starts with prose
    cursor = {d: 0 for d in doms}
    while len(docs) < limit and any(cursor[d] < len(per_domain[d]) for d in doms):
        for d in doms:
            if len(docs) >= limit:
                break
            if cursor[d] < len(per_domain[d]):
                docs.append(per_domain[d][cursor[d]])
                cursor[d] += 1
    return docs


# ============================================================================================
# 5. Model hook: one attention path, per-arm quantizer
# ============================================================================================
_ORIG_SDPA = F.scaled_dot_product_attention


def apply_transformers_compat():
    """Same transformers-5 shim the round-6 suite uses (harmless when not needed)."""
    try:
        import transformers.configuration_utils as cu
        from transformers.modeling_rope_utils import RotaryEmbeddingConfigMixin
    except ImportError:
        return
    remap = getattr(cu, "_LEGACY_LAYER_TYPE_REMAP", None)
    if isinstance(remap, dict):
        remap.pop("conv", None)
    allowed = getattr(cu, "ALLOWED_ATTN_LAYER_TYPES", None)
    if isinstance(allowed, tuple) and "conv" not in allowed:
        cu.ALLOWED_ATTN_LAYER_TYPES = allowed + ("conv",)


def _effective_rmsnorm_gain(norm_mod, D: int, device: torch.device) -> torch.Tensor:
    """Architecture-agnostic RMSNorm channel gain (`w` or `1 + w`)."""
    w = norm_mod.weight.detach().float().to(device)
    cls = type(norm_mod).__name__
    if "Qwen3_5" in cls or "Qwen3Next" in cls or "Gemma" in cls:
        return (1.0 + w).view(D)
    return w.view(D)


def _rope_pair_rms(g: torch.Tensor, rotary_dim: int) -> torch.Tensor:
    out = g.abs().clone()
    if rotary_dim > 0:
        half = rotary_dim // 2
        g0, g1 = g[:half], g[half:rotary_dim]
        bar = torch.sqrt(0.5 * (g0 * g0 + g1 * g1))
        out[:half] = bar
        out[half:rotary_dim] = bar
    return out


def _postrope_cs_precond(gk, gq, rotary_dim: int, clamp_max: float = 4.0):
    """0-byte post-RoPE Cauchy-Schwarz channel preconditioner (ManifoldKV only)."""
    bar_gk = _rope_pair_rms(gk, rotary_dim)
    bar_gq = _rope_pair_rms(gq, rotary_dim)
    ratio = torch.sqrt(bar_gk.clamp_min(1e-8) / bar_gq.clamp_min(1e-8))
    d = ratio.clamp(1.0 / clamp_max, clamp_max)
    d_inv = torch.where(bar_gk > 1e-8, 1.0 / d, torch.zeros_like(d))
    return d, d_inv


def sdpa_quant_stream(q, k_ex, v_ex, k_qu, v_qu, scale, sink: int, window: int, blk: int,
                      chunk: int = 256):
    """Attention where positions [sink, boundary(i)) come from the quantized tensors and the
    rest from the exact ones, one causal mask per query chunk.

    `boundary(i) = ((i + 1 - window) // blk) * blk` is the newest block-aligned boundary such
    that the last `window` tokens stay exact; positions below `sink` are exact too.
    """
    T = q.shape[-2]
    dev = q.device
    if window == 0 and sink == 0:
        outs = []
        j_all = torch.arange(T, device=dev)[None]
        for s in range(0, T, chunk):
            e = min(s + chunk, T)
            i_c = torch.arange(s, e, device=dev)[:, None]
            vis = j_all <= i_c
            outs.append(_ORIG_SDPA(q[:, :, s:e], k_qu, v_qu, attn_mask=vis[None, None], scale=scale))
        return torch.cat(outs, dim=-2)
    K_cat = torch.cat((k_ex, k_qu), dim=2)
    V_cat = torch.cat((v_ex, v_qu), dim=2)
    j_all = torch.arange(T, device=dev)[None]
    outs = []
    for s in range(0, T, chunk):
        e = min(s + chunk, T)
        i_c = torch.arange(s, e, device=dev)[:, None]
        vis = j_all <= i_c
        qm = vis & (j_all < ((i_c + 1 - window).clamp_min(0) // blk * blk)) & (j_all >= sink)
        m = torch.cat((vis & ~qm, qm), dim=1)[None, None]
        outs.append(_ORIG_SDPA(q[:, :, s:e], K_cat, V_cat, attn_mask=m, scale=scale))
    return torch.cat(outs, dim=-2)


class H2HHook:
    """Patches every attention layer so the KV cache of the evaluated span is replaced by the
    selected arm's round trip. `self.spec` selects the behaviour:

      None                      -> the stock forward, untouched
      {"mode": "exact_split"}   -> the reference: exact KV through the masked streaming SDPA
      {"mode": "drop"}          -> sink+window only (the middle dropped entirely)
      {"mode": "arm", "arm": Arm, "budget": Budget}  -> a quantized arm
    """

    def __init__(self, model, kind: str, device: torch.device, score_len: int = 128,
                 sealkv_encoder: str = "fast", verify_encoder_rows: int = 0):
        self.model = model
        self.kind = kind
        self.device = device
        self.score_len = score_len
        self.sealkv_encoder = sealkv_encoder
        self.verify_encoder_rows = verify_encoder_rows
        self.spec: Optional[dict] = None
        self.encoder_parity: List[dict] = []
        self._verified = False
        self._codebook = None
        self._orig = {}

        self.lm = getattr(getattr(model, "model", None), "language_model", None) or model.model
        self.layers: List[int] = []
        for idx, layer in enumerate(self.lm.layers):
            a = getattr(layer, "self_attn", None)
            if a is None:
                continue
            self.layers.append(idx)
            self._orig[idx] = a.forward
            a.forward = self._make_fwd(a, idx)

    # -- codec hooks -------------------------------------------------------------------
    @property
    def codebook(self):
        if self._codebook is None:
            self._codebook = sk_load_codebook()
        return self._codebook

    def _verify_encoder(self, k_post: torch.Tensor, v_in: torch.Tensor, arm: Arm) -> None:
        """One-shot bit-parity probe: fast Viterbi vs SealKV's own reference encoder, for every
        (bit width, role) pair this arm uses."""
        self._verified = True
        if not (SEALKV_OK and self.sealkv_encoder == "fast" and arm.family == "sealkv"):
            return
        rows = int(self.verify_encoder_rows)
        H = k_post.shape[0]
        nblk = max(1, min(2, k_post.shape[1] // SK_BLOCK))
        rot_k = sk_rotation.rotate(k_post[:, :nblk * SK_BLOCK, :].to(torch.float32), seed=0)
        blocks = rot_k.reshape(H, nblk, SK_BLOCK, SK_HEAD_DIM)
        u, mus, mu_hat = sk_codec.int4_block_mean(blocks)
        residual = (blocks - mu_hat.unsqueeze(-2)).reshape(-1, SK_HEAD_DIM)
        if rows > 0:
            residual = residual[:rows]
        for bits in sorted({arm.k_bits, arm.v_bits}):
            for role in ("k", "v"):
                cf, sf = sealkv_encode_residual(residual, self.codebook, bits, role, "fast")
                cr, sr = sealkv_encode_residual(residual, self.codebook, bits, role, "reference")
                same = bool(torch.equal(cf.cpu(), cr.cpu()) and torch.equal(sf.cpu(), sr.cpu()))
                self.encoder_parity.append(
                    {"bits": bits, "role": role, "rows": int(residual.shape[0]),
                     "bit_identical": same}
                )
                if not same:
                    print(f"[warn] fast SealKV encoder differs from reference at {bits} bit/{role}",
                          flush=True)

    def _quantize(self, k_post: torch.Tensor, v_in: torch.Tensor, spec: dict):
        """`k_post`, `v_in`: [1, T, Hkv, D] -> (k_quant, v_quant) in the same layout, still
        un-rotated (both codecs undo their own rotation before attention)."""
        arm: Arm = spec["arm"]
        budget: Budget = spec["budget"]
        k = k_post[0].float().transpose(0, 1).contiguous()      # [Hkv, T, D]
        v = v_in[0].float().transpose(0, 1).contiguous()
        D = k.shape[-1]
        T = k.shape[1]

        gain = spec.get("gain")            # CS preconditioning, ManifoldKV only
        restore = None
        if gain is not None:
            d_q, d_k_inv = gain
            k = k * d_k_inv.view(1, 1, D)
            restore = d_q.view(1, 1, D)

        if arm.family == "sealkv":
            if D != SK_HEAD_DIM:
                raise RuntimeError(f"SealKV supports D={SK_HEAD_DIM} only (got D={D})")
            if not self._verified:
                self._verify_encoder(k, v, arm)
            qend = quantized_span(arm, budget, T)[1]
            kq, vq = sealkv_roundtrip_kv(k, v, arm.k_bits, arm.v_bits, qend,
                                         self.codebook, self.sealkv_encoder)
        elif arm.family == "manifold":
            sink, _window = budget.retained(arm)
            kq = quant_manifold_wire(k, bits=arm.k_bits, blk=MKV_BLOCK, sink=sink,
                                     scale_mode="proj_exact")
            vq = quant_manifold_wire(v, bits=arm.v_bits, blk=MKV_BLOCK, sink=sink,
                                     scale_mode="ols")
        else:
            raise ValueError(arm.family)
        if restore is not None:
            kq = kq * restore
        return kq.unsqueeze(0).to(k_post.dtype), vq.unsqueeze(0).to(v_in.dtype)

    # -- attention patch ---------------------------------------------------------------
    def _make_fwd(self, a, idx):
        orig_fwd = self._orig[idx]
        mod = sys.modules[type(a).__module__]
        rope_fn = getattr(mod, "apply_rotary_pos_emb", None)
        has_qk_norm = getattr(a, "k_norm", None) is not None and getattr(a, "q_norm", None) is not None
        has_gate_proj = getattr(a, "gate_proj", None) is not None
        D = getattr(a, "head_dim", None) or a.config.hidden_size // a.config.num_attention_heads
        gk = _effective_rmsnorm_gain(a.k_norm, D, self.device) if has_qk_norm else None
        gq = _effective_rmsnorm_gain(a.q_norm, D, self.device) if has_qk_norm else None

        def fwd(hidden_states, position_embeddings=None, attention_mask=None,
                past_key_values=None, **kw):
            if self.spec is None:
                return orig_fwd(hidden_states, position_embeddings=position_embeddings,
                                attention_mask=attention_mask, past_key_values=past_key_values, **kw)
            input_shape = hidden_states.shape[:-1]
            B, T = input_shape[0], input_shape[1]
            assert B == 1, "the h2h harness evaluates one document at a time"
            hidden_shape = (*input_shape, -1, D)

            q_out = a.q_proj(hidden_states).view(hidden_shape)
            k_raw = a.k_proj(hidden_states).view(hidden_shape)
            v_in = a.v_proj(hidden_states).view(hidden_shape)
            Hq, Hkv = q_out.shape[2], k_raw.shape[2]
            g = Hq // Hkv

            q_n = a.q_norm(q_out) if has_qk_norm else q_out
            k_n = a.k_norm(k_raw) if has_qk_norm else k_raw

            cos, sin = position_embeddings
            rotary_dim = cos.shape[-1]
            p_rot = getattr(a.config, "partial_rotary_factor", 1.0)
            if p_rot is not None and p_rot < 1.0 and rotary_dim == D:
                rotary_dim = int(round(D * p_rot))
            q_h, k_ex = rope_fn(q_n.transpose(1, 2), k_n.transpose(1, 2), cos, sin)
            v_ex = v_in.transpose(1, 2)
            scale = getattr(a, "scaling", D ** -0.5)

            mode = self.spec["mode"]
            if mode in ("exact_split", "drop"):
                k_ex_r = k_ex.repeat_interleave(g, dim=1) if g > 1 else k_ex
                v_ex_r = v_ex.repeat_interleave(g, dim=1) if g > 1 else v_ex
                if mode == "exact_split":
                    o = sdpa_quant_stream(q_h, k_ex_r, v_ex_r, k_ex_r, v_ex_r, scale=scale,
                                          sink=0, window=T, blk=1)
                else:
                    o = sdpa_quant_stream(q_h, k_ex_r, v_ex_r, k_ex_r, v_ex_r, scale=scale,
                                          sink=MKV_SINK, window=MKV_WINDOW, blk=MKV_BLOCK)
            elif mode == "arm":
                arm: Arm = self.spec["arm"]
                budget: Budget = self.spec["budget"]
                sink, window = budget.retained(arm)
                gain = None
                if arm.family == "manifold" and self.spec.get("use_cs", True) and gk is not None:
                    gain = _postrope_cs_precond(gk, gq, rotary_dim)
                k_q, v_q = self._quantize(k_ex.transpose(1, 2), v_in,
                                          {**self.spec, "gain": gain})
                # `_quantize` already applied the CS precond and its inverse on K.
                k_q = k_q.repeat_interleave(g, dim=1) if g > 1 else k_q
                v_q = v_q.repeat_interleave(g, dim=1) if g > 1 else v_q
                k_ex_r = k_ex.repeat_interleave(g, dim=1) if g > 1 else k_ex
                v_ex_r = v_ex.repeat_interleave(g, dim=1) if g > 1 else v_ex
                o = sdpa_quant_stream(q_h, k_ex_r, v_ex_r, k_q, v_q, scale=scale,
                                      sink=sink, window=window, blk=arm.block)
            else:
                raise ValueError(mode)

            if has_gate_proj:
                gate_full = torch.sigmoid(a.gate_proj(hidden_states))
                o_t = (o.transpose(1, 2) * gate_full.unsqueeze(-1)).reshape(1, T, Hq * D)
            else:
                o_t = o.transpose(1, 2).contiguous().view(1, T, Hq * D)
            return a.o_proj(o_t), None

        return fwd


# ============================================================================================
# 6. Per-document evaluation
# ============================================================================================
@torch.no_grad()
def eval_document(model, hook: H2HHook, doc: dict, arm_specs: Sequence[dict],
                  score_len: int, device: torch.device, keyrec_nat: float = 0.25) -> dict:
    """BF16 reference + one forward per distinct arm config; returns per-config KL/dCE and
    the dropped-middle reference used for KeyRec."""
    ids = torch.as_tensor(doc["tokens"], dtype=torch.long).unsqueeze(0).to(device)
    T = ids.shape[1]
    s0 = max(0, T - score_len - 1)
    targets = ids[0, s0 + 1:T]

    hook.spec = {"mode": "exact_split"}
    logits = model(ids, use_cache=False).logits[0, s0:T - 1].float()
    lp_ref = F.log_softmax(logits, dim=-1)
    p_ref = lp_ref.exp()
    nll_ref = -lp_ref.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    del logits

    hook.spec = {"mode": "drop"}
    logits_d = model(ids, use_cache=False).logits[0, s0:T - 1].float()
    nll_drop = F.cross_entropy(logits_d, targets, reduction="none")
    del logits_d
    important = (nll_drop - nll_ref) > float(keyrec_nat)
    drop_num = float((nll_drop - nll_ref)[important].sum().item())
    drop_n = int(important.sum().item())

    out: Dict[str, dict] = {}
    for spec in arm_specs:
        name = spec["key"]
        hook.spec = spec
        t0 = time.time()
        logits_q = model(ids, use_cache=False).logits[0, s0:T - 1].float()
        lq = F.log_softmax(logits_q, dim=-1)
        kl = float((p_ref * (lp_ref - lq)).sum(dim=-1).mean().item())
        nll_q = -lq.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        dce = float((nll_q - nll_ref).mean().item())
        num = float((nll_q - nll_ref)[important].sum().item())
        out[name] = {
            "kl": kl,
            "dce": dce,
            "keyrec_pct": float(100.0 * (1.0 - num / drop_num)) if drop_num > 1e-9 else None,
            "secs": time.time() - t0,
        }
        del logits_q, lq
    hook.spec = None
    out["_ref"] = {"nll_ref_mean": float(nll_ref.mean().item()),
                   "nll_drop_mean": float(nll_drop.mean().item()),
                   "important_positions": drop_n}
    return out


# ============================================================================================
# 7. Aggregation + markdown
# ============================================================================================
def _mean_ci(vals: Sequence[float]) -> Tuple[float, float, float]:
    arr = np.asarray([v for v in vals if v is not None], dtype=np.float64)
    if arr.size == 0:
        return (float("nan"),) * 3
    m = float(arr.mean())
    if arr.size < 2:
        return m, m, m
    _, lo, hi = mkv.t_ci(list(arr))
    return m, lo, hi


def markdown_table(results: dict, budget: str) -> str:
    """One markdown table for one budget: a row per arm, BF16/SealKV/ManifoldKV columns."""
    lines = []
    head = ("| arm | family | B/head/tok | bpw | xBF16 | sink+window (retained) "
            "| eff B/tok | " + " | ".join(f"{m} KL" for m in results["models"]) + " | "
            + " | ".join(f"{m} dCE" for m in results["models"]) + " |")
    lines.append(head)
    lines.append("|" + "---|" * (7 + 2 * len(results["models"])))
    T = results["max_tokens"]
    for name in ARM_ORDER:
        arm = ARMS[name]
        bpt = bytes_per_head_token(arm)
        row = [f"`{name}`", arm.family, f"{bpt:.1f}", f"{bits_per_value(arm):.3f}",
               f"{compression_ratio(arm):.2f}x"]
        if arm.is_quantized:
            sw = BUDGETS[budget].retained(arm)
            row.append(f"{sw[0]}+{sw[1]} ({retained_tokens(arm, BUDGETS[budget], T)})")
        else:
            row.append(f"all ({T})")
        row.append(f"{effective_bytes_per_token(arm, BUDGETS[budget], T):.1f}")
        for m in results["models"]:
            cell = results["models"][m]["cells"].get(budget, {}).get(name)
            if cell is None:
                row.append("MISSING (not run)")
            elif cell["status"] != "ok":
                row.append(cell["status"].upper())
            else:
                row.append(f"{cell['kl_mean']:.5f}  [{cell['kl_lo']:.5f}, {cell['kl_hi']:.5f}]")
        for m in results["models"]:
            cell = results["models"][m]["cells"].get(budget, {}).get(name)
            if cell is None or cell["status"] != "ok":
                row.append("--")
            else:
                row.append(f"{cell['dce_mean']:+.5f}")
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def render_markdown(results: dict) -> str:
    md = []
    md.append("# SealKV vs ManifoldKV -- offline head-to-head\n")
    md.append(
        "One harness, one document set, one attention path. KL is `KL(BF16 || arm)` averaged "
        "over the last "
        f"{results['score_len']} positions of every document; `dCE` is the cross-entropy "
        "difference to the BF16 reference (negative is better); CIs are 95% Student-t over "
        "documents. KeyRec is kept in the JSON but not tabulated: at 512-token documents no "
        "position crosses the 0.25-nat \"important\" threshold.\n"
    )
    md.append(f"* documents per model: {results['limit']}, "
              f"tokens per document: {results['max_tokens']}, "
              f"encoder: {results['sealkv_encoder']}\n")
    for m, mres in results["models"].items():
        md.append(f"\n## {m}\n")
        md.append(f"kind `{mres['kind']}`, head_dim {mres['head_dim']}, "
                  f"layers {mres['n_layers']}, kv heads {mres['n_kv_heads']}, "
                  f"docs: {', '.join(mres['domains'])}\n")
        if mres.get("note"):
            md.append(f"{mres['note']}\n")
        for budget in results["budgets"]:
            md.append(f"\n### budget `{budget}` "
                      f"(SealKV sink+window {BUDGETS[budget].sealkv[0]}+{BUDGETS[budget].sealkv[1]}, "
                      f"ManifoldKV {BUDGETS[budget].manifold[0]}+{BUDGETS[budget].manifold[1]})\n")
            md.append(markdown_table(results, budget))
            md.append("")
    return "\n".join(md)


# ============================================================================================
# 8. CLI
# ============================================================================================
MODEL_REGISTRY: Dict[str, dict] = {
    "Qwen/Qwen2.5-1.5B": {
        "kind": "dense",
        "note": ("SealKV stress case: layer 0 `k_proj.bias` (max 316) has no QK-norm to "
                 "absorb it, so any uncentered quantizer degrades here. Reported either way."),
    },
    "Qwen/Qwen3-4B-Instruct-2507": {"kind": "dense", "note": ""},
}


def build_specs(arms_by_budget: Dict[str, Sequence[str]],
                budgets: Sequence[str]) -> Tuple[List[dict], Dict[Tuple[str, str], str]]:
    """One spec per distinct (arm, budget) behaviour, deduplicated by the exact quantizer and
    (sink, window) pair, so `manifold_*` arms shared by both budgets are only run once.

    Returns (specs, key_map) where key_map[(arm, budget)] is the spec key holding that cell.
    """
    specs: List[dict] = []
    key_map: Dict[Tuple[str, str], str] = {}
    seen: Dict[Tuple[str, int, int], str] = {}
    for budget_name in budgets:
        budget = BUDGETS[budget_name]
        for name in arms_by_budget.get(budget_name, []):
            arm = ARMS[name]
            if not arm.is_quantized:
                continue
            sink, window = budget.retained(arm)
            dedupe = (name, sink, window)
            if dedupe not in seen:
                key = f"{name}@{budget_name}"
                seen[dedupe] = key
                specs.append({
                    "key": key,
                    "mode": "arm",
                    "arm": arm,
                    "budget": budget,
                    "budget_name": budget_name,
                    "use_cs": True,
                })
            key_map[(name, budget_name)] = seen[dedupe]
    return specs, key_map


def run_model(model_id: str, meta: dict, args, budgets: Sequence[str]) -> dict:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = {"bfloat16": torch.bfloat16, "float32": torch.float32}[args.dtype]
    device = torch.device(args.device)
    print(f"\n== {model_id} ({meta['kind']}) on {args.device}, dtype {args.dtype} ==", flush=True)
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=dtype, trust_remote_code=True
    ).to(device).eval()
    print(f"[load] {time.time() - t0:.1f}s", flush=True)

    cfg = model.config
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    n_kv_heads = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
    n_layers = cfg.num_hidden_layers

    mres = {
        "kind": meta["kind"],
        "note": meta.get("note", ""),
        "head_dim": int(head_dim),
        "n_kv_heads": int(n_kv_heads),
        "n_layers": int(n_layers),
        "domains": [],
        "doc_tokens": [],
        "cells": {},
        "per_doc": {},
    }
    for b in budgets:
        mres["cells"][b] = {}
        for name in ARM_ORDER:
            mres["cells"][b][name] = {"status": "missing:not-run"}

    if head_dim != SK_HEAD_DIM and SEALKV_OK:
        note = (f"head_dim={head_dim}: SealKV's codec is fixed at D={SK_HEAD_DIM}, so its arms "
                f"are out of scope for this model (marked MISSING, not crashed).")
        mres["note"] = (mres["note"] + " " + note).strip()

    # Real (tokenized) document set for this model's tokenizer.
    doc_list = build_docs(load_texts(args.docs_source.split(","), args.out_dir), tokenizer,
                          args.max_tokens, args.limit)
    if not doc_list:
        raise SystemExit(f"no documents could be built from {args.docs_source!r}")
    mres["domains"] = [d["domain"] for d in doc_list]
    mres["doc_tokens"] = [int(d["ntok"]) for d in doc_list]

    hook = H2HHook(model, meta["kind"], device, score_len=args.score_len,
                   sealkv_encoder=args.sealkv_encoder,
                   verify_encoder_rows=args.verify_encoder_rows)

    arms = [a for a in args.arms if ARMS[a].family != "sealkv" or (SEALKV_OK and head_dim == SK_HEAD_DIM)]
    # A budget whose sink+window already covers the whole document quantizes nothing; say so
    # instead of reporting an arm that is silently identical to BF16.
    min_tokens = min(d["ntok"] for d in doc_list)
    arms_by_budget: Dict[str, List[str]] = {}
    for bname in budgets:
        budget = BUDGETS[bname]
        usable: List[str] = []
        for name in arms:
            arm = ARMS[name]
            if not arm.is_quantized:
                continue
            s, e = quantized_span(arm, budget, min_tokens)
            if e - s <= 0:
                mres["cells"][bname][name] = {
                    "status": f"missing:sink+window({budget.retained(arm)[0]}+"
                              f"{budget.retained(arm)[1]})>=T({min_tokens})"}
                continue
            usable.append(name)
        arms_by_budget[bname] = usable
    specs, key_map = build_specs(arms_by_budget, budgets)
    print(f"[plan] {len(doc_list)} docs x {len(specs) + 2} forwards "
          f"({len(specs)} arm configs, arms={arms})", flush=True)

    per_doc: List[dict] = []
    for i, doc in enumerate(doc_list):
        t0 = time.time()
        r = eval_document(model, hook, doc, specs, args.score_len, device, args.keyrec_nat)
        r["domain"] = doc["domain"]
        per_doc.append(r)
        print(f"[doc {i + 1}/{len(doc_list)} {doc['domain']}] {time.time() - t0:.1f}s "
              f"ref_nll={r['_ref']['nll_ref_mean']:.3f} "
              f"keypos={r['_ref']['important_positions']}", flush=True)

    # ---- aggregate per (budget, arm)
    for bname in budgets:
        budget = BUDGETS[bname]
        for name in ARM_ORDER:
            arm = ARMS[name]
            if name == "bf16":
                mres["cells"][bname][name] = {
                    "status": "ok", "kl_mean": 0.0, "kl_lo": 0.0, "kl_hi": 0.0,
                    "kl_median": 0.0, "dce_mean": 0.0, "keyrec_mean": 100.0,
                    "bytes_per_head_token": bytes_per_head_token(arm, head_dim),
                    "bits_per_value": bits_per_value(arm, head_dim),
                    "eff_bytes_per_token": effective_bytes_per_token(arm, budget, args.max_tokens, head_dim),
                    "retained_tokens": retained_tokens(arm, budget, args.max_tokens),
                    "per_doc_kl": [0.0] * len(per_doc),
                }
                continue
            if name not in arms:
                mres["cells"][bname][name] = {"status": "missing:not-selected"}
                continue
            spec_key = key_map.get((name, bname))
            if spec_key is None:
                mres["cells"][bname][name] = {"status": "missing:no-spec"}
                continue
            kls, dces, krs = [], [], []
            for r in per_doc:
                cell = r.get(spec_key)
                if cell is None:
                    continue
                kls.append(cell["kl"])
                dces.append(cell["dce"])
                krs.append(cell["keyrec_pct"])
            if not kls:
                mres["cells"][bname][name] = {"status": "failed:no-output"}
                continue
            m, lo, hi = _mean_ci(kls)
            dm, dlo, dhi = _mean_ci(dces)
            kr = [v for v in krs if v is not None]
            mres["cells"][bname][name] = {
                "status": "ok",
                "kl_mean": m, "kl_lo": lo, "kl_hi": hi,
                "kl_median": float(np.median(kls)),
                "dce_mean": dm, "dce_lo": dlo, "dce_hi": dhi,
                "keyrec_mean": float(np.mean(kr)) if kr else None,
                "bytes_per_head_token": bytes_per_head_token(arm, head_dim),
                "bits_per_value": bits_per_value(arm, head_dim),
                "compression_ratio": compression_ratio(arm, head_dim),
                "eff_bytes_per_token": effective_bytes_per_token(arm, budget, args.max_tokens, head_dim),
                "retained_tokens": retained_tokens(arm, budget, args.max_tokens),
                "sink_window": list(budget.retained(arm)),
                "per_doc_kl": kls,
                "per_doc_dce": dces,
            }
        # paired family comparison inside this budget: SealKV vs ManifoldKV at equal bits
        for sb, mb in (("sealkv_k2v2", "manifold_2b2b"),
                       ("sealkv_k4v2", "manifold_4b2b"),
                       ("sealkv_k4v4", "manifold_4b4b")):
            a = mres["cells"][bname].get(sb, {})
            c = mres["cells"][bname].get(mb, {})
            if a.get("status") == "ok" and c.get("status") == "ok":
                diff = np.asarray(c["per_doc_kl"]) - np.asarray(a["per_doc_kl"])
                if diff.size > 1:
                    _, dlo, dhi = mkv.t_ci(diff.tolist())
                else:
                    dlo = dhi = float(diff.mean())
                mres.setdefault("paired", {}).setdefault(bname, {})[f"{mb}_minus_{sb}"] = {
                    "n": int(diff.size),
                    "mean_diff": float(diff.mean()),
                    "wins_mkv": int((diff < 0).sum()),
                    "wins_sealkv": int((diff > 0).sum()),
                    "ci95": [dlo, dhi],
                }

    mres["encoder_parity"] = hook.encoder_parity
    del model
    return mres


def combine_runs(paths: Sequence[str], out_dir: str, tag: str) -> int:
    """Merge per-model result JSONs (as produced by one `--models X` run each, which is how a
    parallel multi-model run is produced) into one summary and one markdown table, so the
    deliverable reads as a single head-to-head with a column per model."""
    merged = None
    for p in paths:
        with open(p, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        summary = payload.get("summary", payload)
        if merged is None:
            merged = {k: v for k, v in summary.items() if k != "models"}
            merged["models"] = {}
        merged["models"].update(summary.get("models", {}))
        if payload.get("model") and payload.get("result"):
            merged["models"][payload["model"]] = payload["result"]
    if merged is None:
        raise SystemExit("--combine: nothing to merge")
    os.makedirs(out_dir, exist_ok=True)
    combined = os.path.join(out_dir, tag + ".json")
    with open(combined, "w", encoding="utf-8") as fh:
        json.dump(merged, fh, indent=2)
    md = render_markdown(merged)
    md_path = os.path.join(out_dir, tag + "_table.md")
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write(md + "\n")
    print(md)
    print("\n[saved] " + combined + "\n[saved] " + md_path)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", default=",".join(MODEL_REGISTRY),
                    help="comma list of HF ids (default: the two cached D=128 models)")
    ap.add_argument("--arms", default=",".join(ARM_ORDER),
                    help="comma list of arms (bf16 is always the reference)")
    ap.add_argument("--budget", choices=["matched", "native", "both"], default="both")
    ap.add_argument("--limit", type=int, default=2, help="documents per model")
    ap.add_argument("--max-tokens", type=int, default=512, help="tokens per document")
    ap.add_argument("--score-len", type=int, default=128,
                    help="positions scored at the end of each document")
    ap.add_argument("--keyrec-nat", type=float, default=0.25,
                    help="a position is 'important' when dropping the whole quantizable middle "
                         "costs it more than this many nats (round-6 used 1.0 on 8K docs)")
    ap.add_argument("--docs-source", default="wikitext,local",
                    help="comma list: wikitext | local | pack:<path.pt>")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    ap.add_argument("--sealkv-root", default=SEALKV_ROOT)
    ap.add_argument("--sealkv-encoder", choices=["fast", "reference"], default="fast")
    ap.add_argument("--verify-encoder-rows", type=int, default=8,
                    help="rows used for the fast-vs-reference SealKV encoder parity probe (0=off)")
    ap.add_argument("--out-dir", default=os.path.join(_REPO_ROOT, "results", "eval_sealkv_h2h"))
    ap.add_argument("--tag", default="h2h", help="output file stem")
    ap.add_argument("--threads", type=int, default=16,
                    help="torch CPU threads (16 is the throughput sweet spot for the SealKV DP)")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--combine", default="",
                    help="comma list of per-model JSONs to merge into one table (skips evaluation)")
    args = ap.parse_args(argv)

    if args.combine:
        return combine_runs([q for q in args.combine.split(",") if q.strip()], args.out_dir, args.tag)

    if os.path.abspath(args.sealkv_root) != os.path.abspath(SEALKV_ROOT):
        # The checkout is imported at module load; re-pointing it later would leave the
        # already-imported modules in place, so refuse instead of silently mixing them.
        raise SystemExit("pass the checkout via the SEALKV_ROOT environment variable: "
                         f"SEALKV_ROOT={args.sealkv_root} python {os.path.basename(__file__)} ...")

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    apply_transformers_compat()

    args.arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in args.arms:
        if a not in ARMS:
            raise SystemExit(f"unknown arm {a!r}; choose from {ARM_ORDER}")
    budgets = BUDGET_ORDER if args.budget == "both" else [args.budget]
    os.makedirs(args.out_dir, exist_ok=True)

    import transformers  # noqa: F401  (fail early with a clear error)
    from transformers import AutoTokenizer  # noqa: F401

    results = {
        "harness": "scripts/eval_sealkv_h2h.py",
        "sealkv_root": SEALKV_ROOT,
        "sealkv_available": SEALKV_OK,
        "sealkv_error": SEALKV_ERR,
        "sealkv_encoder": args.sealkv_encoder,
        "docs_source": args.docs_source,
        "limit": args.limit,
        "max_tokens": args.max_tokens,
        "score_len": args.score_len,
        "budgets": budgets,
        "budget_defs": {b: {"sealkv": list(BUDGETS[b].sealkv),
                            "manifold": list(BUDGETS[b].manifold)} for b in budgets},
        "arms": args.arms,
        "manifold_wire": {"blk": MKV_BLOCK, "dc": "fp16", "gate": "bit15", "rot": "haar",
                          "k_scale": "proj_exact", "v_scale": "ols"},
        "accounting": accounting_table(128, args.max_tokens),
        "models": {},
        "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    for model_id in [m.strip() for m in args.models.split(",") if m.strip()]:
        meta = MODEL_REGISTRY.get(model_id, {"kind": "dense", "note": ""})
        try:
            results["models"][model_id] = run_model(model_id, meta, args, budgets)
        except Exception as exc:  # noqa: BLE001 - a model failure must not lose the other
            print(f"[error] {model_id}: {type(exc).__name__}: {exc}", flush=True)
            results["models"][model_id] = {"status": f"failed:{type(exc).__name__}: {exc}",
                                           "cells": {b: {} for b in budgets},
                                           "domains": [], "head_dim": None,
                                           "n_layers": None, "n_kv_heads": None, "kind": "unknown"}
        out_json = os.path.join(args.out_dir, f"{args.tag}_{model_id.replace('/', '_')}.json")
        with open(out_json, "w", encoding="utf-8") as fh:
            json.dump({"summary": results, "model": model_id,
                       "result": results["models"][model_id]}, fh, indent=2)
        print(f"[saved] {out_json}", flush=True)

    combined = os.path.join(args.out_dir, f"{args.tag}.json")

    with open(combined, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    md = render_markdown(results)
    md_path = os.path.join(args.out_dir, f"{args.tag}_table.md")
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write(md + "\n")
    if not args.quiet:
        print("\n" + md)
    print(f"\n[saved] {combined}\n[saved] {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

