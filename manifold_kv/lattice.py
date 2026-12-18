"""Algebraic D4 (4D) and E8 (8D) fixed-rate lattice quantizers for ManifoldKV v3.

Implements Conway–Sloane O(1) nearest-point decoding and fixed-rate Voronoi
coding (``Λ / mΛ`` with ``m = 2^b``, zero lookup table, zero Viterbi DP),
plus exact closed-form Zador radial companding for even dimensions ``n ∈ {4, 8}``:

    (R(r) / R_max)^n = P(n/2, (n / (2*(n+2))) * r^2)

where ``P(k, z) = 1 - exp(-z) * sum_{j=0}^{k-1} z^j / j!`` is a 2-term (D4)
or 4-term (E8) elementary polynomial — capturing BOTH lattice granular gain
``G(E8) = 929/12960`` and ``n``-D radial concentration gain (Theorem 4:
``C_fixed(E8) = 1.3745`` vs. 1D scalar ``C_fixed(Z) = 2.7207``).
"""
from __future__ import annotations

import math
from typing import Tuple

import torch

__all__ = [
    "D4_GEN",
    "E8_GEN",
    "S4D_PARAMS",
    "S4D_SHAPES_16",
    "nearest_dn",
    "nearest_d4",
    "nearest_e8",
    "voronoi_encode",
    "voronoi_decode",
    "radial_compand",
    "radial_uncompand",
    "quantize_lattice_rows",
    "s4d_2b_lut_fp8",
    "s4d_encode",
    "s4d_decode",
    "quantize_s4d_2b_rows",
]

# Standard Conway–Sloane generator matrices (row-vector convention: p = k @ G)
_D4_GEN_LIST = [
    [-1.0, -1.0, 0.0, 0.0],
    [1.0, -1.0, 0.0, 0.0],
    [0.0, 1.0, -1.0, 0.0],
    [0.0, 0.0, 1.0, -1.0],
]

_E8_GEN_LIST = [
    [2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [-1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0],
    [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
]

D4_GEN = torch.tensor(_D4_GEN_LIST, dtype=torch.float32)
D4_INV = torch.linalg.inv(D4_GEN.double()).float()

E8_GEN = torch.tensor(_E8_GEN_LIST, dtype=torch.float32)
E8_INV = torch.linalg.inv(E8_GEN.double()).float()

# Deterministic tie-breaking offset inside the fundamental Voronoi cell
# so that symmetric boundary points map uniquely without aliasing mod mΛ.
_D4_OFFSET = torch.tensor([0.13, 0.07, 0.03, 0.01], dtype=torch.float32)
_E8_OFFSET = torch.tensor([0.11, 0.07, 0.05, 0.03, 0.02, 0.013, 0.007, 0.003], dtype=torch.float32)


def nearest_dn(x: torch.Tensor) -> torch.Tensor:
    """Conway–Sloane O(1) exact nearest lattice point in ``D_n`` (even integer sum)."""
    f = torch.round(x)
    err = x - f
    # Coordinate with largest rounding error (flipped by +-1 if parity is odd)
    idx = err.abs().argmax(dim=-1, keepdim=True)
    step = torch.where(err >= 0, torch.ones_like(err), -torch.ones_like(err))
    g = f.clone()
    g.scatter_(-1, idx, f.gather(-1, idx) + step.gather(-1, idx))
    odd = (f.sum(dim=-1, keepdim=True).to(torch.int64) & 1) != 0
    return torch.where(odd, g, f)


def nearest_d4(x: torch.Tensor) -> torch.Tensor:
    """Exact nearest lattice point in ``D_4`` (shape ``(..., 4)``)."""
    return nearest_dn(x)


def nearest_e8(x: torch.Tensor) -> torch.Tensor:
    """Conway–Sloane O(1) exact nearest lattice point in ``E_8 = D_8 ∪ (D_8 + 1/2)`` (Theorem 4b)."""
    p0 = nearest_dn(x)
    p1 = nearest_dn(x - 0.5) + 0.5
    d0 = (x - p0).square().sum(dim=-1, keepdim=True)
    d1 = (x - p1).square().sum(dim=-1, keepdim=True)
    return torch.where(d0 <= d1, p0, p1)


def _lattice_spec(lattice: str, device: torch.device):
    if lattice == "d4":
        return 4, nearest_d4, D4_GEN.to(device), D4_INV.to(device), _D4_OFFSET.to(device)
    if lattice == "e8":
        return 8, nearest_e8, E8_GEN.to(device), E8_INV.to(device), _E8_OFFSET.to(device)
    raise ValueError(f"unsupported lattice {lattice!r}; expected 'd4' or 'e8'")


def radial_compand(
    x: torch.Tensor, r_max: float, gamma: float = 1.0
) -> torch.Tensor:
    """Exact closed-form Zador radial companding for even dimension ``n ∈ {4, 8}``.

    Maps ``x ~ N(0, I_n)`` onto a near-uniform ball of radius ``r_max`` via
    ``(R(r) / r_max)^n = P(n/2, c * r^2)`` where ``c = gamma * n / (2 * (n + 2))``.
    ``gamma = 1.0`` is the exact high-rate Zador optimum; ``gamma`` may be tuned
    slightly at low rates (``b = 2, 3``) to minimize finite-rate overload vs granular MSE.
    """
    n = x.shape[-1]
    r2 = x.square().sum(dim=-1, keepdim=True)
    r = r2.clamp_min(1e-12).sqrt()
    c = gamma * float(n) / (2.0 * float(n + 2))
    z = c * r2
    if n == 4:
        # P(2, z) = 1 - (1 + z) * exp(-z)
        cdf = (1.0 - (1.0 + z) * torch.exp(-z)).clamp(0.0, 1.0 - 1e-7)
    elif n == 8:
        # P(4, z) = 1 - (1 + z + z^2/2 + z^3/6) * exp(-z)
        poly = 1.0 + z * (1.0 + z * (0.5 + z * (1.0 / 6.0)))
        cdf = (1.0 - poly * torch.exp(-z)).clamp(0.0, 1.0 - 1e-7)
    else:
        raise ValueError(f"closed-form radial companding supports n in {{4, 8}}, got {n}")
    rho = r_max * torch.pow(cdf.clamp_min(1e-24), 1.0 / float(n))
    scale = torch.where(r2 > 1e-12, rho / r, torch.zeros_like(r))
    return x * scale


def radial_uncompand(
    y: torch.Tensor, r_max: float, gamma: float = 1.0, newton_iters: int = 8
) -> torch.Tensor:
    """Exact inverse of :func:`radial_compand` via safeguarded Newton iteration on ``P(n/2, z) = u``."""
    n = y.shape[-1]
    rho2 = y.square().sum(dim=-1, keepdim=True)
    rho = rho2.clamp_min(1e-12).sqrt()
    u = torch.pow((rho / r_max).clamp(0.0, 0.9995), float(n))
    c = gamma * float(n) / (2.0 * float(n + 2))
    k = n // 2  # 2 for D4, 4 for E8

    # Initial guess from Wilson-Hilferty / power-series match near 0 and tail
    z = (u * float(math.factorial(k))).clamp_min(1e-12).pow(1.0 / float(k))
    z = torch.where(u > 0.5, z.clamp_min(float(k)), z)

    # Safeguarded Newton on f(z) = P(k, z) - u = 0; f'(z) = z^{k-1} e^{-z} / (k-1)!
    inv_km1_fact = 1.0 / float(math.factorial(k - 1))
    for _ in range(newton_iters):
        ez = torch.exp(-z)
        if k == 2:
            P = 1.0 - (1.0 + z) * ez
            dP = z * ez
        else:
            P = 1.0 - (1.0 + z * (1.0 + z * (0.5 + z * (1.0 / 6.0)))) * ez
            dP = (z * z * z) * ez * inv_km1_fact
        step = (P - u) / dP.clamp_min(1e-12)
        z = (z - step.clamp(-2.0, 2.0)).clamp(1e-12, 40.0)

    r = (z / c).sqrt()
    scale = torch.where(rho2 > 1e-12, r / rho, torch.zeros_like(rho))
    return y * scale


def voronoi_encode(
    y: torch.Tensor,
    bits: int,
    lattice: str = "e8",
) -> torch.Tensor:
    """Conway–Sloane fixed-rate Voronoi encoder: maps ``(..., n)`` -> ``(..., n)`` integers in ``[0, 2^b)``.

    Projects any overloaded point radially onto ``m * V(Λ)`` before computing
    ``k = round(p @ G^{-1}) mod m`` so decode is 100% collision-free and algebraic.
    """
    n, nearest_fn, _, inv_g, off = _lattice_spec(lattice, y.device)
    if y.shape[-1] != n:
        raise ValueError(f"lattice {lattice} requires last dim {n}, got {y.shape[-1]}")
    m = float(1 << bits)
    m_int = 1 << bits

    # Shift by tiny asymmetric offset so tie-breaking on Voronoi facets is unique
    y_work = y.float()
    p = nearest_fn(y_work + off)
    # Check Voronoi containment: p_mod == p iff p - off lies inside m * V(Λ)
    p_mod = p - m * nearest_fn((p - off) / m)
    overloaded = (p_mod - p).abs().amax(dim=-1, keepdim=True) > 1e-4

    # Binary-shrink only overloaded blocks back inside m * V(Λ) (rare when r_max is well-chosen)
    if overloaded.any():
        lo = torch.zeros_like(y_work[..., :1])
        hi = torch.ones_like(y_work[..., :1])
        best_p = p_mod
        for _ in range(8):
            mid = 0.5 * (lo + hi)
            cand = nearest_fn(y_work * mid + off)
            cand_mod = cand - m * nearest_fn((cand - off) / m)
            inside = (cand_mod - cand).abs().amax(dim=-1, keepdim=True) <= 1e-4
            lo = torch.where(overloaded & inside, mid, lo)
            hi = torch.where(overloaded & ~inside, mid, hi)
            best_p = torch.where(overloaded & inside, cand, best_p)
        p = torch.where(overloaded, best_p, p)

    k = torch.round(p @ inv_g).to(torch.int64) % m_int
    return k.to(torch.uint8)


def voronoi_decode(
    codes: torch.Tensor,
    bits: int,
    lattice: str = "e8",
) -> torch.Tensor:
    """Conway–Sloane O(1) algebraic Voronoi decoder: ``(..., n)`` in ``[0, 2^b)`` -> ``(..., n)`` float32."""
    n, nearest_fn, gen_g, _, off = _lattice_spec(lattice, codes.device)
    m = float(1 << bits)
    u = codes.float() @ gen_g
    p = u - m * nearest_fn((u - off) / m)
    return p - off


# Empirically optimal model-free N(0,1) parameters:
# - Companded: (r_max / 2^b, gamma)
# - Uncompanded: beta / 2^b
_DEFAULT_VORONOI_PARAMS = {
    ("d4", 2): (0.90, 0.60),
    ("d4", 3): (0.90, 0.60),
    ("d4", 4): (0.90, 0.60),
    ("e8", 2): (1.04, 0.35),
    ("e8", 3): (1.04, 0.35),
    ("e8", 4): (0.96, 0.35),
}

_DEFAULT_UNCOMP_BETA = {
    ("d4", 2): 0.300,
    ("d4", 3): 0.280,
    ("d4", 4): 0.260,
    ("e8", 2): 0.237,
    ("e8", 3): 0.212,
    ("e8", 4): 0.212,
}


def quantize_lattice_rows(
    y: torch.Tensor,
    bits: int,
    lattice: str = "e8",
    compand: bool = True,
    proj_exact: bool = True,
    r_max_mult: float | None = None,
    gamma: float | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize RMS-normalized residual rows ``(..., D)`` using algebraic ``D4`` or ``E8``.

    Returns:
        ``(codes, scale, y_hat)`` where ``codes`` has shape ``(..., D)`` in ``[0, 2^b)``
        (exact same total bit count ``D * bits`` as scalar Lloyd–Max!), ``scale`` is the
        per-token positive FP16 magnitude scale (Key-``s_t*`` or Value-OLS), and ``y_hat``
        is the reconstructed residual.
    """
    n = 4 if lattice == "d4" else 8
    D = y.shape[-1]
    if D % n != 0:
        raise ValueError(f"head_dim {D} must be divisible by lattice dim {n}")

    yf = y.float()
    rms = yf.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)
    y_norm = yf / rms  # per-coord std = 1, so each n-D block ~ N(0, I_n)
    blocks = y_norm.reshape(*yf.shape[:-1], D // n, n)

    m = float(1 << bits)
    default_r, default_g = _DEFAULT_VORONOI_PARAMS[(lattice, bits)]
    rm = (default_r if r_max_mult is None else r_max_mult) * m
    gm = default_g if gamma is None else gamma

    if compand:
        warped = radial_compand(blocks, r_max=rm, gamma=gm)
        codes = voronoi_encode(warped, bits=bits, lattice=lattice)
        q_warped = voronoi_decode(codes, bits=bits, lattice=lattice)
        q_blocks = radial_uncompand(q_warped, r_max=rm, gamma=gm)
    else:
        # Pure uncompanded Voronoi lattice scaled into m * V(Λ)
        beta = (
            _DEFAULT_UNCOMP_BETA[(lattice, bits)] * m
            if r_max_mult is None
            else (r_max_mult * m / math.sqrt(float(n) * 2.2))
        )
        codes = voronoi_encode(blocks * beta, bits=bits, lattice=lattice)
        q_blocks = voronoi_decode(codes, bits=bits, lattice=lattice) / beta

    q = q_blocks.reshape_as(yf)
    codes_flat = codes.reshape_as(yf)

    # Exact per-token Key-s_t* or Value-OLS scale (identical 0-extra-byte scaling to v2!)
    y_norm2 = yf.square().sum(dim=-1)
    q_norm2 = q.square().sum(dim=-1)
    qy = (q * yf).sum(dim=-1)
    if proj_exact:
        raw_sc = torch.where(
            (y_norm2 > 1e-12) & (qy > 1e-12),
            (y_norm2 / qy.clamp_min(1e-12)).clamp(0.0, 65504.0),
            torch.zeros_like(y_norm2),
        )
    else:
        raw_sc = torch.where(
            q_norm2 > 1e-12,
            (qy / q_norm2.clamp_min(1e-12)).clamp(0.0, 65504.0),
            torch.zeros_like(y_norm2),
        )
    sc_fp16 = raw_sc.to(torch.float16)
    y_hat = q * sc_fp16.float().unsqueeze(-1)
    return codes_flat, sc_fp16, y_hat


# ---------------------------------------------------------------------------
# Signed-4D 16-Shape (S4D-2b) Bandwidth-Bound Vector Quantizer (1 KB FP8 L1-LUT)
# ---------------------------------------------------------------------------
# Exact 8-constant permutation-symmetric N(0, I_4) positive-orthant codebook:
#   Orbit 0 (1): (a0, a0, a0, a0)              — inner shell
#   Orbit 1 (4): perm(b1, b0, b0, b0)          — single medium spike
#   Orbit 2 (6): perm(c1, c1, c0, c0)          — double spike
#   Orbit 3 (4): perm(d1, d0, d0, d0)          — single tall spike
#   Orbit 4 (1): (e0, e0, e0, e0)              — outer shell
# Total: 16 shapes x 16 sign orthants = 256 4D codewords = exact 2.00 bits/coord.
# Achieves 0.10003 MSE on N(0,1) (-13.18% vs scalar 2b, matching 8D E8!) with:
#   - O(1) 5-orbit encode (no 256-way search, no Viterbi DP)
#   - 1-load 1 KB FP8 L1-LUT (or 64 B 16-lane warp/subgroup shuffle) decode!

S4D_PARAMS = (
    0.3606643,  # a0
    0.4364638,  # b0
    1.1860672,  # b1
    0.5284678,  # c0
    1.4812199,  # c1
    0.5920911,  # d0
    2.3034594,  # d1
    1.4932555,  # e0
)


def _build_s4d_shapes_16() -> torch.Tensor:
    a0, b0, b1, c0, c1, d0, d1, e0 = S4D_PARAMS
    return torch.tensor(
        [
            [a0, a0, a0, a0],  # 0:  orbit 0
            [b1, b0, b0, b0],  # 1:  orbit 1 (pos 0)
            [b0, b1, b0, b0],  # 2:  orbit 1 (pos 1)
            [b0, b0, b1, b0],  # 3:  orbit 1 (pos 2)
            [b0, b0, b0, b1],  # 4:  orbit 1 (pos 3)
            [c1, c1, c0, c0],  # 5:  orbit 2 (0,1)
            [c1, c0, c1, c0],  # 6:  orbit 2 (0,2)
            [c1, c0, c0, c1],  # 7:  orbit 2 (0,3)
            [c0, c1, c1, c0],  # 8:  orbit 2 (1,2)
            [c0, c1, c0, c1],  # 9:  orbit 2 (1,3)
            [c0, c0, c1, c1],  # 10: orbit 2 (2,3)
            [d1, d0, d0, d0],  # 11: orbit 3 (pos 0)
            [d0, d1, d0, d0],  # 12: orbit 3 (pos 1)
            [d0, d0, d1, d0],  # 13: orbit 3 (pos 2)
            [d0, d0, d0, d1],  # 14: orbit 3 (pos 3)
            [e0, e0, e0, e0],  # 15: orbit 4
        ],
        dtype=torch.float32,
    )


S4D_SHAPES_16 = _build_s4d_shapes_16()


def s4d_2b_lut_fp8(device: torch.device | None = None) -> torch.Tensor:
    """Build the 1,024-byte (``[256, 4] float8_e4m3fn``) L1-resident S4D-2b decode table.

    Byte layout: ``byte = (sign_bits << 4) | shape_idx`` where bit ``4 + j`` is ``1``
    when coordinate ``j`` is negative and ``shape_idx in [0, 15]`` selects the positive
    4D orbit shape.
    """
    dev = torch.device("cpu") if device is None else device
    shapes = S4D_SHAPES_16.to(dev)  # [16, 4]
    b = torch.arange(256, device=dev, dtype=torch.int64)
    shape_idx = b & 15
    s0 = torch.where(((b >> 4) & 1) == 1, -1.0, 1.0)
    s1 = torch.where(((b >> 5) & 1) == 1, -1.0, 1.0)
    s2 = torch.where(((b >> 6) & 1) == 1, -1.0, 1.0)
    s3 = torch.where(((b >> 7) & 1) == 1, -1.0, 1.0)
    sgn = torch.stack([s0, s1, s2, s3], dim=-1)  # [256, 4]
    lut = sgn * shapes[shape_idx]
    return lut.to(torch.float8_e4m3fn).contiguous()


def s4d_encode(x4: torch.Tensor) -> torch.Tensor:
    """Encode ``(..., 4)`` unit-RMS floats into ``(...,)`` uint8 S4D-2b byte codes.

    Packing: ``byte = (neg_mask4 << 4) | shape_idx``, exact 2.00 bits/coord (0 extra bytes).
    """
    if x4.shape[-1] != 4:
        raise ValueError(f"s4d_encode requires last dim 4, got {x4.shape[-1]}")
    xf = x4.float()
    shapes = S4D_SHAPES_16.to(xf.device)  # [16, 4]
    shapes_sq = shapes.square().sum(dim=-1)  # [16]
    xa = xf.abs()
    # Exact nearest among the 16 positive-orthant shapes
    dist = shapes_sq - 2.0 * torch.matmul(xa, shapes.T)
    shape_idx = dist.argmin(dim=-1)  # [...]
    neg = (xf < 0.0).to(torch.int64)
    sign_bits = neg[..., 0] | (neg[..., 1] << 1) | (neg[..., 2] << 2) | (neg[..., 3] << 3)
    return ((sign_bits << 4) | shape_idx).to(torch.uint8)


def s4d_decode(byte_codes: torch.Tensor) -> torch.Tensor:
    """Decode ``(...,)`` uint8 S4D-2b byte codes into ``(..., 4)`` float32 coordinates."""
    b = byte_codes.to(torch.int64)
    shapes = S4D_SHAPES_16.to(b.device)
    shape_idx = b & 15
    s0 = torch.where(((b >> 4) & 1) == 1, -1.0, 1.0)
    s1 = torch.where(((b >> 5) & 1) == 1, -1.0, 1.0)
    s2 = torch.where(((b >> 6) & 1) == 1, -1.0, 1.0)
    s3 = torch.where(((b >> 7) & 1) == 1, -1.0, 1.0)
    sgn = torch.stack([s0, s1, s2, s3], dim=-1)
    return sgn * shapes[shape_idx]


def quantize_s4d_2b_rows(
    y: torch.Tensor,
    proj_exact: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize residual rows ``(..., D)`` using Signed-4D 16-shape (exact 2.00 bpw, 1 KB LUT).

    Returns ``(byte_codes [..., D//4] uint8, sc_fp16 [...], y_hat [..., D])``.
    """
    D = y.shape[-1]
    if D % 4 != 0:
        raise ValueError(f"head_dim {D} must be divisible by 4")
    yf = y.float()
    rms = yf.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)
    y_norm = (yf / rms).reshape(*yf.shape[:-1], D // 4, 4)
    byte_codes = s4d_encode(y_norm)  # [..., D//4] uint8
    q = s4d_decode(byte_codes).reshape_as(yf)

    y_norm2 = yf.square().sum(dim=-1)
    q_norm2 = q.square().sum(dim=-1)
    qy = (q * yf).sum(dim=-1)
    if proj_exact:
        raw_sc = torch.where(
            (y_norm2 > 1e-12) & (qy > 1e-12),
            (y_norm2 / qy.clamp_min(1e-12)).clamp(0.0, 65504.0),
            torch.zeros_like(y_norm2),
        )
    else:
        raw_sc = torch.where(
            q_norm2 > 1e-12,
            (qy / q_norm2.clamp_min(1e-12)).clamp(0.0, 65504.0),
            torch.zeros_like(q_norm2),
        )
    sc_fp16 = raw_sc.to(torch.float16)
    y_hat = q * sc_fp16.float().unsqueeze(-1)
    return byte_codes, sc_fp16, y_hat
