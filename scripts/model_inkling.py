"""Pure-PyTorch exact & prefill-skip runner for thinkingmachines/Inkling-2-Mini (inkling2_loop).

Key engineering features:
  - Loads text-only tensors directly from model-00001-of-00001.safetensors (~18.9 GB total, skips vision tower).
  - Keeps NVFP4 (layers 0-19) and MXFP8 (layers 20-23) MoE expert weights compressed in RAM/VRAM and dequantizes
    active experts on-the-fly via hardware-independent uint8 LUTs (works identically on CPU and Intel Arc XPU).
  - Memory-efficient Q-tiled exact attention (supports SWA W=1024, Global rel_extent=1024, per-query sinks, log scaling).
  - Exact cached hybrid decode (48 logical visits: 6 prelude + 3x12 looped core + 6 epilogue) verified against full forward.
  - Built-in capture & prefill-skip hooks supporting arbitrary loop/block splits, exact or capped halos,
    input-space ridge, Direct-KV (pre-v_norm & post-v_norm), Pass-0 KV reuse, and Pass-0-KV-conditioned ridge.
"""
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from safetensors import safe_open

INKLING_SNAP = (
    "/mnt/hdd/hf-ced/hub/models--thinkingmachines--Inkling-2-Mini/"
    "snapshots/c9d028302cd0f035fdf8e7e91f089a4ce94d2195"
)

E2M1_TABLE = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def build_fp8_e4m3_lut(device: torch.device) -> torch.Tensor:
    """256-entry uint8 -> float32 LUT for IEEE/OCP float8_e4m3fn (works on devices without native FP8 ops)."""
    raw = torch.arange(256, dtype=torch.uint8)
    lut = raw.view(torch.float8_e4m3fn).float()
    # Replace NaN (0x7f, 0xff) with 0.0 defensively (never occurs in valid scales/weights)
    lut = torch.nan_to_num(lut, nan=0.0)
    return lut.to(device)


def build_nvfp4_byte_lut(device: torch.device) -> torch.Tensor:
    """[256, 2] float32 LUT unpacking each uint8 byte into (low_nibble_e2m1, high_nibble_e2m1)."""
    e2m1 = torch.tensor(E2M1_TABLE, dtype=torch.float32)
    b = torch.arange(256, dtype=torch.long)
    lut = torch.stack((e2m1[b & 0xF], e2m1[b >> 4]), dim=-1)
    return lut.to(device)


def build_ue8m0_lut(device: torch.device) -> torch.Tensor:
    """256-entry uint8 -> float32 LUT for MXFP8 power-of-two exponent scales: 2^(u - 127)."""
    return torch.exp2(torch.arange(256, dtype=torch.float32) - 127.0).to(device)


def unweighted_rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    dt = x.dtype
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)).to(dt)


def weighted_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    dt = x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return (weight.float() * xf).to(dt)


def l2_clip(x: torch.Tensor, threshold: float) -> torch.Tensor:
    dt = x.dtype
    xf = x.float()
    norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    return (xf * (threshold / (norm + 1e-6)).clamp(max=1.0)).to(dt)


def log_scale_factor(pos: torch.Tensor, n_floor: int = 8192, alpha: float = 0.1) -> torch.Tensor:
    return 1.0 + alpha * torch.log(((pos.float() + 1.0) / float(n_floor)).clamp(min=1.0))


def block_attn_res(
    query: torch.Tensor,
    block_states: torch.Tensor,
    partial_state: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Depth-wise Block Attention Residual (purely per-token, fp32).
    query: [D] or [Q, D]; block_states: [T, B, D]; partial_state: [T, D].
    Returns [T, D] if query is 1D, else [T, Q, D].
    """
    stacked = torch.cat([block_states.float(), partial_state.float().unsqueeze(-2)], dim=-2)  # [T, S, D]
    stacked = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + eps)
    D = stacked.shape[-1]
    is_1d = query.ndim == 1
    q = query.float().unsqueeze(0) if is_1d else query.float()  # [Q, D]
    # scores: [T, Q, S]
    scores = torch.einsum("qd,tsd->tqs", q, stacked) * (D ** -0.5)
    probs = F.softmax(scores, dim=-1)
    out = torch.einsum("tqs,tsd->tqd", probs, stacked)
    return out[:, 0, :] if is_1d else out


def message_gate(
    h: torch.Tensor,
    msg: torch.Tensor,
    down_w: torch.Tensor,
    forget_w: torch.Tensor,
    gain_w: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    hf, mf = h.float(), msg.float()
    hn = hf * torch.rsqrt(hf.square().mean(-1, keepdim=True) + eps)
    mn = mf * torch.rsqrt(mf.square().mean(-1, keepdim=True) + eps)
    gin = torch.cat([hn, mn], dim=-1).to(down_w.dtype)
    z = F.linear(gin, down_w).float()
    forget = torch.tanh(F.linear(z, forget_w.float()))
    gain = torch.tanh(F.linear(z, gain_w.float()))
    return (1.0 - forget) * hf + gain * mf


def short_conv1d(
    x: torch.Tensor,
    w: torch.Tensor,
    conv_state: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Causal depthwise conv1d (kernel=4) with residual + 1/sqrt(5), in fp32.
    x: [T, C], w: [C, 1, 4], conv_state: [C, 3] or None.
    Returns (out [T, C] in x.dtype, new_conv_state [C, 3] fp32).
    """
    dt = x.dtype
    T, C = x.shape
    K = w.shape[-1]
    res = x.float()
    xt = res.transpose(0, 1).unsqueeze(0)  # [1, C, T]
    if conv_state is not None:
        ctx = torch.cat([conv_state.float().unsqueeze(0), xt], dim=-1)  # [1, C, 3+T]
        out = F.conv1d(ctx, w.float(), bias=None, padding=0, groups=C)[0].transpose(0, 1)  # [T, C]
        new_state = ctx[0, :, -(K - 1):].contiguous()
    else:
        out = F.conv1d(xt, w.float(), bias=None, padding=K - 1, groups=C)[0, :, :T].transpose(0, 1)
        if T >= K - 1:
            new_state = xt[0, :, -(K - 1):].contiguous()
        else:
            pad = torch.zeros(C, (K - 1) - T, dtype=torch.float32, device=x.device)
            new_state = torch.cat([pad, xt[0]], dim=-1).contiguous()
    out = (out + res) / math.sqrt(K + 1)
    return out.to(dt), new_state


def dynamic_short_conv1d(
    x: torch.Tensor,
    dyn_in: Optional[torch.Tensor],
    static_w: torch.Tensor,
    weight_proj: Optional[torch.Tensor],
    n_kv: int,
    head_dim: int,
    conv_state: Optional[torch.Tensor] = None,
    dyn_w_override: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dynamic causal short conv (kernel=4) used for global layer K and V.
    x: [T, C], dyn_in: [T, D] (or None if dyn_w_override [T, n_kv*K] is provided),
    static_w: [4, C], weight_proj: [n_kv*4, D].
    Returns (out [T, C] in x.dtype, new_conv_state [C, 3] fp32).
    """
    dt = x.dtype
    T, C = x.shape
    K = static_w.shape[0]
    res = x.float()
    if dyn_w_override is not None:
        dyn_w = dyn_w_override.float().view(T, n_kv, 1, K)
    else:
        dyn_w = F.linear(dyn_in, weight_proj).float().view(T, n_kv, 1, K)
    w = static_w.float().T.view(1, n_kv, head_dim, K) + dyn_w  # [T, H_kv, d, K]

    xt = res.transpose(0, 1)  # [C, T]
    if conv_state is not None:
        ctx = torch.cat([conv_state.float(), xt], dim=-1)  # [C, 3+T]
    else:
        ctx = F.pad(xt, (K - 1, 0))  # [C, 3+T]
    new_state = ctx[:, -(K - 1):].contiguous()

    # windows: [C, T, K] -> flip last dim so lag=0 is current token, lag=3 is t-3
    win = ctx.unfold(-1, K, 1).flip(-1)  # [C, T, K]
    win = win.transpose(0, 1).reshape(T, n_kv, head_dim, K)
    out = (win * w).sum(-1).reshape(T, C)
    out = (out + res) / math.sqrt(2 * K + 1)
    return out.to(dt), new_state


def tiled_inkling_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_s: torch.Tensor,
    rel_proj: torch.Tensor,
    sinks: torch.Tensor,
    q_pos: torch.Tensor,
    k_pos: torch.Tensor,
    scale: float,
    sliding_window: Optional[int],
    rel_extent: int,
    q_chunk: int = 128,
) -> torch.Tensor:
    """Memory-efficient exact Inkling attention matching modeling_inkling2_loop.eager_attention_forward.
    Computes rel_logits inside each q_chunk and performs in-place sink-aware softmax (zero 3GB rel_logits
    tensor, zero torch.cat copy — fits 32K-64K comfortably inside 32 GiB VRAM!).

    q: [Hq, Tq, d], k: [Hkv, Tk, d], v: [Hkv, Tk, d],
    rel_s: [Tq, Hq, d_rel] fp32, rel_proj: [d_rel, 1024], sinks: [Hq, Tq, 1],
    q_pos: [Tq], k_pos: [Tk].
    Returns [Tq, Hq * d] in q.dtype.
    """
    Hq, Tq, d = q.shape
    Hkv, Tk, _ = k.shape
    n_rep = Hq // Hkv
    dt = q.dtype
    dev = q.device

    k_exp = k[:, None, :, :].expand(Hkv, n_rep, Tk, d).reshape(Hq, Tk, d)
    v_exp = v[:, None, :, :].expand(Hkv, n_rep, Tk, d).reshape(Hq, Tk, d)
    rel_proj_f = rel_proj.float()

    out = torch.empty((Hq, Tq, d), dtype=dt, device=dev)
    k_pos_min = int(k_pos[0].item())
    k_pos_contiguous = (Tk == 1) or (int(k_pos[-1].item()) - k_pos_min == Tk - 1)
    # Use larger chunk on SWA (tiny Ck <= 1535) and smaller chunk on long Global (Ck up to 64K)
    eff_chunk = 512 if (sliding_window is not None or Tk <= 4096) else q_chunk

    for qs in range(0, Tq, eff_chunk):
        qe = min(Tq, qs + eff_chunk)
        qc = q[:, qs:qe, :]          # [Hq, Cq, d]
        qp = q_pos[qs:qe]            # [Cq]
        sk = sinks[:, qs:qe, :].float()  # [Hq, Cq, 1]
        # Compute rel_logits ONLY for this small chunk: [Cq, Hq, 16] @ [16, 1024] -> [Hq, Cq, 1024] (~12 MiB)
        rl = torch.matmul(rel_s[qs:qe].float(), rel_proj_f).transpose(0, 1)  # [Hq, Cq, 1024]

        q_min = int(qp[0].item())
        q_max = int(qp[-1].item())
        if k_pos_contiguous:
            k_end = min(Tk, max(0, q_max - k_pos_min + 1))
            if sliding_window is not None:
                k_start = max(0, q_min - sliding_window + 1 - k_pos_min)
            else:
                k_start = 0
        else:
            k_start, k_end = 0, Tk

        kc = k_exp[:, k_start:k_end, :]
        vc = v_exp[:, k_start:k_end, :]
        kp = k_pos[k_start:k_end]
        Ck = k_end - k_start

        if Ck == 0:
            out[:, qs:qe, :] = 0
            continue

        # scores: [Hq, Cq, Ck] fp32
        scores = torch.matmul(qc, kc.transpose(-1, -2)).float()
        scores.mul_(scale)

        dist = qp[:, None] - kp[None, :]  # [Cq, Ck]

        if k_pos_contiguous and sliding_window is None and Ck > rel_extent + (qe - qs) + 8:
            r_start = max(0, q_min - (rel_extent - 1) - (k_pos_min + k_start))
            r_dist = dist[:, r_start:]
            r_valid = (r_dist >= 0) & (r_dist < rel_extent)
            r_idx = r_dist.clamp(0, rel_extent - 1).unsqueeze(0).expand(Hq, -1, -1)
            r_bias = rl.gather(-1, r_idx)
            r_bias.masked_fill_(~r_valid.unsqueeze(0), 0.0)
            scores[:, :, r_start:].add_(r_bias)
            del r_bias, r_idx, r_valid
        else:
            r_valid = (dist >= 0) & (dist < rel_extent)
            r_idx = dist.clamp(0, rel_extent - 1).unsqueeze(0).expand(Hq, -1, -1)
            r_bias = rl.gather(-1, r_idx)
            r_bias.masked_fill_(~r_valid.unsqueeze(0), 0.0)
            scores.add_(r_bias)
            del r_bias, r_idx, r_valid
        del rl

        if sliding_window is not None:
            mask = (dist < 0) | (dist >= sliding_window)
        else:
            mask = dist < 0
        scores.masked_fill_(mask.unsqueeze(0), float("-inf"))
        del mask, dist

        # Exact in-place sink-aware softmax in fp32 (zero torch.cat copy!)
        m = torch.maximum(scores.max(dim=-1, keepdim=True).values, sk)  # [Hq, Cq, 1]
        scores.sub_(m)
        scores.exp_()
        denom = scores.sum(dim=-1, keepdim=True) + torch.exp(sk - m)
        scores.div_(denom)
        out[:, qs:qe, :] = torch.matmul(scores.to(dt), vc)
        del scores, m, denom

    return out.transpose(0, 1).reshape(Tq, Hq * d).contiguous()


@dataclass
class VisitCache:
    """Holds KV cache and 4 conv states (k_sconv, v_sconv, post_attn_sconv, post_mlp_sconv) for one logical visit."""
    is_sliding: bool
    sliding_window: Optional[int]
    k: Optional[torch.Tensor] = None       # [Hkv, Tk, d]
    v: Optional[torch.Tensor] = None       # [Hkv, Tk, d]
    pos: Optional[torch.Tensor] = None     # [Tk]
    conv_k: Optional[torch.Tensor] = None  # [1024, 3] fp32
    conv_v: Optional[torch.Tensor] = None  # [1024, 3] fp32
    conv_a: Optional[torch.Tensor] = None  # [2304, 3] fp32
    conv_m: Optional[torch.Tensor] = None  # [2304, 3] fp32

    def update_kv(self, k_new: torch.Tensor, v_new: torch.Tensor, pos_new: torch.Tensor):
        if self.k is None:
            k_all, v_all, p_all = k_new, v_new, pos_new
        else:
            k_all = torch.cat([self.k, k_new], dim=1)
            v_all = torch.cat([self.v, v_new], dim=1)
            p_all = torch.cat([self.pos, pos_new], dim=0)
        if self.is_sliding and self.sliding_window is not None and k_all.shape[1] > self.sliding_window:
            # Keep only the most recent sliding_window tokens in cache, but return all needed for current chunk
            self.k = k_all[:, -self.sliding_window:].contiguous()
            self.v = v_all[:, -self.sliding_window:].contiguous()
            self.pos = p_all[-self.sliding_window:].contiguous()
        else:
            self.k, self.v, self.pos = k_all, v_all, p_all
        return k_all, v_all, p_all


class Inkling2LoopEngine:
    """Standalone PyTorch Inkling-2-Mini text runner with compressed NVFP4/MXFP8 MoE experts."""

    def __init__(self, path: str = INKLING_SNAP, device: torch.device = torch.device("cpu"), dtype=torch.bfloat16):
        self.path = Path(path)
        self.device = device
        self.dtype = dtype

        with open(self.path / "config.json") as f:
            full_cfg = json.load(f)
        self.cfg = full_cfg["text_config"]

        self.hidden = self.cfg["hidden_size"]                  # 2304
        self.n_phys = self.cfg["num_hidden_layers"]            # 24
        self.n_heads = self.cfg["num_attention_heads"]         # 24
        self.n_kv = self.cfg["num_key_value_heads"]            # 8
        self.head_dim = self.cfg["head_dim"]                   # 128
        self.d_rel = self.cfg["d_rel"]                         # 16
        self.rel_extent = self.cfg["rel_extent"]               # 1024
        self.swa_window = self.cfg["sliding_window_size"]      # 1024
        self.conv_k = self.cfg["sconv_kernel_size"]            # 4
        self.eps = self.cfg["rms_norm_eps"]                    # 1e-6
        self.qk_clip = float(self.cfg["qk_l2_clip_threshold"]) # 22.627416997969522
        self.rel_clip = float(self.cfg["rel_l2_clip_threshold"])  # 8.0
        self.log_floor = int(self.cfg["log_scaling_n_floor"])  # 8192
        self.log_alpha = float(self.cfg["log_scaling_alpha"])  # 0.1
        self.n_block = int(self.cfg["n_layers_per_attn_res_block"])  # 6
        self.n_experts = int(self.cfg["n_routed_experts"])     # 128
        self.top_k = int(self.cfg["num_experts_per_tok"])      # 8
        self.inter = int(self.cfg["intermediate_size"])        # 1152
        self.gate_cap = float(self.cfg["mlp_gate_softcap"])    # 4.0
        self.up_cap = float(self.cfg["mlp_up_softcap"])        # 25.0
        self.route_scale = float(self.cfg["route_scale"])      # 8.0
        self.logit_cap = float(self.cfg["final_logit_softcapping"])  # 30.0
        self.unpadded_vocab = int(self.cfg["unpadded_vocab_size"])   # 200058
        self.scale = self.head_dim ** -0.5

        lc = self.cfg["loop_config"]
        self.loop_start = int(lc["core_start"])                # 6
        self.loop_end = int(lc["core_end"])                    # 18
        self.loop_passes = int(lc["num_passes"])               # 3
        self.n_loop_layers = self.loop_end - self.loop_start   # 12
        self.n_visits = self.n_phys + (self.loop_passes - 1) * self.n_loop_layers  # 48

        local_set = set(self.cfg["local_layer_ids"])
        self.phys_is_sliding = [i in local_set for i in range(self.n_phys)]

        # Logical visit schedule: list of (visit_idx, phys_idx, pass_idx)
        # pass_idx: -1 for prelude, 0/1/2 for loop passes, 3 for epilogue
        self.schedule: List[Tuple[int, int, int]] = []
        v = 0
        for p in range(self.loop_start):
            self.schedule.append((v, p, -1)); v += 1
        for lp in range(self.loop_passes):
            for p in range(self.loop_start, self.loop_end):
                self.schedule.append((v, p, lp)); v += 1
        for p in range(self.loop_end, self.n_phys):
            self.schedule.append((v, p, self.loop_passes)); v += 1
        assert len(self.schedule) == self.n_visits

        self.global_visits = [v for (v, p, _) in self.schedule if not self.phys_is_sliding[p]]
        # global_visits == [5, 11, 17, 23, 29, 35, 41, 47]

        # Build hardware-independent LUTs on target device
        self.fp8_lut = build_fp8_e4m3_lut(device)
        self.nvfp4_lut = build_nvfp4_byte_lut(device)
        self.ue8m0_lut = build_ue8m0_lut(device)

        self._load_weights()

    def _load_weights(self):
        sf_path = self.path / "model-00001-of-00001.safetensors"
        dev = self.device
        dt = self.dtype

        # Load on CPU first for any uint8-reinterpretation of F8_E4M3 tensors so XPU never touches raw FP8 dtype
        with safe_open(str(sf_path), framework="pt", device="cpu") as f:
            get_bf = lambda k: f.get_tensor(k).to(device=dev, dtype=dt)
            get_f32 = lambda k: f.get_tensor(k).to(device=dev, dtype=torch.float32)
            get_u8 = lambda k: f.get_tensor(k).view(torch.uint8).to(device=dev)

            self.embed_w = get_bf("model.llm.embed.weight")
            self.embed_norm_w = get_bf("model.llm.embed_norm.weight")
            self.final_norm_w = get_bf("model.llm.norm.weight")
            self.final_query = get_f32("model.llm.attn_res.output_query")
            self.lm_head_w = f.get_tensor("model.llm.unembed.weight")[:self.unpadded_vocab].to(device=dev, dtype=dt).contiguous()

            # Cross-pass message queries: merge [24, D] + [24, D] -> [12, 4, D] ([q, k, v, mlp])
            q_qm = f.get_tensor("model.llm.middle_cycle_cross_pass_queries").float().unflatten(0, (-1, 2))
            q_kv = f.get_tensor("model.llm.middle_cycle_cross_pass_kv_queries").float().unflatten(0, (-1, 2))
            self.msg_queries = torch.cat([q_qm[:, :1], q_kv, q_qm[:, 1:]], dim=1).to(dev).contiguous()

            self.W: List[Dict] = []
            for i in range(self.n_phys):
                p = f"model.llm.layers.{i}."
                is_sl = self.phys_is_sliding[i]
                is_lp = self.loop_start <= i < self.loop_end

                w: Dict = dict(
                    is_sliding=is_sl,
                    is_loop=is_lp,
                    is_boundary=(i % self.n_block == 0),
                    attn_query=get_f32(f"model.llm.attn_res.attn_queries.{i - 1}") if i > 0 else None,
                    mlp_query=get_f32(f"model.llm.attn_res.mlp_queries.{i}"),
                    wq=get_bf(p + "attn.wq_du.weight"),
                    wk=get_bf(p + "attn.wk_dv.weight"),
                    wv=get_bf(p + "attn.wv_dv.weight"),
                    wo=get_bf(p + "attn.wo_ud.weight"),
                    gate_attn=get_bf(p + "attn.gate_attn.weight"),
                    sink_proj=get_bf(p + "attn.attn_sink_proj.weight"),
                    wr=get_bf(p + "attn.wr_du.weight"),
                    rel_proj=get_bf(p + "attn.rel_logits_proj.proj"),
                    q_scale=get_f32(p + "attn.q_l2_clip.scale"),
                    rel_scale=get_f32(p + "attn.rel_l2_clip.scale"),
                    attn_sconv=get_f32(p + "attn_sconv.weight"),
                    mlp_sconv=get_f32(p + "mlp_sconv.weight"),
                    mlp_norm=get_bf(p + "mlp_norm.weight"),
                    router_w=get_f32(p + "mlp.gate.weight"),
                    router_b=get_f32(p + "mlp.gate.bias"),
                )

                if is_sl:
                    w["attn_norm"] = get_bf(p + "attn_norm.weight")
                    w["k_sconv"] = get_f32(p + "attn.k_sconv.weight")
                    w["v_sconv"] = get_f32(p + "attn.v_sconv.weight")
                else:
                    w["q_norm"] = get_bf(p + "q_input_norm.weight")
                    w["k_norm"] = get_bf(p + "k_input_norm.weight")
                    w["v_norm"] = get_bf(p + "v_input_norm.weight")
                    w["k_sconv_static"] = get_f32(p + "attn.k_sconv.static_w")
                    w["k_sconv_proj"] = get_bf(p + "attn.k_sconv.weight_proj")
                    w["v_sconv_static"] = get_f32(p + "attn.v_sconv.static_w")
                    w["v_sconv_proj"] = get_bf(p + "attn.v_sconv.weight_proj")

                if is_lp:
                    for key_src, key_dst in [("attn", "q_ctrl"), ("k", "k_ctrl"), ("v", "v_ctrl"), ("mlp", "m_ctrl")]:
                        w[key_dst] = (
                            get_bf(p + f"controllers.{key_src}.down_weight"),
                            get_f32(p + f"controllers.{key_src}.forget_weight"),
                            get_f32(p + f"controllers.{key_src}.gain_weight"),
                        )

                # MoE expert weights: NVFP4 (if amax exists) or MXFP8
                has_amax = (p + "mlp.experts.w13_weight_amax") in f.keys()
                w["moe_quant"] = "nvfp4" if has_amax else "mxfp8"
                w["w13_q"] = get_u8(p + "mlp.experts.w13_weight")
                w["w13_s"] = get_u8(p + "mlp.experts.w13_weight_scale")
                w["w2_q"] = get_u8(p + "mlp.experts.w2_weight")
                w["w2_s"] = get_u8(p + "mlp.experts.w2_weight_scale")
                if has_amax:
                    w["w13_ef"] = (
                        f.get_tensor(p + "mlp.experts.w13_weight_amax").float()
                        / f.get_tensor(p + "mlp.experts.w13_weight_outer_scale_denominator").float()
                    ).to(dev)
                    w["w2_ef"] = (
                        f.get_tensor(p + "mlp.experts.w2_weight_amax").float()
                        / f.get_tensor(p + "mlp.experts.w2_weight_outer_scale_denominator").float()
                    ).to(dev)
                self.W.append(w)

    def _dequant_expert_mat(self, q_u8: torch.Tensor, s_u8: torch.Tensor, ef: Optional[torch.Tensor], quant: str) -> torch.Tensor:
        """Dequantize a slice [K_e, rows, cols_packed] -> [K_e, rows, cols] in self.dtype."""
        if quant == "nvfp4":
            # q_u8: [K, R, C/2] uint8 -> [K, R, C/2, 2] -> [K, R, C/16, 16]
            bs = self.fp8_lut[s_u8.long()]  # [K, R, C/16] fp32
            vals = self.nvfp4_lut[q_u8.long()].reshape(*bs.shape, 16) * bs.unsqueeze(-1)
            vals = vals * ef[:, None, None, None]
            return vals.reshape(q_u8.shape[0], q_u8.shape[1], q_u8.shape[2] * 2).to(self.dtype)
        else:
            # MXFP8: q_u8 is float8_e4m3fn stored as uint8, s_u8 is ue8m0 (block 32 along cols)
            bs = self.ue8m0_lut[s_u8.long()]  # [K, R, C/32] fp32
            vals = self.fp8_lut[q_u8.long()].reshape(*bs.shape, 32) * bs.unsqueeze(-1)
            return vals.reshape(q_u8.shape[0], q_u8.shape[1], q_u8.shape[2]).to(self.dtype)

    def _run_moe(self, phys_idx: int, x: torch.Tensor, expert_chunk: int = 16) -> torch.Tensor:
        """Exact top-8-of-128 MoE with on-the-fly chunked NVFP4/MXFP8 dequantization.
        x: [T, D] -> out [T, D] in x.dtype.
        """
        w = self.W[phys_idx]
        T, D = x.shape
        # Router in fp32 (matches Inkling2LoopTopKRouter)
        logits = F.linear(x.float(), w["router_w"])
        scores = torch.sigmoid(logits)
        topk_idx = torch.topk(scores + w["router_b"], self.top_k, dim=-1, sorted=True).indices  # [T, 8]
        topk_w = scores.gather(1, topk_idx)
        topk_w = (topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)) * self.route_scale  # [T, 8] fp32

        # Sort assignments by expert id for fast contiguous gather + low peak VRAM
        flat_e = topk_idx.reshape(-1)  # [T*8]
        flat_t = torch.arange(T, device=x.device).unsqueeze(1).expand(T, self.top_k).reshape(-1)
        flat_w = topk_w.reshape(-1)

        order = torch.argsort(flat_e, stable=True)
        e_sorted = flat_e[order]
        t_sorted = flat_t[order]
        w_sorted = flat_w[order]

        unique_e, counts = torch.unique_consecutive(e_sorted, return_counts=True)
        unique_e_cpu = unique_e.tolist()
        counts_cpu = counts.tolist()
        offsets = [0]
        for c in counts_cpu:
            offsets.append(offsets[-1] + c)

        out = torch.zeros((T, D), dtype=torch.float32, device=x.device)
        quant = w["moe_quant"]
        n_hit = len(unique_e_cpu)

        w_dev = w["w13_q"].device
        for cs in range(0, n_hit, expert_chunk):
            ce = min(n_hit, cs + expert_chunk)
            e_ids = unique_e[cs:ce]
            e_w = e_ids.to(w_dev) if w_dev != e_ids.device else e_ids
            w13 = self._dequant_expert_mat(
                w["w13_q"][e_w].to(x.device, non_blocking=True),
                w["w13_s"][e_w].to(x.device, non_blocking=True),
                w["w13_ef"][e_ids] if quant == "nvfp4" else None,
                quant,
            )  # [Ke, 2304, 2304], interleaved [g0, u0, g1, u1, ...]
            w2 = self._dequant_expert_mat(
                w["w2_q"][e_w].to(x.device, non_blocking=True),
                w["w2_s"][e_w].to(x.device, non_blocking=True),
                w["w2_ef"][e_ids] if quant == "nvfp4" else None,
                quant,
            )  # [Ke, 2304, 1152]

            for j in range(ce - cs):
                lo, hi = offsets[cs + j], offsets[cs + j + 1]
                t_idx = t_sorted[lo:hi]
                wt = w_sorted[lo:hi].unsqueeze(-1)
                xt = x[t_idx]  # [n_tok, D]
                # Deinterleave gate (even rows) and up (odd rows)
                gu = F.linear(xt, w13[j])  # [n_tok, 2304]
                gate = gu[:, 0::2].float()
                up = gu[:, 1::2].float()
                act = (
                    (torch.tanh(gate / self.gate_cap) * self.gate_cap)
                    * torch.sigmoid(gate)
                    * (torch.tanh(up / self.up_cap) * self.up_cap)
                ).to(self.dtype)
                y = F.linear(act, w2[j]).float() * wt
                # Every token appears at most once per expert -> direct indexed add avoids XPU atomic nondeterminism
                out[t_idx] = out[t_idx] + y

        return out.to(x.dtype)

    def project_global_kv_from_inputs(
        self,
        phys_idx: int,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        conv_k: Optional[torch.Tensor] = None,
        conv_v: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run exact global K/V projections + dynamic 4-tap sconv + L2Clip / v_norm.
        k_in, v_in: [T, D] (already norm'd input to self_attn, i.e., after k_input_norm / v_input_norm).
        Returns (k_post [Hkv, T, d], v_post [Hkv, T, d], k_pre [T, 1024], v_pre [T, 1024], new_ck, new_cv).
        """
        w = self.W[phys_idx]
        k_lin = F.linear(k_in, w["wk"])
        k_pre, new_ck = dynamic_short_conv1d(
            k_lin, k_in, w["k_sconv_static"], w["k_sconv_proj"], self.n_kv, self.head_dim, conv_state=conv_k
        )
        v_lin = F.linear(v_in, w["wv"])
        v_pre, new_cv = dynamic_short_conv1d(
            v_lin, v_in, w["v_sconv_static"], w["v_sconv_proj"], self.n_kv, self.head_dim, conv_state=conv_v
        )
        k_post = l2_clip(k_pre.view(-1, self.n_kv, self.head_dim), self.qk_clip).transpose(0, 1).contiguous()
        v_post = unweighted_rms_norm(v_pre.view(-1, self.n_kv, self.head_dim), self.eps).transpose(0, 1).contiguous()
        return k_post, v_post, k_pre, v_pre, new_ck, new_cv

    def project_global_kv_from_lin(
        self,
        phys_idx: int,
        k_lin: torch.Tensor,
        k_dyn_w: torch.Tensor,
        v_lin: torch.Tensor,
        v_dyn_w: torch.Tensor,
        conv_k: Optional[torch.Tensor] = None,
        conv_v: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run exact dynamic 4-tap sconv + L2Clip / v_norm from pre-conv linear outputs (k_lin, k_dyn_w, v_lin, v_dyn_w)."""
        w = self.W[phys_idx]
        k_pre, new_ck = dynamic_short_conv1d(
            k_lin, None, w["k_sconv_static"], None, self.n_kv, self.head_dim, conv_state=conv_k, dyn_w_override=k_dyn_w
        )
        v_pre, new_cv = dynamic_short_conv1d(
            v_lin, None, w["v_sconv_static"], None, self.n_kv, self.head_dim, conv_state=conv_v, dyn_w_override=v_dyn_w
        )
        k_post = l2_clip(k_pre.view(-1, self.n_kv, self.head_dim), self.qk_clip).transpose(0, 1).contiguous()
        v_post = unweighted_rms_norm(v_pre.view(-1, self.n_kv, self.head_dim), self.eps).transpose(0, 1).contiguous()
        return k_post, v_post, new_ck, new_cv

    def zero_ar_msg_kv_inputs(
        self,
        split_visit: int,
        target_visit: int,
        phys_idx: int,
        bs_split: torch.Tensor,
        h_split: torch.Tensor,
        prev_bs: Optional[torch.Tensor] = None,
        prev_h: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Zero-weight (0 MiB) AttnRes + exact cross-pass MessageGate K/V input approximation for any skipped global visit.
        Works across all 5 clean AttnRes block boundaries: split_visit in (18, 24, 30, 36, 42).
        """
        w = self.W[phys_idx]
        if split_visit in (18, 30, 42):
            h0, h6, h12 = bs_split[:, 0, :], bs_split[:, 1, :], bs_split[:, 2, :]
            h_end = h_split
            msg_bs = bs_split[:, 2:3, :]
            msg_h = h_split
        elif split_visit in (24, 36):
            h0, h6 = bs_split[:, 0, :], bs_split[:, 1, :]
            h12 = h_split
            h_end = prev_h
            # Same-pass target (v=29 for s=24, v=41 for s=36) uses exact prev_bs/prev_h; later passes use fresh [h12] + h_end
            if (split_visit == 24 and target_visit == 29) or (split_visit == 36 and target_visit == 41):
                msg_bs, msg_h = prev_bs, prev_h
            else:
                msg_bs, msg_h = h12.unsqueeze(1), h_end
        else:
            raise ValueError(f"Unsupported split_visit={split_visit}")

        if phys_idx == 11:
            bs_in = torch.stack([h0, h6], dim=1)
            qkv = block_attn_res(w["attn_query"], bs_in, h12, self.eps)
            msgs = block_attn_res(self.msg_queries[5], msg_bs, msg_h, self.eps)
            k_raw = message_gate(qkv[:, 1, :], msgs[:, 1, :], *w["k_ctrl"], self.eps)
            v_raw = message_gate(qkv[:, 2, :], msgs[:, 2, :], *w["v_ctrl"], self.eps)
        elif phys_idx == 17:
            bs_in = torch.stack([h0, h6, h12], dim=1)
            qkv = block_attn_res(w["attn_query"], bs_in, h_end, self.eps)
            msgs = block_attn_res(self.msg_queries[11], msg_bs, msg_h, self.eps)
            k_raw = message_gate(qkv[:, 1, :], msgs[:, 1, :], *w["k_ctrl"], self.eps)
            v_raw = message_gate(qkv[:, 2, :], msgs[:, 2, :], *w["v_ctrl"], self.eps)
        elif phys_idx == 23:
            bs_in = torch.stack([h0, h6, h12], dim=1)
            qkv = block_attn_res(w["attn_query"], bs_in, h_end, self.eps)
            k_raw, v_raw = qkv[:, 1, :], qkv[:, 2, :]
        else:
            raise ValueError(f"Expected global phys_idx in (11, 17, 23), got {phys_idx}")

        k_in = weighted_rms_norm(k_raw, w["k_norm"], self.eps).to(self.dtype)
        v_in = weighted_rms_norm(v_raw, w["v_norm"], self.eps).to(self.dtype)
        return k_in, v_in

    def layer_forward(
        self,
        visit_idx: int,
        phys_idx: int,
        h: torch.Tensor,
        block_states: torch.Tensor,
        pos: torch.Tensor,
        messages: Optional[torch.Tensor] = None,
        vcache: Optional[VisitCache] = None,
        prefix_kv: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        kv_hook: Optional[Callable] = None,
        q_chunk: int = 128,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run one logical decoder layer visit.
        Returns (new_h [T, D], new_block_states [T, B', D]).
        """
        w = self.W[phys_idx]
        dt = h.dtype
        T = h.shape[0]
        block_residual = h
        is_sl = w["is_sliding"]

        # 1. Attention input via BlockAttentionResidual + optional cross-pass MessageGate + Input RMSNorm
        if is_sl:
            h_in = h if w["attn_query"] is None else block_attn_res(w["attn_query"], block_states, h, self.eps)
            if messages is None:
                q_h = k_h = v_h = weighted_rms_norm(h_in, w["attn_norm"], self.eps).to(dt)
            else:
                q_m, k_m, v_m, mlp_m = messages.unbind(-2)
                q_h = weighted_rms_norm(message_gate(h_in, q_m, *w["q_ctrl"], self.eps), w["attn_norm"], self.eps).to(dt)
                k_h = weighted_rms_norm(message_gate(h_in, k_m, *w["k_ctrl"], self.eps), w["attn_norm"], self.eps).to(dt)
                v_h = weighted_rms_norm(message_gate(h_in, v_m, *w["v_ctrl"], self.eps), w["attn_norm"], self.eps).to(dt)
        else:
            if w["attn_query"] is None:
                q_in = k_in = v_in = h
            else:
                qkv_in = block_attn_res(w["attn_query"], block_states, h, self.eps)  # [T, 3, D]
                q_in, k_in, v_in = qkv_in[:, 0, :], qkv_in[:, 1, :], qkv_in[:, 2, :]
            if messages is not None:
                q_m, k_m, v_m, mlp_m = messages.unbind(-2)
                q_in = message_gate(q_in, q_m, *w["q_ctrl"], self.eps)
                k_in = message_gate(k_in, k_m, *w["k_ctrl"], self.eps)
                v_in = message_gate(v_in, v_m, *w["v_ctrl"], self.eps)
            q_h = weighted_rms_norm(q_in, w["q_norm"], self.eps).to(dt)
            k_h = weighted_rms_norm(k_in, w["k_norm"], self.eps).to(dt)
            v_h = weighted_rms_norm(v_in, w["v_norm"], self.eps).to(dt)

        # 2. Q projection (+ ScaledL2Clip + optional LogScale on full layers)
        q = F.linear(q_h, w["wq"]).view(T, self.n_heads, self.head_dim)
        q = l2_clip(q.float() * w["q_scale"].unsqueeze(0), self.qk_clip)
        if not is_sl:
            tau = log_scale_factor(pos, self.log_floor, self.log_alpha)
            q = (q.float() * tau[:, None, None]).to(dt)
        else:
            q = q.to(dt)
        q = q.transpose(0, 1).contiguous()  # [Hq, T, d]

        # 3. K, V projections + short conv + L2Clip / v_norm
        ck_in = vcache.conv_k if vcache is not None else None
        cv_in = vcache.conv_v if vcache is not None else None
        if is_sl:
            k_pre, new_ck = short_conv1d(F.linear(k_h, w["wk"]), w["k_sconv"], conv_state=ck_in)
            v_pre, new_cv = short_conv1d(F.linear(v_h, w["wv"]), w["v_sconv"], conv_state=cv_in)
            k = l2_clip(k_pre.view(T, self.n_kv, self.head_dim), self.qk_clip).transpose(0, 1).contiguous()
            v = unweighted_rms_norm(v_pre.view(T, self.n_kv, self.head_dim), self.eps).transpose(0, 1).contiguous()
        else:
            k, v, k_pre, v_pre, new_ck, new_cv = self.project_global_kv_from_inputs(phys_idx, k_h, v_h, ck_in, cv_in)
            if kv_hook is not None:
                kv_hook(visit_idx, phys_idx, dict(k_in=k_h, v_in=v_h, k_pre=k_pre, v_pre=v_pre, k=k, v=v))

        # 4. Update cache / prepend projected prefix KV
        if vcache is not None:
            vcache.conv_k, vcache.conv_v = new_ck, new_cv
            if prefix_kv is not None:
                # Prefill-skip mode: combine projected prefix KV + exact tail KV in cache
                pk, pv, pp = prefix_kv
                k_all = torch.cat([pk, k], dim=1)
                v_all = torch.cat([pv, v], dim=1)
                p_all = torch.cat([pp, pos], dim=0)
                vcache.k, vcache.v, vcache.pos = k_all, v_all, p_all
            else:
                k_all, v_all, p_all = vcache.update_kv(k, v, pos)
        else:
            if prefix_kv is not None:
                pk, pv, pp = prefix_kv
                k_all = torch.cat([pk, k], dim=1)
                v_all = torch.cat([pv, v], dim=1)
                p_all = torch.cat([pp, pos], dim=0)
            else:
                k_all, v_all, p_all = k, v, pos

        # 5. Relative position states & per-query sinks (rel_logits computed per q_chunk inside tiled_inkling_attention!)
        rel_s = F.linear(q_h, w["wr"]).view(T, self.n_heads, self.d_rel)
        rel_s = l2_clip(rel_s.float() * w["rel_scale"].unsqueeze(0), self.rel_clip)
        if not is_sl:
            rel_s = rel_s.float() * tau[:, None, None]
        sinks = F.linear(q_h, w["sink_proj"]).transpose(0, 1).unsqueeze(-1).contiguous()              # [Hq, T, 1]

        # 6. Exact tiled attention + gated output proj + post-attention short conv
        attn_out = tiled_inkling_attention(
            q, k_all, v_all, rel_s, w["rel_proj"], sinks, pos, p_all,
            scale=self.scale,
            sliding_window=self.swa_window if is_sl else None,
            rel_extent=self.swa_window if is_sl else self.rel_extent,
            q_chunk=q_chunk,
        )
        gate_o = torch.sigmoid(F.linear(q_h, w["gate_attn"]).float())
        attn_out = F.linear((attn_out.float() * gate_o).to(dt), w["wo"])
        ca_in = vcache.conv_a if vcache is not None else None
        attn_out, new_ca = short_conv1d(attn_out, w["attn_sconv"], conv_state=ca_in)
        if vcache is not None:
            vcache.conv_a = new_ca

        # 7. Residual / AttnRes block boundary update
        res = attn_out.float()
        if w["is_boundary"]:
            bs_next = torch.cat([block_states, block_residual.unsqueeze(-2)], dim=-2)
        else:
            bs_next = block_states
            res = block_residual.float() + res

        # 8. MLP input via BlockAttentionResidual + optional MessageGate + MoE + post-MLP short conv
        mlp_in = block_attn_res(w["mlp_query"], bs_next, res, self.eps)
        if messages is not None:
            mlp_in = message_gate(mlp_in, mlp_m, *w["m_ctrl"], self.eps)
        mlp_out = self._run_moe(phys_idx, weighted_rms_norm(mlp_in, w["mlp_norm"], self.eps).to(dt))
        cm_in = vcache.conv_m if vcache is not None else None
        mlp_out, new_cm = short_conv1d(mlp_out, w["mlp_sconv"], conv_state=cm_in)
        if vcache is not None:
            vcache.conv_m = new_cm

        new_h = (res + mlp_out.float()).to(dt)
        return new_h, bs_next

    def new_caches(self) -> List[VisitCache]:
        return [
            VisitCache(
                is_sliding=self.phys_is_sliding[p],
                sliding_window=self.swa_window if self.phys_is_sliding[p] else None,
            )
            for (_, p, _) in self.schedule
        ]

    def logits_from_final(self, block_states: torch.Tensor, h: torch.Tensor, keep_last: Optional[int] = None) -> torch.Tensor:
        if keep_last is not None:
            block_states = block_states[-keep_last:]
            h = h[-keep_last:]
        out = block_attn_res(self.final_query, block_states, h, self.eps)
        out = weighted_rms_norm(out, self.final_norm_w, self.eps).to(self.dtype)
        logits = F.linear(out, self.lm_head_w).float()
        return torch.tanh(logits / self.logit_cap) * self.logit_cap

    @torch.no_grad()
    def forward_exact(
        self,
        input_ids: torch.Tensor,
        caches: Optional[List[VisitCache]] = None,
        pos_offset: int = 0,
        keep_last: Optional[int] = None,
        visit_hook: Optional[Callable] = None,
        kv_hook: Optional[Callable] = None,
        q_chunk: int = 128,
    ) -> torch.Tensor:
        """Exact 48-visit forward pass (prefill or decode step). input_ids: [T] long on self.device."""
        T = input_ids.shape[0]
        pos = torch.arange(T, device=self.device, dtype=torch.long) + pos_offset
        h = weighted_rms_norm(F.embedding(input_ids, self.embed_w), self.embed_norm_w, self.eps).to(self.dtype)
        bs = h.new_zeros((T, 0, self.hidden))

        v = 0
        # Prelude (phys 0..5)
        for phys in range(self.loop_start):
            if visit_hook is not None:
                visit_hook(v, phys, -1, h, bs)
            vc = caches[v] if caches is not None else None
            h, bs = self.layer_forward(v, phys, h, bs, pos, messages=None, vcache=vc, kv_hook=kv_hook, q_chunk=q_chunk)
            v += 1

        pre_loop_h, pre_loop_bs = h, bs
        num_pre_blocks = pre_loop_bs.shape[-2]  # 1

        # Loop pass 0 (phys 6..17)
        for phys in range(self.loop_start, self.loop_end):
            if visit_hook is not None:
                visit_hook(v, phys, 0, h, bs)
            vc = caches[v] if caches is not None else None
            h, bs = self.layer_forward(v, phys, h, bs, pos, messages=None, vcache=vc, kv_hook=kv_hook, q_chunk=q_chunk)
            v += 1

        # Loop passes 1..2 (phys 6..17)
        for lp in range(1, self.loop_passes):
            prev_bs = bs[:, num_pre_blocks + 1:, :]
            prev_h = h
            h, bs = pre_loop_h, pre_loop_bs
            for k, phys in enumerate(range(self.loop_start, self.loop_end)):
                if visit_hook is not None:
                    visit_hook(v, phys, lp, h, bs, prev_h=prev_h, prev_bs=prev_bs)
                msgs = block_attn_res(self.msg_queries[k], prev_bs, prev_h, self.eps)  # [T, 4, D]
                vc = caches[v] if caches is not None else None
                h, bs = self.layer_forward(v, phys, h, bs, pos, messages=msgs, vcache=vc, kv_hook=kv_hook, q_chunk=q_chunk)
                v += 1

        # Epilogue (phys 18..23)
        for phys in range(self.loop_end, self.n_phys):
            if visit_hook is not None:
                visit_hook(v, phys, self.loop_passes, h, bs)
            vc = caches[v] if caches is not None else None
            h, bs = self.layer_forward(v, phys, h, bs, pos, messages=None, vcache=vc, kv_hook=kv_hook, q_chunk=q_chunk)
            v += 1

        return self.logits_from_final(bs, h, keep_last=keep_last)

    def compute_halo_widths(self, split_visit: int, max_halo: Optional[int] = None) -> List[int]:
        """Exact backward receptive-field cone r[v] for visits v = split_visit .. n_visits.
        Each layer has:
          - Sliding layer: k/v sconv (+3) + SWA (+1023) + post_attn sconv (+3) + post_mlp sconv (+3) = +1032
          - Global layer:  k/v dynamic sconv (+3) + post_attn sconv (+3) + post_mlp sconv (+3) = +9
        Note: if max_halo is given (capped halo), r[v] is clamped to max_halo (still shrinking cleanly toward 0
        at the top visits, or staying flat at max_halo for lower visits).
        """
        r = [0] * (self.n_visits + 1)
        for v in range(self.n_visits - 1, split_visit - 1, -1):
            _, phys, _ = self.schedule[v]
            conv_step = 3 * (self.conv_k - 1)  # k/v sconv + post_attn + post_mlp = 9
            swa_step = (self.swa_window - 1) if self.phys_is_sliding[phys] else 0
            val = r[v + 1] + conv_step + swa_step
            if max_halo is not None:
                val = min(val, max_halo)
            r[v] = val
        return r

    @torch.no_grad()
    def forward_prefill_skip(
        self,
        input_ids: torch.Tensor,
        split_visit: int,
        tail_tokens: int,
        prefix_kv_fn: Callable,
        max_halo: Optional[int] = 0,
        caches: Optional[List[VisitCache]] = None,
        keep_last: Optional[int] = None,
        q_chunk: int = 128,
    ) -> torch.Tensor:
        """Prefill-skip forward pass for Inkling-2-Mini.

        Supported clean AttnRes block-boundary splits:
          - split_visit = 18 (end of Pass 0       -> skips 30/48 = 62.5%, globals [23, 29, 35, 41, 47])
          - split_visit = 24 (mid Pass 1, post 23 -> skips 24/48 = 50.0%, globals [29, 35, 41, 47])
          - split_visit = 30 (end of Pass 1       -> skips 18/48 = 37.5%, globals [35, 41, 47])
          - split_visit = 36 (mid Pass 2, post 35 -> skips 12/48 = 25.0%, globals [41, 47])
          - split_visit = 42 (end of Pass 2       -> skips  6/48 = 12.5%, global  [47])

        prefix_kv_fn(visit_idx, phys_idx, cur_start, split_ctx) -> Optional[(k [Hkv, cur_start, d], v [Hkv, cur_start, d], pos [cur_start])]
        """
        assert split_visit in (18, 24, 30, 36, 42), f"Use clean block-boundary split in (18, 24, 30, 36, 42), got {split_visit}"
        N = input_ids.shape[0]
        if N <= tail_tokens:
            return self.forward_exact(input_ids, caches=caches, keep_last=keep_last, q_chunk=q_chunk)

        P = N - tail_tokens
        pos_full = torch.arange(N, device=self.device, dtype=torch.long)
        halo_r = self.compute_halo_widths(split_visit, max_halo=max_halo)

        # --- Phase 1: Exact prefix+tail through visits 0 .. split_visit - 1 ---
        h = weighted_rms_norm(F.embedding(input_ids, self.embed_w), self.embed_norm_w, self.eps).to(self.dtype)
        bs = h.new_zeros((N, 0, self.hidden))
        pass_global_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}

        def _cap_kv(v_idx, p_idx, d):
            pass_global_kv[v_idx] = (d["k"], d["v"])

        v = 0
        for phys in range(self.loop_start):
            vc = caches[v] if caches is not None else None
            h, bs = self.layer_forward(v, phys, h, bs, pos_full, vcache=vc, kv_hook=_cap_kv, q_chunk=q_chunk)
            v += 1

        pre_loop_h, pre_loop_bs = h, bs
        num_pre_blocks = pre_loop_bs.shape[-2]

        # Loop pass 0 (visits 6..17) always runs exact on all N tokens
        for phys in range(self.loop_start, self.loop_end):
            vc = caches[v] if caches is not None else None
            h, bs = self.layer_forward(v, phys, h, bs, pos_full, vcache=vc, kv_hook=_cap_kv, q_chunk=q_chunk)
            v += 1

        resume_lp, resume_k = 1, 0
        prev_bs_mid, prev_h_mid = None, None
        for lp in range(1, self.loop_passes):
            if v >= split_visit:
                break
            prev_bs = bs[:, num_pre_blocks + 1:, :]
            prev_h = h
            h, bs = pre_loop_h, pre_loop_bs
            for k, phys in enumerate(range(self.loop_start, self.loop_end)):
                msgs = block_attn_res(self.msg_queries[k], prev_bs, prev_h, self.eps)
                vc = caches[v] if caches is not None else None
                h, bs = self.layer_forward(v, phys, h, bs, pos_full, messages=msgs, vcache=vc, kv_hook=_cap_kv, q_chunk=q_chunk)
                v += 1
                if v == split_visit and k + 1 < self.n_loop_layers:
                    resume_lp, resume_k = lp, k + 1
                    prev_bs_mid, prev_h_mid = prev_bs, prev_h
                    break
            else:
                resume_lp, resume_k = lp + 1, 0

        assert v == split_visit

        # Save split context for prefix global-KV projection (offload prefix states to CPU to keep 32K/64K VRAM < 25 GiB)
        split_ctx = dict(
            h_split=h[:P].detach().cpu(),
            bs_split=bs[:P].detach().cpu(),
            prev_h=prev_h_mid[:P].detach().cpu() if prev_h_mid is not None else None,
            prev_bs=prev_bs_mid[:P].detach().cpu() if prev_bs_mid is not None else None,
            pre_loop_h=pre_loop_h[:P].detach().cpu(),
            pass_global_kv={k: (kv[0][:, :P, :].detach().cpu(), kv[1][:, :P, :].detach().cpu()) for k, kv in pass_global_kv.items()},
            pos_full=pos_full,
        )
        del pass_global_kv

        # --- Phase 2: Slice down to active halo + tail window [cur_start .. N-1] ---
        cur_start = max(0, P - halo_r[split_visit])
        h_act = h[cur_start:]
        bs_act = bs[cur_start:]
        pre_loop_h_act = pre_loop_h[cur_start:]
        pre_loop_bs_act = pre_loop_bs[cur_start:]

        start_lp = resume_lp
        if resume_k > 0:
            prev_bs = prev_bs_mid[cur_start:]
            prev_h = prev_h_mid[cur_start:]
            for k in range(resume_k, self.n_loop_layers):
                phys = self.loop_start + k
                msgs = block_attn_res(self.msg_queries[k], prev_bs, prev_h, self.eps)
                vc = caches[v] if caches is not None else None
                pkv = None
                if (not self.phys_is_sliding[phys]) and cur_start > 0:
                    pkv = prefix_kv_fn(v, phys, cur_start, split_ctx)
                h_act, bs_act = self.layer_forward(
                    v, phys, h_act, bs_act, pos_full[cur_start:],
                    messages=msgs, vcache=vc, prefix_kv=pkv, q_chunk=q_chunk,
                )
                next_start = max(0, P - halo_r[v + 1])
                drop = next_start - cur_start
                if drop > 0:
                    h_act = h_act[drop:]
                    bs_act = bs_act[drop:]
                    prev_h = prev_h[drop:]
                    prev_bs = prev_bs[drop:]
                    pre_loop_h_act = pre_loop_h_act[drop:]
                    pre_loop_bs_act = pre_loop_bs_act[drop:]
                    cur_start = next_start
                v += 1
            start_lp = resume_lp + 1

        # Remaining full loop passes (on shrinking active window)
        for lp in range(start_lp, self.loop_passes):
            prev_bs = bs_act[:, num_pre_blocks + 1:, :]
            prev_h = h_act
            h_act, bs_act = pre_loop_h_act, pre_loop_bs_act
            for k, phys in enumerate(range(self.loop_start, self.loop_end)):
                msgs = block_attn_res(self.msg_queries[k], prev_bs, prev_h, self.eps)
                vc = caches[v] if caches is not None else None
                pkv = None
                if (not self.phys_is_sliding[phys]) and cur_start > 0:
                    pkv = prefix_kv_fn(v, phys, cur_start, split_ctx)
                h_act, bs_act = self.layer_forward(
                    v, phys, h_act, bs_act, pos_full[cur_start:],
                    messages=msgs, vcache=vc, prefix_kv=pkv, q_chunk=q_chunk,
                )
                next_start = max(0, P - halo_r[v + 1])
                drop = next_start - cur_start
                if drop > 0:
                    h_act = h_act[drop:]
                    bs_act = bs_act[drop:]
                    prev_h = prev_h[drop:]
                    prev_bs = prev_bs[drop:]
                    pre_loop_h_act = pre_loop_h_act[drop:]
                    pre_loop_bs_act = pre_loop_bs_act[drop:]
                    cur_start = next_start
                v += 1

        # Epilogue (visits 42..47)
        for phys in range(self.loop_end, self.n_phys):
            vc = caches[v] if caches is not None else None
            pkv = None
            if (not self.phys_is_sliding[phys]) and cur_start > 0:
                pkv = prefix_kv_fn(v, phys, cur_start, split_ctx)
            h_act, bs_act = self.layer_forward(
                v, phys, h_act, bs_act, pos_full[cur_start:],
                messages=None, vcache=vc, prefix_kv=pkv, q_chunk=q_chunk,
            )
            next_start = max(0, P - halo_r[v + 1])
            drop = next_start - cur_start
            if drop > 0:
                h_act = h_act[drop:]
                bs_act = bs_act[drop:]
                cur_start = next_start
            v += 1

        return self.logits_from_final(bs_act, h_act, keep_last=keep_last)

    @torch.no_grad()
    def forward_exact_with_splits(
        self,
        input_ids: torch.Tensor,
        capture_splits: Tuple[int, ...] = (18, 24, 30, 36, 42),
        keep_last: Optional[int] = None,
        q_chunk: int = 128,
    ) -> Tuple[torch.Tensor, Dict[int, dict]]:
        """Run ONE exact 48-visit pass and save CPU-offloaded split_ctx dicts at every requested block-boundary split."""
        N = input_ids.shape[0]
        pos = torch.arange(N, device=self.device, dtype=torch.long)
        h = weighted_rms_norm(F.embedding(input_ids, self.embed_w), self.embed_norm_w, self.eps).to(self.dtype)
        bs = h.new_zeros((N, 0, self.hidden))
        gkv_cpu: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        ctxs: Dict[int, dict] = {}
        cap_set = set(capture_splits)

        def _cap(v_idx, p_idx, d):
            if v_idx in (11, 17, 23, 29, 35, 41):
                gkv_cpu[v_idx] = (d["k"].detach().cpu(), d["v"].detach().cpu())

        v = 0
        for phys in range(self.loop_start):
            h, bs = self.layer_forward(v, phys, h, bs, pos, kv_hook=_cap, q_chunk=q_chunk)
            v += 1

        pre_loop_h, pre_loop_bs = h, bs
        pre_loop_h_cpu = pre_loop_h.detach().cpu()
        pre_loop_bs_cpu = pre_loop_bs.detach().cpu()
        num_pre_blocks = pre_loop_bs.shape[-2]

        for phys in range(self.loop_start, self.loop_end):
            h, bs = self.layer_forward(v, phys, h, bs, pos, kv_hook=_cap, q_chunk=q_chunk)
            v += 1
        if 18 in cap_set:
            ctxs[18] = dict(
                h_split=h.detach().cpu(),
                bs_split=bs.detach().cpu(),
                prev_h=None,
                prev_bs=None,
                pre_loop_h=pre_loop_h_cpu,
                pre_loop_bs=pre_loop_bs_cpu,
                pass_global_kv={k: gkv_cpu[k] for k in (11, 17) if k in gkv_cpu},
                resume_lp=1,
                resume_k=0,
            )

        for lp in range(1, self.loop_passes):
            prev_bs = bs[:, num_pre_blocks + 1:, :]
            prev_h = h
            h, bs = pre_loop_h, pre_loop_bs
            for k, phys in enumerate(range(self.loop_start, self.loop_end)):
                msgs = block_attn_res(self.msg_queries[k], prev_bs, prev_h, self.eps)
                h, bs = self.layer_forward(v, phys, h, bs, pos, messages=msgs, kv_hook=_cap, q_chunk=q_chunk)
                v += 1
                if v in cap_set and k + 1 < self.n_loop_layers:
                    ctxs[v] = dict(
                        h_split=h.detach().cpu(),
                        bs_split=bs.detach().cpu(),
                        prev_h=prev_h.detach().cpu(),
                        prev_bs=prev_bs.detach().cpu(),
                        pre_loop_h=pre_loop_h_cpu,
                        pre_loop_bs=pre_loop_bs_cpu,
                        pass_global_kv=dict(gkv_cpu),
                        resume_lp=lp,
                        resume_k=k + 1,
                    )
            if v in cap_set:
                ctxs[v] = dict(
                    h_split=h.detach().cpu(),
                    bs_split=bs.detach().cpu(),
                    prev_h=None,
                    prev_bs=None,
                    pre_loop_h=pre_loop_h_cpu,
                    pre_loop_bs=pre_loop_bs_cpu,
                    pass_global_kv=dict(gkv_cpu),
                    resume_lp=lp + 1,
                    resume_k=0,
                )

        for phys in range(self.loop_end, self.n_phys):
            h, bs = self.layer_forward(v, phys, h, bs, pos, kv_hook=_cap, q_chunk=q_chunk)
            v += 1

        logits = self.logits_from_final(bs, h, keep_last=keep_last)
        return logits, ctxs

    @torch.no_grad()
    def forward_from_split_ctx(
        self,
        N: int,
        split_visit: int,
        tail_tokens: int,
        ctx_cpu: dict,
        prefix_kv_fn: Callable,
        max_halo: Optional[int] = 0,
        keep_last: Optional[int] = None,
        q_chunk: int = 128,
    ) -> torch.Tensor:
        """Exact Phase-2 continuation from a precomputed split_ctx (100% identical to forward_prefill_skip)."""
        assert split_visit in (18, 24, 30, 36, 42)
        P = N - tail_tokens
        pos_full = torch.arange(N, device=self.device, dtype=torch.long)
        halo_r = self.compute_halo_widths(split_visit, max_halo=max_halo)
        cur_start = max(0, P - halo_r[split_visit])

        h_act = ctx_cpu["h_split"][cur_start:].to(self.device)
        bs_act = ctx_cpu["bs_split"][cur_start:].to(self.device)
        pre_loop_h_act = ctx_cpu["pre_loop_h"][cur_start:].to(self.device)
        pre_loop_bs_act = ctx_cpu["pre_loop_bs"][cur_start:].to(self.device)
        num_pre_blocks = pre_loop_bs_act.shape[-2]

        # Keep full prefix [:P] on CPU to save ~5 GiB VRAM on 32K/64K docs; prefix_kv_fn moves only the active slice to device
        split_ctx = dict(
            h_split=ctx_cpu["h_split"][:P] if P > 0 else ctx_cpu["h_split"][:0],
            bs_split=ctx_cpu["bs_split"][:P] if P > 0 else ctx_cpu["bs_split"][:0],
            prev_h=ctx_cpu["prev_h"][:P] if (ctx_cpu.get("prev_h") is not None and P > 0) else None,
            prev_bs=ctx_cpu["prev_bs"][:P] if (ctx_cpu.get("prev_bs") is not None and P > 0) else None,
            pass_global_kv={
                k: (kv[0][:, :P, :], kv[1][:, :P, :])
                for k, kv in ctx_cpu["pass_global_kv"].items()
            } if P > 0 else {},
            pos_full=pos_full,
        )

        v = split_visit
        resume_lp = ctx_cpu.get("resume_lp", ctx_cpu.get("completed_passes"))
        resume_k = ctx_cpu.get("resume_k", 0)
        start_lp = resume_lp

        if resume_k > 0:
            prev_h = ctx_cpu["prev_h"][cur_start:].to(self.device)
            prev_bs = ctx_cpu["prev_bs"][cur_start:].to(self.device)
            for k in range(resume_k, self.n_loop_layers):
                phys = self.loop_start + k
                msgs = block_attn_res(self.msg_queries[k], prev_bs, prev_h, self.eps)
                pkv = None
                if (not self.phys_is_sliding[phys]) and cur_start > 0:
                    pkv = prefix_kv_fn(v, phys, cur_start, split_ctx)
                h_act, bs_act = self.layer_forward(
                    v, phys, h_act, bs_act, pos_full[cur_start:],
                    messages=msgs, prefix_kv=pkv, q_chunk=q_chunk,
                )
                next_start = max(0, P - halo_r[v + 1])
                drop = next_start - cur_start
                if drop > 0:
                    h_act = h_act[drop:]
                    bs_act = bs_act[drop:]
                    prev_h = prev_h[drop:]
                    prev_bs = prev_bs[drop:]
                    pre_loop_h_act = pre_loop_h_act[drop:]
                    pre_loop_bs_act = pre_loop_bs_act[drop:]
                    cur_start = next_start
                v += 1
            start_lp = resume_lp + 1

        for lp in range(start_lp, self.loop_passes):
            prev_bs = bs_act[:, num_pre_blocks + 1:, :]
            prev_h = h_act
            h_act, bs_act = pre_loop_h_act, pre_loop_bs_act
            for k, phys in enumerate(range(self.loop_start, self.loop_end)):
                msgs = block_attn_res(self.msg_queries[k], prev_bs, prev_h, self.eps)
                pkv = None
                if (not self.phys_is_sliding[phys]) and cur_start > 0:
                    pkv = prefix_kv_fn(v, phys, cur_start, split_ctx)
                h_act, bs_act = self.layer_forward(
                    v, phys, h_act, bs_act, pos_full[cur_start:],
                    messages=msgs, prefix_kv=pkv, q_chunk=q_chunk,
                )
                next_start = max(0, P - halo_r[v + 1])
                drop = next_start - cur_start
                if drop > 0:
                    h_act = h_act[drop:]
                    bs_act = bs_act[drop:]
                    prev_h = prev_h[drop:]
                    prev_bs = prev_bs[drop:]
                    pre_loop_h_act = pre_loop_h_act[drop:]
                    pre_loop_bs_act = pre_loop_bs_act[drop:]
                    cur_start = next_start
                v += 1

        for phys in range(self.loop_end, self.n_phys):
            pkv = None
            if (not self.phys_is_sliding[phys]) and cur_start > 0:
                pkv = prefix_kv_fn(v, phys, cur_start, split_ctx)
            h_act, bs_act = self.layer_forward(
                v, phys, h_act, bs_act, pos_full[cur_start:],
                messages=None, prefix_kv=pkv, q_chunk=q_chunk,
            )
            next_start = max(0, P - halo_r[v + 1])
            drop = next_start - cur_start
            if drop > 0:
                h_act = h_act[drop:]
                bs_act = bs_act[drop:]
                cur_start = next_start
            v += 1

        return self.logits_from_final(bs_act, h_act, keep_last=keep_last)
