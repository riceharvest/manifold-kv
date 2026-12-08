#!/usr/bin/env python3
"""Paper-grade evaluation suite for Qwen/Qwen3.8-27B-FP8 (Nov 2026, 6.8M downloads:
64 layers = 48 Gated DeltaNet + 16 QK-norm global layers, Hkv=4, head_dim=256, output gate).

Memory-efficient block-FP8 layer-streaming engine:
  - Loads ONLY text-model tensors (skips vision tower!) keeping [128,128] E4M3 weights + scales
    compressed in host RAM (~27 GB, fits comfortably inside Colab 51 GB High-RAM).
  - Dequantizes ONE decoder layer at a time onto GPU Tensor Cores in FP16/BF16 (<3 GB peak VRAM!).
  - Reuses ModernHybridHook (exact unified eval_tail=2048, key_drop_w=256, gated ||W_o o_far||,
    upstream-faithful TurboQuant _nc/skipfl/outlier/prekn/bc, KIVI, KVQuant-1%, and ManifoldKV).
"""
import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from huggingface_hub import snapshot_download
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/content")
import eval_modern_hybrids as emh
import mkv_core as mkv


def dequant_block_fp8(w_f8: torch.Tensor, s_inv: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """Dequantize [O, I] float8_e4m3fn weight with [ceil(O/128), ceil(I/128)] scale_inv on GPU."""
    O, I = w_f8.shape
    wf = w_f8.float()
    sf = s_inv.float().repeat_interleave(128, dim=0)[:O].repeat_interleave(128, dim=1)[:, :I]
    return (wf * sf).to(out_dtype)


class StreamedFP8Linear(nn.Module):
    """Holds compressed E4M3 weight + block scale_inv in CPU RAM; materializes FP16/BF16 on GPU on demand."""

    def __init__(self, w_f8_cpu: torch.Tensor, s_inv_cpu: torch.Tensor, bias_cpu=None):
        super().__init__()
        self.out_features, self.in_features = w_f8_cpu.shape
        self.w_f8_cpu = w_f8_cpu
        self.s_inv_cpu = s_inv_cpu
        self.bias_cpu = bias_cpu
        self._w_gpu = None
        self._b_gpu = None

    def to_gpu(self, device, dtype):
        w_f8 = self.w_f8_cpu.to(device, non_blocking=True)
        s_inv = self.s_inv_cpu.to(device, non_blocking=True)
        self._w_gpu = dequant_block_fp8(w_f8, s_inv, dtype)
        del w_f8, s_inv
        if self.bias_cpu is not None:
            self._b_gpu = self.bias_cpu.to(device=device, dtype=dtype, non_blocking=True)

    def clear_gpu(self):
        self._w_gpu = None
        self._b_gpu = None

    @property
    def weight(self):
        return self._w_gpu

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.linear(x, self._w_gpu, self._b_gpu)


def load_qwen38_streamed(model_id: str, device: torch.device, dtype: torch.dtype):
    """Build Qwen3_5ForCausalLM text-only model with layer-streamed block-FP8 weights."""
    from transformers import AutoConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    snap = Path(snapshot_download(model_id, allow_patterns=["*.json", "*.safetensors"]))
    full_cfg = AutoConfig.from_pretrained(str(snap), trust_remote_code=True)
    text_cfg = getattr(full_cfg, "text_config", full_cfg)
    text_cfg._attn_implementation = "sdpa"

    # Build skeleton on meta device (0 RAM!)
    with torch.device("meta"):
        model = Qwen3_5ForCausalLM(text_cfg)

    idx_path = snap / "model.safetensors.index.json"
    weight_map = json.load(open(idx_path))["weight_map"]

    # Group text-only keys by shard file
    by_shard: Dict[str, list] = {}
    for k, fn in weight_map.items():
        if k.startswith("model.visual.") or k.startswith("visual."):
            continue
        by_shard.setdefault(fn, []).append(k)

    # Load all text tensors into CPU dict (compressed FP8 stays 1 B/param!)
    t0 = time.time()
    tensors: Dict[str, torch.Tensor] = {}
    for fn, keys in sorted(by_shard.items()):
        with safe_open(str(snap / fn), framework="pt", device="cpu") as f:
            for k in keys:
                nk = k.replace("model.language_model.", "model.")
                tensors[nk] = f.get_tensor(k)
    print(f"[Qwen3.8] Loaded {len(tensors)} text tensors into CPU RAM in {time.time()-t0:.1f}s", flush=True)

    # Materialize skeleton cleanly on CPU (small non-FP8 params) and replace FP8 Linears with StreamedFP8Linear
    model = model.to_empty(device="cpu")
    # Recompute rotary inv_freq buffers cleanly
    try:
        model.model.rotary_emb = type(model.model.rotary_emb)(text_cfg, device=device)
    except TypeError:
        model.model.rotary_emb = type(model.model.rotary_emb)(text_cfg).to(device)

    fp8_modules_by_layer: Dict[int, list] = {}
    other_params_by_layer: Dict[int, nn.Module] = {}

    # Assign weights recursively
    def assign_module(mod: nn.Module, prefix: str, layer_idx: int = -1):
        for name, child in list(mod.named_children()):
            full = f"{prefix}.{name}" if prefix else name
            li = layer_idx
            if prefix == "model.layers" and name.isdigit():
                li = int(name)
            w_key = f"{full}.weight"
            s_key = f"{full}.weight_scale_inv"
            b_key = f"{full}.bias"
            if isinstance(child, nn.Linear) and (w_key in tensors) and (s_key in tensors):
                sl = StreamedFP8Linear(tensors.pop(w_key), tensors.pop(s_key), tensors.pop(b_key, None))
                setattr(mod, name, sl)
                if li >= 0:
                    fp8_modules_by_layer.setdefault(li, []).append(sl)
            else:
                assign_module(child, full, li)
        for pname, p in list(mod.named_parameters(recurse=False)):
            pkey = f"{prefix}.{pname}" if prefix else pname
            if pkey in tensors:
                t = tensors.pop(pkey)
                mod._parameters[pname] = nn.Parameter(t.to(dtype=dtype if t.is_floating_point() and t.dtype != torch.float32 else t.dtype), requires_grad=False)
        for bname, b in list(mod.named_buffers(recurse=False)):
            bkey = f"{prefix}.{bname}" if prefix else bname
            if bkey in tensors:
                mod._buffers[bname] = tensors.pop(bkey)

    assign_module(model, "")
    # Tie lm_head if tie_word_embeddings and lm_head.weight wasn't in safetensors
    if getattr(text_cfg, "tie_word_embeddings", False) and not model.lm_head.weight.is_contiguous():
        model.lm_head.weight = model.model.embed_tokens.weight

    # Pin embed_tokens, norm, rotary_emb on GPU; stream layers & lm_head
    model.model.embed_tokens.to(device=device, dtype=dtype)
    model.model.norm.to(device=device, dtype=dtype)
    model.lm_head.to(device="cpu", dtype=dtype)

    # Register layer streaming pre/post hooks on each decoder layer
    for li, layer in enumerate(model.model.layers):
        layer_fp8s = fp8_modules_by_layer.get(li, [])

        def _make_pre(lyr, fp8s):
            def _pre(mod, args, kwargs):
                # Move non-FP8 params/buffers to GPU, dequantize FP8 linears onto GPU
                for n, p in lyr.named_parameters():
                    p.data = p.data.to(device=device, non_blocking=True)
                for n, b in lyr.named_buffers():
                    b.data = b.data.to(device=device, non_blocking=True)
                for sl in fp8s:
                    sl.to_gpu(device, dtype)
                return args, kwargs
            return _pre

        def _make_post(lyr, fp8s):
            def _post(mod, args, kwargs, out):
                for sl in fp8s:
                    sl.clear_gpu()
                for n, p in lyr.named_parameters():
                    p.data = p.data.to(device="cpu", non_blocking=True)
                for n, b in lyr.named_buffers():
                    b.data = b.data.to(device="cpu", non_blocking=True)
                return out
            return _post

        layer.register_forward_pre_hook(_make_pre(layer, layer_fp8s), with_kwargs=True)
        layer.register_forward_hook(_make_post(layer, layer_fp8s), with_kwargs=True)

    # Wrap lm_head to move on demand
    orig_lm_fwd = model.lm_head.forward
    def _lm_head_stream(h_slice):
        w_gpu = model.lm_head.weight.to(device=device, dtype=dtype, non_blocking=True)
        out = nn.functional.linear(h_slice.to(dtype), w_gpu)
        del w_gpu
        return out
    model.lm_head.forward = _lm_head_stream

    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Qwen3.8] Streamed engine ready ({len(model.model.layers)} layers, {sum(len(v) for v in fp8_modules_by_layer.values())} block-FP8 linears)", flush=True)
    return model.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B-FP8")
    ap.add_argument("--pack", default="/content/qwen35_4b_paper_pack_v2.pt")
    ap.add_argument("--out", default="/content/qwen38_27b_paper_results.json")
    ap.add_argument("--n-eval", type=int, default=12)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    cc = torch.cuda.get_device_capability(0)
    use_dtype = torch.bfloat16 if cc[0] >= 8 else torch.float16
    dev = torch.device("cuda")
    model = load_qwen38_streamed(args.model, dev, use_dtype)
    hook = emh.ModernHybridHook(model, "qwen35")
    n_heads = len(hook.global_layers) * hook.Hkv
    stock_bpt = n_heads * (4 * hook.D)

    pack = torch.load(args.pack, map_location="cpu", weights_only=False)
    calib_docs = [torch.tensor([d[:8192]], dtype=torch.long, device=dev) for d in pack["calib"]]
    stride = max(1, len(pack["eval_8k"]) // args.n_eval)
    eval_8k = [torch.tensor([pack["eval_8k"][i][:8192]], dtype=torch.long, device=dev) for i in range(0, len(pack["eval_8k"]), stride)][: args.n_eval]
    eval_8k_doms = [pack["eval_8k_domains"][i] for i in range(0, len(pack["eval_8k"]), stride)][: args.n_eval]

    existing = {}
    if args.resume and os.path.exists(args.out):
        with open(args.out) as f:
            existing = json.load(f)

    if existing.get("ranked_heads_proj_w256"):
        ranked_proj_w256 = existing["ranked_heads_proj_w256"]
        ranked_proj_w1024 = existing["ranked_heads_proj_w1024"]
    else:
        print(f"=== STEP 1: PROFILING ({len(calib_docs)} calib docs x 8K, {n_heads} global KV heads, D={hook.D}) ===", flush=True)
        hook.cfg = None; hook.profile_ws = (256, 1024); hook.head_scores_proj = {}; hook.head_scores_raw = {}
        with torch.no_grad():
            for x in calib_docs:
                _ = emh.forward_last_hidden(hook, x)
        hook.profile_ws = None
        ranked_proj_w256 = sorted([(l, kh, float(np.mean(hook.head_scores_proj[(256, l, kh)]))) for l in hook.global_layers for kh in range(hook.Hkv)], key=lambda r: r[2])
        ranked_proj_w1024 = sorted([(l, kh, float(np.mean(hook.head_scores_proj[(1024, l, kh)]))) for l in hook.global_layers for kh in range(hook.Hkv)], key=lambda r: r[2])

    def all_h(sp):
        return {(l, kh): sp for l in hook.global_layers for kh in range(hook.Hkv)}

    def skip_fl(sp):
        return {(l, kh): ({"method": "exact"} if l in (hook.global_layers[0], hook.global_layers[-1]) else sp) for l in hook.global_layers for kh in range(hook.Hkv)}

    S_EXACT_SPLIT = {"method": "exact_split", "exact_sinks": True}
    S_INT8 = {"method": "int8", "k_bits": 8, "v_bits": 8, "exact_sinks": True}
    S_FP8 = {"method": "fp8", "k_bits": 8, "v_bits": 8, "exact_sinks": True}
    S_KIVI_G256 = {"method": "kivi", "k_bits": 2, "v_bits": 2, "k_blk": 256, "v_group": hook.D, "exact_sinks": True, "exclude_sinks": True}
    S_KVQ_1P = {"method": "kvquant", "k_bits": 2, "v_bits": 2, "outlier_frac": 0.01, "exact_sinks": True, "exclude_sinks": True}
    S_TQM_HAD_22 = {"method": "tq_mse", "k_bits": 2, "v_bits": 2, "rot_type": "hadamard", "nc": False, "use_beta_cb": False, "exact_sinks": True}
    S_TQM_NC_22 = {"method": "tq_mse", "k_bits": 2, "v_bits": 2, "rot_type": "haar", "nc": True, "exact_sinks": True}
    S_TQ_OUT_25 = {"method": "tq_outlier", "k_bits": 2, "v_bits": 2, "n_outlier": hook.D // 4, "rot_type": "haar", "nc": True, "exact_sinks": True}
    S_TQM_NC_33 = {"method": "tq_mse", "k_bits": 3, "v_bits": 3, "rot_type": "haar", "nc": True, "exact_sinks": True}
    S_TQM_NC_44 = {"method": "tq_mse", "k_bits": 4, "v_bits": 4, "rot_type": "haar", "nc": True, "exact_sinks": True}
    S_M21 = {"method": "manifold", "k_bits": 2, "v_bits": 1, "k_space": "unit_rms", "bc": True, "k_scale_mode": "ols", "v_scale_mode": "rms", "exact_sinks": True, "exclude_sinks": True}
    S_M22 = {**S_M21, "v_bits": 2}
    S_M32 = {**S_M21, "k_bits": 3, "v_bits": 2}
    S_M33 = {**S_M21, "k_bits": 3, "v_bits": 3}
    S_M44 = {**S_M21, "k_bits": 4, "v_bits": 4}

    print(f"\n=== STEP 2: HELD-OUT {len(eval_8k)} x 8K (6 DOMAINS, Qwen3.8-27B-FP8, D={hook.D}) ===", flush=True)
    r_lp8, r_nll8, km8, dd8, sce8, drop_dk8 = emh.build_ref(hook, eval_8k, eval_tail=2048)
    print(f"STOCK 8K CE={sce8:.4f} | key_toks={sum(int(m.sum()) for m in km8)} | drop_dkCE=+{drop_dk8:.4f}", flush=True)

    arms = [
        ("ref_exact_split", all_h(S_EXACT_SPLIT)),
        ("ref_int8_q8_kv", all_h(S_INT8)),
        ("ref_fp8_kv", all_h(S_FP8)),
        ("all_kivi_g256_2b2b", all_h(S_KIVI_G256)),
        ("all_kvquant_1pct_2b2b", all_h(S_KVQ_1P)),
        ("all_tq_mse_had_2b2b", all_h(S_TQM_HAD_22)),
        ("all_tq_mse_nc_2b2b", all_h(S_TQM_NC_22)),
        ("all_tq_mse_nc_skipfl_2b2b", skip_fl(S_TQM_NC_22)),
        ("all_tq_outlier_2p5b", all_h(S_TQ_OUT_25)),
        ("all_tq_mse_prekn_2b2b", all_h({**S_TQM_NC_22, "k_space": "unit_rms"})),
        ("all_manifold_2b1b", all_h(S_M21)),
        ("all_manifold_2b2b", all_h(S_M22)),
        ("all_manifold_3b2b", all_h(S_M32)),
        ("all_tq_mse_nc_3b3b", all_h(S_TQM_NC_33)),
        ("all_manifold_3b3b", all_h(S_M33)),
        ("all_tq_mse_nc_4b4b", all_h(S_TQM_NC_44)),
        ("all_manifold_4b4b", all_h(S_M44)),
        ("abl_2b2b_postkn", all_h({**S_M22, "k_space": "postkn"})),
        ("abl_2b2b_nobc", all_h({**S_M22, "bc": False})),
    ]

    res = {
        "model": args.model, "arch": "qwen3_5_text_fp8", "dtype": str(use_dtype),
        "global_layers": hook.global_layers, "Hkv": hook.Hkv, "head_dim": hook.D, "stock_bpt": stock_bpt,
        "eval_tail": 2048, "key_drop_w": 256, "n_calib": len(calib_docs),
        "ranked_heads_proj_w256": ranked_proj_w256, "ranked_heads_proj_w1024": ranked_proj_w1024,
        "eval_8k_domains": eval_8k_doms, "stock_8k_ce": sce8, "drop_8k_dkce": drop_dk8,
        "eval_8k": existing.get("eval_8k", {}),
    }

    for name, cfg in arms:
        if name in res["eval_8k"]:
            continue
        nom, eff8, eff32 = emh.cfg_bytes_all(hook, cfg)
        st = emh.eval_per_doc(hook, eval_8k, r_lp8, r_nll8, km8, dd8, cfg, eval_tail=2048)
        km_v, kl_v, kh_v = st["kl_ci"]
        krec = 100.0 * (1.0 - st["dkce_pooled"] / max(1e-6, drop_dk8))
        st["bpt"] = nom; st["eff_bpt_8k"] = eff8; st["eff_bpt_32k"] = eff32; st["krec"] = krec
        res["eval_8k"][name] = st
        print(f"{name:<30} {nom:>7.0f} {eff8:>7.0f} {km_v:>7.5f} [{kl_v:.5f},{kh_v:.5f}] {st['dce_ci'][0]:>+8.4f} {krec:>6.1f}%", flush=True)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)

    print(f"\nDONE in {time.time()-t0:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
