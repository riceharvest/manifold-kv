#!/usr/bin/env python3
"""eval_quant_weights_kv.py — Quantized-weight (4-bit NF4) KV-cache benchmark for local-AI deployments.

Evaluates whether ManifoldKV's compression & fidelity advantages over FP8 E4M3 and
TurboQuant-MSE (_nc) hold when model weights themselves are 4-bit quantized (BnB NF4,
the most popular PyTorch/Transformers local-AI 4-bit format).

Targets:
  1. unsloth/Qwen3-8B-unsloth-bnb-4bit         (QK-norm, 4-bit NF4 weights, ~5.5 GB VRAM)
  2. unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit (non-QK-norm, 0 B K-RMS, 4-bit NF4, ~5.5 GB VRAM)
"""
import argparse
import gc
import json
import os
import sys
import time
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/content/mkv/scripts")
sys.path.insert(0, "/content")

import mkv_core as mkv
import eval_dense_paper as edp


class QuantDenseModelRunner(edp.DenseModelRunner):
    """DenseModelRunner subclass that keeps pre-placed 4-bit BnB quantized modules in place."""

    def __init__(self, model):
        self.model = model
        self.lm = model.model
        self.L = len(self.lm.layers)
        self.Hkv = model.config.num_key_value_heads
        self.Hq = model.config.num_attention_heads
        self.D = getattr(model.config, "head_dim", model.config.hidden_size // self.Hq)
        self.g = self.Hq // self.Hkv
        self.has_qk_norm = (
            hasattr(self.lm.layers[0].self_attn, "k_norm")
            and (self.lm.layers[0].self_attn.k_norm is not None)
        )
        self.n_gpu_layers = self.L
        self.full_gpu = True
        total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        alloc_gb = torch.cuda.memory_allocated(0) / (1024**3)
        print(
            f"[QuantRunner] L={self.L}, Hkv={self.Hkv}, Hq={self.Hq}, D={self.D}, "
            f"has_qk_norm={self.has_qk_norm}, VRAM={alloc_gb:.2f}/{total_gb:.1f}GB (100% GPU)",
            flush=True,
        )
        self.cfg = None
        self.profile_ws = None
        self.head_scores_proj = {}
        self.head_scores_raw = {}
        self._masks = {}


def eval_quant_model(model_id: str, pack_path: str, n_eval: int = 12):
    from transformers import AutoModelForCausalLM
    t0 = time.time()
    print(f"\n================ QUANT-WEIGHT KV EVAL: {model_id} (n={n_eval}) ================", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map={"": 0},
        trust_remote_code=True,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    ).eval()
    runner = QuantDenseModelRunner(model)
    vram_weights_gb = round(torch.cuda.memory_allocated(0) / (1024**3), 2)

    pack = torch.load(pack_path, map_location="cpu", weights_only=False)
    stride = max(1, len(pack["eval_8k"]) // n_eval)
    eval_8k = [
        torch.tensor([pack["eval_8k"][i][:8192]], dtype=torch.long, device="cuda")
        for i in range(0, len(pack["eval_8k"]), stride)
    ][:n_eval]
    r_lp, r_nll, km, dd, sce, drop_dk = edp.build_ref(runner, eval_8k, eval_tail=2048)

    def all_h(sp):
        return {(l, kh): sp for l in range(runner.L) for kh in range(runner.Hkv)}

    def skipfl_h(sp):
        return {
            (l, kh): ({"method": "exact"} if (l == 0 or l == runner.L - 1) else sp)
            for l in range(runner.L)
            for kh in range(runner.Hkv)
        }

    k_space = "unit_rms" if runner.has_qk_norm else "raw"
    k_sm = "ols" if runner.has_qk_norm else "rms"
    base_m = {
        "method": "manifold",
        "k_space": k_space,
        "bc": True,
        "k_scale_mode": k_sm,
        "v_scale_mode": "unbiased",
        "stored_knorm": None,
        "exact_sinks": True,
        "exclude_sinks": True,
    }

    tq2 = {"method": "tq_mse", "k_bits": 2, "v_bits": 2, "rot_type": "haar", "nc": True, "use_beta_cb": False, "exact_sinks": True}
    tq5 = {"method": "tq_mse", "k_bits": 5, "v_bits": 5, "rot_type": "haar", "nc": True, "use_beta_cb": False, "exact_sinks": True}

    arms = [
        ("ref_fp8_kv", all_h({"method": "fp8", "k_bits": 8, "v_bits": 8, "exact_sinks": True})),
        ("tq_mse_nc_2b2b", all_h(tq2)),
        ("tq_mse_nc_2b2b_skipfl", skipfl_h(tq2)),
        ("tq_mse_nc_5b5b", all_h(tq5)),
        ("manifold_2b2b_unb", all_h({**base_m, "k_bits": 2, "v_bits": 2, "fp16_scales": False, "fp16_blk": False})),
        ("manifold_5b5b_unb_fp16sc", all_h({**base_m, "k_bits": 5, "v_bits": 5, "fp16_scales": True, "fp16_blk": False})),
    ]

    stock_bpt = runner.L * runner.Hkv * runner.D * 4
    out = {
        "model": model_id,
        "weight_quant": "bnb_nf4_4bit",
        "vram_weights_gb": vram_weights_gb,
        "n_eval": n_eval,
        "stock_bpt": stock_bpt,
        "stock_8k_ce": sce,
        "arms": {},
    }
    for name, cfg in arms:
        nom, eff8, eff32 = edp.cfg_bytes_all(runner, cfg)
        st = edp.eval_per_doc(runner, eval_8k, r_lp, r_nll, km, dd, cfg, eval_tail=2048)
        krec = 100.0 * (1.0 - st["dkce_pooled"] / max(1e-6, drop_dk))
        st["bpt"] = nom
        st["eff_bpt_8k"] = eff8
        st["eff_bpt_32k"] = eff32
        st["krec"] = krec
        out["arms"][name] = st
        print(
            f"  {name:<26} {stock_bpt/nom:>4.2f}x (eff8 {stock_bpt/eff8:>4.2f}x) "
            f"KL={st['kl_ci'][0]:.5f} dCE={st['dce_ci'][0]:+.5f} KR={krec:.1f}%",
            flush=True,
        )

    fp8_kl = out["arms"]["ref_fp8_kv"]["doc_kl"]
    tq2s_kl = out["arms"]["tq_mse_nc_2b2b_skipfl"]["doc_kl"]
    out["paired"] = {
        "mkv5b_vs_fp8": mkv.paired_test(out["arms"]["manifold_5b5b_unb_fp16sc"]["doc_kl"], fp8_kl, lower_is_better=True),
        "mkv2b_vs_tq2b_skipfl": mkv.paired_test(out["arms"]["manifold_2b2b_unb"]["doc_kl"], tq2s_kl, lower_is_better=True),
    }
    for k, pt in out["paired"].items():
        print(f"  [PAIRED] {k:<24} diff={pt['mean_diff']:+.5f} wins={pt['a_wins']}/{pt['n']} p={pt['p_value']:.2e}", flush=True)

    del runner, model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Finished {model_id} in {time.time() - t0:.1f}s", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-eval", type=int, default=12)
    ap.add_argument("--out", default="/content/quant_weights_kv_t4.json")
    ap.add_argument("--qwen-pack", default="/content/qwen3_paper_pack_v2.pt")
    ap.add_argument("--llama-pack", default="/content/llama31_paper_pack_v2.pt")
    args = ap.parse_args()

    res = {
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "models": {},
    }
    res["models"]["qwen3_8b_nf4"] = eval_quant_model(
        "unsloth/Qwen3-8B-unsloth-bnb-4bit", args.qwen_pack, n_eval=args.n_eval
    )
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)

    res["models"]["llama31_8b_nf4"] = eval_quant_model(
        "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit", args.llama_pack, n_eval=args.n_eval
    )
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
