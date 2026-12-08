#!/usr/bin/env python3
"""probe_5b_subfp8.py — Model-agnostic 5-bit ManifoldKV probe targeting strictly lower KL
AND lower perplexity (dCE) than FP8 E4M3 KV (2.0x) at >3.0x compression across LFM3-1.7B,
Qwen3-8B (QK-norm), and Llama-3.1-8B-Instruct (non-QK-norm, strictly 0 B K-RMS)."""
import argparse
import gc
import json
import os
import sys
import time
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/content")
import mkv_core as mkv
import eval_dense_paper as edp
import eval_lfm3_paper as elp


def run_dense(model_id: str, pack_path: str, n_eval: int = 18):
    from transformers import AutoModelForCausalLM
    t0 = time.time()
    cc = torch.cuda.get_device_capability(0)
    use_dtype = torch.bfloat16 if cc[0] >= 8 else torch.float16
    print(f"\n================ 5B PROBE: {model_id} ({use_dtype}, n={n_eval}) ================", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=use_dtype, trust_remote_code=True, attn_implementation="sdpa", low_cpu_mem_usage=True
    ).eval()
    runner = edp.DenseModelRunner(model)
    pack = torch.load(pack_path, map_location="cpu", weights_only=False)
    stride = max(1, len(pack["eval_8k"]) // n_eval)
    eval_8k = [torch.tensor([pack["eval_8k"][i][:8192]], dtype=torch.long, device="cuda") for i in range(0, len(pack["eval_8k"]), stride)][:n_eval]
    r_lp, r_nll, km, dd, sce, drop_dk = edp.build_ref(runner, eval_8k, eval_tail=2048)

    def all_h(sp):
        return {(l, kh): sp for l in range(runner.L) for kh in range(runner.Hkv)}

    k_space = "unit_rms" if runner.has_qk_norm else "raw"
    k_sm = "ols" if runner.has_qk_norm else "rms"
    base_m = {
        "method": "manifold", "k_space": k_space, "bc": True,
        "k_scale_mode": k_sm, "v_scale_mode": "unbiased",
        "stored_knorm": None, "exact_sinks": True, "exclude_sinks": True,
    }
    arms = [
        ("ref_int8_q8_kv", all_h({"method": "int8", "k_bits": 8, "v_bits": 8, "exact_sinks": True})),
        ("ref_fp8_kv", all_h({"method": "fp8", "k_bits": 8, "v_bits": 8, "exact_sinks": True})),
        ("tq_mse_nc_4b4b", all_h({"method": "tq_mse", "k_bits": 4, "v_bits": 4, "rot_type": "haar", "nc": True, "use_beta_cb": False, "exact_sinks": True})),
        ("tq_mse_nc_5b5b", all_h({"method": "tq_mse", "k_bits": 5, "v_bits": 5, "rot_type": "haar", "nc": True, "use_beta_cb": False, "exact_sinks": True})),
        ("manifold_4b4b_unb_fp16sc", all_h({**base_m, "k_bits": 4, "v_bits": 4, "fp16_scales": True, "fp16_blk": True})),
        ("manifold_5b4b_unb_fp16sc", all_h({**base_m, "k_bits": 5, "v_bits": 4, "fp16_scales": True, "fp16_blk": True})),
        ("manifold_5b5b_unb_fp8sc", all_h({**base_m, "k_bits": 5, "v_bits": 5, "fp16_scales": False, "fp16_blk": False})),
        ("manifold_5b5b_unb_fp16sc", all_h({**base_m, "k_bits": 5, "v_bits": 5, "fp16_scales": True, "fp16_blk": False})),
        ("manifold_5b5b_unb_fp16all", all_h({**base_m, "k_bits": 5, "v_bits": 5, "fp16_scales": True, "fp16_blk": True})),
    ]
    stock_bpt = runner.L * runner.Hkv * 512
    out = {"model": model_id, "dtype": str(use_dtype), "stock_bpt": stock_bpt, "stock_8k_ce": sce, "arms": {}}
    for name, cfg in arms:
        nom, eff8, eff32 = edp.cfg_bytes_all(runner, cfg)
        st = edp.eval_per_doc(runner, eval_8k, r_lp, r_nll, km, dd, cfg, eval_tail=2048)
        krec = 100.0 * (1.0 - st["dkce_pooled"] / max(1e-6, drop_dk))
        st["bpt"] = nom; st["eff_bpt_8k"] = eff8; st["eff_bpt_32k"] = eff32; st["krec"] = krec
        out["arms"][name] = st
        print(f"  {name:<28} {stock_bpt/nom:>4.2f}x (eff8 {stock_bpt/eff8:>4.2f}x) KL={st['kl_ci'][0]:.5f} [{st['kl_ci'][1]:.5f},{st['kl_ci'][2]:.5f}] dCE={st['dce_ci'][0]:+.5f} KR={krec:.1f}%", flush=True)
    # Paired tests vs FP8
    fp8_kl = out["arms"]["ref_fp8_kv"]["doc_kl"]
    out["paired_vs_fp8"] = {}
    for k in ("manifold_5b4b_unb_fp16sc", "manifold_5b5b_unb_fp8sc", "manifold_5b5b_unb_fp16sc", "manifold_5b5b_unb_fp16all"):
        pt = mkv.paired_test(out["arms"][k]["doc_kl"], fp8_kl, lower_is_better=True)
        out["paired_vs_fp8"][k] = pt
        print(f"  [PAIRED vs FP8] {k:<28} diff={pt['mean_diff']:+.5f} wins={pt['a_wins']}/{pt['n']} p={pt['p_value']:.2e}", flush=True)
    del runner, model
    gc.collect(); torch.cuda.empty_cache()
    print(f"Finished {model_id} in {time.time()-t0:.1f}s", flush=True)
    return out


def run_lfm3(pack_path: str, n_eval: int = 18):
    elp.apply_transformers_compat()
    from transformers import AutoModelForCausalLM
    t0 = time.time()
    cc = torch.cuda.get_device_capability(0)
    use_dtype = torch.bfloat16 if cc[0] >= 8 else torch.float16
    model_id = "LiquidAI/LFM3-1.7B-Base"
    print(f"\n================ 5B PROBE: {model_id} ({use_dtype}, n={n_eval}) ================", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=use_dtype, trust_remote_code=True, attn_implementation="sdpa"
    ).to("cuda").eval()
    hook = elp.LFM3PaperHook(model)
    pack = torch.load(pack_path, map_location="cpu", weights_only=False)
    stride = max(1, len(pack["eval_8k"]) // n_eval)
    eval_8k = [torch.tensor([pack["eval_8k"][i][:8192]], dtype=torch.long, device="cuda") for i in range(0, len(pack["eval_8k"]), stride)][:n_eval]
    r_lp, r_nll, km, dd, sce, drop_dk = elp.build_ref(model, hook, eval_8k, eval_tail=2048)

    def all6(sp):
        return {(l, kh): sp for l in elp.FULL_LAYERS for kh in range(4)}

    base_m = {
        "method": "manifold", "k_space": "unit_rms", "bc": True,
        "k_scale_mode": "ols", "v_scale_mode": "unbiased",
        "stored_knorm": None, "exact_sinks": True, "exclude_sinks": True,
    }
    arms = [
        ("ref_int8_q8_kv", all6({"method": "int8", "k_bits": 8, "v_bits": 8, "exact_sinks": True})),
        ("ref_fp8_kv", all6({"method": "fp8", "k_bits": 8, "v_bits": 8, "exact_sinks": True})),
        ("tq_mse_nc_4b4b", all6({"method": "tq_mse", "k_bits": 4, "v_bits": 4, "rot_type": "haar", "nc": True, "use_beta_cb": False, "exact_sinks": True})),
        ("tq_mse_nc_5b5b", all6({"method": "tq_mse", "k_bits": 5, "v_bits": 5, "rot_type": "haar", "nc": True, "use_beta_cb": False, "exact_sinks": True})),
        ("manifold_4b4b_unb_fp16sc", all6({**base_m, "k_bits": 4, "v_bits": 4, "fp16_scales": True, "fp16_blk": True})),
        ("manifold_5b4b_unb_fp16sc", all6({**base_m, "k_bits": 5, "v_bits": 4, "fp16_scales": True, "fp16_blk": True})),
        ("manifold_5b5b_unb_fp8sc", all6({**base_m, "k_bits": 5, "v_bits": 5, "fp16_scales": False, "fp16_blk": False})),
        ("manifold_5b5b_unb_fp16sc", all6({**base_m, "k_bits": 5, "v_bits": 5, "fp16_scales": True, "fp16_blk": False})),
        ("manifold_5b5b_unb_fp16all", all6({**base_m, "k_bits": 5, "v_bits": 5, "fp16_scales": True, "fp16_blk": True})),
    ]
    stock_bpt = 12288
    out = {"model": model_id, "dtype": str(use_dtype), "stock_bpt": stock_bpt, "stock_8k_ce": sce, "arms": {}}
    for name, cfg in arms:
        nom, eff8, eff32 = elp.cfg_bytes_all(cfg)
        st = elp.eval_per_doc(model, hook, eval_8k, r_lp, r_nll, km, dd, cfg, eval_tail=2048)
        krec = 100.0 * (1.0 - st["dkce_pooled"] / max(1e-6, drop_dk))
        st["bpt"] = nom; st["eff_bpt_8k"] = eff8; st["eff_bpt_32k"] = eff32; st["krec"] = krec
        out["arms"][name] = st
        print(f"  {name:<28} {stock_bpt/nom:>4.2f}x (eff8 {stock_bpt/eff8:>4.2f}x) KL={st['kl_ci'][0]:.5f} [{st['kl_ci'][1]:.5f},{st['kl_ci'][2]:.5f}] dCE={st['dce_ci'][0]:+.5f} KR={krec:.1f}%", flush=True)
    fp8_kl = out["arms"]["ref_fp8_kv"]["doc_kl"]
    out["paired_vs_fp8"] = {}
    for k in ("manifold_5b4b_unb_fp16sc", "manifold_5b5b_unb_fp8sc", "manifold_5b5b_unb_fp16sc", "manifold_5b5b_unb_fp16all"):
        pt = mkv.paired_test(out["arms"][k]["doc_kl"], fp8_kl, lower_is_better=True)
        out["paired_vs_fp8"][k] = pt
        print(f"  [PAIRED vs FP8] {k:<28} diff={pt['mean_diff']:+.5f} wins={pt['a_wins']}/{pt['n']} p={pt['p_value']:.2e}", flush=True)
    del hook, model
    gc.collect(); torch.cuda.empty_cache()
    print(f"Finished {model_id} in {time.time()-t0:.1f}s", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/content/probe_5b_results.json")
    ap.add_argument("--n-eval", type=int, default=18)
    ap.add_argument("--models", default="lfm3,qwen3,llama31")
    args = ap.parse_args()
    wanted = set(m.strip() for m in args.models.split(",") if m.strip())
    res = {}
    if "lfm3" in wanted:
        res["lfm3"] = run_lfm3("/content/lfm3_paper_pack_v2.pt", args.n_eval)
        with open(args.out, "w") as f: json.dump(res, f, indent=2)
    if "qwen3" in wanted:
        res["qwen3"] = run_dense("Qwen/Qwen3-8B", "/content/qwen3_paper_pack_v2.pt", args.n_eval)
        with open(args.out, "w") as f: json.dump(res, f, indent=2)
    if "llama31" in wanted:
        res["llama31"] = run_dense("unsloth/Meta-Llama-3.1-8B-Instruct", "/content/llama31_paper_pack_v2.pt", args.n_eval)
        with open(args.out, "w") as f: json.dump(res, f, indent=2)
    print(f"\nALL 5B PROBES DONE -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
