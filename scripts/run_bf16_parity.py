#!/usr/bin/env python3
"""Committed same-document FP16 vs BF16 parity check on Qwen3-8B (eval_8k[0] & eval_8k[1])."""
import json
import os
import sys
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/content")
import eval_dense_paper as edp
from transformers import AutoModelForCausalLM


def run_dtype(model_id, docs, dt):
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=dt, trust_remote_code=True, attn_implementation="sdpa", low_cpu_mem_usage=True
    ).eval()
    runner = edp.DenseModelRunner(model)
    r_lp, r_nll, km, dd, sce, drop_dk = edp.build_ref(runner, docs, eval_tail=2048)

    def all_h(sp):
        return {(l, kh): sp for l in range(runner.L) for kh in range(runner.Hkv)}

    def skip_fl(sp):
        return {(l, kh): ({"method": "exact"} if l in (0, runner.L - 1) else sp) for l in range(runner.L) for kh in range(runner.Hkv)}

    S_HAD = {"method": "tq_mse", "k_bits": 2, "v_bits": 2, "rot_type": "hadamard", "nc": False, "use_beta_cb": False, "exact_sinks": True}
    S_NC_22 = {"method": "tq_mse", "k_bits": 2, "v_bits": 2, "rot_type": "haar", "nc": True, "exact_sinks": True}
    S_M22 = {"method": "manifold", "k_bits": 2, "v_bits": 2, "k_space": "unit_rms", "bc": True, "k_scale_mode": "ols", "v_scale_mode": "rms", "exact_sinks": True, "exclude_sinks": True}
    S_M44 = {**S_M22, "k_bits": 4, "v_bits": 4}
    arms = [
        ("tq_mse_had_2b2b", all_h(S_HAD)),
        ("tq_mse_nc_skipfl_2b2b", skip_fl(S_NC_22)),
        ("manifold_2b2b", all_h(S_M22)),
        ("manifold_4b4b", all_h(S_M44)),
    ]
    out = {"stock_ce": sce, "arms": {}}
    for name, cfg in arms:
        st = edp.eval_per_doc(runner, docs, r_lp, r_nll, km, dd, cfg, eval_tail=2048)
        out["arms"][name] = {"dce": st["dce_ci"][0], "kl": st["kl_ci"][0], "doc_kl": st["doc_kl"]}
    del model, runner
    torch.cuda.empty_cache()
    return out


def main():
    model_id = "Qwen/Qwen3-8B"
    pack = torch.load("/content/qwen3_paper_pack_v2.pt", map_location="cpu", weights_only=False)
    docs = [torch.tensor([pack["eval_8k"][i][:8192]], dtype=torch.long, device="cuda") for i in (0, 5)]
    res = {
        "model": model_id,
        "doc_indices": [0, 5],
        "domains": [pack["eval_8k_domains"][0], pack["eval_8k_domains"][5]],
        "fp16": run_dtype(model_id, docs, torch.float16),
        "bf16": run_dtype(model_id, docs, torch.bfloat16),
    }
    dst = sys.argv[1] if len(sys.argv) > 1 else "/content/bf16_parity_check.json"
    with open(dst, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
