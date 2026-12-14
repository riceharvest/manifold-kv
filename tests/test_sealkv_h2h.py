"""Tests for the SealKV vs ManifoldKV head-to-head harness (scripts/eval_sealkv_h2h.py).

Covered:
  * exact byte accounting for every arm (and the 108 B / 109 B headline pair),
  * the matched-budget invariant and the block-aligned quantized span,
  * the fast SealKV Viterbi against SealKV's own reference encoder (bit parity),
  * both codec round trips (SealKV K2V2/K4V2/K4V4, ManifoldKV 2b2b/4b2b/4b4b),
  * the markdown table never drops an arm silently,
  * an end-to-end smoke run on a 2-document slice through a tiny random Qwen2 model.

Run: /home/dario/rankk-venv/bin/python -m pytest tests/test_sealkv_h2h.py -q
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import eval_sealkv_h2h as H2H  # noqa: E402
import mkv_core as mkv  # noqa: E402

D = 128
NEEDS_SEALKV = pytest.mark.skipif(not H2H.SEALKV_OK, reason=f"SealKV unavailable: {H2H.SEALKV_ERR}")


# ============================================================================================
# byte accounting
# ============================================================================================
def test_byte_accounting_presets():
    """Every arm's stored bites per (token, head) -- codes, scales and block means of BOTH
    roles -- pinned exactly."""
    expect = {
        "bf16": 512.0,
        "sealkv_k2v2": 77.0,
        "sealkv_k4v2": 109.0,
        "sealkv_k4v4": 141.0,
        "manifold_2b2b": 76.0,
        "manifold_4b2b": 108.0,
        "manifold_4b4b": 140.0,
    }
    if not H2H.SEALKV_OK:
        expect = {k: v for k, v in expect.items() if not k.startswith("sealkv")}
    for name, want in expect.items():
        got = H2H.bytes_per_head_token(H2H.ARMS[name])
        assert got == pytest.approx(want, abs=1e-9), f"{name}: {got} != {want}"


def test_headline_4b2b_pair():
    """The claim the table has to support: manifold_4b2b is 108 B/head = 3.375 bpw = 4.7407x
    BF16, and SealKV K4V2 is 109 B/head = 3.40625 bpw = 4.697x -- the same 3.4-bit class."""
    a = H2H.ARMS["manifold_4b2b"]
    assert H2H.bytes_per_head_token(a) == 108.0
    assert H2H.bits_per_value(a) == pytest.approx(3.375, abs=1e-12)
    assert H2H.compression_ratio(a) == pytest.approx(4.7407, abs=1e-4)
    if H2H.SEALKV_OK:
        b = H2H.ARMS["sealkv_k4v2"]
        assert H2H.bytes_per_head_token(b) == 109.0
        assert H2H.bits_per_value(b) == pytest.approx(3.40625, abs=1e-12)
        assert H2H.compression_ratio(b) == pytest.approx(4.6972, abs=1e-4)
        # same bit class, 1 byte apart
        assert abs(H2H.bits_per_value(a) - H2H.bits_per_value(b)) < 0.04


def test_accounting_table_shape():
    rows = H2H.accounting_table(D, 512)
    assert [r["arm"] for r in rows] == H2H.ARM_ORDER
    for r in rows:
        for b in H2H.BUDGET_ORDER:
            assert b in r["effective_bytes_per_token"]
            # effective held bytes/token can never exceed the BF16 reference
            assert 0.0 <= r["effective_bytes_per_token"][b] <= 512.0
    # the 68-token budget holds fewer bytes than SealKV's native 384-token one
    k4v2 = next(r for r in rows if r["arm"] == "sealkv_k4v2") if H2H.SEALKV_OK else None
    if k4v2 is not None:
        assert k4v2["effective_bytes_per_token"]["matched"] < k4v2["effective_bytes_per_token"]["native"]


# ============================================================================================
# budgets and the streaming span
# ============================================================================================
def test_matched_budget_invariant():
    """At the matched budget both families retain the same number of BF16 tokens, for every
    document length where the two block sizes (16 and 64) agree."""
    for T in (512, 1024, 2048):
        budget = H2H.BUDGETS["matched"]
        retained = {H2H.retained_tokens(H2H.ARMS[n], budget, T)
                    for n in H2H.ARM_ORDER if H2H.ARMS[n].is_quantized}
        assert len(retained) == 1, f"T={T}: retained tokens differ across arms: {retained}"
        assert retained.pop() == 68, f"T={T}: matched budget must hold 68 BF16 tokens"


def test_native_budget_is_68_vs_384():
    """Native = each method as published: ManifoldKV keeps 68, SealKV keeps 384."""
    T = 1024
    budget = H2H.BUDGETS["native"]
    assert H2H.retained_tokens(H2H.ARMS["manifold_4b2b"], budget, T) == 68
    if H2H.SEALKV_OK:
        assert H2H.retained_tokens(H2H.ARMS["sealkv_k4v2"], budget, T) == 384


def test_quantized_span_block_aligned_and_windowed():
    budget = H2H.BUDGETS["matched"]
    for name in H2H.ARM_ORDER:
        arm = H2H.ARMS[name]
        if not arm.is_quantized:
            continue
        for T in (256, 512, 1000):
            s, e = H2H.quantized_span(arm, budget, T)
            assert s == 4
            assert e % arm.block == 0, f"{name}: boundary {e} not a multiple of {arm.block}"
            assert e <= T
            # everything the mask keeps exact must be at least sink + window long
            assert T - e >= budget.retained(arm)[1]


def test_window_larger_than_document_quantizes_nothing():
    """A budget that does not fit the document must show up as 'nothing quantized', which the
    harness turns into an explicit MISSING cell rather than a fake BF16-identical arm."""
    T = 192
    budget = H2H.BUDGETS["native"]
    s, e = H2H.quantized_span(H2H.ARMS["sealkv_k4v2"], budget, T)
    assert e - s == 0
    assert H2H.effective_bytes_per_token(H2H.ARMS["sealkv_k4v2"], budget, T) == 512.0


# ============================================================================================
# SealKV encoder parity (fast vs SealKV's own reference)
# ============================================================================================
@NEEDS_SEALKV
@pytest.mark.parametrize("bits", [4, 2])
def test_fast_viterbi_matches_sealkv_reference(bits):
    """The harness's vectorised Viterbi is arithmetic on the same DP: same symbols, same
    scale, on random rows and on rows built to be full of exact ties."""
    cb = H2H.sk_load_codebook()
    torch.manual_seed(0)
    rows = torch.randn(4, 128, dtype=torch.float16)
    ties = torch.randint(-2, 3, (4, 128)).to(torch.float16)
    for batch in (rows, ties):
        fast = H2H.viterbi_quantize_fast(batch, cb, K=bits, T=128)
        ref = H2H.sk_trellis_ref.quantize(batch, cb, K=bits, T=128)
        assert torch.equal(fast, ref), f"K={bits}: fast Viterbi differs from sealkv.trellis_ref"


@NEEDS_SEALKV
def test_encode_residual_matches_sealkv_bits():
    """`sealkv_encode_residual` reproduces SealKV's own encode entry points bit for bit."""
    cb = H2H.sk_load_codebook()
    x = torch.randn(1, 1, 16, 128)
    for bits, role, ref_fn in (
        (4, "k", lambda r: H2H.sk_trellis.encode_residual_k4(r, cb, T=128)),
        (2, "k", lambda r: H2H.sk_trellis.encode_residual_2bit(r, cb, T=128, pack_fn=H2H.sk_codec3.pack_k2)),
        (2, "v", lambda r: H2H.sk_trellis.encode_residual_2bit(r, cb, T=128, pack_fn=H2H.sk_codec2.pack_v2)),
    ):
        c_fast, s_fast = H2H.sealkv_encode_residual(x, cb, bits, role, "fast")
        c_ref, s_ref = ref_fn(x)
        assert torch.equal(c_fast, c_ref), f"{bits}b/{role}: codes differ"
        assert torch.equal(s_fast, s_ref), f"{bits}b/{role}: scale differs"


# ============================================================================================
# codec round trips
# ============================================================================================
@NEEDS_SEALKV
def test_sealkv_roundtrip_leaves_window_untouched_and_orders_by_bits():
    torch.manual_seed(0)
    k = torch.randn(2, 256, D)
    v = torch.randn(2, 256, D)
    cb = H2H.sk_load_codebook()
    budget = H2H.BUDGETS["matched"]
    qend = H2H.quantized_span(H2H.ARMS["sealkv_k4v4"], budget, 256)[1]
    errs = {}
    for name in ("sealkv_k2v2", "sealkv_k4v2", "sealkv_k4v4"):
        arm = H2H.ARMS[name]
        kq, vq = H2H.sealkv_roundtrip_kv(k, v, arm.k_bits, arm.v_bits, qend, cb)
        assert kq.shape == k.shape and vq.shape == v.shape
        # everything at or after the block boundary is untouched (the BF16 window)
        assert torch.equal(kq[:, qend:, :], k[:, qend:, :])
        assert torch.equal(vq[:, qend:, :], v[:, qend:, :])
        err = float(((kq[:, :qend] - k[:, :qend]) ** 2).mean() +
                    ((vq[:, :qend] - v[:, :qend]) ** 2).mean())
        assert np.isfinite(err) and err > 0
        errs[name] = err
    assert errs["sealkv_k2v2"] > errs["sealkv_k4v2"] > errs["sealkv_k4v4"]


def test_manifold_roundtrip_orders_by_bits():
    torch.manual_seed(0)
    x = torch.randn(2, 256, D)
    errs = {}
    for name, bits in (("manifold_2b2b", 2), ("manifold_4b2b", 4), ("manifold_4b4b", 4)):
        vb = 2 if name == "manifold_4b2b" else bits
        kq = H2H.quant_manifold_wire(x, bits=bits, blk=H2H.MKV_BLOCK, sink=H2H.MKV_SINK)
        vq = H2H.quant_manifold_wire(x, bits=vb, blk=H2H.MKV_BLOCK, sink=H2H.MKV_SINK)
        assert kq.shape == x.shape
        errs[name] = float(((kq - x) ** 2).mean() + ((vq - x) ** 2).mean())
    assert errs["manifold_2b2b"] > errs["manifold_4b2b"] > errs["manifold_4b4b"]


def test_manifold_wire_roundtrip_is_deterministic():
    x = torch.randn(1, 128, D)
    a = H2H.quant_manifold_wire(x, bits=4)
    b = H2H.quant_manifold_wire(x, bits=4)
    assert torch.equal(a, b)


# ============================================================================================
# specs, docs, markdown
# ============================================================================================
def test_build_specs_dedupes_shared_manifold_configs():
    specs, key_map = H2H.build_specs(
        {b: [n for n in H2H.ARM_ORDER if H2H.ARMS[n].is_quantized] for b in H2H.BUDGET_ORDER},
        H2H.BUDGET_ORDER,
    )
    keys = [s["key"] for s in specs]
    assert len(keys) == len(set(keys))
    # ManifoldKV runs at 4+64 in both budgets, so each arm is one spec reused twice
    for name in ("manifold_2b2b", "manifold_4b2b", "manifold_4b4b"):
        assert key_map[(name, "matched")] == key_map[(name, "native")]
    if H2H.SEALKV_OK:
        # SealKV keeps 68 in `matched` and 384 in `native`, so it is two distinct specs
        for name in ("sealkv_k2v2", "sealkv_k4v2", "sealkv_k4v4"):
            assert key_map[(name, "matched")] != key_map[(name, "native")]


def test_build_docs_from_pretokenized_pack(tmp_path):
    """`build_docs` accepts an eval-pack style token-id document without a tokenizer."""
    pack = tmp_path / "pack.pt"
    torch.save({"eval_8k": [list(range(600)), list(range(600, 1200))],
                "eval_8k_domains": ["a", "b"]}, pack)
    texts = H2H.load_texts([f"pack:{pack}"], str(tmp_path))
    docs = H2H.build_docs(texts, tokenizer=None, max_tokens=256, limit=4)
    assert len(docs) == 4
    assert all(d["ntok"] <= 256 for d in docs)
    assert {d["domain"] for d in docs} == {"pack:a", "pack:b"}


def test_markdown_keeps_every_arm_and_flags_missing():
    """A cell that was not run must appear as MISSING, never as a dropped column."""
    models = {}
    for mid in ("m1", "m2"):
        cells = {b: {} for b in H2H.BUDGET_ORDER}
        for b in H2H.BUDGET_ORDER:
            for name in H2H.ARM_ORDER:
                cells[b][name] = {
                    "status": "ok", "kl_mean": 0.01, "kl_lo": 0.009, "kl_hi": 0.011,
                    "dce_mean": -0.002, "keyrec_mean": 42.0,
                }
        cells["native"]["sealkv_k2v2"] = {"status": "missing:sink+window(128+256)>=T(192)"}
        models[mid] = {"cells": cells, "domains": ["d"], "kind": "dense", "head_dim": 128,
                       "n_layers": 2, "n_kv_heads": 2, "note": ""}
    res = {"models": models, "budgets": H2H.BUDGET_ORDER, "limit": 1, "max_tokens": 192,
           "score_len": 32, "sealkv_encoder": "fast", "arms": H2H.ARM_ORDER}
    md = H2H.render_markdown(res)
    for name in H2H.ARM_ORDER:
        assert md.count(f"`{name}`") >= len(H2H.BUDGET_ORDER), f"{name} missing from a table"
    assert "MISSING:SINK+WINDOW" in md.upper()
    assert "0.01000" in md


# ============================================================================================
# end-to-end smoke run
# ============================================================================================
@pytest.fixture(scope="module")
def tiny_model_dir(tmp_path_factory):
    """A 2-layer, head_dim=128 Qwen2 with random weights plus a real tokenizer, so the whole
    harness (the part that matters: the attention patch and both codecs) can run on CPU in
    seconds without downloading a checkpoint."""
    transformers = pytest.importorskip("transformers")
    out = tmp_path_factory.mktemp("tiny-h2h")
    cfg = transformers.Qwen2Config(
        # vocab must match the tokenizer we ship with the fixture (gpt2's 50,257)
        vocab_size=50257, hidden_size=256, intermediate_size=512, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, head_dim=D,
        max_position_embeddings=2048, tie_word_embeddings=True,
    )
    torch.manual_seed(0)
    model = transformers.Qwen2ForCausalLM(cfg).eval()
    model.save_pretrained(out)
    try:
        tok = transformers.AutoTokenizer.from_pretrained("gpt2")
    except Exception as exc:  # pragma: no cover - depends on the local HF cache
        pytest.skip(f"no tokenizer available offline: {exc}")
    tok.save_pretrained(out)
    return str(out)


def test_smoke_two_documents(tiny_model_dir, tmp_path):
    """Two documents through every arm and both budgets, writing JSON + markdown."""
    out = tmp_path / "out"
    rc = H2H.main([
        "--models", tiny_model_dir,
        "--arms", ",".join(H2H.ARM_ORDER),
        "--budget", "both",
        "--limit", "2",
        "--max-tokens", "192",
        "--score-len", "64",
        "--docs-source", "local",
        "--dtype", "float32",
        "--threads", "8",
        "--verify-encoder-rows", "4",
        "--out-dir", str(out),
        "--tag", "smoke",
        "--quiet",
    ])
    assert rc == 0
    payload = json.loads((out / "smoke.json").read_text())
    mres = payload["models"][tiny_model_dir]
    assert mres["head_dim"] == D and mres["n_layers"] == 2
    assert len(mres["domains"]) == 2
    assert mres["cells"]["matched"]["bf16"]["kl_mean"] == 0.0
    for name in H2H.ARM_ORDER:
        cell = mres["cells"]["matched"][name]
        assert cell["status"] == "ok", f"matched/{name}: {cell['status']}"
        assert len(cell["per_doc_kl"]) == 2
        assert cell["kl_mean"] >= 0.0
    # at T=192 SealKV's native 128+256 window leaves nothing to quantize: an explicit MISSING
    if H2H.SEALKV_OK:
        for name in ("sealkv_k2v2", "sealkv_k4v2", "sealkv_k4v4"):
            assert mres["cells"]["native"][name]["status"].startswith("missing")
    md = (out / "smoke_table.md").read_text()
    assert "budget `matched`" in md and "budget `native`" in md
    assert "sealkv_k4v2" in md and "manifold_4b2b" in md
    # the byte accounting travelled into the JSON for the table to quote
    assert payload["accounting"][0]["arm"] == "bf16"
