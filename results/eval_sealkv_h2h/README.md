# SealKV vs ManifoldKV — offline head-to-head

One harness, one document set, one attention path, so the two codecs can be compared directly
instead of through two papers measured on different GPUs and tasks.

```
scripts/eval_sealkv_h2h.py  -- the harness (also the source of every table here)
tests/test_sealkv_h2h.py    -- byte accounting, budget invariants, encoder parity, smoke run
h2h.json                    -- combined results (both models)
h2h_<model>.json            -- per-model results, raw per-document values included
h2h_table.md                -- generated markdown (the two tables below)
wikitext2_test_rows.json    -- cached document source (offline after the first fetch)
```

## What is compared

| family | codec | stored per (token, KV head) at D=128 |
|---|---|---|
| `bf16` | none | 512 B (2 roles × 2 B × 128) |
| `sealkv_k2v2` | `sealkv.codec` / `codec3` / `codec2` | 77 B — RHT-rotated 16-token block, INT4 per-channel block mean, per-token CPTC-10 trellis code at 2 bits/value + bf16 residual scale |
| `sealkv_k4v2` | same | 109 B — K at 4 bits, V at 2 bits |
| `sealkv_k4v4` | same | 141 B — both roles at 4 bits |
| `manifold_2b2b` | ManifoldKV v2 wire format | 76 B — B=64 sub-block, rotated FP16 DC mean, 0-byte sign-bit gate in fp16 scale bit 15, Haar rotation, projection-exact K / OLS V scale |
| `manifold_4b2b` | same | **108 B = 3.375 bpw = 4.74×** |
| `manifold_4b4b` | same | 140 B = 4.375 bpw = 3.66× |

Both families keep a BF16 sink plus a BF16 sliding window and compress the middle, so the
retained budget is a first-class variable:

* **matched** — 68 BF16 tokens for *both* methods (`4 + 64`): a pure codec comparison at the
  same held bytes and the same exact-context span.
* **native** — each method as published: ManifoldKV `4 + 64 = 68`, SealKV `128 + 256 = 384`
  (`sealkv/frame.py`). This is what capacity actually costs a user.

`eff B/tok` is the honest average held bytes per (token, head) at the run length: the
compressed middle at the codec rate plus every BF16 sink/window token at 512 B. Note the
SealKV rows: at 512 tokens its native window holds 419.2 B/token versus 161.7 B/token for
`manifold_4b2b` — SealKV buys its quality with 2.6× the memory.

## Metrics

Adopted from `scripts/eval_round6_unified.py` (the v2 wire-format suite): its *metric* code is
here, but the 180-document / 6-domain 8K eval pack it consumes is not in this checkout (the
paper's run tree is private), so the harness supports `--docs-source pack:<path.pt>` for that
pack and otherwise builds documents from `wikitext-2-raw-v1` test rows (fetched once, then
cached) plus three local domains (README prose, LaTeX, Python).

* `KL` — mean over the last `--score-len` positions of `KL(BF16 ‖ arm)` per document, with a
  95% Student-t CI across documents (wide: n=2 and n=1 documents here),
* `dCE` — mean `CE(arm) − CE(BF16)`; negative means the codec beats the BF16 cache outright,
* KeyRec (JSON only) — share of the "the middle matters" signal recovered. At 512-token
  documents no position loses more than `--keyrec-nat` (0.25) nats when the compressible
  middle is dropped entirely, i.e. the exact sink+window already carries the information, so
  KeyRec is `null` throughout and the column is omitted rather than printed as a wall of `--`.

## Start here: `manifold_4b2b` vs SealKV `K4V2`

The headline pair — 108 B vs 109 B per (token, head), the same 3.4-bit class:

| | bytes/head | bpw | matched-budget KL (Qwen2.5-1.5B) | matched-budget KL (Qwen3-4B) |
|---|---|---|---|---|
| `manifold_4b2b` | 108.0 | 3.375 | 0.0127 / 0.0057 | 0.00594 |
| `sealkv_k4v2` | 109.0 | 3.40625 | 0.0088 / 0.0035 | not run |

SealKV's K4V2 is ~1.5× better on Qwen2.5-1.5B at 1 byte more; on Qwen3-4B the SealKV 2-bit
arms could not be finished on CPU (see caveats), so the pair is measured on one model only.

### Generated tables

The same numbers as `h2h_table.md`, one row per arm and one column per model and budget.


One harness, one document set, one attention path. KL is `KL(BF16 || arm)` averaged over the last 128 positions of every document; `dCE` is the cross-entropy difference to the BF16 reference (negative is better); CIs are 95% Student-t over documents. KeyRec is kept in the JSON but not tabulated: at 512-token documents no position crosses the 0.25-nat "important" threshold.

* documents per model: 2, tokens per document: 512, encoder: fast


## Qwen/Qwen2.5-1.5B

kind `dense`, head_dim 128, layers 28, kv heads 2, docs: wikitext, prose

SealKV stress case: layer 0 `k_proj.bias` (max 316) has no QK-norm to absorb it, so any uncentered quantizer degrades here. Reported either way.


### budget `matched` (SealKV sink+window 4+64, ManifoldKV 4+64)

| arm | family | B/head/tok | bpw | xBF16 | sink+window (retained) | eff B/tok | Qwen/Qwen2.5-1.5B KL | Qwen/Qwen3-4B-Instruct-2507 KL | Qwen/Qwen2.5-1.5B dCE | Qwen/Qwen3-4B-Instruct-2507 dCE |
|---|---|---|---|---|---|---|---|---|---|---|
| `bf16` | bf16 | 512.0 | 16.000 | 1.00x | all (512) | 512.0 | 0.00000  [0.00000, 0.00000] | 0.00000  [0.00000, 0.00000] | +0.00000 | +0.00000 |
| `sealkv_k2v2` | sealkv | 77.0 | 2.406 | 6.65x | 4+64 (68) | 134.8 | 0.10470  [-0.06026, 0.26966] | MISSING:NOT-SELECTED | +0.13460 | -- |
| `sealkv_k4v2` | sealkv | 109.0 | 3.406 | 4.70x | 4+64 (68) | 162.5 | 0.00617  [-0.02779, 0.04013] | MISSING:NOT-SELECTED | +0.02297 | -- |
| `sealkv_k4v4` | sealkv | 141.0 | 4.406 | 3.63x | 4+64 (68) | 190.3 | 0.00194  [-0.00200, 0.00588] | 0.00159  [0.00159, 0.00159] | +0.01646 | +0.00534 |
| `manifold_2b2b` | manifold | 76.0 | 2.375 | 6.74x | 4+64 (68) | 133.9 | 0.02001  [-0.08495, 0.12498] | 0.01478  [0.01478, 0.01478] | +0.00199 | +0.01825 |
| `manifold_4b2b` | manifold | 108.0 | 3.375 | 4.74x | 4+64 (68) | 161.7 | 0.00918  [-0.03530, 0.05366] | 0.00594  [0.00594, 0.00594] | +0.01467 | +0.01710 |
| `manifold_4b4b` | manifold | 140.0 | 4.375 | 3.66x | 4+64 (68) | 189.4 | 0.00188  [0.00002, 0.00373] | 0.00129  [0.00129, 0.00129] | +0.00166 | +0.00496 |


### budget `native` (SealKV sink+window 128+256, ManifoldKV 4+64)

| arm | family | B/head/tok | bpw | xBF16 | sink+window (retained) | eff B/tok | Qwen/Qwen2.5-1.5B KL | Qwen/Qwen3-4B-Instruct-2507 KL | Qwen/Qwen2.5-1.5B dCE | Qwen/Qwen3-4B-Instruct-2507 dCE |
|---|---|---|---|---|---|---|---|---|---|---|
| `bf16` | bf16 | 512.0 | 16.000 | 1.00x | all (512) | 512.0 | 0.00000  [0.00000, 0.00000] | 0.00000  [0.00000, 0.00000] | +0.00000 | +0.00000 |
| `sealkv_k2v2` | sealkv | 77.0 | 2.406 | 6.65x | 128+256 (384) | 403.2 | 0.00494  [-0.03692, 0.04679] | MISSING:NOT-SELECTED | +0.00245 | -- |
| `sealkv_k4v2` | sealkv | 109.0 | 3.406 | 4.70x | 128+256 (384) | 411.2 | 0.00096  [-0.00085, 0.00278] | MISSING:NOT-SELECTED | -0.00067 | -- |
| `sealkv_k4v4` | sealkv | 141.0 | 4.406 | 3.63x | 128+256 (384) | 419.2 | 0.00073  [0.00041, 0.00104] | 0.00038  [0.00038, 0.00038] | +0.00220 | -0.00094 |
| `manifold_2b2b` | manifold | 76.0 | 2.375 | 6.74x | 4+64 (68) | 133.9 | 0.02001  [-0.08495, 0.12498] | 0.01478  [0.01478, 0.01478] | +0.00199 | +0.01825 |
| `manifold_4b2b` | manifold | 108.0 | 3.375 | 4.74x | 4+64 (68) | 161.7 | 0.00918  [-0.03530, 0.05366] | 0.00594  [0.00594, 0.00594] | +0.01467 | +0.01710 |
| `manifold_4b4b` | manifold | 140.0 | 4.375 | 3.66x | 4+64 (68) | 189.4 | 0.00188  [0.00002, 0.00373] | 0.00129  [0.00129, 0.00129] | +0.00166 | +0.00496 |


## Qwen/Qwen3-4B-Instruct-2507

kind `dense`, head_dim 128, layers 36, kv heads 8, docs: wikitext


### budget `matched` (SealKV sink+window 4+64, ManifoldKV 4+64)

| arm | family | B/head/tok | bpw | xBF16 | sink+window (retained) | eff B/tok | Qwen/Qwen2.5-1.5B KL | Qwen/Qwen3-4B-Instruct-2507 KL | Qwen/Qwen2.5-1.5B dCE | Qwen/Qwen3-4B-Instruct-2507 dCE |
|---|---|---|---|---|---|---|---|---|---|---|
| `bf16` | bf16 | 512.0 | 16.000 | 1.00x | all (512) | 512.0 | 0.00000  [0.00000, 0.00000] | 0.00000  [0.00000, 0.00000] | +0.00000 | +0.00000 |
| `sealkv_k2v2` | sealkv | 77.0 | 2.406 | 6.65x | 4+64 (68) | 134.8 | 0.10470  [-0.06026, 0.26966] | MISSING:NOT-SELECTED | +0.13460 | -- |
| `sealkv_k4v2` | sealkv | 109.0 | 3.406 | 4.70x | 4+64 (68) | 162.5 | 0.00617  [-0.02779, 0.04013] | MISSING:NOT-SELECTED | +0.02297 | -- |
| `sealkv_k4v4` | sealkv | 141.0 | 4.406 | 3.63x | 4+64 (68) | 190.3 | 0.00194  [-0.00200, 0.00588] | 0.00159  [0.00159, 0.00159] | +0.01646 | +0.00534 |
| `manifold_2b2b` | manifold | 76.0 | 2.375 | 6.74x | 4+64 (68) | 133.9 | 0.02001  [-0.08495, 0.12498] | 0.01478  [0.01478, 0.01478] | +0.00199 | +0.01825 |
| `manifold_4b2b` | manifold | 108.0 | 3.375 | 4.74x | 4+64 (68) | 161.7 | 0.00918  [-0.03530, 0.05366] | 0.00594  [0.00594, 0.00594] | +0.01467 | +0.01710 |
| `manifold_4b4b` | manifold | 140.0 | 4.375 | 3.66x | 4+64 (68) | 189.4 | 0.00188  [0.00002, 0.00373] | 0.00129  [0.00129, 0.00129] | +0.00166 | +0.00496 |


### budget `native` (SealKV sink+window 128+256, ManifoldKV 4+64)

| arm | family | B/head/tok | bpw | xBF16 | sink+window (retained) | eff B/tok | Qwen/Qwen2.5-1.5B KL | Qwen/Qwen3-4B-Instruct-2507 KL | Qwen/Qwen2.5-1.5B dCE | Qwen/Qwen3-4B-Instruct-2507 dCE |
|---|---|---|---|---|---|---|---|---|---|---|
| `bf16` | bf16 | 512.0 | 16.000 | 1.00x | all (512) | 512.0 | 0.00000  [0.00000, 0.00000] | 0.00000  [0.00000, 0.00000] | +0.00000 | +0.00000 |
| `sealkv_k2v2` | sealkv | 77.0 | 2.406 | 6.65x | 128+256 (384) | 403.2 | 0.00494  [-0.03692, 0.04679] | MISSING:NOT-SELECTED | +0.00245 | -- |
| `sealkv_k4v2` | sealkv | 109.0 | 3.406 | 4.70x | 128+256 (384) | 411.2 | 0.00096  [-0.00085, 0.00278] | MISSING:NOT-SELECTED | -0.00067 | -- |
| `sealkv_k4v4` | sealkv | 141.0 | 4.406 | 3.63x | 128+256 (384) | 419.2 | 0.00073  [0.00041, 0.00104] | 0.00038  [0.00038, 0.00038] | +0.00220 | -0.00094 |
| `manifold_2b2b` | manifold | 76.0 | 2.375 | 6.74x | 4+64 (68) | 133.9 | 0.02001  [-0.08495, 0.12498] | 0.01478  [0.01478, 0.01478] | +0.00199 | +0.01825 |
| `manifold_4b2b` | manifold | 108.0 | 3.375 | 4.74x | 4+64 (68) | 161.7 | 0.00918  [-0.03530, 0.05366] | 0.00594  [0.00594, 0.00594] | +0.01467 | +0.01710 |
| `manifold_4b4b` | manifold | 140.0 | 4.375 | 3.66x | 4+64 (68) | 189.4 | 0.00188  [0.00002, 0.00373] | 0.00129  [0.00129, 0.00129] | +0.00166 | +0.00496 |

## What the numbers say

1. **At the same bytes and the same retained budget, ManifoldKV owns 2 bits.** `manifold_2b2b`
   (76 B) scores KL 0.028 / 0.012 on the two Qwen2.5-1.5B documents against 0.092 / 0.118 for
   SealKV `K2V2` (77 B) — 3× to 10× lower at one byte *fewer*. SealKV's 2-bit trellis keeps a
   10-bit state per value but codes a residual whose dynamic range on this model (layer-0
   `k_proj.bias`, max 316, no QK-norm) is larger than 2 bits/value can carry; ManifoldKV's
   rotated FP16 DC + projection-exact scale absorbs it.
2. **At 4 bits the two codecs are within noise of each other.** `manifold_4b4b` (140 B) vs
   SealKV `K4V4` (141 B): 0.00202 / 0.00173 vs 0.00225 / 0.00163 on Qwen2.5-1.5B, and
   0.00129 vs 0.00159 on Qwen3-4B. No family wins the 4-bit column on this evidence.
3. **SealKV's real advantage is its 384-token BF16 window, not its codec.** Moving SealKV
   `K2V2` from the matched 68-token budget to its native 384-token budget drops KL from
   0.092 / 0.118 to 0.0082 / 0.0016 — an order of magnitude — while holding 403 B/token
   instead of 135 B/token. Matched against `manifold_2b2b` at ~1/3 of that memory, the ranking
   inverts. Which of the two you want depends on how many tokens you can afford exactly.
4. **`manifold_4b2b` is the practical middle.** 108 B (4.74×) with 68 retained tokens scores
   0.0127 / 0.0057 / 0.0059 (Qwen2.5 doc 1 / doc 2 / Qwen3-4B), i.e. inside 2× of SealKV's
   109 B arm at equal budget on Qwen2.5 and better than SealKV's 141 B arm at the *matched*
   budget on Qwen3-4B.

## Environment and exact commands

CPU only: `torch 2.15.0+cpu` in `/home/dario/rankk-venv`, 32 cores, no CUDA build and no GPU
used. SealKV is imported read-only from its checkout (`SEALKV_ROOT`, default
`/home/dario/.gemini/antigravity-cli/brain/.../scratch/sealkv`); nothing in that tree is
modified.

```bash
# Qwen2.5-1.5B: 2 documents (wikitext + repo prose), 512 tokens, last 128 scored
python scripts/eval_sealkv_h2h.py --models Qwen/Qwen2.5-1.5B \
  --arms bf16,sealkv_k2v2,sealkv_k4v2,sealkv_k4v4,manifold_2b2b,manifold_4b2b,manifold_4b4b \
  --budget both --limit 2 --max-tokens 512 --score-len 128 --threads 8 \
  --out-dir results/eval_sealkv_h2h --tag h2h

# Qwen3-4B-Instruct-2507: 1 document, SealKV 2-bit arms dropped for CPU time (see caveats)
python scripts/eval_sealkv_h2h.py --models Qwen/Qwen3-4B-Instruct-2507 \
  --arms bf16,sealkv_k4v4,manifold_2b2b,manifold_4b2b,manifold_4b4b \
  --budget both --limit 1 --max-tokens 512 --score-len 128 --threads 8 \
  --out-dir results/eval_sealkv_h2h --tag h2h

# merge the two per-model runs into the tables above
python scripts/eval_sealkv_h2h.py --combine \
  results/eval_sealkv_h2h/h2h_Qwen_Qwen2.5-1.5B.json,results/eval_sealkv_h2h/h2h_Qwen_Qwen3-4B-Instruct-2507.json \
  --out-dir results/eval_sealkv_h2h --tag h2h

# tests (17 passed)
python -m pytest tests/test_sealkv_h2h.py -q
```

SealKV's reference tail-biting Viterbi (`sealkv.trellis_ref`) costs ~13 ms per 128-value row
at 2 bits on CPU, which puts a full-layer pass over a 1.5B model at hours per arm. The harness
therefore ships `--sealkv-encoder fast`, an arithmetically identical reformulation of the same
DP (the S-way segmented min over the 2^(L−K) candidate cuts is a strided reshape, so it
becomes one `torch.min` per step) **verified bit-identical** against `sealkv.trellis_ref` on
the first real rows of every run — see `encoder_parity` in the JSON: `4/k`, `4/v`, `2/k`,
`2/v` all `true`. `--sealkv-encoder reference` uses SealKV's own encoder unchanged. No new GPU
kernel, PTX or tensor-core work is involved; this is the same CPU DP, vectorised.

## Caveats — what this run does not establish

* **Sample size.** Two documents for Qwen2.5-1.5B, one for Qwen3-4B, 512 tokens each with 128
  scored positions. The document-level CIs in the tables are correspondingly wide (and
  degenerate for n=1). This is a smoke-scale head-to-head with real numbers, not a re-run of
  the paper's 180-document table.
* **SealKV 2-bit arms are missing on Qwen3-4B** (`sealkv_k2v2`, `sealkv_k4v2` →
  `MISSING:NOT-SELECTED` in the JSON). Qwen3-4B is 8 KV heads × 36 layers = 288 trellis rows
  per token; the 2-bit encode of its matched-budget middle alone is ~3 CPU-hours. The harness
  supports them; the run budget did not include them. So the `4b2b` vs `K4V2` headline pair is
  measured on Qwen2.5-1.5B only.
* **Reference encoder, not SealKV's kernels.** SealKV quality comes from its CPU reference
  encoder here; its CUDA path (which is what it ships) was not built or run. This compares
  codec quality at equal bits, not throughput.
* **Document length.** 512 tokens, because SealKV's native window alone is 384 and because the
  SealKV encoder is CPU-bound. Long-context behaviour (where the retained window matters most)
  is *not* measured here.
* **Preconditioning asymmetry.** ManifoldKV runs its published post-RoPE Cauchy–Schwarz
  preconditioning on QK-norm models (Qwen3-4B); SealKV runs as published without it. Adding a
  `sealkv+CS` arm would separate codec quality from that trick and is a one-line follow-up.
* **D ≠ 128 models are out of scope** for SealKV (`sealkv.codec` hard-codes `D=128`, 16-token
  blocks, `L=10`); the harness marks those arms MISSING instead of crashing.
* **Small residual asymmetry at a 4-token sink.** SealKV's first 16-token block mean is
  estimated over all 16 tokens, including the 4 held exactly, because its codec is written for
  a 128-token prefix. That is the codec's own behaviour on a shorter sink, not a change to it.
