# SealKV vs ManifoldKV -- offline head-to-head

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

