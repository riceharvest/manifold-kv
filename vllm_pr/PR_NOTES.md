# `manifold-kv` — pip-installable package + vLLM V1 out-of-tree plugin

This directory used to hold the November v1 prototype (`vllm_pr/manifold_kv/`: `BLK=256`,
`LAG=128`, FP8 scales, 256-token sub-blocks). **That prototype is gone.** Its wire format was
superseded by the v2 `B=64` format and it was never wired into a vLLM entry point, so it has
been replaced by the `manifold_kv/` package at the repository root.

> Note: `vllm_pr/` is listed in `.gitignore` as "legacy Nov 28 standalone prototype", so the
> deleted v1 files were never tracked and their removal leaves no diff. This note is the one
> file here that is force-added to git (`git add -f vllm_pr/PR_NOTES.md`) so that the migration
> story travels with the branch; the rest of the directory stays ignored. The v2 package lives
> at the repo root and is what the distribution ships.

## What ships now

| Item | Path | Notes |
| :--- | :--- | :--- |
| Distribution | `pyproject.toml` | `manifold-kv`, Apache-2.0, `requires-python >= 3.10`, `torch>=2.3`, extras `triton` / `vllm` / `dev` |
| Console script | `manifold-kv-serve` → `manifold_kv.serve:main` | also `python -m manifold_kv.serve` |
| vLLM entry point | `[project.entry-points."vllm.general_plugins"] manifold_kv = "manifold_kv.plugin:register"` | loaded by `vllm.plugins.load_general_plugins()` |
| Format | `manifold_kv/layout.py`, `manifold_kv/codec.py` | v2: `B=64` sub-blocks, FP16 rotated DC `mu_b`, 0-byte sign gate `g_t` in bit 15 of the FP16 scale |
| Kernels | `manifold_kv/kernels.py` | ported portable Triton v2 decode/scatter + pure-PyTorch fallback |
| Registration | `manifold_kv/plugin.py` | dtype ↔ preset mapping, registry, hook probing |
| Backend glue | `manifold_kv/vllm_backend.py` | `HAVE_VLLM`, page geometry, KV-cache specs, `MANIFOLD_KV` backend name |
| Tests | `tests/test_plugin.py` | runs with **no** vLLM installed |

## What replaced what

| v1 prototype (deleted) | v2 package |
| :--- | :--- |
| `vllm_pr/manifold_kv/layout.py` (BLK=256, LAG=128, FP8 scales) | `manifold_kv/layout.py` (`B=64`, FP16 DC + bit-15 gate, `PRESETS` incl. `manifold_4b2b`) |
| `vllm_pr/manifold_kv/kernels.py` (2-bit / 5-bit unpack only) | `manifold_kv/kernels.py` (2/3/4/5-bit, asymmetric K/V) |
| `vllm_pr/manifold_kv/vllm_backend.py` ("Phase 3" scaffold, not importable against a real vLLM) | `manifold_kv/vllm_backend.py` (`HAVE_VLLM`, page geometry from the layout, spec builders) |
| `vllm_pr/manifold_kv/plugin.py` (standalone, required `MANIFOLD_KV` env var by hand) | `manifold_kv/plugin.py` (real `vllm.general_plugins` entry point, idempotent, no-op without vLLM) |
| `vllm_pr/pyproject.toml` (`vllm-manifold-kv`, not installable as an integration) | root `pyproject.toml` (`manifold-kv`, extras, console script, entry point) |

## Install and use

```bash
pip install "manifold-kv[vllm]"
manifold-kv-serve Qwen/Qwen3-4B-Instruct-2507 --kv-cache-dtype manifold_4b2b
```

`--kv-cache-dtype` accepts every preset in `manifold_kv.layout.PRESETS`

| `--kv-cache-dtype` | K bits | V bits | B/head/token (`D=128`) | vs BF16 |
| :--- | :---: | :---: | :---: | :---: |
| `manifold_1b1b` | 1 | 1 | 44.0 | 11.64× |
| `manifold_2b1b` | 2 | 1 | 60.0 | 8.53× |
| `manifold_2b2b` | 2 | 2 | 76.0 | 6.74× |
| `manifold_3b2b` | 3 | 2 | 92.0 | 5.57× |
| `manifold_3b3b` | 3 | 3 | 108.0 | 4.74× |
| `manifold_4b2b` | 4 | 2 | 108.0 | 4.74× |
| `manifold_4b3b` | 4 | 3 | 124.0 | 4.13× |
| `manifold_4b4b` | 4 | 4 | 140.0 | 3.66× |
| `manifold_5b4b_fp16` | 5 | 4 | 156.0 | 3.28× |
| `manifold_5b5b_fp16` | 5 | 5 | 172.0 | 2.98× |

`manifold_4b2b` (asymmetric, K4V2) is 108.0 B/head/token = 3.375 bpw = 4.7407× over 512 B
BF16 K+V at `D=128`. Short spellings (`mkv_4b2b`, `manifold-4b2b`, upper case) normalise to the
canonical preset name.

## Registration path, and what it cannot do

1. **Pluggable `kv_cache_dtype` hook** — `register_kv_cache_dtype(...)` is probed in
   `vllm.config.cache`, `vllm.utils.torch_utils`, `vllm.v1.kv_cache_interface` and
   `vllm.quantization.utils`. Its call convention is detected with `inspect`
   (`(name, handler)`, `(name) -> decorator`, or `(handler)`), and `KVQuantMode.CUSTOM` is
   tagged onto the handler when the release exposes it.
2. **Documented fallback** — with no hook, `register()` adds the `manifold_*` names to
   `STR_DTYPE_TO_TORCH_DTYPE` so `--kv-cache-dtype manifold_4b2b` resolves to `torch.uint8`
   instead of raising inside `CacheConfig`. Packed pages still need a ManifoldKV attention
   implementation; the in-tree one is
   [`vllm-project/vllm#72859`](https://github.com/vllm-project/vllm/pull/72859).
3. **No vLLM installed** — `import manifold_kv.plugin` works, `register()` is a no-op returning
   `RegistrationResult(vllm_available=False, registered=(), reason=<install hint>)`, and
   `manifold-kv-serve` prints `pip install 'manifold-kv[vllm]'` and exits 2 rather than
   tracebacking.

Not verified here: no vLLM is installed in this environment, so both the hook path and the
fallback path are covered by stub-module tests only. A real end-to-end `vllm serve` run against
an installed vLLM remains to be done.

## Tests

```bash
pytest -q tests/test_plugin.py     # plugin registration, dtype→preset mapping, byte accounting, serve CLI
```

No GPU, no vLLM and no Triton needed for the packaging tests.
