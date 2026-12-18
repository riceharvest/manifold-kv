# ManifoldKV: Training-Free 2–5 Bit KV-Cache Compression via Gated FP16 Block DC, Algebraic $E_8$ / `S4D-2b` Lattices, and Native FP8-MMA Decode

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/main.pdf)
[![vLLM PR](https://img.shields.io/badge/vLLM-PR%20%2372859-0072B2.svg)](https://github.com/vllm-project/vllm/pull/72859)
[![SGLang PR](https://img.shields.io/badge/SGLang-PR%20%2356384-1f77b4.svg)](https://github.com/sgl-project/sglang/pull/56384)
[![llama.cpp PR](https://img.shields.io/badge/llama.cpp-PR%20%2334119-2ca02c.svg)](https://github.com/ggml-org/llama.cpp/pull/34119)
[![xe-serve PR](https://img.shields.io/badge/xe--serve-PR%20%2399-0071c5.svg)](https://github.com/SergiioB/xe-serve/pull/99)
[![Lean 4](https://img.shields.io/badge/Lean%204-10%20Theorems%20Verified-6f42c1.svg)](lean/ManifoldKV.lean)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

**ManifoldKV** is a formally verified (**10 machine-checked Lean 4 theorems**, `1,749` lines, `0 sorry`s), training-free, zero-calibration **2–5 bit paged KV-cache compressor** (`6.74×`–`2.98×` at `D=128`; `7.01×` at `D=512`) that beats OCP `MXFP4` and Blackwell `NVFP4` on 180/180 documents at 4-bit, beats `TurboQuant` (`+CS, _nc`) across **6 modern architectures from 1.7B to 31.3B spanning `D ∈ {128, 256, 512}`** (by up to **`19.7×` KL** on `Qwen3-30B-A3B`), beats official 1024-state Viterbi **`SealKV`** (`Dao-AILab/sealkv-kv-quant-inference`) by **`1.50×–1.61×` KL** at 2 bits (while avoiding SealKV's **`1,237×` MSE collapse** at `μ=+316` and hardcoded `D=128` limit), and runs **faster than native `FP8` KV** (`1.08×–2.22×`) up to **`B=1024`** (`16.8M` active KV tokens on 96 GB Blackwell `sm_120`, where BF16 OOMs) and **faster than BF16 FlashAttention-2** across all bit-widths in production vLLM serving.

---

## Upstream Inference Engine PRs (Hyper-Optimized for ManifoldKV v3)

| Engine | PR / Issue | Formats & Hyper-Optimizations | Verified Hardware & Measured Results |
| :--- | :--- | :--- | :--- |
| **vLLM** | [vllm-project/vllm#72859](https://github.com/vllm-project/vllm/pull/72859) | In-tree V1 backend (`manifold_s4d_2b2b`, `2b2b`, `4b4b`, `5b5b_fp16`), `head_size=512`, $O(N)$ prefix-sum subblock planner (`0` DC fallbacks), cached `R_v^T`, streaming 4-way planar FP16-LUT + `exp2`, SM-aware split-K, `sm_89+` FP8-MMA (`M≥32`), `BlockPool` tails | **Live L4 (`sm_89`, `Qwen2.5-1.5B` `B=32, L=2048`):** **all 4 modes beat BF16 FA2** (`+2.0%`–`+18.2%` decode, `3.02×`–`6.84×` pool, **`82/82` tests**); **Blackwell `sm_120`:** `T=16K, B=256`: `2b` `1.65 ms` (`1.67×`/FP8), `S4D` `1.86 ms` (`1.48×`), `4b` `2.27 ms` |
| **SGLang** | [sgl-project/sglang#56384](https://github.com/sgl-project/sglang/pull/56384) | RadixAttention backend (`manifold_s4d_2b2b`, `2b2b`, `4b4b`, `5b5b_fp16`), `D=512`, full prefill+decode CUDA graphs + eager sink map, cached `R_v^T`, streaming 4-way FP16-LUT + `exp2`, SM-aware split-K, `sm_89+` FP8-MMA | **Live L4 (`sm_89`, `Qwen2.5-1.5B` `B=32, L=2048`):** **all 4 modes beat BF16 FlashInfer** (`+1.4%`–`+11.4%` decode, `2.95×`–`6.67×` pool, **`5/5` tests**); **Blackwell `sm_120`:** `S4D` `1.84 ms` (`1.49×`/FP8; `1.56 ms` prefetch), `4b` `2.23 ms` |
| **xe-serve** | [SergiioB/xe-serve#99](https://github.com/SergiioB/xe-serve/pull/99) | `--kv-quant manifold_s4d2b`, **0-SLM** 16-lane `intel_sub_group_shuffle` BF16 decoders (`1 GRF/lane` 2b, `2 GRFs/lane` S4D-2b), $G$-safe packed-BF16 SLM LUTs (`3b..5b`), `k8v4` sync | **Intel Xe2 (`bmg_g21` & `bmg_g31` + SPIR-V):** **`48/48` (256-GRF) + `40/48` (128-GRF)** `0`-spill CI gate; **live `Qwen4-35B-A3B` 256K batch scaling:** `manifold_2b` **`336.8 tok/s` (`11.2×` BF16, `B_max=10`)**, `4b` **`250.9 tok/s` (`8.3×`)**, `5b` **`213.3 tok/s`** |
| **TensorFold** | [ashhart/TensorFold#7178](https://github.com/ashhart/TensorFold/pull/7178) ([RFC #7177](https://github.com/ashhart/TensorFold/issues/7177)) | `Format.manifold_s4d_2b`, prepacked `kS4dShapes16Fp8` + 2-op SWAR sign spread (`1.96×` speedup), CUDA warp-register `WarpLutFp8<2..5>` & `WarpLutS4dFp8` (`16–24` regs) | **`nvcc` `sm_89` (`0` spills, 15 kernels, `262K×256D` HBM):** `2b` `247.7`, `s4d_2b` `224.0`, `3b` `245.3`, `4b` `243.6`, **`5b` `242.9 GB/s`** (`26.09 dB` SQNR); `Qwen2.5` `s4d_2b` `-42.1%` KL vs `2b` |
| **llama.cpp** | [ggml-org/llama.cpp#34119](https://github.com/ggml-org/llama.cpp/pull/34119) | `GGML_TYPE_MKV2`/`MKV4`, vectorized `ggml_vec_dot_mkv{2,4}_f32` for **AVX-512**, **AVX2+FMA**, and **ARM64 NEON** (in-register LUTs, zero gathers) | **x86_64 AVX2+FMA:** **`10.91×`** `mkv2` / **`4.20×`** `mkv4` (`≤6.7e-6`); **live CPU `LFM3-1.7B`:** `mkv4` `12.40 tok/s` (`>` `q8_0` `12.11 tok/s`, exact `f16` token match); `Qwen3-4B` exact `f16` match |
| **Strata** | [Niko1221/Strata#8855](https://github.com/Niko1221/Strata/pull/8855) | `--kv manifold_{2b,3b,4b,5b}` (FWHT-256 + Lloyd-Max) + exact 4-token FP16 sinks across CPU, CUDA, and SYCL | x86_64 CPU, RTX 3060 (`sm_86`), Intel Arc Pro B70 SYCL |

---

## ManifoldKV v3 — Enterprise Proofs, `E8` / `S4D-2b` Lattices (`1.7B–31.3B`), SealKV Head-to-Head & Blackwell `B=1024` Roofline

<p align="center">
  <img src="paper/figs/fig5_v3_6model_pareto.png" alt="ManifoldKV v3 6-Model Pareto Frontier across 1.7B-31.3B and D=128/256/512" width="100%">
</p>

<p align="center">
  <img src="paper/figs/fig6_v3_highbatch_roofline.png" alt="ManifoldKV v3 High-Batch Roofline on L4 and Blackwell sm_120 plus Bias-316 Resilience Audit" width="100%">
</p>

- **10 Machine-Checked Lean 4 Theorems ([lean/ManifoldKV.lean](lean/ManifoldKV.lean), `1,749` lines, `0 sorry`s):** Formally proves structured-manifold Shannon-lower-bound violation over TurboQuant's $\mathbb{S}^{d-1}$ bound, strict Zador lattice hierarchy $C(E_8) < C(D_4) < C(A_2) < C(\mathbb{Z})$ over 2D `HayateQuant`, forward softmax $\mathrm{KL} \le \frac{3}{4}\mathrm{Var}_p(\epsilon)$, extreme-value long-context retrieval scaling, IEEE-754 FP16 vs. FP8/INT4 DC non-collapse (Theorem 5), native FP8-MMA Key & Value DC-bias immunity, and super-high-batch (`B ≥ 1024`) enterprise serving (`tail_dtype="fp8"`, APC/CP, RDMA PD-disaggregation, MTP rollback, Best-of-$N$ CoW).
- **Hardware-Fast `S4D-2b` & Algebraic `E8` Voronoi (`1.7B → 31.3B`, `D ∈ {128, 256, 512}`):** At identical `76/148/292 B/head/tok` budgets (`6.74×/6.92×/7.01×`), `S4D-2b` packs 4 signed coordinates per byte with a 1-KB FP8 / 2-KB FP16 L1 LUT (zero Viterbi DP, zero runtime lattice reductions) — beating 8D `E8`, v2 scalar, `TurboQuant-2b` (by **`19.7×` KL** on `Qwen3-30B-A3B`), and official 1024-state Viterbi **`SealKV`** (`Dao-AILab/sealkv-kv-quant-inference`) by **`1.61×` KL** on `Qwen3-8B` (`0.02054` vs. `0.03300`) and **`1.50×` KL** on `Qwen3-30B-A3B` (`0.01869` vs. `0.02802`), while scaling natively to `Qwen3.8-27B` (`D=256`: `0.00712`, `-32.7%` vs. scalar) and `Gemma-4-31B-it` (`D=512`: `0.45601`, `-12.9%` vs. scalar) where SealKV is unsupported (`D=128` hardcoded) and avoiding SealKV's **`1,237×` MSE collapse** (`122.13` vs. `0.0988`) under `Qwen2.5`'s `μ=+316` bias.
- **Native FP8-MMA & 4-Way Planar Decode Beating Native `FP8` up to `B=1024`:** Verified on NVIDIA L4 (`sm_89`, `0` register spills) and 96 GB Blackwell RTX PRO 6000 (`sm_120`, `0` `compute-sanitizer` errors, `0.056%–0.171%` error at `bias=+316/-190`), beating native `FP8` by **`1.08×–2.22×`** across every HBM-bound batch up to `B=1024, T=16K` (`16.8M` active KV tokens where BF16 OOMs even on 96 GB VRAM), plus **150 SHA-256 golden cross-engine conformance vectors** ([results/conformance_v2/manifest.json](results/conformance_v2/manifest.json)). Full ledger: [results/paper_v3_findings.md](results/paper_v3_findings.md).

### Live End-to-End Serving & Cross-Engine Batch Scaling (`vLLM#72859`, `SGLang#56384`, `TensorFold#7178`, `xe-serve#99`)

<p align="center">
  <img src="paper/figs/fig8_v3_live_engines_e2e.png" alt="Live Cross-Engine Serving (vLLM & SGLang), Blackwell sm_120 PR Scaling vs Native FP8, and TensorFold All-Bit-Width HBM Bandwidth" width="100%">
</p>

| `kv_cache_dtype` (`Qwen2.5-1.5B`, `B=32, L=2048, +64`, L4) | vLLM KV Pool | vLLM Decode (`32×64`) | vLLM vs BF16 FA2 | SGLang KV Pool | SGLang Decode (`32×64`) | SGLang vs FlashInfer | Greedy `17*23` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `auto` (BF16) | `561K` (`1.00×`) | `24.24 ms/st` (`1,320 t/s`) | `1.00×` | `539K` (`1.00×`) | `22.99 ms/st` (`1,392 t/s`) | `1.00×` | `391` |
| **`manifold_5b5b_fp16`** | **`1.70M` (`3.02×`)** | **`23.66 ms/st` (`1,352 t/s`)** | **`+2.4%`** | **`1.59M` (`2.95×`)** | **`22.67 ms/st` (`1,412 t/s`)** | **`+1.4%`** | Exact match |
| **`manifold_4b4b`** | **`2.08M` (`3.71×`)** | **`20.51 ms/st` (`1,560 t/s`)** | **`+18.2%`** | **`1.95M` (`3.62×`)** | **`21.73 ms/st` (`1,473 t/s`)** | **`+5.8%`** | Exact match |
| **`manifold_2b2b`** | **`3.84M` (`6.84×`)** | **`22.79 ms/st` (`1,404 t/s`)** | **`+6.4%`** | **`3.60M` (`6.67×`)** | **`20.63 ms/st` (`1,551 t/s`)** | **`+11.4%`** | Exact match |
| **`manifold_s4d_2b2b`** | **`3.84M` (`6.84×`)** | **`23.77 ms/st` (`1,346 t/s`)** | **`+2.0%`** | **`3.60M` (`6.67×`)** | **`22.43 ms/st` (`1,426 t/s`)** | **`+2.5%`** | Exact match |

### Live 35B MoE Multi-Slot Long-Context Batch Scaling (`Qwen4-35B-A3B` in `xe-serve`, 64K / 128K / 256K on Single 30.3 GiB Arc Pro B70)

<p align="center">
  <img src="paper/figs/fig7_v3_batch_scaling_xeserve.png" alt="Empirical Multi-Slot Batch Decode Scaling on Qwen4-35B-A3B across 64K, 128K, and 256K Contexts" width="100%">
</p>

| KV Quant Mode | 64K $B_{\max}$ | 64K Peak (`tok/s`) | 128K $B_{\max}$ | 128K Peak (`tok/s`) | 256K $B_{\max}$ | 256K Peak (`tok/s`) | 256K vs BF16 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bf16` | `7` | `208.8` | `3` | `161.8` | `1` | `30.1` | `1.0×` |
| `int8` | `12` | `424.6` | `6` | `296.8` | `3` | `210.9` | `7.0×` |
| `int4` | `18` | `343.1` | `10` | `290.0` | `5` | `199.6` | `6.6×` |
| **`manifold_5b`** | **`16`** | **`384.9`** | **`9`** | **`305.3`** | **`5`** | **`213.3`** | **`7.1×`** (beats `int8`/`int4`) |
| **`manifold_4b`** | **`19`** | **`418.4`** | **`11`** | **`327.6`** | **`6`** | **`250.9`** | **`8.3×`** |
| **`manifold_3b`** | **`22`** | **`406.0`** | **`14`** | **`338.3`** | **`7`** | **`273.9`** | **`9.1×`** |
| **`manifold_2b`** | **`27`** | **`579.8`** | **`18`** | **`465.3`** | **`10`** | **`336.8`** | **`11.2×`** (`10×` concurrency) |

---

## Headline Results

### 1. Six-Model Rate–Distortion Pareto (180 Held-Out 8K Documents vs. 8 Zero-Handicap Baselines)

<p align="center">
  <img src="paper/figs/fig2_v2_pareto.png" alt="ManifoldKV 6-Model Bit-Exact Wire-Format Rate-Distortion Pareto" width="100%">
</p>

- **46/48 mean-KL wins (45/48 Holm-significant)** at 2 bits (`76 B/head = 6.74×` @ `D=128`; `148 B/head = 6.92×` @ `D=256`, smaller than KIVI-2b's `80 B`) across 6 native-BF16 models (**4 dense Transformers** incl. 8B `Llama-3.1-8B` and `Qwen3-8B`, plus **2 hybrids** `LFM3-1.7B` and `Qwen3.5-4B`) against 8 zero-handicap baselines — including equal-byte unbiased `TQ+DC+CS+_nc`, MLSys'26 mixed-precision `Kitty` (`+16%` bytes), exact level-$\ell$ Lloyd–Max `PolarQuant+DC+CS`, and verbatim `cat538/SKVQ+CS`.
- **180/180 document sweep at 4 bits (`3.66×`):** beats OCP `MXFP4` (`3.76×`) and Blackwell `NVFP4` (`3.56×`) on every single document across all 6 models ($p = 1.9\times 10^{-9}$/model).
- **5-bit (`2.98×`) beats per-token-scaled `FP8` (`1.97×`) on 5/6 models** and completely rescues QKV-biased `Qwen2.5-1.5B`, where Layer 0's `k_proj.bias` ($\max = 316.0$) collapses native vLLM `fp8` to `KL = 1.685` and `2.20%` on `MATH-500`.

### 2. Exclusive-GPU CUDA vLLM v1 Serving & Production Full-Vocab KL (All 3 Modes Beat BF16 FlashAttention-2)

<p align="center">
  <img src="paper/figs/fig4_systems_fa2_vllm.png" alt="RTX 3060 CUDA vLLM Serving Throughput and Production Full-Vocab KL" width="100%">
</p>

- **All three bit-widths (`2b`, `4b`, and `5b`) beat BF16 FlashAttention-2 on 9/9 CUDA-graph shapes (`1.02×–2.32×`) and on every matched RTX 3060 serving batch (`gpu_mem=0.85`, where BF16 `auto` fits `B=4, 8K`):**
  - `manifold_5b5b_fp16` (`3.07×` pool / `2.98×` wire): `+5.0%` to `+10.0%` faster than BF16 FA2 across matched batches, peaking at **`163.2 tok/s`**.
  - `manifold_4b4b` (`3.78×` pool / `3.66×` wire, lossless): `+12.2%` to `+21.6%` faster than BF16 FA2, peaking at **`186.7 tok/s`** (`2.64×` faster than `turboquant_4bit_nc`).
  - `manifold_2b2b` (`6.96×` pool / `6.74×` wire): `+16.2%` to `+28.0%` faster than BF16 FA2, peaking at **`199.8 tok/s`** (parity with fused unrotated `kivi_2b2b`'s `199.6 tok/s` at `+5.2%` higher capacity and `2.9×–7.3×` lower full-vocab KL).
- **Zero-separate-VRAM `BlockPool`-backed tails (`85/85` CUDA + `85/85` XPU tests):** each active sequence checks out $k_{\text{tail}} \in \{4, 8\}$ blocks directly from vLLM's unified `BlockPool` (counted in scheduler admission & preemption checks), verified under real `B=256` simultaneous + oversubscribed preemption stress at `gpu_mem=0.90` on a 34 GB Intel Arc Pro B70 (`734.1K` idle / `619.5K` net active tokens at `B=256`, zero OOMs, zero leaked blocks).

---

## Summary Tables

### Six-Model Zero-Handicap 2-Bit & 4-Bit Rate–Distortion (Mean Forward KL, $n=30$ 8K docs/model)

| Model (Native BF16) | `TQ+CS` | `TQ+DC+_nc` | `KIVI` | `KVQ` | `Kitty` (+16% B) | `Polar+DC` | `SKVQ+CS` (cat538) | **MKV 2b** | `MXFP4` | `NVFP4` | **MKV 4b** | `FP8` | **MKV 5b** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Llama-3.1-8B` (dense) | .04748 | .01575 | .03336 | .01766 | .01948 | .04576 | .02466 | **.01517** | .01257 | .00551 | **.00145** | .00098 | **.00084** |
| `Qwen3-8B` (dense, QKN) | .11563 | .03330 | .05194 | .03565 | **.02189** | .06279 | .02988 | .02413 | .01963 | .00619 | **.00186** | .00114 | **.00101** |
| `Qwen3-4B` (dense, QKN) | .15133 | .03895 | .05540 | .03326 | **.02203** | .08165 | .03295 | .02754 | .02090 | .00678 | **.00201** | .00105 | **.00104** |
| `Qwen2.5-1.5B` (dense) | 4.631* | .02949 | .08504 | .03395 | .04294 | .06808 | .04344 | **.02911** | 5.976* | 7.898* | **.00232** | 4.608* | **.00126** |
| `LFM3-1.7B` (hybrid, QKN) | .02837 | .01490 | .03882 | .01756 | .02224 | .05154 | .02768 | **.01409** | .00629 | .00329 | **.00136** | .00084 | **.00082** |
| `Qwen3.5-4B` (hybrid, D=256) | .06511 | .04106 | .06809 | .06439 | .05586 | .07545 | .04555 | **.04005** | .01541 | .01001 | **.00568** | **.00239** | .00253 |

<sub>*Layer 0 static <code>k_proj.bias</code> (max = 316.0) collapses all uncentered quantizers (even at uniform <code>LAG=0</code>: FP8 3.68, MXFP4 8.22, NVFP4 7.03). Candidly, higher-byte mixed-precision <code>Kitty</code> (+16% KV bytes, 5.82× vs. MKV 2b's 6.74×) wins raw KL on QK-norm <code>Qwen3-4B/8B</code>, while MKV 2b beats <code>Kitty</code> at fewer bytes on 4/6 models ($p_{\text{Holm},8} = 1.5\times 10^{-8}$).</sub>

### Production vLLM Downstream Benchmarks (`MATH-500`, 8-Task `LongBench`, Full 13-Task Official `RULER 32K`)

| vLLM KV Format | `Qwen3-4B` MATH-500 | `Qwen3-4B` LongBench-8 (TOST ±2pt) | `Llama-8B` MATH-500 | `Qwen2.5-1.5B` MATH-500 | `Qwen3-4B` 13-Task RULER 32K (`All13` / `NIAH8` / `mk3` / `vt`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `auto` (BF16) | 75.00% | 41.97 | 40.40% | 49.40% | 84.74% / 100.0% / 100% / 100% |
| `fp8` (E4M3) | 75.20% | 41.79 (✓) | **40.60%** | 2.20%* | — |
| `tq_4bit_nc+cs` | 74.60% | 39.36 (✗, $p=.0035$) | 38.60%† | 43.80%† | 84.36% / 99.4% / 95.0% / 100% |
| `kivi_2b2b` ($G=64$) | 69.80% ($p=.001$) | 39.98 (✗) | 33.60% ($p=.018$) | 32.80% ($p<10^{-12}$) | 78.49% / 92.0% / 65.0% / 82.5% |
| **`manifold_5b5b_fp16`** | 74.40% | **42.33** (✓, $p_{\text{TOST}}=4.9\times 10^{-9}$) | — | **52.40%** | — |
| **`manifold_4b4b`** | 74.40% | **42.26** (✓, $p_{\text{TOST}}=2.6\times 10^{-7}$) | 39.20% | 48.80% | **84.74%** / **100.0%** / **100%** / **100%** |
| **`manifold_2b2b`** | 72.80% | 40.85 (✗) | **39.00%** | **44.40%** | **84.11%** / **98.9%** / **100%** / **100%** |

<sub>†Stock <code>tq_4bit_nc</code> on non-QK-norm models. On full 13-task official RULER 32K ($n=260$/arm, strictly symmetric Holm), <code>manifold_4b4b</code> matches BF16 identically (<code>+0.00 pts</code>), and <code>manifold_2b2b</code> beats <code>kivi_2b2b</code> Holm-significantly on <code>All13</code> (<code>+5.62 pts</code>, $p_{\text{H2}}=3.9\times 10^{-4}$), <code>Ret12</code> (<code>+6.04 pts</code>), and <code>NIAH8</code> (<code>+6.88 pts</code>; <code>+35.0 pts</code> on dense-UUID <code>niah_mk3</code>, <code>+17.5 pts</code> on <code>vt</code>).</sub>

### Exclusive-GPU CUDA vLLM Serving (`Qwen3-4B-Instruct-2507` W8A16, 12 GB RTX 3060, `gpu_mem=0.85`)

| vLLM KV Format (@16 seqs) | KV Tokens | Cap. Ratio | $B=1, 16\text{K}$ (tok/s) | $B=2, 8\text{K}$ | $B=4, 8\text{K}$ | $B=8, 8\text{K}$ | $B=8, 12\text{K}$ | $B=8, 16\text{K}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `auto` (FA2 BF16) | 33,840 | 1.00× | 41.7 | 80.1 | 114.1 | OOM | OOM | OOM |
| `turboquant_4bit_nc` | 104,160 | 3.08× | 24.4 | 49.1 | 53.5 | 70.6 | 48.8 | OOM |
| `turboquant_3bit_nc` | 125,088 | 3.70× | 22.4 | 44.7 | 54.1 | 59.4 | 40.8 | OOM |
| `kivi_2b2b` (fused) | 223,744 | 6.61× | **50.1** | **94.3** | **146.5** | 199.6 | **155.2** | **127.6** |
| **`manifold_5b5b_fp16`** | 104,000 | 3.07× | 44.3 | 84.1 | 125.5 | 163.2 | 122.2 | OOM |
| **`manifold_4b4b`** | 127,872 | 3.78× | 47.5 | 89.9 | 138.7 | 186.7 | 142.2 | OOM |
| **`manifold_2b2b`** | **235,392** | **6.96×*** | 48.6 | 93.1 | 146.0 | **199.8** | 154.4 | 125.9 |

<sub>*Under identical <code>gpu_mem=0.85</code>, vLLM's <code>profile_run()</code> allocates 4.80 GiB of physical KV blocks to <code>manifold_*</code> / <code>kivi_2b2b</code> (<code>block_size=64</code>) vs. 4.65 GiB (−3.1%) to <code>auto</code> (<code>block_size=16</code>); normalized to equal physical KV bytes, realized compression matches the exact wire-format ratios (<code>6.74× / 3.66× / 2.98×</code> and <code>6.40×</code> for <code>kivi_2b2b</code>).</sub>

---

## Method Overview & Ablations

<p align="center">
  <img src="paper/figs/fig1_method_manifold.png" alt="ManifoldKV Method Overview and Bit-Exact Pipeline" width="100%">
</p>

1. **Sub-Block FP16 Rotated DC Centering + 0-Byte Sign-Bit Gate $g_t$:** Stores one FP16 rotated block mean $\tilde{\mu}_b$ per 64-token sub-block (`+4 B/head` at `D=128`), eliminating `Qwen2.5` FP8 ULP-16 bias collapse (`9.10×` lower offline KL, `123×` lower vLLM KL) and packing a per-token gate $g_t = \mathbf{1}[\|\tilde{x}_t - \tilde{\mu}_b\|_2^2 < \|\tilde{x}_t\|_2^2]$ into bit 15 of the positive FP16 scale (`-25.8%` to `-30.1%` KL on QK-norm `Qwen3` at 0 extra bytes).
2. **0-Byte Fused Post-RoPE Cauchy–Schwarz Geometry:** Folds $d_c^\star = \mathrm{clip}(\sqrt{\bar{g}_{k,c}/\bar{g}_{q,c}}, 0.25, 4.0)$ once at model load into static $R_k = \mathrm{diag}(d^{\star-1})Q$ and $R_q = \mathrm{diag}(d^\star)Q$ with a single frozen Haar-orthogonal $Q \in O(D)$, preserving exact dot products for every RoPE angle and NoPE coordinate with zero per-token key unrotation and single-$Q^\top$ value decode.
3. **Parameter-Free Key-$s_t^\star$ Refinement + Coherence-Aware Value-OLS:** Uses finite-$D$ projection scaling $s_t^\star = \|y_t\|_2^2 / \langle q_t, y_t\rangle$ on Keys and OLS on Values (mechanically verified in [lean/ManifoldKV.lean](lean/ManifoldKV.lean): $c^\star = (1 - \delta_b + \delta_b(\rho_\eta/\rho_V))^{-1}$).
4. **In-Tree vLLM v1 Backend:** Fused Triton sub-block DC scatter, L1-cached FP16 codebook-gather split-K decode with fused Split-K combine, exact BF16 sinks `0–3`, and zero-separate-VRAM `BlockPool`-backed 64-token BF16 tail slots (wired through both V1 CUDA and V2 XPU runners with full preemption safety).

<p align="center">
  <img src="paper/figs/fig3_v2_ablations_theory.png" alt="Bit-Exact Wire-Format Ablations and 8B Baselines" width="100%">
</p>

---

## Install & 30-Second Try (stock vLLM, no fork)

`manifold-kv` is a pip-installable package with a vLLM V1 **out-of-tree general plugin**: it
registers the `manifold_*` KV-cache dtypes on the vLLM you already have, so nothing has to be
cloned, patched or rebuilt (unlike backends that ship as a vLLM fork).

```bash
pip install "manifold-kv[vllm]"                                     # torch>=2.3 + stock vLLM >= 0.10
manifold-kv-serve Qwen/Qwen3-4B-Instruct-2507 --kv-cache-dtype manifold_4b2b
```

That is the whole setup: the `manifold-kv-serve` console script validates the dtype, exports
`MANIFOLD_KV=<preset>` and hands every other flag (`--port`, `--tensor-parallel-size`, ...)
straight to `vllm serve`. `python -m manifold_kv.serve` is the same launcher, and
`vllm serve ... --kv-cache-dtype manifold_4b2b` works directly once the package is installed,
because `pyproject.toml` declares it in vLLM's `vllm.general_plugins` entry-point group.

**How to try it**

```bash
manifold-kv-serve --list-kv-cache-dtypes                                  # 1. byte accounting per preset
manifold-kv-serve --dry-run Qwen/Qwen3-4B-Instruct-2507 --kv-cache-dtype manifold_4b2b   # 2. exact vllm command
manifold-kv-serve Qwen/Qwen3-4B-Instruct-2507 --kv-cache-dtype manifold_4b2b             # 3. serve
```

Shipped presets (`D=128`, `B=64` v2 wire format; K and V bytes per head per token, versus
512 B/head/token BF16 K+V). Bit widths need not match: `manifold_4b2b` spends 4 bits on Keys
and 2 on Values.

| `--kv-cache-dtype` | K bits | V bits | B/head/token | vs BF16 | bpw |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `manifold_1b1b` | 1 | 1 | 44.0 | 11.64× | 1.375 |
| `manifold_2b1b` | 2 | 1 | 60.0 | 8.53× | 1.875 |
| `manifold_2b2b` | 2 | 2 | 76.0 | 6.74× | 2.375 |
| `manifold_3b2b` | 3 | 2 | 92.0 | 5.57× | 2.875 |
| `manifold_3b3b` | 3 | 3 | 108.0 | 4.74× | 3.375 |
| **`manifold_4b2b`** | 4 | 2 | **108.0** | **4.74×** | **3.375** |
| `manifold_4b3b` | 4 | 3 | 124.0 | 4.13× | 3.875 |
| `manifold_4b4b` | 4 | 4 | 140.0 | 3.66× | 4.375 |
| `manifold_5b4b_fp16` | 5 | 4 | 156.0 | 3.28× | 4.875 |
| `manifold_5b5b_fp16` | 5 | 5 | 172.0 | 2.98× | 5.375 |

`manifold_4b2b` is the asymmetric headline: the same 3.375 bit class as a symmetric
K4V2-style baseline, but it spends the extra K bits where Keys actually need them.

### Using it from Python

```python
import manifold_kv                      # PRESETS, ManifoldKVConfig, list_dtypes()
import manifold_kv.plugin as plugin     # safe with no vLLM installed

plugin.handlers()["manifold_4b2b"].bytes_per_head_per_token()   # 108.0
plugin.page_geometry(num_kv_heads=8, dtype="manifold_4b2b")      # vLLM page layout in bytes
plugin.register()                                                # what the entry point calls
```

Without vLLM installed, `import manifold_kv.plugin` and `register()` still succeed: `register()`
returns a `RegistrationResult(vllm_available=False, registered=(), reason=...)` carrying the
install hint, and prints it through `logging` instead of raising. With vLLM installed but no
pluggable `register_kv_cache_dtype` hook, `register()` falls back to teaching vLLM's
`STR_DTYPE_TO_TORCH_DTYPE` the `manifold_*` names so `--kv-cache-dtype manifold_4b2b` is
accepted rather than `KeyError`-ing, and says so in `RegistrationResult.hook`.

The package is pure Python plus an optional Triton extra (`pip install "manifold-kv[triton]"`);
the pure-PyTorch reference path needs neither a GPU nor Triton.

---

## Quickstart (vLLM v1)

Install or check out the in-tree vLLM v1 PR ([`vllm-project/vllm#72859`](https://github.com/vllm-project/vllm/pull/72859) / [`riceharvest/vllm@feat/manifold-kv`](https://github.com/riceharvest/vllm/tree/feat/manifold-kv)), then pass `--kv-cache-dtype`:

```bash
# Lossless 4-bit (3.66× KV compression, +12%–22% faster than BF16 FA2 on RTX 3060)
vllm serve Qwen/Qwen3-4B-Instruct-2507 \
  --kv-cache-dtype manifold_4b4b

# Maximum-capacity 2-bit (6.74× KV compression, 2.9×–7.3× lower KL than KIVI-2b)
vllm serve Qwen/Qwen3-4B-Instruct-2507 \
  --kv-cache-dtype manifold_2b2b

# Near-exact 5-bit (2.98× KV compression, beats per-token FP8 on 5/6 models)
vllm serve Qwen/Qwen3-4B-Instruct-2507 \
  --kv-cache-dtype manifold_5b5b_fp16

# Optional: sparse-global hybrid models (e.g., LFM3, Qwen3.5) with low Value coherence
VLLM_MANIFOLD_VALUE_SCALE=proj_exact vllm serve Qwen/Qwen3.5-4B \
  --kv-cache-dtype manifold_2b2b
```

### Running the Test Suite & Benchmarks

```bash
# 1. Automated vLLM v1 unit, parity, monotonicity & BlockPool-tail tests (CUDA or XPU)
pytest -q tests/v1/attention/test_manifold_attn.py

# 2. Mechanically verify Proposition 1–3 real-arithmetic identities in Lean 4
cd lean && lake build

# 3. Reproduce the 6-model bit-exact offline rate-distortion & SKVQ/ablation suite
python scripts/eval_round8_skvq_and_abl.py

# 4. Reproduce RTX 3060 CUDA serving (Table 5)
python scripts/bench_vllm_cuda_qwen3_4b_rtx3060.py --gpu-mem 0.85 --max-num-seqs 16

# 5. Reproduce full 13-task official RULER 32K in vLLM (Table 4)
python scripts/eval_ruler13_vllm_r8.py --model Qwen/Qwen3-4B-Instruct-2507 --kv-dtype manifold_2b2b --ctx-len 32768

# 6. Reproduce all 4 publication figures
python scripts/make_figures_v2.py
```

---

## Repository Layout

```text
manifold-kv/
├── pyproject.toml            # distribution `manifold-kv`, console script, vLLM general plugin
├── manifold_kv/              # pip-installable v2 package (codec, Triton kernels, vLLM plugin)
│   ├── layout.py             # PRESETS, byte layout / bit packing (v2 B=64 format)
│   ├── codec.py              # encode / decode / dequant_torch + FP16-DC gate helpers
│   ├── kernels.py            # portable Triton unpack/decode + pure-PyTorch fallbacks
│   ├── plugin.py             # registers manifold_* as vLLM kv_cache_dtypes
│   ├── vllm_backend.py       # vLLM V1 backend scaffolding & page geometry
│   └── serve.py              # `manifold-kv-serve` launcher
├── tests/                    # package, codec, Triton-parity and plugin tests
├── paper/
│   ├── main.pdf              # Full 18-page technical paper
│   ├── main.tex              # LaTeX source
│   ├── refs.bib              # Bibliography
│   └── figs/                 # Publication PDF & PNG figures (Figs. 1–4)
├── lean/
│   └── ManifoldKV.lean       # Lean 4 machine-checked proofs (zero sorrys)
├── scripts/                  # Offline eval, vLLM serving, 13-task RULER, & figure scripts
├── results/                  # Reproducible JSON benchmark outputs (Tables 1–8)
└── LICENSE                   # Apache-2.0
```

---

## Citation

```bibtex
@misc{albers2026manifoldkv,
  title  = {ManifoldKV: Training-Free 2--5 Bit KV-Cache Compression via Gated FP16 Block DC Centering and Cauchy--Schwarz Geometry},
  author = {Dario Albers},
  year   = {2026},
  url    = {https://github.com/riceharvest/manifold-kv}
}
```
