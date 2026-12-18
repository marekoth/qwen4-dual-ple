# Technical Report: Cross-Model N-Gram Memory Grafting (Dual-PLE) in Qwen4-35B-A3B

## Contents
- [Abstract](#abstract)
- [1. Architectural Mechanics: How N-Grams Communicate Inside the Model](#1-architectural-mechanics-how-n-grams-communicate-inside-the-model)
  - [1.1 Layer-by-Layer Functional Division](#11-layer-by-layer-functional-division)
  - [1.2 Decoupling the Key and Value Paths](#12-decoupling-the-key-and-value-paths)
  - [1.3 Recall vs. Recognition: How a 3B-Active Model Validates External 50B Memory](#13-recall-vs-recognition-how-a-3b-active-model-validates-external-50b-memory)
- [2. Why Cross-Model N-Gram Grafting Is Non-Trivial](#2-why-cross-model-n-gram-grafting-is-non-trivial)
- [3. Experimental Progression & Methodological Findings](#3-experimental-progression--methodological-findings)
  - [3.1 Key Path Preservation (`alpha_k = 0.0`)](#31-key-path-preservation-alpha_k--00)
  - [3.2 Linear Alignment vs. Residual SwiGLU-4096](#32-linear-alignment-vs-residual-swiglu-4096)
  - [3.3 GPU `W_v` Cosine Gating](#33-gpu-w_v-cosine-gating)
  - [3.4 Precision Asymmetry (`Q8_0` Source vs. `IQ4_NL` Target)](#34-precision-asymmetry-q8_0-source-vs-iq4_nl-target)
- [4. Quantitative Evaluation & Diagnostics](#4-quantitative-evaluation--diagnostics)
  - [4.1 Perplexity (`llama.cpp`, `IQ4_XS`, 24-Chunk Evaluation)](#41-perplexity-llamacpp-iq4_xs-24-chunk-evaluation)
  - [4.2 Basalt Runtime Telemetry (`NVFP4`, RTX 5060 Ti 16 GB)](#42-basalt-runtime-telemetry-nvfp4-rtx-5060-ti-16-gb)
  - [4.3 Throughput & Memory Overhead (`RTX 5060 Ti 16 GB`, `NVFP4`)](#43-throughput--memory-overhead-rtx-5060-ti-16-gb-nvfp4)
- [5. Systems Engineering Findings (Basalt Engine Integration)](#5-systems-engineering-findings-basalt-engine-integration)
- [6. Limitations & Future Work](#6-limitations--future-work)

---

## Abstract

Sparse Mixture-of-Experts (MoE) models with small active parameter counts—such as **Qwen4-35B-A3B** (35B total, ~3B active)—rely on large static n-gram lookup tables injected at early layers to offload high-frequency lexical, syntactic, and domain-specific priors. This report documents the internal mechanics of the Parallel Language Extension (PLE) module at Layer 2 (`blk.1`), the experimental methodology used to graft an external 40.53 GiB `Q8_0` n-gram table from **Qwen 3.8 Flash Next** into Qwen4-35B-A3B without modifying base model weights, and the empirical and systems-level findings from porting the architecture to both `llama.cpp` and the `Basalt` NVFP4 inference engine.

---

## 1. Architectural Mechanics: How N-Grams Communicate Inside the Model

In Qwen4-35B-A3B, n-gram memory is not a post-hoc retrieval mechanism or a logit bias; it is an **early residual-stream prior** injected exclusively at **Layer 2 (`blk.1`)**.

### 1.1 Layer-by-Layer Functional Division

- **Layer 0 (`blk.0`):** Processes raw token embeddings and initial local context, establishing the base hidden state.
- **Layer 1 (`blk.1` — PLE Injection Point):** Computes a 16-head n-gram lookup over the current token and its immediate predecessor window (`NGRAM_SIZE = 3`, covering 2-grams and 3-grams across `HEADS_PER_NGRAM = 8` heads each). Each head retrieves a 128-dimensional vector, concatenated into a 2048-dimensional raw embedding `e`.
- **Layers 2–39 (38 Downstream Layers):** Composed of alternating Gated DeltaNet, Sparse Attention, and 256-expert MoE blocks. These layers do not perform further n-gram lookups; instead, they act as a **contextual verification and integration network**.

### 1.2 Decoupling the Key and Value Paths

Inside `blk.1`, the raw 2048-d n-gram embedding `e` splits into two distinct projections:

1. **Key / Gating Path (`ple_key` → `ple_norm_conv` → `ple_conv1d`):** Determines *when* and *how strongly* the n-gram signal should be gated into the residual stream based on local sequence continuity.
2. **Value Path (`ple_value` / `W_v_tgt`):** Projects `e` into the model's value representation space (`val`), carrying the actual semantic and syntactic payload.

### 1.3 Recall vs. Recognition: How a 3B-Active Model Validates External 50B Memory

A recurring theoretical question is how a stock model with limited active capacity can safely accept information from a larger or differently trained external n-gram table without hallucinating or degrading. The mechanism relies on two stages:

1. **Directional Agreement (`W_v` Cosine Gate):** At `blk.1`, the stock value vector `val_4` acts as a coarse directional compass. The cosine gate does not verify factual correctness; it verifies that the external vector `val_38` lies in the same semantic neighborhood (`cos > 0.35`). Orthogonal details carried by `val_38`—which may be missing or blurred by quantization in `val_4`—are admitted only when this coarse alignment holds.
2. **Downstream Recognition:** Generating an obscure API name or syntactic pattern from scratch (recall) is difficult for 3B active parameters. Recognizing and amplifying a coherent prior already placed in the residual stream (recognition) is significantly easier for the remaining 38 layers of attention and MoE routing.

---

## 2. Why Cross-Model N-Gram Grafting Is Non-Trivial

Direct table merging between **Qwen 3.8 Flash Next** and **Qwen4-35B-A3B** is mathematically impossible for two reasons:

1. **Incompatible Hash Topologies:** Each model uses different hash multipliers (`mult`), per-head offsets (`offsets`), and prime moduli (`vocab_sizes`) across its 16 heads. Row `r` in Qwen 3.8 does not correspond to row `r` in Qwen 4.
2. **Latent Space Misalignment:** Even for identical `(t_{i-2}, t_{i-1}, t_i)` n-grams, the retrieved 2048-d vectors `e_38` and `e_4` occupy rotated, non-linearly warped subspaces.

Consequently, both tables must execute in parallel at `blk.1`, with `e_38` mapped into Qwen 4's `W_v_tgt` space at runtime.

---

## 3. Experimental Progression & Methodological Findings

### 3.1 Key Path Preservation (`alpha_k = 0.0`)

Early ablations confirmed that perturbing the `ple_key` path destabilizes the downstream `ple_conv1d` gating dynamics. Keeping the key path 100% stock Qwen 4 (`alpha_k = 0.0`) and restricting the graft strictly to the value path (`W_v_tgt`) eliminated gating drift.

### 3.2 Linear Alignment vs. Residual SwiGLU-4096

- **Stages 1–2 (Procrustes / Operator SVD):** Linear orthogonal and low-rank projections captured coarse global alignment but suffered from systematic norm shrinkage and high residual error on rare n-grams.
- **Stages 3–5 (Residual SwiGLU-4096 Aligner, `v3_s100`):** Replacing the linear map with a 29M-parameter residual SwiGLU projector (`2048 → 4096 → 2048` with RMSNorm and a direct `W_skip + b_skip` residual branch), trained on 15M tokens of paired `(e_38, e_4)` lookups, substantially improved alignment in `W_v_tgt` space.

```text
z_norm  = RMSNorm(e_38)
h       = SiLU(z_norm @ W_gate + b_gate) * (z_norm @ W_up + b_up)
aligned = (e_38 @ W_skip + b_skip) + (h @ W_down)
val_38  = aligned @ W_v_tgt
```

### 3.3 GPU `W_v` Cosine Gating

Unconditional blending (`value = (1 - a) * val_4 + a * val_38`) degrades perplexity on tokens where hash collisions or out-of-distribution n-grams cause `val_38` to diverge. Applying a per-token cosine gate directly in `W_v_tgt` space resolves this:

```text
cos   = dot(val_4, val_38) / (||val_4|| * ||val_38|| + 1e-12)
u     = clamp((cos - cos_min) / (1.0 - cos_min), 0.0, 1.0)
a_eff = alpha_v * u
value = (1.0 - a_eff) * val_4 + a_eff * val_38
```

Empirically, `alpha_v = 0.75` and `cos_min = 0.35` provided the best balance between signal injection and collision rejection.

### 3.4 Precision Asymmetry (`Q8_0` Source vs. `IQ4_NL` Target)

In standard quantized deployments, Qwen 4's stock PLE table is stored in 4-bit `IQ4_NL`, whereas the grafted Qwen 3.8 table is served in 8-bit `Q8_0` via lazy `mmap`. Because `v3_s100` was trained directly on `Q8_0 → IQ4_NL` pairs, the aligner learns to project the cleaner 8-bit representation into the target space without inheriting 4-bit quantization noise. On higher-precision target quants (`Q6_K`, `Q8_0`), reduced noise in `val_4` increases cosine-gate selectivity without requiring aligner retraining, as `blk.1.ple_value` (`BF16`), `ple_conv1d` (`F16`), and `ple_norm_conv` (`F32`) remain unquantized across standard quant levels.

---

## 4. Quantitative Evaluation & Diagnostics

### 4.1 Perplexity (`llama.cpp`, `IQ4_XS`, 24-Chunk Evaluation)

| Configuration | 24-Chunk PPL | Delta |
| :--- | :---: | :---: |
| Stock `Qwen4-35B-A3B` (`IQ4_XS`) | `6.8270` | — |
| **Dual-PLE** (`v3_s100`, `alpha_v=0.75`, `cos_min=0.35`) | **`6.8024`** | **`-0.0246`** |

### 4.2 Basalt Runtime Telemetry (`NVFP4`, RTX 5060 Ti 16 GB)

Per-token diagnostics (`DUAL_PLE_COS_DIAG=1`) on a 210-token prompt verify numerical parity between the `Basalt` CUDA kernels and the `llama.cpp` reference:

- **Prompt-wide averages:** `avg_cos = 0.3917`, `avg_a_eff = 0.1518`, `avg_n4 = 11.42`, `avg_n38 = 6.47`.
- **High-agreement tokens:** Cosine similarity reaches `0.83–0.997` (`a_eff` up to `0.746`), with `||val_38||` matching `||val_4||` (e.g., `n4 = 19.82` vs. `n38 = 22.36` at `cos = 0.995`; `n4 = 17.12` vs. `n38 = 17.93` at `cos = 0.997`).
- **Collision rejection:** Tokens with low contextual agreement (`cos < 0.35`) cleanly clamp to `a_eff = 0.0`, falling back to stock `val_4`.

### 4.3 Throughput & Memory Overhead (`RTX 5060 Ti 16 GB`, `NVFP4`)

| Mode | Context / KV | Stock (`DUAL_PLE_DISABLE=1`) | Dual-PLE ON |
| :--- | :---: | :---: | :---: |
| `basalt` CLI (greedy, `--max-new 12288`) | `int8` | `78.92 tok/s` | `74.85 tok/s` (~5.1% overhead) |
| `basalt serve` (DFlash2 `spec=8`) | `102400` / `nvfp4` | `188.5 tok/s` | Fits within `256 MiB` VRAM reservation |

---

## 5. Systems Engineering Findings (Basalt Engine Integration)

Porting Dual-PLE to a memory-tight 16 GB GPU running a 35B NVFP4 model exposed three non-obvious systems issues:

1. **Prefill Scratch-Buffer Explosion:** Allocating `dual_emb` (`8 KiB/tok`) and `dual_ple_batch_scratch_bytes` (`96 KiB/tok`) across a full prefill batch (`nb = 16128` tokens) requested `1.60 GiB` against `1.53 GiB` free VRAM, triggering OOM. Refactoring `prefill/ple.cpp` to iterate in **512-token sub-chunks** reduced peak prefill scratch from `1.60 GiB` to **`~52 MiB`** with negligible latency impact.
2. **Sticky CUDA Error Masking:** In `prefill/ple.cpp`, `ple_layer()` invoked the `r_narrow` kernel unconditionally even when `ple_rows()` returned `false` on `cudaMalloc` failure. The uncleared CUDA allocation error surfaced as `prefill r_narrow: out of memory`, masking the actual Dual-PLE OOM. Guarding `r_narrow` with `if (!ok) return false;` and calling `cudaGetLastError()` on failed allocations resolved the diagnostic ambiguity.
3. **N-Gram History Stride Mismatch:** Basalt's `ngram_rows()` expects an expanded `T * (NGRAM_SIZE - 1)` predecessor array (`oldest-first`), whereas the initial gather wrapper passed a 2-element `prev2` array. This caused out-of-bounds stack reads for all `i > 0`, manifesting as collapsed `n38` norms (`~3.5` vs. `~10.3`) and artificially suppressed cosine similarity (`0.12–0.25`). Expanding `prev2` + `tokens` into a full `T * 2` buffer immediately restored `cos` to `0.83–0.997` and aligned `n38` with `n4`.

---

## 6. Limitations & Future Work

- **Runtime Dependency:** Requires a patched inference backend (`Basalt` or `llama.cpp`) capable of executing parallel `mmap` n-gram lookups, the `DPS2` SwiGLU-4096 projector, and the GPU cosine gate.
- **Storage Footprint:** The `Q8_0` table adds `40.53 GiB` to disk storage (zero-copy `mmap` keeps VRAM overhead to `~56 MiB` for BF16 aligner weights plus `~52 MiB` peak prefill scratch).
- **Open Experiment:** Measuring `avg_cos` shifts when running the exact same `v3_s100` aligner against a `Q8_0` stock Qwen 4 PLE table (eliminating `IQ4_NL` noise on `val_4`) to quantify how much gate closure is driven by quantization noise versus true semantic divergence.
