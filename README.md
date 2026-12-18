# Cross-Model N-Gram Memory Grafting (Dual-PLE) in Qwen4-35B-A3B

**Target Architecture:** `Qwen4-35B-A3B` (35B total parameters, ~3B active parameters, 40 layers, 256-expert MoE + Gated DeltaNet + Sparse Attention)  
**Secondary PLE Table:** `Qwen 3.8 Flash Next` Graft (`40.53 GiB`, `Q8_0`, $320,001,536$ rows $\times$ $136\text{ B/row}$)  
**Aligner Artifact:** `dual_ple_swiglu_15m_v3_s100.bin` (`DPS2` format, $29,370,368$ parameters, `112.04 MiB` FP32 / `~56 MiB` BF16 VRAM)  
**Target Runtimes:** `llama.cpp` (`IQ4_XS` / `Q4_K_M`) and `Basalt` (`NVFP4`, unified container) on NVIDIA RTX 5060 Ti 16 GB (`sm_120`)  
**Weights & Artifacts Repository:** [Hugging Face: `turtle0001/Qwen4-35B-A3B-Dual-PLE`](https://huggingface.co/turtle0001/Qwen4-35B-A3B-Dual-PLE)

---

## 1. Executive Summary & Contributions

1. **Zero-Weight-Modification Cross-Model Graft (Dual-PLE):** Extends stock `Qwen4-35B-A3B` Layer 1 (`blk.1`) n-gram retrieval by streaming an external $320\text{M}$-row table sourced from `Qwen 3.8 Flash Next` in parallel with the stock 20B n-gram table. All 40 layers of downstream MoE routing, Sparse Attention, and DeltaNet remain bit-for-bit identical to stock weights.
2. **Two-Stage Alignment Pipeline (Offline SVD + Runtime SwiGLU):**
   * *Offline Head-Wise SVD ($160 \to 128$):* Resolves head-dimension mismatch ($d_h = 10 \to 8$) across all 16 hash heads via operator-weighted truncated SVD on Layer 1 Key/Value projections, packing $320,001,536$ rows into an aligned $128$-d `Q8_0` table.
   * *Runtime Residual SwiGLU Projector (`v3_s100`):* Uses a $29.37\text{M}$-parameter residual SwiGLU-4096 network ($2048 \to 4096 \to 2048$) to resolve non-linear manifold warping between the two models in raw embedding space.
3. **Key-Preserved Value-Only Injection (`alpha_k = 0.0`):** Locks the `ple_key` $\rightarrow$ `ple_norm_conv` $\rightarrow$ `ple_conv1d` gating path strictly to stock Qwen 4 tensors, preventing causal phase and amplitude destabilization while routing grafted representations exclusively through `ple_value` ($W_{v,\text{tgt}}$).
4. **Per-Token GPU $W_{v,\text{tgt}}$ Cosine Gate:** Introduces an online directional agreement gate in target value space ($\alpha_v = 0.75$, $\cos_{\min} = 0.35$). Evaluates cosine similarity between native and grafted value vectors; hash collisions and out-of-distribution lookups ($\cos_v < 0.35$) fall back to stock $\mathbf{v}_4$, reducing 24-chunk `IQ4_XS` perplexity in `llama.cpp` from `6.8270` to `6.8024` ($-0.0246$).
5. **Memory-Bounded CUDA Runtime Integration:** Provides native patches for `Basalt` and `llama.cpp` supporting lazy `mmap` hosting of the $40.53\text{ GiB}$ table, sub-chunked prefill scratch buffers ($512$ tokens, $\sim 52\text{ MiB}$ peak), and unified speculative verification decode hooks.

---

## 2. Architectural Mechanics & Dataflow

```
Token History (t_i, t_{i-1}, t_{i-2})
       │
       ├───► [Primary PLE Table] ──────► e_4  (2048-d) ─────────────► W_v_tgt ──► v_4  ──┐
       │     (Qwen 4 Native, Shard 2)                                                    ▼
       └───► [Secondary PLE Table] ────► e_38 (128-d SVD) ──► SwiGLU ──► W_v_tgt ──► v_38 ──► [Cosine Gate] ──► v_out
             (Qwen 3.8 Graft, Q8_0)                             (v3_s100)           (cos > 0.35)
```

### 2.1 Layer-by-Layer Boundary
* **`blk.0` (Layer 0):** Encodes input tokens into initial base hidden states.
* **`blk.1` (Layer 1 — Dual-PLE Injection Boundary):** Queries 16 n-gram hash heads across current and previous tokens ($n \in \{2, 3\}$, `HEADS_PER_NGRAM = 8`). Concatenates retrieved head vectors into raw 2048-d embedding vectors.
* **Layers 2–39 (Downstream Backbone):** 38 alternating layers of Gated DeltaNet, Sparse Attention, and 256-expert MoE blocks. No further n-gram lookups occur; downstream layers contextualize and route the residual prior injected at `blk.1`.

### 2.2 Mathematical Basis of Table Incompatibility
Direct static merging (e.g., parameter averaging or direct addition) of the two tables is impossible:
1. **Hash Permutation Divergence:** For head $h \in \{0, \dots, 15\}$, row indices are determined by:
   $$r_h(t_i, \dots, t_{i-n+1}) = \left(\text{mix}(t_i, \dots, t_{i-n+1};\, \mathbf{m}) \bmod V_h\right) + O_h$$
   `Qwen 3.8` and `Qwen 4` utilize different hash multipliers ($\mathbf{m}$), prime moduli ($V_h$), and head offsets ($O_h$). Row $r$ represents different n-gram equivalence classes across the two tables.
2. **Head Dimensionality Asymmetry:** Qwen 3.8 uses $d_h = 10$ ($16 \times 10 = 160$ total), whereas Qwen 4 uses $d_h = 8$ ($16 \times 8 = 128$ total; embedding dimension 2048).
3. **Latent Manifold Rotation:** Even on identical n-gram queries, the retrieved representations occupy non-linearly rotated coordinate systems.

---

## 3. Two-Stage Alignment Methodology

### Stage 1: Offline Head-Wise Operator-SVD ($160 \to 128$)
To resolve the head dimension asymmetry, the raw `IQ4_NL` table from Qwen 3.8 ($160 \times 320,001,536$) is projected into Qwen 4's 128-d layout.

1. **Operator Weighting:** The projection is weighted by the downstream attention Key and Value projection matrices ($W_{k,\text{src}}, W_{v,\text{src}} \in \mathbb{R}^{6400 \times 2560}$), forming operator matrix $A_{\text{src}} = [W_{k,\text{src}}; W_{v,\text{src}}] \in \mathbb{R}^{12800 \times 2560}$.
2. **Head SVD Decomposition:** For each head slice $h \in \{0, \dots, 15\}$, $A_h \in \mathbb{R}^{12800 \times 10}$ is decomposed via truncated SVD:
   $$A_h = U_h \Sigma_h V_h^\top, \qquad P_h = V_h[:, :8]^\top \in \mathbb{R}^{8 \times 10}$$
   Selecting the top 8 right-singular vectors preserves $>94\%$ of the spectral energy driving the downstream attention projections.
3. **GPU Chunked Quantization:** The source table is dequantized from `IQ4_NL`, transformed by $P = \text{diag}(P_0, \dots, P_{15}) \in \mathbb{R}^{128 \times 160}$, and quantized to `Q8_0` (4 blocks of 32 elements = $136\text{ B/row}$).

### Stage 2: Runtime Residual SwiGLU Aligner (`v3_s100`)
While SVD aligns physical dimensions, linear transformations alone cannot resolve cross-model manifold curvature. A lightweight residual SwiGLU network is placed in the runtime value pipeline:

$$\mathbf{z}_{\text{norm}} = \text{RMSNorm}(\mathbf{e}_{38}) = \frac{\mathbf{e}_{38}}{\sqrt{\frac{1}{2048}\sum_{j=1}^{2048} e_{38,j}^2 + 10^{-6}}}$$

$$\mathbf{h} = \text{SiLU}(\mathbf{z}_{\text{norm}} W_{\text{gate}}^\top + \mathbf{b}_{\text{gate}}) \odot (\mathbf{z}_{\text{norm}} W_{\text{up}}^\top + \mathbf{b}_{\text{up}})$$

$$\mathbf{e}_{\text{aligned}} = (\mathbf{e}_{38} W_{\text{skip}}^\top + \mathbf{b}_{\text{skip}}) + \mathbf{h} W_{\text{down}}^\top$$

$$\mathbf{v}_{38} = \mathbf{e}_{\text{aligned}} W_{v,\text{tgt}}^\top$$

* **Training Regime:** 15M paired vectors $(\mathbf{e}_{38}, \mathbf{e}_4)$. Source inputs are `Q8_0` embeddings; targets are `IQ4_NL` embeddings, allowing the aligner to absorb target quantization noise.

---

## 4. Runtime Cosine Gating Specification

To eliminate degradation caused by hash collisions or out-of-distribution n-grams, an online cosine gate operates directly in target value space:

$$\cos_v = \frac{\mathbf{v}_4 \cdot \mathbf{v}_{38}}{\sqrt{\max(\|\mathbf{v}_4\|_2^2, 10^{-12})} \cdot \sqrt{\max(\|\mathbf{v}_{38}\|_2^2, 10^{-12})}}$$

$$u = \text{clamp}\left(\frac{\cos_v - \cos_{\min}}{1.0 - \cos_{\min}},\, 0.0,\, 1.0\right), \qquad a_{\text{eff}} = \alpha_v \cdot u$$

$$\mathbf{v}_{\text{out}} = \mathbf{v}_4 + a_{\text{eff}} \cdot (\mathbf{v}_{38} - \mathbf{v}_4)$$

* **Threshold Parameters:** $\alpha_v = 0.75$, $\cos_{\min} = 0.35$.
* **Rejection Boundary:** If $\cos_v < 0.35$, $a_{\text{eff}} = 0.0$, reverting the output to stock $\mathbf{v}_4$ with zero overhead.

---

## 5. Artifact Specifications

### 5.1 Aligner Parameter Table (`dual_ple_swiglu_15m_v3_s100.bin`)
Format magic: `DPS2` (16-byte binary header: `magic`, `d_in=2048`, `d_hidden=4096`, `d_out=2048`).

| Tensor | Shape | Parameter Count | On-Disk Precision | Runtime Precision |
| :--- | :--- | :---: | :--- | :--- |
| `W_skip` | `[2048, 2048]` | $4,194,304$ | `FP32` | `BF16` |
| `b_skip` | `[2048]` | $2,048$ | `FP32` | `FP32` |
| `W_gate` | `[4096, 2048]` | $8,388,608$ | `FP32` | `BF16` |
| `b_gate` | `[4096]` | $4,096$ | `FP32` | `FP32` |
| `W_up` | `[4096, 2048]` | $8,388,608$ | `FP32` | `BF16` |
| `b_up` | `[4096]` | $4,096$ | `FP32` | `FP32` |
| `W_down` | `[2048, 4096]` | $8,388,608$ | `FP32` | `BF16` |
| **Total** | — | **$29,370,368$** | **`112.04 MiB`** | **`~56 MiB` VRAM** |

### 5.2 Quantization & Storage Layout
Base model weights and secondary PLE artifacts are hosted at [`turtle0001/Qwen4-35B-A3B-Dual-PLE`](https://huggingface.co/turtle0001/Qwen4-35B-A3B-Dual-PLE). The secondary PLE table is shared across all quantizations.

```text
turtle0001/Qwen4-35B-A3B-Dual-PLE/
├── UD-Q4_K_M/                                        # Standard Quant (35.2 GiB)
│   ├── Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf   # Base Backbone
│   └── Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf   # Native 20B Primary PLE
├── UD-IQ4_XS/                                        # Low-VRAM Quant (32.0 GiB)
│   ├── Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf  # Base Backbone
│   └── Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf  # Native 20B Primary PLE
├── qwen4-ple-secondary-q8_0.gguf                    # Shared Graft Table (40.53 GiB, Q8_0)
├── dual_ple_swiglu_15m_v3_s100.safetensors           # Standalone Aligner
└── dual_ple_swiglu_15m_v3_s100.bin                   # DPS2 Binary Container
```

---

## 6. Systems Engineering Postmortems

### 6.1 Prefill Scratch Buffer OOM ($1.60\text{ GiB} \to 52\text{ MiB}$)
* **Issue:** Context initialization on large prompts ($T = 16,128$) triggered an immediate out-of-memory error during prefill allocation.
* **Analysis:** Scratch buffers in `dual_ple.cu` were dimensioned directly against total chunk length $T$:
  $$\text{Bytes}(T) = T \cdot (22,528 \times 4\text{ B} + 4,096 \times 2\text{ B}) \approx 104\text{ KiB/token}$$
  At $T = 16,128$, the required scratch space was $1.60\text{ GiB}$, exceeding available headroom on 16 GB devices ($1.53\text{ GiB}$ free).
* **Fix:** Implemented 512-token sub-chunking in `prefill/ple.cpp`. Scratch buffers are allocated once for $\min(T, 512)$, capping peak scratch VRAM at $\sim 52\text{ MiB}$.

### 6.2 Sticky CUDA Error Masking in `r_narrow`
* **Issue:** Out-of-memory errors in prefill PLE surfaced ambiguously as failures inside subsequent `r_narrow` kernel calls.
* **Analysis:** A failed `cudaMalloc` in `ple_rows()` set the thread-local CUDA sticky error register but returned without calling `cudaGetLastError()`. The subsequent execution of `r_narrow` tripped on the existing uncleared flag.
* **Fix:** Added strict return status propagation in `ple_layer()` and explicit error resets on failed allocation branches.

### 6.3 Predecessor Buffer Stride Bug in `ngram_rows()`
* **Issue:** Initial telemetry runs displayed degraded cosine agreements ($\cos_v \approx 0.12 - 0.25$) and collapsed secondary norms ($\|\mathbf{v}_{38}\|_2 \approx 3.5$ vs. native $\approx 11.4$).
* **Analysis:** `ngram_rows()` expected an expanded contiguous buffer of shape $[T \times (N-1)]$ for token history. The host dispatch passed a fixed 2-element array without stride expansion, resulting in out-of-bounds reads for token offsets $i > 0$. Uninitialized stack reads tripped negative token checks, repeatedly mapping active positions to EOS hash buckets.
* **Fix:** Expanded $[t_{-2}, t_{-1}]$ history and local chunk tokens into a linear $T \times 2$ history buffer prior to calling `ngram_rows()`. Cosine agreement recovered immediately to expected distributions ($\cos_v \in [0.83, 0.997]$).

---

## 7. Quantitative Evaluation

### 7.1 Perplexity Evaluation (`llama.cpp`, 24-Chunk Window)

| Configuration | Base Quant | Secondary Table | `alpha_v` | `cos_min` | 24-Chunk PPL | Delta |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: |
| Stock Qwen4-35B-A3B | `IQ4_XS` | None | `0.00` | — | `6.8270` | Baseline |
| Dual-PLE (Linear Only) | `IQ4_XS` | `Q8_0` (SVD) | `0.75` | — | `6.8410` | $+0.0140$ (Degraded) |
| Dual-PLE (Unconditional) | `IQ4_XS` | `Q8_0` + SwiGLU | `0.75` | `0.00` | `6.8315` | $+0.0045$ (Degraded) |
| **Dual-PLE (Cosine Gated)** | **`IQ4_XS`** | **`Q8_0` + SwiGLU** | **`0.75`** | **`0.35`** | **`6.8024`** | **$-0.0246$** |

### 7.2 VRAM Budget & Inference Throughput (RTX 5060 Ti 16 GB)

| Metric | Stock `Qwen4-35B-A3B` | Dual-PLE Enabled | Overhead |
| :--- | :---: | :---: | :---: |
| **Throughput (Greedy Decode)** | $78.92\text{ tok/s}$ | $74.85\text{ tok/s}$ | $-5.16\%$ |
| **VRAM: Secondary Table** | — | $0\text{ MiB}$ (Host `mmap`) | — |
| **VRAM: SwiGLU Weights** | — | $56.02\text{ MiB}$ (`BF16`) | $+56\text{ MiB}$ |
| **VRAM: Dynamic Scratch** | — | $53.25\text{ MiB}$ (Sub-chunked) | $+53\text{ MiB}$ |
| **Total Peak VRAM Overhead** | — | **$\sim 109\text{ MiB}$** | Within headroom |

---

## 8. Runtime CLI & Usage

### Building with Dual-PLE Support
Clone the engine repository and compile with CUDA support:

```bash
git clone https://github.com/turtle0001/Qwen4-35B-A3B-Dual-PLE.git
cd Qwen4-35B-A3B-Dual-PLE
cmake -B build -DGGML_CUDA=ON
cmake --build build --config Release -j
```

### Execution Example (`llama.cpp` Engine)
Download the desired base quant folder (`UD-Q4_K_M` or `UD-IQ4_XS`) along with the shared root artifacts, then invoke the runner:

```bash
./build/bin/llama-cli \
  -m ./UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --ple-secondary ./qwen4-ple-secondary-q8_0.gguf \
  --ple-aligner ./dual_ple_swiglu_15m_v3_s100.bin \
  --ple-alpha 0.75 \
  --ple-cos-min 0.35 \
  -p "Explain the mathematical formulation of cross-model orthogonal Procrustes alignment." \
  -n 512
```

### Environment Control Flags

| Variable | Type | Default | Description |
| :--- | :---: | :---: | :--- |
| `DUAL_PLE_DISABLE` | `int` | `0` | Set to `1` to bypass the secondary path for A/B testing. |
| `DUAL_PLE_ALPHA_V` | `float` | `0.75` | Sets peak blending weight $\alpha_v$. |
| `DUAL_PLE_COS_MIN` | `float` | `0.35` | Sets minimum cosine gating threshold $\cos_{\min}$. |
| `DUAL_PLE_COS_DIAG`| `int` | `0` | Set to `1` to stream real-time GPU gating telemetry to `stdout`. |
