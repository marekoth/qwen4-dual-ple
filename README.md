# Cross-Model N-Gram Memory Grafting (Dual-PLE) in Qwen4-35B-A3B

**Target Model:** `Qwen4-35B-A3B` (35B total parameters, ~3B active parameters, 40 layers, 256-expert MoE + Gated DeltaNet + Sparse Attention)

**Source N-Gram Table:** `Qwen 3.8 Flash Next` (`40.53 GiB`, `Q8_0`, $320,001,536$ rows $\times 136\text{ B/row}$)

**Aligner Artifact:** `dual_ple_swiglu_15m_v3_s100.bin` (`DPS2` format, $29,370,368$ parameters, `112.04 MiB` FP32 on disk / `~56 MiB` BF16 in VRAM)

**Target Runtimes & Hardware:** `llama.cpp` (`IQ4_XS`) and `Basalt` (`NVFP4`, single-file `.basalt` container) on NVIDIA RTX 5060 Ti 16 GB (`sm_120`)

## Table of Contents

* [1. Executive Summary & Contributions](https://www.google.com/search?q=%231-executive-summary--contributions)
* [2. Problem Formulation & Architectural Mechanics](https://www.google.com/search?q=%232-problem-formulation--architectural-mechanics)
* [2.1 Layer-by-Layer Functional Division](https://www.google.com/search?q=%2321-layer-by-layer-functional-division)
* [2.2 Tensor Dimensions & Dataflow at `blk.1`](https://www.google.com/search?q=%2322-tensor-dimensions--dataflow-at-blk1)
* [2.3 Mathematical Impossibility of Direct Table Merging](https://www.google.com/search?q=%2323-mathematical-impossibility-of-direct-table-merging)
* [2.4 Recall vs. Recognition: Validating 50B-Scale Priors with ~3B Active Parameters](https://www.google.com/search?q=%2324-recall-vs-recognition-validating-50b-scale-priors-with-3b-active-parameters)


* [3. Iterative Experimental Progression (Trial-and-Error & Ablations)](https://www.google.com/search?q=%233-iterative-experimental-progression-trial-and-error--ablations)
* [3.1 Stage 0: Key-Path Perturbation & `alpha_k = 0.0` Preservation](https://www.google.com/search?q=%2331-stage-0-key-path-perturbation--alpha_k--00-preservation)
* [3.2 Stages 1–2: Linear Alignment (Procrustes & Operator SVD)](https://www.google.com/search?q=%2332-stages-12-linear-alignment-procrustes--operator-svd)
* [3.3 Stages 3–5: Residual SwiGLU-4096 Aligner (`v3_s100`)](https://www.google.com/search?q=%2333-stages-35-residual-swiglu-4096-aligner-v3_s100)
* [3.4 Unconditional Blending vs. GPU `W_v_tgt` Cosine Gating](https://www.google.com/search?q=%2334-unconditional-blending-vs-gpu-w_v_tgt-cosine-gating)


* [4. Training & Alignment Methodology](https://www.google.com/search?q=%234-training--alignment-methodology)
* [4.1 Paired Lookup Dataset Construction](https://www.google.com/search?q=%2341-paired-lookup-dataset-construction)
* [4.2 Optimization & Loss Specification](https://www.google.com/search?q=%2342-optimization--loss-specification)
* [4.3 Precision Asymmetry & Cross-Quant Behavior](https://www.google.com/search?q=%2343-precision-asymmetry--cross-quant-behavior)


* [5. Quantitative Evaluation & Diagnostics](https://www.google.com/search?q=%235-quantitative-evaluation--diagnostics)
* [5.1 Perplexity (`llama.cpp`, 24-Chunk Evaluation)](https://www.google.com/search?q=%2351-perplexity-llamacpp-24-chunk-evaluation)
* [5.2 Gate & Telemetry Statistics (`DUAL_PLE_COS_DIAG=1`)](https://www.google.com/search?q=%2352-gate--telemetry-statistics-dual_ple_cos_diag1)
* [5.3 Throughput & VRAM Budget (`Basalt` NVFP4, RTX 5060 Ti 16 GB)](https://www.google.com/search?q=%2353-throughput--vram-budget-basalt-nvfp4-rtx-5060-ti-16-gb)


* [6. Systems Engineering Postmortems (Basalt CUDA Integration)](https://www.google.com/search?q=%236-systems-engineering-postmortems-basalt-cuda-integration)
* [6.1 Prefill Scratch-Buffer Explosion (`1.60 GiB` vs. `1.53 GiB` Free VRAM)](https://www.google.com/search?q=%2361-prefill-scratch-buffer-explosion-160-gib-vs-153-gib-free-vram)
* [6.2 Sticky CUDA Error Masking (`prefill r_narrow: out of memory`)](https://www.google.com/search?q=%2362-sticky-cuda-error-masking-prefill-r_narrow-out-of-memory)
* [6.3 N-Gram History Stride Mismatch in `ngram_rows()`](https://www.google.com/search?q=%2363-n-gram-history-stride-mismatch-in-ngram_rows)


* [7. Artifact, Runtime Interface & Patch Specification](https://www.google.com/search?q=%237-artifact-runtime-interface--patch-specification)
* [8. Limitations, Negative Results & Open Experiments](https://www.google.com/search?q=%238-limitations-negative-results--open-experiments)
* [9. Appendix: Experimental Trial Log & Ablation Matrix](https://www.google.com/search?q=%239-appendix-experimental-trial-log--ablation-matrix)

---

## 1. Executive Summary & Contributions

1. **Zero-Weight-Modification Cross-Model N-Gram Graft (Dual-PLE):** Pairs the stock `Qwen4-35B-A3B` Layer 2 (`blk.1`) PLE lookup table (`IQ4_NL`) with the `40.53 GiB` `Q8_0` n-gram table from `Qwen 3.8 Flash Next` in parallel, leaving all 40 layers of base MoE, attention, DeltaNet, and `NVFP4` weights untouched.
2. **Value-Only Nonlinear Alignment (`v3_s100`):** Replaces failed linear Procrustes/SVD projections with a $29.37\text{M}$-parameter residual SwiGLU-4096 projector (`2048 -> 4096 -> 2048`, `DPS2` format) trained on 15M paired `(e_38, e_4)` lookups while holding the key/gating path strictly stock (`alpha_k = 0.0`).
3. **Per-Token GPU `W_v_tgt` Cosine Gate:** Introduces a directional agreement gate in `ple_value` (`W_v_tgt`) space with `alpha_v = 0.75`, `cos_min = 0.35`, clamping out-of-distribution or hash-colliding lookups (`cos < 0.35`) to `a_eff = 0.0`. Reduces 24-chunk `IQ4_XS` perplexity in `llama.cpp` from `6.8270` to `6.8024` (`-0.0246`).
4. **Memory-Bounded `Basalt` NVFP4 CUDA Port:** Embeds `dual_ple/table` (`40.53 GiB` lazy `mmap`) and `dual_ple/aligner` (`~56 MiB` `BF16` VRAM) into a single `.basalt` container (`72.7 GiB` total), maintaining `74.85 tok/s` vs. `78.92 tok/s` stock (`-5.16%` overhead) on an RTX 5060 Ti 16 GB.
5. **Root-Cause Resolution of Three Production CUDA Failures:** Documents and resolves prefill scratch OOM (`1.60 GiB` -> `~52 MiB` via 512-token sub-chunking), sticky `cudaMalloc` error masking in `r_narrow`, and an out-of-bounds stack read in `ngram_rows()` that collapsed `n38` norms from `~11–22` to `~3.5` and suppressed `cos` from `0.83–0.997` to `0.12–0.25`.

---

## 2. Problem Formulation & Architectural Mechanics

### 2.1 Layer-by-Layer Functional Division

In `Qwen4-35B-A3B` (40 layers total), n-gram memory is implemented as an early residual-stream prior injected at a single architectural boundary rather than as a late-stage logit bias:

* **`blk.0` (Layer 0):** Processes raw token embeddings and initial local sequence context to form the base hidden state.
* **`blk.1` (Layer 1 — PLE Injection Point):** Executes a 16-head static n-gram table lookup over the current token $t_i$ and its two predecessors $(t_{i-2}, t_{i-1})$ (`NGRAM_SIZE = 3`), projects the concatenated vector into key and value subspaces, and gates the resulting payload into the residual stream.
* **Layers 2–39 (38 Downstream Layers):** Alternating Gated DeltaNet, Sparse Attention, and 256-expert MoE blocks. No further n-gram lookups occur; these layers perform contextual verification, routing, and integration of the `blk.1` prior against the full prompt context.

### 2.2 Tensor Dimensions & Dataflow at `blk.1`

At `blk.1`, the lookup covers 2-grams ($n=2$) and 3-grams ($n=3$) with `HEADS_PER_NGRAM = 8`, yielding `PLE_N_HEADS = 16` heads. Each head retrieves a $d_h = 128$ vector, concatenated into a raw embedding $\mathbf{e} \in \mathbb{R}^{2048}$:

* **Key / Gating Path (`alpha_k = 0.0`):** $\mathbf{e}_4 \in \mathbb{R}^{2048}$ passes through `ple_key` $\rightarrow$ `ple_norm_conv` (`F32`) $\rightarrow$ `ple_conv1d` (`F16`) to produce the per-token scalar/channel gate controlling how strongly the n-gram payload enters the residual stream.
* **Value Path (`W_v_tgt`):** $\mathbf{e}_4 \in \mathbb{R}^{2048}$ is projected by `ple_value` ($W_{v,\text{tgt}} \in \mathbb{R}^{2048 \times 2048}$, stored in `BF16`) to produce $\mathbf{v}_4 = \mathbf{e}_4 W_{v,\text{tgt}}^\top \in \mathbb{R}^{2048}$.

In Dual-PLE, the external `Qwen 3.8 Flash Next` table (`Q8_0`, 4 blocks $\times$ 34 bytes = `136 B/row` per 128-d head) is queried in parallel to produce $\mathbf{e}_{38} \in \mathbb{R}^{2048}$, which is aligned into Qwen 4's raw space and projected through the *same* stock `W_v_tgt` (`BF16`) matrix to yield $\mathbf{v}_{38} \in \mathbb{R}^{2048}$.

### 2.3 Mathematical Impossibility of Direct Table Merging

Statically merging the `Qwen 3.8 Flash Next` table into the `Qwen4-35B-A3B` table fails for two independent reasons:

1. **Hash Topology Incompatibility:** For head $h \in \{0, \dots, 15\}$ and n-gram order $n \in \{2, 3\}$, the row index $r_h$ is computed as:

$$r_h(t_i, t_{i-1}, t_{i-2}) = \left(\text{mix}\big(t_i, \dots, t_{i-n+1};\, \mathbf{m}\big) \bmod V_h\right) + O_h$$



Because `Qwen 3.8 Flash Next` and `Qwen4-35B-A3B` use distinct hash multipliers (`mult`, $\mathbf{m}$), prime moduli (`vocab_sizes`, $V_h$), and head offsets (`offsets`, $O_h$), row $r$ in the source table corresponds to a completely different equivalence class of n-grams than row $r$ in the target table. No static row-wise permutation or averaging exists.
2. **Latent Subspace Misalignment:** Even when evaluated on identical token tuples $(t_{i-2}, t_{i-1}, t_i)$, the retrieved vectors $\mathbf{e}_{38} \in \mathbb{R}^{2048}$ and $\mathbf{e}_4 \in \mathbb{R}^{2048}$ occupy differently rotated, non-linearly warped subspaces. Direct vector addition $\mathbf{e}_4 + \alpha \mathbf{e}_{38}$ injects orthogonal noise. A learned nonlinear map $T: \mathbb{R}^{2048} \to \mathbb{R}^{2048}$ is required at runtime.

### 2.4 Recall vs. Recognition: Validating 50B-Scale Priors with ~3B Active Parameters

A ~3B-active MoE model does not need to know the ground-truth answer at `blk.1` to safely accept external n-gram information:

1. **Coarse Directional Filtering at `blk.1`:** The stock vector $\mathbf{v}_4$ acts as a coarse directional compass in $\mathbb{R}^{2048}$. Requiring $\cos(\mathbf{v}_4, \mathbf{v}_{38}) > 0.35$ does not verify factual accuracy; it verifies that both tables point into the same semantic neighborhood. Orthogonal components of $\mathbf{v}_{38}$—representing finer lexical/syntactic detail or lower quantization noise (`Q8_0` vs. `IQ4_NL`)—are admitted only when this directional agreement holds.
2. **Downstream Contextual Recognition (Layers 2–39):** Recalling a rare identifier or syntactic idiom from scratch with 3B active parameters is high-entropy; recognizing and amplifying a coherent prior already injected into the residual stream across 38 layers of attention and 256-expert MoE routing is substantially lower-entropy.

---

## 3. Iterative Experimental Progression (Trial-and-Error & Ablations)

### 3.1 Stage 0: Key-Path Perturbation & `alpha_k = 0.0` Preservation

* **Hypothesis:** Injecting aligned $\mathbf{e}_{38}$ into both `ple_key` and `ple_value` paths would improve both gating selectivity and value content.
* **Setup:** Paired lookup injection at `blk.1` with non-zero key blend weight $\alpha_k > 0$ (`[TODO: exact alpha_k values from Stage 0 logs]`).
* **Failure Mode / Symptom:** Perturbing `ple_key` destabilized the downstream `ple_norm_conv` (`F32`) and `ple_conv1d` (`F16`) gating dynamics, degrading perplexity relative to stock `6.8270` (`[TODO: exact PPL from Stage 0]`).
* **Root-Cause Diagnosis:** `ple_conv1d` is tightly calibrated to the temporal norm and phase distribution of stock `e_4` key projections; small distribution shifts in `ple_key` amplify across the causal convolution.
* **Fix:** Locked the key path strictly to stock Qwen 4 (`alpha_k = 0.0`) and restricted Dual-PLE exclusively to the `ple_value` (`W_v_tgt`) path.
* **Quantitative Outcome:** Eliminated gating drift; all subsequent stages held `alpha_k = 0.0`.

### 3.2 Stages 1–2: Linear Alignment (Procrustes & Operator SVD)

* **Hypothesis:** The subspace discrepancy between $\mathbf{e}_{38}$ and $\mathbf{e}_4$ can be closed by a global linear operator $T \in \mathbb{R}^{2048 \times 2048}$ fit via orthogonal Procrustes (`step1_verify_and_procrustes.py`) or operator SVD (`step2a_operator_svd.py`).
* **Setup:** Fit linear $T^*$ on paired `(e_38, e_4)` samples and evaluated grafted shard-2 PPL (`stage3_T_star.f32`, `stage4_T_best.pt`).
* **Failure Mode / Symptom:** Systematic norm shrinkage on projected vectors and high residual error on rare/long-tail n-grams; PPL failed to beat stock `6.8270` consistently (`[TODO: exact PPL from stage3d_eval.log / stage5_eval.log]`).
* **Root-Cause Diagnosis:** Because 16 independent hash heads map colliding n-grams into different regions of $\mathbb{R}^{2048}$, the optimal mapping from $\mathbf{e}_{38}$ to $\mathbf{e}_4$ is state-dependent and non-linear; a single global matrix $T$ averages conflicting local rotations and shrinks norms toward the mean.
* **Fix:** Abandoned pure linear maps in favor of a residual nonlinear MLP/SwiGLU projector.

### 3.3 Stages 3–5: Residual SwiGLU-4096 Aligner (`v3_s100`)

* **Hypothesis:** A residual SwiGLU projector (`2048 -> 4096 -> 2048`) with a direct linear skip branch (`W_skip + b_skip`) can preserve global linear alignment while modeling local nonlinear corrections per n-gram neighborhood.
* **Setup:** Trained `dual_ple_swiglu_15m_v3_s100.bin` (`DPS2` format, $29,370,368$ parameters) on 15M paired `(e_38, e_4)` lookups.

The forward pass of the `DPS2` aligner is defined as:

$$\mathbf{z}_{\text{norm}} = \text{RMSNorm}(\mathbf{e}_{38}) = \frac{\mathbf{e}_{38}}{\sqrt{\frac{1}{2048}\sum_{j=1}^{2048} e_{38,j}^2 + 10^{-6}}}$$

$$\mathbf{h} = \text{SiLU}(\mathbf{z}_{\text{norm}} W_{\text{gate}}^\top + \mathbf{b}_{\text{gate}}) \odot (\mathbf{z}_{\text{norm}} W_{\text{up}}^\top + \mathbf{b}_{\text{up}})$$

$$\mathbf{e}_{\text{aligned}} = (\mathbf{e}_{38} W_{\text{skip}}^\top + \mathbf{b}_{\text{skip}}) + \mathbf{h} W_{\text{down}}^\top$$

$$\mathbf{v}_{38} = \mathbf{e}_{\text{aligned}} W_{v,\text{tgt}}^\top$$

where $W_{\text{skip}} \in \mathbb{R}^{2048 \times 2048}$, $W_{\text{gate}}, W_{\text{up}} \in \mathbb{R}^{4096 \times 2048}$, $W_{\text{down}} \in \mathbb{R}^{2048 \times 4096}$, $\mathbf{b}_{\text{skip}} \in \mathbb{R}^{2048}$, and $\mathbf{b}_{\text{gate}}, \mathbf{b}_{\text{up}} \in \mathbb{R}^{4096}$.

* **Quantitative Outcome:** Paired with GPU cosine gating, achieved `6.8024` 24-chunk PPL (`-0.0246` vs. stock `6.8270`).

### 3.4 Unconditional Blending vs. GPU `W_v_tgt` Cosine Gating

* **Hypothesis:** Blending $\mathbf{v}_{38}$ unconditionally with fixed $\alpha_v$ would uniformly transfer Qwen 3.8 n-gram knowledge.
* **Failure Mode / Symptom:** Unconditional blending degraded PPL on tokens where hash collisions in either table or out-of-distribution n-grams caused $\mathbf{v}_{38}$ to diverge from $\mathbf{v}_4$ (`[TODO: exact PPL for wv_cos_gate=0]`).
* **Fix:** Implemented a per-token cosine gate directly in `W_v_tgt` space (`dual_ple_wv_cos_gate_kernel`):

$$\cos_v = \frac{\mathbf{v}_4 \cdot \mathbf{v}_{38}}{\sqrt{\max(\|\mathbf{v}_4\|_2^2, 10^{-12})} \cdot \sqrt{\max(\|\mathbf{v}_{38}\|_2^2, 10^{-12})}}$$

$$u = \text{clamp}\!\left(\frac{\cos_v - \cos_{\min}}{1.0 - \cos_{\min}},\, 0.0,\, 1.0\right), \qquad a_{\text{eff}} = \alpha_v \cdot u$$

$$\mathbf{v}_{\text{out}} = \mathbf{v}_4 + a_{\text{eff}} \cdot (\mathbf{v}_{38} - \mathbf{v}_4)$$

| Configuration | `alpha_v` | `cos_min` | `wv_cos_gate` | 24-Chunk PPL (`IQ4_XS`) | Delta vs. Stock |
| --- | --- | --- | --- | --- | --- |
| Stock `Qwen4-35B-A3B` | `0.00` | — | `0` | `6.8270` | `0.0000` |
| Unconditional Blend | `[TODO]` | `—` | `0` | `[TODO: exact value]` | `[TODO]` |
| Cosine Gate Sweep A | `[TODO]` | `[TODO]` | `1` | `[TODO: exact value]` | `[TODO]` |
| **Cosine Gate Final (`v3_s100`)** | **`0.75`** | **`0.35`** | **`1`** | **`6.8024`** | **`-0.0246`** |

---

## 4. Training & Alignment Methodology

### 4.1 Paired Lookup Dataset Construction

* **Scale:** 15M token positions generating paired $(\mathbf{e}_{38}, \mathbf{e}_4) \in \mathbb{R}^{2048} \times \mathbb{R}^{2048}$ lookup vectors (`train_dual_ple_swiglu_15m.py`).
* **Domain Mix & Filtering:** `[TODO: exact corpus composition, domain percentages, OOD/collision filtering rules, and train/val split from step3b_prepare_corpus.py / train_dual_ple_swiglu_15m.py]`.

### 4.2 Optimization & Loss Specification

* **Optimizer / Schedule / Batch Size / Epochs:** `[TODO: exact optimizer (e.g., AdamW), peak LR, schedule, batch size, epochs, and wall-clock time on RTX 5060 Ti from train_dual_ple_swiglu_15m.py]`.
* **Loss Function:** `[TODO: exact loss formulation — L2 / cosine / W_v-projected loss and norm regularization terms from train_dual_ple_swiglu_15m.py]`.

### 4.3 Precision Asymmetry & Cross-Quant Behavior

In deployment, the two lookup branches operate at asymmetric bit-widths:

* **Source branch (`e_38`):** Always `Q8_0` (`40.53 GiB` mmap, 8-bit symmetric per-32-element block with `F16` scale).
* **Target branch (`e_4`):** `IQ4_NL` (4-bit non-linear codebook) in `IQ4_XS` / `NVFP4` deployments.

Because `v3_s100` was trained directly on `Q8_0 -> IQ4_NL` pairs, it does not require retraining across different base-model quants (`NVFP4`, `IQ4_XS`, `Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`):

1. `e_38` is invariant (always sourced from the same `Q8_0` table).
2. `blk.1.ple_value` (`BF16`), `ple_conv1d` (`F16`), and `ple_norm_conv` (`F32`) remain unquantized across standard quantization levels.
3. On higher-precision target quants (`Q6_K`, `Q8_0`), reduced 4-bit quantization noise in $\mathbf{v}_4$ reduces false-negative gate closures (`cos < 0.35`). On aggressive low-bit quants (`IQ2`/`IQ3`), reducing `alpha_v` to `0.65–0.70` is recommended to prevent over-weighting noisy gate activations.

---

## 5. Quantitative Evaluation & Diagnostics

### 5.1 Perplexity (`llama.cpp`, 24-Chunk Evaluation)

| Model / Quant | Configuration | 24-Chunk PPL | Delta |
| --- | --- | --- | --- |
| `Qwen4-35B-A3B` (`IQ4_XS`) | Stock (`DUAL_PLE_DISABLE=1`) | `6.8270` | — |
| `Qwen4-35B-A3B` (`IQ4_XS`) | Dual-PLE (`v3_s100`, `alpha_v=0.75`, `cos_min=0.35`) | **`6.8024`** | **`-0.0246`** |
| `Qwen4-35B-A3B` (`Q6_K`) | Stock vs. Dual-PLE | `[TODO]` | `[TODO]` |
| `Qwen4-35B-A3B` (`Q8_0`) | Stock vs. Dual-PLE | `[TODO]` | `[TODO]` |

### 5.2 Gate & Telemetry Statistics (`DUAL_PLE_COS_DIAG=1`)

Measured on a 210-token prefill prompt in `Basalt` (`NVFP4`, RTX 5060 Ti 16 GB) after resolving the `ngram_rows()` stride bug:

* **Prompt-wide means (210 tokens):** `avg_cos = 0.3917`, `avg_a_eff = 0.1518`, `avg_n4 = 11.42`, `avg_n38 = 6.47`.
* **Distribution percentiles (median / p90 / p99):** `[TODO: compute from full 210-token DUAL_PLE_COS_DIAG=1 log]`.
* **Collision rejection:** Tokens with `cos < 0.35` clamp strictly to `a_eff = 0.000000`, falling back to stock $\mathbf{v}_4$.
* **High-agreement token samples:**

| Token Index `t` | `cos` | `a_eff` | `||val_4||` (`n4`) | `||val_38||` (`n38`) |
| --- | --- | --- | --- | --- |
| `43` | `0.996397` | `0.745843` | `10.3857` | `12.5601` |
| `59` | `0.917431` | `0.654728` | `12.3613` | `12.1962` |
| `97` | `0.994954` | `0.744178` | `19.8191` | `22.3648` |
| `149` | `0.996770` | `0.746273` | `17.1207` | `17.9338` |
| `170` | `0.930355` | `0.669640` | `17.2043` | `16.9145` |

* **Speculative Verify Decode Note (`t = 0..7`):** In `verify/execution.cpp`, active draft tokens (`t = 0, 1, 2`) produced distinct values (`t=0: cos=0.2718`, `t=1: cos=0.2897`, `t=2: n38=5.1711`), whereas inactive padding slots (`t = 3..7`) produced identical constant values (`cos=0.085731`, `n38=4.3641`) because both stock PLE and Dual-PLE read the same padding token in unused verify slots.

### 5.3 Throughput & VRAM Budget (`Basalt` NVFP4, RTX 5060 Ti 16 GB)

| Runtime Mode | Context / KV | Stock (`DUAL_PLE_DISABLE=1`) | Dual-PLE ON | Overhead |
| --- | --- | --- | --- | --- |
| `basalt` CLI (greedy, `--max-new 12288`) | `int8` KV | `78.92 tok/s` | `74.85 tok/s` | `-4.07 tok/s` (`5.16%`) |
| `basalt serve` (DFlash2 `spec=8`) | `102400` / `nvfp4` KV | `188.5 tok/s` | `[TODO: exact tok/s]` | Fits in `256 MiB` reservation |

**VRAM Allocation Breakdown (RTX 5060 Ti 16 GB):**

| Component | Allocation Formula / Size | Runtime VRAM |
| --- | --- | --- |
| `dual_ple/table` (`Q8_0`) | `40.53 GiB` lazy `mmap` (`MADV_RANDOM`) | `0 MiB` (host page cache) |
| `dual_ple/aligner` (`BF16` weights + `F32` biases) | `29.36M * 2 B` + `10,240 * 4 B` | `~56 MiB` |
| Decode scratch (`vision.cpp:159`) | `(2048*4 + 4096*3 + 2048) * 4 B` | `88 KiB` (`90,112 B`) |
| Verify scratch (`verify/lifecycle.cpp:294`, `T=8`) | `dual_ple_batch_scratch_bytes(8)` | `~768 KiB` |
| Peak prefill scratch (`prefill/ple.cpp`, `sub_max=512`) | `512 * (8 KiB + 96 KiB) + 1024 B` | `~52 MiB` |
| **Total Peak VRAM Overhead** | Within `256 MiB` `memory_plan.cpp` budget | **`~109 MiB`** |

---

## 6. Systems Engineering Postmortems (Basalt CUDA Integration)

### 6.1 Prefill Scratch-Buffer Explosion (`1.60 GiB` vs. `1.53 GiB` Free VRAM)

* **Symptom:** `basalt serve` with `--max-context 102400 --kv nvfp4` loaded cleanly (`1.53 GiB` free VRAM reported in `engine.log`), then crashed 2 seconds later on the first prefill chunk (`chunk 16128`) with out-of-memory.
* **Root Cause (Exact Byte Arithmetic):**
In `src/models/qwen4exp/kernels/dual_ple.cu:317–322`, `dual_ple_batch_scratch_bytes(T)` allocates:

$$\text{f32\_elems} = T \cdot (2048 \times 4 + 4096 \times 3 + 2048) = 22{,}528\,T \implies 90{,}112\,T\text{ B}$$


$$\text{bf16\_elems} = 4096\,T \implies 8{,}192\,T\text{ B}$$


$$\text{sc\_bytes}(T) = 98{,}304\,T + 1024\text{ B} \approx 96\text{ KiB/tok}$$



Combined with `d_emb_dev` ($2048 \times 4\text{ B} = 8\text{ KiB/tok}$), `prefill/ple.cpp:170–171` requested $104\text{ KiB/tok}$. For `nb = 16128`, this required:

$$16{,}128 \times 104\text{ KiB} = 1{,}677{,}312\text{ KiB} \approx 1.60\text{ GiB} > 1.53\text{ GiB free VRAM}$$


* **Fix:** Refactored `prefill/ple.cpp:165–189` to allocate `d_emb_dev` and `d_sc` once for `sub_max = std::min((int) nb, 512)` and iterate over `nb` in 512-token sub-chunks:

$$512 \times 104\text{ KiB} = 53{,}248\text{ KiB} \approx 52\text{ MiB}$$



### 6.2 Sticky CUDA Error Masking (`prefill r_narrow: out of memory`)

* **Symptom:** The OOM in Section 6.1 did not report `"prefill Dual-PLE: out of device memory"`; instead, it surfaced as `"prefill r_narrow: out of memory"` even though `r_narrow` is a CUDA kernel launch (`prefill/kernels_body_entry.inc:154–161`) that performs zero allocations.
* **Call-Chain & Root Cause:**
1. `Prefill::Run::Chunk::ple_rows()` failed `cudaMalloc` at `prefill/ple.cpp:170–171`, leaving `cudaErrorMemoryAllocation` uncleared in CUDA's per-thread sticky error register, and returned `false`.
2. `Prefill::Run::Chunk::ple_layer()` (`prefill/ple.cpp:124–126`) ignored the return value before launching `r_narrow`:
```cpp
const bool ok = ple_rows();
r_narrow(m.Rb, T * D, m.cs); // check("r_narrow") reads sticky cudaGetLastError()
return ok;

```




* **Fix:** Guarded `r_narrow` with `if (!ok) return false;` in `ple_layer()` and called `cudaGetLastError()` inside the failed `cudaMalloc` branch in `ple_rows()`.

### 6.3 N-Gram History Stride Mismatch in `ngram_rows()`

* **Symptom:** Initial `DUAL_PLE_COS_DIAG=1` runs on a 210-token prompt showed:
* `cos` suppressed to `0.12–0.25` (forcing `a_eff = 0.000000` on nearly every token).
* `n38` collapsed to `~3.5` vs. `n4 ~ 10.3`.
* Identical repeated `n38` norms across unrelated tokens (`3.6352` four times, `3.4689` three times).
* Live HTML5 Canvas code generation degraded (producing an inverted snake initialization loop that caused immediate Game Over on tick 1).


* **Root Cause:**
* `src/models/qwen4exp/kernels/ngram.cpp:93` (`ngram_rows()`) indexes `prev[i * n_prev + (n_prev - s)]` (`n_prev = NGRAM_SIZE - 1 = 2`), expecting an expanded `T * 2` oldest-first predecessor array.
* `prefill/ple.cpp:165` passed a 2-element `const int32_t d_prev[2]` array, and `dual_ple.cu:333` (`dual_ple_gather_host`) forwarded `prev2` directly to `ngram_rows()` without expansion.
* For every `i > 0`, `ngram_rows()` read out-of-bounds stack garbage for `ctx[1]` and `ctx[2]`. Whenever stack garbage was negative (`t < 0`), `cut = true` clamped `ctx[1] = c.eos, ctx[2] = c.eos`, causing repeated tokens to hash to identical rows and produce identical `n38` norms (`3.6352`, `3.4689`).


* **Fix (`src/models/qwen4exp/kernels/dual_ple.cu:329–333`):** Expanded `prev2` (`[tok[-2], tok[-1]]`) and `tokens[0..T-1]` into a `T * n_prev` buffer inside `dual_ple_gather_host`:

```cpp
constexpr int n_prev = NGRAM_SIZE - 1;
std::vector<int32_t> prev((size_t) T * n_prev);
for (int i = 0; i < T; ++i) {
    for (int j = 0; j < n_prev; ++j) {
        const int p_idx = i - (n_prev - j);
        prev[(size_t) i * n_prev + j] = (p_idx < 0) ? prev2[n_prev + p_idx] : tokens[p_idx];
    }
}
std::vector<uint32_t> rows((size_t) T * PLE_N_HEADS);
ngram_rows(tokens, prev.data(), T, s.consts, rows.data());

```

* **Quantitative Outcome:** High-agreement `cos` jumped from `0.12–0.25` to `0.83–0.997`, `n38` aligned with `n4` (`19.82` vs. `22.36` at `t=97`), and live code generation recovered full playability.

---

## 7. Artifact, Runtime Interface & Patch Specification

### Container & File Layout

```text
Qwen4-35B-A3B-NVFP4.basalt (72.7 GiB single-file container)
├── [Stock NVFP4 weights + stock IQ4_NL PLE table] (~32.1 GiB)
├── dual_ple/table    : 40.53 GiB raw Q8_0 (320,001,536 rows * 136 B, lazy mmap)
└── dual_ple/aligner  : 112.04 MiB DPS2 (16 B header + FP32 tensors -> uploaded as BF16)
    ├── Header [16 B] : uint32[4] = { kDps2Magic, 2048, 4096, 2048 }
    ├── W_skip        : [2048, 2048] FP32 -> BF16 VRAM
    ├── b_skip        : [2048]       FP32 -> FP32 VRAM
    ├── W_gate        : [4096, 2048] FP32 -> BF16 VRAM
    ├── b_gate        : [4096]       FP32 -> FP32 VRAM
    ├── W_up          : [4096, 2048] FP32 -> BF16 VRAM
    ├── b_up          : [4096]       FP32 -> FP32 VRAM
    └── W_down        : [2048, 4096] FP32 -> BF16 VRAM

```

### Patched `Basalt` Files

| File | Role |
| --- | --- |
| `src/models/qwen4exp/kernels/dual_ple.cu` | `DPS2` loader, `Q8_0` host dequant, `T * 2` `ngram_rows()` wrapper, SwiGLU-4096 kernels, `dual_ple_wv_cos_gate_kernel` |
| `src/models/qwen4exp/prefill/ple.cpp` | 512-token sub-chunked prefill dispatch, `if (!ok) return false;` guard before `r_narrow` |
| `src/models/qwen4exp/load/vision.cpp` | Decode scratch allocation (`dual_ple_decode_scratch_bytes()`) |
| `src/models/qwen4exp/decode/layer_run.cpp` | Single-token decode gather & apply hook |
| `src/models/qwen4exp/decode/verify/lifecycle.cpp` | Speculative verify scratch allocation (`T=8`) |

### Runtime Environment Variables

| Variable | Default | Behavior |
| --- | --- | --- |
| `DUAL_PLE_DISABLE` | `0` | `1` bypasses Dual-PLE and executes stock Qwen 4 PLE for A/B testing |
| `DUAL_PLE_ALPHA_V` | `0.75` | Overrides maximum blend weight $\alpha_v$ |
| `DUAL_PLE_COS_MIN` | `0.35` | Overrides cosine gate threshold $\cos_{\min}$ |
| `DUAL_PLE_WV_COS_GATE` | `1` | `1` enables GPU `W_v_tgt` cosine gating; `0` applies unconditional $\alpha_v$ |
| `DUAL_PLE_COS_DIAG` | `0` | `1` prints per-token `t`, `cos`, `a_eff`, `n4`, `n38` from GPU kernel |

---

## 8. Limitations, Negative Results & Open Experiments

* **Runtime Backend Lock-In:** Stock `Basalt` and stock `llama.cpp` ignore `dual_ple/*` sections; a patched runtime is required to execute the parallel `mmap` lookup, `DPS2` projector, and GPU cosine gate.
* **Disk Footprint & Page-Cache Dependency:** The `Q8_0` table adds `40.53 GiB` to disk. While VRAM overhead is bounded to `~109 MiB` peak, cold-start latency depends on NVMe random-read throughput under `MADV_RANDOM` until hot n-gram pages populate host RAM.
* **Negative Result — Linear Alignment:** Global Procrustes and Operator SVD maps failed to overcome multi-head hash nonlinearity and norm shrinkage.
* **Open Experiment — Quantization Noise vs. Semantic Divergence:** Running the exact same `v3_s100` aligner against a `Q8_0` stock Qwen 4 PLE table (eliminating 4-bit `IQ4_NL` noise on $\mathbf{v}_4$) and comparing `DUAL_PLE_COS_DIAG=1` `avg_cos` against the `IQ4_NL` baseline (`0.3917`) will isolate what fraction of gate closures (`cos < 0.35`) is caused by `IQ4_NL` quantization noise versus true semantic divergence.

---

## 9. Appendix: Experimental Trial Log & Ablation Matrix

| Stage | Change | Status | Observed Symptom | Metric Before | Metric After | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| **Stage 0** | Perturb `ple_key` ($\alpha_k > 0$) | **Fail** | `ple_conv1d` gating drift | `6.8270` PPL | `[TODO]` | Locked `alpha_k = 0.0` permanently |
| **Stage 1–2** | Linear Procrustes / Operator SVD (`T*`) | **Fail** | Norm shrinkage, rare n-gram error | `6.8270` PPL | `[TODO]` | Global linear map insufficient for 16 hash heads |
| **Stage 3–5** | Residual SwiGLU-4096 (`v3_s100`, 15M tok) | **Pass** | Nonlinear alignment in `W_v_tgt` | `6.8270` PPL | `6.8024` PPL | `-0.0246` 24-chunk PPL (`IQ4_XS`) with cosine gate |
| **Gate Ablation** | Unconditional blend (`wv_cos_gate=0`) | **Fail** | Hash-collision / OOD degradation | `6.8270` PPL | `[TODO]` | Fixed by `cos_min=0.35`, `alpha_v=0.75` |
| **Basalt Bug 1** | Full-batch prefill scratch (`nb=16128`) | **Fail** | `1.60 GiB` req vs. `1.53 GiB` free | OOM crash | `~52 MiB` peak | Fixed via 512-token sub-chunks in `prefill/ple.cpp` |
| **Basalt Bug 2** | Unconditional `r_narrow` after OOM | **Fail** | Masked as `prefill r_narrow: OOM` | Misleading err | Clean err | Fixed via `if (!ok) return false;` + `cudaGetLastError()` |
| **Basalt Bug 3** | 2-elem `prev2` passed to `ngram_rows()` | **Fail** | `cos 0.12–0.25`, `n38 ~3.5`, OOB | `a_eff = 0.0` | `cos 0.83–0.997` | Fixed via `T * 2` expansion in `dual_ple_gather_host` |
| **Quant Sweep** | `v3_s100` on `Q6_K` / `Q8_0` stock PLE | **Open** | `[TODO: avg_cos & PPL]` | `avg_cos=0.3917` | `[TODO]` | Isolates `IQ4_NL` noise vs. semantic divergence |
