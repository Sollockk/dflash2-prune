# `dflash2-prune`: 96% MLP Pruning & Mixed-Precision Quantization Study on `Muse-Glimmer-1.5-30B` DFlash 2

**An empirical pruning and simulated-quantization study on [`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (the official `5.16 GiB bf16` / `2.77B`-param DFlash 2 drafter): removing `96.2%` of MLP width (`19,968 → 768`, leaving `0.85B` params / `1.59 GiB bf16`, `"intermediate_size": 768`, zero custom kernels) via ~87 minutes of distillation on 1 GPU retains `86.1%` of target sweep reduction and `85.9%` of measured PyTorch eager wall speedup across 5 external test splits.**

> **Scope & Limitations (Read Before Interpreting Numbers):**
> 1. **Single target model:** Verified **only on `meta-models/Muse-Glimmer-1.5-30B`** and its official DFlash 2 drafter (`Muse-Glimmer-1.5-30B-assistant`). Generalization to other architectures, scales, or drafters is untested.
> 2. **Simulated quantization (quantize-dequantize in `bf16`):** All `Q8`/`Q4`/`Q3`/`Q2` evaluations use fake-quantization (`dflash2_prune/quant.py`: quantize then dequantize back to `bf16`) to measure **quantization-induced acceptance degradation**. Listed quantized sizes (`508.6 MiB`, `419.0 MiB`) are **calculated packed weight estimates**, not measured native packed VRAM or production kernel speeds in `llama.cpp` / `vLLM` / `SGLang`.
> 3. **Sample size & single seed:** External evaluation uses `60` distinct prompts (`12` per domain × `5` HF test splits × `2` temperatures) from a single distillation seed (tokens within each sequence are correlated).
> 4. **Post-hoc `MLP = 0` control:** Zeroing the `768` SwiGLU neurons after training proves *this checkpoint* actively relies on its pruned MLP; it does not rule out an independently distilled MLP-free (`r = 0`) architecture recovering part of that gap, nor establish that `768` is optimal.

### At a Glance: Weight Footprint vs. Measured Performance (`Muse-Glimmer-1.5-30B`)

| Drafter Variant | Params | Actual `bf16` File | Est. Packed Quantized Size | Weight Savings vs Official | Measured 5-Domain Performance (`PyTorch eager`, simulated quant) |
|---|---:|---:|---:|---:|---|
| Official Dense DFlash 2 (`19,968`-wide) | `2.77B` | `5.16 GiB` | `1.50 GiB` (`Q4` lin + `Q8` sel) | *baseline* | `3.323×` sweep cut · `1.957×` eager wall (`0/10` wall reg) |
| **Pruned `768` (`Q4` lin + `Q8` sel)** *(recommended)* | **`0.85B`** | **`1.59 GiB`** | **`508.6 MiB` (`0.50 GiB`)** | **`3.24×` smaller `bf16` (`-3.57 GiB`) · `~3.0×` est. packed** | **`86.1%` sweep cut (`2.861×`) · `85.9%` eager wall (`1.681×`, `-14.1%` vs Dense)** *(12p suite)* · **`2.942×` sweep cut / `2.109×` wall** *(8p `Q4+Q8` ablation)* |
| **Pruned `768` (`Q3` lin + `Q8` sel)** *(compact)* | **`0.85B`** | **`1.59 GiB`** | **`419.0 MiB` (`0.41 GiB`)** | **`~3.7×` est. packed vs official `Q4+Q8`** | **`2.866×` sweep cut (`-2.6%` vs `Q4+Q8`) · `2.081×` eager wall** *(8p ablation)* |

*(Note: an idealized bandwidth-only throughput estimate accounting for `1.05 GiB` less draft weight traffic per sweep gives `91.4%` = `(2.861/3.323) × (17.97/16.92)`, but actual measured PyTorch eager wall-clock retention is **`85.9%`** (`-14.1%`); real native packed engine throughput remains to be measured.)*

---

## What We Found

### 1. `71.9%` of `Muse-Glimmer-1.5-30B-assistant`'s Weights Are SwiGLU MLPs

Inspecting `meta-models/Muse-Glimmer-1.5-30B-assistant` (`5.164 GiB bf16`, `81` tensors, `5` layers, `hidden_size = 6656`, `intermediate_size = 19968`, `vocab = 202,048`) shows where the weight budget lives:

| Component (`Muse-Glimmer-1.5-30B-assistant`) | Exact Shapes | `bf16` Size | Share |
|---|---|---:|---:|
| **`5×` Dense SwiGLU MLPs** | `gate/up/down [19968, 6656]` × 5 | **`3,802.5 MiB` (`3.71 GiB`)** | **`71.9%`** |
| `5×` Cross-Context GQA Attention (`32Q/8KV`) | `q/o [4096, 6656]`, `k/v [1024, 6656]` × 5 | `650.0 MiB` | `12.3%` |
| `5`-Tap Target Context Fusion (`fc`) | `[6656, 33280]` | `422.5 MiB` | `8.0%` |
| `10×` `GroupedDynamicCausalConv` | `[1664, 6656]` + `[2, 2, 6656]` × 10 | `211.7 MiB` | `4.0%` |
| `CandidateSelector` (`rank=256`, `202k` vocab) | `2 × [202048, 256]` + `[256, 6656]` | `200.6 MiB` | `3.8%` |
| **Total Drafter (`model.safetensors`)** | *(shares target's `lm_head`)* | **`5,287.3 MiB` (`5.16 GiB`)** | **`100.0%`** |

Because this drafter reads 5-tap hidden states straight from the frozen 30B target (`L1, L13, L25, L37, L49`) and shares its `lm_head`, it retained most of its drafting ability after aggressive MLP width pruning:

- **Pruning `96.2%` of MLP width (`19,968 → 768`, `146.3 MiB bf16` / `41.1 MiB` est. `Q4_0` across all 5 layers)** via activation-weighted neuron selection + multi-anchor dual-teacher distillation (`3,000` steps / `11.52M` masked tokens, `~87 min` on 1× H200) retained **`86.1%` of target sweep reduction (`2.861×` vs `3.323×`)** and **`85.9%` of measured eager wall speedup (`1.681×` vs `1.957×`)** across 5 external test splits (`0/10` eager wall regressions).
- **This trained checkpoint actively depends on its surviving `768` SwiGLU neurons:** Zeroing them post-hoc crashes mean acceptance by **`-84.9%`** (`1.957 → 0.295`), cuts sweep reduction from `2.942×` to `1.293×`, and causes **`8 / 10` eager wall regressions** (`0.943×`). *(Whether an independently distilled `r = 0` or narrower `r ∈ {128, 256, 512}` architecture can close this gap is an open experiment.)*
- **100% standard DFlash 2 schema:** Exported weights match all **`81 / 81`** standard tensor keys with `"intermediate_size": 768` and zero custom kernels.

### 2. Simulated Quantization Findings (on `Muse-Glimmer-1.5-30B-assistant`)

Using simulated per-group quantization (`quantize → dequantize` in `bf16`) to measure accuracy degradation:

- **Dense linear layers** (`fc`, GQA attention, conv projections, pruned `768`-wide SwiGLU) showed mild acceptance loss down to **`Q4_0`** and **`Q3_0`**:
  - **`Q4_0` linears + `Q8_0` `CandidateSelector`** (`508.6 MiB` est. packed): **`2.942×`** sweep cut, **`1.957`** mean accepted tokens/sweep, **`2.109×`** eager wall speedup, `0/10` regressions.
  - **`Q3_0` linears + `Q8_0` `CandidateSelector`** (`419.0 MiB` est. packed): **`2.866×`** sweep cut (`-2.6%` vs `Q4+Q8`), **`1.882`** mean accepted tokens/sweep, **`2.081×`** eager wall speedup, `0/10` regressions.
- **`CandidateSelector` was uniquely sensitive to `Q4_0`:** Quantizing its rank-256 vocabulary codebooks (`[202048, 256]`) to `Q4_0` spiked codebook RMSE **`16×`** (`0.0066 → 0.1049`) and dropped sweep reduction by **`-11.7%`** (`2.915× → 2.560×`) to save only `~49 MiB` est. packed weight. Keeping `CandidateSelector` in **`Q8_0`** (`104.8 MiB` est. packed) retained **`93.7%` of full `bf16` mean acceptance** (`1.931 / 2.061`) and **`95.8%` of `bf16` sweep reduction** (`2.915 / 3.043`).

---

## Verification Methodology & Caveats

1. **Verifier Correctness (Greedy vs. Stochastic Reported Separately):**
   - **Greedy (`T = 0.0`):** Every benchmark run checks step-level verifier parity against the batch-16 target verifier logits (**`100.00%`** across all runs) AND separately logs end-to-end token sequence match against independent 1-token stock GEMV decoding (`seq_match_vs_1tok_gemv`: mean **`79.7%`** for pruned vs **`81.0%`** for official Dense on the 5-domain suite; mean **`94.0%`** vs **`94.4%`** on the 10-regime suite — differences are from standard `bf16` batch-1 GEMV vs batch-16 GEMM floating-point non-associativity).
   - **Stochastic (`T > 0.0`):** Runtime decoding cannot prove distribution equivalence from a single trajectory; `benchmark.py` reports `exact_verifier_parity = None` for `T > 0.0` *(fixing an earlier version where stochastic parity was hardcoded to `1.0` — note that saved pre-fix JSON artifacts in `results/` still contain that legacy `1.0` field on `T=0.7` rows)*. Instead, stochastic rejection sampling (`dflash2_rejection_verify`) is verified via controlled Monte Carlo distribution-equivalence unit tests in [tests/test_dflash2_prune.py](tests/test_dflash2_prune.py) (`30,000` trials each for `top_p=1.0`, `top_p=0.85`, and multi-token `gamma=3`, asserting total variation distance `< 0.015–0.02`).
2. **Train/Eval Separation & Validation Monitoring:**
   - Distillation streamed 5 public text/code/math/chat sources (`11.52M` masked tokens, single seed) while logging live held-out teacher KL every 250 steps across 4 unseen validation domains (`MiniPile`, `UltraChat`, `GSM8K`, `Multilingual`). Validation KL decreased monotonically (`1.2386 → 0.5344`) over 3,000 steps without diverging.
   - Final head-to-head numbers were evaluated on 5 external HuggingFace test splits (`HumanEval` test, `GSM8K` test, `MiniPile` test, `UltraChat` test, `OASST2` non-EN val — `60` distinct prompts × `128` tokens × `2` temperatures).
3. **Clock-Drift Controls:**
   - Ablation and quantization sweeps reuse a single cached stock baseline on the same GPU; paired head-to-head runs log start-vs-end stock clock drift (`-0.14%` on the 5-domain suite, `-0.02%` on the 10-regime suite).
4. **Failure-Mode Stress Suite & Latency Sensitivity:**
   - Tested across 10 adversarial regimes (`20` configs), reporting **both** actual PyTorch eager regressions (`5/20` pruned vs `1/20` official Dense at `~19 ms` eager draft latency) and a projected native-draft latency sensitivity sweep (`0.5–10.0 ms`).

---

## Measured Results (`1× H200 NVL`, Frozen `Muse-Glimmer-1.5-30B`)

### 1. External 5-Domain Head-to-Head (`60` Distinct Prompts × `128` Tokens × `2` Temps)

Evaluated with simulated `Q4_0` quantization (`-0.14%` clock drift; `100.00%` greedy step-level verifier parity, mean `seq_match_vs_1tok_gemv` = `79.7%` pruned / `81.0%` Dense). Raw outputs: [results/wide_external_5domain/compare_wide_external_v4.md](results/wide_external_5domain/compare_wide_external_v4.md).

| External Held-Out Test Split | `T` | Official Dense DFlash 2 (`2.77B`) | **Pruned DFlash 2 (`768`-wide, `0.85B`)** | Sweep Cut Retained |
|---|---:|---:|---:|---:|
| **`ext_humaneval_code`** (`HumanEval` test) | `0.0` / `0.7` | `2.12×` wall / `4.90×` cut · `2.30×` / `4.05×` | **`1.88×` / `4.29×` · `2.02×` / `3.54×`** | **`87.6%` / `87.4%`** |
| **`ext_gsm8k_math`** (`GSM8K` test) | `0.0` / `0.7` | `2.98×` / `4.98×` · `2.62×` / `4.56×` | **`2.42×` / `4.08×` · `2.11×` / `3.66×`** | **`81.9%` / `80.3%`** |
| **`ext_minipile_test`** (`MiniPile` test) | `0.0` / `0.7` | `1.99×` / `2.82×` · `1.49×` / `2.29×` | **`1.74×` / `2.51×` · `1.35×` / `2.11×`** | **`89.0%` / `92.1%`** |
| **`ext_ultrachat_test`** (`UltraChat` test) | `0.0` / `0.7` | `1.69×` / `2.69×` · `1.61×` / `2.47×` | **`1.53×` / `2.40×` · `1.36×` / `2.12×`** | **`89.2%` / `85.8%`** |
| **`ext_oasst2_multilingual`** (`OASST2` non-EN val) | `0.0` / `0.7` | `1.45×` / `2.34×` · `1.33×` / `2.13×` | **`1.30×` / `2.09×` · `1.11×` / `1.81×`** | **`89.3%` / `85.0%`** |
| **Overall (`10` configs, `0/10` eager wall reg)** | — | **`1.957×` eager wall / `3.323×` sweep cut** | **`1.681×` eager wall / `2.861×` sweep cut** | **`86.1%` sweep cut / `85.9%` eager wall** |

### 2. Pure Standard `768`-Wide Configurations & Post-Hoc `MLP = 0` Control

Evaluated on the same 5 external splits (`8` prompts × `128` tokens × `T ∈ {0.0, 0.7}`, shared cached stock baseline, simulated quant-dequant in `bf16`, `100.00%` greedy step-level verifier parity). Raw outputs: [results/mlp_ablation/ablation_monarch_vs_pruned768.md](results/mlp_ablation/ablation_monarch_vs_pruned768.md).

| Configuration (Pure Standard DFlash 2, Zero Custom Kernels) | Est. Packed Size | Mean Sweep Cut | Mean Acc | Eager Wall | Eager Regressions |
|---|---:|---:|---:|---:|---:|
| **`Pruned 768` (`Q4_0` linears + `Q8_0` selector)** *(recommended)* | **`508.6 MiB`** | **`2.942×`** | **`1.957`** | **`2.109×`** | **`0 / 10`** |
| **`Pruned 768` (`Q3_0` linears + `Q8_0` selector)** *(compact)* | **`419.0 MiB`** | **`2.866×`** | **`1.882`** | **`2.081×`** | **`0 / 10`** |
| `MLP = 0` post-hoc control (`Q4_0` lin + `Q8_0` sel, SwiGLU zeroed) | `467.4 MiB` | `1.293×` | `0.295` | `0.943×` | `8 / 10` |

Per-domain sweep cut (`T = 0.0` / `T = 0.7`):

| Configuration | Est. Packed Size | `HumanEval` | `GSM8K` | `UltraChat` | `MiniPile` | `OASST2 ML` |
|---|---:|---:|---:|---:|---:|---:|
| **`Pruned 768` (`Q4` lin + `Q8` sel)** | `508.6 MiB` | `4.91× / 3.07×` | `3.95× / 3.71×` | `2.30× / 2.28×` | `2.54× / 2.02×` | `2.53× / 2.10×` |
| **`Pruned 768` (`Q3` lin + `Q8` sel)** | `419.0 MiB` | `4.73× / 3.21×` | `3.89× / 3.42×` | `2.19× / 2.29×` | `2.44× / 2.12×` | `2.45× / 1.95×` |
| `MLP = 0` post-hoc control | `467.4 MiB` | `1.61× / 1.39×` | `1.48× / 1.39×` | `1.19× / 1.15×` | `1.30× / 1.22×` | `1.12× / 1.08×` |

### 3. Simulated Quantization Sensitivity Sweep (`bf16 → Q8 → Q4 → Q3 → Q2`)

Measured across all 5 external splits (`8` prompts × `128` tokens × `T ∈ {0.0, 0.7}`, quantize-dequantize in `bf16`, `0/10` eager wall regressions). Raw outputs: [results/quantization_sweep/quant_sweep_option_b_v4.md](results/quantization_sweep/quant_sweep_option_b_v4.md).

| Simulated Precision | Linears | `CandidateSelector` | Mean Sweep Cut | Sweep Cut vs `bf16` | Mean Acc | Acc vs `bf16` | `Linear / Selector` RMSE |
|---|---|---|---:|---:|---:|---:|---|
| `bf16` reference | `bf16` | `bf16` | **`3.043×`** | `100.0%` | `2.061` | `100.0%` | `0.0000 / 0.0000` |
| `Q8_0` all | `q8_0` | `q8_0` | **`2.974×`** | **`97.7%`** | `1.991` | **`96.6%`** | `0.0002 / 0.0066` |
| **`Q4_0` linears + `Q8_0` selector** *(sweet spot)* | **`q4_0`** | **`q8_0`** | **`2.915×`** | **`95.8%`** | **`1.931`** | **`93.7%`** | **`0.0030 / 0.0066`** |
| `Q4_0` linears + `Q4_0` selector *(selector cliff)* | `q4_0` | `q4_0` | `2.560×` | `84.1%` | `1.575` | `76.4%` | `0.0030 / 0.1049` |
| `Q3_0` linears + `Q4_0` selector | `q3_0` | `q4_0` | `2.496×` | `82.0%` | `1.509` | `73.2%` | `0.0071 / 0.1049` |
| `Q2_0` linears + `Q4_0` selector | `q2_0` | `q4_0` | `2.172×` | `71.4%` | `1.184` | `57.4%` | `0.0136 / 0.1049` |

*(Paired with Table 2 above, keeping `CandidateSelector` in `Q8_0` while dropping linears to `Q3_0` recovers most of the selector cliff: `2.866×` sweep cut / `1.882` mean acceptance at `419.0 MiB` est. packed.)*

### 4. 10-Regime Failure-Mode Stress Suite & Draft-Latency Sensitivity

Raw outputs (covering `long_context`, `repetitive_boilerplate`, `code_symbols`, `math_symbolic`, `multilingual_oos`, `high_entropy_creative`, `random_unpredictable`, `short_generation`, `structured_json`, `chat_assistant`): [results/failure_modes_10regime/compare_10regime_v4.md](results/failure_modes_10regime/compare_10regime_v4.md).

- **Measured PyTorch eager wall regressions (`~19 ms` unoptimized eager draft):** **`5 / 20`** configs (`< 1.0×`, concentrated in `high_entropy_creative`, `random_unpredictable`, and `multilingual_oos`), compared to **`1 / 20`** for official Dense DFlash 2 (`-0.02%` clock drift).
- **Projected native regression sensitivity** (`S = (1 + acc) × t_stock / (t_draft + t_verify)` across assumed native draft latencies):

| Assumed Native Draft Latency (`t_draft`) | `0.5 ms` | `0.8 ms` *(script default)* | `1.5 ms` | `3.0 ms` | `5.0 ms` | `10.0 ms` |
|---|---:|---:|---:|---:|---:|---:|
| **Pruned `768` projected regressions (`20` configs)** | `0 / 20` | `0 / 20` | `0 / 20` | `1 / 20` | `3 / 20` | `4 / 20` |
| Official Dense projected regressions (`20` configs) | `0 / 20` | `0 / 20` | `0 / 20` | `0 / 20` | `0 / 20` | `1 / 20` |

- Peak sweep cuts: **`10.50×`** on repetitive boilerplate, **`6.30×`** on `1024+`-token long context, **`3.60×`** on symbolic math, **`3.23×`** on dense code symbols.

---

## Quickstart

### 1. Download Pre-Pruned Weights (GitHub Release `v0.1.0`)

Pre-pruned, standard `81/81`-key drop-in weights (`"intermediate_size": 768`, zero custom kernels) are attached directly to the [`v0.1.0` GitHub Release](https://github.com/Sollockk/dflash2-prune/releases/tag/v0.1.0):

- **For Strata (`strata-glimmer --draft`) / `llama.cpp` (`510.07 MiB` native packed `Q4_0` linears + `Q8_0` selector GGUF):**
```bash
curl -L -O https://github.com/Sollockk/dflash2-prune/releases/download/v0.1.0/Muse-Glimmer-1.5-30B-DFlash2-Pruned768-Q4_0-Q8_0sel.gguf
strata-glimmer --model /path/to/Muse-Glimmer-1.5-30B.gguf \
  --draft ./Muse-Glimmer-1.5-30B-DFlash2-Pruned768-Q4_0-Q8_0sel.gguf
```

- **For `safetensors` (`1.59 GiB bf16`) / re-quantizing locally:**
```bash
mkdir -p exports/Muse-Glimmer-1.5-30B-DFlash2-Pruned768
cd exports/Muse-Glimmer-1.5-30B-DFlash2-Pruned768
curl -L -O https://github.com/Sollockk/dflash2-prune/releases/download/v0.1.0/config.json
curl -L -O https://github.com/Sollockk/dflash2-prune/releases/download/v0.1.0/model.safetensors
curl -L -O https://github.com/Sollockk/dflash2-prune/releases/download/v0.1.0/SHA256SUMS.txt
sha256sum -c --ignore-missing SHA256SUMS.txt
```

### 2. Install & Run Self-Tests (CPU-Only, Zero Downloads)
```bash
pip install -r requirements.txt
CUDA_VISIBLE_DEVICES="" python tests/test_dflash2_prune.py
```

### 3. Reproduce Pruning & Distillation on `Muse-Glimmer-1.5-30B-assistant` (`intermediate_size = 768`)
```bash
python scripts/train_dflash2_prune.py \
  --model-dir /path/to/meta-models__Muse-Glimmer-1.5-30B \
  --dflash2-safetensors /path/to/Muse-Glimmer-1.5-30B-assistant/model.safetensors \
  --out-dir checkpoints \
  --mlp-width 768 \
  --stage1-steps 400 --stage2-steps 3000 \
  --calib-batches 8 --anchor-l2 0.01 --val-every 250
```

### 4. Export Drop-In `model.safetensors` + GGUF (For Strata / `llama.cpp` / `z-lab/dflash` / `vLLM`)
```bash
python scripts/export_safetensors.py \
  --checkpoint checkpoints/your_pruned_checkpoint.pt \
  --out-dir exports/Muse-Glimmer-1.5-30B-DFlash2-Pruned768

# Convert to native packed GGUF (`q4_0_q8_sel` = 510 MiB, `q8_0`, or `bf16`)
python scripts/export_gguf.py \
  --model-dir exports/Muse-Glimmer-1.5-30B-DFlash2-Pruned768 \
  --out exports/Muse-Glimmer-1.5-30B-DFlash2-Pruned768-Q4_0-Q8_0sel.gguf \
  --quant q4_0_q8_sel
```
*(Model weights are excluded via `.gitignore` and distributed as [GitHub Release assets](https://github.com/Sollockk/dflash2-prune/releases).)*

### 5. Reproduce the Verification Suite (Wide 5-Domain Benchmark & Simulated Quantization Sweep)
```bash
# 5-domain external benchmark (HumanEval, GSM8K, UltraChat test, MiniPile test, OASST2 multilingual)
python scripts/benchmark_dflash2.py \
  --model-dir /path/to/meta-models__Muse-Glimmer-1.5-30B \
  --dflash2-baseline exports/Muse-Glimmer-1.5-30B-DFlash2-Pruned768 \
  --wide-hf-eval --quant-mode q4_0 --max-prompts-per-cat 12 --gen-len 128

# Granular simulated quantization sensitivity sweep (bf16 -> Q8 -> Q4 -> Q3 -> Q2)
python scripts/eval_quant_sweep.py \
  --model-dir /path/to/meta-models__Muse-Glimmer-1.5-30B \
  --dflash2-checkpoint checkpoints/your_pruned_checkpoint.pt
```
