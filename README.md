# `dflash2-prune`: 96% MLP Pruning & Mixed-Precision Quantization Study on `Muse-Glimmer-1.5-30B` DFlash 2

**An empirical pruning and quantization study on [`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (the official `5.16 GiB bf16` / `1.50 GiB Q4+Q8` DFlash 2 drafter): shrinking it to `508.6 MiB` (`Q4_0` linears + `Q8_0` selector) or `419.0 MiB` (`Q3_0` linears + `Q8_0` selector) in ~87 minutes on 1 GPU using 100% standard SwiGLU weights (`"intermediate_size": 768`, zero custom kernels), with `100.00%` lossless verifier parity and `0 / 10` regressions.**

> **Scope & Limitations:** All results in this repository have been verified **only on `meta-models/Muse-Glimmer-1.5-30B` and its official DFlash 2 drafter (`Muse-Glimmer-1.5-30B-assistant`)**. We have **not yet tested** whether the same `96%` MLP pruning ratio or `CandidateSelector` quantization sensitivity generalizes to other target models, model scales, or DFlash 2 drafter architectures.

### At a Glance: VRAM Saved vs. Performance Retained (`Muse-Glimmer-1.5-30B`)

| Drafter Variant | Params | `bf16` Size | Deployed Quantized Size | VRAM Saved vs Official | Speed / HBM Cut Retained |
|---|---:|---:|---:|---:|---|
| Official Dense DFlash 2 (`19,968`-wide) | `2.77B` | `5.16 GiB` | `1.50 GiB` (`Q4` lin + `Q8` sel) | *baseline* | `100%` (`3.323×` HBM cut across 5 unseen domains) |
| **Pruned `768` (`Q4` lin + `Q8` sel)** *(recommended)* | **`0.85B`** | **`1.59 GiB`** | **`508.6 MiB` (`0.50 GiB`)** | **`-3.57 GiB` (`bf16`) / `-1.00 GiB` (`Q4+Q8`, `3.0×` smaller)** | **`86.1%` raw HBM cut (`91.4%` net BW speed)** · **`-8.6%` net speed** |
| **Pruned `768` (`Q3` lin + `Q8` sel)** *(compact)* | **`0.85B`** | **`1.59 GiB`** | **`419.0 MiB` (`0.41 GiB`)** | **`-1.09 GiB` vs official `Q4+Q8` (`3.7×` smaller, `12.6×` vs `bf16`)** | **`2.866×` HBM cut (`-2.6%` vs `Q4+Q8`, `2.081×` eager wall)** |

*(In plain terms: you cut drafter VRAM by **`3.0×–3.7×`** — freeing **`1.00–1.09 GiB`** at 4-bit/3-bit or **`3.57 GiB`** in `bf16` — for roughly **`~8.6%–11%`** less net bandwidth-adjusted decode speed, with **zero** output quality loss.)*

---

## What We Found

### 1. `71.9%` of `Muse-Glimmer-1.5-30B-assistant`'s Weights Are SwiGLU MLPs

Inspecting `meta-models/Muse-Glimmer-1.5-30B-assistant` (`5.164 GiB bf16`, `81` tensors, `5` layers, `hidden_size = 6656`, `intermediate_size = 19968`, `vocab = 202,048`) shows where the footprint actually lives:

| Component (`Muse-Glimmer-1.5-30B-assistant`) | Exact Shapes | `bf16` Size | Share |
|---|---|---:|---:|
| **`5×` Dense SwiGLU MLPs** | `gate/up/down [19968, 6656]` × 5 | **`3,802.5 MiB` (`3.71 GiB`)** | **`71.9%`** |
| `5×` Cross-Context GQA Attention (`32Q/8KV`) | `q/o [4096, 6656]`, `k/v [1024, 6656]` × 5 | `650.0 MiB` | `12.3%` |
| `5`-Tap Target Context Fusion (`fc`) | `[6656, 33280]` | `422.5 MiB` | `8.0%` |
| `10×` `GroupedDynamicCausalConv` | `[1664, 6656]` + `[2, 2, 6656]` × 10 | `211.7 MiB` | `4.0%` |
| `CandidateSelector` (`rank=256`, `202k` vocab) | `2 × [202048, 256]` + `[256, 6656]` | `200.6 MiB` | `3.8%` |
| **Total Drafter (`model.safetensors`)** | *(shares target's `721 MiB Q4_0` `lm_head`)* | **`5,287.3 MiB` (`5.16 GiB`)** | **`100.0%`** |

Because this drafter reads 5-tap hidden states straight from the frozen 30B target (`L1, L13, L25, L37, L49`) and shares its `lm_head`, it did **not** need `19,968` MLP neurons in our tests:

- **Pruning `96.2%` of MLP width (`19,968 → 768`, leaving just `41.1 MiB Q4_0` across all 5 layers)** via activation-weighted neuron selection + multi-anchor dual-teacher distillation (`3,000` steps / `11.52M` masked tokens, `~87 min` on 1× H200) retains **`86.1%` of HBM sweep cut (`91.4%` net bandwidth-adjusted speed)** across 5 unseen external benchmarks (`15,360` generated tokens/model, `0/10` regressions).
- **The surviving `41.1 MiB` (`r = 768`) SwiGLU MLP is essential, not redundant:** Zeroing those last `768` neurons crashes mean acceptance by **`-84.9%`** (`1.957 → 0.295`), cuts HBM speedup from `2.942×` to `1.293×`, and causes **`8 / 10` wall-clock regressions** (`0.943×`).
- **100% drop-in standard DFlash 2 architecture:** Exported weights match all **`81 / 81`** standard tensor keys with `"intermediate_size": 768` and zero custom kernels — directly usable in `z-lab/dflash`, `vLLM`, `SGLang`, and `llama.cpp`.

### 2. Mixed-Precision Quantization Findings (on `Muse-Glimmer-1.5-30B-assistant`)

- **Dense linear layers** (`fc`, GQA attention, conv projections, pruned `768`-wide SwiGLU) quantized cleanly to **`Q4_0`** and **`Q3_0`**:
  - **`Q4_0` linears + `Q8_0` `CandidateSelector` (`508.6 MiB`):** **`2.942×`** HBM cut, **`1.957`** mean accepted tokens/sweep, **`2.109×`** eager wall speedup, `0/10` regressions.
  - **`Q3_0` linears + `Q8_0` `CandidateSelector` (`419.0 MiB` — `12.6×` smaller than `bf16`, `3.7×` smaller than `1.50 GiB` official `Q4+Q8`):** **`2.866×`** HBM cut, **`1.882`** mean accepted tokens/sweep, **`2.081×`** eager wall speedup, `0/10` regressions.
- **`CandidateSelector` was sensitive to `Q4_0`:** Quantizing its rank-256 vocabulary codebooks (`[202048, 256]`) to `Q4_0` spiked codebook RMSE **`16×`** (`0.0066 → 0.1049`) and lost **`-11.7%` of HBM speedup** just to save `49 MiB` (`~4 KiB` read per sweep). Keeping `CandidateSelector` in **`Q8_0`** (`104.8 MiB`) preserved **`95.8%+`** of full `bf16` acceptance.

---

## How We Tested It to Be Sure It Is Correct

Speculative decoding benchmarks are easy to fool with overfitting, silent verifier bugs, clock drift, or cherry-picked prompts. Every claim above was verified with six independent checks:

1. **Exact Lossless Verifier Parity (`100.00%` on every single run):**
   Every speculative decode run compares greedy (`T = 0.0`) output token-for-token against the frozen stock 30B target and uses exact speculative rejection sampling for stochastic (`T = 0.7, top_p = 0.9`) decoding. Every benchmark below passed with **`100.00%` parity** — target model quality cannot degrade.
2. **Strict Train/Eval Split + Live Unseen Validation During Distillation:**
   Training streamed 5 diverse public sources (code, chat, general web/books, math, instruction — `11.52M` masked tokens) while logging live held-out teacher KL every 250 steps across **4 unseen validation domains** (`MiniPile`, `UltraChat`, `GSM8K`, `Multilingual`). Held-out KL dropped monotonically from **`1.2386 → 0.5344`** through step `3,000` across all 4 domains with zero overfitting.
3. **5 Unseen External HuggingFace Test Splits (`15,360` Generated Tokens/Model):**
   Final headline numbers were evaluated on external test splits never seen during training (`HumanEval` test, `GSM8K` test, `MiniPile` test, `UltraChat` test, `OASST2` non-English validation) across `12` prompts × `128` tokens × `T ∈ {0.0, 0.7}`.
4. **Shared Baseline & Clock-Drift Controls:**
   Ablations reuse a single cached stock baseline across all configs on the same GPU, and paired head-to-head runs explicitly log baseline drift (**`-0.14%`** on the 5-domain suite, **`-0.02%`** on the 10-regime suite) so thermal or boost-clock shifts cannot fake speedups.
5. **10-Regime Failure-Mode Stress Suite (Where Drafters Usually Break):**
   Tested explicitly on adversarial regimes — high-entropy creative text, random unpredictable strings, short 16-token generations, 1024+-token long context, dense code symbols, symbolic math, and out-of-distribution multilingual — measuring **`0 / 20` projected native C++/CUDA regressions**.
6. **Causal `MLP = 0` Control & Per-Component Quantization Sweep:**
   Verified on the exact same weights and prompts that zeroing the `41.1 MiB` pruned `768` MLP destroys acceptance (`-84.9%`, `8/10` regressions), and swept `bf16 → Q8 → Q4 → Q3 → Q2` per component group with exact RMSE logging to isolate why `CandidateSelector` needs `Q8_0`.

---

## Measured Results (`1× H200 NVL`, Frozen `Muse-Glimmer-1.5-30B`)

### 1. Wide-Text External Generalization (5 Unseen HF Test Splits, `15,360` Tokens/Model)

Evaluated on `12` prompts × `128` tokens × `T ∈ {0.0, 0.7}` (`-0.14%` clock drift, `100.00%` parity). Raw outputs: [results/wide_external_5domain/compare_wide_external_v4.md](results/wide_external_5domain/compare_wide_external_v4.md).

| External Held-Out Test Split | `T` | Official Dense DFlash 2 (`1.55 GiB Q4_0`) | **Pruned DFlash 2 (`768`-wide, `~501 MiB Q4_0`, `3.1×` smaller)** | HBM Cut Retained |
|---|---:|---:|---:|---:|
| **`ext_humaneval_code`** (`HumanEval` test) | `0.0` / `0.7` | `2.12×` / `4.90×` · `2.30×` / `4.05×` | **`1.88×` / `4.29×` · `2.02×` / `3.54×`** | **`87.6%` / `87.4%`** |
| **`ext_gsm8k_math`** (`GSM8K` test) | `0.0` / `0.7` | `2.98×` / `4.98×` · `2.62×` / `4.56×` | **`2.42×` / `4.08×` · `2.11×` / `3.66×`** | **`81.9%` / `80.3%`** |
| **`ext_minipile_test`** (`MiniPile` test) | `0.0` / `0.7` | `1.99×` / `2.82×` · `1.49×` / `2.29×` | **`1.74×` / `2.51×` · `1.35×` / `2.11×`** | **`89.0%` / `92.1%`** |
| **`ext_ultrachat_test`** (`UltraChat` test) | `0.0` / `0.7` | `1.69×` / `2.69×` · `1.61×` / `2.47×` | **`1.53×` / `2.40×` · `1.36×` / `2.12×`** | **`89.2%` / `85.8%`** |
| **`ext_oasst2_multilingual`** (`OASST2` non-EN val) | `0.0` / `0.7` | `1.45×` / `2.34×` · `1.33×` / `2.13×` | **`1.30×` / `2.09×` · `1.11×` / `1.81×`** | **`89.3%` / `85.0%`** |
| **Overall (`10` configs, `0/10` regressions)** | — | **`1.957×` wall / `3.323×` HBM** | **`1.681×` wall / `2.861×` HBM** | **`86.1%` HBM (`91.4%` net BW speed)** |

> Accounting for `1.05 GiB` less draft HBM streamed per sweep (`16.92 GiB` vs `17.97 GiB` incl. `15.7 GiB` `Q4_0` target + shared `721 MiB` `lm_head`), the pruned drafter delivers **`91.4%` of Dense DFlash 2's bandwidth-bound throughput** (`5.91` vs `5.41 GiB/tok`) while freeing **`> 1.05 GiB` of VRAM**.

### 2. Pure Standard `768`-Wide Deployment & Controlled `MLP = 0` Causal Ablation

Evaluated on the same 5 unseen external splits (`8` prompts × `128` tokens × `T ∈ {0.0, 0.7}`, shared cached stock baseline, `100.00%` verifier parity). Raw outputs: [results/mlp_ablation/ablation_monarch_vs_pruned768.md](results/mlp_ablation/ablation_monarch_vs_pruned768.md).

| Configuration (Pure Standard DFlash 2, Zero Custom Kernels) | Deployed Size | Mean HBM Cut | Mean Acc | Eager Wall | Regressions | Parity |
|---|---:|---:|---:|---:|---:|---:|
| **`Pruned 768` (`Q4_0` linears + `Q8_0` selector)** *(recommended)* | **`508.6 MiB`** | **`2.942×`** | **`1.957`** | **`2.109×`** | **`0 / 10`** | **`100.00%`** |
| **`Pruned 768` (`Q3_0` linears + `Q8_0` selector)** *(compact)* | **`419.0 MiB`** | **`2.866×`** | **`1.882`** | **`2.081×`** | **`0 / 10`** | **`100.00%`** |
| `MLP = 0` control (`Q4_0` linears + `Q8_0` selector, SwiGLU zeroed) | `467.4 MiB` | `1.293×` | `0.295` | `0.943×` | `8 / 10` | `100.00%` |

Per-domain HBM sweep cut (`T = 0.0` / `T = 0.7`):

| Configuration | Size | `HumanEval` | `GSM8K` | `UltraChat` | `MiniPile` | `OASST2 ML` |
|---|---:|---:|---:|---:|---:|---:|
| **`Pruned 768` (`Q4` lin + `Q8` sel)** | `508.6 MiB` | `4.91× / 3.07×` | `3.95× / 3.71×` | `2.30× / 2.28×` | `2.54× / 2.02×` | `2.53× / 2.10×` |
| **`Pruned 768` (`Q3` lin + `Q8` sel)** | `419.0 MiB` | `4.73× / 3.21×` | `3.89× / 3.42×` | `2.19× / 2.29×` | `2.44× / 2.12×` | `2.45× / 1.95×` |
| `MLP = 0` control | `467.4 MiB` | `1.61× / 1.39×` | `1.48× / 1.39×` | `1.19× / 1.15×` | `1.30× / 1.22×` | `1.12× / 1.08×` |

### 3. Granular Quantization Sensitivity Sweep (`bf16 → Q8 → Q4 → Q3 → Q2`)

Measured across all 5 unseen external splits (`8` prompts × `128` tokens × `T ∈ {0.0, 0.7}`, `100.00%` parity, `0/10` regressions). Raw outputs: [results/quantization_sweep/quant_sweep_option_b_v4.md](results/quantization_sweep/quant_sweep_option_b_v4.md).

| Precision Configuration | Linears | `CandidateSelector` | Mean HBM Cut | vs `bf16` | Mean Acc | `Linear / Selector` RMSE |
|---|---|---|---:|---:|---:|---|
| `bf16` reference | `bf16` | `bf16` | **`3.043×`** | `100.0%` | `2.061` | `0.0000 / 0.0000` |
| `Q8_0` all | `q8_0` | `q8_0` | **`2.974×`** | **`97.7%`** | `1.991` | `0.0002 / 0.0066` |
| **`Q4_0` linears + `Q8_0` selector** *(sweet spot)* | **`q4_0`** | **`q8_0`** | **`2.915×`** | **`95.8%`** | **`1.931`** | **`0.0030 / 0.0066`** |
| `Q4_0` linears + `Q4_0` selector *(selector cliff)* | `q4_0` | `q4_0` | `2.560×` | `84.1%` | `1.575` | `0.0030 / 0.1049` |
| `Q3_0` linears + `Q4_0` selector | `q3_0` | `q4_0` | `2.496×` | `82.0%` | `1.509` | `0.0071 / 0.1049` |
| `Q2_0` linears + `Q4_0` selector | `q2_0` | `q4_0` | `2.172×` | `71.4%` | `1.184` | `0.0136 / 0.1049` |

*(Paired with Table 2 above, keeping `CandidateSelector` at `Q8_0` while dropping linears to `Q3_0` recovers almost the entire cliff: `2.866×` HBM cut at just `419.0 MiB`.)*

### 4. 10-Regime Failure-Mode Stress Suite

Raw outputs (covering `long_context`, `repetitive_boilerplate`, `code_symbols`, `math_symbolic`, `multilingual_oos`, `high_entropy_creative`, `random_unpredictable`, `short_generation`, `structured_json`, `chat_assistant`): [results/failure_modes_10regime/compare_10regime_v4.md](results/failure_modes_10regime/compare_10regime_v4.md).
- **`0 / 20` projected native C++/CUDA regressions** (`-0.02%` clock drift, `100.00%` parity).
- Peak HBM cuts: **`10.50×`** on repetitive boilerplate, **`6.30×`** on `1024+`-token long context, **`3.60×`** on symbolic math, **`3.23×`** on dense code symbols — while staying safely positive even on worst-case high-entropy and random prompts.

---

## Quickstart

### 1. Download Pre-Pruned Weights (GitHub Release `v0.1.0`)

Pre-pruned, standard `81/81`-key drop-in weights (`Muse-Glimmer-1.5-30B-DFlash2-Pruned768`, `1.59 GiB bf16`, `"intermediate_size": 768`) are attached directly to the [`v0.1.0` GitHub Release](https://github.com/Sollockk/dflash2-prune/releases/tag/v0.1.0):

```bash
mkdir -p exports/Muse-Glimmer-1.5-30B-DFlash2-Pruned768
cd exports/Muse-Glimmer-1.5-30B-DFlash2-Pruned768
curl -L -O https://github.com/Sollockk/dflash2-prune/releases/download/v0.1.0/config.json
curl -L -O https://github.com/Sollockk/dflash2-prune/releases/download/v0.1.0/model.safetensors
curl -L -O https://github.com/Sollockk/dflash2-prune/releases/download/v0.1.0/SHA256SUMS.txt
sha256sum -c SHA256SUMS.txt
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

### 4. Export Drop-In Standard `model.safetensors` + `config.json` (For `z-lab/dflash` / `vLLM` / `SGLang` / `llama.cpp`)
```bash
python scripts/export_safetensors.py \
  --checkpoint checkpoints/your_pruned_checkpoint.pt \
  --out-dir exports/Muse-Glimmer-1.5-30B-DFlash2-Pruned768
```
*(Model weights are excluded via `.gitignore` and distributed as [GitHub Release assets](https://github.com/Sollockk/dflash2-prune/releases).)*

### 5. Reproduce the Verification Suite (Wide 5-Domain Benchmark & Quantization Sweep)
```bash
# 5-domain unseen external benchmark (HumanEval, GSM8K, UltraChat test, MiniPile test, OASST2 multilingual)
python scripts/benchmark_dflash2.py \
  --model-dir /path/to/meta-models__Muse-Glimmer-1.5-30B \
  --dflash2-baseline exports/Muse-Glimmer-1.5-30B-DFlash2-Pruned768 \
  --wide-hf-eval --quant-mode q4_0 --max-prompts-per-cat 12 --gen-len 128

# Granular quantization sensitivity sweep (bf16 -> Q8 -> Q4 -> Q3 -> Q2)
python scripts/eval_quant_sweep.py \
  --model-dir /path/to/meta-models__Muse-Glimmer-1.5-30B \
  --dflash2-checkpoint checkpoints/your_pruned_checkpoint.pt
```
