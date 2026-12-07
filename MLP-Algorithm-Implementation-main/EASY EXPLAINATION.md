# EASY EXPLANATION: EG-MLP-UWOC

*A plain-language guide to what this project does, how the code is organised, how the method works, which results
to expect and how they will be measured.*

> **Status (8 Dec 2026)**
>
> - The code is written.
> - The 8 mathematical validation tests pass.
> - A one-epoch timing benchmark has been run on synthetic data.
> - Full training and evaluation have **not** been run yet, so **no results exist yet**.
> - Every "expected result" in this document is a **hypothesis**, not a finding.

---

## Table of contents

1. [The problem in one paragraph](#1-the-problem-in-one-paragraph)
2. [Background: the EG channel model (unchanged)](#2-background-the-eg-channel-model-unchanged)
3. [What the paper did (EM) and what we do (MLP)](#3-what-the-paper-did-em-and-what-we-do-mlp)
4. [The data we have](#4-the-data-we-have)
5. [The three estimators we compare](#5-the-three-estimators-we-compare)
6. [Architecture of the proposed approach (MLP-A)](#6-architecture-of-the-proposed-approach-mlp-a)
7. [How training works](#7-how-training-works)
8. [The overall pipeline, step by step](#8-the-overall-pipeline-step-by-step)
9. [File structure: what every file does](#9-file-structure-what-every-file-does)
10. [Metrics: how results are judged](#10-metrics-how-results-are-judged)
11. [Why this approach can be better, and where it might not be](#11-why-this-approach-can-be-better-and-where-it-might-not-be)
12. [What results to expect](#12-what-results-to-expect)
13. [What outputs you will get](#13-what-outputs-you-will-get)
14. [Safety rules built into the code (scientific integrity)](#14-safety-rules-built-into-the-code-scientific-integrity)
15. [Known limitations](#15-known-limitations)
16. [How to run it](#16-how-to-run-it)
17. [Glossary](#17-glossary)

---

## 1. The problem in one paragraph

A laser beam is sent through water to a light detector. Air bubbles and salt make the received light flicker: sometimes
it is strong, sometimes it almost disappears. To design a good underwater optical link, engineers need a **mathematical
description of how the received light flickers**. The base paper (Zedini et al., 2017) proposed such a description, the
**Exponential-Gamma (EG) model**. The model has **4 numbers (parameters)** that must be tuned to the measured data. The
paper tuned them with an iterative algorithm called **EM**. **Our project keeps the same EG model but tunes the 4
numbers with a neural network (MLP) instead of EM.**

---

## 2. Background: the EG channel model (unchanged)

The received (normalised) light intensity is called **I**. The EG model says the probability of observing a given I
is a **mix of two shapes**:

```
f(I) = w · Exponential(I; λ)  +  (1 − w) · Gamma(I; α, β)

     = (w/λ)·e^(−I/λ)  +  (1 − w)·I^(α−1)·e^(−I/β) / (β^α·Γ(α))        ← paper Eq. (1)
```

| Parameter | Meaning in simple words |
|---|---|
| **w** (0 to 1) | How much of the signal behaves like "deep fades" (exponential part). w = 0.3 means 30%. |
| **λ** > 0 | Typical size of the faded intensity in the exponential part. |
| **α** > 0 | Shape of the Gamma part. A big α means a **narrow, sharp peak**, i.e. a stable signal. |
| **β** > 0 | Scale of the Gamma part. The Gamma peak sits around α·β. |

Rules the parameters must obey:

- 0 < w < 1, and λ, α, β > 0.
- **Unit mean** (paper's normalisation): w·λ + (1 − w)·α·β = 1.
- **Scintillation index** (how strongly the light flickers):
  σ²_I = 2wλ² + (1 − w)αβ²(1 + α) − 1  (paper Eq. 4).

**Important:** we never change these equations. We only change *how the 4 numbers are found*.

---

## 3. What the paper did (EM) and what we do (MLP)

**Paper (EM):**

```
measured samples ──► guess θ ──► improve θ ──► improve θ ──► … (hundreds/thousands of loops) ──► final θ
```

EM is a step-by-step search. It needs a starting guess and many iterations, and it can get stuck or run very slowly.

**Ours (MLP):**

```
measured samples ──► summarise them (features) ──► neural network (one pass, ~0.1 ms) ──► θ
```

The network has *learned beforehand* how to read a summary of the data and immediately output good EG parameters.
This is called **amortised estimation**: the hard work is done once during training, and every later estimate is
almost instant.

---

## 4. The data we have

| Item | Details |
|---|---|
| Files | `data/raw/salty_BL0.0.csv … fresh_BL16.5.csv`: **10 files** |
| Conditions | 2 water types (salty, fresh) × 5 air-bubble levels (0, 2.4, 4.7, 7.1, 16.5 L/min) |
| Size | 100,000 intensity samples per file |
| Column used | `I_norm` (normalised received intensity, mean = 1) |
| Nature | **SIMULATED** (computer-generated to resemble the paper's experiments). **Not raw lab measurements.** |
| Labels | There are **no "true" EG parameters** for these files. |

Because the files have no true parameters, the network **cannot be taught directly on them**. That is why the
proposed approach (MLP-A) is trained on a different, synthetic data set where the true parameters are known
(see Section 6).

Each file is cut **in time order** into three blocks:

```
|──────── train 70% ────────|── validation 15% ──|── test 15% ──|
  estimate θ from here         tuning/stopping       final scores only
```

---

## 5. The three estimators we compare

| Name | What it is | Needs labels? | Role |
|---|---|---|---|
| **MLP-A (amortised)** | A neural network trained on many synthetic EG data sets whose true θ is known, then applied once to each real condition. | Synthetic labels only | **Main proposed method** |
| **MLP-B (self-supervised)** | The same network, trained separately for each condition to make the EG model fit that condition's data as well as possible (maximum likelihood). | No | Extra experiment |
| **EM (paper)** | The paper's Algorithm 1, re-implemented and run on **exactly the same data blocks**. | No | Fair baseline |

**Keeping MLP-A and MLP-B separate matters.** MLP-B is really "maximum likelihood done with a neural network". It
optimises the same goal as EM, so it is reported separately and is **not** our main contribution.

---

## 6. Architecture of the proposed approach (MLP-A)

### 6.1 Big picture

```
                 ┌──────────────────────────── TRAINING (done once) ─────────────────────────────┐
                 │                                                                               │
 random θ ──► generate synthetic EG samples ──► features ──► MLP ──► θ̂ ──► loss(θ̂ vs true θ) ──► update │
 (prior)          (15k / 70k / 100k samples)                                                     │
                 └───────────────────────────────────────────────────────────────────────────────┘

                 ┌──────────────────────────── USING IT (per condition) ─────────────────────────┐
 real record ──► train block ──► features ──► trained MLP ──► θ̂ = (w, λ, α, β) ──► EG PDF/CDF ──► metrics │
                 └───────────────────────────────────────────────────────────────────────────────┘
```

### 6.2 Step A: turning thousands of samples into a fixed-size summary (features)

A network needs a fixed-length input, but a data block contains tens of thousands of numbers. So we summarise each
block. Three summaries are tested, each as a **separate experiment**:

| Representation | What it contains | Length |
|---|---|---|
| `histogram` | Fraction of samples in each of 152 bins of intensity | 152 |
| `histogram_plus_stats` | The histogram + 6 statistics: mean, variance, std, skewness, kurtosis, scintillation index | 158 |
| `quantiles_plus_stats` | 99 quantiles (1% … 99%) of ln I + the same 6 statistics | 105 |

Histogram bins:

- **Very narrow bins (width 0.01) around I = 1.** With no bubbles the light barely flickers (spread ≈ 0.015), so a
  coarse histogram would hide the peak.
- **Log-spaced bins near zero.** These capture deep fades down to 10⁻⁴.
- **Log-spaced bins for large values (up to 12).**
- **An underflow and an overflow bin,** so no sample is ever lost.

A square-root is applied to histogram values to balance large and small bins. Variance, std and SI are used on a log
scale because they range over 4 orders of magnitude.

Before entering the network, every feature is **standardised** (mean 0, std 1) using statistics computed **only from
the training set**.

### 6.3 Step B: the neural network

```
 input (152 / 158 / 105 numbers)
        │
   Linear → 128 neurons → ReLU
        │
   Linear →  64 neurons → ReLU
        │
   Linear →  32 neurons → ReLU
        │
   Linear →   3 numbers  (u_w, u_q, u_c)      ← "latent" outputs, any real value
        │
   Safe transformation (next section)
        │
 output θ̂ = (w, λ, α, β)  — always valid, always unit-mean
```

This is the baseline 128-64-32 ReLU architecture requested for the project. The last layer's starting bias is set to
the average training target, so training starts from a sensible guess.

### 6.4 Step C: the safe transformation (w, q, c) → (w, λ, α, β)

**The problem:** a network outputs arbitrary numbers, but EG parameters must obey strict rules (0 < w < 1, positive
values, unit mean).

**The solution:** the network predicts three easier quantities, and the four EG parameters are built from them:

| Network output | Built quantity | Meaning |
|---|---|---|
| u_w | w = (1 − 10⁻⁶) · sigmoid(u_w) | mixture weight, always strictly between 0 and 1 |
| u_q | q = sigmoid(u_q) | q = w·λ = share of the mean coming from the exponential part |
| u_c | c = exp(u_c) | c = 1/α = how "wide" the Gamma peak is |

Then:

```
λ = q / w          α = 1 / c          β = c · (1 − q) / (1 − w)
```

**Why this is clever:** the mean becomes w·λ + (1 − w)·α·β = q + (1 − q) = **1, always, exactly**. No clipping or
patching is needed.

Other benefits:

- Every possible EG distribution with mean 1 can be produced, and nothing invalid can.
- All calculations are done with logarithms, so extreme values do not overflow. The paper's own numbers include
  w ≈ 10⁻¹⁸ and α ≈ 4,000.
- The tiny 10⁻⁶ margin stops w from becoming exactly 1.0 on a computer. That was a real bug found and fixed during
  validation.

### 6.5 Step D: a numerically safe EG formula

For the paper's parameter values (α ≈ 1,000–4,000, β ≈ 0.0002), the textbook formula subtracts huge numbers (~30,000)
from each other and loses precision. The code uses a rearranged version that is **mathematically identical**. It was
checked against 50-digit reference arithmetic, and the error is 10⁻¹³.

---

## 7. How training works

### 7.1 Where the training examples come from (synthetic library)

We create **76,000 artificial data sets** (60,000 train, 8,000 validation, 8,000 test). For each:

1. **Pick random EG parameters θ from a "prior"**, a range wide enough to include every value in the paper's Table I:

   | Parameter | Range |
   |---|---|
   | w | 20% of the time very small (10⁻²⁰ to 10⁻²); otherwise 0.01 to 0.95 |
   | λ | 0.02 to 5 |
   | α | 0.3 to 30,000 |
   | β | computed from the unit-mean rule |

2. Draw 15,000, 70,000 or 100,000 random samples from that EG distribution. These sizes match the blocks the network
   will later read.
3. Normalise to mean 1, exactly like the real data.
4. Compute the features. Store **features + true θ**.

The true θ comes **only** from this generator. EM results and the paper's numbers are **never** used as training
answers.

### 7.2 What the network is punished for (loss functions)

| Loss | Formula (simple form) | Idea |
|---|---|---|
| **Parameter loss** | average of ((predicted latent − true latent) / scale)² over the 3 latent numbers | "Get the numbers right." It is measured in logit/log units so that w = 10⁻¹⁸ and α = 4,000 are handled fairly. |
| **PDF loss** | average of (predicted EG density − true EG density)² on a grid of ~520 intensity points | "Get the *shape* right." |
| **Hybrid** | Parameter loss + γ × PDF loss, with γ ∈ {0.001, 0.01} | Both together. γ is chosen on validation data. |
| **NLL** (MLP-B only) | −average log EG-density of the observed samples | "Make the observed data as likely as possible" (no labels needed). |

### 7.3 Training settings

| Setting | Value |
|---|---|
| Optimiser | Adam |
| Learning rates tried | 0.001, 0.0003 |
| Batch sizes tried | 64, 256 |
| Epochs | up to 300, **early stopping** after 25 epochs without improvement |
| Learning-rate scheduler | halve on plateau |
| Gradient clipping | 10 |
| Seeds | 11, 22, 33 (each final model trained 3 times to check stability) |
| Precision | float64 (validation showed float32 is not accurate enough here) |

**Experiments:** 3 feature types × 3 loss settings (param, hybrid γ = 0.001, hybrid γ = 0.01) = **9 variants**.
For each variant:

- 4 learning-rate/batch combinations are tried, and the best is kept.
- The best combination is retrained with 3 seeds.

That makes 63 training runs in total.

**Choosing the final variant:** the variant whose EG fit gives the lowest NLL on the real data's **validation**
blocks is kept. The test blocks are never used for this choice. If you prefer selection that never reads the real
data, set `variant_selection = "synthetic_val"` in the config.

---

## 8. The overall pipeline, step by step

```
 ┌──────────────────────────┐
 │ 0. Math validation       │  8 tests: PDF, CDF, integral = 1, moments, unit mean,
 │   (validate_math.py)     │  stability, PyTorch = NumPy, paper Table I    ✅ DONE (8/8)
 └────────────┬─────────────┘
              ▼
 ┌──────────────────────────┐
 │ 1. Synthetic library     │  76k artificial EG data sets with known θ
 │   (synthetic.py)         │
 └────────────┬─────────────┘
              ▼
 ┌──────────────────────────┐
 │ 2. Train MLP-A           │  9 variants × (4 HP trials + 3 seeds), early stopping,
 │   (train_mlp.py)         │  pick the best variant
 └────────────┬─────────────┘
              ▼
 ┌──────────────────────────┐
 │ 3. Coverage check        │  Do the real records look like the synthetic ones?
 │   (coverage.py)          │  (out-of-distribution warning)
 └────────────┬─────────────┘
              ▼
 ┌──────────────────────────┐   ┌──────────────────────────┐   ┌──────────────────────────┐
 │ 4. MLP-A estimates       │   │ 5. MLP-B (self-superv.)  │   │ 6. EM baseline           │
 │ (estimate_parameters.py) │   │ (train_selfsup.py)       │   │ (em_baseline.py)         │
 └────────────┬─────────────┘   └────────────┬─────────────┘   └────────────┬─────────────┘
              └──────────────────────────────┼──────────────────────────────┘
                                             ▼
                              ┌──────────────────────────┐
                              │ 7. Evaluate all methods  │  same data, same metrics
                              │   (evaluate.py)          │
                              └────────────┬─────────────┘
                                           ▼
                 ┌─────────────────────────┴─────────────────────────┐
                 ▼                                                   ▼
 ┌──────────────────────────┐                        ┌──────────────────────────┐
 │ 8. Figures (Fig. 2 / 3)  │                        │ 9. Tables & report       │
 │   (plot_results.py)      │                        │   (generate_report.py)   │
 └──────────────────────────┘                        └──────────────────────────┘
```

Steps 4–9 run in two **modes**:

- **split (fair):** θ is estimated from the train block and scored on the unseen test block.
- **full (paper-style):** θ is estimated and scored on the whole 100,000-sample record, like the paper. This is
  labelled as "in-sample".

---

## 9. File structure: what every file does

```
EG-MLP-UWOC/
├── EASY EXPLAINATION.md      ← this file
├── README.md                 ← technical README: install, commands, limitations
├── requirements.txt          ← Python packages needed
├── run_all.sh                ← runs the whole pipeline in order
├── .venv/                    ← private Python 3.13 environment (PyTorch etc.)
│
├── configs/
│   ├── default.toml          ← ALL settings: paths, seeds, ranges, learning rates, metric options
│   └── smoke.toml            ← tiny settings to test the plumbing quickly (results meaningless)
│
├── data/raw/                 ← the 10 simulated CSV files + manifest + checksums (never modified)
│
├── src/                      ← the actual implementation
│   ├── config.py             ← reads the settings file, fixes random seeds, saves run records
│   ├── eg_model.py           ← THE EG MODEL: PDF, CDF, moments, scintillation index, sampling
│   ├── parameterization.py   ← the safe (w, q, c) → (w, λ, α, β) transformation (NumPy + PyTorch)
│   ├── paper_reference.py    ← the paper's Table I numbers (for comparison only, never for training)
│   ├── data_loader.py        ← loads the 10 CSVs, normalises, cuts into train/val/test blocks
│   ├── preprocess.py         ← turns samples into features (histogram / stats / quantiles); scaler
│   ├── synthetic.py          ← creates the synthetic training library with known θ
│   ├── mlp_model.py          ← the 128-64-32 neural network; saving/loading models
│   ├── losses.py             ← parameter loss, PDF loss, hybrid loss, NLL
│   ├── train_mlp.py          ← trains MLP-A: hyper-parameter search, 3 seeds, early stopping, selection
│   ├── estimate_parameters.py← uses the trained MLP-A to estimate θ for each of the 10 conditions
│   ├── train_selfsup.py      ← MLP-B: per-condition likelihood training
│   ├── em_baseline.py        ← the paper's EM algorithm (Eqs. 5–13), several starting points
│   ├── coverage.py           ← checks whether the synthetic data covers the real records
│   ├── metrics.py            ← MSE (Eq. 16), R² (Eq. 17), SI, KS, NLL, validity checks
│   ├── evaluate.py           ← computes all metrics for all methods on the same data
│   ├── plot_results.py       ← paper-style histogram + EG-curve figures (all 5 bubble levels)
│   └── generate_report.py    ← Table I, comparison tables, ablation, timing, data trends
│
├── validation/
│   └── validate_math.py      ← the 8 mathematical tests (no data needed)
│
├── benchmarks/
│   └── one_epoch_benchmark.py← timing test on synthetic data (already run)
│
└── outputs/                  ← everything the pipeline produces (created automatically)
```

---

## 10. Metrics: how results are judged

### 10.1 The paper's two main metrics (used exactly as defined in the paper)

| Metric | Paper eq. | What it compares | Good value |
|---|---|---|---|
| **MSE** | Eq. (16) | The **cumulative** curve of the data (empirical CDF) vs the EG model's CDF, averaged over all N samples: (1/N)·Σ[F_data(Iᵢ) − F_EG(Iᵢ)]² | **Smaller is better** (→ 0) |
| **R²** | Eq. (17) | The **histogram** of the data vs the EG density at each bin: 1 − SS_err/SS_tot | **Closer to 1 is better** |

**Detail:** the paper does not say how many histogram bins it used for R². We use **50 bins** by default and also
report R² for **20, 30, 50 and 100 bins**, so you can see how much the choice matters.

### 10.2 Physical checks

| Check | Meaning |
|---|---|
| **Scintillation index** | Measured σ²_I (from the data, Eq. 3) vs model σ²_I (from θ̂, Eq. 4) |
| **Valid parameters** | All finite, 0 < w < 1, λ, α, β > 0 |
| **Unit mean** | \|w·λ + (1 − w)·α·β − 1\| ≈ 0 |
| **PDF integrates to 1** | ∫ f(I) dI ≈ 1 |

### 10.3 Extra metrics (always labelled "extra", never mixed with the paper's)

| Metric | What it tells you |
|---|---|
| **KS statistic** | Largest gap between the data CDF and the model CDF (smaller = better) |
| **Mean NLL** | How "surprised" the model is by the data (smaller = better fit) |
| **Histogram-PDF MSE** | Average squared gap between histogram and density |
| **R² (bin-averaged)** | R² using the model's average density over each bin instead of its centre value |

### 10.4 Metrics about the estimator itself

| Metric | Where |
|---|---|
| Parameter-recovery error on the **synthetic test set** (true θ known): median relative error of w, λ, α, β, σ²_I | `train_mlp.py` |
| **Seed stability**: mean ± std of θ̂, MSE and R² over 3 seeds | `evaluate.py` |
| **Training time**, **inference time**, **EM time / iterations** | `generate_report.py` |
| **Coverage**: is each real record inside the synthetic feature distribution? | `coverage.py` |

---

## 11. Why this approach can be better, and where it might not be

### 11.1 Possible advantages of the MLP over EM

| Advantage | Why |
|---|---|
| **Speed at use time** | One estimate = feature extraction (1–8 ms) + one network pass (~0.08 ms). EM needs many iterations over all samples, each a full pass over the data. Useful for real-time or embedded channel monitoring. |
| **No starting guess** | EM needs initial values and can converge to a poor solution. The MLP has no initialisation step at use time. |
| **No convergence problems** | EM can take thousands of iterations when w → 0 (the paper's w ≈ 10⁻¹⁸ is a sign of this). The MLP answers in one pass. |
| **Always valid output** | Thanks to the (w, q, c) transformation, every output is a legal, unit-mean EG distribution. EM needs safeguards (e.g. α staying positive). |
| **Same model** | The EG equations are untouched, so all the paper's analytical advantages (closed-form outage probability, BER) still apply. |
| **Robust maths** | Stable formulas tested at extreme values (α up to 10⁵, w down to 10⁻¹⁸). |

### 11.2 Where the MLP may NOT be better (honest expectations)

- **EM directly maximises the likelihood of the specific data set**, so on pure fit quality (NLL, sometimes MSE/R²)
  EM or MLP-B may be **equal or slightly better** than MLP-A.
- **MLP-A can only be as good as its training library.** If a real record looks unlike anything in the synthetic
  library, the estimate may be poor. `coverage.py` detects this.
- **The real records are not truly EG-shaped** (they were simulated with a bubble model), so all three methods may
  show some misfit. That misfit belongs to the model, not to the estimator.

**We will only claim "better" where the numbers show it,** using the fair comparison on identical data blocks.

---

## 12. What results to expect

*These are hypotheses based on the paper and the data inspection. They are not measured results.*

| Condition | What the data looks like | Expected EG fit |
|---|---|---|
| **BL = 0 L/min** (weak turbulence) | One very sharp peak at I ≈ 1 (σ²_I ≈ 0.0002–0.0004) | w ≈ 0 (no exponential part), α very large (thousands), β very small. The exact value of w is meaningless here (see Section 15). R² is likely high. |
| **BL = 2.4–7.1** (moderate) | Sharp peak near 1–1.4 plus a long low tail of deep fades | w roughly 0.2–0.5, α large. The fit must capture both the tail and the sharp peak, the hardest part. |
| **BL = 16.5** (strong) | Many deep fades plus a broad spread up to ~5–8 | w ≈ 0.5–0.6, α small (≈ 5–7). |

Trends to check in the data itself:

- The **scintillation index rises with bubble level** for both water types. Data inspection already showed this for
  the measured σ²_I.
- **Salty vs fresh:** the measured σ²_I in the simulated data is higher for salty water at 3 of the 5 levels
  (2.4, 4.7 and 16.5 L/min) and higher for fresh water at 0 and 7.1 L/min. So there is **no uniform salinity trend**
  in these data. The paper's own Table I shows the same 3-of-5 pattern, even though its text says salinity
  increases turbulence. This will be reported as found, without forcing a trend.

**Comparison with the paper:** MSE and R² will be compared with the paper's Table I, but this is **only
indicative**, because our data are simulated, not the authors' measurements.

---

## 13. What outputs you will get

```
outputs/
├── validation/          math_validation.json / .md               (8 test results) ✅ exists
├── benchmark/           one_epoch_benchmark.json                  (timings)        ✅ exists
├── synthetic/           synthetic_train/validation/test.npz       (training library)
├── amortized/           one folder per variant/seed:
│                          model.pt, model_config.json, feature_scaler.json,
│                          history.json, loss_curve.png, summary.json
│                        selection.json (chosen variant), training_summary.json
│                        estimates_split/ and estimates_full/estimates.csv
├── selfsup/             MLP-B models and estimates.csv
├── em/                  EM estimates.csv + all_starts.csv
├── coverage/            feature_space_coverage.csv, coverage_report.json
├── evaluation/          metrics_long.csv (every metric, every estimate), seed_stability.csv
├── figures/             fig2_salty_MLP-A.png/.pdf    ← paper Fig. 2 style, 5 bubble levels
│                        fig3_fresh_MLP-A.png/.pdf    ← paper Fig. 3 style, 5 bubble levels
│                        …_with_EM versions (MLP + EM curves together)
│                        one single-panel figure per condition
└── report/              table1_MLP-A / MLP-B / EM  (.csv, .md, .tex)  ← paper Table I layout
                         compare_paper_em            (MLP vs paper's reported EM)
                         compare_same_data           (MLP vs our EM, same data: the fair test)
                         ablation_variants           (which features/loss work best)
                         r2_bin_sensitivity, validity, timing.json, data_trends.csv
                         results_report.md           (all tables collected)
```

**Table I** (one row per condition) will contain: water type, bubble level, measured σ²_I, model σ²_I, w, λ, α, β,
MSE, R².

**Each figure panel** shows the histogram of the (simulated) data as bars and the EG curve computed from the MLP's
parameters as a red line, with the bubble level and a legend, in the style of the paper's figures.

---

## 14. Safety rules built into the code (scientific integrity)

1. The EG equations are **never modified**.
2. EM results and the paper's values are **never used as training answers**.
3. Feature scalers and target scales are computed from **training data only**.
4. The **test blocks are never used** for training, tuning or model choice. The code raises an error if the
   evaluation block equals the estimation block.
5. All results are labelled **"simulated data"**.
6. Every metric is computed from the **actual data and the actual estimated θ**. The plotted curves come from the
   same θ used in the tables.
7. Missing results are reported as "NOT AVAILABLE", never filled in.
8. Every run saves its **settings and package versions** (`run_record_*.json`) so it can be reproduced.

---

## 15. Known limitations

| Limitation | Explanation |
|---|---|
| **Simulated data** | Conclusions apply to the simulated records. Comparison with the paper is indicative only. |
| **Very small w is not measurable** | With N samples you only "see" the exponential part if roughly N·w ≳ 10, i.e. w ≳ 10⁻⁴–10⁻³. Below that, w = 10⁻²⁰ and w = 10⁻⁸ produce *identical-looking* data, for every method including EM. The network learns "w is tiny", not the exact tiny value. The paper's w ≈ 10⁻¹⁸ has no physical meaning either. *(Pending decision: a "censored" loss and reporting such values as "< detection limit".)* |
| **λ when w ≈ 0** | Meaningless for the same reason. |
| **Model mismatch** | The real records are not EG-generated, so some misfit is expected from the model itself. |
| **R² bin count** | Not specified in the paper. We report sensitivity over 20/30/50/100 bins. |
| **EM details** | Starting values, stopping rule and safeguards are not fully specified in the paper. Our choices are documented in `em_baseline.py`. |
| **Precision** | float64 is required. float32 was shown to be inaccurate near w → 1. |
| **Compute** | Full MLP-A training is estimated at ~2–19 h. A 25% library takes ~0.5–1.5 h. |

---

## 16. How to run it

From the `EG-MLP-UWOC` folder:

```bash
.venv/bin/python -m validation.validate_math      # 0. math checks (done, 8/8 pass)
./run_all.sh configs/smoke.toml                   # optional quick plumbing test (results meaningless)
./run_all.sh configs/default.toml                 # full pipeline
```

To change anything (sizes, learning rates, seeds, bins, prior ranges), edit `configs/default.toml`. No code changes
are needed.

---

## 17. Glossary

| Term | Meaning |
|---|---|
| **UWOC** | Underwater Wireless Optical Communication: sending data with light under water |
| **Irradiance / intensity (I)** | How much light arrives at the detector |
| **Scintillation index (σ²_I)** | How strongly the light flickers (variance divided by mean²) |
| **PDF** | Probability density function: the shape of the histogram the model predicts |
| **CDF** | Cumulative distribution function: the probability that I is below a value |
| **EM** | Expectation-Maximisation: the paper's iterative parameter-fitting algorithm |
| **MLP** | Multilayer Perceptron: a simple feed-forward neural network |
| **Amortised estimation** | Train once on many examples, then estimate any new case in one fast pass |
| **Latent outputs** | The raw, unconstrained numbers the network produces before the safe transformation |
| **Prior** | The range from which synthetic training parameters are drawn |
| **Early stopping** | Stop training when the validation score stops improving, to avoid over-fitting |
| **Seed** | A number fixing the randomness so results can be repeated |
| **NLL** | Negative log-likelihood: lower means the model explains the data better |
| **KS statistic** | Largest distance between two CDFs |
| **Out-of-distribution** | Data that looks unlike anything seen during training |
