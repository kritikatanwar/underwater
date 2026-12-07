# EG-MLP-UWOC: estimating Exponential-Gamma UWOC channel parameters with an MLP instead of EM

The channel model is the Exponential-Gamma (EG) mixture of Zedini et al., *"A New Simple Model for
Underwater Wireless Optical Channels in the Presence of Air Bubbles"* (2017), Eqs. (1)–(4). It is
**unchanged**. Only the parameter estimator is replaced: the paper's EM algorithm is swapped for a
multilayer perceptron.

> **Data notice.** The ten channel records in `data/raw/` are **simulated**: synthetic Monte-Carlo
> bubble-obstruction data calibrated to the paper's measured scintillation indices (see
> `data/raw/generation_manifest.json`). They are **not raw experimental measurements**. All results produced by
> this project must be labelled accordingly.

## Status

| Item | State |
|---|---|
| Code for every stage below | implemented |
| Static checks (compile, pyflakes, imports, random-tensor forward pass) | passed |
| Mathematical validation (`validation/validate_math.py`) | **written, not yet run** |
| Synthetic library generation, training, EM fitting, evaluation, plots, tables | **not yet run** |
| Use of the 10 target CSVs | **none so far**. The files were copied and hashed (`SHA256SUMS.txt`), never parsed. |
| Narrative research report (interpretation, discussion) | **not implemented**: it can only be written from real results. `generate_report.py` produces the tables and a factual skeleton. |

## Methods

| Method | What it is | Labels |
|---|---|---|
| **MLP-A (proposed)** | Amortised supervised MLP. Trained only on synthetic EG records with known θ, then applied once per channel condition. | synthetic θ only |
| **MLP-B (additional experiment)** | Self-supervised: the same MLP is trained per condition to minimise the EG negative log-likelihood of that condition's data. This is maximum likelihood via gradient descent, the same objective as EM. | none |
| **EM (baseline)** | Paper Algorithm 1, Eqs. (5)–(13), run on exactly the same data blocks. | none |

EM estimates and the paper's Table I values are **never** used as MLP labels, initial values or outputs.

### Parameterisation (w, q, c)

The MLP outputs z = (u_w, u_q, u_c), which is mapped as follows:

    w = σ(u_w),  q = w·λ = σ(u_q),  c = 1/α = exp(u_c)
    λ = q / w,   α = 1 / c,          β = c (1 − q) / (1 − w)
    ⇒ E[I] = wλ + (1−w)αβ = q + (1−q) = 1   (exactly, no clipping)

- Every normalised EG distribution is representable, and nothing else is.
- All parameters are computed in log space.
- The log-parameter Jacobian entries are bounded by 1.

Known weak spots:
- sigmoid saturation for w → 0 (the paper's BL = 0 rows have w ≈ 10⁻¹⁸)
- λ is not identifiable when w ≈ 0

See the docstring of `src/parameterization.py` for the derivation.

### Numerically stable EG density

For α ≈ 10³–10⁴ and β ≈ 10⁻⁴ (the paper's regime), the literal form of Eq. (1) cancels terms of size ~3·10⁴. The
code evaluates the **algebraically identical** form

    ln f_gm = α(ln t − t + 1) − ln I + ½ ln(α/2π) − δ(α),   t = I/(αβ)

where δ is the Stirling remainder (`src/eg_model.py`). `validation/validate_math.py` checks equality with Eq. (1)
using 50-digit mpmath.

### Paper metrics (`src/metrics.py`)

- **MSE (Eq. 16):** mean over the N samples of [F_e(I_i) − F(I_i)]², where F_e(I_(i)) = i/N.
- **R² (Eq. 17):** over M histogram bins, comparing measured density with the EG PDF at the bin centre.
  - The paper does not state M. The default is M = 50 equal-width bins over [min, max].
  - Sensitivity over M ∈ {20, 30, 50, 100} is also reported.
- **Additional metrics**, always reported separately and labelled `extra_*`: KS statistic, mean NLL, histogram-PDF
  MSE, and R² with bin-averaged prediction.

### Protocol

Each condition's 100,000 samples are split into contiguous time blocks:

| Block | Share | Used for |
|---|---|---|
| train | 70% | the block every method estimates θ from |
| validation | 15% | early stopping for MLP-B; variant selection for MLP-A |
| test | 15% | Table I metrics |

- Each record is normalised by its train-block mean.
- No method sees the test block before evaluation.
- A second, clearly labelled **"full" mode** estimates θ and computes metrics on the whole record, as the paper did
  (in-sample).

## Project structure

```
EG-MLP-UWOC/
├── README.md
├── requirements.txt
├── run_all.sh                    # whole pipeline in order (not yet run)
├── configs/
│   ├── default.toml              # all paths, seeds, priors, hyper-parameters, metric settings
│   └── smoke.toml                # tiny sizes for an end-to-end plumbing check (results meaningless)
├── data/raw/                     # 10 simulated CSVs + generation_manifest.json + SHA256SUMS.txt
├── src/
│   ├── config.py                 # TOML loading, paths, seeding, reproducibility records
│   ├── eg_model.py               # EG PDF/CDF/moments/SI (Eqs. 1–4), sampling, NLL
│   ├── parameterization.py       # (w,q,c) <-> (w,λ,α,β) in NumPy and PyTorch; torch EG log-PDF
│   ├── paper_reference.py        # Table I values REPORTED in the paper (comparison only)
│   ├── data_loader.py            # loads the 10 conditions, normalisation, time-block splits
│   ├── preprocess.py             # histogram / statistics / log-quantile features; train-only scaler
│   ├── synthetic.py              # prior over θ covering the paper's ranges; synthetic EG library
│   ├── mlp_model.py              # 128-64-32 ReLU MLP -> (w,q,c); checkpoint save/load
│   ├── losses.py                 # latent-parameter loss, PDF reconstruction loss, hybrid, NLL
│   ├── train_mlp.py              # Approach A: HP search, multi-seed training, selection
│   ├── estimate_parameters.py    # Approach A inference on the 10 conditions
│   ├── train_selfsup.py          # Approach B: per-condition NLL optimisation
│   ├── em_baseline.py            # paper EM (Algorithm 1) with multi-start
│   ├── coverage.py               # does the synthetic library represent the target records?
│   ├── metrics.py                # Eq. 16 MSE, Eq. 17 R², SI, extras, validity checks
│   ├── evaluate.py               # identical evaluation for MLP-A, MLP-B, EM
│   ├── plot_results.py           # Fig. 2 / Fig. 3 style plots, all 5 bubble levels per water type
│   └── generate_report.py        # Table I (CSV/MD/LaTeX), comparisons, ablation, timing, trends
├── validation/
│   └── validate_math.py          # PDF/CDF/moment/parameterisation/conditioning tests (no data)
└── outputs/                      # created on first run
```

## Installation

```bash
cd EG-MLP-UWOC
python3.13 -m venv .venv                     # already created in this folder
.venv/bin/pip install -r requirements.txt
```

The installed and verified environment is: Python 3.13.9, torch 2.15.0, numpy 2.5.5, scipy 1.18.1, pandas 3.1.2,
matplotlib 3.11.2.

## Commands (run later, from `EG-MLP-UWOC/`)

```bash
# 0. Mathematical validation (no data, no training). Inspect outputs/validation/ before going further.
.venv/bin/python -m validation.validate_math

# Optional: end-to-end plumbing check with tiny settings (writes to outputs_smoke/, results meaningless).
#   Note: steps 2+ of the smoke run DO read the target CSVs.
./run_all.sh configs/smoke.toml

# Full pipeline
./run_all.sh configs/default.toml
```

Or stage by stage:

```bash
.venv/bin/python -m src.synthetic           --config configs/default.toml          # synthetic library
.venv/bin/python -m src.train_mlp           --config configs/default.toml          # Approach A
.venv/bin/python -m src.coverage            --config configs/default.toml
.venv/bin/python -m src.estimate_parameters --config configs/default.toml --mode split
.venv/bin/python -m src.train_selfsup       --config configs/default.toml --mode split   # Approach B
.venv/bin/python -m src.em_baseline         --config configs/default.toml --mode split   # EM baseline
.venv/bin/python -m src.evaluate            --config configs/default.toml --mode split
.venv/bin/python -m src.plot_results        --config configs/default.toml --mode split --method MLP-A
.venv/bin/python -m src.plot_results        --config configs/default.toml --mode split --method MLP-A --overlay-em
.venv/bin/python -m src.generate_report     --config configs/default.toml --mode split
# Repeat steps 4–10 with --mode full for the paper-style in-sample analysis.
# (train_selfsup --mode full needs --mode split first; it reuses the selected step counts.)
```

Outputs go to `outputs/`:

| Folder | Contents |
|---|---|
| `synthetic/` | synthetic library |
| `amortized/<variant>/seed<k>/` | weights, scaler, config, history, loss curve |
| `selfsup/` | Approach B models and estimates |
| `em/` | EM estimates |
| `evaluation/` | metrics |
| `figures/` | Fig. 2 / 3 reproductions |
| `report/` | tables and `results_report.md` |
| `validation/` | math validation results |

Every stage writes a `run_record_*.json` with the full config and package versions.

## Assumptions and limitations

1. **Simulated data.** Comparison with the paper's Table I is **indicative only**: different data, and the
   salty-water attenuation is assumed by the generator. The controlled comparison is MLP vs EM run here on identical
   blocks.
2. **Model mismatch.** The target records are not EG-generated. An imperfect EG fit can come from the model rather
   than the estimator. `coverage.py` checks whether the targets lie inside the synthetic feature distribution.
3. **Prior ranges** (`[synthetic.prior]`) were chosen to contain every Table I estimate with margin:
   - w down to 10⁻²⁰
   - α between 0.3 and 3·10⁴
   - λ between 0.02 and 5
   - q < 0.98

   Targets outside these ranges are extrapolation.
4. **Sample sizes.** Synthetic sample sizes {15k, 70k, 100k} match the target blocks the MLP reads. Using other block
   sizes needs a matching library.
5. **R² binning** is not specified in the paper. The choice is fixed in the config and its sensitivity is reported.
6. **EM details not specified in the paper**, chosen and documented in `src/em_baseline.py`:
   - initial values
   - relative-change stopping rule
   - positivity safeguard on the Newton step
   - frozen λ when Σz₁ underflows
7. **MLP-B** with a single input per condition is maximum likelihood through an over-parameterised network. It is not
   an amortised estimator and is reported separately from MLP-A.
8. **Variant selection.** By default (`variant_selection = "target_val_nll"`), MLP-A variants are ranked by EG NLL on
   the target *validation* blocks. Set `"synthetic_val"` for selection that never reads target data.
9. **λ at w ≈ 0** has no physical meaning (likelihood is flat in λ). This also applies to the paper's BL = 0 rows.
10. **Compute.** The default synthetic library (76k records, each up to 10⁵ samples, 3 representations) takes
    noticeable time to generate. Reduce `n_train` or `sample_sizes` in the config if needed.
11. `torch.use_deterministic_algorithms(True, warn_only=True)` plus fixed seeds give reproducible CPU runs.
    Bit-identical results across machines or library versions are not guaranteed.
