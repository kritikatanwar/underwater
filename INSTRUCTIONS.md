# INSTRUCTIONS: How to run the code

This repository contains two projects:

| Folder | What it is | Status |
|---|---|---|
| **`EG-MLP-UWOC/`** | **Main project.** Exponential-Gamma (EG) UWOC channel model with the EM estimator replaced by an MLP. | Code complete. Math validation passed (8/8). Full training **not yet run**. |
| `MLP-Algorithm-Implementation-main/` | Earlier synthetic-only MLP study, kept for reference. | Unchanged. See its own `README.md`. |

Everything below is about **`EG-MLP-UWOC/`**. For a plain-language explanation of the method, see
`MLP-Algorithm-Implementation-main/EASY EXPLAINATION.md`.

---

## 1. Requirements

| Item | Version |
|---|---|
| Python | **3.13** (tested with 3.13.9) |
| OS | macOS or Linux (Windows works; see commands in Section 8) |
| Disk | ~1.5 GB for the Python environment, ~0.5 GB for outputs |
| RAM | ~1–2 GB |
| GPU | Not needed (CPU is fine) |

Python packages (installed in Step 2): `numpy`, `scipy`, `pandas`, `matplotlib`, `torch`, `mpmath`, `tabulate`,
`jinja2`.

---

## 2. One-time setup

```bash
# 1. Get the code
git clone https://github.com/kritikatanwar/underwater.git
cd underwater/EG-MLP-UWOC

# 2. Create a private Python environment inside the project
python3.13 -m venv .venv

# 3. Install the packages
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt

# 4. Check that everything imports
.venv/bin/python -c "import torch, numpy, scipy, pandas, matplotlib, mpmath; print('OK, torch', torch.__version__)"
```

> **All commands below are run from inside `EG-MLP-UWOC/`** and use `.venv/bin/python`, so the correct environment
> is always used.

---

## 3. Quick start (3 commands)

```bash
# A. Mathematical checks: no data, no training, ~15 s
.venv/bin/python -m validation.validate_math

# B. Plumbing test with tiny settings: a few minutes, results are MEANINGLESS
./run_all.sh configs/smoke.toml

# C. Full pipeline: several hours (see Section 6)
./run_all.sh configs/default.toml
```

- **A** must print `pass = True` for all 8 tests.
- **B** checks that every stage runs end to end. It writes to `outputs_smoke/`. Do **not** report its numbers.
- **C** produces the real results in `outputs/`.

---

## 4. Running the pipeline step by step

Run the steps **in this order**. Each step reads the previous step's outputs.

| # | Command | What it does | Reads the 10 channel CSVs? |
|---|---|---|---|
| 0 | `.venv/bin/python -m validation.validate_math` | 8 maths tests (PDF, CDF, integral = 1, moments, unit mean, stability, PyTorch = NumPy, paper Table I) | No |
| 1 | `.venv/bin/python -m src.synthetic --config configs/default.toml` | Builds the synthetic EG training library (θ known) | No |
| 2 | `.venv/bin/python -m src.train_mlp --config configs/default.toml` | Trains MLP-A (9 variants × hyper-parameter search × 3 seeds) and selects the best variant | Only the **validation** blocks, for variant selection* |
| 3 | `.venv/bin/python -m src.coverage --config configs/default.toml` | Checks whether the real records look like the synthetic training data | Train blocks |
| 4 | `.venv/bin/python -m src.estimate_parameters --config configs/default.toml --mode split` | MLP-A: estimates (w, λ, α, β) for all 10 conditions | Train blocks |
| 5 | `.venv/bin/python -m src.train_selfsup --config configs/default.toml --mode split` | MLP-B: self-supervised likelihood fit per condition (needs step 2) | Train + validation blocks |
| 6 | `.venv/bin/python -m src.em_baseline --config configs/default.toml --mode split` | Paper's EM algorithm on the same data blocks | Train blocks |
| 7 | `.venv/bin/python -m src.evaluate --config configs/default.toml --mode split` | Scores all methods: MSE (Eq. 16), R² (Eq. 17), SI, extras, validity checks | **Test** blocks |
| 8 | `.venv/bin/python -m src.plot_results --config configs/default.toml --mode split --method MLP-A` | Paper-style Fig. 2 (salty) and Fig. 3 (fresh), all 5 bubble levels | Test blocks |
| 8b | `.venv/bin/python -m src.plot_results --config configs/default.toml --mode split --method MLP-A --overlay-em` | Same figures with the EM curve overlaid | Test blocks |
| 9 | `.venv/bin/python -m src.generate_report --config configs/default.toml --mode split` | Table I, comparison tables, ablation, timing, `results_report.md` | — |

\* To keep training completely free of the real data, set `variant_selection = "synthetic_val"` in
`configs/default.toml`.

### Two evaluation modes

- **`--mode split`** (fair, recommended): θ is estimated from the **train** block (first 70% of each record) and
  scored on the unseen **test** block (last 15%).
- **`--mode full`** (paper-style): θ is estimated and scored on the **whole** 100,000-sample record, like the paper.
  This is labelled "in-sample".

To get both, run steps 4–9 again with `--mode full`. **Run `train_selfsup --mode split` before `--mode full`,**
because full mode reuses the step counts chosen in split mode.

### Optional

```bash
# Timing benchmark on synthetic data only (1 epoch per variant, ~1.5 min)
.venv/bin/python -m benchmarks.one_epoch_benchmark

# Train only some feature types
.venv/bin/python -m src.train_mlp --config configs/default.toml --representations histogram histogram_plus_stats
```

---

## 5. Changing settings

**All settings live in `configs/default.toml`.** No code changes are needed. The most useful ones:

| Section | Key | Default | Meaning |
|---|---|---|---|
| `[project]` | `output_root` | `"outputs"` | Where results are written |
| `[project]` | `dtype` | `"float64"` | Keep float64 (float32 was shown to be inaccurate) |
| `[split]` | `train/validation/test_fraction` | 0.70 / 0.15 / 0.15 | Time-block split of each record |
| `[synthetic]` | `n_train`, `n_validation`, `n_test` | 60000 / 8000 / 8000 | Size of the synthetic library |
| `[synthetic]` | `n_workers` | 4 | CPU processes for data generation |
| `[synthetic.prior]` | `w_…`, `lambda_…`, `alpha_…` | see file | Parameter ranges for synthetic training data |
| `[train_amortized]` | `learning_rates`, `batch_sizes` | [1e-3, 3e-4], [64, 256] | Hyper-parameter search |
| `[train_amortized]` | `max_epochs`, `patience` | 300, 25 | Training length and early stopping |
| `[train_amortized]` | `seeds` | [11, 22, 33] | Independent repeats |
| `[train_amortized]` | `losses`, `pdf_loss_gammas` | ["param","hybrid"], [1e-3, 1e-2] | Loss experiments |
| `[train_amortized]` | `variant_selection` | `"target_val_nll"` | Or `"synthetic_val"` |
| `[train_selfsup]` | `init`, `max_steps` | `"amortized"`, 5000 | MLP-B settings |
| `[em]` | `max_iter`, `tol`, `inits` | 20000, 1e-8, 4 starts | EM settings |
| `[evaluation]` | `r2_bins`, `r2_bins_sensitivity` | 50, [20,30,50,100] | Histogram bins for R² |
| `[plots]` | `histogram_bins`, `dpi`, `overlay_em` | 50, 300, false | Figure settings |

**Tip:** to try other settings without editing the original, copy the file and pass the copy:

```bash
cp configs/default.toml configs/my_run.toml      # edit my_run.toml
./run_all.sh configs/my_run.toml
```

### Example: a faster run with 25% of the synthetic library

In a copied config, set:

```toml
[synthetic]
n_train = 15000
n_validation = 2000
n_test = 2000
```

This takes an estimated 30 min to 1.5 h instead of 2–19 h.

---

## 6. How long does it take? (estimates)

Estimated on an Apple-silicon laptop (4 CPU threads) from a one-epoch benchmark. Your machine may differ.

| Stage | Full library | 25% library |
|---|---|---|
| Math validation | ~15 s | ~15 s |
| Synthetic library | ~15 min | ~4 min |
| MLP-A training (63 runs) | ~2 h (if ~30 epochs) to ~19 h (worst case) | ~0.5–1.5 h |
| MLP-B + EM + evaluation + plots + report (per mode) | ~10 min – 1 h (not benchmarked) | same |

Tip for long runs: keep the terminal open, or use `nohup ./run_all.sh configs/default.toml > run.log 2>&1 &`.

---

## 7. Where to find the results

```
EG-MLP-UWOC/outputs/
├── validation/      math_validation.md        ← 8 test results
├── synthetic/       synthetic_*.npz           ← training library
├── amortized/       <variant>/seed<k>/        ← trained models (model.pt), loss_curve.png, history.json
│                    selection.json            ← which variant was chosen
├── selfsup/  em/    estimates.csv             ← MLP-B and EM parameters
├── coverage/        coverage_report.json      ← are real records inside the training range?
├── evaluation/      metrics_long.csv          ← every metric for every estimate
├── figures/<mode>/  fig2_salty_MLP-A.png      ← paper Fig. 2 style (5 bubble levels)
│                    fig3_fresh_MLP-A.png      ← paper Fig. 3 style (5 bubble levels)
└── report/<mode>/   table1_MLP-A.md/.tex/.csv ← paper Table I layout
                     compare_same_data.md      ← MLP vs EM on identical data (fair comparison)
                     compare_paper_em.md       ← MLP vs the paper's reported EM (indicative only)
                     results_report.md         ← all tables in one file
```

Every stage also saves `run_record_<stage>.json`, recording the exact settings and package versions used.

---

## 8. Windows (PowerShell) equivalents

```powershell
py -3.13 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m validation.validate_math
.venv\Scripts\python -m src.synthetic --config configs/default.toml
# ...same module names as in Section 4, with .venv\Scripts\python
```

`run_all.sh` is a bash script. On Windows, run the Section 4 commands one by one, or use Git Bash or WSL.

---

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'src'` | Run commands from inside `EG-MLP-UWOC/`, using `python -m src.…` (not `python src/….py`). |
| `ModuleNotFoundError: torch` / `scipy` | You are not using the project environment. Use `.venv/bin/python`, or redo Section 2. |
| `FileNotFoundError: … synthetic_train.npz missing` | Run step 1 (`src.synthetic`) before step 2. |
| `FileNotFoundError: … selection.json` | Run step 2 (`src.train_mlp`) before steps 4–5. |
| `run --mode split first` | Run `train_selfsup --mode split` before `--mode full`. |
| `./run_all.sh: Permission denied` | `chmod +x run_all.sh` |
| `[evaluate] NOTE: … estimates not found` | That method's step was not run. It is skipped, not faked. |
| Very slow data generation | Lower `n_train` or raise `n_workers` in the config. |
| PyTorch `UserWarning: Converting a tensor with requires_grad=True to a scalar` | Harmless (logging only). |

---

## 10. Important notes

- The 10 channel files in `EG-MLP-UWOC/data/raw/` are **simulated** data, not raw laboratory measurements. Label all
  results accordingly.
- Comparison with the paper's Table I is **indicative only**, because the data differ. The fair comparison is
  `compare_same_data` (MLP vs EM on identical blocks).
- The EG model equations are never changed. Only the parameter estimator is (EM → MLP).
- The base paper PDF is **not** included in this repository (licensing). Reference: E. Zedini et al., *"A New Simple
  Model for Underwater Wireless Optical Channels in the Presence of Air Bubbles,"* IEEE GLOBECOM, 2017.
