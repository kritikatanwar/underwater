"""Publication tables (Table I structure) and comparison tables from evaluation outputs.

Produces in outputs/report/<mode>/ (CSV + Markdown + LaTeX for each table):
  table1_<method>        Table I structure: water, BL, SI measured (Eq. 3), SI model (Eq. 4),
                         w, lambda, alpha, beta, MSE (Eq. 16), R^2 (Eq. 17)
  compare_paper_em       MLP-A vs EM values REPORTED IN THE PAPER (different data -> indicative)
  compare_same_data      MLP-A vs MLP-B vs EM run on the SAME simulated blocks (controlled)
  ablation_variants      every MLP-A variant (features x loss), mean over seeds
  seed_stability         mean +- std over seeds
  r2_bin_sensitivity     R^2 (Eq. 17) for each M in [evaluation].r2_bins_sensitivity
  validity               finiteness, constraints, unit mean, PDF integral per estimate
  timing                 training / inference / EM run times
  data_trends            measured SI vs bubble level and salty-minus-fresh differences
and results_report.md assembling them. Interpretation text is NOT generated
automatically; it must be written from the actual numbers.

Usage (later):  python -m src.generate_report --config configs/default.toml [--mode split|full]
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .config import load_config, output_dir, write_run_record
from .paper_reference import paper_table
from .plot_results import point_estimates

T1_COLS = ["water", "bubble_level", "si_measured_eq3", "si_model_eq4", "w", "lambda", "alpha", "beta",
           "mse_eq16", "r2_eq17"]
T1_HEAD = ["Water", "BL (L/min)", "σ²_I,meas", "σ²_I (EG)", "w", "λ", "α", "β", "MSE (Eq. 16)", "R² (Eq. 17)"]


def fmt(v) -> str:
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return str(v)
        return f"{v:.4e}" if (v != 0 and (abs(v) < 1e-2 or abs(v) >= 1e4)) else f"{v:.4f}"
    return str(v)


def save_table(df: pd.DataFrame, out, name: str, header: list[str] | None = None, caption: str = "") -> str:
    df.to_csv(out / f"{name}.csv", index=False)
    shown = df.copy()
    if header:
        shown.columns = header
    shown = shown.map(fmt)
    md = shown.to_markdown(index=False) if hasattr(shown, "to_markdown") else shown.to_string(index=False)
    (out / f"{name}.md").write_text((f"**{caption}**\n\n" if caption else "") + md + "\n")
    (out / f"{name}.tex").write_text(shown.to_latex(index=False, escape=True, caption=caption or None))
    return md


def pick(metrics: pd.DataFrame, method: str, est_like: pd.DataFrame | None = None) -> pd.DataFrame:
    if method == "MLP-B":
        m = metrics[metrics.method_key == "MLP-B"]
        if m.empty:
            return m
        # per condition: seed with lowest validation-selected NLL is stored in estimates; fall back to mean
        return m.groupby(["water", "bubble_level"], as_index=False).first() if est_like is None else \
            m.merge(est_like[["water", "bubble_level", "seed"]], on=["water", "bubble_level", "seed"])
    m = metrics[metrics.method_key == method]
    if method == "MLP-A":
        m = m[(m.selected_variant == True) & (m.point_estimate_seed == True)]    # noqa: E712
    return m


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.toml")
    ap.add_argument("--mode", choices=["split", "full"], default="split")
    args = ap.parse_args()
    cfg = load_config(args.config)
    ev = output_dir(cfg, "evaluation", args.mode)
    met = pd.read_csv(ev / "metrics_long.csv", dtype={"bubble_level": str})
    out = output_dir(cfg, "report", args.mode)
    order = {(w, bl): i for i, (w, bl) in enumerate((w, bl) for w in cfg["data"]["water_types"]
                                                   for bl in cfg["data"]["bubble_levels"])}
    sort = lambda d: d.assign(_o=[order[(w, b)] for w, b in zip(d.water, d.bubble_level)]).sort_values("_o").drop(columns="_o")
    sections = []
    scope = ("SIMULATED data (synthetic Monte-Carlo bubble-obstruction records), not raw measurements. "
             f"Mode '{args.mode}': " + ("θ estimated on the train block, metrics on the held-out test block."
                                         if args.mode == "split" else
                                         "θ estimated and metrics computed on the full record (in-sample, paper-style)."))

    # --- Table I per method --------------------------------------------------
    from .evaluate import load_estimates
    est = load_estimates(cfg, args.mode)
    b_est = point_estimates(est, "MLP-B").reset_index() if (est.method_key == "MLP-B").any() else None
    t1 = {}
    for method in ("MLP-A", "MLP-B", "EM"):
        m = pick(met, method, b_est if method == "MLP-B" else None)
        if m.empty:
            sections.append(f"## Table I – {method}\n\nNOT AVAILABLE (no estimates found).\n")
            continue
        t1[method] = sort(m)
        md = save_table(t1[method][T1_COLS], out, f"table1_{method}", T1_HEAD,
                        f"Table I structure – EG parameters estimated by {method}. {scope}")
        sections.append(f"## Table I – {method}\n\n{scope}\n\n{md}\n")

    # --- comparison with the paper's reported EM values ----------------------
    if "MLP-A" in t1:
        p = pd.DataFrame(paper_table())
        c = t1["MLP-A"].merge(p, on=["water", "bubble_level"], suffixes=("", "_paper"))
        comp = pd.DataFrame({"water": c.water, "bubble_level": c.bubble_level,
                             "EM_MSE_paper": c.mse, "MLP_MSE": c.mse_eq16, "dMSE (MLP-paperEM)": c.mse_eq16 - c.mse,
                             "EM_R2_paper": c.r2, "MLP_R2": c.r2_eq17, "dR2 (MLP-paperEM)": c.r2_eq17 - c.r2})
        md = save_table(comp, out, "compare_paper_em", caption="MLP-A (this data) vs EM values reported in the paper")
        sections.append("## Comparison with the paper's reported EM results (INDICATIVE ONLY)\n\n"
                        "The paper's values were obtained on the authors' measured data; ours on simulated data "
                        "calibrated to the paper's measured scintillation indices. Differences therefore mix "
                        "estimator effects with dataset differences and are not a controlled comparison.\n\n" + md + "\n")

    # --- controlled comparison on the same data ------------------------------
    if "EM" in t1 and len(t1) > 1:
        base = t1["EM"][["water", "bubble_level", "mse_eq16", "r2_eq17", "extra_mean_nll", "extra_ks"]]
        base = base.rename(columns=lambda k: k if k in ("water", "bubble_level") else f"EM_{k}")
        for method in [m for m in ("MLP-A", "MLP-B") if m in t1]:
            o = t1[method][["water", "bubble_level", "mse_eq16", "r2_eq17", "extra_mean_nll", "extra_ks"]]
            base = base.merge(o.rename(columns=lambda k: k if k in ("water", "bubble_level") else f"{method}_{k}"),
                              on=["water", "bubble_level"])
            base[f"d_MSE ({method}-EM)"] = base[f"{method}_mse_eq16"] - base["EM_mse_eq16"]
            base[f"d_R2 ({method}-EM)"] = base[f"{method}_r2_eq17"] - base["EM_r2_eq17"]
            base[f"d_NLL ({method}-EM)"] = base[f"{method}_extra_mean_nll"] - base["EM_extra_mean_nll"]
        md = save_table(base, out, "compare_same_data", caption="Same simulated data, same blocks, same metrics")
        sections.append("## Controlled comparison on identical data (EM implemented here)\n\n"
                        "Lower MSE / NLL / KS and higher R² are better. Negative d_MSE and d_NLL, positive d_R2 "
                        "favour the MLP.\n\n" + md + "\n")

    # --- ablation, stability, sensitivity, validity, timing -----------------
    a = met[met.method_key == "MLP-A"]
    if not a.empty:
        abl = a.groupby(["variant", "water", "bubble_level"], as_index=False)[["mse_eq16", "r2_eq17", "extra_mean_nll"]].mean()
        abl_sum = abl.groupby("variant", as_index=False)[["mse_eq16", "r2_eq17", "extra_mean_nll"]].mean()
        sections.append("## MLP-A variants (feature representation × loss), mean over seeds and conditions\n\n"
                        + save_table(abl_sum, out, "ablation_variants") + "\n")
        save_table(abl, out, "ablation_variants_per_condition")
    stab_path = ev / "seed_stability.csv"
    if stab_path.exists():
        sections.append(f"## Seed stability\n\nSee `{stab_path.name}` (mean, std, count over seeds).\n")
    r2cols = [c for c in met.columns if c.startswith("r2_eq17_M")]
    for method, d in t1.items():
        sections.append(f"## R² bin-count sensitivity – {method}\n\n"
                        + save_table(d[["water", "bubble_level"] + r2cols], out, f"r2_bin_sensitivity_{method}") + "\n")
    vcols = ["method_key", "variant", "seed", "water", "bubble_level", "finite", "constraints_ok",
             "unit_mean_error", "quad_integral", "cdf_at_large_x"]
    val = met[[c for c in vcols if c in met.columns]]
    save_table(val, out, "validity")
    bad = val[(~val.constraints_ok) | (val.unit_mean_error > cfg["evaluation"]["unit_mean_tolerance"])
              | ((val.quad_integral - 1).abs() > cfg["evaluation"]["pdf_integral_tolerance"])]
    sections.append(f"## Validity checks\n\n{len(val)} estimates checked; {len(bad)} violate a check "
                    "(finite, 0<w<1, λ,α,β>0, |E[I]-1|, |∫f-1|). Details: `validity.csv`.\n")

    timing = {}
    for name, path, cols in [("MLP-A", output_dir(cfg, "amortized", f"estimates_{args.mode}") / "estimates.csv",
                              ["feature_time_s", "inference_time_s"]),
                             ("MLP-B", output_dir(cfg, "selfsup", args.mode) / "estimates.csv", ["train_time_s"]),
                             ("EM", output_dir(cfg, "em", args.mode) / "estimates.csv", ["time_s", "iterations"])]:
        if path.exists():
            d = pd.read_csv(path)
            timing[name] = {c: {"mean": float(d[c].mean()), "max": float(d[c].max())} for c in cols if c in d}
    ts = output_dir(cfg, "amortized") / "training_summary.json"
    if ts.exists():
        tr = json.loads(ts.read_text())
        timing["MLP-A training (per seed run)"] = {"train_time_s": {"mean": float(np.mean([r["train_time_s"] for r in tr])),
                                                                     "max": float(np.max([r["train_time_s"] for r in tr]))}}
    (out / "timing.json").write_text(json.dumps(timing, indent=2))
    sections.append("## Timing\n\n```json\n" + json.dumps(timing, indent=2) + "\n```\n")

    # --- trends in the data itself ------------------------------------------
    if t1:
        d0 = next(iter(t1.values()))[["water", "bubble_level", "si_measured_eq3"]]
        piv = d0.pivot(index="bubble_level", columns="water", values="si_measured_eq3")
        piv = piv.loc[sorted(piv.index, key=float)]
        piv["salty_minus_fresh"] = piv.get("salty") - piv.get("fresh")
        mono = {w: bool(np.all(np.diff(piv[w].to_numpy()) > 0)) for w in ("salty", "fresh") if w in piv}
        sections.append("## Measured scintillation index vs bubble level (from the data)\n\n"
                        + piv.reset_index().map(fmt).to_markdown(index=False)
                        + f"\n\nStrictly increasing with BL: {mono}\n")
        piv.reset_index().to_csv(out / "data_trends.csv", index=False)

    header = ("# EG-MLP-UWOC – generated results tables\n\n"
              "Auto-generated from evaluation outputs. **All results are on simulated data.** "
              "Interpretation must be written separately from these numbers.\n\n")
    (out / "results_report.md").write_text(header + "\n".join(sections))
    write_run_record(cfg, out, f"report_{args.mode}")
    print(f"[report] written to {out}")


if __name__ == "__main__":
    main()
