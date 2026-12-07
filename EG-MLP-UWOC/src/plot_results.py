"""Paper-style PDF-fitting figures (Fig. 2: salty water, Fig. 3: fresh water).

For every water type, all FIVE bubble levels are plotted (the paper omitted
4.7 L/min for space). Each panel shows
  * the normalised histogram of the evaluated data block, using exactly the same
    binning as the R^2 (Eq. 17) computation ([plots].histogram_bins equal-width bins
    over [min, max] of the block, density normalisation) - no smoothing;
  * the EG PDF of Eq. (1), evaluated with eg_model.eg_pdf at the parameters read
    from the estimates file (no refitting, no adjustment);
  * axis labels, BL annotation and legend as in the paper.
Optionally the EM curve on the same data is overlaid ([plots].overlay_em or --overlay-em).

Outputs: outputs/figures/<mode>/fig2_salty_<method>[_with_EM].{png,pdf}, fig3_fresh_...
         and one single-panel figure per condition.

Usage (later):  python -m src.plot_results --config configs/default.toml [--mode split|full]
                                            [--method MLP-A|MLP-B|EM] [--overlay-em]
"""

from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import load_config, output_dir, write_run_record
from .data_loader import load_all_conditions
from .eg_model import eg_pdf
from .evaluate import load_estimates
from .metrics import histogram_density

PARAMS = ["w", "lambda", "alpha", "beta"]
LABELS = {"MLP-A": "Exponential-Gamma (MLP, amortised)", "MLP-B": "Exponential-Gamma (MLP, self-supervised)",
          "EM": "Exponential-Gamma (EM, same data)"}
STYLE = {"MLP-A": dict(color="#d62728", lw=1.6, ls="-"), "MLP-B": dict(color="#d62728", lw=1.6, ls="-"),
         "EM": dict(color="#2ca02c", lw=1.4, ls="--")}


def point_estimates(est: pd.DataFrame, method: str) -> pd.DataFrame:
    """One theta per condition: MLP-A selected variant & point-estimate seed;
    MLP-B the seed with the lowest validation NLL; EM the best start."""
    d = est[est.method_key == method]
    if method == "MLP-A":
        d = d[(d.selected_variant == True) & (d.point_estimate_seed == True)]     # noqa: E712
    elif method == "MLP-B":
        d = d.loc[d.groupby(["water", "bubble_level"])["selection_nll"].idxmin()]
    return d.set_index(["water", "bubble_level"])


def pdf_grid(x: np.ndarray, theta) -> np.ndarray:
    w, lam, a, b = theta
    m, sd = a * b, np.sqrt(a) * b
    g = np.linspace(x.min(), x.max(), 4000)
    lobe = np.linspace(max(x.min(), m - 8 * sd), min(x.max(), m + 8 * sd), 2000)
    return np.unique(np.concatenate([g, lobe[lobe > 0]]))


def draw_panel(ax, x, curves: dict, bins: int, tag: str, bl: str) -> None:
    f_m, edges = histogram_density(x, bins)
    ax.bar(edges[:-1], f_m, width=np.diff(edges), align="edge", color="#2e2e8a", edgecolor="#1a1a4d",
           linewidth=0.4, label="Simulated data (histogram)")
    for method, theta in curves.items():
        g = pdf_grid(x, theta)
        ax.plot(g, eg_pdf(g, *theta), label=LABELS[method], **STYLE[method])
    ax.set_xlabel("Normalized Received Optical Power")
    ax.set_ylabel("Probability Density Function")
    ax.set_title(f"({tag}) BL={float(bl):g} L/min.", fontsize=10, y=-0.30)
    ax.legend(fontsize=7, loc="best", frameon=True)
    ax.grid(False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.toml")
    ap.add_argument("--mode", choices=["split", "full"], default="split")
    ap.add_argument("--method", choices=["MLP-A", "MLP-B", "EM"], default="MLP-A")
    ap.add_argument("--overlay-em", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    pcfg = cfg["plots"]
    overlay = args.overlay_em or pcfg["overlay_em"]
    eval_split = "full" if args.mode == "full" else cfg["evaluation"]["eval_split"]
    est = load_estimates(cfg, args.mode)
    main_est = point_estimates(est, args.method)
    em_est = point_estimates(est, "EM") if overlay and args.method != "EM" else None
    conds = load_all_conditions(cfg)
    out = output_dir(cfg, "figures", args.mode)
    tag_name = args.method + ("_with_EM" if em_est is not None else "")
    letters = "abcde"
    for water, fig_no in (("salty", 2), ("fresh", 3)):
        cw = [c for c in conds if c.water == water]
        fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
        axes = axes.ravel()
        for k, c in enumerate(cw):
            key = (c.water, c.bubble_level)
            if key not in main_est.index:
                axes[k].text(0.5, 0.5, f"no {args.method} estimate", ha="center", transform=axes[k].transAxes)
                continue
            curves = {args.method: tuple(float(main_est.loc[key, p]) for p in PARAMS)}
            if em_est is not None and key in em_est.index:
                curves["EM"] = tuple(float(em_est.loc[key, p]) for p in PARAMS)
            x = c.block(eval_split)
            draw_panel(axes[k], x, curves, pcfg["histogram_bins"], letters[k], c.bubble_level)
            f1, a1 = plt.subplots(figsize=(5.2, 4.0))
            draw_panel(a1, x, curves, pcfg["histogram_bins"], letters[k], c.bubble_level)
            f1.tight_layout()
            for ext in pcfg["formats"]:
                f1.savefig(out / f"{c.key}_{tag_name}.{ext}", dpi=pcfg["dpi"])
            plt.close(f1)
        axes[-1].axis("off")
        name = "Salty" if water == "salty" else "Fresh"
        fig.suptitle(f"Fig. {fig_no} (reproduction): histograms of the SIMULATED data with the "
                     f"Exponential-Gamma PDF, parameters estimated by {args.method} - {name.lower()} water "
                     f"[{eval_split} block]", fontsize=10)
        fig.tight_layout()
        for ext in pcfg["formats"]:
            fig.savefig(out / f"fig{fig_no}_{water}_{tag_name}.{ext}", dpi=pcfg["dpi"])
        plt.close(fig)
    write_run_record(cfg, out, f"plots_{args.mode}_{args.method}")
    print(f"[plots] written to {out}")


if __name__ == "__main__":
    main()
