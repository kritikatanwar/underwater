"""Synthetic EG training library for the amortised MLP (Approach A).

Each synthetic record: draw theta from the prior (configs [synthetic.prior]),
draw N i.i.d. samples from the EG mixture of Eq. (1), normalise by the sample
mean exactly like the target data, and store ONLY the extracted features and
the generating parameters. Labels come exclusively from this generator; EM
estimates and paper values are never used as labels.

Coverage: the prior ranges in configs/default.toml contain every EM estimate of
Table I (w down to ~1e-18, alpha up to ~4.3e3, beta down to ~2.3e-4) with margin.
`prior_coverage_of_paper()` checks this programmatically and
`src/coverage.py` compares the resulting feature distribution with the target
records (to be run later).

Usage (later):  python -m src.synthetic --config configs/default.toml
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .config import load_config, output_dir, write_run_record
from .eg_model import sample_eg, validate_parameters
from .paper_reference import paper_table
from .parameterization import theta_to_latent_np
from .preprocess import extract_all_representations, histogram_edges


def sample_prior(rng: np.random.Generator, n: int, pcfg: dict) -> np.ndarray:
    """Return (n,4) normalised theta = (w, lambda, alpha, beta)."""
    small = rng.random(n) < pcfg["w_small_fraction"]
    w = np.where(small,
                 10.0 ** rng.uniform(*pcfg["w_small_log10_range"], n),
                 rng.uniform(*pcfg["w_uniform_range"], n))
    lam = 10.0 ** rng.uniform(*pcfg["lambda_log10_range"], n)
    bad = w * lam >= pcfg["q_max"]
    while np.any(bad):                         # rejection: q = w*lambda must stay < q_max
        lam[bad] = 10.0 ** rng.uniform(*pcfg["lambda_log10_range"], int(bad.sum()))
        bad = w * lam >= pcfg["q_max"]
    alpha = 10.0 ** rng.uniform(*pcfg["alpha_log10_range"], n)
    q = w * lam
    beta = (1.0 - q) / ((1.0 - w) * alpha)     # unit-mean constraint
    return np.stack([w, lam, alpha, beta], axis=1)


def prior_coverage_of_paper(pcfg: dict) -> list[dict]:
    """Check that every Table I EM estimate lies inside the prior's support."""
    out = []
    a_lo, a_hi = (10.0 ** v for v in pcfg["alpha_log10_range"])
    l_lo, l_hi = (10.0 ** v for v in pcfg["lambda_log10_range"])
    w_lo = 10.0 ** pcfg["w_small_log10_range"][0]
    w_hi = pcfg["w_uniform_range"][1]
    for r in paper_table():
        inside = {"w": w_lo <= r["w"] <= w_hi, "lambda": l_lo <= r["lambda"] <= l_hi,
                  "alpha": a_lo <= r["alpha"] <= a_hi, "q": r["w"] * r["lambda"] < pcfg["q_max"]}
        out.append({"water": r["water"], "bubble_level": r["bubble_level"], **inside,
                    "all_inside": all(inside.values())})
    return out


def _make_chunk(args) -> dict:
    seed, thetas, sizes, normalize, fcfg = args
    rng = np.random.default_rng(seed)
    edges = histogram_edges(fcfg)
    feats = {r: [] for r in fcfg["representations"]}
    ns, keep = [], []
    for i, th in enumerate(thetas):
        validate_parameters(*th, normalized=True, atol=1e-9)
        n = int(rng.choice(sizes))
        x = sample_eg(rng, n, *th)
        x = x[x > 0]                            # exact zeros have probability 0; guard underflow
        if normalize:
            x = x / x.mean()
        for r, v in extract_all_representations(x, fcfg, edges).items():
            feats[r].append(v)
        ns.append(n)
        keep.append(i)
    return {"features": {r: np.asarray(v) for r, v in feats.items()},
            "n": np.asarray(ns), "index": np.asarray(keep)}


def generate_split(cfg: dict, split: str, n_records: int, seed: int) -> dict:
    scfg, fcfg = cfg["synthetic"], cfg["features"]
    rng = np.random.default_rng(seed)
    theta = sample_prior(rng, n_records, scfg["prior"])
    chunk = scfg["chunk_size"]
    seeds = rng.integers(0, 2**63 - 1, size=(n_records + chunk - 1) // chunk)
    jobs = [(int(seeds[k]), theta[s:s + chunk], scfg["sample_sizes"], scfg["normalize_by_sample_mean"], fcfg)
            for k, s in enumerate(range(0, n_records, chunk))]
    if scfg["n_workers"] > 1:
        with ProcessPoolExecutor(scfg["n_workers"]) as ex:
            parts = list(ex.map(_make_chunk, jobs))
    else:
        parts = [_make_chunk(j) for j in jobs]
    out = {f"X_{r}": np.concatenate([p["features"][r] for p in parts]) for r in fcfg["representations"]}
    out["theta"] = theta
    out["latent"] = theta_to_latent_np(theta)
    out["sample_size"] = np.concatenate([p["n"] for p in parts])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.toml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = output_dir(cfg, "synthetic")
    scfg = cfg["synthetic"]
    cov = prior_coverage_of_paper(scfg["prior"])
    (out / "prior_covers_paper_table.json").write_text(json.dumps(cov, indent=2))
    if not all(c["all_inside"] for c in cov):
        print("WARNING: prior does not contain all Table I estimates:", [c for c in cov if not c["all_inside"]])
    for k, (split, n) in enumerate([("train", scfg["n_train"]), ("validation", scfg["n_validation"]),
                                    ("test", scfg["n_test"])]):
        data = generate_split(cfg, split, n, scfg["seed"] + 1000 * k)   # independent streams per split
        np.savez_compressed(out / f"synthetic_{split}.npz", **data)
        print(f"[synthetic] {split}: {n} records -> {out / f'synthetic_{split}.npz'}")
    write_run_record(cfg, out, "synthetic")


if __name__ == "__main__":
    main()
