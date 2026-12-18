#!/usr/bin/env python
"""
Summary of the held-out re-prediction: bootstrap CI of the log-score gain per structure, % reduction
in residual variance, gain by age band and, with --quality, the best-quality half by Euler number.

Input: outputs/heldout_repredict/<region>.csv.gz (per-individual, held-out healthy; repredict_heldout.py).
Gain for structure k = mean over regions of [mean_i logd_c(k) - mean_i logd_c(base)] -- the
paper's ΔLog-score. With a fixed region set this equals mean_i of the per-individual
region-averaged difference, so individuals are resampled (paired bootstrap, 10,000 draws).
Regions where either model is missing/failed are dropped for that structure.
Residual = y - predicted median (qSHASH 0.5); % reduction = 1 - var(res_k)/var(res_base),
per region, then averaged over regions.
Also recomputes the per-structure gain from the stored evaluation files of the model fits, to
quantify the difference between the two evaluation codes.
"""
import os, glob, argparse
import numpy as np, pandas as pd
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import LIFESPAN_ANALYSIS_DIR, LIFESPAN_RESULTS_DIR  # noqa: E402

ROOT = str(LIFESPAN_ANALYSIS_DIR)
IN = os.path.join(ROOT, "outputs", "heldout_repredict")
OUT = os.path.join(ROOT, "outputs", "heldout_gain_analysis")
RES = f"{LIFESPAN_RESULTS_DIR}/model_comparison_subregions_4formulas"
STRUCT = ["Amygdala", "Hippocampus", "Cerebellum_Cortex", "Caudate", "Accumbens_area", "Thalamus",
          "Putamen", "VentralDC", "Cerebellum_White_Matter", "Pallidum"]
PAPER = {"Amygdala": (0.0045, 91), "Hippocampus": (0.0042, 93), "Cerebellum_Cortex": (0.0028, 82),
         "Caudate": (0.0017, 90), "Accumbens_area": (0.0016, 78), "Thalamus": (0.0013, 71),
         "Putamen": (0.00075, 79), "VentralDC": (0.00065, 68), "Cerebellum_White_Matter": (0.00028, 62),
         "Pallidum": (0.00022, 57)}
B = 10000


def stored_dec4():
    rows = {}
    for s in STRUCT:
        g = []
        for f in glob.glob(os.path.join(RES, f"average_{s}", "evaluation_results", "*_evaluation.csv")):
            e = pd.read_csv(f).set_index("Metric")
            g.append(e.loc["Logarithmic_Score", "target_tcv"] - e.loc["Logarithmic_Score", "base_tcv"])
        g = np.array(g, dtype=float); g = g[np.isfinite(g)]
        rows[s] = (g.mean(), 100 * (g > 0).mean(), len(g))
    return rows


def boot_mean(x, rng):
    idx = rng.integers(0, len(x), size=(B, len(x)))
    return np.percentile(x[idx].mean(axis=1), [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quality", action="store_true", help="also split the gain by scan quality (Euler number)")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    files = sorted(glob.glob(os.path.join(IN, "*.csv.gz")))
    assert len(files) == 68, len(files)
    data = {os.path.basename(f).replace(".csv.gz", ""): pd.read_csv(f) for f in files}
    first = next(iter(data.values()))
    age, euler = first["age"].values, first["euler_no"].values
    for d in data.values():   # same individuals, same order, in every region file
        assert (d["subject_id"].values == first["subject_id"].values).all()
    dec = stored_dec4()
    rng = np.random.default_rng(20261011)
    bands = {"<20": age < 20, "20-60": (age >= 20) & (age <= 60), ">60": age > 60}
    good = euler >= np.median(euler)          # Euler number: closer to 0 = better reconstruction
    summary, band_rows, q_rows = [], [], []
    for s in STRUCT:
        regs = [r for r, d in data.items() if f"{s}__logd_c" in d and d[f"{s}__logd_c"].notna().all()
                and d["base_tcv__logd_c"].notna().all()]
        D = np.column_stack([data[r][f"{s}__logd_c"].values - data[r]["base_tcv__logd_c"].values for r in regs])
        per_ind = D.mean(axis=1)                     # region-averaged gain per individual
        per_reg = D.mean(axis=0)                     # gain per region
        lo, hi = boot_mean(per_ind, rng)
        rv = [1 - np.var(data[r]["y"] - data[r][f"{s}__q50"], ddof=1) / np.var(data[r]["y"] - data[r]["base_tcv__q50"], ddof=1)
              for r in regs]
        rv = 100 * np.array(rv)
        summary.append({"structure": s, "regions": len(regs), "gain_mean": per_ind.mean(), "ci95_lo": lo, "ci95_hi": hi,
                        "ci_excludes_zero": bool(lo > 0 or hi < 0), "pct_regions_improved": 100 * (per_reg > 0).mean(),
                        "resid_var_reduction_pct_mean": rv.mean(), "resid_var_reduction_pct_median": np.median(rv),
                        "resid_var_reduction_pct_max": rv.max(),
                        "paper_gain": PAPER[s][0], "paper_pct": PAPER[s][1],
                        "dec4_stored_gain": dec[s][0], "dec4_stored_pct": dec[s][1], "dec4_regions": dec[s][2]})
        for b, mask in bands.items():
            blo, bhi = boot_mean(per_ind[mask], rng)
            band_rows.append({"structure": s, "band": b, "n": int(mask.sum()), "gain_mean": per_ind[mask].mean(),
                              "ci95_lo": blo, "ci95_hi": bhi,
                              "pct_regions_improved": 100 * (D[mask].mean(axis=0) > 0).mean()})
        if a.quality:
            for lab, mask in (("best half (Euler >= median)", good), ("worse half", ~good)):
                qlo, qhi = boot_mean(per_ind[mask], rng)
                q_rows.append({"structure": s, "subset": lab, "n": int(mask.sum()), "gain_mean": per_ind[mask].mean(),
                               "ci95_lo": qlo, "ci95_hi": qhi,
                               "pct_regions_improved": 100 * (D[mask].mean(axis=0) > 0).mean()})
    pd.set_option("display.width", 250)
    S = pd.DataFrame(summary); S.to_csv(os.path.join(OUT, "gain_ci_and_residual_variance.csv"), index=False)
    print(S.round(5).to_string(index=False))
    Bd = pd.DataFrame(band_rows); Bd.to_csv(os.path.join(OUT, "gain_by_age_band.csv"), index=False)
    print(); print(Bd.round(5).to_string(index=False))
    if a.quality:
        Q = pd.DataFrame(q_rows); Q.to_csv(os.path.join(OUT, "gain_by_scan_quality.csv"), index=False)
        print(); print(f"Euler median = {np.median(euler):.2f}"); print(Q.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
