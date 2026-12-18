#!/usr/bin/env python
"""
Per-individual held-out results for the bootstrap CI of the log-score gain, the % reduction
in residual variance, the gain by age band and the gain in the best-quality scans. No refitting: the paper's saved models are loaded.

For one cortical region: load base_tcv (once) and target_tcv of each of the 10 structures,
predict mu, sigma, nu, tau for the 2,176 held-out healthy individuals and store per
individual: z, log density, censored log density (|z| > 2.326 -> log 0.02, exactly as
NormGAMLSS evaluate()), and the predicted median (qSHASH 0.5) for residuals.

Usage: repredict_heldout.py --region-index 0..67 [--structures Amygdala,...] [--out DIR]
"""
import sys, os, json, time, argparse, warnings
import numpy as np, pandas as pd
import rpy2.robjects as ro
from rpy2.robjects import pandas2ri
from rpy2.robjects.conversion import localconverter
from normgamlss.gamlss_main import Gamlss
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import LIFESPAN_ANALYSIS_DIR, LIFESPAN_DATA_DIR, LIFESPAN_RESULTS_DIR  # noqa: E402

DATA = str(LIFESPAN_DATA_DIR)
RES = f"{LIFESPAN_RESULTS_DIR}/model_comparison_subregions_4formulas"
OUT_DEFAULT = f"{LIFESPAN_ANALYSIS_DIR}/outputs/heldout_repredict"
STRUCT = ["Thalamus", "Caudate", "Putamen", "Pallidum", "Hippocampus", "Amygdala",
          "Accumbens_area", "VentralDC", "Cerebellum_White_Matter", "Cerebellum_Cortex"]


def score(model, test_h, train, y):
    pred = model.predict_all(test_h, train, transform=True)
    z = np.asarray(model.z_score(test_h, train, "SHASH"))
    with localconverter(ro.default_converter + pandas2ri.converter):
        ro.globalenv["scored_y"] = ro.FloatVector(test_h[y].values)
        for p in ("mu", "sigma", "nu", "tau"):
            ro.globalenv[f"scored_{p}"] = ro.FloatVector(np.asarray(pred[f"{p}_pred"]))
    logd = np.asarray(ro.r("dSHASH(scored_y, mu=scored_mu, sigma=scored_sigma, nu=scored_nu, tau=scored_tau, log=TRUE)"))
    q50 = np.asarray(ro.r("qSHASH(0.5, mu=scored_mu, sigma=scored_sigma, nu=scored_nu, tau=scored_tau)"))
    ro.r("rm(scored_y, scored_mu, scored_sigma, scored_nu, scored_tau)")
    return pd.DataFrame({"z": z, "logd": logd,
                         "logd_c": np.where(np.abs(z) > 2.326348, np.log(0.02), logd),
                         "q50": q50})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--region-index", type=int, required=True)
    ap.add_argument("--structures", default=",".join(STRUCT))
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--train-file", default="train_data1.csv")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    train = pd.read_csv(os.path.join(DATA, a.train_file))
    test = pd.read_csv(os.path.join(DATA, "test_data1.csv"))
    regions = [c for c in train.columns if c.endswith("thickness")]
    y = regions[a.region_index]
    out_csv = os.path.join(a.out, f"{y}.csv.gz")
    if os.path.exists(out_csv):
        print("exists, skipping", y); return
    healthy = test["affected"].astype(str).str.lower().eq("healthy")
    test_h = test.loc[healthy].reset_index(drop=True)
    assert len(test_h) == 2176

    res = pd.DataFrame({"subject_id": test_h["subject_id"], "age": test_h["age"], "sex": test_h["sex"],
                        "site": test_h["site"], "euler_no": test_h["euler_no"], "y": test_h[y]})
    meta = {"region": y, "timing": {}}
    jobs = [("base_tcv", os.path.join(RES, "average_Amygdala", "model_cache", "saved_models",
                                      f"model_{y}_base_tcv.rds"))]
    for s in a.structures.split(","):
        jobs.append((s, os.path.join(RES, f"average_{s}", "model_cache", "saved_models",
                                     f"model_{y}_target_tcv.rds")))
    for name, path in jobs:
        t0 = time.time()
        if not os.path.exists(path):
            meta["timing"][name] = "missing model"; continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = Gamlss.load_model(path)
            conv = bool(ro.r[m.model_name].rx2("converged")[0])
            sc = score(m, test_h, train, y)
            for col in sc.columns:
                res[f"{name}__{col}"] = sc[col].values
            meta["timing"][name] = round(time.time() - t0, 1)
            meta.setdefault("converged", {})[name] = conv
            ro.r(f"rm({m.model_name})"); del m
        except Exception as e:
            meta["timing"][name] = f"ERROR {type(e).__name__}: {str(e)[:200]}"
    res.to_csv(out_csv, index=False)
    with open(os.path.join(a.out, f"{y}.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
