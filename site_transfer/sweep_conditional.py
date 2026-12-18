"""
Sample Size Sensitivity Analysis - Parallel Script (fixed holdout design)
Conditional-model version of sweep_base.py, with the same logic; the model paths, the
adjustment-file suffix and the output folder follow --conditional-model (default Amygdala,
the model of Fig. 3; Hippocampus for the hippocampus-conditional sweep). --site-index runs one
site per job (one result file per site); --output-dir sets another output folder.
All sample sizes share the same holdout set per site, so transfer quality can be compared
across calibration sizes.

Fixed-holdout protocol
  1. For each site, draw a FIXED POOL of MAX_POOL_SIZE=100 subjects using
     stratified-age sampling (seed=42, deterministic).
     → Saved once as  adjustment_models/pool_indices.pkl

  2. Holdout = ALL site subjects NOT in the pool (identical for every n).

  3. For n < 100: stratifiedly subsample n subjects from the 100-subject pool.
     For n = 100: use the full pool.
     → Saved as  adjustment_models/train_indices_{y_val}_{n}.pkl

  4. Site-transfer model is fitted on the n-subject train set; evaluated on
     the fixed holdout.

Baseline (index 0): evaluate base model on the SAME fixed holdout as every
  n>=5 job (no transfer). Saved as {y_val}_0_evaluation.csv. Numerator and denominator
  of every "% improvement vs no transfer" value are therefore the same sample.

Job index mapping (16 jobs, indices 0-15):
  0  = baseline
  1  = n=5      5  = n=25    9  = n=45   13 = n=80
  2  = n=10     6  = n=30    10 = n=50   14 = n=90
  3  = n=15     7  = n=35    11 = n=60   15 = n=100
  4  = n=20     8  = n=40    12 = n=70

Directory structure:
  sample_size_analysis/
    {site_name}/
      adjustment_models/
        pool_indices.pkl                         ← fixed 100-subject pool
        gam_refit_{site}_{n}_{y_val}_{MODEL_TAG}.rds   (MODEL_TAG = CONDITIONAL_MODEL.lower())
        train_indices_{y_val}_{n}.pkl            ← subsample of pool
      evaluation/
        {y_val}_0_evaluation.csv                 ← baseline, holdout = site - pool
        {y_val}_5_evaluation.csv                 ← holdout = site - pool
    config.pkl
    result_n0_baseline.pkl / result_n5.pkl / ...

"""

import pandas as pd
import os
import sys
import pickle
import argparse
from tqdm import tqdm
import gc
import warnings
warnings.filterwarnings('ignore')

from normgamlss.gamlss_main import Gamlss
from normgamlss.site_transfer_utils import (
    site_transfer, stratified_age_sampling
)
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import LIFESPAN_DATA_DIR, LIFESPAN_RESULTS_DIR  # noqa: E402

# CONFIGURATION



def _cli_value(flag, default):
    """Value given as `flag VALUE` on the command line; read here because the settings below derive from it."""
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv[:-1] else default


# Conditional model (--conditional-model; an entry of SUBCORTICAL_REGIONS in fit_adjustment_models.py,
# e.g. "Base", "Thalamus", "Hippocampus", "Amygdala"). Fig. 3 and Supplementary Figs. 5, 6 use Amygdala;
# the hippocampus-conditional sweep (analyses/fig3_site_transfer) uses Hippocampus.
CONDITIONAL_MODEL = _cli_value("--conditional-model", "Amygdala")

DATA_DIR           = str(LIFESPAN_DATA_DIR)
TRAIN_DATA_PATH    = os.path.join(DATA_DIR, "train_data1.csv")
EXTERNAL_DATA_PATH = os.path.join(DATA_DIR, "external_data1_healthy_filtered.csv")

BASE_MODEL_DIR = (
    f"{LIFESPAN_RESULTS_DIR}/model_comparison_subregions_4formulas"
    f"/average_{CONDITIONAL_MODEL}/model_cache/saved_models"
)

# Main GAMLSS model file suffix: base_tcv for the base model, target_tcv for
# every conditional model (matches fit_adjustment_models.py exactly).
MODEL_TYPE = "base_tcv" if CONDITIONAL_MODEL == "Base" else "target_tcv"

# Tag used in THIS script's own adjustment-model filenames
# (gam_refit_{site}_{n}_{y_val}_{MODEL_TAG}.rds): the conditional model name,
# so the refit files of different models can never be confused even if they
# end up in the same folder.
MODEL_TAG = CONDITIONAL_MODEL.lower()

# Separate output folder per conditional model -- an Amygdala run must never
# write into (or read stale files from) the Base run's sample_size_analysis/.
OUTPUT_DIR = _cli_value("--output-dir", None) or (
    f"{LIFESPAN_RESULTS_DIR}/sample_size_analysis" if CONDITIONAL_MODEL == "Base"
    else f"{LIFESPAN_RESULTS_DIR}/sample_size_analysis_{CONDITIONAL_MODEL.lower()}")

PROXY_SITE           = 'MRC_Cognition_and_Brain_Sciences_Unit'
MIN_SUBJECTS_PER_SITE = 150 # 100 used for pool, 50 for holdout

# Sampling design
# The pool is always MAX_POOL_SIZE subjects; smaller n-values subsample from it.
MAX_POOL_SIZE     = 100
POOL_SEED         = 42          # seed for the fixed-pool draw
SUBSAMPLE_SEED    = 42          # seed for subsampling within the pool
# NOTE: POOL_SEED/SUBSAMPLE_SEED and MAX_POOL_SIZE are the same as in
# sweep_base.py. site_data (from EXTERNAL_DATA_PATH) doesn't depend
# on CONDITIONAL_MODEL, so with the same seeds this draws the EXACT SAME
# pool/holdout split as the Base run -- meaning Base vs Amygdala comparisons
# at each n are on identical subjects, not just identical sample sizes.

SAMPLE_SIZES = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50,
                60, 70, 80, 90, 100]

ALL_JOBS = [0] + SAMPLE_SIZES   # index 0 = baseline sentinel

ITERATIONS        = 200
SAMPLING_STRATEGY = 'stratified_age'

BASE_X_VALS = ['age', 'sex', 'site', 'euler_no', 'intracranial_volume']
if CONDITIONAL_MODEL != "Base":
    # target_tcv models are conditioned on the subcortical region volume too
    # must match x_vals in fit_adjustment_models.py exactly.
    BASE_X_VALS = BASE_X_VALS + [f'average_{CONDITIONAL_MODEL}']


# HELPERS

def get_pool_sampling_params(n_bins: int = 10) -> dict:
    """Params for drawing the fixed MAX_POOL_SIZE pool."""
    return {
        'age_col':      'age',
        'n_bins':       n_bins,
        'random_state': POOL_SEED,
    }


def get_subsample_params(sample_size: int) -> dict:
    """Params for drawing n subjects from within the pool."""
    n_bins = max(1, min(10, sample_size))
    return {
        'age_col':      'age',
        'n_bins':       n_bins,
        'random_state': SUBSAMPLE_SEED,
    }


def get_or_create_pool(site_data: pd.DataFrame,
                       adj_dir: str) -> list:
    """
    Return the fixed MAX_POOL_SIZE training-pool indices for a site.

    If pool_indices.pkl already exists it is loaded (guaranteeing the same
    pool across all jobs). Otherwise the pool is drawn, saved, and returned.

    Parameters
    site_data : full site DataFrame (original index preserved)
    adj_dir   : adjustment_models directory for this site

    Returns
    list of integer DataFrame indices belonging to the pool
    """
    pool_path = os.path.join(adj_dir, "pool_indices.pkl")

    if os.path.exists(pool_path):
        with open(pool_path, 'rb') as f:
            return pickle.load(f)

    # Draw the pool — cap n_bins so it never exceeds available subjects
    n_available = len(site_data)
    if n_available < MAX_POOL_SIZE:
        raise ValueError(
            f"Site has only {n_available} subjects, "
            f"which is below MAX_POOL_SIZE={MAX_POOL_SIZE}."
        )

    pool_params = get_pool_sampling_params(n_bins=min(10, MAX_POOL_SIZE))
    pool_df     = stratified_age_sampling(site_data, MAX_POOL_SIZE, **pool_params)
    pool_indices = list(pool_df.index)

    os.makedirs(adj_dir, exist_ok=True)
    # Atomic write: the baseline job (index 0) can be the process that
    # creates the pool on a fresh directory, so it may race with the n>=5
    # jobs. Contents are deterministic either way, but a half-written pickle
    # read by a concurrent job is not. Write to a unique temp name in the
    # same directory, then os.replace() (atomic on POSIX).
    tmp_path = f"{pool_path}.tmp.{os.getpid()}"
    with open(tmp_path, 'wb') as f:
        pickle.dump(pool_indices, f)
    os.replace(tmp_path, pool_path)

    # Another process may have won the race; re-read so every caller returns
    # the same pool.
    with open(pool_path, 'rb') as f:
        return pickle.load(f)


def subsample_from_pool(site_data: pd.DataFrame,
                         pool_indices: list,
                         sample_size: int) -> list:
    """
    Stratifiedly draw sample_size indices from within the pool.

    If sample_size == MAX_POOL_SIZE the full pool is returned unchanged.

    Parameters
    site_data    : full site DataFrame (original index preserved)
    pool_indices : list of indices that form the fixed pool
    sample_size  : desired training count (≤ MAX_POOL_SIZE)

    Returns
    list of integer DataFrame indices to use for transfer training
    """
    if sample_size > len(pool_indices):
        raise ValueError(
            f"sample_size={sample_size} exceeds pool size={len(pool_indices)}."
        )

    if sample_size == len(pool_indices):
        return list(pool_indices)   # nothing to subsample

    pool_df       = site_data.loc[pool_indices].copy()
    params        = get_subsample_params(sample_size)
    subsampled_df = stratified_age_sampling(pool_df, sample_size, **params)
    return list(subsampled_df.index)


def check_files_exist(site_name: str, y_val: str, sample_size: int) -> bool:
    """Return True if all expected output files already exist."""
    site_dir = os.path.join(OUTPUT_DIR, str(site_name))
    adj_dir  = os.path.join(site_dir, "adjustment_models")
    eval_dir = os.path.join(site_dir, "evaluation")

    if sample_size == 0:
        return os.path.exists(os.path.join(eval_dir, f"{y_val}_0_evaluation.csv"))

    adj_path  = os.path.join(adj_dir, f"gam_refit_{site_name}_{sample_size}_{y_val}_{MODEL_TAG}.rds")
    idx_path  = os.path.join(adj_dir, f"train_indices_{y_val}_{sample_size}.pkl")
    eval_path = os.path.join(eval_dir, f"{y_val}_{sample_size}_evaluation.csv")

    return all(os.path.exists(p) for p in [adj_path, idx_path, eval_path])


def add_metadata(df: pd.DataFrame, site_name: str, y_val: str,
                 sample_size: int, n_total: int,
                 n_pool: int, n_train: int, n_holdout: int) -> pd.DataFrame:
    """Enrich evaluation DataFrame with run metadata."""
    df = df.copy()
    df['site']        = site_name
    df['y_val']       = y_val
    df['sample_size'] = sample_size
    df['n_total']     = n_total
    df['n_pool']      = n_pool      # always MAX_POOL_SIZE (or site total if smaller)
    df['n_train']     = n_train     # subjects actually used for fitting
    df['n_holdout']   = n_holdout   # subjects used for evaluation (fixed)
    return df


# BASELINE EVALUATION  (sample_size == 0)

def run_baseline(site_name: str, y_val: str,
                 train_data: pd.DataFrame, site_data: pd.DataFrame,
                 model_path: str, force_write: bool) -> dict:
    """
    Evaluate the base model (no transfer) on the FIXED HOLDOUT.

    The holdout (site minus the 100-subject pool) is the one every n>=5 transfer is
    evaluated on, so (metric_at_n - metric_at_0) / |metric_at_0| compares the same
    individuals. The pool is not redrawn: get_or_create_pool() returns the existing
    pool_indices.pkl whenever it exists.
    """
    site_dir  = os.path.join(OUTPUT_DIR, str(site_name))
    adj_dir   = os.path.join(site_dir, "adjustment_models")
    eval_dir  = os.path.join(site_dir, "evaluation")
    os.makedirs(adj_dir,  exist_ok=True)
    os.makedirs(eval_dir, exist_ok=True)
    eval_path = os.path.join(eval_dir, f"{y_val}_0_evaluation.csv")

    if not force_write and os.path.exists(eval_path):
        return {'success': True, 'skipped': True, 'error': None,
                'n_total': len(site_data), 'n_pool': 0,
                'n_train': 0, 'n_holdout': 0}

    if not os.path.exists(model_path):
        return {'success': False, 'skipped': False,
                'error': 'Model file missing', 'n_total': 0,
                'n_pool': 0, 'n_train': 0, 'n_holdout': 0}

    n_total = len(site_data)

    try:
        # Same fixed pool the transfer jobs use
        pool_indices = get_or_create_pool(site_data, adj_dir)
        n_pool       = len(pool_indices)

        # Same fixed holdout the transfer jobs evaluate on
        holdout_mask      = ~site_data.index.isin(pool_indices)
        site_data_holdout = site_data[holdout_mask].copy()
        n_holdout         = len(site_data_holdout)

        if n_holdout == 0:
            return {'success': False, 'skipped': False,
                    'error': f'No holdout samples (pool used all {n_total} subjects)',
                    'n_total': n_total, 'n_pool': n_pool,
                    'n_train': 0, 'n_holdout': 0}

        site_data_proxy       = site_data_holdout.copy()
        site_data_proxy['site'] = PROXY_SITE

        model = Gamlss.load_model(model_path)
        eval_df = model.evaluate_detailed(
            test_data=site_data_proxy,
            train_data=train_data,
            func_name='SHASH',
            handle_outliers=True,
            transform=True,
            verbose=False,
            affected=None,
            use_transfer=False
        )
        del model

        eval_df = add_metadata(eval_df, site_name, y_val,
                               sample_size=0,
                               n_total=n_total,
                               n_pool=n_pool,
                               n_train=0,
                               n_holdout=n_holdout)
        eval_df.to_csv(eval_path, index=False)
        return {'success': True, 'skipped': False, 'error': None,
                'n_total': n_total, 'n_pool': n_pool,
                'n_train': 0, 'n_holdout': n_holdout}

    except Exception as e:
        return {'success': False, 'skipped': False,
                'error': str(e)[:200], 'n_total': n_total,
                'n_pool': 0, 'n_train': 0, 'n_holdout': 0}


# TRANSFER + HOLDOUT EVALUATION  (sample_size > 0)

def run_transfer_and_evaluate(site_name: str, y_val: str, sample_size: int,
                               train_data: pd.DataFrame, site_data: pd.DataFrame,
                               model_path: str, force_write: bool) -> dict:
    """
    Fixed-holdout transfer evaluation.

    Workflow
    1. Obtain / create the fixed MAX_POOL_SIZE pool for this site.
       (pool_indices.pkl is written once; concurrent jobs just read it.)
    2. Holdout = site_data minus the pool  (the same for all sample sizes)
    3. Train set = stratified subsample of pool of size `sample_size`
       (or the full pool when sample_size == MAX_POOL_SIZE)
    4. Run site_transfer() on the train set.
    5. Evaluate on the fixed holdout.
    6. Persist: adjustment model, train_indices, evaluation CSV.

    Returns
    dict with keys: success, skipped, error, n_total, n_pool, n_train, n_holdout
    """
    site_dir = os.path.join(OUTPUT_DIR, str(site_name))
    adj_dir  = os.path.join(site_dir, "adjustment_models")
    eval_dir = os.path.join(site_dir, "evaluation")
    os.makedirs(adj_dir, exist_ok=True)
    os.makedirs(eval_dir, exist_ok=True)

    adj_path  = os.path.join(adj_dir, f"gam_refit_{site_name}_{sample_size}_{y_val}_{MODEL_TAG}.rds")
    idx_path  = os.path.join(adj_dir, f"train_indices_{y_val}_{sample_size}.pkl")
    eval_path = os.path.join(eval_dir, f"{y_val}_{sample_size}_evaluation.csv")

    if not force_write and check_files_exist(site_name, y_val, sample_size):
        return {'success': True, 'skipped': True, 'error': None,
                'n_total': len(site_data), 'n_pool': MAX_POOL_SIZE,
                'n_train': 0, 'n_holdout': 0}

    if not os.path.exists(model_path):
        return {'success': False, 'skipped': False,
                'error': 'Main model file missing',
                'n_total': 0, 'n_pool': 0, 'n_train': 0, 'n_holdout': 0}

    n_total = len(site_data)

    try:
        # Step 1: obtain fixed pool
        # This is deterministic — safe to call from any parallel job.
        pool_indices = get_or_create_pool(site_data, adj_dir)
        n_pool       = len(pool_indices)

        # Step 2: fixed holdout (never changes across sample sizes)
        holdout_mask      = ~site_data.index.isin(pool_indices)
        site_data_holdout = site_data[holdout_mask].copy()
        n_holdout         = len(site_data_holdout)

        if n_holdout == 0:
            return {'success': False, 'skipped': False,
                    'error': f'No holdout samples (pool used all {n_total} subjects)',
                    'n_total': n_total, 'n_pool': n_pool,
                    'n_train': 0, 'n_holdout': 0}

        # Step 3: training subset (subsample of pool)
        train_indices = subsample_from_pool(site_data, pool_indices, sample_size)
        n_train       = len(train_indices)

        # Build a copy of site_data containing only train subjects,
        # with the original index preserved for site_transfer compatibility.
        site_data_train = site_data.loc[train_indices].copy()

        # Step 4: run site transfer on train subset
        # We pass site_data_train as df2 (contains only the new site's rows
        # we want to use for fitting the adjustment model).
        # site_transfer filters by new_site internally, so we temporarily
        # ensure all rows carry the correct site label.
        site_data_train_for_transfer = site_data_train.copy()

        _, _, _, raw_train_index, raw_adj_path = site_transfer(
            main_model_path=model_path,
            main_traindata=train_data,
            df2=site_data_train_for_transfer,   # only train subjects
            new_site=site_name,
            selected_site=PROXY_SITE,
            sample_size=n_train,                # use ALL rows in df2 (= our subsample)
            y_val=y_val,
            x_vals=BASE_X_VALS,
            iterations=ITERATIONS,
            save_folder=adj_dir,
            sampling_strategy='random',         # df2 is already the right sample
            sampling_params={'random_state': SUBSAMPLE_SEED}
        )

        # Step 5: rename adjustment model to canonical path
        if raw_adj_path is None or not os.path.exists(raw_adj_path):
            return {'success': False, 'skipped': False,
                    'error': 'site_transfer did not return a valid model path',
                    'n_total': n_total, 'n_pool': n_pool,
                    'n_train': n_train, 'n_holdout': n_holdout}

        if raw_adj_path != adj_path:
            os.rename(raw_adj_path, adj_path)

        # Step 6: persist train indices (subset of pool)
        with open(idx_path, 'wb') as f:
            pickle.dump(train_indices, f)

        # Step 7: reload main model fresh from disk
        main_model = Gamlss.load_model(model_path)

        # Proxy-site substitution for holdout
        site_data_proxy_holdout       = site_data_holdout.copy()
        site_data_proxy_holdout['site'] = PROXY_SITE

        # Step 8: evaluate on FIXED holdout with transfer
        eval_df = main_model.evaluate_detailed(
            test_data=site_data_proxy_holdout,
            train_data=train_data,
            func_name='SHASH',
            handle_outliers=True,
            transform=True,
            verbose=False,
            affected=None,
            use_transfer=True,
            gam_refit_path=adj_path
        )
        del main_model

        # Step 9: enrich and save
        eval_df = add_metadata(eval_df, site_name, y_val,
                               sample_size=sample_size,
                               n_total=n_total,
                               n_pool=n_pool,
                               n_train=n_train,
                               n_holdout=n_holdout)
        eval_df.to_csv(eval_path, index=False)

        return {'success': True, 'skipped': False, 'error': None,
                'n_total': n_total, 'n_pool': n_pool,
                'n_train': n_train, 'n_holdout': n_holdout}

    except MemoryError as e:
        gc.collect()
        return {'success': False, 'skipped': False,
                'error': f'MemoryError: {str(e)[:100]}',
                'n_total': n_total, 'n_pool': 0, 'n_train': 0, 'n_holdout': 0}

    except Exception as e:
        return {'success': False, 'skipped': False,
                'error': str(e)[:200],
                'n_total': n_total, 'n_pool': 0, 'n_train': 0, 'n_holdout': 0}


# MAIN

def main():
    parser = argparse.ArgumentParser(
        description='Sample Size Sensitivity Analysis (fixed holdout) — single job',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Fixed-holdout design
--------------------
  Holdout = site_data minus the 100-subject stratified pool (SAME for all n).
  Training set for size n = stratified subsample of the 100-subject pool.

Job Index Mapping
-----------------
  0  → Baseline (no transfer, evaluated on the fixed holdout)
  1  → n = 5       9  → n = 45
  2  → n = 10     10  → n = 50
  3  → n = 15     11  → n = 60
  4  → n = 20     12  → n = 70
  5  → n = 25     13  → n = 80
  6  → n = 30     14  → n = 90
  7  → n = 35     15  → n = 100
  8  → n = 40

Examples
--------
  python sweep_conditional.py --job-index 0              # baseline
  python sweep_conditional.py --job-index 15             # n=100
  python sweep_conditional.py --job-index 1 --force-write  # n=5, overwrite
        """
    )
    parser.add_argument(
        '--job-index', type=int, required=True,
        choices=range(len(ALL_JOBS)),
        help=f'Job index (0 = baseline, 1-{len(ALL_JOBS)-1} = sample sizes)'
    )
    parser.add_argument(
        '--force-write', action='store_true', default=False,
        help='Overwrite existing outputs (default: skip if files exist)'
    )
    parser.add_argument('--conditional-model', default='Amygdala',
        help='conditional model (default Amygdala; Hippocampus for the hippocampus-conditional sweep)')
    parser.add_argument('--output-dir', default=None,
        help='output folder (default: LIFESPAN_RESULTS_DIR/sample_size_analysis_<model>)')
    parser.add_argument('--site-index', type=int, default=None,
        help='run only this index of the valid sites (one job per site; one result file per site)')

    args        = parser.parse_args()
    job_idx     = args.job_index
    site_only   = args.site_index
    force_write = args.force_write
    sample_size = ALL_JOBS[job_idx]
    is_baseline = (sample_size == 0)
    label       = 'baseline' if is_baseline else f'n{sample_size}'

    print("=" * 80)
    print("SAMPLE SIZE SENSITIVITY ANALYSIS — FIXED HOLDOUT DESIGN")
    print(f"CONDITIONAL MODEL: {CONDITIONAL_MODEL}  (MODEL_TYPE={MODEL_TYPE}, MODEL_TAG={MODEL_TAG})")
    print("=" * 80)
    print(f"Job index:    {job_idx}")
    print(f"Sample size:  {sample_size} "
          f"({'baseline — no transfer' if is_baseline else f'train subjects (from {MAX_POOL_SIZE}-subject pool)'})")
    print(f"Max pool:     {MAX_POOL_SIZE} subjects (holdout = site_total − {MAX_POOL_SIZE})")
    print(f"Force write:  {force_write}")
    print(f"SLURM Job ID: {os.environ.get('SLURM_JOB_ID', 'N/A')}")
    print(f"Node:         {os.environ.get('SLURM_NODELIST', 'N/A')}")
    print("=" * 80)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load data
    print("\n[1/4] Loading data...")
    train_data    = pd.read_csv(TRAIN_DATA_PATH)
    external_data = pd.read_csv(EXTERNAL_DATA_PATH)

    y_val_columns = [c for c in train_data.columns if c.endswith('thickness')]
    print(f"  Thickness regions: {len(y_val_columns)}")
    print(f"  Training samples:  {len(train_data)}")
    print(f"  External samples:  {len(external_data)}")

    # Filter and sort sites
    print(f"\n[2/4] Filtering sites (≥ {MIN_SUBJECTS_PER_SITE} subjects, "
          f"sorted high→low)...")
    site_counts = external_data['site'].value_counts()
    valid_sites = (site_counts[site_counts >= MIN_SUBJECTS_PER_SITE]
                   .sort_values(ascending=False)
                   .index.tolist())

    print(f"  Valid sites: {len(valid_sites)}")
    for s in valid_sites:
        n_holdout_est = site_counts[s] - MAX_POOL_SIZE
        print(f"      {s}: {site_counts[s]} subjects  "
              f"(pool={MAX_POOL_SIZE}, holdout≈{n_holdout_est})")

    # Save config (job 0 writes; others skip to avoid race)
    config_path = os.path.join(OUTPUT_DIR, 'config.pkl')
    if job_idx == 0 and site_only in (None, 0):
        print("\n[3/4] Saving configuration...")
        config = {
            'CONDITIONAL_MODEL':     CONDITIONAL_MODEL,
            'MODEL_TYPE':            MODEL_TYPE,
            'MODEL_TAG':             MODEL_TAG,
            'MIN_SUBJECTS_PER_SITE': MIN_SUBJECTS_PER_SITE,
            'PROXY_SITE':            PROXY_SITE,
            'SAMPLE_SIZES':          SAMPLE_SIZES,
            'ALL_JOBS':              ALL_JOBS,
            'MAX_POOL_SIZE':         MAX_POOL_SIZE,
            'POOL_SEED':             POOL_SEED,
            'SUBSAMPLE_SEED':        SUBSAMPLE_SEED,
            'ITERATIONS':            ITERATIONS,
            'SAMPLING_STRATEGY':     SAMPLING_STRATEGY,
            'BASE_X_VALS':           BASE_X_VALS,
            'valid_sites':           valid_sites,
            'y_val_columns':         y_val_columns,
            'DATA_DIR':              DATA_DIR,
            'TRAIN_DATA_PATH':       TRAIN_DATA_PATH,
            'EXTERNAL_DATA_PATH':    EXTERNAL_DATA_PATH,
            'BASE_MODEL_DIR':        BASE_MODEL_DIR,
            'OUTPUT_DIR':            OUTPUT_DIR,
        }
        with open(config_path, 'wb') as f:
            pickle.dump(config, f)
        print(f"  Saved to {config_path}")
    else:
        print("\n[3/4] Skipping config save (handled by job 0)")

    # Main processing loop
    print(f"\n[4/4] Processing: {label}")

    success_count = skipped_count = failed_count = 0
    failures = []

    for site_idx, site_name in enumerate(valid_sites, 1):
        if site_only is not None and site_idx - 1 != site_only:
            continue
        print(f"\n  -- Site [{site_idx}/{len(valid_sites)}]: {site_name} "
              f"({site_counts[site_name]} subjects) --")

        site_data = external_data[external_data['site'] == site_name].copy()

        for y_val in tqdm(y_val_columns, desc=f"    {label}", leave=False):

            model_path = os.path.join(BASE_MODEL_DIR,
                                      f"model_{y_val}_{MODEL_TYPE}.rds")

            if is_baseline:
                result = run_baseline(
                    site_name=site_name, y_val=y_val,
                    train_data=train_data, site_data=site_data,
                    model_path=model_path, force_write=force_write
                )
            else:
                result = run_transfer_and_evaluate(
                    site_name=site_name, y_val=y_val,
                    sample_size=sample_size,
                    train_data=train_data, site_data=site_data,
                    model_path=model_path, force_write=force_write
                )

            if result.get('skipped'):
                skipped_count += 1
            elif result['success']:
                success_count += 1
            else:
                failed_count += 1
                failures.append({
                    'site':        site_name,
                    'y_val':       y_val,
                    'sample_size': sample_size,
                    'error':       result.get('error', 'unknown'),
                })

            if (success_count + failed_count) % 20 == 0:
                gc.collect()

        gc.collect()

    # Save per-job result summary
    result_summary = {
        'job_index':   job_idx,
        'sample_size': sample_size,
        'label':       label,
        'success':     success_count,
        'skipped':     skipped_count,
        'failed':      failed_count,
        'failures':    failures,
    }
    result_path = os.path.join(OUTPUT_DIR, f'result_{label}.pkl' if site_only is None else f'result_{label}_site{site_only}.pkl')
    with open(result_path, 'wb') as f:
        pickle.dump(result_summary, f)

    total = success_count + skipped_count + failed_count
    print("\n" + "=" * 80)
    print(f"JOB {job_idx} ({label}) COMPLETED")
    print("=" * 80)
    print(f"  Success:  {success_count:>6}")
    print(f"  Skipped:  {skipped_count:>6}  (files already existed)")
    print(f"  Failed:   {failed_count:>6}")
    print(f"  Total:    {total:>6}")

    if failures:
        print("\n  First 5 failures:")
        for f in failures[:5]:
            print(f"    [{f['site']}] {f['y_val']}: {f['error']}")

    print(f"\n  Result saved → {result_path}")
    print(f"  Output dir  → {OUTPUT_DIR}")

    return 0 if failed_count == 0 else 1


if __name__ == "__main__":
    sys.exit(main())