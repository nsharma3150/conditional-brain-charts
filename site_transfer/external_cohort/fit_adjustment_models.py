"""
Site Transfer Execution Script (Parallel Version - Single Region)
This version processes ONE subcortical region per job for cluster parallelization.
Submit multiple jobs simultaneously, each processing a different region.

Usage:
    python fit_adjustment_models.py --region-index 0    # Process base model (None)
    python fit_adjustment_models.py --region-index 1    # Process Thalamus
    python fit_adjustment_models.py --region-index 2    # Process Caudate
    ... etc

For each model (base or specific target_tcv):
1. Processes all valid sites
2. Performs site transfer adjustment for all thickness regions
3. Saves adjustment models and evaluation results

Processing: Single region per job (for parallel execution)

"""

import pandas as pd
import os
import sys
import pickle
import argparse
from tqdm import tqdm
import gc  # For garbage collection
import warnings
warnings.filterwarnings('ignore')

# Add functions directory to path
from normgamlss.site_transfer_utils import site_transfer
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import LIFESPAN_DATA_DIR, LIFESPAN_RESULTS_DIR  # noqa: E402

# CONFIGURATION

# Data paths
DATA_DIR = str(LIFESPAN_DATA_DIR)
TRAIN_DATA_PATH = os.path.join(DATA_DIR, "train_data1.csv")
EXTERNAL_DATA_PATH = os.path.join(DATA_DIR, "external_data1_healthy_filtered.csv")

# Model paths
BASE_MODEL_DIR = f"{LIFESPAN_RESULTS_DIR}/model_comparison_subregions_4formulas"

# Output paths
OUTPUT_DIR = f"{LIFESPAN_RESULTS_DIR}/site_transfer_external"

# Subcortical regions to process (None = base model without subcortical feature)
SUBCORTICAL_REGIONS = [
    None, 'Thalamus', 'Caudate', 'Putamen', 'Pallidum', 'Hippocampus',
    'Amygdala', 'Accumbens_area', 'VentralDC',
    'Cerebellum_White_Matter', 'Cerebellum_Cortex'
]

# Transfer parameters
MIN_SUBJECTS_PER_SITE = 100  # Minimum subjects to include site
PROXY_SITE = 'MRC_Cognition_and_Brain_Sciences_Unit'  # Proxy site from training data
FRACTION = 0.2  # Use 20% of healthy subjects for adjustment
ITERATIONS = 200  # Iterations for adjustment model

# Sampling strategy configuration
SAMPLING_STRATEGY = 'stratified_age'  # Recommended: ensures coverage across age ranges
SAMPLING_PARAMS = {
    'age_col': 'age',
    'n_bins': 10,
    'random_state': 42
}
# WORKER FUNCTION FOR SINGLE REGION PROCESSING

def process_one_model(subcortical, train_data, external_data, valid_sites, y_val_columns):
    """
    Process one model (base or target_tcv with specific subcortical) for all sites and y_vals.

    Parameters:
    - subcortical: None (for base) or subcortical region name
    - train_data: Training dataframe
    - external_data: External validation dataframe
    - valid_sites: List of sites to process
    - y_val_columns: List of y_val (thickness) columns

    Returns:
    - Summary dict with processing statistics
    """
    model_name = "base" if subcortical is None else subcortical
    print(f"\n{'='*80}")
    print(f"MODEL: {model_name}")
    print(f"{'='*80}")

    # Determine model paths
    if subcortical is None:
        # Base model - use Thalamus folder as they all contain base models
        model_dir = os.path.join(BASE_MODEL_DIR, "average_Thalamus",
                                "model_cache", "saved_models")
        model_type = "base_tcv"
    else:
        # Target_tcv model
        model_dir = os.path.join(BASE_MODEL_DIR, f"average_{subcortical}",
                                "model_cache", "saved_models")
        model_type = "target_tcv"

    if not os.path.exists(model_dir):
        print(f"  WARNING: Model directory not found: {model_dir}")
        return {'model': model_name, 'success': 0, 'failed': 0, 'skipped': 0}

    success_count = 0
    failed_count = 0
    skipped_count = 0

    # Process each site
    for site_idx, site_name in enumerate(valid_sites, 1):
        print(f"\n  Site [{site_idx}/{len(valid_sites)}]: {site_name}")

        # Create directories
        if subcortical is None:
            # Base model - separate folder for clarity
            sub_dir = os.path.join(OUTPUT_DIR, str(site_name), "base_models")
        else:
            sub_dir = os.path.join(OUTPUT_DIR, str(site_name), f"average_{subcortical}")

        models_dir = os.path.join(sub_dir, "adjustment_models")
        eval_dir = os.path.join(sub_dir, "evaluation_results")

        for d in [models_dir, eval_dir]:
            os.makedirs(d, exist_ok=True)

        # Get site data
        site_data = external_data[external_data['site'] == site_name].copy()
        site_data_proxy = site_data.copy()
        site_data_proxy['site'] = PROXY_SITE

        # Process each y_val
        for y_val in tqdm(y_val_columns, desc=f"    {model_name}", leave=False):

            # Get model path
            model_path = os.path.join(model_dir, f"model_{y_val}_{model_type}.rds")

            if not os.path.exists(model_path):
                skipped_count += 1
                continue

            try:
                # Define x_vals based on model type
                if subcortical is None:
                    x_vals = ['age', 'sex', 'site', 'euler_no', 'intracranial_volume']
                else:
                    x_vals = ['age', 'sex', 'site', 'euler_no',
                            'intracranial_volume', f'average_{subcortical}']

                # Run site transfer
                _, _, _, train_set_index, adj_model_path = site_transfer(
                    main_model_path=model_path,
                    main_traindata=train_data,
                    df2=site_data,
                    new_site=site_name,
                    selected_site=PROXY_SITE,
                    sample_size=FRACTION,
                    y_val=y_val,
                    x_vals=x_vals,
                    iterations=ITERATIONS,
                    save_folder=models_dir,
                    sampling_strategy=SAMPLING_STRATEGY,
                    sampling_params=SAMPLING_PARAMS

                )

                # Rename adjustment model to include y_val and model_type
                # site_transfer creates: gam_refit_{site}_{fraction}.rds
                # We need: gam_refit_{site}_{fraction}_{y_val}_{model_type}.rds
                if os.path.exists(adj_model_path):
                    fraction_pct = int(FRACTION * 100)
                    new_adj_path = os.path.join(
                        models_dir,
                        f"gam_refit_{site_name}_{fraction_pct}_{y_val}_{model_type}.rds"
                    )
                    os.rename(adj_model_path, new_adj_path)
                    adj_model_path = new_adj_path
                else:
                    print(f"      WARNING: Adjustment model not found at {adj_model_path}")
                    failed_count += 1
                    continue

                # SAVE train_set_index for later evaluation with proper holdout filtering
                train_index_path = os.path.join(models_dir,
                                                f"train_indices_{y_val}_{model_type}.pkl")
                with open(train_index_path, 'wb') as f:
                    pickle.dump(train_set_index, f)

                # Force garbage collection every 10 y_vals
                if (success_count + failed_count) % 10 == 0:
                    gc.collect()

                success_count += 1

            except MemoryError as e:
                print(f"      ERROR: Memory error with {y_val}: {e}")
                print("         Forcing garbage collection...")
                gc.collect()
                failed_count += 1
                continue

            except Exception as e:
                print(f"      ERROR: Error with {y_val}: {e}")
                failed_count += 1
                continue

        # Cleanup after each site
        gc.collect()

    print(f"\n  {model_name} completed: {success_count} success, {failed_count} failed, {skipped_count} skipped")

    # Final cleanup for this model
    gc.collect()

    return {
        'model': model_name,
        'success': success_count,
        'failed': failed_count,
        'skipped': skipped_count
    }


# MAIN EXECUTION

def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description='Site Transfer for External Validation - Single Region Processor',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Region Index Mapping:
  0  = base (None)
  1  = Thalamus
  2  = Caudate
  3  = Putamen
  4  = Pallidum
  5  = Hippocampus
  6  = Amygdala
  7  = Accumbens_area
  8  = VentralDC
  9  = Cerebellum_White_Matter
  10 = Cerebellum_Cortex

Example:
  python fit_adjustment_models.py --region-index 0    # Process base model
  python fit_adjustment_models.py --region-index 5    # Process Hippocampus
        """
    )
    parser.add_argument(
        '--region-index',
        type=int,
        required=True,
        choices=range(len(SUBCORTICAL_REGIONS)),
        help=f'Index of region to process (0-{len(SUBCORTICAL_REGIONS)-1})'
    )

    args = parser.parse_args()
    region_idx = args.region_index
    subcortical = SUBCORTICAL_REGIONS[region_idx]
    model_name = "base" if subcortical is None else subcortical

    print("="*80)
    print("SITE TRANSFER FOR EXTERNAL VALIDATION (PARALLEL - SINGLE REGION)")
    print("="*80)
    print(f"Region Index: {region_idx}")
    print(f"Region Name:  {model_name}")
    print(f"Job ID:       {os.environ.get('SLURM_JOB_ID', 'N/A')}")
    print(f"Node:         {os.environ.get('SLURM_NODELIST', 'N/A')}")
    print("="*80)

    # Load data
    print("\n[1/4] Loading data...")
    train_data = pd.read_csv(TRAIN_DATA_PATH)
    external_data = pd.read_csv(EXTERNAL_DATA_PATH)

    # Get y_val columns (all thickness columns)
    y_val_columns = [col for col in train_data.columns if col.endswith('thickness')]
    print(f"  Found {len(y_val_columns)} thickness regions")

    # Filter sites with enough subjects
    print(f"\n[2/4] Filtering sites (minimum {MIN_SUBJECTS_PER_SITE} subjects)...")
    site_counts = external_data['site'].value_counts()
    valid_sites = site_counts[site_counts >= MIN_SUBJECTS_PER_SITE].index.tolist()

    print(f"  Found {len(valid_sites)} valid sites:")
    for site in valid_sites:
        print(f"      {site}: {site_counts[site]} subjects")

    # Save configuration (only for first job to avoid conflicts)
    if region_idx == 0:
        print("\n[3/4] Saving configuration...")
        config = {
            'MIN_SUBJECTS_PER_SITE': MIN_SUBJECTS_PER_SITE,
            'PROXY_SITE': PROXY_SITE,
            'FRACTION': FRACTION,
            'ITERATIONS': ITERATIONS,
            'SAMPLING_STRATEGY': SAMPLING_STRATEGY,
            'SAMPLING_PARAMS': SAMPLING_PARAMS,
            'valid_sites': valid_sites,
            'y_val_columns': y_val_columns,
            'DATA_DIR': DATA_DIR,
            'TRAIN_DATA_PATH': TRAIN_DATA_PATH,
            'EXTERNAL_DATA_PATH': EXTERNAL_DATA_PATH,
            'BASE_MODEL_DIR': BASE_MODEL_DIR,
            'OUTPUT_DIR': OUTPUT_DIR,
            'SUBCORTICAL_REGIONS': SUBCORTICAL_REGIONS
        }

        config_path = os.path.join(OUTPUT_DIR, 'transfer_config.pkl')
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        with open(config_path, 'wb') as f:
            pickle.dump(config, f)
        print(f"  Configuration saved to: {config_path}")
    else:
        print("\n[3/4] Skipping configuration save (handled by region 0)")

    # Process single model
    print(f"\n[4/4] Processing model: {model_name}")

    result = process_one_model(
        subcortical=subcortical,
        train_data=train_data,
        external_data=external_data,
        valid_sites=valid_sites,
        y_val_columns=y_val_columns
    )

    # Save individual result
    result_path = os.path.join(OUTPUT_DIR, f'result_{model_name}_{region_idx}.pkl')
    with open(result_path, 'wb') as f:
        pickle.dump(result, f)

    # Summary
    print("\n" + "="*80)
    print(f"REGION {region_idx} ({model_name}) COMPLETED")
    print("="*80)
    print(f"Successful: {result['success']}")
    print(f"Failed:     {result['failed']}")
    print(f"Skipped:    {result['skipped']}")
    print(f"\nResult saved to: {result_path}")
    print(f"Output directory: {OUTPUT_DIR}")

    return 0 if result['failed'] == 0 else 1

if __name__ == "__main__":
    sys.exit(main())