"""Fit the four SHASH models of every cortical region for one subcortical structure (--region-index 0-9):
base, base + intracranial volume (base_tcv), and the same two conditioned on the structure's averaged
volume (target, target_tcv). The paper's base and conditional models are base_tcv and target_tcv.
Writes to LIFESPAN_RESULTS_DIR/model_comparison_subregions_4formulas/<structure>/."""
import pandas as pd
import matplotlib.pyplot as plt
import multiprocessing as mp
import os
import sys
import argparse

from normgamlss.gamlss_main import Gamlss
from normgamlss.model_utils import run_multiple_formula_models

# R integration
from rpy2.robjects.packages import importr
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import LIFESPAN_DATA_DIR, LIFESPAN_RESULTS_DIR  # noqa: E402

gamlss = importr('gamlss')
base = importr('base')

# Parse command line arguments
parser = argparse.ArgumentParser(description='Process a specific subcortical region')
parser.add_argument('--region-index', type=int, required=True,
                    help='Index of the subcortical region to process (0-9)')
args = parser.parse_args()

# Load data
main_data_dir = str(LIFESPAN_DATA_DIR)
train_data1 = pd.read_csv(os.path.join(main_data_dir, "train_data1.csv"))
test_data1 = pd.read_csv(os.path.join(main_data_dir, "test_data1.csv"))

# Model definition
def create_model_func(model_name, x_vals, y_val, mu_formula, sigma_formula, nu_formula, tau_formula):
    def model_func(data):
        gamlss_model = Gamlss(model_name, x_vals, y_val)
        gamlss_model.fit(
            r_code=f"""
            model <- gamlss(
                y ~ {mu_formula},
                sigma.formula = ~ {sigma_formula},
                nu.formula = ~ {nu_formula},
                tau.formula = ~ {tau_formula},
                family = SHASH(),
                method = RS(200)
            )
            """,
            data=data
        )
        return gamlss_model
    return model_func

# Setup
main_folder = f"{LIFESPAN_RESULTS_DIR}/model_comparison_subregions_4formulas"
num_cores = mp.cpu_count()
y_val_columns = [col for col in train_data1.columns if col.endswith('thickness')]

subcortical = ['Thalamus', 'Caudate', 'Putamen', 'Pallidum', 'Hippocampus',
               'Amygdala', 'Accumbens_area', 'VentralDC',
               'Cerebellum_White_Matter', 'Cerebellum_Cortex']
additional_features_list = ['average_'+sub for sub in subcortical]

# Validate region index
if args.region_index < 0 or args.region_index >= len(additional_features_list):
    print(f"ERROR: region-index must be between 0 and {len(additional_features_list)-1}")
    sys.exit(1)

# Get the specific region to process
additional_features = additional_features_list[args.region_index]

print(f"\n{'='*60}")
print(f"Processing: {additional_features} (Index: {args.region_index})")
print(f"{'='*60}")

# STEP 1: FIT ALL 4 FORMULAS FOR THIS ADDITIONAL FEATURE

# Define all 4 formulas
base_formula = {
    'mu_formula': 'pb(age) + as.factor(sex) + re(random=~1|as.factor(site)) + euler_no',
    'sigma_formula': 'pb(age) + as.factor(sex)',
    'nu_formula': '1',
    'tau_formula': '1'
}

base_formula2 = {
    'mu_formula': 'pb(age) + as.factor(sex) + re(random=~1|as.factor(site)) + euler_no + intracranial_volume',
    'sigma_formula': 'pb(age) + as.factor(sex)',
    'nu_formula': '1',
    'tau_formula': '1'
}

target_formula = {
    'mu_formula': f'pb(age) + as.factor(sex) + re(random=~1|as.factor(site)) + euler_no + {additional_features}',
    'sigma_formula': 'pb(age) + as.factor(sex)',
    'nu_formula': '1',
    'tau_formula': '1'
}

target_formula2 = {
    'mu_formula': f'pb(age) + as.factor(sex) + re(random=~1|as.factor(site)) + euler_no + intracranial_volume + {additional_features}',
    'sigma_formula': 'pb(age) + as.factor(sex)',
    'nu_formula': '1',
    'tau_formula': '1'
}

# Combine all formulas
formula_list = [base_formula, base_formula2, target_formula, target_formula2]
formula_names = ['base', 'base_tcv', 'target', 'target_tcv']

# Create main folder for this additional feature
main_folder1 = os.path.join(main_folder, f"{additional_features}")
os.makedirs(main_folder1, exist_ok=True)

# Run all 4 formulas at once (will use cache if already computed)
print(f"Fitting all 4 formulas for {additional_features}...")
comparison_df, convergence_df, summary_df, eval_results = run_multiple_formula_models(
    create_model_func=create_model_func,
    y_val_columns=y_val_columns,
    df_train=train_data1,
    eval_data=test_data1,
    affected=test_data1['affected'],
    formulas=formula_list,
    x_vals=['age', 'sex', 'site', 'euler_no', 'intracranial_volume', additional_features],
    main_folder=main_folder1,
    save_log=True,
    num_cores=num_cores,
    force_overwrite=True,  # refit and overwrite existing models
    save_models=True,
    use_multiprocessing=True,
    formula_names=formula_names
)

print(f"Completed fitting for {additional_features}")

print("\n" + "="*60)
print(f"MODEL FITTING COMPLETE FOR {additional_features}!")
print("="*60)


# STEP 2: EXTRACT PAIRWISE COMPARISONS

def extract_pairwise_comparison(comparison_df, formula1_name, formula2_name):
    """
    Extract pairwise comparison between two formulas from the full comparison_df

    Parameters:
    - comparison_df: DataFrame from run_multiple_formula_models
    - formula1_name: Name of first formula (e.g., 'base')
    - formula2_name: Name of second formula (e.g., 'target')

    Returns:
    - pairwise_df: DataFrame with columns matching the format of model_comparison output
    """
    pairwise_df = pd.DataFrame()
    pairwise_df['y_val'] = comparison_df['y_val']

    # Extract AIC values
    pairwise_df['base_AIC'] = comparison_df[f'{formula1_name}_AIC']
    pairwise_df['target_AIC'] = comparison_df[f'{formula2_name}_AIC']

    # Extract BIC values
    pairwise_df['base_BIC'] = comparison_df[f'{formula1_name}_BIC']
    pairwise_df['target_BIC'] = comparison_df[f'{formula2_name}_BIC']

    # Calculate differences
    pairwise_df['AIC_diff'] = pairwise_df['base_AIC'] - pairwise_df['target_AIC']
    pairwise_df['BIC_diff'] = pairwise_df['base_BIC'] - pairwise_df['target_BIC']

    return pairwise_df


# Comparison pairs to plot
comparison_pairs = [
    ('base', 'target', 'Base vs Target (no TCV)'),
    ('base_tcv', 'target_tcv', 'Base+TCV vs Target+TCV'),
    ('base', 'base_tcv', 'Base vs Base+TCV'),
    ('target', 'target_tcv', 'Target vs Target+TCV')
]

# Setup for plotting
outer_folder = str(LIFESPAN_RESULTS_DIR)
save_img = os.path.join(outer_folder, 'Plots', 'model_comparison_4formulas')
os.makedirs(save_img, exist_ok=True)

print(f"\nCreating plots for {additional_features}...")

save_folder = os.path.join(main_folder, f"{additional_features}")

# Load the full comparison results
comparison_df_full = pd.read_csv(os.path.join(save_folder, 'comparison_df.csv'))

# Create pairwise comparisons and plot
for formula1, formula2, comparison_name in comparison_pairs:
    print(f"  Creating comparison: {comparison_name}")

    # Extract pairwise comparison
    pairwise_df = extract_pairwise_comparison(comparison_df_full, formula1, formula2)

    # Save the pairwise comparison
    pairwise_save_path = os.path.join(save_folder, f'comparison_{formula1}_vs_{formula2}.csv')
    pairwise_df.to_csv(pairwise_save_path, index=False)

    # Plot for both AIC and BIC
    for metrics in ['AIC', 'BIC']:
        try:
            # Prepare data for ggseg
            def prepare_ggseg_data(df, metric='AIC'):
                data_dict = {}
                for idx, row in df.iterrows():
                    region_full = row['y_val']
                    metric_value = row[f'{metric}_diff']

                    # Skip if NaN
                    if pd.isna(metric_value):
                        continue

                    # Parse region name
                    parts = region_full.split('_')
                    hemisphere = parts[0]
                    region_name = parts[2]

                    # Convert to ggseg naming
                    hemi_full = 'left' if hemisphere == 'lh' else 'right'
                    ggseg_key = f"{region_name}_{hemi_full}"

                    data_dict[ggseg_key] = metric_value

                return data_dict

            # Prepare and plot
            plot_data = prepare_ggseg_data(pairwise_df, metrics)

            import ggseg
            ggseg.plot_dk(
                data=plot_data,
                cmap='RdBu_r',
                figsize=(10, 10),
                background='w',
                edgecolor='k',
                bordercolor='gray',
                ylabel=f'{metrics} Differences',
                title=f'{comparison_name}\n{additional_features}'
            )

            # Save plot
            plot_filename = f'{additional_features}_{formula1}_vs_{formula2}_{metrics}.png'
            plt.savefig(os.path.join(save_img, plot_filename), dpi=300, bbox_inches='tight')
            plt.close()

            print(f"    Saved plot: {plot_filename}")

        except Exception as e:
            print(f"    ERROR: Error plotting {metrics} for {comparison_name}: {e}")

print("\n" + "="*60)
print(f"ALL COMPARISONS PLOTTED FOR {additional_features}!")
print("="*60)