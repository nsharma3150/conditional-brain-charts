# Conditional brain charts

Code for

> Sharma, N. et al. Transferable conditional brain charts link cortico-subcortical structure to Alzheimer's
> disease progression. arXiv:2610.21660 (2026). https://arxiv.org/abs/2610.21660

This first release contains the core of the method: fitting the base and conditional normative models,
evaluating the conditioning gain in held-out individuals, and transferring the models to new sites with a
small calibration sample. The remaining analysis scripts (ADNI prognosis, supplementary analyses and figure
code) will be added.

All normative models are fitted, evaluated and transferred with
[NormGAMLSS](https://github.com/NormGAMLSS/NormGAMLSS) 0.2.1.

**No data and no results are included.** The imaging data come from existing datasets with their own access
conditions, and fitted models, z-scores and intermediate tables contain individual-level information, so they
are not shared here. The scripts are given so that the analyses can be read and, with access to the same
data, rerun.

## Contents

| Folder | Script | What it does | Paper |
|---|---|---|---|
| `models/` | `fit_models.py` | Fits, for each cortical region, the base model and the ten conditional models (subcortical volume added to the location parameter), with and without intracranial volume | Fig. 1, 2 |
| `analyses/heldout_gain/` | `repredict_heldout.py` | Re-predicts the saved models on the held-out healthy individuals | Fig. 2 |
| | `heldout_gain_summary.py` | Bootstrap confidence intervals of the log-score gain, residual-variance reduction, gain by age band | Fig. 2 |
| `site_transfer/` | `sweep_base.py`, `sweep_conditional.py` | Site transfer at unseen sites with 5 to 100 calibration individuals, fixed hold-out set per site | Fig. 3 |
| `site_transfer/external_cohort/` | `fit_adjustment_models.py` | Site transfer of every region's model to the external-cohort sites | Supplementary Note 3 |

Model formulas (SHASH outcome distribution): location `pb(age) + sex + re(site) + Euler number`
(+ intracranial volume) (+ subcortical volume for the conditional models); scale `pb(age) + sex`;
skewness and kurtosis constant. The age spline is shared between the sexes, which differ by a constant offset.

## Installation

Python 3.10 and R 4.1.2 with the R package gamlss 5.4-22 (called through rpy2).

```bash
conda env create -f environment.yml
conda activate conditional-brain-charts
R -e 'install.packages("remotes"); remotes::install_version("gamlss", "5.4-22")'
```

## Running

The scripts expect modelling tables of FreeSurfer measures with age, sex, site and Euler number, one row per
scan, in `LIFESPAN_DATA_DIR` (`train_data1.csv` for training, `test_data1.csv` for the held-out evaluation).
Set the data and output folders (see `config.py`), then run the scripts from the repository root, e.g.

```bash
export LIFESPAN_DATA_DIR=/path/to/modelling_tables
export LIFESPAN_RESULTS_DIR=/path/to/results
python models/fit_models.py --help
```

## Licence

MIT (see `LICENSE`).
