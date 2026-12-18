"""Paths used by the scripts, read from environment variables.

    export LIFESPAN_DATA_DIR=/path/to/modelling_tables
    export LIFESPAN_RESULTS_DIR=/path/to/results

LIFESPAN_DATA_DIR      modelling tables (train_data1.csv, test_data1.csv and the external-cohort tables);
                       default: data/ in this repository
LIFESPAN_RESULTS_DIR   root folder of all model and evaluation outputs; default: results/ in this repository
LIFESPAN_ANALYSIS_DIR  outputs of the scripts under analyses/; default: LIFESPAN_RESULTS_DIR/analyses
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent


def _path(name, default):
    value = os.environ.get(name)
    return Path(value).expanduser() if value else Path(default)


LIFESPAN_DATA_DIR = _path("LIFESPAN_DATA_DIR", REPO_ROOT / "data")
LIFESPAN_RESULTS_DIR = _path("LIFESPAN_RESULTS_DIR", REPO_ROOT / "results")
LIFESPAN_ANALYSIS_DIR = _path("LIFESPAN_ANALYSIS_DIR", LIFESPAN_RESULTS_DIR / "analyses")
