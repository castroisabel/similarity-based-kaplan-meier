#!/usr/bin/env bash
# Runs every experiment of the paper in sequence and builds the tables and
# figures. Extra arguments are passed to all scripts, e.g.
# `./run_all.sh --likelihood legacy`.
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-../.venv/bin/python}"

run() {
    echo
    echo "==================== $* ===================="
    "$PYTHON" -W ignore "$@"
}

run 00_toy_example.py "$@"
run 01_covariate_selection.py "$@"
run 02_weight_normalization.py "$@"
run 03_estimated_failure_time.py "$@"
run 04_distance_metric.py "$@"
run 05_initial_guess.py "$@"
run 06_train_bootstrap.py "$@"
run 06_train_bootstrap.py --n 250 --similarity EX "$@"
run 07_baseline_models.py "$@"
run 07_baseline_models.py --n 250 "$@"
run 08_sampling.py "$@"
run 10_censoring_rate.py "$@"
run make_tables.py "$@"
run make_figures.py "$@"
