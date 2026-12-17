#!/usr/bin/env bash
# End-to-end offline smoke test on a synthetic household (CPU, a few minutes).
# Exercises every stage with tiny random-init models; numbers are meaningless,
# the point is that every script runs and the files line up.
set -euo pipefail
cd "$(dirname "$0")/.."
CFG=configs/smoke.yaml
ROOT=/tmp/langwm_smoke
rm -rf "$ROOT"

echo "== 0. synthetic data"
python -c "from langwm.data.synthetic import generate; generate('$ROOT', n_train=300, n_val=40)"

echo "== 1. cache encoder latents"
python scripts/02_cache_latents.py --config $CFG

echo "== 2a. train describer"
python scripts/03_train_describer.py --config $CFG

echo "== 2b. reasoner (oracle, none, and oracle on describer text)"
python scripts/04_run_reasoner.py --config $CFG reasoner.backend=oracle
python scripts/04_run_reasoner.py --config $CFG reasoner.backend=none
python scripts/04_run_reasoner.py --config $CFG reasoner.backend=oracle reasoner.state_source=describer

echo "== 3. predictors: DINO-WM-style baseline, ours, language-only, ours w/o text"
python scripts/05_train_predictor.py --config $CFG predictor.cond_mode=action
python scripts/05_train_predictor.py --config $CFG predictor.cond_mode=action+delta
python scripts/05_train_predictor.py --config $CFG predictor.cond_mode=delta
python scripts/05_train_predictor.py --config $CFG predictor.cond_mode=action+delta \
    predictor.delta_source=reasoner predictor.reasoner_run=$ROOT/runs/reasoner/none_gold \
    predictor.run_name=action-delta_empty

echo "== 4. evaluate"
python scripts/06_evaluate.py --config $CFG --describer_probe --runs \
    $ROOT/runs/predictor/action_gold $ROOT/runs/predictor/action-delta_gold \
    $ROOT/runs/predictor/delta_gold $ROOT/runs/predictor/action-delta_empty \
    $ROOT/runs/predictor/action-delta_gold::$ROOT/runs/reasoner/oracle_describer
python scripts/07_collect_results.py --config $CFG
echo "smoke test OK"
