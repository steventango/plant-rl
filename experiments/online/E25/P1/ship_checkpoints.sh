#!/bin/bash
# Stage the E25/P1 checkpoints + offline replay buffers from the machine where
# model-uncertainty-exploration trains (aurora) into this repo's gitignored
# checkpoints/ tree. Run from the plant-rl repo root:
#
#   ./experiments/online/E25/P1/ship_checkpoints.sh
#
# Committed as documentation of the staging step; it stages LOCALLY only.
# Copying to the deploy host and any compose.yml change are done manually.
#
# Each staged checkpoint/ is self-describing: train_config.json (written by
# main.py) holds the resolved model / PPO / model-env config that PPOPolicyV2
# and AdaptivePPOPolicyV2 rebuild their networks and nightly retrain from.

set -euo pipefail

MUE=~/Github/model-uncertainty-exploration
SRC=${MUE_WORKTREE:-$MUE/.claude/worktrees/e25-plant}  # feat/e25-plant-gaussian
RUNS="$MUE/runs/20261130"
ABS=plant_plant-data_e18e21e22e23e24-daily-v31
DIFF=plant_plant-data_e18e21e22e23e24-daily-diff-v31

# name -> run dir (seed 0 is the deployed seed)
declare -A RUN=(
    [standard]="$RUNS/$ABS/gamma0.8_enn_ln_gauss_eig_analytic"            # Z1 eval, Z3 explore
    [differential]="$RUNS/$DIFF/gamma0.8_enn_ln_gauss_eig_analytic_diff"  # Z2 eval
    [det_differential]="$RUNS/$DIFF/gamma0.8_enn_ln_det_eig_analytic_diff" # Z4 explore
    [gated]="$RUNS/$ABS/gamma0.8_enn_ln_gauss_eig_masked_log_z11mean"     # Z5 eval
)

for name in "${!RUN[@]}"; do
    dst=checkpoints/E25/P1/$name/checkpoint
    mkdir -p "$dst"
    rsync -a --delete --exclude train_config.json "${RUN[$name]}/seed_0/checkpoint/" "$dst/"
    cp "${RUN[$name]}/train_config.json" "$dst/train_config.json"
done

# Offline replay buffers for the two AdaptivePPOPolicyV2 explore arms. They also
# carry the dynamics target and the per-day control tables (analytic_diff needs
# them; the deploy host has neither minari nor the parquet).
(
    cd "$SRC"
    uv run python scripts/export_offline_transitions.py \
        --dataset plant-data/e18e21e22e23e24-daily-v31 --reward-mode analytic \
        --include-time --run-dir "${RUN[standard]}" \
        --out "$OLDPWD/checkpoints/E25/P1/standard/offline_transitions.npz"
    uv run python scripts/export_offline_transitions.py \
        --dataset plant-data/e18e21e22e23e24-daily-diff-v31 --reward-mode analytic_diff \
        --run-dir "${RUN[det_differential]}" \
        --out "$OLDPWD/checkpoints/E25/P1/det_differential/offline_transitions.npz"
)

echo "Staged E25/P1 checkpoints:"
find checkpoints/E25/P1 -maxdepth 2 | sort
