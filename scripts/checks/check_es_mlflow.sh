#!/bin/bash
# Early stopping + MLflow check (experiments.md T1). Run from the project root with the training env active:
#   bash scripts/checks/check_es_mlflow.sh
# Uses the real 100-epoch config, cut to 120 iterations, validation every 30, and min_delta = 100 dB with
# patience 1, so early stopping MUST trigger at the 2nd validation (iteration 60). About 2-3 minutes.
# Expected: exit code 0; "[early stopping] stopped ... stopped @ iter 60"; MLflow run FINISHED with 83 params,
# metrics train/* (6 points) and val/* (2 points), artifacts config/ data/ env/ logs/ models/.
set -o pipefail
NAME=check_es_mlflow_$(date +%Y%m%d_%H%M%S)
python scripts/train_mair.py -opt configs/train_MaIR_S_x4_AID_100ep.yml --force_yml \
  name=$NAME train:total_iter=120 val:val_freq=30 val:val_freq_final=30 val:val_milestone=120 \
  early_stopping:stop=true early_stopping:patience=1 early_stopping:start_iter=0 early_stopping:min_delta=100 \
  logger:print_freq=10 logger:save_checkpoint_freq=60 mlflow:experiment=StripeMeetsWindow-smoke \
  > logs/$NAME.log 2>&1
echo "exit code: $?"
grep -E "\[early stopping\] stopped|Traceback|Error" logs/$NAME.log | head -5
ls experiments/$NAME/models
python scripts/checks/list_mlflow_runs.py | grep -A9 "$NAME"
