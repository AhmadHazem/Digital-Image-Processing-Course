#!/bin/bash
# V2 (instruction.md Phase 4): 300-iteration smoke test on AID, plus peak GPU memory sampled by nvidia-smi every second.
# Run from anywhere: bash scripts/checks/run_smoke_v2.sh
cd "$(dirname "$0")/../.."
source ~/miniconda3/etc/profile.d/conda.sh && conda activate smw
# nvidia-smi prints used memory (MiB) once per second into a file, in the background.
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 1 > logs/smoke_newmachine_gpumem.txt &
SMI_PID=$!
python scripts/train_mair.py -opt configs/smoke_MaIR_S_x4_AID.yml > logs/smoke_newmachine.log 2>&1
CODE=$?
kill $SMI_PID
echo "exit code: $CODE" >> logs/smoke_newmachine.log
echo "peak GPU memory (MiB, whole GPU): $(sort -n logs/smoke_newmachine_gpumem.txt | tail -1)" >> logs/smoke_newmachine.log
echo "SMOKE_DONE" >> logs/smoke_newmachine.log
