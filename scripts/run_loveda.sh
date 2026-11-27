#!/usr/bin/env bash
# LoveDA cross-dataset test: every model is trained on AID only and tested here, never trained on LoveDA.
#
#   1. make the LoveDA x4 test set (800 tiles of 512x512: 400 urban + 400 rural, from LoveDA Val, seed 0)
#   2. score bicubic + every AID-trained model on it (scripts/eval_aid.py; per-class table = urban / rural)
#   3. paired comparisons image by image (scripts/compare_runs.py)
#   4. router weights per land type (scripts/router_landcover.py), only for the router model E2
#
# Each step is skipped when its output already exists, so the script can be re-run after an interruption.
# The router model (E2) is used only when its training has finished (models/net_g_latest.pth exists);
# FORCE_ROUTER=1 also uses an unfinished run's net_g_best.pth (label the result as partial).
#
# Run from the project root (WSL), in tmux; about 45-60 min of GPU in total:
#   bash scripts/run_loveda.sh 2>&1 | tee logs/run_loveda.log
set -euo pipefail                         # stop at the first error, unset variable or failed pipe
cd "$(dirname "$0")/.."                   # project root, wherever the script is called from
source ~/miniconda3/etc/profile.d/conda.sh
conda activate smw

DATA=${DATA:-dataset/LoveDA_SR}           # DATA=... / OUT=... / N_PER_DOMAIN=... override these (smoke test)
OUT=${OUT:-results/loveda}
N_PER_DOMAIN=${N_PER_DOMAIN:-400}
LOG=${LOG:-logs/loveda}                   # log file prefix
mkdir -p "$OUT" "$(dirname "$LOG")"

# ---- 1. test set ---------------------------------------------------------------------------------------------
if [ -f "$DATA/manifest.json" ]; then
  echo "[1] $DATA exists, skipping the split"
else
  echo "[1] making $DATA"
  python scripts/make_loveda_split.py --loveda-root dataset/raw --out "$DATA" --n-per-domain "$N_PER_DOMAIN"
fi

# ---- 2. score every model ------------------------------------------------------------------------------------
# tag | checkpoint | training yml   (the yml gives the network; only network_g is read)
MODELS=(
  "eval_E0|experiments/MaIR_S_x4_AID_100ep_seed10_smw/models/net_g_best.pth|configs/train_MaIR_S_x4_AID_100ep.yml"
  "eval_E0b2|experiments/MaIR_S_x4_AID_100ep_b2_seed10/models/net_g_best.pth|configs/train_MaIR_S_x4_AID_100ep_b2.yml"
  "eval_EW|experiments/WinOnly_cobi_w8_roll_S_x4_AID_100ep_seed10/models/net_g_best.pth|configs/train_WinOnly_S_x4_AID_100ep.yml"
  "eval_E1|experiments/MaIRWin_cobi_w8_roll_shared_S_x4_AID_100ep_seed10/models/net_g_best.pth|configs/train_MaIRWin_S_x4_AID_100ep.yml"
  "eval_E3|experiments/MaIRWinAlt_co4_w8_roll_S_x4_AID_100ep_b2_seed10/models/net_g_best.pth|configs/train_MaIRWinAlt_S_x4_AID_100ep.yml"
  "eval_E4_0|pretrained/MaIR_S_lightSR_x4.pth|configs/train_MaIR_S_x4_AID_100ep_pre.yml"
  "eval_E4|experiments/MaIR_S_x4_AID_100ep_preDIV2Kx4_seed10/models/net_g_best.pth|configs/train_MaIR_S_x4_AID_100ep_pre.yml"
)
ROUTER_RUN=experiments/MaIRWin_cobi_w8_roll_shared_router_S_x4_AID_100ep_seed10
ROUTER_YML=configs/train_MaIRWinRouter_S_x4_AID_100ep.yml
if [ -f "$ROUTER_RUN/models/net_g_latest.pth" ] || [ "${FORCE_ROUTER:-0}" = "1" ]; then
  MODELS+=("eval_E2|$ROUTER_RUN/models/net_g_best.pth|$ROUTER_YML")
  HAVE_ROUTER=1
else
  echo "[2] router run E2 not finished ($ROUTER_RUN/models/net_g_latest.pth missing): skipping E2"
  HAVE_ROUTER=0
fi

for entry in "${MODELS[@]}"; do
  IFS="|" read -r tag ckpt yml <<< "$entry"          # split "tag|ckpt|yml" at the "|" signs
  if [ -f "$OUT/$tag/test_per_image.csv" ]; then
    echo "[2] $tag already scored, skipping"
    continue
  fi
  echo "[2] scoring $tag ($ckpt)"
  python scripts/eval_aid.py --ckpt "$ckpt" --opt "$yml" --data "$DATA" --splits test --out "$OUT/$tag" \
    2>&1 | grep -v -i "warn" | tee "${LOG}_$tag.log"
done

# ---- 3. paired comparisons (B - A on the same tiles) ---------------------------------------------------------
PAIRS=(
  "bicubic eval_E0"        # sanity: MaIR must beat bicubic on LoveDA too
  "eval_E0 eval_E0b2"      # batch 4 -> 2
  "eval_E0b2 eval_E1"      # + window branch (plain sum), same batch
  "eval_E0b2 eval_EW"      # window scan instead of stripes, same batch
  "eval_EW eval_E1"        # + stripes on top of the window branch
  "eval_E0b2 eval_E3"      # alternating stripe / window blocks, same batch and size as MaIR
  "eval_E0 eval_E4_0"      # DIV2K weights, no AID training, vs AID training from scratch
  "eval_E0 eval_E4"        # pretrained start + AID training vs scratch (the AID gain was +0.246 dB)
  "eval_E4_0 eval_E4"      # what the AID fine-tuning adds on LoveDA
)
if [ "$HAVE_ROUTER" = "1" ]; then
  PAIRS+=("eval_E1 eval_E2" "eval_E0b2 eval_E2")   # router vs plain sum; router vs MaIR
fi
for pair in "${PAIRS[@]}"; do
  read -r a b <<< "$pair"
  a_path="$a"; [ "$a" != "bicubic" ] && a_path="$OUT/$a"
  echo "[3] $b vs $a"
  python scripts/compare_runs.py --a "$a_path" --b "$OUT/$b" --split test | tee "${LOG}_compare_${a}_vs_${b}.log"
done

# ---- 4. router weights per land type -------------------------------------------------------------------------
if [ "$HAVE_ROUTER" = "1" ]; then
  echo "[4] router weights per land type"
  python scripts/router_landcover.py --ckpt "$ROUTER_RUN/models/net_g_best.pth" --opt "$ROUTER_YML" \
    --data "$DATA" --out "$OUT/router_E2" 2>&1 | grep -v -i "warn" | tee "${LOG}_router_E2.log"
else
  echo "[4] skipped (no finished router run)"
fi
echo "done: results in $OUT/, logs in ${LOG}_*.log"
