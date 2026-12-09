#!/usr/bin/env bash
# One-command GPU suite: full Phase 1-2 baseline matrix for molwarp.
#
# Usage:
#   bash experiments/run_gpu_suite.sh
#   BUDGET_SEC=300 DEVICE=cuda PRESET=10m bash experiments/run_gpu_suite.sh
#
# Environment overrides:
#   PYTHON, DEVICE, PRESET, BUDGET_SEC, OUT_DIR, TOKENIZERS,
#   POS_ENCODINGS, ARCHS, MAX_SEQ_LEN, BATCH_SIZE, SEED
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python}"
DEVICE="${DEVICE:-auto}"
PRESET="${PRESET:-10m}"
BUDGET_SEC="${BUDGET_SEC:-300}"
OUT_DIR="${OUT_DIR:-$ROOT/experiments/results_gpu_suite}"
LOG_DIR="$OUT_DIR/logs"
TOKENIZERS="${TOKENIZERS:-canonical_smiles}"
POS_ENCODINGS="${POS_ENCODINGS:-rope alibi nope}"
ARCHS="${ARCHS:-causal mlm}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-256}"
BATCH_SIZE="${BATCH_SIZE:-32}"
SEED="${SEED:-0}"

mkdir -p "$OUT_DIR" "$LOG_DIR"

echo "=== molwarp Phase 1-2 baseline suite ==="
echo "root=$ROOT"
echo "device=$DEVICE preset=$PRESET budget=${BUDGET_SEC}s"
echo "tokenizers='$TOKENIZERS' pos='$POS_ENCODINGS' arch='$ARCHS'"
echo "output=$OUT_DIR"

FAILURES=0
run_one() {
  local task="$1" pos="$2" arch="$3" tokenizer="$4"
  local name="${task}__${tokenizer}__${pos}__${arch}__${PRESET}"
  echo "[run] $name"
  if "$PYTHON" experiments/train_baselines.py \
      --task "$task" \
      --tokenizer "$tokenizer" \
      --pos-encoding "$pos" \
      --arch "$arch" \
      --preset "$PRESET" \
      --device "$DEVICE" \
      --budget-sec "$BUDGET_SEC" \
      --max-seq-len "$MAX_SEQ_LEN" \
      --batch-size "$BATCH_SIZE" \
      --seed "$SEED" \
      --output-dir "$OUT_DIR" \
      > "$LOG_DIR/${name}.log" 2>&1; then
    echo "[ok ] $name"
  else
    echo "[FAIL] $name (see $LOG_DIR/${name}.log)"
    FAILURES=$((FAILURES + 1))
  fi
}

for tokenizer in $TOKENIZERS; do
  for pos in $POS_ENCODINGS; do
    for arch in $ARCHS; do
      run_one causal_lm "$pos" "$arch" "$tokenizer"
      run_one qm9_intensive "$pos" "$arch" "$tokenizer"
    done
  done
done

echo "[run] classical_xgb (ECFP4 + RDKit 2D descriptors)"
if "$PYTHON" experiments/train_baselines.py \
    --task classical_xgb \
    --device "$DEVICE" \
    --seed "$SEED" \
    --output-dir "$OUT_DIR" \
    > "$LOG_DIR/classical_xgb.log" 2>&1; then
  echo "[ok ] classical_xgb"
else
  echo "[FAIL] classical_xgb (see $LOG_DIR/classical_xgb.log)"
  FAILURES=$((FAILURES + 1))
fi

if [[ -f "$ROOT/experiments/plot_results.py" ]]; then
  echo "[plot] experiments/plot_results.py"
  if "$PYTHON" experiments/plot_results.py --results-dir "$OUT_DIR" \
      > "$LOG_DIR/plot.log" 2>&1; then
    echo "[ok ] plot_results.py"
  else
    echo "[warn] plot_results.py failed (see $LOG_DIR/plot.log)"
  fi
else
  echo "[skip] experiments/plot_results.py not present yet"
fi

echo "=== suite complete: failures=$FAILURES ==="
exit "$FAILURES"
