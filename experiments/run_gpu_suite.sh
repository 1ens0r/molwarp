#!/usr/bin/env bash
# One-command GPU suite: full Phase 1-2 baseline matrix for molwarp.
#
# Defaults are tuned for an NVIDIA RTX 4050 Laptop GPU (6 GB):
#   preset=10m, batch_size=16, max_seq_len=192, iso_flops=5e12, budget=3600s.
#
# Usage:
#   bash experiments/run_gpu_suite.sh
#   DEVICE=cuda PRESET=10m BUDGET_SEC=3600 bash experiments/run_gpu_suite.sh
#   DEVICE=cpu bash experiments/run_gpu_suite.sh   # slow CPU fallback
#
# Environment overrides:
#   PYTHON, DEVICE, PRESET, BATCH_SIZE, MAX_SEQ_LEN, ISO_FLOPS, BUDGET_SEC,
#   OUT_DIR, FIGURES_DIR, DATA_PATH, VAL_PATH, SEED, RUN_MECHANISTIC_PROBE,
#   ALLOW_SYNTHETIC, FIXED_TOKENIZERS, EXTERNAL_TOKENIZERS, MECH_TOKENIZERS,
#   POS_ENCODINGS, ARCHS, CONTROL_TOKENIZER, CONTROL_POS, CONTROL_ARCH
#
# Every arm fails closed on synthetic targets unless ALLOW_SYNTHETIC=1.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# `--no-sync` keeps the manually installed CUDA torch wheel (do not let uv
# re-lock/reinstall the default CPU build after Step 2 of the README).
# An ambient $PYTHON is only trusted when it resolves to a real executable; a
# stale IDE path must not abort the whole suite.
if [[ -n "${PYTHON:-}" ]] && command -v "$PYTHON" >/dev/null 2>&1; then
  : # explicit, valid interpreter
elif [[ -n "${PYTHON:-}" ]]; then
  echo "[warn] ignoring PYTHON='$PYTHON' (not an executable); using 'uv run --no-sync python'"
  PYTHON="uv run --no-sync python"
else
  PYTHON="uv run --no-sync python"
fi
DEVICE="${DEVICE:-cuda}"
PRESET="${PRESET:-10m}"
BATCH_SIZE="${BATCH_SIZE:-16}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-192}"
ISO_FLOPS="${ISO_FLOPS:-5e12}"
# 3600s so wall-clock never silently pre-empts the iso-FLOPs budget; arms that
# still stop early now fail loudly unless --allow-incomplete-flops is passed.
BUDGET_SEC="${BUDGET_SEC:-3600}"
OUT_DIR="${OUT_DIR:-$ROOT/experiments/results}"
# Figures default to the committed experiments/figures directory. A scratch run
# (non-default OUT_DIR) should set FIGURES_DIR so it cannot overwrite the
# publication figures.
FIGURES_DIR="${FIGURES_DIR:-$ROOT/experiments/figures}"
DATA_PATH="${DATA_PATH:-$ROOT/autoresearch/splits/track_b_train.jsonl}"
VAL_PATH="${VAL_PATH:-$ROOT/autoresearch/splits/track_b_val.jsonl}"
SEED="${SEED:-0}"
LOG_DIR="$OUT_DIR/logs"

# Phase 1: six fixed-vocab causal-control tokenizers + three external baselines.
FIXED_TOKENIZERS="${FIXED_TOKENIZERS:-canonical rcm spectral bfs randomized adversarial}"
EXTERNAL_TOKENIZERS="${EXTERNAL_TOKENIZERS:-smirk_gpe selfies atom_in_smiles}"
# Phase 2: mechanistic PE x mask ablation on the canonical and RCM orderings.
MECH_TOKENIZERS="${MECH_TOKENIZERS:-canonical rcm}"
POS_ENCODINGS="${POS_ENCODINGS:-rope alibi nope}"
ARCHS="${ARCHS:-causal mlm}"
# Random-encoder (frozen embedding+blocks) control arm.
CONTROL_TOKENIZER="${CONTROL_TOKENIZER:-canonical}"
CONTROL_POS="${CONTROL_POS:-rope}"
CONTROL_ARCH="${CONTROL_ARCH:-causal}"

mkdir -p "$OUT_DIR" "$LOG_DIR"

echo "=== molwarp Phase 1-2 baseline suite (RTX 4050 6GB defaults) ==="
echo "root=$ROOT"
echo "device=$DEVICE preset=$PRESET batch=$BATCH_SIZE max_seq_len=$MAX_SEQ_LEN"
echo "iso_flops=$ISO_FLOPS budget=${BUDGET_SEC}s"
echo "data=$DATA_PATH"
echo "val =$VAL_PATH"
echo "output=$OUT_DIR"

FAILURES=0
COMMON_ARGS=(
  --preset "$PRESET"
  --device "$DEVICE"
  --budget-sec "$BUDGET_SEC"
  --max-seq-len "$MAX_SEQ_LEN"
  --batch-size "$BATCH_SIZE"
  --iso-flops "$ISO_FLOPS"
  --data-path "$DATA_PATH"
  --val-path "$VAL_PATH"
  --seed "$SEED"
  --output-dir "$OUT_DIR"
)
# Fail closed on synthetic/offline targets unless the operator opts in.
if [[ "${ALLOW_SYNTHETIC:-0}" != "1" ]]; then
  COMMON_ARGS+=(--require-real-data)
fi

# train_baseline <run_name> <extra train_baselines.py args...>
train_baseline() {
  local name="$1"
  shift
  echo "[run] $name"
  # shellcheck disable=SC2086 # $PYTHON may legitimately be "uv run python".
  if $PYTHON experiments/train_baselines.py "$@" "${COMMON_ARGS[@]}" \
      > "$LOG_DIR/${name}.log" 2>&1; then
    echo "[ok ] $name"
  else
    echo "[FAIL] $name (see $LOG_DIR/${name}.log)"
    FAILURES=$((FAILURES + 1))
  fi
}

# ---------------------------------------------------------------------------
# Phase 1: causal control arm (rope/causal at matched iso-FLOPs).
# causal_lm + qm9_intensive for every fixed-vocab and external tokenizer.
# ---------------------------------------------------------------------------
echo "--- Phase 1: causal control arm (rope/causal @ $ISO_FLOPS FLOPs) ---"
for tokenizer in $FIXED_TOKENIZERS $EXTERNAL_TOKENIZERS; do
  for task in causal_lm qm9_intensive; do
    name="${task}__${tokenizer}__rope__causal__${PRESET}"
    train_baseline "$name" \
      --task "$task" --tokenizer "$tokenizer" \
      --pos-encoding rope --arch causal
  done
done

# ---------------------------------------------------------------------------
# Phase 2: mechanistic ablation (rope/alibi/nope x causal/mlm) at iso-FLOPs.
# ---------------------------------------------------------------------------
echo "--- Phase 2: mechanistic PE x mask ablation @ $ISO_FLOPS FLOPs ---"
for tokenizer in $MECH_TOKENIZERS; do
  for pos in $POS_ENCODINGS; do
    for arch in $ARCHS; do
      name="causal_lm__${tokenizer}__${pos}__${arch}__${PRESET}"
      train_baseline "$name" \
        --task causal_lm --tokenizer "$tokenizer" \
        --pos-encoding "$pos" --arch "$arch"
    done
  done
done

# ---------------------------------------------------------------------------
# Classical control: ECFP4 + RDKit 2D descriptors + XGBoost.
# ---------------------------------------------------------------------------
echo "--- Classical control: ECFP4 + RDKit descriptors + XGBoost ---"
train_baseline "classical_xgb" \
  --task classical_xgb --tokenizer canonical_smiles --pos-encoding rope --arch causal

# ---------------------------------------------------------------------------
# Random-encoder control: frozen embedding + blocks, trainable LM head only.
# ---------------------------------------------------------------------------
echo "--- Random-encoder control (--freeze-encoder) ---"
name="causal_lm__${CONTROL_TOKENIZER}__${CONTROL_POS}__${CONTROL_ARCH}__${PRESET}__frozen"
train_baseline "$name" \
  --task causal_lm --tokenizer "$CONTROL_TOKENIZER" \
  --pos-encoding "$CONTROL_POS" --arch "$CONTROL_ARCH" --freeze-encoder

# ---------------------------------------------------------------------------
# Mechanistic probe (Fig 3): retrain PE x mask arms and measure attention mass
# vs molecular graph distance.
# ---------------------------------------------------------------------------
if [[ "${RUN_MECHANISTIC_PROBE:-1}" != "0" ]]; then
  echo "--- Mechanistic PE x mask probe (Fig 3) @ $ISO_FLOPS FLOPs ---"
  if [[ -f "$ROOT/experiments/mechanistic_probe.py" ]]; then
    # shellcheck disable=SC2086
    if $PYTHON experiments/mechanistic_probe.py \
        --tokenizer "$CONTROL_TOKENIZER" \
        --preset "$PRESET" \
        --device "$DEVICE" \
        --iso-flops "$ISO_FLOPS" \
        --budget-sec "$BUDGET_SEC" \
        --max-seq-len "$MAX_SEQ_LEN" \
        --batch-size "$BATCH_SIZE" \
        --seed "$SEED" \
        --out-dir "$OUT_DIR" \
        > "$LOG_DIR/mechanistic_probe.log" 2>&1; then
      echo "[ok ] mechanistic_probe.py"
    else
      echo "[FAIL] mechanistic_probe.py (see $LOG_DIR/mechanistic_probe.log)"
      FAILURES=$((FAILURES + 1))
    fi
  else
    echo "[skip] experiments/mechanistic_probe.py not present"
  fi
else
  echo "[skip] mechanistic probe disabled (RUN_MECHANISTIC_PROBE=0)"
fi

# ---------------------------------------------------------------------------
# Figures.
# ---------------------------------------------------------------------------
# Aggregate per-arm metrics into the tables plot_results.py expects.
if [[ -f "$ROOT/experiments/aggregate_results.py" ]]; then
  echo "[agg] experiments/aggregate_results.py"
  # shellcheck disable=SC2086
  if $PYTHON experiments/aggregate_results.py --results-dir "$OUT_DIR" \
      > "$LOG_DIR/aggregate.log" 2>&1; then
    echo "[ok ] aggregate_results.py"
  else
    echo "[FAIL] aggregate_results.py (see $LOG_DIR/aggregate.log)"
    FAILURES=$((FAILURES + 1))
  fi
fi

if [[ -f "$ROOT/experiments/plot_results.py" ]]; then
  echo "[plot] experiments/plot_results.py"
  # shellcheck disable=SC2086
  if $PYTHON experiments/plot_results.py --results-dir "$OUT_DIR" --figures-dir "$FIGURES_DIR" \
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
