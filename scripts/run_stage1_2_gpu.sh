#!/usr/bin/env bash
# Stage 1-2 GPU experiment driver for molwarp (RTX 4050 Laptop, 6 GB).
#
# Modes (choose exactly one via --mode):
#   smoke           - fast end-to-end validation of the whole pipeline
#   causal_priority - highest-signal Stage 2 arms first (default)
#   full_baselines  - all 13 baseline tokenizers + ZINC stress + bundle
#   stage5          - MolWarpTokenizer vs SOTA head-to-head sweep + bundle
#
# Usage:
#   bash scripts/run_stage1_2_gpu.sh --mode smoke
#   bash scripts/run_stage1_2_gpu.sh --mode causal_priority
#   MOLWARP_MICRO_BATCH=8 bash scripts/run_stage1_2_gpu.sh --mode full_baselines
#
# Environment overrides:
#   DEVICE, PRESET, BATCH_SIZE (alias MOLWARP_MICRO_BATCH), EFFECTIVE_BATCH_SIZE,
#   MAX_SEQ_LEN, ISO_FLOPS, BUDGET_SEC, N_BOOTSTRAP, DATA_DIR, OUT_DIR, FIGURES_DIR,
#   STAGE2_DIR, FORCE, OFFLINE, AMP, SEED, SKIP_DATA_CHECK
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODE="causal_priority"
for arg in "$@"; do
  case "$arg" in
    --mode=*) MODE="${arg#--mode=}" ;;
    --mode) MODE="" ;;
    smoke|causal_priority|full_baselines|stage5)
      if [[ -z "$MODE" ]]; then MODE="$arg"; fi ;;
    --help|-h)
      sed -n '2,22p' "$0"; exit 0 ;;
    *) ;;
  esac
done
if [[ -z "$MODE" ]]; then MODE="causal_priority"; fi

# Python resolution: trust $PYTHON only when it is a real executable, else use
# `uv run --no-sync python` so a manually installed CUDA torch wheel survives.
if [[ -n "${PYTHON:-}" ]] && command -v "$PYTHON" >/dev/null 2>&1; then
  :
elif [[ -n "${PYTHON:-}" ]]; then
  echo "[warn] ignoring PYTHON='$PYTHON' (not executable); using 'uv run --no-sync python'"
  PYTHON="uv run --no-sync python"
else
  PYTHON="uv run --no-sync python"
fi

DEVICE="${DEVICE:-cuda}"
PRESET="${PRESET:-10m}"
if [[ -n "${MOLWARP_MICRO_BATCH:-}" ]]; then
  BATCH_SIZE="$MOLWARP_MICRO_BATCH"
else
  BATCH_SIZE="${BATCH_SIZE:-16}"
fi
EFFECTIVE_BATCH_SIZE="${EFFECTIVE_BATCH_SIZE:-}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-192}"
# ``ISO_FLOPS``/``BUDGET_SEC``/``N_BOOTSTRAP`` defaults are mode-aware: the
# smoke run must finish in <3 min on an RTX 4050 while still exercising every
# downstream diagnostic path.
ISO_FLOPS="${ISO_FLOPS:-}"
BUDGET_SEC="${BUDGET_SEC:-}"
N_BOOTSTRAP="${N_BOOTSTRAP:-}"
AMP="${AMP:-auto}"
SEED="${SEED:-0}"
DATA_DIR="${DATA_DIR:-$ROOT/data}"
OUT_DIR="${OUT_DIR:-$ROOT/experiments/results}"
FIGURES_DIR="${FIGURES_DIR:-$ROOT/experiments/figures}"
STAGE2_DIR="${STAGE2_DIR:-$OUT_DIR/stage2}"
FORCE="${FORCE:-0}"
OFFLINE="${OFFLINE:-0}"
SKIP_DATA_CHECK="${SKIP_DATA_CHECK:-0}"
# Fail closed on synthetic targets for every non-smoke arm.
if [[ "$MODE" == "smoke" ]]; then
  REQUIRE_REAL_DATA=0
else
  REQUIRE_REAL_DATA=1
fi
if [[ "$MODE" == "smoke" ]]; then
  ISO_FLOPS="${ISO_FLOPS:-2e10}"
  BUDGET_SEC="${BUDGET_SEC:-45}"
  N_BOOTSTRAP="${N_BOOTSTRAP:-200}"
else
  ISO_FLOPS="${ISO_FLOPS:-5e13}"
  # 3600s default so wall-clock never silently pre-empts the iso-FLOPs budget;
  # arms that still stop early now fail loudly unless --allow-incomplete-flops.
  BUDGET_SEC="${BUDGET_SEC:-3600}"
  N_BOOTSTRAP="${N_BOOTSTRAP:-1000}"
fi
LOG_DIR="$OUT_DIR/logs"
STAMP="$(date +%Y%m%d_%H%M%S)"

# Optional explicit single-file split override.
DATA_PATH="${DATA_PATH:-}"
VAL_PATH="${VAL_PATH:-}"

mkdir -p "$OUT_DIR" "$LOG_DIR" "$FIGURES_DIR" "$STAGE2_DIR"

echo "=== molwarp Stage 1-2 GPU suite ==="
echo "mode=$MODE device=$DEVICE preset=$PRESET batch=$BATCH_SIZE max_seq_len=$MAX_SEQ_LEN"
echo "effective_batch=${EFFECTIVE_BATCH_SIZE:-auto} amp=$AMP iso_flops=$ISO_FLOPS budget=${BUDGET_SEC}s n_bootstrap=$N_BOOTSTRAP"
echo "data_dir=$DATA_DIR out=$OUT_DIR stage2=$STAGE2_DIR force=$FORCE offline=$OFFLINE"

FAILURES=0

run_py() { # run_py <log-name> <script> [args...]
  local logname="$1"; shift
  local script="$1"; shift
  echo "[run] $script $*"
  # shellcheck disable=SC2086
  if $PYTHON "$script" "$@" > "$LOG_DIR/${logname}.log" 2>&1; then
    echo "[ok ] $logname"
    return 0
  fi
  echo "[FAIL] $logname (see $LOG_DIR/${logname}.log)"
  FAILURES=$((FAILURES + 1))
  return 1
}

prepare_datasets() {
  local dl="$ROOT/experiments/download_datasets.py"
  if [[ -f "$dl" ]]; then
    local extra=()
    if [[ "$MODE" == "smoke" ]]; then extra+=(--smoke); fi
    if [[ "$OFFLINE" == "1" ]]; then extra+=(--offline); fi
    run_py "download_datasets" "$dl" --data-dir "$DATA_DIR" "${extra[@]}" || true
  else
    echo "[skip] experiments/download_datasets.py not present (assume data is prepared)"
  fi
}

preflight() {
  local extra=(--device "$DEVICE" --preset "$PRESET" --batch-size "$BATCH_SIZE"
               --max-seq-len "$MAX_SEQ_LEN" --amp "$AMP" --data-dir "$DATA_DIR")
  if [[ "$SKIP_DATA_CHECK" == "1" ]]; then extra+=(--skip-data-check); fi
  if ! run_py "preflight_check" "$ROOT/experiments/preflight_check.py" "${extra[@]}"; then
    echo "[abort] preflight failed; fix the environment before training."
    exit 1
  fi
}

dataset_args() { # dataset_args <dataset>
  local dataset="$1"
  if [[ -n "$DATA_PATH" && -f "$DATA_PATH" ]]; then
    echo "--data-path $DATA_PATH ${VAL_PATH:+--val-path $VAL_PATH}"
  else
    echo "--data-dir $DATA_DIR --dataset-name $dataset"
  fi
}

run_arm() { # run_arm <run_name> <dataset> [train_baselines args...]
  local run_name="$1"; shift
  local dataset="$1"; shift
  local done_file="$OUT_DIR/${run_name}.DONE.json"
  local preds_file="$OUT_DIR/preds_${run_name}.parquet"
  local args=(--output-dir "$OUT_DIR" --run-name "$run_name" --save-predictions
              --device "$DEVICE" --preset "$PRESET" --batch-size "$BATCH_SIZE"
              --max-seq-len "$MAX_SEQ_LEN" --iso-flops "$ISO_FLOPS" --budget-sec "$BUDGET_SEC"
              --amp "$AMP" --seed "$SEED")
  if [[ "$REQUIRE_REAL_DATA" == "1" ]]; then args+=(--require-real-data); fi
  if [[ -n "$EFFECTIVE_BATCH_SIZE" ]]; then args+=(--effective-batch-size "$EFFECTIVE_BATCH_SIZE"); fi
  # The fast smoke mode is a deliberate, time-boxed debugging run: allow it to
  # stop before the matched iso-FLOPs budget without failing the whole suite.
  if [[ "$MODE" == "smoke" ]]; then args+=(--allow-incomplete-flops); fi
  # shellcheck disable=SC2046
  args+=($(dataset_args "$dataset"))
  if [[ "$FORCE" != "1" && -f "$done_file" && -s "$preds_file" ]]; then
    # Reuse the finished arm only when its stored config_hash matches this run.
    if $PYTHON "$ROOT/experiments/train_baselines.py" "${args[@]}" "$@" --check-done >/dev/null 2>&1; then
      echo "[skip] $run_name (DONE + preds exist and config_hash matches; FORCE=1 to rerun)"
      return 0
    fi
    echo "[stale] $run_name (DONE config_hash mismatch; rerunning)"
  fi
  run_py "$run_name" "$ROOT/experiments/train_baselines.py" "${args[@]}" "$@" || true
}

postprocess() {
  if [[ -f "$ROOT/experiments/aggregate_results.py" ]]; then
    run_py "aggregate_results" "$ROOT/experiments/aggregate_results.py" \
      --results-dir "$OUT_DIR" || true
  else
    echo "[skip] experiments/aggregate_results.py not present"
  fi
  if [[ -f "$ROOT/experiments/diagnose_failures.py" ]]; then
    run_py "diagnose_failures" "$ROOT/experiments/diagnose_failures.py" \
      --results-dir "$OUT_DIR" --out-dir "$STAGE2_DIR" --n-bootstrap "$N_BOOTSTRAP" || true
  else
    echo "[skip] experiments/diagnose_failures.py not present"
  fi
  if [[ -f "$ROOT/experiments/plot_results.py" ]]; then
    run_py "plot_results" "$ROOT/experiments/plot_results.py" \
      --results-dir "$OUT_DIR" --figures-dir "$FIGURES_DIR" --stage2-dir "$STAGE2_DIR" || true
  else
    echo "[skip] experiments/plot_results.py not present"
  fi
}

bundle() {
  local stage2_root="$ROOT/results"
  mkdir -p "$stage2_root"
  local archive="$stage2_root/stage2_bundle_${STAMP}.tar.gz"
  tar -czf "$archive" \
    -C "$(dirname "$OUT_DIR")" "$(basename "$OUT_DIR")" \
    -C "$(dirname "$STAGE2_DIR")" "$(basename "$STAGE2_DIR")" \
    -C "$(dirname "$FIGURES_DIR")" "$(basename "$FIGURES_DIR")" 2>/dev/null || \
    tar -czf "$archive" -C "$OUT_DIR" . 2>/dev/null || true
  echo "[bundle] $archive"
}

run_smoke() {
  prepare_datasets
  preflight
  run_arm "smoke__qm9_c7h10o2__qm9_intensive__canonical__rope__causal__${PRESET}" "qm9_c7h10o2" \
    --task qm9_intensive --tokenizer canonical --pos-encoding rope --arch causal \
    --targets gap,mu,r2,u0
  run_arm "smoke__qm9_c7h10o2__qm9_intensive__rcm__nope__mlm__${PRESET}" "qm9_c7h10o2" \
    --task qm9_intensive --tokenizer rcm --pos-encoding nope --arch mlm \
    --targets gap,mu,r2,u0
  run_arm "smoke__qm9_c7h10o2__classical_xgb__${PRESET}" "qm9_c7h10o2" \
    --task classical_xgb --tokenizer canonical_smiles --pos-encoding rope --arch causal \
    --targets gap,mu,r2,u0
  run_arm "smoke__zinc250k__causal_lm__canonical__rope__causal__${PRESET}" "zinc250k" \
    --task causal_lm --tokenizer canonical --pos-encoding rope --arch causal
  postprocess
}

run_causal_priority() {
  prepare_datasets
  preflight
  local targets="gap,mu,r2,u0"
  for dataset in qm9_c7h10o2 qm9_scaffold; do
    for tok in canonical rcm randomized adversarial; do
      for pos in rope nope; do
        for arch in causal mlm; do
          local run_name="${dataset}__qm9_intensive__${tok}__${pos}__${arch}__${PRESET}__s${SEED}"
          run_arm "$run_name" "$dataset" \
            --task qm9_intensive --tokenizer "$tok" --pos-encoding "$pos" --arch "$arch" \
            --targets "$targets"
        done
      done
    done
  done
  for xseed in 0 1 2; do
    run_arm_force "qm9_c7h10o2__classical_xgb__s${xseed}" qm9_c7h10o2 "$xseed" || true
  done
  postprocess
  bundle
}

run_arm_force() { # XGBoost floor across seeds (seed differs from the global --seed)
  local run_name="$1"; shift
  local dataset="$1"; shift
  local xseed="$1"
  local done_file="$OUT_DIR/${run_name}.DONE.json"
  local preds_file="$OUT_DIR/preds_${run_name}.parquet"
  local args=(--output-dir "$OUT_DIR" --run-name "$run_name" --save-predictions
              --device "$DEVICE" --preset "$PRESET" --batch-size "$BATCH_SIZE"
              --max-seq-len "$MAX_SEQ_LEN" --budget-sec "$BUDGET_SEC" --amp none --seed "$xseed"
              --task classical_xgb --tokenizer canonical_smiles --pos-encoding rope --arch causal
              --targets gap,mu,r2,u0)
  if [[ "$REQUIRE_REAL_DATA" == "1" ]]; then args+=(--require-real-data); fi
  # shellcheck disable=SC2046
  args+=($(dataset_args "$dataset"))
  if [[ "$FORCE" != "1" && -f "$done_file" && -s "$preds_file" ]]; then
    if $PYTHON "$ROOT/experiments/train_baselines.py" "${args[@]}" --check-done >/dev/null 2>&1; then
      echo "[skip] $run_name (DONE + preds exist and config_hash matches)"
      return 0
    fi
    echo "[stale] $run_name (DONE config_hash mismatch; rerunning)"
  fi
  run_py "$run_name" "$ROOT/experiments/train_baselines.py" "${args[@]}" || true
}

run_full_baselines() {
  prepare_datasets
  preflight
  local tokenizers="molwarp canonical rcm spectral bfs randomized adversarial smirk_gpe spe ape atom_in_smiles selfies safe"
  local targets="gap,mu,r2,u0"
  for tok in $tokenizers; do
    run_arm "qm9_c7h10o2__causal_lm__${tok}__rope__causal__${PRESET}__s${SEED}" qm9_c7h10o2 \
      --task causal_lm --tokenizer "$tok" --pos-encoding rope --arch causal
    run_arm "qm9_c7h10o2__qm9_intensive__${tok}__rope__causal__${PRESET}__s${SEED}" qm9_c7h10o2 \
      --task qm9_intensive --tokenizer "$tok" --pos-encoding rope --arch causal --targets "$targets"
  done
  # ZINC250k val_bp_atom & macrocycle stress evaluation at strict iso-FLOPs.
  for tok in molwarp canonical rcm adversarial; do
    run_arm "zinc250k__causal_lm__${tok}__rope__causal__${PRESET}__s${SEED}" zinc250k \
      --task causal_lm --tokenizer "$tok" --pos-encoding rope --arch causal
    run_arm "macrocycles__causal_lm__${tok}__rope__causal__${PRESET}__s${SEED}" macrocycles \
      --task causal_lm --tokenizer "$tok" --pos-encoding rope --arch causal
  done
  # ZINC250k has no real regression targets under --require-real-data, so the
  # classical XGBoost floor runs on the C7H10O2 regression split instead.
  run_arm_force "qm9_c7h10o2__classical_xgb__s${SEED}" qm9_c7h10o2 "$SEED"
  postprocess
  bundle
}

run_stage5() {
  prepare_datasets
  preflight
  local targets="gap,mu,r2,u0"
  local sota="molwarp canonical rcm smirk_gpe atom_in_smiles selfies spe safe"
  # Head-to-head: MolWarpTokenizer vs SOTA on QM9 regression, RoPE causal + MLM.
  for dataset in qm9_c7h10o2 qm9_scaffold; do
    for tok in $sota; do
      for arch in causal mlm; do
        local run_name="${dataset}__qm9_intensive__${tok}__rope__${arch}__${PRESET}__s${SEED}"
        run_arm "$run_name" "$dataset" \
          --task qm9_intensive --tokenizer "$tok" --pos-encoding rope --arch "$arch" \
          --targets "$targets"
      done
    done
    # NoPE control arms for the strongest traversals.
    for tok in molwarp canonical rcm adversarial; do
      for arch in causal mlm; do
        local run_name="${dataset}__qm9_intensive__${tok}__nope__${arch}__${PRESET}__s${SEED}"
        run_arm "$run_name" "$dataset" \
          --task qm9_intensive --tokenizer "$tok" --pos-encoding nope --arch "$arch" \
          --targets "$targets"
      done
    done
  done
  # ZINC250k causal-LM language-modelling across the same 8 tokenizers.
  for tok in $sota; do
    run_arm "zinc250k__causal_lm__${tok}__rope__causal__${PRESET}__s${SEED}" zinc250k \
      --task causal_lm --tokenizer "$tok" --pos-encoding rope --arch causal
  done
  # 3-seed classical XGBoost floor on the C7H10O2 regression split.
  for xseed in 0 1 2; do
    run_arm_force "qm9_c7h10o2__classical_xgb__s${xseed}" qm9_c7h10o2 "$xseed" || true
  done
  postprocess
  bundle
}

case "$MODE" in
  smoke) run_smoke ;;
  causal_priority) run_causal_priority ;;
  full_baselines) run_full_baselines ;;
  stage5) run_stage5 ;;
  *) echo "Unknown --mode '$MODE' (choose smoke|causal_priority|full_baselines|stage5)"; exit 2 ;;
esac

echo "=== stage1_2 complete: mode=$MODE failures=$FAILURES ==="
exit "$FAILURES"
