# Overnight Colab CLI Execution Prompt (`molwarp` One-Shot Run)

Copy and paste the prompt block below into an autonomous agent (e.g., Gemini Neon / Claude) running in **WSL with Colab CLI** attached to a Google AI Pro / Colab GPU runtime.

---

```text
TASK: Run the pre-registered `molwarp` one-shot GPU training matrix on Google Colab via Colab CLI in WSL, keeping it running cleanly to completion with zero data loss and zero protocol violations.

REPO: https://github.com/1ens0r/molwarp.git (branch: main)
If the repo is private or `git clone` / Colab CLI auth fails, STOP and report the error. Do NOT invent credentials or bypass login/CAPTCHA/2FA prompts.

READ FIRST (in the cloned repo):
- HANDOFF.md (Section 2)
- docs/PROTOCOL.md
- docs/PRERUN_PLAN.md
- experiments/manifest.json
- scripts/colab_oneshot.py
Follow them verbatim. Do NOT write custom training loops or modify existing training code.

HARD RULES (NON-NEGOTIABLE)
1. NEVER run `--mode locked_test_final` (Cell 6). `data/locked_test/` is strictly single-shot and reserved for the human after final tagging.
2. NEVER edit `src/molwarp/measure.py`, `src/molwarp/tokenizer.py`, `formal/`, `tests/invariants/`, `data/locked_test/`, `experiments/manifest.json`, or any frozen hyperparameters.
3. NEVER push to GitHub and NEVER delete any checkpoints or `DONE.json` files in the output directory.
4. Execute ONLY the equivalent of Cells 1 -> 2 -> 3 -> 4 -> 5 in order. Run Step 5 only after Step 4 completes.
5. Do NOT ask questions overnight: make the safest compliant choice per these rules, log every decision in a local plain-text log (`~/molwarp_colab_run.log`), and continue.

STEP 1: GPU & COMPUTE-UNIT SELECTION
Check the attached Colab GPU (`nvidia-smi` / `torch.cuda.get_device_name(0)`) and pick the mode/budget below (note: Google AI Pro includes ~100 compute units/month; A100 burns ~11-13 CU/h, L4 ~4-5 CU/h, T4 ~1.5-2 CU/h):
- L4 (`24 GB`, best CU-to-completion ratio for 100 CU):
  - Full matrix: `RUN_MODE=full` (410 runs, ~17.5 h across 2 resumed sessions, ~70-85 CU), `BUDGET_HOURS=22.0`.
  - Single-night fast subset (if user wants finish tonight): `RUN_MODE=fallback_t4` (135 priority runs, ~4-5 h, ~20 CU), `BUDGET_HOURS=8.0`.
- A100 (`40 GB+`, fastest wall-clock):
  - `RUN_MODE=full` (410 runs, ~8.7-11 h, ~95-130 CU), `BUDGET_HOURS=13.0`.
  - Note: if A100 compute units run low mid-run, reconnect to L4 or T4 and resume the EXACT SAME `OUT_DIR` (`scripts/colab_oneshot.py` automatically switches `bf16 -> fp16` on T4 and resumes seamlessly).
- T4 (`16 GB`):
  - `RUN_MODE=fallback_t4` (135 priority runs, ~7.8-10 h, ~12-16 CU), `BUDGET_HOURS=12.0`.

Default preference if multiple GPUs are selectable on a 100-CU Google AI Pro account: A100 -> L4 -> T4, falling back seamlessly to L4/T4 on the same `OUT_DIR` if A100 quota runs out.

STEP 2: PERSISTENT STORAGE VERIFICATION (CRITICAL FOR COLAB CLI)
Before training, verify where `OUT_DIR` is stored so a Colab VM disconnect NEVER wipes checkpoints:
- Option A (Google Drive mounted on Colab runtime): test mounting `/content/drive` (`drive.mount('/content/drive')`) and use `OUT_DIR=/content/drive/MyDrive/molwarp_oneshot_v3`. Confirm read/write persistence with a small touch file.
- Option B (if `drive.mount` hangs or fails in headless Colab CLI): use `OUT_DIR=/content/molwarp_oneshot_v3` on the remote Colab VM AND set up an automatic background sync every 15 minutes pulling `OUT_DIR` back to local WSL disk (`~/molwarp_oneshot_v3_backup/`). On any disconnect/VM reset, push `~/molwarp_oneshot_v3_backup/` back into `OUT_DIR` BEFORE resuming Step 4.
- NEVER run Step 4 saving solely to ephemeral `/content` without either mounted Google Drive or verified periodic WSL disk backup.

STEP 3: ENVIRONMENT & HASH-VERIFIED DATA SETUP (CELL 2)
On the Colab GPU runtime, run:
```bash
rm -rf /content/molwarp && git clone https://github.com/1ens0r/molwarp.git /content/molwarp
cd /content/molwarp && git checkout main && git rev-parse HEAD
pip -q install rdkit selfies pandas pyarrow scipy scikit-learn xgboost matplotlib
pip -q install fcd_torch || echo "fcd_torch optional; FCD will be logged as null if unavailable"
python3 experiments/download_datasets.py
python3 experiments/download_datasets.py --verify-only
python3 experiments/prepare_moleculenet.py --tier 1
python3 experiments/preflight_check.py
```
All dataset verification and preflight checks MUST pass. If a package version issue occurs, fix ONLY pip dependencies in the runtime environment and rerun. Do NOT edit repo code.

STEP 4: GATE 3 SMOKE TEST (CELL 3 — MANDATORY BEFORE TRAINING)
Run the deduplicated 10-step/arm smoke test:
```bash
SMOKE_FLAG=""
if [ "$RUN_MODE" = "fallback_t4" ]; then SMOKE_FLAG="--fallback-only"; fi
python3 scripts/colab_oneshot.py \
  --manifest experiments/manifest.json \
  --out-dir "$OUT_DIR" \
  --mode smoke \
  --smoke-steps 10 \
  --budget-hours "$BUDGET_HOURS" $SMOKE_FLAG
```
- Confirm exit code `0` and inspect `GATE3_SMOKE_SUMMARY.json` (`gate3_verdict == "PASS"`, `failed == 0`).
- Remember that `projected_total_gpu_hours` extrapolates training steps only and does NOT include `60 x 10k` MOSES generation/eval (~1-2 h in `full`, ~0.5-1 h in `fallback_t4`). Ensure at least 2 hours of headroom under your available GPU budget.
- If Gate 3 exits with code `2` (any arm failed or projected hours exceed `BUDGET_HOURS`), DO NOT start Step 5. Either switch to `RUN_MODE=fallback_t4` (with `SMOKE_FLAG="--fallback-only"`), rerun Gate 3, and log the switch, OR stop and report the exact failure.

STEP 5: THE LONG RUN (CELL 4 — IDEMPOTENT RESUME)
Run:
```bash
python3 scripts/colab_oneshot.py \
  --manifest experiments/manifest.json \
  --out-dir "$OUT_DIR" \
  --mode "$RUN_MODE" \
  --checkpoint-interval 250
```
- Keep the WSL machine awake and monitor progress every 5-10 minutes.
- Every 30 minutes, append a status line to `~/molwarp_colab_run.log`:
  - Timestamp
  - Exact count of `DONE.json` files inside `OUT_DIR` (`find "$OUT_DIR" -name "DONE.json" | wc -l`) out of `410` (`full`) or `135` (`fallback_t4`) — NOTE: exact filename is `DONE.json`, NOT `*.DONE.json`, and do NOT count `SMOKE_DONE.json`
  - Count of `FAILED.json` files (`find "$OUT_DIR" -name "FAILED.json" | wc -l`)
  - Current `run_id` from stdout and any error/warning lines.
- Disconnect / VM reset recovery (up to 10 retries):
  1. Reconnect to a Colab GPU runtime (A100 -> L4 -> T4; switching GPU tier mid-run is safe).
  2. Re-verify persistent storage (Step 2; if using Option B, restore `~/molwarp_oneshot_v3_backup/` to `OUT_DIR`).
  3. If `/content/molwarp` was wiped, rerun Step 3 (setup + data).
  4. Skip Step 4 (smoke test already passed) and rerun Step 5 with the SAME `OUT_DIR` and `RUN_MODE`. Completed runs are automatically skipped and mid-run checkpoints resume from `checkpoint_latest.pt`. Never delete `OUT_DIR`.

STEP 6: TABLES & FINAL REPORT (CELL 5 — DO NOT RUN CELL 6)
Only after Step 5 finishes:
```bash
python3 scripts/generate_paper_tables.py --colab-dir "$OUT_DIR"
cp -r experiments/results/paper_tables_v3 "$OUT_DIR/paper_tables_v3"
```
(If using Option B, run one final sync of `OUT_DIR` back to `~/molwarp_oneshot_v3_backup/`.)

STOP here. Do NOT run `--mode locked_test_final`.
Write a final summary in `~/molwarp_colab_run.log` and in your closing message reporting:
- GPU(s) used, `RUN_MODE`, git commit hash, and persistent `OUT_DIR` path
- Completed `DONE.json` count, skipped count, failed `FAILED.json` count (with error reasons if any)
- Total wall time and number of reconnects/restarts
- Confirmation that `data/locked_test/` was NOT touched and Cell 6 was NOT run.
```
