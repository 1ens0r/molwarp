---
name: run-autoresearch
description: Run Karpathy-style autonomous hypothesis-edit-eval-keep/revert optimization loops for molwarp. Supports Mode 1 (direct Gemini 4 Neon /goal Track A CPU tokenizer search) and Mode 2 (parallel herdr-core (hc) OpenCode DeepSeek worker swarms for Track A/B multi-hypothesis and fixed-budget GPU search).
---

# Run Autoresearch (`molwarp`)

Use this skill to execute disciplined, falsification-first autonomous optimization loops against frozen baselines and immutable evaluators.

---

## Mode 1 — Direct Neon `/goal` Loop (Track A: CPU Tokenizer & Linearization Search)

**Budget & Effort:** Run at `/effort medium` during the loop (use `/effort high` only between batches to design new hypothesis families). Check `/usage` before starting a batch. Default cap: `MAX_ITERS=12`.

### 1. Initialize Branch & Untracked Ledger
Create an isolated branch from `main` and initialize the untracked TSV ledger (protected by `.gitignore` from `git reset --hard`):

```bash
TAG="rcm-v1"
git checkout -b "autoresearch/${USER}/${TAG}" main

printf "iter\tcommit\tval_metric\tdelta_pct\tinvariants\tcost\tstatus\tdescription\n" \
  > "autoresearch/results_${TAG}.tsv"

timeout 600 python3 autoresearch/eval_track_a.py \
  --init-baseline --results-tsv "autoresearch/results_${TAG}.tsv" \
  > autoresearch/run.log 2>&1

grep -E "^(val_metric|baseline_metric|delta_pct|invariants_pass|flops_or_ms_per_mol|peak_vram_mb|runtime_sec):" autoresearch/run.log
```

### 2. Strict Low-Quota Iteration Loop (`iter = 1 .. MAX_ITERS`)
1. **Hypothesize:** Read ONLY `autoresearch/results_${TAG}.tsv` and the last kept diff (`git show --stat HEAD` / targeted hunks). Form **ONE** falsifiable hypothesis.
2. **Edit & Scope-Check:** Modify ONLY `src/molwarp/candidate_tokenizer.py`. Confirm single-file scope before committing:
   ```bash
   git diff --name-only
   git commit -am "exp ${ITER}: <concise hypothesis>"
   ```
3. **Evaluate Quietly:**
   ```bash
   timeout 600 python3 autoresearch/eval_track_a.py > autoresearch/run.log 2>&1
   ```
4. **Grep-Only Inspection (NEVER dump full logs):**
   ```bash
   grep -E "^(val_metric|baseline_metric|delta_pct|invariants_pass|flops_or_ms_per_mol|peak_vram_mb|runtime_sec):" autoresearch/run.log
   ```
   On crash or timeout, inspect at most `tail -n 40 autoresearch/run.log`.
5. **Keep or Revert:**
   - **KEEP** iff `invariants_pass: true`, throughput `< 2.0 ms/mol`, AND (`val_metric` strictly improved by `>= 0.2%`, OR equal `val_metric` with simpler/shorter code). Append row with `status=keep`.
   - **DISCARD / CRASH / TIMEOUT** otherwise: append row to `autoresearch/results_${TAG}.tsv` with `status=discard|crash|timeout`, then immediately revert:
     ```bash
     git reset --hard HEAD~1
     ```
6. **Stop & Audit at `MAX_ITERS`:**
   ```bash
   python3 autoresearch/audit_branch.py --track a --results-tsv "autoresearch/results_${TAG}.tsv"
   ```
   Report a **<=10-line summary** to the user: best commit vs. baseline, top 3 winning ideas, top 3 dead ends.

---

## Mode 2 — Parallel `herdr-core` (`hc`) DeepSeek Autoresearch Swarm (Track B / Multi-Hypothesis Search)

Use `hc` to spawn `K` independent OpenCode (DeepSeek) workers in isolated git worktrees, assigning each worker a distinct hypothesis family for `MAX_ITERS=20`.

### 1. Spawn Parallel Hypothesis Workers
```bash
# Example: 3 distinct hypothesis families in parallel
for SPEC in \
  "auto-rcm:Track A — RCM & bandwidth-minimized graph orderings:autoresearch/program_track_a.md" \
  "auto-spectral:Track A — Spectral Fiedler & tree-decomposition orderings:autoresearch/program_track_a.md" \
  "auto-frag:Track A — Fragment-boundary & ring-closure attachment encoding:autoresearch/program_track_a.md"; do
  IFS=":" read -r NAME HYPOTHESIS PROGRAM <<< "${SPEC}"
  WT_DIR="../molwarp-wt-${NAME}"
  git worktree add "$WT_DIR" -b "worker/${USER}/${NAME}" main
  hc run --bg --name "${NAME}" --cwd "$WT_DIR" opencode --prompt \
    "Read ${PROGRAM} and AGENTS.md. Run MAX_ITERS=20 autoresearch iterations exploring: ${HYPOTHESIS}. Log to autoresearch/results_${NAME}.tsv. Edit ONLY the single allowed target file, run eval quietly to autoresearch/run.log, revert non-improving commits with git reset --hard HEAD~1, and end with the 6-line handoff block. Report with: hc send ${HC_TERMINAL_ID:-lead} \"REPORT ${NAME}: <STATUS + best commit + val_metric>\""
done
```
*(For Track B fixed-budget 5-min GPU model search, point workers at `autoresearch/program_track_b.md` and `autoresearch/eval_track_b.py`.)*

### 2. Wait Idle & Audit Settled Worktrees
Keep the orchestrator idle while workers grind (`hc ls` / `hc get "${NAME}"` / `hc wait --children all`). Once settled:
1. Run the anti-reward-hacking auditor on each worker's worktree:
   ```bash
   python3 autoresearch/audit_branch.py \
     --track a \
     --repo "<worktree-path>" \
     --results-tsv "<worktree-path>/autoresearch/results_${NAME}.tsv"
   ```
2. Audit `git log -p main..worker/${USER}/${NAME}` of kept commits for reward hacking, RDKit edge-case shortcuts, stereochemistry drops, or leakage.
3. Push **only** verified winning branches (`git push -u origin "worker/${USER}/${NAME}"`) and synthesize the next wave of hypotheses.
