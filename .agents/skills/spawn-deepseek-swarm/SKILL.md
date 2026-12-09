---
name: spawn-deepseek-swarm
description: Spawn, monitor, steer, review, and push parallel OpenCode (DeepSeek) workers inside isolated git worktrees using herdr-core (hc). Use for all implementation work in src/ and experiments/.
---

# Parallel DeepSeek Swarm Protocol (`herdr-core` / `hc`)

## First Step
Run `hc --skill` once if you need the full live `hc` CLI reference. Your own orchestrator terminal ID is in `$HC_TERMINAL_ID` (fallback name: `lead`).

## 1. Spawn N Parallel Workers in Isolated Git Worktrees
Ensure `docs/MATH_SPEC.md` and `tests/invariants/` are committed on `main` first. Launch all independent workers back-to-back in a single shell call so they run concurrently and appear live in Herdr Android:

```bash
spawn_worker() {
  local NAME="$1"
  local TASK="$2"
  local BRANCH="worker/${USER}/${NAME}"
  local WT_DIR="../molwarp-wt-${NAME}"

  # Clean up stale worktree directory or branch only if explicitly requested; otherwise fail fast
  git worktree add "$WT_DIR" -b "$BRANCH" main
  hc run --bg --name "${NAME}" --cwd "$WT_DIR" opencode --prompt \
    "${TASK} Follow AGENTS.md strictly. Do NOT touch tests/invariants/. When finished or blocked, run: hc send ${HC_TERMINAL_ID:-lead} \"REPORT ${NAME}: <STATUS + commit pass/fail pytest sha>\""
}
```

## 2. Monitor, Wait, and Steer (Never Use `sleep` Loops)
- List all active terminals and states: `hc ls`
- Inspect a single worker's state (`working` / `done` / `idle` / `blocked`): `hc get <name>`
- Wait for all spawned child workers to finish: `hc wait --children all`
- Read recent output without bloating context: `hc read <name> --lines 40`
- Steer a running worker mid-task or send PR review feedback:
  `hc send <name> "Fix edge case X per MATH_SPEC.md and re-run pytest."`
- Confirm a blocked prompt if needed: `hc keys <name> enter`

## 3. Zero-Trust Review, Push-for-Merge, and Cleanup Gate
Before pushing `worker/${USER}/${NAME}`:
1. Confirm `git diff main..worker/${USER}/${NAME} -- tests/invariants/` is strictly EMPTY.
2. Audit `git diff --stat` and targeted `src/` / `experiments/` hunks against `docs/MATH_SPEC.md` for silent ML/chemoinformatics bugs (RDKit stereo/atom-index errors, split leakage, iso-epoch vs. iso-FLOPs bugs).
3. Confirm `pytest` passed inside `../molwarp-wt-${NAME}`.
4. If anything fails, steer the worker with `hc send <name> ...` — do NOT fix `src/` code yourself.
5. Push the verified branch: `git push -u origin "worker/${USER}/${NAME}"` and report it to the user as **READY TO MERGE**.
6. Once merged or discarded, clean up cleanly:
   ```bash
   hc kill <name> && hc rm <name>
   git worktree remove "../molwarp-wt-${NAME}"
   ```
