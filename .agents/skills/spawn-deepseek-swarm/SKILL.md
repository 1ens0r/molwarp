---
name: spawn-deepseek-swarm
description: Spawn, monitor, steer, review, and push parallel OpenCode (DeepSeek) workers in isolated Herdr git worktrees. Use for all implementation work in src/ and experiments/.
---

# Spawn DeepSeek Swarm (`herdr`)

Use this skill to delegate implementation work in `src/` and `experiments/` to parallel OpenCode (DeepSeek) workers running in isolated Herdr git worktrees.

You may spawn as many parallel workers back-to-back as needed for independent modules.

## 1. Spawn a Worker

Set `NAME` to a short, descriptive identifier for the module or task (e.g., `warp-kernel`), and create an isolated worktree, start an `opencode` agent in its pane, and send its initial prompt:

```bash
NAME="worker-name"

PANE_ID=$(herdr worktree create \
  --branch "worker/${USER}/${NAME}" \
  --label "${NAME}" \
  --no-focus | jq -r '.root_pane.pane_id')

herdr agent start "${NAME}" --kind opencode --pane "${PANE_ID}"

herdr agent prompt "${NAME}" "<clear task specification, target files in src/ or experiments/, and acceptance criteria (including pytest)>"
```

Repeat these commands back-to-back with distinct `NAME` values to launch multiple independent workers in parallel.

## 2. Monitor Workers

Check active workers, wait for completion, or inspect recent output:

```bash
herdr agent list
herdr agent wait "${NAME}"
herdr agent read "${NAME}" --source recent-unwrapped --lines 40
```

## 3. Steer a Worker

Send follow-up instructions or course corrections to a running or waiting worker:

```bash
herdr agent prompt "${NAME}" "<follow-up instruction or fix>"
```

## 4. Review-Then-Push-for-Merge Gate

Before pushing any worker branch, run all four checks in order:

1. **Protect invariant tests:** Confirm no files under `tests/invariants/` were modified on the worker branch:
   ```bash
   git diff main..worker/${USER}/${NAME} -- tests/invariants/
   ```
   This output must be empty.

2. **Inspect changes:** Review `git diff --stat` and targeted hunks in `src/` and `experiments/`:
   ```bash
   git diff --stat main..worker/${USER}/${NAME}
   git diff main..worker/${USER}/${NAME} -- src/ experiments/
   ```

3. **Verify tests:** Confirm `pytest` passed inside the worker's worktree.

4. **Push verified branch:** Push the branch to `origin` and report a concise ready-to-merge branch/PR summary to the user (never force-push `main`):
   ```bash
   git push -u origin "worker/${USER}/${NAME}"
   ```

5. **Update `README.md` Progress Board:** After each completed wave of worker reviews, update the `## Project Progress` section in `README.md` (Done / In Progress / To Do in plain language), then commit and push `README.md` to `origin`.
