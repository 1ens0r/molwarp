# `molwarp` Engineering & Worker Contract

## Shared Non-Negotiable Scientific Invariants
1. **Frozen Invariants:** Workers MUST NEVER create, edit, weaken, skip, or xfail any file inside `tests/invariants/`.
2. **100% Bijective Losslessness:** Every custom tokenizer/linearizer must satisfy `InChIKey(decode(encode(mol))) == InChIKey(mol)` while preserving stereochemistry (`@`/`@@`, `/`/`\`), formal charges, isotopes, and aromaticity.
3. **Zero Leakage:** Never use random train/val/test splits for molecular datasets unless explicitly specified for standard QM9 comparisons. Deduplicate by canonical SMILES prior to Bemis-Murcko scaffold or Butina cluster splitting.
4. **Iso-FLOPs Accounting:** Every training/evaluation script must log exact tokens processed, sequence lengths, parameter counts, and FLOPs—never compare tokenizers by epoch count alone.

## OpenCode Worker Execution Protocol (DeepSeek Workers Only)
*Note: Orchestrator agents (`agy` / `GEMINI.md`) follow `GEMINI.md` and delegate implementation to workers.*

1. **Stay Strictly In-Scope:** Modify ONLY the files explicitly assigned in your prompt, strictly following `docs/MATH_SPEC.md`. Do not refactor unrelated modules.
2. **Self-Verify Before Stopping:** Run the assigned `pytest` commands inside your worktree and fix every failure yourself before reporting done.
3. **Commit Cleanly:** Stage and commit your work on your current `worker/...` branch with a clear commit message. Do NOT merge into `main` and do NOT push to remote (the orchestrator reviews and pushes).
4. **Mandatory Compact Handoff (Max 6 Lines):** End your final response with this exact block so the orchestrator can review efficiently:
   ```text
   STATUS: PASS | BLOCKED
   BRANCH: <current branch>
   FILES: <comma-separated changed files>
   PYTEST: <exact command> -> <X Y failed passed,>
   EDGE_CASES: <1-line note on tricky RDKit/math edge cases or "None">
   ```

## Autoresearch Worker Rules
When dispatched on an autoresearch task (`autoresearch/program_track_a.md` or `autoresearch/program_track_b.md`):
1. **Single-File Edit Limit:** Modify ONLY the single target file specified by the program (`src/molwarp/candidate_tokenizer.py` for Track A, `autoresearch/train_candidate.py` for Track B). NEVER touch `tests/invariants/`, `autoresearch/eval_*.py`, or `autoresearch/splits/`.
2. **Quiet Evaluation & Grep-Only Inspection:** Always redirect evaluator output to `> autoresearch/run.log 2>&1` and inspect only the structured metric lines via `grep` (or at most `tail -n 40 autoresearch/run.log` on crash).
3. **Mandatory Revert on Non-Improvement:** Log every iteration to the untracked `autoresearch/results_<tag>.tsv` ledger; if `invariants_pass` is `false`, the run crashes/times out, or the metric fails to improve under the simplicity criterion, immediately run `git reset --hard HEAD~1`.
4. **Compact Handoff:** Stop at `MAX_ITERS` and end with the mandatory 6-line handoff block above (reporting best commit and `val_metric` in `EDGE_CASES` or `PYTEST`).

