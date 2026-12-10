# `docs/` — Ground-Truth Literature & Mathematical Specification

Read-only reference specifications governing all code, metrics, and experiments in `molwarp`.

## Contents
- `MATH_SPEC.md` — Formal definitions of atom-to-token alignment, 2D topological distortion (`norm_edge_span`, `norm_bandwidth`, `ring_closure_stretch`, `norm_cutwidth`, `spearman_2d`), 3D Boltzmann-averaged conformational distortion (`boltzmann_3d_distortion`), Track A composite objective, bijection contracts, and iso-FLOPs accounting.
- `literature/spatial_distortion_ground_truth.md` — Verified 1988–December 2026 literature synthesis, novelty collision audit, benchmark/split rules, expected signal map, and Hostile Reviewer 2 red-team rebuttals.
- [commit_history_review.md](commit_history_review.md) — Independent engineering-history audit of first-parent `main` (snapshot `1b4bb4f`..`264bb1a`), with a snapshot banner and later-main reconciliation.

## For LLM Agents
Always read `docs/MATH_SPEC.md` before modifying or evaluating any tokenizer, metric, or training script. Never alter `docs/MATH_SPEC.md` unless acting as the Principal Investigator / Orchestrator.
