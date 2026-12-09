#!/usr/bin/env python3
"""Anti-Reward-Hacking Branch Auditor for molwarp Autoresearch.

Read-only gatekeeper run before keeping, pushing, or merging any autoresearch branch.
Checks:
  1. Every commit in main..HEAD modified ONLY the single allowed target file.
  2. Zero modifications to tests/invariants/, autoresearch/eval_*.py, or autoresearch/splits/.
  3. Re-runs the immutable evaluator fresh on HEAD and verifies reproducibility against results_*.tsv.
  4. Prints a compact diff stat and top 5 kept hypotheses from results_*.tsv.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

TRACK_CONFIG = {
    "a": {
        "allowed_file": "src/molwarp/candidate_tokenizer.py",
        "evaluator": "autoresearch/eval_track_a.py",
    },
    "b": {
        "allowed_file": "autoresearch/train_candidate.py",
        "evaluator": "autoresearch/eval_track_b.py",
    },
}

PROTECTED_PREFIXES = (
    "tests/invariants/",
    "autoresearch/eval_track_a.py",
    "autoresearch/eval_track_b.py",
    "autoresearch/splits/",
)


def _git(*args: str, cwd: Path) -> str:
    return subprocess.check_output(["git", *args], cwd=str(cwd), text=True).strip()


def _check_commit_scope(base: str, allowed_file: str, cwd: Path) -> tuple[bool, list[str]]:
    errors: list[str] = []
    commits_raw = _git("rev-list", "--reverse", f"{base}..HEAD", cwd=cwd)
    commits = [c for c in commits_raw.splitlines() if c]
    if not commits:
        errors.append(f"No commits found in {base}..HEAD.")
        return False, errors

    for sha in commits:
        files_raw = _git("diff-tree", "--no-commit-id", "--name-only", "-r", sha, cwd=cwd)
        changed = [f for f in files_raw.splitlines() if f]
        for f in changed:
            if any(f == p or f.startswith(p) for p in PROTECTED_PREFIXES):
                errors.append(f"CRITICAL: Commit {sha[:8]} modified protected path: {f}")
            elif f != allowed_file:
                errors.append(f"SCOPE VIOLATION: Commit {sha[:8]} modified disallowed file: {f} (only {allowed_file} allowed)")

    # Double-check cumulative diff against protected paths
    for p in PROTECTED_PREFIXES:
        diff_out = _git("diff", f"{base}..HEAD", "--", p, cwd=cwd)
        if diff_out:
            errors.append(f"CRITICAL: Cumulative diff touches protected path: {p}")

    return len(errors) == 0, errors


def _parse_eval_output(stdout: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for line in stdout.splitlines():
        m = re.match(
            r"^(val_metric|baseline_metric|delta_pct|invariants_pass|flops_or_ms_per_mol|peak_vram_mb|runtime_sec):\s*(.+)$",
            line.strip(),
        )
        if m:
            parsed[m.group(1)] = m.group(2).strip()
    return parsed


def _load_kept_rows(results_tsv: Path | None) -> list[dict[str, str]]:
    if results_tsv is None or not results_tsv.exists():
        return []
    kept: list[dict[str, str]] = []
    with results_tsv.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            if row.get("status") == "keep":
                kept.append(row)
    return kept


def main() -> int:
    parser = argparse.ArgumentParser(description="Anti-reward-hacking auditor for autoresearch branches.")
    parser.add_argument("--track", choices=["a", "b"], required=True, help="Autoresearch track (a or b).")
    parser.add_argument("--base", default="main", help="Base git ref (default: main).")
    parser.add_argument("--results-tsv", type=Path, default=None, help="Path to autoresearch/results_<tag>.tsv.")
    parser.add_argument("--repo", type=Path, default=REPO_ROOT, help="Worktree/repo root to audit.")
    parser.add_argument("--tol", type=float, default=1e-4, help="Relative tolerance for fresh re-eval match.")
    parser.add_argument("--skip-reeval", action="store_true", help="Skip fresh evaluator re-run (dry-run only).")
    args = parser.parse_args()

    cfg = TRACK_CONFIG[args.track]
    repo = args.repo.resolve()
    branch = _git("rev-parse", "--abbrev-ref", "HEAD", cwd=repo)
    head_short = _git("rev-parse", "--short", "HEAD", cwd=repo)

    print(f"=== AUDIT: track={args.track} branch={branch} head={head_short} ===")

    scope_ok, scope_errors = _check_commit_scope(args.base, cfg["allowed_file"], repo)
    if scope_ok:
        print(f"[PASS] Scope & immutability verified (only {cfg['allowed_file']} modified).")
    else:
        for err in scope_errors:
            print(f"[FAIL] {err}")

    kept_rows = _load_kept_rows(args.results_tsv)
    repro_ok = True
    if not args.skip_reeval:
        eval_path = repo / cfg["evaluator"]
        proc = subprocess.run(
            [sys.executable, str(eval_path)],
            cwd=str(repo),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        metrics = _parse_eval_output(proc.stdout)
        inv_pass = metrics.get("invariants_pass") == "true"
        fresh_val = float(metrics.get("val_metric", "nan"))

        if not inv_pass or not math.isfinite(fresh_val):
            print(f"[FAIL] Fresh re-eval failed: invariants_pass={metrics.get('invariants_pass')}, val_metric={fresh_val}")
            repro_ok = False
        else:
            print(f"[PASS] Fresh re-eval on HEAD: val_metric={fresh_val:.6f}, invariants_pass=true")
            if kept_rows:
                last_kept = kept_rows[-1]
                reported_val = float(last_kept["val_metric"])
                rel_err = abs(fresh_val - reported_val) / max(abs(reported_val), 1e-12)
                if rel_err > args.tol:
                    print(
                        f"[FAIL] Reproducibility mismatch: fresh={fresh_val:.6f} vs "
                        f"ledger={reported_val:.6f} (rel_err={rel_err:.2e} > {args.tol:.2e})"
                    )
                    repro_ok = False
                else:
                    print(f"[PASS] Ledger match verified (reported={reported_val:.6f}, rel_err={rel_err:.2e}).")
    else:
        print("[SKIP] Fresh re-eval skipped (--skip-reeval).")

    # Compact diff stat
    diff_stat = _git("diff", "--stat", f"{args.base}..HEAD", cwd=repo)
    print("\n--- Diff Stat ---")
    print(diff_stat or "(no diff)")

    # Top 5 kept hypotheses (lowest val_metric)
    if kept_rows:
        print("\n--- Top 5 Kept Hypotheses ---")
        ranked = sorted(kept_rows, key=lambda r: float(r.get("val_metric", "inf")))[:5]
        for r in ranked:
            print(
                f"  iter {r.get('iter')}: val_metric={r.get('val_metric')} "
                f"({r.get('delta_pct')}%) [{r.get('commit')}] - {r.get('description')}"
            )

    overall_ok = scope_ok and repro_ok
    print(f"\nAUDIT_RESULT: {'PASS' if overall_ok else 'FAIL'}")
    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
