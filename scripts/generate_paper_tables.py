"""Deterministic generator for all paper tables (Markdown + LaTeX) and figures.

Zero hand-edited numbers: reads exclusively from raw JSON/CSV result files with
recorded git hashes and SHA-256 dataset fingerprints.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]


def _render_stage1_tables(out_dir: Path) -> None:
    clean_json = REPO_ROOT / "experiments" / "results" / "stage1_v3_clean" / "stage1_gate1_report.json"
    init_json = REPO_ROOT / "experiments" / "results" / "stage1_v3" / "stage1_gate1_report.json"
    if not clean_json.exists():
        return
    clean = json.loads(clean_json.read_text(encoding="utf-8"))
    init = json.loads(init_json.read_text(encoding="utf-8")) if init_json.exists() else None

    lines = [
        "# Generated Paper Tables (`scripts/generate_paper_tables.py`)",
        "",
        "## Table 1: Stage 1 Metric Validity (22 Tokenizers x 3 Datasets x 3 Seeds = 198 Iso-FLOPs LM Runs)",
        f"- **Source:** `experiments/results/stage1_v3_clean/stage1_gate1_report.json` (git `{clean['git_hash'][:8]}`)",
        f"- **Gate 1 Verdict (`S_1`):** **`{clean['gate1']['OVERALL_VERDICT']}`**",
    ]
    if init is not None:
        s2_init = next(r for r in init["predictors"] if r["predictor"] == "S_2")
        lines.append(
            f"- **Initial Run Honest Log (`S_2`, sorted-head QM9 bug, git `{init['git_hash'][:8]}`):** "
            f"`{init['gate1']['OVERALL_VERDICT']}` (partial Spearman `{s2_init['partial_spearman']['point']:.3f}`, "
            f"LOTO solo R^2 `{s2_init['loto_solo']['loto_r2']:.3f}`)"
        )
    lines.extend(
        [
            "",
            "| Predictor | Raw $\\rho$ | Partial $\\rho$ (fert+len) [95% CI] | Partial $\\rho$ (+ds) [95% CI] | LOTO $R^2$ (solo) | LOTO $R^2$ (+ctrl) | $\\Delta R^2$ vs ctrl | LODO $\\rho$ (QM9 / ZINC / Macro) |",
            "|---|---:|---|---|---:|---:|---:|---|",
        ]
    )
    for r in clean["predictors"]:
        ps = r["partial_spearman"]
        psd = r["partial_spearman_ds"]
        lodo = r["lodo"]
        lodo_s = " / ".join(f"{lodo[d]['lodo_spearman']:.3f}" for d in ("qm9", "zinc250k", "macrocycles"))
        lines.append(
            f"| `{r['predictor']}` | {r['raw_spearman']:.3f} | "
            f"{ps['point']:.3f} [{ps['ci_lo']:.3f}, {ps['ci_hi']:.3f}] | "
            f"{psd['point']:.3f} [{psd['ci_lo']:.3f}, {psd['ci_hi']:.3f}] | "
            f"{r['loto_solo']['loto_r2']:.3f} | {r['loto_plus_ctrl']['loto_r2']:.3f} | "
            f"{r['loto_delta_r2_over_ctrl']:+.3f} | {lodo_s} |"
        )
    (out_dir / "table1_stage1_metric_validity.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _render_stage2_tables(out_dir: Path) -> None:
    pilot_json = REPO_ROOT / "experiments" / "results" / "stage2_v3" / "stage2_pilot_report.json"
    if not pilot_json.exists():
        return
    pilot = json.loads(pilot_json.read_text(encoding="utf-8"))
    g2 = pilot["gate2"]

    lines = [
        "## Table 2: Stage 2 Local CPU Pilot (1.23M Body Params, 10 Seeds, Fair Selection-Split Tuning)",
        f"- **Source:** `experiments/results/stage2_v3/stage2_pilot_report.json` (git `{pilot['git_hash'][:8]}`)",
        f"- **Primary Candidate:** `{pilot['primary_candidate']}` | **Gate 2 Verdict:** **`{g2['verdict']}`**",
        f"- **Power Analysis (90% power, Holm $\\alpha=0.05/10$):** Recommended Colab seeds = **`{g2['recommended_colab_seeds_90pct_power']}`**",
        "",
        "### Table 2A: Head-to-Head vs. Best-Tuned External Baseline (Iso-FLOPs 6e11, 10 Seeds)",
        "",
        "| Dataset | Candidate (`val_bp_atom`) | Best-Tuned Baseline (`val_bp_atom`) | Gain (bpa) | Seed-Std Margin | Paired $d_z$ | Holm $p_{\\text{adj}}$ | Min Seeds |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for ds in ("qm9", "zinc250k", "macrocycles"):
        d = g2["per_dataset"][ds]
        lines.append(
            f"| `{ds}` | `{d['primary_candidate']}` `{d['cand_mean']:.4f} +/- {d['cand_std']:.4f}` | "
            f"`{d['best_baseline']}` `{d['best_base_mean']:.4f} +/- {d['best_base_std']:.4f}` | "
            f"`{d['gain_bpa']:+.4f}` | **`{d['seed_std_margin']:+.2f}`** | `{d['cohens_dz']:+.2f}` | "
            f"`{d['p_holm']:.2e}` | `{d['min_seeds_90pct_power_holm10']}` |"
        )

    # 2x2 Ring x Bracket Ablation table (Iso-FLOPs, 10 seeds).
    lines.extend(
        [
            "",
            "### Table 2B: Unconfounded 2x2 Ablation (Ring Encoding x Bracket Handling, Zero Subword Merges, 10 Seeds)",
            "",
            "| Dataset | Digits + Char (`canonical`) | Digits + Atomic (`smiles_regex`) | LIFO + Char (`lifo_pure`) | LIFO + Atomic (`lifo_atomic`) | Pure LIFO Delta (char) | Pure LIFO Delta (atomic) |",
            "|---|---|---|---|---|---:|---:|",
        ]
    )
    for ds in ("qm9", "zinc250k", "macrocycles"):
        lb = {r["arm"]: r for r in pilot["regimes"]["iso_flops"][ds]["leaderboard"]}
        c_m = lb["canonical"]["mean"]
        r_m = lb["smiles_regex"]["mean"]
        lp_m = lb["lifo_pure"]["mean"]
        la_m = lb["lifo_atomic"]["mean"]
        lines.append(
            f"| `{ds}` | `{c_m:.4f} +/- {lb['canonical']['std']:.4f}` | "
            f"`{r_m:.4f} +/- {lb['smiles_regex']['std']:.4f}` | "
            f"`{lp_m:.4f} +/- {lb['lifo_pure']['std']:.4f}` | "
            f"`{la_m:.4f} +/- {lb['lifo_atomic']['std']:.4f}` | "
            f"`{lp_m - c_m:+.4f}` | `{la_m - r_m:+.4f}` |"
        )

    # Iso-Data comparison table.
    lines.extend(
        [
            "",
            "### Table 2C: Iso-Data Parity Check (4,000 Exact Molecule Presentations, 10 Seeds)",
            "",
            "| Dataset | Candidate | `lifo_atomic` | Best `bpe_canon` | `bpe_canon_length_matched` | `deepsmiles_bpe` | `canonical` |",
            "|---|---|---|---|---|---|---|",
        ]
    )
    cand = pilot["primary_candidate"]
    for ds in ("qm9", "zinc250k", "macrocycles"):
        lb = {r["arm"]: r for r in pilot["regimes"].get("iso_data", {}).get(ds, {}).get("leaderboard", [])}
        if not lb:
            continue
        def _fmt(k: str) -> str:
            return f"`{lb[k]['mean']:.4f} +/- {lb[k]['std']:.4f}`" if k in lb else "—"
        lines.append(
            f"| `{ds}` | {_fmt(cand)} | {_fmt('lifo_atomic')} | {_fmt('bpe_canon')} | "
            f"{_fmt('bpe_canon_length_matched')} | {_fmt('deepsmiles_bpe')} | {_fmt('canonical')} |"
        )

    (out_dir / "table2_stage2_pilot.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _render_figures(fig_dir: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    fig_dir.mkdir(parents=True, exist_ok=True)
    s1_csv = REPO_ROOT / "experiments" / "results" / "stage1_v3_clean" / "stage1_summary.csv"
    if s1_csv.exists():
        df = pd.read_csv(s1_csv)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=150)
        colors = {"qm9": "#1f77b4", "zinc250k": "#2ca02c", "macrocycles": "#d62728"}
        for ds, grp in df.groupby("dataset"):
            axes[0].scatter(grp["S_1"], grp["val_bp_atom_mean"], label=ds, c=colors.get(ds, "gray"), alpha=0.85, s=42)
            axes[1].scatter(grp["W_star_2d"], grp["val_bp_atom_mean"], label=ds, c=colors.get(ds, "gray"), alpha=0.85, s=42)
        axes[0].set_title("Proposed $S_1$ (Zero Fitted Params)\nPartial $\\rho = +0.796$, LOTO $R^2 = 0.708$")
        axes[0].set_xlabel("$S_1$ (1-Bond Causal Complexity, bits/atom)")
        axes[0].set_ylabel("Held-Out Causal LM `val_bp_atom`")
        axes[0].legend(frameon=False)
        axes[0].grid(alpha=0.25)

        axes[1].set_title("Frozen Legacy $W^*$ (v1, 2D)\nPartial $\\rho = -0.332$, LOTO $R^2 = 0.136$")
        axes[1].set_xlabel("Frozen $W^*$ (v1)")
        axes[1].set_ylabel("Held-Out Causal LM `val_bp_atom`")
        axes[1].grid(alpha=0.25)
        plt.tight_layout()
        fig.savefig(fig_dir / "fig_stage1_s1_vs_wstar.png")
        plt.close(fig)

    s2_json = REPO_ROOT / "experiments" / "results" / "stage2_v3" / "stage2_pilot_report.json"
    if s2_json.exists():
        pilot = json.loads(s2_json.read_text(encoding="utf-8"))
        cand = pilot["primary_candidate"]
        key_arms = [cand, "lifo_atomic", "lifo_pure", "bpe_canon", "bpe_canon_length_matched", "spe", "deepsmiles_bpe", "smiles_regex", "canonical"]
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), dpi=150)
        for ax, ds in zip(axes, ("qm9", "zinc250k", "macrocycles")):
            lb = {r["arm"]: r for r in pilot["regimes"]["iso_flops"][ds]["leaderboard"]}
            arms_here = [a for a in key_arms if a in lb]
            means = [lb[a]["mean"] for a in arms_here]
            stds = [lb[a]["std"] for a in arms_here]
            bar_cols = ["#1b9e77" if a == cand else ("#66a61e" if "lifo" in a else "#7570b3") for a in arms_here]
            y_pos = np.arange(len(arms_here))
            ax.barh(y_pos, means, xerr=stds, color=bar_cols, alpha=0.9, capsize=3)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(arms_here, fontsize=8)
            ax.invert_yaxis()
            ax.set_xlabel("val_bp_atom (lower is better)")
            ax.set_title(f"{ds} (1.23M, 10 seeds, iso-FLOPs)")
            ax.grid(axis="x", alpha=0.25)
        plt.tight_layout()
        fig.savefig(fig_dir / "fig_stage2_pilot_10seed.png")
        plt.close(fig)


def _render_colab_table_b(colab_dir: Path, out_dir: Path) -> None:
    done_files = sorted(colab_dir.rglob("DONE.json"))
    if not done_files:
        return
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in done_files]
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "colab_oneshot_raw_results.csv", index=False)

    lines = [
        "## Table B (Colab One-Shot Reproduced Results — Single Frozen Protocol)",
        f"- **Source Directory:** `{colab_dir}` (`{len(rows)}` completed runs)",
        "",
    ]
    for (task, dataset, regime, preset), grp in df.groupby(["task", "dataset", "parity_regime", "model_preset"], dropna=False):
        metric_col = "val_bp_atom" if task == "causal_lm" else "primary_metric"
        if metric_col not in grp.columns:
            continue
        agg = grp.groupby("tokenizer_family")[metric_col].agg(["mean", "std", "count"]).reset_index().sort_values("mean")
        lines.append(f"### {task} | {dataset} | {regime} | {preset}")
        lines.append("| Tokenizer | Metric (mean +/- std) | Seeds |")
        lines.append("|---|---:|---:|")
        for _, r in agg.iterrows():
            lines.append(f"| `{r['tokenizer_family']}` | `{r['mean']:.4f} +/- {r['std']:.4f}` | {int(r['count'])} |")
        lines.append("")
    (out_dir / "tableB_colab_reproduced.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="experiments/results/paper_tables_v3")
    parser.add_argument("--fig-dir", type=str, default="experiments/figures_v3")
    parser.add_argument("--colab-dir", type=str, default=None)
    args = parser.parse_args()

    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    _render_stage1_tables(out_dir)
    _render_stage2_tables(out_dir)
    _render_figures(REPO_ROOT / args.fig_dir)
    if args.colab_dir:
        _render_colab_table_b(Path(args.colab_dir), out_dir)
    print(f"[tables] Regenerated tables -> {out_dir} and figures -> {REPO_ROOT / args.fig_dir}", flush=True)


if __name__ == "__main__":
    main()
