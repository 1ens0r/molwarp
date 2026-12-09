# Running the `molwarp` GPU suite (for a collaborator with a GPU)

This guide takes a fresh machine from `git clone` to metrics tables and
publication figures. Everything below is copy-paste friendly.

## Prerequisites

- Python **3.10+** and [`uv`](https://docs.astral.sh/uv/) (`curl -LsSf https://astral.sh/uv/install.sh | sh`).
- An NVIDIA GPU with a recent driver (**Track B** fixed-budget model search). Track A
  and the CPU distortion sweep run fine on CPU.
- ~10 GB free disk for the environment + datasets.

---

## Step 1 — Clone and enter the repo

```bash
git clone https://github.com/1ens0r/molwarp.git
cd molwarp
```

## Step 2 — Create the environment with `uv sync`

```bash
uv sync
```

This installs `rdkit`, `numpy`, `pandas`, `matplotlib`, `torch` (CUDA build if
available), and the rest of the pinned dependencies from `pyproject.toml`.

> No `pyproject.toml` yet? Use the throwaway runner instead:
> `uv run --with rdkit --with numpy --with pandas --with matplotlib python ...`

## Step 3 — Generate the frozen splits (CPU, ~10 s)

The built-in curated corpus (drug-like molecules, macrocycles, bridged/spiro
polycycles, stereo-rich natural products) produces the splits out of the box:

```bash
uv run python experiments/prepare_splits.py
```

This writes `autoresearch/splits/track_a_val.smi`,
`autoresearch/splits/track_b_train.jsonl`, `autoresearch/splits/track_b_val.jsonl`
and `autoresearch/splits/split_manifest.json`, and prints the leakage audit
(`canonical`, `inchikey`, `scaffold`, `group` overlaps must all be `0`).

To scale on the GPU machine, layer in raw datasets (they are appended to the
built-in corpus; add `--no-builtin` to use only your files):

```bash
uv run python experiments/prepare_splits.py \
    --input-smi data/extra.smi \
    --qm9-csv  data/qm9.csv \
    --geom-sdf data/geom_drugs.sdf \
    --method scaffold --val-fraction 0.2
```

Use `--method butina` for the complementary Butina Tanimoto cluster split
(ECFP4, radius 2, 2048 bits, cutoff 0.4). Never point this at a held-out test file.

## Step 4 — Run the GPU suite

```bash
bash experiments/run_gpu_suite.sh
```

`run_gpu_suite.sh` is the one-command driver maintained alongside the model code.
It runs, in order:

1. `experiments/run_cpu_distortion_baselines.py` — all baseline tokenizers on the
   frozen Track A validation split (12 distortion metrics + bijection/UNK/latency).
2. `autoresearch/eval_track_b.py --init-baseline` — the fixed-budget Track B baseline.
3. `experiments/plot_results.py` — regenerates all figures that have data.

If the driver script is not present in your checkout, run the stages manually:

```bash
uv run python experiments/run_cpu_distortion_baselines.py \
    --val-split autoresearch/splits/track_a_val.smi
uv run python autoresearch/eval_track_b.py --init-baseline
uv run python experiments/plot_results.py
```

## Step 5 — Inspect metrics and figures

| Output | What it contains |
| --- | --- |
| `experiments/results/cpu_distortion_baselines.csv` | One row per tokenizer: 12 metrics, `bijection_rate`, `smiles_roundtrip_rate`, `unk_rate`, `ms_per_mol`, `val_metric`. |
| `experiments/results/cpu_distortion_baselines.json` | Same table + provenance, composite weights and skipped tokenizers. |
| `experiments/results/cpu_distortion_baselines_per_molecule.csv` | Per-molecule metrics with ring size / macrocycle flags. |
| `experiments/figures/fig1_distortion_vs_tokenizer.png` | Distortion metrics per tokenizer. |
| `experiments/figures/fig2_causal_isolation_isoflops.png` | Ordering controls at iso-FLOPs (needs `causal_isolation*.csv/.json`). |
| `experiments/figures/fig3_mechanistic_pe_mask_heatmap.png` | PE/mask attention-alignment heatmap (needs `mechanistic_pe_mask*.json/.csv`). |
| `experiments/figures/fig4_macrocycle_ring_span.png` | Ring-closure stretch vs. ring size on macrocycles. |

Quick checks:

```bash
head -n 20 experiments/results/cpu_distortion_baselines.csv
ls -lh experiments/figures/
```

`plot_results.py` skips any figure whose input artifact is not yet available, so
you can rerun it after each GPU stage without errors.

## Sanity-check the tooling (no GPU needed)

```bash
uv run --with rdkit --with numpy --with pandas --with matplotlib --with pytest \
    pytest -q tests/test_splits_and_plots.py
```

## Troubleshooting

- **`molwarp.baselines` / `molwarp.measure` not found** — the package branch is not
  merged yet; either check out the tokenizer/measure branch or wait for the merge.
- **`Validation split not found`** — run Step 3 first.
- **CUDA OOM in Track B** — lower the model width in the training config or set
  `MOLWARP_MAX_VRAM_MB` to your card's real ceiling; the evaluator discards runs
  above the ceiling.
- **No figures** — `experiments/results/` is empty; run Steps 3–4 first.
