# One-command GPU suite: full Phase 1-2 baseline matrix for molwarp (Windows).
#
# Defaults are tuned for an NVIDIA RTX 4050 Laptop GPU (6 GB):
#   preset=10m, batch_size=16, max_seq_len=192, iso_flops=5e12, budget=3600s.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File experiments\run_gpu_suite.ps1
#   $env:DEVICE="cuda"; $env:BUDGET_SEC="300"; .\experiments\run_gpu_suite.ps1
#   $env:DEVICE="cpu"; .\experiments\run_gpu_suite.ps1   # slow CPU fallback
#
# Environment overrides:
#   PYTHON, DEVICE, PRESET, BATCH_SIZE, MAX_SEQ_LEN, ISO_FLOPS, BUDGET_SEC,
#   OUT_DIR, FIGURES_DIR, DATA_PATH, VAL_PATH, SEED, RUN_MECHANISTIC_PROBE,
#   ALLOW_SYNTHETIC, FIXED_TOKENIZERS, EXTERNAL_TOKENIZERS, MECH_TOKENIZERS,
#   POS_ENCODINGS, ARCHS, CONTROL_TOKENIZER, CONTROL_POS, CONTROL_ARCH
#
# Every arm fails closed on synthetic targets unless ALLOW_SYNTHETIC=1.

# "Continue" is deliberate: a long multi-hour suite must survive one bad arm or
# one warning on stderr, counting it as a failure and moving on. PowerShell 5.1
# turns *any* native stderr output into a terminating error under "Stop", which
# used to abort the suite during the plotting step. Correctness is enforced with
# explicit $LASTEXITCODE checks below and -ErrorAction Stop on setup calls.
$ErrorActionPreference = "Continue"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root -ErrorAction Stop

function Get-EnvOrDefault {
    param([string]$Name, [string]$Default)
    $value = [Environment]::GetEnvironmentVariable($Name)
    if ([string]::IsNullOrWhiteSpace($value)) { return $Default }
    return $value
}

# $env:PYTHON is treated as the interpreter executable; by default use `uv run
# --no-sync python` so the manually installed CUDA torch wheel is not re-locked.
# An ambient variable is only trusted when it resolves to a real program: a
# stale IDE path (e.g. an uninstalled PyCharm project) must not abort the suite.
$PythonEnv = [Environment]::GetEnvironmentVariable("PYTHON")
$PythonCandidate = if ([string]::IsNullOrWhiteSpace($PythonEnv)) { "" } else { $PythonEnv.Trim().Trim('"') }
$PythonIsExecutable = $false
if ($PythonCandidate) {
    if (Test-Path -LiteralPath $PythonCandidate -PathType Leaf) {
        $PythonIsExecutable = $true
    } elseif (Get-Command $PythonCandidate -ErrorAction SilentlyContinue) {
        $PythonIsExecutable = $true
    }
}
if ($PythonIsExecutable) {
    $PythonExe = $PythonCandidate
    $PythonLeadArgs = @()
} else {
    if ($PythonCandidate) {
        Write-Warning "Ignoring PYTHON='$PythonCandidate' (not an executable); using 'uv run --no-sync python'."
    }
    $PythonExe = "uv"
    $PythonLeadArgs = @("run", "--no-sync", "python")
}

$Device = Get-EnvOrDefault "DEVICE" "cuda"
$Preset = Get-EnvOrDefault "PRESET" "10m"
$BatchSize = Get-EnvOrDefault "BATCH_SIZE" "16"
$MaxSeqLen = Get-EnvOrDefault "MAX_SEQ_LEN" "192"
$IsoFlops = Get-EnvOrDefault "ISO_FLOPS" "5e12"
# 3600s so wall-clock never silently pre-empts the iso-FLOPs budget; arms that
# still stop early now fail loudly unless --allow-incomplete-flops is passed.
$BudgetSec = Get-EnvOrDefault "BUDGET_SEC" "3600"
$OutDir = Get-EnvOrDefault "OUT_DIR" (Join-Path $Root "experiments\results")
# Figures default to the committed experiments/figures directory. A scratch run
# (non-default OUT_DIR) should set FIGURES_DIR so it cannot overwrite the
# publication figures.
$FiguresDir = Get-EnvOrDefault "FIGURES_DIR" (Join-Path $Root "experiments\figures")
$DataPath = Get-EnvOrDefault "DATA_PATH" (Join-Path $Root "autoresearch\splits\track_b_train.jsonl")
$ValPath = Get-EnvOrDefault "VAL_PATH" (Join-Path $Root "autoresearch\splits\track_b_val.jsonl")
$Seed = Get-EnvOrDefault "SEED" "0"
$AllowSynthetic = Get-EnvOrDefault "ALLOW_SYNTHETIC" "0"
$LogDir = Join-Path $OutDir "logs"

# Phase 1: six fixed-vocab causal-control tokenizers + three external baselines.
$FixedTokenizers = (Get-EnvOrDefault "FIXED_TOKENIZERS" "canonical rcm spectral bfs randomized adversarial") -split '\s+'
$ExternalTokenizers = (Get-EnvOrDefault "EXTERNAL_TOKENIZERS" "smirk_gpe selfies atom_in_smiles") -split '\s+'
# Phase 2: mechanistic PE x mask ablation on the canonical and RCM orderings.
$MechTokenizers = (Get-EnvOrDefault "MECH_TOKENIZERS" "canonical rcm") -split '\s+'
$PosEncodings = (Get-EnvOrDefault "POS_ENCODINGS" "rope alibi nope") -split '\s+'
$Archs = (Get-EnvOrDefault "ARCHS" "causal mlm") -split '\s+'
# Random-encoder (frozen embedding+blocks) control arm.
$ControlTokenizer = Get-EnvOrDefault "CONTROL_TOKENIZER" "canonical"
$ControlPos = Get-EnvOrDefault "CONTROL_POS" "rope"
$ControlArch = Get-EnvOrDefault "CONTROL_ARCH" "causal"

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

Write-Host "=== molwarp Phase 1-2 baseline suite (RTX 4050 6GB defaults) ==="
Write-Host "root=$Root"
Write-Host "device=$Device preset=$Preset batch=$BatchSize max_seq_len=$MaxSeqLen"
Write-Host "iso_flops=$IsoFlops budget=${BudgetSec}s"
Write-Host "data=$DataPath"
Write-Host "val =$ValPath"
Write-Host "output=$OutDir"

$script:Failures = 0
$CommonArgs = @(
    "--preset", $Preset,
    "--device", $Device,
    "--budget-sec", $BudgetSec,
    "--max-seq-len", $MaxSeqLen,
    "--batch-size", $BatchSize,
    "--iso-flops", $IsoFlops,
    "--data-path", $DataPath,
    "--val-path", $ValPath,
    "--seed", $Seed,
    "--output-dir", $OutDir
)
# Fail closed on synthetic/offline targets unless the operator opts in.
if ($AllowSynthetic -ne "1") {
    $CommonArgs += "--require-real-data"
}

function Invoke-TrainBaseline {
    param([string]$Name, [string[]]$ExtraArgs)
    Write-Host "[run] $Name"
    $allArgs = @("experiments/train_baselines.py") + $ExtraArgs + $CommonArgs
    $log = Join-Path $LogDir "$Name.log"
    & $PythonExe @PythonLeadArgs @allArgs 2>&1 | Out-File -FilePath $log -Encoding utf8
    if ($LASTEXITCODE -eq 0) {
        Write-Host "[ok ] $Name"
    } else {
        Write-Host "[FAIL] $Name (see $log)"
        $script:Failures += 1
    }
}

# ---------------------------------------------------------------------------
# Phase 1: causal control arm (rope/causal at matched iso-FLOPs).
# causal_lm + qm9_intensive for every fixed-vocab and external tokenizer.
# ---------------------------------------------------------------------------
Write-Host "--- Phase 1: causal control arm (rope/causal @ $IsoFlops FLOPs) ---"
foreach ($tokenizer in @($FixedTokenizers + $ExternalTokenizers)) {
    foreach ($task in @("causal_lm", "qm9_intensive")) {
        $name = "${task}__${tokenizer}__rope__causal__${Preset}"
        Invoke-TrainBaseline -Name $name -ExtraArgs @(
            "--task", $task,
            "--tokenizer", $tokenizer,
            "--pos-encoding", "rope",
            "--arch", "causal"
        )
    }
}

# ---------------------------------------------------------------------------
# Phase 2: mechanistic ablation (rope/alibi/nope x causal/mlm) at iso-FLOPs.
# ---------------------------------------------------------------------------
Write-Host "--- Phase 2: mechanistic PE x mask ablation @ $IsoFlops FLOPs ---"
foreach ($tokenizer in $MechTokenizers) {
    foreach ($pos in $PosEncodings) {
        foreach ($arch in $Archs) {
            $name = "causal_lm__${tokenizer}__${pos}__${arch}__${Preset}"
            Invoke-TrainBaseline -Name $name -ExtraArgs @(
                "--task", "causal_lm",
                "--tokenizer", $tokenizer,
                "--pos-encoding", $pos,
                "--arch", $arch
            )
        }
    }
}

# ---------------------------------------------------------------------------
# Classical control: ECFP4 + RDKit 2D descriptors + XGBoost.
# ---------------------------------------------------------------------------
Write-Host "--- Classical control: ECFP4 + RDKit descriptors + XGBoost ---"
Invoke-TrainBaseline -Name "classical_xgb" -ExtraArgs @(
    "--task", "classical_xgb",
    "--tokenizer", "canonical_smiles",
    "--pos-encoding", "rope",
    "--arch", "causal"
)

# ---------------------------------------------------------------------------
# Random-encoder control: frozen embedding + blocks, trainable LM head only.
# ---------------------------------------------------------------------------
Write-Host "--- Random-encoder control (--freeze-encoder) ---"
$controlName = "causal_lm__${ControlTokenizer}__${ControlPos}__${ControlArch}__${Preset}__frozen"
Invoke-TrainBaseline -Name $controlName -ExtraArgs @(
    "--task", "causal_lm",
    "--tokenizer", $ControlTokenizer,
    "--pos-encoding", $ControlPos,
    "--arch", $ControlArch,
    "--freeze-encoder"
)

# ---------------------------------------------------------------------------
# Mechanistic probe (Fig 3): retrain PE x mask arms and measure attention mass
# vs molecular graph distance. Costs one extra matched-budget run per arm.
# ---------------------------------------------------------------------------
$RunProbe = Get-EnvOrDefault "RUN_MECHANISTIC_PROBE" "1"
if ($RunProbe -ne "0") {
    Write-Host "--- Mechanistic PE x mask probe (Fig 3) @ $IsoFlops FLOPs ---"
    $probeScript = Join-Path $Root "experiments\mechanistic_probe.py"
    $probeLog = Join-Path $LogDir "mechanistic_probe.log"
    if (Test-Path $probeScript) {
        & $PythonExe @PythonLeadArgs $probeScript `
            --tokenizer $ControlTokenizer `
            --preset $Preset `
            --device $Device `
            --iso-flops $IsoFlops `
            --budget-sec $BudgetSec `
            --max-seq-len $MaxSeqLen `
            --batch-size $BatchSize `
            --seed $Seed `
            --out-dir $OutDir 2>&1 | Out-File -FilePath $probeLog -Encoding utf8
        if ($LASTEXITCODE -eq 0) {
            Write-Host "[ok ] mechanistic_probe.py"
        } else {
            Write-Host "[FAIL] mechanistic_probe.py (see $probeLog)"
            $script:Failures += 1
        }
    } else {
        Write-Host "[skip] experiments/mechanistic_probe.py not present"
    }
} else {
    Write-Host "[skip] mechanistic probe disabled (RUN_MECHANISTIC_PROBE=0)"
}

# ---------------------------------------------------------------------------
# Figures.
# ---------------------------------------------------------------------------
# Aggregate the per-arm metrics JSONs into the tables plot_results.py expects
# (causal_isolation.csv, pe_mask_ablation.csv, suite_summary.csv).
$aggregateScript = Join-Path $Root "experiments\aggregate_results.py"
if (Test-Path $aggregateScript) {
    Write-Host "[agg] experiments/aggregate_results.py"
    $aggLog = Join-Path $LogDir "aggregate.log"
    & $PythonExe @PythonLeadArgs $aggregateScript --results-dir $OutDir 2>&1 | Out-File -FilePath $aggLog -Encoding utf8
    if ($LASTEXITCODE -eq 0) {
        Write-Host "[ok ] aggregate_results.py"
    } else {
        Write-Host "[FAIL] aggregate_results.py (see $aggLog)"
        $script:Failures += 1
    }
}

$plotScript = Join-Path $Root "experiments\plot_results.py"
if (Test-Path $plotScript) {
    Write-Host "[plot] experiments/plot_results.py"
    $plotLog = Join-Path $LogDir "plot.log"
    & $PythonExe @PythonLeadArgs $plotScript --results-dir $OutDir --figures-dir $FiguresDir 2>&1 | Out-File -FilePath $plotLog -Encoding utf8
    if ($LASTEXITCODE -eq 0) {
        Write-Host "[ok ] plot_results.py"
    } else {
        Write-Host "[warn] plot_results.py failed (see $plotLog)"
    }
} else {
    Write-Host "[skip] experiments/plot_results.py not present yet"
}

Write-Host "=== suite complete: failures=$($script:Failures) ==="
exit $script:Failures
