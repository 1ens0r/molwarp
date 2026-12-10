# Stage 1-2 GPU experiment driver for molwarp (Windows, RTX 4050 Laptop 6 GB).
#
# Modes (choose exactly one via --mode):
#   smoke           - fast end-to-end validation of the whole pipeline
#   causal_priority - highest-signal Stage 2 arms first (default)
#   full_baselines  - all 13 baseline tokenizers + ZINC stress + bundle
#   stage5          - MolWarpTokenizer vs SOTA head-to-head sweep + bundle
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts\run_stage1_2_gpu.ps1 --mode smoke
#   powershell -ExecutionPolicy Bypass -File scripts\run_stage1_2_gpu.ps1 --mode causal_priority
#   $env:MOLWARP_MICRO_BATCH="8"; .\scripts\run_stage1_2_gpu.ps1 --mode full_baselines
#
# Environment overrides:
#   DEVICE, PRESET, BATCH_SIZE (alias MOLWARP_MICRO_BATCH), EFFECTIVE_BATCH_SIZE,
#   MAX_SEQ_LEN, ISO_FLOPS, BUDGET_SEC, N_BOOTSTRAP, DATA_DIR, OUT_DIR, FIGURES_DIR,
#   STAGE2_DIR, FORCE, OFFLINE, AMP, SEED, SKIP_DATA_CHECK

# "Continue" so one bad arm / a warning on stderr does not abort a multi-hour
# suite. Correctness is enforced with explicit $LASTEXITCODE checks.
$ErrorActionPreference = "Continue"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root -ErrorAction Stop

$Mode = "causal_priority"
$modeSeen = $false
for ($i = 0; $i -lt $args.Count; $i++) {
    $a = [string]$args[$i]
    if ($a -like "--mode=*") { $Mode = $a.Substring(7); $modeSeen = $true }
    elseif ($a -eq "--mode") { if ($i + 1 -lt $args.Count) { $Mode = [string]$args[$i + 1]; $modeSeen = $true; $i++ } }
    elseif (@("smoke", "causal_priority", "full_baselines", "stage5") -contains $a -and -not $modeSeen) { $Mode = $a; $modeSeen = $true }
}
if ([string]::IsNullOrWhiteSpace($Mode)) { $Mode = "causal_priority" }

function Get-EnvOrDefault {
    param([string]$Name, [string]$Default)
    $value = [Environment]::GetEnvironmentVariable($Name)
    if ([string]::IsNullOrWhiteSpace($value)) { return $Default }
    return $value
}

# Trust $env:PYTHON only when it is a real executable; otherwise use
# `uv run --no-sync python` (keeps manually installed CUDA torch wheel).
$PythonEnv = [Environment]::GetEnvironmentVariable("PYTHON")
$PythonCandidate = if ([string]::IsNullOrWhiteSpace($PythonEnv)) { "" } else { $PythonEnv.Trim().Trim('"') }
$PythonIsExecutable = $false
if ($PythonCandidate) {
    if (Test-Path -LiteralPath $PythonCandidate -PathType Leaf) { $PythonIsExecutable = $true }
    elseif (Get-Command $PythonCandidate -ErrorAction SilentlyContinue) { $PythonIsExecutable = $true }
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
$MicroBatch = [Environment]::GetEnvironmentVariable("MOLWARP_MICRO_BATCH")
if (-not [string]::IsNullOrWhiteSpace($MicroBatch)) { $BatchSize = $MicroBatch }
else { $BatchSize = Get-EnvOrDefault "BATCH_SIZE" "16" }
$EffectiveBatchSize = [Environment]::GetEnvironmentVariable("EFFECTIVE_BATCH_SIZE")
if ($null -eq $EffectiveBatchSize) { $EffectiveBatchSize = "" }
$MaxSeqLen = Get-EnvOrDefault "MAX_SEQ_LEN" "192"
# ISO_FLOPS/BUDGET_SEC/N_BOOTSTRAP defaults are mode-aware: the smoke run must
# finish in <3 min on an RTX 4050 while still exercising every diagnostic path.
$IsoFlops = [Environment]::GetEnvironmentVariable("ISO_FLOPS")
$BudgetSec = [Environment]::GetEnvironmentVariable("BUDGET_SEC")
$NBootstrap = [Environment]::GetEnvironmentVariable("N_BOOTSTRAP")
$Amp = Get-EnvOrDefault "AMP" "auto"
$Seed = Get-EnvOrDefault "SEED" "0"
$DataDir = Get-EnvOrDefault "DATA_DIR" (Join-Path $Root "data")
$OutDir = Get-EnvOrDefault "OUT_DIR" (Join-Path $Root "experiments\results")
$FiguresDir = Get-EnvOrDefault "FIGURES_DIR" (Join-Path $Root "experiments\figures")
$Stage2Dir = Get-EnvOrDefault "STAGE2_DIR" (Join-Path $OutDir "stage2")
$Force = Get-EnvOrDefault "FORCE" "0"
$Offline = Get-EnvOrDefault "OFFLINE" "0"
$SkipDataCheck = Get-EnvOrDefault "SKIP_DATA_CHECK" "0"
# Fail closed on synthetic targets for every non-smoke arm.
if ($Mode -eq "smoke") {
    $RequireRealData = $false
} else {
    $RequireRealData = $true
}
if ($Mode -eq "smoke") {
    if ([string]::IsNullOrWhiteSpace($IsoFlops)) { $IsoFlops = "2e10" }
    if ([string]::IsNullOrWhiteSpace($BudgetSec)) { $BudgetSec = "45" }
    if ([string]::IsNullOrWhiteSpace($NBootstrap)) { $NBootstrap = "200" }
} else {
    if ([string]::IsNullOrWhiteSpace($IsoFlops)) { $IsoFlops = "5e13" }
    # 3600s so wall-clock never silently pre-empts the iso-FLOPs budget; arms
    # that still stop early fail loudly unless --allow-incomplete-flops.
    if ([string]::IsNullOrWhiteSpace($BudgetSec)) { $BudgetSec = "3600" }
    if ([string]::IsNullOrWhiteSpace($NBootstrap)) { $NBootstrap = "1000" }
}
$LogDir = Join-Path $OutDir "logs"
$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"

$DataPath = [Environment]::GetEnvironmentVariable("DATA_PATH")
if ($null -eq $DataPath) { $DataPath = "" }
$ValPath = [Environment]::GetEnvironmentVariable("VAL_PATH")
if ($null -eq $ValPath) { $ValPath = "" }

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
New-Item -ItemType Directory -Force -Path $FiguresDir | Out-Null
New-Item -ItemType Directory -Force -Path $Stage2Dir | Out-Null

Write-Host "=== molwarp Stage 1-2 GPU suite ==="
Write-Host "mode=$Mode device=$Device preset=$Preset batch=$BatchSize max_seq_len=$MaxSeqLen"
Write-Host "effective_batch=$EffectiveBatchSize amp=$Amp iso_flops=$IsoFlops budget=${BudgetSec}s n_bootstrap=$NBootstrap"
Write-Host "data_dir=$DataDir out=$OutDir stage2=$Stage2Dir force=$Force offline=$Offline"

$script:Failures = 0

function Invoke-Py {
    param([string]$LogName, [string]$ScriptPath, [string[]]$ScriptArgs)
    Write-Host "[run] $ScriptPath $($ScriptArgs -join ' ')"
    $log = Join-Path $LogDir "$LogName.log"
    & $PythonExe @PythonLeadArgs $ScriptPath @ScriptArgs 2>&1 | Out-File -FilePath $log -Encoding utf8
    if ($LASTEXITCODE -eq 0) {
        Write-Host "[ok ] $LogName"
        return $true
    }
    Write-Host "[FAIL] $LogName (see $log)"
    $script:Failures += 1
    return $false
}

function Invoke-PrepareDatasets {
    $dl = Join-Path $Root "experiments\download_datasets.py"
    if (Test-Path $dl) {
        $extra = @("--data-dir", $DataDir)
        if ($Mode -eq "smoke") { $extra += "--smoke" }
        if ($Offline -eq "1") { $extra += "--offline" }
        Invoke-Py "download_datasets" $dl $extra | Out-Null
    } else {
        Write-Host "[skip] experiments/download_datasets.py not present (assume data is prepared)"
    }
}

function Invoke-Preflight {
    $extra = @("--device", $Device, "--preset", $Preset, "--batch-size", $BatchSize,
               "--max-seq-len", $MaxSeqLen, "--amp", $Amp, "--data-dir", $DataDir)
    if ($SkipDataCheck -eq "1") { $extra += "--skip-data-check" }
    $ok = Invoke-Py "preflight_check" (Join-Path $Root "experiments\preflight_check.py") $extra
    if (-not $ok) {
        Write-Host "[abort] preflight failed; fix the environment before training."
        exit 1
    }
}

function Get-DatasetArgs {
    param([string]$Dataset)
    if ($DataPath -and (Test-Path $DataPath)) {
        $out = @("--data-path", $DataPath)
        if ($ValPath) { $out += @("--val-path", $ValPath) }
        return $out
    }
    return @("--data-dir", $DataDir, "--dataset-name", $Dataset)
}

function Test-DoneConfig {
    param([string[]]$PitArgs)
    $checkArgs = $PitArgs + @("--check-done")
    & $PythonExe @PythonLeadArgs (Join-Path $Root "experiments\train_baselines.py") @checkArgs *> $null
    return ($LASTEXITCODE -eq 0)
}

function Invoke-Arm {
    param([string]$RunName, [string]$Dataset, [string[]]$ExtraArgs)
    $doneFile = Join-Path $OutDir "$RunName.DONE.json"
    $predsFile = Join-Path $OutDir "preds_$RunName.parquet"
    $pitArgs = @(
        "--output-dir", $OutDir, "--run-name", $RunName, "--save-predictions",
        "--device", $Device, "--preset", $Preset, "--batch-size", $BatchSize,
        "--max-seq-len", $MaxSeqLen, "--iso-flops", $IsoFlops, "--budget-sec", $BudgetSec,
        "--amp", $Amp, "--seed", $Seed
    )
    if ($RequireRealData) { $pitArgs += "--require-real-data" }
    if ($EffectiveBatchSize) { $pitArgs += @("--effective-batch-size", $EffectiveBatchSize) }
    # The fast smoke mode is a deliberate, time-boxed debugging run: allow it to
    # stop before the matched iso-FLOPs budget without failing the whole suite.
    if ($Mode -eq "smoke") { $pitArgs += "--allow-incomplete-flops" }
    $pitArgs += (Get-DatasetArgs $Dataset)
    $pitArgs += $ExtraArgs
    if ($Force -ne "1" -and (Test-Path $doneFile) -and (Test-Path $predsFile) -and ((Get-Item $predsFile).Length -gt 0)) {
        if (Test-DoneConfig $pitArgs) {
            Write-Host "[skip] $RunName (DONE + preds exist and config_hash matches; FORCE=1 to rerun)"
            return
        }
        Write-Host "[stale] $RunName (DONE config_hash mismatch; rerunning)"
    }
    Invoke-Py $RunName (Join-Path $Root "experiments\train_baselines.py") $pitArgs | Out-Null
}

function Invoke-ArmForce {
    param([string]$RunName, [string]$Dataset, [string]$XSeed)
    $doneFile = Join-Path $OutDir "$RunName.DONE.json"
    $predsFile = Join-Path $OutDir "preds_$RunName.parquet"
    $pitArgs = @(
        "--output-dir", $OutDir, "--run-name", $RunName, "--save-predictions",
        "--device", $Device, "--preset", $Preset, "--batch-size", $BatchSize,
        "--max-seq-len", $MaxSeqLen, "--budget-sec", $BudgetSec, "--amp", "none", "--seed", $XSeed,
        "--task", "classical_xgb", "--tokenizer", "canonical_smiles", "--pos-encoding", "rope",
        "--arch", "causal", "--targets", "gap,mu,r2,u0"
    )
    if ($RequireRealData) { $pitArgs += "--require-real-data" }
    $pitArgs += (Get-DatasetArgs $Dataset)
    if ($Force -ne "1" -and (Test-Path $doneFile) -and (Test-Path $predsFile) -and ((Get-Item $predsFile).Length -gt 0)) {
        if (Test-DoneConfig $pitArgs) {
            Write-Host "[skip] $RunName (DONE + preds exist and config_hash matches)"
            return
        }
        Write-Host "[stale] $RunName (DONE config_hash mismatch; rerunning)"
    }
    Invoke-Py $RunName (Join-Path $Root "experiments\train_baselines.py") $pitArgs | Out-Null
}

function Invoke-Postprocess {
    $agg = Join-Path $Root "experiments\aggregate_results.py"
    if (Test-Path $agg) {
        Invoke-Py "aggregate_results" $agg @("--results-dir", $OutDir) | Out-Null
    } else {
        Write-Host "[skip] experiments/aggregate_results.py not present"
    }
    $diag = Join-Path $Root "experiments\diagnose_failures.py"
    if (Test-Path $diag) {
        Invoke-Py "diagnose_failures" $diag @(
            "--results-dir", $OutDir, "--out-dir", $Stage2Dir, "--n-bootstrap", $NBootstrap) | Out-Null
    } else {
        Write-Host "[skip] experiments/diagnose_failures.py not present"
    }
    $plot = Join-Path $Root "experiments\plot_results.py"
    if (Test-Path $plot) {
        Invoke-Py "plot_results" $plot @(
            "--results-dir", $OutDir, "--figures-dir", $FiguresDir, "--stage2-dir", $Stage2Dir) | Out-Null
    } else {
        Write-Host "[skip] experiments/plot_results.py not present"
    }
}

function Invoke-Bundle {
    $stage2Root = Join-Path $Root "results"
    New-Item -ItemType Directory -Force -Path $stage2Root | Out-Null
    $archive = Join-Path $stage2Root "stage2_bundle_$Stamp.zip"
    try {
        Compress-Archive -Path $OutDir, $Stage2Dir, $FiguresDir -DestinationPath $archive -Force
    } catch {
        Compress-Archive -Path $OutDir -DestinationPath $archive -Force
    }
    Write-Host "[bundle] $archive"
}

function Invoke-Smoke {
    Invoke-PrepareDatasets
    Invoke-Preflight
    Invoke-Arm "smoke__qm9_c7h10o2__qm9_intensive__canonical__rope__causal__${Preset}" "qm9_c7h10o2" @(
        "--task", "qm9_intensive", "--tokenizer", "canonical", "--pos-encoding", "rope",
        "--arch", "causal", "--targets", "gap,mu,r2,u0")
    Invoke-Arm "smoke__qm9_c7h10o2__qm9_intensive__rcm__nope__mlm__${Preset}" "qm9_c7h10o2" @(
        "--task", "qm9_intensive", "--tokenizer", "rcm", "--pos-encoding", "nope",
        "--arch", "mlm", "--targets", "gap,mu,r2,u0")
    Invoke-Arm "smoke__qm9_c7h10o2__classical_xgb__${Preset}" "qm9_c7h10o2" @(
        "--task", "classical_xgb", "--tokenizer", "canonical_smiles", "--pos-encoding", "rope",
        "--arch", "causal", "--targets", "gap,mu,r2,u0")
    Invoke-Arm "smoke__zinc250k__causal_lm__canonical__rope__causal__${Preset}" "zinc250k" @(
        "--task", "causal_lm", "--tokenizer", "canonical", "--pos-encoding", "rope", "--arch", "causal")
    Invoke-Postprocess
}

function Invoke-CausalPriority {
    Invoke-PrepareDatasets
    Invoke-Preflight
    $targets = "gap,mu,r2,u0"
    foreach ($dataset in @("qm9_c7h10o2", "qm9_scaffold")) {
        foreach ($tok in @("canonical", "rcm", "randomized", "adversarial")) {
            foreach ($pos in @("rope", "nope")) {
                foreach ($arch in @("causal", "mlm")) {
                    $runName = "${dataset}__qm9_intensive__${tok}__${pos}__${arch}__${Preset}__s${Seed}"
                    Invoke-Arm $runName $dataset @(
                        "--task", "qm9_intensive", "--tokenizer", $tok, "--pos-encoding", $pos,
                        "--arch", $arch, "--targets", $targets)
                }
            }
        }
    }
    foreach ($xseed in @("0", "1", "2")) {
        Invoke-ArmForce "qm9_c7h10o2__classical_xgb__s${xseed}" "qm9_c7h10o2" $xseed
    }
    Invoke-Postprocess
    Invoke-Bundle
}

function Invoke-FullBaselines {
    Invoke-PrepareDatasets
    Invoke-Preflight
    $tokenizers = @("molwarp", "canonical", "rcm", "spectral", "bfs", "randomized", "adversarial",
                    "smirk_gpe", "spe", "ape", "atom_in_smiles", "selfies", "safe")
    $targets = "gap,mu,r2,u0"
    foreach ($tok in $tokenizers) {
        Invoke-Arm "qm9_c7h10o2__causal_lm__${tok}__rope__causal__${Preset}__s${Seed}" "qm9_c7h10o2" @(
            "--task", "causal_lm", "--tokenizer", $tok, "--pos-encoding", "rope", "--arch", "causal")
        Invoke-Arm "qm9_c7h10o2__qm9_intensive__${tok}__rope__causal__${Preset}__s${Seed}" "qm9_c7h10o2" @(
            "--task", "qm9_intensive", "--tokenizer", $tok, "--pos-encoding", "rope", "--arch", "causal",
            "--targets", $targets)
    }
    foreach ($tok in @("molwarp", "canonical", "rcm", "adversarial")) {
        Invoke-Arm "zinc250k__causal_lm__${tok}__rope__causal__${Preset}__s${Seed}" "zinc250k" @(
            "--task", "causal_lm", "--tokenizer", $tok, "--pos-encoding", "rope", "--arch", "causal")
        Invoke-Arm "macrocycles__causal_lm__${tok}__rope__causal__${Preset}__s${Seed}" "macrocycles" @(
            "--task", "causal_lm", "--tokenizer", $tok, "--pos-encoding", "rope", "--arch", "causal")
    }
    # ZINC250k has no real regression targets under --require-real-data, so the
    # classical XGBoost floor runs on the C7H10O2 regression split instead.
    Invoke-ArmForce "qm9_c7h10o2__classical_xgb__s${Seed}" "qm9_c7h10o2" $Seed
    Invoke-Postprocess
    Invoke-Bundle
}

function Invoke-Stage5 {
    Invoke-PrepareDatasets
    Invoke-Preflight
    $targets = "gap,mu,r2,u0"
    $sota = @("molwarp", "canonical", "rcm", "smirk_gpe", "atom_in_smiles", "selfies", "spe", "safe")
    # Head-to-head: MolWarpTokenizer vs SOTA on QM9 regression, RoPE causal + MLM.
    foreach ($dataset in @("qm9_c7h10o2", "qm9_scaffold")) {
        foreach ($tok in $sota) {
            foreach ($arch in @("causal", "mlm")) {
                $runName = "${dataset}__qm9_intensive__${tok}__rope__${arch}__${Preset}__s${Seed}"
                Invoke-Arm $runName $dataset @(
                    "--task", "qm9_intensive", "--tokenizer", $tok, "--pos-encoding", "rope",
                    "--arch", $arch, "--targets", $targets)
            }
        }
        # NoPE control arms for the strongest traversals.
        foreach ($tok in @("molwarp", "canonical", "rcm", "adversarial")) {
            foreach ($arch in @("causal", "mlm")) {
                $runName = "${dataset}__qm9_intensive__${tok}__nope__${arch}__${Preset}__s${Seed}"
                Invoke-Arm $runName $dataset @(
                    "--task", "qm9_intensive", "--tokenizer", $tok, "--pos-encoding", "nope",
                    "--arch", $arch, "--targets", $targets)
            }
        }
    }
    # ZINC250k causal-LM language-modelling across the same 8 tokenizers.
    foreach ($tok in $sota) {
        Invoke-Arm "zinc250k__causal_lm__${tok}__rope__causal__${Preset}__s${Seed}" "zinc250k" @(
            "--task", "causal_lm", "--tokenizer", $tok, "--pos-encoding", "rope", "--arch", "causal")
    }
    # 3-seed classical XGBoost floor on the C7H10O2 regression split.
    foreach ($xseed in @("0", "1", "2")) {
        Invoke-ArmForce "qm9_c7h10o2__classical_xgb__s${xseed}" "qm9_c7h10o2" $xseed
    }
    Invoke-Postprocess
    Invoke-Bundle
}

switch ($Mode) {
    "smoke" { Invoke-Smoke }
    "causal_priority" { Invoke-CausalPriority }
    "full_baselines" { Invoke-FullBaselines }
    "stage5" { Invoke-Stage5 }
    default { Write-Host "Unknown --mode '$Mode' (choose smoke|causal_priority|full_baselines|stage5)"; exit 2 }
}

Write-Host "=== stage1_2 complete: mode=$Mode failures=$($script:Failures) ==="
exit $script:Failures
