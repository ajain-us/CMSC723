# Run the whole pipeline on a Windows PC with an NVIDIA GPU (tested settings: RTX 5080, 16 GB).
#
#   cd <repo folder>
#   powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
#
# Resume from a stage after a failure or a reboot:
#   powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1 -From describer
# Stop after a stage with -To <stage>.
# Stages: setup, latents, describer, reasoner, predictors, eval
#
# Each stage writes a log to runs\logs\. Final numbers: runs\REPORT_NUMBERS.md
param([string]$Config = "configs/rtx5080.yaml", [string]$From = "setup", [string]$To = "eval")
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONUNBUFFERED = "1"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$env:PYTHONUTF8 = "1"          # open() defaults to cp1252 on Windows otherwise
$env:USE_HUB_KERNELS = "0"     # transformers 5 hub kernels need Triton (not on Windows)
New-Item -ItemType Directory -Force -Path runs\logs | Out-Null

$stages = @("setup", "latents", "describer", "reasoner", "predictors", "eval")
$start = $stages.IndexOf($From)
if ($start -lt 0) { Write-Host "Unknown stage $From. Use one of: $($stages -join ', ')"; exit 1 }
$stop = $stages.IndexOf($To)
function Want($s) { $i = $stages.IndexOf($s); return ($i -ge $start) -and ($i -le $stop) }

$py = ".venv\Scripts\python.exe"

function Step([string]$name, [string[]]$a) {
    Write-Host "`n== $name" -ForegroundColor Cyan
    $log = "runs\logs\$name.log"
    & $py @a 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log
    if ($LASTEXITCODE -ne 0) {
        Write-Host "FAILED at '$name'. See $log. Fix it, then rerun with -From <stage>." -ForegroundColor Red
        exit 1
    }
}

# ---------------------------------------------------------------- setup
if (Want "setup") {
    Write-Host "== setup" -ForegroundColor Cyan
    if (-not (Test-Path $py)) { python -m venv .venv }
    & $py -m pip install --upgrade pip
    # RTX 50-series (Blackwell) needs a CUDA 12.8 build of PyTorch
    & $py -m pip install torch --index-url https://download.pytorch.org/whl/cu128
    & $py -m pip install -r requirements-gpu.txt
    & $py -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'; print('GPU:', torch.cuda.get_device_name(0))"
    if ($LASTEXITCODE -ne 0) { Write-Host "PyTorch cannot see the GPU. Update the NVIDIA driver and rerun." -ForegroundColor Red; exit 1 }
    if (-not (Test-Path data\transitions\train.jsonl)) {
        & $py -c "import gzip,shutil; shutil.copyfileobj(gzip.open('data/transitions/train.jsonl.gz','rb'), open('data/transitions/train.jsonl','wb'))"
    }
    if (-not (Test-Path data\alfred\full_2.1.0\train)) {
        Write-Host "ALFRED images not found in data\alfred\full_2.1.0. Run scripts\get_alfred_images.ps1 first." -ForegroundColor Red
        exit 1
    }
    & $py -m pytest -q tests
}

# ---------------------------------------------------------------- 1b. latents (~10 min)
if (Want "latents") { Step "02_latents" @("scripts\02_cache_latents.py", "--config", $Config) }

# ---------------------------------------------------------------- 2a. describer (~40-60 min)
if (Want "describer") { Step "03_describer" @("scripts\03_train_describer.py", "--config", $Config) }

# ---------------------------------------------------------------- 2b. reasoner (~30 min)
if (Want "reasoner") {
    $val = "data.splits=[valid_seen,valid_unseen]"
    Step "04_reasoner_none" @("scripts\04_run_reasoner.py", "--config", $Config, "reasoner.backend=none")
    Step "04_reasoner_oracle" @("scripts\04_run_reasoner.py", "--config", $Config, "reasoner.backend=oracle", $val)
    Step "04_reasoner_llm_gold" @("scripts\04_run_reasoner.py", "--config", $Config, "reasoner.state_source=gold", $val)
    Step "04_reasoner_llm_describer" @("scripts\04_run_reasoner.py", "--config", $Config, "reasoner.state_source=describer", $val)
    Step "04_reasoner_llm_global" @("scripts\04_run_reasoner.py", "--config", $Config, "reasoner.state_source=global", $val)
}

# ---------------------------------------------------------------- 3. predictors (~15-20 min each)
if (Want "predictors") {
    Step "05_action" @("scripts\05_train_predictor.py", "--config", $Config, "predictor.cond_mode=action")
    Step "05_action_delta" @("scripts\05_train_predictor.py", "--config", $Config, "predictor.cond_mode=action+delta")
    Step "05_delta_only" @("scripts\05_train_predictor.py", "--config", $Config, "predictor.cond_mode=delta")
    Step "05_empty_text" @("scripts\05_train_predictor.py", "--config", $Config, "predictor.cond_mode=action+delta",
        "predictor.delta_source=reasoner", "predictor.reasoner_run=runs/reasoner/none_gold",
        "predictor.run_name=action-delta_empty")
}

# ---------------------------------------------------------------- 4. evaluate + collect
if (Want "eval") {
    $R = "runs/predictor"
    Step "06_eval" @("scripts\06_evaluate.py", "--config", $Config, "--describer_probe", "--runs",
        "$R/action_gold", "$R/action-delta_gold", "$R/delta_gold", "$R/action-delta_empty",
        "$R/action-delta_gold::runs/reasoner/hf_gold", "$R/action-delta_gold::runs/reasoner/hf_describer",
        "$R/action-delta_gold::runs/reasoner/hf_global",
        "$R/action-delta_gold::runs/reasoner/hf_gold_shots-first4",
        "$R/action-delta_gold::runs/reasoner/hf_describer_shots-first4")
    Step "07_collect" @("scripts\07_collect_results.py", "--config", $Config)
    Write-Host "`nAll done. Numbers for the report: runs\REPORT_NUMBERS.md" -ForegroundColor Green
}
