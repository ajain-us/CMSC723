# Download the ALFRED archive and extract ONLY the ~25k frames this project uses (~1 GB).
# The archive itself is ~109 GB; it can be deleted afterwards.
#
#   powershell -ExecutionPolicy Bypass -File scripts\get_alfred_images.ps1
#   (add -DeleteArchive to remove the 109 GB file when extraction succeeds)
#
# Needs 7-Zip:  winget install 7zip.7zip
param([switch]$DeleteArchive)
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)

$url = "https://ai2-vision-alfred.s3-us-west-2.amazonaws.com/full_2.1.0.7z"
$dest = "data\alfred"
$archive = "$dest\full_2.1.0.7z"
New-Item -ItemType Directory -Force -Path $dest | Out-Null

$sevenZip = (Get-Command 7z -ErrorAction SilentlyContinue).Source
if (-not $sevenZip -and (Test-Path "C:\Program Files\7-Zip\7z.exe")) { $sevenZip = "C:\Program Files\7-Zip\7z.exe" }
if (-not $sevenZip) { Write-Host "7-Zip not found. Install it with:  winget install 7zip.7zip" -ForegroundColor Red; exit 1 }

$free = (Get-PSDrive (Get-Location).Drive.Name).Free / 1GB
Write-Host ("Free space on this drive: {0:N0} GB (need ~112 GB)" -f $free)

# 1. download (resumable: rerun the script if it stops)
Write-Host "Downloading $url (~109 GB, resumable) ..."
curl.exe -L -C - --retry 10 --retry-delay 5 -o $archive $url
if ($LASTEXITCODE -ne 0) { Write-Host "Download stopped. Rerun this script to resume." -ForegroundColor Red; exit 1 }

# 2. list just the frames we need
python -c "import gzip,shutil; shutil.copyfileobj(gzip.open('data/transitions/train.jsonl.gz','rb'), open('data/transitions/train.jsonl','wb'))"
python scripts\make_frame_list.py data\transitions "$dest\frames.txt"

# 3. extract only those frames
Write-Host "Extracting the needed frames (reads the whole archive once; can take 30+ min) ..."
& $sevenZip x $archive "-o$dest" "-i@$dest\frames.txt" -y -bso0 -bsp1
$n = (Get-ChildItem -Recurse -File "$dest\full_2.1.0" -ErrorAction SilentlyContinue | Measure-Object).Count
$want = (Get-Content "$dest\frames.txt" | Measure-Object).Count
Write-Host "Extracted $n of $want frames."
if ($n -lt 0.9 * $want) {
    Write-Host "Fewer frames than expected. Check that $dest\full_2.1.0\train\... exists. As a fallback, extract everything:" -ForegroundColor Yellow
    Write-Host "  & '$sevenZip' x $archive -o$dest -y      (needs ~110 GB more space)"
    exit 1
}
if ($DeleteArchive) { Remove-Item $archive; Write-Host "Deleted the archive." }
Write-Host "Done. Next:  powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1" -ForegroundColor Green
