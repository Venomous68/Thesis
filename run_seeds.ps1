$ErrorActionPreference = "Continue"
$py = ".\.venv\Scripts\python.exe"
New-Item -ItemType Directory -Force -Path logs | Out-Null
$seeds = 1, 2
$configs = "c1", "c4"
$folds = 1, 2, 3
$steps = 3000
foreach ($seed in $seeds) {
  foreach ($cfg in $configs) {
    foreach ($f in $folds) {
      $cfgPart = if ($cfg -eq "c1") { "" } else { "_$cfg" }
      $tag = "unet_b16_s${steps}_heldout${f}${cfgPart}_seed${seed}"
      $csv = "results\${tag}_results.csv"
      if (Test-Path $csv) { Write-Host "SKIP  $tag"; continue }
      Write-Host ("START {0}  {1}" -f $tag, (Get-Date -Format "HH:mm:ss"))
      & $py -u unet_loso.py --folds $f --config $cfg --seed $seed --steps $steps *>&1 | Tee-Object -FilePath "logs\$tag.log"
      if ($LASTEXITCODE -ne 0 -or -not (Test-Path $csv)) { Write-Host "FAILED $tag"; exit 1 }
      Write-Host ("DONE  {0}  {1}" -f $tag, (Get-Date -Format "HH:mm:ss"))
    }
  }
}
Write-Host "ALL DONE"