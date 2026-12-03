# E1 high-exposure verification chain: run3 @ 0.08, run4 @ 0.09, run5 @ 0.10 ms
# Each tier: capture (--exposure-lock-ms) then frozen-criteria analysis.
# Stops on first non-zero exit. Uses Out-File (NOT Tee-Object) to preserve $LASTEXITCODE.
$ErrorActionPreference = 'Continue'
$root = 'D:\Projects\TIFO\AO-shaping'
Set-Location $root
$py = Join-Path $root '.venv\Scripts\python.exe'
$design = 'report/shape_trials/direction_abba_20261201/direction_design.json'
$dark = 'data/calib/dark/FJB24112232.npz'
$base = 'report/shape_trials/direction_amplitude_abba_20261201'
$tiers = @(
  @{ name='run3'; ex='0.08' },
  @{ name='run4'; ex='0.09' },
  @{ name='run5'; ex='0.10' }
)
foreach ($t in $tiers) {
  $rn = $t.name; $ex = $t.ex
  $out = Join-Path $base $rn
  Write-Host "=== [$rn] capture @ ${ex} ms ==="
  & $py scripts/slm/direction_amplitude_abba_capture_20261201.py --design $design --out $out --exposure-lock-ms $ex --execute --post-acquire-delay-s 210 *>&1 | Out-File -FilePath (Join-Path $base "${rn}_capture.log") -Encoding utf8
  $capCode = $LASTEXITCODE
  Write-Host "[$rn] capture exit=$capCode"
  if ($capCode -ne 0) { Write-Host "STOP: capture $rn failed"; exit $capCode }
  Write-Host "=== [$rn] analysis ==="
  & $py scripts/slm/direction_amplitude_abba_analysis_20261201.py --run $out --design $design --dark $dark *>&1 | Out-File -FilePath (Join-Path $base "${rn}_analysis.log") -Encoding utf8
  $anaCode = $LASTEXITCODE
  Write-Host "[$rn] analysis exit=$anaCode"
  if ($anaCode -ne 0) { Write-Host "STOP: analysis $rn failed"; exit $anaCode }
}
Write-Host 'ALL RUNS COMPLETE'
