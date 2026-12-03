# run6 新采集验证链：确认 E1 编码感知修正在新数据上成立 @ 0.08 ms
# 采集约定与 run3/run4 完全一致（无 pi piston），否则 fac 修正会失配。
# dark 复用 run3 同款（exposure 0.141 ms, mean 0.299 / peak 2, level 近零），
#   与 run3/run4 判读口径一致；如需严格同曝光档，另采 0.08 ms dark 并在 Step 3 换 --dark。
#
# 设备占用声明（本链顺序执行，任何时刻只有一段占设备）：
#   Step 1 光路探针   -> 占用 SLM #1 + Daheng CCD
#   Step 2 采集 run6  -> 占用 SLM #1 + Daheng CCD
#   Step 3 判读       -> 纯离线，不占设备
# 防假死: 探针 close SLM 后, capture 以 --post-acquire-delay-s 200 持锁空等满 200 s 才开 SLM
#         (硬件纪律 200 s 下限; 原 210 s 只是余量, 这里收紧到下限)。
#         设备当前已空闲 (12:04 flip 车道结束, 无 bench.lock), 探针可立即开始。
# 结束后 SLM #1 / CCD 正常释放关闭；激光如为常亮则由用户按实验室规程关闭。
$ErrorActionPreference = 'Continue'
$root = 'D:\Projects\TIFO\AO-shaping'
Set-Location $root
$py = Join-Path $root '.venv\Scripts\python.exe'
$design = 'report/shape_trials/direction_abba_20261201/direction_design.json'
$dark = 'data/calib/dark/FJB24112232.npz'
$base = 'report/shape_trials/direction_amplitude_abba_20261201'
$out = Join-Path $base 'run6'

if (Test-Path $out) { Write-Host "STOP: $out 已存在，采集需新目录"; exit 2 }

# Step 1: 六步光路探测（占用 SLM #1 + CCD）
Write-Host '=== [probe] 六步光路探测（占用 SLM #1 + CCD）==='
& $py scripts/slm/probe_optical_path_validity.py --session e1_run6_20261203 --slm-number 1 --cam-id 0 --bit-depth 12 --wait-until-idle 180 *>&1 | Out-File -FilePath (Join-Path $base 'run6_probe.log') -Encoding utf8
$probeCode = $LASTEXITCODE
Write-Host "[probe] exit=$probeCode"
if ($probeCode -ne 0) { Write-Host 'STOP: probe failed'; exit $probeCode }

# Step 2: 采集 run6 @ 0.08 ms（占用 SLM #1 + CCD）
# 探针刚刚 close SLM，此处必须持锁空等满 200 s 才能再开 SLM（驱动板假死约束，不可省）。
Write-Host '=== [capture] run6 @ 0.08 ms（占用 SLM #1 + CCD）==='
& $py scripts/slm/direction_amplitude_abba_capture_20261201.py --design $design --out $out --exposure-lock-ms 0.08 --post-acquire-delay-s 200 --wait-until-idle 180 --execute *>&1 | Out-File -FilePath (Join-Path $base 'run6_capture.log') -Encoding utf8
$capCode = $LASTEXITCODE
Write-Host "[capture] exit=$capCode"
if ($capCode -ne 0) { Write-Host 'STOP: capture failed'; exit $capCode }

# Step 3: 离线判读（不占设备；编码修正自动生效，无需开关）
Write-Host '=== [analysis] run6 离线判读 ==='
& $py scripts/slm/direction_amplitude_abba_analysis_20261201.py --run $out --design $design --dark $dark *>&1 | Out-File -FilePath (Join-Path $base 'run6_analysis.log') -Encoding utf8
$anaCode = $LASTEXITCODE
Write-Host "[analysis] exit=$anaCode"
if ($anaCode -ne 0) { Write-Host 'STOP: analysis failed'; exit $anaCode }

Write-Host 'RUN6 CHAIN COMPLETE — SLM #1 / CCD 已释放关闭'
