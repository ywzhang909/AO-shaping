# run7 重采链（2026-12-03）：确认 SLM 相位保持 → 补采 0.08 ms 暗场 → @0.08 ms 重采 → 帧间质检 + 离线判读
#
# 背景：run6 链 exit 全 0、设备释放正常，但同一探针 5 帧峰值起伏 6–11%（run3 约 1%），
#   diff_snr 崩到 1.2–2.6，E1 β/cosine 失败。根因指向加整形相位后的 SLM 面板相位保持
#   不佳（平相位帧总量仍稳定），故 run7 必须先做六步光路探针确认 driveboardID/ReadSU/调制，
#   再重采；采集后立刻用帧间稳定性门禁拦截低质量数据。
#
# 运行前必须人工确认（脚本启动即 echo，未确认请勿继续）：
#   1. SLM #1 控制器已上电、状态正常，driveboardID / ReadSU 可读；
#   2. 光路无遮挡；Step 2 暗场需人工遮挡光路后再放开；
#   3. 无其他车道占用 SLM #1 / Daheng CCD（bench.lock 不存在）；
#   4. 已按 Step 2 提示人工补采 0.08 ms 暗场并放到 $darkDir（见下）。
#
# 设备占用声明（本链顺序执行，任何时刻只有一段占设备）：
#   Step 1 光路探针       -> 占用 SLM #1 + Daheng CCD
#   Step 2 0.08 ms 暗场   -> 人工步骤，本链不自动占设备（--beam-blocked 需操作员确认）
#   Step 3 run7 采集      -> 占用 SLM #1 + Daheng CCD
#   Step 4 帧间质检/判读  -> 纯离线，不占设备
# 防假死：探针 close SLM 后，capture 以 --post-acquire-delay-s 200 持锁空等满 200 s
#   才开 SLM（硬件纪律 200 s 下限），不可省；沿用 run6 链做法。
# 采集约定：run3/run4 无 piston 探针约定不变，capture 脚本本链未做任何改动。
# 暗场口径：data/calib/dark/FJB24112232.npz 曝光 0.141 ms，与 0.08 ms 不匹配；
#   Step 2 补采的 0.08 ms 暗场目录作为 Step 4 的 --dark 入参。
# 结束后 SLM #1 / CCD 正常释放关闭；激光如为常亮则由用户按实验室规程关闭。
$ErrorActionPreference = 'Continue'
$root = 'D:\Projects\TIFO\AO-shaping'
Set-Location $root
$py = Join-Path $root '.venv\Scripts\python.exe'
$design = 'report/shape_trials/direction_abba_20261201/direction_design.json'
$base = 'report/shape_trials/direction_amplitude_abba_20261201'
$out = Join-Path $base 'run7'
$log = Join-Path $base 'run7_chain_console.log'
$probeLog = Join-Path $base 'run7_probe.log'
$captureLog = Join-Path $base 'run7_capture.log'
$analysisLog = Join-Path $base 'run7_analysis.log'
$stabilityJson = Join-Path $out 'frame_stability.json'
# 用户指定：直接使用已采集的 0.08 ms 暗场（mean/std npz，load_dark 可直接读 mean）。
$darkDir = 'data/ccd_configs/ccd/FJB24112232/darks/dark-exp-0.08ms.npz'
$session = 'e1_run7_20261203'
$probeRoot = Join-Path $root 'data/debug/optical_path_probe/e1_run7_20261203'

function Write-Chain {
    param([string]$Text)
    $line = '[{0}] {1}' -f (Get-Date -Format 'yyyy-MM-ddTHH:mm:sszzz'), $Text
    Write-Host $line
    Add-Content -LiteralPath $log -Value $line -Encoding utf8
}

if (-not (Test-Path -LiteralPath $py)) { Write-Host "STOP: 找不到 python $py"; exit 2 }
if (-not (Test-Path -LiteralPath $base)) { Write-Host "STOP: 找不到报告目录 $base"; exit 2 }
if (Test-Path -LiteralPath $out) { Write-Host "STOP: $out 已存在，采集需新目录"; exit 2 }
Set-Content -LiteralPath $log -Value '' -Encoding utf8

Write-Chain '=== 运行前必须人工确认（未确认请勿继续）==='
Write-Chain '  1. SLM #1 控制器已上电、状态正常，driveboardID / ReadSU 可读；'
Write-Chain '  2. 光路无遮挡（Step 2 暗场需人工遮挡后再放开）；'
Write-Chain '  3. 无其他车道占用 SLM #1 / Daheng CCD（bench.lock 不存在）；'
Write-Chain '  4. 已按 Step 2 提示人工补采 0.08 ms 暗场。'
Write-Chain ('  本链：Step 1 探针占设备；Step 2 人工暗场；Step 3 采集占设备；Step 4 纯离线。')

# ---------- Step 1: 六步光路探针（占用 SLM #1 + Daheng CCD）----------
Write-Chain '=== [Step 1/4] 六步光路探针（占用 SLM #1 + Daheng CCD）==='
& $py scripts/slm/probe_optical_path_validity.py --session $session --slm-number 1 --cam-id 0 --bit-depth 12 --wait-until-idle 180 *>&1 | Tee-Object -FilePath $probeLog | Tee-Object -FilePath $log -Append
$probeCode = $LASTEXITCODE
Write-Chain "[probe] exit=$probeCode"
if ($probeCode -ne 0) { Write-Chain 'STOP: 探针失败/判定非 ok'; exit $probeCode }

# 离线核对探针记录（只读 JSON，不碰设备）：driveboardID / ReadSU / 调制判定。
$records = @(Get-ChildItem -LiteralPath $probeRoot -Recurse -Filter 'optical_path_probe.json' -ErrorAction SilentlyContinue | Sort-Object LastWriteTime)
if ($records.Count -eq 0) {
    Write-Chain "STOP: 找不到探针记录 $probeRoot/**/optical_path_probe.json"
    exit 3
}
$probeRecord = $records[-1].FullName
Write-Chain "[probe] 核对最新记录: $probeRecord"
# 注意：run6 探针记录里 drive_board_id / readsu_status_at_open 亦为 null（同类时序虚警，
# 最终 driveboardID 在采集日志读到），故这两项只告警不硬停；调制判定 verdict.state=ok 才是硬门禁。
$probeCheck = "import json,sys; r=json.load(open(sys.argv[1],encoding='utf-8')); s=r.get('device',{}).get('slm',{}); v=r.get('verdict',{}); dbid=s.get('drive_board_id'); readsu=s.get('readsu_status_at_open'); print('drive_board_id=',dbid); print('readsu_status_at_open=',readsu); print('verdict.state=',v.get('state')); print(('WARN: 探针记录 driveboardID/ReadSU 读不到（run6 同类时序虚警，最终 ID 在采集日志读到），请人工核对采集日志' if (not dbid or readsu!=0) else 'OK: driveboardID/ReadSU 可读')); assert v.get('state')=='ok','探针判定非 ok: '+str(v.get('reasons'))"
& $py -c $probeCheck $probeRecord *>&1 | Tee-Object -FilePath $log -Append
$checkCode = $LASTEXITCODE
if ($checkCode -ne 0) { Write-Chain 'STOP: 探针调制判定非 ok'; exit $checkCode }
Write-Chain '[probe] 已确认调制（verdict.state=ok）；driveboardID/ReadSU 见上方核对结果'

# ---------- Step 2: 补采 0.08 ms 暗场（人工步骤，本链不占设备）----------
Write-Chain '=== [Step 2/4] 补采 0.08 ms 暗场（人工步骤，不自动占设备）==='
if (Test-Path -LiteralPath $darkDir) {
    Write-Chain "[dark] 已存在同曝光暗场目录: $darkDir（人工 Step 2 已完成）"
} else {
    Write-Chain '[dark] STOP: 尚未补采 0.08 ms 暗场。脚本不能无人值守代跑：'
    Write-Chain '  capture_dark_flat_baselines.py 要求人工遮挡光路并显式 --beam-blocked，'
    Write-Chain '  且 --out 必须是新目录；故此处只给命令，由操作员在另一终端执行。'
    Write-Chain ('  命令：& ''{0}'' scripts/slm/capture_dark_flat_baselines.py --out {1} --exposure-ms 0.08 --condition dark --beam-blocked --slm-number 1 --cam-id 0 --execute' -f $py, $darkDir)
    Write-Chain '  产出目录内 frames/*.npy 或 dark_calib_*.npz 可直接作为 Step 4 的 --dark 入参。'
    Write-Chain '  完成后重跑本链（run7 目录须仍不存在）。'
    exit 3
}

# ---------- Step 3: run7 采集 @ 0.08 ms（占用 SLM #1 + Daheng CCD）----------
Write-Chain '=== [Step 3/4] run7 采集 @ 0.08 ms（占用 SLM #1 + Daheng CCD）==='
Write-Chain '[capture] 采集沿用 run3/run4 无 piston 探针约定；capture 脚本未改动'
Write-Chain '[capture] 探针刚 close SLM：持锁空等 200 s 后再开 SLM（防假死，不可省）'
& $py scripts/slm/direction_amplitude_abba_capture_20261201.py --design $design --out $out --exposure-lock-ms 0.08 --post-acquire-delay-s 200 --wait-until-idle 180 --execute *>&1 | Tee-Object -FilePath $captureLog | Tee-Object -FilePath $log -Append
$capCode = $LASTEXITCODE
Write-Chain "[capture] exit=$capCode"
if ($capCode -ne 0) { Write-Chain 'STOP: capture failed'; exit $capCode }

# 探针记录里 driveboardID 可能为 null（已知时序虚警），在采集日志里补确认最终读到的 ID。
$capText = Get-Content -LiteralPath $captureLog -Raw -Encoding utf8
if ($capText -match 'driveboardID[^\r\n]*') {
    Write-Chain ("[capture] " + $Matches[0].Trim())
} else {
    Write-Chain '[capture] WARN: 采集日志未见 driveboardID，请人工核对 SLM 控制器面板/驱动读数'
}

# ---------- Step 4: 离线判读 + 帧间质检门禁（纯离线，不占设备）----------
Write-Chain '=== [Step 4/4] 离线判读 + 帧间质检门禁（不占设备）==='
# 必须先跑 analysis 产出 amplitude_abba_analysis.json：帧稳定性脚本从它读取 origin_xy / crop。
& $py scripts/slm/direction_amplitude_abba_analysis_20261201.py --run $out --design $design --dark $darkDir *>&1 | Tee-Object -FilePath $analysisLog | Tee-Object -FilePath $log -Append
$anaCode = $LASTEXITCODE
Write-Chain "[analysis] exit=$anaCode"
if ($anaCode -ne 0) { Write-Chain 'STOP: analysis failed'; exit $anaCode }

# 采集后质检门禁：analysis JSON 已就位，--strict 下任一帧间稳定性 FAIL 即退出 2，拦截低质量数据（β 不采信）。
Write-Chain '[qc] 采集后帧间稳定性门禁（--frame-stability-max 0.03 --strict）'
& $py scripts/slm/abba_frame_stability_20261203.py --run $out --frame-stability-max 0.03 --strict --json $stabilityJson *>&1 | Tee-Object -FilePath $log -Append
$qcCode = $LASTEXITCODE
Write-Chain "[qc] exit=$qcCode"
if ($qcCode -ne 0) { Write-Chain 'STOP: 帧间稳定性门禁未通过（数据不可用于判读，先排查 SLM 相位保持/控制器状态）'; exit $qcCode }

# 帧间质检汇总表（便于人工查看各项 peak/sum/noise）
& $py scripts/slm/abba_frame_stability_20261203.py --run $out --frame-stability-max 0.03 *>&1 | Tee-Object -FilePath $log -Append
$fsCode = $LASTEXITCODE
if ($fsCode -ne 0) { Write-Chain "STOP: 帧间质检汇总失败 exit=$fsCode"; exit $fsCode }

Write-Chain 'RUN7 CHAIN COMPLETE — SLM #1 / CCD 已释放关闭（激光如为常亮则按实验室规程关闭）'
