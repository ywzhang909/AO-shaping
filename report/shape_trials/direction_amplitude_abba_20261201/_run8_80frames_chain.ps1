# run8 补采链（2026-12-04）：80 帧/探针 @ 0.08 ms + compresslevel 1
#
# 背景（与 run6/run7 的关系）：
#   run6（5 帧）采集 exit 全 0、设备释放正常，但 diff_snr 崩到 1.2–2.6；
#   run7（5 帧）重采 + 帧间稳定性门禁后结构一致。用**最新估计器**在两份原始数据上
#   重跑离线判读（产物见 replay_20261204/，原始数据未改）得到 18 块的帧预算：
#     - 9/18 块两次都是 template_mismatch（cosine<0.8）→ 体制/前向模型失配，加帧救不动；
#     - 其余 9 块是 low_confidence → 加帧可救；80 帧能达 diff_snr≥6 的是其中 4 块
#       （128 帧 8/9，160 帧 9/9）。
#   故 run8 采用用户确认的 **80 帧/探针**：目的是把「SNR 不足」与「模板失配」分离，
#   不是让 run6「通过」。L2（体制改变/模板失配）未排除前，run6/run7/run8 均不作
#   成功/失败定论；判据不得为通过而放宽。
#
# 硬件占用时间压缩（本链核心改动）：
#   - npz 写盘与硬件占用解耦：`_DatasetWriter` 现支持 workers / compresslevel。
#   - 采用 `--dataset-workers 1 --dataset-compresslevel 1`。
#     基准（Temp/opencode/npz_bench_real.py，全幅 CCD 类载荷）：
#       级别 0：1.5 s、731.8 MB、18.7 ms/帧（不压缩，磁盘换时间）
#       级别 1：11.3 s、156.9 MB、141.7 ms/帧 ← 本链采用
#       级别 3：21.7 s、135.1 MB、271.0 ms/帧（超出硬件窗口，不可用）
#       级别 6（旧默认）：约 94 s/探针，会通过队列反压拖慢硬件采集
#     workers=2 无收益（zlib 单流持 GIL），反慢 5–10%，故保持 1。
#   - 硬件窗口：80 帧 × 92.4 ms ≈ 7.4 s 采集 + 参考帧 + 稳定门，合计约 17.2 s/探针；
#     级别 1 写盘 11.3 s 落在窗口内（余 5.9 s），不再反压。86 探针总占用约 25 min。
#     （92.4 ms/帧为 run7 manifest 实测；8.17 s 是 5 帧时的探针周期，80 帧时写盘已是瓶颈
#       前的主导项之一，需以 run8 实测 manifest 复核，不在此预先承诺。）
#   - 磁盘：约 15 GB（86 × ~173 MB，全幅 1944×2592 uint16）；D: 剩余约 158 GB，充裕。
#
# 运行前必须人工确认（脚本启动即 echo，未确认请勿继续）：
#   1. SLM #1 控制器已上电、状态正常，driveboardID / ReadSU 可读（ReadSU=-1000 假死只能手动重启）；
#   2. 光路无遮挡；如需补采暗场须人工遮挡后再放开；
#   3. 无其他车道占用 SLM #1 / Daheng CCD（bench.lock 不存在）；
#   4. 0.08 ms 暗场 $dark 已存在（run7 同款，沿用判读口径一致）。
#
# 设备占用声明（本链顺序执行，任何时刻只有一段占设备）：
#   Step 1 六步光路探针    -> 占用 SLM #1 + Daheng CCD
#   Step 2 run8 采集       -> 占用 SLM #1 + Daheng CCD（含持锁空等 200 s）
#   Step 3 帧间质检 + 判读 -> 纯离线，不占设备
# 防假死：探针 close SLM 后，capture 以 --post-acquire-delay-s 200 持锁空等满 200 s
#   才开 SLM（硬件纪律 200 s 下限），不可省；沿用 run6/run7 链做法。
# 采集约定：run3/run4 无 piston 探针约定不变；--design / 曝光档 / 种子与 run6/run7 一致，
#   只有 --frames 与写盘级别不同。run6/run7 原始数据只读，run8 写入新目录。
# 结束后 SLM #1 / CCD 正常释放关闭；激光如为常亮则由用户按实验室规程关闭。
#
# ⚠️ 运行方式（踩过的坑，2026-12-04）：**不要**在外层再用 Tee-Object 写同名
#   `run8_chain_console.log`。本链自己用 Set-Content/Add-Content 独占该文件，
#   外层持有句柄会导致链内每次 Add-Content / Out-File 报
#   "The process cannot access the file ... because it is being used by another process"，
#   随后 Step 1 探针的 Tee-Object 打开失败、管线中止，探针在相机注册阶段被杀，
#   表现为 `exit=-1` 的**假失败**（并未真的占用设备）。
#   正确做法：`& _run8_80frames_chain.ps1`（不加 tee），或 tee 到**别的**文件名。
$ErrorActionPreference = 'Continue'
$root = 'D:\Projects\TIFO\AO-shaping'
Set-Location $root
$py = Join-Path $root '.venv\Scripts\python.exe'
$design = 'report/shape_trials/direction_abba_20261201/direction_design.json'
$base = 'report/shape_trials/direction_amplitude_abba_20261201'
$out = Join-Path $base 'run8'
$log = Join-Path $base 'run8_chain_console.log'
$probeLog = Join-Path $base 'run8_probe.log'
$captureLog = Join-Path $base 'run8_capture.log'
$analysisLog = Join-Path $base 'run8_analysis.log'
$stabilityJson = Join-Path $out 'frame_stability.json'
# 沿用 run7 的同曝光暗场（mean/std npz，load_dark 直接读 mean），保证判读口径一致。
$dark = 'data/ccd_configs/ccd/FJB24112232/darks/dark-exp-0.08ms.npz'
$session = 'e1_run8_20261204'
$probeRoot = Join-Path $root 'data/debug/optical_path_probe/e1_run8_20261204'
$frames = 80

function Write-Chain {
    param([string]$Text)
    $line = '[{0}] {1}' -f (Get-Date -Format 'yyyy-MM-ddTHH:mm:sszzz'), $Text
    Write-Host $line
    Add-Content -LiteralPath $log -Value $line -Encoding utf8
}

if (-not (Test-Path -LiteralPath $py)) { Write-Host "STOP: 找不到 python $py"; exit 2 }
if (-not (Test-Path -LiteralPath $base)) { Write-Host "STOP: 找不到报告目录 $base"; exit 2 }
if (Test-Path -LiteralPath $out) { Write-Host "STOP: $out 已存在，采集需新目录（不复用 run6/run7）"; exit 2 }
if (-not (Test-Path -LiteralPath $dark)) { Write-Host "STOP: 找不到同曝光暗场 $dark"; exit 2 }
$freeGB = [math]::Round((Get-PSDrive D).Free / 1GB, 1)
if ($freeGB -lt 25) { Write-Host "STOP: D 盘剩余 $freeGB GB，不足以容纳 run8（需约 15 GB + 余量）"; exit 2 }
Set-Content -LiteralPath $log -Value '' -Encoding utf8

Write-Chain '=== 运行前必须人工确认（未确认请勿继续）==='
Write-Chain '  1. SLM #1 控制器已上电、状态正常，driveboardID / ReadSU 可读；'
Write-Chain '  2. 光路无遮挡；'
Write-Chain '  3. 无其他车道占用 SLM #1 / Daheng CCD（bench.lock 不存在）；'
Write-Chain ('  4. 同曝光暗场已就位: ' + $dark)
Write-Chain ('  本链：Step 1 探针占设备；Step 2 采集占设备（' + $frames + ' 帧/探针）；Step 3 纯离线。')
Write-Chain ('  D 盘剩余 ' + $freeGB + ' GB；run8 预计写盘约 15 GB。')

# ---------- Step 1: 六步光路探针（占用 SLM #1 + Daheng CCD）----------
Write-Chain '=== [Step 1/3] 六步光路探针（占用 SLM #1 + Daheng CCD）==='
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
# run6/run7 探针记录里 drive_board_id / readsu_status_at_open 为 null（同类时序虚警，
# 最终 driveboardID 在采集日志读到），故这两项只告警不硬停；verdict.state=ok 才是硬门禁。
$probeCheck = "import json,sys; r=json.load(open(sys.argv[1],encoding='utf-8')); s=r.get('device',{}).get('slm',{}); v=r.get('verdict',{}); dbid=s.get('drive_board_id'); readsu=s.get('readsu_status_at_open'); print('drive_board_id=',dbid); print('readsu_status_at_open=',readsu); print('verdict.state=',v.get('state')); print(('WARN: 探针记录 driveboardID/ReadSU 读不到（run6/run7 同类时序虚警，最终 ID 在采集日志读到），请人工核对采集日志' if (not dbid or readsu!=0) else 'OK: driveboardID/ReadSU 可读')); assert v.get('state')=='ok','探针判定非 ok: '+str(v.get('reasons'))"
& $py -c $probeCheck $probeRecord *>&1 | Tee-Object -FilePath $log -Append
$checkCode = $LASTEXITCODE
if ($checkCode -ne 0) { Write-Chain 'STOP: 探针调制判定非 ok'; exit $checkCode }
Write-Chain '[probe] 已确认调制（verdict.state=ok）；driveboardID/ReadSU 见上方核对结果'

# ---------- Step 2: run8 采集 80 帧/探针 @ 0.08 ms（占用 SLM #1 + Daheng CCD）----------
Write-Chain ('=== [Step 2/3] run8 采集 ' + $frames + ' 帧/探针 @ 0.08 ms（占用 SLM #1 + Daheng CCD）===')
Write-Chain '[capture] 采集沿用 run3/run4 无 piston 探针约定；--design/曝光/种子与 run6/run7 一致'
Write-Chain '[capture] 写盘: --dataset-workers 1 --dataset-compresslevel 1（级别 6 的 94 s/探针反压已消除）'
Write-Chain '[capture] 探针刚 close SLM：持锁空等 200 s 后再开 SLM（防假死，不可省）'
& $py scripts/slm/direction_amplitude_abba_capture_20261201.py --design $design --out $out --frames $frames --dataset-workers 1 --dataset-compresslevel 1 --exposure-lock-ms 0.08 --post-acquire-delay-s 200 --wait-until-idle 180 --execute *>&1 | Tee-Object -FilePath $captureLog | Tee-Object -FilePath $log -Append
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

# ---------- Step 3: 帧间质检门禁 + 离线判读（纯离线，不占设备）----------
Write-Chain '=== [Step 3/3] 帧间质检门禁 + 离线判读（不占设备）==='
# 必须先跑 analysis 产出 amplitude_abba_analysis.json：帧稳定性脚本从它读取 origin_xy / crop。
& $py scripts/slm/direction_amplitude_abba_analysis_20261201.py --run $out --design $design --dark $dark *>&1 | Tee-Object -FilePath $analysisLog | Tee-Object -FilePath $log -Append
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

Write-Chain 'RUN8 CHAIN COMPLETE — SLM #1 / CCD 已释放关闭（激光如为常亮则按实验室规程关闭）'
Write-Chain '下一步：读 amplitude_abba_analysis.json 的 beta_state / frame_budget，区分 low_confidence 与 template_mismatch；'
Write-Chain '  L2（体制改变/模板失配）未排除前，run8 不作成功/失败定论。'
