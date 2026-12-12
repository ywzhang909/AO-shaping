# 执行证据

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **运行环境**: 离线；本方向完整执行命令与退出码记录
> **说明**: 仅记录实际执行证据；硬件占用与释放另见主报告。
<!-- provenance:end -->

## 离线生成

```powershell
uv run python -m scripts.slm.target_phase_predict_20261211 --observation-phase data/debug/target_phase_offzero_20261211/phases/cross_transfer_phase_rad.npy --observation-frame data/debug/target_phase_offzero_20261211/live/plan/cross_transfer_frame.npy --reference-flat data/debug/target_phase_offzero_20261211/live/flat/exposure_flat.npy --out-dir data/debug/target_phase_tool_20261211/phases --device cuda
```

退出码 0。2026-12-11 14:30:29 +08:00 完成十字和星形的迁移 60 步、反演 220 步。先前相同命令因后台超时设为 1 s 被终止，退出码 143；未据此声明成功，随后以 600000 ms 超时完整重跑成功。

## 定向核验

```powershell
uv run pytest tests/ao_shaping/scripts/test_target_phase_predict_20261211.py -q
```

退出码 0，`5 passed in 2.88s`，0 failed。

```powershell
uv run ruff check scripts/slm/target_phase_predict_20261211.py tests/ao_shaping/scripts/test_target_phase_predict_20261211.py
```

退出码 0，`Ruff: No issues found`。

```powershell
uv run python -m scripts.slm.target_phase_tool_audit_20261211 --plates-dir data/debug/target_phase_tool_20261211/phases --out data/debug/target_phase_tool_20261211/plate_audit.json --figure report/shape_trials/target_phase_tool_20261211/figures/target_phase_20261211.png
```

退出码 0，`files_passed=17 files_failed=[] plate_roundtrips_passed=4`；观测重建 Pearson `0.6907825946726849`、总光量比 `0.9999999999999959`。

## 旧新口径复算与独立验证

```powershell
.venv\Scripts\python.exe scripts\slm\target_phase_metric_adapter_20261211.py
.venv\Scripts\python.exe -m pytest tests\ao_shaping\scripts\test_target_phase_metric_adapter_20261211.py -q
.venv\Scripts\ruff.exe check scripts\slm\target_phase_metric_adapter_20261211.py tests\ao_shaping\scripts\test_target_phase_metric_adapter_20261211.py
```

三条命令退出码均为 0。复算生成 `metrics_old_new.csv`、`frozen_sources.csv` 和 `metrics_summary.json`；定向测试 `14 passed in 3.03s`、0 failed；ruff `All checks passed!`。实际采用全帧分母 `76532272.0`，十字/星形平场核心均值分别为 `15.098573409336012` / `15.104507607940072`，三项与参考帧复算完全一致。

## 统一验证与既有缺口

```powershell
uv run pytest tests/ao_shaping/scripts/test_target_phase_predict_20261211.py tests/ao_shaping/scripts/test_target_phase_metric_adapter_20261211.py tests/ao_shaping/scripts/test_target_phase_tool_capture_20261211.py -q
uv run ruff check scripts/slm/target_phase_predict_20261211.py scripts/slm/target_phase_metric_adapter_20261211.py scripts/slm/target_phase_tool_capture_20261211.py scripts/slm/target_phase_tool_audit_20261211.py tests/ao_shaping/scripts/test_target_phase_predict_20261211.py tests/ao_shaping/scripts/test_target_phase_metric_adapter_20261211.py tests/ao_shaping/scripts/test_target_phase_tool_capture_20261211.py
uv run python scripts/slm/target_phase_tool_capture_20261211.py --plates-dir data/debug/target_phase_tool_20261211/phases --dry-run
```

收口版本三条命令退出码均为 0：`31 passed in 3.22s`、0 failed；`Ruff: No issues found`；dry-run 逐项校验灰度盘/弧度盘/目标/种子并打印正式采集命令，未打开设备或取得锁。采集层已固化 12 项定向测试，包括锁所有权、灰度直接回放、曝光搜索观测保存、设备身份和退出复位顺序。

```powershell
uv run pytest tests/ao_shaping/scripts/test_target_phase_predict_20261211.py tests/ao_shaping/scripts/test_target_phase_metric_adapter_20261211.py tests/ao_shaping/scripts/test_target_phase_tool_capture_20261211.py tests/ao_shaping/scripts/test_report_provenance.py -q
```

退出码 1，`1433 passed, 2 failed in 17.89s`。两项失败均为已有的其他车道报告未注册：`report/shape_trials/target_phase_offzero_20261211/commands.md` 和 `report/shape_trials/target_phase_predicted_figures_20261211/README.md`。本车道不修改这两份报告，也不将该结果包装为全局通过。

```powershell
uv run python scripts/sync_report_provenance.py
uv run python scripts/sync_report_provenance.py --check
```

退出码均为 0。同步只更新本车道两份报告的溯源块及总索引；检查 `headers updated: 0`、`check: clean`。上面两份其他报告以 `UNREGISTERED (2)` 提示，不造成此检查命令非零，独立 pytest 的两项失败如实保留。

```powershell
uv run python scripts/report/render_report_artifact.py report/shape_trials/target_phase_tool_20261211/README.md
```

退出码 0，`图片: 内联 1 张 / 1.71 MB, 未内联 0 张`。本机呈现页已发布，不替代数据证据。

## 知识图谱

```powershell
graphify query "target_phase offzero phase inversion bench plates ramp_matrix"
```

退出码 0。此前 `uvx graphify query "target_phase offzero phase inversion bench plates ramp_matrix"` 退出码 1，提示没有可解析的 graphify 发布包；改用已安装的 `graphify` 命令完成查询。

```powershell
graphify update .
```

退出码 0。关键输出：`Incremental: re-extracting 21 of 5213 scanned files`；`Rebuilt: 82043 nodes, 194726 edges, 2024 communities`；`Code graph updated`。社区名待语义刷新及保留 6 个仍在磁盘节点的提示原样保留，未启动需要 LLM 的命名任务，未提交忽略的图谱产物。

## 环境边界

只读临时核验首次使用 context-mode 的默认 Python，退出码 1：系统 Python 3.15 与系统 NumPy 的 cp314 扩展不兼容。本项目的 `uv run` 环境正常，未修改系统依赖。随后以本项目 `uv run` 运行正式核验成功。

## 最终图谱与离线提交

```powershell
graphify update .
```

收口代码再次更新退出码 0，关键输出 `Rebuilt: 82084 nodes, 194834 edges, 2162 communities`、`Code graph updated`。

离线里程碑提交为 `5b01b7f4`，`git show --stat --oneline HEAD` 确认 12 个本车道路径，`git diff --cached --name-only` 为空。提交时使用 `git commit -F C:/Users/zhangh/AppData/Local/Temp/opencode/target_phase_tool_commit.txt --only --`，后接本车道 12 个明确路径；未提交他人文件，未 push。

## 硬件停止与释放证据

```powershell
uv run python scripts/slm/target_phase_tool_capture_20261211.py --plates-dir data/debug/target_phase_tool_20261211/phases --out-dir data/debug/target_phase_tool_20261211/capture --wait-until-idle 900 --post-acquire-delay-s 210
```

后台执行工具报告退出码 1。2026-12-11 17:13:03 +08:00 关键输出：

```text
[device] SLM -10002/未找到USB设备，只判一次不重试: SantecError: 无法打开SLM #1 (错误码: -10002, 未找到USB设备，请检查设备电源和连接)
```

只读核验 `data/debug/target_phase_tool_20261211/capture/device_release.json`：

```text
released_at_utc=2026-12-11T09:13:03Z
devices.slm.opened=false
devices.camera.opened=true
devices.camera.closed=true
closed_normally=true
close_errors=[]
lock_released=true
capture_complete=false
```

相机正常关闭，自有锁正常释放；SLM 未成功打开，未显示相位。`capture_manifest.json` 的 `frames=[]`、`frozen_denominators=null`。仓库根 `bench.lock` 不存在。此次设备打开失败后未再探针、未再重试，0 张新实测帧，未生成任何虚构机上指标。

## 用户确认设备上电后的独立采集

首次停止后，用户确认 SLM、激光已上线并明确授权重新采集；保留首次失败目录，新任务另存以下目录：

```powershell
uv run python scripts/slm/target_phase_tool_capture_20261211.py --plates-dir data/debug/target_phase_tool_20261211/phases --out-dir data/debug/target_phase_tool_20261211/capture_retry --wait-until-idle 900 --post-acquire-delay-s 210
```

退出码 1。2026-12-11 17:20:42 +08:00 关键输出：`[gate] 曝光窗口未收敛（8 次尝试）: 最后 peak=44 sat=0`。曝光读回依次为 0.2、0.279、0.39、0.545、0.763、1.068、1.495、2.093 ms；峰值依次为 36、40、44、46、37、40、37、44；饱和像素均为 0。

只读核验第二次任务清单及释放记录，退出码 0：`identity.pass=true`、`capture_complete=false`、`plan_results=null`、`frozen_denominators=null`；11 张完整 CCD 帧与 11 张实际下发灰度盘共 22 项 SHA256，`22 passed, 0 failed`。未进入新盘对照，无实测收益判决。

释放记录 `released_at_utc=2026-12-11T09:20:42Z`：`shutdown.slm_flat_gray0.ok=true`；`devices.slm.closed=true`；`devices.camera.closed=true`；`lock_released=true`；`close_errors=[]`。顺序为灰0 → SLM close → camera close → 自有锁释放，根 `bench.lock` 不存在。曝光门禁停止后没有再开设备。

## 曝光响应的只读分支核验

```powershell
uv run python data/debug/target_phase_tool_20261211/exposure_review/review_exposure.py
```

退出码 0，8 张原始帧全部读取成功，0 项读取失败。逐档 max/mean 已在正文表格记录；关键输出：

```text
attempt_08_flat.npy exp=2.093 max=44.000 mean=15.192 min=5.000
peak fit: slope=0.7205/unit intercept=39.885 R2=0.0159
peak max/min=1.278 | exposure max/min=10.465
mean fit: slope=0.1499/unit intercept=14.890 R2=0.9360
```

输出 JSON 和 PNG 均位于 `data/debug/target_phase_tool_20261211/exposure_review/`；PNG 已检查可读并复制到报告的 `figures/peak_vs_exposure_20261211.png`。峰值近常量，不支持按 44/2.093 斜率穿过原点外推。按用户分支停止，未打开设备、未进行 100–300 ms 重试；EE_ROI / 核心 CV / Pearson 均无新增实测值。`raw_manifest.json` 没有 mean 字段，第 8 张原始数组均值为 15.192395960346492，未复现转述的 0.313。

## 确认出光后的第 1 步现场探测

```powershell
uv run python scripts/slm/target_phase_exposure_probe_20261211.py --out-dir data/debug/target_phase_tool_20261211/exposure_probe_live --exposures 0.2 2 20 --strong-low-ms 0.05 --wait-until-idle 900 --post-acquire-delay-s 210
```

退出码 0，`strong_saturated pass=True`。构造相机前显式 `AO_DAHENG_MAX_EXPOSURE_MS=300`，结束恢复；设备读回量程 0.02–1000 ms，身份全部匹配。首档 0.2 ms 峰值 4095、均值 15.605678321711629、饱和 100；改采 0.05 ms 峰值 2951、均值 15.110117431603413、饱和 0；两次曝光读回均等于请求，按预定分支不采 2 / 20 ms。

原始两帧重新加载核验 max / mean / saturated_px 与清单一致，2 项 SHA256 通过、0 项失败。`released_at_utc=2026-12-11T12:30:12Z`；灰0复位、SLM close、camera close、锁释放全部成功，`close_errors=[]`，根锁不存在。本任务仅做第 1 步，没有目标对照。

离线实现证据（均退出 0）：`ruff check scripts/slm/target_phase_exposure_probe_20261211.py tests/ao_shaping/scripts/test_target_phase_exposure_probe_20261211.py` 输出 `All checks passed!`；`.venv\Scripts\python.exe -m pytest tests/ao_shaping/scripts/test_target_phase_exposure_probe_20261211.py -q` 输出 `8 passed in 3.09s`。主会话同正式命令加 `--dry-run` 退出 0，明确不取锁、不打开设备。

## 第 2 步逐盘与共同曝光采集

### 冻结401²与外推平场分母的最终离线裁定

```powershell
uv run python scripts/slm/target_phase_extrapolated_verdict_20261212.py --run-dir data/debug/target_phase_tool_20261211/pair_capture_converged_retry_20261212 --plates-dir data/debug/target_phase_tool_20261211/phases --out-dir data/debug/target_phase_tool_20261211/extrapolated_verdict_20261212
```

主会话执行退出码0，关键输出为`cross k=42.5294 反演未胜（负结果）`与`star k=42.5294 反演未胜（负结果）`，正式结果标签为`frozen_401_primary_authorized`。本命令仅访问已存输入和派生输出，不开设备、不取锁。两侧成形帧均为1.446ms实测；平场实测0.034ms，以42.52941176470588倍外推完整未扣减数组。E0从76524003外推为3254520833.4705877，明确是推断分母而非实测同曝光。

主值为冻结401×401双线性裸box求和，未构造221²替代网格。cross反演/迁移的EE分别4.547753342914268e-5/4.558199734791793e-5、CV分别0.003610714795701085/0.0030029500908000245、Pearson分别-0.021819860625001877/-0.02586870595413935；star对应EE为0.00014754524078063166/0.00014555908664896282、CV为0.0039037953917099694/0.0036380169494982036、Pearson为-0.05282415705203582/-0.05960311977663209。严格联合判定两形状均反演未胜。CV诊断均通过，其余两项未达诊断参照，不作硬停条件。

已执行的定向验证：

```powershell
.venv\Scripts\python.exe -m pytest tests/ao_shaping/scripts/test_target_phase_extrapolated_verdict_20261212.py -q -p no:faulthandler
.venv\Scripts\python.exe -m ruff check scripts/slm/target_phase_extrapolated_verdict_20261212.py tests/ao_shaping/scripts/test_target_phase_extrapolated_verdict_20261212.py
```

退出码均0，关键输出`11 passed`、`All checks passed!`，0失败。五张源帧双清单SHA、网格与目标登记SHA、npz目标一致性均通过。主会话独立检查结果文件中的EE/CV公式与严格三条件联合判定共10项，退出0、失败0，确认四侧CV诊断均通过、两个联合结果均为false。结果JSON存于`data/debug/target_phase_tool_20261211/extrapolated_verdict_20261212/extrapolated_verdict.json`。

正式标签更新后再次执行同一11项测试，由任务队列先准入再运行，退出0、11通过/0失败；仅元数据变化，真实复算数值与此前逐位一致。队列命令如下：

```powershell
$env:ELECTRON_RUN_AS_NODE='1'
& 'C:\Users\zhangh\AppData\Local\Programs\@openchamberelectron\OpenChamber Server.exe' 'C:\Users\zhangh\AppData\Local\Programs\@openchamberelectron\resources\app.asar.unpacked\node_modules\@openchamber\web\build\bin\heavy.cjs' wait 'offline verdict focused tests'
& 'C:\Users\zhangh\AppData\Local\Programs\@openchamberelectron\OpenChamber Server.exe' 'C:\Users\zhangh\AppData\Local\Programs\@openchamberelectron\resources\app.asar.unpacked\node_modules\@openchamber\web\build\bin\heavy.cjs' claim b32d539d-d39c-466a-96f9-8452d92136ce -- .venv/Scripts/python.exe -m pytest tests/ao_shaping/scripts/test_target_phase_extrapolated_verdict_20261212.py -q -p no:faulthandler
```

最终收口命令`uv run python scripts/sync_report_provenance.py --check`退出0，`headers updated: 0`、`check: clean`；另4份其他车道未注册报告提示保持原样。`uv run ruff check scripts/slm/target_phase_extrapolated_verdict_20261212.py tests/ao_shaping/scripts/test_target_phase_extrapolated_verdict_20261212.py`退出0，`Ruff: No issues found`。本车道路径`git diff --check`退出0，无输出。

### 2026-12-12 USB 恢复后真实重采

```powershell
uv run python scripts/slm/target_phase_pair_capture_20261211.py --plates-dir data/debug/target_phase_tool_20261211/phases --out-dir data/debug/target_phase_tool_20261211/pair_capture_converged_retry_20261212 --exposure-start 0.05 --exposure-limit-ms 300 --wait-until-idle 900 --post-acquire-delay-s 210
```

退出码 1，关键输出：`cross: 同曝光 1.061000 ms 的 flat 不合规 (peak=4095 sat=751)，门禁停`。同命令加 `--dry-run` 退出 0。两次写入防撞检查均无活动，设备身份匹配。逐盘实际曝光 / peak / saturated_px：

```text
flat_gray0           0.034 / 3126 / 0
cross_inversion      1.446 / 2685 / 0
cross_transfer_final 1.446 / 2641 / 0
star_inversion       1.446 / 2766 / 0
star_transfer_final  1.446 / 2562 / 0
cross pair inversion 1.061 / 3506 / 0
cross pair transfer  1.061 / 3122 / 0
cross common flat   1.061 / 4095 / 751
```

cross 两侧共同曝光通过，平场未通过；无有效冻结分母，未生成合规三指标/联合判定；star 共同曝光阶段未执行。四套整形盘首两档的单调性异常告警已保留于 manifest，未隐去或用于放宽门禁。

只读核验退出 0：102 项 SHA256 全通过、0 失败；51 CCD 帧均为 uint16、(1944,2592)，峰值/饱和数重载一致，51 路径及51帧哈希各自唯一。释放记录 `released_at_utc=2026-12-12T07:35:31Z`，灰0、SLM close、camera close、lock release 均成功，`close_errors=[]`，根锁不存在。

### 扩展为 16 次搜索后的重采

```powershell
uv run python scripts/slm/target_phase_pair_capture_20261211.py --plates-dir data/debug/target_phase_tool_20261211/phases --out-dir data/debug/target_phase_tool_20261211/pair_capture_converged_retry --exposure-start 0.05 --exposure-limit-ms 300 --wait-until-idle 900 --post-acquire-delay-s 210
```

退出码 1，关键输出：`SLM -10002/未找到USB设备，只判一次不重试`。两次防撞检查均 `candidate_files=0 blocking=false`；相机成功打开，SLM 未打开，0 帧，五盘曝光/共同曝光/分母/三指标均未执行。只读清单核验退出 0：`released_at_utc=2026-12-11T14:46:55Z`，相机 `closed=true`，锁释放成功，根锁不存在，`close_errors=[]`；灰0及 SLM close 因未打开跳过。异常后未重试。

修复验证（退出码均 0）：

```powershell
.venv\Scripts\python.exe -m pytest tests/ao_shaping/scripts/test_target_phase_pair_capture_20261211.py -q
.venv\Scripts\python.exe -m pytest tests/ao_shaping/scripts/test_target_phase_pair_capture_20261211.py tests/ao_shaping/scripts/test_target_phase_exposure_probe_20261211.py tests/ao_shaping/scripts/test_target_phase_tool_capture_20261211.py -q
ruff check scripts/slm/target_phase_pair_capture_20261211.py tests/ao_shaping/scripts/test_target_phase_pair_capture_20261211.py
.venv\Scripts\python.exe scripts/sync_report_provenance.py --check
```

关键输出分别为 `28 passed in 13.63s`、`48 passed in 12.57s`（0 failed）、`All checks passed!`、`check: clean`。同正式采集命令加 `--dry-run`，主会话执行退出 0，显示最多 16 次、2000–3600、饱和 0、不打开设备。

### 防撞修正后重试

```powershell
uv run python scripts/slm/target_phase_pair_capture_20261211.py --plates-dir data/debug/target_phase_tool_20261211/phases --out-dir data/debug/target_phase_tool_20261211/pair_capture_retry --exposure-start 0.05 --exposure-limit-ms 300 --wait-until-idle 900 --post-acquire-delay-s 210
```

退出码 1：`逐盘门禁失败 cross_inversion: 8 次未收敛 (last peak=1068 sat=0)`。两次防撞检查均 `candidate_files=0 blocking=false active_dirs=[]`，设备身份检查通过。flat 请求 0.05 ms → 读回 0.05 ms，峰值 3684；调低请求约 0.035 ms → 读回 0.034 ms，峰值 2556；均无饱和。cross 反演盘各次设备读回曝光 / peak / saturated_px：

```text
0.050 / 153 / 0
0.069 / 190 / 0
0.097 / 239 / 0
0.137 / 334 / 0
0.192 / 418 / 0
0.268 / 557 / 0
0.376 / 830 / 0
0.527 / 1068 / 0
```

后续三盘未采集，无共同曝光、分母及新三指标。只读重载核验退出 0：10 张全帧形状均 (1944,2592)、dtype uint16；20 项文件 SHA256 通过、0 失败。释放记录 `2026-12-11T14:06:13Z`：灰0、SLM close、camera close、lock release 均成功，错误列表为空，根锁不存在。

防撞小修定向验证：`.venv\Scripts\python.exe -m pytest tests/ao_shaping/scripts/test_target_phase_pair_capture_20261211.py -q` 退出 0，`24 passed in 12.76s`；pair / step1 / tool 相关三文件验证退出 0，`44 passed`；ruff 退出 0，`All checks passed!`。主会话上述重试命令加 `--dry-run` 退出 0。

### 首次第 2 步任务（机时冲突）

```powershell
uv run python scripts/slm/target_phase_pair_capture_20261211.py --plates-dir data/debug/target_phase_tool_20261211/phases --out-dir data/debug/target_phase_tool_20261211/pair_capture_live --exposure-start 0.05 --exposure-limit-ms 300 --wait-until-idle 900 --post-acquire-delay-s 210
```

退出码 1，2026-12-11 21:04:52 +08:00 在相机首次打开阶段停止。关键异常：

```text
InvalidAccess: DeviceManager.open_device_by_sn:{-8}
Access denied:{-1005}
When write CCP register,the requested device is denied.
```

此前同命令加 `--dry-run` 退出 0，完成真实盘清单、哈希及几何加载，未开设备。真实任务记录 `exposure_gate={}`、`shapes={}`、`frames=[]`、`capture_complete=false`；0 张新帧，未执行五盘曝光门禁，无共同曝光与三指标结果。没有用先前前置探测的 0.05 ms 冒充本次逐盘合规曝光。

只读核验 `pair_capture_live/device_release.json` 退出 0：`released_at_utc=2026-12-11T13:04:52Z`，相机 `opened=false`、SLM `constructed=false`；灰0、SLM close、camera close 均按未打开状态跳过；`lock_released=true`、`close_errors=[]`，根 `bench.lock` 不存在。异常后未重试打开。

定向实现验证：`.venv\Scripts\python.exe -m pytest tests/ao_shaping/scripts/test_target_phase_pair_capture_20261211.py -q` 退出 0，`16 passed in 13.02s`；相关 pair / step1 / tool 三测试文件联合运行退出 0，`36 passed`；`ruff check scripts/slm/target_phase_pair_capture_20261211.py tests/ao_shaping/scripts/test_target_phase_pair_capture_20261211.py` 退出 0，`All checks passed!`。新入口联合判定为反演 EE↑、CV↓、Pearson↑；旧实现疑似反向 CV 符号保持原样，不据旧符号宣称胜出。

主会话收口复核：

```powershell
uv run pytest tests/ao_shaping/scripts/test_target_phase_pair_capture_20261211.py tests/ao_shaping/scripts/test_target_phase_exposure_probe_20261211.py tests/ao_shaping/scripts/test_target_phase_tool_capture_20261211.py -q
uv run ruff check scripts/slm/target_phase_exposure_probe_20261211.py scripts/slm/target_phase_pair_capture_20261211.py tests/ao_shaping/scripts/test_target_phase_exposure_probe_20261211.py tests/ao_shaping/scripts/test_target_phase_pair_capture_20261211.py
uv run python scripts/sync_report_provenance.py --check
```

退出码均为 0：`36 passed in 14.11s`、0 failed；`Ruff: No issues found`；`headers updated: 0`、`check: clean`。另有其他车道 4 份未注册报告提示，未修改这些报告，也不据此声称全库 provenance 测试通过。

`graphify update .` 退出 0，`Rebuilt: 82326 nodes, 195354 edges, 2043 communities`；`Code graph updated`。未执行需要 LLM 的社区命名刷新。
