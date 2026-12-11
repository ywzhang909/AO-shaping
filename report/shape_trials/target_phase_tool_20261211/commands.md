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
