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
