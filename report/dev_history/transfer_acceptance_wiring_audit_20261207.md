# 迁移/验收运行管线接入与覆盖审计（2026-12-07）

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **运行环境**: 离线
<!-- provenance:end -->

## 摘要

本轮为纯离线接线审计与回归补强。结论：**F03、F05–F10 所需的生产调用链均已存在**；本轮没有发现“声明了但 CLI/运行路径不可达”的缺口，因此没有向生产代码塞入重复接线。唯一需要修复的是会话级测试的隔离缺陷：`test_acceptance_loop.py` 的 `_session()` 助手沿用生产默认值 `reuse_latest=True`，在存在历史模型时会走光路复用快路径并打开相机/SLM，导致 5 个用例失败且违反纯离线约束。修复后另补 3 个会话级端到端 mock 用例，验证块级 `acceptance_state` 向 `run_success.json` 的传递，以及“缺输入不报成功”。

**未声明设备通过**：本轮未打开 SLM、CCD、激光，未占用设备，未改原始数据、历史报告、冻结阈值或预注册判据。USB 错误码捕获与释放-重开间隔测量仍属硬件接入事项，会话级判决在缺这两项输入时保持 `indeterminate`，不得据此宣称设备收益。

## 1. 范围与约束

- 允许改动的运行路径模块：`src/ao_shaping/tools/slm/transfer/{validate.py,acceptance_state.py,run_success.py,preflight.py,protocol.py}`、必要最小调用方、对应测试、独立新报告。
- 明确不改：`fit.py`、`physical_forward_fit.py`、`scripts/_common/provenance.py`、`report/README.md`、历史报告与冻结阈值。
- 共享工作树存在他车道未提交改动；本轮只改了一个测试文件（`tests/ao_shaping/tools/slm/transfer/test_acceptance_loop.py`，`git diff --stat` 为 68 行新增）。`fit.py`、`scripts/_common/provenance.py`、`report/README.md` 的既有改动未被触碰。
- 报告写在 `../../docs/dev/` 而非 `report/`：`report/` 下新增 Markdown 必须同步 `scripts/_common/provenance.py::REPORTS` 与 `report/README.md`（见 `../../docs/dev/report_provenance.md`），与本轮“禁止改这两个文件”的约束冲突；放在 `../../docs/dev/` 可在守住约束的同时保留独立证据文件。

## 2. F01–F10 逐项结论与证据

原始验收口径见 `report/shape_trials/forward_model_review_20261201/forward_model_review_20261201.md:94–103`。下表“已接线”指从 CLI/运行入口可达且有路径级测试；“无新增接线”表示本轮核实后无需改生产代码，而不是“未做”。

| 项 | 本轮结论 | 生产证据（文件:行号） | 路径级测试证据 |
|---|---|---|---|
| F01 | 已完成，无新增接线 | `to_panel` 铺满映射与传播输入共用；历史实现 | `test_panel_layout.py`（原报告记录 6 项通过）；`audit_run` 复核哈希/几何/载波/填充 |
| F02 | 他车道，无新增接线 | checkpoint 光路指纹与拒绝契约；`fit.py` 属另一车道，本轮未改 | `test_optical_session_layout.py`、`test_optical_session.py`；checkpoint 重载预测回归待该车道合并 |
| F03 | **已接入运行管线**，无重复接线 | `validate.py:1623` 块循环调用 `attach_acceptance_evidence`；`validate.py:255` 调用 `_fixed_aperture_verdict`；`validate.py:190` 定义；`aperture_gate.py:34` 判定窗口来源集合 | `test_acceptance_gate_wiring.py` AST 断言附着先于状态判读；`test_protocol.py`、`test_zero_overlap.py` |
| F04 | 他车道，无新增接线 | 差分指标原语已统一到 `direction_metrics`；`fit.py` 差分监督待该车道 | 原报告 E1/E2 设备证据；本轮未改判据 |
| F05 | **CLI 已接线**，无新增接线 | `fit.py:753` `--learn-psf`、`fit.py:757` `--psf-sigma-init`、`fit.py:759` `--psf-sigma-max`；`fit.py:650–653` 导出 `sigma_ccd_px` 到 `provenance.json` | `tests/ao_shaping/tools/slm/transfer/test_learn_psf.py`（本轮 232 项批次内通过） |
| F06 | **去重原语已接线**，无新增接线 | `utils/image/direction_metrics.py:430` `direction_dedup`；`scripts/slm/direction_abba_design_20261201.py` 为消费入口 | `tests/ao_shaping/utils/image/test_direction_metrics.py`；`tests/ao_shaping/tools/slm/test_transfer_direction.py` |
| F07 | **ABBA 统计已接线**，无新增接线 | `tools/slm/transfer/direction.py:16` `analyze`（`workflow.py` 有 4 处调用）；`scripts/slm/direction_abba_design_20261201.py` 与幅度 ABBA 分析脚本 | `tests/ao_shaping/scripts/test_direction_amplitude_abba_20261201.py`；`test_transfer_direction.py` |
| F08 | **离线比较路径已接线**，无新增接线 | `algorithm/signal_processing/local_residual_models.py` `compare_residual_models`（三种残差族同 split/预算）；`scripts/slm/e3_model_compare_offline_20261202.py:115–118` 产出 JSON/Markdown，`render_markdown` 明示“仅合成数据、无设备” | `tests/ao_shaping/algorithm/test_local_residual_models.py`；模块登记见 `../../docs/dev/module_inventory.md:165` |
| F09 | **阶梯已接线**；本轮补会话级端到端回归 | `acceptance_state.py:63–70` 五态、`79–91` 阶梯；`validate.py::_resolve_acceptance_state` 读独立 CCD 证据；`aperture_gate.py:34` 仅 CCD 来源可推进 | `test_acceptance_state.py`、`test_acceptance_gate_wiring.py`；本轮新增 `test_run_session_serializes_acceptance_evidence_into_run_success` 三场景 |
| F10 | **落盘已接线**；本轮补会话级端到端回归 | `utils/io/run_success.py:297–345` 三段门（rounds>0、无 `-10002`、释放-重开间隔）；缓存收益与设备判决分字段；`workflow.py:739–820` `_write_run_success`，调用点 `915`（复用路径）与 `1758`（常规路径） | `tests/ao_shaping/utils/io/test_run_success.py`（10 项）；`test_run_success_session.py`（9 项）；本轮新增会话级三场景 |

### 2.1 F03 的具体附着点

`validate.py:1623`：

```python
attach_acceptance_evidence(decision, entry, live_row, capture=capture, args=args, shape=shape, block=block, candidate=candidate, objective=objective, centre=centre)
```

`validate.py:255`：

```python
gate = _fixed_aperture_verdict(decision)
```

`test_acceptance_gate_wiring.py` 还用 AST 钉住块循环中“附着证据”在“判读 acceptance state”之前（`attach[0].lineno < resolve[0].lineno`），防止后续重构把门禁架空。

### 2.2 F09/F10 本轮新增的端到端 mock 回归

新增用例 `test_run_session_serializes_acceptance_evidence_into_run_success` 参数化三种块级结果，驱动完整 `run_session` 后读取 `run_success.json`：

| 场景（块级输入） | 期望 `verdict` | 期望 `device.rounds` / `evidence.ccd_blocks` | 判据 |
|---|---|---|---|
| `sequential_ccd` + `acceptance_state="accepted"` | `indeterminate` | 1 / 1 | 独立 CCD 设备证据成立，但 USB 错误码与释放-重开间隔均未采集，缺输入不得报成功 |
| `sequential_ccd` + `acceptance_state="rejected"` | `no_success` | 0 / 0 | 终态 rejected 不可复活；块级 `accepted=False` 不产生设备证据 |
| `model_only` + `acceptance_state="model_pass"` | `no_success` | 0 / 0 | 模型侧判据不冒充独立 CCD 证据 |

三个场景都断言 `evidence.acceptance_states` 原样传递、`evidence.usb_error_codes_captured is False`、`gaps` 含 `usb_error_codes_not_captured` 与 `release_reopen_interval_not_measured`，且 `success is False`。

## 3. 本轮实际改动

仅 `tests/ao_shaping/tools/slm/transfer/test_acceptance_loop.py`：

1. `_session()` 助手增加 `over.setdefault("reuse_latest", False)`：测试默认关闭光路复用，只走 mock 的 capture+fit 管线，避免打开 SLM/CCD，也保证 `seen["fit"]` 如实记录。显式传 `reuse_latest` 的用例不受影响。
2. 新增会话级端到端参数化用例（第 578 行附近），验证 F09 状态向 F10 判决的传递与缺输入不报成功。

`git diff --stat -- tests/ao_shaping/tools/slm/transfer/test_acceptance_loop.py` 输出：`1 file changed, 68 insertions(+)`。

## 4. 验证证据（命令 / 退出码 / 关键输出）

### 4.1 修复前基线（失败）

```powershell
$env:PYTHONPATH=''; .\.venv\Scripts\python.exe -m pytest tests/ao_shaping/tools/slm/transfer/test_acceptance_state.py tests/ao_shaping/tools/slm/transfer/test_acceptance_gate_wiring.py tests/ao_shaping/tools/slm/transfer/test_acceptance_loop.py tests/ao_shaping/tools/slm/transfer/test_run_success_session.py tests/ao_shaping/utils/io/test_run_success.py -q -p no:cacheprovider
```

退出码 `1`，`5 failed, 97 passed`；失败均为 `test_run_session_*` 的 `KeyError: 'fit'`，日志出现“光路复用: 跳过采集+拟合”。

### 4.2 修复后定向批（通过）

```powershell
$env:PYTHONPATH=''; .\.venv\Scripts\python.exe -m pytest tests/ao_shaping/tools/slm/transfer/test_acceptance_state.py tests/ao_shaping/tools/slm/transfer/test_acceptance_gate_wiring.py tests/ao_shaping/tools/slm/transfer/test_acceptance_loop.py tests/ao_shaping/tools/slm/transfer/test_run_success_session.py tests/ao_shaping/utils/io/test_run_success.py -q -p no:cacheprovider
```

退出码 `0`，`102 passed`（追加端到端用例前）；单独跑 `test_acceptance_loop.py` 在追加用例后为 `34 passed`，退出码 `0`。

### 4.3 完整覆盖批（通过）

```powershell
$env:PYTHONPATH=''; .\.venv\Scripts\python.exe -m pytest tests/ao_shaping/tools/slm/transfer/test_acceptance_state.py tests/ao_shaping/tools/slm/transfer/test_acceptance_gate_wiring.py tests/ao_shaping/tools/slm/transfer/test_acceptance_loop.py tests/ao_shaping/tools/slm/transfer/test_run_success_session.py tests/ao_shaping/utils/io/test_run_success.py tests/ao_shaping/tools/slm/transfer/test_protocol.py tests/ao_shaping/tools/slm/transfer/test_zero_overlap.py tests/ao_shaping/tools/slm/transfer/test_learn_psf.py tests/ao_shaping/utils/image/test_direction_metrics.py tests/ao_shaping/tools/slm/test_transfer_direction.py tests/ao_shaping/scripts/test_direction_amplitude_abba_20261201.py tests/ao_shaping/algorithm/test_local_residual_models.py -q -p no:cacheprovider
```

退出码 `0`，`232 passed, 2 warnings`（warning 为 `test_learn_psf.py::test_fit_loss_snapshot_carries_the_physical_model_configuration` 中既有的 numpy 除零 RuntimeWarning，不是失败）。首次尝试曾误写不存在的 `test_preflight_zero_overlap.py`，pytest 以退出码 `4` 报 `file or directory not found`；已从命令中剔除并重在线实现过。

### 4.4 静态检查与知识图谱

```powershell
.\.venv\Scripts\python.exe -m ruff check tests/ao_shaping/tools/slm/transfer/test_acceptance_loop.py
```

退出码 `0`，`All checks passed!`。

```powershell
.\.venv\Scripts\python.exe -m ruff check tests/ao_shaping/tools/slm/transfer/test_acceptance_loop.py tests/ao_shaping/tools/slm/transfer/test_acceptance_state.py tests/ao_shaping/tools/slm/transfer/test_acceptance_gate_wiring.py tests/ao_shaping/tools/slm/transfer/test_run_success_session.py tests/ao_shaping/utils/io/test_run_success.py
```

退出码 `0`，`All checks passed!`。

```powershell
graphify update .
```

退出码 `0`，关键输出：`[graphify watch] Rebuilt: 77522 nodes, 182047 edges, 2198 communities`，`Code graph updated.`。

### 4.5 额外守卫检查（与本轮改动无关的既有失败）

```powershell
$env:PYTHONPATH=''; .\.venv\Scripts\python.exe -m pytest tests/ao_shaping/scripts/test_report_provenance.py -q -p no:cacheprovider
```

退出码 `1`，`2 failed, 1370 passed`。失败仅限 `test_every_report_carries_a_provenance_block` 的两个参数：`report/shape_trials/direction_amplitude_abba_20261201/replay_20261204/run6_analysis_v2.md` 与 `run7_analysis_v2.md`，断言为“没有 `scripts/_common/provenance.py::REPORTS` 条目”。这两个文件在本轮开始前已被他车道修改（初始 `git status --short` 即为 ` M`），且本轮禁止改注册表与 `report/README.md`，故未修；本报告写在 `../../docs/dev/`，不在 `REPORT_DIR.rglob("*.md")` 的扫描集合内，不新增该守卫的失败面。

## 5. 判读边界与仍需硬件事项

- 本轮所有判决来自离线 mock 与既有离线产物；**不构成设备通过、可搬光收益或阈值晋级证据**。
- `run_success.json` 在 USB 错误码未采集时必然带 `gaps` 且判 `indeterminate`/`no_success`；真实设备运行需补：SLM 打开失败错误码采集、释放-重开间隔实测、独立 CCD 证据落盘后再复核 `run_success` 三段门。
- F02 的 checkpoint 重载预测回归依赖 `fit.py` 车道合并；F04 的差分监督同样属该车道；F05 的静态/学习 PSF 同预算复比、F06/F07 的方向冗余与 ABBA 判据晋级均需 E2/E3 实测数据；F08 的三种残差族目前只有合成数据证据。以上均保持“未验证”，不因本轮离线测试通过而升级。
- 光路复用快路径在真实运行中会打开设备；本轮测试已显式关闭它，后续任何实验验证须按 `../../docs/dev/hardware_discipline.md` 与 `libs/skills/ao-optical-path-calibration/SKILL.md` 执行六步探测并记录光路状态。
