# dev_history 失败个案台账

> **过程记录**，由 `python scripts/report/extract_failure_notes.py --write` 自动生成，勿手改正文条目；
> 补充经验请写回对应的正式报告，再重跑本脚本。
> **不作为现行结论依据**——每条均回链正式报告与设备任务启动脚本。
> 文档状态：历史冻结（个案事实以来源报告为准）。

共 15 条。

## F-20261207-08 4.5 额外守卫检查（与本轮改动无关的既有失败）

- **日期**：2026-12-07　**状态**：未标注　**证据密度**：2
- **证据来源**：标题信号
- **来源报告**：[transfer_acceptance_wiring_audit_20261207.md](../../../dev_history/transfer_acceptance_wiring_audit_20261207.md)
- **设备任务启动脚本**：`scripts/_common/provenance.py`（正文推断）
- **关联排障条目**：T-devhistory-02, T-devhistory-01

```powershell
$env:PYTHONPATH=''; .\.venv\Scripts\python.exe -m pytest tests/ao_shaping/scripts/test_report_provenance.py -q -p no:cacheprovider
```

退出码 `1`，`2 failed, 1370 passed`。失败仅限 `test_every_report_carries_a_provenance_block` 的两个参数：`report/shape_trials/direction_amplitude_abba_20261201/replay_20261204/run6_analysis_v2.md` 与 `run7_analysis_v2.md`，断言为“没有 `scripts/_common/provenance.py::REPORTS` 条目”。这两个文件在本轮开始前已被他车道修改（初始 `git status --short` 即为 ` M`），且本轮禁止改注册表与 `report/README.md`，故未修；本报告写在 `../../docs/dev/`，不在 `REPORT_DIR.rglob("*.md")` 的扫描集合内，不新增该守卫的失败面。

## F-20261207-07 4.4 静态检查与知识图谱

- **日期**：2026-12-07　**状态**：未标注　**证据密度**：6
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[transfer_acceptance_wiring_audit_20261207.md](../../../dev_history/transfer_acceptance_wiring_audit_20261207.md)
- **设备任务启动脚本**：`scripts/_common/provenance.py`（正文推断）
- **关联排障条目**：T-devhistory-01, T-devhistory-02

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

## F-20261207-06 4.1 修复前基线（失败）

- **日期**：2026-12-07　**状态**：未标注　**证据密度**：2
- **证据来源**：标题信号
- **来源报告**：[transfer_acceptance_wiring_audit_20261207.md](../../../dev_history/transfer_acceptance_wiring_audit_20261207.md)
- **设备任务启动脚本**：`scripts/_common/provenance.py`（正文推断）
- **关联排障条目**：T-devhistory-01, T-devhistory-02

```powershell
$env:PYTHONPATH=''; .\.venv\Scripts\python.exe -m pytest tests/ao_shaping/tools/slm/transfer/test_acceptance_state.py tests/ao_shaping/tools/slm/transfer/test_acceptance_gate_wiring.py tests/ao_shaping/tools/slm/transfer/test_acceptance_loop.py tests/ao_shaping/tools/slm/transfer/test_run_success_session.py tests/ao_shaping/utils/io/test_run_success.py -q -p no:cacheprovider
```

退出码 `1`，`5 failed, 97 passed`；失败均为 `test_run_session_*` 的 `KeyError: 'fit'`，日志出现“光路复用: 跳过采集+拟合”。

## F-20261207-05 8. F01–F10 集成可行性评估

- **日期**：2026-12-07　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[f02_f04_fit_lane_20261207.md](../../../dev_history/f02_f04_fit_lane_20261207.md)
- **设备任务启动脚本**：`scripts/_common/provenance.py`（正文推断）
- **关联排障条目**：T-devhistory-01, T-devhistory-02

F02、F04 的离线代码契约已可合并；`fit.py` 的改动对历史数据集逐位无影响（无 `+/-` 配对即 `differential=None`），因此不阻塞其他车道。与 `parallel_fit` 的监控路径兼容（新增异常已被其 `except (ValueError, FileNotFoundError, ...)` 捕获为 `waiting`）。生产侧“差分监督开关与验收数据绑定”仍待运行管线车道在真实数据上启用；本轮不改默认行为。

## F-20261207-04 6. 既有失败（非本车道，未修）

- **日期**：2026-12-07　**状态**：未标注　**证据密度**：0
- **证据来源**：标题信号
- **来源报告**：[f02_f04_fit_lane_20261207.md](../../../dev_history/f02_f04_fit_lane_20261207.md)
- **设备任务启动脚本**：`scripts/_common/provenance.py`（正文推断）
- **关联排障条目**：T-devhistory-02, T-devhistory-01

`tests/ao_shaping/tools/slm/transfer/test_learn_geometry.py::test_cli_and_fit_outputs_geometry_provenance` 失败于 `AttributeError: 'FakeModel' object has no attribute 'lowfreq_sigma'`（`fit.py:720`）。该访问在 HEAD 中逐字存在（`git show HEAD:...fit.py` 命中同一行），且本车道未改 line 720，故属他车道（lowfreq 相位 DOF）遗留的测试夹具未同步，不在 F02/F04 范围。本轮未修该夹具（避免越界）。

## F-20261207-03 5. 测试与门禁（可核验）

- **日期**：2026-12-07　**状态**：未标注　**证据密度**：12
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[f02_f04_fit_lane_20261207.md](../../../dev_history/f02_f04_fit_lane_20261207.md)
- **设备任务启动脚本**：`scripts/_common/provenance.py`（正文推断）
- **关联排障条目**：T-devhistory-01, T-devhistory-02

工作目录 `D:\Projects\TIFO\AO-shaping`，解释器一律 `uv run --no-sync`（系统 Python 3.15 的 numpy 损坏）。

| 命令 | 退出码 | 结果 |
|---|---|---|
| `uv run --no-sync python -m pytest tests/ao_shaping/tools/slm/transfer/test_fit_f02_f04.py -q --import-mode=importlib` | 0 | `22 passed in 7.04s` |
| `uv run --no-sync python -m pytest tests/.../test_fit_f02_f04.py test_fit_checkpoint_write.py test_parallel_fit.py test_learn_geometry.py test_learn_psf.py test_lowfreq_phase_dof.py test_panel_layout.py -q --import-mode=importlib` | 1 | `1 failed, 62 passed, 2 warnings in 17.50s`（唯一失败为**既有**，见 §6） |
| `uv run --no-sync python -m pytest tests/ao_shaping/test_conventions.py::test_all_ruff_pins_agree_and_are_exact tests/ao_shaping/ml/test_train_cli_runnable.py::test_ruff_excludes_nothing_under_src -q` | 0 | `2 passed in 3.76s` |
| `uv run --no-sync ruff check src/ao_shaping/tools/slm/transfer/fit.py tests/ao_shaping/tools/slm/transfer/test_fit_f02_f04.py` | 0 | `All checks passed!` |
| BOM 检查（读字节） | — | `fit.py: no-BOM CRLF`，`test_fit_f02_f04.py: no-BOM LF` |
| `graphify update .` | 0 | `Rebuilt: 77576 nodes, 182177 edges, 1982 communities`（重提取 3 个变更文件；无冲突） |

## F-20261207-02 2.2 失败闭合

- **日期**：2026-12-07　**状态**：未标注　**证据密度**：0
- **证据来源**：标题信号
- **来源报告**：[f02_f04_fit_lane_20261207.md](../../../dev_history/f02_f04_fit_lane_20261207.md)
- **设备任务启动脚本**：`scripts/_common/provenance.py`（正文推断）
- **关联排障条目**：T-devhistory-02, T-devhistory-01

新增 `_require_physical_checkpoint`（`fit.py:321`），在 `build_fit_model` 读取 checkpoint 前调用（`fit.py:425`）：

- 不存在路径 → `FileNotFoundError`；
- 空目录 / 无 `frozen_parameters.json` 且无 `config.json` → `FileNotFoundError`；
- 目录内出现经验响应产物（`*_probe.npz` 或 `*_arrays.npz`，即 `capture_response`/`response` 的输出）→ `ValueError`，明确不是物理预测模型 checkpoint；
- 独立文件为 `.h5`/`.npz`/`.npy`（如 `zernike_response_matrix` 的 HDF5）→ `ValueError`；
- 合法路径（`frozen_parameters.json` 目录、独立参数 JSON、legacy `config.json` 链）→ 原样返回。

`parallel_fit.poll_once` 的异常捕获已含 `ValueError`/`FileNotFoundError`（`parallel_fit.py:228`），因此经验矩阵或缺失 checkpoint 在监控轮询里表现为 `status="waiting"`，不会崩线程。

## F-20261207-01 2. F02：checkpoint 重载、预测一致性与失败闭合

- **日期**：2026-12-07　**状态**：未标注　**证据密度**：10
- **证据来源**：标题信号
- **来源报告**：[f02_f04_fit_lane_20261207.md](../../../dev_history/f02_f04_fit_lane_20261207.md)
- **设备任务启动脚本**：`scripts/_common/provenance.py`（正文推断）
- **关联排障条目**：T-devhistory-02, T-devhistory-01

### 2.1 配置透传（修复丢字段）

`fit()` 组装模型时把四个物理配置作为 `None` 默认覆盖透传进 `build_fit_model`（`fit.py:700–703`），`run_candidate` 通过 `dict(vars(args), ...)` 一并带入（`fit.py:867`）。`None` 表示取 checkpoint 自身值，显式值则本轮覆盖。

### 2.2 失败闭合

新增 `_require_physical_checkpoint`（`fit.py:321`），在 `build_fit_model` 读取 checkpoint 前调用（`fit.py:425`）：

- 不存在路径 → `FileNotFoundError`；
- 空目录 / 无 `frozen_parameters.json` 且无 `config.json` → `FileNotFoundError`；
- 目录内出现经验响应产物（`*_probe.npz` 或 `*_arrays.npz`，即 `capture_response`/`response` 的输出）→ `ValueError`，明确不是物理预测模型 checkpoint；
- 独立文件为 `.h5`/`.npz`/`.npy`（如 `zernike_response_matrix` 的 HDF5）→ `ValueError`；
- 合法路径（`frozen_parameters.json` 目录、独立参数 JSON、legacy `config.json` 链）→ 原样返回。

`parallel_fit.poll_once` 的异常捕获已含 `ValueError`/`FileNotFoundError`（`parallel_fit.py:228`），因此经验矩阵或缺失 checkpoint 在监控轮询里表现为 `status="waiting"`，不会崩线程。

### 2.3 重载与预测一致性证据

可复现实验（合成、纯离线）：

```
reloaded: 0.25 1.3 center_padded 32
expected: 0.25 1.3 center_padded 32
determinism max|diff|= 0.0
differential on synthetic (no +/- labels): None
```


…（正文截断，完整证据见来源报告）

## F-20261128-03 G 种子载荷被实测轮次覆盖（实验重测暴露的生产 bug，已修）

- **日期**：2026-11-28　**状态**：未标注　**证据密度**：3
- **证据来源**：标题信号
- **来源报告**：[refit_acceleration_profile_20261128.md](../../../dev_history/refit_acceleration_profile_20261128.md)
- **设备任务启动脚本**：`scripts/slm/collect_closed_loop_timing_20261127.py`（正文推断）
- **关联排障条目**：T-devhistory-01, T-devhistory-05

**现象**：§2.3 的 cuda 口径重测从第 4 轮起 `adaptation=failed`，`fit_ms` 只剩 1430–1741 ms
（成功轮次 3028–4565 ms），`rounds.jsonl` 只记 `status` 不记 `AdaptationResult.detail`，
异常文本第一次是丢掉的。

**取证**：
1. 计时脚本的 timeline 现在把 `detail` 一并落盘（`session.json`，schema 不变；回归
   `test_adaptation_event_records_failure_detail`），下次实验不必再猜；
2. 更省的办法是先离线按生产顺序完整重放（`%TEMP%\opencode\refit_sequence_20261128.py`：
   14 行种子 + 逐轮 `forward()` → `refit()` → `add_round()`，cuda），**在同一轮（r04）复现同一失败**，
   异常文本为 `重拟合失败：nonfinite validation quality`。

**根因：样本文件名冲突。**
- `seed_from_source` 把源数据集的 14 行原样复制进会话目录，文件名是 `sample_0000.npz … sample_0013.npz`
  （1 个 `reference_start` + 8 个 `ramp_*` + 5 个 `probe_*`）。
- `add_round` 取号从 `_next_index = 0` 开始，于是 round_01 写 `sample_0000.npz` → **覆盖 `reference_start`**，
  round_02 覆盖 `ramp_x_64_-1`，round_03 覆盖 `ramp_x_64_+1`，以此类推。
- 适配器载荷缓存按**文件名**键（`_remember_sample` / `_samples_for_refit`），先到者占位：缓存里
  `sample_0000` 是 round_01 的实测帧，`sample_0001…0013` 是种子载荷。于是 round_02 的训练行、
  round_03 的验证行实际读到的都是 **ramp 载荷**。
- round_04 第一次把 ramp 载荷带进验证集，该行的 `correlation` 落到零方差除法
  （`np.corrcoef` 的 `invalid value encountered in divide`），`validation_quality` 判非有限并抛
  `nonfinite validation quality` → `status=failed`；round_05–08 每轮再加一个被顶替的行，继续失败。
- 同一污染也解释了 r02/r03 的晋级数字（候选 0.8447 vs 在位 1.1591）：在位基线用的
  `reference_start` 已经是 round_01 的实测帧，不是平场参考。**判据本身「低者优」的问题（§3.F）与它独立。**


…（正文截断，完整证据见来源报告）

## F-20261128-02 D 候选生成设备错配（A 口径暴露的生产 bug，已修）

- **日期**：2026-11-28　**状态**：未标注　**证据密度**：17
- **证据来源**：标题信号
- **来源报告**：[refit_acceleration_profile_20261128.md](../../../dev_history/refit_acceleration_profile_20261128.md)
- **设备任务启动脚本**：`scripts/slm/collect_closed_loop_timing_20261127.py`（正文推断）
- **关联排障条目**：T-devhistory-05, T-devhistory-01

把计算设备改回生产口径后，第一次 cuda 实验重测在第一轮候选就 fault：

```
state=fault  rounds=1
reason=运行异常：Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu!
```

根因：`refine_phase` 有 `device` 参数，但**没有任何调用方传它**。`forward()` 按
`FrozenDefocusForward(..., device=self.device)` 建模型，`self.device=None` 时该类自己解析成
cuda；而 `refine_phase` 把 `init` / `target_t` 建在 torch 默认的 CPU 上，第一步
`_pearson(predicted_cuda, target_cpu)` 就抛跨设备错配。也就是说：**只要机器有 CUDA，
生产 GUI 的实测闭环在 `adapt=true` 下第一轮候选就会 fault**——这条路径此前从未在 CUDA 上跑过，
被「计时脚本写死 cpu」掩盖了。

修法（两处，均不改计算式）：

* `FrozenDefocusForward` 增加公开属性 `device`（原来设备只存在 `_device` 里，调用方读不到）；
* `refine_phase` 在 `device is None` 时取 `getattr(forward, "device", None)`，
  显式传入仍然优先，没有该属性的假 forward 仍按 CPU（原有单测语义不变）。

回归测试：`test_refine_phase_follows_the_forward_device`（无 CUDA 时 skip）。

等价性（`refine_device_equiv_20261128.py`，真实检查点、`grid_size=640`、20 次迭代，
cuda 先预热一轮）：

| 量 | CUDA | CPU | 差 |
|---|---|---|---|
| 20 次迭代耗时 | 246.9 ms | 1834.2 ms | 7.43× |
| 端点相位 | — | — | 中位 0；99.99% 像素 ≤ 2.0e-5 rad；9 个像素 > 1e-4；最大 1.7e-3 rad |
| loss 曲线 | — | — | max abs diff 1.2e-4 |

最大偏差 1.7e-3 rad 相当于 0.27 个灰阶（2π/993 = 6.33e-3 rad，SLM 相位量化步长），
落在设备量化以下；占比 2/409600。判据沿用「跨设备只允许 float32 末位差」，
唯一的例外是优化轨迹在个别离散点上放大的差异，已量化到此量级。

**提交时发现的既存缺陷（非本轮引入）**：`da2c22b1`（feat(slm): register gate-passed
rejected rounds when enabled）让其后 HEAD 的 `closed_loop_shaping.py` **无法 `ast.parse`**

…（正文截断，完整证据见来源报告）

## F-20261128-01 O3（约 4.5 s）

- **日期**：2026-11-28　**状态**：未标注　**证据密度**：14
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[closed_loop_offline_analysis_20261128.md](../../../dev_history/closed_loop_offline_analysis_20261128.md)
- **设备任务启动脚本**：`scripts/slm/closed_loop_ruler_gap_20261128.py`（正文推断）
- **关联排障条目**：待归纳

.\.venv\Scripts\python.exe scripts/slm/closed_loop_decision_replay_20261128.py
.\.venv\Scripts\python.exe scripts/slm/closed_loop_decision_replay_20261128.py --self-test
```

| 门禁 | 三个脚本的结果 |
|---|---|
| `ruff check --extend-select RUF100` | 全部 `All checks passed!`，退出码 0 |
| `python -m py_compile` | 退出码 0 |
| BOM（首 3 字节 ≠ `EF BB BF`） | 三个脚本与本文档均无 BOM |
| 术语逐行（`term_unify_20261016.process_line`） | 三个脚本与本文档 flagged = 0 |
| `--self-test` | 三个脚本全部通过，退出码 0 |
| 完整运行 | 三个脚本退出码 0；E0 自检 `best_loss = 1517.830566`，期望 1517.83，相对误差 `3.73e-07` |

**E0 自检的意义**：用 legacy 口径 + `promoted_0015` + 起点 `sample_0014` 跑 60 步，必须复现上一份报告记录的 `1517.83`。复现成功说明网格、目标、超参、口径都没错位；后续所有对照才可信。

---

## 9. 未解问题

1. **模型增益的偏差来自哪里**：是 forward 的「相位→场」响应幅度错了，还是相位下发/器件响应（gamma、串扰、非 2π 标定）与模型不符？B-1 的单模标定是唯一能分开这两者的测量。
2. **r02 的 0.0670 是否真兑现**：它只有 `MDE(1)` 的 37%，在 5 帧下（`MDE(5)=0.0812`）仍不可分辨。需要 B-2 的重复测量。
3. **能量漂移**：window_mean 的 ±10% 在 8 轮里没有单调趋势，无法归因；F4 的协变量记录应先落地。
4. `refine_phase` 的 `predicted_score` 与验收分数同值这一不变量，目前**只由本报告的离线脚本断言**，仓库测试里没有对应用例（A6）。

## F-20261127-03 7.5 离线程 O3：#238 串扰核理想前向对照

- **日期**：2026-11-27　**状态**：未标注　**证据密度**：14
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[issue_validity_verdict_20261127.md](../../../dev_history/issue_validity_verdict_20261127.md)
- **设备任务启动脚本**：`scripts/slm/audit_p3_finite_difference_20261123.py`（正文推断）
- **关联排障条目**：T-devhistory-03, T-devhistory-04

产物 `report/shape_trials/crosstalk_20261128/`（主脚本 `scripts/slm/crosstalk_analysis_20261128.py`，
复跑退出码 0）。模型来源 `src/ao_shaping/drivers/sim/slm_pib_sim.py::SimPibSystem._compute_far_field_raw`，
参数取 `sim_twin_params_20261023.json`（`beam_w0=120`、`far_field_padding=(4,4)`），flat 帧只放开
全局强度标度与 0 级位置两个自由参数。全部 6 帧门控重算与 meta 一致，三探针灰度 SHA 复现一致。

| 量 | 值 |
|---|---|
| flat 理想前向残差 | 7.27 counts RMS = 平均噪声 0.95 counts 的 **7.7 倍**（>3× 判模型失配） |
| 理想凸起远场变化峰值 | single_pi 0.122、block3_pi 1.097 counts（与噪声同量级或更低） |
| 实测/理想差分空间相关 | single_pi −0.023、block3_pi +0.036 |
| 照明束内探针中心 | 9 个中仅 (600,960) 位于 `beam_w0=120 px` 内 |
| 裁定 | **not_assessable** |

**判读**：不能给「耦合 ≤1% 峰值 ⇒ 3×3/5×5 串扰核可省」的通过/否决结论，也不据此要求引入串扰核；
α 形式拟合不具耦合含义。恢复可评估性的采集缺口：同窗口面板相差 / 零级 / 离焦标定、
每探针 ≥8 帧、照明束内带已知邻居距离的多组单像元探针。#238 冻结判据不改判。

## F-20261127-02 7.4 离线程 O2：倍率口径对齐（#156）与 G3 插值对比（#233）

- **日期**：2026-11-27　**状态**：未标注　**证据密度**：1
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[issue_validity_verdict_20261127.md](../../../dev_history/issue_validity_verdict_20261127.md)
- **设备任务启动脚本**：`scripts/slm/audit_p3_finite_difference_20261123.py`（正文推断）
- **关联排障条目**：T-devhistory-03, T-devhistory-04

产物 `report/shape_trials/magnification_alignment_20261128/` 与
`report/shape_trials/g3_interpolation_20261128/`（主脚本均在 `scripts/slm/`，复跑退出码 0）。

- **#156 = FAIL_NOT_EVALUABLE**：`catA` / `catB` / `C06` 权威数据源定义定位 **0/3**；
  三源归一化常数与两两相对差均为 `null`，阈值 0.05 的判据无法计算，
  `paired_closed_loop_planning_released=false` ⇒ **D 维持 blocked**。
- **#233 = FAIL_NOT_EVALUABLE**：`cv_phase` / `cv_intensity` 实现定位 **0/2**，共同 sim2f 配对样本 **0**；
  既有 `Sim2f._lut_round_trip` 是 gamma 形式，`OpticsErrors` 未携带 `lut_table`，不能冒充候选实现。
  `selected_candidate=null`、`g3_passed=false` ⇒ **G3 不放行，E 维持 blocked**。
- 两项均只给缺项清单，未把计划中的名称推断为既有数据集，未生成仿真改善量。

## F-20261127-01 7.3 离线程 O1：方向门 + 强度门联合重拟合（#234 / #236）

- **日期**：2026-11-27　**状态**：未标注　**证据密度**：20
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[issue_validity_verdict_20261127.md](../../../dev_history/issue_validity_verdict_20261127.md)
- **设备任务启动脚本**：`scripts/slm/audit_p3_finite_difference_20261123.py`（正文推断）
- **关联排障条目**：T-devhistory-03, T-devhistory-04

产物 `report/shape_trials/joint_refit_20261128/`（主脚本 `scripts/slm/joint_refit_20261128.py`，
复跑退出码 0，关键数值与首跑一致）。

| 量 | 值 | 判据 |
|---|---|---|
| 联合残差 RMS | 0.8028 px | — |
| `pitch_x` 重拟合 vs stage C | 59.6577 vs 58.834 px（Δ=+0.8237） | ≤1 px：**PASS** |
| `pitch_y` 重拟合 vs stage C | 59.7182 vs 59.096 px（Δ=+0.6222） | ≤1 px：**PASS** |
| 符号搜索 | `σx=-1, σy=+1`；最优与次优 RMS 差 32.1794 px | 方向直线可分；符号只由 blaze2d 单斑锚定 |
| 12-bit `δ=0.20% FS` | 8.19 counts = 8.30σ（σ=0.986 counts） | **PASS**，强度门可评估 |
| 8-bit 半 LSB | 0.1961% FS（`δ` 仅 1.02 倍） | 复现旧条件不可分辨的原因 |

**判读**：方向门、强度门均为**测量可评估性**结论，不是算法收益；不改判 S1 冻结判据。
同估计器口径下 Δ 进一步降到 0.4693 / 0.2786 px，说明 1 px 容差内含约 0.35 px 估计器系统差；
若把容差收紧到 <0.5 px，须先统一 spot 提取器。

## F-20261119-01 6. 设备占用声明

- **日期**：2026-11-19　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[issue_validity_verdict_20261119.md](../../../dev_history/issue_validity_verdict_20261119.md)
- **设备任务启动脚本**：`scripts/slm/validate_transfer_shapes_hardware.py`（正文推断）
- **关联排障条目**：T-devhistory-05, T-devhistory-01

判定分析全程离线。2026-11-19 13:50 经用户确认后执行过**一次只读设备自检**（脚本 `C:\Users\zhangh\AppData\Local\Temp\opencode\slm_readonly_selfcheck_20261119.py`，结果同目录 `.json`）：

- **占用设备**：SLM #1（1064 nm）单次 `open → check_drive_board → close`；大恒 CCD 仅 SDK 子网枚举（未 open）。**未开激光、未下发相位、未取帧**。
- **结果**：SLM #1 驱动板在线（序列号 `22030108`，`source=driveboard`，`ok=true`），`closed_cleanly=true`，无假死/超时；CCD `sdk_ready=true, online=true, count=1`。
- **结论**：设备健康，历史上的 `-10032`/`-10003` 未复现；具备实验取数条件。**更正**：历史归档已有 measured-vs-target 配对数据并显示相对改善（见重算文档），但阈值未预注册、绝对保真度未达标，7 个 issue 的实测整形验收门槛仍未被满足。

历史 run2 `-10032` 中止时已正常关闭 SLM/CCD 并释放锁（平场归零失败单独记录），无残留占用。

