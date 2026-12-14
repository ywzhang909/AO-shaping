# 当日笔记（2026-12-03）

> 承接 [`next_experiment_plan_20261202.md`](next_experiment_plan_20261202.md) 与 [`pupil_extent_20261202.md`](../report/shape_trials/pupil_extent_20261202/pupil_extent_20261202.md)。
> 设备声明：上午工作为离线复算、判据修复、报告回填与实验脚本准备，**未占用 SLM / CCD / 激光**；13:20:59–13:21:20 UTC 执行 Step C 闭环实测，**占用 SLM #1 / CCD (`daheng:0`) / 激光（1064 nm）**，持锁 21.447 s，单次 open/close，未回零、未改激光状态（证据 `data/debug/grid1920_recalibration_20261203/session_20261203_132059/`，验收报告 `report/shape_trials/stepC_closed_loop_acceptance_20261203.md`）。下午的低频结构自由度落地与重拟合为离线，未占用设备。

## 1. 当日完成

| 工作项 | 交付 / 证据 | 结论 |
|---|---|---|
| 边缘判据复盘与修复复核 | `src/ao_shaping/tools/slm/panel/beam_extent.py`（判据段，含注释） | 判据 = `np.argmin(rel)` 首次出现（无阈值）；`floor×1.10`（x 960 处 rel 0.791）与 `floor×1.01`（y 862 处 rel 0.7402）均误触发，弃用 |
| 判据回归测试 | `tests/ao_shaping/tools/slm/test_beam_extent_sweep.py`（含 12-02 实测 profile 回归用例） | **14/14 通过**（含 `--recompute` 离线模式与 12-02 两轴复算断言；ruff 无告警） |
| 12-02 实测离线复算 | 原始证据 `data/debug/pupil_size_20261202/illumination_pupil_20261202_225047.json`（未改，SHA256 `12d69482…e5e4`） | x：onset 780 / edge 1320 / radius **270** / centre 1050；y：onset 450 / edge 975 / radius **262** / centre 712.5；取小轴 **R=262、span=524**（工具整数口径；原始 262.5 → 525）；另按阈值扫描报 240–270 |
| 受照光瞳专项报告回填 | `report/shape_trials/pupil_extent_20261202/pupil_extent_20261202.md`；证据副本与复算产物在同目录 `artifacts/` | 报告落地；原始证据未改，仅存副本 |
| 实验计划回填 | `docs/dev/next_experiment_plan_20261202.md` §0.1（数字表）、§0 光瞳行、§1 #213 评论更正注、§2 第 6 项（路线 (b) 命令） | 过期 90 px 标注作废，后续口径一律取实测 |
| 主报告口径注记 | `report/shape_trials/mil_transfer_loop_20261130/mil_transfer_loop_20261130.md` §1.2 | 标注 `span=110` / 控制网格 384 与实测光瞳 262/525 不一致，属未修正项，不影响本报告时序/质量结论 |
| 溯源登记 | `scripts/_common/provenance.py::REPORTS` 新增 `pupil_extent_20261202` 条目（`HANDWRITTEN`、`离线+硬件`、extra_scripts 两处） | `sync_report_provenance.py --check` **clean**；`test_report_provenance.py` **1272/1272 通过** |
| 溯源附带修复 | 登记 E1 高曝光链 `direction_amplitude_abba_20261201/run{2,3,4}` 三份判读报告（此前未登记致 3 项 UNREGISTERED）；修复 `slm_pib_shape_50px` 报告与 `s1f_jitter_attribution_invalid_run01` 判读表的两处损坏相对链接 | 登记与修复后全套溯源测试通过，非本任务产物但阻塞套件，一并清理 |
| 实验脚本准备 | `scripts/slm/measure_illumination_pupil_20261202.py --plan-only`（退出码 0）；`--recompute` 离线复算模式 | 路线 (b) 两条命令已生成，参数统一用实测半径 |
| Step C 闭环实测与验收 | `data/debug/grid1920_recalibration_20261203/session_20261203_132059/`（15 条记录、3 帧、3 相位、`release.json`）；`report/shape_trials/stepC_closed_loop_acceptance_20261203.md` | exit 3，首路径点 `waypoint_blocked`；协议/设备纪律通过，模型一致性门禁未过，转离线低频结构自由度重拟合 |
| 低频结构自由度实现 | `defocus_forward_core.py::lowfreq_phase_contrast`（共享）、`physical_forward_fit.py`（fitter 注入）、`differentiable_defocus_uniformity.py::FrozenDefocusForward`（部署端注入）、`fit.py`/`parallel_fit.py`（线程化三参数+检查点）；新测试 `tests/ao_shaping/tools/slm/transfer/test_lowfreq_phase_dof.py`（7 用例） | 默认关闭、g=1 identity 快速路径、历史数值逐位不变；`pytest test_lowfreq_phase_dof.py test_defocus_forward_core.py test_fit_checkpoint_write.py --import-mode=importlib` **12 passed, exit 0** |
| 离线重拟合 + 门禁验收 | 检查点 `data/debug/grid1920_recalibration_20261203/delivery1920_lowfreq/`（warm-start 自 `delivery1920`，auto 选中 **full**）；`report/shape_trials/lowfreq_structure_refit_20261203.md` | exit 0；learned `lowfreq_gain=0.4975`/`sigma=12`/`gain=547.79`/`bias_counts=0.5256`/`defocus_diopter=0.01027`；full corr **0.9384**≥0.90、rel_l2 **0.3283**≤0.50（旧 0.7665/0.6447 双失败）→ **门禁通过，解除 `delivery1920` 阻塞**；12 探针 CV 比 0.818–1.116（族均值 zernike 0.9515/smooth 0.8840/bandlimited 0.9840，spread≈0.5→0.10） |
| 部署端一致性核验 | 离线脚本 `crosscheck_frozen_lowfreq.py`（`FrozenDefocusForward.load_frozen_parameters` + `predict(phase, exposure_ms)` 对 12 探针重算） | frozen vs `result.json` 逐位一致：max\|Δcorr\|=**4.291e-08**、max\|Δrel_l2\|=**8.304e-08**；旧「fitter 过门禁但部署端不一致」坑闭合，不重复实验 |

## 2. 遗留与下一步

1. **路线 (b) 实验**（用户已确认"先回填报告，之后实验"）：`--stage sweep` + `--stage calibrate`，三条构造参数取 **262**（见 §2 第 6 项命令）；前置光路六步探测、`Get-PnpDevice` 核对 `VID_0403`、无设备持有者、stage 间隔 ≥220 s。
2. **`bench_geometry.json` 未写入**：仍为 dry-run 占位（`panel_disc_radius: 200`、`beam_waist_panel_px: 24.0`），不得当实测值引用。
3. **陈旧数字未同步**：`runbook --help` 的 450 px 半径、GUI 默认 span 900。
4. **判据口径记录**：后续任何光瞳测量须同时申报 onset 阈值与步长，否则与本轮 240–270 不可比。
