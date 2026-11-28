# 持续整形（矩形过渡）功能实施报告

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **数据/关联脚本**: [`scripts/slm/continuous_shaping_run_20261128.py`](../../../scripts/slm/continuous_shaping_run_20261128.py)
> **运行环境**: 离线实施与自检 + 2026-11-28 10:12 UTC 实验采集（SLM #1 + 大恒 cam 0，设备锁 27.169 s，已释放）；可达性核查为离线探针，不占设备
> **说明**: 持续整形（矩形过渡）功能实施与首轮实测报告：页 4 交互入口 + ContinuousShapingSession 核心 + SessionHardwareBench；离线自测（核心 28 + 页面 16 + 外壳 16）与 ruff 全绿。实验系统运行入口 scripts/slm/continuous_shaping_run_20261128.py （plan-only / self-check / check-model / execute）。首轮实测会话 data/debug/continuous_shaping_20261128/session_20261128_101201（9 轮未达标，state=stopped，设备已释放）；可达性探针与判读脚本归档在该会话 analysis/ 下。
<!-- provenance:end -->

**日期**：2026-11-28
**本周重点方向**：动态整形
**状态**：首轮实验实测已完成（路径点 0 九轮未达标，`state=stopped`，设备已释放）；判据与目标函数口径修正待做（§8），本轮不重跑硬件

## 摘要

在 Beam Quality 桌面控制台新增第 4 页「持续整形 · 矩形过渡」：输入初始矩形与最终矩形
（边长、面积、位置均可不同），系统沿路径点逐段闭环整形，每一次实际下发到 SLM 的相位
都对应一次 CCD 采集与落盘记录，到达最终矩形后进入保持阶段持续闭环，直到手动停止。
需求经三轮逐项确认（Q1–Q20 全部接受，每步停留默认 200 ms），接口契约见
`docs/dev/continuous_shaping_contract_20261128.md`。

2026-11-28 10:12 UTC 首次实验运行（SLM #1 + 大恒 cam 0，退出码 3）：路径点 0 跑满 9 轮未达标，
`state=stopped`、设备正常释放。**瓶颈不在光路或采集链**，而在三处可定位的口径问题：
接受判据的 `rel_l2` 被模型偏置平台（1369.94 counts-rate，是窗口信号均值的 19 倍）钉在
0.77–0.80；`refine_phase` 的损失 99.9% 是未归一化的幅值差，与验收指标不同向
（迭代 5→300 时验收 corr 由 −0.0816 恶化到 −0.1924）；候选生成在冻结模型下确定性重复，
8 轮里 7 轮是同一实验。目标尺寸（8×8 px 硬边方块）也小于模型 PSF（FWHM 14 px）。
离线可达性核查与下一步见 §4.4、§8。

## 1. 当前现状与最优路线

### 1.1 现状

- 页 3「实测闭环动态整形」（`closed_loop_shaping.py`）目标在开跑时冻结，只支持单一固定
  目标，无法从矩形 A 过渡到矩形 B。
- 开环过渡引擎（`dynamic_shaping.py` + `sync_ccd_monitor.py`）能逐帧下发并同步采集 CCD，
  但不按实测修正中间光斑。
- `target_field` 已能在 CCD 像素坐标生成矩形目标，但没有轨迹序列。
- 历史三次采集（`short_chain_1`、官方补采、第二次重试）**均未记录 SLM 温度与状态**，
  采样不一致是否由状态不一致造成，既不能证实也不能排除。

### 1.2 最优路线

新增第 4 页与独立核心模块，复用页 3 的 `ClosedLoopRunner` / `HardwareBench`，
页 3 源码逐位不动；核心只新增「目标轨迹 + 会话级设备持有 + 逐路径点验收 + 保持阶段」
一层。先离线 Mock Bench 自测，再提交硬件实验清单，实测需用户另行授权。

## 2. 需求与判据（已确认）

| 项 | 约定 |
|---|---|
| 目标定义 | `centre_x / centre_y / half_width / half_height`，CCD 像素，与 `analysis_grid` 同坐标系 |
| 路径点 | 中心/半宽/半高线性插值；默认最大单步几何变化 ≤ 4 CCD px，步数可覆盖、可增删 |
| 推进判据 | `relative_l2 ≤ 0.5` 且 `correlation ≥ 0.90` 且帧门禁通过；阈值首轮干跑校准后冻结进 config |
| 未达标 | 每步最大 8 轮跑满后暂停询问：重试 / 跳过 / 中止，不自动跳过 |
| 相位 | 逐路径点 warm start（上一步 `best_phase`），`max_step_rad = 0.35` |
| 算法增强 | 目标边缘软化、目标幅值归一、轨迹内限步，默认开启且可单独关闭并记录 |
| 每步停留 | 默认 200 ms；不短于像素翻转估时，触发下限时写日志 |
| 保持阶段 | 默认每 1.0 s 采集记录；`relative_l2` 相对最佳值恶化 ≥ 0.05 才触发纠正（≤3 轮） |
| 候选策略 | 新页默认 `auto`，可切人工确认；页 3 默认 `confirm` 不变 |
| SLM 状态/温度 | 采样前、每路径点、每次保持采样记录；相邻读数变化 > 2 °C 或读取异常即中止；不设绝对上限 |
| 激光 | 脚本不控制激光出光状态与功率 |
| 落盘 | `data/debug/continuous_shaping_<日期>/session_<时间戳>/`：config、records.jsonl、slm_state.jsonl、frames/、phases/、summary.json |

## 3. 实现结构

- 核心：`src/ao_shaping/gui/slm/continuous_shaping.py`（纯 NumPy，不依赖 Qt 与驱动）
- 硬件实验系统：`src/ao_shaping/gui/slm/continuous_shaping_bench.py`（复用 `HardwareBench`，
  增加 `read_slm_state()`）
- 页面：`src/ao_shaping/gui/slm/continuous_shaping_page.py`
- 注册：`src/ao_shaping/gui/ccd/beam_quality/shell.py` 第 4 页
- 运行入口：`scripts/slm/continuous_shaping_run_20261128.py`（plan-only / `--self-check` /
  `--check-model` / `--execute`；与页面同一套核心，不另写整形逻辑）
- 测试：`tests/ao_shaping/gui/slm/test_continuous_shaping.py`、
  `tests/ao_shaping/gui/slm/test_continuous_shaping_page.py`

### 3.1 物理预测模型接线（本轮补齐）

页面与脚本都必须提供冻结物理预测模型，否则 `ClosedLoopRunner` 在
`forward is None and adapter is None` 时以 `FAULT`「没有可用的物理预测模型，无法生成候选」
结束——离线 Mock 测试覆盖不到这条分支，因此本轮补上：

| 项 | 处理 |
|---|---|
| 检查点输入 | 页 4 新增「冻结检查点」输入框（`QLineEdit` + 「浏览…」），填 `frozen_parameters.json` 或其目录 |
| 启动前校验 | 只读 JSON：未填/不存在/不可解析/缺 `ramp_matrix`/缺 `grid_size` → 中文提示并阻止启动，此时**未占用任何设备** |
| 控制网格 | `start_phase` 按检查点 `grid_size` 构造（本次 `640×640`），界面 spin 值仅记录为 `grid_size_cli` |
| 模型构造 | `load_frozen_parameters()` + `FrozenDefocusForward(params, xy, device=None)`，**只在 worker 线程**构造（会拉起 torch） |
| 脚本侧 | `--check-model` 用真实检查点跑一次 `refine_phase`，在占设备之前暴露「检查点/span/网格不一致」 |

## 4. 验证结果

### 4.1 离线自检与模型预检

全部用仓库虚拟环境 `.venv\Scripts\python.exe`；实验系统（SLM/CCD/激光）未被打开。

| 命令 | 退出码 | 结果 |
|---|---|---|
| `python -m pytest tests/ao_shaping/gui/slm/test_continuous_shaping.py tests/ao_shaping/gui/slm/test_continuous_shaping_page.py --import-mode=importlib -q` | 0 | `44 passed in 5.08s`（核心 28 + 页面 16） |
| `python -m pytest tests/ao_shaping/gui/ccd/test_beam_quality_shell.py --import-mode=importlib -q` | 0 | `16 passed in 3.02s`（第 4 页注册与惰性创建） |
| `python -m ruff check`（6 个功能文件 + `shell.py` + `provenance.py`） | 0 | `All checks passed!` |
| `python scripts/_common/term_unify_20261016.py --check` | — | 本功能文件 0 处漂移（其余漂移属其它并行车道的既有文件） |
| `python scripts/slm/continuous_shaping_run_20261128.py`（plan-only） | 0 | 打印计划：`grid_size=640`（读自检查点）、`span=4`、3 个路径点 |
| 同上 `--self-check` | 0 | 13 项断言全 `true`：`stopped`、`hold_sampled`、`every_push_saved`、`every_capture_saved`、`slm_state_recorded`、`bench_closed`、`no_driver_imported` 等 |
| 同上 `--check-model` | 0 | `phase_shape=[640,640]`、`analysis_shape=[5,5]`；`predicted_score` 3 轮 907.84→902.70（2.29 s），12 轮 →883.10（2.56 s）。**该分数是未归一化损失 `(1−corr)+‖p−t‖/‖t‖`，量级被幅值差主导（见 §4.3 第 5 条），只能证明「模型与 `refine_phase` 的网格/设备口径一致」，不能证明形状可达** |

补充证据：

- `--self-check` 里 `every_push_saved` 比较的是 `phase_pushes == phases == len(phases/)` 与
  `captures == frames == len(frames/)`：**每次下发都有相位文件、每次采集都有原始帧文件**，
  这正是「不允许有下发没记录」的机器判据。
- `no_driver_imported` 断言 `ao_shaping.drivers.slm.santec` 与 `ao_shaping.drivers.ccd.common`
  不在 `sys.modules`：离线自检确实没有拉起驱动。
- 报告溯源：`scripts/_common/provenance.py::REPORTS` 已登记本报告，`report/README.md` 已插入
  对应索引行（与生成结果逐字节一致）。`test_report_provenance.py` 中其余失败用例全部指向其它
  并行车道留下的缺文件报告与未登记条目（如 `shape_trials/experiment_summary_20261123.md`、
  `turbulence_shaping/matrix_20261121_m3/*`），没有一项指向本报告；本报告自身的
  `test_every_report_carries_a_provenance_block` 用例已通过。


### 4.2 实验采集（2026-11-28 10:12:01–10:12:28 UTC，SLM #1 + 大恒 cam 0）

命令（退出码 3 = 未达标且 `--on-blocked abort`）：

```
.\.venv\Scripts\python.exe scripts/slm/continuous_shaping_run_20261128.py --execute \
    --wait-until-idle 120 --hold-seconds 60 --max-seconds 900 --on-blocked abort
```

| 项 | 结果 |
|---|---|
| 会话目录 | `data/debug/continuous_shaping_20261128/session_20261128_101201/` |
| 状态 | `state=stopped`、`reason=用户在路径点 0 选择中止`（**不是 FAULT**） |
| 时长 / 设备 | 会话 26.81 s；设备锁持有 27.169 s，`released=true`、`bench_closed=true`，整场只开/关一次 |
| 路径点 | 只做到路径点 0（起始 2.0×2.0），9 轮后 `waypoint_blocked`，3 路径点计划未推进 |
| 保持阶段 | 0 次采样（未进入保持） |
| 落盘 | `records.jsonl` 38 条、`phases/` 16、`frames/` 9、`slm_state.jsonl` 2 |

逐轮实测（帧门禁 9 轮全部通过：峰值 91–115/255、饱和 0 px、曝光回读 0.05 ms）：

| 轮 | correlation | relative_l2 | measured_score | predicted_score | 决策 |
|---|---|---|---|---|---|
| 0 | 0.4745 | 0.7453 | 1.2708 | — | baseline |
| 1 | 0.5887 | 0.7390 | **1.1503** | 866.16 | auto（本轮最佳） |
| 2 | 0.4247 | 0.7485 | 1.3238 | 840.21 | reject |
| 3 | 0.5142 | 0.7441 | 1.2299 | 840.21 | reject |
| 4 | 0.4612 | 0.7473 | 1.2861 | 840.21 | reject |
| 5 | 0.4519 | 0.7481 | 1.2962 | 840.21 | reject |
| 6 | 0.5285 | 0.7386 | 1.2101 | 840.21 | reject |
| 7 | 0.3839 | 0.7531 | 1.3692 | 840.21 | reject |
| 8 | 0.4368 | 0.7485 | 1.3117 | 840.21 | reject |

判据是 `correlation ≥ 0.90` 且 `relative_l2 ≤ 0.50`（`measured_score = 1 - corr + relative_l2`），
即需要 `measured_score ≤ 0.60`；最佳轮 1 的 1.1503 距可接受区仍差 0.55。

从帧与相位文件直接算出的读数：

| 量 | 数值 |
|---|---|
| 5×5 分析窗口能量占全帧 | 0.103%–0.143%（9 帧；分母被 1-count 偏置台占据 98%，见 §4.3 第 2 条，此比例不可当光效读） |
| 窗口内 CV（实测形状） | 0.189–0.267 |
| 目标二值掩膜 CV | 1.3333（= 4/3；rect 半宽 2 px 在 5×5 网格上覆盖 9/25 像素） |
| 下发总次数 / 其中有帧 | 16 / 9 |
| 互异非零相位个数 | 2（`rms` 0.2506 与 0.4802，`max |φ| = 0.686 rad`） |
| SLM 温度读数 | 2 次，均为 `[47.8, 60.3] °C`，`status=ok`，无 > 2 °C 跳变 |

### 4.3 逐层判读（五条，每条都有数值支撑）

1. **几何对齐没问题，但曝光只用到 8-bit 低幅值区**。全局峰值 115 位于
   `(x=1228, y=1104)`，与目标中心 `(1228, 1107)` 相差 3 px；窗口内 5×5 读数平滑
   （40–115），是单个高斯光斑，没有双峰或错位。
2. **`window_fraction` 的 0.10%–0.14% 是偏置台造成的假读数，不能作为「光斑能量不足」的证据**。
   帧里 30.16% 的像素恰好等于 1 count（共 1 519 490 个，合计 1.52×10⁶），
   占全帧和 1.555×10⁶ 的 98%；真正的光斑只贡献 ±50 px 框内的 4.5×10⁴ counts。
   分母被偏置台占据，任何「窗口占全帧比例」都要先减偏置再算。
3. **同一相位的重复测量给出了噪声地板**。第 2–8 轮下发的
   `phases/00003, 00005, 00007, 00009, 00011, 00013, 00015` 逐字节相同（7 次同一相位），
   对应实测 `correlation` 0.3839–0.5285（跨度 0.145）、`measured_score` 1.2101–1.3692
   （跨度 0.159）。因此第 1 轮 1.1503 → 1.3238 的变化**落在同相位重复的噪声带内**，
   不能据此判定「模型方向与光路相反」。单轮 `correlation` 分辨率约 ±0.07。
4. **候选生成是确定性重复，8 轮里 7 轮在做同一实验**。`refine_phase` 的入参
   `(applied_phase, iterations, lr, max_step_rad, phase_rms_cap)` 每轮全相同，被拒后
   `applied_phase` 又回滚到同一 best，冻结 `forward` 下必然产出同一候选：
   `predicted_score` 从第 2 轮起恒为 840.2069091796875，7 次采集没有获得任何新信息。
5. **优化目标是尺度主导的，模型侧分数不能当形状改善的证据**。`refine_phase` 的损失是
   `(1 - corr) + ‖p − t‖ / ‖t‖`，其中 `p` 是模型给出的 counts、`t` 是 0/1 掩膜。
   本轮 `predicted_score` 840 意味着 `rel_l2 ≈ 840`、`corr` 项只占约 0.1%。
   「改善」866.16 → 840.21（−3.0%）几乎全是全局幅值缩放，与接受判据使用的
   **归一化** `relative_l2` 不是同一个量。
6. **相位幅度与目标不匹配**。16 次下发里只有 2 个互异非零相位，
   rms 0.2506 / 0.4802 rad（`max |φ| = 0.686 rad` ≈ 0.11 波 @1064 nm）。窗口读数从
   `(77, 92, 100, …)` 变到 `(89, 106, 109, …)` —— 有响应，但只是轻微离焦/展宽；
   要让 9 个像素等亮且四角归零，0.1 波级调制远远不够。
7. **模型预测里绝大部分是偏置，不是光**。零相位预测在窗口内是 `1382–1707`
   的近平场（CV 0.072）。拆开看：`background + bias_counts / exposure`
   `= 138.85 + 1231.09 = 1369.94` counts-rate 的偏置平台，而真正的窗口信号均值只有
   70.7、峰值 393 —— 偏置是信号均值的 19 倍、是峰值的 3.5 倍。模型 CV 0.072 就是这个
   平台压出来的；与实测 9 帧归一化比较仍有 `corr = 0.66–0.86`、`rel_l2 = 0.15–0.21`，
   说明形状方向大体一致，但**只要不减偏置，任何形状指标都被平台钉死**（§4.4）。
8. **接受判据没有按契约校准，且边缘软化默认是关的**。`AcceptancePolicy` 的
   `min_correlation = 0.90` / `max_relative_l2 = 0.5` 是开跑前写死的常数，契约要求的
   「阈值首轮干跑校准后冻结」实际未执行；`soften_edge_px = 0.0`（`--soften-edge`
   默认 0）与 §2「目标边缘软化默认开启且可单独关闭」不一致，本场目标因此是 9 个像元的
   **硬边缘**二值掩膜。

**结论**：本轮未达标**不能归因于光路或采集链**（帧门禁 9/9 通过、几何对齐 3 px、
SLM 温度与状态正常、设备锁释放正常）。可定位的缺陷在四层：① 接受判据未校准
（硬边缘掩膜的 corr 上限存疑）；② 优化目标被幅值差主导，模型侧分数不反映形状；
③ 候选生成确定性重复，8 轮里 7 轮做同一实验；④ 曝光只用 8-bit 低幅值区，
单轮指标噪声带（corr ±0.07）与要争取的改善量同量级。5×5 网格上的目标本身
是否可达，见 §4.4 的离线可达性核查；据此定出的下一步见 §8。

### 4.4 离线可达性核查（同一检查点、同一 `refine_phase`，不占设备）

探针与判读脚本已随会话归档在
`data/debug/continuous_shaping_20261128/session_20261128_101201/analysis/`
（`probe_reachability.py` + `probe_reachability.log` 28974 B；
`cs_loss2.py` 偏置与损失拆解、`cs_model_vs_meas.py` 模型-实测对比、
`cs_energy.py` / `cs_bg.py` 偏置台统计、`cs_phase_dup.py` 相位逐字节去重、
`cs_rounds.py` / `cs_gate.py` / `cs_table.py` 逐轮读数）。
探针参数：检查点 `promoted_0016`、`xy = analysis_grid((1228,1107), 4)`、
目标 `half_width = half_height = 2.0`、起点 `np.zeros((640,640))`，不占任何设备。
**离线第 1 组与实验第 1 轮候选完全对应**（`rms_rad = 0.2506`、`predicted_score = 866.16`），
说明探针复现的就是实验系统上的候选生成，结论可以直接用于解释实测。

| # | 配置 | correlation | relative_l2 | cv_field | rms_rad | max \|Δ\| | predicted_score |
|---|---|---|---|---|---|---|---|
| 1 | `it=60, max_step=0.35, lr=0.02, cap=1.2`（实验一致） | −0.1876 | 0.8064 | 0.0521 | 0.2506 | 0.3462 | 866.16 |
| 2 | `it=300`（5 倍迭代） | −0.1924 | 0.8065 | 0.0511 | 0.2640 | 0.3495 | 864.99 |
| 3 | `it=60`，`phase_rms_cap=12.0` | −0.1876 | 0.8064 | 0.0521 | 0.2506 | 0.3462 | 866.16（与 #1 逐位相同） |
| 4a | `it=300, max_step=2π, cap=None, lr=0.05` | 0.9460（假象） | 0.8000 | 0.0001 | 1.9154 | 5.2085 | 821.52 |
| 4b | `it=300, max_step=0.35, lr=0.50` | −0.1936 | 0.8065 | 0.0511 | 0.2734 | 0.3500 | 864.85 |

判读：

- **不是「迭代或步长不够」**。`it = 5→10→20→30→60→120→300` 时 loss
  `897.69 → 886.67 → 873.72 → 869.02 → 866.16 → 865.39 → 864.99`（单调但已收敛，
  最后 180 步只降 0.05%），而**验收 `correlation` 同步恶化**
  `−0.0816 → −0.1156 → −0.1591 → −0.1765 → −0.1876 → −0.1907 → −0.1924`。
- **`phase_rms_cap = 1.2` 恒定不生效**：`rms(δ) ≤ max_step_rad = 0.35`，所以 #3 与 #1
  逐位相同；`tanh` 信赖域把相对起点的总偏移硬限在 `±max_step_rad`（实测
  `max|Δ| ≈ 0.346–0.350`），迭代数只在这个球内重排。
- **放宽到 2π 球只让解退化成平场**：#4a 的预测场 `cv_field = 6.1e-5`，Pearson 此时
  数值上给出 0.946 属假象（`compare_to_target` 只挡 `std <= 0`，挡不住 6e-5）；
  常数场的归一化 `rel_l2` 下限正是 `0.8000`。
- **直接最小化验收指标也过不了线**：600 步、`2π`、无 RMS 上限时，带偏置最优
  `rel_l2 = 0.7727`（corr 0.8293）；把偏置去掉（light-only）可到 `0.3186`
  （corr 0.9325、CV 1.0194），但那是把窗口信号压到不可测的退化解——同相位在 5 ms
  曝光下只比基座高 0.5 counts。**量纲不变的目标给出的最优解就是「清空窗口」。**
- **目标尺寸小于 PSF**：模型零相位光斑 `FWHM = 14 px`，路径点 0 是半宽 2 px 的
  8×8 px 硬边方块，要求 `CV = 1.3333`；可达集扫描（随机相位 σ = 0.5…π、
  倾斜 1…64 fringe、离焦 1…16 rad）窗口 CV 最大只有 **0.0574**。

**A. 模型层面达不到 `corr ≥ 0.90 且 rel_l2 ≤ 0.50`**：合法配置里最接近的是 #1
（corr −0.1876、rel_l2 0.8064），与实验实测 corr 0.589 / rel_l2 0.739 同量级。
**B. 根因是口径与目标尺寸，不是优化器**：偏置平台（1369.94）比窗口信号均值（70.7）
大 19 倍，归一化后 `rel_l2` 被钉在 0.77–0.80 与相位无关；要让 `rel_l2 ≤ 0.50`，
偏置/信号均值须 ≤ 0.85（扫描：0.4 → 0.423、0.5 → 0.445、1.0 → 0.527），即窗口信号均值
要提到 ≳163，而 `background` 项本身就 ≥ 信号均值。
**C. `cv_prediction` / `cv_measured` 标签语义互换**：`closed_loop_shaping.py:270` 调
`metrics([measured/mean], [target/mean])`，`fit.py` 里第 1 个参数记为 `cv_prediction`、
第 2 个记为 `cv_measured`；闭环这一路第 2 个参数是**掩膜**，所以
`cv_measured = 1.3333` 是二值掩膜的几何常数（`sqrt(p(1-p))/p`，`p = 9/25`），
**不含任何光路信息**，真正的实测对比度是 `cv_prediction`。

## 5. 改进说明

### 5.1 对算法的改进

1. **步长口径改成逐参数、并在 `TrajectoryPlan.between` 里写死**：步数
   `= ceil(max(|Δcentre_x|, |Δcentre_y|, |Δhalf_width|, |Δhalf_height|) / max_step_px)`。
   改前的直觉做法是「中心位移 / 步长」，那种口径在「中心不动、长宽同时变」时一步跳完；
   现在四个几何参数各自单步不超过 `max_step_px`，角点位移上界 `2 × max_step_px`
   （中心 + 一条半边长）。本次默认 `max_step_px=1.0`，起始 2.0×2.0 → 最终 3.5×1.5 得 3 个路径点。
2. **候选相位以当前相位 warm start，而不是零相位**：每个路径点以
   `initial_phase = 上一步 best_phase` 调 `refine_phase`（`iterations=60`、`lr=0.02`、
   `max_step_rad=0.35` 的 `tanh` 信赖域、`phase_rms_cap=1.2 rad`）。零相位起步会让
   梯度下降先落进焦斑盆地，从工作点起步才是在已经接近目标的线性区里微调。
3. **目标构造与判据解耦**：`build_target` 支持边缘软化 `soften_edge_px` 与幅值归一
   `normalize_target_amplitude`（默认开），两者可分别关闭且关闭状态写入 `config.json`；
   判据用 `relative_l2 ≤ 0.5` 且 `correlation ≥ 0.90` 双门限，比较前两侧各按均值归一，
   所以同一天换曝光不会把判据整体平移。绝对光效另由 `window_fraction` 单独报告，不混进接受判据。
4. **保持阶段按退化事件节流，不是每帧重优化**：只在 `relative_l2` 相对该路径点最佳值恶化
   `≥ 0.05` 时启动纠正（最多 3 轮），其余时间只按 `hold_interval_s = 1.0 s` 采样记录。
   这样保持阶段的下发次数与「形状真的变坏」成正比，而不是与采样频率成正比。
5. **门禁与温度进入算法判据**：连续 3 次帧门禁失败（饱和/峰值过低/质心跳变/曝光回读偏差）
   即判 `FAULT`，失败帧不参与指标比较也不参与适配；SLM 相邻温度读数变化 `> 2 °C`
   或读取异常同样判 `FAULT`，不设绝对温度上限。光斑中心沿用分析侧 SSoT 的窗口质心
   （`utils.image.centroid`），不使用全窗 `argmax`；本功能不新增零级中心判据（契约 §3）。

### 5.2 对实验流程的改进

- 每次实际下发都有 CCD 帧与落盘记录，采集失败的迭代不记为完成；`--self-check` 把这条
  做成机器断言（`phase_pushes == phases == 文件数`、`captures == frames == 文件数`）。
- 新增 SLM 温度/状态逐路径点与保持阶段记录（`slm_state.jsonl`），补齐历史三次采集
  完全没记温度/状态的盲区；相邻读数变化 > 2 °C 即中止。
- 未达标路径点暂停询问，不自动跳过；阈值与开关全部进入会话 `config.json`。
- 新增非交互运行入口的四种模式：plan-only（不占设备打印计划）、`--self-check`
  （离线跑完整编排）、`--check-model`（真实检查点跑候选生成）、`--execute`
  （`DeviceLock` + `--wait-until-idle`，整场只开关设备一次）。前三种把「开设备之后才
  发现参数/模型不对」的成本降到零：本轮就靠 `--check-model` 提前确认了
  `span=4` / `grid_size=640` / 分析网格 `5×5` 与检查点匹配。
- 脚本侧的三个取舍明确写进日志与 `config.json`，不隐式改变核心行为：未达标按
  `--on-blocked`（默认 `abort`）决策、保持阶段按 `--hold-seconds` 预算到点
  `request_stop()`、候选策略固定 `auto`。
- 设备纪律：先建模型再拿锁（模型加载失败时不持锁不占设备），释放写在 `finally`，
  释放结果与设备关闭状态写进 `release.json`；停止时保留最后相位，不回零。

## 6. 任务项

- [x] 需求三轮确认与接口契约
- [x] 核心模块与离线测试（28 项）
- [x] GUI 第 4 页与离屏测试（16 项，含检查点对齐与启动前拦截）
- [x] 集成验证与文案复查（shell 16 项、ruff、术语门禁、报告溯源）
- [x] 物理预测模型接线（页 4 + 运行脚本）
- [x] 实验系统运行脚本与离线自检（plan-only / `--self-check` / `--check-model`）
- [x] 实验采集（2026-11-28 10:12 UTC，`--execute`；9 轮未达标，`state=stopped`）
- [x] 采集后回填 §4.2 实测表与 §4.3 逐层判读
- [x] 离线可达性核查（§4.4）与判读脚本随会话归档（`analysis/`）
- [ ] 判据/目标函数口径修正 + PSF 对账后重跑（§8；本轮不重跑硬件）

## 7. 设备与提交

| 阶段 | 设备动作 |
|---|---|
| 离线实施与自检 | 未占用 SLM #1、大恒 cam 0、激光或 GPU |
| 实验采集 2026-11-28 10:12:01–10:12:28 UTC | 占用 SLM #1 与大恒 cam 0 一次（设备锁 27.169 s），会话 `shutdown()` 关闭，`released=true`、`bench_closed=true`；激光出光与功率未改动 |

提交：`da5b3065 feat(slm): 持续整形（矩形过渡）页 4 与实验运行入口`
（12 个文件；`shell.py` 与其测试整文件纳入，`provenance.py` 只带本报告条目）。

### 7.1 实验执行清单（已执行）

| 步 | 动作 | 结果 |
|---|---|---|
| 0 | 确认设备空闲、用户授权；激光保持现状 | 设备空闲，用户确认后执行 |
| 1 | `--check-model` | 退出码 0；`ok=true`（`predicted_score` 902.70→883.10） |
| 2 | `--self-check` | 退出码 0；13 项断言全 true |
| 3 | plan-only | `grid_size=640`、`span=4`、中心 `(1228, 1107)`、3 个路径点 |
| 4 | `--execute --wait-until-idle 120 --hold-seconds 60 --max-seconds 900 --on-blocked abort` | 退出码 3（未达标 → abort）；见 §4.2 |
| 5 | 采集后核对 | `state=stopped`、`released=true`、`bench_closed=true`、温度无跳变；见 §4.2 |

计划几何与分析窗口（与 2026-11-28 08:23 UTC 闭环计时采集同口径）：

| 项 | 值 |
|---|---|
| 分析中心 | `(1228, 1107)` CCD px |
| 分析窗口 `span` | `4`（步长 2 px，网格 `5×5`）——须与检查点拟合窗口一致 |
| 起始矩形 | 半宽 2.0、半高 2.0 px |
| 最终矩形 | 半宽 3.5、半高 1.5 px |
| 路径点 | 3 个（`max_step_px=1.0`） |
| 检查点 | `data/debug/closed_loop_timing_20261128_cuda/promoted_0016`（`grid_size=640`） |
| 曝光 | `0.05 ms`（沿用同场采集；页面上默认值不同，必须手填） |
| 停留 / 轮次 | 200 ms / 每路径点 8 轮 |
| 保持预算 | 60 s（到点停止，相位保持不回零） |

## 8. 下一步（按性价比排序；本轮**不再重跑硬件**）

| 序 | 动作 | 为什么 / 通过判据 | 占设备 |
|---|---|---|---|
| 1 | 统一判据与优化目标的口径：模型侧减 `background + bias_counts/exposure`，相机侧减暗场偏置，再做各自均值归一；`refine_phase` 的 loss 与 `compare_to_target` 同口径 | 现在 `rel_l2` 被 1369.94 的偏置平台钉在 0.77–0.80，`≤ 0.50` 数学封死（§4.4）。判据：同一探针配置下，修正后的 loss 下降必须与验收 `rel_l2` 下降同向（现在是反向） | 否 |
| 2 | 判据加非退化门槛：窗口信号幅度/能量占比下限（或 `cv_field` 下限），并把 `cv_prediction`/`cv_measured` 改名 `cv_field`/`cv_target` | 现在 `corr ≥ 0.90` 可被 `cv = 6e-5` 的平场骗过；light-only 最优解是把窗口信号压到比基座高 0.5 counts。改名是因为 `cv_measured = 1.3333` 只是掩膜几何常数 | 否 |
| 3 | 候选生成去重：本轮候选相位与已拒候选逐字节相同时不再下发，直接进升级分支（换起点/加大预算/暂停询问） | 本场 8 轮里 7 轮重复同一候选，多花 7 次采集、零新信息 | 否 |
| 4 | 实验短探针量光斑：平相位采 3 帧（必要时加一档离焦），量实测 FWHM 与窗口信号均值，与模型的 14 px / 393 counts 对账 | 决定检查点 `defocus_diopter=0.0060` 是否过期。若实测 FWHM 明显更窄，先重拟合检查点，否则后续闭环仍在错误前向上优化 | 是（一次、数秒） |
| 5 | 目标尺寸与 PSF 对齐：路径点 0 半宽/半高提到 ≥ FWHM 量级，并在 plan-only 加「目标尺寸 < PSF 直接拒绝开跑」预检 | 现在 8×8 px 硬边方块 < 模型 FWHM 14 px，可达集窗口 CV 上限 0.0574 对要求 1.3333 | 否 |
| 6 | 曝光与帧平均：每轮采 N 帧取均值或提高曝光（峰值保持 < 255） | 0.05 ms 下窗口读数 40–115/255，同相位重复给出 corr ±0.07 的噪声带，与要争取的改善量同量级 | 随第 4 步 |
| 7 | 第 1–6 步完成后再重跑 `--execute`，沿用 `--on-blocked abort` | 先保证「模型侧改善 = 实测改善」，再谈路径点推进 | 是（另行授权） |

附：契约 §2「目标边缘软化默认开启」与实现 `soften_edge_px = 0.0` 不一致，需在第 1 步一并定口径
（软边缘目标可避免硬掩膜的 `corr` 上限问题）。
