# 持续整形（矩形过渡）功能实施报告

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **数据/关联脚本**: [`scripts/slm/continuous_shaping_run_20261128.py`](../../../scripts/slm/continuous_shaping_run_20261128.py)
> **运行环境**: 离线（未占用 SLM/CCD/激光；实验采集须用户另行授权的实验窗口）
> **说明**: 持续整形（矩形过渡）功能实施报告：页 4 交互入口 + ContinuousShapingSession 核心 + SessionHardwareBench；离线自测（核心 28 + 页面 16 + 外壳 16）与 ruff 全绿。实验系统运行入口 scripts/slm/continuous_shaping_run_20261128.py （plan-only / self-check / check-model / execute）。硬件实测段落待采集后回填。
<!-- provenance:end -->

**日期**：2026-11-28
**本周重点方向**：动态整形
**状态**：离线实施与自测已完成；实验采集（`--execute`）待用户确认参数后执行，尚未占用设备

## 摘要

在 Beam Quality 桌面控制台新增第 4 页「持续整形 · 矩形过渡」：输入初始矩形与最终矩形
（边长、面积、位置均可不同），系统沿路径点逐段闭环整形，每一次实际下发到 SLM 的相位
都对应一次 CCD 采集与落盘记录，到达最终矩形后进入保持阶段持续闭环，直到手动停止。
需求经三轮逐项确认（Q1–Q20 全部接受，每步停留默认 200 ms），接口契约见
`docs/dev/continuous_shaping_contract_20261128.md`。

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

## 4. 离线验证结果

全部用仓库虚拟环境 `.venv\Scripts\python.exe`；实验系统（SLM/CCD/激光）未被打开。

| 命令 | 退出码 | 结果 |
|---|---|---|
| `python -m pytest tests/ao_shaping/gui/slm/test_continuous_shaping.py tests/ao_shaping/gui/slm/test_continuous_shaping_page.py --import-mode=importlib -q` | 0 | `44 passed in 5.08s`（核心 28 + 页面 16） |
| `python -m pytest tests/ao_shaping/gui/ccd/test_beam_quality_shell.py --import-mode=importlib -q` | 0 | `16 passed in 3.02s`（第 4 页注册与惰性创建） |
| `python -m ruff check`（6 个功能文件 + `shell.py` + `provenance.py`） | 0 | `All checks passed!` |
| `python scripts/_common/term_unify_20261016.py --check` | — | 本功能文件 0 处漂移（其余漂移属其它并行车道的既有文件） |
| `python scripts/slm/continuous_shaping_run_20261128.py`（plan-only） | 0 | 打印计划：`grid_size=640`（读自检查点）、`span=4`、3 个路径点 |
| 同上 `--self-check` | 0 | 13 项断言全 `true`：`stopped`、`hold_sampled`、`every_push_saved`、`every_capture_saved`、`slm_state_recorded`、`bench_closed`、`no_driver_imported` 等 |
| 同上 `--check-model` | 0 | `phase_shape=[640,640]`、`analysis_shape=[5,5]`；`predicted_score` 3 轮 907.84→902.70（2.29 s），12 轮 →883.10（2.56 s） |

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
- [ ] 实验采集（`--execute`），待用户确认参数后执行
- [ ] 采集后回填 §4 实验段与 §5 实测数值

## 7. 设备与提交

本阶段未占用 SLM #1、大恒 cam 0、激光或 GPU；无硬件动作与释放。

### 7.1 实验执行清单（待用户确认后执行）

| 步 | 动作 | 判据 / 记录 |
|---|---|---|
| 0 | 确认设备空闲、用户授权在有效期内；激光出光与功率保持现状（脚本不控制） | 设备锁与占用在回复中明确报告 |
| 1 | `python scripts/slm/continuous_shaping_run_20261128.py --check-model` | 退出码 0；`ok=true`；已通过（`predicted_score` 902.70→883.10） |
| 2 | 同上 `--self-check` | 退出码 0；13 项断言全 true；已通过 |
| 3 | 同上 plan-only（默认参数） | 打印 `grid_size=640`、`span=4`、中心 `(1228, 1107)`、3 个路径点；已通过 |
| 4 | 同上 `--execute --wait-until-idle 120 --hold-seconds 60 --max-seconds 900 --on-blocked abort` | 整场只开关设备一次；结束写 `session.json` / `summary.json` / `optical_path_record.json` / `release.json` |
| 5 | 采集后核对 | `summary.state ∈ {stopped, fault}`；路径点接受数、保持采样数；`slm_state.jsonl` 温度无 > 2 °C 跳变；设备锁 `released=true` |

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
