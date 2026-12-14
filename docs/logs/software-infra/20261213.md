# 2026-12-13 当日注意事项

> 依据：12-12 / 12-13 工作树全部修改（ROADMAP 当日执行表、`src/` 新增与改动、新增脚本与测试、报告 provenance 补录）。

## 1. 新增模块的放置与依赖约束（新增代码必读）

- **`src/ao_shaping/utils/wavefront/zero_order_calibration.py`（新）**：未调制 0 级光斑复场标定容器
  `ZeroOrderCalibration`（`load/save_zero_order_calibration`）。**`utils` 是零 torch 叶子包**：本模块
  不得 import torch、不得 import 任何驱动。默认关闭：`ZeroOrderCalibration()` 恒等与 `None` 都让
  `apply_zero_order_field_overlay` **逐位原样返回**；被拒绝的标定（`reject_reason is not None`）同样
  恒等禁用，不得「拒绝后仍被悄悄使用」。
- **`src/ao_shaping/tools/ccd/dark_subtract.py`（新）**：暗场扣减。纯数学 `subtract_dark` 不依赖驱动/GUI；
  与驱动的衔接**只在** `DarkFieldSubtractor.from_camera` 一处且必须显式调用；tools 层对驱动类型用
  `TYPE_CHECKING` 引用，避免 tools ↔ drivers 循环导入。
- **`BaseCamera.dark_subtractor()`（`drivers/ccd/base.py` 新增）**：驱动层只留薄入口，**函数体内惰性导入
  tools 层**以维持「drivers 不静态依赖 tools」的单向依赖。新增类似跨层入口一律仿此模式。
- **`FrameSource` 协议扩展（`gui/ccd/beam_quality/frame_source.py`）**：新增 `serial`、
  `readback_exposure_ms`、`dark_subtractor` 三个成员；`CameraFrameSource` 已实现，仿真/未打开源返回
  `None`。改动帧源实现时须保持协议三成员语义。

## 2. 可微前向 0 级叠加的接入口径（issue #247）

- `ZernikeCoefficientOptimizer` 新增可选参数 `zero_order_calibration`（默认 `None` = 关闭，输出与引入
  本特性之前**逐位相同**）；标定容器**冻结**，换标定必须走 `set_zero_order_calibration` 入口，
  直接改属性会被校验拒绝。
- 叠加位置**固定**：`interpolated_pupil_field` 之后、`apply_model_error_terms` **之前**——相机离焦与
  光路倾斜因此正确作用于 0 级。0 级与调制场只在**复场层相干叠加**，**禁止在强度图上直接相减**
  （重叠区有干涉项；强度相减仅在空间可分离时作近似）。
- 模板形状必须与远场网格一致，否则 `ValueError`（**不静默 broadcast/裁剪**）；总能量增量 =
  `absolute_amplitude²`，梯度只流向相位。

## 3. 暗场扣减的判定口径（新代码与新测试共同冻结）

- 有暗场（**同序列号 + 同曝光档**，相对容差 2%）：逐像素扣减，背景钉为 `0.0` 传给 `analyze_frame`——
  本底已被真实暗帧取走，若再让全图中值自估等于**扣两遍**，半高/质心口径会偏移。
- 无暗场：原样返回、背景 `None`，走全图中值旧口径，保持兼容。
- 暗帧形状不一致**直接报错**，不静默截断或裁剪（换过 ROI 的暗帧不能跨 ROI 复用）；扣减后负值钳 0
  （读出噪声，下游半高/质心口径要求非负）。
- 暗帧归档按**manifest 内真实 serial** 登记（`list_dark_serials`），目录名/缺失清单条目直接跳过。

## 4. 当日报告、门禁与计划载体（纪律）

- **ROADMAP 为滚动计划载体**：`docs/dev/plans/ROADMAP.md` 承载「下一工作块 + issue 状态同步」；
  `next_experiment_plan_*` 不再追加按日内容。新增采集/实验计划一律入 ROADMAP 或其引用文件，**每份必绑
  GitHub issue**。
- **冻结门禁不放宽**：目标相位五盘逐盘通过；但同曝光 gray0 平场峰值 4095、饱和 751 px 未满足冻结门禁，
  已按硬门禁停止——未放宽、未替代分母、未把不达标报成达标。任何后续改动不得回改此裁定。
- **报告 provenance**：新报告/补录报告须带 provenance 头（生成脚本、复现命令、运行环境、边界说明）；
  `report/data_reference_inventory.md` 已按当日数据重生成，勿手工改其中的派生清单。
- **issue 状态（当日评论，均保持开放）**：#247（零级探测已采、接入可微前向未做）、#254（写盘提速
  已落地、P0 三层配对未达成）、#259（e1e2e3 离线复核与 12-08 判读零差异）、#264（五盘收敛、共同曝光
  饱和按门禁停止）、#221（同曝光联合判定未成立）；#266 双权重闭环设计已冻结待放行。不因时间流逝或
  报告落地而关闭 issue。
- **术语登记**：T-106 双权重交替闭环、T-107 实测远场回灌已入 [docs/terminology_glossary.md](../terminology_glossary.md)
  （**不入** `term_unify_20261016.py` 强制规则）。新词先在 §3 登记。

## 5. 设备纪律（上机脚本共性约束）

- 当日设备窗口已释放（SLM close → camera close → 锁释放）；**SLM `-10002` 已解除**。hwverify 类上机脚本
  遇 `SLM_Ctrl_Open == -10002` **立即停止、不重试**，报手动恢复。
- 上机前核对台架空闲（无 `bench.lock`、无 AO-shaping 设备进程）；授权边界内运行，不改历史报告、
  预注册阈值与他人未提交文件；占用 SLM/CCD/激光须在回复中明确报告。
- 离线复核脚本（`hwverify_pupil_knife_edge_20261212.py` 分析部分、`beam_profile_section_from_image_20261211.py`、
  `weekly_shaping_figures_20261211.py`）不占设备，8-bit 饱和帧的截面拟合用单侧约束超收高斯（见脚本头）。

## 6. 验证要求

- 当日新增测试：`tests/ao_shaping/utils/wavefront/test_zero_order_calibration.py`、
  `tests/ao_shaping/algorithm/signal_processing/test_zero_order_forward.py`、
  `tests/ao_shaping/tools/ccd/test_dark_subtract.py`、
  `tests/ao_shaping/scripts/slm/test_hwverify_pupil_knife_edge_20261212.py`。
- 改动相关模块后跑**定向** pytest 即可（无需全量）；本机 pytest 退出阶段偶发 `0xc0000139`
  faulthandler 转储属已知噪声，以 pytest 汇总行与退出码为准。
