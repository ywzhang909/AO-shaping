# Agent 当日记录 2026-11-22（未提交工作树改动；本轮未占设备，全部离线）

本轮无提交、未实验：SLM/CCD/激光均空闲、无锁持有。改动集中在 SLM 衍射效率探针重构、
CLI 契约更新、MIL 落盘 helper 内联、新报告与 provenance 登记、文档同步。

## 1. 衍射效率探针（`tools/slm/calibration/diffraction_efficiency/probe.py`）重构

- **积分口径三条坑（实测修正）**：每个 ROI 必须扣自身环带背景（空窗不扣会积出与级次同量级的
  噪声基座）；ROI 半径按实测光斑 FWHM 定标（按级次间距比例取会放大 8 倍、弥散晕主导）；
  闪耀光栅两侧天然不对称，能量主要进单一一级次，另一侧只是泄漏 floor——报告读
  `orders.blaze_order` / `blaze_energy` / `mirror_leakage` 与 `separation_check`，
  **不得把两侧当共轭级次、要求平分能量**。
- **曝光预检与质量门禁**：开拍前在平场图案上用乘法阶梯把峰值拉进满量程 25%–80%（目标 45%）；
  平场与闪耀两帧**共用同一曝光**（效率是能量比，分两次曝光不可比）；任一帧存在顶到满量程的像素、
  或平场峰值跑出接受带，`quality.qualified=false`，CLI 抛非零退出，产物照常落盘可复核。
- **标定参数必须显式给**：无几何标定时 ±1 级落点靠光栅周期估算，**本台实测该估算误差可达 6 倍**，
  真测量必须传 `--separation-px` / `--lobe-axis`；缺省结果只作相对指标（标签 `粗略/未定标`），
  不冒充绝对衍射效率。
- **满量程一律取相机位深**：`full_scale(frame, camera=cam)`（12-bit 帧在 uint16 容器里时
  `np.iinfo(dtype).max` 是 65535，会把满量程判成"只用 6%"）；`SATURATION_WARN_FRACTION` 与
  曝光接受带上界同源 `ACCEPT_HIGH`，勿另立阈值。

## 2. CLI 契约：命令数 20 → 21

`main.py` 现注册 **21** 个命令，名单由 `tests/ao_shaping/runners/test_cli_contract_freeze.py::EXPECTED_COMMANDS`
冻结。`docs/dev/entry_points.md`、`docs/dev/module_inventory.md` 已同步。
**注意**：后续增删命令须同步更新冻结名单与两处文档，三处缺一即测试/文档漂移。

## 3. `runner_common.py` 的 MIL 落盘 helper 已内联

`runners/model_in_loop_io.py` 曾由 #205 批次外提，随后随 MIL 外围移除（`e7d9a305`）**删除并重新内联回
`runner_common.py`**（`save_model_in_loop_results` / `save_model_in_loop_config` / `_model_in_loop_json_payload`，
见 `runner_common.py:3338` 段注释）。**`model_in_loop_io` 模块已不存在，勿再按该模块导入。**

## 4. 新增报告：transfer 效率与闭环数据复用计划（未实验）

`report/shape_trials/transfer_efficiency_and_closed_loop_data_reuse_plan_20261121/plan.md` 已写入并登记
`scripts/_common/provenance.py::REPORTS`（唯一映射源，新增/移动报告须同步三处）。
要点：#234/#236 双门有效 fail、#247 轴映射两轮均未冻结、#238 缺暗场、SLM USB 物理掉线，
**物理测试门控置顶**；方案为 `train / selection_validation / final_test` 三层分组、冻结快照并行分支、
同起点同预算配对物理比较。模型与数据复用一律先离线做，不得靠调模型或复用数据给双门翻案。

## 5. 效率匹配实验计划执行回填

`docs/dev/efficiency_match_experiment_plan_20261121.md` 追加当日执行回填（不改冻结设计、不授权窗口）：
可微相位逐轮回放诊断（121 帧重建，符号一致性 0.611、单调像素 0.06%；lr 0.05 最优，0.08/0.12 终态损失
差 +8%/+22%）；Zernike 方向一致性与 residual lr 诊断（后 10 轮方向余弦中位数 0.9978、91.2% 后段一致）。
**可微像素级优化不应放大 lr；像素级诊断与低维处方不可混用。**

## 6. 设备状态：SLM 控制器 USB 物理掉线（延续 11-21）

2026-11-21 晚打开设备前失败（`-10002 未找到USB设备`），`Get-PnpDevice` 枚举不到任何 Santec/SLM，
无残留句柄，判定为控制器/线缆/供电层物理掉线，**非代码问题**。需人工检查后重测；
在此之前不再反复 open。实验前仍须过六步光路预检（`libs/skills/ao-optical-path-calibration/SKILL.md`）。

## 7. 数据与文档同步

- `dump/README.md` 记录 2026-11-22 data 引用审计：`data_reference_inventory.py` 重生成
  `report/data_reference_inventory.md`（1 174 条唯一引用 / 303 个报告文件，零引用 top 11），
  并完成 `data/debug/<top>/<run>` run 级归档。
- `docs/dev/report_subdir_index.md` §2.1 标注为部分清单（截至 2026-10-27），后续新增系列未逐条登记，
  以目录本身为准。
- 同步更新：`docs/INDEX.md`、`docs/architecture.md`、`docs/gui.md`、`docs/slm/slm_gui_manual.md`、
  `docs/tools/slm_diffraction_efficiency.md`、`docs/user/cli-reference.md`、
  `docs/GUI/slm/multi_slm_controller/multi_slm_controller_user_manual.md`、
  `src/ao_shaping/tools/slm/README.md`、`README.md`、`report/README.md`。

## 8. 本轮 Agent 注意事项小结

- 探针类工具：无标定不测绝对效率；曝光门禁不得绕过；满量程判断必须走相机位深，不得用帧 dtype 极值。
- 任何新 CLI 命令：同步 `EXPECTED_COMMANDS` + `entry_points.md` + `module_inventory.md` 三处。
- 新增/移动报告：先登记 `provenance.py::REPORTS`，再跑 `sync_report_provenance.py --check`。
- 引用 `model_in_loop_io` 的旧代码/文档已失效，一律走 `runner_common`。
- 设备掉线先做物理排查，不要在代码层反复重试。
