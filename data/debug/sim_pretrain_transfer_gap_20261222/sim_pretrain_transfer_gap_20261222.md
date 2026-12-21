# 仿真预训练迁移误差离线审计与单模型入口报告

- 日期：2026-12-22
- 范围：仿真预训练迁移（离线审计、离线适配、测试、下一轮单模型入口与配置）
- 约束：纯离线，设备停机；未打开 SLM/USB/相机、未枚举设备、未改网卡、未申请采集锁、未修改原始数据；派生与配置隔离于 `data/debug/sim_pretrain_transfer_gap_20261222/`

## 1. 准入判定

- **NO-GO**（冻结三项联合：**FAIL**）。
- 判定依据唯一：只按冻结三项（EE_ROI ≥ 0.5、核心区 CV ≤ 1.5、target_pearson ≥ 0.5）在**真实 transfer shaping final 相位盘**对应实测帧上的联合结果。
- 对照：5 个形状的真实 transfer shaping final（`phases/{shape}_final.npz`，相位盘 SHA 与 `phase_meta.json` 登记逐位一致），**0/5 联合通过**，全部 EE_ROI 失败。
- `plan_a/*_final_3_transfer.npy` 为互异 blaze 几何对照，已显式排除，未参与任何冻结判定；审计脚本还校验了 blaze 相位 SHA 与真实 transfer final 相位 SHA 无交集。

## 2. 实跑命令、退出码与测试通过数

| 步骤 | 命令（仓库根目录） | 退出码 | 结果 |
|---|---|---:|---|
| 离线适配单测 | `.venv\Scripts\python.exe -m pytest -q tests/ao_shaping/tools/slm/transfer/test_pretrain.py tests/ao_shaping/tools/slm/transfer/test_transfer_gap.py` | 0 | 16 passed（新增 8 + 原有 8） |
| 迁移误差审计 | `.venv\Scripts\python.exe scripts\slm\audit_sim_pretrain_transfer_gap.py --config data/debug/sim_pretrain_transfer_gap_20261222/audit_config.json` | 0 | verdict method=NO-GO, frozen_joint=FAIL, control_shapes=5 |
| 单模型入口干跑 | `.venv\Scripts\python.exe scripts\slm\sim_pretrain_single_model_entry.py --shape square` | 0 | dry-run, blocking_pass=True, device_touched=False |
| 模拟设备测试 | `.venv\Scripts\python.exe scripts\slm\sim_pretrain_single_model_entry.py --shape square --simulate-device` | 0 | 生成已知真值线性相机探针，device_touched=False |
| 放行保护核对 | `.venv\Scripts\python.exe scripts\slm\sim_pretrain_single_model_entry.py --shape square --execute` | 0 | 未给授权仍保持 dry-run，device_touched=False |

## 3. 真实 transfer shaping final 冻结三项独立复算

冻结分母：`frozen_denominators.ee_roi_denominator = 76374411.0`（平场全帧总能量，运行登记唯一来源）。

| 形状 | EE_ROI | 核心区 CV | target_pearson | 联合 | 与登记最大漂移 |
|---|---:|---:|---:|---|---:|
| square | 0.003036 | 1.3089 | 0.5349 | FAIL | 0.00e+00 |
| triangle | 0.002396 | 0.7383 | 0.7270 | FAIL | 0.00e+00 |
| circle | 0.002769 | 1.0543 | 0.6179 | FAIL | 0.00e+00 |
| star | 0.001914 | 0.8054 | 0.6310 | FAIL | 0.00e+00 |
| cross | 0.003295 | 1.9768 | 0.2933 | FAIL | 0.00e+00 |

- 实测确认：由存档帧 `plan_a/{shape}_final_1_self.npy` 独立复算，与 `capture_manifest.json` 登记逐字段一致，漂移为 0。
- 全部形状均满足 `core_cv ≤ 1.5`（除 cross 外）与 `target_pearson ≥ 0.5`（除 cross 外），但 **EE_ROI 全部远低于 0.5**，故联合 FAIL；cross 三项中两项也未过门。
- 扣台基/扣零级只作并列诊断，未改写冻结判据，不构成翻案。

## 4. 四类迁移误差（实测锚点 vs 仿真配置）

| 轴 | 实测锚点 | 仿真配置 | 定性 |
|---|---|---|---|
| 台基 | 实测帧边框条带中位数 15 counts；既有归因记录 c0≈16 counts | background=0.0, sigma_ccd_px=0.0 | 观测方程缺加性台基；窗内归一口径下 r≤20 占比不具诊断意义，仅作并列诊断 |
| 曝光 | 运行登记 exposure_ms=0.12, peak=2985.0, saturation_px=0；实测 final 帧 peak 1240–1527、饱和 0 | 合成曝光循环 [0.5, 1.0, 1.5]；无传感器饱和与噪声模型 | 仿真曝光周期与实机同曝光窗口不同量级；不构成冻结三项翻案依据 |
| 光瞳 | 受照光瞳 R=262.0 px @ [1050.0, 712.5]，占面板面积 9.3599%；真实相位盘落在光瞳内方差比例 0.0956–0.1456 | 控制网格 grid_size=32；origin=[64.0, 64.0]（默认 fft//2 历史占位） | 相位作用于整块 1200×1920 面板而受照光瞳仅占约 9.36%；默认原点不是相机像元原点，需注入 bench |
| PSF 尺度 | 平场光斑 FWHM=15.0×14.0 CCD px（像元 2.2 μm） | fft_size=128, pixel_samples=1, sigma_ccd_px=0.0 | 模型无 CCD 展宽/噪声；既有归因记录模型 r≤20 占比 47.45% vs 实测 83.92%，差 36.47 pp |

说明：光瞳与 PSF 两轴的「既有归因 36.47 pp 差距」「模型 vs 实测占比」来自 `data/debug/forward_model_gap_attribution_20261221/forward_model_gap_attribution_20261221.md` 的冻结归档引用，属**离线推断**，未在本脚本重跑另一车间的模型。

## 5. 本轮新增离线适配与代码

- `src/ao_shaping/tools/slm/transfer/transfer_gap.py`：纯函数模块（台基估计、冻结 `camera_xy` 窗口采样、冻结三项独立复算、冻结门禁判定、曝光诊断、FWHM、光瞳内相位方差占比）。冻结指标委托现有 `multishape_objective.image_metrics`，不另立口径；不导入任何设备驱动。
- `tests/ao_shaping/tools/slm/transfer/test_transfer_gap.py`：8 个离线单测（边界、越界拒绝、冻结分母不可替换、门禁边界、饱和计数、高斯 FWHM、光瞳比例）。
- `scripts/slm/audit_sim_pretrain_transfer_gap.py`：只读存档审计脚本，输出 `audit_result.json` 与 `audit_result.md`。
- `scripts/slm/sim_pretrain_single_model_entry.py`：下一轮单模型入口，支持无设备 dry-run 与 `--simulate-device` 模拟设备测试，含前置门禁与自动停止条件；`--execute` 必须同时给 `--i-have-authorization` 才构造上机命令，本入口自身永不打开设备。
- 配置与产物：`data/debug/sim_pretrain_transfer_gap_20261222/audit_config.json`、`single_model_config.json`、`audit_result.json`、`audit_result.md`、`single_model_dry_run.json`、`simulated_device_probe/`。

## 6. 下一轮单模型上机入口与门禁

- 候选检查点：`data/debug/mil_transfer_rounds_20261202_corrected_01/session/promoted_0016/frozen_parameters.json`（SHA256 `a01ae197...`，grid_size=384，fft_size=1024，origin=[1225.98, 1104.10]，已是相机像元原点，非默认 fft//2）。
- 相位盘候选：5 个真实 transfer final，SHA 与登记一致；dry-run 以 square 为例门禁 7/7 通过（其中背景/噪声为不阻断诊断项）。
- 前置门禁（阻断）：检查点 SHA256、相位盘 SHA256、控制网格与 model_phase 匹配、原点非默认 fft//2、光瞳几何声明、冻结门禁登记存在；另报背景/噪声为 0 的非阻断诊断。
- 自动停止条件：
  1. 任一帧饱和像素数 > 0 即拒收该轮，不继续优化；
  2. 零相位帧质心相对平场基线漂移 > 20 px 即停，判为光路漂移而非算法效应；
  3. 冻结三项任一未过门只记录，不宣布成功；
  4. 对照相位盘 SHA 与登记不一致即停，禁止用 blaze 或几何对照替代 transfer final；
  5. 设备锁被占用即停；本轮 dry-run 不申请锁、不枚举设备。
- 模拟设备测试：`--simulate-device` 调用离线 `simulate` 生成已知真值线性相机探针（匹配模型数值恢复测试；非实测光路、非采集），`device_touched=False`。

## 7. 剩余缺口

1. 设备停机，本轮无法获取新实测；单模型上机尚未执行。
2. 受照光瞳的冻结 R=262 px 与刀口实测 R≈235 px 仍冲突，且光瞳门控/光斑尺寸可行性尚未在机上验证。
3. 检查点 `background=0.0`、`sigma_ccd_px=0.0` 与实测台基/展宽不符；仿真观测方程尚未纳入加性台基、相机噪声与饱和模型。
4. 光瞳外约 90% 面板面积的相位未被调制、留在 0 级，这是 EE_ROI 全部失败的直接物理阻塞，尚待光瞳内门控验证。
5. 仿真默认 `origin=(fft//2, fft//2)` 与历史检查点 [64,64] 占位仍是旧路径，需上机时强制注入 bench 原点。
6. 既有归因 36.47 pp 差距为离线引用，未在本轮复现。

## 8. 待登记条目（由 lead 同步，本车道未改 `report/README.md` 与 provenance）

- 新增模块：`src/ao_shaping/tools/slm/transfer/transfer_gap.py`；新增单测：`tests/ao_shaping/tools/slm/transfer/test_transfer_gap.py`。
- 新增脚本：`scripts/slm/audit_sim_pretrain_transfer_gap.py`、`scripts/slm/sim_pretrain_single_model_entry.py`。
- 本任务审计产物目录：`data/debug/sim_pretrain_transfer_gap_20261222/`（`audit_config.json`、`audit_result.json`、`audit_result.md`、`single_model_config.json`、`single_model_dry_run.json`、`simulated_device_probe/`）。
- 报告文件：`data/debug/sim_pretrain_transfer_gap_20261222/sim_pretrain_transfer_gap_20261222.md`（如需纳入正式报告索引与溯源登记，请 lead 统一同步）。
