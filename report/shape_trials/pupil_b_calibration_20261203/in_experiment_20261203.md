# 路线 (b) 实验执行记录（2026-12-03）

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **数据/关联脚本**: [`scripts/slm/model_in_loop_hw_runbook.py`](../../../scripts/slm/model_in_loop_hw_runbook.py)
> **数据/关联脚本**: [`scripts/slm/probe_optical_path_validity.py`](../../../scripts/slm/probe_optical_path_validity.py)
> **数据/关联脚本**: [`scripts/slm/make_pupil_b_calibration_figures_20261203.py`](../../../scripts/slm/make_pupil_b_calibration_figures_20261203.py)
> **数据/关联脚本**: [`src/ao_shaping/optimizer/wfless/model_in_loop_shaping.py`](../../../src/ao_shaping/optimizer/wfless/model_in_loop_shaping.py)
> **运行环境**: 离线+硬件
> **说明**: 路线 (b) 实验执行记录：probe_status=ok、55 点 Mono12/0.08 ms sweep 未饱和、calibrate 退出 0 但旧门控未过；只记当场事实，诊断留实验后报告。报告页面: http://127.0.0.1:3425/a/o34p34v6lznef2su3jcmdawn5a/
<!-- provenance:end -->

## 阶段目标与待验假设

- 按规划报告执行一次 probe + sweep + 离线 calibrate，只记录**当场发生了什么**：设备状态、参数、原始产物、退出码与释放时刻。
- 不在本报告给出事后诊断结论；关于 FOV bug、tilt 损坏、门控口径切换与包裹相位的判定统一写在实验后报告。

## 当前可信事实（本次实测）

| 项 | 值 | 来源标记 |
|---|---|---|
| 设备 | SLM #1 + Daheng CCD；驱动板 `22030108`（option `23020027`） | 本次 probe 记录 `pupil_b_20261203b` |
| 光路探测 | `probe_status=ok`、位深 12、0.05 ms 峰值 1531/4095 未饱和、`closed_normally=true` | 本次实测 |
| sweep 采集 | 55 点，Mono12 / 0.08 ms，峰值 1014–1888 未饱和 | 本次实测 |
| 与路线 (a) 同口径 | `--zernike-radius 262 --collect-disc 262 --illumination-radius-px 262 --pupil-center 1050,712` | npz 回读核验：`zernike_radius=262`、`collect_disc=262`、`pupil_center=[1050 712]` |
| 焦距尺度（原始校准） | ramp 路径 `S=7739` cam px per 1/period（axis y） | 本次 sweep 反演 |
| calibrate 进程 | `CALIBRATE_EXIT=0`，但旧门控口径未过；运行路径 `bench_geometry.json` 未写入 | 本次实测；退出码 0 表示脚本跑完，非门控通过 |

## 数据或过程

![代表性相位与远场帧](figures/fig1_sweep_phase_farfield.png)

*图 1：代表性 sweep 点的原始相位（`twilight`）与远场（`inferno`，中心裁剪）。渲染图仅供可视化；CV/EE 一律由原始帧计算。大系数 `defocus+4.00` 用于显示包裹相位修复的适用区间，不参与窄系数拟合。*

![55 点 sweep 原始指标](figures/fig3_sweep_metrics.png)

*图 2：`sweep_records.npz` 原始 FWHM 响应与质心轨迹。flat FWHM 15.52 camera px；tilt 斜率当场记录为 1.168 cam px/rad（x −1.175、y +1.162），是否可信留待实验后判定。*

| 步骤 | 结果 | 原始证据 |
|---|---|---|
| 六步光路探测 | `probe_status=ok`，正常关闭 | `pupil_b_20261203b` 光路记录 |
| sweep | 55 点全部落盘，峰值未饱和，SLM 12:18:04 正常关闭 | [`sweep_records.npz`](../../../data/model_in_loop_hw_pupil_20261202/sweep_records.npz)、`frames/sweep/` |
| calibrate（旧口径） | 退出码 0，门控未过，未写运行路径几何 | `calibrate_stage.log` |

## 关键判断与证据（分层）

| 判断 | 层级 | 证据 |
|---|---|---|
| probe 与 sweep 设备正常、帧未饱和 | 已实测 | probe 状态、位深/峰值、正常关闭记录 |
| 55 点参数与路线 (a) 一致 | 已实测 | npz 回读三个参数 |
| 旧口径门控未过 | 已实测 | calibrate 日志；原因待实验后分析 |
| focal scale 三路是否一致 | 未验证（本报告阶段） | 需离线 FOV 与物理交叉核对 |

## 设备释放状态

- 光路探测于 09:40:12 释放；sweep 于 09:44:31 开启（间隔约 240 s，≥220 s）。
- sweep 结束后 SLM #1 于 12:18:04 正常关闭；CCD / 激光随脚本释放，离线 calibrate 未占设备。
- 本报告撰写期间未启动任何设备进程；`.device.lock` 不存在。未停止或杀掉非本会话启动的设备进程。

## 未决问题与下一步

- calibrate 为何在退出码 0 下门控未过：见实验后报告的口径分离与 bug 修复。
- tilt 斜率 1.168 cam px/rad 是否可用：见实验后报告的物理交叉核对。
- 下一篇：离线复算与口径收敛后，再决定是否安排新的实验验证（本报告不提出设备动作）。
