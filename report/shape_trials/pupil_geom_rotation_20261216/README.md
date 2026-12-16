# 旋转后光瞳几何闭环 B/C 复测记录（2026-12-16）

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **数据/关联脚本**: [`scripts/slm/hwverify_geom_rotation_20261211.py`](../../../scripts/slm/hwverify_geom_rotation_20261211.py)
> **数据/关联脚本**: [`scripts/slm/measure_illumination_pupil_20261202.py`](../../../scripts/slm/measure_illumination_pupil_20261202.py)
> **运行环境**: 硬件；2026-12-16用户人工放行B步重跑，占用SLM #1、Daheng CCD与1064 nm激光，采集后已释放；报告撰写与离线C口径复算未占用设备
> **说明**: 几何旋转窗口③ B/C 复测通过：两轴 r50 240/225 px 互差 15 px（相对大轴 6.25% ≤10%），两遍 r* = 540/540 px 差 0 px ≤4 px；A 轴映射复用 12-11（比例 7509.0 / 7526.0，交叉分量 1.4% / 4.1%）；verdict=PASS，设备与锁已释放；几何线收口，未授权后续设备动作。
<!-- provenance:end -->

## 1. 摘要

2026-12-16 在几何旋转窗口③（SLM #1 + Daheng CCD + 1064 nm 激光，用户人工放行 B 步重跑）完成光瞳几何闭环的 B（面板中心 + 半径）与 C（+1 瓣 E1 饱和盘径 r*）复测，verdict=PASS。A 轴映射复用 12-11 证据（panel-x→camera-x 比例 7509.0，panel-y→camera-y 比例 7526.0；交叉分量 1.4% / 4.1%，信息非门禁）。B 两轴 r50 = 240 / 225 px，互差 15 px（相对大轴 6.25% ≤ 10%），b_gate ok；C 两遍 r* = 540 / 540 px，互差 0 px（≤ 4 px），c_gate ok。设备与锁已释放（slm/cam/laser 全 false）。本步完成后，旋转后光瞳几何的 A→B→C 链路全部通过；几何线收口，后续设备动作须另行批准。

## 2. 硬件占用与释放

- 占用：SLM #1（Santec）、Daheng CCD（USB3 黑白）、1064 nm 激光；独占窗口，采集前核对台架空闲（无 bench.lock、无 AO-shaping 设备进程）。
- 锁：bench.lock 由驱动脚本取得（holder pid 27716），采集结束释放；采后核查两处 bench.lock 均不存在。
- 释放：device_release.json（schema device-release/1）slm/cam/laser 全 false，released 2026-12-16T12:46:21+00:00。

## 3. 采集执行与退出

- 命令（manifest argv）：`--live --from-b --out data/capture/pupil_geom_rotation_20261216 --from-dir data/capture/pupil_geom_rotation_20261211`。
- git_head 39448e0b；manifest schema geom-rotation-live/1；started 2026-12-16T12:16:01Z。
- 执行（run.log）：20:08:36 取锁、A 复用通过；B 中心首次 probe exit=1（20:12:22，center=None），锁释放后 20:16:02 重新取锁重试；20:24:59 B 中心 = (960.0,720.0)；20:41:21 B 半径 x=240 y=225；20:45:57 C probe exit=0；20:46:21 verdict=PASS rstar={1:540.0,2:540.0} diff=0.0；锁释放。
- B 中心首次失败的中间状态已在 run.log 记录，未影响后续（重试成功）。

## 4. A 轴映射（复用 12-11 证据）

复用 data/capture/pupil_geom_rotation_20261211 的 tilt_probe 证据（a_reused gate_ok=true，reasons=[]）：

| 轴 | kx | ky | scale | 交叉分量 |
|---|---|---|---|---|
| panel-x→camera-x | 7508.6 | 102.9 | 7509.0 | 1.4% |
| panel-y→camera-y | −308.6 | 7525.7 | 7526.0 | 4.1% |

- max|位移|：x 轴 62.578 px（周期 120），y 轴 62.767 px，均 > 20 px 门禁。
- 交叉分量口径：x 轴 ky/kx = 1.37% ≈ 1.4%；y 轴 kx/ky = 4.10% ≈ 4.1%。该量在 A 门禁中不作判定，仅作记录。
- 门禁（_gate_a：两轴比例 ∈ [0.8108,1.2162]（归一 7400）且 max|位移| > 20 px 且非 no_shift）：x 比例 1.01、y 比例 1.02，均通过。

## 5. B 面板中心与半径

- 中心（panel_locate/summary.json）：best_center (960.0,720.0)，flat_fwhm_px = 13.30，response = −0.3489675，response_sigma = 0.043874，session_drift = 0.214 px，max_pair_drift = 0.121 px，rejected_count = 0。
- 半径（measure_illumination_pupil_20261202.py 产物 illumination_pupil_20261216_204120.json）：exposure 0.15 ms，verdict radius_px = 225.0、span_px = 450.0、radius_uncertainty_px = 60.0、radius_source = scan_fall_width、scan_centre_panel_px = (1200.0,825.0)、collect_disc_px = 225、zernike_radius_px = 225；axes.x.edge_px = 1440（radius_x = 240）、axes.y.edge_px = 1050（radius_y = 225）。
- 门禁（_gate_b：中心在 1920×1200 面板内、两轴 r50 互差 ≤ 10%（大轴分母）、均 > 0）：r50 x = 240 / y = 225，互差 15 px，相对大轴 6.25% ≤ 10%，b_gate = {ok:true, reasons:[]}。

## 6. C +1 瓣 E1 饱和盘径 r*

- 自采（c_payload.json）：panel_center_px = (960.0,720.0)，radii 扫描 [0,60,90,120,150,180,210,240,270,300,330,360,420,480,540,600,700,800]，repeat = 2，period = 32，axis = 1，frames_saved = 36，enc_scale = 1023，saturated_any = false；曝光预调至 0.02 ms（6 次未收敛），flat_ref saved（peak 2207.0、saturated_px = 0）。
- 离线口径（pupil_boundary_plus1_order_offline_20261211.py，KNEE_PERIOD = 32、KNEE_ENERGY_R = 110、KNEE_KNEE_FRAC = 0.95）：zero_center_cam = (1271.030,1157.365)，每遍 r* 为首个 E1 ≥ 0.95 × 最终 E1 的盘径。
- 结果：r* = 540 / 540 px，互差 0 px ≤ 4 px，c_gate = {ok:true, rstar_diff_px:0}。

## 7. 门禁数值对照

| 门禁 | 门限 | 实测 | 判定 |
|---|---|---|---|
| A 两轴比例（归一 7400） | [0.8108,1.2162] | x 1.01 / y 1.02 | 通过 |
| A max\|位移\| | > 20 px | 62.578 / 62.767 px | 通过 |
| B 中心在面板内 | (0..1920, 0..1200) | (960.0,720.0) | 通过 |
| B 两轴 r50 互差 | ≤ 10%（大轴分母） | 15 px / 240 px = 6.25% | 通过 |
| C 两遍 r* 互差 | ≤ 4 px | 0 px | 通过 |

## 8. 产物清单与 SHA256

主要产物位于 data/capture/pupil_geom_rotation_20261216/：

| 文件 | SHA256 |
|---|---|
| manifest.json | 9d67297086c5d43251e74c06ac483f40333b7f98f133dbd55724934b3fe72b0b |
| panel_locate/summary.json | ad45bbfed66fbc538e94a7226db5c366070062cfa02dd1b08c639be6c2e17b7f |
| panel_locate/measurements.json | dd721dfb0ffead49340cc823bc1c5d2b5a597f02f7f5ed21869ab4acfcfc1e05 |
| pupil_size/illumination_pupil_20261216_204120.json | 96f1997817cb50753c90ba18d98c53cdf7af23b88d7d5eefb009b4f64b27941b |
| c_payload.json | ee31efb752f2329f9a1cacdf691b3a7d209061e995189db2f7c138c063e974a0 |
| c_probe.log | 1bafb439da222a8b23a1bbc6d8e3aa3b3dc98098e6275c8c10cddd77998f0ca4 |
| device_release.json | 041f9a5599e198bf338840ce53f2c7f3df56e41128fce01dac5af555921684e9 |
| run.log | e8147f98a5af7e4426789a38c9c233f64a5c6630b51df39a46f7c69ab3e67b84 |

帧数：knee/frames 37（36 相位帧 + flat_ref）、knee/phases 36；panel_locate 20 个 npz。

## 9. 结论

几何旋转窗口③ A→B→C 全部通过：A 轴映射复用 12-11（交叉分量 1.4% / 4.1%），B 面板中心 (960,720)、两轴 r50 240/225 px（互差 15 px ≤ 10%），C +1 瓣 r* 两遍 540/540 px（互差 0 px ≤ 4 px），verdict=PASS。设备与锁已释放。旋转后光瞳几何闭环收口；后续设备动作（门控整形、共同曝光诊断等）需按各自预注册另行批准。
