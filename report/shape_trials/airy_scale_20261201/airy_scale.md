# 艾里斑尺度标定与自动探测（理想衍射极限光斑）

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/airy_scale_probe_20261201.py`](../../../scripts/slm/airy_scale_probe_20261201.py)
> **复现命令**: `python scripts/slm/airy_scale_probe_20261201.py --run data/debug/slm_transfer/airy_sameexposure_20261201 --out-json report/shape_trials/airy_scale_20261201/airy_scale.json --out-md report/shape_trials/airy_scale_20261201/airy_scale.md`
> **运行环境**: 纯离线判读已落盘采集；不占 SLM / CCD / 激光
> **说明**: 艾里斑尺度标定与自动探测：斜坡反解 K→焦距自检、reference 零相位斑 FWHM→等效口径与 r0。约 3 分钟可复算；`--self-test` 先跑合成自检。2026-12-01 起以同曝光锁采集（reference+ramp 全 0.066 ms）覆盖 r2 口径结果；FWHM 对外引用 measure_spot 口径（与 npz fwhm0 同源）。
<!-- provenance:end -->

- schema: `ao_shaping.airy_scale.v1`
- 采集目录: `data\debug\slm_transfer\airy_sameexposure_20261201`
- 生成脚本: `scripts/slm/airy_scale_probe_20261201.py`

## 1. 光学参数（来源见 JSON ``optics.sources``）

| 参数 | 值 |
| --- | --- |
| λ | 1064 nm |
| f | 125 mm |
| p_slm | 8.00 µm |
| p_ccd | 2.20 µm |
| px_per_rad | 56818.2 CCD px/rad |
| ramp_gain_px (理论) | 7556.8 |

## 2. 斜坡反解（f = K·p_slm·p_ccd/λ）

| 轴 | C (px per rad/SLM px) | K (px/周期) | f_est (m) | 残差 RMS (px) | 理论 K | \|ΔK/K\| | K（整窗重心） | K（manifest spot_xy） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| x | 1201.29 | 7548.0 | 0.124853 | 0.230 | 7556.8 | 0.12% | 6729.3 | 7549.9 |
| y | 1208.92 | 7595.9 | 0.125646 | 0.034 | 7556.8 | 0.52% | 6788.3 | 7596.7 |

逐探针（位移 = 该探针质心相对 `reference_start` 质心在本轴 CCD 方向上的投影）：

| 探针 | 周期 | 符号 | g (rad/SLM px) | 位移 (px) | 理论位移 (px) | 残差 (px) |
| --- | --- | --- | --- | --- | --- | --- |
| ramp_x_64_-1 | 64 | -1 | -0.09817 | -117.56 | -118.08 | +0.52 |
| ramp_x_64_1 | 64 | +1 | 0.09817 | 118.48 | 118.08 | +0.41 |
| ramp_x_128_-1 | 128 | -1 | -0.04909 | -57.96 | -59.04 | +1.07 |
| ramp_x_128_1 | 128 | +1 | 0.04909 | 59.64 | 59.04 | +0.60 |
| ramp_y_64_-1 | 64 | -1 | -0.09817 | -118.62 | -118.08 | -0.54 |
| ramp_y_64_1 | 64 | +1 | 0.09817 | 118.71 | 118.08 | +0.64 |
| ramp_y_128_-1 | 128 | -1 | -0.04909 | -59.36 | -59.04 | -0.32 |
| ramp_y_128_1 | 128 | +1 | 0.04909 | 59.41 | 59.04 | +0.37 |

## 3. 零相位基准斑尺寸（reference_start）

| 量 | 值 |
| --- | --- |
| FWHM_x | 15.162 px |
| FWHM_y | 13.929 px |
| FWHM 直径（均值，剖面口径） | 14.545 px |
| **FWHM 直径（measure_spot 口径，对外引用）** | **15.724 px** |
| 两口径差（剖面 − measure_spot） | -1.179 px |
| FWHM_x（measure_spot 口径） | 16.466 px |
| FWHM_y（measure_spot 口径） | 14.667 px |
| 像散差 FWHM_x−FWHM_y（measure_spot） | +1.799 px |
| EE90 直径 | 51.501 px |
| EE90 / FWHM | 3.54 |
| EE90（同窗口同 r0 的合成艾里） | 30.486 px （实测偏 +68.9%） |
| 帧数 / 曝光 | 5 / 0.066 ms |
| 质心 | (1227.84, 1107.33) px |

会话末的第二次零相位参考（同曝光；不加这一块，跨会话差与会话内漂移分不开）：

| 量 | 值 |
| --- | --- |
| FWHM 直径（reference_end，剖面口径） | 15.207 px （对 reference_start 偏 +4.55%） |
| FWHM 直径（reference_end，measure_spot 口径） | 16.227 px （对 reference_start 偏 +3.20%） |
| 像散差变化（FWHM_x−FWHM_y） | +2.69 px （+1.80 → +4.49 px） |
| 曝光是否相同 | 是 （0.066 ms） |
| 峰值功率比（end/start） | 1.005 |
| 质心漂移 | 0.96 px |

## 4. 艾里等效量

对外引用用 measure_spot 口径（与 `data/slm_geometry_calib_20261111.npz` 的 `fwhm0` 同源）；剖面口径只作内部参考，因为它定的 `mask_radius` 会反过来影响 K。

| 量 | measure_spot 口径（主） | 剖面口径（内部参考） |
| --- | --- | --- |
| FWHM 直径 | 15.724 px | 14.545 px |
| r0_px = FWHM/0.8436 | 18.639 px | 17.242 px |
| r0_px（由 D_eff 回代） | 18.639 px | 17.242 px |
| 等效口径 D_eff | 3.956 mm | 4.277 mm |
| recommended_side_px = 2·r0_px | 37.28 px | 34.48 px |

## 5. 交叉核对

| 项 | 值 |
| --- | --- |
| K_x_measured_px_per_period | 7547.95 |
| K_x_npz_Kx | 7555.52 |
| K_x_rel_dev_vs_npz | 0.100% |
| K_y_measured_px_per_period | 7595.87 |
| K_y_npz_Ky | 7628.99 |
| K_y_rel_dev_vs_npz | 0.434% |
| fwhm_npz_px | 15.404 |
| fwhm_measured_px | 14.5452 |
| fwhm_rel_dev_vs_npz | 5.575% |
| fwhm_measure_spot_px | 15.7238 |
| fwhm_measure_spot_rel_dev_vs_npz | 2.076% |
| fwhm_profile_vs_measure_spot_delta_px | -1.17861 |
| f_est_mean_m | 0.12525 |
| focal_rel_dev_vs_calibration | 0.00199741 |
| f_from_npz_Kx_m | 0.124979 |
| f_from_npz_Ky_m | 0.126194 |

## 6. 警告

- 实测斑无零点，r0 为等效量；本实验系统高斯照明无硬光阑
- 重信用圆孔掩膜半径 29.09 px = 2×FWHM；整窗重心在 Λ=128（相邻级间距 ~59 px）会被零级拉低，见 ramp.K_from_full_window_centroid
- EE90 实测 51.50 px 比同窗口同 r0 的合成艾里斑 30.49 px 大 68.9%：实测斑比艾里更长尾（高斯照明包络/像差），EE90 不宜用于反解口径
- FWHM（剖面口径）14.545 px 与 npz fwhm0 偏差 5.58%（>5%）：**口径不同不可比**，npz 的 fwhm0 是 measure_spot 口径，对照请看 fwhm_measure_spot_rel_dev_vs_npz
- 会话内 FWHM 漂移 4.55%：reference_start 14.545 px → reference_end 15.207 px
- 会话内像散差 (FWHM_x−FWHM_y) 变化 +2.69 px （+1.80 → +4.49 px）：各向异性宽度变化，总功率守恒下更像像散/模式漂移，不是均匀离焦
- FWHM 两口径差 -1.179 px（剖面 14.545 vs npz 同款 measure_spot 15.724）：主因是 measure_spot 的 box5 平滑（+0.8~0.95 px）与单峰行取样，不是光斑变了；对外引用请用 measure_spot 口径
