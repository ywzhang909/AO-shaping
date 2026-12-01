# 艾里斑尺度标定与自动探测（理想衍射极限光斑）

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/airy_scale_probe_20261201.py`](../../../scripts/slm/airy_scale_probe_20261201.py)
> **复现命令**: `python scripts/slm/airy_scale_probe_20261201.py --run data/debug/slm_transfer/direction_abba_20261201_r2 --out-json report/shape_trials/airy_scale_20261201/airy_scale.json`
> **运行环境**: 纯离线判读已落盘采集；不占 SLM / CCD / 激光
> **说明**: 艾里斑尺度标定与自动探测：斜坡反解 K→焦距自检、reference 零相位斑 FWHM→等效口径与 r0。约 3 分钟可复算；`--self-test` 先跑合成自检。
<!-- provenance:end -->

- schema: `ao_shaping.airy_scale.v1`
- 采集目录: `data\debug\slm_transfer\direction_abba_20261201_r2`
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

| 轴 | C (px per rad/SLM px) | K (px/周期) | f_est (m) | 残差 RMS (px) | 理论 K | |ΔK/K| | K（整窗重心） | K（manifest spot_xy） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| x | 1201.77 | 7551.0 | 0.124903 | 0.487 | 7556.8 | 0.08% | 6533.1 | 7552.2 |
| y | 1205.59 | 7575.0 | 0.125300 | 0.096 | 7556.8 | 0.24% | 6728.6 | 7576.0 |

逐探针（位移 = 该探针质心相对 `reference_start` 质心在本轴 CCD 方向上的投影）：

| 探针 | 周期 | 符号 | g (rad/SLM px) | 位移 (px) | 理论位移 (px) | 残差 (px) |
| --- | --- | --- | --- | --- | --- | --- |
| ramp_x_64_-1 | 64 | -1 | -0.09817 | -117.67 | -118.08 | +0.40 |
| ramp_x_64_1 | 64 | +1 | 0.09817 | 118.90 | 118.08 | +0.82 |
| ramp_x_128_-1 | 128 | -1 | -0.04909 | -57.59 | -59.04 | +1.45 |
| ramp_x_128_1 | 128 | +1 | 0.04909 | 59.18 | 59.04 | +0.15 |
| ramp_y_64_-1 | 64 | -1 | -0.09817 | -118.42 | -118.08 | -0.34 |
| ramp_y_64_1 | 64 | +1 | 0.09817 | 118.24 | 118.08 | +0.17 |
| ramp_y_128_-1 | 128 | -1 | -0.04909 | -59.49 | -59.04 | -0.46 |
| ramp_y_128_1 | 128 | +1 | 0.04909 | 58.99 | 59.04 | -0.05 |

## 3. 零相位基准斑尺寸（reference_start）

| 量 | 值 |
| --- | --- |
| FWHM_x | 14.678 px |
| FWHM_y | 13.908 px |
| FWHM 直径（均值） | 14.293 px |
| EE90 直径 | 57.250 px |
| EE90 / FWHM | 4.01 |
| EE90（同窗口同 r0 的合成艾里） | 29.544 px （实测偏 +93.8%） |
| 帧数 / 曝光 | 5 / 0.066 ms |
| 质心 | (1228.20, 1103.65) px |

## 4. 艾里等效量

| 量 | 值 |
| --- | --- |
| r0_px = FWHM/0.8436 | 16.943 px |
| r0_px（由 D_eff 回代） | 16.943 px |
| FWHM_px（由 D_eff 回代） | 14.293 px |
| 等效口径 D_eff | 4.352 mm |
| recommended_side_px = 2·r0_px | 33.89 px |

## 5. 交叉核对

| 项 | 值 |
| --- | --- |
| K_x_measured_px_per_period | 7550.95 |
| K_x_npz_Kx | 7555.52 |
| K_x_rel_dev_vs_npz | 0.060% |
| K_y_measured_px_per_period | 7574.97 |
| K_y_npz_Ky | 7628.99 |
| K_y_rel_dev_vs_npz | 0.708% |
| fwhm_npz_px | 15.404 |
| fwhm_measured_px | 14.2928 |
| fwhm_rel_dev_vs_npz | 7.214% |
| f_est_mean_m | 0.125102 |
| focal_rel_dev_vs_calibration | 0.000813176 |
| f_from_npz_Kx_m | 0.124979 |
| f_from_npz_Ky_m | 0.126194 |

## 6. 警告

- 实测斑无零点，r0 为等效量；本台架高斯照明无硬光阑
- 重信用圆孔掩膜半径 28.59 px = 2×FWHM；整窗重心在 Λ=128（相邻级间距 ~59 px）会被零级拉低，见 ramp.K_from_full_window_centroid
- EE90 实测 57.25 px 比同窗口同 r0 的合成艾里斑 29.54 px 大 93.8%：实测斑比艾里更长尾（高斯照明包络/像差），EE90 不宜用于反解口径
- ramp_y 实测 K 与 npz Ky 偏差 0.71%（>0.5%）
- FWHM 实测 14.293 px 与 npz fwhm0 偏差 7.21%（>5%）：两次采集的光斑尺寸不一致，r0 只对本目录成立
- reference 与 ramp 探针曝光不同 (0.066, 0.124 ms)；已按 counts/ms 归一
