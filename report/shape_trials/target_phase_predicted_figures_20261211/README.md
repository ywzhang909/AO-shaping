# Target-Phase Predicted Far-Field Figures (2026-12-11)

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **运行环境**: 离线
<!-- provenance:end -->

## 目的

在上机测试前，用离线前向模型（PSF-aware `FrozenDefocusForward`）对
**inversion** 与 **transfer** 两组相位板预测远场强度图，供上机实测后直接
目视比对。预测图不替代实测，仅作为上机验证的参照。

## 输入

- 相位板目录：`data/debug/target_phase_inversion_20261210/phases_bench_psf/R487/`
  - 每形状（cross / star）各两组相位：`{shape}_transfer_raw_rad.npy` 与
    `{shape}_inversion_raw_rad.npy`，均为 1200×1920 float64 面板。
- 前向参数与 nuisance 拟合结果：`target_phase_inversion_20261210/` 的
  checkpoint 与 manifest。
- 物理 PSF sigma：实测平场 FWHM 16×14 CCD px → sigma ≈ (6.79, 5.94) CCD px
  （像元 2.2 µm）。换算为卷积 taps 时按 `sample_step_ccd` 除法，
  `FrozenDefocusForward._build_blaze_kernel` 内部完成该换算。

## 产物

| 文件 | 说明 |
|------|------|
| `cross_transfer_pred.npy` | cross 形状 transfer 相位预测远场（模型网格 384×384） |
| `cross_inversion_pred.npy` | cross 形状 inversion 相位预测远场 |
| `star_transfer_pred.npy` | star 形状 transfer 相位预测远场 |
| `star_inversion_pred.npy` | star 形状 inversion 相位预测远场 |
| `fig_cross_transfer_vs_inversion.png` | cross 形状 transfer vs inversion 对比图 |
| `fig_star_transfer_vs_inversion.png` | star 形状 transfer vs inversion 对比图 |
| `manifest.json` | 产物清单、PSF 参数、sha256 |

## 复现

```bash
.venv\Scripts\python.exe scripts/slm/target_phase_predicted_figures_20261211.py
```

脚本退出码 0，输出上述 4 个 npy + 2 个 PNG + manifest.json。

## PSF sigma 换算口径

`blaze_sigma_actual_ccd_px` 的语义为 **CCD px**。`FrozenDefocusForward._build_blaze_kernel`
内部按 `sample_step_ccd()`（相机采样网格在 CCD 上的实际步长）将 CCD px 换算为
卷积 taps，再调用 `blaze_kernel_xy` 构造可分离高斯内核。脚本在调用前做自检：
用同口径构造探针内核，以 `kernel_sigma_ccd_px` 测量实际 CCD px，与目标值比对，
容差 0.2 CCD px。实测自检输出：`sigma_taps=[3.395, 2.97]`，
`measured_ccd_px=[6.64, 5.90]`，在容差内。

## 相关脚本

- `scripts/slm/target_phase_inversion_20261210.py`：反演主模块，含
  `build_forward`、`fit_nuisance`、`invert_phase`、`render_predicted` 等。
- `scripts/slm/target_phase_inversion_20261210_bench_plates.py`：生成上机相位板，
  与预测图脚本共用 `_psf_aware_params` 的同口径换算。
- `scripts/slm/target_phase_inversion_bench_capture_20261211.py`：上机采集脚本，
  dry-run 已通过（EXIT=0），输出至
  `data/debug/target_phase_inversion_bench_capture_20261211_dryrun/`。
