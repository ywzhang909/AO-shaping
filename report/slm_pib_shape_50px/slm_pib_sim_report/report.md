# slm-pib 仿真运行报告 (SPGD 方形目标, 2f-Fourier 数字孪生)

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/generate_slm_pib_sim_report.py`](../../../scripts/slm/generate_slm_pib_sim_report.py)
> **复现命令**: `python scripts/slm/generate_slm_pib_sim_report.py`
> **运行环境**: 离线
> **说明**: 50px target 的仿真运行报告
<!-- provenance:end -->

> ⚠️ **本报告已过期，勿引用 (2026-10-01 复核)**：
> 1. `shape` 实际是**最大化**目标（`slm_zernike_pib.py:710-712`），旧文称其为最小化是
>    `generate_slm_pib_sim_report.py:424-429` 自标注的 2026-10-01 缺陷；按真实方向
>    `-1.2017 → -0.9127` 是**改善**，而框内能量 `0.4942 → 0.3893` 是均匀度换能量。
> 2. 本次运行**早于 `FAR_FIELD_PADDING` 过采样修复**，0 级光斑仅约 1.8 px FWHM，
>    与填充后报告的数值**不可直接比较**。
> 3. **需要当前可信数据请读** [`report/slm_pib_sim/slm_pib_sim_report/report.md`](../../slm_pib_sim/slm_pib_sim_report/report.md)（2026-10-01 生成）。

## 历史对照（勿引用，保留作记录）

| 项目 | 值 |
|---|---|
| 目标 J (shape, maximize) | −1.2017 → −0.9127（改善 0.2890） |
| 框内能量 | 0.4942 → 0.3893（能量换均匀度） |
| 搜索配置 | epochs=100, delta=0.0005, lr=0.5 |

历史图件（保留作对照）：
- `../figures/run0_objective.png`
- `../figures/run0_phase_evolution.png`
- `../figures/run0_spot_evolution.png`
- `../figures/run0_zernike.png`
- `../gifs/run0_phase.gif`
- `../gifs/run0_spot.gif`

**运行环境**：完全离线 — 由 `scripts/slm/generate_slm_pib_sim_report.py` 生成，仅读 `slm-pib --debug` 的 PKL/JSON 产物，不打开任何硬件。
