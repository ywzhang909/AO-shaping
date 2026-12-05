# SPGD delta 扫描（小 delta 档，已并入全扫描）

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/explore_delta.py`](../../../scripts/slm/explore_delta.py)
> **复现命令**: `python scripts/slm/explore_delta.py`
> **运行环境**: 硬件
> **说明**: delta 小范围扫描 (实验)
<!-- provenance:end -->

> ⚠️ **本文件已过期，勿单独引用。** 0.0005 / 0.001 两档的实测行与结论已**逐位并入**
> [`delta_scan.md`](delta_scan.md)（同脚本、同判据、同数值），本文件仅保留历史指向。

## 历史结论（并入 `delta_scan.md`，勿单独引用）

小 delta 档（0.0005 / 0.001）两档均判为随机游走（`dec=0.52`），`late` 增益
−1.4% / +0.1% 均在噪声内。小 delta 下信号被噪声地板淹没（多模式 SNR≈1.3），与理论预期一致：
delta 越小，单步差分信号 ∝δ 而噪声不变，SNR 线性恶化。结论与全扫描一致——
**不是 delta 选错，而是每步 SPGD 信噪比不足**；优先排查慢漂移对梯度估计的污染，再谈参数选择。

| delta | verdict | dec | late % | span % | guard % | accepted | first | fin |
|---|---|---|---|---|---|---|---|---|
| 0.0005 | random-walk | 0.52 | −1.4 | 22.3 | 0.0 | − | 0.5308 | 0.5308 |
| 0.001 | random-walk | 0.52 | +0.1 | 38.2 | 0.0 | − | 0.5293 | 0.5209 |

判据：`dec` = 下降步占比（0.5 为随机游走），`late` = 前 1/3 与后 1/3 均值之差。
不使用 final-vs-first——实验上它会被端点噪声骗到（见 `report/slm_pib_bench/EXPERIMENT_REPORT.md` §3.2）。

**实验配置**：目标 `pearson`，n_max=9，epochs=200，lr=0.5，相机 `daheng`/0，开窗 320px，曝光 1.2ms；
每个候选带 `--debug`，recorder/sidecar/PNG 落在 `data/debug/slm_pib_pearson/`。

完整扫描（含 0.02/0.05/0.1 及大 delta 档）见 [`delta_scan.md`](delta_scan.md) 与 [`delta_scan_large.md`](delta_scan_large.md)。
