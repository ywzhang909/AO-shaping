# physics vs U-Net on `slm_zernike_shaping`

<!-- provenance:start -->
> **生成脚本**: [`scripts/ml/compare_models_cv.py`](../../../scripts/ml/compare_models_cv.py)
> **复现命令**: `python scripts/ml/compare_models_cv.py --analyse`
> **数据/关联脚本**: [`scripts/ml/compare_unet_baseline.py`](../../../scripts/ml/compare_unet_baseline.py)
> **运行环境**: 离线
> **说明**: grouped CV 对比 (physics / hybrid / unet) 的原始对照表
<!-- provenance:end -->

> ⚠️ **本文件已过期，勿引用为当前结论。**
> 权威版本为 [`report.md`](../zernike_amp_report/report.md) **§7**：grouped cross-validation + 精确 sign-flip 置换检验，
> U-Net **显著更优**（R² p = 0.012，SSIM p = 0.002），hybrid 与 physics 不可区分（p ≥ 0.61）。
> 本文件保留早期 **single-split** 运行的历史记录（下表），数值可复现但**功效不足**：
> 75/25 按文件切分后截断 `max_val=128`，验证折混入四个目标的随机组合，`roi_pib`（10% 语料）分布近似正交 →
> 产生 ±0.07 seed 摆动。**读作历史，不作结论。**

**旧结论（已反转，勿引用）**：(1) 物理预测模型以约 1/58,000 参数量、1/3 墙钟时间达到与最优 U-Net 可比精度，
唯一实质差距在 SSIM（仅 7.8M U-Net 的 SSIM 下界 0.817 > 物理上界 0.785，物理解释为 SSIM 奖励局部高频纹理，
而 135 模式光滑 Zernike 基无法合成散斑）。(2) 物理预测模型最弱项是质心偏移（1.10 px vs U-Net 0.96–1.01 px）。(3) 两类模型不可互换。
(4) 统计纪律：±0.13 噪声地板下 3 种子为下限。

**Head-to-head 由 `python scripts/ml/compare_unet_baseline.py --seeds 3` 产出**。

Identical split (same `_select_records`, same files), identical inputs
`(phase_cos, phase_sin)`, identical target (peak-normalised `image`), identical
loss (MSE), optimiser (Adam), schedule (cosine) and budget (**25 epochs**).
`grid=64`, `far_field_padding=10`, `observable="intensity"`. **3 seeds each.**

| model | params | val R² (mean ± std) | val SSIM | PSNR | corr | centroid off | spot d90 ratio | train s |
|---|---|---|---|---|---|---|---|---|
| `physics(n_max=15)` | **135** | +0.8796 ± 0.0586 | 0.7552 | 29.36 dB | 0.951 | 1.10 px | 1.047 | 4.2 |
| `unet` [8…64] | 486,481 | +0.8352 ± 0.0972 | 0.8352 | 27.93 dB | 0.937 | 1.01 px | 1.110 | 4.8 |
| `unet` [16…256] | 7,778,465 | **+0.9012 ± 0.0711** | **0.8683** | **30.81 dB** | **0.957** | **0.96 px** | 1.053 | 6.7 |
| `unet` [32…512] | 31,100,225 | +0.8603 ± 0.0780 | 0.8519 | 28.88 dB | 0.943 | 0.97 px | 1.035 | 13.6 |

Per-seed R²:

- `physics(n_max=15)`: [0.797, 0.921, 0.921]
- `unet` [8…64]: [0.710, 0.946, 0.850]
- `unet` [16…256]: [0.801, 0.949, 0.954]
- `unet` [32…512]: [0.761, 0.868, 0.952]

## 历史推理（勿作当前结论）

**The R² differences are all inside the noise.** Seed-to-seed std is 0.06–0.10 on
this corpus. `physics − unet[16…256] = +0.022`, `physics − unet[32…512] = +0.019`.
No capacity is significantly better than the 135-parameter model on R², and the
physics model is *better* than the 486 K and 31 M variants.

**Capacity is non-monotonic.** 486 K underfits (R² 0.835), 7.8 M is best (0.901),
31 M overfits (0.860). The physics model sits between those two failure modes using
**1/58,000th** the parameters of the best U-Net and 3× less wall time.

**SSIM is the one real gap.** Only the 7.8 M U-Net separates from
physics on SSIM. The physics model cannot synthesise speckle texture because its
basis is 135 smooth Zernike modes; SSIM rewards local high-frequency texture.

**Not interchangeable.** The U-Net outputs an *image*, and recovering a loadable
SLM phase from an image is a separate inverse problem. The physics model is the
only one that returns an implementable phase (Σ ZₖBₖ, 135 interpretable
arcsecond parameters) directly.

**Caveats.** The ±0.07 seed-to-seed swing here is dominated by the single-split
validation mixing objectives (see top banner). Treat any R² difference below
~0.1 as unresolved, and use the grouped-CV result in §7 for the verdict.
