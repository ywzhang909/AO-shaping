# 整形测量与验收统一口径（方法学）

> **体裁**：本文是**可长期引用的方法学**（论文标准：问题—定义—判据—方法—可复现—局限—参考），
> 统一 SLM 光束整形「怎么说、怎么算、拿哪一个数」。其**逐条不一致清单（I1–I19）与归属的登记原件**（工作记录，按 HEAD 行号核对、不可回改）已于 2026-12-20 随文档搬迁整体迁出 `docs/`（原路径 `docs/dev/unified_shaping_measurement_standard_20261201.md`），本树不再提供该文件；两者体裁不同、互链不互抄，本文口径自成一体。
> 某日实测值在 [`report/`](../../report/)，过程记录（流水账）在 [`report/<domain>/logs/`](../../report/software-infra/logs/README.md)。
> 配套可照做口径见 [`libs/skills/shaping-measurement-discipline/SKILL.md`](../../libs/skills/shaping-measurement-discipline/SKILL.md)
> 与 [`ao-diffraction-efficiency/SKILL.md`](../../libs/skills/ao-diffraction-efficiency/SKILL.md)。

## 1. 问题与范围
2f-Fourier SLM 整形实验里，同一物理量常因**不同分母、不同窗口、不同单位、不同离散映射**被读成
互相矛盾的结论。本方法给出唯一口径，使**结论、报告、判读脚本三处同名同分母同单位**；
仅统一口径，**不改任何阈值、不改生产代码**。

## 2. 核心定义（唯一）
| 量 | 定义 | 禁止 |
|---|---|---|
| `n_eff` 有效方向数 | 累计能量占比首超 **0.90** 的维数（预注册门，不随数据回改） | 写「秩 2 / 秩亏 / rank deficiency」 |
| Gram 谱 vs 响应矩阵谱 | `n_eff` 取自 6 个方向余弦向量的 **Gram 特征值谱**；`2.66` 取自 **7×7 响应矩阵**归一化奇异值谱 | 二者同句、互替 |
| 三分母 | `F0` 平相位同窗能量 / `M0` 可搬光 / `S0` 平相位全光量 | 互换、跨批相除 |
| 能量三元组 | 每个能量数必带 **(分母, 窗口, 单位)** | 同表换分母；窗口版不传 `mask` |
| 交付布局 | `center_padded`（1:1 居中补零，不插值），检查点记 `command_panel_layout` | 用「哪个组合 corr 最高」反推几何 |
| 编码标度 | **1023** = 面板 10-bit 满量程/编码标度；**993** = 本机 1064 nm 物理 2π 灰度（仅诊断） | 互换；用 `phase_gain`「修正」按 1023 编码的 ≈+3% 过调制 |
| 单位换算 | counts ↔ counts/ms 唯一入口 `transfer/radiometry.py::count_rate` | counts 与 counts/ms 直接比 |
| 两个中心 | `panel_design_center=(960,600)`（几何）；`incident_center_measured=(960,690)`（实测） | 互相替换；全窗 argmax 作上报中心 |

## 3. 验收三段式（缺一不算通过）
| 段 | 回答 | 关键门 |
|---|---|---|
| A 图像 | 像不像 | Pearson corr、relative_l2、masked_cv、masked_energy_fraction |
| B 差分 | 能不能做梯度 | `diff_cosine≥0.8`、`β∈[0.75,1.25]`、`diff_snr≥6`、两块一致性 |
| C 能量 | 有没有骗过判据 | 命名分母净能量、无饱和、参考漂移在容限内 |

- **B 未过的方向不得用于大步梯度更新**；**C 未过时 A/B 的改善不得写成效率提升**（变暗能改善 CV）。
- **可判定性**（`available=false` 触发）：零级与 +1 窗交叠超门（实测 27.18%）、`F0≤0`、任一饱和、
  曝光归一总光量比越出 `LIGHT_RATIO_RANGE=(0.6,1.6)`。
- **噪声分辨门（三条独立、不可换算、禁止盲乘 √2）**：`relative_l2` 0.20、`correlation` 0.5、相对强度 2×10⁻³。

## 4. 方法与可复现
```bash
# E1「同方向多幅值 ABBA」是本口径的首个执行者（plan-only 默认，--execute 才开设备）
python scripts/slm/direction_amplitude_abba_capture_20261201.py   # 3方向×3幅值×2块×ABBA + 参考 = 86 有光态×5帧
python scripts/slm/direction_amplitude_abba_analysis_20261201.py
python -m ao_shaping.tools.slm.calibration.diffraction_efficiency movable-light   # 三分母
```
- 暗场另走 `capture_dark_flat_baselines.py --condition dark`（同曝光），无同曝光暗场 → 能量项 `available=false`。
- 唯一实现落点（不得另写）：`masked_cv`/`masked_energy_fraction`、`count_rate`、`zero_order.py`、
  `fit.py::metrics`（仅图像项）。

## 5. 反复验证结论的取代关系（引用以本节为准）
| 量 | 现行 | 判据/出处 | 取代 |
|---|---|---|---|
| Zernike 线性度 | 25/28 与 26/28 **并存** | 25/28:CV<15%∧过原点 R²>0.98；26/28:CV<15%∧方向余弦>0.9 | 不互斥不取代，引用须附判据 |
| 闭环改善率 | **42.1% 当前最佳** | RMS 降幅；42.1%=µm→λ+λ→rad(×2π) 修复轮 | 42.1% 取代 19.7%、10.2%（后两者仅历史） |
| 噪声地板 | 0.00282 与 0.00040 **并存** | 同相位重复帧 ΔJ 标准差（帧数/中心不同） | 不互斥不取代，各报固定条件 |

## 6. 局限（不可越界下结论）
1. 独立相位数＝命令数（160 帧=32 命令），非帧数。
2. β 只在本会话本幅值区间内描述；「β 非线性成立」不写。
3. 照明不足探针不得判串扰强度，只写「不能判定」。
4. `rounds=0`/`-10002`/`-1000` 记「未运行/中止」，不计成功与收益。
5. 跨会话曲线不得拼接；噪声只在同会话估计。
6. 有限预算优化失败 ≠ 物理不可达证明。
7. 「不可判定」是一等结果（`available=false`/`verdict=undecidable`+中文 reason），不得插值/换分母凑数。

## 7. 参考
- 登记原件（I1–I19）：`../../report/device-calibration/logs/archive/unified_shaping_measurement_standard_20261201.md`（2026-12-20 已迁出本树）
- 复核来源：`report/shape_trials/forward_model_review_20261201/forward_model_review_20261201.md`
- 几何契约：`../../report/beam-shaping/logs/archive/continuous_shaping_contract_20261128.md` §10.9；术语：`docs/terminology_glossary.md` §1.7
- **离轴（+1 级 ROI）指标族**：见 [离轴光瞳门控整形规范](offaxis_pupil_gated_shaping.md) §4（`target_pearson_roi`、`core_cv_bgsub`、`EE_window`、核心信噪比）。该族分母是「ROI 内扣 32 px 边框台基后的超额能量」，与本文 §2 的三分母（`F0`/`M0`/`S0`）和 §3 的 A/B/C 三段**不是同一套分母**，禁止同表混用或跨族换算。
- 可照做 skill：`shaping-measurement-discipline`、`ao-diffraction-efficiency`
- **面型整平（另一套口径）**：[SLM 面型闭环整平与一键复原](../slm/slm_flatness_correction.md) 用 WFS 内部参考测 SLM+光路静态面型，RMS/PV 与本文 §2 的三分母、§3 的 A/B/C 三段均不可互换。
- **面型整平（另一套口径）**：[SLM 面型闭环整平与一键复原](../slm/slm_flatness_correction.md) 用 WFS 内部参考测 SLM+光路静态面型，RMS/PV 与本文 §2 的三分母、§3 的 A/B/C 三段均不可互换。
