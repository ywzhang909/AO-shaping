---
name: shaping-measurement-discipline
version: 0.1.0
description: "The repeatedly-validated measurement verdicts and recurring mis-read traps for SLM beam-shaping: the three non-interchangeable energy denominators, n_eff (not 'rank'), center_padded delivery layout, 1023-vs-993 grayscale, counts-vs-counts/ms, session-frozen zero-order center, and the supersession ledger (which historical number is current best). Use when writing or reviewing any shaping report/verdict, when a number is about to be quoted, or when a historical result looks contradictory. Distills ../../../docs/dev/unified_shaping_measurement_standard_20261201.md §6/§8 (multi-round verdicts)."
---

# 整形测量口径纪律与反复验证结论

**目的**：把「怎么说、怎么算、拿哪一个数」一次定死，避免不同分母/窗口/单位被互相代入，
并把**多轮反复出现、易被误读为矛盾**的结论按取代关系归档。

**唯一口径源**：[`../../../docs/dev/unified_shaping_measurement_standard_20261201.md`](../../../docs/beam_shaping/unified_measurement_standard.md)
＋ [`ao-diffraction-efficiency`](../ao-diffraction-efficiency/SKILL.md)（三分母细则）。本文不新增阈值。

## 0. 五个反复踩到的错误（出现即结论作废）
1. **把 `n_eff=2` 写成「秩 2 / 秩亏」**：`n_eff`＝累计能量首超 0.90 的维数（Gram 谱，前两项 95.91%）；
   `2.66` 是另一矩阵（7×7 响应矩阵奇异值谱）的量，二者不得同句、不得互替。
2. **分母/窗口/单位不同一**：每个能量数必须带 **(分母 F0/M0/S0, 窗口, counts|counts/ms)** 三元组，
   同表不换分母；`+1` 与零级窗交叠超门（实测 27.18%）→ `available=false`，不得把负净量当效率。
3. **1023 与 993 互换**：1023 是编码标度（rad→gray、钳制、CSV）；993 是本机 1064 nm 物理 2π 灰度，
   **只作诊断**，按 1023 编码有意 ≈+3% 过调制，不是标定误差。
4. **交付布局用错**：新会话默认 `command_panel_layout="center_padded"`（1:1 居中补零）；
   误用历史 `control_grid`（3px/样本铺满）有 3× 频率压缩（同检查点 corr −0.32 vs 0.84–0.97）。
5. **counts 与 counts/ms 直接比**：唯一换算 `transfer/radiometry.py::count_rate`；减偏置须同单位，
   把速率偏置减到帧上会整帧裁到 0。

## 1. 反复验证结论：判据 / 日期 / 取代关系（引用以本表为准）
| 量 | 当前值 | 判据与出处 | 取代关系 |
|---|---|---|---|
| Zernike 线性度 | **25/28 与 26/28 并存** | 25/28：CV<15% 且过原点 R²>0.98（`report/slm/zernike_linearity`）；26/28：CV<15% 且方向余弦>0.9（`report/slm/zernike_response_matrix_report`）。均 2026-09-16 | **不互斥不取代**；引用必同时注明判据 |
| 闭环改善率 | **42.1%（当前最佳）** | RMS 降幅；42.1%=µm→λ+λ→rad(×2π) 修复轮（`report/slm/report2.md §3.1` 第5轮） | **42.1% 取代 19.7%、10.2%**（后两者留作历史中间态，不得作现行结论） |
| 噪声地板 | **0.00282 与 0.00040 并存** | 同相位重复帧 ΔJ 标准差；0.00282=40帧@中心(168,155)（`slm_pib_online`）；0.00040=10帧@(160,160)（`slm_pib_heuristic_hw`） | **不互斥不取代**（帧数/中心不同）；各报告固定并注明条件 |

## 2. 归因边界（可直接抄进报告「限制」条）
1. 160 帧 = 32 个命令相位；独立相位数＝命令数，不是帧数。
2. β 只在本会话、本幅值区间内描述；不得写「β 非线性成立」。
3. 照明覆盖不足的探针不能判定串扰；只写「不能判定」。
4. `rounds=0`/`-10002`/`-1000` 记「未运行/中止」，不计成功、不计收益。
5. 跨会话曲线不得拼接；噪声只在同会话估计。
6. 有限预算优化失败 ≠ 物理不可达证明。
7. 「不可判定」是一等结果（`available=false`/`verdict=undecidable`＋中文 `reason`），
   不得插值、裁剪或换分母凑数。

## 3. 唯一实现落点（不得另写一份）
| 量 | 唯一实现 |
|---|---|
| 掩膜 CV / 能量占比 | `utils/image/beam_metrics.py::masked_cv` / `masked_energy_fraction` |
| 曝光速率换算 | `transfer/radiometry.py::count_rate` |
| 零级搬光 / 衍射效率 | `transfer/zero_order.py` / `tools/slm/calibration/diffraction_efficiency`（`movable-light`） |

## 4. 何时不要用
只想拿单个数、不涉及分母/窗口/取代关系判读时；纯仿真（无相机 counts 口径）。
