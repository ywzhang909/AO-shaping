# 幅度门控层复核：零级残留不能由「高斯 ∩ 硬边光瞳」解释（2026-12-08）

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/amplitude_gate_recalib_20261208.py`](../../../scripts/slm/amplitude_gate_recalib_20261208.py)
> **复现命令**: `.venv\Scripts\python.exe scripts/slm/amplitude_gate_recalib_20261208.py`
> **运行环境**: 纯离线判读已落盘的 8 组 pilot 采集与冻结检查点；不占 SLM / CCD / 激光
> **说明**: 给 FrozenDefocusForward 补可选的幅度门控层（同一硬边圆盘截断高斯幅度，默认 None 逐位等价旧行为、仍只一次 FFT），在 8 组 pilot 上做 legacy_raw / legacy_normalized / phase_gate_only / amplitude_gate_only / phase_and_amplitude_gate 五口径与 R∈240/250/262/270 px 敏感性。结论否定假设：中心 r≤12 占比 0.537→0.556 未下移、台基占比 0.899→0.943 反升，EE/CV 未被破坏但 Pearson 与排序未改善；相位+幅度与幅度单独逐位相同。R=262 仅为未复核候选几何。证据见 data/debug/amplitude_gate_recalib_20261208/evidence.json。离线物理模型验证，无机上性能提升声明。
<!-- provenance:end -->

## 摘要

台架报告的假设是：模型幅度 σ≈425×284 覆盖整面板，光瞳外的光不服从命令、作为
零级台基留在窗口里；若把幅度也压到实测硬边光瞳，中心 r≤12 占比应从模型
0.79 量级下移到实测 0.32 量级。本轮在 `FrozenDefocusForward.predict()` 里补上
**幅度门控**层，用与相位门控完全相同的硬边圆盘（中心 `(1050, 712.5)`、同半径）
截断「高斯幅度 × 可选幅度残差」，不新增第二套 FFT，`amplitude_gate=None` 与旧
行为逐位相同。8 组 pilot 的四口径对照**否定**了这个假设：

- 中心 r≤12 占比：`legacy_normalized` 0.537 →
  `phase_gate_only` 0.691（**升高**）→ `amplitude_gate_only`
  0.556（相对 legacy **也升高 0.019**，
  没有下移）；同一扣背景口径实测 0.621。
- 模型台基能量占比：0.899 → 0.943（**升高**），
  幅度门控没有消掉台基，反而因硬边截断的衍射旁瓣抬高了它。
- EE_ROI 0.829（实测 0.790）
  与核心 CV 0.781（实测
  0.865）没被破坏，但整窗 Pearson
  0.652 低于 legacy 的
  0.783，28 对排序
  9/28 也低于相位门控的
  21/28。
- `phase_and_amplitude_gate` 与 `amplitude_gate_only` 预测**逐位相等**：幅度在盘外
  已为零，命令相位在那里乘零，相位门控退化为恒等。
- 半径敏感性 R∈240/250/262/270 px 下，幅度门控中心占比只在
  0.545–0.560 之间单调微升，不存在某个候选半径把它
  拉到「实测 0.32 量级」。

结论：**零级中心占比不是由光瞳外的照明幅度主导**。本轮实现的幅度门控物理上正确
（同一圆盘、同一传播、默认逐位等价），但离线证据表明它不能修正台架报告指出的
零级偏差；单纯幅度截断只搬走更多衍射光，留在中心的相干直流分量并未减少。
无机上性能提升声明；光瞳半径仍是未复核的候选几何。

### 关于 0.32 与本轮 0.62 的口径差别

台架报告的实测 Z12=0.322 是在**原始相机帧**上算的（未扣背景），而本轮沿用
`forward_recalib_20261208` 的统一口径：模型与实测都先 `median` 扣除再 floor-clipped，
所以同一批 8 组 pilot 的实测中心占比是 0.621。两个数字**不可互换**：
前者把整幅暗电平计入分母，后者只评价扣除背景后的光分布。本轮所有模型/实测比较
都在扣背景口径内完成；引用台架 0.32 时仅作"历史口径"说明，不拿来直接判定本轮
幅度门控的成败。

## 方法与实现

### 幅度门控层

`FrozenDefocusForward.__init__` 新增可选 `amplitude_gate`（与既有 `pupil_gate`
同一 `PupilGate` 类、同一中心/半径），在 `predict()` 的既有层叠中把幅度乘上圆盘：

```
amplitude = gaussian(panel_x, panel_y; centre, width) * panel_mask
            [* exp(amplitude_residual)]          # 既有可选项
            * disc_mask(centre, radius)          # 新增幅度门控
field     = amplitude * exp(i * phase_all)       # 既有唯一一次传播
```

- **幅度模型写清**：先高斯（检查点 σ≈425×284），再（可选）幅度残差，最后硬边
  圆盘截断；盘内保留高斯自己的非均匀包络，**不是**平顶圆盘，也**不是**继续用
  全面板高斯。这和 `forward_recalib_20261208.py` 里把幅度整体换成平顶圆盘的
  `gated_normalized` 是两件不同的事。
- 圆盘在 384×384 控制网格（pitch 5 px）上由 `PupilGate.grid_mask` 按面板像素
  判定，与相位门控复用同一 mask，不做第二套重采样。
- `amplitude_gate=None` 时分支不执行：`predict()` 与旧行为逐位相同（单测
  `test_default_amplitude_gate_is_bit_identical` 用 `array_equal` 锁定）。
- 传播仍只有 `focal_intensity` 一次（单测 `test_gate_is_a_single_fft_layer`
  用计数 monkeypatch 锁定）。

### 对照口径

| 口径 | 相位门控 | 幅度门控 | 评分口径 |
|---|---|---|---|
| `legacy_raw` | 无 | 无 | 检查点原始输出（旧行为） |
| `legacy_normalized` | 无 | 无 | 统一背景/曝光/增益 + 单一残余 PSF |
| `phase_gate_only` | 有 | 无 | 同上（台架报告口径） |
| `amplitude_gate_only` | 无 | 有 | 同上 |
| `phase_and_amplitude_gate` | 有 | 有 | 同上 |

各口径**各自**在平场零相位上拟合一套增益/残余 PSF/全局平移，避免幅度门控改变
平场分布后被旧 PSF 口径掩盖：

| 口径 | 增益 | 残余 PSF σ（窗口样本, x/y） | 全局平移（样本, dx/dy） |
|---|---|---|---|
| legacy_raw | 1.0000 | [2.579, 2.091] | [1.0, 1.5] |
| legacy_normalized | 15.5858 | [2.579, 2.091] | [1.0, 1.5] |
| phase_gate_only | 15.5858 | [2.579, 2.091] | [1.0, 1.5] |
| amplitude_gate_only | 29.1509 | [0.0, 0.0] | [1.0, 0.5] |
| phase_and_amplitude_gate | 29.1509 | [0.0, 0.0] | [1.0, 0.5] |

验证数据固定为 8 组 pilot（4 形状 × seed/final），只作验证、不调参；原始数据
未改动。设备全程离线。

## 结果

### 四口径 6 项指标（中位数，28 对排序）

| 口径 | EE_ROI（模型/实测） | 核心 CV（模型/实测） | 峰值比 | 总强度比 | 整窗 Pearson | 目标排序 | 中心 r≤12 占比（模型） |
|---|---|---|---|---|---|---|---|
| legacy_raw | 0.110 / 0.790 | 0.174 / 0.865 | 0.037 | 0.923 | 0.756 | 9/28 | 0.065 |
| legacy_normalized | 0.827 / 0.790 | 0.198 / 0.865 | 0.438 | 1.466 | 0.783 | 6/28 | 0.537 |
| phase_gate_only | 0.852 / 0.790 | 0.882 / 0.865 | 1.683 | 1.447 | 0.926 | 21/28 | 0.691 |
| amplitude_gate_only | 0.829 / 0.790 | 0.781 / 0.865 | 1.003 | 1.466 | 0.652 | 9/28 | 0.556 |
| phase_and_amplitude_gate | 0.829 / 0.790 | 0.781 / 0.865 | 1.003 | 1.466 | 0.652 | 9/28 | 0.556 |

- **主判据（中心占比）**：幅度门控从 0.537 变为
  0.556，**没有下移**；相位门控则从 0.537
  升到 0.691。
- EE_ROI 与核心 CV 保持在实测量级附近（0.829 vs
  0.790；
  0.781 vs
  0.865），但整窗 Pearson 与
  排序一致性没有随之改善。
- `legacy_raw` 行保留原始输出作参照；它含背景电平，中心占比
  0.065 与其余
  扣背景口径不可直接相比。

### 光瞳半径敏感性（中心固定 (1050, 712.5)）

| R (panel px) | phase_gate_only 中心占比 | amplitude_gate_only 中心占比 | phase_and_amplitude_gate 中心占比 | 幅度门控 EE_ROI | 幅度门控核心 CV |
|---|---|---|---|---|---|
| 240 | 0.715 | 0.545 | 0.545 | 0.817 | 0.822 |
| 250 | 0.704 | 0.550 | 0.550 | 0.818 | 0.811 |
| 262 | 0.691 | 0.556 | 0.556 | 0.829 | 0.781 |
| 270 | 0.683 | 0.560 | 0.560 | 0.838 | 0.762 |

幅度门控中心占比随半径从 0.545 单调升到 0.560：
**没有任何一档把它拉低**，因此不能用"挑一个半径"挽救这个假设。四个半径都是
候选几何；R=262 px 只由 2026-12-02 半平面边界复算支撑，2026-12-08 两次复扫
未复现，**不是已标定光瞳**。

### 图

- `figures/fig1_gate_metrics.png`：中心占比 / EE_ROI / 核心 CV 的分口径柱状
  （红线为同口径实测）+ 半径敏感性曲线。
- `figures/fig2_window_example.png`：单个 star 采集的实测与四口径窗口，
  共用显示标尺。

## 讨论：哪一层负责？

1. **幅度层（本轮新增）**：盘外幅度被截断，中心占比却从 0.537
   微升到 0.556，台基能量占比从 0.899
   升到 0.943。物理解释：在 `legacy_normalized` 口径下，
   盘外的高斯幅度仍被命令相位调制，大部分光被搬离中心；把它截掉只是同时移走了
   "被搬走的光"，对中心相干分量几乎无贡献。硬边截断还引入衍射旁瓣，使台基
   占比上升。所以「盘外幅度造成零级」这一条**不成立**。
2. **相位层**：`phase_gate_only` 把盘外命令置零（变成平相位），让那部分光
   **不受调制**，中心占比从 0.537 升到 0.691。
   这说明零级对盘外**相位**很敏感，但不是通过"光瞳外幅度"这条路。
   一旦幅度盘外已为零，相位门控无光可作用，故
   `phase_and_amplitude_gate` 与 `amplitude_gate_only` 逐位相等。
3. **PSF / 归一化层**：四个口径各自重新拟合增益、残余 PSF σ、全局平移（上表），
   中心占比的差异在口径拟合之后仍然存在，所以不是旧 PSF 口径造成的。
   `phase_and_amplitude_gate` 与 `amplitude_gate_only` 数值完全相等也说明差异
   来自物理层，不是拟合自由度。
4. **口径层**：台架 0.32 与本轮 0.621 的差别来自是否扣背景，不属于
   物理效应；把它误当成"幅度门控没把 0.79 拉到 0.32"会得出错误结论，本轮用
   同一扣背景口径重做了比较，结论仍是否定的。

**剩余偏差的来源（离线推断）**：中心占比在幅度门控后仍为 0.556，
其主导项应是**光瞳内的相干直流**（GS 解在目标区残留的未搬移光）与检查点残余
像差，而不是照明包络；这需要改变相位目标/约束或重新标定检查点，单靠幅度门控
做不到。本轮没有顺手调参去拟合它。

## 结论

**证据分级**：

- *实测确认*：本批 8 组 pilot 与平场记录；同一扣背景口径实测中心 r≤12 占比
  0.621、EE_ROI 0.790、
  核心 CV 0.865。
- *沿用既有实测、本轮未独立复核*：光瞳中心 `(1050, 712.5)` 与 R=262 px
  （2026-12-02 复算，今日两次复扫未复现）；权威 PSF
  16×13 camera px。
- *离线推断*：幅度门控不能降低中心占比、台基占比反而上升；零级残留不由盘外
  照明幅度主导，而更可能由光瞳内相干直流/残余像差贡献。半径敏感性无挽救档位。

结论一句话：**「高斯 ∩ 硬边光瞳」幅度门控在离线代理上没有把零级中心占比下移
（0.537 → 0.556，实测同口径 0.621），
EE/CV 未破坏但 Pearson 与排序未改善；相位门控反而显著升高中心占比。
这是离线物理模型验证，不含机上前向标定，也不声称机上新能。**

## 复现

```bash
.venv\Scripts\python.exe scripts/slm/amplitude_gate_recalib_20261208.py
.venv\Scripts\python.exe scripts/sync_report_provenance.py
.venv\Scripts\python.exe scripts/sync_report_provenance.py --check
.venv\Scripts\python.exe -m pytest tests/ao_shaping/algorithm/signal_processing/test_amplitude_gate_forward.py tests/ao_shaping/utils/wavefront/test_pupil_gate.py -q --import-mode=importlib
```

机读证据：`data/debug/amplitude_gate_recalib_20261208/evidence.json`（四口径逐
采集行、半径敏感性、口径参数、输入 SHA-256）。图中数值与表格同源。
