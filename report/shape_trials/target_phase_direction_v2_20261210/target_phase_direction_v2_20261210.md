# 目标远场相位生成方向：多半径固定门控机上交错重复验证（2026-12-10，第 2 版）

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/target_phase_direction_v2_20261210.py`](../../../scripts/slm/target_phase_direction_v2_20261210.py)
> **复现命令**: `.\.venv\Scripts\python.exe scripts/slm/target_phase_inversion_20261210_bench_plates.py --device cuda --radii 262 135 487 --out-root data/debug/target_phase_inversion_20261210/phases_bench_multi ; .\.venv\Scripts\python.exe scripts/slm/target_phase_bench_verify_20261210.py capture --repeats 5 --plates-dir data/debug/target_phase_inversion_20261210/phases_bench_multi/R262 data/debug/target_phase_inversion_20261210/phases_bench_multi/R135 data/debug/target_phase_inversion_20261210/phases_bench_multi/R487 --out-dir data/debug/target_phase_bench_capture_20261210/multi_20261210 ; .\.venv\Scripts\python.exe scripts/slm/target_phase_bench_verify_20261210.py analyse --run-dir data/debug/target_phase_bench_capture_20261210/multi_20261210 ; .\.venv\Scripts\python.exe scripts/slm/target_phase_direction_v2_20261210.py`
> **运行环境**: 硬件：SLM #1 @1064nm / Daheng CCD，权威台架锁全程持有；2026-12-10 20:59:38–21:00:46 本地一次 open/close，日志明确成功关闭 SLM #1，退出码 0、无 -10002；脚本未控制激光。报告生成阶段纯离线。
> **说明**: 独立证据页第 2 版：用户裁定多半径各出盘（262/135/487 面板 px）与 5 帧/侧交错重复，未指定 MDE 与预算，只报实测差值与波动、不判显著。60 帧机上实测的重复均值裁定：三种半径均未让反演相位在两个未见形状上同时取得 EE_ROI↑、核心 CV↓、目标 Pearson↑ 的联合优势，跨形状一致性不成立，结论为证伪性。半径只进入反演侧冻结前向门控；transfer 侧为真正迁移优化器 final 相位盘，三轮相同。冻结 E(0)=76,686,202 counts（本会话口径），曝光 0.152ms，窗 221×221；分半径/形状/侧的均值、标准差、逐帧裁定计数与哈希见 artifacts/summary.json。物理 PSF 低通修正未进入本轮反演盘生成路径，不宣称其已上机验证。
<!-- provenance:end -->

## 摘要

本版是独立证据页第 2 版，报告**新的机上实测**，不是对第 1 版摘要的改写。
用户裁定采用多半径各出盘、每形状每侧 5 帧交错重复；未填写 MDE 与预算，
因此只报告实测差值和波动，**不给出置信区间、不宣称统计一致性**。
结论：三种固定门控半径（262 / 135 / 487 面板 px）中，**没有一个**让反演相位在两个
未见形状（cross、star）上同时对真正 transfer shaping 优化器 final 相位盘取得
EE_ROI↑、核心 CV↓、目标 Pearson↑ 的联合优势；跨形状一致优势不成立。
这与 12 月 10 日早些时候单帧级结论方向相同，但证据来自独立的 60 帧交错重复采集。

## 一、设备占用与释放（合规报告）

- 占用设备：SLM #1（序列 22030108）、Daheng CCD（序列 FJB24112232）；脚本未控制激光，不宣称激光开关动作。
- 动作：一次 SDK open（权威台架锁全程持有）→ 光路探针 → 冻结 E(0) → 3 半径 × 2 形状 × 2 侧 × 5 帧交错采集 → 回位漂移复核 → 一次 close → 释放锁。
- 时间线（本地）：锁获取 2026-12-10T12:59:36Z；设备打开 2026-12-10T12:59:38Z；回位平场/关闭/释放 2026-12-10T13:00:46Z。
- 关闭状态：日志明确“成功关闭 SLM #1”，`capture_complete=true`，退出码 0；无 `-10002`，未重试 open，无假死判据触发。
- 背对背 open/close 纪律：本轮 open 距上次 20:35:16 释放已超过 200 s，无需 `--post-acquire-delay-s 210`。

## 二、冻结口径与采集设计

- 数据与清单：`data/debug/target_phase_bench_capture_20261210/multi_20261210/`；60 张 uint16 原始远场帧全部留档。
- 曝光：起始设定 0.12 ms，探针后自动定为 **0.152 ms**，所有形状帧与冻结 E(0) 同曝光。
- 冻结分母：本轮全帧 E(0) = **76686202 counts**（与历史轮次 76,259,109 不同，属不同会话，不做跨会话绝对比较）；三指标均按本轮冻结口径计算，不回退到逐帧或窗内分母。
- 窗口：221×221 冻结采样窗；核心 CV 以各形状冻结核心掩膜平场均值归一；Pearson 在同一冻结窗上计算。
- 相位盘：每半径一侧为真正 transfer shaping 优化器 final 相位盘，另一侧为冻结前向 + few-shot 适配 + 固定光瞳门控反演盘；few-shot 只用 square/triangle/circle，cross 与 star 严格留出。
- 交错顺序：repeat → radius → shape → side；每形状每侧 5 帧，相位盘 sha256 入库，首帧两侧互异校验全部通过（帧平均绝对差 1.07–1.15 counts，仅作加载成功检查，不是成形判据）。
- 这三组盘的物理门控半径不同但盘规格一致；半径只进入反演侧冻结前向门控，transfer 侧盘在三轮中相同，严禁把半径差异解释成模型优势。

## 三、实测结果（重复均值 ± 样本标准差，n=5）

表中数值顺序均为 “transfer / inverted”；Δ = inverted − transfer。
裁定规则：EE_ROI↑ 且 核心 CV↓ 且 目标 Pearson↑ 才判 `inverted_wins_joint`。

| 半径 | 形状 | EE_ROI（冻结E0） | 核心 CV | 目标 Pearson | ΔEE / ΔCV / ΔP | 均值裁定 |
|---|---|---:|---:|---:|---:|---|
| R262 | cross | 0.003631±0.000059 / 0.003618±0.000055 | 1.988241±0.034516 / 2.011964±0.035761 | 0.303237±0.003603 / 0.300026±0.003036 | -0.000013 / +0.023723 / -0.003211 | transfer_wins_joint | 0/5 |
| R262 | star | 0.002136±0.000142 / 0.002179±0.000061 | 0.716137±0.009899 / 0.771559±0.009813 | 0.669072±0.004165 / 0.670609±0.004096 | +0.000042 / +0.055422 / +0.001537 | mixed_no_joint_winner | 0/5 |
| R135 | cross | 0.003593±0.000124 / 0.003659±0.000089 | 1.983696±0.074966 / 2.015831±0.055818 | 0.302633±0.006722 / 0.295089±0.005239 | +0.000066 / +0.032135 / -0.007544 | mixed_no_joint_winner | 0/5 |
| R135 | star | 0.002096±0.000055 / 0.002230±0.000133 | 0.710979±0.012205 / 0.705700±0.009953 | 0.670284±0.005109 / 0.679287±0.005604 | +0.000134 / -0.005279 / +0.009003 | inverted_wins_joint | 2/5 |
| R487 | cross | 0.003622±0.000064 / 0.003877±0.000082 | 1.995154±0.049904 / 1.924859±0.033932 | 0.301688±0.004778 / 0.324554±0.002559 | +0.000256 / -0.070294 / +0.022865 | inverted_wins_joint | 5/5 |
| R487 | star | 0.002124±0.000066 / 0.002586±0.000100 | 0.732737±0.029244 / 1.027613±0.005749 | 0.663398±0.010968 / 0.564859±0.001437 | +0.000461 / +0.294877 / -0.098539 | mixed_no_joint_winner | 0/5 |

- 逐帧裁定计数（5 帧中 inverted 联合胜次数）已列在 `analysis.json` 的 `verdict_counts`；重复均值裁定与逐帧多数裁定未出现矛盾。
- 回位漂移 0.429 px（限值 15 px，pass），探针通过，说明同一会话内光路稳定；饱和帧未纳入裁定。
- 跨形状一致联合胜的半径：**无**。
- 未指定 MDE 与预算：例如 R487/cross 的 ΔPearson 为正且 5/5 逐帧同向，但 R487/star 的 ΔCV 与 ΔPearson 同时为负，因此**不能**据此宣称任一半径的跨形状一致性或置信区间。

![逐半径三指标差值](figures/fig1_delta_by_radius.png)

图 1：绿色表示该指标对反演有利，红色表示不利；三指标必须同向才构成联合胜。

![重复波动](figures/fig2_repeat_variability.png)

图 2：同一半径、同一形状下 transfer 与 inverted 的目标 Pearson 均值 ± 样本标准差（n=5）。误差棒为实测波动，不是置信区间。

## 四、修正路线的定位与边界

- 本轮采用的 `R=262 / 135 / 487` 分别对应几何受照光瞳、knee 一阶差分峰与历史 few-shot Pearson 自选值；三者**口径不同**，用户裁定“多半径各出盘”后分别验证，未混用。
- 更正后的 PSF 低通、固定光瞳门控与跨曝光归一化仍是 CITL 校准起点：本轮反演侧外层盘门控来自反演流程自身，模型空间指标不替代机上裁定。
- `psf_sigma` 由 few-shot 锚点在固定网格扫描得到；冻结 checkpoint 的 `sigma_ccd_px=0`，物理 PSF 低通修正**未进入**本轮反演盘生成路径，不得宣称“修正后的 PSF 已上机验证”。
- 不新增第二套 FFT：反演仍只对现有单一 `fft2` 前向模型自动微分；blaze 几何对照、扣台基与扣零级只作诊断，不构成翻案。

## 五、裁定与后续

1. 本次裁定：**证伪性结果**——三种半径均未同时满足两个未见形状的联合优势，目标不成立。
2. 后续若继续：先按 CITL 把物理 PSF 低通真正接入反演盘生成，并把门控半径与曝光/窗口一起写进相位盘 manifest；再在用户指定 MDE 与预算后重跑交错重复，不得先做统计声称。
3. 证据路径：本页 `artifacts/summary.json`（含哈希与逐帧裁定）、`analysis.json`、`capture_manifest.json` 与 60 张原始帧；复现命令见页首溯源块。
