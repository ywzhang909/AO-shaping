# FourierGSNet相位恢复实机验证：冻结补充协议与台架前置处置（2026-12-20）

> **GitHub issue**:#270（Yan等（2026）六种相位恢复算法复现与AO-shaping实机迁移）
> **kind**:data-collection（冻结补充协议；不改既有冻结文件、不改任何门禁、不构成新预注册）
> **上位冻结文件**：`docs/dev/plans/issue270_yan2026_phase_retrieval_protocol_20261217.md`§1.8/§2/§6.3；`docs/dev/plans/issue270_bench_evidence_note_20261218.md`；`docs/dev/plans/issue270_frozen_envelope_20261220.md`
> **设备声明**：**未放行、未上机**。本轮仅离线（CPU）分析，未打开SLM、相机或bench锁；上机代码停在dry-run已验状态。

## 1.目的与范围

§1.8判定入选的唯一算法是FourierGSNet（MAE0.024557/SSIM0.969208/FRCM0.132284），认证能力是`recover_phase`（源未知Fourier相位恢复：远场强度→瞳面相位）。其`design_phase`是恢复网络对目标强度的代理相位，2026-12-18上机已判负（3帧`target_pearson`约-0.0057/-0.0040/-0.0053，与黑参考不可区分），该路径冻结、不再复测。

本协议只为验证`recover_phase`能力：把已知解析相位上屏、采CCD远场强度、交冻结模型恢复、与已知相位对照；并跑同采样仿真控制，用于区分采样不匹配与光学/测量误差。

范围边界：

- 只验相位恢复，不声称整形质量；MAE/SSIM/FRCM是恢复诊断，不是整形指标。
- 冻结门不翻案：FourierGSNet保留在`src/ml/phase_retrieval`有效注册中；实机整形有效性与实机相位恢复有效性均未建立。
- 光瞳几何（前置①）属#267v5车道，本线不裁决、不重复刀口复测。

## 2.冻结输入

三探针由`scripts/phase_retrieval/frozen_probe_phases.py`冻结生成，256×256网格、瞳盘内、连续无2π跳变、幅值上限`PHASE_LIMIT_RAD=2.4`、种子20261220。SHA256清单：

| 探针 | 形状 | 最大绝对相位(rad) | SHA256 |
|---|---|---|---|
| `zern` | 256×256 | 2.030488 | `1ced4163ace0706dfb44d8e0b4751672d53df93688a239fe538a01034067c223` |
| `rand_lp` | 256×256 | 2.040000 | `39ea81262d0528e05017f7a0490a9a2fecaf63f7f623c57e89c23ba94ced6dc1` |
| `rand_hp` | 256×256 | 2.040000 | `4c55247294701f4ecd850e0c8fb1abf7e8a9a0a588754be8c0441b62ceed0128` |

参考面板为`black`（全0灰度）与`half`（瞳内常数灰511）。面板几何：SLM1920×1200、瞳心(1050,712.5)、半径262面板px（2026-12-02实测冻结于`SLMPanelConfig`）；2π灰度1023。

## 3.采集协议

采集脚本`scripts/phase_retrieval/bench_recover_capture_20261220.py`已冻结，dry-run已验（`--dry-run`只写计划、不碰设备）。

- **A-B-B-A序列**：`black`×3→`half`×1→`zern`×3→`rand_lp`×3→`rand_hp`×3→`zern`×3→`half`×1→`black`×3；共8块、21帧。首尾`black`用于峰位漂移对照。
- **原始全帧**：只存原始uint16全帧（大恒2592×1944、12bit、4095饱和），逐帧SHA256写入`capture_manifest.json`；归一化只在分析阶段做。
- **曝光读回**：每帧读回曝光并写入清单；协议固定`--exposure-ms 0.025 --flat-exposure-ms 0.025`。0.025ms来自两次独立预检推荐（平场峰值2966、饱和像素0、无夹带饱和），不再重测；脚本默认0.04ms仅为兜底，运行时必须显式传0.025。
- **逐帧饱和拒收**：任一像素≥4095立即硬停并拒收该帧。
- **峰位漂移限**：首尾`black`峰位漂移超过60px（`--max-peak-drift-px 60`）硬停。
- **双确认**：同时给`--device`与`--device-released`才打开设备；只给`--device`返回2且不建目录。
- **非空目录拒写**：输出目录非空即拒写，不覆盖任何已有证据。

## 4.评价与门禁

分析脚本`scripts/phase_retrieval/bench_recover_analysis_20261220.py`已冻结，合成捕获端到端已验。

- 远场帧以`black`峰位为中心裁1944px、重采样到256网格，交冻结`build_effective_adapter("fourier_gsnet").recover_phase`恢复相位。
- **两套相位指标并列**：原始包裹MAE（`raw_phase_mae_rad`）与去低阶项后MAE（`phase_mae_rad`）。去低阶会让`zern`探针的零输出得满分，必须靠原始口径区分，禁止只看去低阶口径。
- **两对照**：同采样仿真控制（区分采样不匹配）与零相位零假设（区分模型是否真的用到测量）。
- **冻结判定口径**：MAE门限0.050、SSIM门限0.900、FRCM门限0.200。扣台基/扣零级的EE/CV、β/cosine/diff_snr只作诊断，并列标注两种口径，明确扣减口径不构成翻案。
- 本脚本输出仅为相位恢复诊断，不构成整形质量结论。

## 5.停止条件与设备纪律

- 打开前取`DeviceLock.default("bench")`、`--wait-until-idle 120`等设备空闲、等单次open；面板先全0关闭。
- 采集结束后强制210s冷却（`--post-acquire-delay-s 210`）。
- 遇设备错误码-10002即停并释放；任何硬停都由`finally`调`_release_all`，写`device_release.json`（`slm_closed`/`camera_closed`/`lock_released`全true）。
- 单次设备会话、一面板一进程、不跨会话复用面板；设备与激光占用须在回复中显式报告。

## 6.数据路径与释放证据

- 采集原始帧与清单：`data/debug/<UTC戳>/`（物理设备数据全部落在`data/debug/`下）。
- 分析产物：`analysis.json`（含两套相位指标与两对照）。
- 离线证据：目标尺寸可行性`data/debug/yan2026_phase_retrieval/offline/target_size_feasibility_20261220.json`；冻结门离线证伪`data/debug/yan2026_phase_retrieval/offline/frozen_envelope_20261220.json`。
- 释放证据：`device_release.json`，三项全true方可视为干净释放。

## 7.三项台架前置处置

### 7.1前置②曝光——已定

0.025ms，两次独立预检推荐、平场峰值2966未饱和、无夹带饱和。写入本协议§3，不再重测。

### 7.2前置③目标尺寸——离线分析完成

只读`data/model_in_loop_hw*/bench_geometry.json`系列与本线几何事实，离线证据由`scripts/phase_retrieval/target_size_feasibility_20261220.py`产出。关键映射与结论：

| 量 | 值 |
|---|---|
| 受照光瞳（面板） | 中心(1050,712.5)、半径262px、直径524px |
| 光瞳占面板面积 | 9.36%（未调制光90.64%留在0级） |
| 面板/模型缩放 | 262/128=2.047面板px每模型px |
| 裁切/模型缩放 | 1944/256=7.594CCDpx每模型px |
| 实测平场光斑FWHM | 15.52CCDpx |
| 600CCDpx目标边 | 1320μm；跨38.7个PSF FWHM |

**CCD↔面板映射存在约7.9倍口径冲突**：`bench_geometry.json`的`camera_px_per_model_px=0.923`被自身`calibration_notes`标为UNTRUSTWORTHY（物理tilt校验仅预测0.13×），其推荐修正尺度7.2531与裁切口径7.594一致（差4.7%）。按0.923口径，600CCDpx目标边映射为650模型px、超出256网格；按修正/裁切口径映射为79-83模型px、在网格内。两种结论冲突约7.9倍，离线不可调和。

结论：600CCDpx目标跨越38.7个实测PSF FWHM，远高于约2.3倍FWHM的可行下限，分辨上不是衍射受限；但光瞳仅占面板9.36%、约90.64%光未调制留在0级，构成搬光效率硬上限，与目标尺寸无关。几何可行性处于**条件性**状态，待光瞳几何（R=262 vs约235/250）与CCD尺度两项裁决（#267v5车道）。本线只验`recover_phase`，不声称整形能力。

### 7.3前置①光瞳几何——本线不裁决，记为阻塞

不重复v5刀口车道。本线实机验证的几何依赖与解锁判据：

- `recover_phase`以冻结`SLMPanelConfig`参数化（瞳心(1050,712.5)、半径262面板px、2π灰度1023）；分析脚本以`black`峰位定远场中心、裁1944重采样到256。
- 解锁判据：#267v5给出裁决后的光瞳中心与半径，并与本线冻结参数一致（或显式给出替换映射）；CCD尺度冲突按实测平场FWHM锚定裁决。
- 当前状态：几何门未过→实机验证**阻塞**。离线证据与本协议冻结为当前最佳交付。

## 8.阻塞声明与解锁条件

实机验证当前为**阻塞**状态，禁止以`--device`上机。解锁须同时满足：

1. #267v5给出光瞳几何裁决（中心与半径），且本线冻结参数与之兼容或显式替换。
2. CCD尺度冲突（0.923 vs7.2531/7.594）按实测平场FWHM锚定裁决。
3. 用户显式冻结本协议并给人工放行（同时提供`--device`与`--device-released`）。

离线证伪（`docs/dev/plans/issue270_frozen_envelope_20261220.md`）已显示冻结模型在Fourier远场几何上0/6优于零相位零假设、输出对输入几乎不敏感；即使获批上机，预期也只能复现该失败。是否仍申请设备放行，交用户裁定。
