# C0 配对对照重跑（P0-2）：ABBA 窗口 × MDE margin

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/paired_baseline_comparison_20261130.py`](../../../scripts/slm/paired_baseline_comparison_20261130.py)
> **复现命令**: `python scripts/slm/paired_baseline_comparison_20261130.py --abba-run data/debug/slm_transfer/ab_session_20261124/ab_replay_square_retry2 --out-dir report/shape_trials/c0_paired_baseline_20261130`
> **运行环境**: 离线（只读 ABBA 捕获 npz 与掩膜，无 SLM / CCD / 激光）
> **说明**: C0 配对对照重跑（P0-2）：单窗 ABBA（0.12 ms，未饱和）CV baseline 1.91501 vs candidate 1.85275，effect +0.06226、drift 0.03598；margin=0 复现接受，MDE 门禁 0.1814 下拒绝（headroom -0.1551）；达到本窗 effect 需每个变体 9 帧（忽略漂移）/ 48 帧（含本窗漂移）；禁止自动 accept。
<!-- provenance:end -->

## 摘要

- 窗数：**1**；门禁口径接受 **0/1** 窗，复现口径（margin=0）接受 **1/1** 窗。
- 门禁 margin：**0.1814**（`mde_min_margin()`，σ_frame=0.0458）；本批 σ_window 来源见逐窗表。
- 判据：`paired_decision(metric="cv")`，CV 越低越好；验收条件 `candidate < baseline − drift − margin`。
- **禁止自动 accept**：本表只记录判据结果与所需帧数，不做采用决定。

## 逐窗结果

| 窗 | 每个变体帧数 N | baseline CV | candidate CV | effect | drift | margin | effect/(drift+margin) | 复现(margin=0) | 门禁 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 2 | 1.91501 | 1.85275 | +0.06226 | 0.03598 | 0.1814 | 0.286 | 接受 | 拒绝 |

## 噪声估计与边际成本

### 窗 1：`data\debug\slm_transfer\ab_session_20261124\ab_replay_square_retry2`

- σ_window（同相位多帧组内 SD）：不可估（每相位 1 帧）
- 采用 σ：0.0458（来源 `calibrated_floor`）；margin = 0.1814
- margin 消耗（drift + margin）= 0.2173；effect = +0.0623；headroom = -0.1551
- 达到本窗 effect 所需每个变体帧数：忽略漂移 **9**，含本窗漂移 **48**（`MDE(N)=coeff·σ/√N`）
- 饱和：否；曝光 0.12 ms；CV 逐级 ['1.89702', '1.86212', '1.84337', '1.93300']

## 边界

- 本批每个相位位仅 1 帧，**窗内噪声不可从数据估计**：σ 退化为已标定 σ_frame=0.0458（2026-11-28 会话，3 帧 × 14 相位，dof=28）。
- 窗间噪声（多轮）需要 ≥2 个独立 ABBA 窗；本次只有 1 个窗，窗间 SD 不可估。
- 本脚本未占用 SLM/CCD/激光，未申请 `DeviceLock`；输入仅限已落盘捕获与掩膜。
