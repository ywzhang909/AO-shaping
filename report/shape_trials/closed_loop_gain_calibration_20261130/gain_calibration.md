# 模型-实测增益兑现率标定（A3）与实测兑现率门禁重放（A2/A5）

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/closed_loop_gain_calibration_20261130.py`](../../../scripts/slm/closed_loop_gain_calibration_20261130.py)
> **复现命令**: `python scripts/slm/closed_loop_gain_calibration_20261130.py --out-dir report/shape_trials/closed_loop_gain_calibration_20261130`
> **运行环境**: 离线（只读 rounds.jsonl / ablations.json / decision_replay.json / ruler_gap，未占用 SLM / CCD / 激光）
> **说明**: A3 标定与门禁重放: 兑现率 ratio_mean -0.0829 / sd 0.2107 / 5of6 符号相反 / 5of6 CI 跨0; σ_gain=0.0648 借用异会话 pooled_sd=0.0458 (已在正文声明); 正确门禁下 N=1 全 7 轮 undeterminable, N=3/5/9 各 1 accept+1 reject, 生产「连续5轮拒绝」不会触发
<!-- provenance:end -->

## 摘要

- 覆盖轮次：r02–r07（6 轮，incumbent 口径）。
- 兑现率均值 **-0.0829**、sd **0.2107**；符号相反（模型说变好、实测变差）**5/6** 轮。
- 兑现率 95% CI 跨 0 的轮次：**5/6** —— 单帧噪声下逐轮兑现率都不是可分辨量，只能作点估计。
- σ_gain = √2·σ_frame = **0.0648**（σ_frame 借用 2026-11-24 会话 pooled_sd，异会话异曝光）。

## 逐轮兑现率表

| 轮 | predicted_gain(E1) | predicted_gain(E2 固定 forward) | measured_gain | measured_gain 95% CI | ratio(E1) | ratio 95% CI | ratio(E2) |
|---|---|---|---|---|---|---|---|
| r02 | 0.2538 | 0.3285 | +0.0670 | [-0.0600, +0.1940] | +0.2641 | [-0.2362, +0.7644] | +0.2041 |
| r03 | 0.2728 | 0.3934 | -0.0060 | [-0.1330, +0.1210] | -0.0220 | [-0.4877, +0.4436] | -0.0153 |
| r04 | 0.2841 | 0.3934 | -0.0617 | [-0.1887, +0.0653] | -0.2171 | [-0.6641, +0.2298] | -0.1568 |
| r05 | 0.3141 | 0.3934 | -0.0230 | [-0.1500, +0.1040] | -0.0732 | [-0.4776, +0.3311] | -0.0585 |
| r06 | 0.3875 | 0.3934 | -0.0325 | [-0.1595, +0.0945] | -0.0838 | [-0.4115, +0.2439] | -0.0825 |
| r07 | 0.3647 | 0.3934 | -0.1332 | [-0.2602, -0.0062] | -0.3653 | [-0.7136, -0.0171] | -0.3387 |

## 实测兑现率门禁重放

规则：`predicted_gain` 不参与接受/停止；接受 = `measured_gain > k·SEM_N`（k=2）；`|measured_gain| ≤ MDE(N)` 记 `undeterminable`，不计入连续拒绝；连续 5 轮 `reject` 停止。

| N | margin=2·SEM_N | MDE(N) | accept | reject | undeterminable | 停止轮 | 序列 |
|---|---|---|---|---|---|---|---|
| 1 | 0.0916 | 0.1815 | 0 | 0 | 7 | 不停止 | `bUUUUUUU` |
| 3 | 0.0529 | 0.1048 | 1 | 1 | 5 | 不停止 | `bUAUUUUR` |
| 5 | 0.0410 | 0.0812 | 1 | 1 | 5 | 不停止 | `bUAUUUUR` |
| 9 | 0.0305 | 0.0605 | 1 | 2 | 4 | 不停止 | `bUAURUUR` |

兑现率门（记录型）标记：`realization_unproven` = 模型声称增益超过 MDE，但实测 95% CI 下界 ≤ 0；`opposite_sign` = 实测增益为负。

## 边界与下一步

- 本会话每相位仅 1 帧，组内 sd 无自由度；σ 借用异会话 `pooled_sd=0.0458`，CI 只作量级估计。
- `rounds.jsonl` 的 `predicted_score` 是 legacy 未归一化目标值（~1e3），本表预测增益全部来自 `ablations.json` 的 E2 尺（bias=0）。
- E1（逐轮 refit）与 E2（固定 forward）给出的预测增益不同（例如 r02：0.2538 vs 0.3285），兑现率随 forward 选择变化约 25%；候选排序必须固定同一个 forward（A2）。
- 同相位「模型场 − 实测帧」存在常数级偏移（`ruler_gap.json`），比例标定不能吸收该项。
- 下一步：每相位 N≥5 帧（`MDE(5)=0.0812`）、曝光 0.05→0.15 ms、每轮同时落盘 `predicted_gain`/`measured_gain` 与 `window_mean`/`peak`（F1–F4）。
