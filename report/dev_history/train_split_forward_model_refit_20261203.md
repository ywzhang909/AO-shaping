# Train 划分下的物理预测模型更新与帧稳定性结果分析（2026-12-03）

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **运行环境**: 离线
<!-- provenance:end -->

> 状态：**离线分析完成，物理预测重拟合阻塞，经验响应矩阵已重建**。
> 数据：`data/debug/slm_transfer/b1_single_mode_train_20261203`（168 train + 10 calibration，探针全部 train）。
> 派生产物：`data/debug/slm_transfer/b1_single_mode_train_20261203/derived/refit_R_20261203/`（refit_R.npz / results.json / summary.md）。
> 全程离线；未占用 SLM / CCD / 激光，未改动任何原始 npz 或 manifest。设备锁已于 14:41:37Z 正常释放。

## 1. 冻结判据结论（不变）

`../../docs/dev/frame_stability_criterion_frozen_20261203.md`（冻结提交 `3129eeb8`）与
`report/shape_trials/direction_amplitude_abba_20261201/frame_judgement_20261203/judgement_20261203.json`：

- σ_floor = 0.03917，T_effect = 3σ_floor = 0.11752，bootstrap B=2000 / seed=20261203。
- 平相位 4 批峰值 CV：0.0427 / 0.0248 / 0.0381 / 0.0474；旧门槛仅 1/4 通过，新判据 4/4 通过。
- 块放行（帧稳定 + β CI 相交 [0.75,1.25] + cos CI 相交 [0.80,1.00]）：run3 2→3 /18，run4 2→2 /18，run6 0→5 /18，run7 0→7 /18。

**本次重建不修改上述任何数字、阈值或放行条件。**

## 2. 物理预测重拟合为何阻塞

`scripts/slm/refit_transfer_forward.py` 的 `--checkpoint` 必须是 `fit()` 生成的
`frozen_parameters.json`（含 defocus_diopter、origin、ramp_matrix、residual_noll_radians、gain、background 等）。
核查结果：

- direction / B-1 lane 的模型是**经验响应矩阵** `R`（7×16384，来自
  `scripts/slm/direction_abba_design_20261201.py::build_response`），不是物理预测；
  `direction_design.json` 的 `source_dir` 为 20261130 采集，整条 lane 无 checkpoint 引用。
- `data/debug/slm_transfer/` 下 225 个 checkpoint 均早于 2026-11-24，且无 128 网格的 B-1 基座；
  最接近的 11-30 产物是 grid 640 的 MIL 检查点，12-01 是 grid 384。均不满足本 lane 的网格/路径。
- 因此 `refit_transfer_forward.py --dry-run` 在 `--checkpoint` 处即失败。**不能用 test 行训练来绕过**
  （冻结判据 §6 禁止），也不能把经验 R 伪装成物理 checkpoint。

## 3. 替代路径：从 train 划分重建经验 R

用未改写的 `build_response(rows, data_dir, repeats)` 对 168 条 train 探针行重建 R（7 模式 × 16384 像素，
counts/exposure_ms per rad），与旧的 20261130 test 划分 R 对比。输入审计：

- 168/168 探针行 `split=train`，标签全部匹配 `p\d+_Z\d+_[+-]0.10`；84 个 (repeat,mode,sign) 单元，
  每单元 2 行（ABBA `+,-,-,+` 结构，`build_response` 要求每模式 2+2−），重复 1–6 齐全。
- 裁切原点：旧 `[1164,1040]` → 新 `[1163,1040]`（Δx=+1 px）。噪声 RMS 中位：r3 10.445，r6 9.448。

| R | 形状 | rank | 条件数 | Frobenius 范数 |
|---|---|---:|---:|---:|
| 旧（test，r3） | 7×16384 | 7 | 17.19 | 2,019,558 |
| 新 train r3 | 7×16384 | 7 | 13.29 | 1,257,679 |
| 新 train r6 | 7×16384 | 7 | 17.55 | 1,098,906 |

逐模式余弦 / 增益（r6）：Z5 0.958/0.652，Z6 0.929/0.666，Z7 **0.363**/0.972，Z8 0.932/0.387，
Z9 0.923/0.592，Z10 0.964/0.547，Z11 0.889/0.483。6/7 行方向可迁移；Z7 在**两侧**都不稳定
（新重复间最小余弦 0.563、旧重复间最小 −0.113），不是数据完整性错误。主角度 r6：
7.4°、10.2°、13.2°、28.1°、38.2°、53.1°、85.9° —— 后几维几乎正交；
交叉余弦显示旧 Z5/Z8/Z10 同时映射到新 Z5/Z8/Z10（0.91–0.98），有效独立方向约 3–4 个，
与早先「4 方向对 7 模式欠定、零空间维 3」的秩证据一致。

四个 ABBA 方向的预测差分 `coef @ R · amp`：

| 方向 | 余弦 r6 | RMS 新/旧 r6 | 余弦 r3 | RMS 新/旧 r3 |
|---|---:|---:|---:|---:|
| E1 | 0.975 | 0.519 | 0.982 | 0.591 |
| E2 | 0.906 | 0.574 | 0.879 | 0.655 |
| E3 | 0.898 | 0.566 | 0.833 | 0.595 |
| M2 | 0.933 | 0.438 | 0.929 | 0.510 |

旧设计把四个方向 RMS 都等化到 400 counts；新 R 下为 175–230 counts。用旧 R 从旧 npz 反算
`predicted_diff` 余弦 ≈ 1.0（最大绝对差 < 3.3e-4），确认公式口径一致。

## 4. 结论与限制

1. **形状迁移成立，绝对尺度不成立**：E1/E2/E3/M2 预测方向余弦 0.90–0.98，
   但幅度只有旧预测的 44–57%。旧 R 在本光路上会高估前向差分约 1.7–2.3 倍。
2. **幅度差异有明确混杂因素**：旧采集 `cam_id=0`、新采集 `cam_id=1`（不同相机）；
   曝光从 0.036/0.069 ms 变为 0.071 ms。按 ms 归一不能吸收相机增益差。
   因此**不得把新 R 的范数下降解释为算法改善或光路退化**，也不得据此放宽任何冻结阈值。
3. **物理预测重拟合仍未完成**：没有合法基座 checkpoint；本次做的是经验 R 的 train-only 重建，
   不能替代 `refit_transfer_forward.py` 的输出，也不能宣称 β/CI 因重拟合而改善。
   冻结判据 §3.4 的「改善超出 T_effect 且 CI 不重叠」在此没有可对照的物理重拟合结果，判定为
   **证据不足，不下改善结论**。
4. **后续所需**：若要把物理预测迁移到本光路，需先有一份用 `fit()` 在 128 网格、cam_id=1 光路上
   生成的 `frozen_parameters.json` 基座，再在 train 划分上跑 `refit_transfer_forward.py`；
   这是新的实验/拟合任务，不在本次离线分析范围。

## 5. 复现命令（离线）

```
.venv\Scripts\python.exe <temp>\refit_train_r\analyze_refit_train_r.py
.venv\Scripts\python.exe <temp>\refit_train_r\repeat_stability.py
.venv\Scripts\python.exe <temp>\refit_train_r\finalize_report.py
.venv\Scripts\python.exe <temp>\verify_refit.py   # 独立抽验：rank/逐模式余弦/增益
```

分析脚本本体随派生结果复制到 `derived/refit_R_20261203/` 的 `results.json` / `summary.md` 中；
脚本当前仅存于临时目录，正式复用前应移入 `scripts/slm/` 并补溯源登记。
