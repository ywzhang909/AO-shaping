# 零级中心与曝光复测 + EE 权重实验清单（2026-12-03）

## 1. 离线依据（本轮已完成，未碰设备）

- 离线预算扫描 `scripts/slm/sweep_stepb_budget_offline_20261203.py`（9/9，`EXIT=0`）：用运行路径几何 `data/model_in_loop_hw/bench_geometry.json`，与 `stage_shape` 同一模型链路，扫迭代数 × 权重。
- 关键结果（目标 40 camera px → 43 model px）：

  | 迭代 | w_u/w_e | cv | flat | EE | 耗时 |
  |---|---|---|---|---|---|
  | 150 | 0.4/0.6（上一轮实验） | 0.610 | 0.328 | 0.00446 | 140 s |
  | **150** | **0.2/0.8（本次选用）** | 0.644 | 0.389 | **0.00589（+32%）** | 111 s |
  | 300 | 0.2/0.8 | 0.454 | 0.423 | 0.00473 | 311 s |
  | 600 | 0.2/0.8 | 0.415 | 0.416 | 0.00427 | 437 s |

- **结论**：EE 本就在目标内（`w_efficiency` 即 `1 − encircled_energy` 的权重，默认 0.6）；延长迭代反而单调降低 EE（150>300>600）。提高 `w_efficiency` 至 0.8、降低 `w_uniformity` 至 0.2 才提升 EE，代价是 cv 略升（0.610→0.644）。选 150 步避免 600 步的多分钟求解。
- **代码改动**：`stage_shape` 的 Step B 求解（纯 CPU/torch）移到 SLM/CCD 打开之前，设备窗口只剩 before/shaped 两次采集；CLI 新增 `--weight-uniformity` / `--weight-efficiency`（默认仍 0.4/0.6）。dry-run 回归待确认。
- 门禁：`ruff check` / `git diff --check` 通过；新脚本 BOM `22 22 22`。

## 2. 设备占用报告（执行前）

- 占用设备：SLM #1 + Daheng MER2-507 CCD。
- 操作：`--stage shape` 一次，采集 before/shaped 两帧并保存相位与 CCD 图。
- **本轮占用显著缩短**：相位求解已在设备打开前完成，SLM #1 只在两次 `shoot` 期间被占用（数秒级，加 settle ≤6 s/帧）。
- 冷却间隔：本会话上次 SLM #1 关闭 `2026-12-03 20:17:28`，距本次远超 220 s。若期间有其他会话开关 SLM #1，须重新确认间隔。
- `.device.lock` 若存在则中止，不杀进程、不绕过锁。

## 3. 实验命令（仅 shape，单次设备打开）

在仓库根目录执行：

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts/slm/model_in_loop_hw_runbook.py --stage shape --out data/model_in_loop_hw --region 256 --far-field-size 4096 --collect-disc 262 --zernike-radius 262 --illumination-radius-px 262 --pupil-center 1050,712 --target-cam-px 40 --shape-iterations 150 --weight-uniformity 0.2 --weight-efficiency 0.8 --exposure-ms 0.08 --frames 3 --discard 3 --settle-s 0.5 --max-wait-s 6.0
```

参数说明：

- `--weight-uniformity 0.2 --weight-efficiency 0.8`：本轮离线扫描的最优 EE 组合。
- `--shape-iterations 150`：保持短求解；延长迭代会降 EE。
- `--exposure-ms 0.08`：上一轮 0.05 ms 时 before 峰值 2091（51% FS）、shaped 1131（28% FS）；0.08 ms 预计 before ~82% FS、shaped ~44% FS，不触及 4095 饱和。若 `_resolve_exposure_ceiling` 报超上限，回退 `--exposure-ms 0.05` 并在报告中记录。
- 其余参数与上一轮 shape-only 完全一致，保证可比。

## 4. 执行后核对

- [ ] SLM #1 正常关闭（日志有 close），`.device.lock` 不存在。
- [ ] 报告 before/after 的 EE、cv、flat、centre；零级中心复测：before 期望 `(1228,1104)`、shaped 期望 `(1227,1103)`（上一轮值），本轮若漂移 >5 px 需在报告中说明。
- [ ] 曝光：核对 before/shaped 峰值占 4095 的比例，确认未饱和、且比上一轮更充分利用动态范围。
- [ ] Step B loss 首值应对齐扫描的 0.2/0.8 组合（约 5.2783），若仍是 10.5395 说明权重未生效，须中止排查。
- [ ] 用 `scripts/slm/analyze_shortloop_20261203.py` 同口径复算新帧，与上一轮做 EE/cv/flat 对比。
