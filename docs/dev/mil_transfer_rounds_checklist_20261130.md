# 上机清单：transfer 模型在环（MIL）闭环整形 10 轮

**日期**：2026-11-30
**脚本**：`scripts/slm/mil_transfer_rounds_20261130.py`
**结论口径**：本清单只给"已离线自检通过、可上机执行"的部分；**未占用设备**，全部结论来自离线数字孪生与既有证据。

---

## 0. 一句话

用**可微逆向**在冻结 transfer 前向上求相位 → 下发 SLM → 采 CCD → 按实测回灌重拟合，`--execute` 跑满 10 轮；每轮门禁、实测/预测分数、适配状态与决策全部落 `rounds.jsonl` / `session.json`。

---

## 1. 目标与约束（脚本内已校验）

| 项 | 值 | 来源 |
|---|---|---|
| 形状 | `square`（可换 `triangle`/`circle`/`star`/`rect`/`ring`） | `--shape` |
| 边长 `side` | 80 px | pilot `pilot_multishape_20261128_4shapes` 口径 |
| 分析窗口 `span` | 110 px（采样步长 2 → 111×111 网格） | 与 `fit --span` 同义 |
| 控制网格 `grid_size` | **384**（自动从检查点对齐，忽略 `--grid-size`） | 当前 checkpoint |
| 窗口中心 | `checkpoint origin = (1224.5659, 1102.6848)` | `checkpoint_origin()` 已验证 |
| 曝光 | 0.2 ms（默认） | pilot 已验证 |
| 轮数 | 基线 `r00` + 候选 `r01`–`r10` = 10 | `--max-rounds 10` |

**已离线验证**：`checkpoint_grid_size()==384`、`checkpoint_origin()` 非空、`analysis_grid(centre,110)` 与 `transfer.fit.load_dataset` 同式、四形状 `target_at` / 二形状 `target_field` 两路目标一致、`plan` 里 `target_inside>0`、适配输入（负 ramp / `reference_start` / 会话目录为空）校验通过。

---

## 2. 证据（全部落在 `--out` 下，不碰仓库数据）

- `<out>/rounds.jsonl`：每轮一行——门禁、实测/预测分数、形状指标、适配状态与决策。
- `<out>/session.json`：plan、设备回读、适配政策、锁记录、状态时间线、结论。
- `<out>/session/`：闭环会话数据集（`manifest.json` + `sample_NNNN.npz`），可 `fit --dataset` 离线复算。
- **门禁失败/被拒轮也落盘**（`register_rejected_samples` 默认开），保证每轮可重放。

---

## 3. 运行命令（PowerShell，仓库根）

```powershell
.\.venv\Scripts\python.exe scripts\slm\mil_transfer_rounds_20261130.py `
  --out data\debug\mil_transfer_rounds_20261130_square `
  --execute `
  --wait-until-idle 3600 `
  --post-acquire-delay-s 210 `
  --checkpoint data\slm_models\22030108\latest\frozen_parameters.json `
  --source-dataset data\debug\closed_loop_timing_20261128_cuda `
  --shape square --side 80 --span 110 `
  --exposure-ms 0.2 `
  --compute-device cuda `
  --max-rounds 10
```

> `--wait-until-idle 3600`：排队等设备锁最多 1 h；等锁期间**不构造设备、不打开 SLM**，所以不会与在跑的硬件会话冲撞。
> `--post-acquire-delay-s 210`：拿到锁后持锁空等 210 s 再开设备，落实"背对背 open/close ≥ 200 s"；即使别的车道在"释放→我开启"之间插队，间隔也不会被压到 200 s 以下。

> `--compute-device cuda`：本机已确认 `torch.cuda.is_available()==True`（RTX 5080 Laptop）。离线孪生 7 轮 + 60 步候选 + 40 步重拟合在 CUDA 上仅 48 s，实际耗时由设备 settle/exposure 主导。
>
> **先跑 plan-only 复核**：去掉 `--execute` 与 `--wait-until-idle`，确认打印的 plan（`target`/`config`/`adapter.error==null`/`stop_conditions`）与上表一致，再上 `--execute`。

---

## 4. 设备纪律（必读）

- **锁**：`--execute` 才拿 `DeviceLock.default()`；`--wait-until-idle 300` 表示被占时最多等 300 s，超时退出码 `3`，不抢设备。锁在 `finally` 释放，释放失败只记录不掩盖退出码。
- **SLM #1 背对背 open/close 需间隔 ≥ 200 s**：上一场结束到本场开始请留足间隔；开跑前确认无 `bench.lock`。
- **上机前复核光路**：`data/runs/20261124_133208_gui_device_smoke/optical_path_record.json`（SLM #1 `22030108`、MER2-507-23GM 12-bit、光路有效）。
- 上机全程**不得**用模型预测冒充实测；`measured_score` 一律来自 CCD 帧。

---

## 5. 预期结果与判读

- **正常**：`state=stopped`、`reason=达到最大轮数，当前相位保持`、`exit_code=0`、`lock.released=true`。
- **门禁**：每轮 `gate_ok`；连续 3 轮门禁失败 → `FAULT`（退出码 4）。
- **重复候选**：`reject_duplicate_candidates` 默认开；连续 3 次与已被拒相位相同 → `STOPPED` 转人工，**不得**为凑轮次放宽 `auto_accept_margin`。
- **重拟合**：`refit_every=1`、`min_train_rows=2`、`min_validation_rows=1` → 最早第 2 轮即可重拟合并晋级，避免"冻结 forward + 回滚"逐字节重复（2026-11-28 曾 8 轮 7 重复）。晋级只发生在独立验证分数优于在位时。
- **失败不中断**：某轮 `refit` 返回 `failed`（如 `nonfinite validation quality`）只记录该轮，保留在位检查点继续；离线孪生已观察到该路径，运行仍完整结束。
- **形状收敛**：`measured_score`（=1−corr+relative_l2，越低越好）应逐轮下降；离线孪生从 2.74 → 1.18（数字孪生自洽，非实测）。

---

## 6. 结束与回报

- 结束后**逐路径 add + 提交、不推送**；证据目录 `data/debug/mil_transfer_rounds_20261130_square/` 不入 git（或按仓库约定忽略）。
- 回报：`session.json` 的 `state`/`reason`/`exit_code`、逐轮 `gate_ok`/`measured_score`/`adaptation`、`best_phase_sha256`、锁与设备回读，以及是否晋级过检查点。
- 下一优先级（本清单不含）：P0 前向模型重拟合、曝光/CCD 验收门禁、`origin_xy` 写回、多形状掩膜统一。

---

## 7. 离线自检证据（本次）

- `pytest tests/ao_shaping/scripts/test_mil_transfer_rounds_20261130.py`：**14 passed**（plan 不建目录/不碰设备、中心解析优先级、目标两路、适配输入校验、假设备完整闭环、时间线事件）。
- `ruff check` 两文件：**All checks passed**。
- 数字孪生（`mil_twin_probe.py`，真实 adapter/refine_phase/refit + 假设备）CUDA 7 轮：`seed_error=null`、逐轮 `add_round`、`r02` 晋级（验证 0.6926 < 在位 0.7199）、`state=stopped`、全程 48 s。
- 脚本 `py_compile` 通过。
