# 闭环整形重采实验清单（origin 修复后 · 2026-11-27）

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **数据/关联脚本**: [`scripts/slm/random_seed_best_arm_20261127.py`](../../../scripts/slm/random_seed_best_arm_20261127.py)
> **数据/关联脚本**: [`scripts/slm/shape_transition_timing_20261106.py`](../../../scripts/slm/shape_transition_timing_20261106.py)
> **运行环境**: 离线（实验清单，撰写阶段不占设备）
> **说明**: origin 修复后的闭环整形重采实验清单：图样、帧数、曝光与判据逐项预注册。正文人工撰写；执行入口为 scripts/slm/random_seed_best_arm_20261127.py 与 scripts/slm/shape_transition_timing_20261106.py，落盘目录 data/debug/time_to_target_20261127_originfix。
<!-- provenance:end -->

> 状态：**离线备妥，等待用户授权**。本清单不含任何已执行的设备操作。
> 本轮（截至 14:45 本地）未占用 SLM / CCD / 激光，全部为离线分析与数据归档。

---

## 1. 为什么要重采

决定性根因已确认：冻结 checkpoint 的 `origin_xy=(1301.6, 939.5)` 是历史拟合零点，
今日同帧实测零点约 `(1228, 1105)`，漂移约 170 px。`FrozenDefocusForward.__init__` 用
checkpoint 的 `origin_xy` 构采样网格，而 driver 的 `recentre_window` 只移动采样窗、
不同步光学中心，致零级光斑移出窗口、模型在平坦尾翼上评估、丧失判别力——11 个
变体全停滞在实测 CV≈1.3–1.7，无一复现历史 0.529。

driver 已打补丁（`scripts/slm/shape_transition_timing_20261106.py`，+17 行，未提交）：
构造 `FrozenDefocusForward` 前用同帧实测零点 `dataclasses.replace(params, origin_xy=spot_xy)`
同步光学中心，并把 `checkpoint_origin_xy` / `effective_origin_xy` / `origin_drift_px`
写入 `plan.json` 留痕。离线诊断（`diagnose_model_origin_drift_20261127.py`）已证明：
sync origin 后零相位模型 CV 从 `5.4e-06` 恢复到 `2.20`、历史最优相位 CV 从
`0.008` 回到 `0.098`，判别力恢复。因此指标**必须重新采集**才能得到，不能靠翻旧数据。

## 2. 数据处置（已完成，本清单不含）

今日 7 个变体目录 + 3 个 console log（全部在 origin 失配下采集，属嫌疑数据）已按
`dump/README.md` **只移不删**归档到 `dump/data_debug/time_to_target_20261127/`；
原 `data/debug/time_to_target_20261127/` 已清空。历史 0.529 变体
（`data/debug/slm_transfer/shape_transition_20261107_randseed/`）原地保留（仍被诊断/
绘图脚本引用）。报告 §8.2 与 4 个离线读脚本默认路径已同步指向归档位置；重采执行器
默认输出根改到 `data/debug/time_to_target_20261127_originfix`，杜绝写回归档。

## 3. 离线自检证据（已通过，无需重跑）

| 检查项 | 命令 | 结果 |
|---|---|---|
| driver 离线 plan | `shape_transition_timing_20261106.py ...`（无 `--execute`） | exit 0，plan 落盘、hardware skipped |
| 重采执行器 dry-run | `random_seed_best_arm_20261127.py --arms r1_hist` | exit 0，out-root 指向 originfix，未导入驱动 |
| ruff | `python -m ruff check`（5 个脚本） | All checks passed, exit 0 |
| 归档路径可解析 | 导入 3 个读脚本 + `load_rows(side400_exp008)` | 路径全存在，读到 30 行，exit 0 |
| 术语门禁 dry-run | `term_unify_20261016.py --dry-run` | 变更文件 0 匹配 |
| BOM / CRLF | 逐文件字节检查 | 变更文件 BOM=False、CRLF=False（manifest 原有 CRLF 未改） |

> 注：`origin_drift_px` / `effective_origin_xy` 字段只在 `--execute` 时写入 plan，
> 因为它们依赖同帧实测零点；离线 plan 无这些字段是预期行为，不是补丁失效。

## 4. 设备现状（查询时刻快照，2026-11-27 14:44 本地）

| 项 | 状态 |
|---|---|
| SLM #1 / CCD cam 0 / 激光 | 均未被占用（进程扫描只有 MCP fetch/time 服务） |
| 上次实验 | 11:31 结束，8 变体全正常释放 |
| SLM 冷却 | 早已超过 200 s，可直接开 |
| 台面锁 bench.lock | 默认路径未见锁文件 |

## 5. 实验步骤（用户授权后，严格串行）

### 5.0 前置门禁（缺一不采集）

1. 现场确认 SLM #1 驱动板 ID 可读（`22030108`）、大恒 cam 0 空闲、无他人占用台面。
2. 按 `libs/skills/ao-optical-path-calibration/SKILL.md` 完成六步光路探测，`verdict=ok`
   才继续（记录 `optical_path_record.json`）。今日同帧零点约 (1228,1105)，与 A1 冻结
   参考 (1105.249,1227.556) 不同；**本轮是闭环整形重采、不是 S1 六帧判据**，不套用
   A1 5 px 容差作废规则——只要六步探测 ok、零点稳定、无饱和即可采。
3. 所有设备命令带 `--wait-until-idle 1800`。

### 5.1 主重采（1 个变体，复用修复后的 driver）

```bash
# 先离线预演（不占设备，只写 plan）
.venv\Scripts\python.exe scripts/slm/random_seed_best_arm_20261127.py --arms r1_hist --write-plan

# 用户授权后真跑（单变体，严格串行）
.venv\Scripts\python.exe scripts/slm/random_seed_best_arm_20261127.py --arms r1_hist --execute --cooldown-s 200
```

`r1_hist` 参数（与上一轮 R1 完全同口径，唯一变化是 origin 修复）：
`--random-seed-rms 1.5 --lr 0.05 --phase-rms-cap 0.5 --side 61.032 --exposure-ms 0.08
--frames 5 --settle-s 0.4 --check-every 10 --updates-per-block 10 --max-blocks 30
--max-iterations 300 --cv-threshold 0.10`（`mode=model`，`shapes=square`，不传 checkpoint
与 window-half-span，沿用默认）。输出落 `data/debug/time_to_target_20261127_originfix/r1_hist/`。

选择 `r1_hist` 的理由：它正是上一轮停滞变体（min CV 1.595，110 步停滞终止）。同样配方
在 origin 修复后若实测 CV 显著下降，就直接证明「根因是模型失明而非步数/学习率不足」。

### 5.2 现场验收（判据，缺一不算成功）

1. `plan.json` 含 `origin_drift_px`（应约 `(-73.6, +156.5)`）、
   `effective_origin_xy≈(1228,1105)`、`checkpoint_origin_xy≈(1301.6,939.5)`——证明补丁生效。
2. `device_log.json` 的 SLM/camera 释放标志全 true、`error=null`；exit 0。
3. `iterations/0_square.jsonl` 的实测核心 CV 随步数下降；对照上一轮 R1 的
   min CV 1.595（阈值 0.529 / 0.10）。若仍停滞在 ≈1.6，则 origin 非唯一根因，
   回到「紧凑物理重拟合」后备路线，不在本清单范围。
4. 若达标，再决定是否扩跑第二变体（`r2_report`：lr 0.01 / cap 0.06 对照方），
   两变体间保持 200 s 冷却，仍严格串行。

### 5.3 结束

回复中明确报告：占用设备（SLM #1 + Daheng CCD）、动作、释放时刻、是否正常关闭。
本执行器不控制激光。

## 6. 授权边界

本清单**未执行任何实验操作**。实验需用户明确说「可以实验/开始重采」后才执行 §5。
所有改动（driver 补丁、报告、脚本、数据归档）均未提交、未推送。
