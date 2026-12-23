# Step C 闭环验收报告（2026-12-03）

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **数据/关联脚本**: [`scripts/slm/continuous_shaping_run_20261128.py`](../../scripts/slm/continuous_shaping_run_20261128.py)
> **运行环境**: 离线+硬件；13:20:59–13:21:20 UTC 实验占用 SLM #1 / CCD (daheng:0) / 激光 (1064 nm)，持锁 21.447 s，单次 open/close，未回零、未改激光状态
> **说明**: Step C 闭环验收三栏报告：执行协议与逐次写入-采集对应通过，模型-闭环契合度未通过（首路径点 waypoint_blocked，delivery1920 12 探针 corr 0.7665 / rel 0.6447 不达门禁）。证据 data/debug/grid1920_recalibration_20261203/session_20261203_132059/。
<!-- provenance:end -->

> 设备声明：本次执行**占用 SLM #1 / CCD (`daheng:0`) / 激光（1064 nm）**；会话 13:20:59–13:21:20 UTC 持锁 21.447 s，单次 open/close，未回零、未改激光状态。
> 证据目录：`data/debug/grid1920_recalibration_20261203/session_20261203_132059/`；离线分析（本报告撰写时）未占用设备。

## 0. 执行命令

```bash
.venv/Scripts/python.exe scripts/slm/continuous_shaping_run_20261128.py `
  --checkpoint data\debug\grid1920_recalibration_20261203\delivery1920 `
  --grid-size 1920 --centre-x 1226 --centre-y 1105 --span 12 `
  --allow-target-below-psf --execute --dwell-ms 200 --max-rounds 8 `
  --exposure-ms 0.05 --settle-s 0.15 --discard-frames 3 `
  --out data\debug\grid1920_recalibration_20261203
```

plan-only 预检 exit 0（3 个 waypoint）；实际执行 exit 3（首路径点 `waypoint_blocked` 中止）。

## 1. 验收裁定（三栏）

| 项 | 裁定 | 量化证据 | 能否改进 |
|---|---|---|---|
| **闭环执行协议** | **通过**：dwell / 轮次 / purpose / 开关机纪律全部按约定落地 | 15 条 `records.jsonl`：`session_started → stage → waypoint_started → 3×(phase+frame) → 3×duplicate_candidate → waypoint_blocked`。`phase` 全部 `dwell_s=0.2`、`dwell_clamped=false`；`purpose` 为 2×`candidate` + 1×`rollback`；路径点 0 仅两轮即因重复候选中止，远低于 8 轮上限；`release.json` `bench_closed=true`、`released=true`、`held_s=21.447`，面板保留最后一帧不回零 | 无需改进；协议层已满足 |
| **逐次写入—采集对应** | **通过**：每次 SLM 写入均有唯一 CCD 帧落盘，无饱和 | 3 组 `phase`/`frame`，`frame_id` 1/2/3 各自对应 `phase_id` slot-88 / slot-31 / slot-71；帧 1944×2592 uint8，peak 133/100/114，`saturated_pixels=0`；相位 1920×1920 float64 finite | 无需改进；如需提高统计力可每相位多帧，但属协议扩展，非本次缺陷 |
| **模型—闭环契合度** | **未通过**：首路径点即在候选重复处中止，且窗口对比度物理不足 | 第 1 轮 `correlation=0.8326`、`relative_l2=0.5847`、`cv_prediction=0.7359` vs `cv_target=1.6813`；第 2 轮 corr 0.7586 / rel 0.6256，进一步劣化；3 次 `duplicate_candidate` 的相位 sha256 `7cd34b77…` 与第 1 轮一致（max\|Δ\|=3.46e-05 rad）；`waypoint_blocked.reason` 同时给出「目标对比度在当前窗口内物理不可达」 | **能**：`delivery1920` 的 12 探针 validation corr 仅 0.7665 / rel_l2 0.6447（门禁 corr≥0.90 / rel≤0.50），且 CV 比随频率族系统性分裂（zernike 1.14 / smooth 0.89 / bandlimited 0.44）。根因与离线修正见 `report/beam-shaping/logs/archive/bandlimited_collapse_analysis.md` §4–§7；本轮已据此落地低频对比度结构自由度并离线重拟合（`report/shape_trials/lowfreq_structure_refit_20261203.md`） |
| **异常保留行为** | **通过**：中止时保留最后相位，未自动回零、未自动跳过、未动激光 | `waypoint_blocked` 后无后续 `phase` 记录；`release.json.note`：「面板保留最后一帧，不回零，不改激光状态」；`purpose` 区分 `candidate`/`rollback` 且在中止前正确写入 rollback | 无需改进 |

## 2. 结论

Step C 的**执行协议与设备纪律验收通过**，但**模型一致性门禁未通过**：闭环在首路径点第 2 轮即因候选相位重复而 `waypoint_blocked`，窗口对比度物理不可达（实测 cv 0.73 vs 目标 1.68）。阻塞点在模型侧而非脚本侧；按 `report/beam-shaping/logs/archive/bandlimited_collapse_analysis.md` 的归因，已转离线落地低频-only 对比度结构自由度并重拟合，门禁复验见配套报告。

> 注：本报告为离线复盘（报告撰写时未占用设备），设备占用仅指上述已完成的实测会话。
