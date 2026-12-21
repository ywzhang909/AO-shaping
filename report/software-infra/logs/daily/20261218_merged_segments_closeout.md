# 2026-12-18 合并采集收口状态记录

- 收口时点：2026-12-18，路线 B 离线交付物结束，合并采集进入待命等台架时间窗。
- 本车道最新提交：`207e6f0b`（离线自检与文档）；四块盘补回记录：`13dd0a8`。
- 全程未打开 SLM/CCD/激光，未取 `bench.lock`，未 `--live`，未写 `data/`。

## 1. 离线一键自检

命令：`--onsite-check`，退出码 0，`devices_opened=false`、`bench_lock_taken=false`，`failed=[]`。

| 检查项 | 结果 | 摘要 |
|---|---|---|
| `zero_order_plates` | PASS | star_net_tto `5d05f17a…`；cross_net_tto `80de9474…`；star_transfer `2e31e7ac…`；cross_transfer `25ffe48b…`，与预注册 §1.3 逐位一致 |
| `geometry_source_sha256` | PASS | 实际 `96f1997817cb…27941b` = 期望 |
| `geometry_structure` | PASS | 中心 `(1200.0, 825.0)`，Rx `240.0`，Ry `225.0` |
| `preflight_evidence` | SKIP | 未给 `--preflight-json`，现场生成后重跑 |
| `excluded_list` | PASS | 执行形状 `star`/`cross`；`annular` 登记排除；段 1 登记 `s1_pupil_knife_recheck` |
| `segment_spacing` | PASS | 间隔下限 200 s，等待上限 900 s，段后延迟 0 s，段超时 21600 s |

## 2. 合并编排预演

命令：`--dry-run --out-root <临时目录>`，退出码 0。

- `mode = dry-run`，`zero_order_plates_ok = true`，四块盘 `exists/ok = true` 且 `actual_sha256 = expected_sha256`。
- 几何：`sha256 = 96f1997817cb…27941b`，中心 `(1200.0, 825.0)`，Rx `240.0`，Ry `225.0`，来源为 2026-12-16 两轴扫描实测。
- `excluded`：`s1_pupil_knife_recheck`，理由为 #267 唯一一次冻结重采已于 2026-12-16 结案 `DESIGN_GATE_FAILED_V3`，本轮不重采。
- 段序与曝光：段 1 `s2_zero_order_pair` 1.2 ms（冻结）；段 2 `s3_pupil_gate_capture` `exposure_ms=null` + `from_segment_flats`；段 3 `s5_tilt_defocus_recapture` 0.03 ms（冻结）。

## 3. 工作树残留

本车道路径（`scripts/slm/merged_segments_capture_20261217.py`、`scripts/slm/pupil_gate_capture_20261211.py`、`tests/test_merged_segments_*`、`tests/test_pupil_gate_g1_date_20261218.py`、`docs/dev/plans/merged_segments_*`、`docs/logs/software-infra/20261218_*`）`git status --short` 无输出，`git diff HEAD` 为空：无残留。

## 4. 段 1 / 段 2 / 段 3 待补项与提供者（现场清单第 0–13 条为执行顺序）

| 段 | 现在缺什么 | 由谁提供 | 预计耗时 |
|---|---|---|---|
| 段 1 零级抑制同曝光配对 | 人工门确认（刀片/遮挡就位、激光功率同档、CCD 无杂光）；输出目录为空；1.2 ms 曝光读回；饱和像素 = 0 | 操作员现场确认 + 段脚本自动 | 人工门约 5 min，采集按脚本 `capture.log` 计时 |
| 段 2 光瞳门控采集 | 当日 `optical_path_record.json`（`date` = 当日）；当日光瞳重测四键（偏差 ≤ 2 px）；暗场 ≥ 20 帧；参考漂移 ≤ 1.0 px；每形状前后 1 帧平场；平场阶梯 0.05/0.1/0.2/0.5/1.0 ms 读数（须覆盖到饱和）；自检证据写入并清 `template` | 六步标定与光瞳重测由操作员在台架完成；平场/暗场/漂移由段脚本采集；自检证据由脚本写入 | 六步标定 + G2 重测约 40–60 min，暗场 20 帧与五档平场约 10 min |
| 段 3 倾斜/离焦补采 | 冻结 0.03 ms 曝光读回；饱和像素 = 0；13 相位 × 5 帧回文序列跑完 | 段脚本自动 | 按脚本 `capture.log` 计时 |

段间硬约束：SLM 打开间隔 ≥ 200 s；人工门超时 600 s/段；段超时 21600 s/段。任一守卫失败、饱和非 0、人工门超时或子进程非零退出即整轮停止并释放设备。

## 5. 状态

待命：等用户给台架时间窗。收口后不派生新的离线工作、不接 GUI、不另补门控段定档模拟。

## 6. 段 2 四块冻结相位盘登记路径修正（2026-12-18 追加）

- 修正记录：[merged_segments_capture_plate_registration_correction_20261218.md](../../../beam-shaping/logs/plans/merged_segments_capture_plate_registration_correction_20261218.md)。
- 只改登记（登记指向哪条路径、按什么方式核对），冻结 SHA-256 与任何 `.npy` 内容未动，未重算、未重跑生成脚本。
- 四盘身份：`star_net_tto` / `cross_net_tto` 磁盘灰度码盘直比一致；`star_transfer` / `cross_transfer` 的灰度码盘已不在磁盘，按冻结量化作用在 `target_phase_offzero_20261211/phases/{star,cross}_transfer_phase_rad.npy`（该批次生成命令的输入盘）上重建，字节与冻结值逐位一致。待定项：无。
- 校验：`py_compile` 退出码 0；`ruff check` 退出码 0；定向 pytest `53 passed in 4.91s`，退出码 0；`--onsite-check` 退出码 0，`zero_order_plates` 显示 `disk` / `from_source`。
- 设备：未打开 SLM/CCD/激光，未取 `bench.lock`，未 `--live`，未写 `data/`。
