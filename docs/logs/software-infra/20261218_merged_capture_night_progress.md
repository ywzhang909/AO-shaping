# 进度记录（无人值守夜间）

## 台架当前状态

- 用户报告：设备与激光在线，操作员离场约 6 小时。
- 本会话未打开任何设备、未取 `bench.lock`、未执行任何真实采集段，仅做了离线预演与只读校验。
- 真实采集仍处未放行状态。人工门、当日标定证据与几何/漂移实测均未就位，脚本会按失败即停拒绝开窗。

## 本轮（夜间）已完成

| 项 | 结果 |
|---|---|
| 全链路预演复跑 | 见 `merged_segments_capture_unattended_runbook_20261218.md` 与下节退出码 |
| 无人值守运行说明书 | `docs/dev/plans/merged_segments_capture_unattended_runbook_20261218.md` |
| 只读诊断候选清单 | `docs/dev/plans/merged_segments_capture_readonly_diagnostics_20261218.md`（未执行任何一项） |
| 进度记录 | 本文件 |

## 预演退出码与摘要

| 检查 | 退出码 | 摘要 |
|---|---|---|
| `py_compile` 三文件 | 0 | 无语法错误 |
| `ruff check` 三文件 | 0 | `All checks passed!` |
| `pytest tests/test_merged_segments_capture_20261217.py` | 0 | `29 passed` |
| 段 2 `--self-test` | 0 | `n_checks=31`，全部 `true` |
| 段 2 预演 `--out <tmp>` | 2 | 门禁 G2 / G4 FAIL，G1 / G3 / G5 PASS；manifest 曝光 `UNRESOLVED`（未提供平场读数）；退出码 2 属预期 |
| 合并编排 `--dry-run` | 0 | 几何 1200.0/825.0、Rx 240、Ry 225，来源窗口③（SHA `96f19978…`）；段 2 `exposure_ms=null` / `from_segment_flats`；段间下限 200 s；四块相位盘 `zero_order_plates_ok=False` |
| `--emit-preflight-template` | 0 | 写出 `template=true` 模板 |

## 两处阻断真实采集的缺项

1. 段 2 四块冻结相位盘在当前工作树内不存在（`exists: false`），预演已报警。真实采集前必须解决。
2. 光瞳门控段缺当日 `optical_path_record.json`（G1）与参考质心漂移实测（G4），只能现场产生。

两项的只读排查方案已列入诊断清单，等用户裁定。

## 用户醒来后要做的

1. 读本文件与无人值守说明书，确认夜间没有任何 `--live` 目录、没有残留锁。
2. 裁定诊断清单 A（相位盘缺失排查与是否允许重算）、B（G1/G4 只读核对）。
3. 决定到场时间；到场后按 `merged_segments_capture_onsite_checklist_20261218.md` 逐项执行。
4. 明确放行后，才可由编排脚本发起真实采集。
