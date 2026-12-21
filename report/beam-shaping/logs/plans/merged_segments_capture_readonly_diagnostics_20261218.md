# 只读诊断候选清单（待裁定，未执行）

> **状态**：只列候选与理由，**一项都没有执行**。需要用户逐项裁定后才动作。
> **产出背景**：2026-12-18 无人值守前预演复跑发现两处阻断真实采集的缺项（段 2 相位盘缺失、门控段 G1/G4 无当日证据）。以下诊断均为只读，不打开设备、不改磁盘内容。

## A. 段 2 四块冻结相位盘不存在

> **后续（2026-12-18，同日）**：本节的「期望路径」只反映登记当时写下的路径，其中 `transfer` 两盘登记的关键路径有误；按经验证存在的路径修正登记、并逐盘按 SHA-256 确认身份的结论见 [merged_segments_capture_plate_registration_correction_20261218.md](merged_segments_capture_plate_registration_correction_20261218.md)。本节以下内容保持原样，不改写。

**现象**：`merged_segments_capture_20261217.py --dry-run` 的 `zero_order_plates_ok=False`，四块全部 `exists: false`：

| 盘 | 期望路径 |
|---|---|
| star_net_tto | `data/debug/target_phase_net_machine_20261214/comparison_v4/network_plates_v4/star/net_tto_gray993.npy` |
| cross_net_tto | `data/debug/target_phase_net_machine_20261214/comparison_v4/network_plates_v4/cross/net_tto_gray993.npy` |
| star_transfer | `data/debug/target_phase_tool_20261211/phases/star_transfer_gray993.npy` |
| cross_transfer | `data/debug/target_phase_tool_20261211/phases/cross_transfer_gray993.npy` |

**候选诊断（只读）**：
1. 全库按文件名搜 `*_gray993.npy`，确认这些相位盘是否被移动到别的目录（例如报告目录下的 `assets/`、或被 `.gitignore` 之外的备份位置）。
2. 若找到同名文件，比对 SHA-256 是否与预注册冻结值一致，区分「文件搬家」与「内容变更」。
3. 若确实不存在：查这些文件最初由哪次运行生成（报告里记录过生成命令），判断能否离线重算，还是必须重新上机。
4. 只读核对：上述 `data/debug` 目录是否因之前的清理或 worktree 切换而丢失。

**为何不直接做**：涉及「补齐/重算冻结相位盘」，属改动实验输入，必须先由用户裁定是否允许重算，以及重算后是否需要重新登记 SHA。

## B. 光瞳门控段缺当日 G1/G4 证据

**现象**：`pupil_gate_capture_20261211.py` 预演 `RC=2`，G2、G4 为 FAIL（G2 因无当日重测数据只读判失败，G4 因未提供参考质心漂移）。合并编排侧同样要求这两项。

**候选诊断（只读）**：
1. 在 `data/` 下检索历史 `optical_path_record.json`，确认最近一次六步标定的日期与内容，判断是否只是「当日」这一时间条件不满足（不可复用），而非格式问题。
2. 检索历史参考质心漂移实测记录，确认既往漂移量级，用于评估现场重测的预期。
3. 检查 G2 的只读判定路径：段脚本在无当日数据时判 FAIL 是否符合预注册原文（预注册要求「采集当日重新测量，偏差 > 2 px 则重测并重算」）。

**为何不直接做**：G1/G4 只能现场产生，任何「用旧文件顶替」都违反预注册；这里只做只读核对，避免误判成脚本缺陷。

## C. 段脚本与编排层的曝光口径是否会引起现场误读

**现象**：段脚本预演打印 `段内曝光 0.1 ms（本段平场定档 TARGET_WINDOW）`，编排层 `exposure_ms=null`。

**候选诊断（只读）**：核对段脚本在无平场读数时用的回退值是否被写进 manifest 的 `exposure.selection`，确认标记为 `UNRESOLVED`（预演已见 `{"verdict": "UNRESOLVED", "reason": "未提供本段平场读数，曝光档未确定"}`），与 runbook 说明一致，无需改代码。

**裁定建议**：无需动作，仅留档。

## D. 日志与目录卫生

**候选诊断（只读）**：
1. 统计 `data/debug/merged_segments_capture/` 下的预演目录数量与体积，评估是否需要归档（不删除）。
2. 检查是否有历史误发的 `--live` 目录残留（存在 `device_release.json` 的目录），只读清点，判断是否需要写说明。

**为何不直接做**：删除/移动实验目录属不可逆操作，须用户裁定。

## 汇总：需要用户裁定的问项

| 编号 | 问项 | 我的建议 |
|---|---|---|
| A | 是否允许只读全库搜这四块相位盘并比对哈希 | 建议允许，纯只读 |
| A-2 | 若确实缺失，是否允许离线重算后重新登记 SHA | 需用户明确同意，并决定是否改写预注册登记 |
| B | 是否允许只读检索历史 G1/G4 记录 | 建议允许 |
| C | 曝光口径是否仅留档 | 建议仅留档，不改代码 |
| D | 是否清理预演目录 | 建议只归档不删除，且不在此轮做 |
