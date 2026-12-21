# 面板双读门禁假阴性判定报告（2026-12-04）

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **数据/关联脚本**: [`scripts/slm/panel_state_dump_20261128.py`](../../../scripts/slm/panel_state_dump_20261128.py)
> **数据/关联脚本**: [`scripts/slm/restore_memory_mode_20261204.py`](../../../scripts/slm/restore_memory_mode_20261204.py)
> **运行环境**: 硬件；2026-12-04 仅 SLM #1（上电默认无内存槽显示 → 最小写恢复 memory 模式 + 两次只读验证），CCD 与激光全程未接触
> **说明**: 2026-12-04 面板双读门禁（P0）两次失败（exit_code=1，failed_reads=[identity.display_info, state.displayed_memory_number]）的假阴性判定：video_mode=0（非 DVI）且未写相位时无内存槽显示，SLM_Ctrl_ReadDS 返回 1 属无内存槽显示的正常特征；最小写切回 memory 模式后 displayed_memory_number 恢复 ok/0/3、addressing_fingerprint 逐位等于冻结基线。§7 记录用户裁决的模式感知判据修订、自检单测与门禁重跑结果；2026-12-05 门禁重跑因设备不可见（-10002）未进入双读，不构成判据结果。
<!-- provenance:end -->

日期：2026-12-04。性质：**硬件只读复核 + 最小写恢复 + 只读验证**；本报告为「唤醒诊断」的正式成文，用于向判据负责人（lead）与用户汇报双读门禁两次失败的真实根因。涉及设备：**仅 SLM #1**（`22030108` @1064 nm）；CCD 与激光全程未接触、未操作。

## 摘要

2026-12-04 下午，采集前只读复核门禁（面板双读门，P0）在同一天两次以 `exit_code=1` **fail-closed**（`20261204T131654Z`、`20261204T134224Z`），两次失败读数完全一致：`failed_reads = [identity.display_info, state.displayed_memory_number]`，其中 `displayed_memory_number` 读回的 `SLM_Ctrl_ReadDS` 返回错误码 `1`（`SLM_NG`）。与此同时，设备的 `addressing_fingerprint` 两次都**逐位等于**冻结基线 `c1a9af41…7152`，寻址表 1..128 全表可读，`ready_polls=1`。

为判定这是**真异常还是假阴性**，执行了「唤醒诊断」：对 SLM #1 做一次最小写（`display_data` 写平坦灰度 0，1200×1920 uint16，自动轮换到内存槽 3），随后按纪律空等 210 s，再跑只读验证 dump。结果：`displayed_memory_number` 由 `status=1`（NG）恢复为 `ok=true / status=0 / value=3`，`overall_status` 由 `error` 恢复为 `ok`，`addressing_fingerprint` 仍逐位等于基线，`ready_polls=1`、`slm_open/close_status=0`、`slm_released=true`、`bench_lock=released`、`residual_processes.count=0`。

**结论：该两次门禁失败为假阴性**——设备处于上电默认状态（`video_mode=0` 非 DVI、`current_grayscale=0`、**未写相位**），该状态下无内存槽显示，`SLM_Ctrl_ReadDS` 返回 `1` 属**无内存槽显示的正常特征而非故障**（见 §2 判据与出处；§7 明确 `video_mode=0` 不能唯一标识 set_grayscale 模式，判据按模式感知修订）。设备身份（指纹逐位）、寻址（1..128 全表）、就绪（`ready_polls=1`）全部正常。附注：断电重启会把设备恢复到该模式（`134224Z` 断电后仍 NG），故该失败**可复现**，且会在每次上电后的首次只读门禁中出现。

本报告第 1–6 节记录诊断证据；**本轮未修改任何判据、未重跑门禁、未采集**。判据如何处理（是否引入模式感知判定）由 lead 与用户裁决，裁决与修订结果见 §7。

## 1 背景与问题

采集前只读复核门禁（面板双读门，以下称 P0）的判据是：**两次读都 `overall_status=="ok"` 且 `addressing_fingerprint` 逐位等于冻结基线** `c1a9af4154973dea5b9d30bb7fea25b8d8e52344818e40bdf29ee0a644117152`（冻结基线见 `report/shape_trials/direction_amplitude_abba_20261201/panel_dump/20261203T112002Z/panel_state_dump.json`；该门存在的原因是 2026-12-02 曾出现两次彼此一致却都是坏面板态的 dump，故判据是「逐位等于基线」而非「两次一致」）。

2026-12-04 当天两次尝试均失败：

| 尝试 | 产物目录 | `exit_code` | `passed` | 两次读的 `failed_reads` |
|------|----------|-------------|----------|------------------------|
| 第 1 次（13:16Z） | `data/debug/panel_double_read_gate_20261204/20261204T131654Z/` | `1` | `false` | 两次读均 `[identity.display_info, state.displayed_memory_number]` |
| 第 2 次（13:42Z，断电重启后） | `data/debug/panel_double_read_gate_20261204/20261204T134224Z/` | `1` | `false` | 两次读均 `[identity.display_info, state.displayed_memory_number]` |

两次失败中 `addressing_fingerprint` 均逐位等于冻结基线，`detail = "readout 1 not ok"`。即：门禁失败**唯一**由 `displayed_memory_number` 读回 NG 引起（`identity.display_info` 为已知容忍项，不构成失败原因；见 §2）。这直接阻塞了后续 run7/E1 采集（`../../../docs/dev/pupil_b_retest_checklist_20261203.md`）。

> 注：另有 13:50Z 的一次门禁尝试（`data/debug/panel_double_read_gate_20261204/20261204T135023Z_after_powercycle/`）因在 USB 口更换期间启动、进程挂死在 SDK 中而被终止，**不计入 P0 结果**，不作为失败证据。

## 2 判据与出处

`displayed_memory_number` 的读回通过 `SLM_Ctrl_ReadDS` 完成。其错误码与「无内存槽显示时返回 1 属正常」的出处如下：

| 出处 | 内容 |
|------|------|
| `src/ao_shaping/drivers/slm/santec/_slm_win.py:43-44` | `SLM_OK = 0`、`SLM_NG = 1`（SDK 绑定层常量） |
| `src/ao_shaping/drivers/slm/santec/constants.py:37-38` | `SLMErrorCode.SLM_OK = 0`、`SLMErrorCode.SLM_NG = 1`（同值） |
| `src/ao_shaping/drivers/slm/santec/driver.py:1192-1199` | `get_displayed_memory_number()`：调 `SLM_Ctrl_ReadDS`，`ret != SLM_OK` 时抛 `SantecError(code=ret)` |
| `src/ao_shaping/drivers/slm/AGENTS.md:104` | **`get_displayed_memory_number` 报错码 1 正常**：set_grayscale 模式无内存槽显示，`SLM_Ctrl_ReadDS` 返回 1 是合理行为，非故障 |
| `src/ao_shaping/drivers/slm/santec/driver.py:176-181` | `read_current_slot()`：`set_grayscale` 模式下无内存槽显示，`SLM_Ctrl_ReadDS` 返回错误码 1 是正常行为，此处一并吞掉返回 `None` 由调用方回退 |

> 注：上表出处描述的是 **set_grayscale 模式**；但 `video_mode=0` 并不能唯一标识该模式（冻结基线也是 `video_mode=0` 却因 dump 前写过相位而 `ReadDS=26`）。因此本报告与 §7 只把 `video_mode=0` 当作 **ReadDS 不具诊断力的适用范围**，不当作「设备处于 set_grayscale 模式」的证据。

补充说明：`addressing_fingerprint` 是 `panel_state_dump_20261128.py` 用 `addressing_fingerprint_fields()`（剔除会随实验必然波动的字段）计算出的 sha256；其中**不含** `displayed_memory_number`，因此 `displayed_memory_number` 的 NG 不会改变指纹——这与「指纹逐位等于基线」和「`displayed_memory_number` NG」可同时成立一致。

## 3 证据表

`video_mode` / `current_grayscale` / `displayed_memory_number` 的原始 `ok/status/value` 取自各 dump 的 `state` 块；`addressing_fingerprint` 为顶层字段；`overall_status` 为顶层字段。

| 证据项 | 路径（数据目录/JSON） | `video_mode` | `current_grayscale` | `displayed_memory_number` | `addressing_fingerprint` | `overall_status` |
|--------|----------------------|--------------|---------------------|---------------------------|--------------------------|------------------|
| 冻结基线（12-03） | `report/shape_trials/direction_amplitude_abba_20261201/panel_dump/20261203T112002Z/panel_state_dump.json` | `ok/0/0` | `ok/0/0` | `ok/0/26` | `c1a9af41…7152` | `ok` |
| 重启后只读 dump（14:20Z） | `data/debug/panel_raw_after_restart_20261204T142000Z/20261204T142001Z/panel_state_dump.json` | `ok/0/0` | `ok/0/0` | `ok=false/status=1/value=null` | `c1a9af41…7152` | `error` |
| 唤醒写（最小写，14:51Z） | `data/debug/slm_wakeup_20261204/restore_memory_mode_20261204T145139Z.json` | （写探针 JSON，见 §4.4） | （同上） | `readds_after=3`，`readds_error=null` | （未含指纹；非 dump） | （非 dump） |
| 唤醒后验证 dump（14:59Z） | `data/debug/panel_raw_after_wakeup_20261204T145139Z/20261204T145914Z/panel_state_dump.json` | `ok/0/0` | `ok/0/0` | `ok/0/3` | `c1a9af41…7152` | `ok` |

指纹字段级核验：用脚本对三份 dump（冻结基线、重启后、唤醒后）的 `addressing_fingerprint_fields` 做逐字段比对，结果 `diff_vs_baseline=NONE`（三份**逐字段相同**，含 `table_range.start=1/stop=128` 与 `tables` 1..128 共 128 项）；比对脚本退出码 `PY_EXIT=0`。

## 4 逐项操作记录

本节按时间顺序给出每次操作的**完整命令、退出码、关键输出片段与设备释放证据**。所有命令在仓库根 `D:\Projects\TIFO\AO-shaping` 下执行；`.venv` 为项目虚拟环境。

### 4.1 门禁第 1 次（产物 `20261204T131654Z`）

**完整命令**（`--out` 指向该产物目录；`gap_s=5.0` 为脚本默认值，已在 JSON 中记录）

```powershell
.\.venv\Scripts\python.exe -u -X utf8 scripts/slm/panel_double_read_gate_20261204.py --execute --slm-number 1 --max-table 128 --wait-until-idle 120 --out data/debug/panel_double_read_gate_20261204/20261204T131654Z
```

**退出码**：`GATE_EXIT=1`。

**关键输出片段**（`panel_gate.json`）：

```json
{
  "schema": "panel-double-read-gate/1",
  "generated_at_utc": "2026-12-04T13:18:35.544624+00:00",
  "baseline_addressing_fingerprint": "c1a9af41...7152",
  "readout_1": { "overall_status": "error",
                 "addressing_fingerprint": "c1a9af41...7152",
                 "failed_reads": ["identity.display_info", "state.displayed_memory_number"],
                 "elapsed_s": 8.515 },
  "readout_2": { "overall_status": "error",
                 "addressing_fingerprint": "c1a9af41...7152",
                 "failed_reads": ["identity.display_info", "state.displayed_memory_number"],
                 "elapsed_s": 8.492 },
  "gap_s": 5.0, "passed": false, "detail": "readout 1 not ok", "exit_code": 1,
  "release": { "read_only": true, "slm_open_status": 0, "device_unreachable": false,
               "ready_polls": 1, "slm_close_status": 0, "slm_released": true },
  "bench_lock": { "acquired": true, "wait_s": 120.0, "released": true }
}
```

**设备释放证据**：`slm_open_status=0`、`slm_close_status=0`、`slm_released=true`、`bench_lock.released=true`；`ready_polls=1`；`device_unreachable=false`。CCD/激光未接触。

### 4.2 门禁第 2 次（产物 `20261204T134224Z`，断电重启后）

**完整命令**：

```powershell
.\.venv\Scripts\python.exe -u -X utf8 scripts/slm/panel_double_read_gate_20261204.py --execute --slm-number 1 --max-table 128 --wait-until-idle 120 --out data/debug/panel_double_read_gate_20261204/20261204T134224Z
```

**退出码**：`GATE_EXIT=1`。

**关键输出片段**（`panel_gate.json`）：与 §4.1 同型；`generated_at_utc="2026-12-04T13:42:48.533155+00:00"`，`readout_1.elapsed_s=8.479`、`readout_2.elapsed_s=8.425`，`failed_reads` 均为 `[identity.display_info, state.displayed_memory_number]`，`passed=false`、`detail="readout 1 not ok"`、`exit_code=1`；`release.slm_open_status=0`、`slm_close_status=0`、`slm_released=true`、`ready_polls=1`、`bench_lock.released=true`。CCD/激光未接触。

> 该次在物理断电重启后执行，失败模式与断电前完全一致——证明失败**不是**由断电前状态残留引起，而是上电默认状态本身。

### 4.3 重启后只读 dump（`20261204T142000Z`，唤醒前基线）

**完整命令**：

```powershell
.\.venv\Scripts\python.exe -u -X utf8 scripts/slm/panel_state_dump_20261128.py --execute --slm-number 1 --max-table 128 --wait-until-idle 120 --out data/debug/panel_raw_after_restart_20261204T142000Z
```

**退出码**：`DUMP_EXIT=1`（仅两处核心读失败，见下）。

**关键输出片段**：

```text
[panel-dump] SLM_Ctrl_Open(1) -> 0
[panel-dump] SLM_Ctrl_Close -> 0; slm_released=True
[panel-dump] residual_processes=0
```

**关键 JSON 字段**（`.../20261204T142001Z/panel_state_dump.json`）：`video_mode ok/0/0`、`current_grayscale ok/0/0`、`displayed_memory_number ok=false/status=1/value=null`、`addressing_fingerprint=c1a9af41…7152`（逐位等于基线）、`addressing_fingerprint_fields` 逐字段与基线相同、`overall_status=error`、`failed_reads=[identity.display_info, state.displayed_memory_number]`、`core={ok:false, identity_core_read:[product_name,version,product_serial_drive,product_serial_option], state_core_read:{video_mode:true,current_grayscale:true,displayed_memory_number:false}, addressing_complete:true}`、`release={bench_lock:"released", read_only:true, slm_open_status:0, ready_polls:1, slm_close_status:0, slm_released:true, residual_processes:{count:0}, elapsed_s:15.945}`。

### 4.4 唤醒写（最小写，切回 memory 模式）

**完整命令**：

```powershell
.\.venv\Scripts\python.exe -u -X utf8 scripts/slm/restore_memory_mode_20261204.py --out data/debug/slm_wakeup_20261204 --settle-s 210
```

**退出码**：`PROBE_EXIT=0`。

**写入参数**：

| 项 | 值 |
|----|----|
| 脚本（一次性唤醒探针，门禁通过） | `scripts/slm/restore_memory_mode_20261204.py`（ruff `All checks passed!`、首 3 字节 `35 33 47`（`#!`，无 BOM）、AST 解析 OK） |
| 写 API | `Santec.display_data`（内部 `WriteMI`+`WriteDS`） |
| 灰度数组 | `np.full((1200,1920), 0, dtype=np.uint16)`，`flat_shape=[1200,1920]`，`flat_dtype="uint16"` |
| 目标内存槽 | `memory_number=None`（自动轮换），实际 `displayed_slot=3` |
| 构造参数 | `Santec(slm_number=1, wavelength=1064, video_mode=0)`（memory 模式；**严禁**走 `set_grayscale`/`create_phase_from_array` 路径） |

**关键输出片段**：

```text
[restore-memory-mode] opening SLM #1 (memory mode)...
...成功打开SLM #1
...SLM #1 driveboardID: 22030108
[restore-memory-mode] drive board entry ok
[restore-memory-mode] writing flat gray 0 (1200, 1920) uint16 via display_data
[restore-memory-mode] displayed slot=3; reading back ReadDS
[restore-memory-mode] readds_after=3 error=None
[restore-memory-mode] SLM #1 closed
```

**关键 JSON 字段**（`data/debug/slm_wakeup_20261204/restore_memory_mode_20261204T145139Z.json`）：`schema="restore-memory-mode/1"`、`open_status=0`、`drive_board_entry=22030108`、`displayed_slot=3`、`readds_after=3`、`readds_error=null`、`close_status=0`、`lock_released=true`、`error=null`、`flat_shape=[1200,1920]`、`flat_dtype="uint16"`、`write_api="Santec.display_data"`。

**设备释放证据**：`open_status=0`、`close_status=0`、`lock_released=true`；仅 SLM #1；CCD/激光未接触。

### 4.5 唤醒后验证 dump（`20261204T145139Z`，空等 210 s 后）

**完整命令**（先 `Start-Sleep 210`；空窗 `GAP_START_UTC=2026-12-04T14:55:32Z → GAP_END_UTC=2026-12-04T14:59:02Z`）：

```powershell
.\.venv\Scripts\python.exe -u -X utf8 scripts/slm/panel_state_dump_20261128.py --execute --slm-number 1 --max-table 128 --wait-until-idle 120 --out data/debug/panel_raw_after_wakeup_20261204T145139Z
```

**退出码**：`DUMP_EXIT=0`（此前同类 dump 为 `1`）。

**关键输出片段**：

```text
[panel-dump] slm_number=1 bench_lock=acquired wait_until_idle=120.0
[panel-dump] SLM_Ctrl_Open(1) -> 0
[panel-dump] SLM_Ctrl_Close -> 0; slm_released=True
[panel-dump] residual_processes=0
[panel-dump] 产物: data\debug\panel_raw_after_wakeup_20261204T145139Z\20261204T145914Z
```

**关键 JSON 字段**（`.../20261204T145914Z/panel_state_dump.json`）：`overall_status=ok`、`core.ok=true`、`video_mode ok/0/0`、`current_grayscale ok/0/0`、`displayed_memory_number ok/0/3`、`addressing_fingerprint=c1a9af41…7152`、`addressing_fingerprint_fields` 逐字段与基线相同、`failed_reads=[identity.display_info]`（仅已知容忍项）、`release={bench_lock:"released", read_only:true, slm_open_status:0, ready_polls:1, slm_close_status:0, slm_released:true, residual_processes:{count:0}, elapsed_s:15.993}`。

**设备释放证据**：`slm_open_status=0`、`slm_close_status=0`、`slm_released=true`、`bench_lock="released"`、`residual_processes.count=0`；仅 SLM #1；CCD/激光未接触。

### 4.6 结束状态外部清洁检查

| 检查项 | 值 | 时间 |
|--------|----|------|
| `SLMFUNC_HOLDERS`（持有 SLMFunc.dll 的进程数） | `0` | `2026-12-04T15:00:24Z` |
| `LOCK_FILE_EXISTS`（`%TEMP%\ao_shaping\device_mutex\bench.lock`） | `False` | 同上 |
| `DEVICE_SCRIPT_COUNT`（残留设备脚本进程） | `0` | 同上 |

## 5 结论

两次 P0 门禁失败是**假阴性**：

1. **根因**：设备处于上电默认状态（`video_mode=0` 非 DVI、`current_grayscale=0`、**未写相位**）。该状态下无内存槽显示，`SLM_Ctrl_ReadDS` 返回 `1`（`SLM_NG`）是**无内存槽显示的正常特征**（出处见 §2），被门禁当作「`displayed_memory_number` 读失败」而 fail-closed。§7 明确：`video_mode=0` 只是 ReadDS 不具诊断力的适用范围，**不是** set_grayscale 模式的证据。
2. **设备本身无异常**：
   - 身份：`addressing_fingerprint` 在失败门禁、重启后 dump、唤醒后 dump 中均**逐位等于**冻结基线 `c1a9af41…7152`；`addressing_fingerprint_fields` 三份**逐字段相同**；驱动板身份 `driveboardID=22030108`。
   - 寻址：寻址表 `table_range 1..128` 全表可读，`addressing_complete=true`。
   - 就绪：`ready_polls=1`（每次 open 后即就绪）。
3. **唤醒恢复成立**：最小写（`display_data` flat gray 0 → 自动轮换槽 3）后，`displayed_memory_number` 由 `status=1` 恢复为 `ok/0/3`，`overall_status` 恢复为 `ok`。证明「唤醒前 NG → 唤醒后 ok」。
4. **可复现性**：断电重启会把设备恢复到「无内存槽显示」状态（`video_mode=0`、未写相位）；`134224Z`（断电重启后）失败模式与 `131654Z`（断电前）完全一致。因此该失败**每次上电后都会出现**，直到有写操作把设备切回 memory 模式。

**判读边界**：`displayed_memory_number` 现为**槽 3**，而冻结基线（12-03）为槽 26。P0 判据只要求 `overall_status=="ok"` + 指纹逐位匹配，**不绑定具体槽值**，故不影响判据；但若后续按槽号对比，3≠26 是正常现象（`display_data` 内部自动轮换槽位）。

## 6 局限与未做事项

- **`identity.display_info` 仍未解析**：三份 dump 的 `failed_reads` 均含 `identity.display_info`（`ValueError: display number not resolved`）。它是既有的**非核心容忍项**（不构成 `core.ok=false`，`overall_status` 仍为 `ok`），疑为 USB 口 / 显示拓扑副作用；本报告未扩大、未收紧该容忍。
- **本轮（诊断阶段）未修改任何判据**：未改 `scripts/slm/panel_double_read_gate_20261204.py`、未改任何阈值/指纹比对/身份核心/寻址完整性/就绪判定、未改 run7/E1 的 β/cosine/SNR/drift 判据；未重跑 P0 门禁；未采集。（判据修订在用户裁决后落地，见 §7。）
- **判据修订已裁决并落地**：按用户 2026-12-05 裁决引入模式感知（ReadDS 在 `video_mode=0` 且 `current_grayscale` 可读时不具诊断力），判据修订、自检单测与门禁重跑结果见 §7。
- **13:50Z 尝试不作数**：因 USB 口更换期间启动、挂死在 SDK 中被终止，非 P0 结果（见 §1）。
- **共享工作树**：所有产物与代码改动暂未提交（仓库根存在大量非本次工作的未提交改动）；未执行 `git add -A` / `git checkout -- .`。

## 7 用户裁决与判据修订

### 7.1 裁决与判读口径（2026-12-05）

用户裁决门禁改为**模式感知**；lead 技术校正补充：`video_mode` 来自 `SLM_Ctrl_ReadVI`（0=内存模式、1=DVI），与 set_grayscale 是不同概念；`video_mode=0` 并不能唯一标识 set_grayscale 模式（冻结基线也是 `video_mode=0`，却因 dump 前写过相位而 `ReadDS=26`）。据此确立的判读口径：

- `SLM_Ctrl_ReadDS` 的返回值只说明「当前是否存在内存槽显示」；`video_mode=0`（非 DVI）且 `current_grayscale` 可读时，ReadDS 的 ok/NG **对面板健康不具诊断力**：原始 ok/status/value 一律记录，NG **不计核心失败**。
- `video_mode` 读取失败、`video_mode!=0`、或 ReadDS 之外任一核心项（身份核心 / 寻址完整性 / 就绪）失败 ⇒ 该次读判失败（fail-closed），ReadDS 的 NG 按 `fatal` 语义记录。
- 设备健康证据仍由**寻址指纹逐位等于冻结基线 + 身份核心 + 寻址全表 + 就绪**承载；本修订**不新增**设备健康证据，也不改动任何数字阈值、冻结基线、指纹/身份/寻址/就绪判定。
- 依据：`src/ao_shaping/drivers/slm/santec/driver.py:176-181`、`src/ao_shaping/drivers/slm/AGENTS.md:104`。

### 7.2 门禁脚本修订

门禁脚本按上述口径修订：每次读新增审计字段 `readds_mode`（`video_mode_0`/`dvi`/`unknown`）、`readds_semantics`（`ok`/`non_informative_video_mode_0`/`fatal`）、`readds_tolerance_scope`、`readds_evidence` 与原始 `state`（video_mode / current_grayscale / displayed_memory_number）；核心判定改为模式感知后的 `core_ok`；顶层新增 `policy` 策略块；docstring 用中立表述，未写「video_mode=0 即 set_grayscale」。

### 7.3 自检单测

测试文件新增 5 个用例：video_mode=0 且 ReadDS NG → 通过；video_mode!=0 且 ReadDS NG → 失败；video_mode 读不到且 ReadDS NG → 失败；current_grayscale 读不到且 ReadDS NG → 失败；身份核心缺项 → 失败（指纹不等、寻址不完整由既有用例覆盖）。命令与结果：

```text
uv run pytest tests/ao_shaping/scripts/test_panel_double_read_gate_20261204.py -q
→ 28 passed, 0 failed, exit 0
```

### 7.4 门禁重跑（设备不可见，不构成判据结果）

门禁重跑命令与产物：

```text
uv run python scripts/slm/panel_double_read_gate_20261204.py --execute --out data/debug/panel_double_read_gate_20261204/20261205T014849Z
→ exit 2
产物: data/debug/panel_double_read_gate_20261204/20261205T014849Z/panel_gate.json
```

判读：`slm_open_status=-10002`（未找到 USB 设备）、`device_unreachable=true`、`bench_lock={acquired:true, released:true}`、`slm_released=false`、**未进入双读**（两次读字段为空，无 ReadDS/指纹/寻址读数）。lead 独立核验：Windows 侧 FT601/VID_0403 设备列表为空、SLMFunc 持有进程 0 —— SLM #1 控制器当前未枚举到，属**设备不可见**，**不构成门禁通过/失败判据结果**；待设备恢复后需重跑门禁，才能给出有效判读。

### 7.5 边界与后续

- 本修订不把 `video_mode=0` 当作 set_grayscale 的证据；设备健康与否仍由指纹/身份/寻址/就绪承载。
- 设备不可见期间不重试 open、不启动后续采集；待 lead 确认设备恢复后重跑门禁，通过后再另行下达采集。
- 本轮改动未提交；仅对上述改动路径做 path-specific `git add`（若执行），禁止 `git add -A`/`git commit`。
