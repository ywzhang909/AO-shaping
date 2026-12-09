# 大恒首帧 5 s 超时：只读上机探针 P0–P4（2026-12-08）

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/daheng_probe_p0p4_20261208.py`](../../../scripts/slm/daheng_probe_p0p4_20261208.py)
> **复现命令**: `python scripts/slm/daheng_probe_p0p4_20261208.py`
> **运行环境**: 硬件：占用 CCD 相机 A（SN 哈希 915a2a0e）只读 CONTROL 通道；不开 SLM、不开激光、不写任何 GenICam 特征
> **说明**: 大恒首帧 5 s 超时事件的 P0–P4 只读上机探针（冻结规格见 report/shape_trials/daheng_first_frame_timeout_20261208T1117Z/ §5）。P0 通过（bench.lock 不存在、按 SN 唯一取得设备锁）；P1 两台相机在线且身份与期望一致（A 915a2a0e / B d52cbca7），无第三台；P2 只读快照 TriggerMode=0(Off)、TriggerSource=Software、StreamBufferHandlingMode=OldestFirst、ROI 2592×1944、payload 5,038,848 B；P3 5 s 会话级计数器口径 delivered Δ106 / incomplete Δ0 / lost Δ0，逐帧 107 次取帧得 SUCCESS 106、INCOMPLETE 0、TIMEOUT 1（末次 5 s 截止边界）；P4 触发冻结停止条件——当前 ROI 与 1296×972 / 320×240 均不一致，两支都需写 Width/Height，按规格停手，未写任何 CCD 寄存器。同段另有一支 P0–P7 探针（scripts/ccd/daheng_first_frame_timeout_probe_20261208.py）跑完了事件窗口，但其 P3/P4 走的是写通道（写 Width/Height、buffer_number=2、NewestOnly、TriggerMode=0），不是只读对照，不能算作只读阻塞已被绕过；该通道 buffer=2 也使 H3（buffer=1）未被覆盖。本报告独立价值是 A 在 2592×1944 全幅（payload 大于 B）且未写任何特征时取到 106/106 SUCCESS。结论：H2/H3 的只读现场前提不成立，H1 在 A 全幅下亦不成立；事件窗口 1296×972 的写入验证属随后按授权单独执行的触发态因果实验，不在本报告范围。09:45 现场缺逐帧 status、触发寄存器与缓冲数回读，12-04 事件仍「无法判别」，不得据当前健康反推历史。报告页面：http://127.0.0.1:3425/a/hsanb6blqb566am7viy6ee6b5y/（页面随报告更新）设备干净释放：device_closed、lock_released、两处 bench.lock 均不存在。
<!-- provenance:end -->

## 事后核对（lead，2026-12-08）

同一时段另有一支更完整的探针（脚本 `scripts/ccd/daheng_first_frame_timeout_probe_20261208.py`，读数 `data/debug/daheng_first_frame_timeout_probe_20261208/probe.json`）跑完 P0–P7。它内含两类通道：`nowrite`（不写任何特征，ROI 保持 2592×1944、`OldestFirst`）与 `config`（由它自己**写** `TriggerMode=0`、`Width/Height`、`buffer_number_set=2`、`StreamBufferHandlingMode=3 (NewestOnly)`）。两类通道都取到帧：A 的事件窗口 1296×972 与 320×240 在 `config` 通道各 20/20 SUCCESS、incomplete Δ0；A/B 全幅在 `nowrite` 通道各 20/20 SUCCESS；P6 因 P2 在任何写操作之前读到 `TriggerMode=Off` 而未执行。其结果已被并入冻结报告 §4.1 与 §5 执行结果表（H1–H5 对 12-04 现场一律记「仍无法判别」，对当前相机一律记「排除」）。

**这不等于「P4 的只读阻塞已被绕过」。** 那支探针在 1296×972 / 320×240 取帧走的是 `config` 通道，写了 `Width/Height`、`buffer_number_set=2` 与 `NewestOnly`，与本车道「只读、不写任何 GenICam 特征」的边界不同；其 2 缓冲也**没有**覆盖 H3 的「1 缓冲 + NewestOnly」组合（P2 读回是 `StreamAnnouncedBufferCount=0`、`OldestFirst`）。它的价值是证明「相机 A 在事件窗口下取帧正常」这一物理事实。本报告的独立价值是三条只读口径：一是 A 以 **2592×1944 全幅（payload 5,038,848 B，大于 B 的 1,259,712 B）在 `nowrite` 通道取到 106/106 SUCCESS、incomplete 0**，即「A 在全幅大 payload 链路丢包」在本轮现场条件下直接不成立；二是 P3 用 **5 s 会话级计数器口径**（`before_stream_on → after_stream_off`）与逐帧 `get_status()` 107 次，独立复现「流健康、无 INCOMPLETE、非触发零帧」；三是 P2 在任何写操作之前读到 `TriggerMode=[0,'Off']`、`OldestFirst`、`StreamAnnouncedBufferCount=0`。

**H1 是否随「排除」而彻底关闭：没有。** 冻结报告的「排除」指当前相机当前状态；12-04 的 09:45 现场缺逐帧 status、触发寄存器与缓冲数回读，仍属「无法判别」。本报告不改这一分寸。

## 摘要

本车道按冻结报告 `report/shape_trials/daheng_first_frame_timeout_20261208T1117Z/daheng_first_frame_timeout_20261208T1117Z.md` §5 的 P0–P4 规格，对 2026-12-04 09:45:29.782 → 09:45:35.064（+08:00）「连续模式等一帧 5 s 超时」事件做**只读**上机取证。证据目录 `data/debug/daheng_probe_20261208T134354Z/`，探针脚本 `scripts/slm/daheng_probe_p0p4_20261208.py`。

结论：P0/P1/P2/P3 在只读边界内完成；P3 现场流健康（5 s 内 delivered Δ106、incomplete Δ0、106 帧 SUCCESS），H2/H3 的现场前提均不成立；H1 的事件窗口（1296×972/320×240）由跨车道 P0–P7 探针的配置通道实测、本车道未跑（见 §8）；P4 触发冻结停止条件——相机 A 当前 ROI 为 2592×1944（传感器上限），与 1296×972 / 320×240 两个冻结窗口都不一致，两支都需写 Width/Height，本车道停手报 needs-decision，未写任何 CCD 配置寄存器。设备已干净释放。

**取到 SUCCESS 帧不得据此否定 12-04 事件**：09:45 无逐帧 status、无触发寄存器与缓冲数回读，当前健康不能反推历史现场。

## 1. 范围与纪律

- 只用原始 gxipy `DeviceManager.open_device_by_sn(sn, access_mode=CONTROL)` 按 SN 打开相机 A，不调用 `DahengCamera.initialize()`（后者会在 open 时写 `TriggerMode=False` 并把 SDK 缓冲数设为 2，抹掉待判别状态）。
- 不写任何 GenICam 特征；只做开/关设备、读特征、`stream_on` / `stream_off`、取帧。
- 不开 SLM、不开激光、不碰相机 B、不动另一车道的文件。
- 冻结报告与 §5 未改（该文件在本次工作期间由**另一车道**于 21:33:54 更新，含更完整的 P0–P7 执行记录；本车道未触碰，也未将其结果并入本报告的判断）。

## 2. P0–P4 原始数值与判据结论

### P0 前置（通过）

| 项 | 原始值 |
|---|---|
| 仓库根 `bench.lock` | 不存在 |
| DeviceLock 路径 | `C:\Users\zhangh\AppData\Local\Temp\ao_shaping\device_mutex\bench.lock` |
| 锁获取 | 成功，持有者 pid 87336（本探针进程） |
| 其他 python 进程 | `qmlls.py` ×2（pid 79288/85724）、本探针启动 shell（pid 80784）；均非相机占用者 |
| 相机 A 打开 | CONTROL 模式，SN sha256 前缀 `915a2a0e`，IP 169.254.32.101，未写任何特征 |

判据：无 bench.lock、无其他相机占用进程、SN 唯一、可只读打开 ⇒ **停止条件未触发**。

### P1 枚举（通过）

| 相机 | model | SN sha256 前缀8 | IP | 网卡 |
|---|---|---|---|---|
| A | NIR | `915a2a0e` | 169.254.32.101 | Realtek USB GbE Family Controller #2 |
| B | NIR | `d52cbca7` | 169.254.220.100 | Realtek PCIe GbE Family Controller |

`device_num=2`，与期望哈希表完全一致，无第三台 ⇒ **通过**。

### P2 写前只读快照（通过；无 H2/H3 现场线索）

| 特征 | 原始值 |
|---|---|
| TriggerMode | `0 (Off)` |
| TriggerSource | `0 (Software)` |
| TriggerSelector | `1 (FrameStart)` |
| TriggerActivation | `1 (RisingEdge)` |
| StreamAnnouncedBufferCount | `0`（停流读；本进程**未**调用 `set_acquisition_buffer_number`） |
| StreamBufferHandlingMode | `1 (OldestFirst)` |
| Width / Height | `2592` / `1944`（Width range 4–2592 inc 4；Height range 2–1944 inc 2） |
| OffsetX / OffsetY | `0` / `0`（两者 range 均为 0） |
| BinningHorizontal / BinningVertical | `1` / `1` |
| PayloadSize | `5,038,848` B（=2592×1944×1，Mono8） |
| ExposureTime / ExposureAuto | `20.0` / `0 (Off)` |
| PixelFormat | `17301505 (Mono8)` |
| AcquisitionFrameRate | `23.3`（`AcquisitionFrameRateEnable` 不存在） |
| WidthMax / HeightMax | `2592` / `1944` |
| DeviceLinkThroughputLimit | `not_implemented` |

判据：TriggerMode 非 On ⇒ H2 现场前提不成立；缓冲处理为 OldestFirst、停流 announced=0（开流后 10）⇒ H3 的「announced=1 + NewestOnly」不成立。全部必需特征可读 ⇒ **通过**。

### P3 stream_on 前后计数器 + 5 s 逐帧（通过；现场流健康）

| 计数器 | stream_on 前 | stream_on 后 | 5 s 后 | stream_off 后 | Δ（on→5 s） |
|---|---|---|---|---|---|
| StreamDeliveredFrameCount | 0 | 0 | 106 | 106 | **+106** |
| StreamIncompleteFrameCount | 0 | 0 | 0 | 0 | **0** |
| StreamLostFrameCount | 0 | 0 | 0 | 0 | 0 |
| StreamDeliveredPacketCount | 0 | 0 | 366,095 | 366,115 | **+366,095** |
| StreamAnnouncedBufferCount | 0 | 10 | 10 | 0 | 0 |

逐帧：`get_image` 共 107 次 ⇒ SUCCESS **106**、INCOMPLETE **0**、TIMEOUT **1**（最后 1 次为 5 s 截止边界的预期返回）、EXCEPTION 0。帧尺寸全部 2592×1944，image_size=5,038,848，frame_id 1→106 连续，间隔约 46.8 ms（≈21.4 fps，与回读帧率一致）。

判别表结论：**流正常且取到 SUCCESS 帧 106 帧 ⇒ 现场正常，12-04 事件未复现**（仅记现场快照，"不得据此否定 12-04 事件"）。无零帧到达、无 INCOMPLETE 增量，故 H2/H5 的零帧形态与 H1 的 INCOMPLETE 形态在本现场都不成立。

### P4 全幅/小窗对照（冻结停止条件触发：needs-authorization）

| 项 | 值 |
|---|---|
| 当前 ROI | 2592×1944 @ (0,0) |
| 全幅窗口 | 1296×972，payload 1,259,712 B ⇒ 与当前 ROI **不一致** |
| 小窗窗口 | 320×240，payload 76,800 B ⇒ 与当前 ROI **不一致** |
| 已执行 limb | 无（`limbs: []`） |
| 未执行原因 | 两支都必须写 Width/Height（非只读），本车道未执行；事件窗口取帧已由跨车道 P0–P7 探针的 P3/P4 配置通道完成（见 §3 说明与 §8） |

判据：冻结规格「若需要写 Width/Height → 先停下报 needs-decision 等授权」⇒ **停手**。

## 3. H1 / H2 / H3 证实状态

- **H2（设备 TriggerMode 遗留 On → 连续零帧）**：本现场 TriggerMode=Off、P3 取到 106 帧 ⇒ **现场未证实**。但 09:45 无触发寄存器回读，历史事件仍**未证实亦未排除**。
- **H3（缓冲数 1 + NewestOnly → 取帧饥饿）**：本现场 OldestFirst、开流 announced=10、逐帧 106 SUCCESS ⇒ **现场未证实**。09:45 无缓冲数/处理模式回读，历史事件仍无法判别。
- **H1（误选相机 A + 1296×972 大 payload → INCOMPLETE）**：本现场相机 A 以 2592×1944（更大 payload 5,038,848 B）取到 106/106 SUCCESS、0 INCOMPLETE ⇒ 对「当前 state 的 A」**未证实**。但本车道**未**在事件窗口 1296×972 上取帧（需写寄存器），故对 12-04 事件窗口的 H1 本车道**未做判别**；该事件窗口（1296×972 与 320×240）已由跨车道 P0–P7 探针的 P3/P4 配置通道取到 20/20 SUCCESS、incomplete 0（读取自其 `probe.json` 的 `config` 与 `stream_5s`），但两支一致记为对 12-04 现场「仍无法判别」（见 §8）。

> 说明：另一车道（脚本 `scripts/ccd/daheng_first_frame_timeout_probe_20261208.py`，读数 `data/debug/daheng_first_frame_timeout_probe_20261208/probe.json`）的 P3/P4 是**配置通道**：按冻结规格**写** Width/Height、`buffer_number_set=2` 与 `StreamBufferHandlingMode=3(NewestOnly)`、`TriggerMode=0` 做因果对照，A/B 的 1296×972 与 320×240 四支各 20/20 SUCCESS、incomplete 0。该证据不在本车道证据目录内，本车道不据其改判；交叉核对见 §8。两支一致：当前相机排除、12-04 09:45 现场仍「无法判别」。

## 4. 12-04 事件能否被现场判别解释、仍缺证据

**不能由本次现场判别解释，也不能被本次现场否定。**

- 本次是 12-08 的当前在线状态快照；E6/E7 早于事件约 6 h，设备状态可能漂移。
- 09:45 现场缺：逐帧 `get_status`（只有 traceback，静默跳过非 SUCCESS 帧）、TriggerMode/TriggerSource 回读、StreamAnnouncedBufferCount/HandlingMode 回读、payload/窗口寄存器回读、网卡计数器、相机身份的采集前校验记录。
- 取到 SUCCESS 帧只能说明当前健康，按冻结报告约束**不得据此否定 12-04 事件**。

## 5. 命令、退出码、关键输出

在 `D:\Projects\TIFO\AO-shaping` 执行：

```powershell
$env:PYTHONPATH="D:\Projects\TIFO\AO-shaping;D:\Projects\TIFO\AO-shaping\src;D:\Projects\TIFO\AO-shaping\libs"
.\.venv\Scripts\python.exe -m ruff check --extend-select RUF100 scripts/slm/daheng_probe_p0p4_20261208.py
.\.venv\Scripts\python.exe -m py_compile scripts/slm/daheng_probe_p0p4_20261208.py
.\.venv\Scripts\python.exe -X utf8 scripts/slm/daheng_probe_p0p4_20261208.py
```

| 命令 | 退出码 | 关键输出 |
|---|---|---|
| `ruff check --extend-select RUF100` | 0 | `All checks passed!` |
| `py_compile` | 0 | 无输出（成功） |
| 探针主运行 | 2（needs-decision） | `[P0] ok` / `[P1] ok` / `[P2] ok` / `[P3] ok: delivered Δ106、incomplete Δ0 … SUCCESS 106 … 现场正常，12-04 事件未复现` / `[P4] needs_authorization: 两支窗口都与当前 ROI 不一致，未取帧`（该只读边界内的取帧已由跨车道 P0–P7 探针以写通道配置实测完成，见 §8） / `[RELEASE] ok: device_closed=True、lock_released=True、repo bench.lock 存在=False` |

BOM 检查：`BOM_CLEAN`（字节头非 EF BB BF）。`

最终设备态复核：`repo bench.lock=False`、`temp bench.lock=False`；残留 pid 80784/87336 复查均 `NoSuchProcess`。

## 6. 产物路径

- 探针脚本：`scripts/slm/daheng_probe_p0p4_20261208.py`
- 证据目录：`data/debug/daheng_probe_20261208T134354Z/`
  - `counters.json`（计数器前后值/差值 + 判定 + 释放证据）
  - `p1_enumeration.json`、`p2_snapshot.json`、`p4_frames.json`
  - `p3_frames.log`（逐帧 status）
  - `runbook.json`、`runbook.md`
- 本报告：`report/shape_trials/daheng_probe_p0p4_20261208/daheng_probe_p0p4_20261208.md` + `evidence.json`

## 7. 设备释放证据

`counters.json` 的 `release` 字段（2026-12-08T13:44:00Z）：`device_closed=true`、`close_error=null`、`lock_released=true`、`device_lock_path_exists=false`、`repo_root_bench_lock_exists=false`。复核：无残留探针/SLM/激光进程，两个 bench.lock 均不存在。未开 SLM / 激光，未写 CCD 配置寄存器。

## 8. 与 P0–P7 探针的交叉核对

交叉对象：跨车道探针 `scripts/ccd/daheng_first_frame_timeout_probe_20261208.py`，结构化读数 `data/debug/daheng_first_frame_timeout_probe_20261208/probe.json`（`generated_at_utc=2026-12-08T13:11:32Z`）。其 P3/P4 为**配置通道**：按冻结规格**写** Width/Height、`buffer_number_set=2`、`StreamBufferHandlingMode=3(NewestOnly)`、`TriggerMode=0` 做因果对照，与本车道「只读 P0–P4、不写任何 GenICam 特征」不是同一通道。以下数值均可在该 `probe.json` 原文读取。

### 8.1 两支一致的结论

- **P2 写前状态 TriggerMode=Off**：两支均读到 A/B `TriggerMode=[0, 'Off']`、`TriggerSource=Software`、`ExposureAuto=Off`、`GainAuto=Off`、`PixelFormat=Mono8`、停流 `StreamAnnouncedBufferCount=0`。
- **无 INCOMPLETE、非触发零帧**：A 在两支均取到 SUCCESS（本车道 106/107、跨车道无写通道 20/20 与配置通道 20/20），`incomplete` 增量均为 0；非触发零帧不成立。
- **P2 原始 `StreamBufferHandlingMode=OldestFirst`**：两支写前读值一致；配置通道随后改成 `NewestOnly` 做对照，该值是写后状态、不是持久态。
- **P6 无必要**：两支 P2 均读到 Off，故再写 `TriggerMode=Off` 的因果对照无意义，均未执行。
- **12-04 09:45 现场仍「无法判别」**：两支一致，不用当前健康否定历史事件。

### 8.2 本车道独立证据（跨车道探针未覆盖的口径）

- **A 全幅 2592×1944、payload 5,038,848 B、5 s 会话级口径**：本车道 delivered Δ106、incomplete Δ0、packets Δ366,095，逐帧 107 次取帧 = SUCCESS 106 / INCOMPLETE 0 / TIMEOUT 1（末次为 5 s 截止边界）。跨车道探针的 `P3_nowrite` 只做到 20/20 SUCCESS（全幅同 payload 5,038,848 B），未跑到 5 s、未逐帧记录 status；本车道把「全幅大 payload 链路」观察延长到 5 s 并逐帧记录 status。
- **独立性**：本车道全程只读、不复用跨车道证据目录，读数落在 `data/debug/daheng_probe_20261208T134354Z/`。

### 8.3 双方都没答的问题

- **12-04 09:45 现场**：两支都是 12-08 当前状态快照；09:45 缺逐帧 `get_status`、TriggerMode/TriggerSource 回读、StreamAnnouncedBufferCount/HandlingMode 回读、payload/窗口寄存器回读、网卡计数器与采集前身份校验记录。H1/H2/H3 对 12-04 事件均维持「仍无法判别」。

### 8.4 跨车道 P3/P4 配置通道原文数值（供对照，不并入本车道判断）

| 相机 | 请求窗口 | 写后 Width/Height 回读 | PayloadSize | SUCCESS | Δdelivered | Δincomplete | Δpackets |
|---|---|---|---|---|---|---|---|
| A | 1296×972 | 1296×972 | 1,259,712 | 20/20 | 20 | 0 | 17,260 |
| A | 320×240 | 320×240 | 76,800 | 20/20 | 20 | 0 | 1,100 |
| B | 1296×972 | 1296×972 | 1,259,712 | 20/20 | 21 | 0 | 18,123 |
| B | 320×240 | 320×240 | 76,800 | 20/20 | 0* | 0 | 0* |

\* B 小窗的会话增量读 0 为 ~1 s 批量刷新读点假象（该 limb 仍 20/20 SUCCESS、shape `(240, 320)`）；跨车道探针另有 `scripts/ccd/daheng_stream_counter_refresh_probe_20261208.py` 复核。
