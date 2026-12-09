# 大恒相机「触发态因果」上机实验报告

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/daheng_trigger_causality_20261208.py`](../../../scripts/slm/daheng_trigger_causality_20261208.py)
> **复现命令**: `$env:PYTHONPATH="src;libs;libs/OOPAO;$PWD"; .venv\Scripts\python.exe -X utf8 scripts/slm/daheng_trigger_causality_20261208.py`
> **运行环境**: 硬件：仅相机 A（SN sha256 前缀 915a2a0e，169.254.32.101）写 TriggerSelector/TriggerMode/TriggerSource 与窗口 Width/Height，先 S0 快照、结束按快照逐字段写回并核对；相机 B 只枚举未打开；未开 SLM / 激光
> **说明**: 主动制造零帧现场判定机制：当前固件/驱动/链路、窗口 1296×972 下，A 基线（Off）delivered=243、SUCCESS=243；B（On + Software，5 s 不发触发）delivered=incomplete=packet=0、5/5 TIMEOUT、窗口 5.002 s；C（切回 Off）delivered=243 立即恢复；D（On 下 1 次 TriggerSoftware）恰好 1 帧，故零帧是「触发未发生」而非开流失败/丢包。restore_verify all_equal=True、write_failures=[]，设备关闭、bench 锁释放。测量口径：每阶段 stream_on 会把 SDK 流计数器归零，跨阶段差分不可用作本阶段到达数，判定一律用 counters_after_stream_off 绝对值（第一次运行 T141800Z 用旧口径判「无法结论」，已废弃）。不能证明 12-04 09:45 事件由此机制造成（现场无触发/缓冲数回读），H3 的「1 缓冲 + NewestOnly」仍未覆盖。证据见 data/debug/daheng_trigger_causality_20261208T143229Z/。报告页面：http://127.0.0.1:3425/a/4nhneiqv7fr3tkkvdrun2m5ene/
<!-- provenance:end -->

**实验时间**：2026-12-08 14:18 / 14:32 UTC（22:18 / 22:32 +08:00）
**实验脚本**：`scripts/slm/daheng_trigger_causality_20261208.py`
**证据目录**：`data/debug/daheng_trigger_causality_20261208T143229Z/`（权威）；`data/debug/daheng_trigger_causality_20261208T141800Z/`（第一次运行，判定用旧口径，已废弃，见 §10）
**相机**：相机 A（SN sha256 前缀 `915a2a0e`，169.254.32.101），相机 B（`d52cbca7`）只枚举未打开
**状态**：机制成立；设备已恢复并释放；退出码 0

---

## 摘要

本实验**主动制造**了连续模式下的零帧现场，用于判定「连续模式下 `TriggerMode=On` 且不发显式触发 ⇒ 取流完全零帧」这一**机制**是否存在。

实验按 S0 → A → B → C → D → R 顺序执行：S0 写前快照（恢复目标）；A 基线（`TriggerMode=Off`，1296×972，5 s 连续取帧）；B 制造（`TriggerMode=On` + `TriggerSource=Software`，5 s 不发触发）；C 恢复后复测（`TriggerMode=Off`，5 s）；D 机制细化（`TriggerMode=On`，1 次 `TriggerSoftware`，4 s）；R 按快照逐字段写回并核对 + 最小健康检查 + 关闭设备 + 释放 bench 锁。

**核心结论**：

- **B 阶段零帧**：`TriggerMode=On` 且无显式触发时，本阶段 `StreamDeliveredFrameCount=0`、`StreamIncompleteFrameCount=0`、`StreamDeliveredPacketCount=0`，5 次 `get_image` 全为 TIMEOUT，窗口 5.002 s——**机制成立**。
- **C 阶段恢复**：切回 `TriggerMode=Off` 后同一窗口立即恢复取帧（delivered=243、SUCCESS=243）——**因果链确认**（On 为零帧的充分条件）。
- **D 阶段细化**：`TriggerMode=On` 下发 1 次 `TriggerSoftware`，恰好得到 1 帧 SUCCESS（delivered=1、frame_id=1）——**零帧不是「开流失败」，而是触发未发生**。
- **恢复核对**：`restore_verify.json` 全部字段 `equal=True`，无写失败；设备已关闭、bench 锁已释放。
- **测量口径说明**：实验发现每个阶段的 `stream_on()` 会把 SDK 流计数器全部**归零**，因此跨阶段前后差分不可用作「本阶段到达数」；判定一律用本阶段结束后 `counters_after_stream_off` 的绝对值。

**不能证明的事项**：本实验只能证明上述机制在当前固件/驱动/链路下存在与否，**不能**证明 2026-12-04 09:45:29.782 → 09:45:35.064 那次首帧 5 s 超时事件由此机制造成（详见 §12 两栏说明）。

---

## 1. 背景与目的

2026-12-04 09:45 出现一次连续模式首帧 5 s 超时事件（证据为 `run8_probe.log` 唯一一份完整 traceback）。离线取证报告 `report/shape_trials/daheng_first_frame_timeout_20261208T1117Z/` 给出五个根因候选 H1–H5：

| 候选 | 内容 | 对 12-04 事件的判读 |
| --- | --- | --- |
| H1 | 误选相机 A；全幅链路丢包，帧持续 INCOMPLETE，5 s 无 SUCCESS | 仍无法判别 |
| H2 | 设备 `TriggerMode` 持久为 On；连续模式从不发 `TriggerSoftware` ⇒ 零帧到达 | 仍无法判别 |
| H3 | 缓冲数沿用默认（可能 1）+ `NewestOnly` ⇒ `get_image()` 永远返回 None | 仍无法判别 |
| H4 | 「软件触发丢帧 → INCOMPLETE → 静默跳过 → 超时」的历史解释 | 仍无法判别 |
| H5 | （详见冻结报告） | 仍无法判别 |

12-04 现场**没有**触发寄存器 / 缓冲数 / 逐帧回读记录，因此对那次事件五个候选均无法判别。本实验的目的**不是**复现 12-04 事件，而是**主动构造** H2 对应的机制现场，回答一个更基础的问题：

> 在当前固件/驱动/链路下，`TriggerMode=On` 且不发显式触发，连续模式是否真的零帧？

这个问题可以独立于 12-04 事件回答，且它的答案决定了 H2 作为**机制**是否可信。

## 2. 方法（XOR 协议与边界）

### 2.1 协议顺序

```
S0 ── 写前快照（含各特征 min/max/inc）＝恢复目标
 │
 A ── 基线：TriggerMode=Off，窗口 1296×972，5 s 连续取帧（期望有帧）
 │
 B ── 制造：TriggerMode=On + TriggerSelector=FrameStart + TriggerSource=Software，5 s 不发触发
 │      （期望零帧）
 │
 C ── 恢复后复测：TriggerMode=Off，5 s 连续取帧（期望恢复有帧 ⇒ 因果）
 │
 D ── 机制细化：TriggerMode=On，开流后 1 次 TriggerSoftware，4 s（期望恰好 1 帧），做完立即 Off
 │
 R ── 按快照逐字段写回 → 逐字段回读核对 → 最小健康检查 → 关闭设备 → 释放 bench 锁
```

### 2.2 授权与边界（严格限定）

- 只写相机 A 的 `TriggerSelector` / `TriggerMode` / `TriggerSource` 与窗口（`Width` / `Height` / `OffsetX` / `OffsetY`）；相机 B 只枚举、不打开、不写。
- **不动** SDK 缓冲数：`StreamAnnouncedBufferCount` 只记录、不回写；不改 `StreamBufferHandlingMode`。因此本实验**不覆盖** H3 的「1 缓冲 + NewestOnly」组合。
- 原始 gxipy + `DeviceManager` 单例，`open_device_by_sn(sn, access_mode=CONTROL)`；**禁止**调用 `DahengCamera.initialize()`（它会写 `TriggerMode=False` 与缓冲数 2，抹掉待判别现场）。
- 不开 SLM、不开激光。
- 窗口 1296×972 在设备网格上（`Width inc=4`、`Height inc=2`）；`_write_int` 按设备报告的 min/max/inc 校验，越界/不在网格**拒绝写入，绝不静默截断**。
- 任何一步异常（读写抛异常 / 计数器不可读 / 恢复值不等于原值）⇒ 停止后续步骤、按快照逐字段尽力写回、报停；**绝不允许把 `TriggerMode` 留在 `On`**。

### 2.3 计数器口径（重要发现，见 §10）

每个阶段的 `stream_on()` 会把 SDK 的 `StreamDeliveredFrameCount` / `StreamIncompleteFrameCount` / `StreamDeliveredPacketCount` 全部**归零**。因此：

- 判定主指标 = 本阶段结束后 `counters_after_stream_off` 的**绝对值**（它在本次 `stream_on` 时已归零，等于本阶段实际到达数）。
- 跨阶段差分（`delta_before_to_after_stream_off`）**不可用作**本阶段到达数——它会把上一阶段遗留的绝对计数误读为负增量。

## 3. 前置条件

| 检查 | 结果 |
| --- | --- |
| 仓库 `bench.lock` | 不存在 |
| temp `bench.lock` | 不存在 |
| 残留相机/SLM 进程 | 无（仅 VSCode `qmlls.py` 匹配关键字，非设备持有者） |
| 枚举 | 恰好 2 台：`915a2a0e@169.254.32.101`、`d52cbca7@169.254.220.100` |
| 相机 A 打开方式 | `CONTROL` |
| 相机 B | 未打开、未写 |

S0 快照关键字段（写前状态，即恢复目标）：

| 字段 | 值 | 可写 | 备注 |
| --- | --- | --- | --- |
| TriggerMode | `Off`(0) | 是 | |
| TriggerSource | `Software`(0) | 是 | |
| TriggerSelector | `FrameStart`(1) | 是 | |
| TriggerActivation | `RisingEdge`(1) | 是 | |
| ExposureTime | 20.0 µs | 是 | |
| Width / Height | 2592 / 1944 | 是 | 全幅 |
| OffsetX / OffsetY | 0 / 0 | 是 | |
| PixelFormat | `Mono8`(17301505) | | |
| PayloadSize | 5,038,848 B | | 全幅 |
| StreamBufferHandlingMode | `OldestFirst`(1) | 是 | |
| StreamAnnouncedBufferCount | 0 | **否**（只读） | 本实验不动它 |

## 4. 逐阶段结果

以下 delivered/incomplete/packet 均为**本阶段结束后 `counters_after_stream_off` 绝对值**（计数器在本次 `stream_on` 时归零，等于本阶段实际到达数）。

### A 基线（TriggerMode=Off，1296×972，5 s）

| 指标 | 值 |
| --- | --- |
| delivered / incomplete / lost | **243 / 0 / 0** |
| packets | 210,530 |
| SUCCESS / INCOMPLETE / TIMEOUT 调用 / EXCEPTION | **243 / 0 / 1 / 0** |
| 帧总数 | 244 |
| 首帧延迟 | 0.01986 s |
| 首 SUCCESS 延迟 | 0.01986 s |
| 窗口耗时 | 5.001 s |

### B 制造（TriggerMode=On + TriggerSource=Software，5 s 不发触发）

| 指标 | 值 |
| --- | --- |
| delivered / incomplete / lost | **0 / 0 / 0** |
| packets | **0** |
| SUCCESS / INCOMPLETE / TIMEOUT 调用 / EXCEPTION | **0 / 0 / 5 / 0** |
| 帧总数 | 5（全部 TIMEOUT） |
| 首帧延迟 | 无（零帧） |
| 窗口耗时 | 5.002 s |
| 窗口后 TriggerMode 回读 | `On`(1) —— 确认 B 全程处于 On，未被改写 |

### C 恢复后复测（TriggerMode=Off，1296×972，5 s）

| 指标 | 值 |
| --- | --- |
| delivered / incomplete / lost | **243 / 0 / 0** |
| packets | 210,489 |
| SUCCESS / INCOMPLETE / TIMEOUT 调用 / EXCEPTION | **243 / 0 / 1 / 0** |
| 帧总数 | 244 |
| 首帧延迟 | 0.01992 s |
| 首 SUCCESS 延迟 | 0.01992 s |
| 窗口耗时 | 5.0 s |

### D 机制细化（TriggerMode=On，1 次 TriggerSoftware，4 s）

| 指标 | 值 |
| --- | --- |
| TriggerSoftware 下发 | `writable=True, sent=True`（流启动后 0.0005 s） |
| delivered / incomplete / lost | **1 / 0 / 0** |
| packets | 863 |
| SUCCESS / INCOMPLETE / TIMEOUT 调用 / EXCEPTION | **1 / 0 / 4 / 0** |
| 帧总数 | 5 |
| frame_id | [1] —— 恰好 1 帧 |
| 首帧延迟 | 0.02265 s |
| 窗口耗时 | 4.0 s |
| 触发后回写 | `TriggerMode=Off`（回读 Off） |

### 帧 ID 连续性（A / C 基线）

A 的 frame_id 为 1…243 连续，C 为 1…243 连续——每阶段从 1 重新编号（计数器归零的又一佐证），无跳号、无 INCOMPLETE。

## 5. 机制判定

| 阶段 | 判据 | delivered | SUCCESS | 判定 |
| --- | --- | --- | --- | --- |
| A | delivered>0 且 ≥1 帧 SUCCESS | 243 | 243 | ✅ 通过 |
| B | delivered=incomplete=packet=0，逐帧全 TIMEOUT，窗口≈5 s | 0 | 0 | ✅ 通过 |
| C | delivered>0 且 ≥1 帧 SUCCESS | 243 | 243 | ✅ 通过 |
| D | 1 次 TriggerSoftware ⇒ delivered=1 且 1 帧 SUCCESS | 1 | 1 | ✅ 通过 |

**机制结论：成立。**

> `TriggerMode=On` 且不发显式触发 ⇒ 连续模式本阶段 delivered/incomplete/packet 计数全 0、逐帧 TIMEOUT；切回 `Off` 后同一窗口立即恢复取帧。这构成一条完整因果链：**On 是零帧的充分条件**，且该零帧不是「开流失败」或「链路丢包」，而是**触发从未发生**（D 证明一触发即有帧）。

## 6. 恢复核对（R）

`restore_verify.json`（stage=final）：**`all_equal=True`，`write_failures=[]`**。逐字段（s0=写前快照、experiment=实验期间被改值、restored=恢复后回读值）：

| 字段 | s0（原值） | experiment（实验值） | restored（恢复值） | equal |
| --- | --- | --- | --- | --- |
| TriggerMode | Off(0) | On(1)（B/D 期间） | Off(0) | ✅ |
| TriggerSource | Software(0) | Software(0) | Software(0) | ✅ |
| TriggerSelector | FrameStart(1) | FrameStart(1) | FrameStart(1) | ✅ |
| TriggerActivation | RisingEdge(1) | — | RisingEdge(1) | ✅ |
| ExposureTime | 20.0 µs | — | 20.0 µs | ✅ |
| ExposureAuto | Off(0) | — | Off(0) | ✅ |
| GainAuto | Off(0) | — | Off(0) | ✅ |
| Gain | 0.0 | — | 0.0 | ✅ |
| Width | 2592 | 1296（A–D 窗口） | 2592 | ✅ |
| Height | 1944 | 972（A–D 窗口） | 1944 | ✅ |
| OffsetX | 0 | 0 | 0 | ✅ |
| OffsetY | 0 | 0 | 0 | ✅ |
| WidthMax / HeightMax | 2592 / 1944 | — | 2592 / 1944 | ✅ |
| BinningHorizontal / Vertical | 1 / 1 | — | 1 / 1 | ✅ |
| PixelFormat | Mono8(17301505) | — | Mono8(17301505) | ✅ |
| PayloadSize | 5,038,848 | — | 5,038,848 | ✅ |
| StreamBufferHandlingMode | OldestFirst(1) | — | OldestFirst(1) | ✅ |
| StreamAnnouncedBufferCount | 0（只读） | 0 | 0 | ✅ |

**最小健康检查**（恢复后、关设备前）：`TriggerMode=Off` 下 3 s 窗口取帧，首 SUCCESS 帧正常（首帧延迟可见 `health_check.json`），`stream_on_error=None`——设备在恢复后健康，非「恢复时侥幸成功」。

## 7. 设备释放证据

`release.json`：

| 项 | 值 |
| --- | --- |
| device_closed | `true`（`close_device()` 成功） |
| close_error | `null` |
| lock_released | `true` |
| device_lock_path | `C:\Users\zhangh\AppData\Local\Temp\ao_shaping\device_mutex\bench.lock` |
| device_lock_path_exists | `false` |
| default_lock_path_exists | `false` |
| repo_root_bench_lock_exists | `false` |

设备已关闭、bench 锁已释放、两处锁文件均不存在——无遗留占用。

## 8. 复现命令

```bash
# 项目 venv，PYTHONPATH 由脚本自行补齐 src;libs;libs/OOPAO
cd D:\Projects\TIFO\AO-shaping
.\.venv\Scripts\python.exe -X utf8 scripts/slm/daheng_trigger_causality_20261208.py
# 指定证据目录：
.\.venv\Scripts\python.exe -X utf8 scripts/slm/daheng_trigger_causality_20261208.py --out <dir>
```

- 退出码：`0` 全流程干净完成；`2` 触发停止条件（已尽力恢复，需人判）；`1` 运行错误。
- 门禁（本次通过）：`py_compile` 0、`ruff check`（含 RUF100）0、无 BOM、`--help` 0。

## 9. 与同段另一支探针的关系（交叉引用）

本节引用另一支探针 `scripts/ccd/daheng_first_frame_timeout_probe_20261208.py` 的读数（来源 `data/debug/daheng_first_frame_timeout_probe_20261208/probe.json`，**非本实验观测**）：

- **健康基线（无写通道）**：`probes.P3_nowrite.idx0` 在 A 全幅 2592×1944（payload 5,038,848 B）5 s 无写取帧，`counters_after_stream_off.StreamDeliveredFrameCount=18`、`StreamIncompleteFrameCount=0`、`StreamLostFrameCount=0`，逐帧读回 `frames` 全为 `SUCCESS`（20 次读，未逐帧判读）。该基线说明**连续模式取流本身健康**，与本次 A/C 的 243 帧一致（本次为 1296×972 更快）。
- **写通道（P3/P4）覆盖范围**：`probes.P3P4.idx0_full.config` 写入了 Width/Height、`buffer_number_set=2`、`StreamBufferHandlingMode=NewestOnly(3)`、`TriggerMode=Off`（回读 `[0,'Off']`）。因此该探针覆盖的是「**缓冲数=2 + NewestOnly**」组合，**不覆盖** H3 的「1 缓冲 + NewestOnly」。
- **本实验的独立贡献**：只改动触发三件套与窗口，**不动缓冲数/HandlingMode**（S0 快照 `StreamAnnouncedBufferCount=0`、`StreamBufferHandlingMode=OldestFirst(1)`，全程未写），因此本实验**不能**覆盖 H3 的「1 缓冲 + NewestOnly」，H3 仍无现场覆盖。

## 10. 测量口径发现（stream_on 归零）

第一次运行（`daheng_trigger_causality_20261208T141800Z`）的 `judgement.json` 用跨阶段差分判定，得出 B `delivered=-243`、D `delivered=-242`，误判为「无法结论」。现场核对 `counts_*.json` 发现：

- A：`before_stream_on` 全 0 → `after_stream_off` delivered=243（首次取流，无前置遗留）；
- B：`before_stream_on` delivered=243（A 遗留）→ `after_stream_off` delivered=0（B 的 `stream_on` 已把 243 归零，且 B 零帧）；
- C：`before_stream_on` delivered=0（B 遗留）→ `after_stream_off` delivered=243；
- D：`before_stream_on` delivered=243（C 遗留）→ `after_stream_off` delivered=1。

即负增量全部是「上一阶段绝对计数在本次 `stream_on` 被归零」造成的伪差，**不是负帧**。修正后的判定（本报告 §4–§5）用 `counters_after_stream_off` 绝对值。第一次运行的证据目录保留（原始 `counts_*.json` 仍真实），但其 `judgement.json` **已废弃**，以 `T143229Z` 为准。

## 11. 门禁与文件

- 本脚本：`scripts/slm/daheng_trigger_causality_20261208.py`（`py_compile` 0 / `ruff check --select ALL` 通过 / 无 BOM）。
- 证据：`data/debug/daheng_trigger_causality_20261208T143229Z/`（`s0_snapshot.json`、`counts_A/B/C/D.json`、`frames_A/B/C/D.log`、`restore_verify.json`、`health_check.json`、`judgement.json`、`release.json`、`runbook.json`、`runbook.md`、`summary.json`）。
- 未提交、未推送、未 `git add -A`；冻结报告 `daheng_first_frame_timeout_20261208T1117Z/`、`daheng_probe_p0p4_20261208/` 未改动；`scripts/_common/provenance.py` 未改动。

## 12. 「能证明 / 不能证明」两栏说明

**能证明（本实验直接证明，范围严格限定在当前固件/驱动/链路、相机 A、窗口 1296×972）**：

- 连续模式下 `TriggerMode=On` 且不发显式触发 ⇒ **零帧**（B：delivered=incomplete=packet=0，5 次 `get_image` 全 TIMEOUT，窗口 5.002 s）；
- 切回 `TriggerMode=Off` 立即恢复取帧（C：delivered=243、SUCCESS=243）——**On 是零帧的充分条件**；
- 该零帧不是「开流失败 / 链路丢包 / 帧判 INCOMPLETE」，而是**触发未发生**（D：1 次 `TriggerSoftware` ⇒ 恰好 1 帧 SUCCESS）；
- 该机制下逐帧不是 INCOMPLETE，而是**完全无帧到达**（B 无任何 delivered / incomplete / packet 增量）——与 H2 的机制描述一致。

**不能证明（本实验无法回答）**：

- **12-04 09:45:29.782 → 09:45:35.064 那次首帧 5 s 超时事件**就是由此机制造成的——12-04 现场没有触发寄存器 / 缓冲数 / 逐帧回读记录，H1–H5 对那次事件**仍无法判别**；本实验只是证明了该机制在**当前**状态下存在，不能回溯 12-04 现场是 H1 还是 H2（或 H3/H4/H5）主导；
- **H3 的「1 缓冲 + NewestOnly」组合**——本实验未覆盖（缓冲数/HandlingMode 未动），该组合仍无现场覆盖；
- **其他相机 / 其他窗口 / 其他固件版本**——结论只对相机 A、1296×972、本次运行时的固件/驱动成立。

---

*报告依据：`data/debug/daheng_trigger_causality_20261208T143229Z/` 全部证据文件；交叉引用 `data/debug/daheng_first_frame_timeout_probe_20261208/probe.json`（来源注明在 §9）。*
