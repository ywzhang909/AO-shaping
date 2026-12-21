# 大恒相机连续模式首帧 5 s 超时：离线取证与根因候选报告

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/daheng_first_frame_timeout_evidence_20261208.py`](../../../scripts/slm/daheng_first_frame_timeout_evidence_20261208.py)
> **复现命令**: `python scripts/slm/daheng_first_frame_timeout_evidence_20261208.py`
> **运行环境**: 离线，不占 SLM / CCD / 激光；只读既有日志与 data/ 下采集记录
> **说明**: 大恒相机连续模式首帧 5 s 超时离线取证与根因候选。事件时刻 2026-12-04 09:45:29.782 → 09:45:35.064 (+08:00)，证据为 run8_probe.log 里全仓库唯一一份完整 traceback（driver.py:881 连续模式分支、CONTINUOUS_FRAME_TIMEOUT_S=5.0）。结论：离线证据不足以唯一定位根因；H1 最强未证实（日志中打开的相机 SN 哈希 915a2a0e 与 12-07 目标 d52cbca7 不同，1296×972 全幅 payload 下 10/10 INCOMPLETE），H2 强候选（设备 TriggerMode 持久 On 时连续模式零帧到达，事件版本驱动无触发复位）。明确拒绝把「软件触发 INCOMPLETE 丢帧」当既成结论；12-07 批次的 9 个 timeout 是 SLM settle 门等待（77 settled/9 timeout、max_wait_s=15.0），与相机无关。附 P0–P7 上机只读探针规格，2026-12-08 已在两机均在线条件下执行完成（详见 §5 执行结果）；对 12-04 事件现场（相机 A）H1–H5 均判『仍无法判别』，当前在线相机实测观察均『排除』，判读受「取到 SUCCESS 帧不得否定 12-04 事件」约束。报告开头新增 §0 阅读指引（目的→背景→问题→思路→结论），双作用域判读表权威位置为 §4.1。报告页面: http://127.0.0.1:3425/a/kjihbnu2vo6oc6lw2g42t3gymi/
<!-- provenance:end -->

- **报告目录**：`report/shape_trials/` 下本报告所在目录（离线取证产物：本报告 + `evidence.json` + 渲染页面）
- **分析日期**：2026-12-08（UTC）
- **事件时刻**：2026-12-04 09:45:29.782 → 09:45:35.064（+08:00）
- **范围**：**仅离线取证**。未打开相机、SLM 或激光；未修改任何历史报告、预注册阈值或原始数据；未提交代码。
- **相机身份口径**：以大恒 SDK 枚举的序列号与型号为准（台账相机 A：SN `FJB24112219` / 169.254.32.101；相机 B：SN `FJB24112232` / 169.254.220.100）。**IP 与 `cam_id` 不作身份依据**，因为枚举顺序会随接入台数变化。

---

## 0. 阅读指引

**目的**：判断 2026-12-04 09:45 连续模式首帧 5 s 超时的根因，并对 H1–H5 逐条给出「证实 / 排除 / 仍无法判别」。

**背景**：仓库里只有 `run8_probe.log` 这一份带完整 traceback 的现场（`driver.py:881` 连续分支，`CONTINUOUS_FRAME_TIMEOUT_S=5.0`）。被打开的相机 SN 哈希为 `915a2a0e`（相机 A）。事件版本 `a60e61a9` 的驱动没有触发复位，也没有设置缓冲数。

**问题**：09:45 没有逐帧 status、计数器、`TriggerMode` 或缓冲数回读，所以离线证据无法区分「帧到达但 INCOMPLETE」（H1/H4）、「零帧到达」（H2/H5）和「缓冲配置取不到」（H3）。

**思路**：先离线整理证据 E1–E14（§2），再建候选表（§3）。上机只用只读探针 P0–P7（§5）：按 SN 判身份，在任何写操作之前快照寄存器，用无写通道读 5 s 计数器增量，并以相机 B 作对照。判读分两个作用域：「12-04 事件现场」和「当前在线相机」。

**结论**：根因仍未唯一定位。离线最强候选为 H1，其次 H2（§4）。2026-12-08 两机均在线执行探针：两机均为 `TriggerMode=Off`、20/20 SUCCESS、incomplete 增量 0。按 §5 P3 硬约束，取到 SUCCESS 帧说明现场是瞬态，不得据此否定 12-04 事件。判读如下：

| 猜想 | 对 12-04 事件现场 | 当前在线相机实测观察 |
|---|---|---|
| H1 误选相机 A 全幅 INCOMPLETE | 仍无法判别 | 排除 |
| H2 `TriggerMode` 持久 On 零帧 | 仍无法判别 | 排除 |
| H3 缓冲数 1 + NewestOnly | 仍无法判别 | 排除 |
| H4 INCOMPLETE 静默跳过 | 仍无法判别 | 排除 |
| H5 链路或流未开零帧 | 仍无法判别 | 排除 |

逐项依据见 §4.1 与 §5「执行结果」。

---

## 1. 摘要

仓库里唯一带完整 traceback 的超时现场是 2026-12-04 的 `run8_probe.log`。日志显示：探针在 09:45:28.569 打开了一台大恒相机，窗口 1296×972、位深 12 bit；09:45:29.782 打印「阶段一 曝光阶梯」；下一条日志直到 09:45:34.856 才出现，**间隔 5.074 s**，恰为当时驱动里 `CONTINUOUS_FRAME_TIMEOUT_S = 5.0` 的有界等待；异常于 09:45:35.064 被记录。traceback 终点落在 `driver.py:881 __take_one_shot` 的**连续模式分支**（非触发分支）。

log 中被打开相机的 SN 哈希前缀为 `915a2a0e`，与 12-03/12-04 台账中 **169.254.32.101 的相机 A** 一致；而 12-07 成功采集批次的目标相机哈希为 `d52cbca7`，**不是同一台**。因此 12-07 的 1096 帧数据不能作为 12-04 事件的现场证据；它只能用于反证「12-07 采集期间发生过同类 5 s 超时」这一前提。

历史解释「软件触发丢帧 → 帧被判 INCOMPLETE」**不能作为既成结论**：事件版本的 `__take_one_shot` 对非 SUCCESS 帧静默跳过、不计数、不打日志，日志里也没有任何 `TriggerMode` / `StreamIncompleteFrameCount` 记录。离线证据只能证明「5 s 内没有 SUCCESS 帧返回」，不能证明这些帧是 INCOMPLETE、还是根本没到达。

结论：**离线证据不足以唯一定位根因**。最强候选是「误选相机 A + 全幅 1296×972 大 payload 下链路产生 INCOMPLETE 帧」与「设备 `TriggerMode` 持久为 On 导致连续模式零帧到达」；二者必须靠上机只读计数器与触发寄存器回读判别。

---

## 2. 证据清单

| 编号 | 证据 | 路径 / 来源 | 关键事实 |
|---|---|---|---|
| E1 | 唯一完整超时 traceback | `report/shape_trials/direction_amplitude_abba_20261201/run8_probe.log` | 09:45:28.569 `Open cam FJB24112219 success. width=1296, height=972`；09:45:29.782 `[阶段一]`；09:45:34.856 下一条日志（相隔 **5.074 s**）；09:45:35.064 异常。`Traceback`：`probe_optical_path_validity.py:2023 → :1310 → :1693 → :403 → :346 → driver.py:900 get_numpy_image → driver.py:881 __take_one_shot`。异常文本：`Daheng 连续模式下等待一帧超时 (5 s): 连续模式无帧到达 …` |
| E2 | 外层链日志 | `report/shape_trials/direction_amplitude_abba_20261201/run8_chain_console.log` | 2026-12-04 09:45:06+08 启动；09:45:27.356 `Creating camera type=daheng cam_id=0`；暗场前置条件写的是**原相机** SN `FJB24112232`，但实际打开的是 `cam_id=0`，二者不一致。 |
| E3 | 触发串缺失 | E1 全文扫描 | `TriggerMode` / `Trigger` / `set_trigger_mode` 命中数均为 **0**。⚠ 这**不能**反推设备侧 `TriggerMode=Off`：事件版本 `initialize()` 根本不写该特征。 |
| E4 | 事件版本代码 | `git show a60e61a9:src/ao_shaping/drivers/ccd/daheng/driver.py` | 提交 `a60e61a9`（2026-12-04 09:41:47+08，距事件 4 分钟）。该版本 L435–438 只设 `StreamBufferHandlingMode=NewestOnly`；**没有** `set_acquisition_buffer_number`；**没有** `self.set_trigger_mode(False)` 调用；L194 注释仍写「设备重新打开后不继承上一次的触发状态」。`__take_one_shot` 连续分支在 L877–890，5 s deadline。 |
| E5 | 版本引入时点 | `git log -1 --format='%h %ad %s' --date=iso-strict <sha>` | `e164b032`（12-03 19:31+08）引入触发接口；`2a7cbf79`（12-03 23:18+08）引入连续取帧有界超时；`set_trigger_mode(False)` 复位由 `0941b324`（12-05 09:15+08）引入；`set_acquisition_buffer_number` 由 `f532c028`（12-08 04:10+08，merge 提交）引入。**三者都在 12-04 事件之后**，故事件版本既无触发复位、也无缓冲数设置。 |
| E6 | 同机同日硬件台账 | `report/hardware_checks/daheng_camera_ae_trigger_fix_20261204.md` | 相机 A（SN `FJB24112219` / 169.254.32.101）：连续全幅 **10/10 INCOMPLETE**（payload 1,259,712 B），触发全幅 **10/10 INCOMPLETE**，连续 320×240 **10/10 SUCCESS**（payload 76,800 B）；相机 B 同循环 60/60 `status=0`。 |
| E7 | 同机原始诊断 stdout | `C:\Users\zhangh\AppData\Local\Temp\opencode\cam_ae_fix_20261204\diag_cam0.stdout.txt`（mtime 2026-12-03T19:14:33Z = 12-04 03:14+08） | `cont_full` / `trig_full` 的 `statuses={"-1": 10}`；`cont_320x240` 为 SUCCESS。⚠ 这是事件前约 6 h 的记录，不能当作 09:45 的现场快照。 |
| E8 | 同机触发态释放确认 | `…\cam_ae_fix_20261204\release_confirm.stdout.txt`（mtime 2026-12-03T19:16:49Z = 12-04 03:16+08） | 两台相机枚举 `count=2`，`all_trigger_off=true`。⚠ 同样早于事件约 6 h；之后是否被人改动，离线无记录。 |
| E9 | 12-07 帧时间戳 | `data/capture/run8_e1e2e3_20261207T130948Z/manifest.json` | 86 样本 / 1096 帧；同样本帧间隔 min 0.003 / med 0.040 / p99 0.042 / max 0.043 s（n=1010）；**帧内 >1 s 空洞 0 个**；跨样本间隔 min 1.505 / med 4.826 / max 17.309 s，其中 4.5–6.0 s 空档 15 个。 |
| E10 | 12-07 settle 统计 | `…/run8_capture_stats.json` | 86 行中 77 settled、9 timeout；`timeout_waited_s_max=16.46`，`timeout_reasons=["timeout"]`。这是 **SLM 面板稳定门等待超时**，与相机取帧 5 s 超时无关。 |
| E11 | 12-07 相机身份前置校验 | `…/camera_serial_preverify.json` | `device_count=1`、`requested_sn=FJB24112232`、`sn_match=true`、`forbidden_ip=169.254.32.101` 不存在、`ok=true`。设备哈希 `d52cbca7`，与 E1 的 `915a2a0e` **不同**。 |
| E12 | 缓冲数真机矩阵 | `../../../../../device-calibration/logs/daily/gxiapi_sdk_capability_verification_20261207.md` §4.3 | `NewestOnly` 下缓冲 **1 帧 → 3/3 `get_image()` 返回 None**（但帧已 delivered）；**2 帧 → 3/3 返回帧**。当时驱动版本只设 `NewestOnly`，缓冲数由设备默认值决定，离线无法回读该默认值。 |
| E13 | SDK 计数器语义 | `libs/gxipy/gxiapi.py` L1456–1461、L1486–1504、L2575–2580 | 数据流提供 `StreamAnnouncedBufferCount` / `StreamDeliveredFrameCount` / `StreamLostFrameCount` / `StreamIncompleteFrameCount` / `StreamDeliveredPacketCount`；`get_image()` 未开流时 `print` 并返回 `None`；`RawImage.get_status()` 返回帧状态。 |
| E14 | 事后定位文档 | `report/shape_trials/direction_amplitude_abba_20261201/_run8_step0_camera_prep.py` docstring | 事后写明 12-04 有两台大恒 CCD、`cam_id=0` 是另一车道相机、`cam_id=1` 才是原相机，并称 `cam_id=0` 的 `TriggerMode=On`。这是**事后文字**，不是 09:45 的寄存器回读。 |

结构化证据与全部锚点见同目录 `evidence.json`，由 `_collect_evidence.py` 生成（纯只读）。

---

## 3. 根因候选表

| 编号 | 假设 | 支持证据 | 反证 / 限制 | 判别实验 | 离线判定 |
|---|---|---|---|---|---|
| **H1** | 误选相机 A（SN 哈希 `915a2a0e` / 169.254.32.101）；全幅 1296×972（payload 1,259,712 B）链路丢包，帧持续为 INCOMPLETE，5 s 内无 SUCCESS 帧 | E1 打开 SN 与 A 的哈希一致且窗口正是 1296×972；E2 `cam_id=0`；E6/E7 同机同窗口连续/触发均 10/10 INCOMPLETE，缩小到 320×240 后 SUCCESS；E6 相机 B 全幅 60/60 SUCCESS；E1 有「未找到ccd设备配置文件，使用默认参数」 | E7/E8 早于事件约 6 h，状态可能漂移；09:45 无计数器/帧状态记录；E11 的 12-07 数据来自另一台相机，不能证明 12-04 现场 | 探针 P1（按 SN 身份）→ P2（只读触发/缓冲）→ P3（5 s 计数器增量）→ P4（全幅 vs 小窗）→ P5（相机 B 对照） | **最强候选，但未证实** |
| **H2** | 设备 `TriggerMode` 持久为 On；连续模式从不发 `TriggerSoftware`，因此 5 s 内**零帧到达**（不是 INCOMPLETE） | E4 事件版本 open 路径不调用 `set_trigger_mode(False)`，注释还假定设备不继承触发态；E3 日志无任何触发复位记录；E14 事后称 `cam_id=0` 的 `TriggerMode=On`；E2 `cam_id=0` | E8 显示 6 h 前两台均 `TriggerMode=Off`；E14 是事后文字；E7 同机 03:14 的连续模式能取到 10 帧（INCOMPLETE），说明当时非触发态 | 探针 P2 在**任何写操作之前**回读 `TriggerMode`；若 On 且 P3 的 delivered/incomplete 增量全为 0 → H2 成立；记录后再经授权置 Off 复测 | **强候选，未证实** |
| **H3** | 取流缓冲数沿用设备默认值（可能 1）+ `NewestOnly`，导致 `get_image()` 永远返回 `None` | E4 事件版本无 `set_acquisition_buffer_number`；E12 真机矩阵 1 帧 + NewestOnly 不可取；E1 有「未找到配置文件，使用默认参数」 | 09:45 无 `StreamAnnouncedBufferCount` 回读；12-07 采集在**同一未设缓冲数的代码版本**下由相机 B 成功产出 1096 帧（E9/E11），说明设备默认对 B 可用；E7 同机 03:14 也能取到帧 | 探针 P2 回读 `StreamAnnouncedBufferCount` 与 `StreamBufferHandlingMode`；若为 1 + NewestOnly 且 delivered 增长但 incomplete 不增长 → H3 | **弱候选，未证实** |
| **H4** | 历史解释「软件触发丢帧 → 帧被判 INCOMPLETE → `__take_one_shot` 静默跳过 → 5 s 超时」 | E6/E7 同机确实会产生 INCOMPLETE 帧；E1 的 5.074 s 等于 deadline；事件版本 `__take_one_shot` 对非 SUCCESS 帧静默跳过，确实存在「有 INCOMPLETE 却看不到日志」的机制 | **E1/E3 没有任何逐帧 status 或计数器记录**，无法证明 09:45 发生了 INCOMPLETE；事件在连续分支，不是触发取帧；若 H2 成立则根本没有帧到达，H4 无关 | 探针 P3：5 s 内 `StreamIncompleteFrameCount` 增量 >0 且 `StreamDeliveredFrameCount` 同步增长，同时逐帧打印 `get_status()`；否则不写「INCOMPLETE 丢帧」结论 | **离线无法证实，禁止当既成结论** |
| **H5** | 瞬间链路/流状态异常（`stream_on` 未生效、网线/网卡瞬时抖动），导致零帧 | E1 异常文案本身提示「请确认取流已开启、相机在线、网线连接正常」；E1 有默认参数提示 | 无网络/SDK 错误日志；E7 同机早前可开流；E9 12-07 另一台相机链路正常 | 探针 P3 读 `StreamDeliveredPacketCount` 与 `StreamDeliveredFrameCount` 增量；两计数器全 0 且无 SDK 错误 → 指向流未开或链路中断 | **未证实** |

**时间判据**：E1 中 09:45:29.782 → 09:45:34.856 的 5.074 s 空档说明**第一次取帧请求就耗尽了整个 deadline**，即 5 s 内没有任何 SUCCESS 帧交付。「旧曝光帧滞后一两帧」或「`skip_first` 丢一帧」都不会表现为整段 5 s 静默，因此这类解释与现场不符。

---

## 4. 结论

1. **未唯一定位根因。** 离线材料能确定的是：事件发生在连续取帧分支，5 s 内无 SUCCESS 帧返回；日志缺少逐帧状态、触发寄存器和流计数器，无法区分「零帧到达」与「帧到达但 INCOMPLETE」。
2. **最强候选**是 H1（误选相机 A + 全幅大 payload 链路 INCOMPLETE），其次 H2（`TriggerMode` 持久为 On）。H3/H5 为次要候选，H4 只是**可能的下游机制**，离线无法证实。
3. **历史解释不成立为结论**。`__take_one_shot` 静默跳过非 SUCCESS 帧这一事实，只说明「日志里看不到 INCOMPLETE 是预期行为」，不说明「09:45 实际发生了 INCOMPLETE 丢帧」。
4. **12-07 批次不是 12-04 事件的现场**：相机哈希不同（`d52cbca7` vs `915a2a0e`），且 1096 帧内无任何 ≥1 s 空洞。该批次的 9 个 timeout 是 SLM settle 门等待，与相机 5 s 超时无关。
5. 本会话**未修改** `scripts/_common/provenance.py`；本报告目录的 provenance 登记由主会话统一完成。
6. 文档不一致（仅记录，未改代码）：`driver.py:343` docstring 写「设流缓冲 4 帧」，而 `STREAM_BUFFER_COUNT = 2`（`driver.py:81`）。

### 4.1 上机只读探针后的判读（2026-12-08，两机均在线）

7. **P0 停止条件未触发。** 相机 A（`915a2a0e`）与相机 B（`d52cbca7`）均按 SN 唯一枚举在线；`bench.lock` 与 `data/device_lock.json` 均不存在，无残留相机进程。探针用原始 gxipy、单一 `DeviceManager` 单例、只读为主，未写 CCD 配置寄存器，未碰 SLM / 激光。
8. **P2 写前快照（关键）。** 两机 `TriggerMode=Off`、`TriggerSource=Software(0)`、`ExposureAuto=Off`、`GainAuto=Off`、`PixelFormat=Mono8`、`StreamAnnouncedBufferCount=0`、`StreamBufferHandlingMode=(1,OldestFirst)`。A 全幅 2592×1944 payload 5,038,848 B，B 1296×972 payload 1,259,712 B。即 H2/H3 的现场前提在**当前**均未复现。
9. **P3 无写通道（H2/H5 真判别）。** 只 `stream_on` + 5 s 取帧 + `stream_off`，不写任何寄存器以保留持久态。A 全幅 20/20 SUCCESS、首帧 0.078 s、delivered 增量 18、incomplete 0、packets 61,992；B 1296×972 20/20 SUCCESS、首帧 0.033 s、delivered 增量 21、incomplete 0、packets 18,123。两机当前均无 INCOMPLETE，也非触发零帧。
10. **P3/P4 配置通道。** A 事件窗口 1296×972 与 320×240 各 20/20 SUCCESS（全幅 delivered 20 / incomplete 0 / packets 17,260）；B 全幅、小窗均 20/20 SUCCESS（小窗计数器增量 0 为 ~1 s 批量刷新读点假象，见 `daheng_stream_counter_refresh_probe_20261208.py`）。会话级计数口径为 `before_stream_on → after_stream_off`。
11. **H1–H5 判读。** 按报告 §5 P3 表「取到 SUCCESS 帧 → 现场是瞬态……**不得据此否定 12-04 事件**」，对 12-04 事件现场（相机 A）五个猜想均写「**仍无法判别**」；当前在线相机的实测观察五项均「排除」。E6/E7 早于事件约 6 h、状态可能漂移，09:45 无逐帧 status、触发寄存器与缓冲数回读，不能用当前健康反推或否定历史事件。P6（写 `TriggerMode=Off`）未执行：P2 已读到 `Off`，无因果对照意义。完整逐项依据见 `data/debug/daheng_first_frame_timeout_probe_20261208/probe.json` 的 `verdicts` 字段。

**H1–H5 双作用域判读表（权威位置）**（事件现场 = 12-04 相机 A；口径见 §5 P3 表硬约束）：

| 猜想 | 对 12-04 事件现场 | 当前在线相机实测观察 |
|---|---|---|
| H1 误选相机 A 全幅 INCOMPLETE | 仍无法判别 | 排除 |
| H2 `TriggerMode` 持久 On 零帧 | 仍无法判别 | 排除 |
| H3 缓冲数 1 + NewestOnly | 仍无法判别 | 排除 |
| H4 INCOMPLETE 静默跳过 | 仍无法判别 | 排除 |
| H5 链路或流未开零帧 | 仍无法判别 | 排除 |

事件现场五项均「仍无法判别」的原因：当前现场健康属瞬态，09:45 无逐帧 status / 触发寄存器 / 缓冲数回读，E6/E7 早于事件约 6 h 存在状态漂移；按 P3 表「取到 SUCCESS 帧不得据此否定 12-04 事件」，不得以当前 SUCCESS 反推排除历史事件。incomplete 增量全程为 0，故报告措辞中禁止出现「软件触发 INCOMPLETE 丢帧」。

---

## 5. 上机探针规格与执行结果（2026-12-08 已执行，两机均在线）

> **总原则**：先只读、后判别、最后才在授权下写入。任何需要动设备的步骤都必须由主会话取得授权并执行；本会话在需要上机时即停手报 needs-decision。**不打开 SLM / 激光，不写 CCD 配置，不碰另一台相机。**

### P0 前置（失败即停）

- 检查 `bench.lock` 不存在；确认无其他车道占用相机。
- 只按 SN 定位设备；禁止用 IP 或 `cam_id` 选设备。
- 用**原始 gxipy SDK 探针**，不要调用当前驱动的 `initialize()`：当前驱动会在 open 时写 `TriggerMode=False` 和缓冲数 2，会抹掉待判别的现场状态。
- 停止条件：设备忙 / SN 枚举不唯一 / 无法只读打开 → **立即停**并报告。

### P1 身份判别

- 枚举两台相机，记录 `model_name`、`sn`、`ip`、`nic_description`；计算 SN 的 sha256 前缀。
- 期望：相机 A 哈希 `915a2a0e`（169.254.32.101）与相机 B 哈希 `d52cbca7`（169.254.220.100）都在场。
- 判据：若目标哈希缺失或出现第三台 → **停**。
- 本步只确认身份，**不选边、不写任何寄存器**。

### P2 只读状态快照（关键；禁止写操作）

对相机 A 只读回读并记录：`TriggerMode`、`TriggerSource`、`TriggerSelector`、`StreamAnnouncedBufferCount`、`StreamBufferHandlingMode`、`Width`/`Height`/`OffsetX`/`OffsetY`/Binning、`payload_size`。

- 期望：`TriggerMode` 的原始枚举值；缓冲数与处理模式。
- 判据：`TriggerMode=On` → 记 H2；`StreamAnnouncedBufferCount=1` 且 `NewestOnly` → 记 H3。
- **无论读到什么，本步都不改状态**；读到异常即记录并进入 P3，不在这里「顺手修好」。
- 停止条件：任一特征不可读 → **停**并报告特征名。

### P3 五秒计数器判别（核心，区分 H1/H2/H3/H4/H5）

在 `stream_on()` 前后各读一次 `StreamDeliveredFrameCount`、`StreamIncompleteFrameCount`、`StreamLostFrameCount`、`StreamDeliveredPacketCount`，间隔 5 s，期间尝试取帧并逐帧打印 `get_status()`（成功/失败都打，失败注明具体数值）。

| 观察 | 判定 |
|---|---|
| delivered=0、incomplete=0、packet=0 | **零帧到达**：H2 或 H5；禁止写「INCOMPLETE 丢帧」 |
| delivered>0、incomplete>0、packet>0 | **帧到达但坏**：H1/H4；可写「INCOMPLETE 帧存在」，但仍需 P4 确认与窗口/payload 的关系 |
| delivered>0、incomplete=0、packet>0 | 流正常；若仍无 SUCCESS，转查缓冲/取调用方式（H3） |
| packet>0、delivered=0 | 包到达但未组帧：链路/payload 不匹配（H1） |
| 取到 SUCCESS 帧 | 现场是瞬态，记录帧数与时刻；不得据此否定 12-04 事件 |

- 停止条件：计数器特征不可读、或 `get_status()` 打印抛异常 → **停**。

### P4 全幅 / 小窗对照（在 P2/P3 完成后）

按 SN 选相机 A，连续模式各取 10 帧：`1296×972`（payload 1,259,712 B）与 `320×240`（payload 76,800 B），逐帧记录 status、耗时、计数器增量。

- 期望：复现 E6 矩阵（全幅 INCOMPLETE、小窗 SUCCESS）→ H1 成立；两者都零帧 → 回看 P2 的 `TriggerMode`（H2）；两者都 SUCCESS → 12-04 状态为瞬态，不能定位。
- 停止条件：需要改变触发态或缓冲数才能继续 → **停**，报告并等待授权（写入不属于本规格的只读范围）。

### P5 相机 B 对照

按 SN `d52cbca7` 选相机 B，同样连续取 10 帧全幅。

- 期望：10/10 SUCCESS（对齐 E6）。若不成立，说明两台相机都有问题，须重新评估 H1 的「特定相机」解释。
- 停止条件：B 也零帧或全 INCOMPLETE → **停**，不继续推 A 的结论。

### P6 触发态因果确认（仅在 P2 读到 On 且取得明确授权后）

在 P2/P3 的原始快照已落盘后，才允许把 `TriggerMode` 置 Off 并回读；再重复 5 s 计数器判别。

- 期望：置 Off 后 delivered 恢复 → H2 因果成立；仍全 INCOMPLETE → H1/H4。
- 禁止：在 P2 之前置 Off；禁止把「置 Off 后恢复」反推成「09:45 必然是 On」。

### P7 收尾

- 只 `close()` 设备，不写配置文件、不改 SLM、不碰激光。
- 输出一份 JSON：SN 哈希、P2 快照、P3 计数器前后值与差值、P4/P5 逐帧 status、P6 前后对照、每一步的通过/停止标志。
- 报告措辞：`H1/H2/H3/H4/H5` 分别写 `证实 / 排除 / 仍无法判别`；**在 P3 的 incomplete 增量 >0 之前，禁止写「软件触发 INCOMPLETE 丢帧」**。

### 避免误判的三条硬约束

1. 不用 12-04 03:14/03:16 的台账替代 09:45 的现场读数；它们只作先验。
2. 不把 `__take_one_shot` 静默跳过非 SUCCESS 帧这一代码事实，当成「09:45 发生过 INCOMPLETE」的证据。
3. 不用 12-07 相机 B 的成功采集，证明 12-04 相机 A 的状态；两台相机哈希不同。

### 执行结果（P0–P7 执行状态表）

探针脚本：`scripts/ccd/daheng_first_frame_timeout_probe_20261208.py`；结构化读数：`data/debug/daheng_first_frame_timeout_probe_20261208/probe.json`。命令：`.\.venv\Scripts\python.exe -X utf8 scripts/ccd/daheng_first_frame_timeout_probe_20261208.py`（退出码 0）、`.\.venv\Scripts\python.exe -X utf8 scripts/ccd/daheng_first_frame_timeout_probe_20261208.py --verdicts-only`（退出码 0，不占相机复算判读）。

| 探针 | 状态 | 结果摘要 |
|---|---|---|
| P0 前置 | 通过 | `bench.lock` / `data/device_lock.json` 不存在，无残留相机进程；两机按 SN 唯一枚举 |
| P1 身份 | 通过 | 两机均在线：`raw_index=0` A `915a2a0e`（169.254.32.101，Realtek USB GbE #2）、`raw_index=1` B `d52cbca7`（169.254.220.100，Realtek PCIe GbE） |
| P2 写前快照 | 通过 | 两机 `TriggerMode=Off`、`TriggerSource=Software(0)`、自动曝光/增益 Off、Mono8、`StreamAnnouncedBufferCount=0`、`StreamBufferHandlingMode=(1,OldestFirst)` |
| P3 无写通道 | 通过 | A 全幅 20/20 SUCCESS（首帧 0.078 s，delivered 18 / incomplete 0 / packets 61,992）；B 1296×972 20/20 SUCCESS（首帧 0.033 s，delivered 21 / incomplete 0 / packets 18,123） |
| P3/P4 配置通道 | 通过 | A 事件窗口 1296×972 与 320×240 各 20/20 SUCCESS（全幅 delivered 20 / incomplete 0 / packets 17,260）；B 全幅与小窗均 20/20 SUCCESS（小窗计数器增量 0 为刷新读点假象） |
| P5 相机 B 对照 | 通过（数据条件满足） | B 事件窗口 20/20 SUCCESS；两机同时在线，双机对照已成立 |
| P6 触发态因果 | 未执行 | P2 读到 `TriggerMode=Off`，写 Off 无因果对照意义 |
| P7 收尾 | 通过 | `P7_all_closed: true`，两机多次 open/close 串行执行，均正常关闭、无并发占用 |

**H1–H5 判读**：双作用域判读表与理由见 §4.1（权威位置），此处不重复。

---

## 6. 复现方法

取证脚本：`scripts/slm/daheng_first_frame_timeout_evidence_20261208.py`（纯只读；支持 UTF-16 / UTF-8 BOM / 内嵌 UTF-16 日志）。

```powershell
# 打印全部证据摘要并刷新结构化产物（退出码 0）；--json 默认写回本报告目录
.\.venv\Scripts\python.exe -X utf8 scripts/slm/daheng_first_frame_timeout_evidence_20261208.py
```

关键原始核对命令：

```powershell
# 事件版本代码事实（无触发复位、无缓冲数设置）
git --no-pager show a60e61a9:src/ao_shaping/drivers/ccd/daheng/driver.py | Select-String -Pattern 'set_trigger_mode|set_acquisition_buffer_number|StreamBufferHandlingMode|NewestOnly|CONTINUOUS_FRAME_TIMEOUT_S'

# 同一相机同日硬件矩阵
Select-String -Path report/hardware_checks/daheng_camera_ae_trigger_fix_20261204.md -Pattern 'INCOMPLETE|SUCCESS' | ForEach-Object { "$($_.LineNumber): $($_.Line.Trim())" }
```

产物：

- `report/shape_trials/daheng_first_frame_timeout_20261208T1117Z/evidence.json` —— 结构化证据（11 组）。
- `scripts/slm/daheng_first_frame_timeout_evidence_20261208.py` —— 离线取证脚本（纯只读；报告规则要求生成脚本位于 `scripts/`）。
- `scripts/ccd/daheng_first_frame_timeout_probe_20261208.py` —— 上机只读探针（P0–P7；支持 `--p6` / `--verdicts-only`）。
- `data/debug/daheng_first_frame_timeout_probe_20261208/probe.json` —— 两机真机读数与 H1–H5 判读（含 `verdicts`）。
- 本报告。

**`evidence.json` 的可复现性**：除 `generated_at_utc`（采集时刻）与 `git_provenance.head`（采集时的仓库 HEAD）两字段外，其余字段对同一份输入是确定性的；因此重跑会在这两字段上产生差异，字节级 SHA256 不相同不代表证据变化。

**未做的事**：未写 CCD 配置寄存器（P6 未执行）、未改历史报告、未改预注册阈值、未改驱动代码、未 `git add` / `git commit` / `git push`；本车道改动保持未提交。
