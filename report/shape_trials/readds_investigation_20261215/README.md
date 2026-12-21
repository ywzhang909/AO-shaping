# SLM_Ctrl_ReadDS 返回 SLM_NG=1 的离线排查（2026-12-15）

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **数据/关联脚本**: [`scripts/slm/panel_double_read_gate_20261204.py`](../../../scripts/slm/panel_double_read_gate_20261204.py)
> **数据/关联脚本**: [`scripts/slm/panel_state_dump_20261128.py`](../../../scripts/slm/panel_state_dump_20261128.py)
> **运行环境**: 离线；只读SDK文档、源码与历史dump，未占用SLM/CCD/激光
> **说明**: SLM_Ctrl_ReadDS返回SLM_NG=1的离线排查：在video_mode=0且无内存槽显示时，ReadDS=1不具面板健康诊断力；2026-12-14槽20为跨进程残留且open前执行过WriteVI；若门禁坚持ReadDS成功则需一次写操作并显示已知槽，须用户人工放行。
<!-- provenance:end -->

> 性质：纯离线只读调查。未运行 `--device`，未接触 SLM / CCD / 激光，未调用任何 SDK 写函数；未改源码、词表、provenance，未 commit。
> 本文件只登记证据与结论，供 lead 决定是否提交及是否申请人工放行。

## 1 结论先行

1. `SLM_Ctrl_ReadDS` 返回 `1`（`SLM_NG`）的最合理含义是：**当前没有内存槽正在显示**，而不是面板、驱动板、选板或寻址表故障。SDK 对 `SLM_NG` 只给出泛化的“NG”，没有子错误码；但本批读数的其余证据彼此一致，且与 2026-12-04 的受控实验完全同型。
2. 在 `video_mode=0`（内存模式）且尚未向 SLM 写入/显示相位时，ReadDS=1 是已知的正常状态；仓库既有的模式感知门禁判据已经把它视为**不具诊断力**（`report/shape_trials/panel_gate_false_negative_20261204/panel_gate_false_negative_20261204.md` §7.1）。继续把 ReadDS=1 作为“设备不可用”的硬门槛，属判据问题，不是设备问题。
3. 2026-12-14 那次 `readback_after_open displayed_memory_number=20` **不是**“只 open 就成功”：该脚本在 readback 之前经驱动 `Santec.open()` 执行了 `SLM_Ctrl_WriteVI(1,0)`（并可能写波长），且同一槽 20 在 2026-12-10 已被写入过；readback 本身之前**没有** WriteDS/display_memory。槽 20 是跨进程残留的显示槽，不能证明冷启动后 ReadDS 必然成功。
4. 若坚持要求 ReadDS 读回非 NG，则**需要一次写操作**把已知图案写入并显示某个内存槽；推荐最小范围见 §5，**必须经用户人工放行后才可执行**。若目标是判断面板健康，优先改门禁判据而不是为门禁上机写相位。

## 2 SDK 文档与代码证据

| 证据 | 内容 |
|------|------|
| `docs/slm-200/dev.md` §3.2.25（1872–1910） | `SLM_Ctrl_ReadDS(SLMNumber, &MemoryNumber)`：**Read displayed memory number**；返回值 `SLM_OK` 或 SLM_STATUS 错误码；细节指向 §3.8 Display table setting。文档没有写“必须先有显示表/内存写入”的硬前置条件。 |
| `docs/slm-200/dev.md` §3.5（2936–2939） | `SLM_OK=0`、`SLM_NG=1`（NG，泛化错误）、`SLM_BS=2`（busy）、`SLM_ER=3`（参数错误）等；**NG 不带更细原因**。 |
| `docs/slm-200/dev.md` §3.2.24（1833–1869） | `SLM_Ctrl_WriteDS(1, MemoryNumber)`：直接指定要显示的内存槽（1–128）；§3.2.26 `WriteDR` 才按显示表顺序连续显示。因此**单次显示不需要先生成/改写显示表**。 |
| `docs/slm-200/SLMFuncDLL_Programmer's_Guide(v2.5).md` §3.2.25（1638–1674）、§3.2.17 `ReadMS`、§3.2.19 `ReadMR` | ReadDS 语义同上；`ReadMS` 读显示表中某槽的映射，`ReadMR` 读有效表范围；均为只读。 |
| `src/ao_shaping/drivers/slm/santec/_slm_win.py:43-44、216-219` | `SLM_OK=0`、`SLM_NG=1`；`SLM_Ctrl_ReadVI` 绑定。 |
| `src/ao_shaping/drivers/slm/santec/driver.py:1192-1199` | `get_displayed_memory_number()` 调 `SLM_Ctrl_ReadDS`，`ret != SLM_OK` 抛 `SantecError(code=ret)`；无重试、无自动写。 |
| `src/ao_shaping/drivers/slm/santec/driver.py:176-181`、`src/ao_shaping/drivers/slm/AGENTS.md:104`、`../../../docs/dev/coding_conventions.md:368` | 明确记载：`set_grayscale` 模式无内存槽显示时 ReadDS 返回 1 属正常；`read_current_slot()` 吞掉该错误返回 `None`。注意这条注释只解释 set_grayscale，不等同于诊断本机模式。 |
| `src/ao_shaping/drivers/slm/santec/driver.py:1491-1528` | `_display_memory()` → `SLM_Ctrl_WriteDS`；同槽重复 display 是固件 no-op，驱动会轮换槽位。 |
| `src/ao_shaping/drivers/slm/santec/driver.py:1398-1427` | `set_grayscale()` → `SLM_Ctrl_WriteGS` 并清内存槽缓存；与内存槽显示是两条路径。 |
| `src/ao_shaping/drivers/slm/santec/driver.py:2561-2584` | `_set_memory_mode()` → `SLM_Ctrl_WriteVI(1,mode)` 后 `ReadVI` 验证；`open()` 会调用它（日志实测），所以“open 成功”并不等于“没有经过任何写”。 |
| `scripts/slm/panel_state_dump_20261128.py:18-19、390-429、470-498` | 只读 dump 的实际顺序：`SLM_Ctrl_Open` → `ReadSU` 就绪轮询 → 全部 `Read*`/`SLM_Disp_Info2` → `SLM_Ctrl_Close`；含 ReadDS、ReadVI、ReadGS、ReadWL、ReadMR/ReadMW/ReadTC/ReadMS、ReadTI/ReadTM、ReadT/ReadTD/ReadTO、ReadED/ReadEDO/ReadEO、身份读取。 |
| `report/shape_trials/panel_gate_false_negative_20261204/panel_gate_false_negative_20261204.md` §4、§5、§7 | 受控对照：两次门禁 ReadDS=1；最小写 `display_data(flat gray 0)`（WriteMI+WriteDS，槽 3）后 ReadDS=`ok/0/3`、`overall_status=ok`；断电重启又回到无槽显示；§7 裁决 `video_mode=0` 下 ReadDS NG 不计核心失败。 |

## 3 2026-12-15 两次只读 dump 的读数

产物：`data/capture/slm_readonly_status_20261215/20261215T022221Z/` 与 `data/capture/slm_readonly_status_20261215_disp2/20261215T023055Z/`（各含 `panel_state_dump.json` 与 `summary.md`）。

两次 dump 共同结果：

- `state.video_mode`：`ok/status=0/value=0`（内存模式）；`state.current_grayscale`：`ok/0/0`。
- `state.displayed_memory_number`：`ok=false, status=1, value=null, error="displayed_memory_number: SLM_STATUS=1"`；`overall_status=error`。
- 身份：`product_name=LCOS-SLM-001`；`version=DLL:0250,Drive:0322,Option:0321,FPGA:0110`；驱动板/选板 ID 均读到（`22030108` / `23020027`）。
- 寻址：`table_range=1..128`、`table_order=0`、`addressing_fingerprint=c1a9af41…7152`（与冻结基线一致）；`memory_write_frames=0`。
- 健康：`ReadED`/`ReadEDO`/`ReadEO` 均为 0（驱动/选板错误位无置位）；温度约 49.0/59.9 °C 与 49.5/60.5 °C；触发 TI/TM 均 0。
- 差异：第一次 `identity.display_info` 报 `display number not resolved`，第二次解析到 display 1（`MNG007DA6-4`，1707×1067）。该差异不影响 ReadDS 判读。

即：**除“无显示内存槽”外，身份、版本、寻址、错误位、温度、视频模式、灰度读取都正常**。dump 的 `plan.device_sequence` 明确只有 Open / ReadSU / 全部 Read / Close，没有任何写调用。

## 4 2026-12-14 `displayed_memory_number=20` 的真实调用顺序

产物：`data/capture/hwverify_s1b_rerun_20261214/d0_devices.json` 与 `s1b_run.json`、`s1b_run.log`；脚本 `scripts/slm/hwverify_s1b_discriminators_20261209.py`。

实际顺序（脚本 454–480 行 + 日志）：

1. 取 bench 锁、创建相机（只涉及相机）。
2. `require_drive_board_entry(...)`（只读身份确认）。
3. `Santec(slm_number=1, ...)` → `slm.open()`；日志明确出现 `SLM #1 已设置为内部内存模式` 与 `成功打开SLM #1`，对应 `SLM_Ctrl_WriteVI(1,0)` 等写入。
4. `_slm_readback(slm)` → `ReadVI`、`ReadDS`、`ReadGS`；结果 `video_mode=0, displayed_memory_number=20, readds_ok=true, current_grayscale=0, readgs_ok=true`。
5. 后续 D1/D2/D3 才调用 `display_data` 写相位（写路径记录在 d0_devices.json 的 `write_path` 字段）。

因此：readback 之前**没有** WriteDS/display_memory；槽 20 是上一次写相位后残留的显示槽（例如 `data/capture/hwverify_s2a_run_ext_20261210T130130.plog.txt:85` 有“相位数据已写入SLM #1 内存#20”）。`open()` 本身还执行了 WriteVI，所以该成功样本不能用来推断“冷启动后只 open 就能 ReadDS 成功”。

## 5 假设与只读验证办法（均未执行）

| 假设 | 现有离线证据 | 只读验证办法（仅 SDK 只读函数） |
|------|--------------|----------------------------------|
| A. 从未显示过内存槽 / 上次槽位状态在重启后丢失 | 最强支持：两次 dump 全项正常仅 ReadDS=1；2026-12-04 同症状经一次写恢复；2026-12-14 成功样本有残留槽 20 | 重复 `ReadDS` 多次（配合 `ReadSU` 轮询到 `SLM_OK`）；记录 `ReadVI`、`ReadGS`、`ReadWL`；若持续 1 且其他项正常，即维持该判读。 |
| B. 面板错误状态未清 | 不支持：`ReadED`/`ReadEDO`/`ReadEO` 全 0；`ReadSU` 就绪；驱动板/选板 ID 可读 | `ReadSU`、`ReadED`/`ReadEDO`/`ReadEO`、`ReadT`/`ReadTD`/`ReadTO` 全量复读并核对位定义；若仍全 0，排除。 |
| C. 驱动板/选板配置异常 | 不支持：两块板 ID、版本、序列号均读到；寻址指纹等于冻结基线 | `ReadSDO`（两块板同时成功才 OK）、`ReadSD`、`ReadSO`、`ReadPS`、`ReadPN`、`ReadVR` 与冻结基线逐项比对。 |
| D. 需先生成显示表 | 不支持：`ReadMR`=1..128、`ReadTC`=0、全表 `ReadMS` 可读；且 `WriteDS` 直接指定槽，不需要显示表 | `ReadMR`/`ReadTC`/`ReadMS(1..128)`；只要与基线一致即排除。 |
| E. video_mode 误判（实际处于 set_grayscale/DVI） | 不支持：`ReadVI` 明确返回 0；`ReadGS` 可读但 0 只说明均匀灰度值，不证明灰度模式 | `ReadVI` 多次复读；必要时仅对比 `ReadDS` 在 `video_mode=0` 与 `ReadGS` 的组合，不做写切换。 |
| F. SDK/进程残留导致读数失真 | 两次 dump 独立进程结果一致，Open/Close 均成功；不支持 | 只读检查 SLMFunc.dll 持有进程数、bench.lock 状态（不改文件）；重跑同一只读 dump 看结果是否逐位一致。 |

只读检查脚本草案（**未运行**，建议在 lead 批准下由人工执行）：

```powershell
# 方案 1：直接复用既有只读 dump（脚本自身只 Open/Read/Close，无写）
.\.venv\Scripts\python.exe -u -X utf8 scripts/slm/panel_state_dump_20261128.py --execute --slm-number 1 --max-table 128 --wait-until-idle 30 --out data/capture/slm_readonly_recheck_20261215

# 方案 2：最小只读 ctypes 探针（伪代码，需新建一次性脚本，不在本次交付范围）
# sdk.SLM_Ctrl_Open(1) -> 0
# sdk.SLM_Ctrl_ReadSU(1) 轮询到 0（SLM_BS=2 视作忙）
# 依次读：ReadVI, ReadGS, ReadDS, ReadWL, ReadMR, ReadTC,
#         ReadMS(1..128), ReadED/EDO/EO, ReadSD/SO/SDO, ReadT/TD/TO,
#         ReadTI, ReadTM
# sdk.SLM_Ctrl_Close(1) -> 0
# 断言：任何写函数符号（Write*）都不出现在脚本调用列表中
```

判读建议：若模式感知门禁（`video_mode=0` 下 ReadDS NG 容忍）可用，则当前两次 dump 已足以证明设备健康证据齐备；无需为“让 ReadDS 变 0”额外上机。

## 6 若必须为门禁让 ReadDS 成功：最小写范围与风险

> 本节只是建议，**没有执行**，且需要用户人工放行后才能实施。

- 目标：让某内存槽处于“已显示”状态，使 `ReadDS` 返回 `0/<slot>`。
- 最小物理范围：仅 SLM #1；不接触 Daheng CCD、不接触激光；取 bench 锁；写后立刻 `ReadDS` 验证并 `SLM_Ctrl_Close`。
- 推荐写集合（与 2026-12-04 已验证的唤醒方式一致）：向一个明确选定的槽写**已知全 0 灰度图案**（`SLM_Ctrl_WriteMI` 写 1200×1920 uint16 全 0），再 `SLM_Ctrl_WriteDS(1, slot)` 显示该槽；写完只读读回 `ReadDS`。因为 `video_mode` 已经是 0，可跳过 `WriteVI`，避免多余写。
- 更窄但**不推荐**的写法：只调 `SLM_Ctrl_WriteDS(1, slot)`，不写图案；虽然可能足以让 ReadDS 成功，但会显示该槽里的**陈旧相位**，光学状态不可预测。
- 注意：`Santec.open()` 会自动执行 `WriteVI`（以及可能的波长写），若用驱动封装则实际写集合大于上述最小值；必须如实记录。
- 风险：全 0 灰度也是**真实的 LCOS 相位改变**，会改变远场光斑/0 级能量；该状态跨进程保持到下次写或断电。必须确认激光关闭/光路安全，且后续采集前必须重新写入实验相位，不能把唤醒图案当作实验相位。目标槽不要与既定相位槽计划冲突（历史槽 20、26、3 均被用过）。
- 人工放行要求：由用户明确同意“在 SLM #1 上执行一次已知全 0 图案的内存写入与显示”，并确认相机/激光状态；执行后保留 open/close 状态、ReadDS 前后值、锁释放证据。

## 7 交付边界

- 本报告为离线排查记录；lead 已补入溯源登记、同步 `report/README.md` 索引，并以 `65bc6c5` 提交。
- 排查阶段未运行任何 `--device` 命令、未调用 SDK 写函数、未开相机/激光；§8 的只读门禁复检同样无写调用。

## 8 lead 后续只读门禁复检（2026-12-15）

- 在确认模式感知门禁脚本 `scripts/slm/panel_double_read_gate_20261204.py` 仅含 `Open`/`Read*`/`Close`（源码中无任何 `Write*` 调用）、且冻结寻址指纹与 2026-12-15 两次 dump 逐位一致后，执行只读复检：

```powershell
.venv\Scripts\python.exe scripts/slm/panel_double_read_gate_20261204.py --out data/capture/panel_gate_readonly_recheck_20261215 --execute
```

- 结果：`GATE_EXIT=2`，`panel_gate.json` 记 `passed=false`、`detail=device unavailable`、`slm_open_status=-10002`、`slm_released=false`、`bench_lock.released=true`。无读取项产生，`ReadDS` 本次未被执行；台面锁已释放，`bench.lock` 不存在。
- 与早先只读 dump 的 `SLM_Ctrl_Open(1)->0` 对比：两次检查经同一 `panel_state_dump_20261128.py::load_sdk` 加载同一绑定，故差异不是 SDK 路径造成的；当前结论为**设备不可达**，需检查 SLM #1 控制器电源/USB 后再做只读状态检查。未重试、未写 SDK、未占用相机/激光。
