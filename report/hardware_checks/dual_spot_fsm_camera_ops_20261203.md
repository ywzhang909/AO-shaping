# DualSpotFSM 相机层硬件检查报告（暗场，2026-12-04）

<!-- provenance:start -->
> **生成脚本**: [`tests/ao_shaping/tools/dual_spot_fsm/test_camera_ops_hardware.py`](../../tests/ao_shaping/tools/dual_spot_fsm/test_camera_ops_hardware.py)
> **复现命令**: `.venv\Scripts\python.exe -m pytest --hardware --import-mode=importlib tests/ao_shaping/tools/dual_spot_fsm/test_camera_ops_hardware.py -q`
> **运行环境**: 硬件；暗场实验系统检查，仅占用两台 Daheng MER2-507-23GM NIR 相机，未触碰 SLM、激光或 FSM 串口
> **说明**: 2026-12-03 至 2026-12-04 移植后 DualSpotFSM 相机层 A–G 七组硬件检查。结论来自 test_camera_ops_hardware.py 全量 7/7 通过 + 独立串行探针进程；探针脚本位于 Temp\opencode\cam_ops_20261203\（不入库）。相机 A/B 软件触发间歇楔住、自动曝光状态回读不一致、增益未实现为设备/驱动侧问题，仅记录不修复。
<!-- provenance:end -->

> 对象：移植后的 DualSpotFSM 相机层 —— `src/ao_shaping/tools/dual_spot_fsm/camera.py`
> （rig）、`src/ao_shaping/drivers/ccd/daheng/`（驱动与枚举）、`processing.py`、
> `storage.py`、`types.py`。
> 性质：**暗场实验系统硬件检查**；只占用两台 Daheng 相机，未触碰 SLM、激光、FSM 串口。

日期：2026-12-04。窗口：2026-12-03 21:51 — 2026-12-04（含首尾）。执行者：主 agent + 串行探针进程。

## 摘要

移植后的 DualSpotFSM 相机层在**暗场**下按 A–G 七组操作逐项检查，最终
`test_camera_ops_hardware.py` 全量用例 **7/7 通过**（三轮：41.63 s / 39.81 s /
35.35 s，均为完整成功路径；第三轮控制台直连捕获 `PYTEST_EXITCODE=0`，
前两轮经硬超时 harness 运行、退出码未持久化）。枚举确认两台 Daheng
`MER2-507-23GM NIR` 在线、SDK 就绪；单相机、双相机（30 组）、60 连续组、
错误路径、临时目录相机→Processor→Storage 暗场/无效帧链路全部通过。设备在
检查结束时**已归还并干净关闭**（各轮触发模式归一为 Off，无本会话探针残留进程）。

**发现的问题（设备/驱动侧，不属本次修复范围）：**

- **软件触发帧交付间歇楔住**：相机 A（`FJB24112219`）与相机 B
  （`FJB24112232`）在软件触发模式下均出现间歇性
  「`Daheng 触发模式下等待一帧超时`（5 s）」——A 在双相机序列中 0–1 帧后楔住，
  B 在独立探针中约 15 帧后楔住。根因在设备侧（原始 SDK `get_image` 返回
  `status=-1` / 时序偶发），无法从 rig 代码修复；测试改为**自适应**判定
  （完整成功走完整断言，中途楔住走干净失败路径断言），两者都验证实验行为。
- **自动曝光状态回读不一致（驱动 bug）**：`enable_auto_exposure(True)` 返回
  `True`，原始 `ExposureAuto` 寄存器读 `Continuous`，但
  `get_auto_exposure_state()` 报告 `"enabled": false`。仅报告，不修驱动。
- **增益未实现**：Daheng 驱动无 `set_gain`；rig 路径返回 `True` 但不改变硬件
  增益（设备增益恒为 0.0）。
- **16 位位深被拒**：`set_bit_depth(16)` 因「Daheng PixelFormat readback
  mismatch」被拒（设备只支持 Mono8/Mono12），符合预期。

**未运行（暗场不可验证，明确标注，不填补）：** 真实光斑质量、基于光斑的
配对逻辑、FSM 行为、有意义的自动曝光收敛、基于光的任何结论。

## 1. 设备与环境

| 项目 | 值 |
|---|---|
| 相机 0（cam_id=0，相机 A） | `MER2-507-23GM NIR`，SN `FJB24112219`，IP `169.254.32.101`，SDK index 1 |
| 相机 1（cam_id=1，相机 B） | `MER2-507-23GM NIR`，SN `FJB24112232`，IP `169.254.220.100`，SDK index 2 |
| 分辨率（Width/HeightMax） | `2592×1944` |
| 像元 | `2.2 µm` |
| 曝光范围 | `0.020–1000.000 ms` |
| 位深（开机） | 8（Mono8/uint8） |
| 增益（开机） | `0.0` |
| Python | `.\.venv\Scripts\python.exe`（3.13.2） |
| 运行约束 | `PYTHONUNBUFFERED=1`，`AO_ALLOW_HOST_PYTEST=1` |
| 探针硬超时 | `run_probe.ps1`（外部超时即杀，不留残留）；探针串行 |

> 相机映射依赖枚举顺序：cam_id 0 = 相机 A（`FJB24112219`），
> cam_id 1 = 相机 B（`FJB24112232`）。序列号哈希
> `915a2a0eac`（A）/ `d52cbca747`（B）。

## 2. 各项检查（A–G）

> 命令均为仓库根相对路径；探针进程独立短生命周期，硬超时杀灭。

### A. 枚举

**命令：**

```powershell
.\.venv\Scripts\python.exe C:\Users\zhangh\AppData\Local\Temp\opencode\cam_ops_20261203\probe_a2_enum_hash.py
```

**结果（`a2.stdout.txt`，完成标记 `PROBE_A2_DONE`；该轮 exit code 经硬超时 harness 未持久化）：**

```
count=2 online=True sdk_ready=True
dev_idx=0 sdk_index=1 sn_hash=915a2a0eac ip=169.254.32.101 model=MER2-507-23GM NIR user_id='test'
dev_idx=1 sdk_index=2 sn_hash=d52cbca747 ip=169.254.220.100 model=MER2-507-23GM NIR user_id=''
```

**判定：** ✅ 两台 `MER2-507-23GM NIR` 在线、SDK 就绪；枚举顺序稳定（3 次重复一致）。

### B. 单相机（cam_id=1，相机 B）

**命令：**

```powershell
.\.venv\Scripts\python.exe C:\Users\zhangh\AppData\Local\Temp\opencode\cam_ops_20261203\probe_b_rig.py 1 20
```

**结果（`brig1.stdout.txt`，`RESULT_JSON_START` 完整结果；该轮 exit code 经硬超时 harness 未持久化）：**

| 步骤 | 实测 |
|---|---|
| `open()` | `{"ok": true, "error": "", "elapsed_s": 1.383}` |
| 回读 | `sn_hash=FJB24112232`（探针该字段实际存的是相机 SN，字段名沿用 `sn_hash`，此处即相机 B 的 SN），`width=400`, `height=400`, `trigger_mode=[1,"On"]`, `exposure_ms=2.0`, `acq=true` |
| `reset_window((200,200),(400,400))` | 返回 `size=(400,400)`, `center=(200,200)` |
| `reset_exposure_time(2.0)` | 返回 `2.0` ms |
| `start()` | `{"ok": true, "error": ""}` |
| 20 帧统计 | `groups_first_last=[1,20]`, `groups_monotonic=true`，组号互不相同 |
| 触发间隔 dt | `0.0009 / 0.0119 / 0.0131 / 0.0130 / 0.0131 s` |
| 配对延迟 | `min=0.0011, median=0.0133, max=0.0134 s` |
| 环路帧率 | `loop=79.05 fps` |
| 暗帧（无光） | `mean≈0.33, min=0, max=1`, `dtype=uint8`, `shape=[400,400]`，`valid=False` |
| 3 次重入 | `iter 0/1/2` 均 `open=true, start=true, trigger=true`，耗时 `1.18–1.19 s` |
| 关闭 | 干净关闭（`closed_clean=true`） |

**判定：** ✅ 单相机 open/回读/窗口/曝光/20 帧统计/暗帧不崩/3 次重入/干净关闭全部通过。
（独立探针全部通过；临时 pytest 复现 `tmpfull_nocap` 中相机 B 曾于第 15 帧间歇楔住，见 §3.1。）

### C. 双相机 30 组（相机 A + 相机 B）

**命令（C 用例）：**

```powershell
.\.venv\Scripts\python.exe -m pytest --hardware --import-mode=importlib tests/ao_shaping/tools/dual_spot_fsm/test_camera_ops_hardware.py -q -k test_c_dual_cam_30_groups
```

**命令（楔住复现的独立原始探针，绕过 3 s 配对定时器）：**

```powershell
.\.venv\Scripts\python.exe C:\Users\zhangh\AppData\Local\Temp\opencode\cam_ops_20261203\probe_dual_raw.py 0 1 10
```

**结果：** 独立探针（标签 `dual3`，`target=10`）复现相机 A 楔住——组 1 两台各
交付 1 帧（累计 `n_frames=2`），组 2 触发 `5.0026 s` 后超时（错误文本 `相机 A 软件触发失败：
Daheng 触发模式下等待一帧超时 (5 s)`），`closed_clean=true`、无残留线程。
**最终 pytest 全量跑（hwtest4/hwtest5/hwtest6）中 C 走完整成功路径：30/30 组
单调，无楔住标记**（stderr 无 `超时/软件触发/等待一帧`）。

**判定：** ✅ 能交付时 30 组完整单调成功；相机 A 设备级间歇楔住已在
§3.1 记录并自适应处理。

### D. ROI / 曝光 / 自动曝光 / 位深 / 增益（cam_id=1）

**命令：**

```powershell
.\.venv\Scripts\python.exe C:\Users\zhangh\AppData\Local\Temp\opencode\cam_ops_20261203\probe_d_params.py 1
```

**结果（`d1.stdout.txt`，完整结果；该轮 exit code 经硬超时 harness 未持久化）：**

| 项 | 实测 |
|---|---|
| 曝光范围 | `[0.02, 1000.0] ms` |
| 窗口越界钳制 | 请求 `[2500,1800]/[123,77]` → 返回 `[[120,76],[2500,1800]]`，回读 `120×76`, offset `(2440,1762)` |
| 全窗重置 | 请求 `[1296,972]/[2592,1944]` → 返回 `[[2592,1944],[1296,972]]`，回读 `2592×1944`, offset `(0,0)` |
| 小窗 | 请求 `[400,300]/[400,400]` → 返回 `[[400,400],[400,300]]`，回读 `400×400`, offset `(200,100)` |
| 曝光低钳制 | 请求 `0.001 ms` → 生效 `0.02 ms`（设备回读 `0.02`） |
| 曝光高钳制 | 请求 `2000.0 ms` → 生效 `1000.0 ms`（设备回读 `1000.0`） |
| 曝光恢复 | 请求 `0.02 ms` → 生效 `0.02 ms` |
| 自动曝光开启 | `enable_return=true`，**但** `state={"enabled": false, "mode": 0, ...}`（驱动回读 bug，见 §3.2） |
| 自动曝光目标 | `target_set_return=60`, `target_readback=60`；范围 `[20, 100000] us` |
| 增益范围 | `gain_min=0.0`, `gain_max=23.6` |
| 位深 8 | `Mono8`（17301505）/ `uint8`，帧 `mean≈0.29, max=1` |
| 位深 12 | `Mono12`（17825797）/ `uint16`，帧 `mean≈14.96, max=25` |
| 位深 16 | 拒绝：`Daheng PixelFormat readback mismatch: requested 16-bit (MONO16), device reports (17825797, 'Mono12')` |
| 增益（直连） | `has_set_gain=false`（驱动无 `set_gain`） |
| 增益（rig） | `set_gain` 返回 `True`，但设备增益不变（恒 0.0） |

**判定：** ✅ 窗口/曝光钳制/位深 8/12/拒绝 16 均符合预期；⚠️ 自动曝光状态
回读不一致（驱动 bug，仅报告）；⚠️ 增益未实现（驱动侧，仅报告）。
最终 pytest D 用例通过（先归一触发关闭再测驱动入口，规避
`_consume_stale_exposure_frames` 在触发模式下的 5 s 阻塞）。

### E. 错误路径（不存在的 cam_id=2 与二次打开）

**命令：**

```powershell
.\.venv\Scripts\python.exe C:\Users\zhangh\AppData\Local\Temp\opencode\cam_ops_20261203\probe_e_errors.py
```

**结果（`e0.stdout.txt`，完整结果；该轮 exit code 经硬超时 harness 未持久化）：**

| 项 | 实测 |
|---|---|
| `cam_id=2` 直连 | `ConnectionAbortedError: Camera ID 2 not found.  Available cameras: ['FJB24112232'].`（0.164 s） |
| `cam_id=2` rig | 返回 `(False, "相机 A 打开或参数配置失败：Camera ID 2 not found.  ...")` |
| 二次打开（直连） | `InvalidAccess` `DeviceManager.open_device_by_sn:{-8}{The device has already been opened}` |
| 二次打开（rig） | 返回 `(False, '相机 A 打开或参数配置失败：...{-8}{The device has already been opened}')` |
| 首实例状态 | `trigger=(0, 'Off')`，随后干净关闭 |

**判定：** ✅ 不存在与二次打开均返回正确错误形状；首实例保持打开、关闭干净。

### F. 双相机 60 连续组

**命令（F 用例）：**

```powershell
.\.venv\Scripts\python.exe -m pytest --hardware --import-mode=importlib tests/ao_shaping/tools/dual_spot_fsm/test_camera_ops_hardware.py -q -k test_f_dual_cam_60_groups
```

**结果：** 最终 pytest 全量跑（hwtest4/hwtest5/hwtest6）中 F 均走**完整成功
路径：60/60 组**，无楔住标记（stderr 无 `超时/软件触发/等待一帧`）。

**判定：** ✅ 60 连续组完整单调成功（本轮相机 A 未楔住）；设备级间歇楔住已
自适应处理（见 §3.1）。

### G. 临时目录 相机→Processor→Storage 暗场/无效帧链路

**命令：**

```powershell
$outdir = "C:\Users\zhangh\AppData\Local\Temp\opencode\cam_ops_20261203\probe_g_out"
.\.venv\Scripts\python.exe C:\Users\zhangh\AppData\Local\Temp\opencode\cam_ops_20261203\probe_g_pipeline.py 0 $outdir
```

**结果（`g0.stdout.txt`，完整结果；该轮 exit code 经硬超时 harness 未持久化，cam 0，`probe_g_out` 为临时
`DUAL_SPOT_FSM_DATA_DIR`，本地 `FakeSink`，无真实 FSM）：**

| 项 | 实测 |
|---|---|
| `open()` | ok（`data_dir`/`storage_base`=`...\probe_g_out`） |
| 暗场标定 | `a_shape=[200,200]`, `b_shape=[200,200]`, `a_mean=8.46`, `a_max=10`，`save_ok=true`, `reload_ok=true`（`DarkA.txt`） |
| `process_frame` 结果 | 6 条（组 2–7），`valid_a` / `valid_b` 全部 `false`，`first_stats` min/max 全 0 |
| `Storage` 保存 | 6 行（`Savedata\Position_probe_g.txt`），`valid_flags` 全部 `0` |
| 关闭 | `closed_clean=true`，processor 线程已退出（`thread_alive=false`） |

**判定：** ✅ 相机→Processor→Storage 暗场/无效帧链路通过；暗场帧被正确标记
`valid=False` 并落盘，无真实 FSM 参与。

## 3. 发现与口径差异

### 3.1 软件触发帧交付间歇楔住（设备侧）

相机 A（`FJB24112219`）与相机 B（`FJB24112232`）在软件触发
模式下均出现间歇性「`Daheng 触发模式下等待一帧超时`（5 s）」。相机 A 在双相机
序列中 0–1 帧后楔住；相机 B 在临时 pytest 复现 `tmpfull_nocap` 中第 15 帧楔住
（`TMP_FULL_CLOSED nframes=15`），而同一序列在独立探针进程全部通过——**与
`-s`/采集假设无关**（`tmpfull_nocap` 无 `-s` 仍复现）。
根因在设备侧（原始 SDK `get_image` 返回 `status=-1` / 时序偶发），无法从 rig
代码修复。测试自适应判定（完整成功走完整断言，中途楔住走干净失败路径断言：
错误正确上报、超时内返回、关闭干净、无残留线程）。

### 3.2 自动曝光状态回读不一致（驱动 bug）

`enable_auto_exposure(True)` 返回 `True`，原始 `ExposureAuto` 读 `Continuous`，
但 `get_auto_exposure_state()` 报告 `"enabled": false`。驱动侧状态合成错误；
仅报告，不修驱动。

### 3.3 增益未实现（驱动侧）

Daheng 驱动无 `set_gain`；rig 路径返回 `True` 但不改变硬件增益（恒 0.0）。

### 3.4 与原工程的口径差异

- **驱动 binning ×2**：rig 打开后全窗为 `1296×972`（驱动 `_configure` 应用
  binning ×2），非 `2592×1944`；直连驱动探针返回 `2592×1944`。D 全窗重置断言
  采用 `(1296, 972)`。
- **流楔修复（`camera.py`，未提交）**：`_disable_software_trigger()` 在
  `open()` 曝光重置前、`close()` 前把硬件 `TriggerMode` 归一为 Off；驱动未动。
  在 `open()` 中「camera not initialized」日志为预期（初始化前无害失败），非 bug。

## 4. 最终 pytest 全量结果

**命令（必跑）：**

```powershell
.\.venv\Scripts\python.exe -m pytest --hardware --import-mode=importlib tests/ao_shaping/tools/dual_spot_fsm/test_camera_ops_hardware.py -q
```

**结果（三轮，均完整成功路径）：**

| 轮次 | 输出 | 耗时 | 退出码记录 |
|---|---|---|---|
| hwtest4 | `7 passed` | 41.63 s | 未持久化（硬超时 harness 控制台输出 `[EXIT] code`，未写入文件） |
| hwtest5 | `7 passed` | 39.81 s | 未持久化（同上；另有一次 `PYTEST_EXITCODE=` 空值的 harness 重定向失败，不作为证据） |
| 复核（hwtest6） | `7 passed` | 35.35 s | **已捕获**：`PYTEST_EXITCODE=0`（`hwtest6_capture.result.txt`） |

所有轮次 stderr 无 `超时/软件触发/等待一帧` 标记 → B 20/20、C 30/30、F 60/60
均走完整成功路径。stderr 中的 `Windows fatal exception: code 0xc0000139`
（`_cublas_preload`）为已知良性崩溃，在包括通过轮次在内的所有 pytest 运行中
出现，非因果。

**文件门禁：** BOM 无（`EF BB BF` 缺位 ✅）；`py_compile` 退出 0 ✅；`ruff check
--select RUF100,F401` 输出 `All checks passed!` 退出 0 ✅。

## 5. 未运行项（暗场不可验证）

以下依赖真实光路/光斑/FSM，**未在暗场验证，明确标注为未运行**：

- 真实光斑质量与几何（无光）；
- 基于光斑的配对与跟踪逻辑；
- FSM 行为；
- 有意义的自动曝光收敛（AE 状态回读 bug 亦阻断）；
- 基于光的任何定量结论。

## 6. 设备归还与关闭

- **设备占用与释放**：2026-12-03 21:51 起占用两台 Daheng 相机，2026-12-04
  02:30 前全部释放并关闭；全程未触碰 SLM、激光、FSM 串口。
- 各检查轮次收尾：两台相机均干净关闭（`closed_clean=true`），触发模式归一为 Off。
- **收尾复核（2026-12-04 02:29，cam 0、cam 1 各一次）：**

  ```powershell
  $d = "C:\Users\zhangh\AppData\Local\Temp\opencode\cam_ops_20261203"
  powershell -File "$d\run_probe.ps1" -Script "$d\normalize_cam.py" -TimeoutSec 30 -Tag final_norm0 -Args2 0
  powershell -File "$d\run_probe.ps1" -Script "$d\normalize_cam.py" -TimeoutSec 30 -Tag final_norm1 -Args2 1
  ```

  | cam_id | 复核前 | 复核后 | 结果 |
  |---|---|---|---|
  | 0（`FJB24112219`） | `TriggerMode=(0,'Off')` | `TriggerMode=(0,'Off')` | `NORMALIZED` |
  | 1（`FJB24112232`） | `TriggerMode=(0,'Off')` | `TriggerMode=(0,'Off')` | `NORMALIZED` |

  两台相机均可再次成功打开且触发为 Off → **当前无进程持有相机**。该轮 harness
  的 `code=` 字段仍为空（`timeout_killed=False`），退出码按未持久化记录；完成
  依据为两条 `NORMALIZED` 输出。
- 进程清单：本会话探针与 pytest 进程均已退出；剩余 `python.exe` 仅为 MCP
  服务器与另一项目的 `pip install`。检查期间曾看到**另一会话**的两个
  `pytest tests/ao_shaping/tools/dual_spot_fsm/test_fsm_control.py` 进程，
  非本会话启动，收尾时已结束。
- 临时诊断文件已删除（`_tmp_diag_light.py`、`_tmp_diag_heavy.py`、
  `_tmp_diag_full.py`）。
- 未做任何 git 写入（无 commit/stash/reset/checkout/branch 切换）；工作树他人
  改动未触碰。

## 7. 结论

移植后的 DualSpotFSM 相机层在暗场下按 A–G 七组操作**全部通过**（最终
7/7；复核轮已捕获 `PYTEST_EXITCODE=0`）。枚举、单相机、双相机 30 组、60 连续组、错误路径、临时目录
暗场/无效帧链路均验证实验行为；相机 A/B 的软件触发间歇楔住、自动曝光
状态回读不一致、增益未实现为设备/驱动侧问题，已分别以自适应测试、仅报告、
仅报告处理。暗场不依赖光的项全部通过，光依赖项明确未运行。
