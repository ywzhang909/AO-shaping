# hardware_checks 失败个案台账

> **过程记录**，由 `python scripts/report/extract_failure_notes.py --write` 自动生成，勿手改正文条目；
> 补充经验请写回对应的正式报告，再重跑本脚本。
> **不作为现行结论依据**——每条均回链正式报告与设备任务启动脚本。
> 文档状态：历史冻结（个案事实以来源报告为准）。

共 16 条。

## F-20261204-04 B.2 复现结果：不是挂起，是 INCOMPLETE 帧

- **日期**：2026-12-04　**状态**：未标注　**证据密度**：3
- **证据来源**：标题信号
- **来源报告**：[daheng_camera_ae_trigger_fix_20261204.md](../../../hardware_checks/daheng_camera_ae_trigger_fix_20261204.md)
- **设备任务启动脚本**：`tests/ao_shaping/drivers/ccd/daheng/test_auto_exposure_readback_hardware.py`
- **关联排障条目**：T-hardwarechecks-03, T-hardwarechecks-01, T-hardwarechecks-05

相机 A 的 `get_image` **立即返回** `status=-1`（`GxFrameStatusList.INCOMPLETE`，
SDK 报 `RawImage.get_numpy_array: This is a incomplete image`），耗时
0.0005–0.29 s——**不是超时挂起**。相机 B 同循环 60/60 全 `status=0`（SUCCESS），
耗时 ≤0.043 s。

驱动侧的「楔住」观感来源：`DahengCamera.__take_one_shot`（`driver.py` L830–891）
在触发模式按 `trigger_frame_timeout_s` 限时循环，跳过非 SUCCESS 帧；相机 A
持续产 INCOMPLETE 帧时，循环在 deadline 内不断跳过坏帧、最终抛
`CameraError`——这是**有界的、干净的失败路径**，不是无限挂起。

## F-20261204-03 B.1 复现方法

- **日期**：2026-12-04　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[daheng_camera_ae_trigger_fix_20261204.md](../../../hardware_checks/daheng_camera_ae_trigger_fix_20261204.md)
- **设备任务启动脚本**：`tests/ao_shaping/drivers/ccd/daheng/test_auto_exposure_readback_hardware.py`
- **关联排障条目**：T-hardwarechecks-03, T-hardwarechecks-01, T-hardwarechecks-05

最小原始 SDK 循环（不经过驱动），2 台相机 × 60 组 × 软件触发，逐帧记录
`data_stream[0].get_image(timeout=1000)` 的 status、耗时、attempt 次数。
探针 `probe_trigger_repro.py`，四种模式各一进程、硬超时：

- **baseline**：每帧发一次 `trigger_software()` 后取帧；
- **retrigger**：每帧取帧前重发 `trigger_software()`；
- **retry_flush**：`status≠SUCCESS` 时短超时重试至 3 次 + `flush_queue()`；
- **reset_on_open**：开流时清缓存 + `TriggerMode` Off→On 重发。

原始日志：`Temp\opencode\cam_ae_fix_20261204\trig_{baseline,retrigger,retry_flush,reset_on_open}.stdout.txt`。

## F-20261204-02 任务 B：软件触发帧楔住调查

- **日期**：2026-12-04　**状态**：未标注　**证据密度**：13
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[daheng_camera_ae_trigger_fix_20261204.md](../../../hardware_checks/daheng_camera_ae_trigger_fix_20261204.md)
- **设备任务启动脚本**：`tests/ao_shaping/drivers/ccd/daheng/test_auto_exposure_readback_hardware.py`
- **关联排障条目**：T-hardwarechecks-01, T-hardwarechecks-03, T-hardwarechecks-05

### B.1 复现方法

最小原始 SDK 循环（不经过驱动），2 台相机 × 60 组 × 软件触发，逐帧记录
`data_stream[0].get_image(timeout=1000)` 的 status、耗时、attempt 次数。
探针 `probe_trigger_repro.py`，四种模式各一进程、硬超时：

- **baseline**：每帧发一次 `trigger_software()` 后取帧；
- **retrigger**：每帧取帧前重发 `trigger_software()`；
- **retry_flush**：`status≠SUCCESS` 时短超时重试至 3 次 + `flush_queue()`；
- **reset_on_open**：开流时清缓存 + `TriggerMode` Off→On 重发。

原始日志：`Temp\opencode\cam_ae_fix_20261204\trig_{baseline,retrigger,retry_flush,reset_on_open}.stdout.txt`。

### B.2 复现结果：不是挂起，是 INCOMPLETE 帧

相机 A 的 `get_image` **立即返回** `status=-1`（`GxFrameStatusList.INCOMPLETE`，
SDK 报 `RawImage.get_numpy_array: This is a incomplete image`），耗时
0.0005–0.29 s——**不是超时挂起**。相机 B 同循环 60/60 全 `status=0`（SUCCESS），
耗时 ≤0.043 s。

驱动侧的「楔住」观感来源：`DahengCamera.__take_one_shot`（`driver.py` L830–891）
在触发模式按 `trigger_frame_timeout_s` 限时循环，跳过非 SUCCESS 帧；相机 A
持续产 INCOMPLETE 帧时，循环在 deadline 内不断跳过坏帧、最终抛
`CameraError`——这是**有界的、干净的失败路径**，不是无限挂起。

### B.3 三种缓解措施对比

| 模式 | 相机 A 60 组成功率 | 相机 A 最长单帧耗时 | 相机 B 60 组成功率 | 结论 |
|------|------------------|-------------------|------------------|------|
| baseline | **0/60**（3 组后判停，每组均 INCOMPLETE） | 0.2859 s | 60/60 | A 帧帧 INCOMPLETE |
| retrigger | **0/60**（重发触发无效） | 0.2855 s | 60/60 | 触发重发不改变帧丢失 |
| retry_flush | **0/60**（3 次重试 + flush 无效） | 0.2866 s | 60/60 | 重试/冲缓存无效 |
| reset_on_open | **0/60**（开流清计数无效） | 0.2433 s | 60/60 | 开流重置无效 |


…（正文截断，完整证据见来源报告）

## F-20261204-01 设备表

- **日期**：2026-12-04　**状态**：未标注　**证据密度**：9
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[daheng_camera_ae_trigger_fix_20261204.md](../../../hardware_checks/daheng_camera_ae_trigger_fix_20261204.md)
- **设备任务启动脚本**：`tests/ao_shaping/drivers/ccd/daheng/test_auto_exposure_readback_hardware.py`
- **关联排障条目**：T-hardwarechecks-05, T-hardwarechecks-01, T-hardwarechecks-03

| 角色 | cam_id | 型号 | 序列号 | IP | 备注 |
|------|--------|------|--------|----|------|
| 相机 A | 0 | Daheng MER2-507-23GM NIR | FJB24112219 | 169.254.32.101 | 全幅大 payload 下 INCOMPLETE 帧 |
| 相机 B | 1 | Daheng MER2-507-23GM NIR | FJB24112232 | 169.254.220.100 | 与 `drivers/AGENTS.md` 登记的 MER2-507-23GM 一致（2592×1944，2.2 µm） |

两台相机经 `daheng/discovery.py` 的 SDK 枚举确认在线、SDK 就绪；全程单进程
只占一台相机，每轮探针独立进程 + 硬超时，未触碰 SLM、激光、FSM 串口。

## F-20261203-12 4. 最终 pytest 全量结果

- **日期**：2026-12-03　**状态**：未标注　**证据密度**：12
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[dual_spot_fsm_camera_ops_20261203.md](../../../hardware_checks/dual_spot_fsm_camera_ops_20261203.md)
- **设备任务启动脚本**：`tests/ao_shaping/tools/dual_spot_fsm/test_camera_ops_hardware.py`
- **关联排障条目**：T-hardwarechecks-02, T-hardwarechecks-04, T-hardwarechecks-05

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

## F-20261203-11 3.2 自动曝光状态回读不一致（驱动 bug）

- **日期**：2026-12-03　**状态**：未标注　**证据密度**：0
- **证据来源**：标题信号
- **来源报告**：[dual_spot_fsm_camera_ops_20261203.md](../../../hardware_checks/dual_spot_fsm_camera_ops_20261203.md)
- **设备任务启动脚本**：`tests/ao_shaping/tools/dual_spot_fsm/test_camera_ops_hardware.py`
- **关联排障条目**：T-hardwarechecks-04, T-hardwarechecks-02, T-hardwarechecks-05

`enable_auto_exposure(True)` 返回 `True`，原始 `ExposureAuto` 读 `Continuous`，
但 `get_auto_exposure_state()` 报告 `"enabled": false`。驱动侧状态合成错误；
仅报告，不修驱动。

## F-20261203-10 3.1 软件触发帧交付间歇楔住（设备侧）

- **日期**：2026-12-03　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[dual_spot_fsm_camera_ops_20261203.md](../../../hardware_checks/dual_spot_fsm_camera_ops_20261203.md)
- **设备任务启动脚本**：`tests/ao_shaping/tools/dual_spot_fsm/test_camera_ops_hardware.py`
- **关联排障条目**：T-hardwarechecks-05, T-hardwarechecks-02, T-hardwarechecks-04

相机 A（`FJB24112219`）与相机 B（`FJB24112232`）在软件触发
模式下均出现间歇性「`Daheng 触发模式下等待一帧超时`（5 s）」。相机 A 在双相机
序列中 0–1 帧后楔住；相机 B 在临时 pytest 复现 `tmpfull_nocap` 中第 15 帧楔住
（`TMP_FULL_CLOSED nframes=15`），而同一序列在独立探针进程全部通过——**与
`-s`/采集假设无关**（`tmpfull_nocap` 无 `-s` 仍复现）。
根因在设备侧（原始 SDK `get_image` 返回 `status=-1` / 时序偶发），无法从 rig
代码修复。测试自适应判定（完整成功走完整断言，中途楔住走干净失败路径断言：
错误正确上报、超时内返回、关闭干净、无残留线程）。

## F-20261203-09 3. 发现与口径差异

- **日期**：2026-12-03　**状态**：未标注　**证据密度**：5
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[dual_spot_fsm_camera_ops_20261203.md](../../../hardware_checks/dual_spot_fsm_camera_ops_20261203.md)
- **设备任务启动脚本**：`tests/ao_shaping/tools/dual_spot_fsm/test_camera_ops_hardware.py`
- **关联排障条目**：T-hardwarechecks-02, T-hardwarechecks-04, T-hardwarechecks-05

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

## F-20261203-08 G. 临时目录 相机→Processor→Storage 暗场/无效帧链路

- **日期**：2026-12-03　**状态**：未标注　**证据密度**：11
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[dual_spot_fsm_camera_ops_20261203.md](../../../hardware_checks/dual_spot_fsm_camera_ops_20261203.md)
- **设备任务启动脚本**：`tests/ao_shaping/tools/dual_spot_fsm/test_camera_ops_hardware.py`
- **关联排障条目**：T-hardwarechecks-02, T-hardwarechecks-04, T-hardwarechecks-05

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

## F-20261203-07 F. 双相机 60 连续组

- **日期**：2026-12-03　**状态**：未标注　**证据密度**：3
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[dual_spot_fsm_camera_ops_20261203.md](../../../hardware_checks/dual_spot_fsm_camera_ops_20261203.md)
- **设备任务启动脚本**：`tests/ao_shaping/tools/dual_spot_fsm/test_camera_ops_hardware.py`
- **关联排障条目**：T-hardwarechecks-02, T-hardwarechecks-04, T-hardwarechecks-05

**命令（F 用例）：**

```powershell
.\.venv\Scripts\python.exe -m pytest --hardware --import-mode=importlib tests/ao_shaping/tools/dual_spot_fsm/test_camera_ops_hardware.py -q -k test_f_dual_cam_60_groups
```

**结果：** 最终 pytest 全量跑（hwtest4/hwtest5/hwtest6）中 F 均走**完整成功
路径：60/60 组**，无楔住标记（stderr 无 `超时/软件触发/等待一帧`）。

**判定：** ✅ 60 连续组完整单调成功（本轮相机 A 未楔住）；设备级间歇楔住已
自适应处理（见 §3.1）。

## F-20261203-06 E. 错误路径（不存在的 cam_id=2 与二次打开）

- **日期**：2026-12-03　**状态**：未标注　**证据密度**：11
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[dual_spot_fsm_camera_ops_20261203.md](../../../hardware_checks/dual_spot_fsm_camera_ops_20261203.md)
- **设备任务启动脚本**：`tests/ao_shaping/tools/dual_spot_fsm/test_camera_ops_hardware.py`
- **关联排障条目**：T-hardwarechecks-02, T-hardwarechecks-04, T-hardwarechecks-05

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

## F-20261203-05 D. ROI / 曝光 / 自动曝光 / 位深 / 增益（cam_id=1）

- **日期**：2026-12-03　**状态**：未标注　**证据密度**：31
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[dual_spot_fsm_camera_ops_20261203.md](../../../hardware_checks/dual_spot_fsm_camera_ops_20261203.md)
- **设备任务启动脚本**：`tests/ao_shaping/tools/dual_spot_fsm/test_camera_ops_hardware.py`
- **关联排障条目**：T-hardwarechecks-04, T-hardwarechecks-02, T-hardwarechecks-05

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

…（正文截断，完整证据见来源报告）

## F-20261203-04 B. 单相机（cam_id=1，相机 B）

- **日期**：2026-12-03　**状态**：未标注　**证据密度**：28
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[dual_spot_fsm_camera_ops_20261203.md](../../../hardware_checks/dual_spot_fsm_camera_ops_20261203.md)
- **设备任务启动脚本**：`tests/ao_shaping/tools/dual_spot_fsm/test_camera_ops_hardware.py`
- **关联排障条目**：T-hardwarechecks-02, T-hardwarechecks-04, T-hardwarechecks-05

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

## F-20261203-03 A. 枚举

- **日期**：2026-12-03　**状态**：未标注　**证据密度**：9
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[dual_spot_fsm_camera_ops_20261203.md](../../../hardware_checks/dual_spot_fsm_camera_ops_20261203.md)
- **设备任务启动脚本**：`tests/ao_shaping/tools/dual_spot_fsm/test_camera_ops_hardware.py`
- **关联排障条目**：T-hardwarechecks-02, T-hardwarechecks-04, T-hardwarechecks-05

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

## F-20261203-02 2. 各项检查（A–G）

- **日期**：2026-12-03　**状态**：未标注　**证据密度**：27
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[dual_spot_fsm_camera_ops_20261203.md](../../../hardware_checks/dual_spot_fsm_camera_ops_20261203.md)
- **设备任务启动脚本**：`tests/ao_shaping/tools/dual_spot_fsm/test_camera_ops_hardware.py`
- **关联排障条目**：T-hardwarechecks-02, T-hardwarechecks-04, T-hardwarechecks-05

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

…（正文截断，完整证据见来源报告）

## F-20261203-01 摘要

- **日期**：2026-12-03　**状态**：未标注　**证据密度**：4
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[dual_spot_fsm_camera_ops_20261203.md](../../../hardware_checks/dual_spot_fsm_camera_ops_20261203.md)
- **设备任务启动脚本**：`tests/ao_shaping/tools/dual_spot_fsm/test_camera_ops_hardware.py`
- **关联排障条目**：T-hardwarechecks-02, T-hardwarechecks-04, T-hardwarechecks-05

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

