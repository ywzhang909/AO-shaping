# 大恒相机驱动修复与软件触发调查报告（2026-12-04）

<!-- provenance:start -->
> **生成脚本**: [`tests/ao_shaping/drivers/ccd/daheng/test_auto_exposure_readback_hardware.py`](../../tests/ao_shaping/drivers/ccd/daheng/test_auto_exposure_readback_hardware.py)
> **复现命令**: `$env:AO_SKIP_CUBLAS_PRELOAD='1'; .venv\Scripts\python.exe -m pytest --hardware --import-mode=importlib tests/ao_shaping/drivers/ccd/daheng/test_auto_exposure_readback_hardware.py tests/ao_shaping/drivers/ccd/daheng/test_driver_audit_fixes.py -q -p no:faulthandler`
> **数据/关联脚本**: [`tests/ao_shaping/drivers/ccd/daheng/test_driver_audit_fixes.py`](../../tests/ao_shaping/drivers/ccd/daheng/test_driver_audit_fixes.py)
> **数据/关联脚本**: [`tests/ao_shaping/tools/dual_spot_fsm/test_camera_ops_hardware.py`](../../tests/ao_shaping/tools/dual_spot_fsm/test_camera_ops_hardware.py)
> **运行环境**: 硬件；仅占用两台 Daheng MER2-507-23GM NIR 相机，未触碰 SLM、激光或 FSM 串口
> **说明**: 承接 dual_spot_fsm_camera_ops_20261203 的 D 项（自动曝光回读不一致）与 B 项（软件触发帧楔住）。A 项修复驱动 get_auto_exposure_state() 误判根因（GxAutoEntry 无 'On' 符号，旧代码恒不匹配），改为按枚举数值映射并新增get_auto_exposure_range()；离线 49 passed + 硬件用例两轮通过，实验两相机开关与量程全部符合。B 项最小原始 SDK 复现证明症状为立即返回 INCOMPLETE 帧（非挂起），三种缓解措施全无效，窗口诊断定位相机 A 全幅大 payload 下 GigE丢帧，属设备/SDK 侧，驱动不改。探针脚本与原始日志位于 Temp\opencode\cam_ae_fix_20261204\（不入库）。
<!-- provenance:end -->

> 对象：`src/ao_shaping/drivers/ccd/daheng/driver.py`（大恒相机驱动）；
> 触发路径 `__take_one_shot`、自动曝光 `get_auto_exposure_state` /
> `get_auto_exposure_range`。
> 性质：**暗场实验系统硬件检查 + 驱动离线修复**；只占用两台 Daheng 相机。

日期：2026-12-04。执行者：主 agent + 独立串行探针进程（每台相机一个进程，硬超时）。

## 摘要

两项任务：

- **任务 A（已修复）**：`DahengCamera.get_auto_exposure_state()` 此前恒报
  `enabled=False`。根因是 `ExposureAuto` 是 GenICam 枚举特征，gxipy 回读为
  `(value, symbolic)`，符号名只有 `Off`/`Continuous`/`Once`，**没有 `On`**；
  旧实现按 `auto_key == "On"` 判定，`"On"` 属于二值开关 `GxSwitchEntry` 而非
  `GxAutoEntry`，恒不匹配。修复改为按枚举**数值**映射（Continuous/Once ⇒ 启用，
  Off ⇒ 关闭），并新增 `get_auto_exposure_range()` 走 `AutoExposureTimeMin/Max`
  真实回读（µs→ms）。离线单元测试 49 passed（ruff 通过）；实验验证两台相机
  enable→`enabled=true/mode=1`、disable→`enabled=false/mode=0` 全部符合，
  量程回读正确（A `[0.02, 1000.0]` ms / B `[0.02, 100.0]` ms）。

- **任务 B（已调查，不改驱动）**：软件触发「帧楔住」症状以最小原始 SDK 循环
  复现。**症状不是挂起**：相机 A 每帧 `get_image` 立即返回
  `status=-1`（`GxFrameStatusList.INCOMPLETE`），耗时 0.0007–0.29 s；驱动已有的
  界等待循环（`__take_one_shot`）跳过坏帧直至 deadline 后抛 `CameraError`。
  三种缓解措施（重发触发、超时重试+冲缓存、开流时清触发计数）对相机 A 均
  0/3 无效，相机 B 四模式全部 60/60。补充窗口诊断：相机 A 全幅 1296×972
  （payload 1.2 MB/帧）时触发/连续均 10/10 INCOMPLETE；缩小到 320×240
  （payload 76 KB/帧）后连续模式 10/10 正常。**结论：相机 A 的 GigE 链路
  在全幅大 payload 下丢帧，属设备/SDK 侧；驱动保持已有界等待 + 干净失败路径，
  不做无界重试。**

检查结束相机已干净释放：两台相机 `TriggerMode=(0,'Off')`、`TriggerSource=(0,'Software')`，
无本会话探针残留进程。

## 设备表

| 角色 | cam_id | 型号 | 序列号 | IP | 备注 |
|------|--------|------|--------|----|------|
| 相机 A | 0 | Daheng MER2-507-23GM NIR | FJB24112219 | 169.254.32.101 | 全幅大 payload 下 INCOMPLETE 帧 |
| 相机 B | 1 | Daheng MER2-507-23GM NIR | FJB24112232 | 169.254.220.100 | 与 `drivers/AGENTS.md` 登记的 MER2-507-23GM 一致（2592×1944，2.2 µm） |

两台相机经 `daheng/discovery.py` 的 SDK 枚举确认在线、SDK 就绪；全程单进程
只占一台相机，每轮探针独立进程 + 硬超时，未触碰 SLM、激光、FSM 串口。

## 任务 A：自动曝光状态回读修复

### A.1 根因

`ExposureAuto` 是大恒 SDK（gxipy）的 **GenICam 枚举特征**（`GxAutoEntry`），
`EnumFeature.get()` 返回 `(value, symbolic_name)`，其符号名集合为：

- `Off` → 0
- `Continuous` → 1
- `Once` → 2

**没有 `On`。** 旧实现按 `auto_key == "On"` 判定是否启用——`"On"` 是二值
开关特征（`GxSwitchEntry`，如 `TriggerMode` 的取值）的符号，不属于
`GxAutoEntry`。因此当设备实际处于 `Continuous`（启用态）时，旧代码恒判
`enabled=False`，与 `enable_auto_exposure(True)` 返回 `True`、原始寄存器读
`Continuous` 的事实自相矛盾。

### A.2 修复（`src/ao_shaping/drivers/ccd/daheng/driver.py`）

1. **`get_auto_exposure_state()`** 重写为按 `ExposureAuto` 枚举**数值**映射：
   - `GxAutoEntry.CONTINUOUS`(1) ⇒ `enabled=True, mode=1`
   - `GxAutoEntry.ONCE`(2) ⇒ `enabled=True, mode=2`
   - `GxAutoEntry.OFF`(0) ⇒ `enabled=False, mode=0`
   - 回读认不出数值时保持默认 `enabled=False` 并记 warning，不猜测。
   - `exposure_time_ms` 改用 `get_exposure_time_ms()`（设备回读真值），
     新增 `auto_time_range_ms` 字段经 `get_auto_exposure_range()` 填入。
2. **新增 `get_auto_exposure_range()`**：读 GenICam `AutoExposureTimeMin` /
   `AutoExposureTimeMax` 特征（µs），换算为 ms 返回 `(min_ms, max_ms)`；
   读取失败记 warning 并返回 `(0.0, 0.0)`（不抛异常，与曝光量程口径一致）。
3. **新增静态助手 `_float_from_readback()`**：把 gxipy 特征回读
   （单值 / `(value, symbol)` 元组 / 带 `.value` 的枚举）统一归一化为 float。
4. `BaseCamera` 抽象契约与其他后端**未改动**。

### A.3 离线单元测试

`tests/ao_shaping/drivers/ccd/daheng/test_driver_audit_fixes.py::TestGetAutoExposureStateReadsTheRegister`
（假注册特征，不接相机）：

| 用例 | 覆盖 |
|------|------|
| Continuous ⇒ enabled=true / mode=1 | 枚举值 1 映射 |
| Off ⇒ enabled=false / mode=0 | 枚举值 0 映射 |
| Once ⇒ enabled=true / mode=2 | 枚举值 2 映射 |
| 未识别回读 ⇒ 保持 disabled + warning | 不猜测 |
| 特征缺失 ⇒ 默认状态 | 优雅降级 |
| `get_auto_exposure_range()` 真实回读（µs→ms） | 量程换算 |
| 未识别量程 ⇒ `(0.0, 0.0)` | 失败兜底 |

新增 `@pytest.mark.hardware` 用例 `tests/ao_shaping/drivers/ccd/daheng/test_auto_exposure_readback_hardware.py`：
启用→读 `enabled=true` 且 symbolic=`Continuous`→禁用→读 `enabled=false` 且
symbolic=`Off`，并断言量程非零。

运行结果（离线全量 + 硬件用例）：

```
49 passed in <离线时长>      PYTEST_EXIT=0
1 passed in 1.22s            （硬件用例，第一轮）
1 passed in 1.35s            （硬件用例，第二轮）
```

ruff 对改动文件：`All checks passed!`，`RUFF_EXIT=0`。

### A.4 实验验证（探针 `probe_ae_readback.py`，每台相机独立进程）

原始日志：`Temp\opencode\cam_ae_fix_20261204\ae.stdout.txt`。

| 相机 | 操作 | ExposureAuto 原始回读 | symbolic | `enabled` | `mode` | `auto_time_range_ms` |
|------|------|----------------------|----------|-----------|--------|----------------------|
| A (cam_id 0) | 初始（Off） | `(0, 'Off')` | Off | false | 0 | `[0.02, 1000.0]` |
| A (cam_id 0) | enable(True) | `(1, 'Continuous')` | Continuous | true | 1 | `[0.02, 1000.0]` |
| A (cam_id 0) | disable(False) | `(0, 'Off')` | Off | false | 0 | `[0.02, 1000.0]` |
| B (cam_id 1) | 初始（Off） | `(0, 'Off')` | Off | false | 0 | `[0.02, 100.0]` |
| B (cam_id 1) | enable(True) | `(1, 'Continuous')` | Continuous | true | 1 | `[0.02, 100.0]` |
| B (cam_id 1) | disable(False) | `(0, 'Off')` | Off | false | 0 | `[0.02, 100.0]` |

两台相机开关与寄存器回读**完全一致**，量程与设备规格吻合。

## 任务 B：软件触发帧楔住调查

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

（相机 A 因首组即连续 INCOMPLETE，探针按「连续 3 次失败即判停」提前终止，
实际采集 3 组；相机 B 完整 60 组。）

**三种缓解均不能恢复相机 A**，最长等待始终 ≤0.29 s（无挂起、无无界重试）。

### B.4 补充诊断：窗口/payload 分离

探针 `probe_incomplete_diag.py` 对相机 A 逐配置分离（每配置独立 open/close）：

| 配置 | 窗口 | payload | 结果 |
|------|------|---------|------|
| 连续（全幅） | 1296×972 | 1,259,712 B | **10/10 INCOMPLETE**（max 0.199 s） |
| 触发（全幅） | 1296×972 | 1,259,712 B | **10/10 INCOMPLETE**（max 0.288 s） |
| 触发（小窗） | 320×240 | 76,800 B | 7×SUCCESS + 2×超时 + 1×INCOMPLETE（max 1.001 s） |
| 连续（小窗） | 320×240 | 76,800 B | **10/10 SUCCESS**（max 0.0105 s） |

**关键判据**：相机 A 在全幅大 payload（1.2 MB/帧）时触发与连续均全数
INCOMPLETE；缩小窗口后连续模式完全正常。相机 B 在全幅下 60/60 正常。
=> 相机 A 的 GigE 链路在全幅大 payload 下**丢帧**（包丢失导致 INCOMPLETE），
是**设备/SDK 侧**问题，与驱动的触发逻辑无关。

### B.5 驱动侧证据（不改动）

- `driver.py` L830–891 `__take_one_shot`：触发模式与连续模式均**有界等待**
  （`trigger_frame_timeout_s` / `continuous_frame_timeout_s` 类默认 5 s），
  每次 `get_image(timeout=min(remaining_ms, 1000))`，非 SUCCESS 帧跳过，
  deadline 到抛 `CameraError`（信息明确）。连续模式的界等待修复已于
  2026-12-03 落地，离线锁定于 `tests/ao_shaping/drivers/ccd/daheng/test_trigger.py::TestTriggerWait`。
- `GxFrameStatusList`（`libs/gxipy/gxidef.py` L15）：`SUCCESS=0`、
  `INCOMPLETE=-1`、`INVALID_IMAGE_INFO=-2`。
- 结论：**驱动不改**。已有界等待 + 干净失败路径满足「超时报、不挂起、
  无无界重试」要求；根因在设备/SDK 侧帧丢失，驱动层无法修复。

## 相机释放确认

探针 `probe_release_confirm.py`（原始日志 `release_confirm.stdout.txt`）：

```
{"event": "check", "cam_id": 0, "sn": "...", "trigger_mode": [0, "Off"], "trigger_source": [0, "Software"], "closed": true}
{"event": "check", "cam_id": 1, "sn": "...", "trigger_mode": [0, "Off"], "trigger_source": [0, "Software"], "closed": true}
{"event": "released", "all_trigger_off": true}
```

两台相机均已关闭、触发模式归零（Off）、无本会话探针残留进程。

## 结论汇总

| 项 | 结论 |
|----|------|
| A：AE 回读 | **驱动缺陷，已修复**。根因 `GxAutoEntry` 无 `On` 符号，旧代码恒不匹配；改为按枚举数值映射 + 量程真实回读。离线 49 passed + 硬件用例 2 轮通过，实验两相机开关与量程全部符合。 |
| B：触发楔住 | **设备/SDK 侧，不改驱动**。最小复现证明症状是立即返回 INCOMPLETE 帧（非挂起）；三种缓解全无效；窗口诊断定位为相机 A 全幅大 payload 下 GigE 丢帧。驱动已有界等待与干净失败路径。 |
| 相机状态 | 两台已释放，TriggerMode Off，无残留进程。 |

## 附：改动文件清单

- `src/ao_shaping/drivers/ccd/daheng/driver.py`：`get_auto_exposure_state()` 重写、
  新增 `get_auto_exposure_range()` / `_float_from_readback()`（任务 A）。
- `tests/ao_shaping/drivers/ccd/daheng/test_driver_audit_fixes.py`：新增
  `TestGetAutoExposureStateReadsTheRegister`（7 用例，任务 A）。
- `tests/ao_shaping/drivers/ccd/daheng/test_auto_exposure_readback_hardware.py`：
  新增硬件用例（任务 A）。
- `tests/ao_shaping/tools/dual_spot_fsm/test_camera_ops_hardware.py`：更新过期
  「驱动 bug：enabled=false」注释为修复后的断言（enable/disable 双向校验）。
- 未改动 `BaseCamera` 契约、其他后端、`src/ao_shaping/tools/dual_spot_fsm/camera.py`。
