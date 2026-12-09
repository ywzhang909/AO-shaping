# 真机短采集证据（2026-12-08）

范围：`src/ao_shaping/gui/mosquito_tracker/` 新增独立 GUI 的
`sources → detector → worker → UI` 链路。

硬件纪律：本轮只占用 USB(UVC) 与大恒相机做短时串行采集；**未触碰 SLM / 激光**；
每条来源结束都确认相机句柄释放、采集线程退出，无残留占用。两条来源各自独立完成，
未因大恒失败而重跑 USB，也未对任何一台反复重试。

## 1. 硬判据（probe 内置，任一失败非零退出）

`hardware_probe_20261208.py` 现对以下判据做硬断言（失败打印 `CHECK FAIL`，全部收集后抛
`ProbeFailure`，`main` 返回 1）：

- reader 打开成功（`OPEN ok` 且 `opened=True`）；
- reader 有效帧数 `== frames`，帧 `ndim==2`、`dtype==uint8`、各维 > 0，全部帧 shape/dtype 一致；
- `exposure_ms` 非 `None` 且 `> 0`（在句柄仍打开时回读）；
- `frames > bg_frames`；
- reader `handle_released=True`；
- worker 每轮进入 `running` 且 `exposure_ms` 非 `None`、`>0`，运行中已有最新帧；
- 每轮停止后 `generation` 递增、`latest()` 为 `None`、UI `center/target/dx/dy` 全部为 `--`；
- `worker.shutdown()` 后 `thread_alive=False`、`latest()` 为 `None`。

## 2. USB(UVC)

命令（完整 stdout+stderr 保存到日志）：

```powershell
.\.venv\Scripts\python.exe tests\ao_shaping\gui\mosquito_tracker\hardware_probe_20261208.py --kind usb --target 0 --frames 16 --bg-frames 12 --worker-seconds 2 *> tests\ao_shaping\gui\mosquito_tracker\hardware_usb_20261208.log
```

退出码：`USB_EXIT=0`。日志文件：`tests/ao_shaping/gui/mosquito_tracker/hardware_usb_20261208.log`
（73 行，含驱动日志与 ANSI 着色，以下只逐字引用 probe 输出的行号）。

逐字片段（行号前缀为日志行号）：

```text
51|[2026-12-08T23:56:08] OPEN ok usb:0 elapsed=0.754s
52|[2026-12-08T23:56:08] EXPOSURE readback_ms=31.25
53|[2026-12-08T23:56:08] FRAME shape=(480, 640) dtype=uint8 n=16/16 read_ms_mean=32.9
54|FRAME stats min=0 max=8 mean=3.04 tail_mean=3.02
55|BACKGROUND frozen shape=(480, 640) dtype=uint8 frames=12
56|ANALYZE frame=12 valid=True reason='' detections=0 confirmed=0 target=None delta=None center=(319.5, 239.5)
60|DETECT summary confirmed_total=0 target_frames=0 invalid_frames=0 analyzed=4
61|[2026-12-08T23:56:08] CLOSE reader opened=True handle_released=True
63|[2026-12-08T23:56:10] WORKER status='running' message='运行中' generation=1 exposure_ms=31.25 background=12/12
66|[2026-12-08T23:56:12] STOP labels status='未连接' center='--' target='--' dx='--' dy='--' generation 1->2
71|[2026-12-08T23:56:16] STOP labels status='未连接' center='--' target='--' dx='--' dy='--' generation 3->4
72|[2026-12-08T23:56:16] WORKER shutdown done thread_alive=False
73|[2026-12-08T23:56:16] DONE
```

（行 60 为 `DETECT summary ...`；`ANALYZE` 行 12–15 全为 `valid=True detections=0`，
空场无假目标。日志中无 `CHECK FAIL` / `READER ERROR` / `PROBE FAIL`。）

## 3. 大恒

命令：

```powershell
.\.venv\Scripts\python.exe tests\ao_shaping\gui\mosquito_tracker\hardware_probe_20261208.py --kind daheng --target 1 --frames 16 --bg-frames 12 --worker-seconds 2 *> tests\ao_shaping\gui\mosquito_tracker\hardware_daheng_20261208.log
```

退出码：`DAHENG_EXIT=0`。日志文件：
`tests/ao_shaping/gui/mosquito_tracker/hardware_daheng_20261208.log`（85 行）。

逐字片段（行号前缀为日志行号）：

```text
63|[2026-12-08T23:56:41] OPEN ok daheng:1 elapsed=0.547s
64|[2026-12-08T23:56:41] EXPOSURE readback_ms=0.047
65|[2026-12-08T23:56:41] FRAME shape=(240, 320) dtype=uint8 n=16/16 read_ms_mean=10.7
66|FRAME stats min=0 max=1 mean=0.02 tail_mean=0.02
67|BACKGROUND frozen shape=(240, 320) dtype=uint8 frames=12
68|ANALYZE frame=12 valid=True reason='' detections=0 confirmed=0 target=None delta=None center=(159.5, 119.5)
72|DETECT summary confirmed_total=0 target_frames=0 invalid_frames=0 analyzed=4
73|[2026-12-08T23:56:41] CLOSE reader opened=True handle_released=True
75|[2026-12-08T23:56:42] WORKER status='running' message='运行中' generation=1 exposure_ms=0.047 background=12/12
78|[2026-12-08T23:56:44] STOP labels status='未连接' center='--' target='--' dx='--' dy='--' generation 1->2
83|[2026-12-08T23:56:47] STOP labels status='未连接' center='--' target='--' dx='--' dy='--' generation 3->4
84|[2026-12-08T23:56:47] WORKER shutdown done thread_alive=False
85|[2026-12-08T23:56:47] DONE
```

（行 72 为 `DETECT summary ...`；`ANALYZE` 行 12–15 全为 `valid=True detections=0`，
空场无假目标。日志中无 `CHECK FAIL` / `READER ERROR` / `PROBE FAIL`。）

## 4. 结论

- 两条来源 `USB_EXIT=0`、`DAHENG_EXIT=0`，全部硬判据通过。
- 实测：USB `(480, 640)` uint8 / 曝光 `31.25 ms`；大恒 `(240, 320)` uint8 / 曝光 `0.047 ms`。
- 两者 reader 均 `handle_released=True`；worker 两轮 `generation` 递增（1→2、3→4），
  停止后 UI 读数清空，`thread_alive=False`。
- 本轮结束无相机残留占用；未打开 SLM / 激光，也未修改 `dual_spot_fsm` 控制链路。
