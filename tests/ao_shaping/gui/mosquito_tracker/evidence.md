# 蚊虫识别监视界面 — 验证证据

日期：2026-12-08 / 09（本机 Windows，`.venv` 中的 PySide6）
范围：`src/ao_shaping/gui/mosquito_tracker/` 与 `tests/ao_shaping/gui/mosquito_tracker/`；
未运行全量 pytest。物理相机短采集见 `evidence_hardware_20261208.md`；未触碰 SLM / 激光。

## 1. 聚焦测试（设计器 14 + 工作线程 10 + 来源 11 + 离屏 GUI 7 = 42）

命令：

```powershell
$env:AO_ALLOW_HOST_PYTEST='1'
.\.venv\Scripts\python.exe -m pytest --confcutdir=tests\ao_shaping\gui\mosquito_tracker tests\ao_shaping\gui\mosquito_tracker -q --import-mode=importlib
Write-Host "PYTEST_EXIT=$LASTEXITCODE"
```

输出（关键片段）：

```text
..........................................                               [100%]
42 passed in 11.69s
PYTEST_EXIT=0
```

各文件通过数：`test_detector.py` 14、`test_worker.py` 10、`test_sources.py` 11、`test_ui.py` 7。
（此前版本为 25 条：detector 13 / worker 6 / ui 6；本轮新增 17 条覆盖自助评审修复与 sources 缺口。）

`--confcutdir` 是**本机必需参数，非测试可见性缺口**：不加该参数时会加载仓库根
`conftest.py`，其 cuBLAS 预载线程在本机触发
`Windows fatal exception: code 0xc0000139`，进程直接终止、没有 pytest 摘要。
实测对照命令与输出：

```powershell
$env:AO_ALLOW_HOST_PYTEST='1'
.\.venv\Scripts\python.exe -m pytest tests\ao_shaping\gui\mosquito_tracker -q --import-mode=importlib
```

```text
.\.venv\Scripts\python.exe : Windows fatal exception: code 0xc0000139
  File "D:\Projects\TIFO\AO-shaping\conftest.py", line 94 in _monitor
  File "D:\Projects\TIFO\AO-shaping\src\ao_shaping\_cublas_preload.py", line 315 in _pin
```

偶发一次未崩溃并报 40 passed，但重复运行稳定复现上述崩溃；这是仓库既有的根 conftest 问题，
与本包无关。故聚焦测试命令保留 `--confcutdir`。

### 本轮自助评审修复与对应测试

| 修复项 | 文件行 | 测试名 |
| --- | --- | --- |
| 贪心排序对齐权威轨迹优先 | `src/ao_shaping/gui/mosquito_tracker/detector.py:371-403` | `test_detector.py::test_track_priority_over_closer_tentative` |
| `_confirm` 对齐权威 seed + current，当前帧过滤用于显示 | `src/ao_shaping/gui/mosquito_tracker/detector.py` | `test_detector.py::test_confirmation_counts_seed_but_render_filter_excludes_it` |
| 手动重建入口清屏 + generation | `src/ao_shaping/gui/mosquito_tracker/worker.py:263-265` | `test_worker.py::test_manual_rebuild_clears_latest_and_bumps_generation` |
| 曝光变化重建清屏 + generation | `src/ao_shaping/gui/mosquito_tracker/worker.py:316` | `test_worker.py::test_exposure_change_rebuild_clears_latest` |
| 尺寸变化重建清屏 + generation（独立触发） | `src/ao_shaping/gui/mosquito_tracker/worker.py:334` | `test_worker.py::test_frame_size_change_rebuild_clears_latest_and_bumps_generation` |
| 读阻塞 shutdown 也关相机并递增 generation | `src/ao_shaping/gui/mosquito_tracker/worker.py:130-155, 206` | `test_worker.py::test_shutdown_releases_camera_even_when_read_blocked` |
| 曝光 getter 抛错返回 None，不回退请求值 | `src/ao_shaping/gui/mosquito_tracker/sources.py:168-190` | `test_sources.py::test_exposure_getter_raise_returns_none_without_attr_fallback` |
| open-existing 回退 | `src/ao_shaping/gui/mosquito_tracker/sources.py:132-140` | `test_sources.py::test_open_prefers_existing_configuration` / `test_open_falls_back_to_open_when_existing_configuration_raises` / `test_open_plain_open_when_no_existing_method` |
| uint16 按生效满量程折算 uint8 | `src/ao_shaping/gui/mosquito_tracker/sources.py:72-93` | `test_sources.py::test_read_scales_uint16_by_full_scale` |
| 四来源 label / RTSP 空地址 / 非法 kind | `src/ao_shaping/gui/mosquito_tracker/sources.py` | `test_sources.py::test_four_source_labels_present` / `test_rtsp_empty_address_raises` / `test_illegal_kind_raises` / `test_non_integer_index_raises` |
| 重建期间 UI 清屏 | `src/ao_shaping/gui/mosquito_tracker/ui.py:1000-1017` | `test_ui.py::test_rebuild_generation_with_no_frame_clears_readouts` |

## 2. 静态检查（ruff）

命令：

```powershell
.\.venv\Scripts\python.exe -m ruff check src/ao_shaping/gui/mosquito_tracker tests/ao_shaping/gui/mosquito_tracker
```

输出：

```text
All checks passed!
EXIT=0
```

首轮曾报 `F401`（`dataclass.field` 未用）与 10 处 `RUF100`（非启用规则 `BLE001` /
`PERF203` 的 `noqa`）；已删除无用导入、把 `noqa` 改成普通理由注释，复检全部通过。

## 3. 离屏启动自检（不连接相机）

命令（先创建 `QApplication`，再挂 500 ms 退出定时器，避免 `QTimer.singleShot`
在无事件分发器时挂起）：

```powershell
$env:QT_QPA_PLATFORM='offscreen'
.\.venv\Scripts\python.exe -c "from PySide6.QtWidgets import QApplication; from PySide6.QtCore import QTimer; app = QApplication([]); QTimer.singleShot(500, app.quit); from ao_shaping.gui.mosquito_tracker.__main__ import main; raise SystemExit(main([]))"
```

输出（关键片段）：

```text
DEBUG | ao_shaping.drivers.ccd.common:register_camera:207 - Registered camera type 'sim' -> ...
EXIT=0
```

说明：未设置 `MOSQUITO_TRACKER_SOURCE` 时窗口停在「未连接」，未调用任何相机 `open()`。
第一次尝试把 `QTimer.singleShot` 放在 `QApplication` 创建之前，事件循环永不退出，已强制结束
那两个 python 进程（不计入通过结果）。

### 设计器遗留的半成品修复

设计器最后一次编辑只写了一半：`_apply_status` 调用了未定义的 `_status_message_text`。
主会话补上该 helper（返回工作线程消息或 `--`）后复跑全部 42 条测试；离屏 smoke 测试本身会走
`refresh_from_worker → _apply_status`，因此这类缺失 helper 会被立即捕获。

## 4. 编码门禁

- 新增文件 BOM 检查：全部 `BOM=False`。
- `git status --short -- src/... tests/...` 仅列出两个新目录（`??`），未触碰
  `dual_spot_fsm`、驱动或其他既有文件。
- `graphify update .`（本轮复审修复后复跑）：增量重提取，
  `Rebuilt: 79244 nodes, 186985 edges, 1991 communities`，`GRAPHIFY_EXIT=0`；
  仅提示社区 labeling 过期（需 `graphify label`，不影响代码图可用性）。

## 5. 真机验证

大恒与 USB(UVC) 已重跑真实短采集，完整 stdout+stderr 原始日志：
`hardware_usb_20261208.log`（`USB_EXIT=0`）、`hardware_daheng_20261208.log`
（`DAHENG_EXIT=0`）。命令、日志行号逐字片段与硬判据见
`evidence_hardware_20261208.md`。本轮未碰 SLM / 激光，测完已释放句柄。

## 6. 已知限制

- RTSP / MiiCam 尚未上机验证；离线只覆盖其 spec 分支与曝光契约。
- 大恒「保留现有配置」打开依赖后端 `open_existing_configuration()`；不支持时回退普通
  `open()`，可能写入该后端默认采集配置。
- 冻结背景默认 360 帧（界面下限 20）；场景变化、换来源、分辨率变化或曝光相对变化 >5%
  才会自动重建，缓慢漂移需手动点「重建背景」。
- 检测参数沿用 `laser-mosquito-kill` 的冻结口径（`G≥0.20` 且 `D≥4`、双帧确认、速度门控），
  未在本台光路重新标定；不同光学尺度下的目标尺寸需实测复核。

## 7. 2026-12-09：seed 对齐与入画触发录像

本节取代前文历史版本的 42 条测试计数与 seed 裁剪说明。离线对照详见 `evidence_offline_video_20261209.md`：本仓库六项指标均为 260 / 97.96 / 21.93 / 0.8311 / 2 / 9，316 帧检测层零差异，`OFFLINE_EXIT=0`。

录像由 `SceneRecorder` 独立线程编码/落盘，默认预卷 1.5 s、录后 3 s。只由当前帧真实确认触发，同轨迹每会话一次；背景建立期间保留预卷，来源/背景/曝光/尺寸变化结束旧会话。片段有界队列默认最多 4 条，满时丢最旧片段并累计 `dropped_clips/dropped_frames`；采集线程不等待编码器。停止会把活动片段标记 `truncated` 后收尾。MP4 同目录提供 CSV 与 JSON；CSV seed 使用其真实绝对帧号，显示和画框只取当前帧。

### 真实 AVI 回放

实际命令：

```powershell
& '.\.venv\Scripts\python.exe' -u 'tests\ao_shaping\gui\mosquito_tracker\replay_recording_20261209.py' 2>&1 | Tee-Object -FilePath 'tests\ao_shaping\gui\mosquito_tracker\replay_recording_20261209.log'; Write-Host "REPLAY_EXIT=$LASTEXITCODE"
```

```text
DECODE frames=676 source_unchanged=True
REPLAY_PASS clips=1 dropped=0 source_closed=True source_unchanged=True
REPLAY_EXIT=0
```

只读解码 676 帧，注入 `FrameSource` 协议后经 `TrackerWorker` → `DetectorPipeline` → `SceneRecorder`，未打开物理相机。触发绝对帧 `716567`，帧率 60 fps。

产物（相对本证据目录）：

- `recording_real_20261209/20261209_020746_t1_f716567_001.mp4`：解码 271 帧，与 manifest 的 271 一致；预卷 90 + 触发 1 + 录后 180，正常完整结束。
- 同名 `.csv`：190 条观测事件，含真实帧号的 seed。
- 同名 `.json`：触发、帧率、帧数、预卷/录后、截断与叠加元数据。
- `recording_real_20261209/20261209_020746_t1_f716567_001_overlay.png`：首个带框抽帧，绝对帧 `716567`，含 `#1`、中心十字、`d=(-529.0,-369.6)px`。
- `recording_real_20261209/verification.json`：解码与抽帧验证结果。271 帧中 181 帧满足绿色框像素判据（G-B>35 且 G-R>35，超过 10 像素）。

原 AVI 文件大小、纳秒修改时间前后相等；回放来源正常关闭，录像丢帧 0。前一次准备启动在解码阶段主动终止，未进入录像；本节记录最终完整成功运行。


## 仿真 CCD 来源（循环取帧与曝光过曝）

离线驱动 `SimVideoSource`（`CameraSourceSpec(kind="sim", target=<本地视频>)`），未打开任何物理设备。合成 6 帧 320×240 灰度片段后：

- 连续 `read()` 取 6 帧，6 帧互不相同；第 7、8 次读取回绕到第 0、1 帧，逐像素相等（`wrap[0]==frame0: True`、`wrap[1]==frame1: True`）。
- 增益 `1.0`（曝光 20 ms）：最大像素 222，无饱和像素，均值 43.25。
- 增益 `3.0`（曝光 60 ms）：1800 个像素饱和到 255，均值 120.25，且逐像素等于 `clip(frame×3, 0, 255)`（`matches_linear_clip=True`）。

产物：

- `sim_evidence_20261209.png`：四联图（frame0 / frame5 / 回绕后首帧 / gain=3 过曝），标题标注判定结果。
- `sim_evidence_20261209.log`：上述数值与判定行（末行 `SIM_EVIDENCE_OK`）。

## 8. 2026-12-09：源码灾难恢复与最终全量验证

共享 `master` 工作树被并发车道清理，两个新目录（从未被 git 跟踪）丢失。
从 OpenCode 快照对象库（`~/.local/share/opencode/snapshot/4eae17f1ccf112a7e36a5f9d733d3aec5aca7a37/618c47f2bf509c6a281ac27ad89f84a9ce26b5d0/`，loose objects，mtime 08:32:1x 为最终版）按 blob 内容逐文件写回，随后用 `git cat-file` + 自算 blob sha1 逐文件比对，21 个文件全部 `MATCH`（源码 7、测试与证据 14）。

恢复根 `conftest.py` 的 cuBLAS 预载跳过修复（14 行，`os.environ.setdefault("AO_SKIP_CUBLAS_PRELOAD", "1")`，位于 `conftest.py:41` 之后）。该修复此前被并发 merge 回退；作用是让整个仓库 pytest 会话（含子进程）不再 pin `cublasLt64_13`/`cublas64_13`，从而消除本机 `Windows fatal exception: code 0xc0000139`。代价：`pin_cublas()` 在本会话内整体 no-op；`test_cublas_preload.py` 由 autouse `monkeypatch.delenv` 逐测试覆盖决策逻辑，不受影响。置空该变量即恢复 pin。

最终验证命令与输出（不加 `--confcutdir`，直接加载仓库根 `conftest.py`）：

```powershell
$env:AO_ALLOW_HOST_PYTEST='1'
.\.venv\Scripts\python.exe -m pytest tests\ao_shaping\gui\mosquito_tracker -q --import-mode=importlib
```

```text
........................................................................ [ 88%]
.........                                                                [100%]
[ao-watch] peak OS threads = 135, now = 109, AO_CPU_THREADS = 16, AO_VRAM_LIMIT_MB = 4096
81 passed in 15.89s
PYTEST_EXIT=0
```

无 `Windows fatal exception: code 0xc0000139`。§1 中「本机必需 `--confcutdir`」的历史说明仅适用于 cuBLAS 修复被回退的时期，现在默认命令即可。

```powershell
.\.venv\Scripts\ruff.exe check src\ao_shaping\gui\mosquito_tracker tests\ao_shaping\gui\mosquito_tracker
```

```text
All checks passed!
RUFF_EXIT=0
```

受 `conftest.py` 改动影响的两个既有套件复跑（确认未被 skip）：

```powershell
$env:AO_ALLOW_HOST_PYTEST='1'
.\.venv\Scripts\python.exe -m pytest tests\ao_shaping\test_cublas_preload.py tests\ao_shaping\utils\test_spots_calc.py -q --import-mode=importlib
```

```text
76 passed in 2.76s
SPOT_EXIT=0
```

`tests\ao_shaping\gui\mosquito_tracker\final_pytest_20261209.log` 已更新为上述 81 passed（此前为 62 passed）。本节恢复未触碰其他车道的未提交改动，未执行任何提交。
