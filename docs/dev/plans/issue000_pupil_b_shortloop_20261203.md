# 路线 (b) 几何写入后的短闭环验证清单（2026-12-03）

## 1. 当前状态（离线部分已完成）

- 运行路径 `data/model_in_loop_hw/bench_geometry.json` 已由旧占位几何替换为路线 (b) sweep 重算几何；旧文件备份为 `data/model_in_loop_hw/bench_geometry.json.bak_20261203`。
- 写入脚本 `scripts/slm/write_bench_geometry_20261203.py` 与 diag 逐字同参重算；GATE：`fit_rms=4.6%`、`waist_determined=True`、`aperture_radius_panel_px=262.0 in [240,270]`，round-trip 通过，`EXIT=0`。
- 关键字段：`panel_disc_radius=262`、`region=256`、`beam_waist_panel_px=524.0`、`far_field_size=4096`、`camera_px_per_model_px=0.9231234723925487`、`correlation=0.9540733242384101`、`method="sweep"`。
- `beam_offset.json` 已离线显式播种，只含 `stage_shape` 硬件分支实际读取的 `pupil_center_panel=[1050,712]`，并在 `note` 中写明 `camera_zero_order` 未重测、置 `null`。
- 离线短闭环验证 `scripts/slm/verify_bench_geometry_shortloop_20261203.py` 已通过：`SHORTLOOP_EXIT=0`，`stage_shape` dry-run 报告 target `40 camera px -> 43 model px`、预测远场 `(4096,4096)` 全有限、panel placement `(1200,1920)`；证据在 `data/model_in_loop_hw_shortloop_20261203/shortloop_check.json`。
- 定向测试 31/31 通过；`ruff check`、`git diff --check`、新增 Python 文件 BOM 门禁均通过。

本轮离线操作**未打开 SLM/CCD**；未停止或杀掉任何非本会话启动的设备进程。

## 2. 设备占用报告（执行前）

执行实验命令前，先确认并在回复中报告：

- 占用设备：SLM #1 + Daheng MER2-507 CCD。
- 操作：`--stage shape` 一次，采集 before/shaped 两帧并保存相位与 CCD 图。
- 预计占用：从 SLM open 到 close 通常数分钟以内；如果 `capture_settled` 超时会更久。
- 冷却间隔：上次 sweep 的 SLM #1 关闭时间为 `2026-12-03 12:18:04`；本次 open 必须距任意一次 SLM #1 close/open 至少 220 s。若不满足，先等待，不启动命令。
- `.device.lock` 若存在则中止，不杀进程、不绕过锁。

## 3. 实验命令（仅 shape，单次设备打开）

在仓库根目录执行：

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts/slm/model_in_loop_hw_runbook.py --stage shape --out data/model_in_loop_hw --region 256 --far-field-size 4096 --collect-disc 262 --zernike-radius 262 --illumination-radius-px 262 --pupil-center 1050,712 --target-cam-px 40 --shape-iterations 150 --exposure-ms 0.05 --bit-depth 12 --frames 3 --discard 3 --settle-s 0.5 --stable-tol 0.02 --max-wait-s 6.0 --slm-number 1 --slm-wavelength 1064 --cam-type daheng --cam-id 0 --save-frames
```

禁止事项：

- 不要加 `--stage all` 或 `--stage calibrate`：会把刚写入的运行路径几何重新拟合/覆盖。
- 不要对 `data/model_in_loop_hw` 使用 `--dry-run`：runbook 的 dry-run 入口会把旧合成几何写回 `bench_geometry.json`。
- 不要并行启动任何也占用 SLM #1 或 CCD 的进程。

## 4. 执行后检查与报告

命令结束后立即检查并在回复中报告：

- 设备释放时间（实际 close 时刻）、`closed_normally=true` 或等价证据、`.device.lock` 是否不存在。
- 是否正常关闭；异常时保留日志，不擅自重启或杀掉设备进程。
- 图像与数据：`data/model_in_loop_hw/frames/shape/before_ccd.png`、`shaped_phase.png`、`after_ccd.png`，以及 `hw_before_*.npy`、`hw_shaped_*.npy`、`hw_phase_*.npy`。
- 判读：先确认曝光 `0.05 ms` 下 12-bit 峰值未饱和（历史 probe 峰值 1531，sweep 峰值 1014–1888，均低于 4095）；再读 `VERDICT` 的 `cv`/`flat`/`EE`。若 `cv` 未下降，按实测报告“NOT flatter”，不把单次短闭环包装成成功结论。
- 几何口径仍按路线 (b)：`aperture_radius_panel_px=262` 是硬边孔径门控量，`beam_waist_panel_px=524` 是模型高斯腰斑，两者不可互换。
