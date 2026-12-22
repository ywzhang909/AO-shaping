# `tools/slm/` — SLM 实验系统工具与探针

SLM(Santec SLM-200)+ 远场相机(Daheng / MiiCam)2f-Fourier 实验系统的**独立工具**。
多数模块**不注册**为 `main.py` 的 Click 命令, 用
`python -m ao_shaping.tools.slm.<名字>` 直接运行; 例外 (`slm-lut` / `slm-diagnose`
已在 `main.py` 注册) 见下文各节标注。

> **启动任何优化 runner 之前**, 先跑
> [`../../../../docs/slm/pre_run_characterization.md`](../../../../docs/slm/pre_run_characterization.md)
> 里的三个探针(`slm_drift_probe` → `slm_floor_probe` → `slm_abba_probe`),
> 确认实验系统本身可信。**不要**跳过。
---

## 实验系统表征(先跑这个)

| 模块 | 作用 |
|---|---|
| **`slm_drift_probe`** | 平场漂移 + 曝光阶梯线性。用区域范数判漂移(**不用峰值** —— 实测不可复现) |
| **`slm_floor_probe`** | 测量本底、稳定时间拟合、SNR-vs-K。判定噪声是读噪声(`noise_limited`)还是漂移(`drift_limited`) |
| **`slm_abba_probe`** | 稠密随机相位**是否可分辨**。ABBA 消一阶漂移, 先量本底再判信号。回答"能不能去测转移矩阵" |

这四个模块共同的硬性纪律(违反会得到看似可信的错结论):

- 写相位用 `display_data(gray)` 且**不传** `memory_number`(固件对当前槽是
  no-op)与 `wait_time_s`(翻转时间估算会报 0 ms)
- 采集一律走 `capture_settled`(丢弃帧直到连续两次读数一致), **不用** `time.sleep`
- ROI 由 `argmax` 在**去噪后的平场**上定位一次, 之后**整轮冻结**
- 支持 `--no-hw`: 只打印采集计划、退出 0、不碰硬件(测试与 CI 用)

---

## 硬件状态与几何

| 模块 | 作用 |
|---|---|
| `slm_diagnose` | 三步自检: 面板冻结 / 调制能力 / 光强线性性。**注册为 `slm-diagnose`**。默认相机是 `miicam`, 大恒实验系统必须加 `--camera-type daheng` |
| `slm_tilt_probe` | 判定面板是否真的在调制(倾斜斜坡)。比光栅可靠: 位移只取决于周期 |
| `slm_panel_locate` | 在**面板坐标**上定位光斑(CCD 0 阶坐标 ≠ 面板坐标) |
| `slm_beam_extent` | 半平面随机相位边界扫描 → 测光斑**半径**(实测 450 px @ 中心) |
| `slm_phase_resolution` | 面板能否分辨**像素级**相位? 决定散斑标定路线是否可用 |
| `slm_exposure_check` | 相机是否真在手动曝光、固定设置下漂移多少 |
| `slm_phase_response` | 相位 → CCD 响应曲线(defocus/tilt/…) |
| `bench_kernels` | **共享测量内核** (合并自 `slm_bench_probe` + `slm_bench_metrics`): 设备由参数注入, 无 CLI。`display_and_average` / `capture_settled` / `measure_spot` / `tilt_shift_px` / 帧预处理与分析函数的出处 |
| `sweep_analysis` | **扫描/扫参分析助手** (合并自 `slm_scan_analysis` + `delta_explorer` + `slm_snr_probe`): 纯 numpy 分析、delta 探索、SNR 测量(含 ABBA 实现) |

## Zernike 与 WFS

| 模块 | 作用 |
|---|---|
| `slm_zernike_common` | Zernike 工具的共享常量与测量原语 |
| `slm_zernike_sweep_probe` | 光滑 Zernike 扫描(42 点), 含 Recorder 落盘 |
| `slm_zernike_response` | Zernike 模式 → WFS 响应矩阵标定 |
| `slm_zernike_correction` | Zernike 模式法波前矫正三阶段流程 |
| `slm_wfs_probe` | SLM + WFS 光强与 pupil（瞳面） 检查 |
| `slm_wfs_reference` | WFS 参考波前标定与倾斜线性度(三步) |
| `hadamard_calc` / `cartographer/` | Hadamard 掩膜与波前重建(子包) |

## 标定与其它

| 模块 | 作用 |
|---|---|
| `calibration/` | SLM 标定工具**子包**（2026-10 由单文件 `calibration.py` 拆出）：`calibration.py`（`SantecCalibrator`/`AutoExposureController` + shift CLI）/ `gray_response.py`（灰度→亮度响应，周期 ≈ 2π）/ `phase_capture.py`（随机相位采集）/ `lut_runner.py`（灰度→相位 LUT，**注册为 `slm-lut`**）/ `train_data_collect.py`（训练数据采集，`exposure_ms × cam_size` 交叉扫描，产物供 `ml/hwdataset` 索引；`--no-hw` 只打印采集计划）。CLI 入口不变：`python -m ao_shaping.tools.slm.calibration`（默认几何标定，`shift` 子命令做 defocus 零点标定） |
| `calibration/diffraction_efficiency/` | **闪耀光栅衍射效率测量**（子包）：`core.py`（纯算法：图案/阶次识别/离散器件模型/拟合/诊断）/ `simulate.py`（数字孪生：填充因子/相位 LUT/面板相差/离焦，无硬件跑完整链路）/ `measure.py`（硬件后端：Santec + Daheng）/ `probe.py`（快速单点探测：BaseCamera + 未定标比值）/ `artifacts.py`（CSV/JSON/PNG）。CLI：`python -m ao_shaping.tools.slm.calibration.diffraction_efficiency {simulate,measure,analyze,probe}`。**硬件前置条件**：完整扫描 `measure` 必须先有光路标定 `.npz`（`python -m ao_shaping.tools.slm.calibration` 产出），否则无法预测 ±1 级落点；快速 `probe` 不需要标定文件，但结果为未定标比值。⚠️ **本台 ±1 落点（2026-11-21 实测）**：`--period-px 16 --axis x` 的光栅在**相机行方向**位移约 **471px**，而周期估算式给 81px（差 6 倍）；真实测量须显式给 `--separation-px 471 --lobe-axis y`，不给则用估算落点——结果标 `粗略/未定标`，两侧窗口都无能量时告警。积分口径：每窗扣自身环带背景（空窗必须报 ~0，否则噪声基座会伪装成占 44% 能量的级次）、ROI 半径由实测光斑 FWHM 定标（`min(0.35·间距, max(6, 1.5·FWHM))`）、按**闪耀级次 + 泄漏 floor** 读（`orders.blaze_order` / `blaze_energy` / `mirror_leakage`），并用两侧实测落点做几何自检（`separation_check`；本台 471 给定 vs 470.59 实测）。真开设备前先拿 `DeviceLock`。⚠️ **可信范围**（`report/slm/diffraction_efficiency/sim_nonideality_20261022.md`）：相对效率曲线可信；拟合出的相位深度只在「幂律器件 + 在焦 + 填充因子≈1」三前提同时成立时可信。**光斑宽度门禁**（`--fwhm-gate-ratio`，默认 3×；`--reference-fwhm-px` 给一条**在焦**的绝对参照）把这类失真变成显式失败：门禁触发时越限点与「零级被熄灭」的点一并退出拟合，有效点不足即拟合报错 |
| `phase_speed/` | **SLM 相位变化速度（SLM+CCD 系统响应）**：`core.py`（纯时序分析：响应/稳定时间、实测 fps）/ `measure.py`（BaseCamera 采集后端）/ `__main__.py`（CLI）。CLI：`python -m ao_shaping.tools.slm.phase_speed`。⚠️ 受相机帧率限制，测的是系统响应而非 SLM 像素上升时间；平面活塞 0→993 在 0 级可能不可见，必要时用 blaze 图案。真开设备前先拿 `DeviceLock`（SLM USB 句柄独占，第二个进程 open 会被驱动拒绝）。 |

---

## 探针工具速查（按要回答的问题找）

> 2026-11-21 整理。所有条目都走 `BaseCamera` 接口（`--cam-type daheng|miicam|sim|…`）；
> 具体驱动差异（曝光/位深/满量程）由相机后端负责，探针本体只认接口。

| 要回答的问题 | 工具 | 离线可测/前置 |
|---|---|---|
| 实验系统本身可信吗（先跑） | `slm_drift_probe` → `slm_floor_probe` → `slm_abba_probe`（见「实验系统表征」） | 支持 `--no-hw`；见 [`pre_run_characterization.md`](../../../../docs/slm/pre_run_characterization.md) |
| 面板到底调制光没有 | `slm_tilt_probe` / `slm_phase_response` / `slm_diagnose` | tilt 比光栅可靠；`phase_response` 支持 `--render-only` |
| 0 级在哪个像素、光斑多大 | `slm_panel_locate` / `slm_beam_extent` / `slm_phase_resolution` | 0 级一律 `argmax`，不是帧中心 |
| 把探测器拉回焦面 | `slm/panel/focus_probe`（`focus_preflight` 提供补偿原语） | — |
| 灰度→相位关系 / LUT | `calibration/gray_response` / `checkerboard_lut` / `lut_runner`（`slm-lut`） | — |
| 衍射效率（完整扫描/可标定） | `calibration/diffraction_efficiency measure` | 需光路标定 `.npz` + 焦面门禁 |
| 衍射效率（快速单点探测） | `calibration/diffraction_efficiency probe` | 无需标定 `.npz`；结果标注为未定标比值。本台须 `--separation-px 471 --lobe-axis y`（否则落点估算错 6 倍） |
| 相位变化有多快（SLM+CCD 系统响应） | `phase_speed` | 受相机帧率限制，报告实测 fps；`--pattern blaze` 才能在 0 级看到阶跃 |

**共同纪律**（违反会得到看似可信的错数据）：SLM 只用内存模式（`video_mode=0`，DVI 会挂起）；用 `SlotRotator` 轮换槽位，**绝不连续显示同一槽**；平场灰度必须 `np.full((h,w), gray, dtype=np.uint16)` 直发，禁止经 `create_phase_from_array`（会 `mod 2π` 破坏 uint16）；0 级用 `argmax` 定位；满量程/饱和判据经 `cam.effective_full_scale(img)` 或 `common.full_scale(img, cam)` 取（帧 dtype 不是位深）；**真开设备前先拿 `DeviceLock.default()` 并 `finally` 释放**（SLM USB 句柄独占，第二个进程 open 报 `-10002`/`-200`，看起来像设备没插）。

### 曝光预检与质量门禁（`calibration/diffraction_efficiency probe`）

- **为什么预检**：过曝时零级窗口能量被截断（顶到满量程的像素不计入真实能量），`blaze_energy_share` 会系统性偏高；旧流程只打一条 warning 就继续算，把错数当正式效率。
- **开拍前定曝光**：平场图案（全部能量集中零级、全场最亮）上屏后，用 `ao_shaping.tools.slm.panel.exposure_adapt.adapt_exposure` 的乘法阶梯把峰值拉进满量程 **25%–80%**（目标 **45%**，`--peak-target` 可改；`--no-auto-exposure` 可关）。
- **两帧同曝光**：平场帧与闪耀帧共用**同一个曝光**（效率是两者能量比，分两次曝光不可比）；暗帧按阶梯定下的**生效曝光** `config.exposure_ms_effective` 读取。
- **`quality` 门禁**：结果新增 `quality` 块（`qualified` / `problems` / `accept_band` / `baseline` / `blazed` / `exposure_settle`，后者含 `requested_ms/start_ms/settled_ms/effective_ms/peak_fraction/status/reads/reason`）。任一帧有像素 `>=` 满量程（`clipped_px > 0`）、平场峰值跑出 25%–80%、或阶梯 `status != "ok"` 时 `qualified=false`，JSON 里逐条列出原因。
- **CLI 硬失败**：`probe` 在 `qualified` 为假时抛 `click.ClickException`（消息含「曝光质量门禁」），退出码非零；产物已落盘，帧仍可离线复核。
- **相机能力降级**：无 `set_exposure_ms`/`reset_exposure_time`（或读不回曝光/量程）时跳过预检，只记 `exposure_settle.reason`，过曝仍由门禁拦。




---

## 约定

- **设备由参数注入**, 探针本体不构造硬件 → 测试可脱机跑
- **不在模块作用域 import 驱动**: 所有 `Santec` / `create_camera` 都在
  `main()` 内部导入, 保证 `--no-hw` 在无 SDK 的机器上可用
- 新增探针请配 `--no-hw` 与离线测试(`tests/ao_shaping/tools/slm/`)
- 需要硬件的测试用 `AO_RUN_HARDWARE=1` 门控, 默认 skip

## 测试

```bash
pytest tests/ao_shaping/tools/slm/ -q
```

全部离线(硬件用 mock 或门控 skip)。当前 **634 passed / 4 skipped**。
