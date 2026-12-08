# 冻结前向的台架标定与目标→相位采集判定（2026-12-08）

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/bench_forward_calib_figures_benchcalib_20261208.py`](../../../scripts/slm/bench_forward_calib_figures_benchcalib_20261208.py)
> **复现命令**: `.venv\Scripts\python.exe scripts/slm/bench_forward_calib_benchcalib_20261208.py capture --out data/debug/bench_forward_calib_20261208/replay → ... analyze → ... verify → .venv\Scripts\python.exe scripts/slm/bench_forward_calib_figures_benchcalib_20261208.py → .venv\Scripts\python.exe scripts/slm/pupil_recompute_benchcalib_20261208.py → .venv\Scripts\python.exe scripts/slm/build_raw_manifest_benchcalib_20261208.py`
> **数据/关联脚本**: [`scripts/slm/bench_forward_calib_benchcalib_20261208.py`](../../../scripts/slm/bench_forward_calib_benchcalib_20261208.py)
> **数据/关联脚本**: [`scripts/slm/pupil_recompute_benchcalib_20261208.py`](../../../scripts/slm/pupil_recompute_benchcalib_20261208.py)
> **数据/关联脚本**: [`scripts/slm/build_raw_manifest_benchcalib_20261208.py`](../../../scripts/slm/build_raw_manifest_benchcalib_20261208.py)
> **运行环境**: 离线+硬件：六步预检、光瞳扫描与 13 条件台架重放占用 SLM #1 与 Daheng NIR 相机（SN 见报告），已干净释放；指标对照与制图离线完成。2026-12-09 现场最小光瞳扫描复核尝试：SLM #1 SLM_Ctrl_Open 返回 -10002（USB 物理不可达，Windows 侧 PnP/串口/USB 枚举全空），只读探针，未开相机与激光，按纪律停手、未重试 open；bench.lock 已释放，无残留进程
> **说明**: 冻结前向的台架标定：权威 PSF 为本批实测 16×14 CCD px（35.2×30.8 μm），220 μm 窗口与 83.6 μm 冻结目标裁剪几何可达；门控使 CV/峰值比明显拉近，同相位探针能感知门控方向（Z12/CV 均升）但步进幅度高估 1.6–6.1 倍、零级绝对水平在 pilot 锚约 2.2–2.5 倍，不能定量复现。本轮统一复算澄清：12-02 落盘半径 90 为历史 ratio-band 规则，262 为当前 decide_profile（全局argmin）规则，同剖面差约 2.9 倍、口径不同不可混用；12-08 两扫 floor_rel 0.918–0.953、无清晰落差，两规则多处不可用（标 None）。现场最小复核因 SLM #1 -10002 物理不可达未获新帧，262 仍仅由 12-02 argmin 复算支撑，判为待复测候选几何。结论为 (b) 多形状多相位采集方案冻结为待执行（待光瞳复核）。证据见 data/debug/bench_forward_calib_20261208/（小 JSON 白名单入库，原始 npy/npz 仅 sha256 清单追溯）。无机上性能提升声明；未新增第二套 FFT。
<!-- provenance:end -->

## 摘要

本报告把 2026-12-08 的台架实测引入 `FrozenDefocusForward` 的口径复核，回答三件事：
本台的可整形尺度是否几何可达、离线前向能否升级为与实测吻合的 bench 代理、
以及目标→相位监督采集（路线 (b)）是否值得投入。

结论是**尺度可达、代理部分可用、(b) 暂缓**。平场全帧实测 FWHM 为 8×7 camera px =
16×14 CCD px = 35.2×30.8 μm；任务窗口 220 μm = 100 CCD px 是 PSF 的 6.25/7.14 倍，
冻结后的目标裁剪 83.6 μm = 38 CCD px 是 PSF 的 2.38/2.71 倍，几何上可整形。
在统一曝光、背景、增益与单一残余 PSF 后，硬边光瞳门控把核心区 CV 中位数从 0.178
拉到 0.813（实测 0.743）、峰值比从 0.455 拉到 1.263，EE_ROI 从 0.816 到 0.846
（实测 0.801）；这里的「中位」按 pilot 锚 10 行（8 组相位 + 2 枚探针）取。
同一口径下实测中心 12 采样半径的能量占比中位只有 0.322，代理门控后升到 0.791
（约 2.5 倍），零级绝对水平**不能**被门控定量解释：模型绝对 Z12 在 pilot 锚约为实测的
2.2–2.5 倍、在探针帧又只有 1.02–1.07 倍，偏差随目标能量分布而变；模型幅度本身仍是
覆盖整面板的高斯，门控只丢弃面板外的**命令**，不丢弃面板外的光，模型中约 90% 的窗口
能量仍来自台基。
本次新增的 `probe_ungated` / `probe_pupil_gated` 一对同相位探针
（同一 `capture_0007.npz` 的 star_final 命令，task ROI 锚）实测 Z12 0.724→0.796
（+0.072）、EE_ROI 0.847→0.875（+0.028）、CV 0.681→0.775（+0.093）；
模型两条也同向变化（Z12 0.736→0.854、+0.117；EE 0.767→0.835、+0.068；
CV 0.252→0.819、+0.567）。所以代理**能感知门控方向**（Z12 与 CV 同向上升），
但步进幅度分别为实测的 1.6 倍（Z12）、2.4 倍（EE）、6.1 倍（CV），门控后绝对水平
也仍有 0.041–0.058 的偏离，**不能定量复现**这次门控引起的实测变化。这个代理只可作
方向性诊断，不能当上机流形验收判据。

受照光瞳本轮做了统一复算（两套判边规则并排）并尝试现场复核。复算澄清：12-02 落盘
半径 90 的来源是历史 ratio-band 规则，报告引用的 262 来自当前 `decide_profile`（全局
argmin）规则，同剖面下 262 与 90 差约 2.9 倍、口径不同不可混用；今日 0.15/0.05 ms
两条扫描 `floor_rel` 仅 0.918–0.953（12-02 为 0.730/0.734），无清晰平台后下落结构，
两规则多处不可用（标 None，不伪造 0）。平场质心乘二后与 12-02 一致
（(1229,1106) 对 (1227.5,1102.9)），光路未漂移。现场最小复核已尝试，但 SLM #1
`SLM_Ctrl_Open` 返回 `-10002`（USB 物理不可达，Windows 侧枚举全空），按纪律停手、
未获新光瞳帧。因此 262 仍仅由 12-02 argmin 复算支撑，判为**待复测的候选几何**，
不宣称已标定。(b) 采集方案已冻结为待执行，触发条件为光瞳复核通过。

设备占用：六步预检 `2026-12-08T11:07:29Z–11:07:51Z`、13 条件重放
`2026-12-08T12:12:45Z–12:12:58Z`，两次均记录 `closed_normally/released_cleanly=true`；
光瞳扫描脚本未写占用字段，仅留下 `created` 时间（19:19:04 / 19:33:41，本地时间），
进程退出码 0、SLM 正常关闭。当前无设备占用。

## 方法

### 设备与光路预检

按 `libs/skills/ao-optical-path-calibration/SKILL.md` 的六步探测执行，记录落
`data/debug/bench_forward_calib_20261208/optical_preflight/bench_forward_calib/20261208_110729Z/`。
主测相机以序列号确定：Daheng `MER2-507-23GM NIR`，SN `FJB24112232`，
12 bit、像元 2.2 μm、曝光范围 0.02–1000 ms；SLM 为 Santec SLM-200 #1，
驱动板 `22030108`、ReadSU=0、2π=993 gray，面板 1920×1200。
预检 `verdict.state=ok`，峰值 2261 未饱和，建议曝光 0.05 ms。
`data/debug/.device.lock` 是过期空白记录，权威锁
`C:\Users\zhangh\AppData\Local\Temp\ao_shaping\device_mutex\bench.lock` 不存在，
两次开设备间隔均大于 200 s（光瞳扫描间排队，`--axis-gap-s 210` 或 `Start-Sleep`）。
`data/debug/.device.lock` 未视为占用，也未改写。

### 光瞳独立复测

沿用 `measure_illumination_pupil_20261202.py` 的半平面边界扫描（唯一与 sweep 拟合无关的
路线），参数同 12-02（0.15 ms / 32 步 / 7 帧 / 2 repeats / core 40 / seed 2024），
并追加 0.05 ms / 64 步复测。原始剖面存于 `data/debug/bench_forward_calib_20261208/pupil/`；
0.15 ms 文件扩展名为 `.brnh` 但内容是 JSON。半径统一用 `beam_extent.decide_profile`
的 `argmin_first_minimum` + 落差半宽规则复算；该规则与脚本内另一条 `_decide`/
`scan_fall_width` 不同，262 来自前者。今日扫描的 `floor_rel` 显著高于 12-02，
因此半径判定对阈值极敏感，结果按「不可信、但可对照」处理。

### 平场 PSF 与曝光口径

PSF 权威口径以**本批实测**为准（主会话口径），不再采用离线门控平场的 y 方向
FWHM：该离线 y 残差 σ 被非负下界截断为 0，y 方向未受有效约束。
实测取 `flat_0.05ms` 全帧与 pilot 窗口网格两条独立路径，均给出
8×7 camera px = 16×14 CCD px；与 `spot_fwhm_camera_px=15.52`（sweep 各向同性）
和既有 16×13 CCD px（旧各向异性）逐项对账，差异 1 CCD px（y 方向）在口径变化内。
相机帧为 binning 2 的 1296×972，pilot 原始帧为 2592×1944 CCD 索引；
所有窗口采样均按 `CCD_PER_CAMERA_PX=2.0` 折算后再索引。

`flat_0.2ms`/`dark_0.2ms` 各有 25/26 像素饱和（≥4095），不可用于归一；
曝光比改用 0.05 ms 平场 × `EXPOSURE_SCALE=4.0` 折算，背景取角落代理 14–15 counts。
暗帧路径未作改造（`create_phase_from_array` 约定 0 = 平场而非黑屏），
`record("dark", 0.2, …)` 原样保留。

### 任务 ROI 与采集冻结

采集前冻结长度与单位，写入 `capture_manifest.json` 的 `task_roi_geometry`：
窗口全宽 220 μm = 100 CCD px（半 50 CCD px = 25 camera px，裁剪 51 采样、端点包含）；
目标 80 μm = 36.36 CCD px 非整数，冻结半跨 19 CCD px，在 2 CCD px 步长下裁剪
20 采样、物理跨度 38 CCD px = 83.6 μm（+4.5%），不静默取整。
历史 pilot 的 `window_span=220` 是**半窗** CCD px：网格 2×220+1 = 221 采样
（端点 +1，不是 441），全窗 440 CCD px = 968 μm = 任务窗口 4.4 倍；
`core` 37×37 采样 = 72 CCD px = 158.4 μm。宽窗原始数据保留，任务 ROI 单独裁剪。

### 台架重放与门控适配器

重放 13 条件（flat 0.05/0.2 ms、dark 0.2 ms、8 组 pilot 相位、
`probe_ungated`、`probe_pupil_gated`），8 组相位复用 pilot 录制时真实下发的
`panel_gray`，`panel_phase` 只用于门控探针。单次 `DeviceLock`、单次开设备，
每条件 1 帧、settling 0.3 s。门控实现为唯一叶子模块
`src/ao_shaping/utils/wavefront/pupil_gate.py::PupilGate`（硬边圆盘掩膜，
默认 R=262 @ (1050,712.5)，`apply()` = `wrap(phase*mask+(1-mask)*piston)`），
以可选 kwarg 接入 `FrozenDefocusForward.__init__` 与 `predict()`，默认 `None`
等价原行为；不改 `self.amplitude`，不新增 FFT。
`total_phase_grid()` 在命令已完成 `apply_command_panel_layout` 后按「一值一节点」
直接乘掩膜；曾尝试的按 1920 px 索引重采样会把峰值推到 1478，已废弃。

### 统一后处理

两个锚（`pilot_20261128_peak`、`replay_flat_peak`）与任务 ROI 共用同一口径：
`background_subtracted` + 平场和 ×4 曝光折算 + 单个残余高斯 PSF。
不额外加 registration shift（锚已对齐）。用 `slm.forward_recalib_20261208` 的
`dc_power_fraction`（legacy 为幅度平方权重、gated 为圆盘权重）、
`central_fraction` r12、`pedestal_energy_fraction` 口径，全部写入 `verify.json`
的 `pipelines` 字段。

## 结果

### 1. 六步预检

`verdict.state=ok`，0.05 ms 峰值 2261（12 bit 满量程 4095）无饱和，
建议曝光 0.05 ms；光瞳、SLM 相位自检、相机 SN 与增益路径均通过。
标准记录 `optical_path_record.json` 已落盘，含 `run_id`、设备号、像元、
曝光范围、时间戳与 `probe_status=ok`。

### 2. 受照光瞳重测

统一复算（`scripts/slm/pupil_recompute_benchcalib_20261208.py`，同一坐标/半径定义，
两套判边规则并排），结果落 `pupil_recompute_benchcalib_20261208.json`。三份落盘扫描
的**原始剖面**用相同 `positions_px`（面板像素）、相同 `radius=(远边−近边)/2` 复算：

| 扫描 | 步长 / 帧 / repeats | floor_rel (x / y) | 当前规则 `decide_profile`(argmin) x / y | 历史规则 ratio-band(×1.10) x / y | 落盘 `verdict.radius_px`(源) | 平场质心 ×2 (CCD px) |
|---|---|---|---|---|---|---|
| 2026-12-02 22:50:47 | 32 / 7 / 2 | 0.730 / 0.734 | **270 / 262.5 → 取 262.5** | 90 / 93.5 → 取 90 | 90（`scan_fall_width`） | (1227.49, 1102.86) |
| 2026-12-08 19:19:04（0.15 ms） | 32 / 7 / 2 | 0.953 / 0.944 | 112.5（x 无清晰落差→不可用） | 不可用 | 0（`scan_fall_width`） | ≈(1228, 1106) |
| 2026-12-08 19:33:41（0.05 ms） | 64 / 7 / 2 | 0.943 / 0.918 | 90 / —（y 无清晰落差） | 不可用 | 90（`scan_fall_width`） | ≈(1229, 1104) |

**关键澄清（本轮新增证据）**：12-02 落盘 `verdict.radius_px=90` 的 `radius_source`
写的是 `scan_fall_width`，即**历史 ratio-band 规则**（首次跌破 `floor×1.10` 为远边，
onset 780，半宽 90），**不是**报告此前引用的 262。262 来自**当前** `decide_profile`
（全局 argmin 定位远边 1320、3% onset 近边 780，半宽 270/262.5），两条规则对同一份
剖面相差约 2.9 倍。二者都不是错数，但**口径不同、不可混用**：262 只在「深落差
（floor≈0.73）剖面 + 全局 argmin」下成立，本报告引用的 262 即此口径。

今日两次扫描的 `floor_rel` 仅 0.918–0.953（12-02 为 0.730/0.734），剖面没有清晰的
平台后下落结构：`decide_profile` 的 onset 落在全局最低点附近（x：onset=720=argmin），
ratio-band 阈值 `floor×1.10` 高于平顶响应、整条剖面落入 band。两条规则在今日剖面
多处**不可用**，脚本不伪造 0 或负半径，只标 `radius_px=None` 并注明「规则不适用」、
记录有效动态范围。今日扫描平场质心 ×2 与 12-02 在 1–3 CCD px 内一致，光束位置
未移动；`core_fraction_flat` 从 0.0785/0.0929 变为今日 0.81–0.88，原因是 12-02 用
40 CCD px 核半径、今日脚本用 40 camera px = 80 CCD px，并非光束变化。

因此 262 目前**仅由 12-02 原始剖面在 argmin 规则下复算支撑**；今日数据既不确认也不
否证，且今日扫描失去落差深度、规则多处不可用。门控几何仍按 12-02 argmin 复算值
（262）保留为**待复测的候选几何**，不宣称已标定。本轮尝试现场最小光瞳扫描复核，
但 SLM #1 `SLM_Ctrl_Open` 返回 `-10002`（USB 设备未找到），Windows 侧 PnP/串口/USB
枚举全部为空，判为物理层不可达，按纪律停手、未重试 open，待人工复位（见结果 §8）。

![受照光瞳剖面对照](figures/fig3_pupil_profiles.png)

### 3. PSF 四套量纲

| 口径 | x / y | 折算 |
|---|---|---|
| window-sample（pilot 221 网格） | 8 / 7 | 步长 2 CCD px |
| camera px（本批 binning 2 帧） | 8 / 7 | 4.4 μm/px |
| CCD px（权威） | **16 / 14** | 2.2 μm/px |
| 物理尺度 | 35.2 / 30.8 μm | — |
| 各向同性等效 | camera 14.967 / model 16.213 | 建模用的单一残余 σ 来源 |

与 `spot_fwhm_camera_px=15.52`（sweep 各向同性）相比，本批各向同性等效
14.97 camera px，低 0.55 px；与既有 16×13 CCD px 相比，y 方向宽 1 CCD px。
差异在口径与批次起伏范围内，本报告以本批 16×14 CCD px 为唯一权威口径。
离线门控平场的 y FWHM 14.85 px 已宽于参考 13 px 且残差 σ 被截断为 0，
不作为 PSF 证据。

### 4. 曝光与归一化

| 量 | 值 |
|---|---|
| 平场曝光 / 整形曝光 | 0.05 ms / 0.2 ms（scale 4.0） |
| 平场总计数 | 865 297 |
| 折算到整形曝光的平场总计数 | 3 461 188 |
| 角落偏置代理 | 14 counts |
| flat/dark 0.2 ms 饱和像素 | 25 / 26（≥4095，不可用） |
| pilot 平场:整形总强度比（raw / 扣背景截断 / 扣背景不截断） | 0.254 / 0.387 / 0.436 |

历史 0.31 属于「中位数扣背景 + 下限截断」的特定口径；本报告不把它当通用归一化常数。

### 5. 门控前后台架指标

8 组已知相位，两锚定一致；下表为 pilot 锚逐 capture（u = 未门控，g = 门控）。
下方 pilot / replay 两行中位数按该锚 10 行（8 组相位 + 2 枚探针）取中位，探针行不在逐 capture 表内。

| capture | 实测 EE | uEE | gEE | 实测 CV | uCV | gCV | uPeak | gPeak | uPear | gPear | 实测 Z12 | uZ12 | gZ12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| square_seed | 0.917 | 0.886 | 0.897 | 1.536 | 0.149 | 1.433 | 0.159 | 1.239 | 0.584 | 0.857 | 0.263 | 0.276 | 0.579 |
| square_final | 0.911 | 0.876 | 0.894 | 1.545 | 0.123 | 1.446 | 0.135 | 1.227 | 0.560 | 0.857 | 0.263 | 0.273 | 0.583 |
| triangle_seed | 0.800 | 0.822 | 0.848 | 0.710 | 0.187 | 0.750 | 0.501 | 1.243 | 0.815 | 0.757 | 0.348 | 0.719 | 0.812 |
| triangle_final | 0.801 | 0.811 | 0.844 | 0.717 | 0.166 | 0.762 | 0.462 | 1.284 | 0.846 | 0.749 | 0.348 | 0.720 | 0.810 |
| circle_seed | 0.866 | 0.879 | 0.854 | 1.203 | 0.170 | 0.964 | 0.242 | 0.803 | 0.702 | 0.869 | 0.274 | 0.377 | 0.575 |
| circle_final | 0.868 | 0.869 | 0.856 | 1.183 | 0.132 | 0.948 | 0.201 | 0.806 | 0.661 | 0.872 | 0.275 | 0.356 | 0.569 |
| star_seed | 0.725 | 0.754 | 0.782 | 0.676 | 0.209 | 0.817 | 0.531 | 1.651 | 0.837 | 0.873 | 0.324 | 0.702 | 0.786 |
| star_final | 0.717 | 0.752 | 0.790 | 0.685 | 0.186 | 0.809 | 0.499 | 1.664 | 0.850 | 0.871 | 0.320 | 0.705 | 0.796 |

中位数汇总：

| 锚 | 管线 | EE_ROI | 核心 CV | 峰值比 | 总强比 | 整窗 Pearson | Z12 | 台基能量占比 |
|---|---|---|---|---|---|---|---|---|
| pilot | 实测 | 0.801 | 0.743 | — | — | — | 0.322 | — |
| pilot | 未门控 | 0.816 | 0.178 | 0.455 | 1.278 | 0.814 | 0.703 | 0.899 |
| pilot | 门控 | 0.846 | 0.813 | 1.263 | 1.261 | 0.870 | 0.791 | 0.900 |
| replay | 未门控 | 0.786 | 0.196 | 0.452 | — | 0.816 | 0.693 | — |
| replay | 门控 | 0.822 | 0.805 | 1.150 | — | 0.867 | 0.788 | — |

`dc_power_fraction` 中位数：legacy 幅度平方权重 0.0765、门控圆盘权重 0.1046，
两锚一致。task ROI（51×51）用同一归一化后，peak/total/Pearson 明显高于未归一
（例：square_seed 未门控 0.008 / 0.031 / 0.370 → 门控 0.227 / 0.080 / 0.587），
说明旧口径的低分主要来自台基与曝光，而非错误的相位映射。

![门控前后指标对照](figures/fig1_gate_metrics.png)

### 6. 新增探针的判别力

`probe_ungated` 与 `probe_pupil_gated` 用同一幅 `star_final` 灰度下发，
只有门控命令不同，实测差异因此只来自门控。task ROI 锚上实测 Z12 0.724→0.796
（+0.072）、EE 0.847→0.875（+0.028）、CV 0.681→0.775（+0.093）；模型两条同向变化
（Z12 0.736→0.854、+0.117；EE 0.767→0.835、+0.068；CV 0.252→0.819、+0.567），
步进幅度为实测的 1.6 / 2.4 / 6.1 倍，门控后绝对水平也仍有 Z12 +0.058、EE −0.041、
CV +0.044 的偏离。pilot 锚（221×221）给出同一结论：实测 Z12 0.324→0.351、
EE 0.723→0.764、CV 0.688→0.769，模型两列 0.704→0.796，方向一致、幅度同样偏大。
结论是：代理**能感知门控方向**（Z12 与 CV 均升），但**不能定量复现**实测幅度；
这两点必须分开看，不能再用「命令相同 → 预测相同」来否定代理的判别力。
`dc_power_fraction` 在 star 上从 0.082（legacy）变为 0.429（门控圆盘权重），
而实测中心占比 0.724–0.796 介于两者之间且门控后仍高于未门控，
说明门控权重本身也不是零级亮度的直接度量。

### 7. 几何可达性与零级残留

| 尺度 | 物理 | CCD px | 相对 PSF x / y |
|---|---|---|---|
| 任务窗口全宽 | 220 μm | 100 | 6.25× / 7.14× |
| 目标冻结裁剪 | 83.6 μm（目标 80 μm +4.5%） | 38 | 2.38× / 2.71× |
| 历史 pilot 全窗 | 968 μm | 440 | 27.5× / 31.4× |

目标最短边仍为 PSF FWHM 的 2.38 倍，按「≥2× PSF 可整形」判据**几何可达**。

![几何可达性：220 μm 任务窗口 / 80 μm 目标 vs 本批实测 PSF](figures/fig2_psf_geometry.png)

零级残留方面，门控使 pilot 锚的模型 Z12 中位数（10 行）从 0.703 升到 0.791。
能与门控比较方向的实测证据只有同相位探针：pilot 锚 0.324→0.351、task ROI 锚
0.724→0.796，均上升，**方向一致**；8 组相位的实测 Z12 是每帧单值（中位 0.297），
不随门控改变，不能用作方向证据。
问题在**绝对水平**：pilot 锚 10 行中位下模型 0.703/0.791 对实测 0.322 约为 2.2/2.5 倍；
task ROI 锚的探针帧上模型 0.736/0.854 对实测 0.724/0.796 只有 1.02/1.07 倍。
绝对水平偏差随锚与目标能量分布而变、并非处处 2.2 倍，因此零级绝对水平仍不可解释；
EE/峰值等其它量也无法在同一条口径下同时对齐；模型台基能量占比门控前后几乎不变
（0.899→0.900）。
根因与历史结论一致：模型幅度 σ≈425×284 覆盖整面板、沿用掩膜仅行上限，
真实受照区是 R≈262 的硬边圆盘（占面板 ≈9.4%）；门控只丢面板外的**命令**，
不改幅度，面板外的光在模型里仍作为 0 级台基留在窗口内。
这是模型局限，不是门控实现错误：门控单测 5 项通过，覆盖掩膜面积、
内外行为、活塞 wrap、`total_phase_grid` 恒等乘掩膜、`pupil_residual` 可逆性。

目标排序一致性复算：把 8 组相位的模型/实测 `target_pearson` 按 28 个无序组合两两
比较（任一侧差值 < 1e-12 的对跳过），相位门控在 wide pilot 锚（221×221）为 **24/28**、
task ROI 锚（51×51）为 **26/28**；未门控分别为 7/28 与 24/28。定义与实现同
`scripts/slm/forward_recalib_20261208.py::pair_agreement`；用同一规则复算兄弟会话的
五个变体得到 9/6/21/9/9，与其 `evidence.json` 全部一致，说明口径相同。复算脚本
`scripts/slm/bench_forward_calib_target_ordering_benchcalib_20261208.py`，结果落
`data/debug/bench_forward_calib_20261208/ordering_agreement.json`。`9/28` 是幅度门控
（`legacy_raw` / `amplitude_gate_only`）的值，不是相位门控值；兄弟会话
`phase_gate_only` 的 21/28 与本报告 24/28 的差异来自窗口与归一化口径，不是门控实现。

<!-- edit:s8-result -->
### 8. 现场最小光瞳扫描复核尝试（2026-12-09，未获帧）

按「先离线复算、再最小现场复核」的顺序，§2 离线复算完成后即尝试现场复核，但设备
不可达，本小节记录该事实，不伪造任何实测帧：

- 只读设备探针：`scripts/slm/panel_state_dump_20261128.py --execute --slm-number 1
  --wait-until-idle 60`，`bench_lock=acquired`，随即 `SLM_Ctrl_Open(1) -> -10002`
  （USB 设备未找到），`overall_status=open_failed`，`slm_released=False`，
  `residual_processes=0`，`全程只读=True`。产物
  `data/debug/bench_forward_calib_20261208/slm_precheck_20261209/20261208T165621Z/`
  （`panel_state_dump.json` + `summary.md`）。
- Windows 侧枚举判定物理层：`Get-PnpDevice`（Santec/SLM/FTDI/USB Serial）、
  `Win32_SerialPort`、USB 类过滤三者**全部为空**，即物理层（电源/线缆/USB 口/
  控制器），非锁冲突、非软件。
- 纪律动作：按 `docs/dev/hardware_discipline.md` 对 `-10002` 的规定**停手、不重试
  open()**（反复 open 只会继续压驱动板）；`bench.lock` 已正常释放（`released`），
  无残留进程；未开相机、未开激光。等人工复位（断电重上电 → 换 USB 口 → 枚举 →
  先跑只读 `panel_state_dump` 核对 `addressing_fingerprint` 不变）后再做最小扫描。
- 结论：**本批未获得任何新光瞳帧**，§2 的 262 仍只有 12-02 复算支撑；现场复核
  已尝试但因 SLM #1 物理不可达而顺延，不属于「未执行」，属「尝试后受阻于硬件」。

## 台架标定结论与 (b) 采集判定

1. **尺度可行性：通过。** 220 μm 窗口 100 CCD px、80 μm 目标 38 CCD px 冻结裁剪，
   对本批权威 PSF 16×14 CCD px 分别为 6.25/7.14× 与 2.38/2.71×，几何可达。
2. **代理可用性：部分通过。** 统一口径后 EE/峰值/CV 明显靠近实测；
   探针上代理能感知门控**方向**（Z12/CV 均升），但步进幅度高估 1.6–6.1 倍、
   零级绝对水平在 pilot 锚约 2.2–2.5 倍，**不能定量复现**。
   该代理可作优化时的方向性评分面，不能作为上机验收的能量判据。
3. **光瞳门控标定：未完成。** 今日两次重扫未复现 R=262（落差 0.918–0.953），
   质心一致说明光路未漂移，但半径判定对阈值敏感。262 仍只由 12-02 复算支撑。
   建议后续提高曝光或改 core 半径复测，确认受照圆盘后再固定门控几何。
4. **(b) 多形状多相位采集：暂缓。** 判据只剩三项可复算但尚未对齐的量：光瞳门控
   几何未确认、零级绝对水平无法定量解释（pilot 锚 2.2–2.5 倍、task ROI 1.02–1.07 倍，
   随锚而变）、门控步进幅度高估 1.6–6.1 倍（代理不能作能量验收判据）。
   目标排序一致性经复算为 wide 锚 24/28、task ROI 锚 26/28（相位门控），高于随机，
   **不再是暂缓理由**；`9/28` 是幅度门控（`legacy_raw`/`amplitude_gate_only`）的值，
   不是相位门控值，判读时不引用它。
   优先补齐的事：光瞳重扫确认、把受照圆盘写入幅度（而非只门控命令）、
   以同一探针集建立可判别的零级指标；完成这三项后再评估 (b) 的帧预算。

## 讨论

- 旧口径对平台阶极敏感：EE/峰值/总强比随「是否扣背景、是否截断」从 0.25 变到 0.44，
  本轮用显式 `flat_gain` × `EXPOSURE_SCALE` 与角落偏置固定口径，两锚自洽。
- `analysis.json` 的 `conditions` 为空是子命令设计如此，逐条件值在 `verify.json`。
  注意：`verify.json` 的顶层 `conditions` 也是 `[]`，这是脚本里留的空占位；
  真正的逐条件数值（含 `probe_ungated` / `probe_pupil_gated`）在
  `verify.json` 的 `anchored.pilot_20261128_peak.rows`、`anchored.replay_flat_005ms_peak.rows`
  与 `task_roi.rows`。本报告探针一节的数字取自 `task_roi.rows`（51×51 冻结任务 ROI），
  同一探针在 pilot 锚（221×221）上的数值略不同，两者都可用，但引用时必须写明锚。
- 相机帧为 binning 2：pilot 2592×1944 是 CCD 索引、今日 1296×972 是 camera 索引；
  所有窗口采样与质心均按 2.0 折算，否则会差一倍。
- 光瞳扫描脚本 `--out` 被当目录，产物多一层同名目录；`.brnh` 文件内容为 JSON，
  读取时统一用 `utf-8-sig` 解码。

<!-- edit:b-plan -->
## (b) 多形状多相位监督采集方案（冻结待执行）

本方案在光瞳确认前冻结为**待执行**；触发条件为光瞳几何经最小复核确认。当前 SLM #1
物理不可达、无法复核，故本方案只冻结、不启动。

### 目标物理尺度
- 采集窗口：220 μm（100 CCD px，`task_window`）；目标冻结裁剪：83.6 μm（38 CCD px，
  目标 80 μm +4.5%）。二者对本批权威 PSF 16×14 CCD px（35.2×30.8 μm）分别为
  6.25/7.14× 与 2.38/2.71×，几何可达（结果 §7）。
- 光瞳门控几何：待复核；若复核为 262 则按 262 写掩膜，若复核给出别的稳定值则按新值，
  **不以 262 为命中目标**。门控只丢面板外**命令**，受照圆盘写入幅度须另行处理。

### 形状族与未见形状留出
- 训练形状：圆、方、三角、星（4 类）× 多相位种子（每类 K_seed 个 seed 相位）。
- 未见形状留出：另设 1 类**不在训练集**的形状（例如环形/十字），仅用于测试泛化，
  采集时与训练形状同批但打不同 split 标记，不参与任何调参、选模型或阈值。

### 最小帧预算（初值，光瞳确认后微调）
- 每形状每 seed：seed 帧 1 + final 帧 1（同曝光）。4 形状 ×K_seed=4 ×2 = 32 帧。
- 未见形状：1 类 ×4 seed ×2 = 8 帧。
- 同曝光 transfer 对照：平场 1 帧 + 暗场 1 帧（与整形同曝光），用于归一化分母。
- 漂移参考：首末各 1 帧 `probe_ungated`（同相位），用于判定光路漂移是否跨过一帧。
- 合计约 32 + 8 + 2 + 2 = **44 帧/轮**（不含可选的重复轮）。

### 同曝光对照与漂移参考
- 归一化分母：采集**同曝光**平场（不是 0.05 ms 平场外推到 0.2 ms），从源头消除
  曝光比（本报告 §4 的 0.31 是历史口径，不作通用常数）。
- 漂移：首末 `probe_ungated` 的质心与窗口 Pearson 差跨一帧；超过 1 CCD px 或
  Pearson 降 0.02 即判该轮漂移超限，作废重采，不混合轮次。

### 冻结的 EE / CV / 零级分母
- EE_ROI、CV、零级 Z12 三者分母一律用**同轮同曝光**平场总强度；窗口与 ROI 沿用
  `verify.json` 的 `task_roi_geometry`（220 μm=100 CCD px 与 83.6 μm=38 CCD px），
  采集前冻结、采集后不得改。
- 零级绝对水平：本报告已证按面板只门控命令不能解释零级（pilot 锚 2.2–2.5 倍、
  task ROI 1.02–1.07 倍）；(b) 采集须同时记录**受照圆盘写入幅度**后的零级，才能
  把零级作为可定量验收量。若只门控命令，零级仍只作方向诊断。

### 失败停止条件
1. 光瞳复核若两轮半径差 > 1 个扫描步长、或 floor 落差 < 5%，判光瞳不可确认，停。
2. 漂移参考超限（>1 CCD px 或 Pearson 降 >0.02）连续两轮，停，报硬件。
3. 同轮平场饱和像素 >0 或角落偏置漂移 >2 counts，停，重定曝光。
4. SLM #1 再次 `-10002` / `ReadSU=-1000` 假死，立即停手、报告、等人工复位。
5. 未见形状测试 EE/CV 排序与训练形状出现系统性反转，判采集或几何有误，停，先查
   光瞳与零级，不调阈值。

## 结论

本轮完成了六步光路预检、权威 PSF/曝光口径实测、13 条件台架重放与门控前后指标对照。
结论为：任务尺度几何可达；光瞳门控在 CV/峰值上显著拉近、在探针上方向可感知但幅度高估，
零级绝对水平仍不可解释；光瞳半径 262 今日未能复现，并已定位为「12-02 深落差 + argmin 规则」专有、今日扫描落差不足致规则不可用；现场最小复核已尝试但因 SLM #1 `SLM_Ctrl_Open -> -10002`（USB 物理不可达）而顺延；(b) 采集方案已冻结为待执行（待光瞳复核）。<!-- edit:concl -->所有数值与判读均落盘于
`data/debug/bench_forward_calib_20261208/`，报告只作呈现层。

<!-- edit:wl-section -->
## 白名单与证据入库

原始数据（`.npy`/`.npz` 与 pupil 原始扫描剖面）**不入库**，保持被 `.gitignore`
`data/*` 忽略，通过 `raw_manifest_benchcalib_20261208.json` 记录路径 + sha256 供克隆
追溯。小体积 JSON 证据按**精确到文件**的白名单以 `git add -f` 显式入库（不批量解除
`data/` 忽略，不改 `.gitignore`，长规则：`data/` 下默认忽略，除非显式 `git add -f`）。

可从克隆复算的指标（白名单 JSON 内已含原始数值或可由已有脚本重算）：

| 白名单文件 | 可复算指标 | 溯源脚本 |
|---|---|---|
| `verify.json` / `verify_cpu.json` / `verify_gappy.json` | 逐帧 target_pearson、EE/CV/峰值、task ROI、pilot 锚 | `bench_forward_calib_benchcalib_20261208.py verify` |
| `analysis.json` / `pilot_analysis.json` | PSF FWHM、曝光、归一化 | 同上 `analyze` / `analyze_pilot` |
| `ordering_agreement.json` | 24/28、26/28 排序一致 | `bench_forward_calib_target_ordering_benchcalib_20261208.py` |
| `pupil_recompute_benchcalib_20261208.json` | 光瞳两规则半径、动态范围 | `pupil_recompute_benchcalib_20261208.py`（**需原始 pupil 剖面，见下**） |
| `replay/capture_manifest.json` | 13 条件、占用时段、task_roi_geometry | `capture` |
| `optical_preflight/.../optical_path_record.json` | 设备/占用/曝光记录 | `probe_optical_path_validity.py` |
| `optical_preflight/.../optical_path_probe.json` | 设备 SN、device_info 单源 | 同上 |
| `slm_precheck_20261209/.../panel_state_dump.json` | SLM #1 `-10002` 阻塞证据 | `panel_state_dump_20261128.py` |

只能追溯、不能从克隆重算的指标：

- 光瞳复算的**半径**需要原始 pupil 剖面（`.brnh`/`.json`，不入库）；克隆仅有
  `pupil_recompute_benchcalib_20261208.json` 里的复算结果，无法重跑两规则除非另取原始剖面。
- 所有 `.npy`/`.npz` 帧的逐像素内容、PSF 原始图像、13 条件原始帧：克隆只能读
  `raw_manifest_benchcalib_20261208.json` 的 sha256 追溯一致性，不能重算像素级指标。
- 原始数据 sha256 清单见 `raw_manifest_benchcalib_20261208.json`（26 个文件：13 npy +
  11 npz + 2 pupil 原始剖面）。

## 复现

```bash
.venv\Scripts\python.exe scripts/slm/bench_forward_calib_benchcalib_20261208.py capture --out data/debug/bench_forward_calib_20261208/replay
.venv\Scripts\python.exe scripts/slm/bench_forward_calib_benchcalib_20261208.py analyze
.venv\Scripts\python.exe scripts/slm/bench_forward_calib_benchcalib_20261208.py analyze_pilot
.venv\Scripts\python.exe scripts/slm/bench_forward_calib_benchcalib_20261208.py verify
.venv\Scripts\python.exe scripts/slm/bench_forward_calib_target_ordering_benchcalib_20261208.py
.venv\Scripts\python.exe scripts/slm/bench_forward_calib_figures_benchcalib_20261208.py
.venv\Scripts\python.exe scripts/slm/pupil_recompute_benchcalib_20261208.py
.venv\Scripts\python.exe scripts/slm/build_raw_manifest_benchcalib_20261208.py
.venv\Scripts\python.exe scripts/sync_report_provenance.py --check
```

相关测试（需 `AO_SKIP_CUBLAS_PRELOAD=1`、`--import-mode=importlib`）：

```bash
$env:AO_SKIP_CUBLAS_PRELOAD='1'
.venv\Scripts\python.exe -m pytest --import-mode=importlib -q tests/ao_shaping/utils/wavefront/test_pupil_gate.py tests/ao_shaping/algorithm/test_differentiable_defocus_uniformity.py tests/ao_shaping/algorithm/test_defocus_forward_core.py tests/ao_shaping/algorithm/signal_processing/test_defocus_forward_registration.py
```

本次实测结果：`36 passed, 13 skipped in 7.68s`，退出码 0；13 个 skipped 全部是
`test_differentiable_defocus_uniformity.py` 中需要本机已拟合 checkpoint 的用例（打印
`need the fitted checkpoint on this machine`），不是失败。

证据文件：[verify.json](../../../data/debug/bench_forward_calib_20261208/verify.json)、
[analysis.json](../../../data/debug/bench_forward_calib_20261208/analysis.json)、
[pilot_analysis.json](../../../data/debug/bench_forward_calib_20261208/pilot_analysis.json)、
[capture_manifest.json](../../../data/debug/bench_forward_calib_20261208/replay/capture_manifest.json)。
光瞳门控与 PSF 口径的离线前序判读见[上一轮报告](../forward_recalib_20261208/forward_recalib_20261208.md)。

逐条件数值、含 13 条件重放与两枚同相位探针，不在 `verify.json` 的顶层 `conditions`（该字段是脚本留的空数组、预期即为 `[]`），而在
`verify.json` 的 `anchored.pilot_20261128_peak.rows`、`anchored.replay_flat_005ms_peak.rows` 与 `task_roi.rows`；
本报告 §5 的 8 组相位取自 pilot 锚，§6 的探针取自 `task_roi.rows`。
