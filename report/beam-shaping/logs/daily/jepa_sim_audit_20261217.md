# JEPA 离线仿真复用能力审计（2026-12-17）

**性质**：只读接口审计，服务于 [jepa_offline_protocol_20261217.md](jepa_offline_protocol_20261217.md) §10 的“待接口审计确认项”。
**边界**：本审计全程只读，未连接、未占用、未标定任何真实 SLM / CCD / DM / 激光设备；未安装任何依赖；未修改源码或其他文档。仅做过轻量 CPU 导入与单次前向探测（不含训练、不含正式采集），用于核对接口形状与约定。
**证据口径**：下列每条结论均带 `路径:行号` 或符号名。行号对应本次审计时的仓库状态；若代码变动，以符号名为准重新定位。

## 0. 审计结论与协议 §10 待确认项答复

| §10 待确认项 | 审计答复 | 证据 |
|---|---|---|
| 任务 A teacher 相位是否复用 `ml.sim2f` 的 `TeacherConfig` | **直接复用**。构造器 `Teacher(bench, TeacherConfig)`，`Teacher.optimise(target, support=...)` 返回 `TeacherResult.phase`；默认 `iters=800` 对 smoke 偏重，冻结时显式覆盖为小迭代数即可，无需另写脚本 | `src/ml/sim2f/teacher.py:48/79/105`；`src/ml/sim2f/config.py:689` |
| 任务 B 远场帧由 `SimPibSystem` 还是 `SimDmOptics`+FFT | **两者可复用，口径不同，须写明**：`SimPibSystem.far_field()` 把 DM 相位与扰动一并注入并归一化到峰值≈100 的“相机灰度”；直接 `SimDmOptics.phase()+FFT` 得到 raw 强度。协议 §4.1 的瞳面相位定义与前者同源（`_compute_far_field_raw` 依次叠加扰动与 DM），建议任务 B 复用 `SimPibSystem` 以拿到与硬件一致的 counts/曝光参考，避免自造口径 | `src/ao_shaping/drivers/sim/slm_pib_sim.py:587/608/613/651/670-677` |
| 既有监督基线入口与权重 | `ml.sim2f` 摊销学生：`build_unet(cfg, sim_cfg, ...)`；`ml.shaping`：`build_phasor_unet(...)`。仓库内已有训练产物 `runs/sim2f_fair/train/model_best.pt`、`runs/sim2f_smoke800/train_c/model_best.pt`（sim2f U-Net），**但均为既有实验权重，协议冻结前不得当作本实验基线权重直接引用**，需按协议重新训练或显式冻结一份 | `src/ml/sim2f/model.py:344`；`src/ml/shaping/models.py:139`；`runs/sim2f_fair/train/model_best.pt` |

**总体判断**：协议 §2“复用优先清单”所列符号全部存在且签名可用；四类核心能力（可微 2f 正向、目标生成与指标、DM/湍流仿真、统计口径）均有现成实现，JEPA 实验无需新写物理与统计代码。需要新增的只有薄适配层：把 `Sim2f` / `SimPibSystem` 包成“观测帧→相位/电压”的在线策略接口，以及 JEPA 编码器与 probe。

---

## 1. 可导入路径、关键签名、最小调用与三项约定

### 1.1 环境与导入（根目录可运行）

- 解释器：仓库自带 `.venv/Scripts/python.exe`（已核验存在）。
- `PYTHONPATH`：仓库 `pyproject.toml:6` 声明 `pythonpath = ["src", ".", "scripts"]`；`libs/OOPAO` 以 editable 方式安装（`.venv/.../__editable__.oopao-0.0.0.pth`、`libs/OOPAO`）。轻量导入探测结果：`ml`、`ao_shaping`、`OOPAO`、`torch`、`gxipy` 均可用；`hcipy`、`soapy` **不可用**（未安装，协议也未依赖它们，无需处理）。
- OOPAO 后端：默认关闭，走 numpy/legacy 路径（`src/ao_shaping/drivers/sim/beam_backend.py:198-202`，`AO_OOPAO_BACKEND` 缺省为关）。任务 A/B 的 CPU 复现保持默认即可，不必启用 OOPAO。

从仓库根目录运行的导入方式（命令详见 §5）：

```powershell
$env:PYTHONPATH='src;.;scripts;libs;libs/OOPAO'
```

### 1.2 `ml.sim2f` 可微 2f 数字孪生

- `class Sim2f`：`src/ml/sim2f/optics.py:254`；构造 `__init__(cfg, *, device="auto", dtype=torch.float32)`（`:272`）。
- 核心方法：
  - `field(phase, *, aberration=None, illumination=None, zero_order_eta=None, aligned=True)`：`optics.py:670`，返回 padded 焦场复数张量。
  - `forward(phase, *, aberration=None, illumination=None, detector=None, generator=None, exposure_ms=None, zero_order_eta=None)`：`optics.py:843`，返回 `(B,1,ccd_px,ccd_px)`。
  - `counts(frame, exposure_ms, *, generator=None)`：`optics.py:901`。
- 配置 `Sim2fConfig`：`src/ml/sim2f/config.py:292`，字段全部物理有效。参考默认值（探测所得）：`grid=128`、`region_span_px=900`、`panel_pixel_um=8`、`pupil_fill=0.75`、`wavelength_m=1.064e-6`、`focal_length_m=0.125`、`far_field_padding=4`、`ccd_px=256`、`ccd_pixel_um=2.2`、`exposure_ms=0`、`peak_counts_per_ms=133.5`、`counts_reference='flat'`、`quantize_bits=0`、`detector_seed=0`。派生量由 `describe()` 给出（`fft_length=512`、`pupil_pitch_m=5.625e-5`、`psf_scale_m≈2.46e-5`、`ccd_fov_m≈5.63e-4`、`sampling_ratio≈2.099`）。
- 关键几何警告：`region_span_px=900` 是**仿真孪生自洽构造**的光瞳跨度，不是 2026-12-02 实测的受照光瞳（`R=262`，span=524，见 `data/model_in_loop_hw/bench_geometry.json`）。不得为“对齐硬件”而改成 524——那会重新拟合孪生，破坏既有冻结（`config.py:303-311`）。

**三项约定（务必遵守，否则指标不可比）**：

1. **boolean（探测器开关）**：`Sim2fConfig.exposure_ms==0`（默认）表示“无探测器”，`forward` 返回归一化强度；`exposure_ms>0` 走 `counts()` 变成计数帧。`forward` 的 `detector` 参数：`None` 时随 cfg（`exposure_ms>0` 则开），`False` 强制纯强度，`True` 强制 counts，显式传 `exposure_ms` 隐含开探测器。正曝光但关闭探测器会抛错（`optics.py:45-48`、`877-899`）。
2. **复数/相位表示**：`field()`/`forward()` 的 `phase` 接受 `(B,grid,grid)` 的 **raw 未包裹弧度**，或 `(B,2,grid,grid)` 的 `(cos,sin)` 单位相量；入瞳场为峰值归一高斯 `U=A*exp(1j*phi)`，无硬孔径。LUT 的 `2π` 灰度 round-trip 是唯一发生 wrap 的地方（`optics.py:14-27`、`682-684`）。
3. **归一化**：CCD 采样不是 FFT 格点直读——一个相机像元覆盖 `1/sampling_ratio` 个模型单元，代码用两个可分离重叠矩阵积分，行和为 `1/sampling_ratio`（`optics.py:32-43`）。counts 以“理想聚焦平场峰值”为固定参考，逐帧不重归一化，避免离焦帧偷回满峰值（`config.py:339-343`）。

### 1.3 `ml.shaping` 补充正向（非任务 A 主路径）

- `ForwardBank`：`src/ml/shaping/physics.py:77`，构造 `(grid, *, device=...)`（`:98`）；`forward(phase, fov)`（`:205`）接受 `(B,2,g,g)` `(cos,sin)` 或 `(B,g,g)` 弧度，返回 `(pred, excluded)`，`pred` 为 `(B,1,g,g)` 峰值归一强度，`excluded` 为 `(B,)` bool（无标定 padding 的 FOV 置零并标记排除）。它复用 `ml.zernike.models.ZernikeAmpModel`，**不重写 FFT**；模型参数冻结但对输入相位可微（`physics.py:1-32`、`92-95`）。
- 作用范围：这是 hwdataset 支路按 FOV 分桶标定的正向，属于既有监督基线 `ml.shaping` 的物理项；任务 A 的可微正向仍以 `Sim2f` 为准（协议 §2、§3）。

---

## 2. 目标生成与指标定义

### 2.1 目标掩膜

- `TargetSample(intensity, support, kind, geometry)`：`src/ml/sim2f/targets.py:137`。`intensity` 为 float32 非负 unit-sum 强度；`support` 是**解析区域布尔掩膜**，不是强度阈值——二者不可混用。
- `draw_target(kind, ccd_px, rng, *, size_frac=(0.16,0.44), center_px=(0.0,0.0), min_feature_px=None)`：`targets.py:466`；`mask_target(mask, ccd_px, *, center_px=(0.0,0.0), min_feature_px=None)`：`:668`。
- 支持形状族 `TARGET_KINDS`：`src/ml/sim2f/config.py:94-103`，顺序即磁盘 `kind` 整数索引，**追加安全、重排危险**（缓存 `pairs.npz` 存整数索引）：`square, rect, disc, ring, cross, two_spot, line, gaussian`。
- 协议 §3.1 的 6 类目标（方/圆/环/双点/三角/椭圆）中，`triangle`/`ellipse` 不在 `TARGET_KINDS` 内：方/圆/环/双点可直接 `draw_target`；三角/椭圆需走 `mask_target(mask, ...)` 传入自定义掩膜，不能靠 `draw_target(kind=...)`。**这是实现时必须新增的一小段目标构造代码**，审计已确认现成 API 的边界。

### 2.2 `ml.sim2f` 训练侧指标

- `prepare_frame(frame)`：`src/ml/sim2f/losses.py:439`。先减中位数再 clip 到 0（顺序不可换：先 clip 会把负噪声整流成额外基底），并由 `kthvalue` 实现确定性中位数（`:448-456`）。
- `objective_terms(...)`：`losses.py:472`。`p=I/I.sum()`、`t=target/target.sum()`，`EE=sum(p*support)`，损失 `L=L_shape+w_ee*(1-EE)`；L1/MSE 是**全帧求和**而非逐像素均值。
- `shaping_metrics(pred, target, support, *, prepare=True)`：`losses.py:625`，返回 `{"l1","ncc","ee","cv_in_support","iou50","peak_ratio"}`。默认先 `prepare_frame`（扣底、负部剪零、unit-sum）；`cv_in_support` 只在解析 support 内计算。零级是瞳面相干 forward/calibration 项，**不是**此处的单独列。
- 评估表 `TABLE_COLUMNS=("objective","l1","ncc","ee","cv_in_support","iou50","peak_ratio")`：`src/ml/sim2f/evaluate.py:73-81`；`_row` 在 `:118`、`evaluate` 在 `:209`。

### 2.3 协议冻结指标（`ml.zernike.metrics`）

- `per_sample_beam_metrics(pred, target, *, ee_fraction=...)`：`src/ml/zernike/metrics.py:252`，返回 `correlation`、`efficiency`、`centroid_offset_px`、`spot_diameter_pred_px`、`spot_diameter_target_px`、`spot_diameter_ratio`、`peak_ratio`（`:302-312`），按单位总和归一化、尺度无关。
- `roi_shape_terms(pred, target, *, center, size, aspect_ratio=4/3, shape='rectangle')`：`metrics.py:315`，返回 `pib_term`、`uniformity`、`shape_sum`、`shape_sum_delta`（`:361-369`）。
- `summarise_beam_metrics(rows)`：`metrics.py:372`。
- **协议 §3.3 的指标全部来自这两个函数，不自造口径**；注意协议称 `pib_term`，代码键名是 `pib_term`（拼写一致，均按代码键取值）。零级扣除只作诊断并列，不得推翻主判据（协议 §3.3、§2.2）。

### 2.4 统计口径（`ml.zernike.eval_stats`，禁止新写统计代码）

`sign_flip_pvalue`(`eval_stats.py:196`)、`min_attainable_pvalue`(`:227`)、`cohens_dz`(`:234`)、`holm_bonferroni`(`:256`)、`paired_comparison`(`:278`)、`skill_scores`(`:298`)、`seed_agreement`(`:322`)、`aggregate_by_arm`(`:367`)、`iter_paired_diffs`(`:388`) 均存在。逐样本配对符号翻转 + Holm 校正 + Cohen's dz 的整条链已闭合，直接调用即可满足协议 H1/H0 判据。

---

## 3. DM 无波前仿真接口、物理单位与 WFS 警告

### 3.1 DM 电压→瞳面相位（`SimDmOptics`）

- `class SimDmOptics`：`src/ao_shaping/drivers/sim/dm_optics.py:72`；构造 `(n_actuators=None, slm_shape=(1200,1920), v_min=None, v_max=None, stroke_um=UNCALIBRATED_STROKE_UM, wavelength_nm=DEFAULT_WAVELENGTH_NM, span_fraction=..., sigma_fraction=...)`（`:75-85`）。默认致动器数与电压量程取自所镜像的 NLight 驱动：`DM_NUM`、`V_Min=-300`、`V_Max=499`；**只支持方阵致动器布局**（`:92-96`）。
- 单位链（`:30-38`）：`opd_um = stroke_um * v / v_max`，`phase_rad = opd_um * 2π/(wavelength_nm*1e-3)`。零伏为平场；NLight 量程非对称，负半程短于正半程。
- 接口：`set_voltages(voltages)`（`:184`，按 `v_min/v_max` 裁剪）、`voltages`（`:195`）、`opd_um`（`:199`）、`phase()`（`:203`，返回与面板同形的 raw 未包裹弧度图）。
- **stroke 未标定警告**：`stroke_um` 默认 `UNCALIBRATED_STROKE_UM`（探测日志为 `1.5`），仓库无 NLight 光程行程记载，构造时会打印 “Treat absolute phase as uncalibrated”（`:26-28`、`110`）。绝对相位有意义的运行必须显式传入数据手册/实测值；协议只比较相对 Strehl/PIB 时可在报告中标注“绝对相位未标定”。
- 通用模拟 DM `SimulateDM`：`src/ao_shaping/drivers/sim/dm/simulated_dm.py:29`，`V_Min=-300/V_Max=499`（`:49-53`）、`send_voltages(vs, wait_time_s=0.001)`（`:135`），内部经 `_publish_to_optics` 把电压写回 `system.dm_optics`（`:179/197/210`）。它是驱动层设备替身；算法层直接用 `SimDmOptics` 更轻。

### 3.2 湍流与热晕扰动（`SimDisturbance`）

- `DisturbanceConfig`：`src/ao_shaping/drivers/sim/disturbance.py:69`，`mode` ∈ `none/static/dynamic`，默认 `cn2=2e-13`、`distance_m=500`、`thermal_halo_pv_waves=0`（`:95-98`）。
- `SimDisturbance(config, shape, *, beam_w0=None)`：`disturbance.py:129/147`；`phase()`（`:285`）返回 `(h,w)` float64 **raw 未包裹弧度**：`none` 全零，`static` 始终同一冻结屏，`dynamic` 每次调用全新独立屏（时间白噪声极限，非风场平流模型）。`stats()`（`:320`）给出实测 σ 等，**报告一律引用实测值，不用解析式反推**。
- **退化旋钮警告**：`cn2` 与 `distance_m` 只以乘积决定 `r0`，单薄屏无传播物理，本装置是 ~0.3 m 实验室 2f 系统，不是公里级大气光路（`disturbance.py:21-31`）。默认 numpy 屏生成器无次谐波补偿，von-Karman 方差大量落在基频以下，故必须用实测 σ（`:28-31`）。
- 配套挂具：`install_disturbance_system(disturbance, *, seed=None)`（`src/ao_shaping/drivers/sim/turbulence_harness.py:33`）抵抗 reset 丢失，`write_disturbance_companion(...)`（`:65`）写 `disturbance.json/npz`。若任务 B 走 `SimPibSystem` 路径，应复用该挂具以保证扰动与伴随产物一致。

### 3.3 sim WFS 不可作真值（硬性）

- `SimulatedWFS`：`src/ao_shaping/drivers/sim/wfs/simulated_wfs.py`。模块 docstring 明确（`:23-33`）：微透镜图是一张**各模式高度串扰**的观测（tilt 单独注入只恢复 24%、与其他模式同注入只恢复 83%），适合跑控制环、验符号、验 µm/waves 单位链，**但不是合格的波前参考**；任何由 `get_zernike()` 推出的 RMS 改善率或 Strehl 必须标注“未验证”。
- 单位链：该族 Zernike 系数以**微米**返回，矫正以 **waves** 施加；`get_wavefront()`→waves=`phase_rad/2π`，`get_zernike()`→µm=`phase_rad*λ_um/2π`，`um_to_waves()` 写死 532 nm（`:37-44`）。Shack-Hartmann 对 piston 盲（`:79-82`）。
- **对任务 B 的约束**：协议 §4.1/§2 已排除 WFS 观测量；评估真值只来自注入的仿真扰动（用于打分，不进策略）。审计确认实现层有此现成的“不可作真值”声明，无需新增约束，但报告措辞须沿用“未验证/仅作符号校验”。

### 3.4 任务 B 远场帧口径：`SimPibSystem` vs 直接 FFT

- `SimPibSystem`：`src/ao_shaping/drivers/sim/slm_pib_sim.py`，构造参数含 `disturbance`、`dm_optics`（`:310/340-344`），内部 `self.dm_optics` 缺省自建 `SimDmOptics`（`:447`），`self.disturbance` 挂载（`:401`）。
- `_compute_far_field_raw(..., include_disturbance=True)`（`:587`）：先取 SLM 命令相位，叠加扰动 `phase += self.disturbance.phase()`（`:608-609`），再叠加 `phase += self.dm_optics.phase()`（`:613`）。`far_field()`（`:651`）在此基础上重采样，并把强度归一化到峰值≈100 的相机灰度（`:670-677`）。这与硬件 counts 参考同源，是任务 B 观测帧的首选口径。
- **口径差异须写明**：直接 `SimDmOptics.phase()+FFT` 得到的是 raw 强度（未含扰动、未走相机重采样/曝光），与 `far_field()` 的“相机灰度”不同尺度。两种口径都可跑，但同一实验内必须固定其一；跨臂比较不得混用。
- 相关入口：`SimTurbulenceAOEnv`/`SimulatedTurbulentScreen`（`slm_shaping_bench.py:28-29` 提及）是另一条真实湍流路由；`ShapingBenchConfig.cn2` 是**死配置**（`slm_shaping_bench.py:24-28`，内联 FFT 不经过后端，cn2=0 与 5e-14 输出字节一致），不要在该 bench 上调 cn2 期待湍流效果。

### 3.5 SPGD 与无波前优化

- 共享梯度符号助手 `spgd_gradient`：`src/ao_shaping/optimizer/spgd.py:40`。约定：优化器 `update()` 返回**下降**步，调用方做 `param -= optimizer.update(gradient)`；喂给它的梯度必须已指向下坡（最小化 `+(J_pos-J_neg)*disturb`，最大化取负）。符号手写曾两次在硬件上翻车，务必调用此助手而非重写（`:1-26`）。
- `optimize_spgd(...)`：`src/ao_shaping/optimizer/wfless/sim_spgd.py:304`，基于 `TraditionalAOSystem` 仿真（`compat.py:35`），DM 电压裁剪到 `[-1,1]`（`:77/158`），目标默认 Strehl（`_current_strehl`，`:28-29`）与 PIB 比率（`:32`）。`optimize_spgd_zernike` 在 `:541`。
- `StrehlLandscape`：`src/ao_shaping/optimizer/wfless/strehl_sim_eval.py:37`，64 维 DM 电压、目标=Strehl、用 `AOConfig(N=64, dm_actuators=4)` 可降维 smoke。
- `TraditionalAOSystem`：`src/ao_shaping/drivers/sim/compat.py:35`，`observe()` 返回 `strehl`/`power`/`phase_rms` 等（探测示例：`strehl≈0.80`、`phase_rms≈0.63`）。它走 `beam_backend`（`gaussian_pupil`/`turbulence_phase`/`propagate`），默认 numpy 后端（`beam_backend.py:174/179`），是任务 B SPGD/随机搜索臂的现成环境。
- 端到端 runner `run_arm`：`src/ao_shaping/runners/slm/turb_shaping_runner.py:254`，强制 `--cam-type sim`，挂 `SimDisturbance`，产出 recorder + `disturbance.json/npz` + `run.json`；它是完整实验流水线，非 smoke 所需，作为“正式实现参照”而非最小闭环。

---

## 4. 两任务轻量 CPU 最小闭环设计

两任务共用冻结划分、指标与统计口径（协议 §1/§2）；结论分别报告。以下闭环均**纯离线、CPU、单次小规模**，不触碰硬件、不训练。

### 4.1 任务 A：2f SLM 远场整形

**可直接复用的现成件**：`Sim2f` 正向、`draw_target`/`TargetSample`、`Teacher`/`TeacherConfig`、`shaping_metrics`、`ml.zernike.metrics.roi_shape_terms`+`per_sample_beam_metrics`、`shape_loop.run_shape_trial`。

**闭环（单目标演示）**：

1. 目标：`t = draw_target('square', cfg.ccd_px, rng)` → `TargetSample`。
2. 教师（上界）：`Teacher(bench, TeacherConfig(iters=<小值>)).optimise(t.intensity[None,None], support=t.support)` → `phi_teacher`（`teacher.py:105`）。
3. 观测：`frame = bench.forward(phi_teacher, detector=False)`（或按协议 §3.1 加 `aberration`/`detector=True`）。
4. 打分：`shaping_metrics(frame, t.intensity, t.support)` 与 `roi_shape_terms(frame_np, t.intensity, center=..., size=...)` / `per_sample_beam_metrics(frame_np, t.intensity)`。
5. 闭环臂：`run_shape_trial(device, model, target, net_phase=phi_teacher, measure=..., config=ShapeLoopConfig(...))`（`shape_loop.py:221`）。`Measure = Callable[[Tensor], Tensor|ndarray]`（`:53`），`device` 需 `grid/ccd_px/dtype/device` 且 `forward(phase, detector=False)`（`:238-242`）。离线可信设置：`device=CalibratedBench` 或 synthetic ground-truth bench，`model=Sim2f(**cfg)`——**device 与 model 不得同一对象**，否则 measured-acceptance 失去意义（`shape_loop.py:1-23`）。

**需新增的适配（薄层）**：把“在线策略”统一成 `measure`-style 可调用对象（输入观测帧，输出相位），供 A1 GS / A2 SPGD / A5/A6 JEPA 臂插入；JEPA 编码器与 probe 本身是唯一需要新写的算法代码。三角/椭圆目标用 `mask_target` 补构造（§2.1）。

### 4.2 任务 B：DM 无波前校正

**可直接复用的现成件**：`TraditionalAOSystem`/`AOConfig`（环境）、`SimDmOptics`（电压→相位）、`SimDisturbance`（扰动）、`spgd_gradient`（SPGD 符号）、`StrehlLandscape`（降维 landscape）、`ml.zernike.eval_stats`（统计）。

**闭环（单种子演示）**：

1. 环境：`ao_sys = TraditionalAOSystem(AOConfig(N=64, dm_actuators=4))`；静态扰动可注入 `ao_sys._turbulence_phase = SimDisturbance(cfg,(N,N)).phase()`（对齐 `sim_spgd.py:99-113` 的存/取惯例）。
2. 观测：`frame = ao_sys.focal_plane`（或 `far_field()` 口径，见 §3.4）；**只用远场强度，不读 WFS、不读注入相位**。
3. 动作：DM 电压向量，裁剪到设备真实量程（非对称）；SPGD 用 `spgd_gradient(pos, neg, disturb, maximize=True)` 生成梯度。
4. 打分： Strehl `ao_sys.observe()['strehl']` 与 PIB `power_bucket(frame, ...)`（`src/ao_shaping/utils/image/spots_calc.py`，`sim_spgd.py:13` 复用）；真值仅来自注入扰动，用于评估不进策略。
5. 统计：`paired_comparison` + `sign_flip_pvalue` + `holm_bonferroni` + `cohens_dz` 做 B 臂成对比较。

**需新增的适配**：把 `TraditionalAOSystem` 的“观测帧→电压”策略抽成统一接口供 B1 SPGD / B2 随机 / B3+ JEPA 臂插入；若走 `SimPibSystem.far_field()` 口径，需 `install_disturbance_system` 挂扰动并按 §3.4 固定单一口径。

### 4.3 明确不可复用项与理由

| 项 | 理由 |
|---|---|
| `SimulatedWFS.get_zernike()` 作任务 B 真值 | 模式间串扰实测 24%~83%，非合格波前参考（§3.3）；且无波前设定禁止使用其观测量 |
| `ShapingBenchConfig.cn2` 调湍流 | 死配置，内联 FFT 不经过后端，输出与 cn2 无关（§3.4） |
| `shape_loop` 中 `device is model` | measured-acceptance 必须独立于被信任的模型，否则闭环退化为模型自洽（`shape_loop.py:1-23`） |
| 既有 `runs/**/model_best.pt` 作本实验基线权重 | 属其他实验产物，协议冻结前引用会混入未冻结基线（§0 表） |
| `hcipy` / `soapy` | 本机未安装且协议未依赖；无需为审计安装 |

---

## 5. 离线 smoke 命令（根目录可运行，未实际执行训练）

以下命令均纯离线、CPU、小规模导入/单次前向，**不含训练、不含真实设备**。正式训练/采集按协议执行。

**5.1 环境准备（PowerShell，仓库根目录）**

```powershell
$env:PYTHONPATH='src;.;scripts;libs;libs/OOPAO'
$env:CUDA_VISIBLE_DEVICES=''
$env:AO_SKIP_CUBLAS_PRELOAD='1'
```

> 说明：`PYTHONPATH` 用正斜杠或分号均可；本机实测 `src;.;scripts;libs;libs/OOPAO` 可导入全部所需包。若 shell 将 `libs/OOPAO` 解析失败，改用反斜杠 `libs\OOPAO`。

**5.2 任务 A：Sim2f 正向 + 目标 + 指标（一次前向，秒级）**

```powershell
& .venv/Scripts/python.exe -c "import numpy as np, torch; from ml.sim2f.config import Sim2fConfig; from ml.sim2f.optics import Sim2f; from ml.sim2f.targets import draw_target; from ml.sim2f.losses import shaping_metrics; c=Sim2fConfig(); b=Sim2f(c,device='cpu'); t=draw_target('square',c.ccd_px,np.random.default_rng(0)); im=b.forward(torch.zeros(1,c.grid,c.grid),detector=False); s=torch.as_tensor(t.support[None,None],dtype=im.dtype); g=torch.as_tensor(t.intensity[None,None],dtype=im.dtype); print(c.grid,c.ccd_px,tuple(im.shape),shaping_metrics(im,g,s))"
```

预期：打印 `128 256 (1,1,256,256) {...}`，键含 `l1/ncc/ee/cv_in_support/iou50/peak_ratio`（审计已实测；平场强度对方形 support 的这些分数为正常合理性检查值，非训练结果）。

**5.3 任务 A：Teacher 单目标相位（小迭代，秒级）**

```powershell
& .venv/Scripts/python.exe -c "import torch,numpy as np; from ml.sim2f.config import Sim2fConfig,TeacherConfig; from ml.sim2f.optics import Sim2f; from ml.sim2f.targets import draw_target; from ml.sim2f.teacher import Teacher; c=Sim2fConfig(grid=64,ccd_px=64); b=Sim2f(c,device='cpu'); t=draw_target('disc',c.ccd_px,np.random.default_rng(0)); r=Teacher(b,TeacherConfig(iters=2)).optimise(torch.as_tensor(t.intensity)[None,None],support=t.support); print(type(r).__name__,r.phase.shape)"
```

预期：`TeacherResult (64,64)`（审计已实测）。`TeacherConfig` 默认 `iters=800` 仅供正式教师生成，smoke 用 `iters=2`。

**5.4 任务 A：`ml.shaping.ForwardBank` 分桶正向（小网格，秒级）**

```powershell
& .venv/Scripts/python.exe -c "import torch; from ml.shaping.physics import ForwardBank; b=ForwardBank(grid=64,device='cpu'); p=torch.zeros(1,2,64,64); p[:,0]=1; y,ex=b.forward(p,64); print(tuple(y.shape),ex.tolist())"
```

预期：`(1,1,64,64)` 与一个 bool 列表（审计已实测；日志里有 `ZernikeAmpModel grid=64` 初始化信息属正常）。

**5.5 任务 B：DM 电压→相位 + 扰动 + AO 环境观测（小网格，秒级）**

```powershell
& .venv/Scripts/python.exe -c "import numpy as np; from ao_shaping.drivers.sim.dm_optics import SimDmOptics; from ao_shaping.drivers.sim.disturbance import DisturbanceConfig,SimDisturbance; from ao_shaping.drivers.sim.compat import AOConfig,TraditionalAOSystem; d=SimDmOptics(n_actuators=16,slm_shape=(64,64),wavelength_nm=532.0); d.set_voltages(np.linspace(0,100,16)); print('dm',d.phase().shape,float(d.phase().max())); s=SimDisturbance(DisturbanceConfig(mode='static',cn2=1e-14,distance_m=1.0,thermal_halo_pv_waves=0,seed=1),(64,64),beam_w0=8); print('dist',s.phase().shape,s.stats()); a=TraditionalAOSystem(AOConfig(N=64,dm_actuators=4)); print('ao',a.observe())"
```

预期：DM 相位 `(64,64)`、扰动 `(64,64)` 与实测统计、`observe()` 含 `strehl`/`power`/`phase_rms`。会打印 stroke 未标定警告（§3.1），属预期。

**5.6 统计口径 smoke（纯函数，秒级）**

```powershell
& .venv/Scripts/python.exe -c "from ml.zernike.eval_stats import sign_flip_pvalue,cohens_dz,paired_comparison; d=[0.1,-0.2,0.3,-0.05]; print(sign_flip_pvalue(d),cohens_dz(d),paired_comparison(d,'smoke'))"
```

预期：打印符号翻转 p 值、Cohen's dz 与一条 `paired_comparison` 记录（纯函数，无文件与设备副作用）；三个函数签名见 §2.4。

---

## 6. 风险与口径提醒（交 owner 复核）

1. **零级扣除只作诊断**：不得用于推翻 `pib_term`/`shape_sum` 主判据（协议 §3.3）。
2. **扣台基/扣零级并列**：EE/CV 等扣减口径与冻结口径并列标注，不构成翻案（项目既有规则）。
3. **device ≠ model**：任务 A 闭环的 measured-acceptance 必须独立（`shape_loop.py:1-23`）。
4. **任务 B 真值来源**：仅注入扰动用于打分，WFS 观测量禁用、注入相位不进策略（§3.3）。
5. **口径统一**：任务 B 远场帧口径（`SimPibSystem.far_field()` vs 直接 FFT）须固定其一并写入冻结记录（§0 表、§3.4）。
6. **权重冻结**：既有 `runs/**` 权重不得直接当基线；按协议训练或显式冻结一份（§4.3）。
7. **边界守住**：本审计未运行任何训练/采集，未操作硬件；owner 运行上面 smoke 命令时同样应保持纯离线，设备占用须另按 `docs/dev/hardware_discipline.md` 申报。
