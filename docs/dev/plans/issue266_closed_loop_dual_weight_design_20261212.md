# 双权重交替闭环整形设计（可微相位优化权重 × 正向预测权重）（2026-12-12）

> **GitHub issue**: #266（闭环双权重整形：可微相位优化权重与正向预测权重交替交互的设计立项）— 本计划服务该 issue 的设计/采集目的。
> **kind**: data-collection（设计口径冻结，后续最小闭环采集以此为立项依据）
> **采集目的**：判定「相位优化权重与正向预测权重交替交互、实测远场回灌为正向预测训练数据」这一双权重闭环是否能在现台架上跑通最小一轮，并冻结设计口径。
> **门禁**：设计口径在本文件冻结；**不因报告落地或时间流逝而关闭 issue**。
> **设备声明**：本文件为离线设计，不占用任何设备（SLM/CCD/激光均不动）。后续实际采集需按 `docs/dev/hardware_discipline.md` 前后报告占用与释放，且必须待 SLM #1 硬件放行（见 §5.3 硬约束 G1）。

---

## 0. 前置条件（解锁本设计的硬门）

- [ ] **不占台架**：本文件是离线设计文档，设计阶段不打开任何设备、不写任何采集代码（§5.4 边界）。
- [ ] **光瞳内门控与几何重建**：光瞳受照边界（R=262 px @ 面板 (1050,712.5)，2026-12-02/08 实测）与相位面板覆盖口径必须先定下来，否则正/反向权重的输入输出口径不一致（§5.3 硬约束 G2；结论引用：光瞳内门控与光斑尺寸可行性验证之前，任何 target→phase 模型都无法在机上证明优于平场基线，见 `report/shape_trials/forward_baseline_20261210/forward_baseline_20261210.md` §「不应作为模型精度结论引用」）。
- [ ] **SLM #1 硬件放行**：`SLM_Ctrl_Open` 不再返回 −10002（运行手册 `docs/dev/plans/pupil_gate_capture_runbook_20261211.md` 前置条件）。

未满足则**不得启动**后续采集；设计文档本身不受此限（纯离线）。

---

## 1. 链路定位：本方案挂在哪些现有组件上

> 以下接口与数据流均为**实际读源**所得（非按名字猜测）。每个组件标注文件与行号，读的是「类/函数签名 + 调用路径」。

### 1.1 可微 SLM 相位优化（A 权 · 相位优化权重）

| 组件 | 位置 | 实际接口 | 读到的职责 |
|---|---|---|---|
| `FrozenDefocusForward` | `src/ao_shaping/algorithm/signal_processing/differentiable_defocus_uniformity.py:324` | `__init__(params: FrozenDefocusParameters, camera_xy, *, device=None, pupil_gate=None, amplitude_gate=None)` | 冻结物理预测：128 控制网格相位 → 相机采样网格强度。**类自身不持有可训练参数，唯一叶子是传入相位**（:331）。对 phase 可微 |
| 同上 `.predict` | 同文件 `:559` | `predict(phase, *, focus_phase=None, carrier_phase=None, exposure_ms=None)` | 返回相机采样网格强度（可微）。命令总相位先形成，再经 `scoped_command_phase` 应用极性，`apply_command_panel_layout` 处理面板中心填充/裁剪 |
| `UniformityObjective` | 同文件 `:668` | `cv(image, mask)` / `phase_smoothness(delta_phase)` | 固定掩膜内 CV²（可微）；`mask_box`/`mask_core` 优化前冻结 |
| `DifferentiableUniformityOptimizer` | 同文件 `:821` | `update(measured_intensity=None)`, `accept(...)`, `current_phase`, `last_candidate_prediction` | 在**冻结**物理预测上做可微均匀度优化（类式 API，一步一调）。一步：合成总相位 → 前向 → 损失（模型或实测锚定）→ 反传 → Adam → 增量投影到照明加权 RMS ≤ cap → 去 piston → 去整体倾斜 |
| 同上 锚点缓存 | 同文件 `:941` | `_anchor_pred` | **只由 `accept` 失效**，前提是 `forward` 自身没变过（:827-833 明确警告：原地改动 `exposure_ms`/`amplitude`/`residual_values` 必须重新构造优化器） |
| `run_accept_policy` / `AcceptPolicyTrace` / `policy_cv` | 同文件 `:1143` / `:1082` / `:1073` | — | accept 策略轨迹（每步是否接受、锚点/候选 CV²、RMS 预算），**已是现成的「接受/拒绝」机制** |
| `IterativeOptimizer` | `src/ao_shaping/algorithm/signal_processing/iterative_base.py:26` | `update()`, `run()`, `is_converged()`, `convergence_history()` | 抽象基类；`DifferentiableUniformityOptimizer` 继承它 |

**调用方（A 权实际被谁用）**：
- `scripts/slm/target_phase_inversion_20261210.py` —— 目标相位反演链：`invert_phase(fwd, params, ...)`（:278）、`render_predicted(...)`（:310）、`physical_intensity(...)`（:152）、`fit_nuisance(...)`（:215，实测 nuisance 拟合：增益/背景/零级位置）、`forward_fidelity(pred, meas)`（:334）。**输入是目标 + 冻结前向；输出是面板相位**。
- `tools/slm/transfer/validate.py` / `workflow.py` —— 锚定闭环部署路径（构造优化器**之前**设 exposure，:831-833）。

### 1.2 正向预测模型（B 权 · 正向预测权重）

| 组件 | 位置 | 实际接口 | 读到的职责 |
|---|---|---|---|
| `PhysicalForwardFit` | `src/ao_shaping/algorithm/signal_processing/physical_forward_fit.py`（经 `fit.py:420` 导入） | `PhysicalForwardFit(phases, images, xy, matrix, 0., train, old.amplitude_center_xy, ...)`（`fit.py:496`） | 相位→远场的物理前向拟合；优化 Z5..Z11，索引 `basis_arrays[j]`（:466-470） |
| `build_fit_model` | `src/ao_shaping/tools/slm/transfer/fit.py:383` | `build_fit_model(dataset, checkpoint, *, span, device=None, adaptation="full", ...)` | 从数据集 + 冻结检查点组装可拟合模型 |
| `load_dataset` | 同文件 `:109` | `load_dataset(directory, size, span, samples=None, *, train_all=False, return_noise=False)` | 从 capture manifest 组装训练/验证对；`samples` 是内存 payload（`capture.capture` 返回），只需 `model_phase` + `raw_frames`；`train_all=True` 折叠验证/测试入训练（重拟合） |
| `fit(args)` / `fit_adaptive(args)` | 同文件 `:682` / `:869` | — | 冷启动拟合 / 验证选择基线 + 回退（alignment→full 升级） |
| `save_latest_model` | `src/ao_shaping/tools/slm/transfer/latest_model.py:42` | `save_latest_model(checkpoint: Path, serial: str|None) -> Path|None` | 把检查点（含 `frozen_parameters.json`）按 SLM 序列号原子替换保存到 `data/slm_models/<serial>/latest` |
| `serial_from_capture` | 同文件 `:28` | `serial_from_capture(session_dir)` | 从 `capture/.capture_done` 读 `slm_serial` |
| `models_root` | 同文件 `:23` | `models_root() -> Path` | 权重目录 = `weights_dir()`（环境变量 → 配置 → `<数据目录>/slm_models`） |
| `load_frozen_parameters` | `differentiable_defocus_uniformity.py:298` | `load_frozen_parameters(checkpoint_dir, *, fft_size=1024, pixel_samples=..., grid_size=128)` | 从 refit 检查点读出冻结参数（沿 `config.json` 取上游 `ramp_matrix`） |

**调用方（B 权实际被谁用）**：`scripts/slm/target_phase_inversion_20261210.py::load_checkpoint`（:111，读 `frozen_parameters.json` → `FrozenDefocusParameters.from_dicts(...).effective_parameters()`）→ `build_forward`（:121，构造 `PupilGate` + `FrozenDefocusForward` 带 `pupil_gate`/`amplitude_gate`）。

### 1.3 实测远场光斑采集（测量回灌这一线）

| 组件 | 位置 | 实际接口 | 读到的职责 |
|---|---|---|---|
| `Recorder` | `scripts/slm/target_phase_inversion_bench_capture_20261211.py:208` | `save_frame(frame, *, rel_path, label, role, extra)` / `save_phase(gray, rel_path, label, phase_rad)` | 逐帧 `np.save` + manifest 行（path/bytes/dtype/shape/sha256/label/role），`save_phase` 记 `phase_rad_sha256` |
| `_display_and_grab` | 同文件 `:155` | — | 下发相位 → 抓帧（显示+采集原子对） |
| `_determine_exposure_window` | 同文件 `:345` | — | 曝光窗口探测（`AO_DAHENG_MAX_EXPOSURE_MS` 显式上限，避免倍增阶梯被首档噪声峰带偏） |
| `_freeze_denominators` | 同文件 `:373` | — | 冻结分母（平场/参考帧） |
| `_capture_plan` | 同文件 `:460` | — | 采集计划构造（形状 × seed/final） |
| `SentinelError` / `CaptureHardStop` / `Concurrency` | 同文件 `:262-270` | — | 采集哨兵/硬停/并发锁 |
| `pupil_gate_capture_20261211.py` | `scripts/slm/pupil_gate_capture_20261211.py` | `GateResult`(:125) / `GateReport`(:136) / `_check_gates`(:217) / `_build_plan`(:303) / `_run`(:507) / `_dry_run`(:414) | 光瞳门控采集；**`-10002` 只做一次 Windows 侧枚举判定，绝不反复 open**（:29/:646） |
| `PupilGate` | `src/ao_shaping/utils/wavefront/pupil_gate.py:58` | `phi_out = wrap(phi * gate + (1 - gate) * piston)` | 门控 = 命令相位上的后处理（不加 FFT）；盘外驱到 uniform `piston`（默认 0 gray） |
| `resolve_pupil_gates` / `gates_from_bench_geometry` / `PupilGeometryDecision` | `src/ao_shaping/algorithm/signal_processing/pupil_gate_geometry.py:379` / `:94` / `:182` | `gate_radius_px`(:43) / `panel_cover_radius_px`(:280) / `gate_energy_ledger`(:114) | 几何→门控解析；`find_latest_pupil_geometry_decision`(:254) 取最新决策 |

### 1.4 数据流总览（现状）

```
目标掩膜(mask_core) ──┐
                     ▼
              ┌───────────────────┐   frozen_parameters.json
              │  A: FrozenDefocus │◄──────────────────┐
              │    Forward +      │  (冻结前向=冻结B)  │
              │  UniformityOptim. │                   │
              └────────┬──────────┘                   │
                       │ 面板相位(128网格/1920x1200)    │
                       ▼                               │
              ┌───────────────────┐                   │
              │  bench capture    │  (Recorder→.npy    │
              │  target_phase_... │   +manifest+sha)   │
              └────────┬──────────┘                   │
                       │ 实测远场                      │
                       ▼                               │
              ┌───────────────────┐                   │
              │  B: Physical      │──fit/refit──► 冻结前向（回灌）
              │  ForwardFit       │   (fit.py:682)
              └───────────────────┘
```

**关键断点**：现状 A 权用**冻结**前向（B 权的一次性产物，`latest` 模型），B 权用**历史采集**离线拟合；A 权产出相位后**从不**把实测远场回灌给 B 权重拟合，两条线不交互。这正是本方案要加的一环。

---

## 2. 两权重分工与交替节奏

### 2.1 分工

| 权重 | 角色 | 输入 | 输出 | 可微性 |
|---|---|---|---|---|
| **A（相位优化权重）** | 执行可微 SLM 相位优化 | 目标掩膜 `mask_core` + 冻结前向（B 的当前快照） | 面板相位（128 控制网格 / 命令面板灰度） | 相位是可微叶子（`FrozenDefocusForward` 唯一叶子） |
| **B（正向预测权重）** | 优化正向预测 | 面板相位（控制网格） | 相机采样网格远场强度 | 参数（Z5..Z11、增益、背景、幅度中心/宽度、低通对比）经 `PhysicalForwardFit` 优化 |

**本质**：B 是 A 的「环境模型」（相位→远场的可微代理），A 是 B 的「数据生成器」（B 需要覆盖相位的多样样本才能拟合）。二者互为依赖，交替更新构成闭环。

### 2.2 交替节奏（一轮 = A 一步/B 一轮）

> 「把正向预测加载到 SLM、测远场光斑、作为训练数据」转成可执行步骤。

**最小可执行一轮（闭环单次交互）：**

| 步骤 | 谁算/谁测/谁存 | 动作 | 落盘格式 | 备注 |
|---|---|---|---|---|
| S0 | B（离线） | 载入 `latest` 冻结前向作为 A 的 `forward` | `data/slm_models/<serial>/latest/frozen_parameters.json` | `load_frozen_parameters` → `build_forward`（`PupilGate` 门控） |
| S1 | A（离线） | `DifferentiableUniformityOptimizer(forward, UniformityObjective(mask_box, mask_core), seed_phase, ...)` 跑 `run_accept_policy` 若干步，得面板相位 φ* | 相位 `np.save`（.npy）+ sha256 | `update(measured_intensity=None)` 纯模型路径；或 `update(measured_intensity=实测锚定)` 混合路径 |
| S2 | 采集（台架） | `_display_and_grab(cam, slm, φ*)`；`_determine_exposure_window` 定曝光；`_freeze_denominators` 冻结分母；`Recorder.save_frame`/`save_phase` | `data/capture/<run>/<frame>.npy` + `capture_manifest.json` + `.capture_done`（含 `slm_serial`） | **每帧带 sha256 + label/role + `phase_rad_sha256`**（`Recorder` 现成字段） |
| S3 | B（离线重拟合） | `load_dataset(run_dir, size, span)` 组装训练对（`model_phase` + `raw_frames`）→ `build_fit_model` → `fit`/`fit_adaptive` | 检查点目录（`frozen_parameters.json` 等）→ `save_latest_model(checkpoint, serial)` | `train_all=True` 折叠旧数据入训练（重拟合口径，`fit.py:127-130`）；新数据必须带 `model_phase`（payload 或 manifest `file`） |
| S4 | 闭环判据 | 用新 B 的 `forward_fidelity(pred, meas)` 与 A 的 `policy_cv` 判是否收敛/发散 | 指标 JSON（CV、EE_ROI、target_pearson、相对 L1） | 详见 §5.2 / §6 |

**多少样本一轮、多久一轮：**
- **样本量**：一轮最小 = 1 个相位（S1 一次优化产 1 个 φ*），但 B 重拟合需要多样性 → 建议一轮采 **8–16 个相位**（含 2–4 个重复帧用于噪声估计 `return_noise=True`，`fit.py:132-136`），训练/验证各半（`--capture-count` 默认 12，训练/验证各半，见 `docs/user/cli-reference.md:304`）。
- **一轮时长**：离线 A 一步 ~ 数十秒（128 网格 FFT 前向）；台架采集 8–16 帧 ~ 数分钟（含曝光窗口探测 + 暗帧库 + settle 等待）；B 重拟合 ~ 数分钟。**一轮合计约 10–20 分钟**（估计值，无实测来源；纯离线路径可缩短到数分钟）。

**节奏选择（本设计推荐）：** 慢速交替（B 更新频率 ≪ A 更新频率）。即：A 在一轮内跑完 accept 策略收敛，才触发一次 B 重拟合；B 更新后 A 重新构造优化器（**必须重新构造**，因锚点缓存以 `forward` 未变为前提，:827-833）。若每步 A 都触发 B 重拟合，会因「A 相位在 B 训练分布外」而放大模型外推误差。

---

## 3. 与现有 RL / 迭代类方案的异同

### 3.1 仓库里已有的 RL / 迭代结构（已核实）

| 结构 | 位置 | 是什么 | 与本方案关系 |
|---|---|---|---|
| SAC（Soft Actor-Critic） | `src/ao_shaping/optimizer/rl/sac_train.py` / `sac_turbulence_train.py`（stable_baselines3 `SAC`，`StaticAberrationAOEnv`） | 训练 SAC 校正**随机静态 Zernike 像差**（仿真，n-grid=32, n-actuators=4, n-zernike-modes=6, zernike_coeff_std=0.16） | **不同子系统**：波前校正（仿真），不是光束整形闭环。但**结构上可类比双权重**：actor=相位/动作、critic 侧≈B 权（相位→远场回归拟合器，不输出价值；本方案无奖励，见 §3.2 第 2 条） |
| `scripts/rl/*` | `sweep_sac_rl.py` / `run_long_sac_experiments.py` / `run_curriculum_mamba_turbulence.py` | SAC 超参扫描 + 长跑 + 课程学习（湍流） | 同为仿真 RL 实验管理，非台架整形 |
| `IterativeOptimizer` | `iterative_base.py:26` | 迭代优化抽象基类 | **本方案 A 权直接继承它**；但它是确定性梯度迭代，不是 RL（无奖励/策略网络） |
| `run_accept_policy` / `AcceptPolicyTrace` | `differentiable_defocus_uniformity.py:1143` / `:1082` | accept/拒绝策略（锚点 vs 候选 CV²） | **本方案 A 权已有现成的「接受/拒绝 + RMS 预算」机制**，是闭环稳定性的一半 |
| `fit_adaptive` | `fit.py:869` | 验证选择基线 + 回退（alignment→full） | B 权已有「验证选择 + 回退」，防止 B 过拟合的现成防御 |
| 低秩/无波前校正 | `optimizer/rl/lr.py` / `lr_wfs.py` / `rl_wfs.py` | 低秩 / WFS 相关 RL | 波前域，非整形 |

### 3.2 本方案相对现状的**增量**

1. **闭环连接**（新增）：把「A 权产出相位 → 实测远场 → 回灌 B 权重拟合 → 新 B 冻结给 A」这条交互显式接起来。现状两条线各自离线、不交互（§1.4 断点）。
2. **双权重互为环境模型/数据生成器**（新增语义）：与 SAC 的 actor-critic 同构，但**不需要奖励信号**——A 的奖励/损失是 `UniformityObjective.cv`（固定掩膜 CV²），B 的损失是拟合残差；二者都不是标量奖励而都是可微损失。因此本方案是「**无奖励的 actor-critic 对偶**」，RL 只是参考结构（用户语「参考强化学习的双权重」），实际实现走 `IterativeOptimizer` + `PhysicalForwardFit`，不引入策略网络/采样器。
3. **可微前向作为可微环境**（复用而非新增）：`FrozenDefocusForward.predict` 对相位可微，A 权靠它反传；这是与黑箱 RL（SAC 需采样）的关键差异——**不需要 RL 的探索/奖励工程**。
4. **实测锚定混合路径**（可选增量）：`DifferentiableUniformityOptimizer.update(measured_intensity=...)` 支持实测锚定（模型或实测损失切换），可让 A 在「B 不准确时」退到实测锚定，属现成接口的再组合。

### 3.3 结论
仓库**已有** RL/迭代结构（SAC 波前校正仿真、`IterativeOptimizer`、`run_accept_policy`），但没有**整形闭环的双权重交替交互**。本方案是**新增结构**（新增闭环连接 + 双权重互为环境/生成器的语义），但**完全建立在现有组件之上**：A 权 = `DifferentiableUniformityOptimizer`，B 权 = `PhysicalForwardFit` + `save_latest_model`，采集 = `Recorder` + `pupil_gate_capture`，无新增核心算法类（只加编排/循环与数据回灌适配）。

---

## 4. 需要什么新增量与验证路径

### 4.1 最小可用闭环（能跑通一轮交互）所需的量

| 量 | 来源 | 最小要求 |
|---|---|---|
| 相位 φ | A 权输出 | 1 个（建议 8–16 个/轮） |
| 正向模型 B | `latest` 冻结前向 + `PhysicalForwardFit` | 1 份 `frozen_parameters.json`（可复现 `load_frozen_parameters`） |
| 实测远场 | `Recorder.save_frame` | ≥1 帧对应 φ（建议含重复帧估计噪声） |
| 指标 | `forward_fidelity` / `policy_cv` / `UniformityObjective.cv` | CV²、EE_ROI、target_pearson、相对 L1 |
| 门控 | `PupilGate` + `resolve_pupil_gates` | `gate_radius_px` + `piston`（盘外相位） |

**最小闭环脚本（新增编排层，非核心算法）：** 一个驱动函数按 S0→S4 串起「A 优化 → 采集 → 回灌 → B 重拟合 → 判据」；数据落盘沿用 `Recorder` + `latest_model` 格式（`capture_manifest.json` / `frozen_parameters.json` / `.capture_done`），**不发明新格式**（不新增代号/文件名为正式术语，遵守硬约束）。

### 4.2 验证路径（每轮闭环的判据，采集前冻结）

| 判据 | 公式/来源 | 阈值（预注册口径） | 通过/失败 |
|---|---|---|---|
| B 前向保真 | `forward_fidelity(pred, meas)` 相对 L1 | ≤ 目标（参考现有 `forward_baseline_20261210` 存档相对 L1 量级；具体数值待采集前从该报告冻结） | 通过则 B 可信 |
| A 均匀度收敛 | `policy_cv`（= √l_cv） | 单调下降且 ≤ 目标 CV | 通过则 A 有效 |
| 闭环单调性 | 相邻两轮 `policy_cv` 不反弹 | 反弹 > 阈值 → 判发散（§6 早期信号 R1） | 未过即未过 |
| 回灌数据有效 | B 重拟合后 `forward_fidelity` 不劣于拟合前（留出集） | 留出集 L1 不升 | 不满足则判 B 过拟合（§6 R2） |

**验证路径分层**：先纯离线（A/B 各自单测 + 回灌数据用历史 `pupil_gate_capture_20261211` 或 `forward_baseline_20261210` 存量帧模拟），再台架最小一轮（SLM #1 放行后）。**离线层不占台架，可立即做**；台架层被 G1 挡住。

> **阈值冻结登记（2026-12-17）**：§4.2 表中 A 目标 CV 与 B 前向保真相对 L1 的数值、干净基线分布与可复算公式见 [`issue266_dual_weight_threshold_freeze_20261217.md`](issue266_dual_weight_threshold_freeze_20261217.md)；原表口径不改写。

---

## 5. 现台架硬约束：能立即做 / 被挡 / 必须先解决

### 5.1 能立即做（纯离线，无设备）
- A 权单测：`DifferentiableUniformityOptimizer` 在冻结前向上跑 `run_accept_policy`，验证可微收敛（纯 torch，`--device cpu` 可用）。
- B 权单测：`fit.py` 在存量 capture 上重拟合（`fit_adaptive` 的 alignment→full 回退已现成）。
- **回灌闭环模拟**：用 `pupil_gate_capture_20261211` / `forward_baseline_20261210` 的存量（相位, 实测远场）对替代台架，跑 S0→S4 的离线版，验证「A 产相位 → B 用该相位重拟合 → 判据」的端到端数据流（**数据格式与 `Recorder`/`latest_model` 一致**，不需要真实设备）。
- 设计口径冻结（本文件）。

### 5.2 被现有约束挡住的（硬约束）
| 约束 | 证据 | 影响 | 状态 |
|---|---|---|---|
| **G1 SLM #1 物理缺席** | `SLM_Ctrl_Open` 返回 −10002（`pupil_gate_capture_runbook_20261211.md:21/51/294/301`）；运行手册明令「SLM #1 当前物理缺席，所有步骤仅允许 `--dry-run`/纯离线路径」 | **台架最小一轮（S2 实测采集）不能做** | 被挡，待硬件放行 |
| **G2 光瞳内门控未定** | 实测受照光瞳 R=262 px @ (1050,712.5)，相位却散到整块 1920x1200 面板（光瞳仅占 9.36% 面积）或用旧 `panel_disc_radius=200`（面积 58%）；光瞳外 42% 面积不被调制、留在 0 级 | B 权输入（面板相位）与 A 权模型域（受照光瞳）**口径不一致** → 两个权重互相外推；`FrozenDefocusForward` 建模高斯幅度覆盖整板，台架只照亮硬边圆盘 | **必须先解决**（完成光瞳门控与几何重建，`resolve_pupil_gates` / `gates_from_bench_geometry` 已具备） |
| **G3 0/+1 级各半、窗口重叠** | `zero_order_g0_over_f0 = 0.54611`、`plus1_over_f0_mean = 0.54207`、`overlap_frac_of_r1_window = 0.27178`、`clean = false`（`docs/dev/offline_analysis_20261130_summary.md:32`） | 固定窗口落到 ±1/0 级重叠区，`eta_s` 全负（−0.183…−0.1025），须改用 `eta_d_area_cap`（0.3845–0.4576 稳定）作主口径；EE_ROI 口径同样受影响 | 被挡（窗口口径未定），**必须换干净窗或改用 `eta_d_area_cap` 作主口径** |
| **G4 曝光窗口 2–50 ms** | 2026-10-22 实测：20 ms 起不饱和，峰值落 100–200 需 50 ms；噪声底 4 counts @0.05ms；0.2ms 采集 = 全在读出噪声 | B 权拟合的曝光归一化必须用 2–50 ms 窗口；`AO_DAHENG_MAX_EXPOSURE_MS` 须显式设（避免 2.07ms 假上限） | 已知约束，A/B 拟合需显式传 `exposure_ms` |
| **G5 相机不在 2f 焦面** | 瞳面菲涅尔矫正 f_v = 1597.4 mm（D≈+0.559 m⁻¹）；平场 FWHM 44–80 px 随时刻变化 | 相位→远场的映射带常驻离焦；B 权模型必须含离焦项（`FrozenDefocusParameters` 已有 `defocus_diopter`） | 已知约束，B 权已建模 |
| **G6 模型-实测失配** | `FrozenDefocusForward` 在 pilot 批：模型 EE_ROI 0.10–0.13 vs 实测 0.26–0.32、CV 0.10–0.20 vs 0.59–1.24、target_pearson 排序一致性 9/28（低于随机）；模型给出「完美」星/方/三角、实测全是弥散圆斑（88% 能量 r≤80px 焦斑） | A 权若完全依赖冻结 B，会「在模型空间优化出完美形状、台上全是圆斑」——**这正是双权重闭环要修的问题**（B 回灌实测后可逐步矫正），但**首轮必须用实测锚定或混合路径**否则 A 无意义 | 已知，本方案是修正手段；但**首轮 A 必须 `update(measured_intensity=实测)` 或设模型置信度门限** |

### 5.3 必须先解决的（按优先级）
1. **G2 光瞳内门控 + 几何重建**（`resolve_pupil_gates` / `gates_from_bench_geometry` + `find_latest_pupil_geometry_decision`）——正/反向口径一致的前提。**结论引用**：光瞳内门控与光斑尺寸可行性验证之前，任何 target→phase 模型都无法在机上证明优于平场基线（`report/shape_trials/forward_baseline_20261210/forward_baseline_20261210.md` §「不应作为模型精度结论引用」）。
2. **G3 窗口口径**（换干净窗或 `eta_d_area_cap` 作主口径）——EE_ROI/CV 指标可信的前提。
3. **G1 SLM #1 放行**——台架最小一轮的前置。

### 5.4 边界
本设计文档不构成设备启动、长时间运行、阈值修改或关闭 issue 的授权；不写任何采集/驱动代码；只做离线设计 + 存量数据回灌模拟。

---

## 6. 风险与备选（失效模式、早期信号、退出条件）

| # | 失效模式 | 可核查的早期信号 | 退出条件（触发即停/改道） | 备选 |
|---|---|---|---|---|
| R1 | **发散**（A 相位在 B 模型空间跑飞，`step_rms_cap` 兜不住） | `policy_cv` 连续 3 步反弹 > 阈值；`unlocked_rms`/`total_rms` 超出照明加权 RMS 预算 | 反弹即停 A，回退到上一次 `accept` 的相位（`AcceptPolicyTrace` 有 `accepted_flags`/`accepts_after`） | 降 `lr`、降 `step_rms_cap`；改 `update(measured_intensity=实测)` 实测锚定 |
| R2 | **模式坍塌**（B 把实测噪声/0 级残余学进模型，A 依赖它产生同一种形状） | B 重拟合后留出集 `forward_fidelity` L1 不降反升；`gain`/`background` 漂出物理范围；B 的 `target_pearson` 排序一致性 < 随机（9/28 量级） | 判 B 过拟合，弃该次 B 更新，保留旧 B（`fit_adaptive` 的 validation-selected 基线回退现成） | `train_all=False` 保持 train/valid 划分（**本行仅为过拟合回退语境**；正常重拟合路径见 §2.2 S3 的 `train_all=True`，两者不冲突，按当时是否过拟合择一）；`return_noise=True` 用重复帧估计噪声加权；`--capture-count` 增加验证份额 |
| R3 | **B 过拟合到采集噪声**（重复帧噪声被当信号） | `return_noise` 估计的噪声方差 > 信号方差；B 在重复帧上预测方差 ≪ 实测重复帧方差 | 停止回灌，改用 `repeat_noise` 加权（`fit.py:132-136` 的 `noise` 映射） | 增加每相位重复帧数（≥3） |
| R4 | **可微相位优化与实测不一致**（A 在模型空间最优、台上劣化） | A 的 `last_candidate_prediction`（模型）与 `_display_and_grab` 实测的 `forward_fidelity` L1 > 阈值；实测 CV 不降 | 切 `update(measured_intensity=实测)` 锚定路径；暂停 A，先修 B（G2/G3） | 混合路径：模型损失权重 + 实测锚定损失权重 |
| R5 | **数据不充分**（B 训练相位分布单一，回灌自证） | B 拟合后验证集多样性指标（相位间相关性）过高 | 增加采集相位多样性（不同 seed/形状/幅度），不只用 A 收敛解 | 用 `target_phase_inversion_20261210.py` 的 few-shot 形状集作探索相位 |

**总退出条件**：任一轮 R1–R5 触发即停该轮，记录 `AcceptPolicyTrace` / 拟合 `result.json` / `forward_fidelity` 为证据；连续 3 轮无通过判据（§4.2）则整个闭环暂停，回到 §5.3 的「必须先解决」清单。

---

## 7. 命令（离线；参数待核实，执行前先对照脚本 argparse 定义）

```bash
# A 权单测（纯离线，cpu）：冻结前向 + 均匀度优化
# ⚠️ 参数未核实：--invert-steps/--fit-steps 需对照 scripts/slm/target_phase_inversion_20261210.py argparse 定义确认
python -m scripts.slm.target_phase_inversion_20261210 --device cpu --invert-steps 260 --fit-steps 240

# B 权单测（纯离线）：存量 capture 上重拟合
# ⚠️ 参数未核实：--checkpoint/--span 需对照 ao_shaping/tools/slm/transfer/fit.py argparse 定义确认
python -m ao_shaping.tools.slm.transfer.fit --out <tmp_out> --checkpoint <latest> --span <span>

# 回灌闭环模拟（存量数据替代台架，端到端数据流验证）
# 编排层：S0 载入 latest → S1 A 优化得相位 → S3 用存量 (相位,远场) 重拟合 B → S4 判据
```

> 实际采集命令（S2）见 `pupil_gate_capture_runbook_20261211.md` §3，且仅在 G1 放行后、另立采集计划时执行。

---

## 8. 产物落盘与溯源
- 设计文档：`docs/dev/plans/issue266_closed_loop_dual_weight_design_20261212.md`（本文件，绑定 issue #266）
- 回灌闭环模拟输出：`data/debug/closed_loop_dual_weight_sim/<UTC戳>/`（相位 .npy + manifest + 指标 JSON，沿用 `Recorder` 格式）
- 结论报告：`report/shape_trials/closed_loop_dual_weight_<date>.md`（登记 `provenance.py::REPORTS`）
- 流水账：`docs/logs/beam-shaping/`

---

## 9. 已登记术语（按 `docs/terminology_glossary.md` §3 格式，已登记，待 SLM 实测验证）

| 编号 | 术语/别名 | 定义 | 日期 | 说明 |
|---|---|---|---|---|
| T-106 | 双权重交替闭环（dual-weight alternating closed loop） | 相位优化权重（A）与正向预测权重（B）互为环境模型/数据生成器、交替更新并回灌实测远场的闭环结构 | 2026-12-12 | 本设计登记——与 SAC actor-critic 同构但无奖励（A 损失=固定掩膜 CV²，B 损失=拟合残差）；代码标识符沿用 `DifferentiableUniformityOptimizer` / `PhysicalForwardFit` / `Recorder`。**不入** `term_unify_20261016.py` 强制规则 |
| T-107 | 实测远场回灌（measured far-field replay） | 把 A 权产出相位加载到 SLM 实测的远场光斑作为 B 权训练数据的动作（S2→S3），与 `latest_model.py` 的检查点替换配合 | 2026-12-12 | 本设计登记——数据格式沿用 `Recorder.save_frame`（.npy + manifest + sha256）与 `frozen_parameters.json`，不新设格式。**不入** `term_unify_20261016.py` 强制规则 |

> 登记状态：已按 §3 格式登记至词表（T-106/T-107，2026-12-12），**已登记，待 SLM 实测验证**——登记经用户确认保留；不改 T-101 行。

---

## 10. 边界（重申）
- 本文件是**离线设计**：不打开任何设备（SLM/CCD/激光）、不写采集/驱动代码、不 commit。
- 不触碰：`data/capture/pupil_geom_rotation_20261211/`、`data/capture/pupil_gate_20261211/`、`report/shape_trials/forward_baseline_20261210/`、`weekly_shaping_20261211/`、`light_field_shaping_weekly_20261211/`、`src/ao_shaping/drivers/ccd/*`、`src/ao_shaping/gui/ccd/beam_quality/*`、`src/ao_shaping/gui/slm/transfer_desktop/page.py`、`src/ao_shaping/tools/ccd/dark_subtract.py`、`tests/ao_shaping/tools/ccd/*`、`err.txt`、`out.json`、`.gitattributes`、`docs/terminology_glossary.md` 的 T-101 行。
- 不修改历史报告与预注册阈值；不新建与用户指令相悖的「代号」。
