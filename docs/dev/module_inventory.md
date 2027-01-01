# Module Inventory — AO-Shaping

> 本文件是根 `AGENTS.md` 的子文件：把各模块的详细登记（optimizer / runners /
> utils / tools）移出根文件，以精简根入口。根 `AGENTS.md` 仅保留索引与指针；
> 完整口径以本文件为准。术语、环境变量、CLI 命令等其它专题见
> `./` 下对应子文件。

---

## Project Structure Tree

> 外迁自根 `AGENTS.md`；逐文件详解见 [project_structure.md](project_structure.md)。

```
AO-shaping/
├── src/
│   ├── ao_shaping/               # Main package
│   │   ├── main.py                   # CLI entry point (Click-based, 21 子命令)
│   │   ├── runners/                  # CLI 编排层 (设备生命周期 + 结果保存); 逐文件见 ./project_structure.md
│   │   │   ├── __init__.py               # 惰性 re-export (_LAZY_RUNNERS / R-27, PEP-562)
│   │   │   ├── runner_common.py          # 共享辅助 (resolve_dm / patch_sim_*_shaping)
│   │   │   ├── voltage_io.py             # 电压取整/落盘/PIB 调试绘图 (自 runner_common 外提, #205; re-export 回 runner_common)
│   │   │   ├── matrix_runner.py          # dm-matrix + hadamard-matrix
│   │   │   ├── zernike_search_runner.py  # ga-zernike
│   │   │   ├── nlight_dm/                # wf_runner.py / axis_beam_runner.py / pipeline_runner.py / combined_runner.py
│   │   │   ├── micro_drive/              # voltage_runner.py (alt / full-voltage)
│   │   │   └── slm/                      # slm_shaping_runner.py / gsnet_runner.py / gs_refine_runner.py / model_in_loop_runner.py / model_in_loop_session.py / rms_zernike_runner.py / zernike_matrix_runner.py / offset_runner.py / turb_shaping_runner.py
│   │   ├── algorithm/                # 优化算法 (gradient / heuristic / signal_processing / tabu / goal_functions)
│   │   ├── drivers/                  # 硬件抽象层 (ccd / dm / slm / wfs / tm / sim); 详见 drivers/AGENTS.md
│   │   ├── optimizer/                # 高层优化策略 (wf / wfless / rl)
│   │   ├── utils/                    # 工具 (io / image / wavefront / slm + cli_params.py)
│   │   ├── ml/                       # ML (gsnet / hwdataset / jepa / phase / zernike); 详见 ./project_structure.md
│   │   ├── tools/                    # 独立工具 (SLM 相位采集 / Micro-DM 采图 / 训练数据采集 / dual_spot_fsm 双目快反核心库)
│   │   ├── display/                  # 可视化 (窗口 / 帧 / 渲染器)
│   │   └── gui/                      # GUI, 按设备域分包; 多为 Streamlit (r50 / dm / slm / zernike / ccd), dual_spot_fsm 为 PySide6 桌面界面
│   └── optical_ui/                   # [DEPRECATED] 空包
├── experiments/                     # Cython 扩展 (原 src/calculators, 不随包发布)
├── tests/ao_shaping/                 # 测试 (镜像 src 结构)
├── libs/                             # 第三方 SDK 二进制 (gxipy, Drv_UDPST)
└── scripts/                          # AI 一次性脚本, 按处理对象分组 (slm / dm / wfs / ml / rl / oopao / report / build / _common ...)
```

## optimizer/ Module

高层次优化策略层, 负责实现特定优化目标 (RMS、PIB、Zernike 标定等) 并编排硬件与算法的协作。

### 职责

- 实现优化策略 (RMS via DM电压 / RMS via SLM Zernike / PIB / GA Zernike / 响应矩阵标定等)
- 管理优化过程中的硬件状态 (电压/相位/图像记录)
- 调用 algorithm 包中的基础算法进行参数更新
- 子包:
  - `wf/`: 基于波前传感器的优化 (DM 电压 RMS, SLM Zernike RMS, Zernike 响应矩阵, GA Zernike)
  - `wfless/`: 无波前传感器优化 (PIB via DM电压, SPGD, 模拟 SPGD, 微分波束整形, SLM 方形光斑 SPGD)
  - `rl/`: 强化学习优化 (SAC, LR-WFS)

### optimizer/ 模块逐名登记 (2026-10-26 普查)

49 个模块逐一对照本文件叙述：此前有 32 个零提及 (顶级 4 / `rl/` 8 / `wf/` 3 / `wfless/` 17)，全部补录如下；其余 17 个已由职责表、调用链与 runner 对应表叙述覆盖。全量覆盖由守卫 `tests/ao_shaping/test_optimizer_doc_coverage.py` 锁定。

| 分组 | 模块 | 职责 (据 docstring 或 import/class 面) |
|---|---|---|
| 顶级共享 | `_camera_inject.py` | 无波前传感器 PIB 优化器的单一共享相机注入点 |
| 顶级共享 | `constants.py` | optimizer 包共享常量集中定义 (如 `KEEP_VOLTAGE_WHEN_EXIT`) |
| 顶级共享 | `spgd.py` | SPGD 梯度符号共享助手 (扰动成对评估 → 差分定号) |
| 顶级共享 | `spid_pib_loop.py` | 两条 `optimize_pib` 路径 (`wfless/pib.py` 等) 共享的 bench + SPGD-epoch 机制 |
| `rl/` | `device_registry.py` | AO RL 训练的设备注册表 (虚拟 + 物理设备) |
| `rl/` | `envs.py` | Gymnasium RL 训练环境集 (`sac_train` / `sac_turbulence_train` 消费, 湍流环境有专测) |
| `rl/` | `lr.py` | SAC+LSTM 训练竖切: `TensorboardCallback` / `BinomialActionNoise` / `LSTMEncoder` / 图像+向量组合提取器 |
| `rl/` | `lr_wfs.py` | LR-WFS 训练竖切: `WFS` 类 + `LaserCastEnv` (gym.Env) + 同款训练配套 |
| `rl/` | `rl_wfs.py` | RL-WFS 训练竖切: `WFSLaserCastEnv` (gym.Env) + 波前+向量组合提取器 |
| `rl/` | `sac_common.py` | AO 仿真训练的 SAC 共享工具 |
| `rl/` | `sac_train.py` | SAC 训练入口: 校正随机静态 Zernike 像差 |
| `rl/` | `sac_turbulence_train.py` | SAC 训练入口: 缓慢漂移湍流下的闭环 AO 校正 |
| `wf/` | `dm_response_matrix.py` | DM 致动器响应矩阵标定 (推-拉激励逐致动器实测) |
| `wf/` | `greedy_zernike.py` | 贪婪局部搜索: SLM Zernike 系数控制 |
| `wf/` | `interaction_matrix.py` | 斜率法交互矩阵 (响应矩阵) 获取 |
| `wfless/` | `_blaze_calibration.py` | SLM 整形会话的离轴载波选择实测 (私有辅助) |
| `wfless/` | `_convergence_diagnostics.py` | 动态 LR/delta 调度的共享收敛诊断阈值族 (三个 wfless 调度器共用) |
| `wfless/` | `_measure.py` | SLM+CCD 闭环测量辅助 (私有) |
| `wfless/` | `adaptive_spgd_core.py` | 自适应 SPGD 核 (`AdaptiveSpgdConfig` frozen dataclass) |
| `wfless/` | `adaptive_trust_region.py` | model-in-the-loop 轮循的自适应信任域半径策略 |
| `wfless/` | `adc_dm_adam.py` | ADC 驱动族的参考实现 (`drivers/adc/driver.py` 文档指名引用): Adam + numba 加速 + pandas 记录 |
| `wfless/` | `bayes_hyperparam.py` | skopt `gp_minimize` 贝叶斯超参搜索工具 |
| `wfless/` | `bayes_opt_lr_delta.py` | 对 `wfless/pib.optimize_pib` 的 LR/delta 做贝叶斯选型 |
| `wfless/` | `defocus_uniformity_shaping.py` | 离焦可微整形块级策略: 初值 / 方向检验 / A-B-B-A 复测 / 接受-拒绝 (纯逻辑, 硬件 I/O 由协议脚本注入) |
| `wfless/` | `gready_cam.py` | 相机+DM 贪婪搜索 (`MIICamera` + `NlightDM` + `KEEP_VOLTAGE_WHEN_EXIT`; 模块名 `gready` 为现状拼写) |
| `wfless/` | `gs_refine_zernike_fit.py` | 把 GS-refine SLM 相位拟合为 Noll 序 Zernike 系数 |
| `wfless/` | `model_in_loop_shaping.py` | SLM 方形整形 model-in-the-loop 迭代校正 (仅仿真; Step A 波前拟合 / Step B 交替) |
| `wfless/` | `pib_sim_eval.py` | PIB 仿真离线评估 (`eval_pib_hybrid_sim` / heuristic PIB 报告脚本消费) |
| `wfless/` | `sim_spgd.py` | 基于 `ao_shaping.sim` 的 SPGD 仿真优化 |
| `wfless/` | `slm_zernike_primitives.py` | SLM+Zernike 闭环共享原语 (`slm_zernike_pib` 与 `slm_zernike_shaping` 两目标族共用) |
| `wfless/` | `slm_zernike_pib_gates.py` | SLM+Zernike PIB 闭环的环境鲁棒性门: 差分噪声统计 (`_rolling_sigma`) 与噪声门 (`_noise_gate`: diff 绝对值不超过 k·sigma_hat 时置零更新, 使系数诚实停滞); 自 `slm_zernike_pib.py` 拆出的纯函数叶子 (上游 `7f1a4b5b`) |
| `wfless/` | `step_b_debug.py` | 可微 Step B 求解的逐迭代调试记录器 (梯度范数/max/RMS、参数更新范数、正向 vs 优化器耗时拆分; 崩溃安全 JSONL + 汇总 JSON + 可选梯度快照 npz; 纯 numpy 叶子模块, 鸭子类型注入) |
| `wfless/` | `strehl_sim_eval.py` | DM 电压 Strehl 景观离线基准评估 (封装离线物理仿真) |

`lr.py` / `lr_wfs.py` / `rl_wfs.py` 三个训练竖切复写同款脚手架 (回调 / 编码器 / 组合提取器)，此处如实登记现状；脚手架去重与 `gready` 拼写属代码级变更，另行条目。

### 优化策略与 Runner 对应关系

| Runner (main.py 命令) | Optimizer 函数 | 子包 | 优化方式 | 硬件 |
|---|---|---|---|---|
| `wf` | `optimizer.wf.rms:optimizer_rms_dm()` | wf | DM 电压 RMS (SPGD) | DM + WFS |
| `pib` | `optimizer.wfless.pib:optimize_pib()` | wfless | DM 电压 PIB (SPGD) | DM + CCD |
| `pipeline` | `wf.rms:optimizer_rms_dm()` + `wfless.pib:optimize_pib()` | wf + wfless | WF RMS → PIB 串行 | DM + WFS + CCD |
| \zernike-matrix\ | \optimizer.wf.zernike_response_matrix:calibrate_zernike_response_matrix\ | wf | Zernike 响应矩阵标定 + 闭环优化 | SLM + WFS |
| `rms-zernike` | `optimizer.wf.rms_by_zernike:optimizer_rms_slm()` | wf | SLM Zernike RMS | SLM + WFS |
| `ga-zernike` | `optimizer.wf.ga_zernike:optimizer_ga()` | wf | GA Zernike | SLM + WFS |
| `combined` | `optimizer.combined_optimizer:optimize_pib()` | wfless | AdaMOD + SPGD 混合 PIB | DM + CCD |
| `slm-pib` (`spgd`) | `optimizer.wfless.slm_zernike_pib:optimize_slm_zernike_pib()` | wfless | Zernike 系数 SPGD 梯度 (PIB / RMS / Pearson… 目标形状) | SLM + CCD |
| `slm-pib` (`heuristic`) | 同上 (`algorithm=ga/pso/sa/hc/rs/cem/de`) | wfless | 黑盒启发式搜索 | SLM + CCD |
| `slm-pib square` | `optimizer.wfless.slm_square_shaping:optimize_slm_square()` | wfless | 均匀方形远场 (CV + EE + AR 综合质量分) | SLM + CCD |
| `slm-gs-refine` | `optimizer.wfless.slm_gs_refine:optimize_slm_gs_refine()` | wfless | GS 预矫正 (对比择优) + 全频随机相位 SPGD 细化 | SLM + CCD |
| `slm-model-in-loop` | `optimizer.wfless.slm_model_in_loop:optimize_slm_model_in_loop()` | wfless | 探针 refit 物理预测模型 (Step A) + 目标光斑相位合成 (Step B), 带 trust region 与逐轮验收 | SLM + CCD |
| （工具入口，非 main.py 命令） | `ao_shaping.tools.slm.transfer.workflow:run_session()` | tools | 少参数物理预测模型 + 当前光路重测几何 + 检查点迁移 + CCD 锚定 A–B–B–A 验收 | SLM + CCD |

> **`slm-pib` 配置容器** (2026-09): `optimize_slm_zernike_pib()` 已收敛为**纯 dataclass 单参数 API**:
> `def optimize_slm_zernike_pib(config: SlmZernikePibConfig)` (`optimizer/wfless/slm_zernike_pib.py`)。
> `SlmZernikePibConfig` 是普通 `@dataclass` (无自定义 `__init__`), 必填 `center`/`epochs` 在前,
> 嵌套 `camera: CameraParamsPib` / `slm: SlmParamsPib` (惰性默认, 定义于 `runners/runner_common.py`),
> 保留 `kwargs` 逃生口 (`**config.kwargs`)。**不再接受任何平铺关键字参数 / `cam=` / `slm=`**;
> 设备由优化器内部经 `create_camera(config.camera)` / `Santec.from_params(config.slm)` 上下文管理器
> 自行打开/关闭 (禁止跨 run 复用设备)。调用方: `runners/slm/slm_shaping_runner.py`、`scripts/slm/compare_shape_objectives.py`、
> `scripts/slm/generate_slm_pib_heuristic_hw_report.py`、`scripts/slm/repeat_shape_objectives.py`、
> `tests/ao_shaping/optimizer/wfless/test_slm_zernike_*`。
> 内部重命名 (非公开 API): `test_pib`→`ideal_pib_ratio`、`intellij_center`→`_smart_center`
> (本文件内, 与 `pib.py` 的 `intellij_center` 无关)、`to_min` 标量删除 → 由 `objective_mode`
> 派生 `_spgd_sign`。

> **注意**: `optimizer/wf/rms.py` 和 `optimizer/wf/rms_by_zernike.py` 的函数名冲突已通过重命名解决:
> - `rms.py:optimizer_rms_dm()`: DM 电压控制 + WFS 测量 (用于 `wf` 和 `pipeline` 命令)
> - `rms_by_zernike.py:optimizer_rms_slm()`: SLM Zernike 相位控制 + WFS 测量 (用于 `rms-zernike` 命令)

---

### algorithm/ Module — 基础算法层

`src/ao_shaping/algorithm/` 提供纯数学优化算法, 不包含任何硬件知识。

#### Class-based Optimizer Convention

New optimizers added to `src/ao_shaping/algorithm/` MUST follow the class-based API: `__init__` does validation + state setup, `update()` performs one step and returns the next state/solution, and an optional `run()` returns a result dataclass. A one-shot function is kept only as a thin wrapper for backward compatibility. Torch/numpy **simulation-first tests are required before any hardware use**. Canonical example: `DifferentiableBeamOptimizer` (`src/ao_shaping/algorithm/signal_processing/differentiable_beam.py`). Full principle: `src/ao_shaping/algorithm/README.md`.

#### 算法分类

| 类别 | 算法 | 说明 |
|------|------|------|
| 梯度优化 | `Base`, `SGD`, `Adam`, `AdamW`, `AdaMOD`, `Muno`, `MuonW`, `AdamNS` | `update(grad) → next_step` 模式 |
| 启发式搜索 | `GeneticAlgorithm`, `PSO`, `SA`, `CEM`, `DE`, `HC`, `RandomSearch` | 无梯度全局搜索 |
| Tabu 搜索 | `TabuMemory`, `AdaptiveSearchState`, `TabuSearchRunner` | 禁忌搜索 |
| 信号处理 | `PhaseWrapOptimizer`, `GerchbergSaxton`, `SLMPhaseController`, `ControlLaw` | 相位包裹/光强重建/控制律 |
| 可微分 shaping | `DifferentiableBeamOptimizer`, `DifferentiableShapingResult` | PyTorch 可微分波前优化 (需 GPU) |
| 可微分 shaping 目标函数 | `uniformity_loss`, `efficiency_loss`, `zero_order_penalty`, `smoothness_regularization`, `total_loss`, `total_loss_per_candidate` | 可微整形的目标函数族 (`signal_processing/differentiable_objective.py`): 均匀度/效率/零级抑制/平滑度按权重合成 `total_loss`; 2026-11-16 为满足 800 行棘轮从 `differentiable_shaping.py` 逐字拆出 |
| 可微分传播模型 | `_asm_propagator_torch`, `angular_spectrum_propagate_torch`, `_build_forward` | 相位 → 传播 → 远场强度的可微预测模型 (`signal_processing/differentiable_propagation.py`): 2026-11-17 为给模型内并行 (K 候选) 开批量前向, 从 `differentiable_shaping.py` 逐字拆出并放宽 ASM 的 2D 限制为 `ndim < 2` 报错; 相位支持 `(H, W)` 与批量 `(K, H, W)`, FFT 分支的 `fft2`/`fftshift` 只作用于 `dim=(-2, -1)` |
| 目标函数 | `ImageTargetFunc` | 图像质量指标 |

#### 子包结构

| 子包 | 内容 | 说明 |
|------|------|------|
| `gradient/` | `adam` | 梯度优化器 |
| `heuristic/` | `heuristic_base`, `search`, `gm`, `ga`, `pso`, `simulated_annealing`, `hill_climbing`, `random_search`, `cross_entropy`, `differential_evolution` | 无梯度启发式搜索; 注: 原行的 `sa`/`hc`/`rs`/`cem`/`de` 为别名口径, 盘上这些名字自有史以来从未作为文件存在——盘上与全仓 import 皆用全名模块;`heuristic_base` 基类 / `gm` 引导变异 / `search` 共享黑盒驱动 (`heuristic_algorithm_choices`, runner_common 与多个 optimizer 流消费) 同样漏登 |
| `signal_processing/` | `gerchberg_saxton`, `phase_wrap`, `controller`, `iterative_base`, `differentiable_beam`, `differentiable_shaping`, `differentiable_propagation`, `differentiable_objective`, `wavefront`, `beam_shaping_benchmark`, `sim`, `iterative_zernike_shaping`, `zernike_coefficient_optimizer`, `angular_spectrum`, `square_shaping`, `differentiable_defocus_uniformity`, `multishape_objective`, `physical_forward_fit`, `defocus_forward_core`, `amplitude_residual`, `local_residual_models`, `full_chain_forward`, `monotonic_response`, `slm_phase_nonlinearity`, `spectral_regulariser`, `weight_schedule`, `differentiable_candidates`, `shaping_lr_schedule`, `gated_uniformity_objective`, `mode_basis_cache`, `exposure_normalization`, `psf_kernel`, `pupil_gate_geometry`, `forward_residual_layers`, `offaxis_cuda_solver`, `offaxis_physical_shaper`, `offaxis_shaper_helpers`, `dynamic_feedback` | 相位恢复/控制律/可微分整形; 补齐的 10 个模块各认其引入提交: `sim` (`1663614e`, 2026-09-18, 向量光束演示; `__main__` 演示体已于 `14b1cda` 迁至 `scripts/signal_processing/demo_wavefront_sim.py` (+ `demo_wavefront_reconstruction.py`), 本体保留 import-only 库, 拆分即终态), `iterative_zernike_shaping` (`04e6fc78`, 2026-09-29), `zernike_coefficient_optimizer` (`a94cadbb`, 2026-09-29), `angular_spectrum` (`c75aa3da`, 2026-10-09), `square_shaping` (`4edc8b84`, 2026-10-11), `differentiable_defocus_uniformity` (`fe0f98b2`, 2026-10-23), `multishape_objective` 与 `physical_forward_fit` (`6a5e1067`, 2026-10-23), `defocus_forward_core` (`edbad379`, 2026-10-25, issue #199 step 4); `local_residual_models` (2026-12-02 新增, F08): 三种差分残差族 (局部线性/局部二次/小 MLP, 同一 split/预处理/早停/预算口径) 的离线比较 `compare_residual_models`——仅合成/仿真证据, 不选阈值、不构成硬件效果声明, 由 `tests/ao_shaping/algorithm/test_local_residual_models.py` 钉住; `gated_uniformity_objective` (2026-11-29 `46c70387` 入库): 带门控的均匀度目标, 报告 20261127 §五 A「指标与目标函数不一致」的修正实现; `mode_basis_cache` (2026-11-30 `052e0597`, perf(mil)): 控制网格上 Zernike 模式基的进程内缓存, refit 重建 580ms→5ms, 消费方 `differentiable_defocus_uniformity` / `validate` |
| `tabu/` | `tabu_search` | 禁忌搜索 |
| `goal_functions/` | `target_func` | 目标函数与图像质量指标; 行内原列的 `image_metrics` 为幻影 token: 文件从未存在 (git `--follow` 零历史), 全仓 import 均走 `goal_functions.target_func` 的 `ImageTargetFunc` |

> **注意**: 顶层 `algorithm/` 现存 `__init__`、`base` (基类 `RegisteredBase`) 与两个共享助手模块:
> `_torch_support.py` (torch 惰性导入 `require_torch` + 峰值归一化强度损失 `peak_normalized_loss`,
> 收敛 `signal_processing/` 各模块逐字重复的 torch 加载与损失实现) 与
> `_array_support.py` (numpy 对称扰动裁剪 `symmetric_clip`, 供 `gradient/adam.py` 使用);
> 分包拆分带来的顶层 re-export shims 已于 `bbb3820b` (2026-09-20) 删除

---

### 三层架构关系

```
CLI (main.py Click 命令)
  │
  ├─ wf ──────────────→ runners/nlight_dm/wf_runner.py ──→ optimizer/wf/rms.py:optimizer_rms_dm() ──→ algorithm: Adam/AdaMOD
  ├─ pib ─────────────→ runners/nlight_dm/axis_beam_runner.py ──→ optimizer/wfless/pib.py:optimize_pib() ──→ algorithm: AdaMOD/Adam/SGD/Muno
  ├─ pipeline ────────→ runners/nlight_dm/pipeline_runner.py ──→ optimizer/wf/rms.py:optimizer_rms_dm() + wfless/pib.py ──→ algorithm: Adam/AdaMOD
  ├─ zernike-matrix ──→ runners/slm/zernike_matrix_runner.py ──→ optimizer/wf/zernike_response_matrix.py ──→ (标定)
  ├─ rms-zernike ────→ runners/slm/rms_zernike_runner.py ──→ optimizer/wf/rms_by_zernike.py ──→ algorithm: Adam/AdaMOD
  ├─ ga-zernike ─────→ runners/zernike_search_runner.py ──→ optimizer/wf/ga_zernike.py ──→ algorithm: GA
  ├─ slm-pib ─────────→ runners/slm/slm_shaping_runner.py ──→ optimizer/wfless/slm_zernike_pib.py ──→ algorithm: Adam/AdaMOD/GA/PSO…
  ├─ slm-pib square ──→ runners/slm/slm_shaping_runner.py (square 子命令) ──→ optimizer/wfless/slm_square_shaping.py ──→ algorithm: SPGD (同名 click 组)
  └─ combined ────────→ runners/nlight_dm/combined_runner.py ──→ optimizer/combined_optimizer.py ──→ algorithm: AdaMOD/SPGD

runners/       硬件编排层  — Click CLI, 设备生命周期 (open/close), 结果保存
optimizer/     策略实现层  — 优化流程编排, 硬件状态管理, 调用 algorithm 更新参数
algorithm/     算法基础层  — 纯数学优化器 (update/grad), 无硬件知识
```

**调用链**: `Runner` 打开硬件 → 调用 `Optimizer` 函数 → `Optimizer` 创建 `Algorithm` 实例 → `Algorithm.update(grad)` 返回参数更新 → `Optimizer` 应用更新并记录历史 → `Runner` 关闭硬件并保存结果。

---

## runners/ Module

硬件编排层 — Click CLI 命令注册, 设备生命周期 (open/close), 结果保存。

### 职责

- 注册 CLI 命令 (main.py Click group) 并解析参数
- 打开/关闭硬件设备, 管理设备生命周期
- 调用 optimizer 层函数执行优化流程
- 保存优化结果与调试产物

### 已注册 CLI 命令 vs 独立 Runner

| 类型 | 说明 |
|------|------|
| 已注册 CLI 命令 | main.py 注册 **21** 个命令（逐个 `cli.add_command`，见 `main.py` 的 `# Register subcommands` 段；名单由 `tests/ao_shaping/runners/test_cli_contract_freeze.py::EXPECTED_COMMANDS` 冻结），见 Entry Points 节 |
| 独立 Runner (未注册) | 需直接运行 `python -m ao_shaping.runners.<name>` 或 standalone 脚本; `runners/slm/offset_runner.py`。⚠️ `slm_shaping_runner` **曾经**在此列 (2026-10-05 前它未注册); 现以 `slm-pib` **命令组**注册（子命令 `spgd` / `heuristic` / `square`）；⚠️ 无 `slm-pib` 之外的 `spgd-square` 顶层命令 ⇒ 写 `slm-pib square` |

### 共享辅助

`runner_common.py` 是共享辅助函数的主目录: `resolve_dm` (DM 解析), debug-artifact 写入器等。MIL 的 config/result 落盘 helper（`save_model_in_loop_results` / `save_model_in_loop_config` / `_model_in_loop_json_payload`）在 2026-11-19 #205 批次曾逐字外提到 `model_in_loop_io.py`（`runners/` 下），随后随 MIL 外围移除（`e7d9a305`）**删掉该模块并重新内联回 `runner_common.py`**（见 `runner_common.py:3338` 段注释与 `scripts/call_graph/repin_spans.py:39-54`）；`model_in_loop_io` 已不存在，勿再按该模块导入。

> **注意**: `closed_loop.py` 不是 runner — 它是 `AOClosedLoop` 控制类, 归属 `optimizer/wf/`。

---

## utils/ Module

Utility functions for image processing and calculations, organized into 4 subpackages:

| Subpackage | Contents | Notes |
|------|---------|-------|
| `utils/io/` | `file`, `timestamp`, `cli_helpers`, `device_config`, `network`, `handler`, `recorder_keys`, `npz_summary`, `record_mode`, `paths`, `optical_path_record`, `report_html`, `run_success`, `replay_archive` | `handler` becomes a backward-compat shim to `display/`; `paths` (2026-11-10 新增, 跟进 `297408ec`/`697bfb17`): 数据目录 / 权重目录 / 设备配置目录的**单一解析入口** —— 优先级 环境变量 → 配置文件 (`ao_shaping.toml`, exe 同目录或仓库根, `AO_SHAPING_CONFIG` 可改) → 默认值, import 期零磁盘 I/O (配置文件惰性读 + mtime 缓存); 权重目录的运行时唯一入口是 `tools/slm/transfer/latest_model.py::models_root()` (旧环境变量 `SLM_MODELS_DIR` 保留), 设备配置目录由 `DeviceConfigManager`/`ConfigHandler` 的惰性目录工厂消费 (目录不 import 期冻结); 源码检出下默认与改造前逐位一致 (CWD 相对的 `data`, `<repo>/data/<kind>_configs`), 打包 exe 下落在 exe 旁; `recorder_keys` (2026-10-20 新增, 跟进 `1a11e60e`, #130 item 2): Recorder 记录字典键名的单一来源——11 个 `RECORD_*` 值成了一份盘面列契约 (HDF5/CSV sidecar 列名), 全仓 runners/optimizer/tools/ml 广泛 import;零导入叶子 (理由同 `utils/cli/params`), 由 `tests/ao_shaping/utils/test_recorder_keys.py` 钉住, 改键必须走显式迁移; `optical_path_record` (2026-11-17 跟进 `21f27be4`): 标准光路记录 (``ao-optical-path-record/v1``) 的纯组装函数 —— 不省键 / null 带原因 (`missing` 字典) / 不碰硬件, 供 ao-optical-path-calibration skill §4 每次实验落盘; `report_html` (2026-12-01 新增): 报告 markdown → 单文件 HTML 的纯转换 (标题 / 目录 / 溯源卡 / GFM 表格 / 围栏代码 / 图片内联钩子 `image_resolver`), 由 `scripts/report/render_report_artifact.py` 调用来发布 artifacts 页面, 不读文件、不重算数值、不碰设备 (用法见 `./report_artifact.md`); `run_success` (2026-12-02 新增, F10): 闭环运行成功判决纯函数 —— `rounds==0` 或 `-10002`(`slm_absent`, 按 `tools/kernels/device_mutex` 属"等不来") 判 `no_success`; 缓存加速与设备结果分字段输出、不合成单一收益数; 释放→重开间隔 (`--post-acquire-delay-s 210`) 是独立门禁, 不重复硬件层分类; `npz_summary` (2026-10-25 新增, 跟进 `d14d9dc0`): 探针脚本共用的压缩 `.npz` 摘要写盘单一实现 (`save_summary_npz`: 建父目录 + `np.savez_compressed` + log), `tools/zernike/abba_probe` 与 `tools/ccd/floor_probe` 的两份逐字节相同副本收拢于此, 域内旧名保留薄封装; `record_mode` (2026-10-29 新增, 跟进 `2ad2e58e`): Recorder 模式词汇 `max`/`min` 的单一来源 —— `RecordMode(str, Enum)` + `coerce` 回落方向与旧 `== "max"` 判据逐位一致 (None/未知 → MIN), `maximizing`/`sign` 属性收拢原先 6 个优化器文件各自拼的 `objective_mode`  `replay_archive` (2026-12-29 新增): 回放会话统一落盘层 (`replay_v1`) —— `session.json` + `records.jsonl` + `frames/` + `phases/`, 资源路径一律相对会话目录; 提供零硬件的 JSON 化工具与线程安全 `ReplayArchiveWriter`, 供 WS-OPMPC 与持续整形共用, `history_formats` 经此识别新会话并兼容全部旧格式 |
| `utils/image/` | `spots_calc`, `beam_metrics`, `resample`, `hardware_utils`, `displacement`, `exposure_control`, `exposure_fusion`, `exposure_response`, `frame_analysis`, `hdr`, `centroid`, `ranks`, `physical_model_metrics`, `direction_metrics`, `model_response`, `axis_order`, `zernike_probe`, `zero_order`, `rotation`, `center_preference`, `backend`, `background_ops`, `beam_similarity`, `correlation_ops`, `morph_ops`, `nuisance_model`, `region_ops`, `offaxis_roi` | 原扁平模块 `targets` 已拆为 `image/target/` 子包（逐叶登记见下方「utils/ 模块逐名登记」表），本行不再列 `targets`； `gs_visualization` 已迁至 `display/`（2026-10-03）；`utils/hardware_utils.py` 别名 shim 已删（2026-10-03）；`display.py` 亦已迁至 `display/image_display.py`（2026-10-09, `a9236e9`）⇒ 旧路径**无 compat shim**，由 `test_utils_leaf_no_rendering_import.py::test_old_display_path_raises` 钉住（2026-10-25 实测：`utils/image/display.py` 已不存在）; `centroid` (2026-10-24 新增, 跟进 `124444e6`, issue #199 R6 单一来源): 窗口内强度加权质心原语 `windowed_centroid`——以全帧 argmax 定窗 (0 级光斑常偏心数百像素, 不按几何中心定窗), 减窗口最小值作局部本底, 无正向动态范围时回落峰像素;`frame_analysis` 与 `displacement` 的三份副本收拢于此; 有意不是二阶矩/FWHM 估计器, 也不是相位相关平移估计——两类不同问题; `ranks` (2026-10-27 新增, 跟进 `4c4513c2`): 图像数组秩的零导入叶子 `NDIM_SINGLE_CHANNEL` (=2, 裸图像素面) / `NDIM_SPATIAL_STACK` (=3, `(C,H,W)` 空间栈), `beam_metrics`/`target.metrics`/`exposure_fusion` 的形状守卫单一来源, 由 `tests/ao_shaping/utils/image/test_rank_constants_single_source.py` 钉住; `physical_model_metrics` (2026-10-27 新增): 物理预测模型与整形质量度量 (NumPy-only, 离线, 不碰相机/SLM), 把模型预测质量与物理整形质量分开——`affine_radiometry`/`compute_forward_metrics`/`compute_directional_metrics` 均在显式核心掩膜上计算并保留零级排除; `direction_metrics` (2026-12-02 新增, F06/F07): 方向差分验收与去重的纯 NumPy 原语——`cosine`/`relative_l2`/`amplitude_ratio`(β, 与漂移校正 `two_term_fit` 分开命名)/`differential_snr`(不盲乘 √2)/`core_net_energy_segment`(F0/M0/S0 三分母, 不作衍射效率分子)/`block_merge`+`session_resample`(解析 vs 合成噪声核对)/`direction_dedup`(相位距离+响应相似性联合去重)/`effective_directions`(n_eff 为累计份额首达 0.90 的维数, 不称秩), 由 `tests/ao_shaping/utils/image/test_direction_metrics.py` 钉住; `axis_order` (2026-11-03 新增, 跟进 `964d676f`, issue #223 tier 1): 2D 点坐标轴序的单一事实源——`Point`(x 在前, 解包即 `(x,y)`) + `rowcol_to_xy`/`xy_to_rowcol` 序转换 + `ROW_FIRST_SURFACES` 准入清单 (row 先序 `(row,col)` 接口登记表); 方帧上 `(row,col)`/`(col,row)` 都落在合法范围、转置不可观测, 故守卫 `tests/ao_shaping/test_point_axis_convention.py` 一律用非方帧逐条核对登记表与真实返回序; `zernike_probe` (2026-11-05 新增): CCD 焦面 HMWS 五点估计 Zernike 系数的纯 numpy 叶子 (Pathak & Jomy 2026, APL) —— `five_point_estimate`/`estimate_zernike_probe`/`ProbeResult`, 收 5 帧焦面强度 (a/m/p/mm/pp) 反推单模式系数, 配 `PatternHelper.generate_probe_phase` 生成探测相位模板; Noll↔(n,m) 委托 zernike_calc, 由 `tests/ao_shaping/utils/image/test_zernike_probe.py` 用 64×64 CPU Sim2f twin 钉住; `zero_order` (2026-11-17 新增, 跟进 #235): 零级中心四种口径选择层 (argmax / 质心 / 框内质心 / 椭圆中心, 默认椭圆中心), 基础原语仍在 `beam_metrics`; `center_preference` (2026-11-20 新增, 跟进 `58ace268`/`3bd637fa`): Beam Quality 窗口 → 整形会话的中心口径偏好进程内交接 (模块级状态, 桌面控制台单进程), 存界面键 (centroid/box_centroid/ellipse/peak), `peak` 映射为 `argmax` 喂给 `zero_order_center_by_method`, 不持久化不跨进程。`utils/image/beam_similarity.py` (2026-12-18 新增): `intensity_mae` / `intensity_ssim` / `frc_ring_curve` / `intensity_frcm`, 强度图上的 MAE/SSIM/FRC 相似度族, 分环口径同上游 `FRCM.py`; 只对**方阵**定义, 非方阵抛 `ValueError`。`beam_metrics` 保持基线行数不再新增 (模块规模棘轮), 由独立模块承载。相位族重建诊断见 `ml/phase_retrieval/metrics.py` (`evaluate_shaping_diagnostics` 的 `diagnostics` 组), 两者不得互相替代。 |
| `utils/wavefront/` | `zernike_calc`, `zernike_utils`, `wavefront_calc`, `wfs_utils`, `phase_unwrap`, `hadamard_calc`, `matrix_utils`, `zero_order_overlay`, `model_error_terms`, `calibration_terms`, `pattern_helper`, `beam_amplitude`, `fraunhofer`, `link_design`, `sampling_limit`, `pupil_gate`, `zero_order_calibration` | `zero_order_overlay` (2026-10-15 新增): 2f 实验系统零级衍射叠加 (BLAZE/FRESNEL 模式), 用实测 `TILT_SHIFT_SCALE` 预测光斑位移, 不 import drivers/gui/algorithm; `model_error_terms` (2026-10-22 新增, 跟进 `3d8ef224`): model-in-loop 物理预测模型误差项 `ModelErrorTerms` / `load_error_terms` / `save_error_terms` (LUT γ / 相机离焦 / 倾斜 / 面板相位), 孪生 `bench_twin` 与 MIL 优化器共用同一份误差口径; `calibration_terms` (2026-10-22 新增, 跟进 `7e1a2716`): 自标定量 瞳面平面内仿射 τ_θ (6 标量 amp_x/amp_y/off_x/off_y/rot/grid) + 逐模式族行程缩放 γ, 依据 GRAPHYCS (Cho 等 2026) 思路, 供 `slm_model_in_loop` Step A 自标定 (CLI `--selfcal-affine` / `--selfcal-travel`); torch 走函数内延迟导入, 保持 utils 叶子层零 torch 依赖; `link_design` (2026-10-26 新增, 跟进 `d10bb483`, issue #204 单一信仰源): 望远镜链路 (M_t=10) 远场设计入口——`far_to_ccd`/`ccd_to_far` 双向换算 (f_eff = f_c·M_t 口径) 与纯 numpy DFT 远场引擎 (与 `fraunhofer` 同物理, 保持 utils 叶子层零 torch 依赖); 锁定设计点与 golden 验收值由 `tests/ao_shaping/utils/test_link_design_param_sweep.py` 逐值断言, 消费方为 `gui/slm/link_design_assist.py` 与 `gui/slm/shaping_controls.py` |
| `utils/slm/` | `slm_lut`, `phase_display`, `bench_constants`, `panel_geometry`, `phase_disturbance`, `phase_embed`, `phase_uniformity`, `gs_debug_optics`, `gray_scale`, `fidelity_diag`, `transition_timeline`, `round_writer`, `offaxis_calibration` | `transition_timeline` (2026-11-21 登记, 跟进上游 e7d9a305): 动态整形过渡时间轴的纯函数层 (Qt 无关) —— 时段/相位块编排与 `build_speed_decouple_plan_20261120` 采集计划对账, 消费方 `gui/slm/dynamic_shaping.py` / `closed_loop_bench.py` / `sync_ccd_monitor.py`; `fidelity_diag` (2026-11-19 新增, 跟进 `89a0a21f`, #156 第 1 项): 七因子保真度分解 (Mastiani/Cox/Vellekoop 2024, DOI 10.1088/2515-7647/ad5775) —— 纯 numpy 叶子, `theoretical_ceiling`/七核/`step_dft`/`diagnose`, AST 守卫挡 `ao_shaping` 导入; `pattern_helper` 实际在 `utils/wavefront/`（2026-10-25 `ls` 实测，已移到上面那行）；本行原写 `utils/slm/pattern_helper.py` 的引用同属误标; `round_writer` (2026-12-04 新增, `fb75470b`): 「一轮采集」的压缩 npz 后台落盘器, 把写盘从硬件窗口剥离, 合并 transfer/capture 与 validate 两处重复写器; 消费方 `tools/slm/transfer/{capture,validate}.py` |
| `utils/cli/params.py` (`utils/cli/` 子包) | `option`, `with_params`, `ClickGroup` | **零 `ao_shaping` 导入**（2026-10-03 从 `runners/runner_common.py` 抽出，TODO R-36）。见下方红线 |

> **注意**: legacy top-level `ao_shaping.utils.X` paths remain importable via shims.

### 🔴 `utils/cli/params.py` 是零导入叶子 (2026-10-03 抽出 R-36, 2026-10-05 移入 `utils/cli/`)

dataclass→click 参数绑定机制 (`Annotated[T, option(...)]` + `with_params` 收集器 +
对象投递) 的**唯一**实现。它同时被 `runners/` 和 `tools/slm/` 消费，所以:

- **禁止任何 `ao_shaping.*` 导入** —— 模块级、函数体内、`TYPE_CHECKING` 下都不行。
  只允许 **stdlib + `click`**。
- 理由链: `tools/slm/` 探针要在**无设备**路径上可用。若机制留在 `runners/runner_common.py`，
  `tools/` 就得 import `runners/`，而后者 import 期就 `list_dm_types()` 并
  `import ao_shaping.drivers.dm.micro.asyn_driver` 触发注册副作用 —— 实验系统探针会在
  没设备时先碰硬件包，正是 R-20 惰性契约要避免的。
- 机制**不得在别处重新定义**。import 是正常消费（12 个 runner 都 import
  `with_params`），**定义**才是重复 —— 那正是 R-25 里两份 `_fmt` 漂移的成因。
- 守卫是 **AST 而非 grep**：`tests/ao_shaping/utils/test_cli_params_leaf.py`
  遍历全树，能挡住藏在函数体里的延迟 import；grep 挡不住。
  ⚠️ `ruff` **查不出**「从错误模块导入」（它只报「导入未使用」），所以这一项
  必须靠自己的测试，不能只靠 lint。
- 私有名（如 `_collect_click_annotations`）**不跨模块 re-export**：测试直接
  从本模块 import。
- 相关越界守卫另见 `test_conventions.py::test_the_utils_leaf_layer_never_binds_a_native_sdk` 与 `test_conventions.py::test_utils_has_no_module_scope_import_of_a_higher_layer`（utils 叶子层不得绑定原生 SDK、不得模块作用域导入高层）。

---

### utils/ 模块逐名登记 (2026-10-26 普查)

65 个模块逐一对照本文件叙述：子包表与树注释已以 stem 形式列举 43 个，名面真缺口 7 个；另有 6 个 stem 命中属撞词假覆盖（`exposure` 只命中 `exposure.npy` 与 env 注记、`target/` 五叶命中 drivers 树与反模式行的普通词），一并补录为 13 行表。全量覆盖由守卫 `tests/ao_shaping/test_utils_display_doc_coverage.py` 锁定（token 合同见守卫 docstring）。

| 位置 | 模块 | 职责 (docstring 原句或类面) |
|---|---|---|
| `image/target/` | `shapes.py` | 闭环 SLM 整形链的 canonical 形状词表 (单一来源) |
| `image/target/` | `geometry.py` | 形状→掩膜纯几何原语 (顶点/面积/包含判定/腐蚀) |
| `image/target/` | `masks.py` | 多形状目标掩膜 (正方形/长方形/三角形/五角星) 按面积归一; 非方形目标若仍用外接方框做 CV 会混入背景且读数无意义, 故单独成模块 |
| `image/target/` | `patterns.py` | SLM/图像网格上的参数化目标图样生成 |
| `image/target/` | `square.py` | 方形光束整形目标的 sizing 与振幅掩膜 (GS 式) |
| `image/target/` | `ccd.py` | CCD 帧驱动目标: 裁剪/缩放、任意中心掩膜、帧→SLM 网格管线 |
| `image/target/` | `objective.py` | 整形目标选择 + 自适应 `rms_pib` 权重 + 指标面板 |
| `math/` | `array_shape.py` | 精确形状数组拟合 (不感知图像/波前/设备) |
| `math/` | `fitting.py` | 最小二乘拟合助手 (纯 numpy, 原样搬迁) |
| `math/` | `stability.py` | settle/drift/linear 特征化判据 (纯 numpy 序列级) |
| 顶级 | `numba_compat.py` | 算法+utils 两层共享的可选 numba 装饰器垫片 (零依赖叶子) |
| 顶级 | `objective_direction.py` | 目标名→搜索方向的单一事实源 |
| `cli/` | `exposure.py` | `--exposure-time-ms`/`--exposure-ms` 一旗标三状态一解析器 (旗标曾于 runner 声明 7 处 + `panel_locate` 1 处, 且 0 值在两类声明中含义不同) |

尾注：原 `targets.py` 兼容壳已移除，其 `square_mask` 已并入 `image/target/square.py` 并由 `ao_shaping.utils.image.target` 统一导出；`target/` 包消费方为各 wfless 优化器、`slm_shaping_runner` 与测试脚本。

## tools/ 模块逐名登记 (2026-10-26 普查)

86 个模块逐一对照本文件叙述：名面（`name.py` 全名）未列 58 个 —— 46 个真零提及 + 12 个 stem 命中（4 个真命中：`floor_probe` / `abba_probe` 见 io 行收拢注记、`lut_runner` 见注册映射树、`panel_locate` 见 `cli/exposure` 行注记；3 个 `__main__.py` 通用 token 按同 `__init__.py` 的 floor 合同通过；4 个撞普通词假命中：`bootstrap` / `probes` / `response` / `simulation`；1 个特例 `calibration.py` 只被包目录路径串 `tools/slm/calibration/` 命中）。46 真缺 + 4 假命中 + `calibration.py` 共 51 行补录如下；全量覆盖由守卫 `tests/ao_shaping/test_tools_doc_coverage.py` 锁定（token 合同同 `utils/` 守卫）。**2026-10-26 复核**：上游合入 10 个新 transfer 模块（tools 总数 86 → 96），守卫当时恰红这 10 个，已一并登记，本表现共 61 行。**2026-10-29 复核**：上游 10-26 后又陆续合入 `jacobian_guard` / `parallel_fit` / `protocol` 三个 transfer 模块（此前漏登记），连同 `validate.py` 为过模块规模门禁拆分出的 `session_plan.py` 一并补登记 4 行，本表现共 64 行；同日 `48b8b55a` 把曝光阶梯自 `panel/focus_probe.py` 拆出为 `panel/exposure_adapt.py`，补登记 1 行，本表现共 65 行。**2026-10-29 二轮**：本轮 campaign 界面新增的 4 个 transfer 模块（`campaign_control` / `checkpoint_registry` / `cost_table` / `optical_session`）与拆分出的 `session_record.py` 补登记 5 行，本表现共 70 行。**2026-10-30 复核**：上游 `f6b3e186` 合入时 `jacobian_guard` / `parallel_fit` / `protocol` 三条被两条提交（`adbc2016` 短版 / `54782eec` 长版）重复登记，已去重各留一条（长版，与 docstring 一致），本表实为 75 行。

| 位置 | 模块 | 职责 (docstring 原句或类面) |
|---|---|---|
| 顶级 | `train_data_collect.py` | DM+WFS 训练数据采集器 (无 docstring; 由 `slm/calibration/train_data_collect.py` 的对标句背书) |
| `ccd/` | `drift_probe.py` | 平场漂移 + 曝光阶梯探针 (SLM 2f 实验系统, 一次运行回答两个问题) |
| `ccd/` | `capture_darks.py` | 多曝光暗帧采集 CLI: 按相机序列号把各曝光档暗帧写入配置库 (`drivers/ccd/dark_frames`), 曝光取设备回读真值, 支持 `--no-hw` 只打印计划 |
| `ccd/` | `dark_subtract.py` | 暗场扣减: 同序列号、同曝光档暗帧逐像素扣除本底 (`subtract_dark` 纯数学, `DarkFieldSubtractor.from_camera` 显式衔接驱动) |
| `ccd/` | `exposure_check.py` | 相机是否真在手动曝光及其漂移检查 (实验系统工具而非库) |
| `ccd/` | `gige_ptp_probe.py` | GigE PTP (IEEE 1588) 时钟对齐验证探针: 交替取帧索引配对, 统计 Δt 分布与漂移斜率, 只读不配置设备, 支持 `--no-hw` 打印计划 |
| `ccd/` | `short_exposure_probe.py` | 短曝光固定相位探针 (raw 帧 + 曝光读回) |
| `kernels/` | `bench_kernels.py` | SLM 实验系统共享测量核 (由 `slm_bench_probe` 等多个先行探针模块合并) |
| `kernels/` | `device_mutex.py` | 设备互斥锁: 谁占着设备从猜测变为可判定 (2026-10-22 实测事故驱动) |
| `kernels/` | `sweep_analysis.py` | SLM Zernike 扫描的共享扫描/扫描分析助手 (多模块合并) |
| `micro_dm/` | `micro_dm_image_collect.py` | Micro-DM 逐单元图像采集: 遍历多台 R50Power 控制器 (按 IP) 逐通道下发电压并以 MiiCam/Daheng 采集 |
| `slm/` | `bench_twin_calibrate.py` | 数字孪生参数反演标定 (复用 `drivers.sim.bench_twin` 的 2f 孪生核心, 上层反向拟合) |
| `slm/` | `gs_refine_replay.py` | 就一个运行目录交错重放 GS-refine 相位 |
| `slm/` | `model_in_loop_summary.py` | 单个 model-in-loop 会话的离线免相机复盘 |
| `slm/calibration/` | `calibration.py` | SLM 标定工具包 (单文件合并版): 2026-09 由 3 来源合并 (含 `drivers/slm/slm_calibration` 的相位-灰度响应标定) |
| `slm/calibration/` | `gray_response.py` | SLM 灰度→相机最大亮度响应采集 (出响应曲线图) |
| `slm/calibration/` | `checkerboard_lut.py` | 棋盘格 0 级残留灰度扫描原语 (`scan_checker_retained` / `checkerboard_gray` / `checkerboard_phase`)，供 #235 灰度→相位 LUT 前置修正 |
| `slm/calibration/` | `phase_capture.py` | SLM 随机相位 (湍流屏/Zernike) + Daheng/MiiCam 画面三路采集 |
| `slm/calibration/` | `train_data_collect.py` | 面向 `ml/hwdataset` 语料的 SLM+CCD 训练数据采集器 |
| `slm/cartographer/` | `cosine_pattern.py` | SLM Hartmann 标定的中心 cosine 灰度图样生成 |
| `slm/cartographer/` | `dynamic_compensation.py` | 按实测 SLM 相位响应做动态像差补偿 |
| `slm/cartographer/` | `hartmann_capture.py` | Hartmann-Shack 光斑场采集 + 质心跟踪 (Thorlabs WFS) |
| `slm/cartographer/` | `phase_grayscale_lut.py` | 以中心 cosine 图样标定相位→灰度 LUT |
| `slm/cartographer/` | `slm_cartographer_ui.py` | SLM Hartmann 标定 + 动态像差补偿的 Streamlit UI |
| `slm/cartographer/` | `wavefront_reconstruction.py` | 由稀疏质心位移做傅里叶波前重建 |
| `slm/panel/` | `alignment_probe.py` | 定位 CCD 光斑前先测焦距与两处彗差校正 (复用 canonical Fresnel 扫描) |
| `slm/panel/` | `beam_extent.py` | 在面板上按边界扫描测光束中心与半径 |
| `slm/panel/` | `bench_fingerprint.py` | 标定后光路是否变过——实测指纹比对而非假定 |
| `slm/panel/` | `diagnose.py` | SLM 硬件自检 (slm-diagnose): 2f 光路下 Santec SLM-200 + MiiCam 逐级自检, 固化"面板不调制光"三步证据链 (patches 冻结 / 灰度调制 / 曝光-亮度线性) |
| `slm/panel/` | `display_state.py` | 探针借用临时存储槽期间保全 SLM 显示状态 |
| `slm/panel/` | `exposure_adapt.py` | 曝光阶梯单一来源 (2026-10-29 自 `focus_probe` 拆出): 选出让帧峰值落在满量程可接受带内的曝光并读出 `robust_peak`/`frame_full_scale`/`adapt_exposure`; 免设备 (`set_exposure_ms`/`read_frame` 注入), `focus_probe` 旧路径 re-export 同组名 |
| `slm/panel/` | `focus_preflight.py` | 采集前置阶段: 焦面(离焦)补偿 + 去转向自标切 (2f 实验系统 CCD 常驻离焦) |
| `slm/panel/` | `focus_probe.py` | 找回把探测器拉回焦面的 Fresnel 焦长 |
| `slm/panel/` | `phase_resolution.py` | 面板能否施加像素尺度相位——对照平滑模式判定 |
| `slm/panel/` | `phase_response.py` | SLM 相位→CCD 响应探针 (核对相位图案确实作用于光) |
| `slm/panel/` | `probe_policy.py` | 面板探针族共享的固定预算采集策略 (`beam_extent`/`panel_locate` 各持一策略) |
| `slm/panel/` | `session_profile.py` | 会话级实验系统配置校验与按需重建 (2026-10-23 实测事故驱动) |
| `slm/panel/` | `target_size.py` | 方形目标边长自动标定与推荐 (过小则零级能量堆中心/散斑) |
| `slm/panel/` | `tilt_probe.py` | 以 SLM 倾斜给出面板是否真在调制的判定性证据 |
| `slm/shaping/` | `__init__.py` | 整形「先探测后选路线」包出口 (re-export `router` 公共名) |
| `slm/shaping/` | `router.py` | 按经验表 §1.1 把探测报告路由到六条整形方法路线 (纯离线, 只给建议不执行) |
| `slm/shaping/` | `probe.py` | 路由判据采集 (从会话产物离线提取 + `--set` 人工补实测) 与建议器 CLI (`__main__.py`) |
| `slm/transfer/` | `blur.py` | 用实测形状标定等效模糊/辐射度量 (带形状族验证) |
| `slm/transfer/` | `bootstrap.py` | 由新鲜 signed-ramp 采集建未标定物理预测模型初始化检查点（冷启动，先用出厂标定值起手，未实测标定）(零设备 import) |
| `slm/transfer/` | `capture_response.py` | 交错定相位曝光响应采集, 保留每一帧 (需显式执行旗标) |
| `slm/transfer/` | `snapshot.py` | #254 T3 (2026-11-26 新增): 闭环采集语料 → 三层快照 v1 的离线冻结器 —— 逐文件 sha256 + root_hash, rounds 整轮同层校验, 不可覆写 (同语料重复冻结保留首次时刻幂等), `verify --root` 搬移重定位, `--plan-only` 零副作用; 不采集不训练不碰设备 |
| `slm/transfer/` | `branch_fit.py` | #254 T4 (2026-11-26 新增): spec 预注册的 N 分支并行训练驱动 —— 预算结构性唯一 (分支只可覆盖模型旋钮白名单), validation-only 统一打分, `candidates_frozen.json` 不可覆写, `score-final` 按 candidates 哈希对封存层一次性打分 (审计拒绝二次); 分支集合是输入不是代码 |
| `slm/transfer/` | `open_loop.py` | 开环上屏展示 (`ccd_mode="none"`, 2026-11-17 新增): 保留模型合成、丢尽所有 CCD 阶段, 逐形上屏驻留; 相机与其 SDK 全程关闭, SLM 单次打开/关闭并持 `DeviceLock`, 与 `workflow` 分离以保无设备路径可注入测试 |
| `slm/transfer/` | `direction.py` | 已存相位上的全局模型 vs 实测锚点方向性目标比较 |
| `slm/transfer/` | `exposure_policy.py` | 开场曝光策略 (2026-11-12 新增): 把 `--exposure-ms` 的 `auto` / `default` / 正数毫秒三态解析成采集阶梯的**种子曝光** (不是固定曝光) —— `auto` 取该相机 (backend, cam_id) 上次阶梯收敛的记录值、无记录退 `FALLBACK_EXPOSURE_MS` (0.02), `default` 干脆不传 `exposure_time_ms` (相机 SDK 当前值起手), 数字即种子; 词汇只复用 `utils/cli/exposure`, 记录文件落 `data/.cache/slm_transfer_exposure/cameras.json` (原子写、读不到即当没记录, 永不抛异常打断会话) |
| `slm/transfer/` | `paired.py` | 定曝光配对判定 (带显式实测验收指标) |
| `slm/transfer/` | `probes.py` | 确定性相位族 + canonical Zernike 求值 |
| `slm/transfer/` | `auto_reuse.py` | 自动重用历史模型 (2026-11-08 新增, 跟进 `57a00289`): 从零采集前先用少数几帧探测当前光路, 扫描带光路指纹的历史检查点, 兼容性达标即自动复用、跳过采集与拟合 |
| `slm/transfer/` | `uncertainty.py` | 离线预测诊断与实验性委员会排序: 均值归一化分歧、wrapped 去重选样、配对形状误差与冻结预测复用 (零设备 import, 非生产验收门) |
| `slm/transfer/` | `response.py` | 固定 CCD 网格上的照明曝光响应拟合与独立校验 |
| `slm/transfer/` | `simulation.py` | 生成已知真值的线性相机探针, 供免设备迁移测试 |
| `slm/transfer/` | `summary.py` | 免开设备的配对实验运行汇总; 逐形状把 `zero_order_removal` 写进 `results.json` (既有键值不变) |
| `slm/transfer/` | `zero_order.py` | 零级搬光占比 `R/F0=(F0−G0)/F0` (2026-12-01 新增, 免设备纯算术): 平相位帧与 `{shape}_final` 不同曝光, 各自 `clip(frame-dark,0)` 后除以自身曝光再差; 暗帧取同 ROI/同生效位深的最近曝光档, 固定 16 px 零级圆窗; 饱和/`F0` 非正/归一化总光量比越出 0.6–1.6 一律不可计算, 结果标注「近似暗帧·曝光归一化」 |
| `slm/transfer/` | `axial.py` | 已记录相位/CCD 对上的条件 ABCD 输入面扫描 (免设备; 拟合距离是相对冻结标称标定的有效修正, 非 SLM-透镜绝对距离) |
| `slm/transfer/` | `camera_probe.py` | 不开 SLM 记录相机实际格式与原始精度 |
| `slm/transfer/` | `device.py` | Which compute device the torch stages use (fit, synthesis, validation) |
| `slm/transfer/` | `device_probe.py` | 设备自检 / 0级探测 / 自动 CCD 类型选择 (2026-11-08 新增, 跟进 `6b2bd260`): 探测层, 给定已打开的相机 (与可选 SLM) 做三件事, 全部 best-effort (`detect_ccd_type` 等) |
| `slm/transfer/` | `early_geometry.py` | 采集阶段的几何预检 (免设备, 纯函数): 用新鲜采集的实测零位 + `fit.geometry(rows)` 现拟合的 ramp_matrix, 提前判目标在采样窗内的落点是否越界, 早于跑完采集+拟合把越界组合拦下来 (`EarlyGeometryResult`/`check_early_geometry`/`format_early_geometry`, `tilt=False` 直接通过); 接入点在 `workflow.py` 采集 stage 之后 |
| `slm/transfer/` | `carrier.py` | 载波位移方向的单一实现 (2026-12-11 新增): `carrier_shift_vec(ramp_matrix, period, *, angle_deg=None, long_edge="x")` 把 SLM 载波频率向量换算成 CCD 位移向量 —— 幅度恒为 `|ramp_matrix[:,0]|/period`, 方向由 `angle_deg` 决定 (None=自动, 沿 CCD 长边; 显式为 CCD 像素坐标系自 `+x` 逆时针度), 取代 `preflight`/`early_geometry`/`validate`/`workflow` 四处硬编码的 x 轴位移; `auto_tilt_angle_deg` 给出抵消 CCD↔SLM 旋转差距的角度 (纯 numpy, 免设备/无 torch) |
| `slm/transfer/` | `cold_start.py` | 无训练整形种子 (无相位恢复、无历史检查点) |
| `slm/transfer/` | `exploration.py` | 已记录的非单调 CCD 探索 (champion 单独保留) |
| `slm/transfer/` | `geometric_seed.py` | 可分离辐照传输 + 拟合光学给出的非 GS 方形种子 |
| `slm/transfer/` | `hdr_probe.py` | HDR 探测显示 (2026-11-08 新增, 跟进 `384c7cc9`): 多曝光融合图的采集侧薄包装, 给定已打开的相机调 `capture_hdr` 拿宽动态 `fused` (float32 线性 radiance), 供 `live_view.tone_map_hdr` 色调映射回 0..255 展示 |
| `slm/transfer/` | `local_response.py` | 由已记录 signed CCD 相位探针标定局部 Jacobian 增益/模糊 |
| `slm/transfer/` | `jacobian_guard.py` | 逐块 Jacobian 方向校验与它驱动的信任域收缩 (免设备): 用每个 CCD 校验块本来就采的 `A1`/`B` 两端差分, 拿模型预测差与实测差的**相关性**判方向是否可信, 不可信就收缩信任域 |
| `slm/transfer/` | `light_guard.py` | 光路无光的早判与专用退出码: `OpticalPathInvalid` (`exit_code = 3`) + 曝光阶梯内的 `on_step` 守卫 (`LightGuard`, 峰值停在噪声底即中止) + 启动前 `verify_light`; 判据是「峰值 vs 该帧自己的噪声底」, 与探针的 `weak_path` 分工 (后者管「能测出来但已衰减」) |
| `slm/transfer/` | `optical_probe.py` | 光路复用探针 (免设备纯判比 + 一次设备探针): `reuse_latest` 开启时、重建采集+拟合前, 打开相机+SLM 量三个当前光路条件 (零点 `zero_xy` / 曝光区间 / 取图格式与位深), 与保存的 latest 模型 (`data/slm_models/<serial>/latest`) 里 `_optical_probe.json` 侧车记录的同一批次条件 `same_path` 纯函数比对, 一致 → workflow 跳过采集+拟合直接复用 latest 冻结参数, 否则走正常全流程; 判断任何一步读不到都只判不一致, 绝不抛异常 |
| `slm/transfer/` | `flat_frame_shape.py` | 平场参照帧的形状判据 (免设备纯函数, 从 `optical_probe.py` 拆出, 2026-11-12): 两条判据 —— **逐像素 NCC** (两帧平场斑各自取亚像素零点, 以该零点为心重采样成同尺寸方形窗, 平滑去均值后取归一化互相关 `compare_flat_frames`, 对平移与整体亮度免疫) 与 **二阶矩** (`flat_shape` → `compare_flat_shape`, 管 NCC 看不见的那半边: 斑多大 `sigma_g` / 多扁 `aspect` / 朝哪边 `theta_deg`); 附带那一帧证据本身的落盘与读回 (`save_flat_frame` / `load_flat_frame`, 文件名 `FLAT_FRAME_FILE`) 与两个结论 dataclass (`ShapeMetrics` / `ShapeComparison` / `FlatComparison`); `optical_probe.py` 原样转出这些名字, 老调用点一个都不用改 |
| `slm/transfer/` | `latest_model.py` | 按 SLM 序列号保存最新拟合模型 (免设备, 只写文件): `save_latest_model` 把 `checkpoint` 目录 (含 `frozen_parameters.json`) 落到 `data/slm_models/<serial>/latest`, 原子替换 (写同盘临时目录 → 旧目录改备份 → rename 成 latest → 删备份), 首次 fit 与每轮阈值重训后都保存; 序列号经 `serial_from_capture` 读采集目录 `.capture_done` 的 `slm_serial`, 读不到则跳过不报错 |
| `slm/transfer/` | `live_frame.py` | 逐帧实时画面的后端一半 (Qt-free, 可被测量线程调用): 每次 `get_numpy_image` 都构造一条 `frame_payload` (拷贝帧 + 纯 int 进度, **不算剖面** —— 整幅两个 mean 是 8.7 ms 而 GUI 从图像自己重算), `notify_frame` 是 best-effort 发送 (观察者抛异常只记 warning), 另含块级 `block_frame_payload`/`emit_block_frame` 与 `_CAPTURE_FRAMES` 内存缓存; 由 `validate.py` 拆分过模块规模门禁并按旧路径重导入 |
| `slm/transfer/` | `parallel_fit.py` | 拟合并行监视进程 (不碰设备): capture 独占 SLM, 本进程流式写 `loss_trace.jsonl` / `parallel_fit_provenance.json`, 损失够好或停止下降时落 `stop_acquisition.request` 让 capture 提前收工 |
| `slm/transfer/` | `protocol.py` | 孔径固定的指标口径与重复统计原语 (CV 单独用无法区分「均匀」与「空」, 故每条结论都配一个相对的桶内能量数) |
| `slm/transfer/` | `preflight.py` | 迁移学习闭环整形的启动前参数检查 (2026-10-26 实测: `empty target core` 报错实为载波周期参数问题而非几何问题；该报错文案自 2026-11-09 `4c8c7470` 起已中文化为 `目标核心为空`) |
| `slm/transfer/` | `progress.py` | 由增量实验记录离线出指标轨迹 (免设备) |
| `slm/transfer/` | `radiometry.py` | 共享光学增益、辐照背景与曝光无关计数 |
| `slm/transfer/` | `replay_phases.py` | 在共同原生位深与曝光下重放精确归档相位 |
| `slm/transfer/` | `session_plan.py` | 免设备会话规划、续跑记账与 model-only 验收 (由 `validate.py` 拆出过模块规模门禁, `validate` 按旧路径重导入) |
| `slm/transfer/` | `strength_gate.py` | 绝对强度口径的强度门数值基元 (离线, 无任何设备导入), 按 2026-11-19 冻结预注册 (`./transfer_strength_gate_preregistration_20261119.md` §2，有效项并入 `./next_experiment_plan_20261203.md` §2.1 T-B): 两侧 counts/ms、整采样窗减零级盘、双方各自减暗场、每个独立 pass `relL2 <= 0.20`; 运行入口是 `scripts/slm/evaluate_strength_gate_20261119.py` |
| `slm/transfer/` | `acceptance_state.py` | 验收状态契约 (2026-12-02 新增, F09; 纯离线): `proposal → model_pass → device_pass → accepted` + 终态 `rejected`; 不可变 `StateTransition`; `device_pass`/`accepted` 各需独立 CCD 证据 (证据 id 不复用), `accepted` 只能来自 `device_pass`, `rejected` 之后不可再迁移; 实测最优相位只允许从 `device_pass` 记录; GUI 状态机仍属 `gui/slm/closed_loop_shaping.py`, 本模块只钉契约 |
| `slm/transfer/` | `aperture_gate.py` | 固定孔径验收门在生产运行管线里的接线 (2026-12-04 新增, F03): 用 `run()` 的全幅 `centre` 构建冻结 `FixedAperture` (sensor px), `preflight.check_zero_overlap` 实测零级重叠 (零级未测/未配置剔除半径 → `None` = 不可判定), CCD 判据接受后补一次**单独**验收采集并把 `aperture_metrics`/冻结阈值/`zero_overlap_fraction`/两条不同采集的 `evidence` 挂到候选决策, 供 `validate._resolve_acceptance_state` 判到 `accepted`; 证据 id 复用直接拒绝 |
| `slm/transfer/` | `stages.py` | 四阶段 CCD 锚定整形配方表 (单一事实源, 不碰设备): `STAGE_RECIPES` 从 `runners/slm/transfer_shapes_runner.py` 搬出, 免设备消费者 (GUI 计划页 / 进度读取 / 计划脚本) 不必 import 一整个 click 绑定的 runner |
| `slm/transfer/` | `campaign.py` | 多形状 campaign 的「形状 + 尺寸 → 其余全部参数」派生层 (纯函数, 不碰设备): `SIZE_WINDOWS`/`window_for_side` 与计划脚本共用同一张尺寸→窗口表 (200/600/1200 → 420/620/900), `derive_settings` 逐字段标 `measured`/`derived`/`default`/`manual` 来源并记下被覆盖的原值, `campaign_matrix`/`estimate_seconds`/`estimate_disk_gb` 供计划页预览; 存在的理由是「哪些数是测出来的、哪些只是 CLI 默认值」不能靠操作员记忆 |
| `slm/transfer/` | `campaign_progress.py` | campaign 输出目录的逐块进度读取器 (纯函数, 不碰 streamlit/设备; 产物缺失、只写一半、阶段被 `stopped` 都不抛): `collect_campaign_progress` 读 `journal.json` + `shape/<shape>/<stage>/manifest.json` → 16 段 / 112 块视图 (与报告 §3.2 表同源), `peak_full` 对齐报告「段内峰值」, `peak_inside` 另答核心内峰值 |
| `slm/transfer/` | `campaign_control.py` | 段间暂停闸: 「本段结束后停下」写进目录而非内存 (换页面/重开浏览器仍看得见), 文件约定同 `parallel_fit` 的 `stop_acquisition.request` |
| `slm/transfer/` | `checkpoint_registry.py` | 检查点索引: `register_session` / `scan_checkpoint_index` / `verify_checkpoint` 三件事分开做, 失配标 `stale` 而不是删 (「过期」本身有用), 只写 `session/checkpoint_index.json` 不动模型文件 |
| `slm/transfer/` | `cost_table.py` | 逐段实测成本: `cost.json` 落在段目录, `read_campaign_costs` 反向归并; 估算只用**每块秒**外推 (段长秒数不可比), 无历史时返回全 0 并留空基准, 让页面能说「首次运行, 无历史成本」 |
| `slm/transfer/` | `optical_session.py` | 光路指纹与兼容评分: 指纹 (窗口/零级/曝光/相机格式/控制网格) + 五维加权打分 + 两档阈值 (`COMPAT_THRESHOLD` 0.60 / `AUTO_APPLY_THRESHOLD` 0.80) 与唯一判定 `compatibility_verdict` |
| `slm/transfer/` | `session_record.py` | 会话收尾与段级记账 (指纹落盘 + 检查点登记 + 段成本 + 段间暂停), 免设备免 click, 只读会话目录已有产物 (由 `transfer_shapes_runner.py` 拆出过模块规模门禁) |
| `wfs/` | `wfs_probe.py` | SLM+WFS 光强与瞳面探针 — 标定前硬件状态检查 (光强是否足够且不饱和) |
| `wfs/` | `wfs_reference.py` | SLM+WFS 参考波前标定与倾斜线性度 (三步流程) |
| `wfs/` | `zernike_correction.py` | SLM Zernike 模式法波前矫正三阶段流程 (2026-09-15, 按实测调优) |
| `wfs/` | `zernike_response.py` | SLM Zernike 模式→WFS 读数响应矩阵标定 (各模式 ±A 推拉) |
| `zernike/` | `sweep_probe.py`, `common.py` | Smooth-Zernike 扫描探针: 以稳定读数采实验系统响应曲线 |
| `dual_spot_fsm/` | `types.py`, `camera.py`, `acquisition.py`, `processing.py`, `storage.py`, `fsm.py`, `control.py`, `loop_limits.py`, `tuning.py`, `spotmath.py`, `_backends.py`, `_logging.py`, `_numba_kernel.py` | 双目快反 FSM **headless 核心库**（2026-12-03 登记, 自 `D:\Projects\TIFO\DualSpotFSM` 无界面移植, 供 `gui/dual_spot_fsm` 桌面界面调用; 无 Qt / 无硬件, 相机走 `SimulatedCamera` 模拟、串口走假件, 数据格式 `UPC/` 与 `Savedata/Position_*.txt` 与原工程逐字节一致；2026-12-04 增 `tuning.py` 自动整定；2026-12-05 增 `loop_limits.py` 行程守卫，对齐原工程 `LoopLimitGuard`/`stepClamped`；2026-12-05 增 `spotmath.py` 双光斑位移差 `e=(B−refB)−(A−refA)`，单相机退化为 `A−refA`） |
| `dual_spot_fsm/` | `axis_mapping.py` | 每相机坐标方向映射（2026-12-07 登记）：`AxisMapping` 冻结配置 + `map_to_fsm` 先翻转后交换，闭环质心/参考点经此变换，界面画幅按 ROI 宽高镜像且不转置；A/B 独立，存 `UPC/axis_mapping.json`，缺文件恒等、损坏告警并锁住闭环启动；质心数值 / 曲线 / `Position_*.txt` 保持原始 CCD 像素坐标 |
| `dual_spot_fsm/` | `tuning.py` | 自动 PID 整定（2026-12-04 登记）：开环阶跃响应 → FOPDT 两阶段网格拟合（带符号 `K=Δy/Δu`）→ ZN / Cohen-Coon / AMIGO 三公式对照 → 换算成增量式 `(P, I, D)`（`P=Kp, I=Kp/Ti, D=Kp·Td`）；另有数字 FOPDT 仿真、继电反馈交叉验证（`Ku=-sign·4d/(πa)`）。CLI：`python -m ao_shaping.tools.dual_spot_fsm tune [--relay] [--full-chain]`；实验设备参数仅预留，不访问硬件 |
| `dual_spot_fsm/` | `centroid_algorithms.py` | 光斑合成与质心算法基准（2026-12-04 登记）：`synthesize_frame` 合成已知真值高斯光斑；`spot_centroid`/`compute_centroid` 提供 `full_frame` / `roi` / `threshold` / `moment` / `downsample` 五种质心实现（`threshold` 经 `processing.process_frame` 走 `_backends` 三后端，其余为 NumPy 参考并在 `backend="numba"` 下提供快路径）；`time_centroid` 计时。配套报告 `report/benchmarks/dual_spot_fsm_centroid_rate/`，测试 `tests/ao_shaping/tools/dual_spot_fsm/test_sim_centroid_rate.py` |
| `dual_spot_fsm/` | `sim_beam_combining.py` | 双光斑 FSM 合束离线仿真（2026-12-04 登记）：`CombiningSimConfig` 物理/数值参数（湍流相位屏、OU 时间相关、FOPDT 快反）；`SimFsm` 假体（一阶滞后 + 纯延迟 + 限幅/量化）；`TurbulenceModel`（相位屏 → 圆盘最小二乘倾斜 → 焦面位移 → OU 相关）；`DualSpotCombiningSim` 开环/闭环、阶跃响应、ZN/Cohen-Coon/AMIGO 整定、网格/Nelder-Mead 优化、CCD×FSM 速率扫描；速度基准 `benchmark_centroid_variants` / `benchmark_tuning_formulas` / `benchmark_turbulence_render` / `run_speed_benchmark`。复用 `control.py::ControlWorker`、`processing.py::process_frame`、`_backends.py`，符号约定与 `control.py` 一致（`e=(B−refB)−(A−refA)`）。配套报告 `report/benchmarks/dual_spot_fsm_beam_combining/`，测试 `tests/ao_shaping/tools/dual_spot_fsm/test_sim_beam_combining.py` |
| `gui/common/` | `video_processing.py`, `video_widget.py` | 跨设备域共享 Qt 控件与图像管线（2026-12-07 登记）：`VideoWidget` 单帧/并排双帧显示（`set_second_frame` + `set_side_by_side`）、质心/椭圆/目标线框叠加、左键拖拽归一化 ROI（两个 pane 共用、各自按自身图像尺寸换算）与双击复位、可选工具栏（灰度 / 全局均衡 / CLAHE / 并排 / 复位 ROI）；`video_processing.py` 为纯 numpy 图像管线（`to_uint8`/`grayscale`/`equalize_global`/纯 numpy `equalize_clahe`），不依赖 cv2 与 Qt；旧 `gui/ccd/beam_quality/video_widget.py` 兼容壳已移除 |
| `gui/dual_spot_fsm/` | `mainwindow.py`, `widgets.py`, `theme.py`, `settingsdialog.py`, `roi_constraints.py`, `__main__.py` | 双光斑快反 PySide6 桌面界面（2026-12-05 登记）：顶部命令条与暗色主题、图像/曲线控件、设置对话框校验、设备开窗约束、相机类型选择（仅 Daheng/MiiCam 真实后端，选择经 `AcquisitionWorker.set_camera_type` 生效）；保留单相机模式与开环手动位置门控。2026-12-04 更新：A/B 曝光与开窗分别独立；开窗控件移入二级菜单 `windowSettingsBox`（`centralwidget` 直接子控件，恒隐藏），`SettingsDialog(current, constraints, parent, constraints_b=None, single_camera=False)` 双侧开窗编辑、`set_window_readback(window_a, window_b)` 只读回读（`None` 显示「读取失败」）、`LoopSettings` 增 `roi_b`/`offset_b`；打开相机走保留现有配置（不写曝光/开窗/AE/增益），曝光与开窗由后台回读显示，仅显式修改的相机经 `set_window(..., camera=i)` / `set_exposure(..., camera=i)` 下发；仿真相机与假串口仅为测试注入 seam（`MainWindow(cameras=..., simulate=True)`），入口与界面不提供 |



---

## WHERE TO LOOK (task → location)

> 外迁自根 AGENTS.md。

| Task | Location | Notes |
|------|----------|-------|
| Hardware drivers | `src/ao_shaping/drivers/` | See drivers/AGENTS.md |
| CLI runner scripts | `src/ao_shaping/runners/` | 硬件编排层: Click CLI 命令注册, 设备生命周期 (open/close), 结果保存 |
| Optimization algorithms | `src/ao_shaping/algorithm/` | 5 子包: gradient/, heuristic/, signal_processing/, tabu/, goal_functions/. Class-based optimizer convention: see src/ao_shaping/algorithm/README.md |
| Wavefront optimizers | `src/ao_shaping/optimizer/wf/` | RMS optimization |
| Zernike response matrix | `src/ao_shaping/optimizer/wf/zernike_response_matrix.py` | SLM→WFS Zernike校准 |
| PIB optimizers | `src/ao_shaping/optimizer/wfless/` | Power-in-bucket |
| SLM Zernike PIB / 方形整形 (同一模块) | `src/ao_shaping/optimizer/wfless/slm_zernike_pib.py` + `slm_square_shaping.py` + `runners/slm/slm_shaping_runner.py` | `slm_shaping_runner` 一个 click 组装下两个家族: `slm-pib`(`spgd`/`heuristic`) → `slm_zernike_pib.py`; `slm-pib square`(`square` 子命令，不是顶层命令) → `slm_square_shaping.py`。`--cam-type sim` 在两半都走数字孪生 (`runner_common.patch_sim_*_shaping`) |
| SLM方形光斑整形 (SPGD, freeform) | `src/ao_shaping/optimizer/wfless/slm_square_shaping.py` + `runners/slm/gsnet_runner.py` | SPGD 优化 Zernike 系数 → 均匀方形远场 (CLI: `slm-gsnet`) |
| GS 预整形 + 全频随机相位 SPGD 细化 (硬件) | `src/ao_shaping/optimizer/wfless/slm_gs_refine.py` + `runners/slm/gs_refine_runner.py` | 仿真 `iterative_zernike_shaping.py` 的硬件移植: GS 开环预矫正 (仅当实测优于平场才采用) + 无感知 SPGD 细化 (CLI: `slm-gs-refine`) |
| 湍流仿真光束整形实验 (#253, 纯数字孪生) | `src/ao_shaping/runners/slm/turb_shaping_runner.py` + `drivers/sim/turbulence_harness.py` + `scripts/slm/generate_turbulence_shaping_report.py` | 给 `slm-pib` 的 spgd/square 两个变体挂 `SimDisturbance` 时变波前扰动跑闭环, 落 recorder pkl + `disturbance.json/npz` + `run.json`, 报告渲染相位/光斑演化双 GIF 与收敛曲线 (CLI: `slm-turb-shaping`, CI 可跑不碰硬件) |
| 物理预测模型闭环校正 + 反复迭代 (硬件) | `src/ao_shaping/optimizer/wfless/slm_model_in_loop.py` + `runners/slm/model_in_loop_runner.py` | 仿真 `model_in_loop_shaping.simulate_iterative_shaping` 的硬件移植: 每轮用强随机探针重拟合物理预测模型的 Zernike 像差 (Step A), 再冻结该像差合成目标方斑相位 (Step B), 用 trust region + 逐轮验收抑制两者相互耦合振荡 (CLI: `slm-model-in-loop`；**已弃用，仅历史复现**，`main.py:26`；替代路线见 `slm-transfer-shapes`) |
| **迁移学习闭环整形（物理预测模型）** | `src/ao_shaping/tools/slm/transfer/` + `src/ao_shaping/gui/slm/shaping_controls.py` | 单一入口 `run_session` / `TransferSession`（CLI `python -m ao_shaping.tools.slm.transfer`，GUI 闭环整形「迁移学习」同入口）: `capture.py` 采集 + `to_panel`、`workflow.py` 阶段编排与 journal、`validate.py` A–B–B–A 验收、`fit.py` / `adaptation.py` / `seeding.py` / `pretrain.py`。每次 CCD 采集同时写入 Recorder 记录（`recording.py`：`process.csv` + `process.h5` + 过程 GIF，设备关闭后才导出），大尺寸目标用 `--window-span/--window-step/--zero-radius/--core-margin/--control-grid` 打开采样窗与控制分辨率。接受相位自带载波（`ramp_matrix`），下发时跳过侧栏载波层 |
| **多形状物理预测模型闭环整形（从零训练）** | `src/ao_shaping/runners/slm/transfer_shapes_runner.py` | 单一 runner 编排「从零训练物理预测模型 → 逐形状 CCD 锚定整形 → 共同重放 → Recorder 记录」：探针采集 (`capture`) → 未标定物理预测模型初始化 (`bootstrap`) → 拟合 (`fit`) → 控制分辨率导出 (`geometric_seed`) → 四段整形 (`validate`：非 GS 初相位 / Mono12 / 续跑 / 稠密) → 同曝光同位深重放 (`replay_phases`) → 逐 CCD 块的 Recorder 记录 (`transfer/recording.py`，CSV + HDF5 + 过程 GIF)。CLI: `slm-transfer-shapes`。初相位有三种构造并**实测择优**：传输 (`square_transport_phase`，仅正方形精确) / 反投影 (`target_backprojection_phase`，形状通用但受控制 Nyquist 限制) / GS (`gs_seed`) |
| Zernike 工具 | `src/ao_shaping/utils/wavefront/zernike_utils.py` | 系数解析 (Noll/(n,m)/数组) + 相位生成，Noll 1976 约定 |
| **SLM 闪耀光栅衍射效率 / 相位响应标定** | `src/ao_shaping/tools/slm/calibration/diffraction_efficiency/` | 2f 实验系统里用一维闪耀光栅测器件的相位调制深度与衍射效率: `core.py` (纯算法: 图案/阶次识别/**离散器件模型**/拟合/诊断) + `simulate.py` (数字孪生: 填充因子/LUT/面板相差/离焦) + `measure.py` (Santec+Daheng 硬件后端) + `artifacts.py` (CSV/JSON/PNG)。CLI: `python -m ao_shaping.tools.slm.calibration.diffraction_efficiency {simulate,measure,analyze,probe}`（`probe` 为 2026-11-21 新增的单点快速探测：走 `BaseCamera` 注册表、无需光路标定 `.npz`，结果为未定标的 0/±1 级比值，见新增 `probe.py`；±1 落点须显式给 `--separation-px`/`--lobe-axis`，本台 2026-11-21 实测 `--period-px 16 --axis x` → 相机行方向 471px，周期估算式给 81px；积分口径为「每窗扣环带背景 + ROI 半径按实测光斑 FWHM 定标 + 按闪耀级次/泄漏 floor 读 + 两侧实测落点几何自检」）。真开设备前先拿 `DeviceLock` 并在 `finally` 释放 (SLM USB 句柄独占)。**`probe` 曝光预检 + 质量门禁** (2026-11-21 追加): 开拍前用平场帧 (全场最亮) 把曝光拉进满量程 25%–80% (目标 45%, `--peak-target` 可改; `--no-auto-exposure` 可关), 平场帧与闪耀帧**共用同一曝光** (效率为两者能量比), 暗帧按阶梯定下的生效曝光 `config.exposure_ms_effective` 读取; 结果新增 `quality` 门禁块 (`qualified`/`problems`/`accept_band`/`baseline`/`blazed`/`exposure_settle`), 任一帧 `clipped_px > 0` 或平场峰值跑出接受带或阶梯 `status != "ok"` 即 `qualified=false` 并逐条列因, CLI 抛 `click.ClickException` (含「曝光质量门禁」) **非零退出**, 产物仍落盘可离线复核; 相机无可写曝光入口时跳过预检只记 `exposure_settle.reason`, 过曝仍由门禁拦。**`measure` 的硬件前置条件**: 必须先有光路标定 `.npz` (几何标定产出), 否则无法预测 ±1 级落点。⚠️ **可信范围** (见 `report/slm/diffraction_efficiency/sim_nonideality_20261022.md`): **相对效率曲线可信, 但拟合出的相位深度只在"幂律器件 + 在焦 + 填充因子≈1"三前提同时成立时可信** —— 填充因子 0.8 会把标称器件报成过调制 (+16%), 非幂律 LUT 偏 +42%, 离焦偏 +11%。**光斑宽度门禁** (`--fwhm-gate-ratio`, 默认 3×; `--reference-fwhm-px` 给一条**在焦**的绝对参照) 把这类失真变成显式失败: 门禁触发时越限点与"零级被熄灭"的点**一并**退出拟合, 有效点不足即**拟合报错**而不是给出一个偏了的深度。**2026-11-28 追加 `efficiency_provenance.py`**: 只读探针 `summary.json` 的溯源视图, 把 `eta`（优先采信 `relative_efficiency.blaze_energy_share`）与 `eta_from_counts`（按 `E_blaze / F0` 复算）并列给出, 连同 `F0_counts` / `E_blaze_counts` / `blaze_order` / `quality` 门禁字段展开成固定报告字段, 供 GUI / runner / 离线报告共用; 不采集、不碰硬件, 用于事后核对效率分母是否被换过（`b30446d1`）。**2026-11-30 追加离线分析层 `capture.py` / `movable_light.py` / `movable_light_figures.py`**（不 import 任何设备驱动）: 冻结的 efficiency-match 采集目录（`config.json` + `journal.jsonl` + `raw/*.npy` + 同曝光暗库）→ 纯 numpy 光度学（零级 `r0` 圆盘 / 目标 `side` 方框 / `+1` 级 `r1` 圆盘）→ `MovableLightReport`（8 项聚合逐项与 `analysis_offaxis.json` 对账, 相对容差 1e-6; 另算 `window_overlap` 交叠诊断; 该块在 `analysis_offaxis.json` 无登记值可对账, 由 golden 测试逐字段守住）→ `movable_light.json`（schema `movable-light-report/v1`）与图 3 实拍标注图; CLI 子命令 `movable-light`（`--capture` / `--analysis` / `--out-dir` / `--figure-out` / `--no-figure`）, 任一项对账不符即退出码 1 且不出图（JSON 仍落盘供诊断） |
| **SLM 相位变化速度测量** | `src/ao_shaping/tools/slm/phase_speed/` | 相位阶跃（平场灰度 A→B）+ CCD 逐帧追踪远场 0 级指标，提取 SLM+CCD 系统的响应/稳定时间与实测 fps: `core.py`（纯算法 `analyze_step`/`far_field_metric`，离线可测）+ `measure.py`（硬件后端，走 `BaseCamera` 注册表 `create_camera`）+ `__main__.py`（CLI `python -m ao_shaping.tools.slm.phase_speed`）。⚠️ 测的是**系统级**响应（含相机曝光/帧率量化），不是 SLM 像素的孤立上升时间；结果报告实测 fps 与采样间隔。SLM 纪律同探针族：内存模式、`SlotRotator` 轮换、平场 raw uint16 直发、0 级 `argmax`；真开设备前先拿 `DeviceLock`（USB 句柄独占，第二个进程 open 报 `-10002`/`-200`） |
| **dual_spot_fsm 自动 PID 整定** | `src/ao_shaping/tools/dual_spot_fsm/tuning.py` + `__main__.py` (`tune`) | 离线阶跃响应 → 带符号 FOPDT 拟合 → ZN / Cohen-Coon / AMIGO → 增量式 `(P,I,D)`；继电反馈交叉验证为可选对照。CLI `python -m ao_shaping.tools.dual_spot_fsm tune [--relay] [--full-chain]`；`--hardware/--port/--baud` 仅预留，不访问硬件。基准见 `report/benchmarks/dual_spot_fsm_tuning/` |
| RL training | `src/ao_shaping/optimizer/rl/` | SAC, LR-WFS |
| Simulation | `src/ao_shaping/drivers/sim/` | Digital twin devices |
| **2f 数字孪生（可复用）** | `src/ao_shaping/drivers/sim/bench_twin.py` | 参数化 2f 实验系统：把物理非理想因素注入传播链 —— SLM 的 LUT 非线性+量化、面板静态相差（Zernike+粗糙度）、装调（相机离焦/光路倾斜/透镜像差）。口径=瞳面区域→CCD 远场（与 region/padding/像元标度约定一致），默认全零误差=理想系统。与既有 `slm_pib_sim.py`（面板级 FFT 仿真）、`fouriergsnet_env.py`（带真实 λ/f/像元节距的傅里叶环境）并存，互不替代 |
| Utilities | `src/ao_shaping/utils/{io,image,wavefront,slm}/` + root `cli_params.py` | 4 子包: io/, image/, wavefront/, slm/ (spots_calc, wavefront_calc, zernike_calc, display 等) + 零导入叶子 `cli_params.py` |
| Standalone runners (未注册) | `src/ao_shaping/runners/` | `runners/slm/offset_runner.py`。⚠️ `slm_shaping_runner` **曾经**在此列 (2026-10-05 前它未注册); 现以 `slm-pib` **命令组**注册（子命令 `spgd` / `heuristic` / `square`）；⚠️ 无 `spgd-square` 顶层命令 ⇒ 写 `slm-pib square` |
| ML training | `src/ml/` (standalone, not inside `ao_shaping/`) | U-Net+GAN, trainer, wandb_logger |
| 硬件相位→相机图像 DataLoader | `src/ml/hwdataset/` | `data/debug` 全量转 PyTorch Dataset: 输入=SLM 相位+曝光, 输出=CCD 画面 (见 [docs/ml_hwdataset.md](../ml_hwdataset.md) 的 `## ml/hwdataset/ Module — 硬件调试转 Dataset` 节) |
| **Zernike 系数→远场强度 Dataset** | `src/ml/hwdataset/zernike_dataset.py` | 输入=136 维 Noll 序系数 (弧度), 输出=归一化远场强度; **绕过 `materialise()` 的瞳面重建**, 实测 136 → 10.5 ms/item 且输出逐位一致 |
| 离线评估统计 (配对检验/canary skill) | `src/ml/zernike/eval_stats.py` | **纯 numpy, 报告引用的统计唯一来源** (sign-flip 精确置换检验 / `cohens_dz` / `holm_bonferroni` / `min_attainable_pvalue` / `skill_scores` / `seed_agreement`)。scripts/ 只做渲染, **不得复制第二份** |
| JEPA 自监督小幅复现 (2f 整形 / DM 控制) | `src/ml/jepa/` (`config.py` / `encoder.py` / `ijepa.py` / `acjepa.py` / `probe.py`) | 手写 torch 小规模 JEPA: EMA 目标编码器 + 上下文块 → 目标潜变量预测 (`IJepa`)、动作条件潜转移 (`ActionJEPA`)、冻结编码器探针 (`FrozenProbe`)。仅离线仿真, 不引入 `timm`/`transformers`/`einops`; 协议见 `../slm/jepa_offline_protocol_20261217.md`, 调研见 `../slm/jepa_sota_survey_20261217.md` |
| Standalone tools | `src/ao_shaping/tools/` | SLM phase capture, Micro-DM per-channel image collection, train data collection |
| Visualization | `src/ao_shaping/display/` | Windows, frames for GUI 与渲染器全集: `windows.py` 窗口管理 (旧注记 `Windows` 的实现文件, 无 docstring, 头部为 ABC 基类), `frames.py`, `beam_profile.py` 远场/SLM 相位/XY 截面渲染器 (单一实现) |
| GUI | `src/ao_shaping/gui/{r50,dm,slm,zernike,ccd}/` | Streamlit components, 按设备域分包 (见上方目录树) |
| **Windows: torch + CuPy 混用导致进程静默退出** | `src/ao_shaping/_cublas_preload.py` | `import cupy` 按**裸名**加载 `cublasLt64_13.dll`/`cublas64_13.dll`, 与 torch 自带同名副本各绑一个 → 两个名字落到不同 build 时, torch 首次大 matmul `0xc0000005` 无 traceback, 或全线 `CUBLAS_STATUS_INVALID_VALUE` (2026-11-03 transfer fit 即此)。修法: `pin_cublas()` 在 `utils/image/spots_calc.py` 与 `drivers/sim/_oopao_compat.py` 的 `import cupy` **之前**把两个裸名**一起**钉到 PATH 上第一套完整 CUDA (≈65 ms、幂等、无 torch 时空转) —— 只钉 torch 那份会让 cuSOLVER 异源而坏掉 cupy。绑定矩阵与无效修法清单见 `docs/environment.md` §cuBLAS DLL 与 PATH; 入口门禁 `tests/ao_shaping/test_native_cuda_import_gate.py` |
| Tests | `tests/ao_shaping/` | Mirror of src structure |

---

## 2026-12-19 可复用斑点图像与指派算子

| 归属 | 模块 | 用途 |
|---|---|---|
| 图像算子后端 | `src/ao_shaping/utils/image/backend.py` | CPU/GPU后端解析、CuPy惰性加载、异常日志与CPU回退 |
| 图像区域算子 | `src/ao_shaping/utils/image/region_ops.py` | 盒式均值/标准差/局部最大值/统计、Sobel幅值、梯度分位数、连通域标签与统计 |
| 图像形态学算子 | `src/ao_shaping/utils/image/morph_ops.py` | 灰度腐蚀/膨胀/开/闭/白顶帽、高斯模糊、双线性缩放 |
| 图像背景算子 | `src/ao_shaping/utils/image/background_ops.py` | uint8帧栈逐像素中值与众数背景估计 |
| 图像相关算子 | `src/ao_shaping/utils/image/correlation_ops.py` | 归一化互相关响应图与相邻帧平移估计 |
| 指派算子 | `src/ao_shaping/utils/math/assignment_ops.py` | 贪心匹配与纯NumPy矩形匈牙利最小费用匹配（仅标准库与NumPy） |

---

## 2026-12-23 可复用离轴动态闭环（WS-OPMPC）算子、台架与工具

| 归属 | 模块 | 用途 |
|---|---|---|
| 离轴 ROI 与指标算子（叶子） | `src/ao_shaping/utils/image/offaxis_roi.py` | 纯 NumPy/SciPy 离轴 ROI 边框台基、可分离 1D 高斯、7 形状掩膜 `build_target_mask` 与 `evaluate_roi_metrics`（零 torch / 零高层依赖） |
| 离轴标定数据契约（叶子） | `src/ao_shaping/utils/slm/offaxis_calibration.py` | 纯 stdlib `Stage1Calibration` 解析器、`find_latest_stage1_record` 与面板/编码常量（复用 `bench_constants`） |
| GPU Wirtinger/CUDA Graph 算子 | `src/ao_shaping/algorithm/signal_processing/offaxis_cuda_solver.py` | 无搬移双线性 FFT 索引 `BilinearFFTIndex`、解析 Wirtinger 原地 Adam、CUDA Graph 状态容器、GPU 统一 ROI 评估与可分离 1D 高斯 CITL 预补偿 |
| 离轴可微物理求解器 | `src/ao_shaping/algorithm/signal_processing/offaxis_physical_shaper.py` | `OffAxisPhysicalShaper` 物理前向、CUDA Graph 多步求解、光瞳紧致包围盒锁页面板合成与 7 维在线光路残差辨识（零硬件 / 零 Qt） |
| 离轴整形无状态辅助算子 | `src/ao_shaping/algorithm/signal_processing/offaxis_shaper_helpers.py` | 自定义掩膜目标上下文、二阶矩/平滑二次初相、CCD 平移解析相位与 NumPy CITL 有效目标更新（无状态、零硬件 / 零 Qt） |
| 无界面台架适配器（工具层） | `src/ao_shaping/tools/slm/ws_opmpc/bench.py` | `WSOPMPCBenchProtocol`、`RealWSOPMPCBench`（本地槽位轮换 + 拆分 `push_phase`/`grab_after_settle` + 单推定档曝光，可选注入租约回调、零 GUI 依赖）与 `SimulatedWSOPMPCBench` |
| 无界面并行闭环会话（工具层） | `src/ao_shaping/tools/slm/ws_opmpc/session.py` | `WSOPMPCConfig`、`WSOPMPCSession`（硬件-计算并行重叠、跨形状相位缓存、Hold 事件秒唤醒与异步落盘；暂停释放相机与 CCD 租约、`max_iterations` 迭代上限、`keep_phase_on_stop` 结束后保持 SLM 相位）；2026-12-28 `598b12c1` 起 `max_rounds_per_target` 默认 0（不设轮数上限）、新增 `pause_on_gate` 与 `resume(pearson_gate=, cv_gate=)` 改门限续跑，事件与形状缓存类型改由 `session_state.py` 提供（该模块 re-export 保持 `session.DynamicShapingEvent` 导入面不变） |
| 会话事件与形状缓存（工具层） | `src/ao_shaping/tools/slm/ws_opmpc/session_state.py` | 2026-12-28 `598b12c1` 由 `session.py` 拆出：`DynamicShapingEvent`（含 `target_change`）、`CachedShapeSolution`、`shift_eff_target_2d`（无 Qt、无硬件） |
| 无界面 CLI 与包入口 | `src/ao_shaping/tools/slm/ws_opmpc/__init__.py`、`__main__.py` | `python -m ao_shaping.tools.slm.ws_opmpc` 命令行入口与无界面包导出（默认离线仿真，`--execute` 实机） |
| 桌面预览与趋势控件 | `src/ao_shaping/gui/slm/ws_opmpc_widgets.py`、`ws_opmpc_page.py` | 轻量 PySide6 `ImageCanvas` / `DualTrendChart` 可复用控件与控制台「闭环整形」导航项下的「离轴闭环」子标签页（`_NAV_ITEMS` 索引 2 / `_CLOSED_LOOP_TABS` 索引 2；无薄兼容门面，直连分层权威路径）；2026-12-28 起 `DualTrendChart` 由双曲线改三曲线（Pearson / Core CV / PIB，PIB 口径同 `ee_window`）、新增启动前预检 `preflight_start_params` 与 `read_current_roi_size`（`2486e76e` / `e221fbcd`），页面捕获设备异常弹窗提示处置建议（`46e302d9`） |
| 标定自动生成子页面（GUI） | `src/ao_shaping/gui/slm/ws_opmpc_calib_page.py` | `Stage1CalibDialog` 后台运行 Stage 0+1 采集脚本、校验 `verdict=STAGE01_COMPLETE` 并把 `record.json` 路径回填「离轴闭环」子标签页（生成器可注入，离屏可测） |

### 2026-12-28 ~ 12-31 增量登记（WS-OPMPC 反馈链路、离轴物理感知与回放归档）

| 归属 | 模块 | 用途 |
|---|---|---|
| 快速闭环基准工具链（工具层） | `src/ao_shaping/tools/slm/ws_opmpc/{fast_geometry,fast_hardware,fast_loop,fast_benchmark,fast_recheck}.py` | 2026-12-29 `0c505423` 新增、2026-12-31 `5002e934` 增强：离轴闭环的几何 / 硬件 / 闭环三段快速基准与复检工具，供反馈链路回归使用（无 Qt） |
| 会话记录器（工具层） | `src/ao_shaping/tools/slm/ws_opmpc/recording.py` | 2026-12-29 `acd11283` 起改用 `utils/io/replay_archive.py` 的 `replay_v1` 统一落盘（`session.json` + `records.jsonl` + `frames/` + `phases/`），不再自持写盘格式 |
| 离轴物理感知整形子包 | `src/ao_shaping/algorithm/signal_processing/offaxis_physics_aware/`（`forward`、`gray_lut`、`gumbel_gray`） | 2026-12-31 `5002e934` 新增：物理灰度域实测振幅 + 相位 LUT（显式区分实测标定与 8bit 示例）、局部稀疏候选灰度的 Gumbel–Softmax 硬采样直通梯度、光瞳/远场强度损失；纯离线 PyTorch，不开硬件 |
| 动态扰动解耦与自适应反馈 | `src/ao_shaping/algorithm/signal_processing/dynamic_feedback.py` | 2026-12-30 `63940614` 新增、2026-12-31 `5002e934` 扩展、2026-12-31 `e3b05be8` 补自适应停止门：表观运动 / 位移估计与限幅回退的纯 NumPy-SciPy 叶子（`Motion`、`MAX_SHIFT_PX`、`MAX_MISMATCH`、`MAX_SIGMA_PX`、`DEADBAND_PX`、`STOP_TOLERANCE_PX`；`Tracker.stop_max_px` 要求质量门、估计置信度与残余位移三项同时满足才累计 `pass_streak`，避免残余漂移仍大时提前停机），配 `scripts/slm/dynamic_feedback_{physics,replay_20261230,sigma,factorial}.py` |
| 残差层拟合 | `src/ao_shaping/algorithm/signal_processing/forward_residual_layers.py` | 2026-12-28 `fab60508` 校准零级幅值与背景梯度；留出帧验证结果见 `data/debug/forward_checkpoint_residual2_20261228/` |

