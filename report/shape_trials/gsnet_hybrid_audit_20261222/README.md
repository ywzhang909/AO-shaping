# GSNet 混合相位监督审计与下一轮单模型上机入口离线验收报告

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **数据/关联脚本**: [`scripts/slm/gsnet_single_model_entry.py`](../../../scripts/slm/gsnet_single_model_entry.py)
> **数据/关联脚本**: [`tests/ao_shaping/scripts/test_gsnet_single_model_entry.py`](../../../tests/ao_shaping/scripts/test_gsnet_single_model_entry.py)
> **数据/关联脚本**: [`tests/ao_shaping/ml/gsnet/test_hybrid_phase.py`](../../../tests/ao_shaping/ml/gsnet/test_hybrid_phase.py)
> **运行环境**: 离线；无设备会话、无采集锁，未打开SLM/相机；只读已落盘帧与冻结结果，产物在data/debug/gsnet_single_entry_20261222/。
> **说明**: GSNet混合相位监督审计与单模型上机入口离线验收。离线回归GO、上机NO_GO，本轮无新实测；冻结三指标口径与结论未改。
<!-- provenance:end -->

**日期：** 2026-12-22

## 摘要

本报告审计 GSNet 混合相位模型（`src/ml/gsnet/hybrid_phase.py` 及其监督、残差与优化链），补齐离线回归测试，并准备下一轮单模型上机入口。本轮设备停机，全程只读已有数据，未打开SLM、USB或相机，未枚举设备、未申请采集锁、未执行任何上机采集。

离线结论分为两层：

1. **离线回归与入口烟测为 GO**：补充的5项回归测试全部通过，`test_hybrid_phase.py` 共16项通过；新增单模型入口在无设备预检与模拟回放中按预期给出 `NO_GO`／自动停止分支，且默认不导入设备SDK。
2. **本轮上机采集为 NO_GO**：真实配置的前置门禁仍有5项阻塞，包括候选相位盘缺失、候选盘与真实迁移整形对照盘不一致检查未通过、以及实测受照光瞳判定为硬失败。冻结三指标口径未放宽，对照仍为真实迁移整形最终灰度相位盘。

本轮不提交任何设备采集；下一轮只有在补齐候选盘、验证目标到相位推理链、并通过受照光瞳门控后，才可按冻结协议执行上机。

## 证据分级

- **实测确认**：来自已落盘实验产物、哈希核对与实测汇总文件，直接引用原始记录。
- **离线推断**：来自代码阅读、离线测试或无设备模拟，只证明实现与门禁逻辑，不构成上机性能证据。

## 一、实测确认的冻结口径与证据状态

### 1. v4 冻结三指标

依据 `data/debug/target_phase_net_machine_20261214/comparison_v4/formal_capture/analysis_v4.json` 与对应冻结计划：

| 口径 | 数值 |
| --- | --- |
| 真实迁移整形对照盘 EE_ROI 中位数 | 7.403e-05 |
| 真实迁移整形对照盘核心区 CV 中位数 | 0.0027682 |
| 真实迁移整形对照盘 Pearson 中位数 | -0.038382 |
| 网络组三指标联胜 | 0/10 |
| 组级联合胜出 | false |

网络（net 与 net_tto）在冻结三指标联胜上为负结果，未放宽门禁，也未用扣台基、扣零级、β、cosine 或 diff_snr 替换冻结判据。

### 2. 冻结几何与采样资产

来自 `comparison_plan_v4.json`：

- 探测器全幅：1944×2592像素。
- 目标中心：(1654.8, 1107.1)CCD像素，目标边长600像素。
- 软件采样窗：401×401像素。
- 零级中心：(1234, 1106)CCD像素，零级半径40像素。
- 目标框与零级盘不交叠，`coordinate_system=CCD_xy_not_SLM_xy`，目标尺寸与中心按CCD坐标解释，不把CCD的+x方向当作SLM的+x方向。
- 目标掩膜与采样网格来自 `data/debug/target_phase_offzero_20261211/phases/`：`camera_xy.npy` 的 SHA256 为 `692ddb34fb09ac9d0c1235043b701d05270152b4b7e465465ab437776c31e19b`；`target_cross.npy` 为 `f0a1840f357e0fb66d7c26847175d10c13814f940b291aa2901a3d64e0b2cf76`；`target_star.npy` 为 `cec8d439f181f40e5a8cef7f5d59c396fbd8ed5f6199f31bd653361c4b5767c1`。
- 真实迁移整形对照灰度盘：
  - `cross_transfer_gray993.npy` SHA256 `25ffe48b63e42a33f2c457458c3d55a64f3a11398da5a3131a878e4addc63526`；
  - `star_transfer_gray993.npy` SHA256 `2e31e7ac53a317ab4d1c187657b97be984cdab1fdc4c920750e1fe42201eb085`。
- 冻结配置 `frozen_config.json` SHA256 `199af199027bd7fa0081d7e2e919f59085b5dabe1cc4c70e2dd94b00b4ee35fc`。

### 3. 实测受照光瞳

依据 `data/capture/halfplane_boundary_20261215_y/summary.json`：

- 判定结果为 `PUPIL_RADIUS_HARD_FAIL`；
- 失败项为 `y.C5b_fit_stability`；
- 中心偏差读数 `centre_deviation_px={'y': 56.72545767359577}`。

前序实测曾确认受照光瞳约为 SLM 面板中心 (1050, 712.5)、半径约262像素；半径口径是否取262像素或约235像素仍未决，且本次汇总本身为硬失败。因此入口把受照光瞳作为阻塞门禁，不在本轮改口径或忽略。

### 4. 证据缺口

- 真实迁移整形对照对应的源相位文件 `*_transfer_phase_rad.npy` 当前不存在于盘上；冻结计划中登记了其哈希，但灰度盘仍可校验并按冻结指标口径使用。
- 2026-12-09 旧批次的 `{cross,star}_final.npz` 与 v4 真实迁移灰度盘逐位不一致，匹配率约0.09%至0.1%，不能当作 v4 对照源。
- GSNet 没有可用 checkpoint，也不存在已验证的目标到相位推理产物。
- 仓库中没有带目标的真实训练对，无法在本轮凭空训练一个可上机的 GSNet 候选。

## 二、离线代码审计与回归补齐

### 1. 审计对象

- `src/ml/gsnet/hybrid_phase.py`：`HybridPupilPhase`、`far_field_intensity`、`CameraSampling`、`model_grid_aperture_size_m`、`camera_far_field_intensity`、`square_quality`、`HybridPhaseOptimizer`。
- 同目录的 `hybrid_infer.py`、`model.py`、`losses.py`、`train.py`、`evaluate.py`、`dataset.py`。
- 既有测试 `tests/ao_shaping/ml/gsnet/test_hybrid_phase.py`。

### 2. 补充的5项回归

在 `tests/ao_shaping/ml/gsnet/test_hybrid_phase.py` 追加：

1. `test_far_field_energy_and_identity_camera_sampling`：钉住 `far_field_intensity` 的非归一化 FFT 能量关系，以及身份采样下 `camera_far_field_intensity` 的缩放因子。
2. `test_pupil_phase_masks_base_and_validates_arguments`：验证光瞳相位掩膜只作用于光瞳内并拒绝非法参数。
3. `test_camera_sampling_rejects_invalid_geometry`：验证无效相机采样几何被明确拒绝。
4. `test_square_quality_exact_values_and_shape_check`：钉住平方质量指标在16与64目标支撑下的精确读数及形状校验。
5. `test_optimizer_can_freeze_residual_and_validates_inputs`：验证冻结残差时只训练系数、残差保持全零且不参与梯度，以及非法步数、学习率被拒绝。

### 3. 审计发现（离线确认）

- `far_field_intensity` 使用非归一化 `fft2`，远场总能量等于像素数乘以源总能量。
- `camera_far_field_intensity` 经 `focal_intensity` 使用 `norm="ortho"`，同一输入两者相差约一个像素数因子；在 `far_field_padding=1`、中心取网格中心、`camera_pixel_m == far_field_pixel_m` 时恰好为该缩放关系。
- `square_quality` 对全1强度、16／64目标支撑给出 `pib=0.25`、`cv=0`、`score=0.625`。
- `HybridPhaseOptimizer(train_residual=False)` 只训练系数，残差保持全零且 `requires_grad=False`；负步数报 `ValueError("steps must be non-negative")`，非正学习率报 `ValueError("lr must be finite and positive")`。
- 这些结论属于离线回归与代码事实，不等同于上机性能或冻结指标改进。

## 三、下一轮单模型入口

新增脚本 `scripts/slm/gsnet_single_model_entry.py`，默认只读落盘产物，不导入设备SDK，不枚举设备，不申请采集锁：

- `preflight`：校验配置格式、冻结计划、冻结几何、真实迁移对照灰度盘、候选灰度盘、候选盘与对照盘逐位不同、冻结配置与采样资产哈希、受照光瞳判定。任一项硬失败即输出 `NO_GO` 与阻塞清单，并只打印冻结协议命令，不执行采集。
- `simulate`：在 `data/debug/gsnet_single_entry_20261222/` 内合成小尺寸模拟帧，走真实冻结指标与自动停止判定；支持注入 `saturation`、`drift`、`exposure`、`probe` 四类故障。输出明确标记 `evidence_class=simulated_device_no_hardware_access`、`bench_acceptance=false`，不构成上机验收证据。
- `build-plan`：前置门禁全部通过时才生成四盘计划（cross／star 各含候选盘与真实迁移对照盘）；存在阻塞时抛错拒绝。
- `analyze`：对下一轮真实采集目录复算冻结三指标与三指标联胜；扣台基、扣零级、β、cosine、diff_snr 等诊断量并列记录，不参与裁定。
- `execute`：只有同时给出 `--execute --device-release --confirm RUN` 且前置门禁全部通过时，才打印冻结协议命令；本入口自身不执行采集。

隔离配置位于 `data/debug/gsnet_single_entry_20261222/config.json`，运行时输出也写入该目录；该目录属于忽略区，不作为代码提交。入口脚本内嵌同一份默认配置模板，缺少落盘配置时仍可按默认模板运行无设备预检，避免把历史配置写成静默默认值。

自动停止条件包括：

- 饱和像素超过0时停止；
- 峰值不在 `exposure_peak_min` 至 `exposure_peak_max` 区间时停止；真实采集须按设备实际范围与平场线性区复核；
- 零级中心相对平场漂移超过20像素时停止；
- 探针调制低于0.05时停止；
- 采集锁被占用或设备枚举失败时停止。

前置门禁包括：目标相位盘须在实测受照光瞳内门控且光瞳外保持零相位；冻结三指标不得放宽或互换；对照必须是真实迁移整形最终灰度盘；采样网格、目标掩膜、冻结分母与几何须与登记哈希一致；候选产物缺失时禁止构造上机计划。

## 四、实跑记录

所有命令在仓库根执行，使用项目虚拟环境 `.venv\Scripts\python.exe`，并设置 `$env:PYTHONPATH="src"`。

| 命令 | 退出码 | 结果 |
| --- | --- | --- |
| `pytest tests/ao_shaping/ml/gsnet/test_hybrid_phase.py -q` | 0 | 16 passed |
| `pytest tests/ao_shaping/scripts/test_gsnet_single_model_entry.py -q` | 0 | 6 passed |
| `pytest tests/ao_shaping/ml/gsnet/test_hybrid_phase.py tests/ao_shaping/ml/gsnet/test_hybrid_infer.py tests/ao_shaping/ml/gsnet/test_losses.py tests/ao_shaping/ml/gsnet/test_evaluate.py tests/ao_shaping/ml/gsnet/test_dataset.py tests/ao_shaping/ml/gsnet/test_model.py tests/ao_shaping/ml/gsnet/test_train.py tests/ao_shaping/scripts/test_gsnet_single_model_entry.py -q` | 0 | 95 passed |
| `python scripts/slm/gsnet_single_model_entry.py preflight` | 1 | `verdict=NO_GO`，阻塞5项 |
| `python scripts/slm/gsnet_single_model_entry.py simulate --fault none` | 0 | `behaviour_ok=True`，`observed_stop=[]` |
| `python scripts/slm/gsnet_single_model_entry.py simulate --fault saturation` | 0 | `behaviour_ok=True`，`observed_stop=['saturation', 'exposure', 'drift']` |
| `python scripts/slm/gsnet_single_model_entry.py simulate --fault drift` | 0 | `behaviour_ok=True`，`observed_stop=['drift']` |
| `python scripts/slm/gsnet_single_model_entry.py simulate --fault exposure` | 0 | `behaviour_ok=True`，`observed_stop=['exposure']` |
| `python scripts/slm/gsnet_single_model_entry.py simulate --fault probe` | 0 | `behaviour_ok=True`，`observed_stop=['drift', 'probe']` |

真实配置的 `preflight` 阻塞清单：

- 候选盘 cross 缺失；
- 候选盘与对照盘不同 cross 无法通过；
- 候选盘 star 缺失；
- 候选盘与对照盘不同 star 无法通过；
- 受照光瞳判定为 `PUPIL_RADIUS_HARD_FAIL`。

模拟回放中，`saturation` 注入使峰值达到65535并出现16个饱和像素，`exposure` 注入使峰值降至100，`drift` 注入使中心漂移25像素，`probe` 注入使调制度归零；对应停止条件均被触发。模拟帧的指标读数仅用于证明判定链工作，不用于与实测数值比较，也不构成上机结论。

另：仓库既有脚本导入形态守卫 `tests/ao_shaping/scripts/test_script_file_form_imports.py` 在当前工作树有1项失败，失败列表来自其他6个既有脚本，本车道新增脚本不在失败清单中；未修改这些无关脚本。

## 五、准入结论与剩余缺口

### 准入结论

- **离线回归与无设备入口：GO**。测试通过，入口在真实配置下诚实输出 `NO_GO`，在模拟设备下覆盖四类自动停止分支，默认不接触设备。
- **本轮上机采集：NO_GO**。候选模型产物缺失，实测受照光瞳判定硬失败，无法替代或放宽冻结三指标口径。本轮不执行任何设备采集。

### 剩余缺口

1. 补齐 GSNet 候选产物与目标到相位推理链，并验证相位盘在光瞳内门控、光瞳外保持零相位。
2. 解决受照光瞳半径口径（262像素与约235像素未决）并修正平面对称半边采样的拟合稳定性硬失败。
3. 补齐或重建真实迁移整形的源相位资产；现有2026-12-09旧盘与v4灰度盘不一致，不能复用。
4. 下一轮上机仍须按既有采集模块执行：先完成本批次平场、冻结分母与曝光复核，再以三重授权进入采集；采集结果由本入口的 `analyze` 复算冻结三指标并记录诊断量。

## 六、待同步登记条目

本车道未修改共享索引、`report/README.md`、溯源登记或其它模型文件。待主车道同步以下登记：

- 报告条目：`report/shape_trials/gsnet_hybrid_audit_20261222/README.md`，主题为 GSNet 混合相位监督审计与单模型上机入口离线验收。
- 汇总状态：离线回归通过；上机准入为 `NO_GO`，阻塞为候选盘缺失、受照光瞳判定硬失败；冻结三指标保持不变。
- 新增代码：`scripts/slm/gsnet_single_model_entry.py` 与 `tests/ao_shaping/scripts/test_gsnet_single_model_entry.py`；另在 `tests/ao_shaping/ml/gsnet/test_hybrid_phase.py` 追加5项回归。
