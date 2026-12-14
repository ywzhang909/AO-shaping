# 双权重闭环离线验证报告（S0→S4 回灌，2026-12-14）

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **数据/关联脚本**: [`scripts/slm/dual_weight_loop_20261214.py`](../../../scripts/slm/dual_weight_loop_20261214.py)
> **数据/关联脚本**: [`tests/ao_shaping/scripts/test_dual_weight_loop_20261214.py`](../../../tests/ao_shaping/scripts/test_dual_weight_loop_20261214.py)
> **数据/关联脚本**: [`tests/ao_shaping/algorithm/signal_processing/test_dual_weight_offline_sim.py`](../../../tests/ao_shaping/algorithm/signal_processing/test_dual_weight_offline_sim.py)
> **运行环境**: 离线；未打开或占用 SLM/CCD/激光；回放帧取自 data/debug/slm_transfer/20261026_094555/capture 的 validation 分割存储帧
> **说明**: 双权重闭环 S0→S4 离线回灌；数据流与门禁达成，但 §4.2 判据阈值未冻结（存档缺相对 L1），故未给出 verdict。
<!-- provenance:end -->

## 摘要

在纯离线条件下（不占设备、不 `--mode live`、不 `--publish-latest`、不 commit/push）跑通了双权重交替闭环 S0→S4：
A 权 `DifferentiableUniformityOptimizer` 优化相位 → S2 以存量 capture 的 validation 分割实测帧做回灌替换台架采集 → B 权 `PhysicalForwardFit` 重拟合 → S4 判定。
数据流完整，`status=complete`，`device_touched=false`。

**判定结论：证据不足，两项判据均未机械达标，不能上机。**
- S4 脚本本身不写 verdict（`report.json` 无 `verdict` 键，`S4_verdict` 只落盘数值与警示）；
- §4.2 已冻结判据中，「B 前向保真相对 L1 ≤ 目标」的目标值依赖 `forward_baseline_20261210` 存档冻结，而该存档**没有相对 L1 度量**（只有 nrmse≈0.98、pearson≈0.48–0.53），无法按预定口径冻结阈值；
- A 模型窗内 CV（0.221）与回放帧实测窗内 CV（1.142）相差约 5 倍，属保真度警示；B 留出 12 行 Pearson 中位数 0.849、相对 L2 中位数 0.532，高于历史 transfer 基线，但 B 判据的冻结阈值同样缺失。

## 1. 测试证据

| 测试 | 命令 | 退出码 | 汇总 |
|---|---|---|---|
| 编排脚本单测 | `.venv\Scripts\python.exe -m pytest tests/ao_shaping/scripts/test_dual_weight_loop_20261214.py -q` | 0 | `12 passed` |
| 离线闭环仿真单测 | `.venv\Scripts\python.exe -m pytest tests/ao_shaping/algorithm/signal_processing/test_dual_weight_offline_sim.py -q` | 0 | `5 passed` |
| B 权（fit 相关）单测 | `.venv\Scripts\python.exe -m pytest tests/ao_shaping/tools/slm/transfer/test_fit_checkpoint_write.py tests/ao_shaping/tools/slm/transfer/test_fit_f02_f04.py tests/ao_shaping/tools/slm/transfer/test_fit_flat_origin.py tests/ao_shaping/tools/slm/transfer/test_lowfreq_phase_dof.py tests/ao_shaping/scripts/test_refit_transfer_forward.py -q` | 0 | `52 passed` |
| A 权（目标相位反演基准）单测 | `.venv\Scripts\python.exe -m pytest tests/ao_shaping/scripts/test_offline_sota_bench_20261210.py -q` | 1 | `7 passed, 1 failed` |

### A 权单测 1 例失败的定位（既有环境问题，非本轮改动）

失败用例：`test_minimal_bench_runs_end_to_end`，错误 `ValueError: 面板→网格往返不严格相等（最大偏差 7.55715）`，位于 `scripts/slm/offline_sota_bench_20261210.py:135` 的 `panel_to_grid` 严格往返校验。

根因（已复核）：bench 面板按 **384 控制网格**平铺生成（`pitch=5`，`rows=240`），但该测试的 checkpoint 走 `data/slm_models/22030108/latest/frozen_parameters.json`（**占位符目录**，未按真实序列号展开），其 `grid_size=240`。在 gs=240 网格下往返偏差 `cross_transfer_phase_rad.npy` = 7.5571（与报错 7.55715 一致）；在 gs=384 网格下全部面板偏差 = 0.0000。即**失败由开发期占位 checkpoint 与 bench 产物的网格口径不一致造成**，`to_panel`/`panel_to_grid` 本身在正确 grid_size 下是严格逆。该测试 7/8 通过，其余 3 项纯函数用例（注册表、往返、TV 近端）全部通过。

§7 A 权命令行参数核实：`scripts/slm/target_phase_inversion_20261210.py` argparse 含 `--holdout`（默认 cross）、`--device`（默认 cuda）、`--fit-steps`（默认 240）、`--invert-steps`（默认 260）、`--fewshot-shapes`——§7 的 `--device cpu --invert-steps 260 --fit-steps 240` 与 argparse 定义一致。该脚本还依赖 `RUN_DIR/capture_manifest.json`、knee、phases 等既有产物（均已存在），但 checkpoint 指向占位目录，`--device cpu` 可跑但 bench 网格口径不匹配，故其单测失败为本轮不做端到端复核的原因，实际参数以本表为准。

§7 B 权命令行核实：`fit.py` argparse 定义 `--dataset`/`--checkpoint` 为必填、`--out` 必填、`--span` 默认 160；§7 的 B 命令缺 `--dataset`，且 `--checkpoint <latest>`/`--span <span>` 未给具体值，属待核实项，实际以脚本内 `fit.main()` 注入的 sys.argv 为准（见 §3 S3）。

> 说明：本机定向 pytest 输出偶发夹带 `Windows fatal exception: code 0xc0000139` 的进程退出期 faulthandler 转储（`_cublas_preload`），判定只看 pytest 汇总行与退出码，不影响上述结论。

## 2. S0→S4 完整离线回灌

命令（未加 `--dry-run`，未加 `--publish-latest`，未配置 `--serial`）：

```bash
.venv\Scripts\python.exe scripts/slm/dual_weight_loop_20261214.py --mode offline --dataset data/debug/slm_transfer/20261026_094555/capture --checkpoint data/debug/slm_transfer/20261026_094555/fit --out data/debug/dual_weight_loop_full_20261214
```

输出：`data/debug/dual_weight_loop_full_20261214/`（与 dry-run 证据 `data/debug/dual_weight_loop_20261214/` 分开，dry-run 目录原样保留）。`report.json` 顶层：`schema=ao_shaping.dual_weight_loop/1`、`status=complete`、`device_touched=false`。

### S0 预检

`dataset_ok=true`、`checkpoint_ok=true`；`g1_evidence=absent`、`g1_released=null`；`g2_configured=false`（`pupil_gate: {radius_px: null, center_x: null, center_y: null}`）；`live_allowed=false`，`live_blockers=["G2: 需 --pupil-radius-px / --pupil-center-x / --pupil-center-y", "G1: 设备未确认释放 (SLM_Ctrl_Open 可能返回 -10002)"]`。

### S1 A 优化

`a_cv_model=0.221288`，`n_steps=3`，`converged=false`（未达收敛门限），相位 sha256 `c9e283ef…8ad5`。

### S2 回放

- `replay_dir=data\debug\dual_weight_loop_full_20261214\replay_capture`，`replayed_rows=12`（validation 分割），`files_written=34`（10 calibration + 12 train + 12 validation 全量落盘，沿用 `Recorder` 格式）；
- 锚定回填 2 步：`anchor_file=sample_0012.npz`，`measured_peak_counts_per_ms=13.51`；
- `provenance: {schema, mode="replay-offline", device_touched=false, source_dataset, source_checkpoint, split="validation", replayed_rows=12, total_rows=34, files=sha256…}`。

### S3 B 重拟合

`final_loss=0.327122`，`frozen_written=true`（`fit_b_refit/frozen_parameters.json`，sha256 `481b5153…74f0`），`published_latest=null`（未发布，`data/slm_models` 的 latest 未触碰）。`result.json`：`iteration=8`、`loss=0.32712`。

### S4 判定

```json
{
  "a_cv_model": 0.22128843781979754,
  "a_cv_model_reeval": 0.22128843781979754,
  "a_measured_cv": 1.1422406947372368,
  "a_measured_source": "sample_0012.npz",
  "cross_phase_caveat": "回放帧来自源数据集 validation 分割的**源相位**存储帧, 不是 A 相位本身; A 模型 CV 与回放帧 CV 是不同相位上的对照, 属机制验证而非相位匹配保真度",
  "b_refit": {
    "n_held_out": 12,
    "pearson_median": 0.8487938608616008,
    "pearson_min": 0.6660986273890342,
    "relative_l2_median": 0.5315829402360439
  },
  "device_touched": false
}
```

`report.json` **无 `verdict` 键**：脚本把数值与警示落盘，但不输出通过/未通过判定。据此如实报告：**未编造 verdict**，判据逐项对照见 §5。

## 3. 数据独立性核实（B 重拟合是否用到 validation 12 行）

**结论：未泄漏。B 重拟合的训练目标与差分监督都不含 validation 12 行，留出指标独立、不偏乐观。**

证据（代码路径 `src/ao_shaping/tools/slm/transfer/fit.py`）：

1. `load_dataset`（L134–L228）在 `train_all=False` 时，训练掩模严格等于 `split=="train"` 的行（L224–L228，`raise ValueError("independent training and validation phases required")`）；本脚本以默认 `train_all=False` 调用（不传 `--train-all`），且回灌 manifest 的分割为 `{calibration: 10, train: 12, validation: 12}`（实测复核）。
2. 差分监督 `build_differential_supervision`（L269 起）：「`When ``train`` is given, only pairs whose members are both training rows contribute, so a held-out validation member can never leak into the differentiable training objective.`」（L271–L277，L293–L294 落实排除）。
3. 损失函数 `fit_loss`（L582 起）只对训练掩模计算：`p = prediction[model.train_mask]`、`target = model.images[model.train_mask]`（L605–L606），而 `model.train_mask` 来自 `comps.train`（L802），即 `load_dataset` 的训练掩模。
4. S4 的留出评估用 `_fit.load_dataset(..., train_all=False)` 重建模型后取 `held_out = ~train`（`scripts/slm/dual_weight_loop_20261214.py` L536–L546），`n_held_out=12` 正是 validation 12 行。

训练迭代 8 步、早停（`--patience 8`）只看训练损失（`best_loss` 遍历 loss history，L823–L860），未以 validation 做选模。因此 `pearson_median=0.849`、`relative_l2_median=0.532` 是真实留出指标。

> 提醒：这 12 行 validation 同时是 S2 回放的帧来源（回放复用其存储帧），因此指标揭示的是「B 重拟合对这批历史帧的预测能力」，并非对 A 新相位的实测验证——这正是 `cross_phase_caveat` 的含义，A 相位本身从未上机。

## 4. 设计口径符合性

- 复用 `DifferentiableUniformityOptimizer`（A）、`PhysicalForwardFit`+`save_latest_model` 语义（B）、`Recorder` 格式（S2 落盘 `manifest.json`）。
- **注意一处记录口径偏差**：`Recorder` 写的是 `manifest.json`（实测复核）而非设计讨论中出现的 `capture_manifest.json`；本报告以实际文件名为准。
- 光瞳门控半径/中心（`--pupil-radius-px`/`--pupil-center-x`/`--pupil-center-y`）为脚本配置参数，本轮未配置 → G2 未达 → `--mode live` 在 S0 被拒绝（自带拒绝逻辑，非人工约束）。
- 未使用 `--publish-latest`；`data/slm_models` 的 latest 未被改写（`published_latest=null`）。
- 无 `data/**/pupil_gate_capture_20261211*` 与 `data/**/forward_baseline*` 回放帧可作为历史回灌源时，使用 `data/debug/slm_transfer/20261026_094555/capture` 的 storage 帧替代（与 freeze 前向同源，`physical` 网格 128，fft 1024，pixel 3，`ramp_matrix`），并在 `replay_provenance.json` 中如实标注 `mode=replay-offline`、`device_touched=false`（该文件位于回放目录，逐文件 sha256/hardlink 溯源）。

## 5. §4.2 已冻结判据逐项对照

| §4.2 判据 | 阈值冻结状态 | 本轮数值 | 对照结论 |
|---|---|---|---|
| B 前向保真 `forward_fidelity(pred, meas)` 相对 L1 ≤ 目标 | **未冻结**：设计文件指明「参考 `forward_baseline_20261210` 存档相对 L1 量级；具体数值待采集前从该报告冻结」。实测该存档（bench_verify/pilot/stage3 的 summary.json）**不含相对 L1**，只有 nrmse（0.976–0.987）与 pearson（0.42–0.60） | B 留出 12 行 Pearson 中位数 0.849（min 0.666）、相对 L2 中位数 0.532 | **证据不足**（阈值无冻结对象）。Pearson 0.849 高于历史 transfer 基线（0.42–0.60 量级），方向正面，但口径不同（留出行为此数据集内） |
| A 均匀度收敛 `policy_cv` 单调下降且 ≤ 目标 CV | **目标 CV 未冻结**（设计未给具体数值） | A 模型窗内 CV 0.221（3 步，未收敛 `converged=false`） | **未达标**（未收敛）；且与实测 CV 差距大（见下） |
| 闭环单调性（相邻轮 policy_cv 不反弹 > 阈值） | 阈值未冻结 | 本轮仅单轮，无相邻轮 | **证据不足**（无多轮数据） |
| 回灌数据有效（B 重拟合后留出集 L1 不升） | 依赖「拟合前」对比，本轮无拟合前留出基线 | B 留出相对 L2 中位数 0.532 | **证据不足**（无拟合前对照；拟合内 loss 0.327→0.327 平稳） |
| （附）A 模型 vs 实测保真 | 设计 §4.2 未列此判据，但为 A 有效性的前提 | 模型 CV 0.221 vs 回放帧实测 CV 1.142 | **保真度警示**：约 5 倍差距，符合本台「物理模型偏乐观」的既有结论；且属不同相位对照（`cross_phase_caveat`） |

**总判定：证据不足，不能判通过；也未机械判失败（阈值未冻结）。** 数据流与脚本门禁正确达成，但 S4 需要量化判定时，两个缺口是：(1) §4.2 的相对 L1 阈值无冻结依据（存档缺该度量）；(2) 多轮闭环数据（单调性、拟合前后对比）本离线回合不产生。要得到可判定 verdict，需先补冻阈值或改用存档中存在的度量（如 pearson/nrmse）重定义判据——此属设计口径修改，须经 lead，本报告不改。

## 6. 是否能上机

**不能。**
- G1 未放行：`g1_evidence=absent`，历史 `SLM_Ctrl_Open` 返回 `-10002`，无 `optical_path_record`；
- G2 未配置：光瞳半径/中心三参未设；
- `--mode live` 在 S0 即被脚本拒绝（`live_allowed=false`）。

## 7. 纪律与产物清单

离线、未占设备、未 `--mode live`、未 `--publish-latest`、未 push、未 commit；本轮新增/修改文件仅：

| 文件 | 状态 |
|---|---|
| `report/shape_trials/dual_weight_loop_offline_20261214/dual_weight_loop_offline_20261214.md` | 新增（本报告） |
| `scripts/_common/provenance.py` | 登记本报告条目 |

保留不改：`data/debug/dual_weight_loop_20261214/`（dry-run 证据）、`data/debug/dual_weight_loop_full_20261214/`（本轮完整运行产物）、`data/slm_models/22030108/latest` 与 `data/slm_models/22030090/latest`（未触碰）。

复现命令见 §1 表与 §2 命令；`fit.py`/`target_phase_inversion_20261210.py` 的 CLI 参数对照见 §1。
