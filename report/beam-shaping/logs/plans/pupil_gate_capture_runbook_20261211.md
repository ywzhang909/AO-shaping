# 光瞳门控整形采集执行手册（2026-12-11）

<!-- provenance:start -->
> **性质**: 离线准备的单窗口设备执行手册；编写时未占用 SLM、CCD 或激光。
> **配套预注册**: [`pupil_gate_capture_prereg_20261211.md`](../../../../report/shape_trials/forward_baseline_20261210/pupil_gate_capture_prereg_20261211.md)（阈值只读，本手册不改写判据）
> **配套基线**: [`forward_baseline_20261210.md`](../../../../report/shape_trials/forward_baseline_20261210/forward_baseline_20261210.md) §6（Stage-3 诊断结论）
> **采集脚本**: [`scripts/slm/pupil_gate_capture_20261211.py`](../../../../scripts/slm/pupil_gate_capture_20261211.py)
> **绑定 Issue**: [#264 — [#221/#259/#234] 设备层路径：L2 模板失配设备调查 / 漂移重采 / 前向模型物理实验——待用户硬件放行](https://github.com/ywzhang909/AO-shaping/issues/264)
<!-- provenance:end -->

## 0. 目的与绑定

本手册把下一次 SLM 设备窗口拆成有序步骤，供操作者在硬件放行后按序执行，**代理不代为采集**。
采集目的：按预注册清单冻结的光瞳半径口径、增益口径与冻结划分，产出可用于留出打分的光瞳门控整形数据，
解决 Stage-3 诊断中「模型预测的整形结构与实测不匹配」的物理瓶颈（详见 `forward_baseline_20261210.md` §6）。

本手册绑定 GitHub issue **[#264](https://github.com/ywzhang909/AO-shaping/issues/264)**，
该 issue 汇集 #221/#259/#234 的设备层路径调查（L2 模板失配设备调查 / 漂移重采 / 前向模型物理实验），
本窗口的采集是其中「前向模型物理实验」与「漂移重采」的落地动作。

> ⚠️ SLM #1 当前物理缺席（`SLM_Ctrl_Open` 返回 −10002）。在硬件放行前，**所有步骤仅允许 `--dry-run` / 纯离线路径**；
> 任何 `--live` / `--execute` 调用都需在 issue #264 确认硬件已放行后才可执行。

## 1. 前置门禁（引用预注册 §1，阈值只读）

以下五条门禁来自预注册 §1，**原文引用，不改写**。任一未满足则不得进入采集步骤。

| # | 门禁 | 要求（原文） | 未满足时的动作（原文） |
|---|---|---|---|
| G1 | 光路标定六步与 `optical_path_record.json` | 每次实验会话必须重做并记录版本 | 缺失则暂停依赖净能量的判读 |
| G2 | 光瞳中心与半径当日重测 | 中心与半径在采集当日重新测量，偏差 > 2 px 则重测并重算 | 不沿用 2026-12-02 的重算候选值 |
| G3 | 同曝光暗场 ≥ 20 帧 | 每会话必采 | 无法获得则暂停净能量相关判读 |
| G4 | 参考质心漂移 ≤ 1.0 px | 预注册容限 | 超限则停止该段，重标定参考，不让模型吸收漂移 |
| G5 | 参考平场帧 | 每形状采集前后各 1 帧 | 缺失则该形状判不可判定 |

光瞳半径候选值（262 / 240 / 270 px）**只作为预注册的敏感性扫描点，不作为采集当日的实测值替代**。
采集当日以实测值为准，实测值与预注册值偏差 > 2 px 时，以实测值重算并记录差异。

## 2. 冻结项提醒（采集前写入 manifest，采集后不得回改）

以下冻结项来自预注册 §2，采集脚本在 `--dry-run` 阶段即写入 manifest，采集后不得回改：

- **光瞳半径口径**：硬边圆盘，中心取实测光瞳中心，主半径取实测值；敏感性扫描点 240 / 262 / 270 px 仅在采集后离线重算时使用，不参与采集参数选择。
- **增益口径**：统一采用强度归一化增益，主变体增益固定为 1.0（不引入可学习增益）；敏感性变体只允许预注册的固定值，**禁止用留出数据挑选增益**。
- **相位口径**：`phase_rad = A_rad * shape_mask`（0/1 硬边掩膜 × 幅度，最大 2.0 rad < 2π，不需包裹）。
- **冻结划分**：加载 `data/capture/multishape_20261210/split.json`（schema `split/1`），holdout 形状 `star / cross / annular` 照常采集但不进拟合/阈值/模板构建。

## 3. 预检清单（进入步骤 0 前逐项打勾）

```
□ GitHub issue #264 已确认硬件放行（SLM #1 在线，`SLM_Ctrl_Open` 不返回 −10002）
□ 工作树干净（或本手册与脚本所在路径无其他车道的暂存冲突）
□ 预注册清单 pupil_gate_capture_prereg_20261211.md 存在且未被修改
□ 冻结划分 data/capture/multishape_20261210/split.json 存在且 schema=split/1
□ 采集脚本 scripts/slm/pupil_gate_capture_20261211.py 已通过 --dry-run（见步骤 4 预检）
□ 术语检查：本手册及脚本不含「膝点」「平台」，使用「受照光瞳半径 / 能量下降边界」
□ 操作者已确认：本窗口全程不开 SLM 倾斜/离焦相位（纯掩膜相位口径）
```

## 4. 操作步骤（按序执行）

> 施工顺序依据 `next_experiment_plan_20261211.md` §2.7：§2.1 光瞳门控采集与 §2.2 光瞳几何复核同批；
> §2.3 前向模型设备层物理实验与 §2.6 Daheng H3 最小探针打包在同一窗口。

### 步骤 0 — 光路六步标定（G1）

**目的**：完成光路探测六步并生成当日 `optical_path_record.json`。

**命令**：

```bash
.\.venv\Scripts\python.exe scripts/slm/optical_path_diagnostic_capture.py \
    --out data/capture/pupil_gate_20261211/optical_path_diagnostic \
    --execute
```

**补充光路有效性验证**（可选但推荐，与六步标定互补）：

```bash
.\.venv\Scripts\python.exe scripts/slm/probe_optical_path_validity.py \
    --out-root data/capture/pupil_gate_20261211/optical_path_validity \
    --session pupil_gate_20261211 \
    --slm-number 1
```

**门禁 G1**：`optical_path_record.json` 必须存在且版本字段为当日新生成；缺失则暂停依赖净能量的判读。

**预期产物**：
- `data/capture/pupil_gate_20261211/optical_path_diagnostic/optical_path_record.json`
- `data/capture/pupil_gate_20261211/optical_path_validity/<session>/<UTC戳>/` 下的证据文件

**中止**：若六步标定任一步失败（光路不通、曝光越界、SLM 调制无效），停止本窗口，记录失败原因到 `optical_path_record.json`，不进入后续步骤。

### 步骤 1 — 同曝光暗场采集（G3）

**目的**：采集 ≥ 20 帧同曝光暗场，供净能量判读的基线扣除。

**命令**（分两次，每次采一批暗场；`--beam-blocked` 为操作者确认光束已遮挡的显式声明）：

```bash
.\.venv\Scripts\python.exe scripts/slm/capture_dark_flat_baselines.py \
    --out data/capture/pupil_gate_20261211/dark_baselines \
    --condition dark \
    --beam-blocked \
    --frames 20 \
    --exposure-ms <与采集曝光相同> \
    --execute
```

**门禁 G3**：暗场帧数 ≥ 20；无法获得则暂停净能量相关判读。

**预期产物**：
- `data/capture/pupil_gate_20261211/dark_baselines/` 下暗场帧与 manifest

**中止**：若暗场帧不足 20 帧（相机异常、触发失败），暂停后续净能量判读相关步骤，记录已采集帧数。

### 步骤 2 — 当日光瞳中心与半径重测（G2）

**目的**：采集当日重测受照光瞳中心与半径，与预注册候选值比对。

**命令**：

```bash
.\.venv\Scripts\python.exe scripts/slm/measure_illumination_pupil_blaze_20261209.py \
    --out data/capture/pupil_gate_20261211/pupil_remeasure \
    --slm-number 1 \
    --execute
```

**门禁 G2（原文）**：中心与半径在采集当日重新测量，偏差 > 2 px 则重测并重算；不沿用 2026-12-02 的重算候选值。

**判定**：将当日实测中心 (cx, cy) 与半径 R 与预注册候选值（262 px @ (1050, 712.5)）比对：
- 偏差 ≤ 2 px：采用当日实测值，记录确认。
- 偏差 > 2 px：记录差异，以实测值重算并记录差异，不静默沿用预注册值。

**预期产物**：
- `data/capture/pupil_gate_20261211/pupil_remeasure/` 下实测中心/半径与拟合结果

**中止**：若 blaze 扫描拟合失败（曲线不单调、半径为 0），重做扫描；连续两次失败则记录 `reliable=false`，暂停采集。

### 步骤 3 — 遮挡扫描复算 90 / 262 两条口径（与 §2.1 同批）

**目的**：用遮挡扫描裁定 90 px 与 262 px 两条受照光瞳口径的二义性（`next_experiment_plan_20261211.md` §2.2）。

**命令 A — 遮挡扫描光瞳半径（受照光瞳半径 / 能量下降边界口径）**：

```bash
.\.venv\Scripts\python.exe scripts/slm/hwverify_s2a_pupil_knee_20261209.py \
    --out data/capture/pupil_gate_20261211/occlude_scan_knee \
    --slm-number 1 \
    --exposure-ms <采集曝光>
```

**命令 B — 遮挡图案深度探针**（确认 checker 遮挡图案在 0 级窗口残留光，前置探针）：

```bash
.\.venv\Scripts\python.exe scripts/slm/probe_knife_block_depth.py \
    --out data/capture/pupil_gate_20261211/knife_block_depth \
    --slm-number 1 \
    --execute
```

**判定**：
- `probe_knife_block_depth.py` 的 `retained_fraction >= 0.5` 的图案**不能**用作刀口，曲线必然不单调（见脚本 docstring）。
- 两条口径（90 / 262）的复算结果写入采集 manifest 的 `radius_scan_points` 字段，供采集后离线重算使用。

**预期产物**：
- `data/capture/pupil_gate_20261211/occlude_scan_knee/` 下遮挡扫描结果
- `data/capture/pupil_gate_20261211/knife_block_depth/` 下遮挡深度探针结果

**中止**：若 `retained_fraction` 无法测量（平坦帧缺失），先补采同曝光平坦帧，否则不进入采集。

### 步骤 4 — 光瞳门控采集（§2.1，主任务）

**目的**：按预注册冻结的半径口径、增益口径与冻结划分，采集光瞳门控整形数据。

**步骤 4a — 离线预检（不占设备，必须先跑）**：

```bash
.\.venv\Scripts\python.exe scripts/slm/pupil_gate_capture_20261211.py \
    --out data/capture/pupil_gate_20261211/capture \
    --dry-run
```

预检通过条件：退出码 0，manifest 写入成功，所有门禁 G1–G5 通过，冻结划分加载成功，半径扫描点 240 / 262 / 270 px 写入 manifest。
**预检失败则退出码非零，不得进入步骤 4b。**

**步骤 4b — 实际采集（仅在硬件放行、步骤 0–3 全部通过后执行）**：

```bash
.\.venv\Scripts\python.exe scripts/slm/pupil_gate_capture_20261211.py \
    --out data/capture/pupil_gate_20261211/capture \
    --live \
    --slm-number 1 \
    --cam-id <相机编号> \
    --exposure-ms <采集曝光>
```

**门禁**：步骤 4b 执行前，脚本会重新校验 G1–G5；任一未满足则拒绝采集并非零退出。

**脚本冻结参数**（采集前写入 manifest，采集后不得回改）：
- 主变体增益固定 1.0
- 半径敏感性扫描点：240 / 262 / 270 px（仅采集后离线重算用）
- 冻结划分：`data/capture/multishape_20261210/split.json`
- 每形状采集前后各 1 帧参考平场
- 同曝光暗场 ≥ 20 帧（步骤 1 已采，脚本校验帧数）

**预期产物**：
- `data/capture/pupil_gate_20261211/capture/manifest.json`（冻结参数、门禁状态、划分、半径扫描点）
- `data/capture/pupil_gate_20261211/capture/` 下相位帧、参考平场帧、暗场帧
- `data/capture/pupil_gate_20261211/capture/device_release.json`（设备释放记录）

**中止规则**（引用预注册 §6）：
- USB −10002：不循环重试，按 `run_success` 记 `no_success`；零轮运行（rounds==0）不记成功。
- 参考漂移超容限、饱和、窗口无效或零级/+1 窗交叠导致 `available=false`：该段判不可判定，不进入采纳。
- 光瞳中心/半径当日实测与预注册值偏差 > 2 px：记录差异，以实测值重算，不静默沿用预注册值。
- 采纳状态遵循 `proposal → model_pass → device_pass → accepted`；拒绝候选不得成为最终状态，每次采纳须有独立 CCD 证据。

### 步骤 5 — 正交探针 §2.3（前向模型设备层物理实验，#264）

**目的**：在前向模型设备层做物理实验，正交于光瞳门控采集，验证模型-实测的物理层差异。

**命令**：

```bash
.\.venv\Scripts\python.exe scripts/slm/probe_optical_path_validity.py \
    --out-root data/capture/pupil_gate_20261211/orthogonal_probe \
    --session ortho_20261211 \
    --slm-number 1 \
    --cam-id <相机编号>
```

**预期产物**：
- `data/capture/pupil_gate_20261211/orthogonal_probe/<session>/<UTC戳>/` 下光通量、离焦扫描证据

**中止**：若 `min-throughput-ratio` 低于参考基线，记录 `low_snr` 或 `no_response`，不判该段成功。

### 步骤 6 — §2.6 Daheng H3 最小探针

**目的**：用最小探针覆盖 Daheng 首帧 5 s 超时（H3）在当前窗口下是否仍存在，正交于主采集。

**命令 A — 首帧超时取证（离线，不占设备）**：

```bash
.\.venv\Scripts\python.exe scripts/slm/daheng_first_frame_timeout_evidence_20261208.py \
    --json data/capture/pupil_gate_20261211/daheng_h3/first_frame_timeout.json
```

**命令 B — 触发态因果实验（需设备，最小探针）**：

```bash
.\.venv\Scripts\python.exe scripts/slm/daheng_trigger_causality_20261208.py \
    --out data/capture/pupil_gate_20261211/daheng_h3/trigger_causality
```

**预期产物**：
- `data/capture/pupil_gate_20261211/daheng_h3/first_frame_timeout.json`
- `data/capture/pupil_gate_20261211/daheng_h3/trigger_causality/` 下 S0/A/B/C/D/R 证据

**中止**：若触发态因果实验 D 步（单触发等待窗口）超时，记录证据，不判该段成功，不阻塞主采集（H3 为正交覆盖）。

### 步骤 7 — 采集后离线重算（只读，不占设备）

**目的**：用冻结口径对采集数据做离线重算，输出留出打分。

**命令**：

```bash
.\.venv\Scripts\python.exe scripts/slm/eval_forward_prediction_baseline_20261210.py \
    --output data/capture/pupil_gate_20261211/capture/eval \
    --analyze-only
```

> ⚠️ 预注册 §5 步骤 4 原文写 `--capture-dir`；本脚本实际 CLI 选项为 `--output`（已用 `--help` 核对），
> 故此处以可执行选项为准。预注册为冻结文件，不改写。

**预期产物**：`eval_forward_prediction_baseline_20261210.py` 输出目录下的聚合结果与 per-sample 记录。

**中止**：若 `analyze-only` 报错（manifest 字段缺失、帧数不匹配），检查步骤 4 的 manifest 是否完整，不静默跳过。

### 步骤 8 — 溯源与术语门禁

**命令**：

```bash
.\.venv\Scripts\python.exe scripts/sync_report_provenance.py --check
.\.venv\Scripts\python.exe scripts/_common/term_unify_20261016.py --check
```

**判定**：两条 `--check` 退出码均为 0。任一非零则修正后重跑，不静默跳过。

## 5. 不得执行清单（Do-not list）

1. **不得**在 SLM #1 物理缺席（−10002）时调用任何 `--live` / `--execute` 参数打开 SLM、CCD 或激光。
2. **不得**修改预注册清单 `pupil_gate_capture_prereg_20261211.md` 中的任何阈值或判据。
3. **不得**用留出数据挑选增益；主变体增益固定 1.0，敏感性变体只允许预注册的固定值。
4. **不得**在采集后回改 manifest 中的冻结参数（半径口径、增益口径、相位口径、划分）。
5. **不得**将半径扫描点 240 / 262 / 270 px 用作采集当日的实测值替代；当日以实测值为准。
6. **不得**在参考质心漂移 > 1.0 px 时继续采集；超限则停止该段，重标定参考。
7. **不得**在暗场帧 < 20 时继续依赖净能量的判读。
8. **不得**在 USB −10002 时循环重试 `SLM_Ctrl_Open`；只做一次物理层枚举判定。
9. **不得**在本手册或脚本中使用「膝点」「平台」字样；统一使用「受照光瞳半径 / 能量下降边界」。
10. **不得**在未获 lead 确认前对工作树执行 `git add` / `git commit` / `git stash`；本窗口交付物以未跟踪文件形式落盘，由 lead 用 `git commit --only -m "msg" -- <paths>` 提交。
11. **不得**触碰或回退工作树中其他车道的未提交文件（`forward_baseline_20261210.md`、`pupil_gate_capture_prereg_20261211.md` 等）。

## 6. 预期产物路径总表

| 步骤 | 产物目录 | 关键文件 |
|---|---|---|
| 0 | `data/capture/pupil_gate_20261211/optical_path_diagnostic/` | `optical_path_record.json` |
| 0 | `data/capture/pupil_gate_20261211/optical_path_validity/<session>/<UTC戳>/` | 光路有效性证据 |
| 1 | `data/capture/pupil_gate_20261211/dark_baselines/` | 暗场帧 + manifest |
| 2 | `data/capture/pupil_gate_20261211/pupil_remeasure/` | 当日光瞳中心/半径实测 |
| 3 | `data/capture/pupil_gate_20261211/occlude_scan_knee/` | 遮挡扫描结果 |
| 3 | `data/capture/pupil_gate_20261211/knife_block_depth/` | 遮挡深度探针 |
| 4 | `data/capture/pupil_gate_20261211/capture/` | `manifest.json`、相位帧、参考平场、暗场、`device_release.json` |
| 5 | `data/capture/pupil_gate_20261211/orthogonal_probe/<session>/<UTC戳>/` | 光通量/离焦扫描证据 |
| 6 | `data/capture/pupil_gate_20261211/daheng_h3/` | `first_frame_timeout.json`、`trigger_causality/` |
| 7 | `eval_forward_prediction_baseline_20261210.py` 输出目录 | 聚合结果、per-sample 记录 |
| 8 | — | 溯源 `--check` 与术语 `--check` 退出码均为 0 |
