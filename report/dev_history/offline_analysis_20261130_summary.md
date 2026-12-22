# 离线复核四项结论与下一实验条件（2026-11-30）

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **运行环境**: 离线
<!-- provenance:end -->

**会话**：`D:\Projects\TIFO\AO-shaping`（本地提交，未 push）
**性质**：纯离线只读复算与分析。**未申请 `DeviceLock`，未占用 SLM / CCD / 激光，未下发任何相位。**
**范围**：P0-1 效率窗口复算、P0-2 C0 配对 MDE 门禁、A2（A3 增益标定离线实现）、A5（A7 响应比标定首版）。
**数字来源**：全部由落盘 JSON 复核后写入（`window_table.json` / `c0_paired_baseline.json` / `gain_calibration.json` / `response_ratio.json`）。

---

## 0. 裁定（一句话）

| 任务 | 裁定 | 一句话 |
|---|---|---|
| P0-1 | **负结果成立** | 现用窗口不干净（重叠 27.2%），`eta_s` 全为负（−0.183…−0.1025），不能作效率证据；`eta_d_area_cap` 0.3845–0.4576 可用但需换干净窗。 |
| P0-2 | **未达门禁** | 单窗 ABBA 只给出 `CV` 差 0.06226，`margin` 0.18136、`headroom` −0.15508 → MDE 门禁拒绝；`N_req` = 9（忽略漂移）/ 48（含漂移）。 |
| A2（A3） | **模型增益不可信** | 兑现率 `measured_gain/predicted_gain` 均值 −0.0829、sd 0.2107，6 轮中 5 轮符号相反、5 轮 95% CI 跨 0；正确门禁下「连续 5 轮拒绝」不会触发。 |
| A5（A7） | **归档数据不可标定** | 首版 `response_ratio` 三档均值 16.81 / 6.08 / 2.25 随幅度反比（比值 0.1341），实测差分与幅度无关 → 归档 ladder 不是相位响应，不能判 B-1。 |

四项共同指向同一件事：**离线能做的口径与门禁已经钉死，剩下的判别力必须在实验里用新采集换取。**

---

## 1. 四项结论（裁定 / 量化证据 / 可执行下一步）

### 1.1 P0-1 效率窗口复算

- **裁定**：窗口几何可复现（两次独立复算 `max_abs_diff = 0.0`、`fields_mismatched = 0`），但当前窗不满足「干净」条件，`eta_s` 全为负，不可作效率证据。
- **量化证据**（`window_table.json`）：
  - 窗口：`r0_px = 48.0`、`r1_px = 60.0`、`side_px = 61.2`、`separation_px = 59.1`、`overlap_frac_of_r1_window = 0.27178`、`clean_cap_multiplier = 0.72822`、`clean = false`。
  - 两次会话 `20261123_050735Z` / `20261127_effmatch_unified_0p04` 的 `eta_s` 分别为 −0.183…−0.1025、−0.1681…−0.1275；`eta_d_area_cap` 分别为 0.3861–0.4026、0.3845–0.4576。
  - 判读：`verdict = undeterminable`；`gates_fired` 含 `energy_out_of_range`、`group_sd`（`20261123` 另有 `drift_rounds`）。
  - 份额：`zero_order_g0_over_f0 = 0.54611`、`plus1_over_f0_mean = 0.54207`、`flat_box_over_f0 = 0.97274`——零级与 +1 级几乎等强，窗口落在两者重叠区。
- **可执行下一步**：换不受 ±1/0 级重叠污染的窗口（或把 `clean` 判据作为硬门禁，`clean = false` 时只报 `eta_d_area_cap` 并显式标注「非效率」）。

### 1.2 P0-2 C0 配对 MDE 门禁

- **裁定**：已按固定基线版配对框架跑出首窗真值；`margin = 0` 可接受，但正确 MDE 门禁拒绝，当前数据不足以宣称候选优于基线。
- **量化证据**（`c0_paired_baseline.json`，序列 `A→B→B→A`，`exposure_ms_effective = 0.12`，`frames_per_arm = 2`，`saturated_any = false`）：
  - `cv_by_stage = [1.89702, 1.86212, 1.84337, 1.93300]`；`baseline = 1.91501`、`candidate = 1.85275`。
  - `effect = 0.06226`、`drift = 0.03598`、`margin_gate = 0.18136`、`margin_cost = 0.21734`、`effect_over_cost = 0.28647`、`headroom = −0.15508`。
  - `accepted_repro_margin0 = true`、`accepted_gate = false`；`sigma_used = 0.0458`（calibrated floor）；`n_req_ignore_drift = 9`、`n_req_with_drift = 48`。
- **可执行下一步**：要拿到判据级分辨力，需把每个变体帧数提到 `N ≥ 9`（忽略漂移）或 `N ≥ 48`（含漂移），或在 `0.12 ms` 基础上加长曝光压 `σ_frame`（须复查饱和）。

### 1.3 A2（A3 增益标定离线实现）

- **裁定**：模型自称的每轮增益与实测兑现无一致关系，甚至在多数轮反号；「模型说变好」不能作为晋级依据，且现有「连续 5 轮拒绝」的停止记录在正确门禁下不会出现。
- **量化证据**（`gain_calibration.json`，incumbent 口径 r02–r07）：
  - `ratio_mean = −0.08290`、`ratio_sd = 0.21070`、`n_rounds = 6`、`n_sign_opposite = 5`、`n_ci_crosses_zero = 5`。
  - `sigma_gain = 0.06480`，`sigma_source = data/debug/slm_transfer/ab_session_20261124/capture`，**借用异会话噪声底**（本会话每相位仅 1 帧，组内 sd 无自由度），正文已声明。
  - 门禁重放（`gate_replay`）：`N1` 全 7 轮 `undeterminable`、`n_accept = 0`、`n_reject = 0`、`stopped = false`；`N3` / `N5` / `N9` 均为 1 `accept` + 1 `reject`，其余 `undeterminable`。`undeterminable` **不计入连续拒绝**。
- **可执行下一步**：同一会话内采每相位多帧以得到内部 `σ_gain`（不再借用）；门禁记录改按 `undeterminable` 与 `reject` 分列，停止条件只数 `reject`。

### 1.4 A5（A7 响应比标定首版）

- **裁定**：`response_ratio` 的估计量已定住并实现，但归档 ladder 无法标定它；本报告**不据此判定光路合格**。
- **量化证据**（`response_ratio.json`，42 行 = 3 档 × 2 pass × Z5–Z11）：
  - 估计量：两参数最小二乘 `m ≈ α·c + β·p`（`m` = 实测 `+amp − (−amp)` 差分，`p` = 模型同差分，`c` = 两帧均值），`response_ratio = β`；`σ = max(σ_stat, σ_resid)`。
  - 三档均值 `β` = **16.8104 / 6.0765 / 2.2547**（amp 0.02 / 0.05 / 0.10），`ratio_largest_over_smallest = 0.1341`，`β·amp` = 0.3362 / 0.3038 / 0.2255（纯增益应恒定）。
  - 同期实测差分 RMS = 12.17 / 10.56 / 9.11 counts/ms（几乎与幅度无关），模型差分 RMS = 0.384 / 0.960 / 1.917（随幅度线性），帧噪声 ≈ 1.7 counts/ms。
  - 逐模式方向相关 amp0.05 中位数 0.506（Z5 0.407 / Z6 0.209 / Z7 0.625 / Z8 0.539 / Z9 0.506 / Z10 0.472 / Z11 0.758），与既有 `direction_diagnosis_20261112` 的 M1_fit（0.496）一致——提取口径无系统偏差。
  - `n_within_criterion`（B-1 区间 0.8–1.25）：amp0.02 0/14、amp0.05 0/14、amp0.10 1/14。
- **可执行下一步**：按 §3 的 B-1 规格重新采集（`±` 紧邻交替 ABBA × 6 重复 × 5 帧），届时只改 `--amps` / ladder 路径，估计量不变。

---

## 2. 改进两栏（算法 / 实验流程）

> 每栏给：裁定 · 量化证据 · 可执行下一步。

| 任务 | 算法改进 | 实验流程改进 |
|---|---|---|
| **P0-1** | **裁定**：效率口径需把「窗口干净度」升级为硬门禁。<br>**证据**：`overlap_frac_of_r1_window = 0.27178`、`clean = false`、`eta_s` 全负（−0.183…−0.1025），而 `eta_d_area_cap` 稳定 0.3845–0.4576。<br>**下一步**：`clean = false` 时只输出 `eta_d_area_cap` 并禁用 `eta_s`。 | **裁定**：采集需记录并固定窗口相对 ±1/0 级的位置。<br>**证据**：`zero_order_g0_over_f0 = 0.546`、`plus1_over_f0_mean = 0.542`、`flat_box_over_f0 = 0.973`，零级与 +1 级等强、窗口落在重叠区。<br>**下一步**：换干净窗（无 ±1/0 重叠）重采，或改用 `eta_d_area_cap` 作为主口径。 |
| **P0-2** | **裁定**：`margin = 0` 的「可接受」与 MDE 门禁必须分开记录，避免把弱证据当结论。<br>**证据**：`effect = 0.06226`、`margin_gate = 0.18136`、`headroom = −0.15508`、`effect_over_cost = 0.28647`；`accepted_repro_margin0 = true` 但 `accepted_gate = false`。<br>**下一步**：报告同时给出 `N_req`（9 / 48），禁止以 `margin = 0` 单条下结论。 | **裁定**：单窗 2 帧/变体不足以达判据级。<br>**证据**：`frames_per_arm = 2`、`sigma_used = 0.0458`、`n_req_with_drift = 48`。<br>**下一步**：每个变体帧数提至 ≥9（忽略漂移）或 ≥48（含漂移），或加长曝光压噪声（复查饱和）。 |
| **A2（A3）** | **裁定**：`predicted_gain` 只作标定输入，不参与接受/停止；门禁只数 `reject`，`undeterminable` 不计。<br>**证据**：`ratio_mean = −0.08290`、5/6 反号、5/6 CI 跨 0；`N1` 全 `undeterminable`（`stopped = false`），`N3/N5/N9` 各 1 accept + 1 reject。<br>**下一步**：停止条件与晋级依据改用实测 CI，并单列「模型增益未兑现」标记。 | **裁定**：需要同会话噪声底与每相位多帧。<br>**证据**：`sigma_gain = 0.0648` 只能借用异会话 `pooled_sd = 0.0458`；本会话每相位 1 帧。<br>**下一步**：每相位 ≥5 帧，取组内 sd 得到内部 `σ_gain`。 |
| **A5（A7）** | **裁定**：`response_ratio` 必须带公共模项（`α·c`），且用「β 是否随幅度恒定」作自检。<br>**证据**：三档 `β` 16.81/6.08/2.25（比值 0.1341），`β·amp` 0.336/0.304/0.226；实测差分 RMS 9–12 与幅度无关，模型差分 0.38→1.92 随幅度线性、帧噪声 ≈1.7。<br>**下一步**：新数据上先看 `β·amp` 是否恒定，再解读比值；`n = 16384` 使逐像素 CI 只是随机下界，须同时报跨模式 sd。 | **裁定**：`±` 两相位必须紧邻交替，每相位多帧，ABBA 重复。<br>**证据**：归档为「3 帧 × 2 pass、非 ABBA」，实测差分被幅度无关项主导（RMS 9–12），方向相关仅 0.09–0.76（Z6 退化）。<br>**下一步**：按 §3 B-1 规格采集；先验方向 `corr ≥ 0.5` 再谈比值。 |

---

## 3. 下一实验条件清单（需书面许可后执行）

> 本节是「具备立即实验条件」的判据。全部为离线可核实项 + 实验时记录项；**设备连通性检查在获得许可后按 `../../docs/dev/hardware_discipline.md` 执行**。

### 3.1 B-1 单模响应标定（A5/A7 的实验闭环）

| 项 | 要求 | 依据 |
|---|---|---|
| 物理预测模型 | `data/debug/slm_transfer/defocus_forward_20261107_focus_r2_fit/forward_fit.json` 的 `models.M1_defocus`（`ramp_matrix` 同文件） | `response_ratio.json.config` |
| 相位约定 | `phase_sign = −1.0`、`phase_sign_scope = "command"`，crop 128×128 以 `origin` 为中心 | `direction_model_variants_20261112.py` |
| 模式 | Z5–Z11 共 7 个 | `response_ratio.json.config.modes` |
| 幅度 | `+0.10 / −0.10 rad`（单档即可；三档仅用于线性检查） | `../../docs/dev/closed_loop_offline_analysis_20261128.md` B-1 |
| 帧数 | 每相位 **5 帧** | B-1 |
| 重复 | **ABBA 交替 6 次重复**，`±` 两相位紧邻交替以压漂移 | B-1 + A5 结论 |
| 曝光 | 记录每相位 `exposure_ms`；不得饱和（`saturation_pixels = 0`）；建议按 P0-1 经验在 0.10–0.12 ms 区间取不饱和档 | `response_ratio.json` rows |
| 落盘 | 每相位 NPZ 必须含 `model_phase` 与逐帧 `raw_frames`，`manifest.json` 含 `label` / `file` / `exposure_ms` / `saturation_pixels` | 脚本 `load_stage` / `measure_pair` |
| 判据 | `response_ratio ∈ 0.8–1.25`，且 `β·amp` 三档恒定；先验方向 `corr ≥ 0.5` | B-1 |

### 3.2 B-2 单候选 A/B（P0-2 的扩展）

| 项 | 要求 |
|---|---|
| 候选相位 | E2 固定种子 forward 产生的候选（`ablations.json` 的 `e2_fixed_checkpoint`） |
| 序列 | 在位 A 与候选 B **ABBA 交替** |
| 帧数 | 每个变体 5 帧 × 6 重复（目标 `N ≥ 9`，含漂移需 `N ≥ 48`） |
| 门禁 | `margin = 2·SEM_N`；`accepted_gate` 与 `accepted_repro_margin0` 分列 |
| 记录 | 逐帧 `CV`、`saturation_pixels`、`exposure_ms`、`window_mean/peak`（F4） |

### 3.3 离线就绪项（现在已满足）

- [x] `scripts/slm/single_mode_response_ratio_20261130.py`：`--self-test` 通过、`ruff` 0 error、BOM = True。
- [x] `scripts/slm/closed_loop_gain_calibration_20261130.py`：`--self-test` 通过、`ruff` 0 error。
- [x] `scripts/slm/paired_baseline_comparison_20261130.py`：已提交（P0-2），`--self-test` 通过。
- [x] 两份新报告已登记 `scripts/_common/provenance.py::REPORTS`，`sync_report_provenance.py --check` 对本车道条目通过。
- [ ] **未**获得实验许可；**未**申请 `DeviceLock`；**未**触碰 SLM / CCD / 激光。

---

## 4. 预检脚本与复现命令

预检脚本 `scripts/slm/next_bench_precheck_20261130.py`（纯离线，不 import `ao_shaping.drivers`）：

```powershell
# 就绪判定（全部 PASS 才可进入实验；退出码 0 = ready）
.\.venv\Scripts\python.exe scripts/slm/next_bench_precheck_20261130.py
# 单个脚本自检
.\.venv\Scripts\python.exe scripts/slm/next_bench_precheck_20261130.py --self-test
```

四项结论复现：

```powershell
.\.venv\Scripts\python.exe scripts/slm/efficiency_match_overlap_recompute_20261130.py
.\.venv\Scripts\python.exe scripts/slm/paired_baseline_comparison_20261130.py --self-test
.\.venv\Scripts\python.exe scripts/slm/closed_loop_gain_calibration_20261130.py
.\.venv\Scripts\python.exe scripts/slm/single_mode_response_ratio_20261130.py
```

---

## 5. 边界与已知偏差

- A2 的 `σ_gain = 0.0648` 借用 `ab_session_20261124` 噪声底；不同会话，只能作量级估计，已在 JSON `sigma_note` 与正文声明。
- A5 的逐像素 `σ_stat` / `σ_resid` 因 `n = 16384` 而很小，**只反映随机噪声下界**；跨模式 `β` 0.55–4.67 的离散才是模型形状失配带来的相关不确定度。
- P0-1 的 `eta_s` 全负源于窗口不干净（±1/0 级重叠 27.2%），不是能量守恒被破坏；`eta_d_area_cap` 稳定在 0.38–0.46。
- 本轮未修改 `closed_loop_shaping.py`（A-3 代码改动属另一车道，需串行）；本车道只提交脚本 + 报告 + 文档。
