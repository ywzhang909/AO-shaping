# agent_notes_20261128 — 当日记录

## B 线：改锚点归一协议后离线复判（未开设备）

- 背景：第二次重试 39 帧复判（`zero_phase_judgement_retry_20261127.json`）判据 1 −36.40% FAIL、双锚帧一致性 +24.1% FAIL、`burst` 内离散 +11.0% FAIL，总判定 INCONCLUSIVE。
- 根因：`diagnose_anchor_efficiency_20261128.py`（`anchor_efficiency_diagnosis_20261128.json`）证明 ramp 锚帧实测/模型比 `L` 含相位效率误差，x/y 按轴分离且跨会话变化（fit x=0.652 / y=0.375，retry x=0.649 / y=0.505），协议 v1 把该误差混进光强因子，判据 1 残差是归一伪影。
- explorer 口径核实：`verify_light` 读数 2–6 均为 `ramp_y_64_1` 相位遗留、同口径整帧 `robust_peak`（`light_guard.py`），时间戳可逐一对应 burst 边界；零相位帧速率是 61 px 框去背景口径（`judge_zero_phase_refit_20261127.py`）。
- 用户授权改归一协议为 v2（lightdrift）：归一因子 = 各 burst 相邻 `verify_light` 稳定读数（中位）/ 首个稳定读数（`light_check_2`）；模型零相位速率承担跨会话绝对标定；双锚帧门降级为 ramp 相位模型诊断。判据阈值与质量门规则不变。
- 复判脚本 `scripts/slm/rejudge_zero_phase_light_drift_20261128.py`（ruff exit 0），产物 `data/debug/model_refit_20261127/zero_phase_judgement_retry_lightdrift_20261128.json`，原判据 JSON 未覆盖。辅助脚本 `scripts/slm/compare_normalization_protocols_20261128.py` + `normalization_protocol_comparison_20261128.json`（六协议对比）。
- 结果：判据 1 残差 **+10.89% / +13.11% / +16.33%**（PASS，离散 5.43 pp PASS）；**基准敏感性**：以稳定段中位数为基准时最大残差 **21.17%**（FAIL）；`burst_intra_frame_spread` 门仍 FAIL（max 0.1100 > 0.10）→ 总判定 **INCONCLUSIVE**，不宣布 B 通过、不接入 driver。
- 裁定：零相位绝对标定误差真实值约在 +10.9%～+21.2% 区间，归一协议不再能解决残差；ramp 相位模型 y 峰位偏差（+37～+60 px）属模型侧缺陷。下一步由用户裁定：模型侧修 y 映射后重采复判，或冻结 B 线结论降级 C。
## E 线（追加）：efficiency_match 的 +1 级窗与零级窗几何相交（可搬光口径边界）

- 触发：为 `docs/beam_shaping/energy_utilization_20261126/movable_light_20261128.md` 补「在实拍帧上画出计算窗」的图（`artifacts/make_moved_light_annotated_figure.py`），画框时发现 +1 级圆与零级圆在闪耀帧上相交。
- 量化（`figures/fig_moved_light_annotated_20261128.diagnostics.json`；8 项聚合重算 = `analysis_offaxis.json` 登记值，ruff 0，退出码 0）：+1 级峰距零级窗圆心 **58.75–60.95 px**（冻结 `separation_seed_px = 59.1`）< r0+r1 = 108 px；+1 窗内通量 **42.89%**（4 帧均值 91,423.20 counts）落在零级 `r0 = 48 px` 盘内；闪耀帧零级窗残余 48.68%–53.04% F0（均值 51.24%）。
- 推论：把整个交叠区都归给零级残余（最保守），干净 +1 级窗上限 **121,841.86 = 36.22% F0**，而 R = 50.21% F0 ⇒ `R / 干净窗 = 138.60%` > 100%，即本批闪耀（`blaze.period_px = 128`，分离约 59 px）**不是**「可搬光」上界；`R / M0 = 79.18%` 不能读成可搬光占比。报告已在 §0 加口径边界段、§2 加边界条、§6 加图 3 与量化推论。
- 影响面：同一冻结窗口组（r0=48 / r1=60 / separation_seed 59.1）自 2026-11-23 起沿用，`20261123_050735Z`、`20261127_effmatch_unified_0p04` 的 `eta_d` 用同一窗口组，须按同一交叠判读复核（本线未重算那两批登记值，也未改任何冻结 JSON）。
- 下一步候选（待用户裁定）：① 重采与目标位移 `Δrc = −236.37 px` 匹配的闪耀（按 59.1 px ↔ 128 px 比例，周期约 32 px），保证分离 ≥ r0+r1+余量；② 或把 M0 重定义为「r1 盘去掉 r0 盘」并在实验计划里预注册。
- 设备：本轮全程未占用 SLM #1、大恒 cam 0、激光或 GPU，只读 raw 帧与登记 JSON。

- 回填：`b_model_refit_plan_20261127.md` 新增「改锚点归一协议后复判」节；`time_to_target_report_20261127.md` §8.5 追加协议 v2 段落与裁定。

## 闭环 refit 加速：离线分解（未开设备）

- 关键更正：`refit1b` 的 `fit_ms` 38.59→77.75 s（占单轮 80–90%）是 **CPU 口径**产物 —— `collect_closed_loop_timing_20261127.py:553` 写死 `device="cpu"`，而 GUI 生产路径（`closed_loop_shaping_page.py:606`）不传 `device` → `auto` → CUDA；`FrozenDefocusForward.total_phase_grid` 的 `_coerce` 会搬运 CPU 相位，脚本注释里「forward 必须同设备」的理由不成立。六个 `closed_loop_timing_20261127*` 目录全部来自该脚本 ⇒ 生产口径 refit 从未被测过。
- 分解（13 行 / 9 训练 / 4 验证 / 40 迭代）：CUDA refit 7.44 s（预热，冷启动首建另加 ~10 s）、CPU 58.50 s；步中位 70.4 ms vs 1297.1 ms。CUDA 步内 forward 23.86 ms（34%）、metrics 1.26 ms、D2H 0.06 ms、batch 4/8/16 无差 ⇒ 行掩码与 batch 调优作废。
- 唯一可观余量：候选/在位各建一次模型（同设备逐位等价已证：loss 曲线 max diff 0.0、端点与 best 参数逐位相同、candidate/incumbent score 相同、在位评估不改模型 state），CUDA 省 1.69 s/次；npz 逐次解压 0.65 s + 取均值 0.51 s 可用 `load_dataset(samples=)` 缓存再省 0.65 s。
- 产物：`docs/dev/refit_acceleration_profile_20261128.md`；离线脚本与 JSON 在 `%TEMP%\opencode\`（`refit_profile_20261128.py`、`refit_device_profile_20261128.py`、`refit_single_build_equiv_20261128.py`、`entry_same_device_20261128.py`、`load_dataset_prof_20261128.py`）。
- 设备：未占用 SLM #1 / 大恒 cam 0 / 激光；仅用本机 GPU 跑离线 torch 计时，进程退出即释放。未提交（`fit.py`、`closed_loop_shaping.py` 仍由其他车道 dirty）。

### 落地（用户裁定 A+B+C，本日离线完成）

- **A 口径**：`collect_closed_loop_timing_20261127.py` 新增 `--compute-device {auto,cpu,cuda}`（默认 `auto`=生产），并把口径写进 `config.compute_device` 与 `adapter.device`（auto 记 `null`）；测试改为 `test_plan_doc_records_compute_device`（原 `..._cpu_adapter_device` 断言的是被推翻的 CPU 口径）。14 passed。
- **B 单次构建两用**：`refit()` 只建一次模型，先 `no_grad` 取在位 entry/分数，再在同一实例跑 40 步。省 1.69 s/次。
- **C 行载荷缓存**：不动 `fit.py`（其 dirty hunk 正压在 `load_dataset` 上），改在适配器：`add_round` 写完 npz 顺手留 `model_phase`/`raw_frames`，开场标定行首次 refit 时懒加载，`refit` 把 `samples=` 交给 `build_fit_model`。只缓存 `load_dataset` 读的键（丢掉 `frame` 241.9 MB、`exposure_probe_frames` 90.7 MB），14 行常驻 243.7 MB；超过 768 MiB 整场回落磁盘（不做部分缓存，否则 `KeyError`）。
- **端到端证据** `refit_cache_equiv_20261128.py`：`refit1b` 会话副本四轮 refit（warmup 23.67 s 含 CUDA 冷启动 / 磁盘 6.35 s / 缓存冷 5.22 s / 缓存热 **4.33 s**），`status`、`validation_score`、`incumbent_score`、`quality`、`detail` 全部逐位相同（`identical=true`）⇒ B+C 只改耗时。
- **自检**：compileall + ruff 0；`test_closed_loop_shaping.py` 35 passed、`test_closed_loop_shaping_page.py` 18 passed、`test_collect_closed_loop_timing_20261127.py` 14 passed。
- **未提交**：`closed_loop_shaping.py` 仍与他车道 −540 行 dirty 并存（本轮 hunk 与之交错），须按 hunk 拆分；计时脚本/测试/文档为干净文件。设备未占用（仅本机 GPU 离线计时）。

### D 生产 bug：候选生成设备错配（本轮暴露并修复）

- **暴露方式**：A 的口径改回生产后，第一次 cuda 实验重测第一轮候选即 fault：`Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu!`（`data/debug/closed_loop_timing_20261128_cuda` 首跑 `state=fault rounds=1`，SLM 已正常关闭）。
- **根因**：`refine_phase` 的 `device` 参数**没有调用方传**；`forward()` 用 `FrozenDefocusForward(..., device=self.device)`，`self.device=None` 时该类自行解析成 cuda，而 `refine_phase` 把 `init`/`target` 建在 CPU，第一步 `_pearson(cuda, cpu)` 就抛错 ⇒ 有 CUDA 的机器上，生产 GUI 的 `adapt=true` 闭环第一轮候选必 fault。此前被「计时脚本写死 cpu」掩盖。
- **修复**（不改计算式）：`FrozenDefocusForward` 增加公开 `device` 属性；`refine_phase` 在 `device is None` 时取 `getattr(forward, "device", None)`，显式传参仍优先、无该属性的假 forward 仍走 CPU。回归测试 `test_refine_phase_follows_the_forward_device`（无 CUDA 自动 skip）。
- **等价性** `refine_device_equiv_20261128.py`（真实检查点、640 网格、20 迭代、cuda 预热）：cuda 246.9 ms vs cpu 1834.2 ms（7.43×）；端点相位中位差 0、99.99% 像素 ≤ 2.0e-5 rad、最大 1.7e-3 rad（= 0.27 个灰阶，2π/993=6.33e-3 rad）；loss 曲线 max diff 1.2e-4。
- **自检**：`test_closed_loop_shaping.py` **36 passed**（+1 新测试）；ruff 0、compileall 0。

### 实验重测（CUDA 口径）与「第 4 轮起 refit 失败」归因

- **实验**：`data/debug/closed_loop_timing_20261128_cuda`，本地 16:23:28→16:24:31（session 08:23:28.76Z→08:24:31.28Z），`exit=0`、`state=stopped`、9 条记录（r00 + r01–r08）。SLM #1 16:23:33 打开、16:24:31 关闭；大恒 cam 0 同区间占用；激光随光路常开未单独改动。两设备进程退出前已释放。
- **有效加速证据只有两轮**：r02/r03 `adaptation=promoted`，`fit_ms` 4565.0 / 3027.6 对 CPU 口径 38592.4 / 46396.5 = **8.5× / 15.3×**；`candidate_ms` 中位 6516.5 → 763.8（8.5×）。r04–r08 的 1430–1741 ms **不是**加速证据（refit 抛异常提前返回，没跑完 40 迭代）⇒ 先前口头引用的「稳态 1620 ms / 37.7×」**作废**。
- **失败原因第一次没拿到**：`rounds.jsonl` 只记 `adaptation` 状态，`AdaptationResult.detail` 未落盘。已给计时脚本 `Timeline.on_event` 补记 `detail`（`session.json`，schema 不变，回归 `test_adaptation_event_records_failure_detail`），提交 `4bc5c892`。
- **离线复现**：`refit_sequence_20261128.py`（`%TEMP%\opencode\`）按生产顺序重放 —— 14 行种子 → 每轮 `forward()` → `refit()` → `add_round(N)`，cuda、缓存开。旧代码在**同一轮 r04** 复现同一失败，异常文本 `重拟合失败：nonfinite validation quality`。
- **根因（生产 bug，非 A/B/C）**：`add_round` 从 `_next_index=0` 取 `sample_NNNN.npz`，与 `seed_from_source` 复制的 14 个种子行同名 ⇒ round_01 覆盖 `reference_start`、round_02/03 覆盖 `ramp_*`；适配器载荷缓存按文件名键，先到者占位，于是 r02/r03 的「训练/验证行」实际是 ramp 载荷。r04 首次把 ramp 载荷带进验证集，`np.corrcoef` 零方差除法出 nan，`validation_quality` 抛 `nonfinite validation quality`。r05–r08 每轮再加一个被顶替行，继续失败。副产品：r02/r03 的在位基线用的是被覆盖后的 `reference_start`，这两轮的晋级数字不能当适配效果验收。
- **修复**：`add_round` 取号时跳过已登记行与磁盘已占用名字（`taken = {row["file"] for row in self.rows}` + `while` 前进）；回归 `test_adapter_round_files_do_not_overwrite_seeded_payloads`（种子 2 行 → 首轮拿 `sample_0002.npz`，种子字节不变）。`test_closed_loop_shaping.py` **37 passed**。
- **验收（离线，未再实验）**：同一重放脚本换修复后代码，8 轮登记中的 **7 次 refit 全部完成**（r02–r08 全 `promoted`，缓存 1→21 键、约 450 MiB，未触 768 MiB）；旧代码为 r02/r03 promoted、r04–r08 failed。文件名改从 `sample_0014` 起；`promoted_NNNN` 按 `len(rows)` 命名，不受影响。
- **报告**：`docs/dev/refit_acceleration_profile_20261128.md` 新增 §2.3（实验重测，含逐轮对照表与作废口径）、§3.G（载荷覆盖根因/修复/验收），改写 §1 第 5–6 条与 §5 两栏。

## 离轴 P=32 正式采集与判定（2026-11-28 06:59–07:00 UTC）

- 设备：SLM #1 + 大恒 cam 0 + 1064 nm 激光独占占用，06:59:09 UTC 起采、07:00:23 UTC 释放；`release.json` 中 `slm_closed`/`camera_closed`/`lock_released`/`closed_normally` 全 true，`slm_flat_gray0=ok`，正常关闭，无 `SLMDriveBoardError`。
- 采集：`data/debug/efficiency_match/offaxis_20261128_capture_P32`，14 帧 raw + `dark_library_0.04ms.npy`，曝光全 0.04 ms，`summary.status=ok`、`saturation_count=0`；派生相位数组 SHA-256 `1211531602f8fb5d44ec2bac60f791c75ae7fa2866c37dfb5083101c36038421`，预注册 SHA-256 `3775fbc3ec5f97837c01a3bbb7aca1349243f9ef60f9ecf90e85c6a41c0762f2`。
- 分析：`data/debug/efficiency_match/offaxis_20261128_analysis_P32/analysis_offaxis.json`，`verdict=undeterminable`、`reason=s0_background_exceeds_limit`；仅 `s0_background` 门未过（0.007559 > 0.005），哈希/设备/ROI/暗帧/漂移/饱和/重复门全过，`drift_rounds=1`。
- 实测数值：`F0=336358.86`（sd 10340.77）；`eta_d` 四轮 0.6610/0.6287/0.6042/0.6422，均值 **0.6340**；`eta_s` 四轮 0.3138/0.3003/0.3049/0.3082，均值 **0.3068**，即方框口径「目标框内多了约 103200 灰度（F0 的 30.68%）」；`mean_d=-0.3272`、`ci95=[-0.3425,-0.3080]`；圆盘口径「零级被搬走」R0=48 均值 **50.2%**（不是效率，不与 `eta_s` 相减或相除）；落点实测 row/col **868/1227**（预测 869.35/1228.45，偏差 1.4 px）；`carrier.period_panel_px=31.99991`（预注册 32.0，一致）。
- 背景判定：离轴窗平场像素残差（image−dark，未截零）均值 0.04–0.81 counts、std≈1、max 3–5.5 counts；S0 随全局 DC 基底漂移（离轴窗 −500 行远场块约 1.4k counts 基本恒定），故 S0 是**传感器 DC/噪声底**而非真实杂光。整形帧离轴窗 S=105741.53 counts（四帧均值），`S/S0=41.59`、`S/N=124`，S0 对 `eta_s` 的影响约 ±0.25 pp。
- 判定结论：**物理上目标框内确实多了能量**（离轴目标窗实测信号为背景的 41.59 倍，`eta_s`=30.68%），但预注册 `s0_background` 门禁未过，**正式判定保持 `undeterminable`，门禁不放宽、不登记为合格效率**。
- 证据图：`docs/beam_shaping/energy_utilization_20261126/figures/fig_offaxis_20261128_farfield.png`（平/整形/闪耀远场 + 离轴窗 zoom + S0/S 对比）、`.../fig_offaxis_20261128_background.png`（S0 随 DC 基底、残差分布、`eta_s` 对 S0 敏感性）。
- 改进（算法）：分析器 `audit_hashes_and_device` 的平场身份改为 blank-phase（全零相位）核对，修正原来错把 journal 平场哈希与 `base_phase` 比对的口径；`load_prereg` 新增 `carrier_measured`，从 `derived−base` 反解载频周期单独核对，`blaze_period_panel_px` 只与冻结历史值对齐；离轴 `S0` 与 `s0_background` 沿用 `np.clip(image-dark,0,None)` 与 v1 同源。
- 改进（实验流程）：采集前冻结 `delta_rc`/ROI/门禁，`--settle-s 0.2` 统一；分析只读 `--dir`、写独立 `--out`，输入目录前后清单哈希核对；自检 35 PASS（含误 hash/缺暗帧/越界/SD/漂移/S0 背景）；正式门禁不放宽。
- 未提交：本轮交付物（PPT 生成源码、md §10、`artifacts/data.json`、两张证据图、本记录）均未 `git add`/`git commit`；共享工作树并发，提交须按 `git diff -U0 HEAD` 拆 hunk、逐路径 add。

## 多形状 pilot 抢窗口实测（2026-11-28 17:54–18:05，4 次运行，全部正常释放）

- 设备：SLM #1 + 大恒 cam 0 独占；每次运行经 `validate_transfer_shapes_hardware.py --wait-until-idle --execute` 加锁，锁记录 `held=false`、`released=true`、`validator_exit_code` 见各运行目录 `device_lock.json`；v2/v4/v5 正常收尾（SLM「成功关闭SLM #1」），v3 因饱和门禁自行 exit 1，均未出现 `SLMDriveBoardError`。
- 几何：当日 14:54 的 `offaxis_P32_restart_20261128` 探测 0 级质心 (x=1227.51, y=1103.38)；v4 实测帧内峰值 `(row 1104, col 1227)`，与质心差 ≤0.6 px ⇒ `--zero-xy`/`--target-xy` 正确，几何不是失败原因。
- 口径踩坑（已改代码）：不传 `--bit-depth` 时链路跑 **8-bit**（`full_scale=255`）。v2 用 0.1 ms 得峰值 76/255（指标失真：pearson 0.567 / ee 0.284 / cv 1.15）；v3 用 2.0 ms 直接打满 255（饱和 1598 px）被饱和门禁拒绝。传 `--bit-depth 12` + 固定 0.2 ms 后峰值 1781/4095、零饱和、背景 15 counts ⇒ **曝光与位深已可复现良好帧**。
- 真实阻塞（算法侧，不是阈值）：`--checkpoint data/slm_models/<序列号>/latest/frozen_parameters.json`（11-24 重拟合，`grid_size=384`）下，GS 初相 `MSE=7583.55 converged=False`，闭环两段均 accepted 但形状没出来：square seed pearson 0.594 / ee_roi 0.282 / cv 1.125 → final 0.587 / 0.284 / 1.145；改 `--initial-phase plane` 更差（seed CV 2.197 → final 2.046）。`grid_size=128` 的旧权重则连 `assert_target_within_fft_window` 都过不了（side=80 需 ≥240 网格，直接 exit 1）。
- 结论：pilot 目前**产不出可用的 square 分布**，卡在「物理预测模型 + GS 初相」这一 P1 项，与 `target_pearson ≥ 0.85` 之类阈值无关；先用 4 次运行把「几何对、位深对、曝光对」三项钉死，下一步应修物理预测模型/GS 再谈冻结阈值。
- 产物：`data/debug/slm_transfer/pilot_multishape_20261128_square_v{2,3,4,5}`（不入库）。
- 改进（算法）：`pilot_multishape_acceptance_live_20261128.py` 的 `_build_wrapper_command` 默认注入 `--bit-depth 12`（调用方显式给出则尊重）；`_preflight` 新增 `--zero-xy` 必填校验（缺则在空跑阶段 exit 2，不再白占设备锁）。
- 改进（实验流程）：实验前先查当日 `optical_path_probe.json` 的 0 级质心当 `--zero-xy`，先跑空跑自检再 `--execute`；单形状运行实测 45–66 s，可在短窗口内多次试错。

### 按流程补跑：六步探测 + 4 形状 pilot（2026-11-28 18:14–18:20）

- Step 1–5：`scripts/slm/probe_optical_path_validity.py --session pilot_multishape_20261128 --wait-until-idle 600` → **判定 ok**（exit 0）。SLM #1 状态正常；离焦有显著响应（FWHM 最大变化 3.81 px / 25.7%，峰值 380 counts）；曝光梯度 0.05 ms 可用（峰值 1418），0.2 ms 起饱和（`saturation_counts=3890.25`）；0 级质心 (x=1227.67, y=1103.73)；记录 `data/debug/optical_path_probe/pilot_multishape_20261128/20261128_101504Z/optical_path_record.json`。
- Step 6 采集：`pilot_multishape_20261128_4shapes`，4 形状、12-bit、固定 0.2 ms（形变相位下峰值 ~1800，零饱和）、`--zero-xy/--target-xy` 取上面质心；设备锁 held 174 s 后 `released=True`、`validator_exit_code=0`，18:20:51 SLM「成功关闭SLM #1」。
- 结果（每形状 3 帧中位；seed → final）：square pearson 0.565→0.563、ee 0.316→0.322、cv 1.236→1.238；triangle 0.757→0.746、0.278→0.281、0.652→0.673；circle 0.652→0.646、0.328→0.312、0.995→1.013；star 0.760→0.749、0.263→0.265、0.576→0.597。四形状 `cv_gain` 全为负（−0.002 / −0.020 / −0.018 / −0.021），`no_clipping` 全 true，`champion_best_cv` 全 null（CV 从未改善，不写 champion）。
- 判据可达性：四形状 `pearson_ok` / `ee_ok` / `cv_ok` **全 false**；参照线 pearson ≥0.85 / ee ≥0.70 / cv ≤0.30。最高 ee 仅 0.328（square），最低 cv 仍 0.576（star）。
- 关键归因：本 run 的接受判据是 **`model_only`**（`--ccd-check` 未开、非 abba），即相位更新只按模型 loss 接受、无 CCD 验证；结果 4/4 形状真实 CV 反而变差 → 直接证据表明「模型 accepted ≠ 光学变好」，这正是 P1 曝光/CCD 验收门禁要解决的点，也是「物理预测模型需重拟合」的现场证据。
- 结论：流程本身在线实现（探测 ok → 采集零饱和 → 设备正常释放），**pilot 仍产不出可接受分布**；在修好物理预测模型与 CCD 验收门禁之前，阈值无可冻结对象。

## 离线复盘三项（未开设备，18:30–19:05）

### 1) 物理预测模型 vs 实测（`scripts/slm/analyze_pilot_run_20261128.py`）

- 口径：取 run 目录已落盘的 `capture_*.npz`（`model_phase` 384 网格、`raw_frames` 3 帧、`camera_xy`），把 `model_phase` 重过 `FrozenDefocusForward.predict`，实测帧按 `camera_xy` 取样，两侧同一 `ShapeObjective` 比 `image_metrics`。不重跑采集。
- 指标对账（seed/final 八条）：`target_pearson` 模型 0.916–0.960 / 实测 0.563–0.754；`cv` 模型 0.098–0.202 / 实测 0.576–1.245；`ee_roi` 模型 0.099–0.126 / 实测 0.260–0.328；整窗图相关（模型预测 vs 实测）0.595–0.822。
- 峰位：模型与实测峰值差 2–26 px（`square_final` 行/列差 (−26, +4)），而互相关整体位移只有 −6…+4 px ⇒ 全局质心对齐、**峰位错开**。
- 峰值盘（圆心取各图自身峰值，不是 0 级落点）：20 px 内含能量 实测 0.445–0.640 / 模型 0.179–0.546 ⇒ 模型把能量摊得比实际更开（square / circle 尤甚）。
- 裁定：**该 checkpoint 不能当验收判据**。模型侧 `cv` 好一个量级（0.14 vs 1.24）而 `ee_roi` 反而更低，两个方向同时错 ⇒ 不是尺度/曝光口径问题，是**形状映射错**（与 B 线 `y` 映射 +37～+60 px 偏差同源）。这与本 run 8/8 条 `model_only` 接受、真实 `cv` 变差互为印证。
- 改进（算法）：无（本轮只读，未改模型与指标代码）。
- 改进（实验流程）：把「模型 vs 实测」变成每次 run 的例行动作，来源是落盘相位而非重采；`--skip-consistency` / `--skip-iterations` 可拆开跑。产物 `data/debug/slm_transfer/pilot_multishape_20261128_4shapes/offline_analysis.json`（不入库）。

### 2) 采集脚本补记录（阶段时间 / 迭代次数 / 逐迭代指标）

- `scripts/slm/pilot_multishape_acceptance_live_20261128.py`：外壳命令默认注入 `--dump-history` + `--timing-out`（`_with_default_recording`，调用方显式给过则不重复）；采集返回后自动跑离线复盘（`_run_offline_analysis`），未通过前置自检的空跑路径不受影响；新增 `--skip-analysis` / `--device`。复盘失败只报错，不改采集退出码。
- 复核：`--from-run <run>` 纯离线重跑 exit 0（报告重写到临时路径，不覆盖原 `pilot_report.json`）；pilot 单测 15 项全过（新增默认注入 2 项、缺脚本返回 1 项），`ruff format` / `ruff check` 干净。
- 本 run 的时间账（可复算）：4 形状 × 10 次迭代，迭代合计 0.20–0.70 s / 形状、中位 0.020–0.036 s / 步；总墙钟 174.1 s、24 帧（4 形状 × seed/final × 3 帧）⇒ 单帧 ~7.25 s。**优化器占不到 1%，降时只能从帧数/曝光/settle 下手**（与 `offline_capture_timing_validation_20261128.py` 的 3→2 帧结论同向，本记录不改默认值）。
- 改进（算法）：无。改进（实验流程）：下一轮 run 自带 `history/<shape>.jsonl`（逐步 `gradient_norm` / `increment_rms` / `phase_rms`）、`timing.jsonl`（每形状迭代数、墙钟、末态 `model_cv`）与 `offline_analysis.json`（逐 capture 帧时间戳 + 各阶段时间线 + 逐迭代模型侧 `cv` / `ee_roi` / `target_pearson`），不必再事后补算。

### 3) 从平面相位起跑的可微优化（200 iter 能不能追平）

- 脚本 `scripts/slm/offline_diffopt_from_plane_20261128.py`（`--start plane|gs`、`--accept-every N`、`--iters` / `--lr` / `--cap`），纯离线模型优化，不碰相机与 SLM；权重与闭环同源（`ShapeObjective` shape 模式、`phase_lr=0.30`、`phase_rms_cap=0.20`）。
- 反例（`--accept-every 0`，即闭环现状）：200 步后 `cv` 3.66→3.70、`phase_rms` 0.239→0.19 —— `step_rms_cap` 限的是 `delta − accepted`（`_project_increment`），不 accept 就永久卡在 cap 内，**这不是「优化器不会优化」**。
- 正例（`--accept-every 1`，每步重新基准）：追平闭环参照 `cv`（0.088–0.153）所需迭代数 star 46 / circle 66 / triangle 75 / square 99；200 步末 `cv` 0.063–0.083、`target_pearson` 0.907–0.969、`ee_roi` 0.098–0.123。
- 对照（`--start gs --accept-every 1`）：追平参照只要 7–20 步，但 200 步末 `cv` 0.080–0.104，square / triangle / circle **三个形状反而比平面起跑差** ⇒ GS 初相是局部盆地。
- 对照（`--accept-every 10`）：200 步只够 20 次重新基准，square 0.137（参照 0.139，勉强）、triangle / circle 未达参照 ⇒ **accept 粒度比迭代预算更关键**。
- 结论：**能**。200 iter 从平面相位起跑不只追平，还超过本轮闭环的模型侧质量；前提是每步 accept 重新基准 RMS cap，200 步预算够用（最慢的 square 99 步）。
- 但 `ee_roi` 在所有 arm 都停在 0.098–0.126（起点 0.11–0.13，还略降），预注册门禁是 ≥0.70。目标函数里 energy 权重 2.0 却拉不动该项 ⇒ **门禁指标与目标函数不一致**，这是阈值不可冻结的又一条原因；且在物理预测模型修好前，模型侧 `ee` 本身也不可信（见本节 1）。
- 改进（算法）：无（未改优化器）。改进（实验流程）：「平面起跑 + 每步 accept」列为下一轮候选默认，**等用户确认**；`accept_every` 与 `phase_rms_cap` 必须成对调，只调 cap 会得到第 1 条那种假阴性。

### 4) 设备与提交

- 设备：本轮全程未占用 SLM #1、大恒 cam 0、激光或相机窗口；只用离线 CUDA 前向（3 arm × 4 形状 × 200 步）。
- 改动路径：`scripts/slm/analyze_pilot_run_20261128.py`（新建）、`scripts/slm/offline_diffopt_from_plane_20261128.py`（新建）、`scripts/slm/pilot_multishape_acceptance_live_20261128.py`（定点 hunk）、`tests/ao_shaping/scripts/test_pilot_multishape_acceptance_live_20261128.py`（定点 hunk）、本文与 `fix_priority_plan_20261128.md`。

## E 线（追加）：efficiency_match 的 +1 级窗与零级窗几何相交（可搬光口径边界）

- 触发：为 `docs/beam_shaping/energy_utilization_20261126/movable_light_20261128.md` 补「在实拍帧上画出计算窗」的图（`artifacts/make_moved_light_annotated_figure.py`），画框时发现 +1 级圆与零级圆在闪耀帧上相交。
- 量化（`figures/fig_moved_light_annotated_20261128.diagnostics.json`；8 项聚合重算 = `analysis_offaxis.json` 登记值，ruff 0，退出码 0）：+1 级峰距零级窗圆心 **58.75–60.95 px**（冻结 `separation_seed_px = 59.1`）< r0+r1 = 108 px；+1 窗内通量 **42.89%**（4 帧均值 91,423.20 counts）落在零级 `r0 = 48 px` 盘内；闪耀帧零级窗残余 48.68%–53.04% F0（均值 51.24%）。
- 推论：把整个交叠区都归给零级残余（最保守），干净 +1 级窗上限 **121,841.86 = 36.22% F0**，而 R = 50.21% F0 ⇒ `R / 干净窗 = 138.60%` > 100%，即本批闪耀（`blaze.period_px = 128`，分离约 59 px）**不是**「可搬光」上界；`R / M0 = 79.18%` 不能读成可搬光占比。报告已在 §0 加口径边界段、§2 加边界条、§6 加图 3 与量化推论。
- 影响面：同一冻结窗口组（r0=48 / r1=60 / separation_seed 59.1）自 2026-11-23 起沿用，`20261123_050735Z`、`20261127_effmatch_unified_0p04` 的 `eta_d` 用同一窗口组，须按同一交叠判读复核（本线未重算那两批登记值，也未改任何冻结 JSON）。
- 下一步候选（待用户裁定）：① 重采与目标位移 `Δrc = −236.37 px` 匹配的闪耀（按 59.1 px ↔ 128 px 比例，周期约 32 px），保证分离 ≥ r0+r1+余量；② 或把 M0 重定义为「r1 盘去掉 r0 盘」并在实验计划里预注册。
- 设备：本轮全程未占用 SLM #1、大恒 cam 0、激光或 GPU，只读 raw 帧与登记 JSON。

## F 线（追加）：pilot 多形状 run 图文报告与饱和门禁修复

- 交付：`report/shape_trials/pilot_multishape_20261128/pilot_multishape_20261128.md`（5 图：CCD 实拍对照、逐迭代模型条带、质量曲线、可微优化曲线、模型 vs 实测柱图），配图脚本 `scripts/slm/make_pilot_multishape_figures_20261128.py`（只读 run 目录，退出码 0）。溯源按 `report/AGENTS.md` 登记进 `scripts/_common/provenance.py::REPORTS`。校验在 `e6460082` 的干净 worktree 里做：跑完 `sync_report_provenance.py` 后本报告 blob 仍为 `16c4b875`、`report/README.md` 里本报告那一行逐字不变（幂等）。但该 worktree 的 `--check` 是 exit 1，原因是**外部已有 drift**：UNREGISTERED (3) `energy_utilization_20261126.md` / `s1e_postfix_official_20261127.md` / `..._tables.md`，DRIFT (2) `s1_offline_judge_20261127/judgment.md`（表头 `说明` 与注册表 `note` 不一致，该文件工作树里还有别车道的未提交改动）与 `report/README.md`（缺 `s1_offline_judge` / `s1f_jitter` 索引行）。在 `eef69862`（本线提交之前）复跑得到**完全相同**的同一组 UNREGISTERED/DRIFT，说明这些 drift 与本报告无关；`test_report_provenance.py` 在本线 HEAD 为 5 failed / 1237 passed，失败项全部指向上述 3 个未登记报告与两条 drift，未涉及本报告。
- 修复一处判读缺陷：`pilot_multishape_acceptance_live_20261128.py::_judge_run` 不传 `--full-scale` 时用 `resolve_full_scale(raw, camera=None)` 按帧最大值猜，12-bit 帧装在 uint16 容器里被猜成 65535，`clipped_px` 于是恒为 0、饱和门禁形同虚设。改为优先用 manifest 里采集端写下的 `full_scale`（新增 `_row_full_scale`），CLI 显式给定时仍以 CLI 为准；新增 `test_judge_run_uses_recorded_full_scale`（断言 65535 会漏判饱和、CLI 覆盖仍生效），该文件 16 项 + 探针文件合计 26 项测试全过。重跑 `--from-run` 后 `pilot_report.json` 逐行 `full_scale` 已是 4095.0、`clipped_px` 全 0（与本 run 的 `saturation_pixels=0` 一致）。
- 报告口径要点：实测只有 seed/final 两次采集，图 2/3 的中间迭代明确标注「模型预测（非实测）」；三份指标（`manifest.metrics` / `pilot_report.json` 中位 / `offline_analysis.json` 均值帧）最大差 cv 0.027、pearson 0.014、ee_roi 0.004；时间账 174.1 s 与运行目录可复算 79.19 s 之间的约 95 s 尚无分段打点。
- 设备：本轮未占用 SLM #1、大恒 cam 0、激光与 GPU；配图与复盘只读 `data/debug/slm_transfer/pilot_multishape_20261128_4shapes`。
- 提交归属：本线自提交 `ee4096bb`（11 文件：正文、5 张 PNG、配图脚本、`_row_full_scale` 定点 hunk + 测试、`provenance.py` 条目、`report/README.md` 索引行）。期间同目录并行会话的提交曾被 amend（`5957163c` 变 `0d5a3f4d`），本线文件未被带走；教训是 `git add` 后立刻用 `git commit -- <paths>` 收口，不要把改动留在共享 index 里等别人提交。
