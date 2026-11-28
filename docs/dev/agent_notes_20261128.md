# agent_notes_20261128 — 当日记录

## B 线：改锚点归一协议后离线复判（未开设备）

- 背景：第二次重试 39 帧复判（`zero_phase_judgement_retry_20261127.json`）判据 1 −36.40% FAIL、双锚帧一致性 +24.1% FAIL、`burst` 内离散 +11.0% FAIL，总判定 INCONCLUSIVE。
- 根因：`diagnose_anchor_efficiency_20261128.py`（`anchor_efficiency_diagnosis_20261128.json`）证明 ramp 锚帧实测/模型比 `L` 含相位效率误差，x/y 按轴分离且跨会话变化（fit x=0.652 / y=0.375，retry x=0.649 / y=0.505），协议 v1 把该误差混进光强因子，判据 1 残差是归一伪影。
- explorer 口径核实：`verify_light` 读数 2–6 均为 `ramp_y_64_1` 相位遗留、同口径整帧 `robust_peak`（`light_guard.py`），时间戳可逐一对应 burst 边界；零相位帧速率是 61 px 框去背景口径（`judge_zero_phase_refit_20261127.py`）。
- 用户授权改归一协议为 v2（lightdrift）：归一因子 = 各 burst 相邻 `verify_light` 稳定读数（中位）/ 首个稳定读数（`light_check_2`）；模型零相位速率承担跨会话绝对标定；双锚帧门降级为 ramp 相位模型诊断。判据阈值与质量门规则不变。
- 复判脚本 `scripts/slm/rejudge_zero_phase_light_drift_20261128.py`（ruff exit 0），产物 `data/debug/model_refit_20261127/zero_phase_judgement_retry_lightdrift_20261128.json`，原判据 JSON 未覆盖。辅助脚本 `scripts/slm/compare_normalization_protocols_20261128.py` + `normalization_protocol_comparison_20261128.json`（六协议对比）。
- 结果：判据 1 残差 **+10.89% / +13.11% / +16.33%**（PASS，离散 5.43 pp PASS）；**基准敏感性**：以稳定段中位数为基准时最大残差 **21.17%**（FAIL）；`burst_intra_frame_spread` 门仍 FAIL（max 0.1100 > 0.10）→ 总判定 **INCONCLUSIVE**，不宣布 B 通过、不接入 driver。
- 裁定：零相位绝对标定误差真实值约在 +10.9%～+21.2% 区间，归一协议不再能解决残差；ramp 相位模型 y 峰位偏差（+37～+60 px）属模型侧缺陷。下一步由用户裁定：模型侧修 y 映射后重采复判，或冻结 B 线结论降级 C。
- 设备：本轮未占用 SLM #1、大恒 cam 0、激光或 GPU。未提交、未推送（共享工作树并发，提交须按 `git diff -U0 HEAD` 拆 hunk、逐路径 add）。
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

- **暴露方式**：A 的口径改回生产后，第一次 cuda 上机重测第一轮候选即 fault：`Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu!`（`data/debug/closed_loop_timing_20261128_cuda` 首跑 `state=fault rounds=1`，SLM 已正常关闭）。
- **根因**：`refine_phase` 的 `device` 参数**没有调用方传**；`forward()` 用 `FrozenDefocusForward(..., device=self.device)`，`self.device=None` 时该类自行解析成 cuda，而 `refine_phase` 把 `init`/`target` 建在 CPU，第一步 `_pearson(cuda, cpu)` 就抛错 ⇒ 有 CUDA 的机器上，生产 GUI 的 `adapt=true` 闭环第一轮候选必 fault。此前被「计时脚本写死 cpu」掩盖。
- **修复**（不改计算式）：`FrozenDefocusForward` 增加公开 `device` 属性；`refine_phase` 在 `device is None` 时取 `getattr(forward, "device", None)`，显式传参仍优先、无该属性的假 forward 仍走 CPU。回归测试 `test_refine_phase_follows_the_forward_device`（无 CUDA 自动 skip）。
- **等价性** `refine_device_equiv_20261128.py`（真实检查点、640 网格、20 迭代、cuda 预热）：cuda 246.9 ms vs cpu 1834.2 ms（7.43×）；端点相位中位差 0、99.99% 像素 ≤ 2.0e-5 rad、最大 1.7e-3 rad（= 0.27 个灰阶，2π/993=6.33e-3 rad）；loss 曲线 max diff 1.2e-4。
- **自检**：`test_closed_loop_shaping.py` **36 passed**（+1 新测试）；ruff 0、compileall 0。

### 上机重测（CUDA 口径）与「第 4 轮起 refit 失败」归因

- **上机**：`data/debug/closed_loop_timing_20261128_cuda`，本地 16:23:28→16:24:31（session 08:23:28.76Z→08:24:31.28Z），`exit=0`、`state=stopped`、9 条记录（r00 + r01–r08）。SLM #1 16:23:33 打开、16:24:31 关闭；大恒 cam 0 同区间占用；激光随光路常开未单独改动。两设备进程退出前已释放。
- **有效加速证据只有两轮**：r02/r03 `adaptation=promoted`，`fit_ms` 4565.0 / 3027.6 对 CPU 口径 38592.4 / 46396.5 = **8.5× / 15.3×**；`candidate_ms` 中位 6516.5 → 763.8（8.5×）。r04–r08 的 1430–1741 ms **不是**加速证据（refit 抛异常提前返回，没跑完 40 迭代）⇒ 先前口头引用的「稳态 1620 ms / 37.7×」**作废**。
- **失败原因第一次没拿到**：`rounds.jsonl` 只记 `adaptation` 状态，`AdaptationResult.detail` 未落盘。已给计时脚本 `Timeline.on_event` 补记 `detail`（`session.json`，schema 不变，回归 `test_adaptation_event_records_failure_detail`），提交 `4bc5c892`。
- **离线复现**：`refit_sequence_20261128.py`（`%TEMP%\opencode\`）按生产顺序重放 —— 14 行种子 → 每轮 `forward()` → `refit()` → `add_round(N)`，cuda、缓存开。旧代码在**同一轮 r04** 复现同一失败，异常文本 `重拟合失败：nonfinite validation quality`。
- **根因（生产 bug，非 A/B/C）**：`add_round` 从 `_next_index=0` 取 `sample_NNNN.npz`，与 `seed_from_source` 复制的 14 个种子行同名 ⇒ round_01 覆盖 `reference_start`、round_02/03 覆盖 `ramp_*`；适配器载荷缓存按文件名键，先到者占位，于是 r02/r03 的「训练/验证行」实际是 ramp 载荷。r04 首次把 ramp 载荷带进验证集，`np.corrcoef` 零方差除法出 nan，`validation_quality` 抛 `nonfinite validation quality`。r05–r08 每轮再加一个被顶替行，继续失败。副产品：r02/r03 的在位基线用的是被覆盖后的 `reference_start`，这两轮的晋级数字不能当适配效果验收。
- **修复**：`add_round` 取号时跳过已登记行与磁盘已占用名字（`taken = {row["file"] for row in self.rows}` + `while` 前进）；回归 `test_adapter_round_files_do_not_overwrite_seeded_payloads`（种子 2 行 → 首轮拿 `sample_0002.npz`，种子字节不变）。`test_closed_loop_shaping.py` **37 passed**。
- **验收（离线，未再上机）**：同一重放脚本换修复后代码，8 轮登记中的 **7 次 refit 全部完成**（r02–r08 全 `promoted`，缓存 1→21 键、约 450 MiB，未触 768 MiB）；旧代码为 r02/r03 promoted、r04–r08 failed。文件名改从 `sample_0014` 起；`promoted_NNNN` 按 `len(rows)` 命名，不受影响。
- **报告**：`docs/dev/refit_acceleration_profile_20261128.md` 新增 §2.3（上机重测，含逐轮对照表与作废口径）、§3.G（载荷覆盖根因/修复/验收），改写 §1 第 5–6 条与 §5 两栏。

## 离轴 P=32 正式采集与判定（2026-11-28 06:59–07:00 UTC）

- 设备：SLM #1 + 大恒 cam 0 + 1064 nm 激光独占占用，06:59:09 UTC 起采、07:00:23 UTC 释放；`release.json` 中 `slm_closed`/`camera_closed`/`lock_released`/`closed_normally` 全 true，`slm_flat_gray0=ok`，正常关闭，无 `SLMDriveBoardError`。
- 采集：`data/debug/efficiency_match/offaxis_20261128_capture_P32`，14 帧 raw + `dark_library_0.04ms.npy`，曝光全 0.04 ms，`summary.status=ok`、`saturation_count=0`；派生相位数组 SHA-256 `1211531602f8fb5d44ec2bac60f791c75ae7fa2866c37dfb5083101c36038421`，预注册 SHA-256 `3775fbc3ec5f97837c01a3bbb7aca1349243f9ef60f9ecf90e85c6a41c0762f2`。
- 分析：`data/debug/efficiency_match/offaxis_20261128_analysis_P32/analysis_offaxis.json`，`verdict=undeterminable`、`reason=s0_background_exceeds_limit`；仅 `s0_background` 门未过（0.007559 > 0.005），哈希/设备/ROI/暗帧/漂移/饱和/重复门全过，`drift_rounds=1`。
- 实测数值：`F0=336358.86`（sd 10340.77）；`eta_d` 四轮 0.6610/0.6287/0.6042/0.6422，均值 **0.6340**；`eta_s` 四轮 0.3138/0.3003/0.3049/0.3082，均值 **0.3068**，即方框口径「目标框内多了约 103240 灰度（F0 的 30.7%）」；`mean_d=-0.3272`、`ci95=[-0.3425,-0.3080]`；圆盘口径「零级被搬走」R0=48 均值 **50.2%**（不是效率，不与 `eta_s` 相减或相除）；落点实测 row/col **868/1227**（预测 869.35/1228.45，偏差 1.4 px）；`carrier.period_panel_px=31.99991`（预注册 32.0，一致）。
- 背景判定：离轴窗平场像素残差（image−dark，未截零）均值 0.04–0.81 counts、std≈1、max 3–5.5 counts；S0 随全局 DC 基底漂移（离轴窗 −500 行远场块约 1.4k counts 基本恒定），故 S0 是**传感器 DC/噪声底**而非真实杂光。整形帧离轴窗 S=105490 counts，`S/S0=41.6`、`S/N=124`，S0 对 `eta_s` 的影响约 ±0.25 pp。
- 判定结论：**物理上目标框内确实多了能量**（离轴目标窗实测信号为背景的 41.6 倍，`eta_s`=30.7%），但预注册 `s0_background` 门禁未过，**正式判定保持 `undeterminable`，门禁不放宽、不登记为合格效率**。
- 证据图：`report/shape_trials/energy_utilization_20261126/figures/fig_offaxis_20261128_farfield.png`（平/整形/闪耀远场 + 离轴窗 zoom + S0/S 对比）、`.../fig_offaxis_20261128_background.png`（S0 随 DC 基底、残差分布、`eta_s` 对 S0 敏感性）。
- 改进（算法）：分析器 `audit_hashes_and_device` 的平场身份改为 blank-phase（全零相位）核对，修正原来错把 journal 平场哈希与 `base_phase` 比对的口径；`load_prereg` 新增 `carrier_measured`，从 `derived−base` 反解载频周期单独核对，`blaze_period_panel_px` 只与冻结历史值对齐；离轴 `S0` 与 `s0_background` 沿用 `np.clip(image-dark,0,None)` 与 v1 同源。
- 改进（实验流程）：采集前冻结 `delta_rc`/ROI/门禁，`--settle-s 0.2` 统一；分析只读 `--dir`、写独立 `--out`，输入目录前后清单哈希核对；自检 35 PASS（含误 hash/缺暗帧/越界/SD/漂移/S0 背景）；正式门禁不放宽。
- 未提交：本轮交付物（PPT 生成源码、md §10、`artifacts/data.json`、两张证据图、本记录）均未 `git add`/`git commit`；共享工作树并发，提交须按 `git diff -U0 HEAD` 拆 hunk、逐路径 add。
