# MIL transfer 模型在环闭环 2026-11-30：曝光前处理、refit 加速与实机 10 轮尝试

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/mil_transfer_report_20261130.py`](../../../scripts/slm/mil_transfer_report_20261130.py)
> **复现命令**: `python scripts/slm/mil_transfer_report_20261130.py --artifacts report/shape_trials/mil_transfer_loop_20261130/artifacts`
> **数据/关联脚本**: [`scripts/slm/mil_transfer_twin_bench_20261130.py`](../../../scripts/slm/mil_transfer_twin_bench_20261130.py)
> **数据/关联脚本**: [`scripts/slm/mil_transfer_refit_timing_20261130.py`](../../../scripts/slm/mil_transfer_refit_timing_20261130.py)
> **数据/关联脚本**: [`scripts/slm/mil_transfer_rounds_20261130.py`](../../../scripts/slm/mil_transfer_rounds_20261130.py)
> **运行环境**: 离线（只读 artifacts 内的 rounds.jsonl 与 refit 计时 JSON；孪生与 refit 计时均不占用 SLM / CCD / 激光）
> **说明**: MIL 闭环本轮交付：模式基缓存使 refit 的 build 中位 0.935→0.245 s (3.8x)、total 2.504→1.659 s (1.51x)，loss 40 步 0.836 s 不随缓存下降；孪生 A/B 默认 0.35/0.2 得 2.740→0.902 且 9 轮全过门禁，0.6/0.35 先快后 r7-r8 low_signal；实机 10 轮在开设备阶段 FAULT (SLM #1 -10002 未找到 USB, rounds=0, 锁已正常释放)，因此实测质量与实测耗时列空缺，孪生不作为实机证据
<!-- provenance:end -->

## 摘要

- 本轮要同时改善两件事：**实测整形质量**（每轮候选更有效）与**单轮迭代速度**（refit 更便宜），并用真实设备跑满 10 轮验收。
- 代码侧交付两项：闭环开场**自动曝光前处理**（提交 `3d40062f`）与控制网格 **Zernike 模式基进程内缓存**（提交 `052e0597`）。
- 速度侧收益可归因：同一份 22 行会话、同一台机器（CUDA），缓存开启后 `build_fit_model` 稳态中位 **0.935 s → 0.245 s（3.8×）**，单次 refit 总墙钟 **2.504 s → 1.659 s（1.51×）**；`fit_loss`（40 步 / 41 次调用）稳定在 **0.84 s**，是余下的硬成本，不再随缓存下降。
- 孪生 A/B：默认 `max_step_rad=0.35 / phase_rms_cap=0.2` 把实测分数从 **2.740** 单调降到 **0.902**，9 轮全部通过帧门禁；放宽到 `0.6 / 0.35` 前 7 轮收敛更快（r5 0.905 / r6 0.790，对默认 1.361 / 1.183），但 r7–r8 峰值 68/4095 低于 `min_peak` 偶发地板，连续两轮 `gate_fail`。孪生是 12 bit、真实 CCD 按 8 bit 交付，两者门禁地板的相对位置不同，**该结论只能作配置取舍的旁证**。
- 实机 10 轮在**打开设备阶段**就 FAULT：`无法打开SLM #1 (错误码: -10002, 未找到USB设备…)`，`rounds=0`、`exit_code=4`；设备锁已正常释放（`held_s=211.85`、`release_error=null`）。本轮**没有**新增实测质量或实测耗时数据，本报告不把孪生结果当实机证据。
- 结论：速度侧与曝光侧可以交付；质量侧的实机列**空缺**，恢复设备后按 §6 重跑即可补上，代码不需要改动。

## 1. 本轮改动

| 改动 | 位置 | 作用 | 状态 |
|---|---|---|---|
| 自动曝光前处理 | `src/ao_shaping/gui/slm/exposure_preflight.py`、`HardwareBench.set_exposure()` | 起点相位下只收放曝光、不收放相位，把峰值压进 `0.80±0.15×full_scale` 再开闭环 | 已提交 `3d40062f` |
| 闭环曝光贯通 | `scripts/slm/mil_transfer_rounds_20261130.py`、`closed_loop_shaping.py` | 生效曝光进入 `rounds.jsonl` 与后续 `apply_phase` 的稳定等待 | 已提交 `3d40062f` |
| 模式基缓存 | `src/ao_shaping/algorithm/signal_processing/mode_basis_cache.py`、`differentiable_defocus_uniformity.py` | 控制网格 Zernike 基 384²×111 模式只算一次，refit 重建走缓存 | 已提交 `052e0597` |

### 1.1 曝光口径（8 bit）

- 采集链路**按 8 bit 交付**（`full_scale=255`），传感器标称 12 bit 不生效；曝光与门禁阈值都按 255 理解。
- 门禁：`saturation_fraction=250/255`、`min_peak_fraction=0.02`、`min_peak_counts=32`、`max_centroid_jump_px=40`；连续 3 轮门禁失败 → FAULT。
- 2026-11-30 **11:49** 那次按固定 `0.2 ms` 上机，起点相位第一帧峰值 255/255、饱和 140 px，门禁判 `saturated` 直接 FAULT（`rounds=0`）。0.2 ms 借自别的光路/别的检查点（2026-11-16 实跑在 0.08–0.18 ms），因此现在开场自动曝光，`--exposure-ms` 只是**起始值**；最小曝光仍饱和则 FAULT 并给出原因，不会"过曝着继续跑"。

### 1.2 本轮参数

`max_rounds=10`、`step_iterations=60`、`step_lr=0.02`、`max_step_rad=0.35`、`phase_rms_cap=0.2`、`validation_every=2`、`adaptation=alignment`（`iterations=40`、`lr=0.01`）、`refit_every=1`、`min_train_rows=2`、`min_validation_rows=1`、`promotion_margin=0.0`、`register_rejected_samples=true`、`reject_duplicate_candidates=true`、`max_consecutive_duplicate_candidates=3`、`max_consecutive_gate_failures=3`、`max_rounds_without_improvement=6`。

目标与采样窗口：中心 `(1224.5659, 1102.6848)`（`checkpoint_origin`）、`span=110`、控制网格 `384×384`、采样 `111×111`。

## 2. refit 成本：模式基缓存对照

同一份 22 行会话（复制到临时目录，避免污染孪生证据）、同一台机器、CUDA，warm-start 冻结检查点，`adaptation=alignment`、40 次迭代。两组只差 `sampled_mode_basis` 是否走缓存。

| 配置 | refit# | total (s) | build (s) | loss (s) | loss 调用 | 状态 |
|---|---|---|---|---|---|---|
| 缓存关（对照） | 0 | 17.512 | 11.690 | 1.462 | 41 | promoted |
| 缓存关（对照） | 1 | 2.673 | 1.003 | 0.985 | 41 | promoted |
| 缓存关（对照） | 2 | 2.335 | 0.868 | 0.873 | 41 | promoted |
| 缓存开 | 0 | 15.087 | 10.134 | 1.270 | 41 | promoted |
| 缓存开 | 1 | 1.687 | 0.238 | 0.857 | 41 | promoted |
| 缓存开 | 2 | 1.632 | 0.253 | 0.816 | 41 | promoted |

- **`refit#0` 不可比**：它含首次 CUDA 上下文与算子编译预热，单次 10–12 s 的 `build` 与缓存无关；同一份代码两次运行的这 10 s 段本就抖动，本轮缓存开反而快 2.4 s，只作预热看待。两组在 `refit#0` 都把驻留模型晋级（验证分数 0.5796 优于在位 0.6440），说明缓存不改变拟合结果。
- **稳态（`refit#1`–`#2`，取中位）**：`build` 0.935 s → 0.245 s（**3.8×**）；`loss` 0.836 s（对照组中位 0.929 s，差值在噪声量级）；`total` 2.504 s → 1.659 s（**1.51×**）。
- `loss` 的 41 次调用 = 40 次迭代 + 1 次在位基线评估，它在缓存前后几乎不变，说明余下的单轮成本已经集中在优化迭代本身，而非模型构建。
- 与早前分段计时的量级一致：`FrozenDefocusForward` 构造曾测得 580 ms → 5 ms，`build_fit_model` 整体落在 0.45–0.51 s；本节 0.93→0.25 s 是包含 `load_dataset` 的完整口径（22 行数据），两者不冲突。

![孪生 A/B 与 refit 分段](figures/twin_ab_and_refit_20261130.png)

## 3. 孪生 A/B：步长与相位 RMS 上限

孪生用真实 `ClosedLoopRunner` + 真实 `refine_phase` + 真实 `OnlineTransferAdapter.refit`，只把 Bench 换成"冻结 transfer 前向合成帧"的假设备：12 bit（`full_scale=4095`）、曝光恒定 0.3744 ms、背景取检查点参数。它是**模型自洽仿真**，不是实测。

| 轮 | 默认 0.35 / 0.2 实测 | 默认 预测 | 默认 峰值 | 放宽 0.6 / 0.35 实测 | 放宽 预测 | 放宽 峰值 | 放宽 步长 RMS |
|---|---|---|---|---|---|---|---|
| r0（基线） | 2.7400 | – | 3269 | 2.7400 | – | 3269 | – |
| r1 | 2.3730 | 5.4285 | 2342 | 2.1382 | 4.6740 | 1636 | 0.3472 |
| r2 | 2.0249 | 4.2938 | 1235 | 1.7434 | 3.3731 | 812 | 0.3488 |
| r3 | 1.8079 | 3.5823 | 912 | 1.3851 | 2.1982 | 409 | 0.3497 |
| r4 | 1.5729 | 2.8076 | 678 | 1.1253 | 1.3586 | 210 | 0.3489 |
| r5 | 1.3606 | 2.1064 | 395 | 0.9053 | 0.7023 | 122 | 0.3467 |
| r6 | 1.1834 | 1.5353 | 230 | 0.7900 | 0.3872 | 87 | 0.3472 |
| r7 | 1.0308 | 1.0644 | 160 | gate_fail | 0.2775 | 68 | – |
| r8 | 0.9019 | 0.6840 | 114 | gate_fail | 0.2775 | 68 | – |

- 默认组 9 轮全过门禁，实测分数单调下降；放宽组更快（r6 已到 0.79），但把峰值压到 68/4095 后连续两轮 `low_signal`。
- 两组**预测分数都系统性高于实测**（r1–r6 高 1.5–3.0），说明模型对"增益兑付"仍偏乐观；这与 2026-11-30 的增益兑现率标定结论（逐轮兑现率 5/6 轮符号相反）一致，是本轮没有改动的既有问题。
- 孪生地板的绝对位置与实机不同（12 bit vs 8 bit），因此 `0.6/0.35` 的 `gate_fail` **不能**推断实机会同样失败；实机是否放宽，要等默认配置的实机基线出来再定（见 §6）。

## 4. 实机 10 轮尝试与 FAULT

**设备占用报告（本次唯一一次真实设备接触）**

| 项 | 值 |
|---|---|
| 对象 | Santec SLM #1 `22030108`（wavelength 1064）、Daheng CCD `cam_id=0` |
| 操作 | `--execute`，开场自动曝光 + 10 轮闭环 |
| 结果 | SLM 打开失败，`state=fault`、`exit_code=4`、`rounds_recorded=0`，未下发任何相位、未采集任何帧 |
| 关闭 | SLM 从未成功打开；相机由 `HardwareBench.open()` 的异常分支 `close()`；进程退出无残留句柄 |
| 锁 | 获取 `12:35:58.35Z`，释放 `12:39:30.20Z`，`held_s=211.85`、`release_error=null` |

**证据链**

- `artifacts/fault_session_20261130.json`：`reason=运行异常：无法打开SLM #1 (错误码: -10002, 未找到USB设备，请检查设备电源和连接)`；时间线只有 `preflight → fault`（`t_ms=1773.7`），即失败发生在开设备阶段，闭环一轮都没开始。
- 同一台 SLM #1 在 **05:23Z（13:23 本地）** 仍被另一车道正常使用：`data/debug/hw_window_20261130_route/released.json` 记 `acquired_at_utc=05:22:59Z`、`released_at_utc=05:23:12Z`、`slm_closed=true`、`camera_closed=true`、`status=ok`。这是本次故障前约 7 小时，说明桥是在 **05:23Z → 12:35Z** 之间掉线的。
- 同一时刻另一车道以**相同错误码**失败（`docs/dev/hardware_discipline.md` 记为 2026-11-30T12:39Z「两车道同时 `-10002`」），是该故障属物理层的旁证。
- **20:39（12:39Z）** 本次运行时，系统层已看不到 FTDI/FT601 桥：`Get-PnpDevice -PresentOnly` 中无 `VID_0403` 设备，事故设备列表里该复合设备变成 `CM_PROB_PHANTOM`。
- 结论：**USB 桥掉线**，与脚本、与闭环逻辑无关。`-10002` 与历史「SLM #1 控制器假死（`ReadSU=-1000`）」不是同一个错误。

**为什么不在报告里"补数据"**：孪生帧按 12 bit 合成、曝光恒定、背景取自检查点，与实机的 8 bit 链路、真实背景/杂散光不同；用孪生填空会把两件事混成一个数。本报告因此把实机质量与实机耗时全部标为未完成。

## 5. 与 2026-11-28 实机基线对比

基线 `data/debug/closed_loop_timing_20261128_cuda/rounds.jsonl`（旧实现，9 轮，同一台 SLM #1 / Daheng）：

| 阶段 | n | 中位 (ms) | 最小 | 最大 |
|---|---|---|---|---|
| `apply_phase_ms`（含稳定等待） | 9 | 488.5 | 411.0 | 1093.0 |
| `capture_ms`（总采集，含丢过渡帧） | 9 | 794.1 | 703.7 | 1417.7 |
| `ccd_capture_ms`（纯曝光+读出） | 9 | 301.5 | 292.8 | 329.1 |
| `candidate_ms`（可微求相位） | 8 | 763.8 | 473.4 | 3107.0 |
| `fit_ms`（refit 全段） | 7 | 1620.2 | 1430.4 | 4565.0 |

- 基线实测分数 1.407 → 1.584，r2–r4 接受、r5–r8 全部 `reject`：旧实现的候选在 r4 之后不再被接受，这正是本轮"候选更有效"要解决的问题。
- **不能直接相减**：基线的 `fit_ms` 是旧代码、不同会话、不同数据行数；缓存收益只在 §2 的同会话、同机器、同数据对照里成立。本轮实机 `fit_ms` 一栏为空，因为 `rounds=0`。
- 可以对照的只有纪律性部分：基线里 `capture_ms − ccd_capture_ms ≈ 490 ms` 是丢过渡帧与读图开销，`apply_phase_ms ≈ 490 ms` 是 SLM 刷新 + stable 等待；这两项本来就不在本轮改动范围内。

## 6. 未完成项与恢复步骤

1. **物理恢复（需人工）**：SLM #1 驱动板电源 ON、指示灯亮；FT601 桥到主机 USB 3.0 口直连（不经无源 hub）；仍报 `-10002` 时把驱动板断电 10 s 再上电。规则见 `docs/dev/hardware_discipline.md`「设备不可达（`-10002`）不是锁冲突」：枚举为空即物理层，**停手、报用户、不要反复 `open()`**（反复 open 失败会继续压驱动板而不恢复枚举）。
2. **只读复核**（不上机也能跑）：`Get-PnpDevice -PresentOnly` 确认 `VID_0403` 桥在位；再用 `ao_shaping.drivers.slm.santec.probe.probe_slm(1)`（带超时、只读）区分"设备不在 USB 上"（负码 `-10002`）与"被占用"（正码）。
3. **重跑 10 轮**（确认桥在位后，距上次 open ≥200 s）：`python scripts/slm/mil_transfer_rounds_20261130.py --execute --wait-until-idle 3600 --post-acquire-delay-s 210`，`--out` 用新目录，避免覆盖本次 FAULT 证据。
4. **判读顺序**：先看开场自动曝光是否把峰值压进 `0.80±0.15`；再看 `rounds.jsonl` 的 `decision` 序列（期望 r2 起 `auto` 且 `gate_ok`）；最后比 §5 的阶段耗时中位，确认 refit 段是否落在 2 s 量级。
5. **是否放宽 `max_step_rad / phase_rms_cap`**：只用实机默认配置的 10 轮结果决定，孪生不作为依据（§3）。
6. 既有问题（本轮未处理）：模型预测系统性高于实测（§3），`scripts/check_module_size.py --check` 对 `closed_loop_shaping.py` 的增长告警需要单独一轮处理。

## 7. 产物与复现

产物（`artifacts/`）：

| 文件 | 内容 | 生产者 |
|---|---|---|
| `twin_ab_default_rounds.jsonl` | 孪生默认配置 9 轮 `rounds.jsonl` | `scripts/slm/mil_transfer_twin_bench_20261130.py` |
| `twin_ab_wide_rounds.jsonl` | 孪生放宽配置 9 轮（含 2 轮 `gate_fail`） | 同上 |
| `refit_timing_cache.json` / `refit_timing_nocache.json` | refit 分段计时，缓存开/关 | `scripts/slm/mil_transfer_refit_timing_20261130.py` |
| `real_baseline_rounds_20261128.jsonl` | 2026-11-28 实机基线（`data/debug` 下原件的只读副本） | `scripts/slm/mil_transfer_rounds_20261130.py`（旧版） |
| `fault_session_20261130.json` | 本次 FAULT 的 `session.json`（锁/设备/时间线） | `scripts/slm/mil_transfer_rounds_20261130.py --execute` |

复现：

```bash
python scripts/slm/mil_transfer_report_20261130.py            # 打表 + 重画本报告的图
python scripts/slm/mil_transfer_twin_bench_20261130.py --out <dir> --rounds 8 --device cuda
python scripts/slm/mil_transfer_refit_timing_20261130.py --session <twin_session> --out refit_cache.json
python scripts/slm/mil_transfer_refit_timing_20261130.py --session <twin_session> --out refit_nocache.json --no-cache
```

全部离线：不打开 SLM / CCD / 激光。
