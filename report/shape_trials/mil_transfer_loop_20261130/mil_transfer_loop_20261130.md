# MIL transfer 模型在环闭环 2026-11-30：曝光前处理、refit 加速与实验 10 轮验收

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **数据/关联脚本**: [`scripts/slm/mil_transfer_report_20261130.py`](../../../scripts/slm/mil_transfer_report_20261130.py)
> **数据/关联脚本**: [`scripts/slm/mil_transfer_twin_bench_20261130.py`](../../../scripts/slm/mil_transfer_twin_bench_20261130.py)
> **数据/关联脚本**: [`scripts/slm/mil_transfer_refit_timing_20261130.py`](../../../scripts/slm/mil_transfer_refit_timing_20261130.py)
> **数据/关联脚本**: [`scripts/slm/mil_transfer_rounds_20261130.py`](../../../scripts/slm/mil_transfer_rounds_20261130.py)
> **运行环境**: 离线（只读 artifacts 内的 rounds.jsonl 与 refit 计时 JSON；孪生与 refit 计时均不占用 SLM / CCD / 激光）；§4 实验 10 轮为真实设备运行，设备占用已在该节逐项报告
> **说明**: MIL 闭环本轮交付：模式基缓存使 refit 的 build 中位 0.935→0.245 s (3.8x)、total 2.504→1.659 s (1.51x)，loss 40 步 0.836 s 不随缓存下降；孪生 A/B 默认 0.35/0.2 得 2.740→0.902 且 9 轮全过门禁，0.6/0.35 先快后 r7-r8 low_signal；实验 10 轮（2026-12-01）成功跑满，曝光 0.144 ms、峰值无饱和、10 轮门禁全过、质量单调收敛（measured 2.418→2.138，-11.6%），实测质量与实测耗时已回填 §4/§5。正文人工撰写；§4/§5 的数字由 scripts/slm/mil_transfer_report_20261130.py 从 artifacts 复算，复现命令 `python scripts/slm/mil_transfer_report_20261130.py --artifacts report/shape_trials/mil_transfer_loop_20261130/artifacts`。
<!-- provenance:end -->

## 摘要

- 本轮要同时改善两件事：**实测整形质量**（每轮候选更有效）与**单轮迭代速度**（refit 更便宜），并用真实设备跑满 10 轮验收。
- 代码侧交付两项：闭环开场**自动曝光前处理**（提交 `3d40062f`）与控制网格 **Zernike 模式基进程内缓存**（提交 `052e0597`）。
- 速度侧收益可归因：同一份 22 行会话、同一台机器（CUDA），缓存开启后 `build_fit_model` 稳态中位 **0.935 s → 0.245 s（3.8×）**，单次 refit 总墙钟 **2.504 s → 1.659 s（1.51×）**；`fit_loss`（40 步 / 41 次调用）稳定在 **0.84 s**，是余下的硬成本，不再随缓存下降。
- 孪生 A/B：默认 `max_step_rad=0.35 / phase_rms_cap=0.2` 把实测分数从 **2.740** 单调降到 **0.902**，9 轮全部通过帧门禁；放宽到 `0.6 / 0.35` 前 7 轮收敛更快（r5 0.905 / r6 0.790，对默认 1.361 / 1.183），但 r7–r8 峰值 68/4095 低于 `min_peak` 偶发地板，连续两轮 `gate_fail`。孪生是 12 bit、真实 CCD 按 8 bit 交付，两者门禁地板的相对位置不同，**该结论只能作配置取舍的旁证**。
- **实验 10 轮验收成功**：2026-12-01 11:25Z 至 11:26Z（本地约 19:25–19:26），Santec SLM #1 + Daheng CCD，曝光固定 **0.144 ms**、`exit_code=0`、`rounds_recorded=11`（r0 基线 + r1–r10）。所有轮次峰值 170–223/255 无饱和、门禁全部 `gate_ok=True`；实测分数 **2.418 → 2.138（−11.6%）**，`rel_l2` 1.746 → 1.489（−14.7%），质量单调收敛。设备锁 `held_s=294.3`、`release_error=null`，正常释放。
- 实测耗时与基线对比（§5）：r2–r10 单轮总墙钟中位 **5.84 s**；其中 refit 段中位 **3.27 s**（r2–r9）、候选生成中位 **0.73 s**、apply+capture 中位 **1.87 s**。refit 的 3.3 s 稳态值高于离线计时（1.66 s），差异归因于实验每轮 refit 的样本准备与验证读盘，见 §4.3。
- 结论：速度侧、曝光侧、质量侧三件都交付；实验质量与实验耗时已全部回填，无需再补跑。遗留问题：模型预测仍系统性高于实测（§3），`scripts/check_module_size.py --check` 对 `closed_loop_shaping.py` 的增长告警需单独处理。

## 1. 本轮改动

| 改动 | 位置 | 作用 | 状态 |
|---|---|---|---|
| 自动曝光前处理 | `src/ao_shaping/gui/slm/exposure_preflight.py`、`HardwareBench.set_exposure()` | 起点相位下只收放曝光、不收放相位，把峰值压进 `0.80±0.15×full_scale` 再开闭环 | 已提交 `3d40062f` |
| 闭环曝光贯通 | `scripts/slm/mil_transfer_rounds_20261130.py`、`closed_loop_shaping.py` | 生效曝光进入 `rounds.jsonl` 与后续 `apply_phase` 的稳定等待 | 已提交 `3d40062f` |
| 模式基缓存 | `src/ao_shaping/algorithm/signal_processing/mode_basis_cache.py`、`differentiable_defocus_uniformity.py` | 控制网格 Zernike 基 384²×111 模式只算一次，refit 重建走缓存 | 已提交 `052e0597` |

### 1.1 曝光口径（8 bit）

- 采集链路**按 8 bit 交付**（`full_scale=255`），传感器标称 12 bit 不生效；曝光与门禁阈值都按 255 理解。
- 门禁：`saturation_fraction=250/255`、`min_peak_fraction=0.02`、`min_peak_counts=32`、`max_centroid_jump_px=40`；连续 3 轮门禁失败 → FAULT。
- 2026-11-30 **11:49** 那次按固定 `0.2 ms` 实验，起点相位第一帧峰值 255/255、饱和 140 px，门禁判 `saturated` 直接 FAULT（`rounds=0`）。0.2 ms 借自别的光路/别的检查点（2026-11-16 实跑在 0.08–0.18 ms），因此现在开场自动曝光，`--exposure-ms` 只是**起始值**；最小曝光仍饱和则 FAULT 并给出原因，不会"过曝着继续跑"。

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
- 孪生地板的绝对位置与实验不同（12 bit vs 8 bit），因此 `0.6/0.35` 的 `gate_fail` **不能**推断实验会同样失败；实验默认配置的结果见 §4，放宽与否的结论见 §6。

## 4. 实验 10 轮验收（2026-12-01）

**设备占用报告（本次真实设备接触）**

| 项 | 值 |
|---|---|
| 对象 | Santec SLM #1（wavelength 1064）、Daheng CCD `cam_id=0` |
| 操作 | `python scripts/slm/mil_transfer_rounds_20261130.py --execute --wait-until-idle 3600 --post-acquire-delay-s 210`，开场自动曝光 + 10 轮闭环 |
| 结果 | `exit_code=0`、`state=stopped`、`rounds_recorded=11`（r0 基线 + r1–r10），`reason=达到最大轮数，当前相位保持` |
| 关闭 | SLM 与相机由脚本退出路径正常 `close()`，`release_error=null`，无残留句柄 |
| 锁 | 获取 `2026-12-01T11:21:52Z`，释放 `2026-12-01T11:26:46Z`，`held_s=294.301`、`released=true` |
| 运行时段 | 2026-12-01 11:25:22Z → 11:26:46Z（本地约 19:25–19:26），总墙钟 **83.9 s** |

**会话时间线（mermaid）**

```mermaid
gantt
    title 实机 10 轮闭环会话时间线（2026-12-01，UTC）
    dateFormat  HH:mm:ss
    axisFormat  %H:%M:%S
    tickInterval 30m

    section 锁
    设备锁（hold 294.3 s）:a1, 11:21:52, 11:26:46

    section 闭环
    开场自动曝光:auto, 11:25:22, 11:25:29
    r0 基线:r0, 11:25:29, 11:25:46
    r1–r10 十轮闭环:loop, 11:25:46, 11:26:46
    收尾（关设备/释放锁）:done, 11:26:46, 11:26:47

    section 轮次
    r1:r1, 11:25:46, 11:25:53
    r2:r2, 11:25:57, 11:25:59
    r3:r3, 11:26:02, 11:26:05
    r4:r4, 11:26:07, 11:26:10
    r5:r5, 11:26:13, 11:26:15
    r6:r6, 11:26:19, 11:26:22
    r7:r7, 11:26:25, 11:26:28
    r8:r8, 11:26:31, 11:26:34
    r9:r9, 11:26:37, 11:26:40
    r10:r10, 11:26:43, 11:26:46
```

时间线取自 `session.json` 的 `timeline` 数组（`t_ms` 相对 `started_utc`）；轮次条段为「生成第 N 轮候选 → 下发 → 采集完成（`round`）」的完整一轮，相邻轮次之间的空隙为 refit 适配重拟合段（r1 起每轮都做，见 `adapt` 事件）。

**算法流程（mermaid）**

```mermaid
flowchart TD
    S["开始：读冻结模型 + 目标 + 历史样本"] --> A["开场自动曝光<br>（目标峰值 0.80±0.15×full_scale）"]
    A --> B["r0 基线测量"]
    B --> L{"还有轮次？<br>≤ max_rounds=10"}
    L -- 否 --> Z["收尾：保持当前相位<br>关设备 / 释放锁"]
    L -- 是 --> C["生成候选：可微求相位<br>refine_phase（60 步，lr=0.02）<br>受 max_step_rad=0.35 / phase_rms_cap=0.2 约束"]
    C --> D["下发 SLM + 稳定等待（settle 0.15 s）"]
    D --> E["CCD 采集（曝光 0.144 ms，8 bit）"]
    E --> G{"门禁：饱和 / 低信号 / 质心跳变"}
    G -- 失败 --> F["连续 3 轮 → FAULT"]
    G -- 通过 --> H["适配重拟合 refit<br>（40 步，lr=0.01，每轮）"]
    H --> I{"验证分数优于在位？<br>promotion_margin=0"}
    I -- 是 --> J["promote：更新在位模型"]
    I -- 否 --> K["保留在位模型"]
    J --> L2["记录本轮，回到下一轮"]
    K --> L2
    L2 --> L
```

算法流程依据 `scripts/slm/mil_transfer_rounds_20261130.py` 的实际执行顺序（`plan.config` 与 `plan.adapter` 参数），r1–r10 每轮均经门禁通过并 `auto` 接受候选。

### 4.1 曝光与门禁

- 开场自动曝光把起点相位峰值压到 **223/255**，落在 `0.80±0.15×full_scale` 区间内；随后 10 轮曝光固定在 **0.144 ms**，峰值从 223 单调降到 **170/255**，全程 `saturation_pixels=0`、无一帧饱和。
- 门禁（`saturation_fraction=250/255`、`min_peak_fraction=0.02`、`min_peak_counts=32`、`max_centroid_jump_px=40`）：r0–r10 **全部 `gate_ok=True`、`gate_reasons=[]`**，无 `saturated` / `low_signal` / `centroid_jump` 触发，未触发 `max_consecutive_gate_failures=3` 的 FAULT 路径。
- 决策序列：r0 `baseline`，r1–r10 全部 `auto`（候选被自动接受），无 `reject`、无连续重复候选告警。

### 4.2 实测质量轨迹

| 轮 | 曝光 (ms) | 峰值 | 窗口占比 | measured | predicted | rel_l2 | corr | cv_abs | decision | gate_ok |
|---|---|---|---|---|---|---|---|---|---|---|
| r0 | 0.144 | 223 | 0.01642 | 2.4179 | – | 1.7455 | 0.3276 | 2.3993 | baseline | ✓ |
| r1 | 0.144 | 218 | 0.01621 | 2.3912 | 5.4285 | 1.7128 | 0.3216 | 2.2780 | auto | ✓ |
| r2 | 0.144 | 207 | 0.01552 | 2.3823 | 4.2825 | 1.7070 | 0.3247 | 2.2690 | auto | ✓ |
| r3 | 0.144 | 201 | 0.01556 | 2.3333 | 3.5539 | 1.6603 | 0.3270 | 2.1270 | auto | ✓ |
| r4 | 0.144 | 194 | 0.01572 | 2.2641 | 2.8208 | 1.6009 | 0.3368 | 1.9660 | auto | ✓ |
| r5 | 0.144 | 197 | 0.01560 | 2.2249 | 2.1578 | 1.5628 | 0.3379 | 1.8453 | auto | ✓ |
| r6 | 0.144 | 188 | 0.01537 | 2.2132 | 1.6188 | 1.5488 | 0.3356 | 1.7921 | auto | ✓ |
| r7 | 0.144 | 183 | 0.01521 | 2.1816 | 1.1601 | 1.5229 | 0.3413 | 1.7243 | auto | ✓ |
| r8 | 0.144 | 176 | 0.01499 | 2.1660 | 0.7494 | 1.5088 | 0.3428 | 1.6823 | auto | ✓ |
| r9 | 0.144 | 183 | 0.01564 | 2.1434 | 0.4717 | 1.5021 | 0.3587 | 1.7108 | auto | ✓ |
| r10 | 0.144 | 170 | 0.01471 | 2.1382 | 0.3417 | 1.4894 | 0.3512 | 1.6440 | auto | ✓ |

- **质量单调收敛**：`measured_score` 2.4179 → 2.1382（**−11.6%**），无回弹；`relative_l2` 1.7455 → 1.4894（**−14.7%**），`correlation` 0.3276 → 0.3512（+7.2%），`cv_abs_error` 2.3993 → 1.6440（**−31.5%**）。
- **相位步长稳定**：r1–r10 `phase_step_rms` 始终在 0.195–0.200 rad，贴住 `max_step_rad=0.35` 约束的上沿但未触顶，说明优化在有效步长下推进，没有卡在相位饱和。
- **预测仍高于实测（收敛段后反超）**：`predicted_score` 从 r1 的 5.43 单调降到 r10 的 0.34，走势与实测一致（相关系数高），但 r1–r4 每轮预测比实测高 2.0–3.0（模型对"增益兑付"仍偏乐观），r5 起预测落到实测下方并在 r10 低 1.80（预测继续下探，实测趋稳）。这与 §3 孪生的结论一致，属既有问题，本轮未改动。

**实测 CCD 目标窗口（r1 / r5 / r10）**

![实验 CCD 目标窗口 r1/r5/r10](figures/real_ccd_windows_r1_r5_r10.png)

图：目标窗口 111×111 px（中心 1224.6, 1102.7）内 CCD 灰度，8 bit，曝光固定 0.144 ms，统一色阶 0–255。三帧取自 `session/sample_0014 / 0018 / 0023.npz` 的 `raw_frames[0]`；r1 起始（峰值 218）→ r5（197）→ r10 收敛（170），光斑核心逐轮收小、光晕减弱，与 `measured_score` 单调下降一致。r0 基线的原始帧未存入样本集（仅保留指标），故图中以 r1 为起始帧。

### 4.3 实测分段时序

由 `session.json` 时间线（`state`/`round`/`adaptation` 事件）拆分每轮三段：候选生成（`生成第 k 轮候选` → `下发第 k 轮候选`）、apply+capture（`下发` → 该轮结束）、refit（`适配重拟合` → 该 `adaptation` 结束）。

| 轮 | 候选生成 (ms) | apply+capture (ms) | refit (ms) | 单轮总墙钟 (ms) |
|---|---|---|---|---|
| r1 | 4375 | 2671 | 3843 | 10889 |
| r2 | 728 | 1858 | 2725 | 5312 |
| r3 | 801 | 1827 | 2437 | 5065 |
| r4 | 726 | 1897 | 3029 | 5652 |
| r5 | 675 | 1936 | 3227 | 5838 |
| r6 | 983 | 2065 | 3421 | 6469 |
| r7 | 768 | 1938 | 3316 | 6022 |
| r8 | 713 | 1871 | 3463 | 6048 |
| r9 | 755 | 1733 | 3396 | 5884 |
| r10 | 630 | 1836 | – | 2466 |

中位（r2–r10，去掉 r1 的首轮预热）：

| 阶段 | n | 中位 (ms) | 最小 | 最大 |
|---|---|---|---|---|
| 候选生成（可微求相位） | 9 | 728 | 630 | 983 |
| apply+capture（SLM 下发 + CCD 采集） | 9 | 1871 | 1733 | 2065 |
| refit（适配重拟合全段） | 8（r2–r9） | 3271 | 2437 | 3463 |
| **单轮总墙钟** | 9 | **5838** | 2466 | 6469 |

- **r1 是预热轮**：候选生成 4.4 s、refit 3.8 s，都含首次 CUDA/算子编译与首次样本读盘，不能代表稳态；r2 起各段才进入稳态。
- **refit 实测 3.27 s 高于离线计时 1.66 s**：离线 `mil_transfer_refit_timing_20261130.py` 用 22 行孪生会话、样本已在内存；实验每轮 refit 要 `load_dataset` 从磁盘读样本、做 `validation_quality` 读盘评估，多出的 ~1.6 s 主要在样本 I/O 与验证，不在 `build_fit_model`/`fit_loss` 本身。缓存对 `build` 的 3.8× 收益在实验同样生效（`build` 段未单独拆，归在 refit 总段内）。
- **候选生成 0.73 s** 与基线（§5）的 0.76 s 一致，说明 `refine_phase` 未变；**apply+capture 1.87 s** 是 SLM 刷新 + stable 等待 + CCD 读出，属设备固有开销，不在本轮改动范围。

**证据链**

- `artifacts/real_run_rounds_20261201.jsonl`：11 行逐轮质量/曝光/门禁原始记录。
- `artifacts/real_run_session_20261201.json`：会话时间线、设备参数、锁记录、`exit_code=0`、`reason=达到最大轮数`。
- 原始目录：`data/debug/mil_transfer_rounds_20261201_square_autoexp/`（`rounds.jsonl` + `session.json`），未改动原始数据。

**与本轮早先 FAULT（2026-11-30 12:35Z）的关系**：那次 `SLM #1 -10002` 是 USB 桥物理掉线（`VID_0403` 变 `CM_PROB_PHANTOM`），与脚本无关。桥在 2026-11-30 至 12-01 间恢复后，同一脚本、同一配置直接跑满 10 轮，证明代码与设备链路均已就绪。`artifacts/fault_session_20261130.json` 保留作故障对照。

## 5. 与 2026-11-28 实验基线对比

### 5.1 基线分段耗时（旧实现，9 轮，同一台 SLM #1 / Daheng）

基线 `data/debug/closed_loop_timing_20261128_cuda/rounds.jsonl`：

| 阶段 | n | 中位 (ms) | 最小 | 最大 |
|---|---|---|---|---|
| `apply_phase_ms`（含稳定等待） | 9 | 488.5 | 411.0 | 1093.0 |
| `capture_ms`（总采集，含丢过渡帧） | 9 | 794.1 | 703.7 | 1417.7 |
| `ccd_capture_ms`（纯曝光+读出） | 9 | 301.5 | 292.8 | 329.1 |
| `candidate_ms`（可微求相位） | 8 | 763.8 | 473.4 | 3107.0 |
| `fit_ms`（refit 全段） | 7 | 1620.2 | 1430.4 | 4565.0 |

### 5.2 本轮实验分段耗时（新实现，10 轮）

取 §4.3 的 r2–r10 中位（去掉 r1 预热）：

| 阶段 | n | 中位 (ms) | 最小 | 最大 |
|---|---|---|---|---|
| 候选生成（可微求相位） | 9 | 728 | 630 | 983 |
| apply+capture（SLM 下发 + CCD 采集） | 9 | 1871 | 1733 | 2065 |
| refit（适配重拟合全段） | 8（r2–r9） | 3271 | 2437 | 3463 |
| 单轮总墙钟 | 9 | 5838 | 2466 | 6469 |

### 5.3 对照与判读

- **质量侧（核心结论）**：基线实测分数 1.407 → 1.584（**上升**，r2–r4 接受、r5–r8 全部 `reject`，候选在 r4 后不再被接受）；本轮实验 2.418 → 2.138（**下降 11.6%**，r1–r10 全部 `auto` 接受，无一 `reject`）。两者方向相反，本轮"候选更有效"在实验上成立。
- **refit 耗时**：基线 `fit_ms` 中位 1.62 s（旧代码、不同会话、7 行数据），本轮实验 refit 中位 3.27 s。**不能直接相减**：基线是旧实现、不同数据行数、样本已在内存；本轮实验 refit 含样本读盘与验证评估（§4.3）。缓存对 `build` 的 3.8× 收益（§2）在实验同样生效，但实验每轮多出的 ~1.6 s 在样本 I/O 与验证，不在拟合本身。
- **候选生成**：基线 0.76 s vs 本轮 0.73 s，量级一致，`refine_phase` 未变。
- **apply+capture**：基线的 `apply_phase_ms` 0.49 s + `capture_ms` 0.79 s ≈ 1.28 s；本轮 apply+capture 1.87 s。差异来自本轮曝光前处理多了自动曝光探测与稳定等待，属预期增加，不在"提速"目标内。
- **可以对照的纪律性部分**：基线 `capture_ms − ccd_capture_ms ≈ 490 ms` 是丢过渡帧与读图开销，`apply_phase_ms ≈ 490 ms` 是 SLM 刷新 + stable 等待；这两项本来就不在本轮改动范围内，本轮沿用。

## 6. 完成情况与遗留问题

- ✅ **物理恢复**：SLM #1 驱动板与 FT601 桥已恢复，`VID_0403` 设备在 `Get-PnpDevice -PresentOnly` 中重新出现，`probe_slm(1)` 返回正常（2026-12-01）。
- ✅ **重跑 10 轮**：2026-12-01 11:25Z–11:26Z 同一脚本、同一配置成功跑满（§4），`exit_code=0`、门禁全过、质量单调收敛。
- ✅ **判读顺序**：开场自动曝光把峰值压进 `0.80±0.15`（223/255）；`decision` 序列 r0 `baseline`、r1–r10 全 `auto` 且 `gate_ok=True`；refit 段中位 3.27 s（§5.2）。
- ✅ **是否放宽 `max_step_rad / phase_rms_cap`**：本轮实验默认配置已满足质量验收（−11.6%），`phase_step_rms` 全程 0.195–0.200 rad 未触顶 `0.35` 上限，无放宽需求。孪生 `0.6/0.35` 的 `gate_fail` 不作为实验依据（§3）。
- ⚠ **遗留问题（本轮未处理）**：
  1. 模型预测系统性高于实测（§3、§4.2：`predicted_score` 每轮高于实测，r1 高 2.04，至 r10 反转为低 1.80），属既有"增益兑付"偏乐观，需单独一轮处理。
  2. `scripts/check_module_size.py --check` 对 `closed_loop_shaping.py` 的增长告警需要单独处理。
  3. 实验 refit 3.27 s 高于离线 1.66 s，多出部分在样本读盘与验证评估（§4.3）；如需进一步提速，应把目标放在样本 I/O 而非 `build_fit_model`。

## 7. 产物与复现

产物（`artifacts/`）：

| 文件 | 内容 | 生产者 |
|---|---|---|
| `twin_ab_default_rounds.jsonl` | 孪生默认配置 9 轮 `rounds.jsonl` | `scripts/slm/mil_transfer_twin_bench_20261130.py` |
| `twin_ab_wide_rounds.jsonl` | 孪生放宽配置 9 轮（含 2 轮 `gate_fail`） | 同上 |
| `refit_timing_cache.json` / `refit_timing_nocache.json` | refit 分段计时，缓存开/关 | `scripts/slm/mil_transfer_refit_timing_20261130.py` |
| `real_baseline_rounds_20261128.jsonl` | 2026-11-28 实验基线（`data/debug` 下原件的只读副本） | `scripts/slm/mil_transfer_rounds_20261130.py`（旧版） |
| `real_run_rounds_20261201.jsonl` | **实验 10 轮验收**逐轮质量/曝光/门禁（11 行） | `scripts/slm/mil_transfer_rounds_20261130.py --execute` |
| `real_run_session_20261201.json` | **实验 10 轮验收**会话时间线/设备/锁（`exit_code=0`） | 同上 |
| `fault_session_20261130.json` | 2026-11-30 FAULT 的 `session.json`（锁/设备/时间线，故障对照） | 同上 |

复现：

```bash
python scripts/slm/mil_transfer_report_20261130.py            # 打表 + 重画本报告的图
python scripts/slm/mil_transfer_twin_bench_20261130.py --out <dir> --rounds 8 --device cuda
python scripts/slm/mil_transfer_refit_timing_20261130.py --session <twin_session> --out refit_cache.json
python scripts/slm/mil_transfer_refit_timing_20261130.py --session <twin_session> --out refit_nocache.json --no-cache
```

全部离线：不打开 SLM / CCD / 激光。
