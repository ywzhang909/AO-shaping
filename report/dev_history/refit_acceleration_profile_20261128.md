# 闭环 refit 加速：离线分解与方案（2026-11-28）

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **运行环境**: 离线
<!-- provenance:end -->

**范围**：`OnlineTransferAdapter.refit`（`src/ao_shaping/gui/slm/closed_loop_shaping.py:871`）的单次成本分解，
以及由此给出的加速方案与等价性口径。本轮**离线完成**，未占用 SLM / 相机 / 激光。
改动落在三处：计时脚本（A）、`closed_loop_shaping.py` 的 `refit` 与适配器载荷缓存（B、C）、
以及一条对应的计时脚本测试。**`fit.py` 未改**——它仍被其他车道持有（24 行 dirty，hunk 恰好压在
`load_dataset` 上），所以 C 走「适配器侧 `samples=` 缓存」而不是改 `load_dataset` 内部。

**数据源**：`data/debug/closed_loop_timing_20261127_refit1b`（manifest + `promoted_0021/frozen_parameters.json`），
13 行（9 训练 / 4 验证），`grid_size=640`，`span=4`，`AdaptationPolicy.iterations=40`。
离线脚本与产物在 `C:\Users\zhangh\AppData\Local\Temp\opencode\`：
`refit_profile_20261128.py`、`refit_device_profile_20261128.py`、
`refit_single_build_equiv_20261128.py`、`entry_same_device_20261128.py`、
`load_dataset_cost_20261128.py`、`load_dataset_prof_20261128.py`、
`payload_cache_benefit_20261128.py`、`refit_cache_equiv_20261128.py`（后者产出
`refit_cache_equiv_20261128.json`，是 B+C 的端到端证据）。

---

## 1 结论（先给裁定）

1. **refit1b 的 `fit_ms`（38.59 s → 77.75 s，占单轮 80%–90%）是 CPU 口径的产物，不是生产配置**：
   `scripts/slm/collect_closed_loop_timing_20261127.py:553` 把 `device="cpu"` 写死传给 `OnlineTransferAdapter`，
   注释给出的理由是「`refine_phase` 的 init/target 在 CPU，forward 必须同设备」。
   而 GUI 生产路径 `closed_loop_shaping_page.py:606` **不传 `device`** → `resolve_device(None)` → CUDA；
   且 `FrozenDefocusForward.total_phase_grid` 的 `_coerce`（`differentiable_defocus_uniformity.py:369-373`）
   会把 CPU 相位搬到模型设备，所以那条「必须同设备」的理由对冻结前向并不成立。
2. 同一份数据、同样的 40 次迭代、同样的参数轨迹下，**CUDA refit ≈ 7.44 s（预热）/ 17.28 s（含首次冷启动），
   CPU refit ≈ 58.50 s**，差 7.9×（预热）/ 3.4×（含冷启动）。逐迭代中位：70.4 ms vs 1297.1 ms（18.4×）。
3. 生产口径下 refit 里**仍可省的两块**是 `load_dataset` 与「候选/在位各建一次模型」，
   两项均已落地并逐位验证：单次构建两用（B）省 1.69 s；行载荷缓存（C）在 14 行会话上
   省 0.9–2.0 s（磁盘/内存态不同）。落地后 CUDA 口径单次 refit 实测 **4.33 s**（14 行、
   缓存热、含 B+C），对磁盘口径的 6.35 s 是 −32%，对 CPU 口径 58.50 s 是 13.5×。
4. 逐迭代内部**没有**可观的余量：forward 23.86 ms 占步时 70.4 ms 的 34%，`metrics` 只 1.26 ms，
   D2H 0.06 ms，batch 4/8/16 无差别（22.4 / 22.7 / 20.2 ms）。行掩码与 batch 调优作废。
5. **测量口径必须先进记录**：`session.json` 只记硬件（`slm_number` / `camera`），不记 torch 计算设备，
   所以 refit1b 无法自证跑在 CPU 上；这正是本次结论被误读的原因。
6. **实验重测（§2.3，cuda 口径、同数据同配置）**：有效对照只有 r02/r03，`fit_ms` 4565.0 / 3027.6
   对 CPU 口径 38592.4 / 46396.5（**8.5× / 15.3×**），`candidate_ms` 中位 6516.5 → 763.8（**8.5×**）。
   第 4 轮起 `adaptation=failed` 的根因**不是** A/B/C，而是种子载荷被实测轮次覆盖
   （`sample_0000.npz` 冲突，§3.G，已修 + 回归 + 离线重放验收）；失败轮的 1430–1741 ms 与本轮
   加速无关，据此作废「稳态 1620 ms / 37.7×」这一说法。
7. **修复后实验验收通过（§2.4 / §2.5）**：8 轮里 6 次 refit 全 `promoted`、无 `failed`；
   实测轮次从 `sample_0014.npz` 起，14 个种子载荷 sha256 与源数据集全等。
   同一批载荷在 CPU 配对复算，六次晋级判定逐字相同，`fit_ms` 中位 **50343.4 → 4860.1 ms（10.4×）**，
   这是加速倍数的正式口径；§2.3 的 8.5×/15.3× 降级为历史对照。

---

## 2 单次 refit 分解（13 行，40 迭代）

| 阶段 | CUDA | CPU |
|---|---|---|
| `load_dataset`（构建内部） | 1.27 s | 1.27 s |
| `build_fit_model` #1（候选） | 11.92 s（首次，含 CUDA context/JIT）/ 2.08 s（预热） | 2.02 s |
| 40 步训练循环 | 3.64 s（步中位 70.4 ms） | 54.34 s（步中位 1297.1 ms） |
| `build_fit_model` #2（在位） | 1.69 s | 1.67 s |
| 在位评估 `fit_loss`（no_grad） | 0.028 s | 0.468 s |
| `validation_quality` | < 0.01 s | < 0.01 s |
| **合计** | **17.28 s（冷）/ 7.44 s（预热）** | **58.50 s** |

逐迭代组件（CUDA，13 行，`refit_profile_20261128.py` 中位数）：`forward` 23.86 ms、`metrics`（全行）1.26 ms、
`fit_radiometry` 0.074 ms、D2H（全行）0.058 ms；余下 ~45 ms 是 backward + `optimizer.step` + clamp + entry 构造。
`conv2d` 为 0（该检查点无 `psf_kernel`）。

### 2.2 落地后实测（`refit_cache_equiv_20261128.py`，14 行会话副本，cuda）

`refit1b` 会话（`manifest.json` + 14 个 `sample_*.npz` + `promoted_0021/frozen_parameters.json`）
拷到临时目录后直接调用生产 `OnlineTransferAdapter.refit()`，四轮同一数据、同一检查点：

| 轮次 | 口径 | refit 耗时 |
|---|---|---|
| warmup | 首次调用（含 CUDA context/JIT） | 23.67 s |
| baseline | B 已生效、载荷走磁盘 | 6.35 s |
| cache-cold | B+C，缓存首次填充（仍解压 14 个 npz） | 5.22 s |
| cache-warm | B+C，载荷来自内存 | **4.33 s** |

同一脚本的四轮结果 `status` / `validation_score` / `incumbent_score` / `quality` / `detail`
全部逐位相同（`identical=true`），即 B+C 只改耗时、不改结论。

`load_dataset` 的 0.96–1.27 s 构成（cProfile）：zlib 解压 0.65 s（31 次数组读取，14 个 `sample_*.npz`，4.45 MB/个）、
`ndarray.mean` 0.51 s（13 次，把 `raw_frames` 的多帧平均成 float64）。**不是**落在磁盘 I/O 上：
`np.load` 打开全部 14 个文件只要 1.6 ms（npz 惰性解压），所以「换个更快磁盘」没有意义。

### 2.3 实验重测（CUDA 口径，2026-11-28 16:23:28–16:24:31 本地）

产物 `data/debug/closed_loop_timing_20261128_cuda`（`exit=0`、`state=stopped`、r00 基线 + r01–r08 共 9 条）。
与 `refit1b` 的**唯一**差异是计算设备（`--compute-device auto` → cuda）；`max_rounds=8`、`refit_every=1`、
`grid_size=640`、`step_iterations=60`、`span=4`、`exposure_ms=0.05`、`register_rejected_samples=true`
与同一检查点（`ab_session_20261124/refit_forward/frozen_parameters.json`）全部相同。

| 轮 | fit_ms CPU | fit_ms CUDA | 倍数 | candidate_ms CPU | candidate_ms CUDA | measured_score CPU | measured_score CUDA | adaptation CUDA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| r00 | — | — | — | — | — | 1.1906 | 1.4070 | — |
| r01 | — | — | — | 11634.4 | 3107.0 | 1.1107 | 1.3889 | — |
| r02 | 38592.4 | 4565.0 | **8.5×** | 5884.4 | 567.4 | 1.1582 | 1.3820 | promoted |
| r03 | 46396.5 | 3027.6 | **15.3×** | 7247.2 | 473.4 | 1.1035 | 1.3667 | promoted |
| r04 | 59626.7 | 1453.2 | 作废 | 6515.3 | 831.6 | 1.2059 | 1.2621 | failed |
| r05 | 61021.1 | 1430.4 | 作废 | 6517.8 | 825.2 | 1.1714 | 1.3689 | failed |
| r06 | 68614.4 | 1741.3 | 作废 | 8178.7 | 752.1 | 1.2874 | 1.3533 | failed |
| r07 | 69326.2 | 1488.5 | 作废 | 5685.4 | 775.4 | 1.3513 | 1.3003 | failed |
| r08 | 77752.2 | 1620.2 | 作废 | 5203.2 | 687.8 | 1.3157 | 1.5840 | failed |

**读法（只认有效对照）**：r02/r03 是唯一两轮 `adaptation=promoted`，`fit_ms` 4565.0 / 3027.6
对 CPU 口径 38592.4 / 46396.5，即 **8.5× / 15.3×**；`candidate_ms` 中位 6516.5 → 763.8（**8.5×**），
这部分与计算设备无关的采集/下发占时不变。r04–r08 的 CUDA `fit_ms`（1430–1741 ms）**不是加速证据**：
这五轮 refit 抛异常提前返回，没有跑完 40 次迭代；据此**作废**此前口头引用过的
「稳态 1620 ms / 37.7×」。失败根因是被覆盖的种子载荷，见 §3.G。

`measured_score` 是实际采集记录：CUDA 口径最低值为 r04 的 1.2621，较基线 1.4070 下降 10.3%。
但种子载荷从 round_01 登记起即存在覆盖，故整场不能作为修复后适配效果的验收证据；
r02/r03 的耗时也只说明旧数据登记行为下的运行成本，不能替代修复后的实验计时。

设备占用与释放：SLM #1 于 16:23:33 打开、16:24:31 关闭；大恒相机 `daheng:0` 同区间占用；
激光随光路常开，未单独改动。会话 `stopped`，两个设备均在进程退出前释放。

### 2.4 修复后实验验收（CUDA 口径，2026-11-28 17:59:11–18:00:40 本地）

产物 `data/debug/closed_loop_timing_20261128_fix_validation`。`session.json`：`exit_code=0`、
`state=stopped`、`rounds_recorded=8`、`reason=连续 5 轮候选未被接受，已停止`。
运行参数与 §2.3 逐项相同（`--max-rounds 8 --refit-every 1 --grid-size 640 --step-iterations 60
--span 4 --exposure-ms 0.05 --register-rejected-samples --compute-device auto`、同一检查点
`ab_session_20261124/refit_forward/frozen_parameters.json`、同一源数据集 `ab_session_20261124/capture`）；
**唯一差异是 `add_round` 的命名修复本身**。

| 轮 | decision | adaptation | measured_score | fit_ms | candidate_ms | capture_ms |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| r00 | baseline | — | 1.4340 | — | — | 748.1 |
| r01 | auto | — | 1.4128 | — | 5122.7 | 1226.0 |
| r02 | auto | promoted | 1.3458 | 5961.6 | 689.9 | 798.6 |
| r03 | reject | promoted | 1.3518 | 3757.7 | 1036.9 | 838.2 |
| r04 | reject | promoted | 1.4075 | 3973.7 | 1004.1 | 842.8 |
| r05 | reject | promoted | 1.3688 | 4250.5 | 797.2 | 901.9 |
| r06 | reject | promoted | 1.3783 | 5727.1 | 1348.2 | 893.7 |
| r07 | reject | promoted | 1.4790 | 5469.7 | 1009.3 | 852.6 |

**验收判据逐条核对**：

1. **命名隔离（硬指标）**：实测轮次写 `sample_0014.npz … sample_0020.npz`；14 个种子载荷与源数据集
   `data/debug/slm_transfer/ab_session_20261124/capture/` 对应文件 **sha256 全等 14/14**，零覆盖。
   `manifest.json` 里 `reference_start` / `ramp_*` / `probe_*` 行仍在原位，实测轮次 `source=closed_loop`。
2. **refit 不再失败**：6 次 refit 全部 `promoted`，无 `failed`。r01 的 refit 返回 `insufficient`
   （种子只有 3 训练 / 2 验证行），与生产首次调用的行为一致，不是失败。
3. **`detail` 落盘**：`session.json` 的 timeline 有 6 条 `kind=adaptation` 事件，逐条记录
   `验证分数 X 优于在位 Y`（0.4000/0.7993、0.3649/0.7564、0.7530/1.0677、0.7248/1.0380、
   0.7348/1.0186、0.8079/1.2128）。这正是 §3.G 里第一次实验丢掉的那条信息。
4. **停止原因**：r03–r07 的候选 `measured_score`（1.3518、1.4075、1.3688、1.3783、1.4790）
   全部劣于 r02 已接受的 1.3458，判据连续 5 次拒绝 → 正常停止，**不是** refit 失败。
   注意这条线内部：refit 每轮都晋级（验证分数更低即换检查点），但**候选实测分数逐轮变差**
   （1.3458 → 1.4790），§3.F 指出的「晋级判据低者优 ≠ 实测更优」在这条线上依然成立，未因本修复改变。

### 2.5 配对 CPU 复算（同一批载荷，跨设备判定等价）

为了给出**同批载荷**的加速倍数（而不是拿受污染旧运行的两轮做对照），把本场实测载荷在
`device="cpu"` 重放：`%TEMP%\opencode\refit_cpu_replay_fix_20261128.py`——14 行种子 → 逐轮
`refit()` → 登记该轮实测载荷（顺序与生产一致，round 1 的 refit 同样 `insufficient`）。

| 轮 | fit_ms CPU | fit_ms CUDA | 倍数 | 判定 CPU（detail） | 判定 CUDA（detail） |
| --- | ---: | ---: | ---: | --- | --- |
| r02 | 46091.0 | 5961.6 | 7.7× | 验证 0.4000 优于在位 0.7993 | 逐字相同 |
| r03 | 39427.4 | 3757.7 | 10.5× | 验证 0.3649 优于在位 0.7564 | 逐字相同 |
| r04 | 51455.2 | 3973.7 | 12.9× | 验证 0.7530 优于在位 1.0677 | 逐字相同 |
| r05 | 49231.7 | 4250.5 | 11.6× | 验证 0.7249 优于在位 1.0380 | 0.7248（末位差 1e-4） |
| r06 | 52609.3 | 5727.1 | 9.2× | 验证 0.7349 优于在位 1.0186 | 0.7348（末位差 1e-4） |
| r07 | 60807.4 | 5469.7 | 11.1× | 验证 0.8079 优于在位 1.2128 | 逐字相同 |

- **判定等价**：六次 `detail` 与晋级轮次全部相同，仅两轮在第 4 位有效数字差 1e-4（float32 末位）。
  即 cuda 加速不改变适配判定。
- **加速倍数（正式口径）**：中位 50343.4 ms → 4860.1 ms = **10.4×**；逐轮 7.7×–12.9×
  （中位 10.8×）；六轮合计 299.6 s → 29.1 s。
- §2.3 的 8.5×/15.3× 只在旧（受污染）运行里有两轮可比，**不再作为主口径**，保留为历史对照。

---

## 3 加速方案

### A 测量口径对齐生产（已落地，零生产改动）

`collect_closed_loop_timing_20261127.py` 增加 `--compute-device {auto,cpu,cuda}`，默认 `auto`
（= 生产行为：不传 `device` ⇒ `resolve_device(None)` ⇒ 有 CUDA 即 cuda），并把解析后的口径
写进 `config.compute_device` 与 `adapter.device`（`auto` 记为 `null`，表示「跟随默认解析」）。
`tests/ao_shaping/scripts/test_collect_closed_loop_timing_20261127.py::test_plan_doc_records_compute_device`
固化这条契约（原来的 `test_plan_doc_records_cpu_adapter_device` 断言的是被推翻的 CPU 口径）。

理由：现有全部闭环计时（`closed_loop_timing_20261127*` 六个目录）都来自这个脚本，
因此**生产口径的 refit 从未被测过**；在修好口径之前，任何「refit 占 80%–90%」的结论都不能用来定优化优先级。

### B refit 单次构建两用（已落地）

`OnlineTransferAdapter.refit` 原先为候选建一次模型、再为在位检查点建一次（两次 `build_fit_model`、
两次 `load_dataset`）。现在只建一次：`with torch.no_grad(): fit_loss(...)` 先取在位 entry 与分数，
再在同一实例上跑 40 步取候选。按表 2 计，CUDA 口径省 1.69 s / 次 refit。

等价性（`refit_single_build_equiv_20261128.py`，cuda 与 cpu 各跑一遍）：

| 判据 | 结果 |
|---|---|
| 40 步 loss 曲线 | 逐位相同（max abs diff 0.0） |
| 端点参数（d / origin / center / log_width / residual） | 逐位相同 |
| `best_entry["parameters"]` | 逐位相同 |
| candidate score / incumbent score | 完全相同 |
| 在位评估是否改动模型 | 否（评估后快照 == 新建模型快照） |
| entry 全字段 | 除 `timestamp_utc` / `monotonic_ns` 外全等（cuda、cpu 各自成立） |

### C 行载荷缓存（已落地，在适配器内，不动 `fit.py`）

`load_dataset(..., samples=...)` 早就支持内存载荷，但闭环从来没用过：每次 refit 都要重新解压
会话目录里全部 `sample_*.npz`。适配器现在自己留一份缓存：

* `add_round` 写完 npz 后**顺手**把同一份 `model_phase` / `raw_frames` 留在 `self._samples`（零额外 I/O）；
* 从 `source_dataset` 复制进来的开场标定行，在首次 refit 时按需从磁盘读一次；
* refit 把 `samples=self._samples_for_refit()` 交给 `build_fit_model`。

关键约束（写进代码注释）：

* **只留 `load_dataset` 真正读的键**（`model_phase` / `raw_frames` / `panel_gray` / `panel_phase`）；
  载荷里的大键 `frame`（241.9 MB）、`exposure_probe_frames`（90.7 MB）、`panel_gray` 之外的探针帧
  不参与拟合，留着只是白占内存。14 行实测常驻 **243.7 MB**（若留全量载荷是 576.3 MB）。
* **全量或不用**：`samples` 缺任何一行都会在 `load_dataset` 里 `KeyError`，所以不做部分缓存/淘汰；
  超过 `_SAMPLE_CACHE_MAX_BYTES`（768 MiB ≈ 44 行）就整场放弃缓存、回落磁盘读取。
* `add_round` 里 `phase` 是调用方数组，缓存前先 `np.array(..., copy=True)`，避免被原地改动污染。

收益（同一会话副本，`refit_cache_equiv_20261128.py`）：缓存热 4.33 s vs 磁盘 6.35 s（−2.02 s）；
单看解压那一环，`load_dataset` 从 1372.6 ms 降到 769.8 ms（−602.8 ms，14 行，见
`payload_cache_benefit_20261128.py`）。

### D 候选生成设备错配（A 口径暴露的生产 bug，已修）

把计算设备改回生产口径后，第一次 cuda 实验重测在第一轮候选就 fault：

```
state=fault  rounds=1
reason=运行异常：Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu!
```

根因：`refine_phase` 有 `device` 参数，但**没有任何调用方传它**。`forward()` 按
`FrozenDefocusForward(..., device=self.device)` 建模型，`self.device=None` 时该类自己解析成
cuda；而 `refine_phase` 把 `init` / `target_t` 建在 torch 默认的 CPU 上，第一步
`_pearson(predicted_cuda, target_cpu)` 就抛跨设备错配。也就是说：**只要机器有 CUDA，
生产 GUI 的实测闭环在 `adapt=true` 下第一轮候选就会 fault**——这条路径此前从未在 CUDA 上跑过，
被「计时脚本写死 cpu」掩盖了。

修法（两处，均不改计算式）：

* `FrozenDefocusForward` 增加公开属性 `device`（原来设备只存在 `_device` 里，调用方读不到）；
* `refine_phase` 在 `device is None` 时取 `getattr(forward, "device", None)`，
  显式传入仍然优先，没有该属性的假 forward 仍按 CPU（原有单测语义不变）。

回归测试：`test_refine_phase_follows_the_forward_device`（无 CUDA 时 skip）。

等价性（`refine_device_equiv_20261128.py`，真实检查点、`grid_size=640`、20 次迭代，
cuda 先预热一轮）：

| 量 | CUDA | CPU | 差 |
|---|---|---|---|
| 20 次迭代耗时 | 246.9 ms | 1834.2 ms | 7.43× |
| 端点相位 | — | — | 中位 0；99.99% 像素 ≤ 2.0e-5 rad；9 个像素 > 1e-4；最大 1.7e-3 rad |
| loss 曲线 | — | — | max abs diff 1.2e-4 |

最大偏差 1.7e-3 rad 相当于 0.27 个灰阶（2π/993 = 6.33e-3 rad，SLM 相位量化步长），
落在设备量化以下；占比 2/409600。判据沿用「跨设备只允许 float32 末位差」，
唯一的例外是优化轨迹在个别离散点上放大的差异，已量化到此量级。

**提交时发现的既存缺陷（非本轮引入）**：`da2c22b1`（feat(slm): register gate-passed
rejected rounds when enabled）让其后 HEAD 的 `closed_loop_shaping.py` **无法 `ast.parse`**
——`else:` 分支比 `else` 深一级，因为守卫行
`if config.register_rejected_samples and self.adapter is not None:` 被丢掉了，
而它的 body 连同缩进一起留着。也就是说 `da2c22b1` 之后 master 上该文件是**不可导入**的；
共享工作树里其他车道的 −540 行重构顺带把它修好了，所以这个缺陷在本地没有暴露，
只有按 hunk 提交本车道改动时才撞上（HEAD + 本车道 hunk 的 blob 仍不 parse）。
处理：把同一行守卫补进 D 提交的 blob（`0d42a663`），不取工作树其他 hunk；
`HEAD:closed_loop_shaping.py` 现在可 parse（`ast.parse` 通过、CRLF=0、无 BOM）。

### E 否决项

- **按 `train_mask` 行做 `metrics`/D2H 掩码**：全行只需 1.32 ms，占步时 1.9%，省 0.05 s / 次 refit。
- **batch 调优**：4/8/16 三档 22.44 / 22.66 / 20.16 ms，无单调收益；forward 是固定成本（FFT 网格）主导。
- **缩减迭代预算**：`best_step=38/40`，且 loss 非单调（step 9 回升到 0.658），砍迭代会直接丢掉最优解。
- **`copy.deepcopy(model)` 做在位快照**：`TypeError: cannot pickle 'module' object`，不可用；B 方案也不需要快照。

### F 与判据的相互作用（复核项）

加速后 refit 更便宜，会诱导把 `refit_every` 从 2 降到 1。但在 promotion 判据修好之前**不要降**：
refit1b 里候选 score 0.4981 优于在位 1.1467（`promotion_decision` 是「低者优」，`margin=0.01`）按判据晋级，
实测均匀度却从 −7.3% 劣化到 +13.5%。加速只改变频率，不改变判据对错；频率提高只会让错误晋级更频繁。

### G 种子载荷被实测轮次覆盖（实验重测暴露的生产 bug，已修）

**现象**：§2.3 的 cuda 口径重测从第 4 轮起 `adaptation=failed`，`fit_ms` 只剩 1430–1741 ms
（成功轮次 3028–4565 ms），`rounds.jsonl` 只记 `status` 不记 `AdaptationResult.detail`，
异常文本第一次是丢掉的。

**取证**：
1. 计时脚本的 timeline 现在把 `detail` 一并落盘（`session.json`，schema 不变；回归
   `test_adaptation_event_records_failure_detail`），下次实验不必再猜；
2. 更省的办法是先离线按生产顺序完整重放（`%TEMP%\opencode\refit_sequence_20261128.py`：
   14 行种子 + 逐轮 `forward()` → `refit()` → `add_round()`，cuda），**在同一轮（r04）复现同一失败**，
   异常文本为 `重拟合失败：nonfinite validation quality`。

**根因：样本文件名冲突。**
- `seed_from_source` 把源数据集的 14 行原样复制进会话目录，文件名是 `sample_0000.npz … sample_0013.npz`
  （1 个 `reference_start` + 8 个 `ramp_*` + 5 个 `probe_*`）。
- `add_round` 取号从 `_next_index = 0` 开始，于是 round_01 写 `sample_0000.npz` → **覆盖 `reference_start`**，
  round_02 覆盖 `ramp_x_64_-1`，round_03 覆盖 `ramp_x_64_+1`，以此类推。
- 适配器载荷缓存按**文件名**键（`_remember_sample` / `_samples_for_refit`），先到者占位：缓存里
  `sample_0000` 是 round_01 的实测帧，`sample_0001…0013` 是种子载荷。于是 round_02 的训练行、
  round_03 的验证行实际读到的都是 **ramp 载荷**。
- round_04 第一次把 ramp 载荷带进验证集，该行的 `correlation` 落到零方差除法
  （`np.corrcoef` 的 `invalid value encountered in divide`），`validation_quality` 判非有限并抛
  `nonfinite validation quality` → `status=failed`；round_05–08 每轮再加一个被顶替的行，继续失败。
- 同一污染也解释了 r02/r03 的晋级数字（候选 0.8447 vs 在位 1.1591）：在位基线用的
  `reference_start` 已经是 round_01 的实测帧，不是平场参考。**判据本身「低者优」的问题（§3.F）与它独立。**

**修复**（`closed_loop_shaping.py::OnlineTransferAdapter.add_round`）：取号时跳过已登记行与磁盘已占用的名字
（`taken = {row["file"] for row in self.rows}` + `while` 前进），种子行与实测轮次不再共用文件名。
回归测试 `test_adapter_round_files_do_not_overwrite_seeded_payloads`：种子 2 行 → 首个实测轮次拿到
`sample_0002.npz`，两个种子载荷字节不变。

**验收（离线，未再实验）**：同一重放脚本换成修复后代码，8 轮样本登记中的 **7 次 refit 均完成**
（r02–r08 全部 `promoted`，缓存键 1→21、约 450 MiB，未触发 768 MiB 上限），第 4 轮不再失败。
旧命名下同一脚本为 r02/r03 `promoted`、r04–r08 `failed`。这些是离线重放结果，不能代替新一场实验验收。
代价是实测轮次文件名从 `sample_0000` 起变成从 `sample_0014` 起；`promoted_NNNN` 仍按 `len(rows)`
命名，与文件编号无关，不受影响。

**验收（已实验，§2.4 / §2.5）**：

1. 实验 8 轮全部完成，6 次 refit 全 `promoted`、无 `failed`；实测轮次 `sample_0014` 起，
   14 个种子载荷 sha256 与源数据集全等（14/14）。
2. 同一批载荷在 CPU 重放，六次 `detail` 逐字相同、晋级轮次相同 ⇒ 加速不改变判定；
   `fit_ms` 中位 50343.4 → 4860.1 ms（10.4×）。
3. `AdaptationResult.detail` 已在 `session.json` 落盘（6 条 `kind=adaptation`），失败或晋级
   当场可查，不必再靠离线重放猜。
4. 未验收项：§3.F 的晋级判据（验证分数低者优是否等价实测更优）仍然开放——本品修复后
   候选实测分数逐轮变差（1.3458 → 1.4790），与本修复无关，建议单独立项。

---

## 4 跨设备等价性（口径 A 的验收依据）

同一数据、同一 40 次迭代、同一 lr/clamp：

| 量 | CUDA | CPU | 差 |
|---|---|---|---|
| loss 起点 | 1.4083008766 | 1.4083008766 | 0 |
| best loss（step 38） | 0.3843480647 | 0.3843481839 | 1.2e-7 |
| 端点 origin | [1229.8033447265625, 1105.9117431640625] | 同 | 0（逐位） |
| 端点 center | [830.5712280273438, 607.222412109375] | 同 | 0（逐位） |
| incumbent score | 1.1466630294 | 1.1466632185 | 1.6e-7 |

判据：跨设备只允许 float32 末位差，**不允许**出现 score 排序或晋级结论翻转。

候选生成（`refine_phase`）的跨设备对照见 §3.D：640 网格、20 次迭代，cuda 246.9 ms vs
cpu 1834.2 ms（7.43×），端点相位最大差 1.7e-3 rad（0.27 灰阶）。

---

## 5 两栏说明

- **对算法的改进：无计算式改动。** 前向、损失、radiometry、优化器、clamp 均未动；
  B 只改执行顺序（一次构建两用），C 只改数据装载的复用粒度，二者都以逐位等价为前提
  （四轮端到端 `identical=true`）。D 修正的是**执行设备错配**（同一公式换设备）：
  端点相位中位差 0、99.99% 像素 ≤ 2.0e-5 rad、最大 1.7e-3 rad（0.27 个 SLM 灰阶）。
- **对实验流程的改进：** ① 计时必须记录 torch 计算设备（现在只记硬件），否则 refit 成本会被高估 8×；
  ② 计时脚本的计算设备改为参数化并默认跟随生产（`auto`）；
  ③ 每次 refit 的模型构建数从 2 降到 1，行载荷只解压一次（14 行 243.7 MB 常驻，超 768 MiB 自动退回磁盘）；
  ④ 候选生成的设备口径纳入记录与验收：先前「计时脚本写死 cpu」让 GUI 的 cuda 候选生成逃过了验证，
  口径改回生产后第一轮就 fault，说明**口径不写清 = 生产路径没人测**；
  ⑤ 等价性验证固定在「同设备逐位 + 跨设备末位差」两条口径上，不再用「跑一次看结果差不多」验收；
  ⑥ 会话目录里种子行与实测轮次共用 `sample_NNNN.npz` 命名空间是流程缺陷（§3.G）：一次实验因此
     从第 4 轮起白跑 5 轮。现在取号跳过已占用名字，实测轮次从 `sample_0014` 起；
  ⑦ `AdaptationResult.detail` 进 timeline 落盘（`session.json`，schema 不变）：这次失败原因
     第一次实验时是丢掉的，靠离线重放同一顺序才拿到。以后失败当场可查。
  ⑧ 实验验收固定两条硬指标——**种子载荷 sha256 与源数据集全等**、**实测轮次起始编号在种子之后**：
     只看「跑完 8 轮」不够，污染数据上也能跑完 8 轮（§2.3 的 r02/r03 就是这样）。
  ⑨ 加速倍数改用**同批载荷的配对 CPU 复算**（§2.5，中位 10.4×），不再跨运行对比不同数据集的两轮；
     跨设备判定等价同时作为验收项（六次 `detail` 逐字相同）。

---

## 6 设备占用与提交状态

- 硬件：离线分解阶段未占用 SLM #1、大恒相机 `daheng:0`、激光；
  实验重测阶段（§2.3）按用户许可占用三者，时间线见该节。
- 硬件（修复后验收，§2.4）：按用户许可再次占用同一组设备。SLM #1 于 17:59:14 打开、
  18:00:40 关闭（`session.json` lock：09:59:11.10Z 获取、10:00:40.35Z 释放，`held_s=89.241`、
  `release_error=null`、`released=true`）；大恒相机 `daheng:0` 同区间占用；激光随光路常开，未单独改动。
  启动时 `DeviceLock` 报过一次 `bench device lock busy` 并等待，等待期内未下发相位。
  同一时段另有「多形状 pilot」车道串行使用同批设备（其 4 次运行 17:54–18:05），两场都经锁串行、
  无并发下发；光路被复用，故本场 `measured_score` 只作场次内部比较，不跨场次比较绝对值。
- 计算：使用本机 GPU（RTX 5080，`PYTORCH_CUDA_ALLOC_CONF` 上限 4096 MiB，`AO_CPU_THREADS=16`）
  做离线 torch 前向/反传计时，进程退出后释放；未取 `DeviceLock`（该锁只覆盖 SLM / 相机，不覆盖 GPU）。
- 自检：`compileall` + `ruff check` 通过；`test_closed_loop_shaping.py` **37 passed**（含新增
  `test_adapter_round_files_do_not_overwrite_seeded_payloads`）、`test_closed_loop_shaping_page.py` 18 passed、
  `test_collect_closed_loop_timing_20261127.py` 15 passed（含 `detail` 落盘回归）。
- 提交（本地，**未 push**）：按 hunk 拆成五个提交，工作树里其他车道的改动（`closed_loop_shaping.py`
  的 −540 行重构、`fit.py` 的 24 行、测试模块的 −226 行）一处未取：

  | 提交 | 内容 |
  |---|---|
  | `8279e162` | A：计时脚本 `--compute-device` + 其测试（`test_plan_doc_records_compute_device`） |
  | `0d42a663` | D：`FrozenDefocusForward.device` + `refine_phase` 设备跟随 + 回归测试 + `da2c22b1` 丢失守卫行的补回 |
  | `34ee3dae` | B/C：`refit` 单次构建两用 + 适配器行载荷缓存 |
  | `4bc5c892` | timeline 记录 `AdaptationResult.detail` + 回归 `test_adaptation_event_records_failure_detail` |
  | `8e0b2c74` | §3.G 命名冲突修复 + 回归 `test_adapter_round_files_do_not_overwrite_seeded_payloads` + 本文件与当日记录 |

- 修复后实验验收（§2.4 / §2.5）的文档提交：`19c3873d`（只含本文件，+85 行）。
  `agent_notes_20261128.md` 当时持有他车道未提交的「多形状 pilot」hunk，按
  `../../docs/dev/shared_worktree_git_playbook.md` §3 整文件让渡，本次未改动该文件。

  五个 blob 均 `ast.parse`（.py）通过、CRLF=0、无 BOM；`ruff check` 对本轮四个文件 exit 0；
  聚焦 pytest（`test_closed_loop_shaping.py` + `test_collect_closed_loop_timing_20261127.py`）
  `--import-mode=importlib` **52 passed**。
  索引侧构造 blob 的做法见 `../../docs/dev/shared_worktree_git_playbook.md`（本文件 §3.D 记录了按 hunk
  提交时撞上的 HEAD 不可解析缺陷）。`8e0b2c74` 用临时索引（`GIT_INDEX_FILE`）提交，主索引里
  其他车道已暂存的 48 个文件未被卷入；提交后已把这四个路径的主索引条目对齐到新 HEAD，
  工作树中他车道改动原样保留。
