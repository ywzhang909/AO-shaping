# 目标形状命令相位台架采集与离线复核（2026-12-09，run_20261209T032833Z）

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **数据/关联脚本**: [`scripts/slm/target_phase_bench_capture_20261209.py`](../../../scripts/slm/target_phase_bench_capture_20261209.py)
> **数据/关联脚本**: [`scripts/slm/target_phase_bench_offline_20261209.py`](../../../scripts/slm/target_phase_bench_offline_20261209.py)
> **数据/关联脚本**: [`scripts/slm/target_phase_bench_probe_width_recompute_20261209.py`](../../../scripts/slm/target_phase_bench_probe_width_recompute_20261209.py)
> **数据/关联脚本**: [`scripts/slm/target_phase_bench_diagnose_20261209.py`](../../../scripts/slm/target_phase_bench_diagnose_20261209.py)
> **数据/关联脚本**: [`scripts/slm/target_phase_bench_angular_20261209.py`](../../../scripts/slm/target_phase_bench_angular_20261209.py)
> **数据/关联脚本**: [`scripts/slm/target_phase_bench_generate_20261209.py`](../../../scripts/slm/target_phase_bench_generate_20261209.py)
> **数据/关联脚本**: [`src/ao_shaping/drivers/ccd/daheng/driver.py`](../../../src/ao_shaping/drivers/ccd/daheng/driver.py)
> **数据/关联脚本**: [`tests/ao_shaping/drivers/ccd/test_preserve_open.py`](../../../tests/ao_shaping/drivers/ccd/test_preserve_open.py)
> **运行环境**: 离线+硬件
> **说明**: 目标形状命令相位台架采集与离线复核：run_20261209T032833Z 第 20 帧触发硬停判 non-evidence，命令相位确实到达远场（逐像素帧差 max|Δ| 1770）但只造成零级光通量下降、未结构化成形为目标形状；并修复驱动 binning 持久寄存器 bug（非 preserve 打开显式复位 binning=1）。
<!-- provenance:end -->

**Bench capture of target-shape command phases and its offline re-analysis: A negative result (2026-12-09)**

---

## 摘要

本轮按冻结计划执行了一次台架采集（`run_20261209T032833Z`），目标是用「替代调制验证 → 计划 B 光瞳复核 → 冻结分母 → 计划 A 帧采集」得到机上可验收的 EE_ROI / 核心 CV 对比。采集在第 20 帧（`square_seed_zero`，`role=zero`，即计划 A 的第一帧）同时触发停止条件 1（`ee_roi_lt_0.5`，实测 0.311）与停止条件 2（`core_cv_gt_1.5`，实测 2.244），按预注册规则硬停（`CAPTURE_EXIT=2`），因此 **计划 A 只采到 square 一组 4 帧，其余 4 形状 × 2 变体未采，42 帧预算实际落盘 20 帧**。

离线复核给出三条并列观测：(i) 探针 Z4 A=1.0 rad 使峰值比掉到 0.797，但二阶矩全帧宽度比仅 1.00016——后者被 ~15 counts 均匀台基主导，**不构成"形状未变"的证据**，扣台基后核心 ROI（±110 px，48841 像素）宽度比 1.2067，说明 Z4 相位**确实局部改变了远场**；(ii) 计划 B 四条半平面随机相位刀刃扫描在 240 px 处只掉 0.0%–13.3%，剖面单调下降、**无硬边台阶**，与"240 px 硬边光瞳"的预期不符，四组两规则半径全部 `disagree=True`、判定**未收敛**；(iii) 逐像素帧差显示不同命令相位**确实改变了帧**（square zero vs self：`max|Δ|=1770`、核心 rms 362 counts），但改动集中在零级光斑的**光通量**（峰值 3932→2219，零级盘能量份额 5.14%→1.50%），而**形状类指标几乎不动**（窗内 EE 0.311→0.296、Pearson 0.344→0.551、二阶矩 865.9→862.3 px）。结论：写入的相位**到达了远场**，但被压成"把一部分光从零级搬走"的局部调制，**没有形成目标形状**；这既不是"面板没偏转"，也不是可交付的整形结果。

**关键词**：SLM 光束整形；目标形状；刀刃扫描；停止条件；逐像素帧差；非证据 run；驱动 binning 持久寄存器

---

## 1. 定性结论（先读）

1. **本轮 run 判 non-evidence。** `hard_stop` 在第 20 帧（计划 A 第 1 帧）触发，只覆盖 square 一组；**禁止**把它写成"实测 EE/CV 对比"，**禁止**把计划 B 的四档半径当光瞳标定，只能作为"未收敛"证据。
2. **本轮无任何可用于机上验收的 EE_ROI / 核心 CV 对比，相对 transfer 基线的对比因此未取得。**
3. 另一条硬件车道独立测到同症状：全屏 blaze（period 32，理论位移 231 px）实测质心只动 ≤3 px。本轮的平面-rel 扫描也支持"命令相位基本没有进入远场（作为可分辨的偏转）"这一结论——但见 §6：本轮的逐像素帧差表明相位**确实进了远场**，只是幅度/空间结构被压扁。两件事都是实测，需要在 §6 的机制假设下统一解释。
4. 本轮采集暴露并已修复一个**设备持久寄存器型驱动 bug**（binning 残留 2 使全帧请求被静默缩半），这是 `run_20261209T031634Z` 崩溃的直接原因，已配无硬件回归测试（§7）。

---

## 2. 锁与并发

- 权威锁：`%TEMP%\ao_shaping\device_mutex\bench.lock`，采集开始时 take，全程持有，每阶段前 `concurrency.check(...)` 复核，结束/异常均在 `finally` 中 release。run 结束时日志确认已释放；SLM 日志 `成功关闭SLM #1`。
- 并发哨兵：仓库根 `bench.lock` 属他车道文件，**不删不抢**，只记录基线（`concurrency.repo_root_bench_lock_baseline = null`，即采集时仓库根无 `bench.lock`）。采集期间若该文件出现或变化，预注册规则为"停手回报"；本轮未发生。
- 本轮**不再申请硬件时间**：台架已交给另一条 lead 的硬件车道做判别实验（延时/显示），本线在收到结论前不并发、不开设备、不占锁。本报告全部数值来自已落盘文件。

## 3. 设备占用与释放

- 单次 open（相机 + SLM #1），`Santec` 以 1064 nm、`video_mode=0` 打开；单进程一次 open 完成探针、计划 B、冻结分母、计划 A 四阶段，内部 fail-fast。原因：SLM #1 背靠背 open/close <200 s 会假死（`ReadSU=-1000`，只能手动重启）。
- 结束时：`opened_device` 上下文退出 → 相机 stream off、SLM `Close` 成功；权威锁 release 成功。本轮结束**设备全部释放**。
- 今日 03:28 之后本线**不再碰硬件**。

## 4. 门控项 / 信息项

来源：`data/debug/.../slm_precheck/20261209T011406Z/`（只读预检）。

| 类别 | 项 | 结论 |
|---|---|---|
| 门控 | `SLM_Ctrl_Open/Close=0` | 通过 |
| 门控 | `slm_released=True` | 通过 |
| 门控 | `bench_lock` 状态 | 通过（权威锁 take 成功） |
| 门控 | `residual_processes=0` | 通过 |
| 门控 | 寻址表 128/128 | 通过 |
| 门控 | `fingerprint` / `addressing_fingerprint` 已记录 | 通过 |
| 信息 | `identity.display_info` | 失败：`display number not resolved`。**不阻断，但不得当作预检通过**，仅记录 |
| 信息 | `state.displayed_memory_number` | `status=1`、值 `null`。同上，仅记录 |

预检语义：`slm_released=False` / `Close=None` 是"未成功 open ⇒ 无成功句柄可释放"的派生结果，不代表硬件健康；本轮预检的 `slm_released=True` 来自前一次成功 open 的会话，不能外推为设备健康证明。

## 5. 探针调制验证实测

### 5.1 全帧 run（本报告唯一用于数字的探针）

- 曝光：配置初值 0.15 ms；平场 attempt0 0.15 ms 峰值 4095/4095（**饱和**），attempt1 0.05 ms 峰值 2313/4095（采用）。探针实际曝光 **0.05 ms**、峰值 **2211/4095**，不饱和。
- 坐标：全帧 `1944×2592`、uint16 12-bit，`create_phase_from_array` 输出 uint16 灰度 0–1023。
- 指标（`optical_path_record.json`）：`centroid_delta = 0.5205 px`、`peak_ratio = 0.7973`、`return_to_baseline = 0.2106 px`、全帧二阶矩宽度比 `1.00016`。
- 补算（`optical_path_record.json` → `probe.metric.width_recompute`）：扣台基（15 counts，取 `probe/00_dark_pedestal.npy` 中值）后全帧比 **1.00285**；核心 ROI ±110 px（48841 px）扣台基比 **1.2067**（<±60:1.219，<±80:1.236，<±150:1.151，<±200:1.083）。
- **读数**：全帧宽度比对 Z4 不敏感（台基铺满 1944×2592，r² 加权主导），**不作为"无变化证据"**；扣台基核心 ROI 宽度增大 ~21%，说明 Z4 相位确实调制了远场。

### 5.2 binning-2 崩溃 run（仅作对照，不进任何分母）

`run_20261209T031634Z`（binning 2，972×1296 探针，用户 2026-12-09 复核）：峰值比 0.7532、质心位移 0.1646 px、回零位 0.1246 px、峰值 1847/4095。

- 该 run 帧为 binning 2（半分辨率），**像素尺度差 2 倍**，不得进入冻结分母、计划 B 半径或任何几何量。此处仅说明"前后两次 run 均不饱和且都能测到调制"。
- 两 run 探针指标不同（0.7973 vs 0.7532、0.5205 vs 0.1646 px），来源是分辨率与光斑采样差异，不是设备状态漂移结论。

### 5.3 探针判据的硬化（见 §10）

旧判据 `pass = (local modulation visible)` 在 `peak_ratio < 1` 时即判通过；本轮即 `pass=True`（0.797）。**这是错的判据**：它只证明"局部调制存在"，不证明"相位被全局执行"。修订后的判据见 §10。

## 6. 三条并列观测与机制

### 6.1 观测 A：计划 B 刀刃扫描（平面坐标）

计划 B 的扫描在**面板坐标**进行：`mask = xx < t`（x 轴）或 `yy < t`（y 轴），掩膜内是随机相位、掩膜外是 0 相位；`t` 从 60 到 1920（x）/ 60 到 1200（y），32 档。每档 `display_and_average(n_frames=3)` 后，在平场质心 `(960,600)` 附近取 `core_fraction(r=120)`，再除以平场 `f0`。

实测（`profile_rel`，1728×... 完整表见 `offline_analysis.json`）：

| 曝光 | 轴 | 60 px 处 | 1920/1200 px 处 | 240 px 处 | 全段掉幅 | 形态 |
|---|---|---|---|---|---|---|
| 0.05 ms | x | 0.9778 | 0.7512 | 0.9571 | 0.2266 | **单调下降，无台阶** |
| 0.05 ms | y | 0.8745 | 0.7247 | 0.8671 | 0.1498 | **单调下降，无台阶** |
| 0.15 ms | x | 1.0034 | 0.7805 | 1.0059 | 0.2229 | **单调下降，无台阶** |
| 0.15 ms | y | 0.9848 | 0.7789 | 0.9770 | 0.2059 | **单调下降，无台阶** |

0.05 ms x 全表：

```
 60 0.9778  120 0.9673  180 0.9496  240 0.9571  300 0.9572  360 0.9355
420 0.9278  480 0.9409  540 0.9299  600 0.9351  660 0.9146  720 0.9016
780 0.8895  840 0.8522  900 0.8477  960 0.7931 1020 0.7994 1080 0.8068
1140 0.8015 1200 0.7754 1260 0.7644 1320 0.7541 1380 0.7561 1440 0.7680
1500 0.7592 1560 0.7499 1620 0.7465 1680 0.7453 1740 0.7494 1800 0.7521
1860 0.7584 1920 0.7512
```

**关键定性事实**：四条剖面都是**单调**下降（有噪声波动），**没有任何一档在某个位置突然掉到接近 0 再保持**。真正的光瞳硬边（面板半径 R、面板心 p0）会让剖面在 `t = p0 ± R` 处**阶跃**：边缘内约为常数（随机相位仍在透射，只是散斑），边缘外迅速趋近 0。实测没有这个形态。

> 注：本报告把 Plan B 的扫描盘心与 12-02 受照盘心之差按面板坐标计算为 `|(960,600) − (1050,712.5)| = 144.07 px`（`offline_analysis.json → hardedge.offset_sweep_vs_pupil_px`）。若 12-02 的 (1050,712.5) 实际是 CCD 坐标而非面板坐标，该差值不成立，本报告不据此下硬边半径结论——**结论只依赖"剖面单调、无台阶"这一形态事实**。

### 6.2 观测 B：计划 A 帧间差异（逐像素）

同一曝光（0.05 ms）、同一形状组（square）下，逐像素差值（`offline_analysis.json → d1`）：

| 对 | 非零像素占比 | `max|Δ|` | 全帧 rms | 核心 r30 均值 | r30 rms | r120 rms |
|---|---|---|---|---|---|---|
| zeroA vs zeroB（均 0 相位） | 0.708 | 199 | 1.47 | +4.0 | 23.2 | 6.08 |
| zeroA vs z4 探针 | 0.709 | **547** | 2.96 | **+24.6** | **108.2** | **27.8** |
| flat_pre vs square_zero | 0.713 | 373 | 2.15 | −26.6 | 63.6 | 17.4 |
| **square zero vs self** | 0.713 | **1770** | **9.51** | **+114.4** | **361.7** | **99.3** |
| **square zero vs other** | 0.713 | **1875** | **9.83** | **+126.8** | **374.7** | **102.7** |
| square self vs other | 0.713 | 156 | 1.61 | +12.3 | 24.6 | 8.82 |
| square zero vs transfer | 0.713 | 136 | 1.49 | +1.5 | 22.1 | 6.07 |
| flat_pre vs z4 探针 | 0.714 | 2006 | 9.97 | +192.2 | 370.0 | 103.4 |

非零像素占比 ~0.71 是传感器噪声的典型值（`max|Δ|≈150` 时 rms 仍只有 1.5 counts，与零相位对 zeroA/zeroB 一致），**不是**"相位无效"的证据。关键行是 **square zero vs self / other**：`max|Δ|` 1770/1875、核心 rms 362/375 counts，**远大于噪声**。

**结论**：不同的命令相位**确实改变了 CCD 帧**，因此问题**不在**"写入 / 寻址 / 槽位 / 8-bit 展开"这一级。相位写入到达了远场。

> 但注意 `square zero vs transfer` 一行几乎等于 `zeroA vs zeroB`（`max|Δ|` 136、rms 1.49、核心 rms 22）：`square_seed_3_transfer` 的相位命令 `.npy` 的 sha256 与 0 相位**完全相同**（`d2f9189b…`，与 `00_dark_zero_gray`、`01_flat_zero_gray`、`02_zero_a_gray`、`04_zero_b_gray`、`flat_pre_gray` 一致）。即该"transfer 对照"实际显示的是 0 相位，不是独立第三个相位命令。这一组实际只执行了 **2 个不同相位命令**（0 与 seed），`other` 帧使用了 `square_final` 面板相位。

### 6.3 观测 C：帧差是"光通量"变化，不是"形状"变化

对每一帧相对 transfer（0 相位，同曝光）做分解（`scripts/slm/target_phase_bench_angular_20261209.py`）：

| 帧 | `max`（零级峰值） | 零级盘（40 px @ 平场质心）能量占比 | 差 DC | 差 rms σ32 | 差 rms σ12 | 差 rms 高频 |
|---|---|---|---|---|---|---|
| self（seed） | 3932 → **2219** | 5.14% → **1.50%** | 0.015 | 9.23 | 6.84 | 3.42 |
| other（final） | 3932 → **2118** | 5.14% → **1.44%** | 0.0001 | 9.52 | — | — |
| zero（0 相位） | 3932 | 5.14% | — | — | — | — |

**读数**：
- 零级峰值掉 ~43%、零级盘能量份额从 5.1% 掉到 ~1.5%，说明命令相位**确实把一部分光从零级搬走**。
- 但差值的能量几乎都在**低频**（σ12 与 σ32 量级几乎相等，高频只有 3.4 counts），即"光圈整体变暗/变亮"，**没有出现与目标形状相关的可分辨结构**。
- `EE_ROI`（窗内目标框能量份额）0.311 → 0.296/0.288，几乎不变；`Pearson` 0.344 → 0.551/0.552，仍在"不像目标"区间；`二阶矩` 865.9 → 862.3/864.7 px，几乎不变——**因为二阶矩被 15 counts 台基主导**（见 §5.1）。

### 6.4 机制假设与可证伪检查

**最可能的机制**：面板相位被**全幅执行**（`self`/`other` 的灰度盘几乎 100% 非零，`phase_rms≈3.7 rad`），但远场只出现"零级局部变暗"。最自然的解释是**面板写入/显示的一段在本次采集里未被执行或被延迟**：命令写进去了、帧也确实变了（观测 B），但变化只体现为零级亮度，而不是目标形状的像素级结构。

**能证伪它的检查（须在另一条硬件车道做判别时执行，本线不申请硬件）**：
1. **0/π 二值半盘 vs 全盘平坦**（对方车道已计划）：若二值半盘几乎与全盘平坦逐像素一致，则写入链路在"空间结构"层面失效；若一致，§6.3 的"低频光通量变化"就是这条链路的真实上限。
2. **同一相位连采 2 帧**：若两帧逐像素几乎相同（`max|Δ|` 在噪声级），则写入是确定的、问题在显示/寻址；若两帧也在变，则问题在 LCOS 弛豫时序，`display_and_average` 的"等稳定"判据（前一次乱码变化下曾出现 0 ms 报告、1 s 后仍在变，见 `bench_kernels.display_and_average` 文档字符串）在本次参数下不收敛。
3. **同一命令相位在不同 `memory_number` 槽位下显示**：区分"槽位/寻址表"与"面板物理执行"。
4. **灰度盘覆盖率**：本报告已算 `commanded_area_frac_of_panel ≈ 0.999`（几乎全盘非零），若对方在更小区域写相位仍无结构，则指向"写入数据未按期望展开为相位"，而非"写入区域裁切"。

**为什么旧判据会给出 pass=True**（本报告修订，见 §10）：旧判据 `pass = peak_ratio < 1` 只要求"局部有调制"，不要求"相位被全局执行"。Z4 面盘覆盖率 ~84%（1.0 半径的圆内）本身就会让零级局部变暗，于是 `peak_ratio=0.797` 被读成"通过"，而实际只是局部调制。全帧二阶矩宽度比 1.00016 又被 15 counts 台基主导，进一步掩盖了敏感性。

**探针覆盖率补算**（回答"Z4 是否只覆盖受照盘一小部分"）：
- Z4 探针在面板上是"半径 240 px 的圆内写 Z4、圆外为 0 相位"——命令灰度盘实际上几乎全盘非零（`02_zero_a_gray` 全 0，`03_z4_gray` 566 个不同值、min 0/max 1022），因此覆盖了受照盘的大部分；`peak_ratio` 掉 20% 是**局部**调制，**不足以**证明"全局偏转"。这与 Plan B 不作为**不矛盾**：Plan B 的扫描是半平面随机相位，局部写入同样只产生局部调制，不会在核心区造出硬边台阶。
- 若按"半径 240 圆盘"严格计，它与 12-02 受照盘（R262 @ (1050,712.5)）的圆盘重叠面积占比为 **0.585**（盘心相距 144 px），即仅覆盖受照盘 ~59% 的面积——这同样支持"峰值掉 20% 是局部调制，不是全局偏转"。

## 7. 驱动修复与回归测试

### 7.1 缺陷

`DahengCamera._configure_opened_device` 的非 preserve 分支只在 `skip_sampling=True` 时设 `BinningHorizontal/Vertical.set(2)`，`skip_sampling=False` 时**不复位**。binning 是**设备持久寄存器**（与 `TriggerMode` 同坑）：`hwverify` 的 1296×972 配置把 binning 留在 2，下一次 `skip_sampling=False` 的全帧请求读到 `WidthMax=1296/972`，全帧请求被静默缩半，冻结的 `camera_xy`（pilot 全帧 2592×1944 坐标）越界，run `run_20261209T031634Z` 崩溃。

### 7.2 修复

`src/ao_shaping/drivers/ccd/daheng/driver.py` 非 preserve 分支加 `else: BinningHorizontal.set(1); BinningVertical.set(1)`，并加注释说明是持久寄存器型 bug（+7 行）。

### 7.3 回归测试（无硬件）

`tests/ao_shaping/drivers/ccd/test_preserve_open.py` 新增 `test_daheng_non_preserve_open_resets_persisted_binning_to_one`：fake cam 出厂即 `binning=2`（模拟上一次 `skip_sampling=True` 的残留），断言 open 后 `BinningHorizontal/Vertical.set_calls == [1]`、`Width.set_calls == [2592]`、`Height.set_calls == [1944]`。preserve 分支"不动 binning"由既有 `test_daheng_preserve_open_does_not_write_acquisition_config` 锁定。

运行（无硬件）：

```
.\.venv\Scripts\python.exe -m pytest --import-mode=importlib -q tests/ao_shaping/drivers/ccd/test_preserve_open.py -m "not hardware" -p no:cacheprovider
# 14 passed, EXIT=0

.\.venv\Scripts\python.exe -m pytest --import-mode=importlib -q tests/ao_shaping/drivers/ccd/ -m "not hardware" -p no:cacheprovider
# 539 passed, 2 skipped, 28 deselected, EXIT=0
```

`539 = 修复前 538 + 新增 1`。**说明**：以上测试全部跑在 fake cam 上，**不碰硬件**；"真机能正确复位"的唯一实测证据是 `run_20261209T032833Z` 的探针帧 `/` 平场帧全为 `(1944,2592) uint16`（`03_z4_defocus.npy` min/max 1/1703，每帧 10,077,824 字节 = 全帧），与修复前崩溃 run 的 972×1296 形成对照。

## 8. 冻结分母

`capture_manifest.json → frozen_denominators`（冻结于 `2026-12-09T03:41:20Z`，采集期间不改）：

| 项 | 值 |
|---|---|
| `total_energy`（EE_ROI 分母 = 全帧总能量） | 7.7164e7 |
| `zero_order_energy`（平场质心半径 40 px 盘内） | 1.36768e6 |
| `zero_order_radius_px` | 40 |
| `zero_order_fraction` | 0.01772 |
| `flat_centroid_xy` | (1229.65, 1106.24) |
| `flat_core_mean`（全窗均值，仅参考） | 23.00 |
| `flat_core_mean_by_shape.square` | **250.85** |
| `.triangle` / `.circle` / `.star` / `.cross` | 850.44 / 323.03 / 949.62 / 93.85 |

分母定义：`EE_ROI` 分子为窗内目标框能量、分母为全帧总能量；核心 CV 分母为各形状 `objective.core` 掩膜内平场均值（`flat_core_mean_by_shape`）。**注意**：脚本里的 `_group_metrics` 实际调用 `image_metrics` 的 `ee_roi = masked_energy_fraction(window, box)`，其分母是**窗内**能量而非全帧；§6.3 与 §9 的 EE 数值以窗内口径为准，`frozen_denominators` 的全帧口径只用于零级光占比与记录。两者都已写进 manifest，差异见 §12。

## 9. 判别分析（a/b/c/D1 定量）

### 9.1 (a) 计划 B 240 px 相对掉幅

见 §6.1 表与全表。**逐档 240 px 掉幅**：0.05 ms x = 4.29%，0.05 ms y = 13.29%，0.15 ms x = −0.59%（1.0059），0.15 ms y = 2.30%。四档敏感性（`core_fraction`，0.05/0.15 ms 同值）：

| 半径 | 0.05 ms | 0.15 ms |
|---|---|---|
| R240 | 0.04496 | 0.05219 |
| R250 | 0.04803 | 0.05538 |
| R262 | 0.05190 | 0.05933 |
| R270 | 0.05458 | 0.06205 |

### 9.2 (a2) 硬边 240 px 预期透射比 vs 实测

几何假设：12-02 受照盘 R=262 @ (1050,712.5)；若"面板显示硬边、240 px 外全挡"，则受照盘被半径 240 的圆盘裁掉，透射比 = 两圆重叠面积 / 受照盘面积。盘心相距 144.07 px。解析（`circle_overlap`）：

- 240 px 盘心与受照盘心**重合**时：**0.839**（仅因 240<262 就掉 16%）。
- 240 px 盘心与受照盘心**相距 144 px** 时：**0.585**。

实测（0.05 ms x 240 px 处）= **0.957**。差值：相对重合假设 −0.118（实测比预期"更亮"），相对 144 px 错位假设 +0.372。**读数**：实测掉幅（4.3%）**远小于**任何"240 px 硬边"版本（16%–41%），说明 240 px 处没有硬边；这也与 §6.1 的"单调无台阶"一致。

### 9.3 (b) Plan A 已采帧指标

square_seed 组（窗内口径，`image_metrics`）：

| role | EE_ROI（窗） | 核心 CV | 目标 Pearson | 零级光占比（扣台基） | 二阶矩 px | 峰值 |
|---|---|---|---|---|---|---|
| zero（0 相位） | 0.3113 | **2.244** | 0.344 | 0.0167 | 865.9 | 3932 |
| self（seed） | 0.2962 | 1.274 | 0.551 | 0.0150 | 862.3 | 2219 |
| other（final） | 0.2880 | 1.268 | 0.552 | 0.0144 | 864.7 | 2118 |
| transfer（实际=0 相位） | 0.3107 | 2.227 | 0.347 | 0.0167 | 865.3 | 3882 |

两两 Pearson（扣台基、全帧）：`zero_v_self = 0.9400`、`zero_v_other = 0.9409`、`self_v_other = 0.9917`。**读数**：`self_v_other = 0.9917`——两个不同形状目标（square seed vs square final）的实测帧几乎相同；`zero` 与二者 Pearson 0.94，也高。四个形状（square/triangle/circle/star/cross）之间**没有任何可辨差异**——因为只采到 square 一组，**跨形状比较不存在**（如 §1 所述，不得外推）。

### 9.4 (D1) 逐像素帧差

见 §6.2 表。**关键判据**：`square zero vs self` 逐像素 `max|Δ|=1770`、核心 rms 362 counts ≫ 噪声（1.5 counts）；因此"不同命令相位产生逐像素几乎相同的帧"这一假设**被否证**。问题不在"写入/寻址/槽位/8-bit 展开"，而在"写入相位未转化为目标形状的像素级结构"。

## 10. 判据修订

**旧判据（作废）**：`pass = peak_ratio < 1`（局部有调制即通过）。本轮据此给出 `pass=True`（0.797），但同批数据表明 Plan A 帧间没有形状可辨差异、Plan B 无硬边台阶。旧判据**只测局部调制**，不测"相位被全局执行"。

**新判据（唯一通过条件）**：
1. **几何可辨**：全屏 blaze（period 32，理论位移 231 px）实测质心位移 ≥ 0.5 × 理论值；或
2. **形状可辨**：两个不同目标相位的实测帧，在目标框内 `Pearson` 之差 ≥ 0.2，且各自 `EE_ROI` 高于 transfer 基线 ≥ 0.1。

峰值比、全帧二阶矩宽度比**不再单独作为通过条件**（两者都会被台基/局部覆盖主导）。`centroid_delta` 可作为辅助指标，不能单独作为判据。

**为什么旧判据偏乐观**：Z4 探针只覆盖受照盘 ~59%（§6.4），局部调制就让 `peak_ratio` 掉 20%；全帧二阶矩被 15 counts 台基铺满 1944×2592 撑到不敏感，于是"宽度没变"被误读为"相位没生效"。这三条一起发生时，旧判据必然给出 `pass=True`。

## 11. 停止条件逐条实测

阈值（冻结）：`EE_ROI < 0.5`、`核心 CV > 1.5`、`零级光占比 > 0.8`、`同形状两相位 Pearson < 0.5`、设备异常。

**实际击发**：第 20 帧 `square_seed_zero`（`role=zero`，计划 A 第 1 帧），同时击发条件 1 与 2：

- **条件 1**：`ee_roi_lt_0.5`，实测 `EE_ROI = 0.3113 < 0.5`。
- **条件 2**：`core_cv_gt_1.5`，实测 `核心 CV = 2.244 > 1.5`。
- 条件 3（零级光占比）：实测 0.0167 < 0.8，未击发。
- 条件 4（Pearson）：同组只有 1 个相位对（self vs other = 0.9917），未低于 0.5，未击发。
- 条件 5（设备异常）：无，未击发。

`metric_infeasible` 判定：square 的 `PHYSICAL_EE_CAP=0.694 > 0.5`，不属"物理不可达"，故 **literal trip 直接硬停**（`CaptureHardStop`），未降级为记录。`manifest.hard_stop.reason` 原文：

```
停止条件触发: square_seed_zero role=zero tripped=['ee_roi_lt_0.5', 'core_cv_gt_1.5']
阈值={'ee_roi_min': 0.5, 'core_cv_max': 1.5, 'zero_order_max': 0.8, 'pearson_min': 0.5}
```

硬停后 main 捕获，写出部分 manifest（20 帧、计划 B、冻结分母、hard_stop），返回 `EXIT=2`。**计划 A 其余 38 帧未采**（42 帧预算实际 20 帧，差 22 帧来源：第一组即硬停，仅采 square_seed 的 4 帧 + 1 帧 flat_pre + 5 探针 + 3 干灰 + …，见 §12 清单）。

**区分「实测确认」与「离线推断」**：
- 实测确认：`EE_ROI=0.3113`、`CV=2.244` 由采集脚本在机上计算并写入 `hard_stop`。
- 离线推断：§6.3 的"光通量而非形状"、§6.4 的机制、§9 的 240 px 掉幅——均为读取已落盘帧的重算，不是机上判据。

## 12. 数据与入库

### 12.1 成功 run `run_20261209T032833Z`（入库 15 文件；落盘 25 = 20 帧 + 5 JSON，其中 10 个灰度相位盘不入库）

全帧 `1944×2592` uint16 每帧 10,077,824 字节；灰度相位盘 `1200×1920` uint16 每帧 4,608,128 字节。

| 文件 | 字节 | sha256（前 16） |
|---|---|---|
| `probe/00_dark_pedestal.npy` | 10077824 | 010337e51eb72ac1 |
| `probe/01_flat.npy` | 10077824 | 3008193ab3081cbe |
| `probe/02_zero_a.npy` | 10077824 | 482986187d40d7b0 |
| `probe/03_z4_defocus.npy` | 10077824 | 1cfd006dab703d67 |
| `probe/04_zero_b.npy` | 10077824 | 8eb45bb7e5b0a56a |
| `flat_pre.npy` | 10077824 | fb49b3a00ffb1326 |
| `plan_a/square_seed_0_zero.npy` | 10077824 | 355ed87bd8d53658 |
| `plan_a/square_seed_1_self.npy` | 10077824 | b775d53af07673bf |
| `plan_a/square_seed_2_other.npy` | 10077824 | b34c94aca84c4a24 |
| `plan_a/square_seed_3_transfer.npy` | 10077824 | 3c6fe62a6eb75eb8 |
| `phases/probe/00_dark_zero_gray.npy` | 4608128 | d2f9189b5814595c |
| `phases/probe/01_flat_zero_gray.npy` | 4608128 | d2f9189b5814595c |
| `phases/probe/02_zero_a_gray.npy` | 4608128 | d2f9189b5814595c |
| `phases/probe/03_z4_gray.npy` | 4608128 | 625bb0b93fd410e9 |
| `phases/probe/04_zero_b_gray.npy` | 4608128 | d2f9189b5814595c |
| `phases/flat_pre_gray.npy` | 4608128 | d2f9189b5814595c |
| `phases/plan_a/plan_a_square_seed_0_zero_gray.npy` | 4608128 | d2f9189b5814595c |
| `phases/plan_a/plan_a_square_seed_1_self_gray.npy` | 4608128 | 3d1895ef70c6d5d3 |
| `phases/plan_a/plan_a_square_seed_2_other_gray.npy` | 4608128 | 66c4c691988157d3 |
| `phases/plan_a/plan_a_square_seed_3_transfer_gray.npy` | 4608128 | d2f9189b5814595c |

注意：`phases/.../plan_a_square_seed_3_transfer_gray.npy` 与 `plan_a_square_seed_0_zero_gray.npy` 的 sha256 **完全相同**（都是 0 相位），说明"transfer 对照"帧实为 0 相位帧；`square_seed_3_transfer.npy` 的实测帧因此与 `_0_zero` 几何基线重复（`max|Δ|=136`，噪声级）。

**入库最小集合**（能复现症状）：`phases/`（10 个相位命令 `.npz` + `camera_xy.npy` + `phase_meta.json`）+ 本次 run 的 `probe/` 5 帧 + `flat_pre.npy` + `plan_a/square_seed_0_zero.npy` / `1_self` / `2_other` / `3_transfer`（4 帧）+ `capture_manifest.json` / `raw_manifest.json` / `optical_path_record.json` / `offline_analysis.json` / `offline_diagnosis.json`。其余灰度相位盘 `.npy` 用 sha256 清单记录（见上表），不入库（全部为 0/可复算）。

### 12.2 失败/演练目录（**non-evidence，一个文件都不入库**，按名记录）

| 目录 | mode | 帧尺寸 / dtype | npy 帧数 | 说明 |
|---|---|---|---|---|
| `run_20261209T022502Z` | dry_run | `(1944,2592) uint16` ×10（`*_gray` 为 `(1200,1920)` ×10） | 20 | 演练；不计数，不入库 |
| `run_20261209T031634Z` | live | `(972,1296) uint16` ×5（`*_gray` `(1200,1920)` ×5） | 10 | binning 残留 2，全帧请求被缩半，冻结 `camera_xy` 越界崩溃；是"为什么改驱动"的直接证据；**不入库** |

### 12.3 其他产物

- `phases/`（离线生成）：`{square,triangle,circle,star,cross}_{seed,final}.npz` ×10、`camera_xy.npy`、`phase_meta.json`。
- 离线脚本：`target_phase_bench_offline_20261209.py`、`target_phase_bench_probe_width_recompute_20261209.py`、`target_phase_bench_diagnose_20261209.py`、`target_phase_bench_angular_20261209.py`。
- 驱动修复 + 回归测试：见 §7。

## 13. 复现命令

```
# 离线复核（不碰硬件、不取锁）
.\.venv\Scripts\python.exe scripts/slm/target_phase_bench_offline_20261209.py --dry-run
.\.venv\Scripts\python.exe scripts/slm/target_phase_bench_probe_width_recompute_20261209.py
.\.venv\Scripts\python.exe scripts/slm/target_phase_bench_diagnose_20261209.py
.\.venv\Scripts\python.exe scripts/slm/target_phase_bench_angular_20261209.py

# 驱动回归（无硬件）
.\.venv\Scripts\python.exe -m pytest --import-mode=importlib -q tests/ao_shaping/drivers/ccd/test_preserve_open.py -m "not hardware" -p no:cacheprovider
.\.venv\Scripts\python.exe -m pytest --import-mode=importlib -q tests/ao_shaping/drivers/ccd/ -m "not hardware" -p no:cacheprovider

# 台架采集（仅记录，本报告不重跑；硬件已交另一车道）
.\.venv\Scripts\python.exe scripts/slm/target_phase_bench_capture_20261209.py --dry-run
```

**门禁**：三个新脚本 BOM=False；`ruff check` 通过；`ruff check --extend-select RUF100` 通过；均含 `--dry-run` 且离线脚本 `EXIT=0`。

## 14. 结论

1. 本轮 run 为 non-evidence，**没有可用的 EE/CV 对比**；计划 A 只采到 square 一组，42 帧预算实际 20 帧。
2. 计划 B 四条剖面单调无台阶、四档两规则半径全部未收敛（x@0.05 argmin 780 / ratio 420；y@0.05 argmin 544 / ratio 281.5；x@0.15 argmin 540 / ratio 150；y@0.15 argmin 412.5 / ratio 169）——**只能作为"未收敛"证据**，不能当光瞳标定；240 px 掉幅（0.0%–13.3%）远小于"240 px 硬边"预期（16%–41%）。
3. 命令相位**确实到达远场**（逐像素帧差 `max|Δ|` 1770），但只造成零级光通量下降（5.1%→1.5%）、无目标形状结构；square seed vs final 实测帧 Pearson 0.9917，形状无差异。
4. 机制最可能是"面板相位被全幅写入但未被结构性地转化为远场形状"，**证伪检查**见 §6.4（0/π 半盘、同相位连采、槽位对照、写入覆盖率）。
5. 驱动 binning 持久寄存器 bug 已修复并配无硬件回归（539 passed），**真机修复证据**是本次 run 全帧 `1944×2592`。
6. 探针判据已修订（§10），旧判据的 `pass=True` 源于局部调制 + 台基主导，不能作为"调制通过"。
