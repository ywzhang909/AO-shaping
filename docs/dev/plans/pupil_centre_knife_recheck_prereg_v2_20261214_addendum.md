# 旋转后光瞳中心刀口复测 v2 预注册——实现口径勘误/说明（2026-12-14）

状态：**说明文件，不改动冻结预注册本体**（`pupil_centre_knife_recheck_prereg_v2_20261214.md`，commit `1cda3ebd`）。

本文记录 v2 §3 算法与 §4 判据在实现脚本 `scripts/slm/hwverify_pupil_knife_v2_20261214.py`（commit `c7b6539c`）中的具体口径，使预注册文本与已提交实现一致。凡本文与预注册文本不一致处，以本文为准；预注册文本本身未改动。

## 1. 信号与归一化

- **信号**：+1 级（调制光）窗口能量，窗口半宽 `FIRST_ORDER_HALF = 64` 相机 px，窗口中心取参考帧（`tilt_reference_x` / `tilt_reference_y`）的一级峰位置。不使用零级信号。
- **每帧总光能**：`tot = sum(clip(f − median(f), 0, None))`，即逐像素减去整帧背景中位数后截断到非负再求和（`clip` 下限 0）。
- **归一化公式**（实现采用）：

  `E_norm = E_raw / tot * mean(tot)`

  其中 `E_raw` 为每帧 +1 级窗口能量；`mean(tot)` 为该轴所有帧 `tot` 的均值。该缩放保持剖面仍在 counts 量级，且只乘一个公共常数——被模型中的 `A` 吸收，不影响 `x_50`、`W_25_75` 与拟合的 `cx`/`R`/`s`。
- **除零保护**：`tot` 为 0 或非有限时置为 1.0，避免除零。

## 2. 上下平台 hi / lo

- 对每轴**原始（未平滑）剖面** `E_i`：
  - `hi` = 最高 10% 采样点的中位数；`lo` = 最低 10% 采样点的中位数。
  - 采样点数 `n_plateau = max(ceil(0.10 * n), 1)`（n 为采样点总数）。
  - 若 `hi − lo <= 0`：该轴无效（V1 失败），`levels_and_widths.valid = False`，`reason = "zero_span"`。
- 采样点少于 3 时同样判该轴无效（`reason = "too_few_points"`）。

## 3. 主落边、水平线与半降点

- **主落边**：对原始剖面 `E` 用中心差分（`np.gradient(E)`）求梯度，取 `|梯度|` 最大点的下标为主落边 `edge_idx`，横坐标 `edge_x = xs[edge_idx]`。
- **水平线**：`L(p) = lo + p·(hi − lo)`，`p ∈ {0.25, 0.50, 0.75}`。
- **下降穿越**：对每对相邻采样 `(E[i], E[i+1])`，满足 `E[i] > L(p)` 且 `E[i+1] < L(p)` 即为一次下降穿越；横坐标线性插值：

  `x_cross = xs[i] + (L(p) − E[i]) / (E[i+1] − E[i]) · (xs[i+1] − xs[i])`

- **x_p 选取**：对每个 `L(p)`，取全部下降穿越横坐标中与 `edge_x` 距离最近者，记为 `x_p`；同一轴三个 `p` 共用同一主落边。
- **半降点**：`x_50 = x_{p=0.50}`。
- **过渡宽度**：`W_25_75 = |x_{p=0.75} − x_{p=0.25}|`。实现同时计算 `straddle_ok`（`x_0.25` 与 `x_0.75` 是否分居 `x_50` 两侧），但 `W_25_75` 本身取绝对值，不带符号。
- **缺失穿越**：若任一 `L(p)` 无下降穿越，则该轴 `W_25_75` 无效（`W_valid = False`），V8 判失败。

## 4. 判据 V1–V8 实现口径

- **V1（沿用 C1–C3）**：
  - 每轴每帧 `saturated_px == 0`；
  - 一级/零级分离：`shift_from_zero_cam >= 150` 相机 px（`MIN_SHIFT_CAM = 150.0`），且零级峰值 `< SAT_LEVEL`（`SAT_LEVEL = 3890.25`，即 0.95 × 满量程 4095）；
  - 信号范围 `range = E.max() − E.min() >= 500` counts（`SIGNAL_MIN_RANGE`），且 `E_max >= 20 × 噪声底`（`SIGNAL_MIN_SNR = 20.0`），噪声底取该轴剖面末尾 8 个采样点的标准差（`NOISE_TAIL = 8`）；
  - 且两轴 `levels_and_widths.valid` 均为真。
- **V2（沿用 C5）**：联合拟合收敛（`scipy.optimize.least_squares` 报告 `success`），且 `rms_frac <= 0.05`（`FIT_MAX_RESID`）。`rms_frac = sqrt(mean(residual²))`，残差按各轴 `ptp` 归一化（即相对信号范围）。
- **V3 单调性**：对 k=3 滑动平均后的剖面（见下）：
  - 归一化 `norm = (Es − Es.min()) / (Es.max() − Es.min())`；
  - 在 `0.05 <= norm <= 0.95` 区间内，相邻采样最大反转 `max_reversal_frac <= 0.10`（`MONO_MAX_REVERSAL`）；
  - 且末端水平 `norm[-1] <= 0.05`（`MONO_END_MAX`）。
  - **k=3 平滑实现**：`np.pad(E, 1, mode="edge")` 后与 `[1/3, 1/3, 1/3]` 做 `mode="valid"` 卷积——边界按边缘值外延，避免 `mode="same"` 半权重边界样本造成假反转。**该平滑仅用于 V3 单调性判定；拟合（V2/V4/V5）与 `x_50`/`W_25_75`（V6/V8）均用原始剖面。**
- **V4 收敛**：拟合收敛且 `R` 不在搜索边界上：`R_MIN < R < R_MAX`（`R_MIN = 50.0`，`R_MAX = 700.0`，判界含 `1e-9` 容差），且两轴拟合 `cx` 各落在对应扫掠范围内侧 5 px 内。
- **V5 可辨识守卫**：`|corr(R, s)| <= 0.95`（`CORR_RS_IDENT`），否则 `R` 记为不可辨识、V5 失败。
  - **corr 计算**：`J = best.jac`，`dof = max(n_obs − n_param, 1)`，`cov = inv(Jᵀ J) · (2 · cost / dof)`，`se = sqrt(diag(cov))`；共享拟合中 `R` 为参数 0、`s` 为参数 1，`corr(R,s) = cov[0,1] / (se[0]·se[1])`。协方差不可逆时 `corr = NaN`（V5 失败）。
- **V6 中心交叉校验**：`|fit_cx − x_50_x| <= 15 px` 且 `|fit_cy − x_50_y| <= 15 px`（`V6_CENTRE_TOL = 15.0`），`x_50` 按 §3 定义。
- **V7 先验一致性**：`hypot(fit_cx − 1050.0, fit_cy − 712.5) <= 80 px`（`CENTRE_PRIOR = (1050.0, 712.5)`，`CENTRE_PRIOR_TOL = 80.0`）。
- **V8 覆盖范围一致性**：`|W_x − W_y| / max(W_x, W_y) <= 0.10`（`V8_W_TOL`），其中 `W_x`、`W_y` 为两轴按 §3 定义的 `W_25_75`；任一轴 `W_25_75` 无效则 V8 失败。
- **判定映射**：V1–V8 全部通过 → `OFFLINE_CONSISTENT_V2`；任一失败 → `UNCONVERGED_V2`。H0（1320, 824.5）否定条件（`|cx − 1320| > 100` 且 `|cy − 824.5| > 60`）仅作诊断记录，不参与判定。

## 5. 探索性 r1 离线重判与设备采纳条件的区别

- **r1 离线重判是探索性结论**：`data/capture/pupil_geom_rotation_20261214/knife_recheck_r1/` 的离线重判（`--offline-run`）结果为 `UNCONVERGED_V2`，失败项 `V5`（`corr(R,s) = −1.00`，`R` 塌至下限附近 `R=50.4`）与 `V8`（`W_x=192.3` vs `W_y=240.9`，相对差 20.2%）。按预注册 §8 这是已知风险（两轴 R 差 23–26%、R–s 强耦合 ≈ −1.00），**不放宽判据**。
- **该结论不等于设备确认**：r1 离线重判的 `OFFLINE_CONSISTENT_V2`/`UNCONVERGED_V2` 均不能直接用于重新冻结调制预检中心。
- **设备采纳条件**（预注册 §5）：只有新的设备采集（新目录，不覆盖 r1）按本文件判据判为收敛（V1–V8 全部通过），才可把 `(cx, cy)` 作为调制预检的新中心。半径不以硬边 `R` 作为采纳依据；`W_25_75` 仅作 V8 边缘锐度一致性校验，其用于覆盖范围的口径另行预注册决定。
- **判据阈值与算法不因 r1 结果调整**：V5/V8 对 r1 失败属预期风险，不作放宽；若实际照明为平滑渐变（非模糊圆盘），则应改用模型无关指标（`W_25_75` / 半降点口径）并另起版本。

---

**核验声明**：上述 §1–§5 各口径均逐条对照已提交实现脚本 `scripts/slm/hwverify_pupil_knife_v2_20261214.py`（commit `c7b6539c`）核对；数值、标识符、路径保持原样。本文件只新增，未修改冻结预注册、实现脚本、他人文件或历史报告。
