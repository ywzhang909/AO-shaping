# 瞳孔重测 G2 失败后续：上机判别测量方案（2026-12-20 编制，未执行）

## 0. 本文件的性质

- 本文件是**判别测量方案**，不是结论，也不是新的判据。
- 2026-12-20 当日的 G2 实测仍判 **FAIL**；本方案只回答"FAIL 的来源是哪一类"，不改变该判定。
- 本方案所列任何测量值，只能作为**判别证据**；**不得**写入权威几何（`bench_geometry.json` / `data/slm_geometry_calib.npz`）、**不得**作为 segment 1 的数据、**不得**覆盖预注册参数或冻结门禁。
- 判定权仍在冻结判据与原预注册文件；本方案输出的数字一律标注 `measurement_role=diagnostic_only`。
- 截至本文件提交时，本节所有测量**均未执行**：2026-12-20 未开 SLM、未开相机、激光保持关闭/封锁状态。

## 1. 已知事实（来自离线取证，非本方案结论）

| 项 | 事实 | 来源 |
| --- | --- | --- |
| G2 实测 | 12-20 重测半径/中心与 12-16 权威几何不符，判 FAIL | `data/debug/merged_segments_capture/20261220_run1/pupil_remeasure/illumination_pupil_20261220_214922.json` |
| 复算 | 12-20/12-16/12-14 同规则复算与存档逐位一致（468/225/187）；12-02 存档 90 为过期值，同规则复算 262 | `.../recompute/` |
| 平场质心 | 统一 100 px 窗口下 12-16 与 12-20 平场质心差 (+37.4, −12.3) px，量级不足以解释 G2 的 200+ px 中心偏移 | `.../g1/`、`data/capture/pupil_geom_rotation_20261216/panel_locate/flat.npy` |
| 几何标定文件 | 当前 `data/slm_geometry_calib.npz` 为 11-17 旋转后版本（`rotation_deg=+0.168°`），本次扫描不读 `K/rot`，"扫错轴"已排除 | `data/slm_geometry_calib.npz` |
| 与 argmin 无关的宽度 | 归一化半深度宽度 2.32×/2.68×，erf 尺度 `w` 1.60×/1.52×，起始位置提前（x 960→900，y 600→375） | 取证报告正文 |
| 采样率 | 12-20 G2 沿 x 步长 60 px，而下降沿仅约 100 px，即下降沿内只有 1 个采样点 | `illumination_pupil_20261220_214922.json` |

已定死（不再讨论）：冻结几何门禁保持原样、不降级判据、G2 维持 FAIL、批次采集在判别完成前全部暂停。

## 2. 四项判别测量

前置条件（全部四项共同）：

- SLM 与相机单次开启，每次开启前记录 `bench.lock` 状态，结束后写 release 证据。
- 曝光**必须保证饱和像素数为 0**（硬约束）；每项开始前用平场帧确认 `saturated_px == 0`，否则中止该项并记录。
- 相邻两项之间的**间隔 ≥ 200 s**（记录实际间隔秒数）。
- 采集参数（`steps`、`frames`、`repeats`、`core_radius`、`seed`、`exposure_ms`）与 12-16 权威几何采集保持一致，唯一允许变化的是 `steps` 与窗口位置（b 项）。
- 原始帧与 JSON 全部落到 `data/debug/pupil_d2_2026MMDD/` 下，**不改动** `data/debug/merged_segments_capture/20261220_run1` 中任何既有文件。

### a) 同参数瞳孔重测，`steps→64`

- **要回答的假设**：G2 的宽度/中心偏移是否来自每轴 32 点、下降沿仅 1 个采样点导致的量化误差。
- **命令**：
  ```
  .venv\Scripts\python.exe scripts\slm\measure_illumination_pupil_20261202.py --steps 64 --out data/debug/pupil_d2_2026MMDD/step64
  ```
- **可判别读数形式**：每轴 `fall_lo_px`、`fall_hi_px`、`step_px`（应为 30 px）、`radius_px`、`centre_px`，以及 64 点完整 `profile_rel` 曲线。
- **结果→判定映射**：
  - 若 64 点曲线的 `fall_lo_px`/`fall_hi_px` 与 32 点落在同一步长区间内（差 ≤ 1 个 32 点步长 60 px），且 `radius_px` 与 12-16 权威值相差 ≤ 1 个新步长 30 px ⇒ 12-20 的偏移**主要是采样量化**，阴影不落在光路/标定上。
  - 若 64 点重测半径仍偏离权威值 ≥ 60 px，或曲线形状（半深度宽度）仍复现 2.3×/2.7× 的加宽 ⇒ 偏移是**真实状态变化**，采样率不是主因，需进入 b/c/d。
- **预计耗时**：亮场参考 + 2×64 点 × 2 repeat × 7 帧 ≈ 8~12 min（不含稳定等待）。
- **SLM 开启次数**：1 次（x/y 同一会话）。
- **间隔**：起跑前距上一项 ≥ 200 s。

### b) 面板中心微区扫描（参数不变，只移动窗口）

- **要回答的假设**：12-20 的"宽度变大 + 起始提前"是否由面板外围区域的随机相位（半平面掩膜在整幅面板上生效）造成，而非光瞳本身变大。
- **做法**：参数与 a 项完全相同，仅把扫描窗口收到面板中心区域，例如
  ```
  --window-lo 640,300 --window-hi 1280,900
  ```
  （窗口 640×600 px，均 ≥ 256 px 边长；窗口内仍覆盖被照光瞳中心约 (1050, 712)）。
- **命令**：
  ```
  .venv\Scripts\python.exe scripts\slm\measure_illumination_pupil_20261202.py --steps 64 --window-lo 640,300 --window-hi 1280,900 --out data/debug/pupil_d2_2026MMDD/center_window
  ```
- **可判别读数形式**：同 a 项字段，另加 `window_lo`/`window_hi`/`axes.*.sweep_window`/`measurement_role=diagnostic_only`；`positions_px` 必须全部落在窗口内。
- **结果→判定映射**：
  - 若窗口扫描得到的 `radius_px` 明显小于 a 项、且接近 12-16 权威值 ⇒ 外围随机相位在**抬高宽度估计**，属测量口径问题，不是光瞳变化。
  - 若窗口扫描与 a 项一致（差 ≤ 1 个步长）⇒ 外围随机相位无影响，加宽是真实的。
  - 若窗口扫描完全无下降沿（曲线始终贴近 1.0）⇒ 说明窗口内没有可用的半平面边界，需检查窗口是否落在被照区之外，该次作废并记录，不参与判别。
- **预计耗时**：≈ a 项 60~70%，约 8~10 min（窗口窄、位置数不变）。
- **SLM 开启次数**：1 次。
- **间隔**：距 a 项结束 ≥ 200 s。

### c) 单周期光栅 `K` 复测（检查 2026-12-11 之后的 `Kx/Ky` 漂移）

- **要回答的假设**：12-20 的偏移是否来自 2026-12-11 之后的几何标定漂移（`Kx`/`Ky`/零级中心/旋转），而非光瞳变化。
- **命令**：
  ```
  .venv\Scripts\python.exe scripts\slm\calib_geometry_from_orders.py --out data/debug/pupil_d2_2026MMDD/orders --pupil-center 1050,712
  ```
  （`--period-px`、曝光按 12-16 采集记录取值；`--predicted-k` 用当前 `data/slm_geometry_calib.npz` 的值，仅作搜索窗口。）
- **可判别读数形式**：零级质心 `(cx, cy)`、`Kx`、`Ky`、旋转角 `rotation_deg`、±1 级落点间距，与当前标定文件并排对照。
- **结果→判定映射**：
  - 若 `Kx`/`Ky` 相对当前标定偏差 ≤ 1%，零级质心偏差 ≤ 10 px，旋转角偏差 ≤ 0.1° ⇒ 几何标定**未漂移**，G2 偏移不能归因于 12-11 之后的标定变化。
  - 若超上述任一阈值 ⇒ 标定已漂移，G2 偏移至少部分来自标定，需先按既有流程重标定再重测（重标定本身是另一项工作，不在本方案授权范围内）。
  - 若找不到 ±1 级 ⇒ 该帧作废，记录失败原因（曝光/光栅周期/零级饱和），不参与判别。
- **预计耗时**：5~8 min。
- **SLM 开启次数**：1 次。
- **间隔**：距 b 项结束 ≥ 200 s。

### d) 四象限遮挡交叉验证

- **要回答的假设**：12-20 测到的"加宽 + 起始提前"是**单一方向的边界效应**，还是四个象限共同存在的真实光斑扩大。
- **做法**：不用新代码，复用 a 项的 64 点扫描，但分别只允许一个象限参与随机相位（四个象限各扫一次，或等效地在 x/y 之外再以遮挡区域限定受照区）。若上机时非线性负担过大，退化为：沿 x 做"上/下半面板"两次扫描 + 沿 y 做"左/右半面板"两次扫描，共 4 次。
- **可判别读数形式**：四次扫描各自的 `fall_lo_px`/`fall_hi_px`/`radius_px`/`centre_px`，以及四次之间的一致性。
- **结果→判定映射**：
  - 四个方向给出的半径差异 ≤ 1 个步长，且都复现 12-20 的加宽 ⇒ **光斑真实整体扩大**（光学/热/对准变化）。
  - 只有紧邻 12-20 起始更早的那一侧方向加宽 ⇒ **单侧边界效应**（面板边缘、零级残留或掩膜方向问题），不是整体光斑变化。
  - 某方向无下降沿 ⇒ 该象限未被照明，记录并排除该方向。
- **预计耗时**：15~20 min（4 次扫描，各有稳定等待）。
- **SLM 开启次数**：1 次（可与会话合并，但若与 c 项同会话则仍各计一次间隔）。
- **间隔**：距 c 项结束 ≥ 200 s；四次扫描内部相邻两次间隔 ≥ 200 s。

总预计上机时间：**约 45~60 min**（含 3 个跨项 ≥200 s 间隔与 3 个项内间隔），SLM 开启合计 **3~4 次**。

## 3. 采集完成后的处置规则

1. 四项结果全部写入 `data/debug/pupil_d2_<date>/`，每项 JSON 带 `measurement_role=diagnostic_only`（a/c/d 由本方案现场标注，b 项由代码自动写入）。
2. 判别结论只形成一份**判别报告**，明确"偏移来源类别：采样量化 / 测量口径 / 标定漂移 / 真实光斑变化 / 单侧边界效应"。
3. **不改** `bench_geometry.json`、**不改** `data/slm_geometry_calib.npz`、**不写** `pupil_remeasure.json` 用于 segment 2、**不**回填 preflight、**不**重启 segment 1/2 采集。
4. 若判别结论指向"标定漂移"或"真实光斑变化"，改走既有标定/光路核查流程，并重新申请授权；本方案不授权该步骤。
5. G2 在得到新授权与新的合规测量之前，**保持 FAIL**。

## 4. 代码侧支撑（已离线合入待审）

- `src/ao_shaping/tools/slm/panel/beam_extent.py`
  - `resolve_steps()`：`steps` 必须落在 `[32, 256]`，越界抛 `ValueError`。
  - `resolve_window()`：可选窗口 `(x0,y0)`/`(x1,y1)` 必须互不重叠、都在面板内、每边长 ≥ 256 px；无窗口时返回 `None`，行为与冻结全面板扫描**逐位一致**。
  - `validate_scan_windows()`：一组诊断窗口之间不得重叠，也不允许"全面板 + 任一窗口"混用。
  - `sweep_axis()` 新增可选 `window_lo`/`window_hi`，窗口外相位保持 0；结果新增 `sweep_window` 字段（默认 `None`）。
- `scripts/slm/measure_illumination_pupil_20261202.py`
  - `--steps` 走 `resolve_steps` 守卫；新增 `--window-lo X,Y` / `--window-hi X,Y`，必须成对给出，越界在参数解析阶段报错（退出码 2），不静默截断。
  - 仅在显式给窗口时，证据 JSON 追加 `window_lo`/`window_hi`/`measurement_role=diagnostic_only`/`axes.*.sweep_window`；**默认路径写入的键与旧版完全相同**。

## 5. 离线验证记录（2026-12-20）

- 默认路径逐位一致：以 `git show HEAD:` 取旧版驱动与旧版 `beam_extent`，同一组桩、默认参数（`steps=32`、无窗口）对比 12 个字段 × 2 轴，**全部相等**（`data/debug/merged_segments_capture/20261220_run1/offline_prep/dry_run_default_parity.json`）。
- 守卫边界：`--steps 31`/`257` → 退出码 2；`--window-lo 1.5,0`、`--window-hi 1` → 退出码 2；单给 `--window-lo` → 退出码 2；窗口倒置或边长 < 256 px → 退出码 2；`--steps 64` + 合法窗口 → 退出码 0。
- 单元测试：`tests/ao_shaping/tools/slm/test_beam_extent_diagnostic_window_20261220.py`（新增，含窗口内/外掩膜范围断言、`resolve_steps` 边界、`validate_scan_windows` 重叠拒绝、CLI 参数守卫）+ `tests/ao_shaping/tools/slm/test_beam_extent_sweep.py`，共 43 passed。
- 相关既有测试：`tests/ao_shaping/gui/slm/test_exposure_probe.py` 39 passed；`test_cli_help_golden.py -k beam_extent` 2 passed（该工具的 `--help` 面未变）。

## 6. 需要用户确认的事项

1. 下一次可用上机时段（本方案按单次 45~60 min 规划）。
2. 是否**单独授权**开启 SLM 与相机（本方案不包含激光开启）。
3. 是否接受 b 项窗口取面板中心 640×600 px；若希望换窗口，只需保证每边长 ≥ 256 px 且落在面板内。
