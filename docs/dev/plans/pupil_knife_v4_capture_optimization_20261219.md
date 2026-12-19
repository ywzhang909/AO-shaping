# v4 光瞳中心刀口复测：采集循环离线加速（2026-12-19）

## 背景

`device_20261218T190000Z`（P2，`0.025 ms` 锁曝光）在 X=192/243 处因 SLM 写相位
内存 USB 错误 `-10032` 中止，设备随后枚举失败 `-10002`（当日第二次间歇 USB
故障）。中止前 X 轴稳态段每点中位 **71.1 s**，其中 dwell 32 s + 64 次相位传输
~19 s + 64 次单帧读 ~10 s + 统计 ~8 s。全扫描（2 轴 × 243 点）若按此速率约
9.5 h。本工作**只在离线**优化采集循环，为下次上机缩短用时，**不改动任何冻结
门控**（§3.1 / G1′–G6′ / V1–V8 全部原样）。

## 逐帧成本链（冻结实现，已核实）

冻结 `_capture_axis_sweep_v4` 每点 64 帧，每帧调用
`grab_locked_exposure_frame`：

1. `KV3.S2B1._display(slm, phase, ENC_SCALE)` —— 一次相位传输；
2. `sleep(DWELL_S=0.5)` —— 一次稳定等待；
3. `cam.get_numpy_image(n_sample=1, skip_first=False)` —— 单帧读（`skip_first=False`
   时不丢弃首帧，恰好一次 `__take_one_shot`）；
4. `_frame_stats(frame, FULL_SCALE)` 并在 `saturated_px != 0` 时硬停。

同一 `edge` 下 64 帧相位完全相同，故 (1)(2) 重复 64 次是纯冗余。

## 关键坑：`n_sample=64` 突发不可用

驱动器 `get_numpy_image(n_sample=64)` 只累加 `float64 total` 并返回均值
`AveragedFrame`，**丢弃全部逐帧数据**。若直接用它，冻结循环的「任一单帧
`≥FULL_SCALE` 立即硬停」保证会丢失，只对均值判饱和 —— 这是判据层面的差异，不是
纯提速。故优化版**不用硬件突发**，改为逐帧读取并按帧保留硬饱和检查。

## 优化设计（输出与冻结逐位等价）

`scripts/slm/pupil_knife_v4_capture_optimized_20261219.py::capture_axis_sweep_v4_optimized`：

- 每点**一次**相位传输 + **一次** `DWELL_S`；
- 64 帧逐帧 `get_numpy_image(n_sample=1, skip_first=False)`，自行累加 `sum`、
  `sumsq`，并对每帧做 `≥FULL_SCALE-0.5` 计数，`!=0` 立即 `RuntimeError`（与冻结
  同文案、同时机）；
- 均值帧 / 方差 / `_frame_stats` / `_window_energy` / 剖面 / uint16 scale16 保存
  格式全部沿用冻结实现；
- 相位按 `(axis_i, edge)` 缓存，避免重算 `build_halfplane_ramp`；
- 输出 dict 字段与冻结一致（`xs`/`profiles`/`stats`/`mean_total`），另附 `timing`。

## 离线自检结果

`python -m scripts.slm.pupil_knife_v4_capture_optimized_20261219 --self-check`
（合成帧替身，不打开任何设备）：

- `candidate_equivalent=True`；
- 相位传输：冻结 **128 次/2 点**（逐帧）→ 优化 **2 次/2 点**（逐点）；
- 均值帧/方差帧 sha256 全等、`_frame_stats` 五项全等、三档半窗剖面全等。

实测每点用时（机上，见下节）：8 点合计 62.54 s，约 7.82 s/点；其中传输+dwell
6.79 s、64 次纯读 51.84 s。冻结循环控制点实测 62.31 s/点。

## 已采 192 帧的离线复核（能做与不能做）

中止批 `device_20261218T190000Z` 的 `frames/` 只保留了每点 64 帧的**均值帧**
（192 个 `sweep_x_0000..0191`）与 1 个方差帧；**逐帧原始序列未落盘**。因此逐帧
采集循环（相位传输 / dwell / 读帧 / 逐帧饱和硬停）**无法离线回放**——盘上没有
可喂入循环的原始帧序列。

可做的、已做：把这 192 个真实均值帧按 RFC 的存储标度（uint16 scale16 ÷16 还原
计数）走一遍优化模块**均值之后**的统计链（`_frame_stats` / `_window_energy` /
`_profile_from_window_energies`），确认全部 192 帧都能无异常 ingest，窗口能量与
剖面定义与冻结一致、均值帧 `saturated_px=0`。结论 PASS（192/192）。**注意这属弱
证据**：该段直接调用冻结原函数，主要证明「真实帧的 dtype/形状/窗口切片全部合法」，
不构成两种实现的独立比对；真正逐位等价由合成自检（帧 sha256 全等）给出，权威
证据是设备恢复后的机上等价性验证。

## 机上等价性验证（2026-12-19 06:08–06:17 UTC，PASS）

物理复位 SLM #1 驱动板并确认设备枚举恢复后，执行
`scripts/slm/pupil_knife_v4_capture_equivcheck_20261219.py`（输出目录
`data/debug/pupil_knife_v4_equivcheck_20261219T060856Z/`，见该目录
`equivcheck.json` 与 `equivcheck_runtime.log`）。全程持 `DeviceLock`，开设备前
空等 210 s；结束时 `slm_closed=true`、`cam_closed=true`、`lock_released=true`
（`device_release.json`，`finished=2026-12-19T06:17:20Z`）。

采集条件与冻结口径一致：x 轴 `axis_i=1`，`xs` 取冻结 `sweep_coords("x")` 的已采
无饱和区间索引 `[0, 27, 55, 82, 109, 136, 164, 191]`，值
`[288.0, 504.0, 728.0, 944.0, 1160.0, 1376.0, 1600.0, 1816.0]`；每点 64 帧、曝光
0.025 ms。平场 `peak=3181.0`、`saturated_px=0`（在冻结
`FLAT_PEAK_RANGE=(2050,3450)` 内）；零级峰 `(1270.0, 1152.0)`，x 轴倾斜参考 +1 级峰
`(1507.31, 1163.10)`，折叠位移 `237.57 px ≥ MIN_SHIFT_CAM=150.0`。512 帧原始
uint16 帧全部落盘至 `raw_frames/raw_x_0000..0007.npy`（逐帧 sha256 见
`raw_frames_sha256.json`；目录位于 `data/debug/` 下，受 `.gitignore` 忽略）。

证据分两层：

1. **逐位等价（硬判据，真实帧精确回放）**：把机上优化循环实采的同一 512 帧序列
   分别喂入冻结 `_capture_axis_sweep_v4` 与优化 `capture_axis_sweep_v4_optimized`
   （`_ReplayCam` 按序返回同一帧、`_AuditSLM` 只记录不驱动硬件；回放期间临时把
   `time.sleep` 置空并在 `equivcheck.json` 中审计记录）。
   - `replay_frozen_vs_replay_opt` 逐位比对 `diffs=[]`：8 点均值帧 uint16 与方差帧
     float32 字节全等、`_frame_stats` 五项全等、三档半窗剖面全等、`mean_total`、
     `xs` 与输出文件集一致；冻结回放与优化回放均消费 512/512 帧；
   - 相位审计：冻结回放 512 次相位传输/显示（8 点×64），优化回放与优化活采各 8 次
     （逐点 1 次）；逐点相位 sha256 摘要三方一致；`max_grayscale=993`、
     `wait_time_s=0.0`；
   - `live_opt_vs_replay_opt` 逐位比对 `diffs=[]`：机上优化活采输出与同帧优化回放
     逐位一致；
   - 回放耗时（无 dwell）：冻结 96.84 s、优化 39.73 s，仅作记录，不作门控。
2. **物理统计对照（软判据，非逐位）**：相机噪声使两次独立物理采集不可能逐位相等。
   在控制点 `xs[4]=1160.0` 另用冻结循环独立活采一次（64 次相位传输+dwell，62.31 s），
   与同点优化活采的 64 帧均值比较，预登记阈值 `r ≥ 0.99`、相对偏差 ≤ 5%：
   - 全帧 Pearson `r = 0.99958`；
   - 总能量相对偏差：脚本原始计数和（含约 15 counts 背景）为 `-0.0008%`；对同一
     两帧按 u16/16 还原并扣除中值背景后的总计数偏差为 `-0.056%`；
   - 三档半窗背景扣除能量相对偏差：`h32 -3.15%`、`h96 -3.19%`、`h160 -2.78%`；
     对应剖面相对偏差 `-3.22% / -3.28% / -2.89%`，全部 ≤ 5%；
   - 该层只为两次独立物理采集的统计一致性，**不构成逐位等价证明，也不改写任何
     冻结门控判定**。

实测用时：优化活采 8 点 `62.54 s`（传输+dwell `6.79 s`、64 次纯读 `51.84 s`），
约 `7.82 s/点`；冻结控制点单点 `62.31 s/点`。按此全量两轴 486 点估计约 `1.06 h`
（冻结循环约 `8.4 h`）。`verdict.ok=true`、`errors=null`，全部冻结门控常量未改动。

## 未做（有意拆分）

- 仿射窗口中心 `(M, b)`（拟合自平场零级 + 双倾斜参考帧，替代标量
  `EXPECTED_SHIFT_CAM`）属于**窗口放置几何**改动，非采集速度改动；留作后续独立
  设计，避免把采集提速与窗口几何混在一个补丁里，各自独立核验门控中性。
- 任何门控常量、`DWELL_S`、`PERIOD`、`FULL_SCALE`、`FLAT_PEAK_RANGE`、
  `MIN_SHIFT_CAM` 一律未动。

## 设备状态

2026-12-18 23:12 复测 `-10002 未找到USB设备`，当日第二次间歇 USB 故障。
2026-12-19 用户物理复位 SLM #1 驱动板后：Windows 设备枚举恢复（FTDI FT601
USB 3.0 Bridge Device、USB3.0 Camera 均正常），`panel_state_dump_20261128.py
--execute` 开/关 SLM 成功且 `addressing_fingerprint` 与历史逐位一致
（`c1a9af4154973dea5b9d30bb7fea25b8d8e52344818e40bdf29ee0a644117152`）。
随后本等价性验证（06:08–06:17 UTC）完成 SLM #1 与 CCD id 0 的打开、采集、正常
关闭与锁释放，期间无 `-10002` 或其它 USB 错误。
