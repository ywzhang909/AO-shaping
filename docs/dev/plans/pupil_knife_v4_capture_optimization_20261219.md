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

理论每点用时：1 次传输 + 0.5 s dwell + 64 次纯读（去掉 63 次传输与 dwell），
据中止批次实测读数 ~10 s、传输 ~19 s 拆分，预计从 ~71 s/点降到 ~11 s/点量级。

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

## 机上等价性验证（待设备恢复）

`scripts/slm/pupil_knife_v4_capture_equivcheck_20261219.py`：设备在线时对 **x 轴
8 点 × 64 帧 × 0.025 ms** 同时跑冻结与优化循环，逐项比较均值帧 uint16 全等、
方差 `max|d|==0`、`_frame_stats` 五字段全等、三档剖面 `E` 全等，并记录
`seconds_frozen / seconds_opt / speedup`。任一项不等即 FAIL，**不以近似放行**。

## 未做（有意拆分）

- 仿射窗口中心 `(M, b)`（拟合自平场零级 + 双倾斜参考帧，替代标量
  `EXPECTED_SHIFT_CAM`）属于**窗口放置几何**改动，非采集速度改动；留作后续独立
  设计，避免把采集提速与窗口几何混在一个补丁里，各自独立核验门控中性。
- 任何门控常量、`DWELL_S`、`PERIOD`、`FULL_SCALE`、`FLAT_PEAK_RANGE`、
  `MIN_SHIFT_CAM` 一律未动。

## 设备状态

SLM #1 驱动板 2026-12-18 23:12 复测 `-10002 未找到USB设备`，当日第二次间歇
USB 故障。上机等价性验证与后续重做 P2 需先物理断电重启驱动板并确认设备枚举；
在此之前不进行任何新上机采集。
