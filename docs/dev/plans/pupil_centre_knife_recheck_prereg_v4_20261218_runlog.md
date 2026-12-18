# 光瞳中心刀口复测 v4 上机运行记录（2026-12-18）

本文件是 `pupil_centre_knife_recheck_prereg_v4_20261217.md`（已冻结）的**运行记录附件**。
冻结文件本身逐字未改；判据、常数、扫描设计与 §10 冻结哈希一律以冻结文件为准。

## 1. 为什么现在记录

执行前置条件在冻结文件中定为：本次会话的 `optical_path_record.json` 必须 `probe_status=ok`。
光路六步探测需要额外占用 SLM/CCD/激光，属于新的设备占用。2026-12-18 晚间无人值守窗口
（操作者 `user:unsupervised-night-2026-12-18`）内，该前置条件未满足，因此 v4 的 `--device`
执行被**跳过**，没有任何 v4 实机帧产生。

## 2. 同窗口实际完成的设备工作

- 单面板原子采集（yan2026_phase_retrieval 车道，见
  `report/shape_trials/yan2026_phase_retrieval_20261217/README.md` §4），五个会话：
  `black`（0.05 ms）、`zerosquare`、`gssquare`、`flat`（0.05 ms）、复采 `black`（0.04 ms）。
  全部帧零饱和、跨会话峰位跨度 dy=0/dx=1 px。
- 该批帧的亮区落在约 100 px 见方的范围内，与 12-16/17 刀口给出的 R≈235、
  中心 (1016–1038, ~700–718) 量级相容，与冻结几何 R=262、中心 (1050.0, 712.5) 不符。
  这**不是** v4 的判定证据：v4 的门（G1′、G6′）只能由冻结扫描序列产生。

## 3. 待办（解阻后按冻结文件执行）

1. 先跑光路六步探测，写入本会话 `optical_path_record.json`（`probe_status=ok`）。
2. 再执行 `scripts/slm/hwverify_pupil_knife_v4_device_ready_20261217.py --device`，
   按冻结常数 `{32,96,160}` 半宽、`8 px` 步长、`243` 点/轴、曝光 `0.031 ms` 采集，
   原始帧逐帧落 `data/debug/pupil_knife_v4_*`。
3. 结果只用于决定真实光瞳中心与半径；是否改动冻结几何（R=262、(1050.0,712.5)）
   需另立判定与批准，本记录不预判。
