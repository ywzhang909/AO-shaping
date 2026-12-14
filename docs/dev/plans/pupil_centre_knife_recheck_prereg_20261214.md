# 旋转后光瞳中心刀口复测 预注册（2026-12-14）

状态：**冻结**（本文件提交后不再修改；如需变更，另起新版本文件）。

## 1. 目的

用 +1 级（调制光）半平面刀口扫描实测旋转后照明光瞳的中心与半径，确认或否定以下假设：

- H0（旧值）：`PUPIL_CENTRE_PANEL=(1320.0, 824.5)`。离线核查认为它是刀口下降区间两端的中点，不是半降点。
- H1（新候选）：中心约 `(987–1007, 660–720)`。来源为刀口 x 剖面半降点 ≈(1007, 686) 和 panel_locate 加权质心 ≈(987, 660)。

本复测只确定几何参数（G2），不评价调制效率，也不替代已冻结的调制预检预注册 `modulation_precheck_postrotation_prereg_20261214.md`。

## 2. 方法（复用现有脚本，不改代码）

- 脚本：`scripts/slm/hwverify_pupil_knife_edge_20261212.py`，`--axis both`，参数全部用默认值：`PERIOD=32`，`SWEEP_X=(350,1750,15)`，`SWEEP_Y=(150,1150,15)`，`--exposure-ms 0.1`。
- 信号：+1 级窗口能量（`FIRST_ORDER_HALF=64`），不用零级。
- 输出目录（新建）：`data/capture/pupil_geom_rotation_20261214/knife_recheck_r1/`。已有采集不重跑，不覆盖。
- 设备纪律：`wait_until_idle` + `DeviceLock`，打开后调用 `require_drive_board_entry(slm)`，在 finally 中释放锁。
- 离线干跑：`--simulate` 已在 2026-12-14 20:49 通过（植入 (1050, 712.5, R=262)，恢复 (1050.28, 715.01)，Rx=262.40，Ry=263.54，判定 `PUPIL_EDGE_CONVERGED`）。

## 3. 判据（冻结）

- 采集有效性：使用脚本内置的 C1–C6（含 C5b），阈值不改。C6 中心先验为 (1050.0, 712.5)，容差 80 px。两个 H1 候选都落在这个容差内。
- K1 中心确认：判定为 `PUPIL_EDGE_CONVERGED` 时，以拟合得到的 (cx, cy) 作为新中心。
- K2 判别 H0/H1：
  - |cx − 1320| > 100 且 |cy − 824.5| > 60，则否定 H0。
  - 拟合中心到最近 H1 候选的距离 ≤ 40 px，则支持 H1。
  - 两条都不满足时，记为 **needs decision**。
- K3 半径：R = (Rx + Ry)/2 作为后续调制预检重新冻结半盘半径的依据。是否重新冻结，另起新版本的预注册决定。
- 判定为 `PUPIL_EDGE_UNCONVERGED` 时，不采用本次结果，不当场加扫，记为 needs decision。

## 4. 中止条件

SLM 控制器未就绪、`require_drive_board_entry` 失败、`wait_until_idle` 不空闲或 C1 饱和时，立即中止并释放锁，不重试。
