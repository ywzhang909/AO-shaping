# 阶段3对照（反演盘 vs 迁移优化器终盘，同曝光）— 本车道路径说明

本目录是单车道任务目录：采集、判定、离线复算与报告全部落在这里，
不触碰共享索引、他车道文件与冻结脚本。

目录约定：

- `collect_compare_20261223.py` — 本任务专用采集脚本（排队、设备互斥、
  设备身份核验、曝光窗口、光瞳门、同曝光采集、原始帧保存、事件时间线）。
- `analyze_compare_20261223.py` — 离线复算与判定脚本（重读原始帧，复算冻结
  三指标与诊断口径，只读分析，不碰设备）。
- `plot_compare_20261223.py` — 图表生成脚本（窗口图像、三指标对比、历史批次并列）。
- `fig_*.png` — 报告图表。
- `acq_<UTC戳>/` — 采集输出（原始全幅 uint16 帧、`flat_exposure.npy`、
  `work_pupil_mask.npy`、`compare_record.json`、`device_release.json`）。
- `REPORT.md` — 正式中文报告（含全部命令、退出码、哈希与三指标）。

冻结口径（一字不改，仅只读引用）：

- 冻结判定保持 `PUPIL_RADIUS_HARD_FAIL`，冻结前置未裁决；本任务的工作光瞳
  （第6次采集 x 轴两遍一致二次拟合 r_star=229.7619 px、centre=1146.8725 px，
  y 轴沿用既有估计 712.5 px，硬边门半径取 x 轴 r_star）**仅为工程近似**，
  不构成对冻结判定的翻案或重裁决。
- 冻结实现与判据：`scripts/slm/hwverify_halfplane_20261214.py`、
  C5b_fit_stability、FIT_STABILITY_R_TOL=0.10、FIT_STABILITY_CX_TOL=40.0、
  R_pass1 基准，以及 `scripts/slm/pupil_recheck_20261222.py`、
  `scripts/slm/shaping_compare_20261222.py` 均不改动、不重跑。
- 相位盘与冻结分母：`data/debug/target_phase_offzero_20261211/phases/` 的
  `{shape}_inverted_phase_rad.npy` / `{shape}_final_phase_rad.npy`，按
  `live/capture_manifest.json` 的 `plates_sha256` 逐盘校验后使用；
  目标 cross/star 边长 600 CCD px、中心 (1654.8, 1107.1) CCD 系、600 px 离轴；
  冻结分母取该 manifest 的 `frozen_denominators`。

判定口径：冻结三指标 EE_ROI / 核心区 CV / 目标 Pearson 联合裁定，
未扣减口径为唯一判定；扣台基/扣零级仅进诊断表，不构成翻案。
