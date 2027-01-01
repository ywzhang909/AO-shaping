# adaptive-optics 失败个案台账

> **过程记录**，由 `python scripts/report/extract_failure_notes.py --write` 自动生成，勿手改正文条目；
> 补充经验请写回对应的正式报告，再重跑本脚本。
> **不作为现行结论依据**——每条均回链正式报告与设备任务启动脚本。
> 文档状态：历史冻结（个案事实以来源报告为准）。

共 2 条。

## F-20261226-01 设备甄别与第一轮失败根因

- **日期**：2026-12-26　**状态**：未标注　**证据密度**：11
- **证据来源**：标题信号
- **来源报告**：[20261226_slm_flatness_loop.md](../../../adaptive-optics/logs/daily/20261226_slm_flatness_loop.md)
- **设备任务启动脚本**：`未登记溯源`（未登记，见 report/_migration/MIGRATION_INDEX.md 的 FILL_PROVENANCE）
- **关联排障条目**：待归纳

- 本机同时连接两台 Santec SLM。只读身份探针确认 `slm_number=2` 为新器件（2π=951，`LCOS-SLM`），`slm_number=1` 为旧器件（2π=993，`LCOS-SLM-001`）。12-24 旧/新器件调制 A/B 探针记录旧器件 modulate 未通过（峰峰值 6.95%）。
- 第一轮放大口径（16:22–16:34，`--radii 300,400,450,500 --slm-max-radius 500 --amps 2,5,10,20 --pupil-scale 1.3 --mask-threshold 0.1 --coverage-tol 3`，未指定 `--slm-number`，默认 1）打开了旧器件。阶段 1 平场参考创建成功（RMS 0.0354λ），但 shift_scan 全为噪声级（0.001–0.015λ，收敛 shift=(-180,20)）；224 点扫描响应随幅度 ∝1/amp 并饱和在约 0.017λ，线性度 0/56 通过，矩阵有效列 0/14、条件数 NaN，闭环三组增益均在 iter0 因“反解系数全为 0”停止，before/after RMS 均约 0.93λ。证据：`data/debug/zernike_correction_20261226/report_20261226_162237.json` 与 `raw_scan_20261226_162237.json`。
- 第一轮正常关闭（16:34:01 WFS 关闭、16:34:01 SLM #1 关闭）。副作用：WFS 用户参考重写为 0.0354λ 平场（旧参考已备份到该轮 debug 目录 `refs/`），WFS pupil 配置保存 2.670/3.122 mm，SLM #1 shift 配置保存 (-180, 20)。

## F-20261108-01 物理预测模型全局注册（issue #237）：全局亚像素 2D 平移

- **日期**：2026-11-08　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[20261108.md](../../../adaptive-optics/logs/daily/20261108.md)
- **设备任务启动脚本**：`scripts/slm/fit_defocus_forward_dataset.py`（正文推断）
- **关联排障条目**：待归纳

- `PhysicalForwardFit(..., registration_shift_ccd_px=None, learn_registration=False)`：
  新增可选全局注册 `(dy, dx)`，单位 **CCD px**。`None`=关闭；给定 `(dy, dx)` 且
  `learn_registration=True` 时注册成为 `torch.nn.Parameter`（`lr=.05`，并入 optimizer）；
  **`learn_registration=True` 而 `registration_shift_ccd_px is None` 直接 `raise ValueError`**。
- `fit.registration_value -> tuple[float, float] | None`：序列化友好只读（关闭时 `None`；
  开启时普通/可训练 tensor 均解包为 `(dy, dx)` float 元组）。**旧 checkpoint 缺省视为关闭**。
- `defocus_forward_core.registration_shift_vector(torch, shift, *, dtype=None)`：归一化为
  `(2,)` 张量、**顺序恒为 `(dy, dx)`**；`shift is None` 时 `raise ValueError`（调用前先判 None）。
- `defocus_forward_core.registration_sample_grid(torch, xy, shift)`：按注册平移相机采样网格
  `xy`；仅在注册开启时调用。
- 门禁：`tests/ao_shaping/algorithm/signal_processing/test_defocus_forward_registration.py`。

