# slm 排障对照条目

> **过程记录**，由 `python scripts/report/extract_failure_notes.py --write` 自动生成，勿手改；
> 每条为「症状 → 根因 → 处置 → 验证」四段，个案证据在 `../failure/{topic}.md`。
> **不作为现行结论依据**——现行结论以正式报告为准。
> 文档状态：历史冻结（条目若被后续报告推翻，重跑脚本即刷新）。

共 6 条。

## T-slm-01 3.1 修复前后对比

- **症状**：修复
- **支撑个案**：T-20261001-01, T-20261001-02, T-20261001-03, T-undated-03, T-undated-04, T-undated-08, T-undated-09, T-undated-10 …
- **根因**：根因: 旧网格 `ddx=linspace(-1,1,width)`, `ddy=linspace(-1,1,height)*(h/w)` (`radius` 未参与),
- **处置**：修复后实测**:；建议**: 用 `zernike-matrix` 重标一次响应矩阵 —— 旧矩阵是在归一化下测得的, 幅度维度无物理意义。；修复: 网格改为 `(pixel - center) / radius`, 单位圆 = 恰好 `radius` 像素, 真圆而非椭圆。
- **验证入口**：[bench_calibration_20261001.md](../../../slm/bench/bench_calibration_20261001.md)、[daily_2026-09-08.md](../../../slm/daily/daily_2026-09-08.md)、[daily_2026-09-16.md](../../../slm/daily/daily_2026-09-16.md)

## T-slm-02 3. 本次会话中**被推翻的三个结论** (自我纠错记录)

- **症状**：推翻
- **支撑个案**：F-20261001-01, F-20261001-02, F-20261001-03, F-20261022-01, F-undated-08
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[bench_calibration_20261001.md](../../../slm/bench/bench_calibration_20261001.md)、[differentiable_opt_report.md](../../../slm/differentiable_opt/differentiable_opt_report.md)、[sim_nonideality_20261022.md](../../../slm/diffraction_efficiency/sim_nonideality_20261022.md)

## T-slm-03 7 诊断

- **症状**：诊断
- **支撑个案**：F-undated-11, F-undated-13, T-undated-05, T-undated-16
- **根因**：根因**: Zernike 半径 ≈ 光束半径 (实测 200px) 时, 大幅度高阶模式把子孔径光斑推出有效区 → DLL Zernike 拟合崩溃, `|resp|` 暴涨 (实测最高 4288)。故标定应取 **R ≈ 1.5×光束半径**。
- **处置**：见来源报告
- **验证入口**：[report.md](../../../slm/gs_control_1000px/report.md)、[report2.md](../../../slm/report2.md)、[report.md](../../../slm/zernike_response_matrix_report/report.md)

## T-slm-04 已确认的陈旧原点根因与相关性四列对照

- **症状**：根因
- **支撑个案**：T-20261117-01, T-20261117-02, T-undated-07
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[fwdmodel_fit_20261117.md](../../../slm/differentiable_opt/artifacts/fwdmodel_fit_20261117/fwdmodel_fit_20261117.md)、[status_20261117.md](../../../slm/differentiable_opt/status_20261117.md)、[report2.md](../../../slm/report2.md)

## T-slm-05 2. Zernike 相位功能问题定位 (源码级)

- **症状**：定位
- **支撑个案**：T-undated-01, T-undated-02
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：应在连接后从 `st.session_state["slm{n}_pixel_pitch_um"]` / `_width` / `_height` 读取硬件默认。
- **验证入口**：[daily_2026-09-08.md](../../../slm/daily/daily_2026-09-08.md)

## T-slm-06 6. 机制排序 (按当前证据)

- **症状**：证据
- **支撑个案**：F-undated-12, T-undated-06
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[report.md](../../../slm/lut_checker_20261111/report.md)、[README.md](../../../slm/slm_square_spgd/README.md)

