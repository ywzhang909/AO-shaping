# SLM 相位翻转灰度差扫描（2026-12-03）

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **数据/关联脚本**: [`scripts/slm/flip_gray_sweep_20261202.py`](../../../scripts/slm/flip_gray_sweep_20261202.py)
> **运行环境**: 硬件
> **说明**: 2026-12-03 SLM #1 + 大恒 CCD 相位翻转灰度差扫描 5 组配置汇总：blaze 16 px、曝光 0.05 ms、window_sum 判据；全帧 ~11 fps、ROI 200×200 ~209 fps，翻转响应全帧几十至几百 ms、稳定 4–8 s，方向不对称无系统性。
<!-- provenance:end -->

## 结论

2026-12-03 在 SLM #1 + 大恒 CCD 上完成 5 组相位翻转灰度差扫描（2026-12-04 离线汇总）。核心结论：

- **时间分辨率受相机帧率限制**：全帧配置实测 ~11 fps（请求 20000 fps），ROI 200×200 提升到 ~209 fps；翻转响应时间 `t_response` 全帧为几十至几百 ms（delta512 中位 360.4 ms），ROI 下 19.2–148.3 ms。
- **稳定时间远大于响应时间**：`t_settle` 量级 3.9–7.9 s（判据为 settle 窗口内 10% 幅度收敛），全帧配置普遍 6–8 s。
- **方向不对称无系统性**：同 Δgray 的 up/down 对 `t_response` 差异不单调，不能据此判方向性优劣；对比前须先核对 `gray_a` 起点。
- **配置可判读性差异大**：delta512（11/12 对判读）、windowsum_c（4/18 对判读）可判读；bitdepth12 仅 1/48 判读；windowsum 组全部 error，未获得可用数据。

## 环境

| 项目 | 值 |
|------|----|
| 日期 | 2026-12-03（UTC，采集时刻见各配置 `plan.json`） |
| SLM | SLM #1，波长 1064 nm |
| 图案 | blaze，周期 16 px |
| 相机 | 大恒（`cam_id=0`），曝光 0.05 ms |
| 判据 | `window_sum`，窗口半径 16，基线 3 s / settle 3 s，每对 repeat 3 |
| 汇总方式 | 2026-12-04 离线读取各配置 `flip_gray_sweep_summary.csv` |

## 扫描配置与结果

| 配置 | 灰度对数 | 采集行数 | 判读（measured） | `t_response` 中位 | `t_settle` 中位 | 实测 fps |
|------|----------|----------|------------------|-------------------|-----------------|----------|
| `bitdepth12` | 16（0↔64/128/256/512 及 250↔314/378/506/762） | 48 | 1 | 994.7 ms（唯一判读对，down 64→0） | 6963.2 ms | ~11 |
| `delta512` | 4 | 12 | 11 | 360.4 ms | ~6962 ms | ~11 |
| `roi200` | 1（up 250→378） | 3 | 3 | 76.6 ms（19.2/76.6/148.3） | ~7980 ms | ~209 |
| `windowsum` | 12 | 36 | 0（全部 error） | — | — | — |
| `windowsum_c` | 6（up/down 250↔378/506/762） | 18 | 4 | 67.6 ms（15.7/59.4/67.6/169.6） | 5659 ms（3854–7462） | ~20–22 |

配置差异：`bitdepth12` / `delta512` 采集 80 帧、窗口 8 s；`windowsum` / `windowsum_c` 采集 1800 帧、窗口 6 s；`roi200` 采集 2000 帧、窗口 8 s、ROI 200×200。

## 判读口径与注意点

- **组合响应**：测的是 SLM+CCD 组合响应，时间分辨率受相机帧率限制，不代表 SLM 纯相位翻转速度。
- **设备占用按对计**：每对调用一次 `run_speed_measurement`，设备（SLM/相机）开关与台面锁都按对计算。
- **方向对比先核对起点**：Δgray 相同的 up/down 两行起点不同（`gray_a` 不同），比较方向时须先核对 `gray_a`。
- **error / not_settled 的含义**：`error` 为采集或判读失败；`not_settled` 为采集窗口内未达 settle 判据。两组均不计入耗时统计。

## 数据

- `data/debug/flip_gray_sweep_20261203_bitdepth12/flip_gray_sweep_summary.csv`
- `data/debug/flip_gray_sweep_20261203_delta512/flip_gray_sweep_summary.csv`
- `data/debug/flip_gray_sweep_20261203_roi200/flip_gray_sweep_summary.csv`
- `data/debug/flip_gray_sweep_20261203_windowsum/flip_gray_sweep_summary.csv`
- `data/debug/flip_gray_sweep_20261203_windowsum_c/flip_gray_sweep_summary.csv`

各配置的 `plan.json` 与逐对 `r*/flip_*_result.json` / `*_trace.png` 同目录存放。

## 参考

- `scripts/slm/flip_gray_sweep_20261202.py`
- `src/ao_shaping/tools/slm/phase_speed/measure.py`（`run_speed_measurement` 判据与采集实现）
