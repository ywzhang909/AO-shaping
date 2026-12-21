# dual_spot_fsm 自动 PID 整定基准

<!-- provenance:start -->
> **生成脚本**: [`scripts/generate_dual_spot_fsm_tuning_report.py`](../../../scripts/generate_dual_spot_fsm_tuning_report.py)
> **复现命令**: `python scripts/generate_dual_spot_fsm_tuning_report.py`
> **运行环境**: 离线
> **说明**: dual_spot_fsm 自动 PID 整定：数字 FOPDT 阶跃响应 + 三公式对照 + 继电交叉验证 + 模拟相机全链路注入；实验设备接口仅预留，不访问硬件
<!-- provenance:end -->

## 结论

数字 FOPDT 阶跃响应可稳定反演过程参数：标称用例拟合 K=-0.4989（真值 -0.5000）、τ=0.4895 s（真值 0.5000 s）、θ=0.0530 s（真值 0.0500 s），归一化残差 0.0020。噪声 σ=1 与 100 Hz 降采样下三个参数仍在真值附近，整定系数符号一致（K<0 ⇒ P<0）。

三种经典公式给出的激进程度不同：Cohen-Coon / Ziegler-Nichols 的 |P| 较大，AMIGO 明显保守；继电反馈给出与开环同号的交叉验证值。整定值经 `ControlWorker.set_pid` 注入模拟相机 + 假串口全链路后，命令帧与组数均正常，无警告。

## 环境与方法

| 项目 | 值 |
|------|----|
| Python | 3.13.2 |
| NumPy | 2.4.4 |
| 设备 | 无（数字仿真 + 模拟相机 + 假串口） |
| 复现命令 | `python scripts/generate_dual_spot_fsm_tuning_report.py` |

- 激励：对 FSM 命令施加阶跃 `Δu`，在 `step_time` 后记录误差响应 `y(t)`；标称用例 Δu=100、阶跃时刻 0.8 s、时长 4 s。
- 拟合：对 `(θ, τ)` 做两阶段网格搜索（64×64 粗网格 + 两轮细化），每个候选点最小二乘解 `y = y0 + K·Δu·f(t)`，目标为最小归一化 RMSE；无 scipy 依赖。
- 符号约定：`K = Δy/Δu` 带符号；本对象 `K<0`。增量式 PID 与标准增益换算为 `P=Kp`、`I=Kp/Ti`、`D=Kp·Td`，直接匹配 `control.py` 的 `command += P·first + I·error/hz + D·second·hz`。
- 公式：ZN `Kp=1.2τ/(Kθ), Ti=2θ, Td=0.5θ`；Cohen-Coon `Kp=(1/K)(τ/θ)(4/3+θ/4τ)`；AMIGO `Kp=(1/K)(0.2+0.45τ/θ)`。完整 Ti/Td 见 `tuning.py`。
- 继电交叉验证：`Ku=-relay_sign·4d/(πa)`，`Kp=0.6Ku, Ti=Tu/2, Td=Tu/8`，`relay_sign=+1` 对应 `K<0` 的对象。

## FOPDT 诊断

| 用例 | K 真值 | K 拟合 | τ 真值 (s) | τ 拟合 (s) | θ 真值 (s) | θ 拟合 (s) | 残差 | 样本数 | dt (s) |
|------|--------|--------|------------|------------|------------|------------|------|--------|--------|
| 标称 | -0.5000 | -0.4989 | 0.5000 | 0.4895 | 0.0500 | 0.0530 | 0.0020 | 800 | 0.0050 |
| 噪声 σ=1 | -0.5000 | -0.4987 | 0.5000 | 0.4895 | 0.0500 | 0.0555 | 0.0201 | 800 | 0.0050 |
| 低采样 100 Hz | -0.5000 | -0.5000 | 0.5000 | 0.5002 | 0.0500 | 0.0505 | 0.0002 | 400 | 0.0100 |

## 三公式对照（标称用例）

| 方法 | Kp=P | Ti (s) | Td (s) | P | I | D |
|------|------|--------|--------|---|---|---|
| `ziegler_nichols` | -22.2040 | 0.1060 | 0.0265 | -22.2040 | -209.3929 | -0.5886 |
| `cohen_coon` | -25.1722 | 0.1248 | 0.0189 | -25.1722 | -201.6357 | -0.4759 |
| `amigo` | -8.7274 | 0.2146 | 0.0257 | -8.7274 | -40.6604 | -0.2241 |

### 各用例整定系数 P（增量式）

| 用例 | `ziegler_nichols` | `cohen_coon` | `amigo` |
|------|---|---|---|
| 标称 | -22.2040 | -25.1722 | -8.7274 |
| 噪声 σ=1 | -21.2295 | -24.0896 | -8.3621 |
| 低采样 100 Hz | -23.7796 | -26.9218 | -9.3174 |

## 继电反馈交叉验证

- 临界增益 `Ku=-25.4000`、极限周期 `Tu=0.2000 s`，方法 `ziegler_nichols_relay`。
- 整定：`P=-15.2400`、`I=-152.3965`、`D=-0.3810`。
- 与开环法方向一致（同为负值），幅值介于 ZN 与 AMIGO 之间。

## 全链路注入验证

- 选中公式 `cohen_coon`：`P=-25.1722`、`I=-201.6357`、`D=-0.4759`。
- 模拟相机 + 假串口：完成 20 组，闭环命令 21 条，串口帧 22 条，警告 0 条。
- 该验证只证明 `set_pid` 接线与命令格式正确；定量结论仍以上表的数字 FOPDT 仿真为准（模拟相机的光斑运动是逐帧线性平移，不含一阶惯性）。

## 实验设备使用路径（预留，未接入）

CLI 已接受 `--hardware` / `--port` / `--baud`，但当前版本**不访问硬件**：传入这些参数只打印提示，整定仍在数字模型上完成。实验设备接入应按以下顺序：

1. 先按 `../../../docs/dev/hardware_discipline.md` 与 `libs/skills/ao-optical-path-calibration/SKILL.md` 确认光路与设备状态。
2. 开环阶跃：在闭环外给 FSM 一个小幅阶跃（先在安全幅值内），同步记录误差响应时间序列与触发时刻。
3. 用 `fit_fopdt_detailed(times, response, step_size, step_time=...)` 拟合并检查残差；残差过大时先排查光路/饱和，不要直接套公式。
4. 用 `tune_from_step_response(..., method='cohen_coon')` 得到 `(P, I, D)`，经 `ControlWorker.set_pid(P, I, D)` 下发；首次实验从较小幅值起，密切监视误差与饱和。
5. 可选继电对照：施加受限幅值继电激励，用 `tune_from_relay` 交叉验证符号与量级。

- 原始结果见 `report/benchmarks/dual_spot_fsm_tuning/dual_spot_fsm_tuning_benchmark_results.json`；改动参数后重跑 `python scripts/generate_dual_spot_fsm_tuning_report.py` 即可复现。
