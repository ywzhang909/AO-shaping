# SLM 灰度→相位 LUT 校准 (slm-lut)

> **运行环境**: 离线 (纯源码静态分析; 不开设备)

## 1. 这条命令做什么

在 SLM 上同时写入**半屏参考光栅 + 半屏测试光栅** (上半屏恒定满深度闪耀参考，下半屏扫描深度/偏移)，同帧测量两半 +1 级衍射效率的比值 (相互抵消激光漂移)，由 sinc² 效率曲线反演灰度→相位映射，输出正向/逆向 LUT (`lut_forward.csv`/`lut_inverse.csv`/`lut.npz`)，之后可通过 `slm.load_lut(dir)` 加载，由驱动在相位写入时自动补偿灰度↔相位非线性。

## 2. 调用关系

```mermaid
graph TD
    CLI["main.py · slm-lut"]
    RUN["tools/slm/calibration/lut_runner.py · run()"]
    CCD["drivers/ccd/ · MIICamera/DahengCamera"]
    SLM["drivers/slm/santec.py · Santec (display_data 直接写 uint16)"]
    
    CLI --> RUN
    RUN --> CCD
    RUN --> SLM
```

## 3. 校准原理

- **参考半屏**：周期 `period-ref`，固定最大闪耀深度 (2π 相位包裹)
- **测试半屏**：周期 `period-test`，扫描灰度/偏移
- 同帧测量两半 +1 级衍射光斑能量比 `η_test / η_ref`
- 激光功率漂移在同一帧内相互抵消
- 由理论效率曲线 `η(φ) = sinc²(φ/2π)` 反演 `φ(gray)`
- 输出：`gray → phase` (正向 LUT)、`phase → gray` (逆向 LUT)

## 4. 两种扫描方法

| 方法 | 说明 | 适用场景 |
|------|------|----------|
| `depth` (默认) | 缩放闪耀峰值灰度，保持相位斜率 | 标准校准，覆盖全 2π 范围 |
| `offset` | 均匀灰度偏移，相位斜率固定 | 对照实验，验证幅度非线性 |

## 5. 主要选项

| 选项 | 说明 | 默认值 |
|------|------|--------|
| `--method` | 扫描方法 (depth/offset) | depth |
| `--period-ref` | 参考半屏闪耀光栅周期 (SLM px) | 64 |
| `--period-test` | 测试半屏闪耀光栅周期 (SLM px) | 32 |
| `--gray-step` | 灰度扫描步长 | 16 |
| `--exposure-ms` | 初始相机曝光 (ms) | 0.03 |
| `--n-frames` | 每灰度点平均帧数 | 10 |
| `--camera-type` | 相机类型 (miicam/daheng) | miicam |
| `--cam-id` | 相机 ID | 0 |
| `--settle-time` | SLM 写入后稳定等待 (s) | 0.3 |
| `--slm-number` | SLM 设备编号 | 1 |
| `--slm-wavelength` | SLM 工作波长 nm；2π 对应灰度由设备动态查询 | 1064 |
| `--spot-window` | 光斑 ROI 窗口 (奇数) | 41 |
| `--bright-floor` / `--saturation-stop` | 联合自动曝光阈值 | 0.02 / 0.9 |
| `-o, --output` | 输出目录 | data/slm_lut |
| `--display/--no-display` | 是否弹出 matplotlib 图窗 | False |

## 6. 关键实现细节 (红线)

### 校准图案使用 uint16 原始灰度直接 `display_data` 写入
**严禁经过 `create_phase_from_array()`** —— 弧度转换会损坏灰度值：
- `create_phase_from_array()` 将输入作为**弧度**处理 (mod 2π → 弧度/2π × 1023)
- uint16 灰度值会经过不必要的弧度转换而被静默损坏

### 同帧差分消除漂移
参考与测试光栅在**同一帧**同曝光下测量，激光功率漂移、相机增益漂移全抵消。

### 自动曝光联合判据
`bright_floor` (最低亮度阈值) + `saturation_stop` (饱和停止阈值) 双门控，避免欠曝/过曝。

## 7. 输出契约

输出目录 `data/slm_lut/run-<时间戳>/`：
- `lut_calibration.png`：η/g、φ/g、逆 LUT 三图
- `lut/`：`lut_forward.csv` (gray→phase)、`lut_inverse.csv` (phase→gray)、`lut.npz` (NPZ 归档)
- `calibration_frame.npy`：校准帧
- `records.pkl`：g/eta/phi/inverse_gray/meta/p_ref/p_test 全量记录

## 8. 加载与使用

```python
slm = Santec(slm_number=1)
slm.open()
slm.load_lut("data/slm_lut/run-20260101_120000/lut")  # 加载 LUT 目录
# 之后 create_phase_from_array() 内部自动应用 LUT 补偿
```

## 9. 示例

```bash
# 默认 depth 扫描 (推荐)
python src/ao_shaping/main.py slm-lut --period-ref 64 --period-test 32 -o data/slm_lut

# offset 对照方法
python src/ao_shaping/main.py slm-lut --method offset -o data/slm_lut
```

## 10. 2π 灰度工作值与 #238 探测边界（2026-11-19）

本节记录 #238 灰度探测的结论，与 §3 的 sinc² 反演原理区分：原理成立，但在当前光路下单组闪耀光栅数据不足以唯一反演。

- **工作值**：1064 nm 下 2π 灰度取设备回读 **993**（phase=206 ⇒ 2.06π），不是 radian→gray 标尺上限 1023；设备拒绝更小值。零级地板相位 ≥ 2.06π 时饱和于约 2.86%。
- **光学拟合简并**：γ（灰度→相位非线性）、g₂π 与条纹对比度在单组数据中不可分辨；跨灰度幂律只能给 938±11、CI[917,961]，885/1023 强排斥。此前峰值法结论**已撤回**，不再作判据。
- **反演公式纠错（勿重犯）**：错误做法是 `cos(phi) = (e0n - A) / B`，其中 `e0n = η₀/(η₀+2η₁)` 是按实测级次和归一化的量。归一化分母随灰度变化，`e0n` 不是绝对效率、A/B 定标无物理意义，会把归一化漂移误当相位响应变化、加重简并。正确做法是直接对绝对级次效率拟合：对称二值相位光栅有 `η₀ = cos²(φ/2)`、`η₁ = (4/π²) sin²(φ/2)`，e 域最小二乘无偏（SD<1 灰度，993→992.9），第二零点直接定 g₂π 且与 γ 无关。
- **串扰**：cell 128 px / gap 64 px 使小像素核跨不过间隙、观测稀释约 16×，现有数据只能判「未检出 / 不可判定」，不能宣称无串扰。
- **二值光栅破简并（run1 实测，2026-11-19）**：对称二值相位光栅的绝对级次效率拟合在 landmark 模型内拆开了 γ–g₂π 简并——折叠估计 g₂π≈**962.7**、CI95 [959.2, 966.1]，条件 γ≈**0.906** [0.884, 0.920]；±1 级 minima 约 951.7 / 981.3，综合工作值取 **g₂π≈964 ±13**（[951, 978]）。理想 e 域自由拟合 898 / 929.8 因 duty/对比度简并明确不采信。该值比设备回读 993 低约 29 灰度、与幂律区间 938±11 重叠，**尚不足以判决替换 993**；设备回读仍为当前工作值。结论依赖 landmark 模型，非绝对标定。
- **run2（32 px）未完成**：采至 gray=928（第 725/969 帧）时 SLM 写入报 `-10032`（USB其他错误）中止，缺 936..1023 回归段，部分数据退化；finally 已关 SLM/CCD/释放锁、无残留占用，但平场归零失败。32 px **未收紧** g₂π。重测需健康设备会话（fresh open + 读写自检，假死按已知流程手动重启控制器），且必须覆盖完整灰度序列，见 `../dev/next_experiment_plan_20261203.md` §2.1 T-H。
- **run4（32/48 px）已采集并完成离线拟合、但不采纳为标定**：`data/experiments/issue238_binary_phase_20261119/run4_period_sweep/period{32,48}/`（全新目录，不复用 run3）。两段各 969 帧（960 binary + 9 曝光 bracket），`status=ok`、设备与锁正常释放。fold g₂π=952.6 [948,956] / 946.9 [945,950]，均低于回读 993；束功率漂移 13–32%、e-fit 残差高、±1 极小系统分裂、CI 只含帧噪声，只记为「存在未解释系统差异」，**不改工作值 993、#238 仍 OPEN**；判读口径见 `../dev/next_experiment_plan_20261203.md` §2.1 T-H。
- **数据**：`data/debug/issue238_gray_phase_20261119/run1/`（155 帧，12-bit）、`data/debug/issue238_binary_phase_20261119/run1/`（二值光栅拟合）、`data/experiments/issue238_binary_phase_20261119/run4_period_sweep/period{32,48}/`（32/48 px 原始帧，拟合完成、未采纳为标定）；详细设备记录、破简并方案与 `-10032` 中止见 [../dev/agent_notes_20261119.md](../logs/device-calibration/agent_notes_20261119.md)。

## 11. 注意事项

- `--camera-type` 必须与本台相机一致。默认 `miicam`；大恒实验系统上不加 `--camera-type daheng` 会直接失败 (`miicam.HRESULTException: 请求的资源在使用中`)
- 曝光时间建议从 0.03 ms 起步，自动曝光会自动调整
- 校准耗时约 (1024/16) × 10 帧 × 0.3s ≈ 32 分钟