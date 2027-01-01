# diff_beam 失败个案台账

> **过程记录**，由 `python scripts/report/extract_failure_notes.py --write` 自动生成，勿手改正文条目；
> 补充经验请写回对应的正式报告，再重跑本脚本。
> **不作为现行结论依据**——每条均回链正式报告与设备任务启动脚本。
> 文档状态：历史冻结（个案事实以来源报告为准）。

共 2 条。

## F-undated-02 6. 硬件运行注意事项 (SLM200 + 大恒)

- **日期**：未标注　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../diff_beam/diff_beam_frame_analysis/README.md)
- **设备任务启动脚本**：`scripts/slm/diff_beam_frame_analysis.py`
- **关联排障条目**：待归纳

- SLM 内存槽: 相位写入用 2~125 槽随机轮换, 排除当前显示槽 (同 diff-shaping)
- 0 级定位: 帧 `argmax`, 不要用几何中心/任何质心 (见 §2; 2f 光路轴心不居中)
- **看门狗**: runner 对 SLM open / 相机首帧采集有 `--capture-timeout` 超时;
  挂死处置见 AGENTS.md (diff-shaping 硬件闭环挂起条目, 同 SLM/相机)
- 分析: `uv run --group ml python scripts/slm/diff_beam_frame_analysis.py
  --run-dir <dir> --plot` → `frames_overview.png` + `spot_vs_target.png`

## F-undated-01 2. 🔴 0 级光斑定位 bug 链 (2026-09-10 实验系统修复) — 目标方框与实测光斑错位

- **日期**：未标注　**状态**：未标注　**证据密度**：17
- **证据来源**：标题信号
- **来源报告**：[README.md](../../../diff_beam/diff_beam_frame_analysis/README.md)
- **设备任务启动脚本**：`scripts/slm/diff_beam_frame_analysis.py`
- **关联排障条目**：待归纳

### 最终结论 (实验系统验证后)

**0 级光斑位置必须用帧全局最大 (argmax)**。三种候选方法在全帧
(2592x1944, 大恒) 实测对比:

| 方法 | RUN1 (900µs) | RUN2 (1200µs) | 结论 |
|------|-------------|---------------|------|
| **argmax (0 级)** | **(705, 1781)** | **(701, 1780)** | ✅ 真正光斑, 两次运行稳定 |
| corner-max 二值质心 | (712, 1779.7) | (713, 1806.4) | ❌ 偶然近似 (RUN1 差 7px), 高曝光漂移 26px |
| 去背景强度质心 | (863.9, 1329.6) | (870.8, 1437.7) | ❌ 被全帧光晕拖偏 150~450px |

argmax 是唯一可靠锚点: 实验系统 20×20 方形成形验证 Correlation **0.0000 → 0.8776**,
footprint **20×22px**, target 框中心 (698.5, 1780.5) 与最终光斑 argmax (694,1777)
偏移仅 4.5/3.5px。诊断过程详见下方时间线。

### 时间线 (为什么会错两次)

1. **初版**: 复刻 axis_beam_runner 的 `intellij_center` (corner-max 二值质心 +
   0.4*peak 实心回退)。在 axis 有效 (配合 `--cam-size 160` 开窗), 在 diff-beam
   全帧失效: 杂散光亮点污染二值 mask; 小光斑 (fd~16px) 使实心检查恒 False。
   原始 bug 运行 target 落在 (712, 1780) —— 恰巧接近真实光斑 (705,1781),
   Correlation 0.69, footprint 15x16px (尺寸换算问题, 见 §3)。

2. **第一次"修复" (错误方向)**: 改为**去背景信号强度质心**
   `centroid(clip(frame-bg,0))`, 并把它与 `_record_frame` 的强度质心记录
   (863.9, 1329.6) 对齐当作"真值"。**这是错误的**: 强度质心在这台相机上
   被全帧光晕 (6.9-7.3% 像素非零, 光晕总能量 >> 光斑) 拖偏 150~450px。
   用所谓"记录一致"自我验证, 反而把 target 移到远离光斑的位置 →
   Correlation 0.0000, footprint 20x22px 但 target 框内能量仅 0.0001
   (框在 (870,1437), 真光斑在 (694,1779), 完全没盖住)。

3. **最终修复 (正确)**: `cy, cx = np.unravel_index(np.argmax(signal), signal.shape)`
   —— 0 级光斑 = 帧全局最大。这一次实验系统验证 Correlation 0.8776, target 框

…（正文截断，完整证据见来源报告）

