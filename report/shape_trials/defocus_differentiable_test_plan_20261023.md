# 离焦光路下的可微整形测试方案（2026-10-23）

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **数据/关联脚本**: [`scripts/slm/hw_differentiable_phase_opt.py`](../../scripts/slm/hw_differentiable_phase_opt.py)
> **数据/关联脚本**: [`scripts/slm/refit_defocus_uniformity_model.py`](../../scripts/slm/refit_defocus_uniformity_model.py)
> **数据/关联脚本**: [`scripts/slm/diagnose_defocus_sampling.py`](../../scripts/slm/diagnose_defocus_sampling.py)
> **数据/关联脚本**: [`scripts/slm/validate_defocus_exposure.py`](../../scripts/slm/validate_defocus_exposure.py)
> **数据/关联脚本**: [`scripts/slm/fit_forward_sampling_variants.py`](../../scripts/slm/fit_forward_sampling_variants.py)
> **运行环境**: 离线
> **说明**: 结合可微实验、离焦物理预测模型及曝光诊断制定探索性短块整形协议；本方案没有新增设备测量。
<!-- provenance:end -->

> [!WARNING] 过期历史存根
> 本文件是离焦光路下的**可微整形方案**（无新增测量的方案），正文已压缩，现场执行与结论由执行报告承载。引用时以执行报告为准。

## 保留参考点

- **目的与范围**：验证现有最佳物理预测模型给出的相位更新能否降低真实 CCD 方形目标区域的 CV；首轮优先 C 分支（SLM 叠加聚焦补偿），之后 U 分支（不预叠聚焦补偿）。
- **口径**：每条分支先与自己的 GS/已有方形相位初值比较，不把 U/C 初始光斑差异记为可微细化收益。
- **§11 执行修订（依据可微优化主报告 GS 初值轮）**：只换初值就翻盘——模型↔硬件强度相关系数随机初值轮 0.11–0.15，GS 初值轮 **0.810**。由此收紧 8 条执行与判定（11.1 初值必须是解析整形解；11.2 轴映射必须实测；11.3 掩膜中心由实测质心冻结；11.4 块曝光随初值走；11.5 损失须报不可达部分；11.6 焦面补偿与几何标定统一用实测照明中心；11.7 方向检验只判符号与显著性；11.8 接受阈值 3σ 且必报配对差）。
- **2026-10-23 已完成的现场项**：轴映射、曝光档、参考与探针、噪声地板、C 方向检验、D 第一块（数据在 `data/debug/defocus_differentiable/20261023_101822/`）。

## 权威指向

现场执行报告见 [`defocus_differentiable/defocus_differentiable_20261023.md`](defocus_differentiable/defocus_differentiable_20261023.md)；可微优化主报告见 [`../slm/differentiable_opt/differentiable_opt_report.md`](../slm/differentiable_opt/differentiable_opt_report.md)（§10 初值翻转记录）。结论以执行报告为准。
