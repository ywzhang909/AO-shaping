# 目标远场到 SLM 相位：SOTA 文献与开源算法调研简报

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **运行环境**: 离线；文献与开源代码调研，不占用设备
> **说明**: 目标远场到 SLM 相位的 SOTA 文献与开源算法调研简报（人工撰写）。
<!-- provenance:end -->

> 调研日期：2026-12-10。范围：同行评审论文、预印本、会议论文、厂商文档与开源实现。
> 本简报只做文献与代码调研，不占用物理设备，不修改采集或建模代码。
> 阅读约定：文中不出现项目内部代号与内部文件名；脚本路径仅见「复现与自检」节。

## 摘要

以「（当前 CCD 远场光斑，当前 SLM 相位，目标远场强度）→ 应加载相位，并与迁移 shaping 基线比较、泛化到未见形状」为目标，调研结论如下。

1. **目标到相位的经典路线**是 Gerchberg–Saxton（GS）迭代傅里叶变换与 Fienup 误差约化／混合输入输出（HIO），其变体（加权 GS、混合区域幅度自由 MRAF、Wirtinger 全息）主要解决目标区域内均匀性与区域外噪声的取舍；它们本质上是**仿真模型上的优化器**，对模型与真实光路的不一致敏感，实测中常见失败是目标形状退化、涡旋相位残留、零级强光占比过高。
2. **可微前向 + 自动微分反演**已成为主流替代：把成像链路写成可微数字孪生，用梯度下降同时拟合系统 nuisance 参数与优化相位。代表工作用相机在环（camera-in-the-loop, CITL）校准提取离焦、照明强度分布、传感器倾斜等参数，并扩展到倾斜远场（非均匀 FFT）；另一条线用随机相位图样 + 随机优化，在约 5 分钟、10 张图内把波前测到 λ/170，并把像素串扰建模进数字孪生。
3. **从远场强度反推光瞳／像差**的主流无波前传感器方法，是在已知光瞳幅度支撑（硬边孔径）约束下做相位恢复（GS/HIO 在光瞳面与远场面之间迭代），或用强度传输方程（TIE，含 Zernike 基展开）、相位多样性（离焦图像对）、多光栅干涉。本台「受照光瞳硬边 + 零级强 + 台基高」的条件，适合用**已知幅度支撑的约束相位恢复 + 零级区权重抑制**，而不是盲相位恢复。
4. **开源实现**中，可立即复用的是 slmsuite（MIT，活跃，GS/WGS/MRAF、相机反馈、波前与串扰校准）、TorchOptics（MIT，PyTorch 可微傅里叶光学）、Morphine（BSD-3，相位恢复与掩膜设计）、LightPipes（BSD-3，菲涅耳/夫琅禾费传播）、HoloTorch（MIT，GPU 全息）；厂商 SDK（HOLOEYE、Meadowlark）为闭源，负责灰度编码与硬件控制，不提供可微建模。
5. **在本项目硬约束下**（不新增第二次傅里叶变换；门控／点扩散函数／归一化只作为既有可微前向模型之上的层），最值得先试的是：(a) 用 CITL 思路**只拟合既有前向模型的 nuisance 参数**（离焦、受照光瞳几何、配准平移/缩放、倾斜、幅度响应）；(b) 在参数校准后，用**经校准模型反传的梯度下降做相位反演**，并叠加固定的光瞳门控层。两者都不改变传播次数，判据清晰、可与迁移基线同口径比较。

## 1. 方法谱系

| 方法 | 核心原理 | 对标定误差的敏感性 | 上机闭环的已知失败模式 |
| --- | --- | --- | --- |
| Gerchberg–Saxton（GS / IFTA，1971） | 在物面幅度约束与远场幅度约束间反复正/逆傅里叶变换，收敛到满足两端幅度的相位 | 高：真实光路有像差、离焦、光瞳截断、灰度非线性时，迭代收敛到「仿真最优」而非「机上最优」 | 目标形状退化、均匀度平台期；对初值敏感、易陷入局部极小；零级与散斑占比不可控 |
| Fienup 误差约化与 HIO（1982，2013 回顾） | GS 的误差约化解释；HIO 在目标外区域用负反馈 `x_{n+1}=x_n−β·P_M(x_n)` 打破停滞 | 高：支撑域/非负约束依赖真实光瞳几何，几何漂移直接改变解 | 支撑域设错导致解不唯一；相位涡旋残留；β 需按数据调 |
| MRAF / SOMRAF / 加权 GS | 把远场分为信号区与自由噪声区，噪声区不约束；SOMRAF 平滑边界并加全局偏置 | 中：比纯 GS 容忍更多噪声区，但仍假设前向模型准确 | 噪声区能量泄漏到信号区；尖锐边界需要更多迭代；对平滑目标仍吃力 |
| Wirtinger 全息 / 复数场梯度优化 | 用 Wirtinger 导数对全息图做解析梯度优化，可联合建模传播与硬件非理想 | 中：可把校准量写进可微链路，但需要精确模型 | 梯度局部极小；硬件灰度/串扰未建模时预测与实测脱节 |
| 可微前向 + 自动微分反演（Morphine 等） | 用现代 autograd 对光瞳相位求梯度，Adam 等优化器做相位恢复或掩膜设计，可加约束与正则 | 中—低：误差可参数化后一并拟合；对饱和/删失数据也鲁棒 | 需要可微实现；模型偏差大时梯度方向错误；计算量大 |
| 无模型反馈波前控制（Vellekoop–Mosk） | 直接用相机指标（焦点强度）做逐元素/分组相位扰动搜索，不依赖模型 | 低：完全以实测为准 | 收敛慢、需大量曝光；指标单一时易优化到局部亮斑而非目标形状；设备占用时间长 |

要点：GS 系与可微反演都是**模型上的优化器**；真正决定上机效果的是模型与光路的贴合程度，而非优化器本身的 sophistication。文献中把这一点称为 digital twin / CITL 校准。

## 2. 物理误差适配：模型在环与迁移到真实光路

**相机在环数字孪生（CITL）。**  Zimmermann 等（2025）把 CITL 校准用于纯相位 SLM 的远场全息投影：用可微模型拟合整条链路，预测与实测散斑位置精确匹配；从校准中提取离焦、SLM 照明分布、传感器倾斜，并与独立参考测量交叉验证；再用校准后的模型做散斑抑制，并用非均匀 FFT 把方法扩展到倾斜超过 12° 的远场。Peng 等（2021）在部分相干光源下用 CITL 校准实现无散斑全息。这类工作说明：**不必逐件测量像差**，用一组（相位，图像）对端到端拟合 nuisance 参数即可，且能覆盖装配误差和照明角等无法单独标定的量。

**随机相位图样 + 快速数字孪生标定。**  arXiv:2408.07672（2024）用随机相位图样与随机优化，在约 5 分钟、仅 10 张 SLM 相位图内把 SLM 处波前测到 λ/170，并把液晶像素串扰写进数字孪生，光势误差降低约 5 倍且效率不下降。这给出一条**低成本适配路径**：少量实测对即可同时校正波前与串扰。相关的像素串扰建模工作（PMC9958060）报告效率 15–40%、RMSE < 2%，并比较了角谱法与傅里叶传播的差异、用相机反馈进一步压低实验误差。

**可微成像模型 + 数据微调。**  Wong 等（2021）的自动微分相位恢复/设计框架表明，梯度法可同时做离散/连续相位恢复、处理饱和删失数据，并优化连续或二值相位掩膜；同一套代码可做相位恢复与掩膜设计。SPIE 2022 的可微光学模型工作进一步把光学元件与神经网络联合设计。对本项目而言，这支持「把物理前向模型保留、只微调少量层」的做法，而不是换成纯数据驱动大模型。

**光栅干涉与代理模型。**  arXiv:1512.06749 用多块小光栅产生并行光束，在远场干涉后做傅里叶分析提取相位差，并对照明不均做近场校正，比 Shack–Hartmann 更抗噪；2025 年的迭代扫描式光束偏转段方法可在傅里叶面表征波前与 SLM 像差。另有 2025 年工作用傅里叶神经算子代理替代 adjoint 求解，推理速度提升数百倍，提示当反演迭代成为瓶颈时可用学习代理加速。

**可落地到本项目的机制候选（按实现代价递增）：**

1. **参数型 CITL 校准**：冻结传播算子，只对既有前向模型的少量参数（等效离焦、受照光瞳中心/半径、配准平移与缩放、传感器倾斜或像散、灰度响应标度）做 autograd 拟合。输入为已有（相位，远场）对，不新增传播。
2. **光瞳门控作为可学习层**：把受照光瞳的硬边支撑与幅度权重写成前向模型之上的乘性层，参数由远场数据标定；不做第二次傅里叶变换。
3. **串扰/灰度传递函数校正**：在相位写入前加一维或可分二维的查表/卷积校正层，可由已知灰度扫描数据标定，与文献中像素串扰建模对应。
4. **目标条件的相位预补偿**：在已校准模型上对目标函数求相位梯度，得到每个新目标的初始相位；把「当前远场 + 当前相位 + 目标」通过校准后的模型状态隐式接入，而不是训练一个吃三路输入的大网络。

## 3. 从实测远场反推光瞳／像差

**是否主流：** 在没有波前传感器的条件下，从强度反推相位本身是病态问题，主流做法是加约束：

- **已知光瞳幅度支撑的相位恢复**：把光瞳面幅度（硬边孔径）作为已知约束，在光瞳面与远场面之间做 GS/HIO 类迭代；这是最贴近本台条件的路线。文献指出 GS 对初值敏感、需要较高动态范围，多光栅干涉法被提出作为更高通量、更抗噪的替代（arXiv:1512.06749）。
- **强度传输方程（TIE）**：Teague（1983）奠定 TIE 相位恢复；Gureyev 等（1995）给出用 Zernike 多项式作基的矩阵解，与本项目已有的 Zernike 扫描标定天然衔接。TIE 需要沿传播方向的强度差（至少两个轴向平面），单幅远场图不够；若已有轴向平移数据可直接复用。
- **相位多样性（phase diversity）**：用一对方差不同的离焦图像联合估计光瞳相位，适合无法移动相机的场景。
- **多光栅/分区干涉**：在 SLM 上同时显示多个小光栅，远场干涉图经傅里叶分析一次给出多组相位差，吞吐高、抗噪好。

**本台适配判断：** 受照光瞳为硬边、零级强、台基高。宜采用「**已知幅度支撑的约束相位恢复 + 零级区加权抑制 + 低阶 Zernike 参数化**」：硬边支撑把病态性大幅降低；零级区在远场损失中降权或掩掉，避免把强零级误当成目标信号；Zernike 低阶参数化限制解空间，避免相位恢复被噪声带偏。不宜采用盲相位恢复或直接对全画面做强度反演。

## 4. 开源实现清单

| 项目 | 仓库 | 许可证 | 维护状态 | 灰度编码 / 物理 2π | 光瞳或幅度掩膜 | 备注 |
| --- | --- | --- | --- | --- | --- | --- |
| slmsuite（原 slmsuite） | https://github.com/holodyne/slmsuite | MIT | 活跃（v0.5.0，2026-10） | 支持 gamma 校正与厂商平场图；有硬件接口 | 支持孔径、Zernike 与 Fourier/image 空间自动坐标变换 | GPU 加速 GS/WGS/相位平稳 WGS、MRAF、相机反馈与波前校准；含 SLM/相机硬件控制 |
| TorchOptics | https://github.com/MatthewFilipovich/torchoptics | MIT | 活跃（v1.0.2） | 通过 phase/amplitude modulator 显式施加相位/幅度，灰度需自行映射 | 有圆形等 profiles 与 Field 网格，可构造光瞳/幅度掩膜 | PyTorch autograd、ASM/DIM 传播、透镜；适合做可微校准层 |
| Morphine | https://github.com/benjaminpope/morphine | BSD-3-Clause | 论文配套，稳定 | 相位掩膜按弧度参数化，灰度需自行映射 | 原生支持光瞳面离散/连续相位与二值掩膜 | JOSA B 2021 教程配套；相位恢复与掩膜设计、可加约束与正则、处理饱和数据 |
| HoloTorch | https://github.com/facebookresearch/holotorch | MIT | 2022 年发布，维护一般 | 面向相位型 SLM 的全息优化 | 支持孔径与传播模型 | GPU 全息与神经网络方法；SIGGRAPH 2022 课程配套 |
| LightPipes | https://github.com/opticspy/lightpipes | BSD-3-Clause | 活跃（v2.1.5） | 提供相位/幅度元件，灰度需自行映射 | 支持光阑、掩膜、Zernike 类相位 | NumPy/C++ 傅里叶光学传播，非可微；适合交叉验证传播实现 |
| HOLOEYE SLM Display SDK | https://holoeye.com/slm-display-sdk | 闭源（厂商） | 厂商维护 | 厂商提供灰度/相位编码与配置管理 | 不做物理光瞳建模 | 硬件控制与 Pattern Generator，非可微建模 |
| Meadowlark SLM 控制库 | https://github.com/meadowlark optics（见厂商文档） | 闭源（厂商） | 厂商维护 | 厂商提供灰度编码与波形 | 不做物理光瞳建模 | 硬件接口；slmsuite 有对应适配层 |

说明：上述「支持」指库本身提供相应原语，不等于开箱即用适配本项目设备；灰度到物理 2π 的标度仍需按设备实测值自行标定。

## 5. 对本项目建议

在「不新增第二次傅里叶变换、门控/点扩散函数/归一化只作为既有可微前向模型之上的层」的硬约束下，建议按以下顺序先试两种，均不需要新增传播算子或大网络。

**首选一：参数型相机在环校准。** 冻结既有前向模型，只把等效离焦、受照光瞳中心与半径、配准平移/缩放、倾斜/像散、灰度响应标度写成可微参数，用少量实测（相位，远场）对做梯度拟合。这与文献中从 CITL 提取离焦/照明/倾斜、以及随机图样快速标定的做法同构，且计算只在既有传播上反传。判据：
- 留出相位帧上，预测远场与实测远场的归一化相关、环内能量比、峰值比相对未校准基线明显提升；
- 拟合参数在不同帧子集上稳定（离散度小于其物理容差），且与已有独立标定在符号与量级上一致；
- 不出现过拟合：用未见相位族验证，而不是同帧重训。

**首选二：校准后做经模型反传的相位反演，并叠加固定光瞳门控层。** 对每个新目标，在已校准模型上以目标强度分布为损失做相位梯度下降；光瞳硬边支撑与幅度权重作为固定乘性层，零级区在损失中降权。目标条件通过校准后的模型状态隐式进入，无需训练吃三路输入的网络。判据：
- 同一目标上，反演相位上机后的环内能量比/均匀度不低于迁移 shaping 基线；
- 未见形状（留一形状交叉）上仍成立，且目标与实测的形状相关系数优于基线；
- 零级占比与台基被压低，增益可用同一归一化口径复算，避免分母不一致；
- 反演耗时满足闭环时间预算，若不满足再考虑学习代理加速。

**不建议先做：** 直接训练从（远场，当前相位，目标）到相位的端到端网络。已有数据规模与目标标注不足以支撑，且违背「只做叠加层」的硬约束；在光瞳门控与模型校准完成前，任何数据驱动反演都无法在机上证明优于迁移基线。

## 6. 复现与自检

本节只记录自检命令与路径。报告正文无内部代号与内部文件名。

- 报告路径：`report/shape_trials/target_phase_literature_20261210/README.md`
- 自检：解析本文件 Markdown 链接与编号参考文献，检查 URL 非空、编号连续、关键词拼写；见下方回报中的完整命令、退出码与计数。

## 参考文献

**同行评审期刊**

1. Gerchberg, R. W., Saxton, W. O. (1971). A practical algorithm for the determination of phase from image and diffraction plane pictures. *Optik*, 35, 237–246. https://ui.adsabs.harvard.edu/abs/1971Optik..35..237G
2. Fienup, J. R. (1982). Phase retrieval algorithms: a comparison. *Applied Optics*, 21(15), 2758–2769. https://doi.org/10.1364/AO.21.002758
3. Fienup, J. R. (2013). Phase retrieval algorithms: a personal tour [Invited]. *Applied Optics*, 52(1), 47–58. https://doi.org/10.1364/AO.52.000047
4. Teague, M. R. (1983). Deterministic phase retrieval: a Green's function solution. *Journal of the Optical Society of America*, 73(11), 1434–1441. https://doi.org/10.1364/JOSA.73.001434
5. Gureyev, T. E., Roberts, A., Nugent, K. A. (1995). Phase retrieval with the transport-of-intensity equation: matrix solution with use of Zernike polynomials. *JOSA A*, 12(9), 1932–1941. https://doi.org/10.1364/JOSAA.12.001932
6. Wong, A., Pope, B., Desdoigts, L., Tuthill, P., Norris, B., Betters, C. (2021). Phase retrieval and design with automatic differentiation: tutorial. *JOSA B*, 38(9), 2465–2478. https://doi.org/10.1364/JOSAB.432723
7. Vellekoop, I. M., Mosk, A. (2008). Phase control algorithms for focusing light through turbid media. *Optics Communications*, 281(11), 3071–3080. https://doi.org/10.1016/j.optcom.2008.02.022
8. Chakravarthula, P., Peng, Y., Kollin, J., Fuchs, H., Heide, F. (2019). Wirtinger holography for near-eye displays. *ACM Transactions on Graphics*, 38(6), 213. https://doi.org/10.1145/3355089.3356539
9. Peng, Y., Choi, S., Kim, J., Wetzstein, G. (2021). Speckle-free holography with partially coherent light sources and camera-in-the-loop calibration. *Science Advances*, 7(46). https://doi.org/10.1126/sciadv.abg5040
10. Zimmermann, M., Brenner, A., Haist, T. J., Reichelt, S. (2025). Improved far-field holograms using spatial light modulators and camera-in-the-loop optimization. *Optical Engineering*, 64(9), 094102. https://doi.org/10.1117/1.OE.64.9.094102
11. Accurate holographic light potentials using pixel crosstalk modelling. (2023). PMC9958060. https://pmc.ncbi.nlm.nih.gov/articles/PMC9958060/
12. Fourier-plane wavefront and SLM aberration characterization via iterative scanning of beam deflector segments. (2025). PMC12827283. https://pmc.ncbi.nlm.nih.gov/articles/PMC12827283/

**预印本**

13. Rapid stochastic spatial light modulator calibration and pixel crosstalk optimisation. (2024). arXiv:2408.07672. https://arxiv.org/abs/2408.07672
14. Calibration of wavefront distortion in light modulator setup by Fourier analysis of multi-beam interference. (2015). arXiv:1512.06749. https://arxiv.org/abs/1512.06749
15. Benchmarking the Gerchberg-Saxton Algorithm. (2020). arXiv:2005.08623. https://arxiv.org/abs/2005.08623
16. Point spread function engineering using implicit neural representations. (2026). arXiv:2608.20277. https://arxiv.org/abs/2608.20277

**会议论文**

17. On the use of differentiable optical models for lens and neural network co-design. (2022). SPIE. https://doi.org/10.1117/12.2621464
18. Camera-in-the-Loop Optimization for High-Fidelity Far-Field Holography with SLMs. (2026). Digital Holography. https://doi.org/10.1364/DH.2026.Tu1A.3

**厂商文档**

19. HOLOEYE Photonics AG. SLM Display SDK. https://holoeye.com/slm-display-sdk
