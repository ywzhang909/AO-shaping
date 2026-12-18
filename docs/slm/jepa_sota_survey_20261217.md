# JEPA系列方法一手调研（截至2026-12-17）

> 调研性质：仅做公开一手来源核验（arXiv论文页/PDF、官方GitHub仓库README与LICENSE、官方Hugging Face集合、官方发布页）。未连接或操作任何真实硬件，未安装依赖，未改动本文档以外的文件。
> 一手来源定义：论文原文（arXiv/会议）与代码仓库自身文件。博客、第三方综述、二次解读只用于发现线索，不作为事实依据；凡未能从一手来源确认者均明确标注。
> 用途：为2f SLM远场光斑整形与DM无波前校正的离线算法选型提供依据。

## 一、总览

| 方法 | 年份 | 论文一手链接 | 官方代码 | 仓库LICENSE（核验结果） | 公开预训练权重 | 输入模态 | 分类 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| I-JEPA | 2023（ICCV） | [arXiv:2301.08243](https://arxiv.org/abs/2301.08243) | [facebookresearch/ijepa](https://github.com/facebookresearch/ijepa)（2024-08-01起归档只读） | `CC-BY-NC-4.0`（非商业） | 有，Meta服务器直链 | 图像 | 原始算法 |
| V-JEPA | 2024 | [arXiv:2404.08471](https://arxiv.org/abs/2404.08471) | [facebookresearch/jepa](https://github.com/facebookresearch/jepa) | `CC-BY-NC-4.0`（非商业） | 有，含预训练与各类probe | 视频 | 原始算法 |
| V-JEPA 2 | 2025 | [arXiv:2506.09985](https://arxiv.org/abs/2506.09985) | [facebookresearch/vjepa2](https://github.com/facebookresearch/vjepa2) | `MIT`（3个文件为Apache-2.0） | 有，直链 + 官方HF集合 | 视频（+图像） | 原始算法 |
| V-JEPA 2-AC | 2025 | 同上（V-JEPA 2论文内） | 同上 | 同上 | 有，动作条件化checkpoint | 视频 + 动作 | 原始算法的动作条件扩展 |
| V-JEPA 2.1 | 2026 | [arXiv:2603.14482](https://arxiv.org/abs/2603.14482) | 同上（权重列于vjepa2仓库） | 仓库同为 `MIT`（论文页标注CC BY-NC-ND 4.0，二者适用范围不同） | 有，ViT-B至ViT-G | 图像 + 视频 | 原始算法的稠密特征扩展 |
| LeJEPA | 2025 | [arXiv:2511.08544](https://arxiv.org/abs/2511.08544) | [galilai-group/lejepa](https://github.com/galilai-group/lejepa) | `CC-BY-NC-4.0`（非商业） | 未发现可下载权重（仅库与训练脚本） | 图像 | 原始算法（理论驱动目标函数） |
| AC-JEPA | 2026 | [arXiv:2610.36493](https://arxiv.org/abs/2610.36493) | 未发现官方仓库（未核验） | 未核验 | 未发现 | 图像 → 符号/程序文本 | 原始算法（跨模态，与动作无关） |
| VL-JEPA | 2025/2026（ICLR 2026） | [arXiv:2512.10942](https://arxiv.org/abs/2512.10942) | 未发现官方仓库；仅有第三方复现 | 未核验 | 未发现 | 图像 + 文本 | 原始算法 |
| MA-JEPA | 2026 | [arXiv:2609.33563](https://arxiv.org/abs/2609.33563) | 未发现 | 未核验 | 未发现 | 多智能体观测 + 动作 | 原始算法（多智能体RL） |
| AquaJEPA | 2026 | [arXiv:2607.29393](https://arxiv.org/abs/2607.29393) | 未发现 | 未核验 | 未发现 | 水下机器人多模态 + 动作 | 原始算法（机器人动力学） |
| C-JEPA | 2024（NeurIPS） | [NeurIPS 2024论文PDF](https://proceedings.neurips.cc/paper_files/paper/2024/file/04a80267ad46fc730011f8760f265054-Paper-Conference.pdf) | 未核验 | 未核验 | 未发现 | 图像 | 原始算法（VICReg + JEPA） |

## 二、逐项核验

### 2.1 I-JEPA

- **论文**：*Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture*，arXiv:2301.08243，2023-01-19首次提交，2023-04-13修订；ICCV 2023。一手链接：<https://arxiv.org/abs/2301.08243>。
- **官方代码**：<https://github.com/facebookresearch/ijepa>。仓库已于2024-08-01被owner归档，现为只读。
- **LICENSE**：仓库LICENSE文件首行为 `Attribution-NonCommercial 4.0 International`，即 `CC BY-NC 4.0`（署名-非商业）。核验链接：<https://github.com/facebookresearch/ijepa/blob/main/LICENSE>。不得据此用于商业用途。
- **公开权重**：README给出4组checkpoint，均由Meta服务器直链提供：
  - ViT-H/14，224×224，ImageNet-1K，300 epoch：<https://dl.fbaipublicfiles.com/ijepa/IN1K-vit.h.14-300e.pth.tar>
  - ViT-H/16，448×448，ImageNet-1K，300 epoch：<https://dl.fbaipublicfiles.com/ijepa/IN1K-vit.h.16-448px-300e.pth.tar>
  - ViT-H/14，224×224，ImageNet-22K，66 epoch：<https://dl.fbaipublicfiles.com/ijepa/IN22K-vit.h.14-900e.pth.tar>
  - ViT-g/16，224×224，ImageNet-22K，44 epoch：<https://dl.fbaipublicfiles.com/ijepa/IN22K-vit.g.16-600e.pth.tar>
  - README未对权重另列独立许可；按仓库LICENSE理解。商业场景需自行向权利方确认。
- **输入模态**：单张图像。
- **训练目标**：非生成式自监督。从一个context block预测同一图像中若干target block的**表示**（非像素）。关键是掩码策略：目标块足够大（语义性）且context空间分布足够广。
- **规模与算力**：论文摘要明确写明ViT-H/14在ImageNet上用16张A100、不到72小时训练完成，量级约1000 A100·小时。
- **复现性风险**：代码、配置、日志、权重齐全，算法实现风险低；主要风险是许可（非商业、仓库只读）与任务域错配（自然图像语义表示，不含光学强度监督）。

### 2.2 V-JEPA

- **论文**：*Revisiting Feature Prediction for Learning Visual Representations from Video*，arXiv:2404.08471，2024-02-15首次提交。一手链接：<https://arxiv.org/abs/2404.08471>。
- **官方代码**：<https://github.com/facebookresearch/jepa>（仓库自述为 "Official PyTorch codebase for the video joint-embedding predictive architecture, V-JEPA"）。
- **LICENSE**：`CC BY-NC 4.0`，核验链接：<https://github.com/facebookresearch/jepa/blob/main/LICENSE>。
- **公开权重**：
  - ViT-L/16，2×16×16 patch，224×224，90K iterations，batch 3072，VideoMix2M：<https://dl.fbaipublicfiles.com/jepa/vitl16/vitl16.pth.tar>
  - ViT-H/16，224×224，90K，batch 3072：<https://dl.fbaipublicfiles.com/jepa/vith16/vith16.pth.tar>
  - ViT-H/16，384×384，90K，batch 2400：<https://dl.fbaipublicfiles.com/jepa/vith16-384/vith16-384.pth.tar>
  - 另有ImageNet-1K、iNat21、Kinetics-400、Something-Something v2的attentive probe权重，例如 <https://dl.fbaipublicfiles.com/jepa/vith16/k400-probe.pth.tar>。
- **输入模态**：视频（2M公开视频，VideoMix2M）。
- **训练目标**：纯特征预测。不使用预训练图像编码器、文本、负样本、重建或人工标注；预测器在潜在空间输出，非像素解码器。
- **规模与算力**：论文摘要报告最大模型ViT-H/16在Kinetics-400达81.9%、Something-Something v2达72.2%。90K iterations × batch 3072意味着数亿视频片段量级的曝光，属数千至上万GPU·小时量级（论文未给精确卡时，此为背景估计）。
- **复现性风险**：数据与训练配置齐全；风险在于（a）非商业许可，（b）训练数据为自然视频，与光学远场分布差异极大，（c）如从零预训练，算力不可接受。

### 2.3 V-JEPA 2与V-JEPA 2-AC

- **论文**：*V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning*，arXiv:2506.09985，2025-06-11。一手链接：<https://arxiv.org/abs/2506.09985>。
- **官方代码**：<https://github.com/facebookresearch/vjepa2>。仓库自述覆盖V-JEPA 2、V-JEPA 2-AC、V-JEPA 2.1。
- **LICENSE**：仓库主体 `MIT`，但 `src/datasets/utils/video/randaugment.py`、`randerase.py`、`src/datasets/utils/worker_init_fn.py` 三个文件为 `Apache-2.0`。核验链接：<https://github.com/facebookresearch/vjepa2/blob/main/LICENSE>。这是本轮调研中唯一明确可商用的JEPA系列代码库。
- **公开权重**（仓库README表格）：
  - V-JEPA 2：ViT-L/16 300M/256、ViT-H/16 600M/256、ViT-g/16 1B/256、ViT-g/16 1B/384。示例直链 <https://dl.fbaipublicfiles.com/vjepa2/vitg-384.pt>。
  - 官方HF集合：<https://huggingface.co/collections/facebook/v-jepa-2-6841bad8413014e185b497a6>；可用 `AutoModel.from_pretrained("facebook/vjepa2-vitg-fpc64-256")` 等加载。HF模型卡逐条许可本次未逐项核验，代码仓库为MIT。
  - V-JEPA 2-AC：由ViT-g编码器训练的动作条件化checkpoint，README列出下载链接与训练配置。
- **输入模态**：视频 + 图像；2-AC额外输入动作（机器人轨迹）。
- **训练目标**：先以无动作JEPA在超过100万小时互联网视频上预训练；再与大模型对齐（8B规模问答）；再用少量机器人交互数据后训练，实现物理世界的理解、预测与规划。
- **规模与算力**：>1M小时视频、8B参数对齐、SSv2 77.3 top-1、Epic-Kitchens-100 R@5 39.7（论文摘要）。属超大规模预训练，论文未给精确GPU小时。
- **复现性风险**：代码与权重最完整、许可最友好；但完整预训练不可在小算力复现，只能做冻结骨干的迁移/探针。2-AC依赖动作标注轨迹，本任务目前无此类数据。

### 2.4 V-JEPA 2.1

- **论文**：*V-JEPA 2.1: Unlocking Dense Features in Video Self-Supervised Learning*，arXiv:2603.14482，2026-03-15首次提交，2026-06-11修订。一手链接：<https://arxiv.org/abs/2603.14482>。
- **官方代码/权重**：与V-JEPA 2同仓库 <https://github.com/facebookresearch/vjepa2>。README列出V-JEPA 2.1权重：ViT-B/16 80M/384、ViT-L/16 300M/384、ViT-g/16 1B/384、ViT-G/16 2B/384。
- **LICENSE**：仓库主体MIT；注意arXiv论文页自身标注 `CC BY-NC-ND 4.0`，这是论文文本的许可，与代码仓库许可不同，不可混淆。
- **输入模态**：图像 + 视频。
- **训练目标**（论文摘要）：四个要点——（a）稠密预测损失：可见与掩码token都贡献训练信号；（b）深层自监督：在多个中间层分层施加目标；（c）多模态tokenizer统一图像与视频训练；（d）模型容量与数据规模的扩展。
- **规模与算力**：最大ViT-G/16 20亿参数；论文报告Ego4D短期物体交互预期7.71 mAP、EPIC-KITCHENS高层动作40.8 Recall@5。
- **复现性风险**：ViT-B/16 80M是本轮调研中唯一1亿参数以下、且MIT许可、且有公开权重的选项，适合冻结Encoder做小规模迁移实验；从零预训练仍不现实。

### 2.5 LeJEPA

- **论文**：*LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics*，Randall Balestriero、Yann LeCun，arXiv:2511.08544，2025-11-11。一手链接：<https://arxiv.org/abs/2511.08544>。
- **官方代码**：<https://github.com/galilai-group/lejepa>（作者Balestriero团队仓库；非facebookresearch组织）。
- **LICENSE**：`CC BY-NC 4.0`，核验链接：<https://github.com/galilai-group/lejepa/blob/main/LICENSE>。
- **公开权重**：仓库提供 `pip install lejepa`、训练脚本、线性探针评估配置与结果表（如ViT-L 304M、ConvNeXtV2-H 660M在IN-1K 100 epoch的结果），但本次核验未在仓库中发现可下载的预训练权重链接。若需权重，需另行向作者确认。
- **输入模态**：图像（ViT、ConvNeXtV2、ResNet等）。
- **训练目标**：理论驱动。证明各向同性高斯是使JEPA嵌入下游预测风险最小的最优分布；提出 `SIGReg`（Sketched Isotropic Gaussian Regularization）约束嵌入分布；结合JEPA预测损失，得到单超参、线性时间/内存、无需stop-gradient/teacher-student/EMA/掩码启发式的设计。
- **规模与算力**：示例模型ViT-L 304M、ConvNeXtV2-H 660M，IN-1K 100 epoch；bf16混合精度，AdamW，lr 5e-4。相对I-JEPA的300 epoch更省，但仍属百GPU·小时以上量级（论文未给精确卡时）。
- **复现性风险**：库与脚本可获取，目标函数本身可移植到小模型；但（a）非商业许可，（b）无现成权重，（c）理论结论针对自然图像的语义下游任务，不能直接迁移到物理强度重建。

### 2.6 AC-JEPA

- **论文**：*AC-JEPA: Anchored Cross-Modal Joint Embedding Predictive Architecture for Visual-to-Symbolic Translation*，Chaofei Hong等，arXiv:2610.36493，2026-10-27。一手链接：<https://arxiv.org/abs/2610.36493>。
- **名称澄清**：这里的 `AC` 是 **Anchored Cross-Modal**（锚定跨模态），**不是** action-conditioned（动作条件）。不要与V-JEPA 2-AC或AquaJEPA混淆。
- **官方代码**：未发现；仓库链接、LICENSE、权重均**未核验**。
- **输入模态**：图像（如科学图表/化学结构图）→ 符号/程序文本。
- **训练目标**：在表示空间做跨模态预测，并用锚点缓解不完美配对数据；论文提到复用MolParser-7M合成预训练与Real-SFT微调。
- **规模与算力**：未核验具体参数量与卡时；论文页标注arXiv默认非独占分发许可。
- **复现性风险**：2026新论文，无一手代码核验；任务域（视觉到符号翻译）与光学整形无关。

### 2.7调研中发现的相关新方法

- **V-JEPA 2.1**：见2.4。稠密特征版，是本轮最值得借鉴权重的变体。
- **VL-JEPA**：*VL-JEPA: Joint Embedding Predictive Architecture for Vision-language*，arXiv:2512.10942，2025-12-11首次提交，2026-02-02修订，ICLR 2026。一手链接：<https://arxiv.org/abs/2512.10942>。预测连续文本嵌入而非自回归生成token；同视觉编码器与数据下比token空间VLM少50% 可训练参数，按需调用轻量文本解码器。**未发现官方代码仓库**（仅见第三方复现，如 `dion-jy/open-vljepa`，非官方，未核验），权重未发现。
- **MA-JEPA**：*MA-JEPA: Joint-Embedding World Models for Multi-Agent Reinforcement Learning*，arXiv:2609.33563，2026-09-27。一手链接：<https://arxiv.org/abs/2609.33563>。多智能体强化学习世界模型，代码/权重未核验。
- **AquaJEPA**：*AquaJEPA: An Action-Conditioned Multimodal JEPA Family for Underwater Robot Dynamics*，arXiv:2607.29393。一手链接：<https://arxiv.org/abs/2607.29393>。动作条件多模态JEPA，用于水下机器人动力学，含嵌入式平台实测；代码/权重未核验。
- **I Act Therefore I Am**：*I Act Therefore I Am: When Is JEPA's Action-Conditioning Enough to Learn Causal Mechanisms?*，arXiv:2609.31161，2026-09-25。一手链接：<https://arxiv.org/abs/2609.31161>。理论分析工作，讨论动作条件化何时足以学到因果机制；与本任务的闭环控制有概念相关性，但无代码/权重核验。
- **ActWorld-JEPA**：*ActWorld-JEPA: Action-Conditioned JEPA World Models Meet Latent Planning for End-to-End Autonomous Driving*，arXiv:2611.16579。一手链接：<https://arxiv.org/abs/2611.16579>。仅确认arXiv存在，**未核验**全文细节、代码与许可。
- **C-JEPA**：NeurIPS 2024，将VICReg引入JEPA以稳定表示、防止坍塌。一手链接：<https://proceedings.neurips.cc/paper_files/paper/2024/file/04a80267ad46fc730011f8760f265054-Paper-Conference.pdf>。代码链接未核验。
- **M3-JEPA**：ICML 2025，多门控MoE的多模态对齐，仅见第三方汇总表提及，**仅二手来源，未核验**。

## 三、类别界定

1. **原始算法**：I-JEPA、V-JEPA、V-JEPA 2、V-JEPA 2-AC、V-JEPA 2.1、LeJEPA、AC-JEPA、VL-JEPA、MA-JEPA、AquaJEPA、C-JEPA。均有论文原文可核验。
2. **缩小规模复现/第三方实现**：例如 `Michael-Hollmer/I-JEPA`、`dion-jy/open-vljepa`、`JosefAlbers/VL-JEPA` 等。这些**不是官方代码**，许可与权重需逐仓核验，本轮仅记录线索，不作为选型依据。
3. **为optical/AO任务设计的改进**：**本轮未发现**。上述方法全部面向自然图像/视频、视觉语言、机器人或符号翻译；没有任何一篇以2f SLM远场整形或DM无波前校正为目标。因此不能把任何JEPA方法当作现成的光学整形方案，只能作为可借用的表示学习组件或对照基线。

## 四、面向物理任务的适配性分析

本项目的两个物理任务与上述方法的默认目标存在根本差异：

- **2f SLM远场整形**：SLM位于前焦面，CCD位于后焦面，探测强度为 `|FFT(SLM场)|²`。目标是**逐像素的强度分布**，对光斑形状、边缘、旁瓣与绝对强度都有精确要求。
- **DM无波前校正**：相机闭环优化某个清晰度/能量指标，依赖测量反馈与执行器（DM电压）之间的精确关系。

JEPA的共同点是**在潜在空间预测表示**，刻意丢弃像素级细节以获得语义不变性。这带来三点直接矛盾：

1. **目标函数错配**：潜在空间的语义相似度会把不同远场强度分布映射为相近表示，无法保证 `|FFT|²` 的精确形状。已有项目结论也表明，用未门控到实测光瞳的相位模型预测会出现模型EE/CV与实测严重脱节（模型给出"完美"形状而实测全是弥散圆斑），这类问题靠语义表示学习无法解决，必须靠光瞳门控与实测闭环。
2. **数据规模与模态错配**：I-JEPA/V-JEPA的权重来自自然图像/视频；V-JEPA 2来自 >100万小时互联网视频。本项目的远场光斑是小样本、物理生成、非自然图像域。
3. **许可错配**：I-JEPA、V-JEPA、LeJEPA均为 `CC BY-NC 4.0`；只有V-JEPA 2 / 2.1仓库为 `MIT`。若成果有任何商业化可能，应优先只用MIT许可的仓库。

## 五、推荐实测路线（多路线，含排除依据）

### 路线一：物理模型 + 相机闭环作为主路线（不采用JEPA作为主优化器）

- **做法**：以实测光瞳门控（按实测光瞳半径与中心）、实测平场PSF的FWHM为尺度基准，用Fourier光学正演 + 相机在环反馈优化SLM相位/DM电压；JEPA不进入主优化回路。
- **依据**：任务要求精确强度，而JEPA的潜在预测天然丢细节；已有离线反演失败的直接原因是光瞳外相位不被调制与尺度口径混用，不是表示学习不够强。
- **成本**：低；单卡甚至CPU可跑，主要成本是上机时间。
- **结论**：**推荐作为主路线和所有后续对比的基线**。

### 路线二：冻结V-JEPA 2.1 ViT-B/16作为远场表示提取器，做形状判别/诊断

- **做法**：下载80M参数的ViT-B/16权重（MIT许可），冻结Encoder，只训练轻量探针，判别实测远场图案属于哪种目标形状，或作为"形状相似度"诊断指标；与直接像素MSE基线对照。
- **依据**：这是唯一同时满足"小模型 + 公开权重 + 可商用许可"的选项。用来检验潜在表示是否对光斑形状有额外判别力，而非用来生成相位。
- **成本**：低；冻结推理 + 小探针，单卡小时级。
- **风险**：预训练域为自然视频；远场光斑分布外，结论可能为负。需要用实测数据验证，且不能替代路线一。
- **结论**：**推荐作为并行的低成本对照路线**。

### 路线三：只借鉴LeJEPA的SIGReg正则项，训练小型自编码器/探针

- **做法**：不引入LeJEPA整体框架，仅把SIGReg作为正则项加到小型CNN/ViT上，用本项目采集的远场图像做表示学习，再看能否提升形状判别或相位回归。
- **依据**：SIGReg线性时间/内存、单超参，适合小算力；目标函数本身可移植。
- **成本**：低至中；单卡小时至天级。
- **风险**：仓库为 `CC BY-NC 4.0`，商用受限；无公开权重，需从零训练；样本量小，过拟合风险高；理论保证针对自然图像语义任务，不覆盖物理强度重建。
- **结论**：**可作为探索性路线，但必须标注为诊断而非主方案**。

### 排除路线及依据

| 排除对象 | 排除依据 |
| --- | --- |
| 从零预训练V-JEPA / V-JEPA 2 / V-JEPA 2.1（ViT-G 2B） | 数据为百万小时级视频、参数为十亿级，算力远超离线小算力；且目标为语义表示，不产出精确强度。 |
| V-JEPA 2-AC / AquaJEPA / MA-JEPA的动作条件世界模型 | 需要成规模的（动作, 观测）轨迹数据，本项目当前无DM电压/动作标注数据集；且学会的是隐空间动力学，不保证远场强度精度。 |
| I-JEPA / V-JEPA / LeJEPA的完整迁移 | `CC BY-NC 4.0` 非商业许可；且输入域与目标域错配。若仅限内部非商业研究，可作为对照，但不应作为主路线。 |
| AC-JEPA、VL-JEPA、C-JEPA、ActWorld-JEPA等 | 任务域为符号翻译/视觉语言/通用视觉/自动驾驶，无一手代码或权重核验，与光学整形无关。 |
| 任何第三方"缩小规模复现" | 非官方，许可与实现正确性未核验，不可作为可复现基线。 |

## 六、不适合离线小算力复现的方法及原因（明确清单）

1. **V-JEPA 2**：>100万小时视频预训练 + 8B大模型对齐；只能加载公开权重做推理，不可复现训练。
2. **V-JEPA 2.1大模型档（ViT-g 1B / ViT-G 2B）**：参数与数据量级超出单机；仅ViT-B/16 80M适合冻结迁移。
3. **V-JEPA（原始）**：2M视频、90K iterations、batch 3072；非商业许可且算力需求高。
4. **I-JEPA**：ViT-H/14需16×A100 <72h；仅权重推理可行，训练不可行；且仓库只读、非商业许可。
5. **LeJEPA**：虽目标函数轻量，但无公开权重、非商业许可；只能复用损失做小规模实验，不能复现论文规模结果。
6. **AC-JEPA / VL-JEPA / MA-JEPA / AquaJEPA / ActWorld-JEPA / C-JEPA**：均为2024—2026的新方法，缺一手代码或权重核验，复现前提不成立；按"未核验"处理，不进入实测计划。

## 七、未核验条目声明

以下2026年方法仅确认arXiv论文页存在，**论文细节、官方代码、许可证、权重均未逐项核验**，不得在报告或论文中当作已验证事实引用：ActWorld-JEPA（arXiv:2611.16579）、MA-JEPA（arXiv:2609.33563，仅论文页已读）、AquaJEPA（arXiv:2607.29393，仅标题与摘要线索）、C-JEPA（仅会议PDF）、M3-JEPA（仅二手汇总）。AC-JEPA与VL-JEPA的官方代码状态同样按"未发现/未核验"处理。

## 八、核心URL清单

### 论文
- I-JEPA：<https://arxiv.org/abs/2301.08243>
- V-JEPA：<https://arxiv.org/abs/2404.08471>
- V-JEPA 2：<https://arxiv.org/abs/2506.09985>
- V-JEPA 2.1：<https://arxiv.org/abs/2603.14482>
- LeJEPA：<https://arxiv.org/abs/2511.08544>
- AC-JEPA：<https://arxiv.org/abs/2610.36493>
- VL-JEPA：<https://arxiv.org/abs/2512.10942>
- MA-JEPA：<https://arxiv.org/abs/2609.33563>
- AquaJEPA：<https://arxiv.org/abs/2607.29393>
- I Act Therefore I Am：<https://arxiv.org/abs/2609.31161>
- ActWorld-JEPA：<https://arxiv.org/abs/2611.16579>
- C-JEPA：<https://proceedings.neurips.cc/paper_files/paper/2024/file/04a80267ad46fc730011f8760f265054-Paper-Conference.pdf>

### 官方代码与许可证
- I-JEPA仓库：<https://github.com/facebookresearch/ijepa>；LICENSE：<https://github.com/facebookresearch/ijepa/blob/main/LICENSE>
- V-JEPA仓库：<https://github.com/facebookresearch/jepa>；LICENSE：<https://github.com/facebookresearch/jepa/blob/main/LICENSE>
- V-JEPA 2 / 2.1 / 2-AC仓库：<https://github.com/facebookresearch/vjepa2>；LICENSE：<https://github.com/facebookresearch/vjepa2/blob/main/LICENSE>
- LeJEPA仓库：<https://github.com/galilai-group/lejepa>；LICENSE：<https://github.com/galilai-group/lejepa/blob/main/LICENSE>

### 权重
- I-JEPA权重目录示例：<https://dl.fbaipublicfiles.com/ijepa/IN1K-vit.h.14-300e.pth.tar>
- V-JEPA权重目录示例：<https://dl.fbaipublicfiles.com/jepa/vith16/vith16.pth.tar>
- V-JEPA 2权重目录示例：<https://dl.fbaipublicfiles.com/vjepa2/vitg-384.pt>
- V-JEPA 2 Hugging Face集合：<https://huggingface.co/collections/facebook/v-jepa-2-6841bad8413014e185b497a6>

---

**核验边界**：本调研只读公开网页与仓库文件。所有LICENSE结论均取仓库LICENSE文件原文；未对权重文件单独附带的许可协议逐条读取，商业使用前请复核。未执行任何硬件操作、依赖安装或git提交。
