# PytorchComplexOps 与原生复数 autograd 接入 wirtinger 微分基准

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **数据/关联脚本**: [`scripts/slm/wirtinger_complexops_bench_20261225.py`](../../../scripts/slm/wirtinger_complexops_bench_20261225.py)
> **运行环境**: 离线；无设备会话、无采集锁，未打开 SLM/相机；在 RTX 5080 Laptop GPU 上运行纯仿真基准，隔离产物在data/debug/wirtinger_pytorchcomplexops_20261225/。
> **说明**: PytorchComplexOps 与原生 torch.complex autograd 接入 Wirtinger 微分基准：解析步（含 CUDA Graph、零分配）在 eager 与图回放两条对比上均快于 autograd 路线；结论为不引入/不切换，并记录 PytorchComplexOps 强度算子 2 倍梯度缺陷与高星替代库核查。
<!-- provenance:end -->

## 摘要

离线多尺度基准（小/中/大三档）对比了仓库现有解析 Wirtinger 步（`wirtinger_adam_step_inplace`，含 CUDA Graph 捕获）与三条 autograd 路线：原生 `torch.complex`、显式 real/imag 双通道、以及 PytorchComplexOps 自定义 Function。结论是**不引入 PytorchComplexOps，也不以原生复数 autograd 替换解析步**：

- eager 路径下，解析步 1.53–1.91ms/步，最快的 autograd 路线（原生 complex64）为 3.95–5.81ms/步，慢 2.1–3.1 倍；PytorchComplexOps（修正其强度算子梯度后）为 5.06–7.19ms/步，慢 2.7–3.8 倍。
- CUDA Graph 捕获对比：解析步 0.149–0.283ms/步（含原地 Adam 更新），最快的 autograd 路线回放 0.59–0.86ms/步（不含 Adam 更新），仍慢约 3.0–4.1 倍；原生 complex64 回放 0.72–0.93ms/步，慢 3.3–4.8 倍。
- PytorchComplexOps 的纯 Python 实现没有融合内核，只把逐元素运算换成多个小型 torch 算子，显存分配数反而从解析步的 78–80 次升到 201–213 次；且其 `ComplexAbs`/`ComplexAbs2` 的 backward 存在 2 倍梯度错误（相对 L2 误差恰为 0.5）。
- 解析步在 CUDA Graph 下回放峰值显存增量与分配数均为 0，已是零分配、原地、图友好形态；autograd 路线结构上要在前向保留中间量并在反向重建共轭 Wirtinger 梯度链，无法在反向上追平。

## 被测对象与环境

- 硬件/软件：NVIDIA GeForce RTX 5080 Laptop GPU（16303MiB），PyTorch 2.14.0+cu132，CUDA 13.2，Python 3.13.2。
- 负载：复刻 `OffAxisPhysicalShaper` 单步前向+损失+相位梯度（光瞳门控、`fft2` 传播、双线性 ROI 采样、PSF 卷积、强度/EE/均匀性损失、TV 正则），不含图像采集与设备交互。
- 档位（`ctrl_grid`/`fft_size`/`eval_size`）：small=128/256/64×64，medium=256/512/128×128，large=512/1024/128×128。
- 计时：每实现预热 8 次、事件计时 30 次取中位数，另做 7 组背靠背批量平均以摊薄事件与启动开销（下表用批量均值，另存中位数与最小值）。
- 环境隔离：所有克隆、安装目标与产物均在 `data/debug/wirtinger_pytorchcomplexops_20261225/`，未改动 `.venv`，未升级或降级 torch，无设备会话、未打开 SLM/相机、无采集锁。

## 主要结果

### 单步时间（ms，批量均值）

| 路线 | small | medium | large |
|---|---:|---:|---:|
| 解析步 eager（`wirtinger_adam_step_inplace`） | 1.849 | 1.527 | 1.908 |
| 解析步 CUDA Graph（1 步回放） | 0.149 | 0.166 | 0.283 |
| 解析步 CUDA Graph（20 步图，每步） | 0.166 | 0.170 | 0.298 |
| 原生 complex64 autograd | 5.813 | 4.504 | 3.946 |
| 原生 complex128 autograd | 5.310 | 5.835 | 5.270 |
| 显式 real/imag 双通道 autograd | 4.960 | 4.863 | 6.096 |
| PytorchComplexOps（原样） | 5.708 | 5.281 | 7.216 |
| PytorchComplexOps（替换掉有误的强度算子） | 5.058 | 5.694 | 7.194 |
| 原生 complex64 + CUDA Graph 回放 | 0.716 | 0.719 | 0.931 |
| PytorchComplexOps（修正版）+ CUDA Graph 回放 | 0.814 | 0.795 | 0.864 |
| torchoptics ASM 单次传播前向+反向（512×512，仅可行性探针） | — | 6.258 | — |

说明：各 eager 路线的耗时随规模变化不大（解析步 1.5–1.9ms，autograd 3.9–7.2ms），说明开销主要由 Python/算子启动次数决定；autograd 路线在前向之外还要执行反向图，因而步数远多于解析步。笔记本 GPU 存在时钟波动，单次事件中位数偶有漂移，结论以批量均值和最小值交叉核对（全部原始统计见 JSON）。

### 显存、分配数与梯度一致性

| 路线 | 峰值显存增量（small/medium/large，MB） | 分配次数 | 梯度相对 L2 误差（vs 解析） |
|---|---:|---:|---:|
| 解析步 eager | 2.46 / 9.96 / 38.27 | 78 / 80 / 80 | 基准 |
| 解析步 CUDA Graph | 0 / 0 / 0 | 0 / 0 / 0 | 基准 |
| 原生 complex64 | 2.36 / 9.44 / 37.75 | 168 / 170 / 174 | 1.1e-7 / 1.8e-7 / 2.5e-7 |
| 原生 complex128 | 4.72 / 18.88 / 75.50 | 185 / 188 / 192 | 4.0e-7 / 1.4e-6 / 3.1e-6 |
| real/imag 显式 | 2.43 / 9.70 / 38.80 | 173 / 175 / 179 | 1.2e-7 / 1.8e-7 / 2.5e-7 |
| PytorchComplexOps（原样） | 2.82 / 11.27 / 45.09 | 207 / 209 / 213 | 0.5 / 0.5 / 0.5（梯度错误） |
| PytorchComplexOps（修正版） | 2.49 / 9.96 / 39.85 | 201 / 203 / 207 | 1.2e-7 / 1.8e-7 / 2.5e-7 |

- 各 autograd 路线与解析步的损失差约 2.8e-4（损失量级 16.88，相对 1.7e-5），来自 float32 归约顺序，属数值噪声；complex64 相对 L2 约 1e-7，complex128 更小但耗时更长（更多显存与带宽），没有收益。
- 在 torch 2.14 上，autograd 前向+反向**也能被 CUDA Graph 捕获**（先前“autograd 不可图捕获”的假设不成立）；捕获后回放梯度与 eager 参考逐位一致（相对 L2=0）。但即使捕获后，autograd 回放仍比解析步图慢约 3.0–4.8 倍，且解析步图还额外包含原地 Adam 更新。
- autograd 图回放阶段显存增量与分配数均为 0（中间量来自图内存池）；捕获期图内存池占用未单独测峰值，但图内仍包含全部前向/反向算子。

## 加速来源分析

1. **PytorchComplexOps 没有算子融合**：库本体只有 136 行纯 Python，5 个 `autograd.Function` 均在 `(...,2)` 实数张量上以 `stack`/`clone`/逐元素乘加实现复数算子，没有 Triton、CUDA extension 或编译步骤。它把简单表达式换成更多个小算子（分配次数 201–213 vs 解析步 78–80），故只会更慢。
2. **反向路径本质不同**：autograd 先构图并在反向上生成共轭 Wirtinger 梯度链，额外调用一次 `ifft2` 和多层逐元素反向；解析步在 `no_grad` 下只做一次前向 `fft2` 与一次反向 `ifft2`，把相位投影、TV 正则与 Adam 更新全部写成原地操作，复用预分配缓冲区（`d_inten`、`d_tv`）。
3. **CUDA Graph 消除启动开销**：解析步的单步回放 0.15–0.28ms 主要剩两次 FFT 与少量融合逐元素核；autograd 路线图内算子过多，即使捕获也无法弥合差距。
4. 结论上，任何外部库只要仍建立在 `torch.fft` + autograd 之上，就不能超越现有解析步；要再提速只能把解析步自身进一步融合（如手写 kernel 合并 FFT 后的逐元素、index_add 与 TV），而不是替换微分框架。

## PytorchComplexOps 具体缺陷

- 仓库：`Waller-Lab/PytorchComplexOps`，最后提交 `5a56a97e1f1961e819a29a34f66137cb18c7b7e5`（2019-04-16），1 star、1 fork，仓库无 LICENSE 文件（`setup.py` 声明 BSD）。
- 梯度算子微检（512 点，对拍 `torch.complex`）：`ComplexMul` 相对 L2 3.7e-8、`ComplexExp` 2.7e-8，正确；`ComplexAbs` 相对 L2 0.5（返回 0.5 倍梯度）、`ComplexAbs2` 相对 L2 0.5（缺少因子 2），梯度只有正确值的一半。
- 本文把 PytorchComplexOps 接入真实损失后，原样路线梯度相对 L2=0.5，说明该 2 倍误差会直接污染优化方向；把它换成显式 `x²+y²` 后才对上解析梯度（1.2e-7），但速度仍慢于原生 complex64。

## 星标更高的替代库可行性

在“是否值得找更成熟的替代库”方向上检索并检查了候选实现，均无自定义 CUDA/Triton 内核，只是 `torch`/`torch.fft` 或复杂网络层的封装：

- `MatthewFilipovich/torchoptics`（188 star，MIT，v1.0.2，提交 `34fe9c40...`）：纯 Python，传播走 `torch.fft`，无 `autograd.Function`、无 Triton/CUDA 扩展。隔离安装后实测 512×512 ASM 前向+反向 6.14ms（批量均值 6.26ms），与原生 complex autograd 同量级，远慢于解析步图回放；接口还要求显式 offset/波长/间距并默认 complex128，不能直接接入本仓库的离轴门控步。
- `wavefrontshaping/complexPyTorch`（771 star，MIT，提交 `636e1cc5...`）：仅提供复数神经网络层（复数线性/卷积），无 FFT/光场传播与内核，且不支持 torch 2.x 新复数语义，价值不在本管路。
- `odak`（220 star，MPL-2.0，PyPI 0.2.7）：经典波动光学工具箱，`odak.learn` 部分基于 PyTorch，但无自定义融合内核，依赖较重；`--no-deps` 隔离安装后导入缺少 `plyfile` 等依赖，对本次问题无收益，未继续接入。
- `chromatix`（226 star）：基于 JAX，不适用于本仓库 PyTorch 运行时。

## 结论与后续建议

- 判定：**不引入 PytorchComplexOps / 不切换原生复数 autograd**。理由是性能全面落后（eager 慢 2.1–3.8 倍，图回放慢 3.0–4.8 倍）、显存分配更多，且 PytorchComplexOps 维护停滞并在强度算子上有 2 倍梯度缺陷。
- 既有解析步已是当前最优结构（零分配、原地、可图捕获、含 Adam 一步完成）；没有需要解锁的自动微分能力。
- 后续若仍需提速：优先级是评估把解析步自身在 Triton 或自定义扩展里做 kernel 融合（尤其双线性 ROI 采样+`index_add` 与相位投影+Adam），并保持与现有解析步的数值对拍与 CUDA Graph 回归；不引入外部复数自动微分库。
- 未测试项：未在真机上采集数据，未修改任何现有求解器/整形器代码，未触碰其他车道的改动。

## 复现与产物

```bash
.venv\Scripts\python.exe scripts\slm\wirtinger_complexops_bench_20261225.py --mode selfcheck
.venv\Scripts\python.exe scripts\slm\wirtinger_complexops_bench_20261225.py --mode bench
```

- 基准脚本：`scripts/slm/wirtinger_complexops_bench_20261225.py`（默认 `--mode selfcheck`，仅 small 档、2 预热、5 迭代，安全自检；`--mode bench` 才跑三档完整基准）。
- 结果：`data/debug/wirtinger_pytorchcomplexops_20261225/results_bench.json`（SHA256 `D6DEEE72112E5B3433EBE2741C3673AB4D527978823BEF633A9A74D3EE4C052E`），自检 `results_selfcheck.json`。
- 隔离克隆与安装：同目录下 `repo`（PytorchComplexOps）、`pylibs`、`torchoptics_inspect`、`torchoptics_libs`、`odak_libs`、`complexPyTorch_inspect`。
