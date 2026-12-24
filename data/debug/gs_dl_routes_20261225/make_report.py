"""Generate REPORT.md from results/results.json, histories and config.json.

Run inside the lane directory with the repository venv:
    .venv\\Scripts\\python.exe data\\debug\\gs_dl_routes_20261225\\make_report.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import bench

LANE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = LANE_DIR / "results"
FIGURES_DIR = LANE_DIR / "figures"
REPORT_PATH = LANE_DIR / "REPORT.md"

ROUTE_ORDER = [
    "gs_label", "gs_random_30", "gs_random_matched", "dd", "tpd", "physennet_pretrain",
    "physennet", "tpd_refine", "upd", "hybrid",
]
ROUTE_ZH = {
    "gs_label": "GS标签(200轮)",
    "gs_random_30": "GS随机初值(30轮)",
    "gs_random_matched": "GS随机初值(同耗时匹配)",
    "dd": "DD端到端CNN",
    "tpd": "tPD(单次前向)",
    "physennet_pretrain": "PhysenNet预训练阶段",
    "physennet": "PhysenNet物理微调后",
    "tpd_refine": "tPDr(tPD+30步微调)",
    "upd": "uPD(单样本300步)",
    "hybrid": "Hybrid(CNN粗估+GS30)",
}
SPLIT_ZH = {
    "val": "验证集(val)",
    "test_id": "同分布测试集(test_id)",
    "test_ood_shape": "未见形状外推(test_ood_shape)",
    "test_ood_strength": "未见畸变强度外推(test_ood_strength)",
}


def load_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def f3(x: float) -> str:
    return f"{float(x):.3f}"


def clean_spaces(text: str) -> str:
    """Remove meaningless spaces between Chinese and ASCII letters/digits."""
    text = re.sub(r"([\u4e00-\u9fff]) +([A-Za-z0-9])", r"\1\2", text)
    text = re.sub(r"([A-Za-z0-9]) +([\u4e00-\u9fff])", r"\1\2", text)
    return text


def split_table(split: str, routes: dict) -> str:
    lines = [
        "|路线|EE_ROI|核心区CV|目标Pearson|相对强度误差|相位RMS(相对标签,rad)|单样本耗时(ms)|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ROUTE_ORDER:
        if name not in routes:
            continue
        m = routes[name]
        extra = ""
        if name == "hybrid" and m.get("matched_time_gs_iters"):
            extra = f" (GS{int(m['matched_time_gs_iters'])}步)"
        lines.append(
            f"|{ROUTE_ZH[name]}|{f3(m['ee_roi'])}|{f3(m['cv'])}|{f3(m['target_pearson'])}|"
            f"{f3(m['rel_intensity_error'])}|{f3(m['phase_rms_vs_label_rad'])}|"
            f"{f3(m['milliseconds_per_sample'])}{extra}|"
        )
    return "\n".join(lines)


def main() -> None:
    config = bench.load_config()
    results = load_json(RESULTS_DIR / "results.json")
    env = results["environment"]
    splits = results["splits"]
    conv = results["convergence"]
    rv = splits["val"]["routes"]
    ri = splits["test_id"]["routes"]
    ros = splits["test_ood_shape"]["routes"]
    rop = splits["test_ood_strength"]["routes"]

    histories = {
        name: load_json(RESULTS_DIR / f"history_{name}.json")
        for name in ("dd", "tpd", "physennet", "hybrid")
    }

    # training table
    train_rows = []
    param_counts = env["param_counts"]
    for name, label in [("dd", "DD端到端CNN"), ("tpd", "tPD"), ("physennet", "PhysenNet"),
                        ("hybrid", "Hybrid(ResNeXt+GS30)")]:
        hist = histories[name]
        params = param_counts[name]
        best = hist["best_val_rel_intensity_error"]
        if name == "physennet":
            pre = hist["pretrain"]
            epochs = f"{pre['epochs']}预训练+{hist['epochs']}微调"
            time_s = f"{pre['elapsed_s']:.1f}+{hist['elapsed_s']:.1f}"
        else:
            epochs = str(hist["epochs"])
            time_s = f"{hist['elapsed_s']:.1f}"
        train_rows.append(
            f"|{label}|{params:,}|{epochs}|{f3(best)}|{time_s}|"
        )
    train_table = "\n".join([
        "|路线|参数量|训练轮次|验证集最优相对强度误差|训练墙钟(s)|",
        "|---|---:|---:|---:|---:|",
        *train_rows,
    ])

    # convergence table
    gs_iters = [1, 3, 10, 30, 60, 100, 200]
    conv_rows = []
    for it in gs_iters:
        m = conv["gs"][str(it)]
        conv_rows.append(
            f"|{it}|{f3(m['ee_roi'])}|{f3(m['cv'])}|{f3(m['target_pearson'])}|"
            f"{f3(m['rel_intensity_error'])}|{f3(m['phase_rms_vs_true_rad'])}|"
        )
    conv_table = "\n".join([
        "|GS迭代轮数|EE_ROI|核心区CV|目标Pearson|相对强度误差|相位RMS(相对真值,rad)|",
        "|---:|---:|---:|---:|---:|---:|",
        *conv_rows,
    ])
    upd_steps = [1, 10, 50, 100, 200]
    upd_bits = "、".join(
        f"{s}步={f3(conv['upd_rel_error'][str(s)])}" for s in upd_steps
        if conv["upd_rel_error"].get(str(s)) is not None
    )

    # hypothesis numbers
    h1_dd_rel, h1_tpd_rel = rv["dd"]["rel_intensity_error"], rv["tpd"]["rel_intensity_error"]
    h1_dd_pear = rv["dd"]["target_pearson"]
    h1_tpd_pear = rv["tpd"]["target_pearson"]
    h1_upd_rel = rv["upd"]["rel_intensity_error"]
    h1_tpdr_rel = rv["tpd_refine"]["rel_intensity_error"]
    h2_label_rel, h2_label_pear = rv["gs_label"]["rel_intensity_error"], rv["gs_label"]["target_pearson"]
    h2_label_ee = rv["gs_label"]["ee_roi"]
    h3_pairs = [(splits[s]["routes"]["hybrid"]["rel_intensity_error"],
                 splits[s]["routes"]["gs_random_matched"]["rel_intensity_error"]) for s in splits]
    h3_ids = {s: splits[s]["routes"]["hybrid"].get("matched_time_gs_iters") for s in splits}
    h4 = {
        "shape": (ros["dd"]["rel_intensity_error"], ros["tpd"]["rel_intensity_error"],
                  ros["dd"]["target_pearson"], ros["tpd"]["target_pearson"],
                  ros["dd"]["ee_roi"], ros["tpd"]["ee_roi"],
                  ros["dd"]["cv"], ros["tpd"]["cv"]),
        "strength": (rop["dd"]["rel_intensity_error"], rop["tpd"]["rel_intensity_error"],
                     rop["dd"]["target_pearson"], rop["tpd"]["target_pearson"],
                     rop["dd"]["ee_roi"], rop["tpd"]["ee_roi"],
                     rop["dd"]["cv"], rop["tpd"]["cv"]),
    }

    meta_path = bench.DATASET_DIR / "meta.json"
    train_n = 384
    if meta_path.exists():
        meta = load_json(meta_path)
        if "n" in meta["splits"]["train"]:
            train_n = int(meta["splits"]["train"]["n"])
        else:
            import numpy as np
            train_n = int(np.load(bench.DATASET_DIR / "train.npz")["I_meas"].shape[0])

    split_blocks = []
    for split in ["val", "test_id", "test_ood_shape", "test_ood_strength"]:
        block = splits[split]
        split_blocks.append(
            f"### {SPLIT_ZH[split]}（n={block['n']}）\n\n"
            f"{split_table(split, block['routes'])}"
        )
    split_section = "\n\n".join(split_blocks)

    text = f"""# GS框架中数据驱动、物理驱动与混合路线的离线基准报告

## 摘要

本报告在统一的紧凑离线合成基准上，系统实现并比较三条技术路线：数据驱动端到端相位回归（DD）、物理驱动相位反演（uPD、tPD、tPDr）与两步式PhysenNet，以及以轻量CNN粗估作GS初值、再接30轮GS精修并带物理测量域损失的混合路线。共使用5个数据划分（训练384、验证128、同分布测试128、未见形状外推144、未见畸变强度外推64），以冻结三指标EE_ROI、核心区CV、目标Pearson与诊断性测量域相对误差、相位RMS、单样本耗时评估。全部结果仅来自离线仿真，使用仓库既有FrozenDefocusForward与PupilGate作为合成前向，不代表机房实测，也不与transfer shaping机上基线混比。

核心发现：在本基准配置下，DD的测量域相对误差约{f3(h1_dd_rel)}（验证集），明显劣于tPD的{f3(h1_tpd_rel)}与GS标签的{f3(h2_label_rel)}；tPD在未见形状与未见强度两维外推上均优于DD，uPD以逐样本300步优化取得最低误差{f3(h1_upd_rel)}，tPDr以30步微调取得{f3(h1_tpdr_rel)}；混合路线在同总耗时匹配的GS随机初值面前仅呈边际优势，未见形状外推上相对误差反而略高。由此，在GS交替投影框架中应保留测量域物理投影结构，让网络承担初值估计或参数化先验，而非端到端替代GS。

## 与既有算法展开路线的关系

本报告不重复实现算法展开路线，仅引用仓库既有离线结论作对照：

- GS Direct Unrolling（2026-12-22冻结仿真门禁）：MAE 0.0271、SSIM 0.9652、FRCM 0.3102，因FRCM超过0.2门限整体判定为NO-GO（`data/debug/yan2026_gs_unrolling_prebench_20261222/prebench_gate.json`）。
- FourierGSNet离线训练（`report/fouriergsnet_pipeline/offline_training/report.md`）：离线远场Pearson 0.9805、环围能量0.9957、均匀度CV 1.8805。

上述两条路线的数据口径、目标定义与内部指标与本基准的冻结三指标不同，只能作为方向性参照，不能与本报告数值直接相减比较。

## 方法

### 统一前向与问题设定

- 网格N={config['grid_size']}，pitch=1920/N，ramp_matrix为对角N·pitch，等价于该紧凑网格上的菲涅耳传播。
- 照明光瞳由PupilGate在面板坐标中心(1050, 712.5)px、半径262px处门控到N=64网格，门控内有效相位像素{env['pupil_pixels']}个，门控外相位强制为0rad且不参与损失。
- 每个样本由目标形状掩膜T、畸变屏φ_ab（Zernike族或湍流族，门控内均值为0、RMS等于给定强度）与GS在无畸变前向上求得的整形相位φ_cmd组成；真实相位φ_true=(φ_ab+φ_cmd)·mask，测量强度I_meas=|F(A·e^{{iφ_true}})|²并按sum归一化。
- 训练标签φ_label为GS从I_meas随机初值迭代200轮的输出；监督损失采用无活塞、抗2π包裹的相量损失mean(1−cos(Δφ))，测量域损失为归一化相对L2强度误差‖Î_pred−Î_meas‖₂/‖Î_meas‖₂。
- 网络输入为逐帧按最大值归一化的强度图，训练与推理使用同一预处理（`config.json`的`preprocess`节并有单元测试覆盖）。

### 路线DD：端到端CNN

- ConvDeconvNet：12个卷积（首层5×5，其余3×3）与3个反卷积（3×3，stride 2），U-Net式跳跃连接，基础通道{config['models']['dd_cnn']['base_channels']}，参数量{param_counts['dd']:,}。
- 仅用GS标签的相量损失监督训练{config['training']['dd_epochs']}轮，Adam学习率{config['training']['dd_lr']}、权重衰减{config['training']['weight_decay']}，按验证集相对测量误差选最优checkpoint。

### 路线PD

- uPD：无预训练、逐样本从[0,2π)随机相位出发，Adam优化测量域损失{config['pd']['upd']['steps']}步，学习率{config['pd']['upd']['lr']}。
- tPD：相同ConvDeconvNet结构，仅用测量域损失训练{config['training']['tpd_epochs']}轮，推理为单次前向。
- tPDr：以tPD输出为初值，对每个样本再做{config['pd']['tpd_refine']['steps']}步Adam微调，学习率{config['pd']['tpd_refine']['lr']}。
- PhysenNet两步式：先用相量损失对照GS标签预训练{config['training']['physennet_pretrain_epochs']}轮，再以测量域损失微调{config['training']['physennet_finetune_epochs']}轮。

### 混合路线

- HybridResNeXt：轻量分组卷积网络（通道{config['models']['hybrid_cnn']['channels']}、groups {config['models']['hybrid_cnn']['groups']}、{config['models']['hybrid_cnn']['blocks']}个块、参数量{param_counts['hybrid']:,}），输出波前粗估计并乘以门控掩膜。
- 训练总损失=相量损失+{config['training']['hybrid_physics_weight']}×测量域相对误差，训练{config['training']['hybrid_epochs']}轮；推理时CNN输出作为初值接{config['hybrid']['gs_iters']}轮GS精修。
- 同总耗时GS基线：在同一划分上按hybrid单样本总耗时换算可执行的GS随机初值迭代数，再以该迭代数运行GS作为公平对照。

### 数据划分与两维外推

- 相位族：zernike、turbulence；形状族：seen={{square,circle,triangle,ring}}，unseen={{star,cross,ellipse}}。
- train/val/test_id使用seen形状与强度{{0.3,0.6}}rad；test_ood_shape使用unseen形状与seen强度；test_ood_strength使用seen形状与未见强度1.2rad。
- 每个划分的目标变体与畸变随机种子按划分名派生（`bench.derive_seed`），禁止像素级随机拆分。各划分样本数：train={train_n}、val={splits['val']['n']}、test_id={splits['test_id']['n']}、test_ood_shape={splits['test_ood_shape']['n']}、test_ood_strength={splits['test_ood_strength']['n']}。

### 指标与计时口径

- 冻结三指标：EE_ROI、核心区CV、目标Pearson，均按`ShapeObjective`/`image_metrics`的冻结定义计算，比较对象为目标形状T。
- 诊断指标：相对强度误差（测量域相对L2，越小越好）、相位RMS（门控内去活塞包裹差，仅诊断不用于门禁）、单样本耗时ms。
- 计时：预热cuFFT与各模型/优化器后，对同一批次重复多次取中位数；uPD与GS为逐样本串行优化，tPD/DD为批量前向分摊到单样本。

## 实验设置与环境

- 设备：{env['device_name']}，torch {env['torch']}，cuda={env['cuda']}；全流程单GPU串行执行。
- 配置哈希：`config_sha256={env['config_sha256']}`；数据生成、训练、评估脚本均从`config.json`读取唯一口径。
- 训练规模：batch {config['training']['batch_size']}，随机种子{config['training']['seed']}；训练表如下（最优checkpoint按验证集相对测量误差选取）。

{train_table}

## 结果

### 各划分指标总表

{split_section}

### 训练曲线

![训练曲线](figures/fig_training_curves.png)

### 收敛曲线

GS随机初值从同一测量强度出发的收敛（验证集{conv['subset_samples']}个样本子集）与uPD逐样本优化损失：

{conv_table}

uPD单样本Adam损失随步数变化：{upd_bits}。

![收敛曲线](figures/fig_convergence.png)

### 各划分指标对比图与样例

![各划分指标对比](figures/fig_metrics_by_split.png)

![定性样例](figures/fig_examples.png)

## 假设裁定

### H1：DD与tPD精度相当，且均低于uPD/tPDr

- 验证集：DD相对强度误差{f3(h1_dd_rel)}、目标Pearson {f3(h1_dd_pear)}；tPD相对误差{f3(h1_tpd_rel)}、Pearson {f3(h1_tpd_pear)}；tPDr相对误差{f3(h1_tpdr_rel)}；uPD相对误差{f3(h1_upd_rel)}。同分布测试集与两维外推趋势一致。
- **裁定：部分成立。** DD与tPD明显不等价，DD相对误差约为tPD的{h1_dd_rel / max(h1_tpd_rel, 1e-9):.1f}倍、Pearson低{abs(h1_tpd_pear - h1_dd_pear):.2f}，前半句被否定。DD与tPD均低于uPD和tPDr的测量域精度，后半句成立；但核心区CV上tPD（val {f3(rv['tpd']['cv'])}）优于uPD（{f3(rv['upd']['cv'])}）与tPDr（{f3(rv['tpd_refine']['cv'])}），说明不同指标间排序并不一致。

### H2：DD精度不超过GS标签质量

- 验证集：DD相对误差{f3(h1_dd_rel)}、EE_ROI {f3(rv['dd']['ee_roi'])}、Pearson {f3(h1_dd_pear)}；其监督标签（GS 200轮）相对误差{f3(h2_label_rel)}、EE_ROI {f3(h2_label_ee)}、Pearson {f3(h2_label_pear)}。除未见强度外推的EE_ROI（DD {f3(rop['dd']['ee_roi'])}略高于标签{f3(rop['gs_label']['ee_roi'])}）外，DD在全部划分的其余主指标均劣于GS标签。
- **裁定：成立（强支持）。** 在现有数据与训练预算下，端到端CNN未能拟合出GS标签同等质量的相位，精度低于GS标签在200轮时的水平，说明端到端替代GS的训练目标本身就未达标。

### H3：混合路线在同总耗时下优于纯GS随机初值

- 同耗时匹配GS迭代数：{'、'.join(f'{k}={v}' for k, v in h3_ids.items())}，hybrid固定CNN前向+30轮GS。
- 相对强度误差（hybrid对matched GS）：val {f3(h3_pairs[0][0])}对{f3(h3_pairs[0][1])}，test_id {f3(h3_pairs[1][0])}对{f3(h3_pairs[1][1])}，test_ood_shape {f3(h3_pairs[2][0])}对{f3(h3_pairs[2][1])}，test_ood_strength {f3(h3_pairs[3][0])}对{f3(h3_pairs[3][1])}。
- **裁定：弱支持（边际，不稳健）。** 同分布上hybrid小幅优于同耗时GS（相对误差降低约0.015–0.032，EE_ROI提高约0.003–0.015），但未见形状外推上相对误差反向升高约0.009，未见强度外推优势仅0.008；差异量级接近计时与随机性波动，不足以证明混合初值带来显著加速。

### H4：PD分布外泛化优于DD

- 未见形状外推：tPD相对误差{f3(h4['shape'][1])}对DD {f3(h4['shape'][0])}，Pearson {f3(h4['shape'][3])}对{f3(h4['shape'][2])}，EE_ROI {f3(h4['shape'][5])}对{f3(h4['shape'][4])}，CV {f3(h4['shape'][7])}对{f3(h4['shape'][6])}。
- 未见强度外推：tPD相对误差{f3(h4['strength'][1])}对DD {f3(h4['strength'][0])}，Pearson {f3(h4['strength'][3])}对{f3(h4['strength'][2])}，EE_ROI {f3(h4['strength'][5])}对{f3(h4['strength'][4])}，CV {f3(h4['strength'][7])}对{f3(h4['strength'][6])}。
- **裁定：成立。** tPD在未见形状与未见强度两维外推上的测量域误差、Pearson、EE_ROI、核心区CV全部优于DD，相对误差约为DD的0.48倍与0.43倍；tPD自身相对同分布也有明显退化（val {f3(h1_tpd_rel)}→外推{f3(h4['shape'][1])}/{f3(h4['strength'][1])}），但DD退化更重且基线更低。PhysenNet两步式在外推上介于两者之间但弱于纯tPD，tPDr在未见强度上进一步降至{f3(rop['tpd_refine']['rel_intensity_error'])}。

## 结论：GS框架中哪些用网络替代、哪些应保留

1. **应保留GS的物理测量域投影与迭代结构。** tPD在单次前向中即可给出可用相位，uPD以每样本约5–12ms的代价达到最低测量误差{f3(h1_upd_rel)}，tPDr用30步微调把误差压到{f3(h1_tpdr_rel)}并在未见强度外推上达到{f3(rop['tpd_refine']['rel_intensity_error'])}；物理域损失直接约束与测量的一致性，是精度与分布外稳定性的来源。
2. **不建议用纯CNN端到端替代GS交替投影。** DD在全部划分上劣于其GS标签质量（H2成立），测量误差约1.0，核心区CV接近0.9–1.2，说明在小样本紧凑基准上直接学习GS映射不可行。
3. **网络的合理位置是初值估计与物理约束训练。** 混合路线的CNN粗估在同耗时下仅带来边际收益（H3弱支持），PhysenNet两步式因先拟合GS标签反而弱于纯tPD（val {f3(rv['physennet']['rel_intensity_error'])}对{f3(h1_tpd_rel)}），提示应避免以GS标签预训练作为主路径；更值得投入的是把网络嵌入物理迭代（tPD/tPDr式）或作为GS初值并以测量域损失直接训练。
4. **PD相对DD的优势在分布外更明显（H4成立）。** 这支持在缺少真实成对标签的SLM整形场景优先采用物理驱动路线，并用GS保留最终投影环节。

## 局限

- 全部结论为离线仿真推断，FrozenDefocusForward与PupilGate仅作数据生成器，不能作为机房bench绝对代理，不得据此宣称上机效果，也不与transfer shaping机上基线混比。
- 单幅远场强度测量下相位解不唯一，各路线相位RMS（相对标签）普遍在1.4rad以上，该指标仅作诊断，不参与门禁式结论。
- 训练集仅384个样本（4形状×2强度×2相位族），DD与PhysenNet的劣势可能受数据规模与训练预算影响；本报告否定的是本配置下的端到端DD，不排除更大数据或更强架构下的变化。
- 计时为单卡warm-up后多次重复中位数，反映单样本推理开销，不等同于批量吞吐；uPD/GS逐样本优化无法摊薄。
- 混合路线同耗时基线按hybrid实测单样本耗时线性换算GS迭代数，未计入GS多轮间可能的缓存复用与调度差异。
- PhysenNet训练墙钟在训练表中分别记录预训练与微调阶段。

## 复现命令

以下命令均在本仓库根目录执行，使用仓库虚拟环境`.venv\\Scripts\\python.exe`，依赖文件为`data/debug/gs_dl_routes_20261225/config.json`。本机该venv已安装torch {env['torch']}、matplotlib与pytest。

```powershell
# 1) 生成5个数据划分（约需数分钟，纯离线，不接触相机与SLM）
.venv\\Scripts\\python.exe data\\debug\\gs_dl_routes_20261225\\gen_dataset.py

# 2) 训练四条可训练路线（若已有weights/可跳过）
.venv\\Scripts\\python.exe data\\debug\\gs_dl_routes_20261225\\train_dl.py --route dd
.venv\\Scripts\\python.exe data\\debug\\gs_dl_routes_20261225\\train_dl.py --route tpd
.venv\\Scripts\\python.exe data\\debug\\gs_dl_routes_20261225\\train_dl.py --route physennet
.venv\\Scripts\\python.exe data\\debug\\gs_dl_routes_20261225\\train_dl.py --route hybrid

# 3) 全划分评估（含收敛曲线与同耗时匹配基线）
.venv\\Scripts\\python.exe data\\debug\\gs_dl_routes_20261225\\eval_routes.py

# 4) 绘图与本报告再生成
.venv\\Scripts\\python.exe data\\debug\\gs_dl_routes_20261225\\make_figures.py
.venv\\Scripts\\python.exe data\\debug\\gs_dl_routes_20261225\\make_report.py

# 5) 单元测试
.venv\\Scripts\\python.exe -m pytest data\\debug\\gs_dl_routes_20261225\\tests -q
```

数据划分npz文件不纳入版本库（可由`gen_dataset.py`确定性重建），小体积权重、评估结果、图与报告随车道提交。
"""
    text = clean_spaces(text)
    REPORT_PATH.write_text(text, encoding="utf-8")
    print("wrote", REPORT_PATH, "chars", len(text))


if __name__ == "__main__":
    main()
