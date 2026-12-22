"""PaperDraw briefs for the JEPA paper figures, written against the frozen products.

Each brief carries the numbers it may show, its source artifact, and the
caption it must stay consistent with, so the artist never invents a value.
The briefs target the figure slots the paper already reserves:

* Fig. 12 (sec. 8) -- the sim->bench diagnosis map: what was measured, what the
  bench-corrected forward changed, and what stayed unsupported;
* Fig. 13 (sec. 8) -- the supporting diagnostics as one figure, or as the
  reserve material for the discussion.

Run: ``.venv/Scripts/python.exe scripts/ml/jepa/paperdraw_briefs.py``
writes ``data/debug/jepa/paperdraw/`` (brief .md) and prints them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SRC = REPO / "data" / "debug" / "jepa" / "sim2real_20261221"
OUT = REPO / "data" / "debug" / "jepa" / "paperdraw"

PALETTE = (
    "深色底 #14161a；面板 #1b1e24；网格 #2b303a；正文 #dfe3e8；次要 #9aa3ae\n"
    "环境三色：frozen #6f7b8a / bench R=262 #3f7fd1 / bench R=235 #1f9e8c\n"
    "方法三色：B1 SPGD #2f6fb0 / B3 AC-JEPA #d9822b / B4 去动作 JEPA #7b52a6\n"
    "强调（失败/不可得）：#e06c60；成功/限制线：#d9822b"
)


def brief_map(probe: dict, dm: dict) -> str:
    rec = probe["native"]["action"]
    ref = probe["reference"]
    shrunk = [ref[e]["A6"][0] / ref["frozen"]["A6"][0] for e in ("bench262", "bench235")]
    gains = {e: {a: dm["results"][f"{e}/{a}"]["mean_delta_objective"] for a in
                 ("B1_spgd", "B3_acjepa", "B4_ablation_no_action")}
             for e in ("frozen", "bench262", "bench235")}
    starts = {e: dm["results"][f"{e}/B1_spgd"]["mean_start_objective"] for e in gains}
    lines = [
        "# 图12 简报：仿真→实测迁移诊断（结论图）",
        "",
        "## 图像要做的事",
        "一张给读者看的结论图，回答“冻结的 JEPA 权重搬到真实帧之后还剩什么”。",
        "它必须让读者在不读正文的情况下得到三个判断：",
        "1) 动作信息没进表征——真实动作、零动作、置换动作的一步潜空间误差彼此接近，",
        "   与恒等映射相差四个数量级以上；",
        "2) bench 修正前向只改算术不改可用性——参考序列距离被压到同一量级，"
        "闭环目标整体降一个量级，但三种方法在真实物理下都没有可分辨的改善；",
        "3) 光量限制仍然成立——真机上整形光量只有同曝光平场的约 19%。",
        "",
        "## 版式（建议）",
        "三联横向，从左到右是“表征 → 物理修正 → 结果”，中间用细箭头连接，"
        "箭头旁写一句变化量。每联上限三个元素，不要更多。",
        "",
        "联 1「动作没有进入表征」：三组一步潜空间误差的点图（真实/零/置换动作，每组 3 次），"
        "挤在 10^-7 附近的窄带里，恒等映射单独一组压在 10^-13 到 10^-10 之间；"
        "用大号括注标“相差约 4–5 个数量级”，不要逐个标数值。",
        f"  可用数值（一步预测误差，各 3 次）：真实动作 {', '.join(f'{v:.2e}' for v in rec)}、"
        f"零动作 {', '.join(f'{v:.2e}' for v in probe['native']['zero'])}、"
        f"置换动作 {', '.join(f'{v:.2e}' for v in probe['native']['permuted'])}、"
        f"恒等映射 {', '.join(f'{v:.1e}' for v in probe['native']['identity'])}；"
        f"目标潜变量离散度 {probe['native']['target_spread']:.1e}。",
        "",
        "联 2「bench 修正改的是数，不是能力」：左半边一根从 7.1e-2 降到 2.1e-2 / 1.6e-2 的"
        f"台阶（半屏探针的参考距离，缩短 {shrunk[0]:.2f}× / {shrunk[1]:.2f}×），"
        f"右半边三根起始目标柱从 frozen {starts['frozen']:.4f} 降到 "
        f"bench262 {starts['bench262']:.5f}、bench235 {starts['bench235']:.5f}；"
        "两处都用“算术上更接近实测”的措辞，不要写“模型更准了”。",
        "",
        "联 3「无一方法在真实物理下可分辨」：三种方法 × 三种物理的 Δ目标 点图，"
        "零点画一条实线，bench 两列的点全部压在 ±2e-5 以内并画成空心（不可分辨）；"
        "frozen 列用实心，并在旁边注明“该物理已被 bench 修正否决，仅作诊断”。",
        "  可用数值：frozen B1 +8.25e-4 / B3 −1.70e-3 / B4 −6.05e-4；"
        "bench262 B1 +8.31e-6 / B3 −2.22e-5 / B4 −8.08e-6；"
        "bench235 B1 +3.11e-6 / B3 −1.02e-5 / B4 −3.04e-6。",
        "",
        "角注（必须出现，小字号）：光量——真机整形光量 / 同曝光平场 = 0.19；"
        "光瞳门控——受照光瞳 R=262 / R=235 SLM px 之外的光不进入整形环。",
        "",
        "## 禁止",
        "- 不要画任何“改进”“提升”的上升箭头或绿色正向指标；本图没有正结论。",
        "- 不要把 frozen 列的结果画得比 bench 列更“好”来暗示模型有效。",
        "- 不要引入真人/仪器照片或装饰性插画。",
        "- 不要出现内部脚本名、路径、会话号。",
        "",
        "## 配色",
        PALETTE,
        "",
        "## 数据来源（只读）",
        "`data/debug/jepa/sim2real_20261221/probe.json`、`dm.json`；"
        "报告 `report/shape_trials/jepa_sim2real_20261221/README.md`。",
        "",
        "## 图注（必须与图一致）",
        "图12：冻结 JEPA 权重的仿真→实测迁移诊断。左：A6 的一步潜空间误差对动作不敏感，"
        "真实/零/置换动作三组点挤在 10⁻⁷ 附近，与恒等映射相差约 4–5 个数量级；"
        "中：bench 修正前向把参考距离与闭环起始目标都压到更接近实测的水平；"
        "右：同一固定像差下三种方法 × 三种物理的 24 次调用增益，bench 物理下全部落在噪声量级。"
        "所有新口径仅作诊断，与冻结判据并列，不构成翻案。",
    ]
    return "\n".join(lines)


def brief_evidence(shapes: dict, probe: dict, dm: dict) -> str:
    rows = shapes["rows"]
    norm = shapes["exposure_normalisation"]
    lines = [
        "# 图13 简报：迁移诊断的证据底板（备选/补充图）",
        "",
        "## 图像要做的事",
        "如果正文只放一张结论图（图12），这张放在讨论或补充材料，用真实帧与闭环轨迹",
        "支撑“没有可分辨增益”这一句。三个部分各自独立成立，读者可只看一格。",
        "",
        "格 A「真实帧上 seed 与 final 几乎重合」：四个目标形状（方/三角/圆/星各一），"
        "每个形状画 seed 与 final 两个点的三指标（EE、CV、与目标的 Pearson）小条图。"
        "重点不是数值高低，而是成对的 seed/final 两柱几乎等高——用一条极短的连接线强调“没走远”。",
        "  可用数值（EE / CV / Pearson，seed→final）："
        "方 0.916→0.922 / 1.352→1.358 / 0.500→0.497；"
        "三角 0.802→0.805 / 0.451→0.453 / 0.763→0.759；"
        "圆 0.887→0.891 / 1.026→1.008 / 0.604→0.612；"
        "星 0.721→0.724 / 0.408→0.410 / 0.741→0.737。",
        "",
        "格 B「三种物理下的 24 次调用轨迹」：三张小图，同一 y 轴范围，"
        "每张画三种方法的逐步目标曲线。frozen 图里三条曲线有可见分离，"
        "bench 两图里三条曲线互相缠绕——这个对比本身就是论点。",
        "  frozen 的三个场景起始目标 0.02640 / 0.02642 / 0.02645；"
        "bench262 / bench235 起始目标 0.00339 / 0.00273。纵轴不要各自缩放，否则对比失效。",
        "",
        "格 C「光量限制」：一根柱或一条带，把整形光量画成同曝光平场的分数，"
        f"标注均值 {norm['mean_shaped_over_flat_at_same_exposure']:.3f}，"
        "并在 1.0 处画一条“若不整形本可以得到”的参考线。八个帧全部在 0.187–0.193 之间，"
        "用一条窄带表示一致，不必逐点标数。",
        "",
        "## 版式",
        "上排：格 A（宽，占 2/3）+ 格 C（窄，占 1/3）。下排：格 B 三连。整体 16:9。",
        "",
        "## 禁止",
        "- 不要用散点拟合线或趋势箭头，本图没有趋势可讲。",
        "- 不要把 EE 与 CV 放在同一坐标轴（量纲不同，容易误读）。",
        "- 不要出现内部脚本名、路径、会话号。",
        "",
        "## 配色",
        PALETTE,
        "",
        "## 数据来源（只读）",
        "`data/debug/jepa/sim2real_20261221/shapes.json`、`dm.json`。",
        "",
        "## 图注（必须与图一致）",
        "图13：迁移诊断的证据底板。上：重建 80 µm 目标窗上的实测指标（EE、CV、与目标的相关），"
        "每个形状的 seed 与 final 几乎重合；下左：三种物理下同一固定像差的 24 次调用闭环目标，"
        "bench 物理下三条曲线互相缠绕，无可分辨的方法分离；下右：整形光量只有同曝光平场的 0.19，"
        "光量限制在真机上成立。所有新的扣减/门控口径仅作诊断，与冻结判据并列，不构成翻案。",
    ]
    del rows
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=SRC)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    probe = json.loads((args.src / "probe.json").read_text(encoding="utf-8"))
    dm = json.loads((args.src / "dm.json").read_text(encoding="utf-8"))
    shapes = json.loads((args.src / "shapes.json").read_text(encoding="utf-8"))
    for name, text in (
        ("fig12_transfer_map.md", brief_map(probe, dm)),
        ("fig13_evidence.md", brief_evidence(shapes, probe, dm)),
    ):
        path = args.out / name
        path.write_text(text + "\n", encoding="utf-8")
        print(path.relative_to(REPO))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
