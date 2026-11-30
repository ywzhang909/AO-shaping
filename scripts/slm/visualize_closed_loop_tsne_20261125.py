"""闭环整形最新归档的 t-SNE 轨迹可视化（纯离线，不开设备）。

数据源：``data/debug/slm_transfer/20261124_200949/``（2026-11-24 20:09 实测会话）。

输出两张图：

1. 物理预测模型拟合（fit 阶段）Zernike 系数变化轨迹
   —— ``fit/iterations.pkl`` 每次迭代的 ``parameters.residual_noll_radians``
   （Noll 5–11 共 7 维），t-SNE 降到 2D，按迭代序连线。
2. 反馈（anchored）优化 SLM 相位变化轨迹
   —— ``anchored/iterations.pkl`` 每个 (block, iteration) 的 ``phase``
   （384×384），先池化到 48×48 再展开，t-SNE 降到 2D，按时间序连线并按 block 着色。

输出目录：``report/shape_trials/closed_loop_speed_tsne_20261125/``。
"""
from __future__ import annotations

import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from sklearn.manifold import TSNE

BASE = Path("data/debug/slm_transfer/20261124_200949")
OUT = Path("report/shape_trials/closed_loop_speed_tsne_20261125")


def _tsne(matrix: np.ndarray, seed: int = 0) -> np.ndarray:
    n = matrix.shape[0]
    perplexity = max(1, min(30, (n - 1) // 2))
    return TSNE(
        n_components=2, perplexity=perplexity, random_state=seed, init="pca"
    ).fit_transform(matrix)


def zernike_trajectory() -> None:
    with open(BASE / "fit" / "iterations.pkl", "rb") as fh:
        iterations = pickle.load(fh)
    coeffs = []
    labels = []
    for entry in iterations:
        residual = entry["parameters"]["residual_noll_radians"]
        coeffs.append([float(residual[str(j)]) for j in range(5, 12)])
        labels.append(int(entry["iteration"]))
    matrix = np.asarray(coeffs)
    print(f"zernike trajectory: {matrix.shape[0]} iterations x {matrix.shape[1]} coeffs")
    emb = _tsne(matrix)

    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=150)
    sc = ax.scatter(emb[:, 0], emb[:, 1], c=labels, cmap="viridis", s=60, zorder=3)
    ax.plot(emb[:, 0], emb[:, 1], "-", color="0.6", lw=1.0, zorder=2)
    for (x, y), it in zip(emb, labels):
        ax.annotate(str(it), (x, y), textcoords="offset points", xytext=(5, 4), fontsize=8)
    fig.colorbar(sc, ax=ax, label="fit iteration")
    ax.set_title("Forward-model fit: Zernike (Noll 5-11) coefficient trajectory (t-SNE)")
    ax.set_xlabel("t-SNE dim 1")
    ax.set_ylabel("t-SNE dim 2")
    fig.tight_layout()
    path = OUT / "fit_zernike_tsne.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path}")


def phase_trajectory() -> None:
    with open(BASE / "anchored" / "iterations.pkl", "rb") as fh:
        iterations = pickle.load(fh)
    phases = []
    color = []
    order = []
    for entry in iterations:
        phase = np.asarray(entry["phase"], dtype=np.float64)
        # 384x384 -> 48x48 均值池化，保留大尺度结构、把展平维度降到 2304
        pooled = phase.reshape(48, 8, 48, 8).mean(axis=(1, 3))
        phases.append(pooled.ravel())
        color.append(int(entry["block"]))
        order.append((int(entry["block"]), int(entry["iteration"])))
    matrix = np.asarray(phases)
    print(f"phase trajectory: {matrix.shape[0]} steps x {matrix.shape[1]} dims")
    emb = _tsne(matrix)

    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=150)
    # 只存在 4 个 block：用 4 色离散映射，避免 10 色 tab10 色条出现 6 个空档
    cmap = ListedColormap(plt.get_cmap("tab10").colors[:4])
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)
    sc = ax.scatter(emb[:, 0], emb[:, 1], c=color, cmap=cmap, norm=norm, s=60, zorder=3)
    ax.plot(emb[:, 0], emb[:, 1], "-", color="0.6", lw=1.0, zorder=2)
    for (x, y), (block, it) in zip(emb, order):
        ax.annotate(
            f"b{block}i{it}", (x, y), textcoords="offset points", xytext=(5, 4), fontsize=7
        )
    fig.colorbar(sc, ax=ax, ticks=[0, 1, 2, 3], label="anchored block")
    ax.set_title("Anchored (feedback) optimization: SLM phase trajectory (t-SNE)")
    ax.set_xlabel("t-SNE dim 1")
    ax.set_ylabel("t-SNE dim 2")
    fig.tight_layout()
    path = OUT / "anchored_phase_tsne.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    zernike_trajectory()
    phase_trajectory()


if __name__ == "__main__":
    main()
