"""贪心与最小费用全局匹配；仅依赖标准库和 numpy。"""

from __future__ import annotations

import math

import numpy as np


def _cost_matrix(cost: np.ndarray) -> np.ndarray:
    matrix = np.asarray(cost, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("代价矩阵必须为二维")
    return matrix


def greedy_assignment(
    cost: np.ndarray, *, max_cost: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """按全局递增代价配对，已占用行或列跳过；返回按行排序的索引对。"""
    matrix = _cost_matrix(cost)
    if matrix.size == 0:
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    limit = math.inf if max_cost is None else float(max_cost)
    rows, cols = [], []
    for flat_index in np.argsort(matrix, axis=None):
        row, col = divmod(int(flat_index), matrix.shape[1])
        if row in rows or col in cols or matrix[row, col] > limit:
            continue
        rows.append(row)
        cols.append(col)
    return np.asarray(rows, dtype=int), np.asarray(cols, dtype=int)


def hungarian_assignment(cost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """求解矩形代价矩阵的最小费用指派，纯 numpy 实现 O(N³) 匈牙利算法。"""
    matrix = _cost_matrix(cost)
    n_rows, n_cols = matrix.shape
    if n_rows == 0 or n_cols == 0:
        return np.empty(0, dtype=int), np.empty(0, dtype=int)

    transposed = n_rows > n_cols
    if transposed:
        matrix = matrix.T
    n, m = matrix.shape

    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [math.inf] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = math.inf
            j1 = 0
            for j in range(1, m + 1):
                if used[j]:
                    continue
                current = float(matrix[i0 - 1, j - 1]) - u[i0] - v[j]
                if current < minv[j]:
                    minv[j] = current
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    match_row_to_col = [-1] * n
    for j in range(1, m + 1):
        if p[j] != 0:
            match_row_to_col[p[j] - 1] = j - 1

    if transposed:
        source_rows = [col for col, row in enumerate(match_row_to_col) if row >= 0]
        source_cols = [match_row_to_col[col] for col in source_rows]
        order = np.argsort(source_rows)
        return (
            np.asarray(source_rows, dtype=int)[order],
            np.asarray(source_cols, dtype=int)[order],
        )
    rows = [i for i, col in enumerate(match_row_to_col) if col >= 0]
    cols = [col for col in match_row_to_col if col >= 0]
    return np.asarray(rows, dtype=int), np.asarray(cols, dtype=int)
