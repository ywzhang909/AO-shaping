from __future__ import annotations

import heapq
from collections import deque
from enum import Enum, auto
from typing import Literal, overload

import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter
from scipy.sparse.linalg import LinearOperator, cg
from scipy.spatial import cKDTree


class UnwrapStrategy(Enum):
    GOLDSTEIN = auto()
    QUALITY_GUIDED = auto()
    ITERATIVE = auto()
    LEAST_SQUARES = auto()
    REGION_GROWING = auto()
    SIMPLE = auto()
    WEIGHTED_LEAST_SQUARES = auto()
    UNWRAP2 = auto()
    ONE_D = auto()
    HERRAEZ = auto()


def wrap(phase: np.ndarray) -> np.ndarray:
    return np.mod(phase, 2 * np.pi)


def unwrap_1d(phase: np.ndarray, axis: int = -1) -> np.ndarray:
    """Sequential 1-D unwrapping (integer 2-pi offsets, no quality weights).

    A wrapped step larger than pi is interpreted as a jump in the other
    direction, so one wrong step shifts every following sample.
    """
    arr = np.asarray(phase, dtype=np.float64)
    if arr.ndim == 0:
        raise ValueError("unwrap_1d requires at least one dimension")
    moved = np.moveaxis(arr, axis, -1)
    if moved.shape[-1] == 0:
        raise ValueError("unwrap_1d requires a non-empty unwrapping axis")
    diff = np.mod(np.diff(moved, axis=-1) + np.pi, 2 * np.pi) - np.pi
    result = np.empty_like(moved)
    result[..., 0] = moved[..., 0]
    result[..., 1:] = moved[..., :1] + np.cumsum(diff, axis=-1)
    return np.moveaxis(result, -1, axis)


def _wrapped_gradients(phase: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Forward differences wrapped into (-pi, pi]; last row/col are zero."""
    gx = np.zeros(phase.shape, dtype=np.float64)
    gy = np.zeros(phase.shape, dtype=np.float64)
    gx[:, :-1] = phase[:, 1:] - phase[:, :-1]
    gy[:-1, :] = phase[1:, :] - phase[:-1, :]
    gx = np.mod(gx + np.pi, 2 * np.pi) - np.pi
    gy = np.mod(gy + np.pi, 2 * np.pi) - np.pi
    return gx, gy


def default_quality_map(wrapped: np.ndarray) -> np.ndarray:
    """Reliability map in [0, 1]: high for locally smooth phase.

    Local wrapped-gradient energy is a cheap proxy for confidence: residues,
    noise and discontinuities all inflate it. Callers may replace this with a
    measured quality map (e.g. modulation or coherence).
    """
    gx, gy = _wrapped_gradients(wrapped)
    energy = uniform_filter(gx * gx + gy * gy, size=3, mode="nearest")
    return 1.0 / (1.0 + energy)


def _prepare_quality(wrapped: np.ndarray, quality: np.ndarray | None) -> np.ndarray:
    q = default_quality_map(wrapped) if quality is None else np.asarray(quality, dtype=np.float64)
    if q.shape != wrapped.shape:
        raise ValueError(f"quality shape {q.shape} != phase shape {wrapped.shape}")
    if not np.all(np.isfinite(q)):
        raise ValueError("quality map must be finite")
    q = np.clip(q, 0.0, None)
    if not np.any(q > 0.0):
        raise ValueError("quality map must contain at least one positive value")
    return q


def _wrapped_residual_err(wrapped: np.ndarray, unwrapped: np.ndarray) -> float:
    """RMS of the phase difference folded back into (-pi, pi]."""
    residual = np.mod(np.asarray(unwrapped) - np.asarray(wrapped) + np.pi, 2 * np.pi) - np.pi
    return float(np.sqrt(np.mean(residual * residual)))


def wls_unwrap(
    wrapped: np.ndarray,
    quality: np.ndarray | None = None,
    *,
    return_err: bool = False,
    max_iter: int = 500,
    tol: float = 1e-9,
) -> np.ndarray | tuple[np.ndarray, float]:
    """Weighted least-squares (Poisson) unwrap, with optional fit residual.

    Solves ``min_u sum wx (du_x - dphi_x)^2 + wy (du_y - dphi_y)^2`` by CG on
    the weighted Laplacian; the weights come from the quality map. Unlike the
    branch-cut / 1-D methods this does NOT force integer 2-pi offsets at every
    pixel: noise is spread smoothly and ``err`` (weighted RMS gradient
    residual, radians) is generally non-zero.
    """
    phi = np.asarray(wrapped, dtype=np.float64)
    if phi.ndim != 2:
        raise ValueError("wls_unwrap requires a 2-D phase array")
    q = _prepare_quality(phi, quality)
    h, w = phi.shape
    gx, gy = _wrapped_gradients(phi)

    wx = np.zeros_like(phi)
    wy = np.zeros_like(phi)
    wx[:, :-1] = q[:, :-1] * q[:, 1:]
    wy[:-1, :] = q[:-1, :] * q[1:, :]
    floor = 1e-9 * max(float(np.max(wx)), float(np.max(wy)), 1.0)
    wx = np.maximum(wx, floor)
    wy = np.maximum(wy, floor)

    b = np.zeros_like(phi)
    b[:, :-1] -= wx[:, :-1] * gx[:, :-1]
    b[:, 1:] += wx[:, :-1] * gx[:, :-1]
    b[:-1, :] -= wy[:-1, :] * gy[:-1, :]
    b[1:, :] += wy[:-1, :] * gy[:-1, :]

    reg = 1e-9 * max(float(np.max(wx)), 1.0)

    def matvec(flat: np.ndarray) -> np.ndarray:
        x = flat.reshape(phi.shape)
        dx = np.zeros_like(x)
        dy = np.zeros_like(x)
        dx[:, :-1] = x[:, 1:] - x[:, :-1]
        dy[:-1, :] = x[1:, :] - x[:-1, :]
        out = np.zeros_like(x)
        out[:, :-1] -= wx[:, :-1] * dx[:, :-1]
        out[:, 1:] += wx[:, :-1] * dx[:, :-1]
        out[:-1, :] -= wy[:-1, :] * dy[:-1, :]
        out[1:, :] += wy[:-1, :] * dy[:-1, :]
        out += reg * x
        return out.ravel()

    n = h * w
    op = LinearOperator((n, n), matvec=matvec, rmatvec=matvec, dtype=np.float64)
    solution, _info = cg(op, b.ravel(), rtol=tol, atol=0.0, maxiter=max_iter)
    result = solution.reshape(phi.shape)
    anchor = np.unravel_index(int(np.argmax(q)), q.shape)
    result += np.mod(phi[anchor] - result[anchor], 2 * np.pi)

    du_x = np.zeros_like(result)
    du_y = np.zeros_like(result)
    du_x[:, :-1] = result[:, 1:] - result[:, :-1]
    du_y[:-1, :] = result[1:, :] - result[:-1, :]
    rx = du_x - gx
    ry = du_y - gy
    denom = float(wx.sum() + wy.sum())
    err = float(np.sqrt((wx * rx * rx).sum() + (wy * ry * ry).sum()) / np.sqrt(denom))
    return (result, err) if return_err else result


def _draw_branch_cut(cuts: np.ndarray, p: np.ndarray, q: np.ndarray) -> None:
    """Bresenham line between two residue pixels (in place)."""
    y0, x0 = int(p[0]), int(p[1])
    y1, x1 = int(q[0]), int(q[1])
    dy, dx = abs(y1 - y0), abs(x1 - x0)
    sy = 1 if y0 < y1 else -1
    sx = 1 if x0 < x1 else -1
    step = dx - dy
    while True:
        cuts[y0, x0] = True
        if y0 == y1 and x0 == x1:
            break
        twice = 2 * step
        if twice > -dy:
            step -= dy
            x0 += sx
        if twice < dx:
            step += dx
            y0 += sy


def _branch_cut_mask(residues: np.ndarray) -> np.ndarray:
    """Greedy Goldstein-style cuts joining opposite-sign residues."""
    cuts = np.zeros(residues.shape, dtype=np.bool_)
    coords = np.argwhere(residues != 0)
    if coords.size == 0:
        return cuts
    signs = np.sign(residues[coords[:, 0], coords[:, 1]])
    positive, negative = coords[signs > 0], coords[signs < 0]
    for sources, targets in ((positive, negative), (negative, positive)):
        if targets.size == 0:
            continue
        tree = cKDTree(targets)
        for src in sources:
            _, idx = tree.query(src)
            _draw_branch_cut(cuts, src, targets[int(idx)])
    # A residue with no opposite partner is locally blocked instead.
    orphan = positive if negative.size == 0 else negative if positive.size == 0 else np.empty((0, 2), dtype=int)
    for y, x in orphan:
        y0, x0 = int(y), int(x)
        cuts[max(y0 - 1, 0) : y0 + 2, max(x0 - 1, 0) : x0 + 2] = True
    return cuts


def unwrap2(
    wrapped: np.ndarray,
    quality: np.ndarray | None = None,
    *,
    return_err: bool = False,
) -> np.ndarray | tuple[np.ndarray, float]:
    """Branch-cut + quality-guided region growing (``unwrap2``).

    Growth starts at the highest-quality pixel and visits high-quality pixels
    first; branch cuts keep residue errors local. Every accepted step adds an
    integer 2-pi offset, so the result matches the input modulo 2*pi and the
    wrapped residual ``err`` is ~0 for consistent data. Quality only controls
    growth order, never the fitted values.
    """
    phi = np.asarray(wrapped, dtype=np.float64)
    if phi.ndim != 2:
        raise ValueError("unwrap2 requires a 2-D phase array")
    q = _prepare_quality(phi, quality)
    h, w = phi.shape
    gx, gy = _wrapped_gradients(phi)
    curl = gx[:-1, :-1] + gy[:-1, 1:] - gx[1:, :-1] - gy[:-1, :-1]
    residues = np.rint(curl / (2 * np.pi))
    cuts = np.pad(_branch_cut_mask(residues), ((0, 1), (0, 1)), mode="constant")

    result = np.full((h, w), np.nan, dtype=np.float64)
    queued = np.zeros((h, w), dtype=np.bool_)
    candidates = np.where(cuts, -np.inf, q)
    sy, sx = np.unravel_index(int(np.argmax(candidates)), q.shape)
    heap = [(-float(q[sy, sx]), sy, sx, float(phi[sy, sx]))]
    queued[sy, sx] = True
    neighbours = ((-1, 0), (1, 0), (0, -1), (0, 1))
    while heap:
        _, cy, cx, value = heapq.heappop(heap)
        if not np.isnan(result[cy, cx]):
            continue
        result[cy, cx] = value
        for dy, dx in neighbours:
            ny, nx = cy + dy, cx + dx
            if not (0 <= ny < h and 0 <= nx < w) or queued[ny, nx] or cuts[ny, nx]:
                continue
            queued[ny, nx] = True
            step = np.mod(phi[ny, nx] - phi[cy, cx] + np.pi, 2 * np.pi) - np.pi
            heapq.heappush(heap, (-float(q[ny, nx]), ny, nx, value + step))

    # Pixels isolated behind branch cuts are filled from the nearest resolved
    # neighbour; they still receive integer 2-pi offsets only.
    pending: deque[tuple[int, int]] = deque()
    for y, x in np.argwhere(np.isnan(result)):
        y, x = int(y), int(x)
        for dy, dx in neighbours:
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and not np.isnan(result[ny, nx]):
                result[y, x] = result[ny, nx] + (
                    np.mod(phi[y, x] - phi[ny, nx] + np.pi, 2 * np.pi) - np.pi
                )
                pending.append((y, x))
                break
    while pending:
        y, x = pending.popleft()
        for dy, dx in neighbours:
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and np.isnan(result[ny, nx]):
                result[ny, nx] = result[y, x] + (
                    np.mod(phi[ny, nx] - phi[y, x] + np.pi, 2 * np.pi) - np.pi
                )
                pending.append((ny, nx))
    if np.isnan(result).any():
        raise RuntimeError("unwrap2 could not reach every pixel")

    err = _wrapped_residual_err(phi, result)
    return (result, err) if return_err else result


_HERRAEZ_BORDER_UNRELIABILITY = 1e12


def herraez_unreliability(wrapped: np.ndarray) -> np.ndarray:
    """Herraez second-difference unreliability (lower is more reliable).

    For every interior pixel the four wrapped second differences (horizontal,
    vertical and both diagonals) are squared and summed. Border pixels keep a
    large sentinel value because their second differences are undefined; this
    matches the original algorithm, where border edges are resolved last.
    """
    phi = np.asarray(wrapped, dtype=np.float64)
    if phi.ndim != 2:
        raise ValueError("herraez_unreliability requires a 2-D phase array")
    h, w = phi.shape
    unreliability = np.full((h, w), _HERRAEZ_BORDER_UNRELIABILITY, dtype=np.float64)
    if h < 3 or w < 3:
        return unreliability

    def wrapped_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.mod(a - b + np.pi, 2 * np.pi) - np.pi

    center = phi[1:-1, 1:-1]
    d_h = wrapped_diff(phi[1:-1, :-2], center) - wrapped_diff(center, phi[1:-1, 2:])
    d_v = wrapped_diff(phi[:-2, 1:-1], center) - wrapped_diff(center, phi[2:, 1:-1])
    d_d1 = wrapped_diff(phi[:-2, :-2], center) - wrapped_diff(center, phi[2:, 2:])
    d_d2 = wrapped_diff(phi[:-2, 2:], center) - wrapped_diff(center, phi[2:, :-2])
    unreliability[1:-1, 1:-1] = d_h * d_h + d_v * d_v + d_d1 * d_d1 + d_d2 * d_d2
    return unreliability


def herraez_unwrap(
    wrapped: np.ndarray,
    quality: np.ndarray | None = None,
    *,
    return_err: bool = False,
) -> np.ndarray | tuple[np.ndarray, float]:
    """Herraez reliability-sorted quality-guided unwrapping.

    Edges are merged in ascending unreliability order with a weighted
    union-find (the original "noncontinuous path" sorting). Each merge adds an
    integer number of 2-pi offsets, so the result matches the input modulo
    2*pi and ``err`` is ~0 for consistent data. An optional ``quality`` map
    (higher is better) replaces the built-in second-difference reliability as
    the edge-sorting cost; it changes growth order, never the fitted values.
    """
    phi = np.asarray(wrapped, dtype=np.float64)
    if phi.ndim != 2:
        raise ValueError("herraez_unwrap requires a 2-D phase array")
    h, w = phi.shape
    if quality is None:
        unreliability = herraez_unreliability(phi)
    else:
        q = np.asarray(quality, dtype=np.float64)
        if q.shape != phi.shape:
            raise ValueError(f"quality shape {q.shape} != phase shape {phi.shape}")
        if not np.all(np.isfinite(q)):
            raise ValueError("quality map must be finite")
        unreliability = -q

    indices = np.arange(h * w, dtype=np.int64).reshape(h, w)
    hp = indices[:, :-1].ravel()
    vp = indices[:-1, :].ravel()
    left = np.concatenate((hp, vp))
    right = np.concatenate((hp + 1, vp + w))
    costs = np.concatenate(
        ((unreliability[:, :-1] + unreliability[:, 1:]).ravel(),
         (unreliability[:-1, :] + unreliability[1:, :]).ravel())
    )
    # round(delta / 2pi) equals find_wrap(left, right) in the C reference:
    # -1 when delta > pi, +1 when delta < -pi, otherwise 0.
    offsets = np.concatenate(
        (np.rint((phi[:, 1:] - phi[:, :-1]) / (2 * np.pi)).astype(np.int64).ravel(),
         np.rint((phi[1:, :] - phi[:-1, :]) / (2 * np.pi)).astype(np.int64).ravel())
    )

    parent = list(range(h * w))
    weight = [0] * (h * w)  # accumulated 2-pi count from a node to its parent
    size = [1] * (h * w)

    def find(node: int) -> tuple[int, int]:
        # Compress only after the whole path is known: a node's new weight is
        # the sum of weights from that node up to the root, not the running
        # partial sum. Compressing early silently drops ancestor 2-pi offsets.
        chain: list[int] = []
        root = node
        while parent[root] != root:
            chain.append(root)
            root = parent[root]
        running = 0
        compressed = [0] * len(chain)
        for index in range(len(chain) - 1, -1, -1):
            running += weight[chain[index]]
            compressed[index] = running
        for member, accumulated in zip(chain, compressed):
            parent[member] = root
            weight[member] = accumulated
        return root, running

    left_list = left.tolist()
    right_list = right.tolist()
    offset_list = offsets.tolist()
    for edge in np.argsort(costs, kind="stable").tolist():
        root_l, acc_l = find(left_list[edge])
        root_r, acc_r = find(right_list[edge])
        if root_l == root_r:
            continue
        # Need u[right] - u[left] = wrap(phi[right] - phi[left]), i.e.
        # A[right] - A[left] = -offset.
        delta = -offset_list[edge] - acc_r + acc_l
        if size[root_l] >= size[root_r]:
            parent[root_r] = root_l
            weight[root_r] = delta
            size[root_l] += size[root_r]
        else:
            parent[root_l] = root_r
            weight[root_l] = -delta
            size[root_r] += size[root_l]

    counts = np.asarray([find(i)[1] for i in range(h * w)], dtype=np.float64)
    result = phi + 2 * np.pi * counts.reshape(h, w)
    err = _wrapped_residual_err(phi, result)
    return (result, err) if return_err else result


class PhaseUnwrapper:
    def __init__(
        self,
        resolution: tuple[int, int] = (512, 512),
        strategy: UnwrapStrategy = UnwrapStrategy.ITERATIVE,
    ):
        self.resolution = resolution
        self.strategy = strategy
        self._cached_vars: dict = {}
        self._init_cached_variables()

    def _init_cached_variables(self):
        h, w = self.resolution
        self._cached_vars = {
            'shape': (h, w),
            'y_grid': np.arange(h, dtype=np.float64),
            'x_grid': np.arange(w, dtype=np.float64),
            'yy': np.empty((h, w), dtype=np.float64),
            'xx': np.empty((h, w), dtype=np.float64),
            'yy_grad': np.empty((h, w), dtype=np.float64),
            'xx_grad': np.empty((h, w), dtype=np.float64),
            'mask': np.ones((h, w), dtype=np.bool_),
            'row_idx': np.arange(h, dtype=np.int32),
            'col_idx': np.arange(w, dtype=np.int32),
            'wrap_table': np.arange(2 * np.pi, dtype=np.float64),
        }
        yy, xx = np.meshgrid(self._cached_vars['y_grid'], self._cached_vars['x_grid'], indexing='ij')
        self._cached_vars['yy'] = yy
        self._cached_vars['xx'] = xx
        self._cached_vars['yy_grad'] = yy.astype(np.float32)
        self._cached_vars['xx_grad'] = xx.astype(np.float32)

    def compute_gradient(self, wrapped: np.ndarray):
        h, w = wrapped.shape
        gy = np.zeros((h, w), dtype=np.float64)
        gx = np.zeros((h, w), dtype=np.float64)
        gy[:-1, :] = wrapped[1:, :] - wrapped[:-1, :]
        gx[:, :-1] = wrapped[:, 1:] - wrapped[:, :-1]
        gy = np.mod(gy + np.pi, 2 * np.pi) - np.pi
        gx = np.mod(gx + np.pi, 2 * np.pi) - np.pi
        return gx, gy

    def find_residues(self, wrapped: np.ndarray):
        h, w = wrapped.shape
        gy, gx = self.compute_gradient(wrapped)
        gy_pad = np.pad(gy, ((0, 1), (0, 0)), mode='edge')
        gx_pad = np.pad(gx, ((0, 0), (0, 1)), mode='edge')
        cx = np.zeros((h, w), dtype=np.float64)
        cy = np.zeros((h, w), dtype=np.float64)
        cx[:, 1:] = gx_pad[:, 1:] - gx_pad[:, :-1]
        cy[1:, :] = gy_pad[1:, :] - gy_pad[:-1, :]
        residues = np.mod(np.round((cx + cy) / (2 * np.pi)), 2 * np.pi)
        residues = np.where(np.abs(residues) > 0.5, np.sign(residues), 0)
        return residues

    def goldstein_unwrap(self, wrapped: np.ndarray, branch_cut_threshold: float = 5.0):
        h, w = wrapped.shape
        residues = self.find_residues(wrapped)
        mask = np.ones((h, w), dtype=np.bool_)
        residue_map = np.abs(residues) > 0.5
        branch_cuts = self._place_branch_cuts(residue_map, threshold=branch_cut_threshold)
        mask[branch_cuts] = False
        unwrapped = self._path_follow_unwrap(wrapped, mask)
        return unwrapped

    def _place_branch_cuts(self, residue_map: np.ndarray, threshold: float = 5.0):
        from scipy.ndimage import binary_dilation, generate_binary_structure
        h, w = residue_map.shape
        cuts = residue_map.copy()
        struct = generate_binary_structure(2, 2)
        for _ in range(int(threshold)):
            cuts = binary_dilation(cuts, structure=struct)
        return cuts

    def _path_follow_unwrap(self, wrapped: np.ndarray, mask: np.ndarray):
        h, w = wrapped.shape
        unwrapped = np.zeros((h, w), dtype=np.float64)
        visited = np.zeros((h, w), dtype=np.bool_)
        queue = [(h // 2, w // 2)]
        visited[h // 2, w // 2] = True
        unwrapped[h // 2, w // 2] = wrapped[h // 2, w // 2]
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
        while queue:
            cy, cx = queue.pop(0)
            for dy, dx in directions:
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and mask[ny, nx]:
                    visited[ny, nx] = True
                    if abs(dy) + abs(dx) == 1:
                        diff = wrapped[ny, nx] - wrapped[cy, cx]
                        diff = np.mod(diff + np.pi, 2 * np.pi) - np.pi
                        unwrapped[ny, nx] = unwrapped[cy, cx] + diff
                    else:
                        diff1 = wrapped[ny, cx] - wrapped[cy, cx]
                        diff2 = wrapped[ny, nx] - wrapped[ny, cx]
                        diff1 = np.mod(diff1 + np.pi, 2 * np.pi) - np.pi
                        diff2 = np.mod(diff2 + np.pi, 2 * np.pi) - np.pi
                        unwrapped[ny, nx] = unwrapped[cy, cx] + diff1 + diff2
                    queue.append((ny, nx))
        return unwrapped

    def compute_quality_map(self, wrapped: np.ndarray):
        gx, gy = self.compute_gradient(wrapped)
        gmag = np.sqrt(gx**2 + gy**2)
        quality = gaussian_filter(gmag, sigma=2)
        return quality

    def quality_guided_unwrap(self, wrapped: np.ndarray):
        quality = self.compute_quality_map(wrapped)
        h, w = wrapped.shape
        unwrapped = np.zeros((h, w), dtype=np.float64)
        visited = np.zeros((h, w), dtype=np.bool_)
        flat_quality = quality.flatten()
        sorted_indices = np.argsort(flat_quality)[::-1]
        h_idx, w_idx = np.unravel_index(sorted_indices, (h, w))
        start_y, start_x = h_idx[0], w_idx[0]
        unwrapped[start_y, start_x] = wrapped[start_y, start_x]
        visited[start_y, start_x] = True
        queue = [(start_y, start_x)]
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        while queue:
            cy, cx = queue.pop(0)
            for dy, dx in directions:
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx]:
                    visited[ny, nx] = True
                    diff = wrapped[ny, nx] - wrapped[cy, cx]
                    diff = np.mod(diff + np.pi, 2 * np.pi) - np.pi
                    unwrapped[ny, nx] = unwrapped[cy, cx] + diff
                    queue.append((ny, nx))
        return unwrapped

    def iterative_unwrap(self, wrapped: np.ndarray, num_iterations: int = 10):
        h, w = wrapped.shape
        gx, gy = self.compute_gradient(wrapped)
        gx_cum = np.zeros((h, w), dtype=np.float64)
        gy_cum = np.zeros((h, w), dtype=np.float64)
        for i in range(num_iterations):
            gx_cum = gx_cum + gx
            gy_cum = gy_cum + gy
            gx = np.roll(gx, 1, axis=1)
            gy = np.roll(gy, 1, axis=0)
        cumsum_y = np.cumsum(gy_cum, axis=0)
        cumsum_x = np.cumsum(gx_cum, axis=1)
        phase_est = cumsum_y + cumsum_x - gx_cum[0, 0]
        offset = wrapped[0, 0] - phase_est[0, 0]
        phase_est = phase_est + offset
        residual = self._compute_residual(wrapped, phase_est)
        phase_est = phase_est + self._propagate_corrections(residual)
        return phase_est

    def _compute_residual(self, wrapped: np.ndarray, unwrapped: np.ndarray):
        diff = unwrapped - wrapped
        residual = np.mod(diff + np.pi, 2 * np.pi) - np.pi
        return residual

    def _propagate_corrections(self, residual: np.ndarray):
        from scipy.ndimage import gaussian_filter
        corrections = gaussian_filter(residual, sigma=5)
        return corrections

    def least_squares_unwrap(self, wrapped: np.ndarray):
        h, w = wrapped.shape
        gx, gy = self.compute_gradient(wrapped)
        from scipy.fftpack import fft2, ifft2, fftfreq
        kx = fftfreq(w, d=1.0).reshape(1, -1)
        ky = fftfreq(h, d=1.0).reshape(-1, 1)
        k_sq = kx**2 + ky**2
        k_sq[0, 0] = 1e-10
        gx_fft = fft2(gx)
        gy_fft = fft2(gy)
        denom = -(2 * np.pi) * 1j * kx * gx_fft - (2 * np.pi) * 1j * ky * gy_fft
        phase_fft = denom / k_sq
        unwrapped = np.real(ifft2(phase_fft))
        offset = wrapped[0, 0] - unwrapped[0, 0]
        unwrapped = unwrapped + offset
        return unwrapped

    def region_growing_unwrap(self, wrapped: np.ndarray, quality_threshold: float = 0.1):
        quality = self.compute_quality_map(wrapped)
        h, w = wrapped.shape
        unwrapped = np.zeros((h, w), dtype=np.float64)
        visited = np.zeros((h, w), dtype=np.bool_)
        flat_quality = quality.flatten()
        sorted_indices = np.argsort(flat_quality)[::-1]
        h_idx, w_idx = np.unravel_index(sorted_indices, (h, w))
        for i in range(len(h_idx)):
            if flat_quality[sorted_indices[i]] < quality_threshold:
                break
            cy, cx = h_idx[i], w_idx[i]
            if not visited[cy, cx]:
                if i == 0:
                    unwrapped[cy, cx] = wrapped[cy, cx]
                else:
                    seeds = self._find_nearby_seeds(cy, cx, visited, unwrapped)
                    if seeds:
                        nearest = seeds[0]
                        diff = wrapped[cy, cx] - wrapped[nearest[0], nearest[1]]
                        diff = np.mod(diff + np.pi, 2 * np.pi) - np.pi
                        unwrapped[cy, cx] = unwrapped[nearest[0], nearest[1]] + diff
                visited[cy, cx] = True
        return unwrapped

    def _find_nearby_seeds(self, cy: int, cx: int, visited: np.ndarray, unwrapped: np.ndarray):
        h, w = visited.shape
        seeds = []
        for dy in range(-5, 6):
            for dx in range(-5, 6):
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx < w and visited[ny, nx]:
                    seeds.append((ny, nx))
        return seeds[:1]

    def simple_unwrap(self, wrapped: np.ndarray):
        h, w = wrapped.shape
        gy, gx = self.compute_gradient(wrapped)
        cumsum_y = np.cumsum(gy, axis=0)
        cumsum_x = np.cumsum(gx, axis=1)
        unwrapped = cumsum_y + cumsum_x - gy[0, 0] - gx[0, 0] + wrapped[0, 0]
        return unwrapped

    def weighted_least_squares_unwrap(
        self,
        wrapped: np.ndarray,
        quality: np.ndarray | None = None,
        *,
        return_err: bool = False,
        max_iter: int = 500,
        tol: float = 1e-9,
    ) -> np.ndarray | tuple[np.ndarray, float]:
        return wls_unwrap(
            wrapped, quality, return_err=return_err, max_iter=max_iter, tol=tol
        )

    def unwrap2(
        self,
        wrapped: np.ndarray,
        quality: np.ndarray | None = None,
        *,
        return_err: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, float]:
        return unwrap2(wrapped, quality, return_err=return_err)

    def one_d_unwrap(
        self,
        wrapped: np.ndarray,
        axis: int = -1,
        *,
        return_err: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, float]:
        result = unwrap_1d(wrapped, axis=axis)
        if not return_err:
            return result
        return result, _wrapped_residual_err(wrapped, result)

    def herraez_unwrap(
        self,
        wrapped: np.ndarray,
        quality: np.ndarray | None = None,
        *,
        return_err: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, float]:
        return herraez_unwrap(wrapped, quality, return_err=return_err)

    def unwrap(
        self,
        wrapped: np.ndarray,
        strategy: UnwrapStrategy | None = None,
        *,
        quality: np.ndarray | None = None,
        axis: int = -1,
        return_err: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, float]:
        strategy = strategy or self.strategy
        if strategy == UnwrapStrategy.WEIGHTED_LEAST_SQUARES:
            return self.weighted_least_squares_unwrap(
                wrapped, quality, return_err=return_err
            )
        if strategy == UnwrapStrategy.UNWRAP2:
            return self.unwrap2(wrapped, quality, return_err=return_err)
        if strategy == UnwrapStrategy.ONE_D:
            return self.one_d_unwrap(wrapped, axis=axis, return_err=return_err)
        if strategy == UnwrapStrategy.HERRAEZ:
            return self.herraez_unwrap(wrapped, quality, return_err=return_err)
        handlers = {
            UnwrapStrategy.GOLDSTEIN: self.goldstein_unwrap,
            UnwrapStrategy.QUALITY_GUIDED: self.quality_guided_unwrap,
            UnwrapStrategy.ITERATIVE: self.iterative_unwrap,
            UnwrapStrategy.LEAST_SQUARES: self.least_squares_unwrap,
            UnwrapStrategy.REGION_GROWING: self.region_growing_unwrap,
            UnwrapStrategy.SIMPLE: self.simple_unwrap,
        }
        # Unknown / missing strategy falls back to iterative, matching the
        # historical else-branch behaviour.
        result = handlers.get(strategy, self.iterative_unwrap)(wrapped)
        if return_err:
            return result, _wrapped_residual_err(wrapped, result)
        return result

    def unwrap_fast(self, wrapped: np.ndarray) -> np.ndarray:
        h, w = wrapped.shape
        if h != self._cached_vars['shape'][0] or w != self._cached_vars['shape'][1]:
            self.resolution = (h, w)
            self._init_cached_variables()
        return self._fast_iterative_unwrap(wrapped)

    def _fast_iterative_unwrap(self, wrapped: np.ndarray):
        h, w = wrapped.shape
        self._cached_vars['y_grid']
        self._cached_vars['x_grid']
        self._cached_vars['yy']
        self._cached_vars['xx']
        gy = np.zeros((h, w), dtype=np.float64)
        gx = np.zeros((h, w), dtype=np.float64)
        gy[:-1, :] = wrapped[1:, :] - wrapped[:-1, :]
        gx[:, :-1] = wrapped[:, 1:] - wrapped[:, :-1]
        gy = np.mod(gy + np.pi, 2 * np.pi) - np.pi
        gx = np.mod(gx + np.pi, 2 * np.pi) - np.pi
        gx_cum = gx.copy()
        gy_cum = gy.copy()
        for _ in range(3):
            gx_cum = np.cumsum(gx_cum, axis=1)
            gy_cum = np.cumsum(gy_cum, axis=0)
        phase_est = gy_cum + np.roll(gx_cum, 1, axis=1) - gx[0, 0]
        offset = wrapped[0, 0] - phase_est[0, 0]
        phase_est = phase_est + offset
        return phase_est

    def get_cached_gradient_ops(self):
        return {
            'compute_diff_y': lambda arr: np.mod(np.diff(arr, axis=0, prepend=arr[-1:, :]) + np.pi, 2 * np.pi) - np.pi,
            'compute_diff_x': lambda arr: np.mod(np.diff(arr, axis=1, prepend=arr[:, -1:]) + np.pi, 2 * np.pi) - np.pi,
            'cumsum_y': lambda arr: np.cumsum(arr, axis=0),
            'cumsum_x': lambda arr: np.cumsum(arr, axis=1),
        }


_UnwrapStrategyName = Literal[
    "goldstein", "quality_guided", "iterative", "least_squares",
    "region_growing", "simple", "fast", "weighted_least_squares",
    "wls", "unwrap2", "one_d", "1d", "herraez",
]


@overload
def unwrap_phase(
    wrapped: np.ndarray,
    strategy: _UnwrapStrategyName = "iterative",
    resolution: tuple[int, int] | None = None,
    *,
    quality: np.ndarray | None = None,
    axis: int = -1,
    return_err: Literal[False] = False,
) -> np.ndarray: ...


@overload
def unwrap_phase(
    wrapped: np.ndarray,
    strategy: _UnwrapStrategyName = "iterative",
    resolution: tuple[int, int] | None = None,
    *,
    quality: np.ndarray | None = None,
    axis: int = -1,
    return_err: Literal[True],
) -> tuple[np.ndarray, float]: ...


def unwrap_phase(
    wrapped: np.ndarray,
    strategy: _UnwrapStrategyName = "iterative",
    resolution: tuple[int, int] | None = None,
    *,
    quality: np.ndarray | None = None,
    axis: int = -1,
    return_err: bool = False,
) -> np.ndarray | tuple[np.ndarray, float]:
    """Unwrap a phase map with a selectable strategy.

    ``wls`` / ``weighted_least_squares`` uses quality-weighted Poisson fitting
    and reports a non-zero ``err``; ``unwrap2`` uses branch cuts plus
    quality-guided growth with integer 2-pi offsets; ``herraez`` sorts edges by
    second-difference reliability; ``one_d`` / ``1d`` unwraps sequentially
    along ``axis``. With ``return_err=True`` a
    ``(unwrapped, err)`` pair is returned; for WLS ``err`` is the weighted
    gradient-fit RMS (radians), otherwise it is the wrapped-residual RMS.
    """
    if resolution is None:
        resolution = tuple(wrapped.shape)
    strategy_map: dict[str, UnwrapStrategy | None] = {
        "goldstein": UnwrapStrategy.GOLDSTEIN,
        "quality_guided": UnwrapStrategy.QUALITY_GUIDED,
        "iterative": UnwrapStrategy.ITERATIVE,
        "least_squares": UnwrapStrategy.LEAST_SQUARES,
        "region_growing": UnwrapStrategy.REGION_GROWING,
        "simple": UnwrapStrategy.SIMPLE,
        "weighted_least_squares": UnwrapStrategy.WEIGHTED_LEAST_SQUARES,
        "wls": UnwrapStrategy.WEIGHTED_LEAST_SQUARES,
        "unwrap2": UnwrapStrategy.UNWRAP2,
        "one_d": UnwrapStrategy.ONE_D,
        "1d": UnwrapStrategy.ONE_D,
        "herraez": UnwrapStrategy.HERRAEZ,
        "fast": None,
    }
    if strategy == "fast":
        unwrapper = PhaseUnwrapper(resolution=resolution)
        result = unwrapper.unwrap_fast(wrapped)
        if return_err:
            return result, _wrapped_residual_err(wrapped, result)
        return result
    unwrapper = PhaseUnwrapper(resolution=resolution, strategy=strategy_map[strategy])
    return unwrapper.unwrap(wrapped, quality=quality, axis=axis, return_err=return_err)