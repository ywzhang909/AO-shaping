"""生成 dual_spot_fsm processing 热路径后端逐帧耗时报告（NumPy / Numba / Cython）。

仓库约定：markdown 报告生成器一律放 ``scripts/``（命名 ``generate_*_report.py``），
产物写入 ``report/<topic>/``；脚本离线可跑，属于 PDE（性能/延迟/效率）基准，
**不注册 pytest marker**。

计时对象是公开 API :func:`ao_shaping.tools.dual_spot_fsm.processing.process_frame`
的端到端逐帧成本（含阈值换算与 :class:`SpotResult` 构造），而不是内核单函数；
每个后端用 :func:`set_backend` 强制，测完恢复自动选择。

用法：
    python scripts/generate_processing_backend_report.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from loguru import logger

# ---------------------------------------------------------------------------
# sys.path bootstrap (repo rule): top-level script -> parents[1]
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "libs"))
# `scripts._common.provenance` 以包路径导入；以 ``python scripts/<name>.py``
# 运行时 ``sys.path[0]`` 是脚本自身目录，因此仓库根必须显式加入。
sys.path.insert(0, str(ROOT))

from ao_shaping.tools.dual_spot_fsm._backends import (
    available_backends,
    set_backend,
)
from ao_shaping.tools.dual_spot_fsm.processing import process_frame

#: 仓库根相对产物路径；同时是 provenance 注册键。
REPORT_KEY = (
    "report/benchmarks/dual_spot_fsm_processing/dual_spot_fsm_processing_performance.md"
)

#: 与报告同目录的原始结果（正文以 inline code 引用，不做链接）。
RESULTS_KEY = REPORT_KEY.replace(".md", "_results.json")

#: 阈值固定 0..255 标度（uint16 内部按 65535/255 放大为 10280）。
THRESHOLD = 40

#: 暗场 = 常量偏移的同尺寸数组（确定性、无随机），逐后端完全一致。
DARK_OFFSET = 5

#: 图像随机种子：固定以便复现；每用例按 dtype 生成。
SEED = 42

#: 用例：(名称, 高, 宽)；预热次数与计时次数按用例分别给出。
CASES: tuple[tuple[str, int, int], ...] = (
    ("2592×1944 全帧", 1944, 2592),
    ("400×400 ROI", 400, 400),
)

#: 每用例 (预热 W, 计时 R)：全帧单次成本高，R 取小；ROI 取大以压噪声。
WARMUP_REPS: dict[str, tuple[int, int]] = {
    "2592×1944 全帧": (3, 15),
    "400×400 ROI": (5, 40),
}

#: 计时后端顺序（NumPy 为基线，其后为加速后端）。
TIMED_BACKENDS: tuple[str, ...] = ("numpy", "numba", "cython")

#: 位深标签，报告表与 json 共用。
DTYPE_LABELS: dict[np.dtype, tuple[str, int]] = {
    np.dtype(np.uint8): ("uint8", 255),
    np.dtype(np.uint16): ("uint16", 65535),
}


def _package_version(name: str) -> str:
    """返回已安装包版本；未安装则 ``"N/A"``。"""
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:  # pragma: no cover - 仅在缺包时触发
        return "N/A"


def _make_image(height: int, width: int, dtype: np.dtype, full_scale: int) -> np.ndarray:
    """固定种子生成用例图像（``0..full_scale`` 均匀分布）。"""
    rng = np.random.default_rng(SEED)
    return rng.integers(0, full_scale + 1, size=(height, width), dtype=dtype)


def _make_dark(height: int, width: int, dtype: np.dtype) -> np.ndarray:
    """确定性暗场：常量偏移。"""
    return np.full((height, width), DARK_OFFSET, dtype=dtype)


def _median_ms(image: np.ndarray, dark: np.ndarray, warmup: int, reps: int) -> float:
    """预热 ``warmup`` 次（含 Numba JIT / Cython 导入），再计时 ``reps`` 次取中位。"""
    for _ in range(warmup):
        process_frame(image, dark, THRESHOLD)
    samples: list[float] = []
    for _ in range(reps):
        start = time.perf_counter()
        process_frame(image, dark, THRESHOLD)
        samples.append((time.perf_counter() - start) * 1000.0)
    return float(np.median(samples))


def _unavailable_reason(backend: str) -> str:
    """加速后端不可用时记录原因（NumPy 恒可用，不会走到这里）。"""
    if backend == "cython":
        try:
            from ao_shaping.tools.dual_spot_fsm import _hotpath_cython

            return "Cython 扩展可导入，但探测判为不可用"
        except Exception as exc:
            return (
                f"Cython 扩展未编译或不可导入（{type(exc).__name__}: {exc}）；"
                "需在 src/ao_shaping/tools/dual_spot_fsm 下执行 "
                "`python setup.py build_ext --inplace`"
            )
    if backend == "numba":
        reason = _package_version("numba")
        if reason == "N/A":
            return "numba 未安装"
        return f"numba {reason} 已安装，但 kernel 探测不可用"
    return f"未知后端 {backend}"


def run_benchmark() -> tuple[list[dict[str, object]], list[str], dict[str, str]]:
    """逐用例 × 位深 × 后端计时，返回 (measurements, available, reasons)。"""
    available = available_backends()
    logger.info("available_backends() = {}", available)
    reasons = {
        backend: _unavailable_reason(backend)
        for backend in TIMED_BACKENDS
        if backend not in available
    }

    measurements: list[dict[str, object]] = []
    for case_name, height, width in CASES:
        warmup, reps = WARMUP_REPS[case_name]
        for dtype, (dtype_label, full_scale) in DTYPE_LABELS.items():
            image = _make_image(height, width, dtype, full_scale)
            dark = _make_dark(height, width, dtype)
            medians: dict[str, float | None] = {}
            for backend in TIMED_BACKENDS:
                if backend not in available:
                    medians[backend] = None
                    continue
                set_backend(backend)
                medians[backend] = _median_ms(image, dark, warmup, reps)
                logger.info(
                    "{} {} {}: {:.3f} ms (W={}, R={})",
                    case_name,
                    dtype_label,
                    backend,
                    medians[backend],
                    warmup,
                    reps,
                )
            measurements.append(
                {
                    "case": case_name,
                    "height": height,
                    "width": width,
                    "dtype": dtype_label,
                    "warmup": warmup,
                    "reps": reps,
                    "median_ms": medians,
                }
            )

    set_backend(None)  # 恢复自动选择（Cython → Numba → NumPy）
    return measurements, available, reasons


def _fmt_ms(value: float | None) -> str:
    """毫秒列：不可用记 ``N/A``，其余 2 位小数。"""
    return "N/A" if value is None else f"{value:.2f}"


def _fmt_speedup(median: float | None, numpy_median: float | None) -> str:
    """相对 NumPy 的加速比；任一侧不可用则 ``N/A``。"""
    if median is None or numpy_median is None or median <= 0:
        return "N/A"
    return f"{numpy_median / median:.2f}×"


def _speedup_pairs(
    measurements: list[dict[str, object]],
) -> dict[str, tuple[float | None, float | None]]:
    """取每个用例的 (最快加速比, 最快加速后端名)，供结论行使用。"""
    best: dict[str, tuple[float | None, float | None]] = {}
    for item in measurements:
        medians = item["median_ms"]
        numpy_median = medians["numpy"]
        best_ratio: float | None = None
        best_backend: float | None = None
        for backend in ("cython", "numba"):
            ratio = _fmt_speedup(medians[backend], numpy_median)
            if ratio == "N/A":
                continue
            value = float(ratio.rstrip("×"))
            if best_ratio is None or value > best_ratio:
                best_ratio = value
                best_backend = backend
        best[f"{item['case']} {item['dtype']}"] = (best_ratio, best_backend)
    return best


def render_markdown(
    measurements: list[dict[str, object]],
    available: list[str],
    reasons: dict[str, str],
) -> str:
    """渲染中文报告正文（provenance 头由 ``insert_header`` 在写盘时插入）。"""
    python_version = sys.version.split()[0]
    numba_version = _package_version("numba") if "numba" in available else "N/A"
    cython_version = _package_version("cython")

    markdown = "# dual_spot_fsm processing 后端逐帧耗时\n\n"

    best = _speedup_pairs(measurements)
    parts: list[str] = []
    for key, (ratio, backend) in best.items():
        if ratio is None:
            continue
        parts.append(f"{key} 由 {backend} 取得 {ratio:.2f}×")
    conclusion = "；".join(parts) if parts else "无加速后端可用，仅 NumPy 基线可测"
    markdown += "## 结论\n\n"
    markdown += f"`process_frame` 逐帧中位耗时相对 NumPy 融合基线：{conclusion}。\n\n"

    markdown += "## 环境\n\n"
    markdown += "| 项目 | 值 |\n"
    markdown += "|------|----|\n"
    markdown += f"| Python | {python_version} |\n"
    markdown += f"| numba | {numba_version} |\n"
    markdown += f"| Cython | {cython_version} |\n"
    markdown += f"| available_backends() | `{available}` |\n\n"

    markdown += "## 计时方法\n\n"
    markdown += (
        f"- 图像：`np.random.default_rng({SEED}).integers(0, full_scale+1)`，"
        "按用例尺寸与 dtype 生成（固定种子，可复现）。\n"
    )
    markdown += (
        f"- 暗场：常量偏移的同尺寸数组（偏移 {DARK_OFFSET}，无随机成分）。\n"
    )
    markdown += (
        f"- 阈值：`threshold = {THRESHOLD}`（0..255 标度；uint16 内部按 "
        "65535/255 放大为 10280）。\n"
    )
    markdown += (
        "- 计时对象：公开 API `process_frame(image, dark, threshold)` 端到端，"
        "含阈值换算与 `SpotResult` 构造。\n"
    )
    markdown += (
        "- 每个后端先预热 W 次（已含 Numba JIT 与 Cython 扩展导入），再计时 R 次，"
        "取每次 `time.perf_counter()` 的中位数。\n"
    )
    markdown += (
        "- 用 `set_backend(name)` 强制后端；全部用例后 `set_backend(None)` 恢复自动选择。\n\n"
    )

    markdown += "### 预热 / 计时次数\n\n"
    markdown += "| Case | W（预热） | R（计时） |\n"
    markdown += "|------|-----------|-----------|\n"
    seen: dict[str, tuple[int, int]] = {}
    for item in measurements:
        seen.setdefault(item["case"], (item["warmup"], item["reps"]))
    for case_name, (warmup, reps) in seen.items():
        markdown += f"| {case_name} | {warmup} | {reps} |\n"
    markdown += "\n"

    markdown += "## 耗时表\n\n"
    markdown += (
        "| Case | dtype | NumPy (ms) | Numba (ms) | Cython (ms) "
        "| Numba vs NumPy | Cython vs NumPy |\n"
    )
    markdown += (
        "|------|-------|------------|-----------|------------|"
        "----------------|-----------------|\n"
    )
    for item in measurements:
        medians = item["median_ms"]
        numpy_median = medians["numpy"]
        markdown += (
            f"| {item['case']} | {item['dtype']} "
            f"| {_fmt_ms(numpy_median)} "
            f"| {_fmt_ms(medians['numba'])} "
            f"| {_fmt_ms(medians['cython'])} "
            f"| {_fmt_speedup(medians['numba'], numpy_median)} "
            f"| {_fmt_speedup(medians['cython'], numpy_median)} |\n"
        )
    markdown += "\n"

    markdown += "## 后端可用性\n\n"
    if reasons:
        for backend, reason in reasons.items():
            markdown += f"- `{backend}`: N/A — {reason}\n"
    else:
        markdown += "- 三个后端全部可用，无 N/A。\n"
    markdown += "\n"

    markdown += "## 说明\n\n"
    markdown += (
        "- Cython 后端需先编译原生扩展：`cd src/ao_shaping/tools/dual_spot_fsm` 后"
        "用本仓库 venv 执行 `python setup.py build_ext --inplace`。\n"
    )
    markdown += (
        "- 编译产出的 `.pyd` 被 `.gitignore` 忽略，因此全新检出时 Cython 后端不可用，"
        "自动回退 Numba/NumPy，对应的 Cython 数值一致性测试按设计跳过。\n"
    )
    markdown += (
        f"- 上表数字为本机中位耗时（原始样本见 `{RESULTS_KEY}`）；改动机器后重跑 "
        "`python scripts/generate_processing_backend_report.py` 即可复现。\n"
    )
    markdown += (
        "- 全帧用例单次成本高，R 相对 ROI 小；若机器更慢可进一步降低 R 并同步记录。\n"
    )

    return markdown


def _write_results(
    measurements: list[dict[str, object]],
    available: list[str],
    reasons: dict[str, str],
) -> Path:
    """写同目录 json 原始结果（正文以 inline code 引用，不做链接）。"""
    payload = {
        "report_key": REPORT_KEY,
        "threshold": THRESHOLD,
        "dark_offset": DARK_OFFSET,
        "seed": SEED,
        "python": sys.version.split()[0],
        "available_backends": available,
        "unavailable": reasons,
        "measurements": measurements,
    }
    out_path = ROOT / RESULTS_KEY
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return out_path


def main() -> int:
    measurements, available, reasons = run_benchmark()
    markdown = render_markdown(measurements, available, reasons)
    logger.info(markdown)

    out_path = _write_results(measurements, available, reasons)

    # 写盘时盖 provenance 头：本脚本会覆盖自己的报告，只留在磁盘上的头会被下次运行删除。
    from scripts._common.provenance import insert_header

    report_path = ROOT / REPORT_KEY
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(insert_header(markdown, REPORT_KEY), encoding="utf-8")
    logger.info(f"[ok] wrote {report_path}")
    logger.info(f"[ok] wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
