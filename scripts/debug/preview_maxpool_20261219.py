r"""预览缩放「INTER_AREA」与整数倍块最大池化离线对比测量。

回答的问题：把蚊子追踪 GUI 预览的缩放从 ``cv2.resize(..., INTER_AREA)``
换成整数倍块最大池化（max pool）能否降低画面抖动、能否降低耗时。

只读素材、只写 ``data/debug/preview_maxpool_20261219/``，不改生产代码。
复现（仓库根目录）：

    $env:PYTHONUTF8='1'; .\.venv\Scripts\python.exe scripts/debug/preview_maxpool_20261219.py
"""

from __future__ import annotations

import importlib.util
import json
import platform
import statistics
import time
from collections.abc import Callable, Iterable
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data" / "debug" / "preview_maxpool_20261219"
PREVIEW_MODULE = ROOT / "src" / "ao_shaping" / "gui" / "mosquito_tracker" / "preview_channel.py"
REPLAY_AVI = Path(r"D:\Projects\laser-mosquito-kill\datasets\mosquito\_2026-12-01_18_23_43_476.avi")

SRC_W, SRC_H = 2688, 1520
TARGET_W = 1280
REPLAY_LIMIT = 271
REPLAY_TARGET_W = round(TARGET_W * 1280 / SRC_W)  # 610：保持与 2688->1280 相同的宽度比

SYNTH_FRAMES = 60
SYNTH_SEED = 20261219
SYNTH_NOISE_SIGMA = 3.5
SYNTH_BG = 60.0

BENCH_WARMUP = 50
BENCH_REPS = 400

CandidateFn = Callable[[np.ndarray], np.ndarray]


def load_shrink() -> Callable[[np.ndarray, int], np.ndarray]:
    """按文件路径加载生产模块，取 ``shrink`` 作为基线。"""
    spec = importlib.util.spec_from_file_location("_preview_channel_probe", PREVIEW_MODULE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载 {PREVIEW_MODULE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.shrink


def maxpool_reshape(frame: np.ndarray, k: int) -> np.ndarray:
    h = frame.shape[0] // k * k
    w = frame.shape[1] // k * k
    block = frame[:h, :w].reshape(h // k, k, w // k, k)
    return np.ascontiguousarray(block.max(axis=(1, 3)))


def maxpool_dilate2(frame: np.ndarray) -> np.ndarray:
    kernel = np.ones((2, 2), np.uint8)
    return np.ascontiguousarray(cv2.dilate(frame, kernel)[1::2, 1::2])


def build_candidates(
    shrink: Callable[[np.ndarray, int], np.ndarray],
    target_w: int,
) -> dict[str, CandidateFn]:
    def baseline(frame: np.ndarray) -> np.ndarray:
        return shrink(frame, target_w)

    def mp2_reshape(frame: np.ndarray) -> np.ndarray:
        return maxpool_reshape(frame, 2)

    def mp2_dilate(frame: np.ndarray) -> np.ndarray:
        return maxpool_dilate2(frame)

    def mp2_then_area(frame: np.ndarray) -> np.ndarray:
        pooled = maxpool_reshape(frame, 2)
        h2, w2 = pooled.shape
        out_h = max(1, int(round(h2 * target_w / float(w2))))
        return cv2.resize(pooled, (target_w, out_h), interpolation=cv2.INTER_AREA)

    def mp3_reshape(frame: np.ndarray) -> np.ndarray:
        return maxpool_reshape(frame, 3)

    return {
        "baseline_inter_area": baseline,
        "maxpool2x2_reshape": mp2_reshape,
        "maxpool2x2_dilate": mp2_dilate,
        "maxpool2x2_then_inter_area": mp2_then_area,
        "maxpool3x3_reshape": mp3_reshape,
    }


def make_synthetic_frames(
    *,
    n_frames: int = SYNTH_FRAMES,
    width: int = SRC_W,
    height: int = SRC_H,
    seed: int = SYNTH_SEED,
    noise_sigma: float = SYNTH_NOISE_SIGMA,
    bg: float = SYNTH_BG,
) -> Iterable[np.ndarray]:
    """静态场景（细亮线 + 亮小点）+ 逐帧高斯噪声 + 亚像素微小漂移。"""
    rng = np.random.default_rng(seed)
    crisp = np.full((height, width), int(bg), np.uint8)
    # 细亮线：1 像素宽的线结构，最容易受非整数比降采样混叠影响
    for _ in range(40):
        x0 = float(rng.uniform(40, width - 40))
        y0 = float(rng.uniform(40, height - 40))
        ang = float(rng.uniform(0.0, np.pi))
        length = float(rng.uniform(30.0, 120.0))
        x1 = x0 + length * float(np.cos(ang))
        y1 = y0 + length * float(np.sin(ang))
        value = int(rng.uniform(120, 220))
        cv2.line(
            crisp,
            (int(round(x0)), int(round(y0))),
            (int(round(x1)), int(round(y1))),
            value,
            thickness=1,
            lineType=cv2.LINE_8,
        )
    clean = crisp.astype(np.float32)
    # 亮小点：亚像素高斯斑（模拟蚊子与高光点）
    yy, xx = np.mgrid[-5:6, -5:6].astype(np.float32)
    for _ in range(25):
        cx = float(rng.uniform(20, width - 20))
        cy = float(rng.uniform(20, height - 20))
        sigma = float(rng.uniform(0.7, 1.5))
        amp = float(rng.uniform(120.0, 255.0))
        ix, iy = int(round(cx)), int(round(cy))
        blob = amp * np.exp(-(((xx - (cx - ix)) ** 2 + (yy - (cy - iy)) ** 2) / (2.0 * sigma * sigma)))
        clean[iy - 5 : iy + 6, ix - 5 : ix + 6] += blob

    for t in range(n_frames):
        dx = 0.5 * float(np.sin(2.0 * np.pi * t / 45.0)) + 0.15 * float(np.sin(2.0 * np.pi * t / 13.0))
        dy = 0.3 * float(np.sin(2.0 * np.pi * t / 60.0))
        matrix = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
        drifted = cv2.warpAffine(
            clean, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        noise = rng.normal(0.0, noise_sigma, (height, width)).astype(np.float32)
        frame = np.clip(drifted + noise, 0.0, 255.0).astype(np.uint8)
        yield frame


def iter_replay_frames(path: Path, limit: int) -> Iterable[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开回放素材: {path}")
    try:
        for _ in range(limit):
            ok, frame = cap.read()
            if not ok:
                break
            if frame.ndim == 3:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            yield np.ascontiguousarray(frame)
    finally:
        cap.release()


def evaluate_sequence(
    frames: Iterable[np.ndarray],
    candidates: dict[str, CandidateFn],
    baseline_name: str = "baseline_inter_area",
) -> dict[str, dict[str, object]]:
    """逐帧运行全部候选并累计抖动、细结构闪烁与亮度偏置。"""
    states: dict[str, dict[str, object]] = {}
    n_frames = 0
    for frame in frames:
        n_frames += 1
        for name, fn in candidates.items():
            out = fn(frame)
            if out.dtype != np.uint8 or out.ndim != 2:
                raise AssertionError(f"{name}: 期望 uint8 二维输出，得到 {out.dtype} {out.shape}")
            st = states.get(name)
            if st is None:
                h, w = out.shape
                st = {
                    "shape": (int(h), int(w)),
                    "sum": np.zeros((h, w), np.float64),
                    "sumsq": np.zeros((h, w), np.float64),
                    "hf_sum": np.zeros((h, w), np.float64),
                    "hf_sumsq": np.zeros((h, w), np.float64),
                    "prev": None,
                    "prev_hf": None,
                    "adj": [],
                    "hf_energy": [],
                    "hf_adj": [],
                    "means": [],
                    "p50": [],
                    "p99": [],
                }
                states[name] = st
            if (out.shape[0], out.shape[1]) != st["shape"]:
                raise AssertionError(f"{name}: 输出尺寸在序列中变化")
            o = out.astype(np.float32)
            st["sum"] += o
            st["sumsq"] += o * o
            hf = o - cv2.blur(o, (3, 3))
            st["hf_sum"] += hf
            st["hf_sumsq"] += hf * hf
            st["hf_energy"].append(float(np.abs(hf).mean()))
            prev = st["prev"]
            if prev is not None:
                st["adj"].append(float(np.abs(o - prev).mean()))
                st["hf_adj"].append(float(np.abs(hf - st["prev_hf"]).mean()))
            st["prev"] = o
            st["prev_hf"] = hf
            st["means"].append(float(o.mean()))
            q50, q99 = np.percentile(o, [50.0, 99.0])
            st["p50"].append(float(q50))
            st["p99"].append(float(q99))

    results: dict[str, dict[str, object]] = {}
    for name, st in states.items():
        nf = len(st["means"])
        mean_pix = st["sum"] / nf
        var_pix = np.maximum(st["sumsq"] / nf - mean_pix * mean_pix, 0.0)
        hf_mean = st["hf_sum"] / nf
        hf_var = np.maximum(st["hf_sumsq"] / nf - hf_mean * hf_mean, 0.0)
        results[name] = {
            "shape": list(st["shape"]),
            "frames": n_frames,
            "jitter_adj_abs_mean": statistics.fmean(st["adj"]),
            "jitter_adj_abs_p95": float(np.percentile(st["adj"], 95.0)),
            "pixel_time_std_mean": float(np.sqrt(var_pix).mean()),
            "hf_energy_mean": statistics.fmean(st["hf_energy"]),
            "hf_temporal_std_mean": float(np.sqrt(hf_var).mean()),
            "hf_flicker_adj_abs_mean": statistics.fmean(st["hf_adj"]),
            "output_mean": float(mean_pix.mean()),
            "output_p50": statistics.fmean(st["p50"]),
            "output_p99": statistics.fmean(st["p99"]),
        }

    base = results[baseline_name]
    for name, item in results.items():
        if name == baseline_name:
            item["bias_rel_baseline"] = {
                "mean_abs": 0.0,
                "mean_pct": 0.0,
                "p50_abs": 0.0,
                "p99_abs": 0.0,
                "p99_pct": 0.0,
            }
            continue
        base_mean = float(base["output_mean"])
        base_p50 = float(base["output_p50"])
        base_p99 = float(base["output_p99"])
        mean_v = float(item["output_mean"])
        p50_v = float(item["output_p50"])
        p99_v = float(item["output_p99"])
        item["bias_rel_baseline"] = {
            "mean_abs": mean_v - base_mean,
            "mean_pct": (mean_v - base_mean) / base_mean * 100.0 if base_mean else float("nan"),
            "p50_abs": p50_v - base_p50,
            "p99_abs": p99_v - base_p99,
            "p99_pct": (p99_v - base_p99) / base_p99 * 100.0 if base_p99 else float("nan"),
        }
    return results


def benchmark(
    fn: CandidateFn, frame: np.ndarray, *, warmup: int = BENCH_WARMUP, reps: int = BENCH_REPS
) -> dict[str, float]:
    for _ in range(warmup):
        fn(frame)
    samples = np.empty(reps, dtype=np.float64)
    for i in range(reps):
        start = time.perf_counter_ns()
        fn(frame)
        samples[i] = (time.perf_counter_ns() - start) / 1e6
    return {
        "p50_ms": float(np.percentile(samples, 50.0)),
        "p95_ms": float(np.percentile(samples, 95.0)),
        "p99_ms": float(np.percentile(samples, 99.0)),
        "mean_ms": float(samples.mean()),
        "min_ms": float(samples.min()),
        "reps": reps,
        "warmup": warmup,
    }


def verify_candidates(frame: np.ndarray) -> dict[str, object]:
    """校验最大值性质与两种 2x2 实现的一致性。"""
    mp2 = maxpool_reshape(frame, 2)
    dil = maxpool_dilate2(frame)
    equal = bool(np.array_equal(mp2, dil))
    h2, w2 = mp2.shape
    rng = np.random.default_rng(7)
    samples_ok = True
    for _ in range(200):
        i = int(rng.integers(0, h2))
        j = int(rng.integers(0, w2))
        block = frame[2 * i : 2 * i + 2, 2 * j : 2 * j + 2]
        if int(mp2[i, j]) != int(block.max()):
            samples_ok = False
            break
    mp3 = maxpool_reshape(frame, 3)
    h3, w3 = mp3.shape
    samples3_ok = True
    for _ in range(200):
        i = int(rng.integers(0, h3))
        j = int(rng.integers(0, w3))
        block = frame[3 * i : 3 * i + 3, 3 * j : 3 * j + 3]
        if int(mp3[i, j]) != int(block.max()):
            samples3_ok = False
            break
    return {
        "maxpool2x2_reshape_equals_dilate": equal,
        "maxpool2x2_block_max_samples_ok": samples_ok,
        "maxpool3x3_block_max_samples_ok": samples3_ok,
    }


def _fmt(x: float, nd: int = 3) -> str:
    return f"{x:.{nd}f}"


def print_table(title: str, results: dict[str, dict[str, object]]) -> None:
    print(f"\n## {title}")
    header = (
        "候选 | 输出尺寸 | 帧间平均绝对差 | 逐像素时间标准差均值 | 高频能量均值 | "
        "高频时间标准差均值 | 高频帧间闪烁 | 均值 | p50 | p99"
    )
    print(header)
    print("|".join(["---"] * (len(header.split("|")))))
    for name, r in results.items():
        print(
            f"{name} | {r['shape'][1]}x{r['shape'][0]} | {_fmt(r['jitter_adj_abs_mean'])} | "
            f"{_fmt(r['pixel_time_std_mean'])} | {_fmt(r['hf_energy_mean'])} | "
            f"{_fmt(r['hf_temporal_std_mean'])} | {_fmt(r['hf_flicker_adj_abs_mean'])} | "
            f"{_fmt(r['output_mean'])} | {_fmt(r['output_p50'])} | {_fmt(r['output_p99'])}"
        )
    print("\n相对基线亮度偏置：")
    print("候选 | 均值差 | 均值差% | p50差 | p99差 | p99差%")
    for name, r in results.items():
        b = r["bias_rel_baseline"]
        print(
            f"{name} | {b['mean_abs']:+.3f} | {b['mean_pct']:+.2f}% | "
            f"{b['p50_abs']:+.3f} | {b['p99_abs']:+.3f} | {b['p99_pct']:+.2f}%"
        )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    shrink = load_shrink()
    candidates_full = build_candidates(shrink, TARGET_W)
    candidates_replay = build_candidates(shrink, REPLAY_TARGET_W)

    # 合成静态场景（2688x1520）
    syn_frames = list(make_synthetic_frames())
    syn_results = evaluate_sequence(syn_frames, candidates_full)
    print_table(f"合成静态场景 2688x1520 -> 宽 {TARGET_W}（{SYNTH_FRAMES} 帧）", syn_results)

    # 辅助诊断：同一静态场景去掉噪声，仅保留亚像素漂移，分离「采样相位混叠」与「噪声放大」
    clean_frames = list(make_synthetic_frames(noise_sigma=0.0))
    clean_results = evaluate_sequence(clean_frames, candidates_full)
    print_table(f"合成静态场景（无噪声，仅亚像素漂移）-> 宽 {TARGET_W}（{len(clean_frames)} 帧）", clean_results)

    # 真实回放（原生 1280x1024 灰度，单通道复制成 3 通道；按同一宽度比 0.476 缩到 610）
    replay_frames = list(iter_replay_frames(REPLAY_AVI, REPLAY_LIMIT))
    replay_results = evaluate_sequence(replay_frames, candidates_replay)
    print_table(
        f"真实回放 {replay_frames[0].shape[1]}x{replay_frames[0].shape[0]} -> 宽 {REPLAY_TARGET_W}"
        f"（{len(replay_frames)} 帧）",
        replay_results,
    )

    # 耗时：同一帧（合成场景第 0 帧，2688x1520）≥ BENCH_REPS 次
    bench_frame = syn_frames[0]
    timing = {name: benchmark(fn, bench_frame) for name, fn in candidates_full.items()}
    print("\n## 耗时（2688x1520 输入，预热 50 次，计时 400 次）")
    print("候选 | p50(ms) | p95(ms) | p99(ms) | mean(ms)")
    for name, t in timing.items():
        print(
            f"{name} | {t['p50_ms']:.3f} | {t['p95_ms']:.3f} | "
            f"{t['p99_ms']:.3f} | {t['mean_ms']:.3f}"
        )

    verify = verify_candidates(bench_frame)
    print("\n## 校验")
    print(json.dumps(verify, ensure_ascii=False))

    payload = {
        "meta": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "cv2": cv2.__version__,
            "cv2_threads": cv2.getNumThreads(),
            "platform": platform.platform(),
            "source_size": [SRC_W, SRC_H],
            "target_width": TARGET_W,
            "replay_path": str(REPLAY_AVI),
            "replay_native_size": [
                int(replay_frames[0].shape[1]),
                int(replay_frames[0].shape[0]),
            ],
            "replay_target_width": REPLAY_TARGET_W,
            "replay_frames": len(replay_frames),
            "synthetic": {
                "frames": SYNTH_FRAMES,
                "seed": SYNTH_SEED,
                "noise_sigma": SYNTH_NOISE_SIGMA,
                "background": SYNTH_BG,
            },
            "bench": {"warmup": BENCH_WARMUP, "reps": BENCH_REPS},
        },
        "synthetic": syn_results,
        "synthetic_noise_free": clean_results,
        "replay": replay_results,
        "timing_ms": timing,
        "verify": verify,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写入 {out_path}")


if __name__ == "__main__":
    main()
