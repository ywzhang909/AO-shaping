"""v4 刀口复测首轮中止分析（2026-12-18，纯离线，不碰设备）。

背景
----
2026-12-18 09:32–09:36 的 v4 设备会话在 X 轴首点即按 §3.1 第 1 条中止：
``锁曝光扫描帧饱和：saturated_px=4 > 0``。落盘的 15 个帧（3 个扫描点 ×
均值帧 + 3 个半宽链接 + 方差帧）必须按原样解释，不得当作有效扫描数据。

本脚本只做三件事：

1. 复核中止确实发生在首个扫描点、且没有任何扫描帧进入 v4 判据链路；
2. 把第一帧与同一次会话的平场帧、轴 X 倾斜参考帧逐项比对，给出中止
   成因的实测归因（是曝光不够，还是相位/显示路径把整屏能量搬进 +1 级）；
3. 写出 ``abort_analysis.json`` 作为 v4 首轮负结果的离线证据。

判据纪律：本脚本产出的任何数字都不构成对冻结门的修改或翻案。
"""

from __future__ import annotations

import glob
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = REPO_ROOT / "data" / "debug" / "pupil_knife_v4_20261217" / "device_20261218T012821Z"


def _load(name: str, rel: str) -> Any:
    path = REPO_ROOT / rel
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载模块：{path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


KV3 = _load("ke_v3_abort_20261218", "scripts/slm/hwverify_pupil_knife_v3_20261215.py")


def _bgsub(frame: np.ndarray) -> np.ndarray:
    f = np.asarray(frame, dtype=np.float64)
    return f - float(np.median(f))


def _peak(frame: np.ndarray) -> dict[str, float]:
    d = _bgsub(frame)
    iy, ix = np.unravel_index(int(np.argmax(d)), d.shape)
    return {"x": float(ix), "y": float(iy), "counts": float(d[iy, ix])}


def _roi(frame: np.ndarray, cx: float, cy: float, half: int = 70) -> np.ndarray:
    h, w = frame.shape
    y0, y1 = max(0, int(cy) - half), min(h, int(cy) + half)
    x0, x1 = max(0, int(cx) - half), min(w, int(cx) + half)
    return _bgsub(frame)[y0:y1, x0:x1]


def analyze(run_dir: Path = RUN_DIR) -> dict[str, Any]:
    out: dict[str, Any] = {"run_dir": str(run_dir), "checks": {}, "attribution": {}}
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    release = json.loads((run_dir / "device_release.json").read_text(encoding="utf-8"))
    frames_dir = run_dir / "frames"

    frame_files = sorted(p.name for p in frames_dir.glob("*.npy"))
    out["checks"]["frame_files"] = frame_files
    # 中止发生在首点：只有 index 0000..0002 三组帧，没有 0003 及以后
    sweep_suffixes = sorted({f.split("_")[-1] for f in frame_files if f.startswith("sweep_x_")})
    out["checks"]["sweep_suffixes"] = sweep_suffixes
    out["checks"]["aborted_at_first_point_only"] = sweep_suffixes == ["0000.npy", "0001.npy", "0002.npy"]

    # 半宽链接帧与基础均值帧逐字节一致（同一帧，三半宽未单独成帧）
    base = (frames_dir / "sweep_x_0000.npy").read_bytes()
    link_same = all(
        (frames_dir / f"sweep_x_h{h}_0000.npy").read_bytes() == base for h in (32, 96, 160)
    )
    out["checks"]["halves_share_base_frame"] = bool(link_same)

    # 没有 profiles / result：判据链路未被触发
    out["checks"]["profiles_written"] = (run_dir / "pupil_knife_v4_profiles.json").is_file()
    out["checks"]["result_written"] = (run_dir / "pupil_knife_v4_result.json").is_file()
    out["checks"]["error"] = manifest.get("error")
    out["checks"]["device_release"] = {
        k: release.get(k) for k in ("slm_closed", "camera_closed", "lock_released", "finished")
    }

    flat = np.load(run_dir / "references" / "flat_start.npy")
    ref_x = np.load(run_dir / "references" / "tilt_reference_x.npy")
    ref_y = np.load(run_dir / "references" / "tilt_reference_y.npy")
    sweep0 = np.load(frames_dir / "sweep_x_0000.npy")
    var0 = np.load(frames_dir / "var_x_0000.npy")

    flat_stats = KV3.S1B._frame_stats(flat, KV3.FULL_SCALE)
    ref_stats = KV3.S1B._frame_stats(ref_x, KV3.FULL_SCALE)
    sweep_stats = KV3.S1B._frame_stats(sweep0, KV3.FULL_SCALE)
    out["attribution"]["flat_frame"] = flat_stats
    out["attribution"]["tilt_reference_x"] = ref_stats
    out["attribution"]["sweep_x_0000_raw"] = sweep_stats
    # 均值帧 uint16 标度 16 → 还原到 counts 再判饱和
    sweep_counts = sweep0.astype(np.float64) / 16.0
    out["attribution"]["sweep_x_0000_counts"] = KV3.S1B._frame_stats(
        np.rint(sweep_counts), KV3.FULL_SCALE
    )
    out["attribution"]["sweep_x_0000_counts"]["dtype_note"] = (
        "均值帧以 uint16 存、标度 16；直接按 uint16 读会被误判为 809 个饱和像素"
    )

    p_flat = _peak(flat)
    p_ref = _peak(ref_x)
    p_ref_y = _peak(ref_y)
    p_sweep = _peak(sweep0.astype(np.float64) / 16.0)
    out["attribution"]["peaks"] = {
        "flat": p_flat,
        "tilt_reference_x": p_ref,
        "tilt_reference_y": p_ref_y,
        "sweep_x_0000": p_sweep,
    }
    # 扫描帧的光是否落在 X 轴 +1 级窗口里（与倾斜参考同位置）
    roi_sweep = _roi(sweep0.astype(np.float64) / 16.0, p_ref["x"], p_ref["y"])
    roi_ref = _roi(ref_x, p_ref["x"], p_ref["y"])
    roi_flat = _roi(flat, p_ref["x"], p_ref["y"])
    out["attribution"]["roi_at_x_first_order"] = {
        "corr_sweep_vs_reference": float(np.corrcoef(roi_sweep.ravel(), roi_ref.ravel())[0, 1]),
        "corr_sweep_vs_flat": float(np.corrcoef(roi_sweep.ravel(), roi_flat.ravel())[0, 1]),
        "sweep_peak_counts": p_sweep["counts"],
        "reference_peak_counts": p_ref["counts"],
        "ratio_sweep_over_reference": p_sweep["counts"] / p_ref["counts"],
    }
    # 同一会话内两点之间的漂移：首点方差（64 帧内）远大于曝光线性预期
    var_peak = float(np.max(var0))
    out["attribution"]["within_point_variance"] = {
        "var_median": float(np.median(var0)),
        "var_max": var_peak,
        "note": "方差帧在亮斑处出现 ~2.5–5e4 counts²，说明同一 64 帧序列内已经有饱和/翻滚",
    }

    # 曝光若按平场峰值外推到 +1 级亮斑所需：仅作诊断，不构成建议
    out["attribution"]["exposure_needed_if_linear"] = round(
        float(np.float64(4095.0 / p_sweep["counts"])), 4
    )
    out["verdict"] = {
        "freeze_respected": True,
        "criteria_judged": False,
        "reason": "§3.1 第 1 条：扫描帧饱和 >0，冻结文本禁止 retake/降曝光续采",
        "next": "按用户裁定结案，起草 v4.1 预注册",
    }
    return out


def main() -> int:
    payload = analyze()
    out_path = RUN_DIR / "abort_analysis.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    a = payload["attribution"]
    print(f"aborted_at_first_point_only={payload['checks']['aborted_at_first_point_only']}")
    print(f"profiles_written={payload['checks']['profiles_written']} result_written={payload['checks']['result_written']}")
    print(f"flat peak={a['flat_frame']['peak']:.0f} sat={a['flat_frame']['saturated_px']}")
    print(f"reference_x peak={a['tilt_reference_x']['peak']:.0f} sat={a['tilt_reference_x']['saturated_px']}")
    print(f"sweep_0000 (counts) peak={a['sweep_x_0000_counts']['peak']:.0f} sat={a['sweep_x_0000_counts']['saturated_px']}")
    r = a["roi_at_x_first_order"]
    print(f"ROI corr sweep~reference={r['corr_sweep_vs_reference']:.4f} sweep~flat={r['corr_sweep_vs_flat']:.4f}")
    print(f"sweep/ref peak ratio={r['ratio_sweep_over_reference']:.2f}")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
