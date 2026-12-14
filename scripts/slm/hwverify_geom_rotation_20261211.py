"""90° 旋转后的新几何标定窗口驱动（A 轴映射 → B 面板中心+半径 → C +1 瓣 E1 饱和盘径）。

授权与约束
----------
* 独占硬件窗口（SLM + Daheng CCD + 1064 nm 激光），用户口头放行；主 agent 已
  核对台架空闲（无 bench.lock、无 AO-shaping 设备进程）。
* 不重写中心搜索：A/B 全部复用仓库既有 probe 工具，其输出即可核验证据。
* 不改历史报告/预注册阈值/他人未提交文件；不 git commit。
* ``SLM_Ctrl_Open == -10002`` 立即停止、不重试，报手动恢复。

交付
----
A  轴映射/正负/比例  ->  ``ao_shaping.tools.slm.panel.tilt_probe``（--axis x/y）
B  面板坐标中心      ->  ``ao_shaping.tools.slm.panel.panel_locate``
B  中心无关半径      ->  ``scripts/slm/measure_illumination_pupil_20261202.py``
C  +1 瓣 E1 饱和盘径 ->  本脚本自采（build_disk_blaze 盘径扫描）+
                        离线口径复用 ``pupil_boundary_plus1_order_offline_20261211.py``
                        （KNEE_PERIOD=32, KNEE_ENERGY_R=110, KNEE_KNEE_FRAC=0.95）

用法
----
    python scripts/slm/hwverify_geom_rotation_20261211.py --plan
    python scripts/slm/hwverify_geom_rotation_20261211.py --live

``--plan`` 只校验导入/CLI/参数/目录并打印计划，不打开任何设备、不取锁。
``--live`` 按 A → B → C 门控执行；A 或 B 失败即停，不进入 C。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

# --------------------------------------------------------------------------- #
# 配置
# --------------------------------------------------------------------------- #
#: 本窗口数据根目录（新目录，不覆盖任何历史数据）
OUT_ROOT = Path("data/capture/pupil_geom_rotation_20261211")
#: C 步盘径扫描子目录（与 pupil_boundary_plus1_order_offline 同布局）
KNEE_DIR = OUT_ROOT / "knee"

#: A 证据复用目录（窗口③ 12-12 复跑 A 已通过，证据只读，不重测、不覆盖）
REUSE_DIR = Path("data/capture/pupil_geom_rotation_20261211")

#: 预注册 A 门禁：实测位移比例 = 测得 scale / TILT_SHIFT_SCALE
TILT_SHIFT_SCALE = 7400.0
A_RATIO_LO = 6000.0 / TILT_SHIFT_SCALE   # 0.8108
A_RATIO_HI = 9000.0 / TILT_SHIFT_SCALE   # 1.2162
A_MIN_DISP_PX = 20.0

#: B 门禁：两正交切向半径互差 ≤ 10%
B_RADIUS_REL_TOL = 0.10

#: C 门禁：两遍 r* 互差 ≤ 4 px
C_RSTAR_DIFF_PX = 4.0

#: C 盘径扫描半径（面板 px）—— 覆盖到饱和（复用 S2a 口径）
KNEE_RADII = [0, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330, 360, 420,
              480, 540, 600, 700, 800]
KNEE_REPEAT_N = 2
KNEE_PERIOD = 32
BLAZE_AXIS = 1
DWELL_S = 0.5

#: 曝光纪律（12-bit 满量程 4095；每组恒定，峰值 800–1500，无饱和）
FULL_SCALE = 4095.0
C_PEAK_LO = 800.0
C_PEAK_HI = 1500.0
MAX_EXPOSURE_MS = 5.0
MIN_EXPOSURE_MS = 0.02

#: SLM 驱动板：两次 open/close 对相隔 < 200 s 会假死；工具间强制间隔
SLM_OPEN_CLOSE_GAP_S = 220.0

#: tilt_probe 周期与曝光（docstring 推荐：3.0 ms，1.1 ms 下散斑太暗）
TILT_PERIODS = "480,240,120"
TILT_EXPOSURE_MS = 3.0

#: 离线 C 口径模块（复用其参数化函数与预注册常数）
OFFLINE_C_SCRIPT = REPO_ROOT / "scripts" / "slm" / "pupil_boundary_plus1_order_offline_20261211.py"


def _iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _git_head() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, cwd=REPO_ROOT, timeout=15,
        )
        return out.stdout.strip() if out.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _load_module_by_path(name: str, path: Path) -> Any:
    """按路径加载一个 scripts/slm 模块；必须写 sys.modules 再 exec（dataclass 约束）。"""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------- #
# 计划（--plan，不取锁/不开设备）
# --------------------------------------------------------------------------- #
def _check_probe_modules() -> list[str]:
    """返回计划校验通过信息；失败抛 SystemExit（由 --plan 捕获打印）。"""
    problems: list[str] = []

    def _try_import(mod: str) -> Any:
        try:
            return __import__(mod, fromlist=["*"])
        except Exception as exc:  # noqa: BLE001
            problems.append(f"import {mod} 失败: {exc}")
            return None

    tilt = _try_import("ao_shaping.tools.slm.panel.tilt_probe")
    locate = _try_import("ao_shaping.tools.slm.panel.panel_locate")
    extent = _try_import("ao_shaping.tools.slm.panel.beam_extent")

    if tilt is not None:
        if not hasattr(tilt, "main"):
            problems.append("tilt_probe 无 main()")
        if not hasattr(tilt, "TiltProbeParams"):
            problems.append("tilt_probe 无 TiltProbeParams")
    if locate is not None and not hasattr(locate, "main"):
        problems.append("panel_locate 无 main()")
    if extent is not None and not hasattr(extent, "sweep_axis"):
        problems.append("beam_extent 无 sweep_axis()")

    # 离线 C 口径模块
    if not OFFLINE_C_SCRIPT.exists():
        problems.append(f"离线 C 脚本不存在: {OFFLINE_C_SCRIPT}")
    else:
        try:
            off = _load_module_by_path("pupil_boundary_offline", OFFLINE_C_SCRIPT)
            for fn in ("_locate_plus1", "_disk_energy", "_bg_noise", "_self_center",
                       "_radial_profile", "_profile_metrics"):
                if not hasattr(off, fn):
                    problems.append(f"离线 C 模块缺 {fn}()")
            for const in ("KNEE_PERIOD", "KNEE_ENERGY_R", "KNEE_KNEE_FRAC",
                          "RADIAL_SNR_MIN", "ANN_TOL", "ZERO_ORDER_MASK_R"):
                if not hasattr(off, const):
                    problems.append(f"离线 C 模块缺常量 {const}")
        except Exception as exc:  # noqa: BLE001
            problems.append(f"导入离线 C 模块失败: {exc}")

    # 目录可写
    for d in (OUT_ROOT, KNEE_DIR):
        try:
            d.mkdir(parents=True, exist_ok=True)
        except Exception as exc:  # noqa: BLE001
            problems.append(f"目录不可写 {d}: {exc}")

    return problems


def _plan_commands() -> list[str]:
    return [
        f"[A] python -m ao_shaping.tools.slm.panel.tilt_probe "
        f"--exposure-ms {TILT_EXPOSURE_MS} --periods {TILT_PERIODS} --axis x",
        f"[A] python -m ao_shaping.tools.slm.panel.tilt_probe "
        f"--exposure-ms {TILT_EXPOSURE_MS} --periods {TILT_PERIODS} --axis y",
        f"[B] python -m ao_shaping.tools.slm.panel.panel_locate --exposure-ms auto "
        f"--debug-dir {OUT_ROOT / 'panel_locate'}",
        f"[B] python scripts/slm/measure_illumination_pupil_20261202.py "
        f"--out {OUT_ROOT / 'pupil_size'}",
        f"[C] 本脚本自采盘径扫描 → {KNEE_DIR}（radii={KNEE_RADII}, "
        f"passes={KNEE_REPEAT_N}, period={KNEE_PERIOD}, axis={BLAZE_AXIS}）",
    ]


def run_plan() -> int:
    print("=" * 72)
    print("旋转几何窗口 —— 计划校验（--plan，不取锁/不开设备）")
    print("=" * 72)
    problems = _check_probe_modules()
    if problems:
        print("\n[FAIL] 计划校验未通过：")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("\n[OK] 计划校验通过。")
    print("\n计划执行的命令（每条输出即证据，退出码入 manifest）：")
    for cmd in _plan_commands():
        print(f"  {cmd}")
    print(f"\nA 门禁: ratio∈[{A_RATIO_LO:.3f},{A_RATIO_HI:.3f}]（scale∈[6000,9000]）"
          f" 且 max|位移|>{A_MIN_DISP_PX:.0f}px")
    print(f"B 门禁: 两正交 r50 互差 ≤ {B_RADIUS_REL_TOL*100:.0f}%")
    print(f"C 门禁: 两遍 r* 互差 ≤ {C_RSTAR_DIFF_PX:.0f}px")
    print(f"数据根目录: {OUT_ROOT.resolve()}")
    print(f"工具间 SLM 开合间隔: {SLM_OPEN_CLOSE_GAP_S:.0f}s")
    print("\n门控: A 或 B 失败即停止，不进入 C；-10002 立即停，不重试。")
    return 0


# --------------------------------------------------------------------------- #
# D0 设备状态
# --------------------------------------------------------------------------- #
def _d0_dump(out_root: Path) -> dict[str, Any]:
    """打开相机（不取 SLM，避免多一次开合对）做 D0 设备状态确认。"""
    from ao_shaping.drivers.ccd.common import create_camera

    d0: dict[str, Any] = {
        "schema": "geom-rotation-d0/1",
        "started": _iso(),
        "git_head": _git_head(),
    }
    cam = None
    try:
        cam = create_camera("daheng", 0, exposure_time_ms=0.1,
                            bit_depth=12, skip_sampling=False)
        cam.open()
        d0["cam"] = {
            "bit_depth": getattr(cam, "bit_depth", None),
            "full_scale": FULL_SCALE,
            "window": cam.get_window(),
            "exposure_ms": cam.get_exposure_time_ms(),
            "exposure_range": cam.get_exposure_range(),
        }
        try:
            cam.reset_window(center=(0, 0), size=(0, 0))
            d0["cam"]["window_after_reset"] = cam.get_window()
        except Exception as exc:  # noqa: BLE001
            d0["cam"]["reset_window_error"] = str(exc)
            d0["cam"]["window_after_reset"] = cam.get_window()
    except Exception as exc:  # noqa: BLE001
        d0["error"] = str(exc)
    finally:
        if cam is not None:
            try:
                cam.close()
            except Exception:  # noqa: BLE001
                pass
    return d0


# --------------------------------------------------------------------------- #
# A：tilt_probe（子进程，原始输出即证据）
# --------------------------------------------------------------------------- #
def _run_probe(log_path: Path, cmd: list[str]) -> tuple[int, str]:
    """运行一个 probe 子进程，合并 stdout+stderr 落盘，返回 (退出码, 文本)。"""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, cwd=REPO_ROOT,
            timeout=1800, env={**__import__("os").environ},
        )
        text = (proc.stdout or "") + (proc.stderr or "")
        code = proc.returncode
    except subprocess.TimeoutExpired as exc:
        text = f"TIMEOUT after 1800s\nstdout={exc.stdout}\nstderr={exc.stderr}"
        code = -1
    log_path.write_text(text, encoding="utf-8")
    logger.info("probe 结束 code={} dur={:.1f}s cmd={}", code,
                time.perf_counter() - started, " ".join(cmd[:2]))
    return code, text


def _parse_tilt(text: str, axis: str) -> dict[str, Any]:
    """解析 tilt_probe 输出 → 轴映射/比例/带符号位移矢量。"""
    out: dict[str, Any] = {"axis": axis, "raw_matches": {}}
    # 取最后一次匹配：日志按运行追加，同一文件里多次运行时末次即最新结果
    hits = re.findall(r"displacement vs 1/period: camera-x ([+-]?[\d.]+), "
                      r"camera-y ([+-]?[\d.]+)", text)
    if hits:
        out["kx"] = float(hits[-1][0])
        out["ky"] = float(hits[-1][1])
    hits = re.findall(r"Ratio ([+-]?[\d.]+)", text)
    if hits:
        out["ratio"] = float(hits[-1])
    hits = re.findall(r"empirical shift_px = (\d+)/period", text)
    if hits:
        out["scale"] = float(hits[-1])
    moved = re.findall(r"moved the spot along (camera-[xy])", text)
    if moved:
        out["moved_axis"] = moved[-1]
    out["swap_confirm"] = "CONFIRMING" in text
    out["no_shift"] = "NO measurable shift" in text
    # 每周期带符号位移矢量 (kx,ky 是相机 px per 1/px ⇒ 位移_p = 分量/p)
    kx = out.get("kx", 0.0)
    ky = out.get("ky", 0.0)
    per = [float(p) for p in TILT_PERIODS.split(",")]
    out["per_period_disp_px"] = {
        int(p): {"dx": float(kx / p), "dy": float(ky / p),
                 "mag": float(np.hypot(kx / p, ky / p))}
        for p in per
    }
    out["max_disp_px"] = max(v["mag"] for v in out["per_period_disp_px"].values())
    return out


def _gate_a(a_x: dict[str, Any], a_y: dict[str, Any]) -> tuple[bool, list[str]]:
    """A 门禁：两轴比例 ∈ [6000,9000]/7400 且 max|位移|>20px 且非 no_shift。"""
    reasons: list[str] = []
    ok = True
    for axis, d in (("x", a_x), ("y", a_y)):
        if d.get("no_shift"):
            ok = False
            reasons.append(f"axis-{axis}: NO measurable shift")
            continue
        ratio = d.get("ratio")
        if ratio is None:
            ok = False
            reasons.append(f"axis-{axis}: 未解析 ratio")
        elif not (A_RATIO_LO <= ratio <= A_RATIO_HI):
            ok = False
            reasons.append(f"axis-{axis}: ratio={ratio:.3f} 不在 "
                           f"[{A_RATIO_LO:.3f},{A_RATIO_HI:.3f}]")
        if d.get("max_disp_px", 0.0) <= A_MIN_DISP_PX:
            ok = False
            reasons.append(f"axis-{axis}: max|位移|={d.get('max_disp_px'):.1f}px "
                           f"≤ {A_MIN_DISP_PX:.0f}px")
    return ok, reasons


def _reuse_a(from_dir: Path) -> dict[str, Any]:
    """从既有目录的 tilt_probe 日志复用 A 证据（不重新测量、不覆盖历史）。"""
    a: dict[str, Any] = {}
    for axis in ("x", "y"):
        log_path = from_dir / f"probe_a_tilt_{axis}.log"
        text = log_path.read_text(encoding="utf-8") if log_path.exists() else ""
        parsed = _parse_tilt(text, axis)
        if not text:
            parsed["error"] = f"日志缺失: {log_path}"
        a[axis] = parsed
    a_ok, a_reasons = _gate_a(a["x"], a["y"])
    a["gate_ok"] = a_ok
    a["gate_reasons"] = a_reasons
    return a


# --------------------------------------------------------------------------- #
# B：panel_locate（中心）+ measure_illumination_pupil（半径）
# --------------------------------------------------------------------------- #
def _parse_panel_locate(out_root: Path, text: str, log_path: Path) -> dict[str, Any]:
    """解析 panel_locate 的 summary.json（权威）与日志（兜底）→ 面板坐标中心。

    panel_locate 把结果写进 ``<debug-dir>/summary.json``，其中
    ``best_center = [px, py]``（面板 x, 面板 y，工具自身约定）。
    """
    result: dict[str, Any] = {}
    sum_path = out_root / "panel_locate" / "summary.json"
    if sum_path.exists():
        try:
            summary = json.loads(sum_path.read_text(encoding="utf-8"))
            result["summary"] = {
                k: summary.get(k) for k in
                ("best_center", "response", "top2_gap", "response_sigma",
                 "session_drift", "max_pair_drift", "session_shift_px",
                 "session_shift_limit_px", "flat_fwhm_px", "rejected_count",
                 "strict")
            }
        except Exception as exc:  # noqa: BLE001
            result["summary_error"] = str(exc)
        bc = (result.get("summary") or {}).get("best_center")
        if isinstance(bc, (list, tuple)) and len(bc) == 2:
            result["center_x"], result["center_y"] = float(bc[0]), float(bc[1])
    # 兜底：strongest patch 日志行 `panel (x=..., y=...)  dE/E=±...`
    if "center_x" not in result:
        m = re.search(r"x=([+-]?[\d.]+).*?y=([+-]?[\d.]+).*?dE/E=([+-]?[\d.]+)", text, re.S)
        if m:
            result["center_x"], result["center_y"] = float(m.group(1)), float(m.group(2))
            result["dE_E"], result["dE_E_from"] = float(m.group(3)), "log"
    return result


def _parse_pupil_size(out_root: Path) -> dict[str, Any]:
    """解析 measure_illumination_pupil 的 illumination_pupil_*.json → 逐轴半径。"""
    d = out_root / "pupil_size"
    if not d.exists():
        return {"error": f"pupil_size 目录不存在: {d}"}
    files = sorted(d.glob("illumination_pupil_*.json"))
    if not files:
        return {"error": f"无 illumination_pupil_*.json in {d}"}
    ev = json.loads(files[-1].read_text(encoding="utf-8"))
    # 兼容两种结构：直接 / ['axes']
    axes = ev.get("axes") if isinstance(ev, dict) and "axes" in ev else ev
    out: dict[str, Any] = {"evidence_file": str(files[-1]), "raw": ev}
    if isinstance(axes, dict):
        for ax in ("x", "y"):
            v = axes.get(ax) if isinstance(axes.get(ax), dict) else None
            if v:
                out[f"radius_{ax}"] = v.get("radius_px", v.get("radius", None))
                out[f"centre_{ax}"] = v.get("centre_px", v.get("centre", None))
                out[f"fall_lo_{ax}"] = v.get("fall_lo_px", None)
                out[f"fall_hi_{ax}"] = v.get("fall_hi_px", None)
                out[f"monotone_{ax}"] = v.get("monotonic", v.get("monotone", None))
    return out


def _gate_b(b_center: dict[str, Any], b_radius: dict[str, Any]) -> tuple[bool, list[str]]:
    """B 门禁：中心有限且在面板内；两轴 r50 互差 ≤10%；均 >0。"""
    reasons: list[str] = []
    ok = True
    cx = b_center.get("center_x")
    cy = b_center.get("center_y")
    if cx is None or cy is None:
        ok = False
        reasons.append("panel_locate 未给出面板中心")
    else:
        if not (0 <= cx <= 1920 and 0 <= cy <= 1200):
            ok = False
            reasons.append(f"中心 ({cx:.0f},{cy:.0f}) 不在面板 1920×1200 内")
    rx = b_radius.get("radius_x")
    ry = b_radius.get("radius_y")
    if rx is None or ry is None:
        ok = False
        reasons.append("beam_extent 未给出双轴半径")
    else:
        if rx <= 0 or ry <= 0:
            ok = False
            reasons.append(f"半径非正（无下降边界）: x={rx}, y={ry}")
        else:
            rel = abs(rx - ry) / max(rx, ry)
            if rel > B_RADIUS_REL_TOL:
                ok = False
                reasons.append(f"两轴半径互差 {rel*100:.1f}% > {B_RADIUS_REL_TOL*100:.0f}% "
                               f"(x={rx:.0f}, y={ry:.0f})")
    return ok, reasons


# --------------------------------------------------------------------------- #
# C：+1 瓣 E1 饱和盘径（自采 + 离线口径）
# --------------------------------------------------------------------------- #
def _frame_stats(frame: np.ndarray) -> dict[str, Any]:
    f = frame.astype(np.float64)
    bg = float(np.median(f))
    return {
        "peak": float(f.max()),
        "saturated_px": int((f >= FULL_SCALE - 0.5).sum()),
        "mean": float(f.mean()),
        "median_bg": bg,
        "total_bgsub": float((f - bg).sum()),
    }


def _display_phase(slm: Any, phase_rad: np.ndarray, enc_scale: int) -> None:
    """按物理 2π 灰度编码显示相位（复用 s2a 口径：create_phase_from_array+display_data）。"""
    gray = slm.create_phase_from_array(phase_rad, max_grayscale=enc_scale)
    slm.display_data(gray, wait_time_s=0.0, memory_number=None)


def _tune_c_exposure(cam: Any, slm: Any, enc_scale: int,
                     flat_phase: np.ndarray) -> tuple[float, dict[str, Any]]:
    """对平场调曝光至峰值 800–1500、无饱和；返回 (曝光ms, 统计)。"""
    exp = float(cam.get_exposure_time_ms())
    hist: list[dict[str, Any]] = []
    for _ in range(6):
        _display_phase(slm, flat_phase, enc_scale)
        time.sleep(DWELL_S)
        frame = np.asarray(cam.get_numpy_image(n_sample=1, skip_first=False))
        st = _frame_stats(frame)
        hist.append({"exposure_ms": exp, **st})
        if st["saturated_px"] == 0 and C_PEAK_LO <= st["peak"] <= C_PEAK_HI:
            return exp, {"stats": st, "history": hist}
        if st["saturated_px"] > 0:
            exp = float(max(exp * 0.6, MIN_EXPOSURE_MS))
            exp = float(cam.reset_exposure_time(exp))
        elif st["peak"] < C_PEAK_LO:
            exp = float(min(exp * 1.5, MAX_EXPOSURE_MS))
            exp = float(cam.reset_exposure_time(exp))
        else:
            # 峰值 1500–4095 且未饱和：略降曝光
            exp = float(max(exp * 0.8, MIN_EXPOSURE_MS))
            exp = float(cam.reset_exposure_time(exp))
    return exp, {"stats": hist[-1], "history": hist, "note": "6 次未收敛"}


def run_c(out_root: Path, panel_center: tuple[float, float]) -> dict[str, Any]:
    """C 步：打开 SLM+相机，盘径扫描 2 遍，存 frames/phases + config。"""
    from ao_shaping.drivers.ccd.common import create_camera
    from ao_shaping.drivers.slm.santec import Santec
    from ao_shaping.tools.kernels.device_mutex import DeviceLock

    slm = None
    cam = None
    payload: dict[str, Any] = {
        "schema": "geom-rotation-c/1",
        "started": _iso(),
        "panel_center_px": list(panel_center),
        "radii": KNEE_RADII,
        "repeat": KNEE_REPEAT_N,
        "period": KNEE_PERIOD,
        "axis": BLAZE_AXIS,
        "frames_saved": 0,
    }
    knee_dir = out_root / "knee"
    frames_dir = knee_dir / "frames"
    phases_dir = knee_dir / "phases"
    frames_dir.mkdir(parents=True, exist_ok=True)
    phases_dir.mkdir(parents=True, exist_ok=True)

    try:
        cam = create_camera("daheng", 0, exposure_time_ms=0.1,
                            bit_depth=12, skip_sampling=False)
        cam.open()
        slm = Santec(slm_number=1, wavelength=1064, video_mode=0)
        slm.open()
        enc_scale = int(slm.encoding_max_grayscale())
        payload["enc_scale"] = enc_scale
        try:
            cam.reset_window(center=(0, 0), size=(0, 0))
        except Exception:  # noqa: BLE001
            pass
        payload["cam"] = {
            "bit_depth": getattr(cam, "bit_depth", None),
            "window": cam.get_window(),
            "exposure_range": cam.get_exposure_range(),
        }

        panel = (1200, 1920)
        flat_phase = np.zeros(panel, dtype=np.float64)
        exp_ms, tune = _tune_c_exposure(cam, slm, enc_scale, flat_phase)
        payload["exposure_ms"] = exp_ms
        payload["tune"] = tune
        logger.info("C 曝光确定: {:.4f} ms  peak={:.0f} sat={}", exp_ms,
                    tune["stats"]["peak"], tune["stats"]["saturated_px"])

        # 平场参考
        _display_phase(slm, flat_phase, enc_scale)
        time.sleep(DWELL_S)
        flat = np.asarray(cam.get_numpy_image(n_sample=1, skip_first=False))
        np.save(frames_dir / "flat_ref.npy", flat)
        payload["flat_ref"] = {"saved": True,
                               "stats": _frame_stats(flat),
                               "sha": hash(flat.tobytes()) & 0xFFFFFFFF}

        # 盘径扫描：每半径 × repeat 遍
        from ao_shaping.tools.kernels.bench_kernels import ramp_panel

        def build_disk_blaze(radius: float, center_xy: tuple[float, float],
                             period: int = KNEE_PERIOD, axis: int = BLAZE_AXIS,
                             panel_shape: tuple[int, int] = panel) -> np.ndarray:
            if radius <= 0:
                return np.zeros(panel_shape, dtype=np.float64)
            h, w = panel_shape
            yy, xx = np.mgrid[0:h, 0:w]
            disk = (xx - center_xy[0]) ** 2 + (yy - center_xy[1]) ** 2 <= float(radius) ** 2
            ramp = ramp_panel(period, axis=axis, panel_shape=panel_shape)
            return np.where(disk, ramp, 0.0)

        per_radius: list[dict[str, Any]] = []
        for p in range(1, KNEE_REPEAT_N + 1):
            for r in KNEE_RADII:
                phase = build_disk_blaze(float(r), panel_center)
                _display_phase(slm, phase, enc_scale)
                time.sleep(DWELL_S)
                frame = np.asarray(cam.get_numpy_image(n_sample=1, skip_first=False))
                np.save(frames_dir / f"r{r}_p{p}.npy", frame)
                np.save(phases_dir / f"r{r}_p{p}.npy", phase)
                st = _frame_stats(frame)
                per_radius.append({"r": r, "pass": p, "peak": st["peak"],
                                   "saturated_px": st["saturated_px"],
                                   "total_bgsub": st["total_bgsub"]})
                payload["frames_saved"] += 1
                logger.info("C r={} p={} peak={:.0f} sat={}", r, p, st["peak"],
                            st["saturated_px"])
        payload["per_radius"] = per_radius
        payload["saturated_any"] = any(x["saturated_px"] > 0 for x in per_radius)

        # config
        _write_json(knee_dir / "config.json", {
            "schema": "geom-rotation-c-config/1",
            "panel_center_px": list(panel_center),
            "period": KNEE_PERIOD,
            "axis": BLAZE_AXIS,
            "radii": KNEE_RADII,
            "repeat": KNEE_REPEAT_N,
            "exposure_ms": exp_ms,
            "full_scale": FULL_SCALE,
        })
        return payload
    finally:
        for obj, name in ((cam, "cam"), (slm, "slm")):
            if obj is not None:
                try:
                    obj.close()
                except Exception:  # noqa: BLE001
                    logger.warning("{} 关闭失败", name)


def run_c_offline(out_root: Path) -> dict[str, Any]:
    """用离线 C 口径模块计算逐帧 E1 与 r*（每遍），两遍 r* 互差门禁。"""
    off = _load_module_by_path("pupil_boundary_offline", OFFLINE_C_SCRIPT)
    KNEE_PERIOD = off.KNEE_PERIOD
    KNEE_ENERGY_R = off.KNEE_ENERGY_R
    KNEE_KNEE_FRAC = off.KNEE_KNEE_FRAC

    frames_dir = (out_root / "knee") / "frames"
    flat = np.load(frames_dir / "flat_ref.npy")
    zero_cx, zero_cy = off._self_center(flat)

    frames = sorted(frames_dir.glob("r*_p*.npy"))
    per_pass: dict[int, list[dict[str, Any]]] = {1: [], 2: []}
    for f in frames:
        m = re.match(r"r(\d+)_p(\d+)\.npy", f.name)
        if not m:
            continue
        r, p = int(m.group(1)), int(m.group(2))
        img = np.load(f)
        bg, noise = off._bg_noise(img)
        loc = off._locate_plus1(img, zero_cy, zero_cx, KNEE_PERIOD)
        cx, cy = loc["plus1_center_cam"]
        e1 = off._disk_energy(img, cy, cx, KNEE_ENERGY_R, bg)
        per_pass.setdefault(p, []).append({
            "r": r, "pass": p, "E1": e1,
            "plus1_xy": [cx, cy],
            "locatable": loc["locatable"], "snr": loc["radial_snr"],
        })

    # 每遍：r* = 首个 E1 ≥ 0.95 × 最终 E1 的盘径
    rstar: dict[int, float] = {}
    for p, rows in per_pass.items():
        rows.sort(key=lambda x: x["r"])
        final_e1 = max(r["E1"] for r in rows)
        star = next((r["r"] for r in rows
                     if r["E1"] >= KNEE_KNEE_FRAC * final_e1), None)
        rstar[p] = float(star) if star is not None else float("nan")

    diff = abs(rstar.get(1, float("nan")) - rstar.get(2, float("nan")))
    gate_ok = (not np.isnan(diff)) and diff <= C_RSTAR_DIFF_PX
    return {
        "zero_center_cam": [zero_cx, zero_cy],
        "per_pass": {str(p): rows for p, rows in per_pass.items()},
        "rstar": rstar,
        "rstar_diff_px": float(diff),
        "gate_ok": bool(gate_ok),
    }


# --------------------------------------------------------------------------- #
# 主流程（--live）
# --------------------------------------------------------------------------- #
def _run_c_lane(out_root: Path, from_dir: Path,
                center: tuple[float, float]) -> int:
    """C 步续跑（start="c"）：复用 A 证据，用显式光束中心跑盘径扫描。

    2026-12-14 B 门禁硬失败（两轴半径互差 48.1% > 10%）后用户裁定：B 记为
    insufficient（椭圆足迹超门禁，判据不放宽），改用 B 半径步光斑中心
    ``center`` 单独续跑 C（+1 瓣 E1 饱和盘径 r*）。父进程仅持锁编排，不加载
    设备驱动（D0/C 子进程隔离，规避 12-12 原生崩溃）。
    """
    a = _reuse_a(from_dir)
    a_ok, a_reasons = a["gate_ok"], a["gate_reasons"]
    logger.info("A 证据复用自 {}：{}", from_dir, "通过" if a_ok else "未通过")
    manifest: dict[str, Any] = {
        "schema": "geom-rotation-live/1",
        "started": _iso(),
        "git_head": _git_head(),
        "argv": sys.argv[1:],
        "steps": {
            "a_reused_from": str(from_dir),
            "a_reused": a,
            "b": {"skipped": True, "gate_ok": False,
                  "reasons": ["B 门禁硬失败（两轴半径互差 48.1%>10%），"
                              "用户裁定 C 续跑"]},
        },
    }
    # 保留 D0/A/B 证据清单，不被 C 车道清单覆盖
    prior = out_root / "manifest.json"
    if prior.exists():
        archived = out_root / "manifest_live_d0ab.json"
        prior.replace(archived)
        manifest["prior_manifest"] = str(archived)
    time.sleep(SLM_OPEN_CLOSE_GAP_S)
    script = str(Path(__file__).resolve())
    cmd = [sys.executable, script, "--step", "c",
           "--out", str(out_root),
           "--center-x", str(center[0]),
           "--center-y", str(center[1])]
    code, text = _run_probe(out_root / "c_probe.log", cmd)
    c_path = out_root / "c_payload.json"
    c_payload = (json.loads(c_path.read_text(encoding="utf-8"))
                 if c_path.exists() else
                 {"error": "c_payload.json 缺失", "exit_code": code})
    c_payload["exit_code"] = code
    manifest["steps"]["c"] = c_payload
    if c_payload.get("saturated_any"):
        manifest["steps"]["c_warning"] = "C 组存在饱和帧"
        logger.warning("C 组存在饱和帧，报告将标注")
    c_off = run_c_offline(out_root)
    manifest["steps"]["c_offline"] = c_off
    c_ok = c_off["gate_ok"]
    manifest["steps"]["c_gate"] = {"ok": c_ok,
                                   "rstar_diff_px": c_off["rstar_diff_px"]}
    manifest["verdict"] = "PASS" if (a_ok and c_ok) else (
        "C_FAILED" if not c_ok else "PARTIAL")
    _write_json(out_root / "manifest.json", manifest)
    logger.info("verdict={}  rstar={} diff={:.1f}", manifest["verdict"],
                c_off.get("rstar"), c_off.get("rstar_diff_px"))
    return 0 if c_ok else 1


def run_live(out_root: Path, start: str = "a", from_dir: Path = REUSE_DIR,
             center: tuple[float, float] | None = None) -> int:
    from ao_shaping.tools.kernels.device_mutex import DeviceLock

    out_root.mkdir(parents=True, exist_ok=True)
    logger.add(out_root / "run.log", level="INFO", enqueue=False)
    manifest: dict[str, Any] = {
        "schema": "geom-rotation-live/1",
        "started": _iso(),
        "git_head": _git_head(),
        "argv": sys.argv[1:],
        "steps": {},
    }

    lock = DeviceLock.get_or_acquire(label="bench", timeout=30.0)
    held = lock.is_held_by_me
    if callable(held):
        held = held()
    manifest["bench_lock"] = {
        "path": str(lock.path), "held": bool(held),
        "holder": lock.holder().describe() if lock.holder() is not None else None,
    }
    if not held:
        logger.error("bench.lock 未取得, holder={}", lock.holder())
        _write_json(out_root / "manifest.json", manifest)
        return 3
    logger.info("bench.lock 已取得")

    try:
        if start == "c":
            # C 步续跑：复用 A 证据 + 显式光束中心，跳过 D0/B（见 _run_c_lane）
            if center is None:
                logger.error("start=c 缺中心，需 --center-x/--center-y")
                return 3
            return _run_c_lane(out_root, from_dir, center)
        if start == "b":
            # A 证据复用：窗口③ 12-12 复跑 A 已通过，不重测、不覆盖历史
            a = _reuse_a(from_dir)
            manifest["steps"]["a_reused_from"] = str(from_dir)
            manifest["steps"]["a_reused"] = a
            a_ok, a_reasons = a["gate_ok"], a["gate_reasons"]
            logger.info("A 证据复用自 {}：{}", from_dir,
                        "通过" if a_ok else "未通过")
        else:
            # D0 —— 子进程，父进程不加载相机驱动
            script = str(Path(__file__).resolve())
            cmd = [sys.executable, script, "--step", "d0", "--out", str(out_root)]
            code, text = _run_probe(out_root / "d0_probe.log", cmd)
            d0_path = out_root / "d0_devices.json"
            if d0_path.exists():
                d0 = json.loads(d0_path.read_text(encoding="utf-8"))
            else:
                d0 = {"error": "d0_devices.json 缺失", "exit_code": code}
            d0["exit_code"] = code
            manifest["steps"]["d0"] = d0
            logger.info("D0 子进程 exit={} bit_depth={} window={} exp_range={}",
                        code,
                        d0.get("cam", {}).get("bit_depth"),
                        d0.get("cam", {}).get("window_after_reset"),
                        d0.get("cam", {}).get("exposure_range"))
            
            # A —— tilt_probe x / y（工具间 SLM 开合间隔）
            a: dict[str, Any] = {}
            for axis in ("x", "y"):
                cmd = [sys.executable, "-m", "ao_shaping.tools.slm.panel.tilt_probe",
                       "--exposure-ms", str(TILT_EXPOSURE_MS),
                       "--periods", TILT_PERIODS, "--axis", axis]
                code, text = _run_probe(out_root / f"probe_a_tilt_{axis}.log", cmd)
                parsed = _parse_tilt(text, axis)
                parsed["exit_code"] = code
                a[axis] = parsed
                manifest["steps"][f"a_tilt_{axis}"] = parsed
                if code != 0:
                    logger.error("tilt_probe({}) 退出码 {} —— 停止", axis, code)
                    manifest["verdict"] = "A_FAILED"
                    manifest["failure"] = f"tilt_probe {axis} exit={code}"
                    _write_json(out_root / "manifest.json", manifest)
                    return 1
                logger.info("A axis-{} ratio={} kx={} ky={}", axis, parsed.get("ratio"),
                            parsed.get("kx"), parsed.get("ky"))
                if axis == "x":
                    time.sleep(SLM_OPEN_CLOSE_GAP_S)
            a_ok, a_reasons = _gate_a(a["x"], a["y"])
        manifest["steps"]["a_gate"] = {"ok": a_ok, "reasons": a_reasons}
        if not a_ok:
            manifest["verdict"] = "A_FAILED"
            manifest["failure"] = a_reasons
            _write_json(out_root / "manifest.json", manifest)
            logger.error("A 门禁失败: {}", a_reasons)
            return 1

        # B —— panel_locate（中心）
        time.sleep(SLM_OPEN_CLOSE_GAP_S)
        locate_cmd = [sys.executable, "-m", "ao_shaping.tools.slm.panel.panel_locate",
                      "--exposure-ms", "auto",
                      "--debug-dir", str(out_root / "panel_locate")]
        code, text = _run_probe(out_root / "probe_b_panel_locate.log", locate_cmd)
        b_center = _parse_panel_locate(out_root, text, out_root / "probe_b_panel_locate.log")
        b_center["exit_code"] = code
        manifest["steps"]["b_center"] = b_center
        if code != 0 or b_center.get("center_x") is None:
            manifest["verdict"] = "B_FAILED"
            manifest["failure"] = f"panel_locate exit={code} center={b_center.get('center_x')}"
            _write_json(out_root / "manifest.json", manifest)
            logger.error("B 中心失败 exit={} center={}", code, b_center.get("center_x"))
            return 1
        logger.info("B 中心 = ({:.1f}, {:.1f}) dE/E={}", b_center["center_x"],
                    b_center["center_y"], b_center.get("dE_E"))

        # B —— measure_illumination_pupil（半径）
        time.sleep(SLM_OPEN_CLOSE_GAP_S)
        radius_cmd = [sys.executable,
                      "scripts/slm/measure_illumination_pupil_20261202.py",
                      "--out", str(out_root / "pupil_size")]
        code, text = _run_probe(out_root / "probe_b_radius.log", radius_cmd)
        b_radius = _parse_pupil_size(out_root)
        b_radius["exit_code"] = code
        manifest["steps"]["b_radius"] = b_radius
        b_ok, b_reasons = _gate_b(b_center, b_radius)
        manifest["steps"]["b_gate"] = {"ok": b_ok, "reasons": b_reasons}
        if code != 0 or not b_ok:
            manifest["verdict"] = "B_FAILED"
            manifest["failure"] = b_reasons or [f"pupil_size exit={code}"]
            _write_json(out_root / "manifest.json", manifest)
            logger.error("B 门禁失败: {}", b_reasons)
            return 1
        logger.info("B 半径 x={} y={}", b_radius.get("radius_x"), b_radius.get("radius_y"))

        # C —— 盘径扫描（自采）
        time.sleep(SLM_OPEN_CLOSE_GAP_S)
        panel_center = (b_center["center_x"], b_center["center_y"])
        # C —— 子进程，父进程不加载 SLM/相机驱动
        script = str(Path(__file__).resolve())
        cmd = [sys.executable, script, "--step", "c",
               "--out", str(out_root),
               "--center-x", str(panel_center[0]),
               "--center-y", str(panel_center[1])]
        code, text = _run_probe(out_root / "c_probe.log", cmd)
        c_path = out_root / "c_payload.json"
        if c_path.exists():
            c_payload = json.loads(c_path.read_text(encoding="utf-8"))
        else:
            c_payload = {"error": "c_payload.json 缺失", "exit_code": code}
        c_payload["exit_code"] = code
        manifest["steps"]["c"] = c_payload
        if c_payload.get("saturated_any"):
            manifest["steps"]["c_warning"] = "C 组存在饱和帧"
            logger.warning("C 组存在饱和帧，报告将标注")

        # C 离线 r*
        c_off = run_c_offline(out_root)
        manifest["steps"]["c_offline"] = c_off
        c_ok = c_off["gate_ok"]
        manifest["steps"]["c_gate"] = {"ok": c_ok,
                                       "rstar_diff_px": c_off["rstar_diff_px"]}

        manifest["verdict"] = (
            "PASS" if (a_ok and b_ok and c_ok) else
            "C_FAILED" if not c_ok else "PARTIAL"
        )
        _write_json(out_root / "manifest.json", manifest)
        logger.info("verdict={}  rstar={} diff={:.1f}", manifest["verdict"],
                    c_off.get("rstar"), c_off.get("rstar_diff_px"))
        return 0 if c_ok else 1
    finally:
        _write_json(out_root / "device_release.json", {
            "schema": "device-release/1",
            "released": _iso(),
            "slm": False, "cam": False, "laser": False,
            "note": "本窗口由驱动脚本持锁，工具各自开关设备；锁已释放",
        })
        try:
            lock.release()
        except Exception as exc:  # noqa: BLE001
            logger.warning("锁释放异常: {}", exc)
        logger.info("bench.lock 已释放")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--plan", action="store_true", help="计划校验（不取锁/不开设备）")
    ap.add_argument("--live", action="store_true", help="实采 A→B→C")
    ap.add_argument("--from-b", action="store_true",
                    help="跳过 D0/A，从 B 续采（A 证据复用 --from-dir 日志）")
    ap.add_argument("--from-c", action="store_true",
                    help="跳过 D0/A/B，用 --center-x/--center-y 显式光束中心续跑 C")
    ap.add_argument("--from-dir", default=str(REUSE_DIR),
                    help="A 证据复用目录（默认 data/capture/pupil_geom_rotation_20261211）")
    ap.add_argument("--out", default=str(OUT_ROOT), help="数据根目录")
    ap.add_argument("--step", choices=["d0", "c"],
                    help="只运行单个步骤（子进程模式，父进程不加载设备驱动）")
    ap.add_argument("--center-x", type=float, default=0.0,
                    help="C 步面板中心 X（--step c / --from-c 用）")
    ap.add_argument("--center-y", type=float, default=0.0,
                    help="C 步面板中心 Y（--step c / --from-c 用）")
    args = ap.parse_args()

    if args.step == "d0":
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        d0 = _d0_dump(out)
        _write_json(out / "d0_devices.json", d0)
        return 0 if "error" not in d0 else 1

    if args.step == "c":
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        c_payload = run_c(out, (args.center_x, args.center_y))
        _write_json(out / "c_payload.json", c_payload)
        return 0

    if args.plan:
        return run_plan()
    if args.from_c:
        return run_live(Path(args.out), start="c",
                        from_dir=Path(args.from_dir),
                        center=(args.center_x, args.center_y))
    start = "b" if args.from_b else "a"
    if args.live:
        return run_live(Path(args.out), start=start,
                        from_dir=Path(args.from_dir))
    ap.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
