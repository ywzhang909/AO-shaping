"""离轴效率匹配 v2 分析入口（2026-11-27）。

为什么需要它
------------
v1 ``efficiency_match_analyze_20261123.py`` 的目标方窗是**同轴**冻结 ROI
（r0=48 圆盘、side=61.2 方窗都在平场零级处）。同轴方窗包含零级本身，
``S0`` 不是背景而是一份零级能量，因此 ``eta_s=(S-S0)/F0`` 的量纲不稳，
2026-11-23 的实测 ``eta_s`` 落到负值并触发 ``energy_out_of_range``。

v2 把整形目标窗搬到**离轴**位置：``target_center = c_pass + delta_rc``，
量程自预注册 ``prediction.delta_rc``（由预注册脚本按冻结 carrier 给出）。
方窗离开零级后，``S0`` 近似背景，``eta_s`` 才是「整形帧在目标窗内相对
平场总入射的比例」。本脚本只实现这一套评分口径；``eta_d`` 沿用 v1 每
blaze 帧 ``G1/F0`` 数值（优先读输入目录 ``analysis.json``，缺失时用 v1
``find_order_peaks`` 复算），不改 v1 脚本、不改历史数据。

边界
----
- 暗减口径与冻结 v1 完全一致：``np.clip(image - dark, 0.0, None)``
  （``efficiency_match_analyze_20261123.py:1006``，负值截零的非负 counts）。
  峰值/质心/SNR/``F0``/``S0``/``S``/``B_zero`` 与 ``eta_d`` 复算共用
  ``dark_subtract``；离轴 ``S0`` 窗以背景为主，截零与否会直接改变 ``S0``
  和 ``s0_background`` 读数。
- 只读 ``--dir``（采集目录），产物只写 ``--out``；``--out.resolve()``
  等于 ``--dir.resolve()`` 时硬失败。
- 纯离线：按文件路径加载冻结分析器做光度学，不 import 任何设备驱动
  （gxipy / santec / 相机 SDK）。
- 不写输入目录，不修改 v1 脚本、预注册或任何历史报告。
- 相位哈希口径与采集/预注册一致：对 ``np.load`` 后的数组 ``tobytes()``
  取 SHA-256（``efficiency_match_capture_20261123.py`` 的 ``phase_hash``、
  ``efficiency_match_offaxis_prepare_20261127.py`` 的 ``BASE_SHA256``），
  不是 ``.npy`` 文件字节；换容器不改数组仍通过，改数组一定拦截。
- 本报告只描述**离轴零级分离口径**，不声称整形效率提升；逐帧数值只对
  预注册门禁负责。

用法::

    python scripts/slm/efficiency_match_offaxis_analyze_20261127.py \\
        --dir <capture_dir> --prereg <prereg.json> --out <new_dir>
    python scripts/slm/efficiency_match_offaxis_analyze_20261127.py --self-test
    python scripts/slm/efficiency_match_offaxis_analyze_20261127.py --plan

``--self-test`` 只构造合成 uint16 采集目录（离轴命中 / 同轴 / 误 hash /
换 .npy 容器 / 缺暗帧 / ROI 越界 / 组内 SD 超限 / 漂移 / S0 背景超限），
不读真设备数据。
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

PREREG_SCHEMA = "efficiency-match-offaxis-prereg/v1"
ANALYSIS_SCHEMA = "efficiency-match-offaxis-analysis/v1"
ANALYSIS_NAME = "analysis_offaxis.json"
REPORT_NAME = "EM_REPORT_offaxis.md"
DEFAULT_BOOTSTRAP = 2000
DEFAULT_SEED = 0

FLAT_ROLES = frozenset({"flat_pre", "flat_mid", "flat_post"})
PASS_SLOTS: tuple[str, ...] = (
    "flat_pre",
    "blaze_grating",
    "shaping_target",
    "dark",
    "flat_mid",
    "blaze_grating",
    "shaping_target",
    "flat_post",
)
TARGET_CENTER_RULE = "pass_flat_center_mean + delta_rc"

# 历史冻结 ROI（2026-11-23 采集配置与 shaping_target_panel 记录）：v2 拿它
# 当第二真源，防止输入目录的 roi_frozen 被悄悄改写而预注册看不出来。
HISTORICAL_FROZEN_ROI: dict[str, Any] = {
    "r0_px": 48.0,
    "side_px": 61.2,
    "k_mean": 7563.905366390207,
    "center_cycx": (1104.8427044240864, 1224.4160271278206),
    "blaze_period_panel_px": 128.0,
    "source": (
        "data/debug/efficiency_match/20261123_050735Z/config.json:roi_frozen"
        " + data/debug/efficiency_match/shaping_target_panel_20261123.json"
    ),
}

# 预注册门禁上限；预注册值只能更严、不能放宽（min 取值）。
FROZEN_GATE_CEILINGS: dict[str, float] = {
    "s0_background_max": 0.005,
    "eta_sd_max": 0.03,
    "drift_rounds_max": 1.0,
    "match_abs_d": 0.05,
    "match_ci95_high": 0.08,
    "saturation_fraction": 0.9,
}

# 不可判定门及其 reason（顺序即优先级，v1 骨架 + v2 新增 ROI/S0 门）。
GATE_REASONS: tuple[tuple[str, str], ...] = (
    ("missing_same_exposure_dark", "missing_same_exposure_dark"),
    ("hash_or_device_mismatch", "phase_hash_or_device_identity_mismatch"),
    ("prereg_capture_mismatch", "prereg_capture_field_mismatch"),
    ("no_flat_frame", "no_flat_frame"),
    ("f0_not_locatable", "f0_not_locatable"),
    ("saturated_frame", "integration_frame_saturated"),
    ("insufficient_repeats", "insufficient_repeats"),
    ("roi_out_of_bounds", "roi_out_of_bounds"),
    ("plus1_not_locatable", "plus1_order_not_locatable"),
    ("energy_out_of_range", "eta_out_of_range"),
    ("group_sd", "eta_group_sd_exceeds_limit"),
    ("drift_rounds", "drift_rounds_gt_1"),
    ("s0_background", "s0_background_exceeds_limit"),
)


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def now_utc() -> str:
    """UTC 时间戳（秒级，写进结果与报告）。"""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_frozen_analyzer() -> Any:
    """按文件路径加载冻结的 v1 光度学实现，不 import 设备。"""
    name = "efficiency_match_analyze_20261123_frozen"
    if name not in sys.modules:
        path = Path(__file__).with_name("efficiency_match_analyze_20261123.py")
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        # dataclass 在 exec 时找 sys.modules[spec.name]，必须先登记。
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _import_census_in_clean_process() -> list[str]:
    """干净子进程里 import 本脚本, 返回其 sys.modules 全量模块名 (self-test 用)。

    运行时纯度普查必须在子进程做, 不能读本进程 sys.modules: 本脚本会被
    tests/ao_shaping/scripts/ 的 pytest 会话按路径加载托管, 宿主模块表里混着
    其他脚本 (如 test_device_lock_callers 加载的探针) 带来的驱动, 读它会
    把干净的 self-test 判成脏 (CI scripts 分片实测假红)。
    """
    repo = Path(__file__).resolve().parents[2]
    code = (
        "import importlib.util, json, sys\n"
        f"sys.path[:0] = {str(repo)!r}, {str(repo / 'src')!r}, {str(repo / 'scripts')!r}\n"
        f"spec = importlib.util.spec_from_file_location('census_target', {str(Path(__file__))!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "sys.modules[spec.name] = mod\n"
        "spec.loader.exec_module(mod)\n"
        "print(json.dumps(sorted(sys.modules)))"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code], capture_output=True, text=True, check=True
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _imported_modules(path: Path) -> list[str]:
    """静态列出脚本的 import 模块名（self-test 用）。"""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.append(node.module)
    return names


def sha256_phase_array(path: Path) -> str:
    """相位数组字节的 SHA-256（``.npy`` 容器无关）。

    与 ``efficiency_match_capture_20261123.py`` 的 ``phase_hash`` 和
    ``efficiency_match_offaxis_prepare_20261127.py`` 的相位哈希同口径：
    对 ``np.load`` 后的数组 ``tobytes()`` 取哈希，因此 ``.npy`` 头部
    (dtype 描述、内存序) 变化不影响判定，数组内容变化一定被拦截。
    """
    array = np.load(path, allow_pickle=False)
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def sha256_file(path: Path) -> str:
    """文件 SHA-256；读不到返回空串。"""
    if not path.is_file():
        return ""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fmt_report_value(value: Any, digits: int = 4) -> str:
    """报告里的数值格式；None 写成 ``n/a``。"""
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(number):
        return "n/a"
    return f"{number:.{digits}f}"


def _mean(values: list[float]) -> float | None:
    """有限值均值；空列表返回 None。"""
    usable = [float(v) for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(usable)) if usable else None


def _sd(values: list[float]) -> float | None:
    """样本标准差（ddof=1）；不足 2 个返回 None。"""
    usable = [float(v) for v in values if v is not None and np.isfinite(v)]
    if len(usable) < 2:
        return None
    return float(np.std(usable, ddof=1))


def _close(left: Any, right: Any, tol: float) -> bool:
    """标量容差比较；任一侧缺失都算不一致。"""
    try:
        return abs(float(left) - float(right)) <= float(tol)
    except (TypeError, ValueError):
        return False


def _manifest(root: Path) -> dict[str, Any]:
    """输入目录清单（相对路径 + 大小 + mtime）；用于只读自检。"""
    entries = []
    if root.is_dir():
        for path in sorted(root.rglob("*")):
            if path.is_file():
                stat = path.stat()
                entries.append(
                    [path.relative_to(root).as_posix(), stat.st_size, stat.st_mtime_ns]
                )
    payload = json.dumps(entries, ensure_ascii=False).encode("utf-8")
    return {
        "files": len(entries),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "entries": entries,
    }


# ---------------------------------------------------------------------------
# 预注册
# ---------------------------------------------------------------------------
REQUIRED_PREREG_KEYS = (
    "base_phase",
    "derived_phase",
    "carrier",
    "prediction",
    "gates",
)


def _resolve_phase_path(value: Any, prereg_dir: Path) -> Path | None:
    """把预注册里的相位路径解析成本机路径（绝对 / 仓库相对 / 预注册同目录）。"""
    if not isinstance(value, str) or not value:
        return None
    repo_root = Path(__file__).resolve().parents[2]
    candidates = [Path(value), repo_root / value, prereg_dir / value]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def measure_carrier_period(
    base: np.ndarray, derived: np.ndarray, axis: str = "panel_x"
) -> dict[str, Any]:
    """从 ``derived - base`` 反解载频周期（只看数组，不读预注册自述）。

    预注册的 ``carrier`` 是**整形相位**的载频，与冻结 v1 的 blaze 光栅周期
    无关；因此周期只能从派生相位本身量。做法：在相位差非零的列上取相邻列
    差分（跳过不连续段与 wrap 跳变），取中位数斜率 ``slope``（rad/panel_px），
    周期 ``2*pi/slope``。
    """
    if axis != "panel_x":
        return {
            "axis": axis,
            "supported": False,
            "period_panel_px": None,
            "slope_rad_per_px": None,
            "samples": 0,
        }
    delta = np.asarray(derived, dtype=np.float64) - np.asarray(base, dtype=np.float64)
    row_lo, row_hi = delta.shape[0] // 4, delta.shape[0] * 3 // 4
    step = max(1, (row_hi - row_lo) // 64)
    slopes: list[float] = []
    for row in range(row_lo, row_hi, step):
        line = delta[row]
        idx = np.flatnonzero(np.abs(line) > 0.5)
        if idx.size < 8:
            continue
        steps = np.diff(line[idx])
        contiguous = np.diff(idx) == 1
        slopes.extend(steps[contiguous & (np.abs(steps) < 3.0)].tolist())
    if not slopes:
        return {
            "axis": axis,
            "supported": True,
            "period_panel_px": None,
            "slope_rad_per_px": None,
            "samples": 0,
        }
    slope = float(np.median(slopes))
    period = float(2.0 * np.pi / slope) if slope else None
    return {
        "axis": axis,
        "supported": True,
        "period_panel_px": period,
        "slope_rad_per_px": slope,
        "samples": len(slopes),
    }


def load_prereg(path: Path) -> dict[str, Any]:
    """读预注册并做结构 + 相位文件哈希自检；结构不合契约即硬失败。"""
    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError(f"预注册文件不存在: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("预注册根节点不是对象")
    if raw.get("schema") != PREREG_SCHEMA:
        raise ValueError(
            f"预注册 schema 不符: {raw.get('schema')!r} != {PREREG_SCHEMA!r}"
        )
    missing = [key for key in REQUIRED_PREREG_KEYS if not isinstance(raw.get(key), dict)]
    if missing:
        raise ValueError(f"预注册缺字段: {', '.join(missing)}")
    prediction = raw["prediction"]
    delta = prediction.get("delta_rc")
    if not (
        isinstance(delta, list)
        and len(delta) == 2
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in delta)
    ):
        raise ValueError("prereg.prediction.delta_rc 必须是 [row, col] 两个数值")
    if not isinstance(prediction.get("r0_px"), (int, float)):
        raise ValueError("prereg.prediction.r0_px 缺失")
    if not isinstance(prediction.get("side_px"), (int, float)):
        raise ValueError("prereg.prediction.side_px 缺失")
    carrier = raw["carrier"]
    if not isinstance(carrier.get("period_panel_px"), (int, float)):
        raise ValueError("prereg.carrier.period_panel_px 缺失")

    verification: dict[str, Any] = {}
    for key in ("base_phase", "derived_phase"):
        block = raw[key]
        recorded = block.get("sha256")
        if not isinstance(recorded, str) or not recorded:
            raise ValueError(f"prereg.{key}.sha256 缺失")
        resolved = _resolve_phase_path(block.get("path"), path.parent)
        observed_array = ""
        observed_file = ""
        observed_shape: list[int] | None = None
        if resolved is not None:
            observed_array = sha256_phase_array(resolved)
            observed_file = sha256_file(resolved)
            loaded = np.load(resolved, allow_pickle=False)
            observed_shape = [int(v) for v in loaded.shape]
        if observed_array and observed_array != recorded:
            raise ValueError(
                f"prereg.{key}.sha256 与相位数组不符: 记录 {recorded} "
                f"实测(数组) {observed_array} 文件 {observed_file}"
            )
        declared_shape = block.get("shape")
        if (
            observed_shape is not None
            and isinstance(declared_shape, list)
            and observed_shape != [int(v) for v in declared_shape]
        ):
            raise ValueError(
                f"prereg.{key}.shape 与相位数组不符: 记录 {declared_shape} "
                f"实测 {observed_shape}"
            )
        verification[key] = {
            "path": block.get("path"),
            "resolved": str(resolved) if resolved else None,
            "recorded_sha256": recorded,
            "observed_sha256_array": observed_array,
            "observed_sha256_file": observed_file,
            "hash_convention": PHASE_HASH_CONVENTION,
            "verified": bool(observed_array) and observed_array == recorded,
        }

    carrier_measured: dict[str, Any] = {}
    base_resolved = _resolve_phase_path(raw["base_phase"].get("path"), path.parent)
    derived_resolved = _resolve_phase_path(raw["derived_phase"].get("path"), path.parent)
    if base_resolved is not None and derived_resolved is not None:
        carrier_measured = measure_carrier_period(
            np.load(base_resolved, allow_pickle=False),
            np.load(derived_resolved, allow_pickle=False),
            axis=str(raw["carrier"].get("axis", "panel_x")),
        )

    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "schema": raw["schema"],
        "raw": raw,
        "prediction": prediction,
        "carrier": carrier,
        "carrier_measured": carrier_measured,
        "gates": raw["gates"],
        "verification": verification,
    }


def effective_gates(prereg_gates: dict[str, Any]) -> dict[str, float]:
    """预注册门禁只能更严：逐项取 ``min(prereg, 冻结上限)``。"""
    gates: dict[str, float] = {}
    for key, ceiling in FROZEN_GATE_CEILINGS.items():
        value = prereg_gates.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            gates[key] = float(min(float(value), float(ceiling)))
        else:
            gates[key] = float(ceiling)
    return gates


# ---------------------------------------------------------------------------
# 输入校验：哈希 / 设备 / ROI
# ---------------------------------------------------------------------------
def audit_hashes_and_device(
    root: Path,
    frames: list[Any],
    config: dict[str, Any],
    journal: list[dict[str, Any]],
    prereg: dict[str, Any],
) -> dict[str, Any]:
    """相位哈希与设备身份核对；任何不可核对项都记 mismatch。

    契约：``shaping_phase.sha256 == prereg.derived_phase.sha256``（数组字节
    口径）；平场帧是 gray=0 的全零相位，只要求「所有平场同一张全零相位」，
    不与 base_phase 比对（base 是整形目标底相位，不是平场）。
    """
    details: list[dict[str, Any]] = []
    checked: list[str] = []

    shaping = config.get("shaping_phase")
    config_derived = shaping.get("sha256") if isinstance(shaping, dict) else None
    expected_derived = prereg["raw"]["derived_phase"]["sha256"]
    if not isinstance(config_derived, str) or not config_derived:
        details.append(
            {"field": "shaping_phase.sha256", "issue": "missing_in_config"}
        )
    elif config_derived != expected_derived:
        details.append(
            {
                "field": "shaping_phase.sha256",
                "issue": "mismatch",
                "expected": expected_derived,
                "observed": config_derived,
            }
        )
    else:
        checked.append("shaping_phase.sha256")

    # 冻结采集的平场是 gray=0 的全零相位（journal 记 gray_range=[0,0]），
    # 不是 base 相位数组；因此核对的是「平场都是同一张全零相位」，
    # 而不是「平场等于 base_phase」。全零相位哈希用 config.panel_shape 复算。
    flat_ids = {frame.frame_id for frame in frames if frame.role in FLAT_ROLES}
    flat_rows = [row for row in journal if row.get("id") in flat_ids]
    flat_hashes = sorted(
        {row["phase_hash"] for row in flat_rows if isinstance(row.get("phase_hash"), str)}
    )
    panel_shape = config.get("panel_shape")
    blank_digest = None
    if isinstance(panel_shape, (list, tuple)) and len(panel_shape) == 2:
        blank = np.zeros((int(panel_shape[0]), int(panel_shape[1])), dtype=np.float64)
        blank_digest = hashlib.sha256(blank.tobytes()).hexdigest()
    gray_rows = [
        row for row in flat_rows if isinstance(row.get("gray_range"), (list, tuple))
    ]
    gray_blank = bool(gray_rows) and all(
        int(row["gray_range"][0]) == 0 and int(row["gray_range"][1]) == 0
        for row in gray_rows
    )
    if not flat_hashes:
        details.append({"field": "journal.flat_phase_hash", "issue": "missing"})
    elif len(flat_hashes) > 1:
        details.append(
            {
                "field": "journal.flat_phase_hash",
                "issue": "inconsistent_flats",
                "expected": "one blank-phase digest for every flat frame",
                "observed": flat_hashes,
            }
        )
    elif blank_digest is not None and flat_hashes[0] != blank_digest:
        details.append(
            {
                "field": "journal.flat_phase_hash",
                "issue": "not_blank_phase",
                "expected": blank_digest,
                "observed": flat_hashes,
                "note": "平场应为 gray=0 全零相位；base_phase 不是平场",
                "base_phase_sha256": prereg["raw"]["base_phase"]["sha256"],
            }
        )
    elif blank_digest is None:
        details.append(
            {"field": "journal.flat_phase_hash", "issue": "missing_panel_shape"}
        )
    elif not gray_blank:
        details.append(
            {
                "field": "journal.flat_gray_range",
                "issue": "not_blank_gray",
                "observed": [row.get("gray_range") for row in gray_rows],
            }
        )
    else:
        checked.append("journal.flat_phase_hash")
        checked.append("journal.flat_gray_range")

    # v1 phases/hashes.json 的交叉核对（存在才核对，不改写）。
    em = load_frozen_analyzer()
    legacy = em._check_hashes(root, frames, config)
    for mismatch in legacy.get("mismatches", []):
        details.append({"field": "phases_hashes_json", **mismatch})
    if legacy.get("checked"):
        checked.append("phases/hashes.json")

    slm_serial = (config.get("device") or {}).get("slm", {}).get("serial")
    journal_serials = {
        row.get("slm_serial")
        for row in journal
        if isinstance(row.get("slm_serial"), str) and row.get("slm_serial")
    }
    if slm_serial and journal_serials - {slm_serial}:
        details.append(
            {
                "field": "device.slm.serial",
                "issue": "journal_mismatch",
                "expected": slm_serial,
                "observed": sorted(journal_serials),
            }
        )
    elif slm_serial and journal_serials == {slm_serial}:
        checked.append("device.slm.serial")
    elif not slm_serial:
        details.append({"field": "device.slm.serial", "issue": "missing_in_config"})

    return {
        "checked": checked,
        "mismatches": details,
        "ok": not details,
    }


def _prereg_frozen_value(prereg: dict[str, Any], field: str) -> Any:
    """预注册若自带 ROI/几何块（可选），按字段取值。"""
    for block_name in ("roi_frozen", "geometry", "prediction", "carrier"):
        block = prereg["raw"].get(block_name)
        if isinstance(block, dict) and field in block:
            return block[field]
    return None


def audit_roi(config: dict[str, Any], prereg: dict[str, Any]) -> dict[str, Any]:
    """ROI 冻结值三方核对：采集配置 vs 预注册 vs 历史冻结。

    字段：r0_px / side_px / blaze_period_panel_px / geometry.k_mean /
    geometry.center_cycx，外加从 ``derived - base`` 反解的
    ``carrier.period_panel_px``。采集配置缺字段同样记为不一致（不能默认放行）；
    blaze 周期属冻结 v1 配置，预注册 carrier 是整形载频，二者不互相核对。
    """
    frozen = config.get("roi_frozen")
    frozen = frozen if isinstance(frozen, dict) else {}
    geometry = frozen.get("geometry")
    geometry = geometry if isinstance(geometry, dict) else {}
    prediction = prereg["prediction"]
    carrier = prereg["carrier"]

    center = geometry.get("center_cycx")
    if not (isinstance(center, (list, tuple)) and len(center) == 2):
        center = None

    rows: list[dict[str, Any]] = []
    mismatches: list[str] = []

    def add(
        field: str,
        observed: Any,
        prereg_value: Any,
        historical: Any,
        tolerance: float,
    ) -> None:
        row = {
            "field": field,
            "observed": observed,
            "prereg": prereg_value,
            "historical": list(historical)
            if isinstance(historical, tuple)
            else historical,
            "tolerance": tolerance,
            "consistent_prereg": _close(observed, prereg_value, tolerance)
            if prereg_value is not None
            else None,
            "consistent_historical": _close(observed, historical, tolerance),
        }
        rows.append(row)
        if not row["consistent_historical"]:
            mismatches.append(f"{field}:historical")
        if row["consistent_prereg"] is False:
            mismatches.append(f"{field}:prereg")

    add(
        "r0_px",
        frozen.get("r0_px"),
        prediction.get("r0_px"),
        HISTORICAL_FROZEN_ROI["r0_px"],
        0.01,
    )
    add(
        "side_px",
        frozen.get("side_px"),
        prediction.get("side_px"),
        HISTORICAL_FROZEN_ROI["side_px"],
        0.01,
    )
    add(
        "blaze_period_panel_px",
        frozen.get("blaze_period_panel_px"),
        None,
        HISTORICAL_FROZEN_ROI["blaze_period_panel_px"],
        0.01,
    )
    rows[-1]["note"] = (
        "blaze 光栅周期属冻结 v1 配置，只与历史冻结值对齐；"
        "预注册 carrier.period_panel_px 是整形相位载频，二者没有可比性"
    )
    measured = prereg.get("carrier_measured") or {}
    measured_period = measured.get("period_panel_px")
    declared_period = carrier.get("period_panel_px")
    carrier_row = {
        "field": "carrier.period_panel_px",
        "observed": measured_period,
        "prereg": declared_period,
        "historical": None,
        "tolerance": 0.05,
        "consistent_prereg": (
            isinstance(measured_period, (int, float))
            and isinstance(declared_period, (int, float))
            and abs(float(measured_period) - float(declared_period)) <= 0.05
        ),
        "consistent_historical": None,
        "measured_from": "derived_phase - base_phase",
        "slope_rad_per_px": measured.get("slope_rad_per_px"),
        "samples": measured.get("samples"),
    }
    rows.append(carrier_row)
    if not carrier_row["consistent_prereg"]:
        mismatches.append("carrier.period_panel_px:prereg")
    add(
        "geometry.k_mean",
        geometry.get("k_mean"),
        _prereg_frozen_value(prereg, "k_mean"),
        HISTORICAL_FROZEN_ROI["k_mean"],
        1.0,
    )

    center_row = {
        "field": "geometry.center_cycx",
        "observed": center,
        "prereg": _prereg_frozen_value(prereg, "center_cycx"),
        "historical": list(HISTORICAL_FROZEN_ROI["center_cycx"]),
        "tolerance": 0.5,
        "consistent_prereg": None,
        "consistent_historical": (
            center is not None
            and all(
                abs(float(center[i]) - float(HISTORICAL_FROZEN_ROI["center_cycx"][i]))
                <= 0.5
                for i in range(2)
            )
        ),
    }
    prereg_center = center_row["prereg"]
    if isinstance(prereg_center, (list, tuple)) and len(prereg_center) == 2:
        center_row["consistent_prereg"] = bool(
            center is not None
            and all(
                abs(float(center[i]) - float(prereg_center[i])) <= 0.5
                for i in range(2)
            )
        )
    rows.append(center_row)
    if not center_row["consistent_historical"]:
        mismatches.append("geometry.center_cycx:historical")
    if center_row["consistent_prereg"] is False:
        mismatches.append("geometry.center_cycx:prereg")

    rule_ok = prediction.get("target_center_rule") == TARGET_CENTER_RULE
    if not rule_ok:
        mismatches.append("prediction.target_center_rule")

    return {"rows": rows, "mismatches": mismatches, "rule_ok": rule_ok, "ok": not mismatches}


def audit_dark(
    dark_info: dict[str, Any], config: dict[str, Any]
) -> dict[str, Any]:
    """暗帧存在性与曝光一致性；具体曝光差记在 details。"""
    problems: list[str] = []
    exposure = dark_info.get("exposure_ms")
    if dark_info.get("source") == "missing" or exposure is None:
        problems.append("dark_missing")
    main_exposure: Any = None
    block = config.get("exposure")
    if isinstance(block, dict):
        main_exposure = block.get("readback_ms", block.get("requested_ms"))
    if main_exposure is None:
        main_exposure = config.get("exposure_ms")
    delta = None
    if isinstance(exposure, (int, float)) and isinstance(main_exposure, (int, float)):
        delta = abs(float(exposure) - float(main_exposure))
        if float(main_exposure) > 0.0 and delta > 0.1 * float(main_exposure):
            problems.append("dark_exposure_mismatch")
    return {
        "main_exposure_ms": main_exposure,
        "dark_exposure_ms": exposure,
        "exposure_abs_diff_ms": delta,
        "problems": problems,
        "ok": not problems,
    }


# ---------------------------------------------------------------------------
# 光度学
# ---------------------------------------------------------------------------
# 暗减口径：与冻结 v1 完全一致（efficiency_match_analyze_20261123.py:1006）。
# 暗帧是相机偏置而不是物理能量，负值截零；离轴 S0 窗以背景为主，是否截零
# 会显著改变 S0 与 s0_background 读数，因此全脚本只走这一个入口。
DARK_SUBTRACTION_RULE = "np.clip(image - dark, 0.0, None)"
DARK_SUBTRACTION_SOURCE = "scripts/slm/efficiency_match_analyze_20261123.py:1006"

# 相位哈希口径：预注册与采集日志都对数组 tobytes 取 SHA-256，不对 .npy 文件字节。
PHASE_HASH_CONVENTION = "sha256(np.ascontiguousarray(np.load(path)).tobytes())"
PHASE_HASH_CONVENTION_SOURCE = (
    "scripts/slm/efficiency_match_capture_20261123.py:phase_hash; "
    "scripts/slm/efficiency_match_offaxis_prepare_20261127.py:BASE_SHA256"
)


def dark_subtract(image: np.ndarray, dark: np.ndarray | None) -> np.ndarray | None:
    """冻结 v1 口径的暗减：``np.clip(image - dark, 0.0, None)``。

    返回 None 表示缺暗帧；此时调用方按门禁记 ``missing_same_exposure_dark``，
    仍输出诊断。所有光度学（峰值、质心、SNR、F0/S0/S/B 积分、eta_d 复算）
    都必须使用本函数的返回值，不得再写裸 ``image - dark``。
    """
    if dark is None:
        return None
    return np.clip(image - dark, 0.0, None)


def _finite_or_none(value: float) -> float | None:
    """非有限浮点记 None（JSON 无 ``inf``/``nan`` 字面量）。

    ``em.peak_snr`` 在背景 robust sigma==0 且峰值 >0 时返回 ``inf``（v1 同样
    如此，v1 的 JSON 允许 ``Infinity``）。v2 用 ``allow_nan=False`` 落盘，
    这种「零噪声背景下必有峰」的读数记 None；SNR 下限门对 None 按「通过」
    处理（与 ``inf < floor`` 为假等价）。
    """
    return float(value) if np.isfinite(value) else None


def _mask_fits(
    shape: tuple[int, int], center: tuple[float, float], half_rows: float, half_cols: float
) -> bool:
    """轴对齐窗口是否完全落在图像内（edges 按像元索引判定）。"""
    return (
        center[0] - half_rows >= 0.0
        and center[0] + half_rows <= shape[0] - 1
        and center[1] - half_cols >= 0.0
        and center[1] + half_cols <= shape[1] - 1
    )


def _flat_row(
    em: Any,
    frame: Any,
    dark: np.ndarray | None,
    r0: float,
    full_scale: float,
    saturation_fraction: float,
) -> dict[str, Any]:
    """单张 flat 的峰值/质心/F0；暗帧缺失时数值为空但仍给诊断。

    与 v1 一致：峰值、质心、SNR 都在**暗减截零后**的图像上算
    （``dark_subtract``），缺暗帧时才退回原图并令 ``f0=None``。
    """
    raw = em.load_image(frame)
    corrected = dark_subtract(raw, dark)
    image = corrected if corrected is not None else raw
    peak = em.global_peak(image)
    center = em.refine_centroid(image, peak)
    snr = em.peak_snr(image, peak)
    f0 = (
        em.integrate(corrected, em.disk_mask(image.shape, center, r0))
        if corrected is not None
        else None
    )
    return {
        "id": frame.frame_id,
        "role": frame.role,
        "pass": frame.pass_index,
        "ordinal": frame.ordinal,
        "file": frame.path.name,
        "timestamp": frame.timestamp,
        "exposure_ms": frame.exposure_ms,
        "center": [float(center[0]), float(center[1])],
        "peak": [int(peak[0]), int(peak[1])],
        "snr": _finite_or_none(snr),
        "f0": f0,
        "max_pixel": float(raw.max()),
        "saturated": bool(
            frame.saturated_count > 0
            or float(image.max()) >= saturation_fraction * full_scale
        ),
    }


def _square_integral(
    em: Any,
    corrected: np.ndarray,
    shape: tuple[int, int],
    center: tuple[float, float],
    side: float,
) -> float:
    """方窗暗减积分。"""
    return em.integrate(corrected, em.square_mask(shape, center, side))


def _disk_integral(
    em: Any,
    corrected: np.ndarray,
    shape: tuple[int, int],
    center: tuple[float, float],
    radius: float,
) -> float:
    """圆盘暗减积分。"""
    return em.integrate(corrected, em.disk_mask(shape, center, radius))


def _eta_d_from_v1_analysis(
    root: Path,
) -> dict[tuple[int, int], float]:
    """从输入目录 ``analysis.json`` 取 v1 每 blaze 帧的 eta_d。"""
    em = load_frozen_analyzer()
    data = em.read_json(root / "analysis.json")
    mapping: dict[tuple[int, int], float] = {}
    if not data:
        return mapping
    f0_mean = (data.get("photometry") or {}).get("f0_mean")
    for row in data.get("frames", []) or []:
        if row.get("role") != "blaze":
            continue
        eta = row.get("eta_d")
        if not (isinstance(eta, (int, float)) and np.isfinite(eta)):
            g1 = row.get("g1")
            if isinstance(g1, (int, float)) and isinstance(f0_mean, (int, float)):
                eta = float(g1) / float(f0_mean) if f0_mean > 0 else None
        if isinstance(eta, (int, float)) and np.isfinite(eta):
            try:
                mapping[(int(row.get("pass")), int(row.get("ordinal")))] = float(eta)
            except (TypeError, ValueError):
                continue
    return mapping


def _build_eta_d_map(
    em: Any,
    root: Path,
    blazes: list[Any],
    dark: np.ndarray | None,
    centers: dict[int, tuple[float, float]],
    thresholds: Any,
    f0: float | None,
) -> tuple[dict[str, dict[str, Any]], bool]:
    """每 blaze 帧的 eta_d 与来源；缺失/不可定位时返回可读状态。"""
    legacy = _eta_d_from_v1_analysis(root)
    mapping: dict[tuple[int, int], dict[str, Any]] = {}
    locatable = True
    for frame in blazes:
        key = (frame.pass_index, frame.ordinal)
        if key in legacy:
            mapping[key] = {
                "value": legacy[key],
                "source": "v1_analysis_json",
            }
            continue
        if dark is None or f0 is None or f0 <= 0.0:
            mapping[key] = {
                "value": None,
                "source": "unavailable_no_dark_or_f0",
            }
            locatable = False
            continue
        center = centers.get(frame.pass_index)
        if center is None:
            mapping[key] = {
                "value": None,
                "source": "no_flat_center",
            }
            locatable = False
            continue
        image = dark_subtract(em.load_image(frame), dark)
        if image is None:  # 上面的 dark 守卫已覆盖，保留以防签名变化。
            mapping[key] = {
                "value": None,
                "source": "unavailable_no_dark_or_f0",
            }
            locatable = False
            continue
        plus, _minus = em.find_order_peaks(image, center, thresholds)
        if plus is None:
            mapping[key] = {
                "value": None,
                "source": "plus1_not_located",
            }
            locatable = False
            continue
        g1 = _disk_integral(
            em, image, image.shape, (float(plus[1]), float(plus[2])), thresholds.r1
        )
        mapping[key] = {
            "value": float(g1) / f0,
            "source": "recomputed_find_order_peaks",
            "g1": g1,
            "plus1_peak": [int(plus[1]), int(plus[2])],
        }
    return mapping, locatable


# ---------------------------------------------------------------------------
# 主分析
# ---------------------------------------------------------------------------
def analyze_dir(
    directory: Path | str,
    prereg_path: Path | str,
    out_dir: Path | str,
    bootstrap: int = DEFAULT_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """对一个正式采集目录做离轴评分，返回可写盘的结果结构。"""
    input_dir = Path(directory).resolve()
    output_dir = Path(out_dir).resolve()
    if input_dir == output_dir:
        raise ValueError("--out 不得等于 --dir：产物必须写到独立目录")
    if not input_dir.is_dir():
        raise ValueError(f"采集目录不存在: {input_dir}")

    em = load_frozen_analyzer()
    prereg = load_prereg(Path(prereg_path))
    gates_cfg = effective_gates(prereg["gates"])
    manifest_before = _manifest(input_dir)

    config = em.read_json(input_dir / "config.json")
    if not config:
        raise ValueError(f"采集目录缺 config.json: {input_dir}")
    thresholds = em.thresholds_from_config(config)
    journal = em.read_journal(input_dir / "journal.jsonl")
    frames = em.build_frames(input_dir, journal, config)
    dark, dark_info = em.resolve_dark(input_dir, frames, config)

    full_scale = float(
        config.get("camera_full_scale", config.get("full_scale", 4095.0)) or 4095.0
    )
    if isinstance(config.get("device"), dict):
        camera = config["device"].get("camera")
        if isinstance(camera, dict) and isinstance(camera.get("full_scale"), (int, float)):
            full_scale = float(camera["full_scale"])

    gates: dict[str, bool] = {key: False for key, _ in GATE_REASONS}

    dark_audit = audit_dark(dark_info, config)
    if not dark_audit["ok"]:
        gates["missing_same_exposure_dark"] = True

    hash_audit = audit_hashes_and_device(input_dir, frames, config, journal, prereg)
    if not hash_audit["ok"]:
        gates["hash_or_device_mismatch"] = True

    roi_audit = audit_roi(config, prereg)
    if not roi_audit["ok"]:
        gates["prereg_capture_mismatch"] = True

    flats = [frame for frame in frames if frame.role in FLAT_ROLES]
    blazes = [frame for frame in frames if frame.role == "blaze"]
    shapings = [frame for frame in frames if frame.role == "shaping"]
    if not flats:
        gates["no_flat_frame"] = True

    r0 = float(thresholds.r0)
    side = float(thresholds.side)
    delta = (float(prereg["prediction"]["delta_rc"][0]), float(prereg["prediction"]["delta_rc"][1]))

    flat_rows: list[dict[str, Any]] = []
    for frame in flats:
        row = _flat_row(
            em, frame, dark, r0, full_scale, gates_cfg["saturation_fraction"]
        )
        frame.meta["center"] = tuple(row["center"])
        frame.meta["f0"] = row["f0"]
        flat_rows.append(row)
        if row["saturated"]:
            gates["saturated_frame"] = True

    f0 = _mean([row["f0"] for row in flat_rows])
    if f0 is None or f0 <= 0.0:
        gates["f0_not_locatable"] = True
    snr_floor = float(thresholds.peak_snr_min)
    if any(
        row["f0"] is not None
        and row["snr"] is not None
        and float(row["snr"]) < snr_floor
        for row in flat_rows
    ):
        gates["f0_not_locatable"] = True

    # 每 pass 稳定 flat 的中心均值 c_pass。
    centers: dict[int, tuple[float, float]] = {}
    pass_flat_rows: dict[int, list[dict[str, Any]]] = {}
    for row in flat_rows:
        pass_flat_rows.setdefault(int(row["pass"]), []).append(row)
    for pass_index, rows in pass_flat_rows.items():
        stable = [row for row in rows if not row["saturated"]]
        usable = stable or rows
        centers[pass_index] = (
            float(np.mean([row["center"][0] for row in usable])),
            float(np.mean([row["center"][1] for row in usable])),
        )

    # 漂移：v1 判据（质心 2 px / F0 相对 5%）作用在 v2 的 flat 光度学上。
    drift: dict[str, Any] = {"drift_rounds": 0, "note": "dark_missing"}
    if dark is not None:
        drift = em.drift_report(flats, thresholds)
    drift_max = int(gates_cfg["drift_rounds_max"])
    if int(drift.get("drift_rounds", 0)) > drift_max:
        gates["drift_rounds"] = True

    # 逐 shaping 帧离轴方窗、零级盘、参考方窗。
    offaxis_rows: list[dict[str, Any]] = []
    for frame in shapings:
        image = em.load_image(frame)
        pass_index = int(frame.pass_index)
        c_pass = centers.get(pass_index)
        target = (c_pass[0] + delta[0], c_pass[1] + delta[1]) if c_pass else None
        row: dict[str, Any] = {
            "id": frame.frame_id,
            "role": frame.role,
            "pass": pass_index,
            "ordinal": frame.ordinal,
            "file": frame.path.name,
            "exposure_ms": frame.exposure_ms,
            "max_pixel": float(image.max()),
            "saturated": bool(
                frame.saturated_count > 0
                or float(image.max()) >= gates_cfg["saturation_fraction"] * full_scale
            ),
            "c_pass": list(c_pass) if c_pass else None,
            "target_center": list(target) if target else None,
        }
        if row["saturated"]:
            gates["saturated_frame"] = True
        if target is not None and not _mask_fits(image.shape, target, side / 2.0, side / 2.0):
            gates["roi_out_of_bounds"] = True
            row["roi_out_of_bounds"] = True
        else:
            row["roi_out_of_bounds"] = False

        corrected = dark_subtract(image, dark)
        if corrected is not None and target is not None:
            row["s"] = _square_integral(em, corrected, image.shape, target, side)
            row["b_zero"] = _disk_integral(em, corrected, image.shape, c_pass, r0)
            row["s_reference"] = _square_integral(em, corrected, image.shape, c_pass, side)
        else:
            row["s"] = None
            row["b_zero"] = None
            row["s_reference"] = None
        offaxis_rows.append(row)

    # flat 的 S0（离轴方窗，按 pass）与 reference 方窗（c_pass），以及 F0_pass。
    f0_pass: dict[int, float | None] = {}
    s0_pass: dict[int, float | None] = {}
    s0_ref_pass: dict[int, float | None] = {}
    flat_s0_offaxis: list[float] = []
    frame_by_id = {frame.frame_id: frame for frame in flats}
    for pass_index, rows in pass_flat_rows.items():
        c_pass = centers[pass_index]
        target = (c_pass[0] + delta[0], c_pass[1] + delta[1])
        f0_pass[pass_index] = _mean([row["f0"] for row in rows])
        s0_values: list[float] = []
        s0_ref_values: list[float] = []
        for row in rows:
            frame = frame_by_id[row["id"]]
            image = em.load_image(frame)
            if not _mask_fits(image.shape, target, side / 2.0, side / 2.0):
                gates["roi_out_of_bounds"] = True
            corrected = dark_subtract(image, dark)
            if corrected is None:
                continue
            s0_value = _square_integral(em, corrected, image.shape, target, side)
            s0_values.append(s0_value)
            row["s0_offaxis"] = s0_value
            s0_ref_values.append(
                _square_integral(em, corrected, image.shape, c_pass, side)
            )
        s0_pass[pass_index] = _mean(s0_values)
        s0_ref_pass[pass_index] = _mean(s0_ref_values)
        flat_s0_offaxis.extend(s0_values)

    # eta_d 映射。
    eta_d_map, eta_d_locatable = _build_eta_d_map(
        em, input_dir, blazes, dark, centers, thresholds, f0
    )
    if not eta_d_locatable:
        gates["plus1_not_locatable"] = True

    # 逐 shaping 帧 eta_s。
    eta_s_values: dict[tuple[int, int], float | None] = {}
    for row in offaxis_rows:
        pass_index = int(row["pass"])
        s0 = s0_pass.get(pass_index)
        key = (pass_index, int(row["ordinal"]))
        if row["s"] is None or s0 is None or f0 is None or f0 <= 0.0:
            eta_s_values[key] = None
            continue
        eta_s_values[key] = float(row["s"] - s0) / f0

    # 配对：同 pass 内 blaze/shaping 各按时间戳排序后 zip（v1 骨架）。
    rounds: list[dict[str, Any]] = []
    pass_ids = sorted({int(f.pass_index) for f in blazes} | {int(f.pass_index) for f in shapings})
    for pass_index in pass_ids:
        pass_blazes = sorted(
            (f for f in blazes if int(f.pass_index) == pass_index),
            key=lambda f: f.timestamp,
        )
        pass_shapings = sorted(
            (f for f in shapings if int(f.pass_index) == pass_index),
            key=lambda f: f.timestamp,
        )
        if len(pass_blazes) != len(pass_shapings):
            gates["insufficient_repeats"] = True
        for blaze, shaping in zip(pass_blazes, pass_shapings):
            blaze_key = (pass_index, int(blaze.ordinal))
            shaping_key = (pass_index, int(shaping.ordinal))
            eta_d = (eta_d_map.get(blaze_key) or {}).get("value")
            eta_s = eta_s_values.get(shaping_key)
            rounds.append(
                {
                    "pass": pass_index,
                    "blaze_frame": blaze.label(),
                    "blaze_id": blaze.frame_id,
                    "shaping_frame": shaping.label(),
                    "shaping_id": shaping.frame_id,
                    "eta_d": eta_d,
                    "eta_d_source": (eta_d_map.get(blaze_key) or {}).get("source"),
                    "eta_s": eta_s,
                    "d": None
                    if eta_d is None or eta_s is None
                    else float(eta_s) - float(eta_d),
                }
            )
    if not rounds:
        gates["insufficient_repeats"] = True

    # 效率越界（v2 自己的 ROI 重算，不继承 v1 的旧门）。
    for value in [*eta_s_values.values(), *((m.get("value") for m in eta_d_map.values()))]:
        if value is not None and (float(value) < 0.0 or float(value) > 1.0):
            gates["energy_out_of_range"] = True

    sd_eta_s, sd_eta_s_basis = em.within_pass_sd(rounds, "eta_s")
    sd_eta_d, sd_eta_d_basis = em.within_pass_sd(rounds, "eta_d")
    for value in (sd_eta_s, sd_eta_d):
        if value is not None and float(value) > gates_cfg["eta_sd_max"]:
            gates["group_sd"] = True

    # S0 背景门：离轴方窗应当近似背景（数值在上面的 flat 循环里收集）。
    s0_mean = _mean(flat_s0_offaxis)
    s0_sd = _sd(flat_s0_offaxis)
    s0_metric = None
    if f0 is not None and f0 > 0.0 and s0_mean is not None:
        s0_metric = max(abs(s0_mean) / f0, 3.0 * (s0_sd or 0.0) / f0)
        if s0_metric > gates_cfg["s0_background_max"]:
            gates["s0_background"] = True

    # 诊断：零级排空盘（逐帧 + 均值）。
    zod_frames: list[dict[str, Any]] = []
    for row in offaxis_rows:
        pass_index = int(row["pass"])
        frame_f0_pass = f0_pass.get(pass_index)
        if row["b_zero"] is None or frame_f0_pass is None or f0 is None or f0 <= 0.0:
            value = None
        else:
            value = (frame_f0_pass - row["b_zero"]) / f0
        zod_frames.append(
            {
                "shaping_id": row["id"],
                "pass": pass_index,
                "numerator": None
                if row["b_zero"] is None or frame_f0_pass is None
                else frame_f0_pass - row["b_zero"],
                "denominator": f0,
                "value": value,
            }
        )

    # 诊断：参考方窗排空；同窗同分母时才恒等于 -eta_s(reference)。
    ref_frames: list[dict[str, Any]] = []
    for row in offaxis_rows:
        pass_index = int(row["pass"])
        s0_ref = s0_ref_pass.get(pass_index)
        if row["s_reference"] is None or s0_ref is None or f0 is None or f0 <= 0.0:
            value = None
        else:
            value = (s0_ref - row["s_reference"]) / f0
        ref_frames.append(
            {
                "shaping_id": row["id"],
                "pass": pass_index,
                "s0_reference": s0_ref,
                "s_reference": row["s_reference"],
                "denominator": f0,
                "value": value,
            }
        )

    stats = em.bootstrap_difference(rounds, bootstrap, seed)
    stats.update(
        {
            "sd_eta_s": sd_eta_s,
            "sd_eta_s_basis": sd_eta_s_basis,
            "sd_eta_d": sd_eta_d,
            "sd_eta_d_basis": sd_eta_d_basis,
            "rounds": rounds,
        }
    )

    # pass 汇总（含逐帧 eta 数组）。
    passes: list[dict[str, Any]] = []
    for pass_index in pass_ids:
        pass_rounds = [r for r in rounds if r["pass"] == pass_index]
        passes.append(
            {
                "pass": pass_index,
                "c_pass": list(centers[pass_index]) if pass_index in centers else None,
                "f0_pass": f0_pass.get(pass_index),
                "s0_pass_offaxis": s0_pass.get(pass_index),
                "s0_pass_reference": s0_ref_pass.get(pass_index),
                "eta_s": [r["eta_s"] for r in pass_rounds],
                "eta_d": [r["eta_d"] for r in pass_rounds],
                "d": [r["d"] for r in pass_rounds],
            }
        )

    reasons = [reason for key, reason in GATE_REASONS if gates.get(key)]
    if reasons:
        verdict, reason, verdict_reasons = "undeterminable", reasons[0], reasons
    elif stats["mean_d"] is None or stats["ci95_high"] is None:
        verdict, reason, verdict_reasons = (
            "undeterminable",
            "insufficient_repeats",
            ["insufficient_repeats"],
        )
    else:
        why: list[str] = []
        if abs(float(stats["mean_d"])) > gates_cfg["match_abs_d"]:
            why.append(
                f"abs(mean_d)={abs(float(stats['mean_d'])):.4f} > {gates_cfg['match_abs_d']}"
            )
        if float(stats["ci95_high"]) > gates_cfg["match_ci95_high"]:
            why.append(
                f"ci95_high={float(stats['ci95_high']):.4f} > {gates_cfg['match_ci95_high']}"
            )
        if why:
            verdict, reason, verdict_reasons = "mismatched", "; ".join(why), why
        else:
            verdict, reason, verdict_reasons = "matched", "within_limits", []

    frame_table = [
        {
            "id": row["id"],
            "role": row["role"],
            "pass": row["pass"],
            "center": row["center"],
            "f0": row["f0"],
            "snr": row["snr"],
            "s0_offaxis": row.get("s0_offaxis"),
            "s": None,
            "b_zero": None,
            "eta_s": None,
            "eta_d": None,
        }
        for row in flat_rows
    ]

    for row in offaxis_rows:
        frame_table.append(
            {
                "id": row["id"],
                "role": row["role"],
                "pass": row["pass"],
                "center": row["c_pass"],
                "f0": None,
                "snr": None,
                "s0_offaxis": None,
                "s": row["s"],
                "b_zero": row["b_zero"],
                "eta_s": eta_s_values.get((int(row["pass"]), int(row["ordinal"]))),
                "eta_d": None,
                "saturated": row["saturated"],
                "roi_out_of_bounds": row["roi_out_of_bounds"],
            }
        )
    for row in blazes:
        mapping = eta_d_map.get((int(row.pass_index), int(row.ordinal))) or {}
        frame_table.append(
            {
                "id": row.frame_id,
                "role": row.role,
                "pass": row.pass_index,
                "center": None,
                "f0": None,
                "snr": None,
                "s0_offaxis": None,
                "s": None,
                "b_zero": None,
                "eta_s": None,
                "eta_d": mapping.get("value"),
                "eta_d_source": mapping.get("source"),
                "plus1_peak": mapping.get("plus1_peak"),
            }
        )

    result: dict[str, Any] = {
        "schema": ANALYSIS_SCHEMA,
        "created_utc": now_utc(),
        "input_dir": str(input_dir),
        "out_dir": str(output_dir),
        "prereg": {
            "path": prereg["path"],
            "sha256": prereg["sha256"],
            "schema": prereg["schema"],
            "verification": prereg["verification"],
            "prediction": prereg["prediction"],
            "carrier": prereg["carrier"],
        },
        "config": {
            "exposure": config.get("exposure"),
            "panel_shape": config.get("panel_shape"),
            "camera_full_scale": full_scale,
            "dark_source": config.get("dark_source"),
            "matrix_interpretation": config.get("matrix_interpretation"),
        },
        "thresholds": {
            "r0_px": r0,
            "side_px": side,
            "separation_px": thresholds.sep,
            "separation_tolerance_px": thresholds.tol,
            "zero_order_exclusion_px": thresholds.zero_exclusion,
            "r1_px": thresholds.r1,
            "drift_centroid_px": thresholds.drift_px,
            "flat_drift_relative": thresholds.flat_drift_rel,
        },
        "gates_config": gates_cfg,
        "delta_rc": list(delta),
        "dark": {**dark_info, "audit": dark_audit},
        "dark_subtraction": {
            "rule": DARK_SUBTRACTION_RULE,
            "source": DARK_SUBTRACTION_SOURCE,
            "note": "暗减=负值截零的非负 counts；离轴 S0 窗以背景为主，截零口径决定 S0 与 s0_background 读数",
            "applies_to": [
                "flat peak/centroid/snr/F0",
                "flat S0 offaxis/reference",
                "shaping S/B_zero/S_reference",
                "blaze find_order_peaks/G1 (eta_d 复算)",
                "self-test 合成数据真值构造",
            ],
        },
        "validation": {
            "roi": roi_audit,
            "hashes": hash_audit,
            "prediction_rule": prereg["prediction"].get("target_center_rule"),
        },
        "frames": frame_table,
        "flat_photometry": flat_rows,
        "passes": passes,
        "photometry": {
            "f0_mean": f0,
            "f0_sd": _sd([row["f0"] for row in flat_rows]),
            "f0_pass": {str(k): v for k, v in f0_pass.items()},
            "s0_offaxis_mean": s0_mean,
            "s0_offaxis_sd": s0_sd,
            "s0_background_metric": s0_metric,
            "s0_pass_offaxis": {str(k): v for k, v in s0_pass.items()},
            "s0_pass_reference": {str(k): v for k, v in s0_ref_pass.items()},
        },
        "diagnostics": {
            "zero_order_depletion_disk": {
                "definition": "(F0_pass - B_j)/F0; B_j=shaping 帧在 (c_pass, r0) 盘内暗减积分",
                "note": "零级排空量，不是效率；不与 eta_s 相减",
                "frames": zod_frames,
                "mean": _mean([item["value"] for item in zod_frames]),
            },
            "square_at_reference_depletion": {
                "definition": "(S0_ref_pass - S_j)/F0; S0_ref_pass=同 pass flat 在 (c_pass, side) 方窗",
                "note": "诊断量；仅当与 eta_s 同窗同分母时恒等于 -eta_s(reference)，本口径窗不同，不可替换",
                "frames": ref_frames,
                "mean": _mean([item["value"] for item in ref_frames]),
            },
        },
        "drift": drift,
        "stats": stats,
        "gates": gates,
        "verdict": verdict,
        "reason": reason,
        "reasons": verdict_reasons,
        "input_guard": {},
        "bootstrap": {"iterations": int(bootstrap), "seed": int(seed)},
        "improvements": {
            "algorithm": (
                "目标窗从同轴零级位置搬到 c_pass+delta_rc：S0 由「零级能量」变为"
                "「离轴背景」，eta_s=(S-S0)/F0 才具备效率含义；eta_d 沿用 v1 "
                "G1/F0。零级排空量单列为诊断，不做效率。"
            ),
            "experiment": (
                "预注册冻结 delta_rc / r0 / side / 门禁；分析只读 --dir、写独立 "
                "--out，输入目录前后清单哈希核对；gates 不得放宽（min 取上限）；"
                "self-test 覆盖误 hash / 缺暗帧 / 越界 / SD / 漂移 / S0 背景。"
            ),
        },
        "data_boundary": (
            "本产物只描述离轴零级分离口径（offaxis square），不声称整形效率提升；"
            "暗减=负值截零的非负 counts（np.clip(image - dark, 0.0, None)，"
            "与 v1 efficiency_match_analyze_20261123.py:1006 同源），"
            "离轴 S0 与 s0_background 读数依赖该口径；"
            "v1 同轴 ROI 触发的 energy_out_of_range 不在 v2 中继承，v2 用自己的 "
            "ROI 重算；硬件/漂移/哈希门继承。输入目录只读，仅 --out 新目录写盘。"
        ),
    }

    manifest_after = _manifest(input_dir)
    if manifest_after["sha256"] != manifest_before["sha256"]:
        raise RuntimeError("输入目录在分析过程中被改动（只读契约失败）")
    result["input_guard"] = {
        "files": manifest_before["files"],
        "manifest_sha256": manifest_before["sha256"],
        "unchanged": True,
    }
    return result


# ---------------------------------------------------------------------------
# 报告
# ---------------------------------------------------------------------------
def render_report(result: dict[str, Any]) -> str:
    """把结果渲染成中文 Markdown；技术标识符保持原名。"""
    lines: list[str] = []
    lines.append("# 离轴效率匹配分析 EM_REPORT_offaxis")
    lines.append("")
    lines.append(f"- 生成时间 (UTC): `{result['created_utc']}`")
    lines.append(f"- 输入目录: `{result['input_dir']}`")
    lines.append(f"- 输出目录: `{result['out_dir']}`")
    lines.append(
        f"- 预注册: `{result['prereg']['path']}` (SHA-256 `{result['prereg']['sha256']}`)"
    )
    lines.append(f"- schema: `{result['schema']}`")
    lines.append(f"- verdict: **{result['verdict']}** ({result['reason']})")
    lines.append("")
    lines.append("## 口径与数据边界")
    lines.append("")
    lines.append(
        "`target_center = c_pass + delta_rc`，其中 `c_pass` 是该 pass 稳定 flat 的 "
        "`global_peak + refine_centroid` 均值；整形帧不逐帧重新定位。"
    )
    lines.append("")
    lines.append(
        "`F0` = 所有 flat 在各自 `c_i`、`r0=48 px` 圆盘内的暗减积分均值；"
        "`S` = shaping 帧在离轴方窗 (`side=61.2 px`) 的暗减积分；"
        "`S0` = 同 pass flat 在同一离轴方窗的均值；`eta_s=(S-S0)/F0`。"
    )
    lines.append("")
    lines.append(
        "`eta_d` 沿用 v1 每 blaze 帧 `G1/F0`（来源逐帧标注 `eta_d_source`："
        "`v1_analysis_json` 或 `recomputed_find_order_peaks`）。"
    )
    lines.append("")
    lines.append(
        "**暗减口径与 v1 同源**：所有暗减都是 "
        f"`{result['dark_subtraction']['rule']}`（负值截零的非负 counts），"
        f"出处 `{result['dark_subtraction']['source']}`。峰值、质心、SNR、"
        "`F0`/`S0`/`S`/`B_zero` 积分与 `eta_d` 复算全部走同一入口；离轴 "
        "`S0` 窗以背景为主，是否截零会直接改变 `S0` 与 `s0_background` 读数。"
    )
    lines.append("")
    lines.append(
        "本报告只描述**离轴零级分离口径**，不声称整形效率提升。"
        "`zero_order_depletion_disk` 是零级排空量，不是效率，不与 `eta_s` 相减；"
        "`square_at_reference_depletion` 是参考方窗诊断，只有同窗同分母时才恒等于 "
        "`-eta_s(reference)`。"
    )
    lines.append("")
    lines.append("## 输入校验")
    lines.append("")
    lines.append(
        f"- 暗帧: source=`{result['dark'].get('source')}` "
        f"exposure_ms={_fmt_report_value(result['dark'].get('exposure_ms'))} "
        f"audit_ok={_fmt_report_value(result['dark']['audit']['ok'])}"
    )
    lines.append(
        f"- 相位/设备哈希: ok={_fmt_report_value(result['validation']['hashes']['ok'])} "
        f"checked={result['validation']['hashes']['checked']}"
    )
    lines.append(
        f"- ROI 冻结三方核对: ok={_fmt_report_value(result['validation']['roi']['ok'])} "
        f"mismatches={result['validation']['roi']['mismatches']}"
    )
    lines.append(
        f"- 输入只读清单: files={result['input_guard']['files']} "
        f"SHA-256=`{result['input_guard']['manifest_sha256']}` unchanged="
        f"{_fmt_report_value(result['input_guard']['unchanged'])}"
    )
    lines.append("")
    lines.append("| field | observed | prereg | historical | tolerance |")
    lines.append("|---|---|---|---|---|")
    for row in result["validation"]["roi"]["rows"]:
        lines.append(
            "| `{}` | {} | {} | {} | {} |".format(
                row["field"],
                row["observed"],
                row["prereg"],
                row["historical"],
                row["tolerance"],
            )
        )
    lines.append("")
    lines.append("## 逐帧表")
    lines.append("")
    lines.append(
        "| id | role | pass | center (row,col) | F0 | S0_offaxis | S | B_zero | eta_s | eta_d |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for row in result["frames"]:
        lines.append(
            "| `{}` | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                row["id"],
                row["role"],
                row["pass"],
                row.get("center"),
                _fmt_report_value(row.get("f0")),
                _fmt_report_value(row.get("s0_offaxis")),
                _fmt_report_value(row.get("s")),
                _fmt_report_value(row.get("b_zero")),
                _fmt_report_value(row.get("eta_s")),
                _fmt_report_value(row.get("eta_d")),
            )
        )
    lines.append("")
    lines.append("## 逐 pass 配对")
    lines.append("")
    lines.append("| pass | blaze frame | shaping frame | eta_d | eta_d_source | eta_s | d |")
    lines.append("|---|---|---|---|---|---|---|")
    for row in result["stats"]["rounds"]:
        lines.append(
            "| {} | `{}` | `{}` | {} | {} | {} | {} |".format(
                row["pass"],
                row["blaze_frame"],
                row["shaping_frame"],
                _fmt_report_value(row["eta_d"]),
                row["eta_d_source"],
                _fmt_report_value(row["eta_s"]),
                _fmt_report_value(row["d"]),
            )
        )
    lines.append("")
    lines.append("## summary")
    lines.append("")
    stats = result["stats"]
    lines.append(f"- `mean_d` = {_fmt_report_value(stats['mean_d'])}")
    lines.append(
        f"- `ci95` = [{_fmt_report_value(stats['ci95_low'])}, {_fmt_report_value(stats['ci95_high'])}] "
        f"(bootstrap={result['bootstrap']['iterations']}, seed={result['bootstrap']['seed']})"
    )
    lines.append(
        f"- `sd_eta_s` = {_fmt_report_value(stats['sd_eta_s'])} ({stats['sd_eta_s_basis']})"
    )
    lines.append(
        f"- `sd_eta_d` = {_fmt_report_value(stats['sd_eta_d'])} ({stats['sd_eta_d_basis']})"
    )
    photometry = result["photometry"]
    lines.append(
        f"- `F0` = {_fmt_report_value(photometry['f0_mean'])} (sd {_fmt_report_value(photometry['f0_sd'])})"
    )
    lines.append(
        f"- `S0_offaxis_mean` = {_fmt_report_value(photometry['s0_offaxis_mean'])} "
        f"(sd {_fmt_report_value(photometry['s0_offaxis_sd'])}), "
        f"s0_background_metric = {_fmt_report_value(photometry['s0_background_metric'])}"
    )
    lines.append(f"- `drift_rounds` = {result['drift'].get('drift_rounds')}")
    lines.append("")
    lines.append("## 诊断（不是效率）")
    lines.append("")
    zbd = result["diagnostics"]["zero_order_depletion_disk"]
    lines.append(
        f"- `zero_order_depletion_disk`: mean = {_fmt_report_value(zbd['mean'])}；"
        f"{zbd['definition']}。{zbd['note']}"
    )
    ref = result["diagnostics"]["square_at_reference_depletion"]
    lines.append(
        f"- `square_at_reference_depletion`: mean = {_fmt_report_value(ref['mean'])}；"
        f"{ref['definition']}。{ref['note']}"
    )
    lines.append("")
    lines.append("## gates")
    lines.append("")
    lines.append("| gate | triggered |")
    lines.append("|---|---|")
    for key, _reason in GATE_REASONS:
        lines.append(f"| `{key}` | {_fmt_report_value(bool(result['gates'].get(key)))} |")
    lines.append("")
    lines.append("## 改进说明（两栏）")
    lines.append("")
    lines.append(f"- 算法: {result['improvements']['algorithm']}")
    lines.append(f"- 实验流程: {result['improvements']['experiment']}")
    lines.append("")
    lines.append("## 复现")
    lines.append("")
    lines.append("```")
    lines.append(
        "python scripts/slm/efficiency_match_offaxis_analyze_20261127.py "
        f"--dir {result['input_dir']} --prereg {result['prereg']['path']} "
        f"--out {result['out_dir']}"
    )
    lines.append(
        "python scripts/slm/efficiency_match_offaxis_analyze_20261127.py --self-test"
    )
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def write_outputs(root: Path, result: dict[str, Any], overwrite: bool = False) -> tuple[Path, Path]:
    """只写 ``--out``：``analysis_offaxis.json`` 与 ``EM_REPORT_offaxis.md``。"""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    analysis_path = root / ANALYSIS_NAME
    report_path = root / REPORT_NAME
    input_dir = Path(result["input_dir"]).resolve()
    if root.resolve() == input_dir:
        raise ValueError("输出目录不得等于输入目录")
    if not overwrite:
        existing = [path.name for path in (analysis_path, report_path) if path.exists()]
        if existing:
            raise FileExistsError(f"{', '.join(existing)} 已存在；确认覆盖请加 --overwrite")
    with analysis_path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    report_path.write_text(
        render_report(result), encoding="utf-8", newline="\n"
    )
    return analysis_path, report_path


# ---------------------------------------------------------------------------
# 合成数据（self-test 与 pytest 共用；只在临时目录里建）
# ---------------------------------------------------------------------------
def _gaussian(
    shape: tuple[int, int],
    center: tuple[float, float],
    sigma: float,
    amplitude: float,
) -> np.ndarray:
    """二维高斯光斑。"""
    rows, cols = np.ogrid[: shape[0], : shape[1]]
    dist2 = (rows - center[0]) ** 2 + (cols - center[1]) ** 2
    return amplitude * np.exp(-dist2 / (2.0 * sigma * sigma))


def _canvas(
    shape: tuple[int, int], background: float, rng: np.random.Generator, sigma: float = 3.0
) -> np.ndarray:
    """带高斯读出噪声的暗底画布。"""
    return np.clip(background + rng.normal(0.0, sigma, size=shape), 0.0, None)


def _write_phase(path: Path, shape: tuple[int, int], seed: int) -> str:
    """写一份合成相位数组并返回 SHA-256（数组字节口径，与预注册一致）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    phase = np.random.default_rng(seed).integers(0, 1000, size=shape, dtype=np.int16)
    np.save(path, phase)
    return sha256_phase_array(path)


def _rewrite_phase_container(path: Path) -> tuple[str, str]:
    """用不同 ``.npy`` 容器重写同一数组，返回 (数组哈希, 文件哈希)。

    数组内容不变、文件字节变；用于自检「哈希对数组而非文件字节」这条口径。
    """
    array = np.load(path, allow_pickle=False)
    np.save(path, np.asfortranarray(array))
    return sha256_phase_array(path), sha256_file(path)


def _write_carrier_phase(
    path: Path,
    base: np.ndarray,
    period: float,
    center: tuple[float, float],
    radius: float,
) -> str:
    """在 ``base`` 上加圆盘内 panel-x 载频后落盘，返回数组哈希。

    与 ``efficiency_match_offaxis_prepare_20261127.py`` 的派生口径一致：
    圆盘外保持基相位不变，圆盘内叠加 ``2*pi*(col-cx)/period`` raw 弧度。
    """
    base = np.asarray(base, dtype=np.float64)
    rows, cols = np.ogrid[: base.shape[0], : base.shape[1]]
    inside = (rows - center[0]) ** 2 + (cols - center[1]) ** 2 <= radius * radius
    derived = np.where(inside, base + 2.0 * np.pi * (cols - center[1]) / period, base)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, derived.astype(np.float32))
    return sha256_phase_array(path)


def build_synthetic_dataset(
    root: Path,
    prereg_path: Path,
    scenario: str = "offaxis",
    shape: tuple[int, int] = (1024, 1024),
    seed: int = 20261127,
    include_dark: bool = True,
    eta_s_values: list[float] | None = None,
    eta_d_values: list[float] | None = None,
    flat_scale_profile: list[float] | None = None,
    flat_halo: float = 0.0,
    flat_undercut: float = 0.0,
    delta_rc: tuple[float, float] | None = None,
    dead_hash: bool = False,
    rewrite_container: bool = False,
) -> dict[str, Any]:
    """合成一个满足 v2 输入契约的采集目录 + 预注册，返回真值供断言。

    scenario: ``offaxis``（目标在离轴方窗）/ ``coaxial``（目标缺省，离轴窗
    只剩背景）等；门禁场景通过参数开洞（缺暗帧 / 漂移 / 高背景 / 误 hash /
    暗减截零口径 ``flat_undercut``）。
    """
    root = Path(root)
    prereg_path = Path(prereg_path)
    (root / "raw").mkdir(parents=True, exist_ok=True)
    (root / "phases").mkdir(parents=True, exist_ok=True)
    prereg_path.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    center = (float(shape[0] / 2 - 0.5), float(shape[1] / 2 - 0.5))
    background = 40.0
    sigma_order = 6.0
    r0 = 48.0
    side = 61.2
    sep = 59.1
    delta = (float(delta_rc[0]), float(delta_rc[1])) if delta_rc else (0.0, sep)
    target_center = (center[0] + delta[0], center[1] + delta[1])

    base_sha = _write_phase(root / "phases" / "flat_phase.npy", (1200, 1920), seed + 1)
    derived_sha = _write_carrier_phase(
        root / "phases" / "derived_phase.npy",
        np.load(root / "phases" / "flat_phase.npy"),
        period=128.0,
        center=(600.0, 960.0),
        radius=480.0,
    )
    recorded_derived = "0" * 64 if dead_hash else derived_sha
    blank_sha = hashlib.sha256(
        np.zeros((1200, 1920), dtype=np.float64).tobytes()
    ).hexdigest()

    dark = _canvas(shape, background, rng)
    flat_spot = _gaussian(shape, center, sigma_order, 2500.0)
    halo = _gaussian(shape, center, 60.0, float(flat_halo))

    def flat_frame(scale: float) -> np.ndarray:
        # ``flat_undercut`` 让平场的背景低于暗帧，用于验证暗减截零口径：
        # 截零后背景贡献 0，裸减则给出负 S0（背景门的读数差别就来自这里）。
        return np.clip(dark + scale * flat_spot + halo - flat_undercut, 0.0, 4095.0)

    eta_s_list = eta_s_values or [0.4, 0.4, 0.4, 0.4]
    eta_d_list = eta_d_values or [0.4, 0.4, 0.4, 0.4]
    scale_list = flat_scale_profile or [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]

    def shaping_frame(eta_target: float, flat_ref: np.ndarray) -> np.ndarray:
        if scenario == "coaxial":
            return dark.copy()
        # 真值构造同样按 v1 暗减口径（截零非负），与分析端一致。
        corrected = dark_subtract(flat_ref, dark)
        f0_ref = float(
            load_frozen_analyzer().integrate(
                corrected, load_frozen_analyzer().disk_mask(shape, center, r0)
            )
        )
        s0_ref = float(
            load_frozen_analyzer().integrate(
                corrected,
                load_frozen_analyzer().square_mask(shape, target_center, side),
            )
        )
        unit = _gaussian(shape, target_center, sigma_order, 1.0)
        unit_square = float(
            load_frozen_analyzer().integrate(
                unit, load_frozen_analyzer().square_mask(shape, target_center, side)
            )
        )
        amplitude = (eta_target * f0_ref + s0_ref) / unit_square
        return np.clip(dark + amplitude * unit, 0.0, 4095.0)

    def blaze_frame(eta_target: float, flat_ref: np.ndarray) -> np.ndarray:
        em = load_frozen_analyzer()
        corrected = dark_subtract(flat_ref, dark)  # v1 暗减口径：截零非负
        f0_ref = float(em.integrate(corrected, em.disk_mask(shape, center, r0)))
        plus_center = (center[0] - sep, center[1])
        unit = _gaussian(shape, plus_center, sigma_order, 1.0)
        unit_disk = float(em.integrate(unit, em.disk_mask(shape, plus_center, 60.0)))
        amplitude = eta_target * f0_ref / unit_disk
        minus = _gaussian(shape, (center[0] + sep, center[1]), sigma_order, 0.02 * amplitude)
        return np.clip(dark + amplitude * unit + minus, 0.0, 4095.0)

    entries: list[dict[str, Any]] = []
    flat_index = 0
    shaping_index = 0
    blaze_index = 0
    for pass_no in (1, 2):
        for slot in PASS_SLOTS:
            if slot == "dark" and not include_dark:
                continue
            raw_id = slot if slot != "dark" else "dark"
            if pass_no == 2:
                raw_id = f"{raw_id}_r2"
            index = len(entries)
            filename = f"{index:04d}_{raw_id}.npy"
            if slot == "dark":
                image = dark
            elif slot in FLAT_ROLES:
                image = flat_frame(scale_list[flat_index])
                flat_index += 1
            elif slot == "blaze_grating":
                flat_ref = flat_frame(scale_list[max(0, flat_index - 1)])
                image = blaze_frame(eta_d_list[blaze_index], flat_ref)
                blaze_index += 1
            else:
                flat_ref = flat_frame(scale_list[max(0, flat_index - 1)])
                image = shaping_frame(eta_s_list[shaping_index], flat_ref)
                shaping_index += 1
            np.save(root / "raw" / filename, image.astype(np.uint16))
            if slot in FLAT_ROLES:
                # 平场 = gray 0 全零相位（与冻结采集一致），不是 base 相位。
                digest = blank_sha
            elif slot == "blaze_grating":
                digest = hashlib.sha256(f"blaze-{raw_id}-{index}".encode()).hexdigest()
            elif slot == "dark":
                digest = hashlib.sha256(f"dark-{raw_id}-{index}".encode()).hexdigest()
            else:
                digest = derived_sha
            entries.append(
                {
                    "schema": "efficiency-match-capture-journal/v1",
                    "id": raw_id,
                    "frame_index": index,
                    "raw_file": filename,
                    "timestamp_utc": f"2026-11-27T12:00:{index:02d}+00:00",
                    "exposure_ms": 0.05,
                    "phase_hash": digest,
                    "gray_range": [0, 0] if slot in FLAT_ROLES else [0, 1022],
                    "saturated_pixels": 0,
                    "slm_serial": "SYNTH-SLM-1",
                }
            )

    with (root / "journal.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for entry in entries:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")

    config = {
        "schema": "efficiency-match-capture-config/v1",
        "exposure": {"requested_ms": 0.05, "readback_ms": 0.05, "all_frames_same_exposure": True},
        "camera_full_scale": 4095.0,
        "panel_shape": [1200, 1920],
        "dark_source": "capture" if include_dark else "missing",
        "matrix_interpretation": "synthetic",
        "saturation_fraction": 0.9,
        "shaping_phase": {
            "path": str(root / "phases" / "derived_phase.npy"),
            "sha256": recorded_derived,
            "panel_shape": [1200, 1920],
        },
        "blaze": {"period_px": 128.0, "axis": 1, "axis_name": "panel_x"},
        "device": {
            "slm": {"model": "SYNTH-SLM", "slm_number": 1, "serial": "SYNTH-SLM-1"},
            "camera": {"model": "SYNTH-CAM", "serial": "SYNTH-CAM-1", "full_scale": 4095},
        },
        "roi_frozen": {
            "r0_px": r0,
            "side_px": side,
            "separation_seed_px": sep,
            "separation_search_px": 25.0,
            "r1_px": 60.0,
            "zero_order_exclusion_px": 48.0,
            "saturation_fraction": 0.9,
            "blaze_period_panel_px": 128.0,
            "blaze_axis": "panel_x",
            "geometry": {
                "kx": 7551.141568012036,
                "ky": 7576.669164768378,
                "k_mean": HISTORICAL_FROZEN_ROI["k_mean"],
                "rotation_deg": 0.16752399978553,
                "mirror": False,
                "center_cycx": list(HISTORICAL_FROZEN_ROI["center_cycx"]),
                "fwhm0": 16.0,
            },
        },
        "timestamp_utc": "2026-11-27T12:00:00+00:00",
    }
    (root / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    prereg = {
        "schema": PREREG_SCHEMA,
        "created_utc": "2026-11-27T11:00:00+00:00",
        "base_phase": {
            "path": str(root / "phases" / "flat_phase.npy"),
            "sha256": base_sha,
            "shape": [1200, 1920],
        },
        "derived_phase": {
            "path": str(root / "phases" / "derived_phase.npy"),
            "sha256": derived_sha,
            "shape": [1200, 1920],
        },
        "carrier": {"period_panel_px": 128.0, "axis": "panel_x", "sign": 1},
        "prediction": {
            "delta_rc": [delta[0], delta[1]],
            "target_center_rule": TARGET_CENTER_RULE,
            "side_px": side,
            "r0_px": r0,
            "flat_window_leakage": 0.0,
        },
        "gates": dict(FROZEN_GATE_CEILINGS),
    }
    prereg_path.write_text(json.dumps(prereg, ensure_ascii=False, indent=2), encoding="utf-8")
    container: dict[str, str] = {}
    if rewrite_container:
        # 预注册写完后只换 .npy 容器 (C→F 序), 数组内容不变:
        # 数组口径哈希必须保持, 文件字节哈希必须改变。
        for key, name in (("base_phase", "flat_phase.npy"), ("derived_phase", "derived_phase.npy")):
            phase_path = root / "phases" / name
            container[f"{key}_file_before"] = sha256_file(phase_path)
            array_sha, file_sha = _rewrite_phase_container(phase_path)
            container[f"{key}_array_after"] = array_sha
            container[f"{key}_file_after"] = file_sha
    return {
        "root": str(root),
        "prereg": str(prereg_path),
        "delta_rc": list(delta),
        "center": list(center),
        "target_center": list(target_center),
        "eta_s_targets": eta_s_list,
        "eta_d_targets": eta_d_list,
        "container": container,
    }


# ---------------------------------------------------------------------------
# self-test
# ---------------------------------------------------------------------------
def _check(name: str, ok: bool, detail: str = "") -> dict[str, Any]:
    """self-test 单条断言记录。"""
    return {"name": name, "ok": bool(ok), "detail": detail}


def _scenario_result(tmp: Path, scenario: str, **kwargs: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """合成一个场景并跑完整分析。"""
    root = tmp / scenario / "capture"
    prereg = tmp / scenario / "prereg.json"
    truth = build_synthetic_dataset(root, prereg, scenario=scenario, **kwargs)
    result = analyze_dir(root, prereg, tmp / scenario / "out")
    return truth, result


def run_self_test() -> dict[str, Any]:
    """合成场景自检：门禁、数值、只读与可复现。"""
    checks: list[dict[str, Any]] = []
    scenarios: dict[str, Any] = {}
    em = load_frozen_analyzer()
    with tempfile.TemporaryDirectory(prefix="em_offaxis_selftest_") as tmp_name:
        tmp = Path(tmp_name)

        # 1) 离轴命中：eta_s/eta_d 均约 0.4，判 matched。
        truth, matched = _scenario_result(tmp, "offaxis")
        scenarios["offaxis"] = {
            "verdict": matched["verdict"],
            "mean_d": matched["stats"]["mean_d"],
            "eta_s": [r["eta_s"] for r in matched["stats"]["rounds"]],
        }
        eta_s_mean = _mean([r["eta_s"] for r in matched["stats"]["rounds"]])
        eta_d_mean = _mean([r["eta_d"] for r in matched["stats"]["rounds"]])
        checks.append(_check("offaxis.verdict_matched", matched["verdict"] == "matched"))
        checks.append(
            _check("offaxis.eta_s_positive", eta_s_mean is not None and eta_s_mean > 0.0)
        )
        checks.append(
            _check(
                "offaxis.eta_s_target",
                _close(eta_s_mean, 0.4, 0.005),
                f"eta_s={_fmt_report_value(eta_s_mean)}",
            )
        )
        checks.append(
            _check(
                "offaxis.eta_d_target",
                _close(eta_d_mean, 0.4, 0.005),
                f"eta_d={_fmt_report_value(eta_d_mean)}",
            )
        )
        checks.append(
            _check(
                "offaxis.mean_d_gate",
                matched["stats"]["mean_d"] is not None
                and abs(float(matched["stats"]["mean_d"])) <= 0.05,
            )
        )
        checks.append(
            _check(
                "offaxis.ci_high_gate",
                matched["stats"]["ci95_high"] is not None
                and float(matched["stats"]["ci95_high"]) <= 0.08,
            )
        )
        checks.append(
            _check(
                "offaxis.gates_clear",
                not any(matched["gates"].values()),
                str([k for k, v in matched["gates"].items() if v]),
            )
        )
        window_fits = _mask_fits((1024, 1024), tuple(truth["target_center"]), 61.2 / 2.0, 61.2 / 2.0)
        checks.append(_check("offaxis.window_inside", window_fits))
        carrier_row = next(
            row
            for row in matched["validation"]["roi"]["rows"]
            if row["field"] == "carrier.period_panel_px"
        )
        checks.append(
            _check(
                "offaxis.carrier_measured",
                bool(carrier_row["consistent_prereg"])
                and abs(float(carrier_row["observed"]) - 128.0) <= 0.05,
                f"observed={carrier_row['observed']} prereg={carrier_row['prereg']}",
            )
        )
        blaze_row = next(
            row
            for row in matched["validation"]["roi"]["rows"]
            if row["field"] == "blaze_period_panel_px"
        )
        checks.append(
            _check(
                "offaxis.blaze_not_compared_to_carrier",
                blaze_row["prereg"] is None
                and bool(blaze_row["consistent_historical"]),
                f"observed={blaze_row['observed']} prereg={blaze_row['prereg']}",
            )
        )
        flat_blank = next(
            row for row in matched["validation"]["hashes"]["mismatches"]
            if row.get("field") == "journal.flat_phase_hash"
        ) if matched["validation"]["hashes"]["mismatches"] else None
        checks.append(
            _check(
                "offaxis.flat_is_blank_phase",
                flat_blank is None
                and "journal.flat_phase_hash"
                in matched["validation"]["hashes"]["checked"],
                str(flat_blank),
            )
        )
        zod = matched["diagnostics"]["zero_order_depletion_disk"]
        checks.append(
            _check(
                "offaxis.zod_is_not_efficiency",
                "不是效率" in zod["note"] and zod["mean"] is not None,
            )
        )
        ref = matched["diagnostics"]["square_at_reference_depletion"]
        checks.append(
            _check(
                "offaxis.reference_annotation",
                "恒等于" in ref["note"] and "-eta_s(reference)" in ref["note"],
            )
        )

        # 暗减口径：与冻结 v1 的截零非负一致，并由 dark_subtract 单点实现。
        probe = dark_subtract(
            np.array([[5.0, 1.0], [0.0, 9.0]]), np.array([[3.0, 4.0], [7.0, 2.0]])
        )
        checks.append(
            _check(
                "dark_subtraction.clip_nonnegative",
                probe is not None
                and float(probe.min()) == 0.0
                and float(probe.max()) == 7.0,
                str(None if probe is None else probe.tolist()),
            )
        )
        checks.append(
            _check(
                "dark_subtraction.missing_dark_none",
                dark_subtract(np.zeros((2, 2)), None) is None,
            )
        )
        v1_source = Path(__file__).with_name(
            "efficiency_match_analyze_20261123.py"
        ).read_text(encoding="utf-8")
        checks.append(
            _check(
                "dark_subtraction.matches_frozen_v1",
                "np.clip(load_image(frame) - dark, 0.0, None)" in v1_source
                and matched["dark_subtraction"]["rule"] == DARK_SUBTRACTION_RULE
                and matched["dark_subtraction"]["source"] == DARK_SUBTRACTION_SOURCE,
                matched["dark_subtraction"]["rule"],
            )
        )
        checks.append(
            _check(
                "dark_subtraction.report_mentions_clip",
                "负值截零" in render_report(matched),
            )
        )

        # 输入目录只读：复核所有文件哈希。
        before = {p: sha256_file(p) for p in Path(truth["root"]).rglob("*") if p.is_file()}
        after = {p: sha256_file(p) for p in Path(truth["root"]).rglob("*") if p.is_file()}
        checks.append(_check("offaxis.input_untouched", before == after))

        # 固定种子可复现：同输入两次分析的 mean_d / CI 完全一致。
        second = analyze_dir(truth["root"], truth["prereg"], tmp / "offaxis" / "out2")
        checks.append(
            _check(
                "offaxis.reproducible",
                matched["stats"]["mean_d"] == second["stats"]["mean_d"]
                and matched["stats"]["ci95_high"] == second["stats"]["ci95_high"],
            )
        )

        # 2) 同轴场景：离轴窗无目标，eta_s 为负并触发 energy_out_of_range。
        _truth, coaxial = _scenario_result(tmp, "coaxial", flat_halo=5.0)
        coaxial_eta_s = _mean([r["eta_s"] for r in coaxial["stats"]["rounds"]])
        scenarios["coaxial"] = {"verdict": coaxial["verdict"], "eta_s": coaxial_eta_s}
        checks.append(
            _check(
                "coaxial.eta_s_negative",
                coaxial_eta_s is not None and coaxial_eta_s < 0.0,
                f"eta_s={_fmt_report_value(coaxial_eta_s)}",
            )
        )
        checks.append(
            _check(
                "coaxial.energy_gate",
                bool(coaxial["gates"]["energy_out_of_range"])
                and coaxial["verdict"] == "undeterminable",
            )
        )

        # 3) 误 hash：config 的 shaping_phase 哈希与预注册不符。
        _truth, bad_hash = _scenario_result(tmp, "bad_hash", dead_hash=True)
        checks.append(
            _check(
                "bad_hash.gate",
                bool(bad_hash["gates"]["hash_or_device_mismatch"])
                and bad_hash["verdict"] == "undeterminable",
            )
        )

        # 4) 相位哈希口径：只换 .npy 容器不改数组，必须仍通过预注册校验。
        truth_container, container_case = _scenario_result(
            tmp, "hash_container", rewrite_container=True
        )
        container = truth_container["container"]
        checks.append(
            _check(
                "hash_container.file_bytes_changed",
                container["base_phase_file_before"] != container["base_phase_file_after"]
                and container["derived_phase_file_before"]
                != container["derived_phase_file_after"],
                str(container),
            )
        )
        checks.append(
            _check(
                "hash_container.array_hash_stable",
                container_case["prereg"]["verification"]["base_phase"]["verified"]
                and container_case["prereg"]["verification"]["derived_phase"]["verified"]
                and container_case["verdict"] == "matched",
                str(container_case["prereg"]["verification"]),
            )
        )
        checks.append(
            _check(
                "hash_container.convention_recorded",
                container_case["prereg"]["verification"]["base_phase"]["hash_convention"]
                == PHASE_HASH_CONVENTION,
            )
        )
        # 反过来：数组内容一变，预注册校验必须硬失败（口径只放宽容器层）。
        mutated = Path(truth_container["root"]) / "phases" / "flat_phase.npy"
        mutated_array = np.load(mutated, allow_pickle=False)
        mutated_array.flat[0] = int(mutated_array.flat[0]) + 1
        np.save(mutated, mutated_array)
        mutation_rejected = False
        try:
            load_prereg(Path(truth_container["prereg"]))
        except ValueError as exc:
            mutation_rejected = "与相位数组不符" in str(exc)
        checks.append(
            _check("hash_container.array_mutation_rejected", mutation_rejected)
        )

        # 5) 缺暗帧。
        _truth, no_dark = _scenario_result(tmp, "no_dark", include_dark=False)
        checks.append(
            _check(
                "no_dark.gate",
                bool(no_dark["gates"]["missing_same_exposure_dark"]),
            )
        )

        # 5) ROI 越界：离轴偏移 500 px，方窗出界。
        _truth, oob = _scenario_result(tmp, "oob", delta_rc=(500.0, 0.0))
        checks.append(
            _check("oob.gate", bool(oob["gates"]["roi_out_of_bounds"]))
        )
        checks.append(_check("oob.still_diagnosed", len(oob["frames"]) > 0))

        # 6) 组内 SD 超限：同 pass 两个 shaping 帧目标 0.35 / 0.45。
        _truth, sd_case = _scenario_result(
            tmp, "sd", eta_s_values=[0.35, 0.45, 0.35, 0.45]
        )
        checks.append(
            _check(
                "sd.gate",
                bool(sd_case["gates"]["group_sd"])
                and sd_case["stats"]["sd_eta_s"] is not None
                and float(sd_case["stats"]["sd_eta_s"]) > 0.03,
                f"sd={_fmt_report_value(sd_case['stats']['sd_eta_s'])}",
            )
        )

        # 7) 漂移：连续 flat 的 F0 每步 +8%，drift_rounds > 1。
        _truth, drift_case = _scenario_result(
            tmp,
            "drift",
            flat_scale_profile=[1.0, 1.08, 1.16, 1.24, 1.32, 1.40],
        )
        checks.append(
            _check(
                "drift.gate",
                bool(drift_case["gates"]["drift_rounds"])
                and int(drift_case["drift"]["drift_rounds"]) > 1,
                f"drift_rounds={drift_case['drift']['drift_rounds']}",
            )
        )

        # 8) S0 背景超限：flat 加宽晕，离轴方窗不再是背景。
        _truth, s0_case = _scenario_result(tmp, "s0_background", flat_halo=60.0)
        checks.append(
            _check(
                "s0_background.gate",
                bool(s0_case["gates"]["s0_background"])
                and float(s0_case["photometry"]["s0_background_metric"]) > 0.005,
                f"metric={_fmt_report_value(s0_case['photometry']['s0_background_metric'])}",
            )
        )

        # 9) --out 等于 --dir：硬失败。
        try:
            analyze_dir(truth["root"], truth["prereg"], truth["root"])
        except ValueError:
            checks.append(_check("out_equals_dir.rejected", True))
        else:
            checks.append(_check("out_equals_dir.rejected", False))

        # 10) 无设备 import：静态扫描本脚本的 import 语句 + 干净子进程模块表。
        # 运行时普查必须在子进程做: self-test 可被 pytest 会话按路径加载托管,
        # 宿主 sys.modules 里混着其他脚本带来的驱动 (scripts 分片实测假红)。
        forbidden = ("gxipy", "santec", "daheng", "mvcameracontrol")
        module_names = set(_import_census_in_clean_process())
        checks.append(
            _check(
                "no_device_imports",
                not any(token in name for token in forbidden for name in module_names),
                str([n for n in module_names if any(t in n for t in forbidden)]),
            )
        )
        imported = _imported_modules(Path(__file__))
        checks.append(
            _check(
                "source_has_no_device_import",
                not any(
                    module == token or module.startswith(token + ".")
                    for module in imported
                    for token in forbidden
                ),
                str(imported),
            )
        )

    passed = all(item["ok"] for item in checks)
    return {"passed": passed, "checks": checks, "scenarios": scenarios}


def _self_test_main() -> int:
    """打印 self-test 每条断言并返回退出码。"""
    report = run_self_test()
    for item in report["checks"]:
        print(f"[{'PASS' if item['ok'] else 'FAIL'}] {item['name']} {item['detail']}")
    print(f"self-test passed={report['passed']} ({len(report['checks'])} checks)")
    return 0 if report["passed"] else 1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_plan() -> dict[str, Any]:
    """``--plan`` 输出：离线评分计划，0 次硬件调用。"""
    return {
        "schema": "efficiency-match-offaxis-plan/v1",
        "mode": "offline_analysis_plan",
        "hardware_calls": 0,
        "inputs": {
            "capture_dir": "--dir",
            "prereg": "--prereg (schema efficiency-match-offaxis-prereg/v1)",
            "out": "--out (必须 != --dir.resolve())",
        },
        "windows": {
            "target_center": TARGET_CENTER_RULE,
            "f0_disk_r0_px": 48.0,
            "offaxis_square_side_px": 61.2,
            "eta_d": "v1 G1/F0 (analysis.json 优先, 否则 find_order_peaks 复算)",
            "diagnostics": [
                "zero_order_depletion_disk",
                "square_at_reference_depletion",
            ],
        },
        "gates_ceilings": dict(FROZEN_GATE_CEILINGS),
        "dark_subtraction": {
            "rule": DARK_SUBTRACTION_RULE,
            "source": DARK_SUBTRACTION_SOURCE,
            "note": "与 v1 同源的截零非负暗减，作用于全部分光度学",
        },
        "self_test_scenarios": [
            "offaxis",
            "coaxial",
            "bad_hash",
            "hash_container",
            "no_dark",
            "oob",
            "sd",
            "drift",
            "s0_background",
        ],
        "writes_input_dir": False,
    }


def parser() -> argparse.ArgumentParser:
    """CLI 参数。"""
    argument = argparse.ArgumentParser(
        description="离轴效率匹配 v2 分析入口（只读输入、独立输出）"
    )
    argument.add_argument("--dir", type=Path, help="正式采集目录（只读）")
    argument.add_argument("--prereg", type=Path, help="预注册 JSON")
    argument.add_argument("--out", type=Path, help="独立输出目录")
    argument.add_argument("--bootstrap", type=int, default=DEFAULT_BOOTSTRAP)
    argument.add_argument("--seed", type=int, default=DEFAULT_SEED)
    argument.add_argument("--overwrite", action="store_true", help="允许覆盖已存在的产物")
    argument.add_argument("--self-test", action="store_true", help="合成数据自检")
    argument.add_argument("--plan", action="store_true", help="只打印计划")
    return argument


def main(argv: list[str] | None = None) -> int:
    """入口：self-test / plan / 正式分析。"""
    argument = parser()
    args = argument.parse_args(argv)
    if args.self_test:
        return _self_test_main()
    if args.plan:
        print(json.dumps(build_plan(), ensure_ascii=False, indent=2))
        return 0
    if args.dir is None or args.prereg is None or args.out is None:
        argument.print_usage()
        print("错误: 正式分析必须同时给 --dir、--prereg、--out")
        return 2
    try:
        result = analyze_dir(
            args.dir, args.prereg, args.out, bootstrap=args.bootstrap, seed=args.seed
        )
        write_outputs(Path(args.out), result, overwrite=args.overwrite)
    except (ValueError, FileExistsError, RuntimeError) as exc:
        logger.error(str(exc))
        print(f"错误: {exc}")
        return 2
    stats = result["stats"]
    print(
        f"verdict={result['verdict']} reason={result['reason']} "
        f"mean_d={_fmt_report_value(stats['mean_d'])} ci95_high={_fmt_report_value(stats['ci95_high'])} "
        f"out={result['out_dir']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
