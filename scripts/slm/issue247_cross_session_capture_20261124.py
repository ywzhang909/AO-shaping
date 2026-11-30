"""Issue #247 跨会话独立复现采集中控（3 次独立 open/close，绝不并行）。

为什么需要这个脚本
------------------
``scripts/slm/issue247_geometry_capture_20261120.py --plan reproduction`` 会在
**同一个 SLM open/close 周期**内把 23 个归因图样按 r1(冻结)/r2(反序)/r3(冻结)
各采一遍（69 个唯一 id × 4 帧 = 276 帧）。这只能证明「同窗口内重复」，不能证明
「跨会话独立复现」：设备重新独占、驱动重新初始化、光路重新预检之后，同一计划是否
仍给出同一份帧，需要三次真正独立的会话。

本脚本只做一件事：把该计划拆成 3 个独立会话，逐个**串行**调用现有采集脚本一次。

契约
----
* 会话: ``s1/r1``、``s2/r2``、``s3/r3``。每次调用都是
  ``--plan reproduction --execute``，**不传** ``--patterns``（整份 69 图样计划），
  各自独立的**全新** ``--out`` 目录、独立 ``--wait-until-idle 1800``；exposure /
  settle / tilt-period / focus-d 由本脚本统一钉住，三次逐字相同。默认值取预注册
  ``docs/dev/hw_window_20261124_issue247_cross_session_prereg.md`` §2 的冻结值：
  曝光 ``0.04 ms``（采集脚本自身默认是 ``0.05 ms``，这里**显式覆盖**，不靠它）、
  每个图样 settle ``0.8 s``、tilt 周期 ``128 px``、聚焦补偿 ``D = 0 m^-1``。
* 会话之间串行等待 ``--inter-session-settle-s``（默认 60 s，**预注册冻结下限**：
  只能向上放宽，传更小值直接拒绝），**绝不并行**。
* 每个会话跑之前必须由操作者提供**该会话自己的**六步光路预检目录
  (``--probe-dir``，按 s1/s2/s3 顺序给 3 次)。采集脚本自身**没有** ``--probe-dir``
  （已核对 CLI：只有 ``--plan``/``--patterns``/``--out``/``--execute``/
  ``--exposure-ms``/``--settle-s``/``--tilt-period-px``/``--focus-d-m1``/
  ``--saturation-fraction``/``--wait-until-idle``/``--slm-number``/
  ``--wavelength-nm``/``--cam-id``/``--self-test``），所以本脚本**不伪造透传**，
  而是自己校验：``<probe-dir>/optical_path_probe.json`` 存在、
  ``verdict.state == "ok"``、``verdict.exit_code``（若存在）== 0；冻结曝光须落在
  预检解析出的 ``ladder_summary.usable_window_ms`` 窗口内（预注册 §2「预检」）；
  并且探针目录路径与探针文件 SHA-256 在三次会话间**唯一**（拒绝复用）。
* 任一会话失败 / 未正常释放就**立即停**：不重试、不跑下一会话。校验每会话的退出码、
  ``released.json`` 的 ``closed_normally``/``lock_released``/``slm_closed``/
  ``camera_closed``、``summary.json`` 的 ``n_frames == 276``，以及三次会话的
  plan SHA 一致。
* 输出 ``<out-root>/cross_session_manifest.json``：每会话的命令、起止时间、退出码、
  设备释放证据、plan SHA、预检目录与 SHA-256、会话间隔、失败原因。**只写这一个
  清单**，绝不往任何采集目录里写文件，也不改原始数据。

边界（必须写清）
----------------
* 本脚本**只实现跨会话采集**。三次采集是否互相一致、差异落在哪一层，判定口径由
  **后续离线检查脚本**负责；采集成功**不等于**算法收益，也不构成任何根因定位。
* 预检记录若没有内嵌会话标识（``session``/``session_id``/``out``/``out_dir`` 等），
  本脚本只能保证探针目录与文件在三次会话间唯一（路径 + SHA-256），**无法证明**
  该记录由本次会话产出；该边界写进清单的 ``caveats``，需操作者人工核对。
* 预检记录若没有 ``ladder_summary.usable_window_ms``（例如旧版/裁剪过的记录），
  冻结曝光与可用窗口的核对无从进行：本脚本**不因此硬失败**，但会把
  ``probe_usable_window_ms`` 记成 ``null``，需操作者自行确认 0.04 ms 落在窗口内。
* 不关联/关闭 issue，不 push。

硬件纪律（``docs/dev/hardware_discipline.md``）
----------------------------------------------
真正跑起来时，占设备的是**被调用的现有采集脚本**：每次会话各自 open/close SLM 与
相机。按纪律，占用前后都必须在回复里报告（占用了什么设备、做了什么、何时释放、
是否正常关闭）。本脚本自身不 import 任何驱动、不连接设备；``--dry-run`` 只打印
命令，不建目录、不 sleep、不调用 runner。

用法
----
只预览（不占设备）::

    python scripts/slm/issue247_cross_session_capture_20261124.py --dry-run \
        --out-root data/debug/issue247_cross_session_20261124

真正执行（三次预检目录按 s1/s2/s3 顺序）::

    python scripts/slm/issue247_cross_session_capture_20261124.py \
        --out-root data/debug/issue247_cross_session_20261124 \
        --probe-dir data/debug/optical_path_probe/<s1 戳> \
        --probe-dir data/debug/optical_path_probe/<s2 戳> \
        --probe-dir data/debug/optical_path_probe/<s3 戳> \
        --inter-session-settle-s 60
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shlex
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
CAPTURE_SCRIPT = ROOT / "scripts" / "slm" / "issue247_geometry_capture_20261120.py"

MANIFEST_SCHEMA = "issue247-cross-session-manifest/v1"
MANIFEST_NAME = "cross_session_manifest.json"
SESSION_PLAN_NAME = "reproduction"

#: 三次会话: (session_id, round_id)。--plan reproduction 本身就会产出 r1/r2/r3，
#: 这里把「一次 open/close 采一轮」固定成「一次会话只采它自己那一轮」。
SESSIONS: tuple[tuple[str, str], ...] = (("s1", "r1"), ("s2", "r2"), ("s3", "r3"))
ROUND_IDS: tuple[str, ...] = tuple(round_id for _, round_id in SESSIONS)

EXPECTED_N_PATTERNS = 69
EXPECTED_N_FRAMES = 276
FRAMES_PER_PATTERN = 4

DEFAULT_INTER_SESSION_SETTLE_S = 60.0
#: 预注册冻结的下限（docs/dev/hw_window_20261124_issue247_cross_session_prereg.md §2
#: 「会话间隔」）：背对背开关 SLM 驱动板可能假死，间隔只能向上放宽，不能缩短。
MIN_INTER_SESSION_SETTLE_S = 60.0
# 下面五项与预注册 §2 的冻结值一致（测试逐项锁死），避免中控脚本与采集脚本各自的
# 默认值在同一个 campaign 里混用两种口径。注意曝光 0.04 ms 是**预注册冻结值**，
# 与采集脚本自身默认的 0.05 ms 不同：本脚本显式覆盖，绝不依赖采集脚本默认值。
DEFAULT_EXPOSURE_MS = 0.04
DEFAULT_SETTLE_S = 0.8
DEFAULT_TILT_PERIOD_PX = 128.0
DEFAULT_FOCUS_D_M1 = 0.0
DEFAULT_SATURATION_FRACTION = 0.9
DEFAULT_WAIT_IDLE_S = 1800.0
DEFAULT_SLM_NUMBER = 1
DEFAULT_WAVELENGTH_NM = 1064
DEFAULT_CAM_ID = 0

PROBE_RECORD_NAME = "optical_path_probe.json"
PROBE_OK_STATE = "ok"
PROBE_MARKER_KEYS: tuple[str, ...] = ("session", "session_id", "out", "out_dir")

SCOPE_NOTE = (
    "本清单只记录三次独立 open/close 会话的采集是否完整执行（命令、时序、退出码、"
    "设备释放证据、plan SHA、预检目录）。跨会话一致性/可复现性的判定口径由后续"
    "离线检查脚本负责：采集成功不等于算法收益，也不构成任何根因定位。"
)
LINKAGE_CAVEAT = (
    "probe linkage: 若预检记录未内嵌会话标识，本脚本只能保证探针目录与探针文件在"
    "三次会话间唯一（路径 + SHA-256），无法证明该记录由本会话产出；该边界需操作者"
    "人工核对。"
)
REUSE_CAVEAT = (
    "任一会话的预检目录路径或预检记录 SHA-256 与前序会话重复即硬失败（拒绝复用）；"
    "预检目录缺失、verdict 非 ok 或 exit_code 非 0 时不调用采集脚本，也不跑后续会话。"
)

PRINT = print  # 唯一允许的 stdout 出口（plan/dry-run 打印，仓库约定）

SessionRunner = Callable[[Sequence[str], Path | None], int]
Sleeper = Callable[[float], None]


@dataclass(frozen=True)
class Invocation:
    """一次独立会话的完整调用计划（纯数据，可离线断言）。"""

    session_id: str
    round_id: str
    order: int
    out: Path
    probe_dir: Path | None
    command: tuple[str, ...]


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------
def utc_now() -> str:
    """UTC 秒级时间戳（manifest 用）。"""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _num(value: float) -> str:
    """把浮点参数写成 CLI 可读的最短形式（1800.0 -> "1800"，0.05 -> "0.05"）。"""
    return f"{float(value):g}"


def sha256_file(path: Path) -> str:
    """文件字节的 SHA-256（预检记录唯一性/证据用）。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plan_digest(plan: dict[str, Any]) -> str:
    """plan.json 的**会话不变量**摘要。

    计划里 ``out``/时间戳逐会话不同，不能整份哈希；这里只取跨会话必须逐字相同的
    部分（计划名、图样 id 顺序、每图样相位摘要、帧数、reproduction 元数据、聚焦
    组合相位摘要），排序后做规范 JSON 的 SHA-256。离线检查器按同一口径复算即可。
    """
    patterns = plan.get("patterns")
    phase_hashes: list[Any] = []
    if isinstance(patterns, list):
        phase_hashes = [
            p.get("phase_sha256") if isinstance(p, dict) else None for p in patterns
        ]
    focus = plan.get("focus_compensation")
    composed = focus.get("composed_gray_sha256") if isinstance(focus, dict) else None
    keep = {
        "schema": plan.get("schema"),
        "plan_name": plan.get("plan_name"),
        "pattern_ids": plan.get("pattern_ids"),
        "pattern_phase_sha256": phase_hashes,
        "frames_per_pattern": plan.get("frames_per_pattern"),
        "n_frames_expected": plan.get("n_frames_expected"),
        "reproduction": plan.get("reproduction"),
        "composed_gray_sha256": composed,
    }
    blob = json.dumps(
        keep, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _load_json(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    """读 JSON: 成功返回 (payload, None)，失败返回 (None, 原因)。"""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, "missing"
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"unreadable: {exc}"
    if not isinstance(payload, dict):
        return None, "not a JSON object"
    return payload, None


def _as_int(value: Any) -> int | None:
    """宽松转 int：外部产物字段可能缺失/是字符串，转换失败一律当「不符」。"""
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# 1) 调用规划（纯函数，无副作用）
# ---------------------------------------------------------------------------
def build_invocations(args: argparse.Namespace) -> list[Invocation]:
    """把 CLI 解析结果展开成 3 条**串行**调用（不建目录、不占设备）。

    每条命令都显式给出 ``--plan reproduction`` 且**不含** ``--patterns``：整份
    69 图样计划必须完整跑，否则「三次独立会话」不可比。``--probe-dir`` 不进入
    命令（采集脚本没有该参数），只在本脚本里校验。
    """
    out_root_raw = getattr(args, "out_root", None)
    if out_root_raw is None:
        raise ValueError("--out-root is required")
    out_root = Path(out_root_raw).resolve()

    probe_raw = list(getattr(args, "probe_dir", None) or [])
    if probe_raw and len(probe_raw) != len(SESSIONS):
        raise ValueError(
            f"--probe-dir must be given exactly {len(SESSIONS)} times "
            f"(one per session, order s1/s2/s3), got {len(probe_raw)}"
        )
    probe_dirs = [Path(p).expanduser().resolve() for p in probe_raw]

    capture_script = Path(getattr(args, "capture_script", CAPTURE_SCRIPT)).resolve()
    python = str(getattr(args, "python", sys.executable))

    invocations: list[Invocation] = []
    for index, (session_id, round_id) in enumerate(SESSIONS):
        out = (out_root / f"{session_id}_{round_id}").resolve()
        command = (
            python,
            str(capture_script),
            "--plan",
            SESSION_PLAN_NAME,
            "--out",
            str(out),
            "--execute",
            "--exposure-ms",
            _num(getattr(args, "exposure_ms", DEFAULT_EXPOSURE_MS)),
            "--settle-s",
            _num(getattr(args, "settle_s", DEFAULT_SETTLE_S)),
            "--tilt-period-px",
            _num(getattr(args, "tilt_period_px", DEFAULT_TILT_PERIOD_PX)),
            "--focus-d-m1",
            _num(getattr(args, "focus_d_m1", DEFAULT_FOCUS_D_M1)),
            "--saturation-fraction",
            _num(getattr(args, "saturation_fraction", DEFAULT_SATURATION_FRACTION)),
            "--wait-until-idle",
            _num(getattr(args, "wait_until_idle", DEFAULT_WAIT_IDLE_S)),
            "--slm-number",
            str(int(getattr(args, "slm_number", DEFAULT_SLM_NUMBER))),
            "--wavelength-nm",
            str(int(getattr(args, "wavelength_nm", DEFAULT_WAVELENGTH_NM))),
            "--cam-id",
            str(int(getattr(args, "cam_id", DEFAULT_CAM_ID))),
        )
        invocations.append(
            Invocation(
                session_id=session_id,
                round_id=round_id,
                order=index + 1,
                out=out,
                probe_dir=probe_dirs[index] if probe_dirs else None,
                command=command,
            )
        )
    return invocations


def manifest_path_for(args: argparse.Namespace) -> Path:
    """清单路径：默认 ``<out-root>/cross_session_manifest.json``，可用 --manifest 覆盖。"""
    explicit = getattr(args, "manifest", None)
    if explicit is not None:
        return Path(explicit).expanduser().resolve()
    out_root = Path(getattr(args, "out_root")).resolve()
    return out_root / MANIFEST_NAME


# ---------------------------------------------------------------------------
# 2) 预检目录校验（六步光路预检的 verdict，不伪造透传）
# ---------------------------------------------------------------------------
def _session_markers(payload: dict[str, Any]) -> dict[str, str]:
    """收集预检记录里可能存在的会话/输出标识（顶层 + config/device 子块）。"""
    markers: dict[str, str] = {}
    scopes: list[tuple[str, Any]] = [
        ("", payload),
        ("config", payload.get("config")),
        ("device", payload.get("device")),
    ]
    for scope_name, scope in scopes:
        if not isinstance(scope, dict):
            continue
        for key in PROBE_MARKER_KEYS:
            value = scope.get(key)
            if isinstance(value, str) and value.strip():
                name = key if not scope_name else f"{scope_name}.{key}"
                markers[name] = value.strip()
    return markers


def _marker_matches(
    value: str, *, session_id: str, out: Path, probe_dir: Path
) -> bool:
    """标识是否指向本会话（会话名 / 采集输出目录 / 预检目录 / 末级目录名）。"""
    if value.lower() == session_id.lower():
        return True
    try:
        path = Path(value).expanduser()
    except (OSError, ValueError):
        return False
    try:
        if path.resolve() in {out.resolve(), probe_dir.resolve()}:
            return True
    except OSError:
        pass
    return path.name.lower() == session_id.lower()


def inspect_probe(
    probe_dir: Path | None,
    *,
    session_id: str,
    out: Path,
    exposure_ms: float | None = None,
    seen_paths: set[Path] | None = None,
    seen_digests: set[str] | None = None,
) -> dict[str, Any]:
    """校验一次会话的六步光路预检证据；返回证据 + ``problems`` 列表。

    ``seen_paths``/``seen_digests`` 传入时同时做跨会话唯一性检查（``None`` 表示只做
    单会话复核，例如会话开跑前的再次核对）。``exposure_ms`` 给出时，还会核对预注册
    冻结曝光是否落在预检**解析出的可用曝光窗口**内（预注册 §2「预检」一条）。
    """
    evidence: dict[str, Any] = {
        "probe_dir": None if probe_dir is None else str(probe_dir),
        "probe_record": None,
        "probe_sha256": None,
        "verdict_state": None,
        "verdict_exit_code": None,
        "usable_window_ms": None,
        "recommended_exposure": None,
        "exposure_ms": None if exposure_ms is None else float(exposure_ms),
        "linkage": "missing",
        "markers": {},
        "problems": [],
    }
    problems: list[str] = evidence["problems"]

    if probe_dir is None:
        problems.append("probe_dir_not_provided")
        return evidence

    resolved = probe_dir.expanduser().resolve()
    evidence["probe_dir"] = str(resolved)
    if not resolved.is_dir():
        problems.append(f"probe_dir_missing: {resolved}")
        return evidence
    if resolved == out.resolve():
        problems.append(f"probe_dir_equals_session_out: {resolved}")

    record_path = resolved / PROBE_RECORD_NAME
    evidence["probe_record"] = str(record_path)
    if not record_path.is_file():
        problems.append(f"probe_record_missing: {record_path}")
        return evidence

    digest = sha256_file(record_path)
    evidence["probe_sha256"] = digest
    payload, load_error = _load_json(record_path)
    if payload is None:
        problems.append(f"probe_record_unreadable: {load_error}")
        return evidence

    verdict = payload.get("verdict")
    if not isinstance(verdict, dict):
        problems.append("probe_verdict_missing")
    else:
        state = verdict.get("state")
        exit_code = verdict.get("exit_code")
        evidence["verdict_state"] = state
        evidence["verdict_exit_code"] = exit_code
        if state != PROBE_OK_STATE:
            problems.append(f"probe_verdict_not_ok: {state!r}")
        parsed_exit = _as_int(exit_code)
        if exit_code is not None and parsed_exit != 0:
            problems.append(f"probe_verdict_exit_code: {exit_code!r}")

    ladder_summary = payload.get("ladder_summary")
    if isinstance(ladder_summary, dict):
        raw_window = ladder_summary.get("usable_window_ms")
        window: list[float] | None = None
        if isinstance(raw_window, list) and raw_window:
            try:
                window = [float(v) for v in raw_window]
            except (TypeError, ValueError):
                window = None
        evidence["usable_window_ms"] = window
        evidence["recommended_exposure"] = ladder_summary.get("recommended_exposure")
        if exposure_ms is not None and window is not None:
            lo, hi = min(window), max(window)
            frozen = float(exposure_ms)
            if not (lo - 1e-9 <= frozen <= hi + 1e-9):
                problems.append(
                    f"exposure_ms_outside_probe_usable_window: {frozen:g} "
                    f"not in [{lo:g}, {hi:g}] (re-probe with a ladder that "
                    f"includes the frozen exposure)"
                )

    markers = _session_markers(payload)
    evidence["markers"] = markers
    if markers:
        matched = any(
            _marker_matches(value, session_id=session_id, out=out, probe_dir=resolved)
            for value in markers.values()
        )
        evidence["linkage"] = "embedded" if matched else "mismatch"
        if not matched:
            problems.append(f"probe_session_mismatch: {markers}")
    else:
        evidence["linkage"] = "unverified"

    if seen_paths is not None:
        if resolved in seen_paths:
            problems.append(f"probe_dir_reused: {resolved}")
        seen_paths.add(resolved)
    if seen_digests is not None:
        if digest in seen_digests:
            problems.append(f"probe_record_reused: {digest}")
        seen_digests.add(digest)
    return evidence


# ---------------------------------------------------------------------------
# 3) 会话产物校验（退出码之外，还要看帧数 / plan SHA / 释放字段）
# ---------------------------------------------------------------------------
def inspect_session_output(
    out: Path,
    *,
    expected_plan_sha256: str | None = None,
) -> dict[str, Any]:
    """只读校验一次会话的落盘产物，返回证据 + ``problems``。

    期望值来自预注册计划：``--plan reproduction`` = 69 唯一图样 × 4 帧 = 276 帧，
    成功状态 ``ok``，``released.json`` 三个关闭字段 + ``closed_normally`` 全为真。
    """
    artifacts: dict[str, Any] = {
        "out": str(out),
        "plan_sha256": None,
        "n_patterns": None,
        "n_frames": None,
        "n_frames_on_disk": None,
        "release_evidence": None,
        "problems": [],
    }
    problems: list[str] = artifacts["problems"]

    if not out.is_dir():
        problems.append(f"out_missing: {out}")
        return artifacts

    plan, plan_error = _load_json(out / "plan.json")
    if plan is None:
        problems.append(f"plan_json_{plan_error}: {out / 'plan.json'}")
    else:
        digest = plan_digest(plan)
        artifacts["plan_sha256"] = digest
        if plan.get("plan_name") != SESSION_PLAN_NAME:
            problems.append(f"plan_name_not_{SESSION_PLAN_NAME}: {plan.get('plan_name')!r}")
        pattern_ids = plan.get("pattern_ids")
        n_patterns = len(pattern_ids) if isinstance(pattern_ids, list) else None
        artifacts["n_patterns"] = n_patterns
        if n_patterns != EXPECTED_N_PATTERNS:
            problems.append(f"n_patterns={n_patterns} expected {EXPECTED_N_PATTERNS}")
        elif len(set(pattern_ids)) != EXPECTED_N_PATTERNS:
            problems.append("pattern_ids_not_unique")
        frames_per_pattern = plan.get("frames_per_pattern")
        if isinstance(frames_per_pattern, dict):
            bad = {
                key: value
                for key, value in frames_per_pattern.items()
                if _as_int(value) != FRAMES_PER_PATTERN
            }
            if bad:
                problems.append(
                    f"frames_per_pattern_not_{FRAMES_PER_PATTERN}: {len(bad)} entries"
                )
        if plan.get("n_frames_expected") != EXPECTED_N_FRAMES:
            problems.append(
                f"n_frames_expected={plan.get('n_frames_expected')} "
                f"expected {EXPECTED_N_FRAMES}"
            )
        reproduction = plan.get("reproduction")
        if isinstance(reproduction, dict):
            rounds = reproduction.get("rounds")
            if isinstance(rounds, list) and tuple(rounds) != ROUND_IDS:
                problems.append(f"reproduction_rounds={rounds} expected {list(ROUND_IDS)}")
            n_unique = reproduction.get("n_unique_patterns")
            if n_unique is not None and _as_int(n_unique) != EXPECTED_N_PATTERNS:
                problems.append(
                    f"reproduction_n_unique_patterns={n_unique} "
                    f"expected {EXPECTED_N_PATTERNS}"
                )
        if expected_plan_sha256 is not None and digest != expected_plan_sha256:
            problems.append(
                f"plan_sha256_mismatch: {digest} != {expected_plan_sha256}"
            )

    frames_dir = out / "frames"
    if not frames_dir.is_dir():
        problems.append(f"frames_dir_missing: {frames_dir}")
    else:
        on_disk = len(list(frames_dir.glob("*.npy")))
        artifacts["n_frames_on_disk"] = on_disk
        if on_disk != EXPECTED_N_FRAMES:
            problems.append(f"frames_on_disk={on_disk} expected {EXPECTED_N_FRAMES}")

    summary, summary_error = _load_json(out / "summary.json")
    if summary is None:
        problems.append(f"summary_json_{summary_error}: {out / 'summary.json'}")
    else:
        n_frames = summary.get("n_frames")
        artifacts["n_frames"] = n_frames
        if n_frames != EXPECTED_N_FRAMES:
            problems.append(f"summary_n_frames={n_frames} expected {EXPECTED_N_FRAMES}")
        if summary.get("status") != PROBE_OK_STATE:
            problems.append(f"summary_status={summary.get('status')!r} expected 'ok'")
        settings = summary.get("capture_settings")
        if isinstance(settings, dict):
            settings_plan = settings.get("plan_name")
            if settings_plan not in (None, SESSION_PLAN_NAME):
                problems.append(f"summary_plan_name={settings_plan!r}")

    release, release_error = _load_json(out / "released.json")
    if release is None:
        problems.append(f"released_json_{release_error}: {out / 'released.json'}")
    else:
        evidence = {
            "closed_normally": release.get("closed_normally"),
            "lock_released": release.get("lock_released"),
            "slm_closed": release.get("slm_closed"),
            "camera_closed": release.get("camera_closed"),
            "slm_flat_gray0": release.get("slm_flat_gray0"),
            "acquired_at_utc": release.get("acquired_at_utc"),
            "finished_utc": release.get("finished_utc"),
            "status": release.get("status"),
            "error": release.get("error"),
        }
        artifacts["release_evidence"] = evidence
        for field in ("closed_normally", "lock_released", "slm_closed", "camera_closed"):
            if evidence[field] is not True:
                problems.append(f"release_{field}={evidence[field]!r}")
        if evidence["error"] is not None:
            problems.append(f"release_error={evidence['error']!r}")
    return artifacts


# ---------------------------------------------------------------------------
# 4) 清单
# ---------------------------------------------------------------------------
def _manifest_skeleton(args: argparse.Namespace) -> dict[str, Any]:
    """清单骨架（顶层字段固定，便于离线检查器按 schema 读取）。"""
    return {
        "schema": MANIFEST_SCHEMA,
        "created_utc": utc_now(),
        "finished_utc": None,
        "dry_run": False,
        "script": str(Path(__file__).resolve()),
        "capture_script": str(Path(getattr(args, "capture_script", CAPTURE_SCRIPT)).resolve()),
        "plan_name": SESSION_PLAN_NAME,
        "expected_patterns": EXPECTED_N_PATTERNS,
        "expected_frames": EXPECTED_N_FRAMES,
        "inter_session_settle_s": float(
            getattr(args, "inter_session_settle_s", DEFAULT_INTER_SESSION_SETTLE_S)
        ),
        "capture_settings": {
            "exposure_ms": float(getattr(args, "exposure_ms", DEFAULT_EXPOSURE_MS)),
            "settle_s": float(getattr(args, "settle_s", DEFAULT_SETTLE_S)),
            "tilt_period_px": float(
                getattr(args, "tilt_period_px", DEFAULT_TILT_PERIOD_PX)
            ),
            "focus_d_m1": float(getattr(args, "focus_d_m1", DEFAULT_FOCUS_D_M1)),
            "saturation_fraction": float(
                getattr(args, "saturation_fraction", DEFAULT_SATURATION_FRACTION)
            ),
            "wait_until_idle_s": float(
                getattr(args, "wait_until_idle", DEFAULT_WAIT_IDLE_S)
            ),
            "slm_number": int(getattr(args, "slm_number", DEFAULT_SLM_NUMBER)),
            "wavelength_nm": int(getattr(args, "wavelength_nm", DEFAULT_WAVELENGTH_NM)),
            "cam_id": int(getattr(args, "cam_id", DEFAULT_CAM_ID)),
        },
        "expected_plan_sha256": getattr(args, "expect_plan_sha256", None),
        "plan_sha256": None,
        "sessions": [],
        "completed_sessions": 0,
        "stopped_early": False,
        "failure": None,
        "scope_note": SCOPE_NOTE,
        "caveats": [REUSE_CAVEAT, LINKAGE_CAVEAT],
    }


def _session_record(
    item: Invocation,
    probe: dict[str, Any],
    *,
    settle_before_s: float,
) -> dict[str, Any]:
    """单会话记录（先建后填，未跑到的会话也留在清单里并标 not_run）。"""
    return {
        "session_id": item.session_id,
        "round_id": item.round_id,
        "order": item.order,
        "out": str(item.out),
        "probe_dir": probe["probe_dir"],
        "probe_record": probe["probe_record"],
        "probe_sha256": probe["probe_sha256"],
        "probe_verdict_state": probe["verdict_state"],
        "probe_verdict_exit_code": probe["verdict_exit_code"],
        "probe_usable_window_ms": probe["usable_window_ms"],
        "probe_recommended_exposure": probe["recommended_exposure"],
        "frozen_exposure_ms": probe["exposure_ms"],
        "probe_linkage": probe["linkage"],
        "probe_markers": dict(probe["markers"]),
        "probe_problems": list(probe["problems"]),
        "command": list(item.command),
        "settle_before_s": settle_before_s,
        "status": "planned",
        "started_utc": None,
        "finished_utc": None,
        "elapsed_s": None,
        "exit_code": None,
        "n_frames": None,
        "n_frames_on_disk": None,
        "n_patterns": None,
        "plan_sha256": None,
        "release_evidence": None,
        "artifact_problems": [],
        "ok": False,
        "failure_reason": None,
    }


def _write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    """写清单（只此一处落盘；父目录是 out-root，绝不是任何采集目录）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# 5) 顺序执行
# ---------------------------------------------------------------------------
def _subprocess_runner(command: Sequence[str], cwd: Path | None) -> int:
    """默认 runner：真跑采集脚本，输出直通控制台（不捕获，便于现场盯屏）。"""
    completed = subprocess.run(
        list(command),
        cwd=None if cwd is None else str(cwd),
        check=False,
    )
    return int(completed.returncode)


def run_sessions(
    args: argparse.Namespace,
    *,
    runner: SessionRunner | None = None,
    sleep: Sleeper = time.sleep,
    invocations: list[Invocation] | None = None,
) -> int:
    """顺序执行 3 个独立会话；任一会话失败即停，返回 0/1/2。

    返回码：0 = 三个会话全部通过；1 = 某个会话失败/未正常释放（已写入清单）；
    2 = 配置或预检前置条件不满足（**未调用任何采集脚本**）。
    """
    run = runner if runner is not None else _subprocess_runner
    items = invocations if invocations is not None else build_invocations(args)
    manifest = _manifest_skeleton(args)
    manifest_path = manifest_path_for(args)

    capture_script = Path(manifest["capture_script"])
    settle_s = float(manifest["inter_session_settle_s"])
    config_problems: list[str] = []
    if not capture_script.is_file():
        config_problems.append(f"capture_script_missing: {capture_script}")
    # 预注册冻结下限在 main() 之外再兜一次：直接调 run_sessions() 也不能绕过。
    if not math.isfinite(settle_s) or settle_s < MIN_INTER_SESSION_SETTLE_S:
        config_problems.append(
            f"inter_session_settle_s={settle_s:g} below prereg minimum "
            f"{MIN_INTER_SESSION_SETTLE_S:g}s"
        )
    if config_problems:
        manifest["stopped_early"] = True
        manifest["failure"] = {
            "stage": "config",
            "problems": config_problems,
        }
        manifest["sessions"] = [
            _session_record(
                item,
                inspect_probe(
                    item.probe_dir,
                    session_id=item.session_id,
                    out=item.out,
                    exposure_ms=float(
                        getattr(args, "exposure_ms", DEFAULT_EXPOSURE_MS)
                    ),
                ),
                settle_before_s=0.0,
            )
            for item in items
        ]
        for record in manifest["sessions"]:
            record["status"] = "not_run"
            record["failure_reason"] = f"skipped: config failure ({'; '.join(config_problems)})"
        manifest["finished_utc"] = utc_now()
        _write_manifest(manifest_path, manifest)
        return 2

    # --- 预检前置校验：三次全部合格才允许第一次 open/close ---
    seen_paths: set[Path] = set()
    seen_digests: set[str] = set()
    frozen_exposure = float(getattr(args, "exposure_ms", DEFAULT_EXPOSURE_MS))
    records: list[dict[str, Any]] = []
    for index, item in enumerate(items):
        probe = inspect_probe(
            item.probe_dir,
            session_id=item.session_id,
            out=item.out,
            exposure_ms=frozen_exposure,
            seen_paths=seen_paths,
            seen_digests=seen_digests,
        )
        settle_before_s = (
            0.0 if index == 0 else max(0.0, float(args.inter_session_settle_s))
        )
        records.append(_session_record(item, probe, settle_before_s=settle_before_s))

    preflight_problems = [
        {"session_id": record["session_id"], "problem": problem}
        for record in records
        for problem in record["probe_problems"]
    ]
    if preflight_problems:
        for record in records:
            if record["probe_problems"]:
                record["status"] = "preflight_failed"
                record["failure_reason"] = "; ".join(record["probe_problems"])
            else:
                record["status"] = "not_run"
                record["failure_reason"] = "skipped: probe preflight failed"
        manifest["sessions"] = records
        manifest["stopped_early"] = True
        manifest["failure"] = {
            "stage": "probe_preflight",
            "problems": preflight_problems,
        }
        manifest["finished_utc"] = utc_now()
        _write_manifest(manifest_path, manifest)
        return 2

    # --- 串行执行 ---
    reference_plan_sha = manifest["expected_plan_sha256"]
    for index, (record, item) in enumerate(zip(records, items, strict=True)):
        if index > 0:
            # 背对背 open/close 之间留可配置 settle，绝不并行。
            sleep(record["settle_before_s"])

        # 会话开跑前再核对一次预检（防止预检记录在两次会话之间被改动/重跑）。
        fresh = inspect_probe(
            item.probe_dir,
            session_id=item.session_id,
            out=item.out,
            exposure_ms=frozen_exposure,
        )
        fresh_problems: list[str] = list(fresh["problems"])
        if (
            record["probe_sha256"] is not None
            and fresh["probe_sha256"] != record["probe_sha256"]
        ):
            fresh_problems.append(
                f"probe_record_changed_since_preflight: "
                f"{record['probe_sha256']} -> {fresh['probe_sha256']}"
            )
        record["probe_verdict_state"] = fresh["verdict_state"]
        record["probe_verdict_exit_code"] = fresh["verdict_exit_code"]

        if fresh_problems:
            record["status"] = "failed"
            record["failure_reason"] = "; ".join(fresh_problems)
            manifest["stopped_early"] = index < len(items) - 1
            manifest["failure"] = {
                "stage": f"probe_recheck:{item.session_id}",
                "problems": fresh_problems,
            }
            break

        if item.out.exists():
            record["status"] = "failed"
            record["failure_reason"] = f"out_exists_before_run: {item.out}"
            manifest["stopped_early"] = index < len(items) - 1
            manifest["failure"] = {
                "stage": f"out_precheck:{item.session_id}",
                "problems": [record["failure_reason"]],
            }
            break

        record["started_utc"] = utc_now()
        t_start = time.monotonic()
        exit_code: int | None
        runner_error: str | None = None
        try:
            exit_code = int(run(list(item.command), ROOT))
        except Exception as exc:  # runner 异常同样必须落证据并停
            exit_code = None
            runner_error = f"runner_exception: {exc}"
        record["elapsed_s"] = round(time.monotonic() - t_start, 3)
        record["finished_utc"] = utc_now()
        record["exit_code"] = exit_code

        problems: list[str] = []
        if runner_error is not None:
            problems.append(runner_error)
        elif exit_code != 0:
            problems.append(f"exit_code={exit_code}")

        artifacts = inspect_session_output(
            item.out, expected_plan_sha256=reference_plan_sha
        )
        record["n_frames"] = artifacts["n_frames"]
        record["n_frames_on_disk"] = artifacts["n_frames_on_disk"]
        record["n_patterns"] = artifacts["n_patterns"]
        record["plan_sha256"] = artifacts["plan_sha256"]
        record["release_evidence"] = artifacts["release_evidence"]
        record["artifact_problems"] = list(artifacts["problems"])
        problems.extend(artifacts["problems"])

        if artifacts["plan_sha256"] is not None and reference_plan_sha is None:
            reference_plan_sha = artifacts["plan_sha256"]
            manifest["plan_sha256"] = reference_plan_sha

        if problems:
            record["status"] = "failed"
            record["ok"] = False
            record["failure_reason"] = "; ".join(problems)
            manifest["stopped_early"] = index < len(items) - 1
            manifest["failure"] = {
                "stage": f"session:{item.session_id}",
                "problems": problems,
            }
            break

        record["status"] = "ok"
        record["ok"] = True
        manifest["completed_sessions"] += 1

    for record in records:
        if record["status"] == "planned":
            record["status"] = "not_run"
            record["failure_reason"] = "skipped: earlier session failed"

    if manifest["plan_sha256"] is None:
        manifest["plan_sha256"] = reference_plan_sha
    manifest["sessions"] = records
    manifest["finished_utc"] = utc_now()
    _write_manifest(manifest_path, manifest)
    return 0 if manifest["completed_sessions"] == len(items) else 1


# ---------------------------------------------------------------------------
# 6) dry-run 预览
# ---------------------------------------------------------------------------
def print_dry_run(invocations: list[Invocation], args: argparse.Namespace) -> None:
    """只打印 3 条完整命令与顺序；不建目录、不 sleep、不调用 runner。"""
    settle = _num(getattr(args, "inter_session_settle_s", DEFAULT_INTER_SESSION_SETTLE_S))
    PRINT(f"# dry-run: {len(invocations)} serial sessions, inter-session settle {settle}s")
    for item in invocations:
        if item.order > 1:
            PRINT(f"# wait {settle}s (serial, no overlap)")
        probe = "(not provided)" if item.probe_dir is None else str(item.probe_dir)
        PRINT(f"# session {item.order}/{len(invocations)}: {item.session_id} ({item.round_id})")
        PRINT(f"# probe-dir (validated by this script, NOT passed to capture): {probe}")
        PRINT(" ".join(shlex.quote(part) for part in item.command))
    PRINT("# dry-run: nothing created, no device touched, no sleep, no capture invoked")


# ---------------------------------------------------------------------------
# 7) CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    """CLI（默认只读：真跑必须显式给 3 次 --probe-dir 且不带 --dry-run）。"""
    parser = argparse.ArgumentParser(
        description=(
            "Issue #247 cross-session capture controller: run the reproduction plan "
            "(69 patterns x 4 frames = 276) as three independent sessions "
            "(s1/r1, s2/r2, s3/r3), strictly serial with an inter-session settle."
        )
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=None,
        help="root for the 3 session --out dirs and the manifest (created only on a real run)",
    )
    parser.add_argument(
        "--probe-dir",
        action="append",
        default=None,
        metavar="DIR",
        help=(
            "six-step optical-path preflight dir for one session; give exactly 3 "
            "times in order s1, s2, s3 (each must contain optical_path_probe.json "
            "with verdict.state == 'ok'); never passed to the capture script"
        ),
    )
    parser.add_argument(
        "--inter-session-settle-s",
        type=float,
        default=DEFAULT_INTER_SESSION_SETTLE_S,
        help=(
            "settle between back-to-back open/close sessions (default and minimum "
            f"{MIN_INTER_SESSION_SETTLE_S:g} s, prereg freeze; may only be raised)"
        ),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="manifest path (default <out-root>/cross_session_manifest.json)",
    )
    parser.add_argument(
        "--expect-plan-sha256",
        default=None,
        help="pin the pre-registered plan digest; all sessions must match it",
    )
    parser.add_argument("--dry-run", action="store_true", help="print the 3 commands only")
    parser.add_argument("--python", default=sys.executable, help="interpreter for the capture script")
    parser.add_argument(
        "--capture-script", type=Path, default=CAPTURE_SCRIPT, help="capture script path"
    )
    parser.add_argument(
        "--exposure-ms",
        type=float,
        default=DEFAULT_EXPOSURE_MS,
        help=(
            "frozen exposure for all three sessions (default 0.04 ms per the "
            "prereg; the capture script's own default 0.05 is overridden)"
        ),
    )
    parser.add_argument("--settle-s", type=float, default=DEFAULT_SETTLE_S)
    parser.add_argument("--tilt-period-px", type=float, default=DEFAULT_TILT_PERIOD_PX)
    parser.add_argument("--focus-d-m1", type=float, default=DEFAULT_FOCUS_D_M1)
    parser.add_argument(
        "--saturation-fraction", type=float, default=DEFAULT_SATURATION_FRACTION
    )
    parser.add_argument("--wait-until-idle", type=float, default=DEFAULT_WAIT_IDLE_S)
    parser.add_argument("--slm-number", type=int, default=DEFAULT_SLM_NUMBER)
    parser.add_argument("--wavelength-nm", type=int, default=DEFAULT_WAVELENGTH_NM)
    parser.add_argument("--cam-id", type=int, default=DEFAULT_CAM_ID)
    return parser


def main(argv: list[str] | None = None) -> int:
    """入口：校验参数 -> (--dry-run 打印 | 真跑 3 会话)。"""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.out_root is None:
        parser.error("--out-root is required")
    if not math.isfinite(args.inter_session_settle_s) or (
        args.inter_session_settle_s < MIN_INTER_SESSION_SETTLE_S
    ):
        parser.error(
            f"--inter-session-settle-s must be finite and >= "
            f"{MIN_INTER_SESSION_SETTLE_S:g}s (prereg freeze: back-to-back SLM "
            "driver power cycles can hang; the gap may only be raised)"
        )
    if args.exposure_ms <= 0 or not math.isfinite(args.exposure_ms):
        parser.error("--exposure-ms must be finite and > 0")
    if args.settle_s < 0 or not math.isfinite(args.settle_s):
        parser.error("--settle-s must be finite and >= 0")
    if args.tilt_period_px <= 0 or not math.isfinite(args.tilt_period_px):
        parser.error("--tilt-period-px must be finite and > 0")
    if not math.isfinite(args.focus_d_m1):
        parser.error("--focus-d-m1 must be finite")
    if not 0 < args.saturation_fraction <= 1:
        parser.error("--saturation-fraction must be in (0, 1]")
    if args.wait_until_idle < 0 or not math.isfinite(args.wait_until_idle):
        parser.error("--wait-until-idle must be finite and >= 0")

    probes = list(args.probe_dir or [])
    if probes and len(probes) != len(SESSIONS):
        parser.error(
            f"--probe-dir must be given exactly {len(SESSIONS)} times "
            f"(order s1/s2/s3), got {len(probes)}"
        )

    if args.dry_run:
        invocations = build_invocations(args)
        print_dry_run(invocations, args)
        return 0

    if len(probes) != len(SESSIONS):
        parser.error(
            "--probe-dir must be given exactly 3 times (one six-step optical-path "
            "preflight dir per session, order s1/s2/s3); --dry-run does not need them"
        )
    return run_sessions(args)


if __name__ == "__main__":
    raise SystemExit(main())
