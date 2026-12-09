"""离线取证：连续帧首帧 5 s 超时（2026-12-04 09:45:35）。

只读，不碰设备。解析仓库里既有文件 + 当日同机实测记录（temp，不入库）：

* ``report/shape_trials/direction_amplitude_abba_20261201/run8_probe.log``
  —— 全仓库唯一一份记录了「Daheng 连续模式下等待一帧超时 (5 s)」traceback 的日志（UTF-16LE）；
* ``report/shape_trials/direction_amplitude_abba_20261201/run8_chain_console.log``
  —— 同一次运行的外层链日志（BOM + 内嵌 UTF-16 片段），提供 ``Creating camera ... cam_id=0``、
  暗场前置条件（写的是原相机 SN）与运行时刻；
* ``data/capture/run8_e1e2e3_20261207T130948Z/{manifest,run8_capture_stats,camera_serial_preverify}.json``
  —— 12-07 成功采集的 1096 帧逐帧 monotonic 时间戳、settle 统计、相机身份前置校验；
* ``report/hardware_checks/daheng_camera_ae_trigger_fix_20261204.md``
  —— 12-04 当天对相机 A 的 INCOMPLETE 帧分离实测（连续/触发 × 全窗/小窗）；
* ``report/hardware_checks/dual_spot_fsm_camera_ops_20261203.md``
  —— 相机 A 的 SN/IP 与 sn_hash；
* ``Temp/opencode/cam_ae_fix_20261204/``
  —— 12-04 03:14/03:16（local）的 INCOMPLETE 诊断与「两机 TriggerMode=Off」释放确认
  （temp 产物，不入库；本脚本只在存在时读取其数值）。

输出到 stdout；``--json`` 另存一份结构化结果，默认写回
``report/shape_trials/daheng_first_frame_timeout_20261208T1117Z/evidence.json``。

用法::

    .venv\\Scripts\\python.exe scripts/slm/daheng_first_frame_timeout_evidence_20261208.py
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SHAPE_TRIALS = ROOT / "report" / "shape_trials"
REPORT_DIR = SHAPE_TRIALS / "daheng_first_frame_timeout_20261208T1117Z"
PROBE_LOG = SHAPE_TRIALS / "direction_amplitude_abba_20261201" / "run8_probe.log"
CHAIN_LOG = SHAPE_TRIALS / "direction_amplitude_abba_20261201" / "run8_chain_console.log"
STEP0 = SHAPE_TRIALS / "direction_amplitude_abba_20261201" / "_run8_step0_camera_prep.py"
CAPTURE_DIR = ROOT / "data" / "capture" / "run8_e1e2e3_20261207T130948Z"
HW_AE_TRIGGER = ROOT / "report" / "hardware_checks" / "daheng_camera_ae_trigger_fix_20261204.md"
HW_DUAL_SPOT = ROOT / "report" / "hardware_checks" / "dual_spot_fsm_camera_ops_20261203.md"
TEMP_CAMDIR = Path(r"C:\Users\zhangh\AppData\Local\Temp\opencode\cam_ae_fix_20261204")

DRIVER = ROOT / "src" / "ao_shaping" / "drivers" / "ccd" / "daheng" / "driver.py"

_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_TS = re.compile(r"(\d{2}:\d{2}:\d{2}[.,]\d{3})")
_TRACEBACK = re.compile(r'File "([^"]+)", line (\d+), in (\S+)')

#: 要在大日志里定位的关键串 -> 报告里用的名字。
_ANCHORS = (
    ("open_cam", "Open cam"),
    ("bit_depth", "相机位深"),
    ("stage1", "[阶段一]"),
    ("trigger_timeout", "连续模式下等待一帧超时"),
    ("exposure_range", "Exposure time range"),
    ("no_config", "未找到ccd设备"),
    ("devices_ready", "设备就绪"),
    ("slm_write", "_write_to"),
)


def _read_text(path: Path) -> str:
    """按 BOM 选编码；对「UTF-8 外壳里内嵌 UTF-16 片段」的日志再剥 NUL。

    仓库内日志有三种形态：UTF-8、UTF-8+BOM、UTF-16LE+BOM（PowerShell ``Tee-Object``）。
    ``run8_chain_console.log`` 是第四种：UTF-8 BOM 外壳 + 原样转储的 UTF-16 子进程输出，
    因此解码后还要去掉 NUL 才能让关键词匹配得到。
    """
    raw = path.read_bytes()
    candidates: tuple[str, ...]
    if raw[:2] == b"\xff\xfe":
        candidates = ("utf-16", "utf-16-le")
    elif raw[:3] == b"\xef\xbb\xbf":
        candidates = ("utf-8-sig",)
    else:
        candidates = ("utf-8", "gbk", "utf-16")
    text = None
    for enc in candidates:
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        text = raw.decode("utf-8", errors="replace")
    text = text.replace("\x00", "").replace("\ufeff", "")
    return text


def _flatten(path: Path) -> str:
    """去 ANSI、把被终端宽度折断的行拼回一条，便于「关键字附近找时间戳」。"""
    return re.sub(r"\s*\n\s*", " ", _ANSI.sub("", _read_text(path)))


def _nearest_ts(flat: str, idx: int) -> str | None:
    """关键字下标之前最近的一个 hh:mm:ss.mmm 时间戳。"""
    best = None
    for m in _TS.finditer(flat, 0, idx):
        best = m.group(1)
    return best


def log_evidence(path: Path) -> dict[str, Any]:
    flat = _flatten(path)
    found: dict[str, dict[str, Any]] = {}
    for key, needle in _ANCHORS:
        idx = flat.find(needle)
        found[key] = {
            "present": idx >= 0,
            "ts": _nearest_ts(flat, idx) if idx >= 0 else None,
            "snippet": flat[max(0, idx - 90) : idx + 210] if idx >= 0 else None,
        }

    # 触发相关字符串是否出现：12-04 的运行版本若在 open 里复位触发态，必然留下日志行。
    # ⚠ 反之不成立：当时 initialize() 根本不写 TriggerMode，缺日志不能证明设备侧为 Off。
    trigger_hits = {
        "TriggerMode": flat.count("TriggerMode"),
        "Trigger": flat.count("Trigger"),
        "set_trigger_mode": flat.count("set_trigger_mode"),
    }

    first_ts = _TS.search(flat)
    return {
        "path": str(path.relative_to(ROOT)),
        "log_start_ts": first_ts.group(1) if first_ts else None,
        "anchors": found,
        "trigger_string_hits": trigger_hits,
        "trigger_string_hits_caveat": (
            "缺少 TriggerMode 日志不能证明设备侧 TriggerMode=Off："
            "事件当刻的 initialize() 完全不写该特征。"
        ),
        "traceback_frames": [
            {"file": Path(f).name, "line": int(n), "func": fn}
            for f, n, fn in _TRACEBACK.findall(flat)
        ],
        "camera_opened": (
            (m := re.search(r"Open cam (\S+) success\. width=(\d+), height=(\d+)", flat))
            and {
                "sn_sha256_8": hashlib.sha256(m.group(1).encode()).hexdigest()[:8],
                "width": int(m.group(2)),
                "height": int(m.group(3)),
            }
        ),
        "exception_text": (
            (m := re.search(r"CameraError: (Daheng [^|\n]+)", flat)) and m.group(1).strip()
        ),
    }


def chain_evidence(path: Path) -> dict[str, Any]:
    """外层链日志：相机选择、暗场前置条件、事件时刻。"""
    text = _read_text(path)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

    def find(pattern: str, limit: int = 5) -> list[str]:
        return [ln for ln in lines if re.search(pattern, ln)][:limit]

    dark = find(r"暗场已就位")
    cameras = find(r"Creating camera|create_camera|cam_type=|--cam-id")
    return {
        "path": str(path.relative_to(ROOT)),
        "n_lines": len(lines),
        "started_at": (m.group(1) if (m := re.search(r"\[(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+08:00)\]", text)) else None),
        "camera_creation": cameras,
        "dark_frame_precondition": dark,
        "cam_id_zero_hits": [ln for ln in lines if re.search(r"cam_id\s*=\s*0\b", ln)][:5],
    }


def manifest_evidence(path: Path) -> dict[str, Any]:
    samples = json.loads(path.read_text(encoding="utf-8"))
    intra: list[float] = []
    cross: list[dict[str, Any]] = []
    prev_end: int | None = None
    counts: list[int] = []
    for i, s in enumerate(samples):
        frames = s.get("frames") or []
        counts.append(len(frames))
        if not frames:
            continue
        label = s.get("label") or s.get("name") or f"sample_{i:04d}"
        if prev_end is not None:
            cross.append(
                {"i": i, "label": label, "gap_s": (frames[0]["monotonic_ns"] - prev_end) / 1e9}
            )
        for a, b in zip(frames, frames[1:]):
            intra.append((b["monotonic_ns"] - a["monotonic_ns"]) / 1e9)
        prev_end = frames[-1].get("end_monotonic_ns", prev_end)
    cross_sorted = sorted(cross, key=lambda d: -d["gap_s"])
    return {
        "path": str(path.relative_to(ROOT)),
        "n_samples": len(samples),
        "n_frames": sum(counts),
        "frames_per_sample_hist": {str(k): counts.count(k) for k in sorted(set(counts))},
        "intra_frame_gap_s": {
            "min": min(intra),
            "median": statistics.median(intra),
            "p99": sorted(intra)[int(len(intra) * 0.99)],
            "max": max(intra),
            "n": len(intra),
        },
        "cross_sample_gap_s": {
            "min": min(d["gap_s"] for d in cross),
            "median": statistics.median(d["gap_s"] for d in cross),
            "max": max(d["gap_s"] for d in cross),
        },
        "cross_sample_gap_top5": cross_sorted[:5],
        "any_gap_in_5s_band": [
            d for d in cross_sorted if 4.5 <= d["gap_s"] <= 6.0
        ],
        "intra_gap_over_1s": [g for g in intra if g > 1.0],
    }


def stats_evidence(path: Path) -> dict[str, Any]:
    st = json.loads(path.read_text(encoding="utf-8"))
    ss = st.get("settle_summary") or {}
    return {
        "path": str(path.relative_to(ROOT)),
        "generated_at_utc": st.get("generated_at_utc"),
        "n_probes": st.get("n_probes"),
        "n_references": st.get("n_references"),
        "frames_per_probe": st.get("frames_per_probe"),
        "frames_actual": st.get("frames_actual"),
        "settle_summary": {
            "n_rows": ss.get("n_rows"),
            "n_settled": ss.get("n_settled"),
            "n_timeout": ss.get("n_timeout"),
            "waited_s_settled_max": ss.get("waited_s_settled_max"),
            "waited_s_settled_median": ss.get("waited_s_settled_median"),
            "timeout_waited_s_max": ss.get("timeout_waited_s_max"),
            "timeout_reasons": ss.get("timeout_reasons"),
        },
        "note": (
            "settle 超时是 SLM 面板稳定门等待（timeout_reasons=['timeout']），"
            "与相机取帧的 5 s 超时无关。"
        ),
    }


def identity_preverify(path: Path) -> dict[str, Any]:
    pv = json.loads(path.read_text(encoding="utf-8"))
    chk = pv.get("check", {})
    devices = chk.get("devices") or []
    dev = devices[0] if devices else {}
    return {
        "path": str(path.relative_to(ROOT)),
        "generated_at_utc": pv.get("generated_at_utc"),
        "checked_at_utc": pv.get("checked_at_utc"),
        "device_count": chk.get("device_count"),
        "requested_sn": chk.get("requested_sn"),
        "sn_match": chk.get("sn_match"),
        "sn_hits": chk.get("sn_hits"),
        "forbidden_ip": chk.get("forbidden_ip"),
        "forbidden_ip_present": chk.get("forbidden_ip_present"),
        "ok": chk.get("ok"),
        "device": {
            "sn_sha256_8": hashlib.sha256(str(dev.get("sn", "")).encode()).hexdigest()[:8],
            "ip": dev.get("ip"),
            "nic_mac": dev.get("nic_mac"),
            "nic_description": dev.get("nic_description"),
            "model_name": dev.get("model_name"),
        },
    }


def sn_identity(log_sn_hash: str | None, target_sn_hash: str | None) -> dict[str, Any]:
    """把 12-04 日志里的 SN 与 12-03/12-04 报告的相机 A/B 记录对齐。"""
    out: dict[str, Any] = {
        "log_sn_sha256_8": log_sn_hash,
        "target_sn_sha256_8": target_sn_hash,
        "same_camera": log_sn_hash == target_sn_hash,
        "sources": [],
    }
    if HW_DUAL_SPOT.exists():
        text = HW_DUAL_SPOT.read_text(encoding="utf-8")
        hashes = sorted(set(re.findall(r"sn_hash=([0-9a-f]{8})", text)))
        ips = sorted(set(re.findall(r"169\.254\.\d+\.\d+", text)))
        out["sources"].append(
            {
                "path": str(HW_DUAL_SPOT.relative_to(ROOT)),
                "sn_hash_values": hashes,
                "ips": ips,
                "log_sn_matches_sn_hash": bool(log_sn_hash and log_sn_hash in hashes),
            }
        )
    return out


def prior_state_evidence() -> dict[str, Any]:
    """12-04 03:14/03:16（local）的同机实测：INCOMPLETE 分离诊断 + 两机触发态释放确认。"""
    out: dict[str, Any] = {
        "temp_dir": str(TEMP_CAMDIR),
        "available": TEMP_CAMDIR.exists(),
        "in_repo_quotes": {},
    }
    if HW_AE_TRIGGER.exists():
        text = HW_AE_TRIGGER.read_text(encoding="utf-8")
        quotes: list[str] = []
        for key in ("连续（全幅）", "触发（全幅）", "连续（小窗）"):
            for ln in text.splitlines():
                if ln.startswith("|") and key in ln:
                    quotes.append(ln.strip())
                    break
        out["in_repo_quotes"] = {
            "path": str(HW_AE_TRIGGER.relative_to(ROOT)),
            "table_rows": quotes,
            "has_100pct_incomplete_fullframe": "10/10 INCOMPLETE" in text,
        }
        m = re.search(r"相机\s*B\s*同循环\s*60/60\s*全\s*`status=0`", text)
        out["in_repo_quotes"]["camera_b_all_success"] = bool(m)

    if not TEMP_CAMDIR.exists():
        return out

    diag = TEMP_CAMDIR / "diag_cam0.stdout.txt"
    release = TEMP_CAMDIR / "release_confirm.stdout.txt"
    if diag.exists():
        rows = []
        for ln in diag.read_text(encoding="utf-8", errors="replace").splitlines():
            ln = ln.strip()
            if not ln.startswith("{"):
                continue
            try:
                rows.append(json.loads(ln))
            except json.JSONDecodeError:
                continue
        out["diag_cam0"] = {
            "path": str(diag),
            "mtime_utc": _dt.datetime.fromtimestamp(
                diag.stat().st_mtime, _dt.UTC
            ).isoformat(),
            "runs": [
                {
                    "tag": r.get("tag"),
                    "cam_id": r.get("cam"),
                    "trigger": r.get("trigger"),
                    "width": (r.get("win") or {}).get("width"),
                    "height": (r.get("win") or {}).get("height"),
                    "payload": (r.get("win") or {}).get("payload"),
                    "statuses": r.get("statuses"),
                    "n": r.get("n"),
                    "max_dt_s": r.get("max_dt"),
                    "avg_dt_s": r.get("avg_dt"),
                }
                for r in rows
                if r.get("event") == "config"
            ],
        }
    if release.exists():
        rows = []
        for ln in release.read_text(encoding="utf-8", errors="replace").splitlines():
            ln = ln.strip()
            if ln.startswith("{"):
                try:
                    rows.append(json.loads(ln))
                except json.JSONDecodeError:
                    continue
        enum = next((r for r in rows if r.get("event") == "enum"), {})
        checks = [r for r in rows if r.get("event") == "check"]
        out["release_confirm"] = {
            "path": str(release),
            "mtime_utc": _dt.datetime.fromtimestamp(
                release.stat().st_mtime, _dt.UTC
            ).isoformat(),
            "enum_count": enum.get("count"),
            "devices": [
                {
                    "index": d.get("index"),
                    "sn_sha256_8": hashlib.sha256(str(d.get("sn", "")).encode()).hexdigest()[:8],
                    "ip": d.get("ip"),
                    "nic_description": d.get("nic_description"),
                    "nic_ip": d.get("nic_ip"),
                }
                for d in (enum.get("devices") or [])
            ],
            "checks": [
                {
                    "cam_id": c.get("cam_id"),
                    "sn_sha256_8": hashlib.sha256(
                        str(c.get("sn", "")).encode()
                    ).hexdigest()[:8],
                    "trigger_mode": c.get("trigger_mode"),
                    "trigger_source": c.get("trigger_source"),
                    "closed": c.get("closed"),
                }
                for c in checks
            ],
            "all_trigger_off": next(
                (r.get("all_trigger_off") for r in rows if r.get("event") == "released"),
                None,
            ),
        }
    return out


def _git(*args: str) -> str:
    proc = subprocess.run(
        ["git", "--no-pager", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    return proc.stdout.strip()


def git_provenance() -> dict[str, Any]:
    """事件当刻的驱动版本事实：缓冲设置/触发复位何时进入驱动。"""
    event_commit = "a60e61a9"
    out: dict[str, Any] = {
        "head": _git("log", "-1", "--format=%h %ad %s", "--date=iso-strict"),
        "event_time_local": "2026-12-04T09:45:35+08:00",
        "event_commit": _git(
            "log", "-1", "--format=%h %ad %s", "--date=iso-strict", event_commit
        ),
        "commits": {},
    }
    for sha in ("e164b032", "2a7cbf79", "f532c028"):
        out["commits"][sha] = _git(
            "log", "-1", "--format=%h %ad %s", "--date=iso-strict", sha
        )

    introduce = _git(
        "log", "--format=%h %ad %s", "--date=iso-strict", "-S",
        "set_acquisition_buffer_number", "--",
        "src/ao_shaping/drivers/ccd/daheng/driver.py",
    )
    out["set_acquisition_buffer_number_commits"] = introduce.splitlines()
    out["set_buffer_present_at_event"] = (
        "set_acquisition_buffer_number" in _git("show", f"{event_commit}:src/ao_shaping/drivers/ccd/daheng/driver.py")
    )
    out["event_version_resets_trigger"] = (
        "self.set_trigger_mode(False)" in _git("show", f"{event_commit}:src/ao_shaping/drivers/ccd/daheng/driver.py")
    )
    if DRIVER.exists():
        text = DRIVER.read_text(encoding="utf-8")
        m = re.search(r"^\s*STREAM_BUFFER_COUNT: ClassVar\[int\] = (\d+)", text, re.M)
        doc = re.search(r"设流缓冲 (\d+) 帧", text)
        out["driver_now"] = {
            "stream_buffer_count": int(m.group(1)) if m else None,
            "docstring_says_buffer": int(doc.group(1)) if doc else None,
            "docstring_line": (
                text[: doc.start()].count("\n") + 1 if doc else None
            ),
            "doc_matches_constant": bool(
                m and doc and int(m.group(1)) == int(doc.group(1))
            ),
        }
    return out


def collect() -> dict[str, Any]:
    out: dict[str, Any] = {
        "schema": "daheng_first_frame_timeout/evidence/1",
        "generated_at_utc": _dt.datetime.now(_dt.UTC).isoformat(),
    }
    out["probe_log"] = log_evidence(PROBE_LOG) if PROBE_LOG.exists() else {"present": False}
    out["chain_console"] = chain_evidence(CHAIN_LOG) if CHAIN_LOG.exists() else {"present": False}
    out["capture_manifest"] = (
        manifest_evidence(CAPTURE_DIR / "manifest.json")
        if (CAPTURE_DIR / "manifest.json").exists()
        else {"present": False}
    )
    out["capture_stats"] = (
        stats_evidence(CAPTURE_DIR / "run8_capture_stats.json")
        if (CAPTURE_DIR / "run8_capture_stats.json").exists()
        else {"present": False}
    )
    out["identity_preverify"] = (
        identity_preverify(CAPTURE_DIR / "camera_serial_preverify.json")
        if (CAPTURE_DIR / "camera_serial_preverify.json").exists()
        else {"present": False}
    )
    log_sn_hash = (out["probe_log"].get("camera_opened") or {}).get("sn_sha256_8")
    target_sn_hash = (out["identity_preverify"].get("device") or {}).get("sn_sha256_8")
    out["sn_identity"] = sn_identity(log_sn_hash, target_sn_hash)
    out["prior_state_20261204"] = prior_state_evidence()
    out["git_provenance"] = git_provenance()
    if STEP0.exists():
        text = STEP0.read_text(encoding="utf-8")
        out["step0_docstring_claim"] = {
            "path": str(STEP0.relative_to(ROOT)),
            "claims_trigger_on": "TriggerMode=On" in text,
            "quoted_lines": [
                ln.strip()
                for ln in text.splitlines()
                if "TriggerMode=On" in ln or "cam_id=0" in ln or "cam_id=1" in ln
            ][:6],
        }
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="离线取证：Daheng 连续帧首帧 5 s 超时")
    ap.add_argument(
        "--json",
        metavar="PATH",
        default=str(REPORT_DIR / "evidence.json"),
        help="另存结构化结果（默认写回报告目录；相对路径按仓库根解析）",
    )
    args = ap.parse_args(argv)

    out = collect()

    lg = out["probe_log"]
    print("== 1. run8_probe.log（唯一 5 s 超时证据） ==")
    print(f"  日志起点        : {lg['log_start_ts']}")
    for key, _ in _ANCHORS:
        a = lg["anchors"][key]
        print(f"  {key:<15}: ts={a['ts']} present={a['present']}")
    print(f"  触发相关串命中  : {lg['trigger_string_hits']}")
    print(f"  打开的相机      : {json.dumps(lg['camera_opened'], ensure_ascii=False)}")
    print(f"  异常原文        : {lg['exception_text']}")
    print("  traceback 帧    :")
    for fr in lg["traceback_frames"]:
        print(f"    {fr['file']}:{fr['line']} in {fr['func']}")

    ch = out["chain_console"]
    print("\n== 2. run8_chain_console.log（相机选择与前置条件） ==")
    print(f"  起点            : {ch['started_at']}  lines={ch['n_lines']}")
    for ln in ch["camera_creation"]:
        print(f"  camera          : {ln}")
    for ln in ch["dark_frame_precondition"]:
        print(f"  dark            : {ln}")

    mf = out["capture_manifest"]
    print("\n== 3. 12-07 manifest（1096 帧时间戳） ==")
    print(f"  samples={mf['n_samples']} frames={mf['n_frames']}")
    g = mf["intra_frame_gap_s"]
    print(
        f"  同 sample 内帧间隔 s: min={g['min']:.3f} med={g['median']:.3f} "
        f"p99={g['p99']:.3f} max={g['max']:.3f} (n={g['n']})"
    )
    c = mf["cross_sample_gap_s"]
    print(f"  跨 sample 间隔   s: min={c['min']:.3f} med={c['median']:.3f} max={c['max']:.3f}")
    print(f"  帧内 >1 s 空洞数 : {len(mf['intra_gap_over_1s'])}")
    print(f"  落在 4.5~6.0 s 的空档数: {len(mf['any_gap_in_5s_band'])}")

    st = out["capture_stats"]
    print("\n== 4. 12-07 settle 统计（解释跨 sample 空档的来源） ==")
    print(f"  {json.dumps(st['settle_summary'], ensure_ascii=False)}")

    idn = out["identity_preverify"]
    print("\n== 5. 12-07 相机身份前置校验 ==")
    for k in (
        "device_count",
        "requested_sn",
        "sn_match",
        "sn_hits",
        "forbidden_ip",
        "forbidden_ip_present",
        "ok",
    ):
        print(f"  {k:<20}: {idn[k]}")
    print(f"  device.nic          : {idn['device']['nic_description']}")

    sn = out["sn_identity"]
    print("\n== 6. SN 身份对齐 ==")
    print(f"  log_sn_sha256_8     : {sn['log_sn_sha256_8']}")
    print(f"  target_sn_sha256_8  : {sn['target_sn_sha256_8']}")
    print(f"  same_camera         : {sn['same_camera']}")
    for s in sn["sources"]:
        print(f"  {s['path']}: hashes={s['sn_hash_values']} match={s['log_sn_matches_sn_hash']}")

    ps = out["prior_state_20261204"]
    print("\n== 7. 12-04 同机实测（temp 诊断 + 仓库内报告） ==")
    print(f"  temp available      : {ps['available']}")
    q = ps.get("in_repo_quotes") or {}
    for row in q.get("table_rows", []):
        print(f"  report row          : {row}")
    if "diag_cam0" in ps:
        print(f"  diag mtime_utc      : {ps['diag_cam0']['mtime_utc']}")
        for r in ps["diag_cam0"]["runs"]:
            print(
                f"    {r['tag']:<12} trigger={r['trigger']} win={r['width']}x{r['height']} "
                f"payload={r['payload']} statuses={r['statuses']} avg_dt={r['avg_dt_s']}"
            )
    if "release_confirm" in ps:
        rc = ps["release_confirm"]
        print(f"  release mtime_utc   : {rc['mtime_utc']}  enum_count={rc['enum_count']}")
        for d in rc["devices"]:
            print(f"    dev index={d['index']} hash={d['sn_sha256_8']} ip={d['ip']} nic={d['nic_description']}")
        for c in rc["checks"]:
            print(f"    check cam_id={c['cam_id']} hash={c['sn_sha256_8']} trigger_mode={c['trigger_mode']}")
        print(f"    all_trigger_off   : {rc['all_trigger_off']}")

    gp = out["git_provenance"]
    print("\n== 8. 驱动版本事实 ==")
    print(f"  HEAD                : {gp['head']}")
    print(f"  event commit        : {gp['event_commit']}")
    print(f"  set_acquisition_buffer_number 引入: {gp['set_acquisition_buffer_number_commits']}")
    print(f"  事件版本已设缓冲数  : {gp['set_buffer_present_at_event']}")
    print(f"  事件版本复位触发态  : {gp['event_version_resets_trigger']}")
    print(f"  driver_now          : {json.dumps(gp.get('driver_now'), ensure_ascii=False)}")

    if "step0_docstring_claim" in out:
        s0 = out["step0_docstring_claim"]
        print("\n== 9. 事后定位（_run8_step0_camera_prep.py docstring） ==")
        print(f"  path                : {s0['path']}")
        for ln in s0["quoted_lines"]:
            print(f"  {ln}")

    if args.json:
        p = Path(args.json)
        if not p.is_absolute():
            p = ROOT / p
        p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[json] {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
