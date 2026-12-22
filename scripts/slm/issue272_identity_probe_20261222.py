"""Read-only SLM identity proof for issue #272 on-site capture (2026-12-22).

No phase pattern, grayscale write, wavelength setting, mode change, or config
save is performed. The authoritative bench lock protects the open/read/close.
"""

from __future__ import annotations

import argparse
import ctypes
import dataclasses
import hashlib
import json
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _run(cmd: list[str]) -> str:
    return subprocess.check_output(cmd, cwd=ROOT, text=True, stderr=subprocess.STDOUT).strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--slm-number", type=int, default=1)
    args = ap.parse_args()
    out = args.out if args.out.is_absolute() else ROOT / args.out
    out.mkdir(parents=True, exist_ok=False)

    from ao_shaping.drivers.slm.santec import _slm_win as sdk
    from ao_shaping.drivers.slm.santec.driver import SLM_OK, Santec
    from ao_shaping.tools.kernels.device_mutex import DeviceLock

    owner = (ROOT / "src/ao_shaping/drivers/AGENTS.md").read_text("utf-8-sig").splitlines()[159]
    m = re.search(r"序列号\s+([^;\s]+)", owner)
    expected_sn = m.group(1) if m else None
    lock = DeviceLock.default("bench")
    legacy = ROOT / "data/debug/.device.lock"
    sentinel = ROOT / "data/debug/bench.lock"
    evidence: dict = {
        "purpose": "issue272-read-only-identity",
        "timestamp_local": datetime.now().astimezone().isoformat(),
        "git_head": _run(["git", "rev-parse", "HEAD"]),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "command": [sys.executable, *sys.argv],
        "lock_path": str(lock.path),
        "lock_environment_override": __import__("os").environ.get("AO_DEVICE_MUTEX_LOCK"),
        "sentinel_before": sentinel.exists(),
        "legacy_lock": {"exists": legacy.exists(), "bytes_hex": legacy.read_bytes().hex() if legacy.exists() else None},
        "expected_sn_from_registry": expected_sn,
        "expected_registry_line": owner,
    }
    s = None
    opened = False
    try:
        acquired = lock.acquire(timeout=10.0)
        evidence["lock_acquired"] = bool(acquired)
        if not acquired:
            evidence["holder"] = repr(lock.holder())
            raise RuntimeError("authoritative bench lock busy")
        evidence["holder"] = repr(lock.holder())
        ret = sdk.SLM_Ctrl_Open(args.slm_number)
        evidence["SLM_Ctrl_Open_return"] = int(ret)
        if ret != SLM_OK:
            raise RuntimeError(f"SLM_Ctrl_Open error {ret}")
        opened = True
        time.sleep(0.5)

        s = Santec(slm_number=args.slm_number, wavelength=1064, video_mode=0)
        s.is_open = True  # only enables driver's read helpers; driver.open() is NOT called
        evidence["drive_board_status"] = dataclasses.asdict(s.check_drive_board())
        evidence["serial_number"] = s.serial_number
        evidence["serial_source"] = s.serial_source()
        evidence["get_serial_number"] = s.get_serial_number()
        evidence["wavelength_nm_and_two_pi_gray"] = list(s.get_wavelength_info())

        drive_buf = ctypes.create_string_buffer(32)
        option_buf = ctypes.create_string_buffer(32)
        ret_sdo = sdk.SLM_Ctrl_ReadSDO(args.slm_number, drive_buf, option_buf)
        evidence["raw_ReadSDO"] = {
            "return": int(ret_sdo),
            "drive_board": drive_buf.value.decode("utf-8", "replace"),
            "option_board": option_buf.value.decode("utf-8", "replace"),
        }
        evidence["serial_matches_registry_exact"] = (
            evidence["serial_number"] is not None and evidence["serial_number"] == expected_sn
        )
        evidence["canonical_serial_source"] = evidence["serial_source"] in ("driveboard", "driveboard_readsd")
        evidence["wavelength_is_1064"] = evidence["wavelength_nm_and_two_pi_gray"][0] == 1064
        text_blob = json.dumps(evidence, ensure_ascii=False).lower()
        evidence["explicit_slm300_or_532_marker"] = bool(re.search(r"slm[-_ ]?300|532\s*nm|532\.0", text_blob))
        evidence["identity_accepted"] = bool(
            evidence["serial_matches_registry_exact"]
            and evidence["canonical_serial_source"]
            and evidence["wavelength_is_1064"]
            and not evidence["explicit_slm300_or_532_marker"]
        )
    except Exception as exc:
        evidence["error"] = f"{type(exc).__name__}: {exc}"
        evidence["identity_accepted"] = False
    finally:
        if opened:
            try:
                r = sdk.SLM_Ctrl_Close(args.slm_number)
                evidence["SLM_Ctrl_Close_return"] = int(r)
            except Exception as exc:
                evidence["close_error"] = repr(exc)
        if opened:
            time.sleep(0.5)
        if s is not None:
            s.is_open = False  # do not call close(): it saves config
        try:
            lock.release()
            evidence["released"] = True
        except Exception as exc:
            evidence["released"] = False
            evidence["release_error"] = repr(exc)
        evidence["lock_exists_after"] = lock.path.exists()
        evidence["sentinel_after"] = sentinel.exists()
        evidence["legacy_lock_after"] = legacy.read_bytes().hex() if legacy.exists() else None
        evidence["timestamp_end"] = datetime.now().astimezone().isoformat()

    (out / "identity.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "SHA256SUMS.txt").write_text(
        hashlib.sha256((out / "identity.json").read_bytes()).hexdigest() + "  identity.json\n", encoding="utf-8"
    )
    print(json.dumps({k: evidence.get(k) for k in (
        "serial_number", "serial_source", "wavelength_nm_and_two_pi_gray", "drive_board_status",
        "serial_matches_registry_exact", "identity_accepted", "released", "lock_exists_after",
        "error", "close_error")}, ensure_ascii=False, default=str))
    return 0 if evidence.get("identity_accepted") and evidence.get("released") else 3


if __name__ == "__main__":
    raise SystemExit(main())
