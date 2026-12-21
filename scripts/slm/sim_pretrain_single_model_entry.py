# -*- coding: utf-8 -*-
"""仿真预训练迁移的下一轮单模型入口（默认无设备 dry-run）。

本入口只做三件事：

1. **前置门禁**：候选检查点 SHA、相位盘 SHA、网格一致性、相机像元原点、光瞳
   几何声明、冻结三项登记记录，逐项给出通过/拒绝；
2. **无设备 dry-run**：打印未来一轮可执行的 ``transfer run`` 命令模板与自动停止
   条件，并写出 dry-run 报告；默认不导入任何设备 SDK、不枚举设备、不申请采集锁。
   ``--simulate-device`` 另外调用离线 ``simulate`` 生成已知真值线性相机探针，
   作为无设备模拟设备测试；
3. **显式放行**：``--execute`` 还须同时给出 ``--i-have-authorization`` 才会构造
   上机命令；本轮不传这两个开关，因此绝不采集。

用法（仓库根目录）::

    python scripts/slm/sim_pretrain_single_model_entry.py --shape square
    python scripts/slm/sim_pretrain_single_model_entry.py --shape square --simulate-device

退出码：0 = dry-run 门禁全过且未碰设备；1 = 门禁拒绝；2 = 输入错误。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # pragma: no cover - 直接运行脚本时
    sys.path.insert(0, str(ROOT))


def _resolve(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check(
    name: str, ok: bool, evidence: str, *, blocking: bool = True
) -> dict[str, Any]:
    return {"name": name, "pass": bool(ok), "blocking": bool(blocking), "evidence": evidence}


def preflight(config: dict[str, Any], shape: str) -> dict[str, Any]:
    candidate = config["candidate"]
    gates = config["gates"]
    checkpoint = _resolve(candidate["checkpoint"])
    if not checkpoint.is_file():
        raise FileNotFoundError(f"检查点不存在: {checkpoint}")

    ck_sha = _sha256_file(checkpoint)
    ck = _load_json(checkpoint)
    fft_size = int(ck["fft_size"])
    grid_size = int(ck["grid_size"])
    origin = tuple(float(v) for v in ck["origin"])

    disks = {d["shape"]: d for d in candidate["phase_disks"]}
    if shape not in disks:
        raise ValueError(f"配置中没有形状 {shape} 的候选相位盘")
    disk = disks[shape]
    disk_path = _resolve(disk["path"])
    if not disk_path.is_file():
        raise FileNotFoundError(f"相位盘不存在: {disk_path}")
    disk_sha = _sha256_file(disk_path)
    with np_load(disk_path) as archive:
        model_phase_shape = tuple(archive["model_phase"].shape)

    audit_path = _resolve(
        "data/debug/sim_pretrain_transfer_gap_20261222/audit_result.json"
    )
    audit = _load_json(audit_path) if audit_path.is_file() else None

    pupil = config.get("pupil_gate", {})
    checks = [
        _check(
            "checkpoint_sha256",
            ck_sha == str(candidate["checkpoint_sha256"]),
            f"{ck_sha[:16]} vs {str(candidate['checkpoint_sha256'])[:16]}",
        ),
        _check(
            "phase_disk_sha256",
            disk_sha == str(disk["sha256"]),
            f"{shape}: {disk_sha[:16]} vs {str(disk['sha256'])[:16]}",
        ),
        _check(
            "grid_matches_model_phase",
            grid_size == int(model_phase_shape[0]),
            f"checkpoint grid_size={grid_size}, model_phase={model_phase_shape}",
        ),
        _check(
            "bench_origin_is_camera_pixel",
            not (gates.get("require_no_default_fft_origin") and origin == (fft_size // 2, fft_size // 2)),
            f"origin={origin}, fft//2={(fft_size // 2, fft_size // 2)}",
        ),
        _check(
            "pupil_geometry_declared",
            bool(gates.get("require_pupil_gate"))
            and float(pupil.get("radius_panel_px", 0)) > 0
            and len(pupil.get("centre_panel_px", [])) == 2,
            f"pupil={pupil}",
        ),
        _check(
            "frozen_gate_record_present",
            bool(gates.get("require_frozen_gate_record")) and audit is not None,
            f"audit_result.json={'present' if audit is not None else 'missing'}",
        ),
        _check(
            "background_recorded",
            "background" in ck,
            f"background={ck.get('background')}, sigma_ccd_px={ck.get('sigma_ccd_px')}",
            blocking=False,
        ),
    ]
    blocking_pass = all(c["pass"] for c in checks if c["blocking"])
    return {
        "shape": shape,
        "checkpoint": str(checkpoint.relative_to(ROOT)),
        "phase_disk": str(disk_path.relative_to(ROOT)),
        "checks": checks,
        "blocking_pass": blocking_pass,
        "diagnostics": {
            "background_is_zero": float(ck.get("background", 0.0)) == 0.0,
            "sigma_ccd_px_is_zero": float(ck.get("sigma_ccd_px", 0.0)) == 0.0,
            "frozen_verdict_from_audit": audit["verdict"]["method"] if audit else None,
        },
    }


class np_load:
    """延迟导入 numpy 的 npz 读取器，避免 dry-run 路径引入设备依赖。"""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.payload = None

    def __enter__(self):
        import numpy as np

        self.payload = np.load(self.path, allow_pickle=True)
        return self.payload

    def __exit__(self, *_exc: object) -> None:
        if self.payload is not None:
            self.payload.close()


def _run_command(config: dict[str, Any], shape: str, *, execute: bool) -> str:
    args = config["run_args"]
    out = str(_resolve(args["out"]))
    cmd = [
        ".venv/Scripts/python.exe",
        "-m",
        "ao_shaping.tools.slm.transfer",
        "run",
        "--out",
        out,
        "--checkpoint",
        str(_resolve(config["candidate"]["checkpoint"])),
        "--shapes",
        shape,
        "--side",
        str(args["side"]),
        "--window-span",
        str(args["window_span"]),
        "--zero-radius",
        str(args["zero_radius"]),
        "--seed-policy",
        "strict",
        "--initial-phase",
        "plane",
        "--device",
        args["device"],
    ]
    cmd.append("--execute" if execute else "--offline")
    return " ".join(cmd)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="data/debug/sim_pretrain_transfer_gap_20261222/single_model_config.json",
        help="单模型候选配置（相对仓库根）",
    )
    parser.add_argument("--shape", default="square", help="本次单模型形状")
    parser.add_argument(
        "--execute",
        action="store_true",
        help="构造上机命令（仍须 --i-have-authorization；本轮不传）",
    )
    parser.add_argument(
        "--i-have-authorization",
        action="store_true",
        help="人工放行上机；未给定时 --execute 只用 offline 模式",
    )
    parser.add_argument(
        "--simulate-device",
        action="store_true",
        help="无设备模拟设备测试：调用离线 simulate 生成已知真值线性相机探针，不碰任何设备",
    )
    parsed = parser.parse_args(argv)
    config_path = _resolve(parsed.config)
    if not config_path.is_file():
        print(f"配置不存在: {config_path}", file=sys.stderr)
        return 2
    config = _load_json(config_path)
    try:
        result = preflight(config, parsed.shape)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        print(f"前置门禁输入错误: {exc}", file=sys.stderr)
        return 2

    execute = bool(parsed.execute and parsed.i_have_authorization)
    result["mode"] = "execute" if execute else "dry-run"
    result["auto_stop"] = config["auto_stop"]
    result["next_command"] = _run_command(config, parsed.shape, execute=execute)
    result["device_touched"] = False
    if execute:
        result["device_touched"] = False
        result["note"] = "仅构造命令；本入口不直接打开设备，实际采集由 transfer run --execute 执行"

    if parsed.simulate_device:
        probe_dir = _resolve(
            "data/debug/sim_pretrain_transfer_gap_20261222/simulated_device_probe"
        )
        import shutil

        shutil.rmtree(probe_dir, ignore_errors=True)
        from ao_shaping.tools.slm.transfer.simulation import generate_dataset

        nominal = generate_dataset(probe_dir, count=6)
        result["simulated_device_probe"] = {
            "out": str(probe_dir.relative_to(ROOT)),
            "nominal": str(nominal.relative_to(ROOT)),
            "files": sorted(p.name for p in probe_dir.iterdir()),
            "note": "已知真值线性相机探针，匹配模型数值恢复测试；非实测光路、非采集",
        }
        result["device_touched"] = False

    out = _resolve("data/debug/sim_pretrain_transfer_gap_20261222/single_model_dry_run.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for check in result["checks"]:
        print(f"[{'PASS' if check['pass'] else 'FAIL'}] {check['name']}: {check['evidence']}")
    print(f"mode={result['mode']} blocking_pass={result['blocking_pass']} device_touched=False")
    if "simulated_device_probe" in result:
        print(f"simulated_device_probe={result['simulated_device_probe']['out']}")
    print(f"report={out.relative_to(ROOT)}")
    print(f"next_command={result['next_command']}")
    return 0 if result["blocking_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
