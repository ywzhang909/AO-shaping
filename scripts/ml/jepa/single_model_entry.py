#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""JEPA 下一轮上机单模型入口（默认无设备 dry-run）。

本入口只做三件事：

1. **前置门禁**：冻结权重 SHA / split SHA、真实 transfer 相位盘 SHA、冻结阈值、
   坐标语义、诊断不得翻案、光瞳门控是否登记，逐项给出通过/拒绝与证据；
2. **无设备 dry-run**：打印未来一轮可执行的采集命令模板与自动停止条件，写出
   dry-run 报告。默认不导入任何设备 SDK、不枚举设备、不申请采集锁；
   ``--simulate-device`` 调用离线 ``generate_dataset`` 生成已知真值线性相机探针，
   作为无设备模拟设备测试，同样不碰设备；
3. **显式放行**：``--execute`` 还须同时给出 ``--i-have-authorization`` 才构造
   上机命令；本轮不传这两个开关，因此绝不采集。

退出码：0 = 门禁全过且未碰设备；1 = 前置门禁拒绝；2 = 输入错误。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:  # pragma: no cover - 直接运行脚本时
    sys.path.insert(0, str(ROOT))

from ml.jepa.bench.frozen_metrics import CCD_COORDINATE_SYSTEM, FROZEN_THRESHOLDS

DEFAULT_CONFIG = "data/debug/jepa_offline_audit_20261222/single_model_config.json"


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


def _check(name: str, ok: bool, evidence: str, *, blocking: bool = True) -> dict[str, Any]:
    return {"name": name, "pass": bool(ok), "blocking": bool(blocking), "evidence": evidence}


def preflight(config: dict[str, Any]) -> dict[str, Any]:
    """所有门禁都只读存档文件与登记值，不导入设备驱动。"""
    single = config["single_model"]
    control = config["control"]
    frozen_cfg = config["frozen_gate"]

    manifest_path = _resolve(single["weights_manifest"])
    if not manifest_path.is_file():
        raise FileNotFoundError(f"权重清单不存在: {manifest_path}")
    manifest = _load_json(manifest_path)
    weights = [w for w in manifest["weights"] if w["arm"] == single["arm"]]
    if len(weights) != 1:
        raise ValueError(f"权重清单中 arm={single['arm']} 的条目不是 1 条: {len(weights)}")
    weight = weights[0]
    weight_path = _resolve(weight["path"])
    if not weight_path.is_file():
        raise FileNotFoundError(f"权重文件不存在: {weight_path}")
    weight_sha = _sha256_file(weight_path)

    manifest_path_val = _resolve(single["weights_manifest"])
    manifest_sha = _sha256_file(manifest_path_val)
    capture_manifest_path = _resolve(control["capture_manifest"])
    capture = _load_json(capture_manifest_path)

    gates: list[dict[str, Any]] = []
    gates.append(
        _check(
            "weight_sha256",
            weight_sha == str(weight["sha256"]),
            f"{weight_sha[:16]} vs {str(weight['sha256'])[:16]}",
        )
    )
    gates.append(
        _check(
            "split_sha256",
            str(weight["split_sha256"]) == str(single["expected_split_sha256"]),
            f"{str(weight['split_sha256'])[:16]} vs {str(single['expected_split_sha256'])[:16]}",
        )
    )
    gates.append(
        _check(
            "weights_manifest_sha256",
            manifest_sha == str(single["weights_manifest_sha256"]),
            f"{manifest_sha[:16]} vs {str(single['weights_manifest_sha256'])[:16]}",
        )
    )
    for shape in ("cross", "star"):
        rad_path = _resolve(control["phase_rad"].format(shape=shape))
        if not rad_path.is_file():
            raise FileNotFoundError(f"相位盘不存在: {rad_path}")
        plate_sha = _sha256_file(rad_path)
        registered = str(capture["plates_sha256"].get(f"{shape}_transfer", ""))
        gates.append(
            _check(
                f"{shape}_transfer_plate_sha256",
                plate_sha == registered,
                f"{shape}: {plate_sha[:16]} vs {registered[:16]}",
            )
        )
        gray_path = _resolve(control["phase_gray"].format(shape=shape))
        if not gray_path.is_file():
            raise FileNotFoundError(f"灰度相位盘不存在: {gray_path}")
        gates.append(
            _check(
                f"{shape}_gray_plate_present",
                gray_path.is_file(),
                str(gray_path.relative_to(ROOT)).replace("\\", "/"),
            )
        )

    threshold_cfg = frozen_cfg["thresholds"]
    gates.append(
        _check(
            "frozen_thresholds_unchanged",
            all(float(threshold_cfg[k]) == v for k, v in FROZEN_THRESHOLDS.items()),
            json.dumps(FROZEN_THRESHOLDS, ensure_ascii=False),
        )
    )
    geometry = capture["frozen_denominators"]["geometry"]
    gates.append(
        _check(
            "coordinate_system_ccd",
            geometry["coordinate_system"] == CCD_COORDINATE_SYSTEM
            and frozen_cfg["coordinate_system"] == CCD_COORDINATE_SYSTEM,
            f"capture={geometry['coordinate_system']}, config={frozen_cfg['coordinate_system']}",
        )
    )
    excluded = list(control["excluded"])
    gates.append(
        _check(
            "blaze_control_excluded",
            any("blaze" in item.lower() for item in excluded)
            and any("plan_a" in item.lower() for item in excluded),
            "excluded=" + json.dumps(excluded, ensure_ascii=False),
        )
    )
    audit_path = _resolve(config["offline_evidence"]["frozen_alignment_audit"])
    audit = _load_json(audit_path) if audit_path.is_file() else None
    gates.append(
        _check(
            "frozen_alignment_audit_present",
            audit is not None and bool(audit.get("gate_uses_diagnostics")) is False,
            f"exists={audit is not None}, gate_uses_diagnostics="
            f"{None if audit is None else audit.get('gate_uses_diagnostics')}",
        )
    )
    gates.append(
        _check(
            "pupil_gate_declared_before_capture",
            any(
                item.get("id") == "pupil_gate_unresolved"
                for item in config["auto_stop"]
            ),
            "auto_stop 中含 pupil_gate_unresolved；未登记本次光路半径则上机前中止",
        )
    )

    blocking = [g for g in gates if g["blocking"]]
    rejected = [g for g in blocking if not g["pass"]]
    return {
        "arm": single["arm"],
        "seed": int(single["seed"]),
        "checks": gates,
        "blocking_total": len(blocking),
        "rejected": rejected,
        "preflight_pass": not rejected,
        "baseline_frozen_verdict": None if audit is None else audit.get("verdict"),
        "baseline_note": "离线冻结基线为 FAIL 仅作现状登记；单模型上机不得据此声明通过",
    }


def next_command(config: dict[str, Any], *, execute: bool) -> list[str]:
    capture = config["next_capture"]
    cmd = [
        sys.executable,
        capture["script"],
        "--plates-dir",
        capture["plates_dir"],
        "--out-dir",
        capture["out_dir"],
    ]
    cmd += list(capture["args"])
    if execute:
        cmd.append("--execute")
    return cmd


def simulate_device(config: dict[str, Any]) -> dict[str, Any]:
    """生成已知真值线性相机探针；不导入设备 SDK、不枚举设备。"""
    out = _resolve(config["simulated_device"]["out"])
    shutil.rmtree(out, ignore_errors=True)
    from ao_shaping.tools.slm.transfer.simulation import generate_dataset

    nominal = generate_dataset(out, count=6)
    return {
        "out": str(out.relative_to(ROOT)).replace("\\", "/"),
        "nominal": str(nominal.relative_to(ROOT)).replace("\\", "/"),
        "files": sorted(p.name for p in out.iterdir()),
        "note": "已知真值线性相机探针，匹配模型数值恢复测试；非实测光路、非采集",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="构造上机命令（仍须 --i-have-authorization；本轮不传）",
    )
    parser.add_argument(
        "--i-have-authorization",
        action="store_true",
        help="人工放行上机；未给定时 --execute 仅用于命令预览",
    )
    parser.add_argument(
        "--simulate-device",
        action="store_true",
        help="无设备模拟设备测试：已知真值线性相机探针，不碰任何设备",
    )
    parsed = parser.parse_args(argv)

    config_path = _resolve(parsed.config)
    if not config_path.is_file():
        print(f"配置不存在: {config_path}", file=sys.stderr)
        return 2
    config = _load_json(config_path)
    try:
        result = preflight(config)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        print(f"前置门禁输入错误: {exc}", file=sys.stderr)
        return 2

    execute = bool(parsed.execute and parsed.i_have_authorization)
    result["mode"] = "execute" if execute else "dry-run"
    result["authorization_given"] = bool(parsed.i_have_authorization)
    result["auto_stop"] = config["auto_stop"]
    result["next_command"] = next_command(config, execute=execute)
    result["device_touched"] = False
    result["note"] = (
        "仅构造命令；本入口不直接打开设备，实际采集由后续采集脚本执行"
        if execute
        else "默认 dry-run：未导入设备 SDK、未枚举设备、未申请采集锁"
    )
    if parsed.simulate_device:
        result["simulated_device_probe"] = simulate_device(config)
        result["device_touched"] = False

    out = ROOT / config["simulated_device"]["out"]
    suffix = "simulate_device" if parsed.simulate_device else ("execute_preview" if parsed.execute else "dry_run")
    out = out.parent / f"single_model_entry_{suffix}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"JEPA 单模型入口: mode={result['mode']} arm={result['arm']} "
        f"preflight={result['preflight_pass']} rejected={len(result['rejected'])} "
        f"device_touched={result['device_touched']} "
        f"simulate_device={bool(parsed.simulate_device)} "
        f"out={out.relative_to(ROOT).as_posix()}"
    )
    return 0 if result["preflight_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
