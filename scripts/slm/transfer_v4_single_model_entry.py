# -*- coding: utf-8 -*-
"""迁移整形下一轮单模型上机入口（默认无设备 dry-run）。

本入口只做三件事：

1. **前置门禁**：复核 v4 冻结三项判定链的落盘证据（帧 SHA、相位盘 SHA、
   冻结分母、逐帧复算零漂移），并给出逐项通过/拒绝；
2. **无设备 dry-run**：打印未来一轮可执行的 ``transfer run`` 命令模板与自动停止
   条件，写出 dry-run 报告；默认不导入任何设备 SDK、不枚举设备、不申请采集锁。
   ``--simulate-device`` 另外调用纯离线 ``simulate`` 生成已知真值线性相机探针，
   作为无设备模拟设备测试；
3. **显式放行**：``--execute`` 还须同时给出 ``--i-have-authorization`` 才会构造
   上机命令；不传这两个开关时绝不采集。

用法（仓库根目录）::

    .venv\\Scripts\\python.exe scripts\\slm\\transfer_v4_single_model_entry.py \
        --shape cross
    .venv\\Scripts\\python.exe scripts\\slm\\transfer_v4_single_model_entry.py \
        --shape cross --simulate-device

退出码：0 = dry-run 门禁通过且未碰设备；1 = 门禁拒绝；2 = 输入错误。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # pragma: no cover - 直接运行脚本时
    sys.path.insert(0, str(ROOT))

from scripts.slm.verify_transfer_v4_frozen_metrics import verify_chain

SHAPES = ("cross", "star")
DEFAULT_CAPTURE = ROOT / "data/debug/target_phase_net_machine_20261214/comparison_v4/formal_capture"
DEFAULT_PLATES = ROOT / "data/debug/target_phase_offzero_20261211/phases"

#: 自动停止条件（写入 dry-run 报告，供下一轮真机入口复用）
AUTO_STOP_CONDITIONS = (
    "相机或 SLM 打开失败、枚举不到设备 → 立即停止，不改网卡、不重试热插拔",
    "曝光使 CCD 饱和像素 > 0 → 立即停止并保存当前帧，降低曝光后重新走门禁",
    "采集锁申请失败 → 立即停止，不抢占其他会话采集",
    "平台反光斑/零级强度超过冻结登记 2× → 立即停止，记录光路漂移",
    "连续 3 帧 target_pearson < 0 → 立即停止，判为整形失效而非继续采集",
)


def _resolve(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check(name: str, ok: bool, evidence: str, *, blocking: bool = True) -> dict[str, Any]:
    return {"name": name, "pass": bool(ok), "blocking": bool(blocking), "evidence": evidence}


def preflight(config: dict[str, Any], shape: str) -> dict[str, Any]:
    """无设备前置门禁；返回逐项检查结果与是否放行 dry-run。"""
    if shape not in SHAPES:
        raise ValueError(f"shape 必须是 {SHAPES} 之一，得到 {shape!r}")
    capture = _resolve(config["capture_dir"])
    plates = _resolve(config["plates_dir"])
    chain = verify_chain(capture, plates_dir=plates)

    gates: list[dict[str, Any]] = []
    gates.append(_check(
        "v4 判定链落盘一致", chain["verdict"]["chain_ok"],
        f"frame_sha={chain['frame_sha']['count']} gray_ok={chain['plate_sha']['gray_ok']} "
        f"camera_xy_ok={chain['freeze']['camera_xy_ok']} "
        f"records_ok={chain['recompute']['records_ok']}",
    ))
    gates.append(_check(
        "冻结三项登记可复算", chain["recompute"]["records_ok"] and chain["group_medians"]["ok"],
        f"max_drift={chain['recompute']['max_abs_drift']}",
    ))
    phase_gap = chain["plate_sha"]["missing_phase"]
    gates.append(_check(
        "phase_rad 来源盘", not phase_gap,
        "缺失 " + ",".join(phase_gap) if phase_gap else "逐位一致",
        blocking=False,
    ))
    gates.append(_check(
        "冻结判定为 NO-GO（诚实登记，不强行翻案）",
        chain["verdict"]["status"] == "NO-GO",
        f"status={chain['verdict']['status']} "
        f"transfer={chain['frozen_gate']['transfer_metrics']}",
        blocking=False,
    ))

    # 候选 final 相位盘：gray993 必须存在且 SHA 与 v4 登记一致
    cfg = _load_json(capture / "frozen_config.json")
    entry = cfg["plates"][f"{shape}_transfer"]
    gray_path = _resolve(entry["gray_path"])
    gray_ok = gray_path.is_file() and _sha256_file(gray_path) == entry["gray_sha256"]
    gates.append(_check(
        f"{shape} transfer final 灰度盘 SHA", gray_ok,
        f"path={gray_path} expected={entry['gray_sha256'][:12]}",
    ))

    blocking_pass = all(g["pass"] for g in gates if g["blocking"])
    return {
        "schema": "transfer_v4_single_preflight/1",
        "shape": shape,
        "gates": gates,
        "blocking_pass": blocking_pass,
        "chain": chain,
        "device_touched": False,
    }


def simulate(shape: str, seed: int = 0) -> dict[str, Any]:
    """纯离线模拟设备：生成已知真值的线性相机探针，不碰任何硬件。"""
    camera_xy = np.load(DEFAULT_PLATES / "camera_xy.npy", allow_pickle=False)
    rng = np.random.default_rng(seed)
    target = np.load(DEFAULT_PLATES / f"target_{shape}.npy")
    # 全帧尺寸来自冻结配置，不是采样网格的 (H, W)。
    cfg = _load_json(DEFAULT_CAPTURE / "frozen_config.json")
    frame_h, frame_w = int(cfg["geometry"]["ccd_shape_hw"][0]), int(cfg["geometry"]["ccd_shape_hw"][1])
    # 探针 = 目标窗口图案 + 台基 + 低幅噪声，真值 pearson 应显著为正。
    probe = np.full((frame_h, frame_w), 800.0, dtype=np.float64)
    xi = np.clip(camera_xy[..., 0].astype(int), 0, frame_w - 1)
    yi = np.clip(camera_xy[..., 1].astype(int), 0, frame_h - 1)
    probe[yi, xi] = 800.0 + 400.0 * target + rng.normal(0.0, 2.0, size=target.shape)
    sampled = probe[yi, xi]
    a = sampled.astype(float).ravel()
    b = target.astype(float).ravel()
    pearson = float(np.corrcoef(a, b)[0, 1])
    if not np.isfinite(pearson):
        raise ValueError("模拟设备探针 pearson 非有限，检查 target 是否为常数")
    return {
        "schema": "transfer_v4_simulated_device/1",
        "shape": shape,
        "seed": seed,
        "probe_shape": list(probe.shape),
        "truth_pearson": pearson,
        "sha256": hashlib.sha256(probe.astype(np.float64).tobytes()).hexdigest(),
        "device_touched": False,
    }


def build_capture_command(shape: str, config: dict[str, Any]) -> dict[str, Any]:
    """只构造命令模板，不执行、不接触设备。"""
    return {
        "schema": "transfer_v4_capture_command/1",
        "shape": shape,
        "command": (
            "python scripts/slm/transfer_v4_single_model_entry.py "
            f"--shape {shape} --execute --i-have-authorization"
        ),
        "note": "仅模板；本轮不执行。真机运行须先由设备负责人确认光路与采集锁。",
        "auto_stop_conditions": list(AUTO_STOP_CONDITIONS),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", choices=SHAPES, required=True)
    parser.add_argument("--config", type=Path, default=None,
                        help="JSON 配置（默认使用内置 v4 冻结路径）")
    parser.add_argument("--out", type=Path, default=None, help="dry-run 报告输出路径")
    parser.add_argument("--simulate-device", action="store_true",
                        help="纯离线模拟设备探针（不碰硬件）")
    parser.add_argument("--execute", action="store_true",
                        help="显式放行；还须 --i-have-authorization")
    parser.add_argument("--i-have-authorization", action="store_true",
                        help="设备负责人授权确认")
    args = parser.parse_args(argv)

    config = (_load_json(_resolve(args.config)) if args.config is not None
              else {"capture_dir": str(DEFAULT_CAPTURE), "plates_dir": str(DEFAULT_PLATES)})
    try:
        report = preflight(config, args.shape)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        print(f"输入错误: {exc}", file=sys.stderr)
        return 2

    if args.simulate_device:
        report["simulated_device"] = simulate(args.shape)

    authorized = args.execute and args.i_have_authorization
    report["capture_command"] = build_capture_command(args.shape, config)
    report["execute_authorized"] = authorized
    report["device_touched"] = False
    report["mode"] = "execute-authorized" if authorized else "dry-run"

    if args.out is not None:
        _write_json(_resolve(args.out), report)

    print(f"shape={args.shape} mode={report['mode']} "
          f"blocking_pass={report['blocking_pass']} device_touched=False")
    for gate in report["gates"]:
        print(f"  [{'PASS' if gate['pass'] else 'FAIL'}]{'*' if gate['blocking'] else ' '} "
              f"{gate['name']}: {gate['evidence']}")
    if args.simulate_device:
        print(f"  simulated_device truth_pearson={report['simulated_device']['truth_pearson']:.4f}")
    return 0 if report["blocking_pass"] else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
