"""v4 刀口复测——低曝光重做实验的设备入口（2026-12-18，需用户书面放行）。

定位
----
冻结包装脚本 ``hwverify_pupil_knife_v4_device_ready_20261217.py`` 把扫描曝光
``EXPOSURE_MS = 0.031`` 写死在函数体内多处，并把它当作冻结锚点硬比较。用户
2026-12-18 裁定「按新实验、以更低曝光重做 v4 首轮扫描」，**冻结门控原文不改**。
本模块以**独立实验入口**实现：只替换扫描曝光，判据、扫描几何、半宽、`K=64`、
`243` 点、`8 px` 步长、近侧 `500 px` 等**全部直接取冻结包装脚本的常量与函数**，
不复制任何判据实现。

允许进入本入口的唯一条件
------------------------
1. 先跑 ``pupil_knife_v4_probe_exposure_replan_20261218.py`` 得到
   ``probe_exposure_plan.json`` 且其 ``verdict.recommand_exposure_ms`` 非空；
2. 本入口用 ``--exposure-ms`` 给出的值必须与该 recomman_d 值**逐位相等**；
3. 曝光必须严格低于冻结曝光 ``0.031 ms``，且不低于相机下限 ``0.02 ms``；
4. 预注册仍须已冻结、留存行不得为「未决定」；光路六项探测记录须 ``probe_status=ok``；
5. 其余全部沿用冻结包装脚本的 ``run_device`` 实现与判据。

用法::

    $env:AO_SKIP_CUBLAS_PRELOAD='1'
    $env:PYTHONPATH='src'
    .venv\\Scripts\\python.exe scripts/slm/pupil_knife_v4_replan_device_20261218.py \\
        --device-released --playbook-ack \\
        --p1-probe data/debug/pupil_knife_v4_replan_20261218/P1_probe/probe_exposure_plan.json \\
        --out data/debug/pupil_knife_v4_replan_20261218/device_<UTC> \\
        --optical-path-record data/debug/optical_path_probe/pupil_knife_v4_20261217/20261218_011616Z/optical_path_record.json
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

WRAPPER_PATH = Path(__file__).resolve()
V4_DEVICE_READY_REL = Path("scripts") / "slm" / "hwverify_pupil_knife_v4_device_ready_20261217.py"
CAMERA_MIN_EXPOSURE_MS = 0.02


def _load(name: str, rel: Path) -> Any:
    path = REPO_ROOT / rel
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载模块：{path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


KV4 = _load("ke_v4_device_ready_experiment", V4_DEVICE_READY_REL)


def _iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_p1_probe(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise SystemExit(f"拒绝：P1 预检证据不存在：{path}")
    probe = json.loads(path.read_text(encoding="utf-8"))
    if probe.get("schema") != "pupil-knife-v4-probe-exposure-1":
        raise SystemExit(f"拒绝：P1 预检证据 schema 不符：{probe.get('schema')!r}")
    picked = probe.get("verdict", {}).get("recommand_exposure_ms")
    if picked is None:
        raise SystemExit(
            "拒绝：P1 预检未给出推荐曝光（verdict.recommand_exposure_ms 为空）；"
            "不得在本实验模式下自行选曝光"
        )
    probe["_source_path"] = str(path)
    return probe


@contextlib.contextmanager
def _override_exposure(exposure_ms: float):
    """临时替换冻结模块的 EXPOSURE_MS 常量（仅覆盖函数体内的名字查找）。

    冻结模块在函数体内多处直接引用模块级 ``EXPOSURE_MS``；这里用一个代理命名
    空间让这些查找拿到实验曝光。模块级常量对象本身在退出时恢复，冻结值不被改写，
    且在 ``config.json`` 内同时记录 ``prereg.exposure_ms_frozen`` 与
    ``experiment.exposure_ms`` 以便审计。
    """
    original = KV4.EXPOSURE_MS
    if abs(float(original) - float(exposure_ms)) < 1e-12:
        raise RuntimeError("实验曝光不得等于冻结曝光（0.031 ms）")
    KV4.EXPOSURE_MS = float(exposure_ms)
    try:
        yield
    finally:
        KV4.EXPOSURE_MS = original


def run_experiment(args: argparse.Namespace) -> int:
    if not args.device_released:
        print("拒绝：--device-released 未给出，用户书面放行前不得进入实验模式", file=sys.stderr)
        return 2
    if not args.playbook_ack:
        print("拒绝：必须 --playbook-ack 确认已读 P1 playbook", file=sys.stderr)
        return 2
    playbook = (
        REPO_ROOT / "libs" / "skills" / "slm-mil-transfer" / "playbooks" /
        "P1-v4-replan-lowexposure-20261218.md"
    )
    if not playbook.is_file():
        print(f"拒绝：playbook 不存在：{playbook.relative_to(REPO_ROOT).as_posix()}", file=sys.stderr)
        return 2

    probe = _load_p1_probe(Path(args.p1_probe))
    picked = float(probe["verdict"]["recommand_exposure_ms"])
    exp = float(args.exposure_ms)
    if abs(exp - picked) > 1e-12:
        print(
            f"拒绝：--exposure-ms={exp} 与 P1 预检选定值 {picked} 不一致；"
            "本实验模式下不得自行选曝光",
            file=sys.stderr,
        )
        return 2
    if not (CAMERA_MIN_EXPOSURE_MS <= exp < KV4.EXPOSURE_MS):
        print(
            f"拒绝：实验曝光必须在 [{CAMERA_MIN_EXPOSURE_MS}, {KV4.EXPOSURE_MS}) ms 内，收到 {exp}",
            file=sys.stderr,
        )
        return 2

    out_root = Path(args.out)
    resolved = out_root.resolve()
    debug_root = (REPO_ROOT / "data" / "debug").resolve()
    if debug_root not in resolved.parents:
        print(f"拒绝：输出目录必须位于 data/debug/ 下：{resolved}", file=sys.stderr)
        return 2
    if resolved.exists() and any(resolved.iterdir()):
        print(f"拒绝：输出目录必须为新目录或空目录：{resolved}", file=sys.stderr)
        return 2

    preset = SimpleNamespace(
        device=True,
        device_released=True,
        out=str(out_root),
        exposure_ms=exp,
        slm_number=int(args.slm_number),
        cam_type=str(args.cam_type),
        cam_id=int(args.cam_id),
        wait_until_idle=float(args.wait_until_idle),
        post_acquire_delay_s=float(args.post_acquire_delay_s),
        optical_path_record=list(args.optical_path_record or []),
    )
    exp_name = Path(args.p1_probe).name
    exp_sha = KV4._sha256_file(Path(args.p1_probe))
    print(
        "v4 低曝光重做实验（判据原文不改，仅替换扫描曝光）："
        f"frozen={KV4.EXPOSURE_MS} ms → experiment={exp} ms；"
        f"P1 证据 {exp_name} sha256={exp_sha[:12]}…"
    )

    rc = 0
    with _override_exposure(exp):
        rc = KV4.run_device(preset)

    # 在 manifest 里补实验标记（run_device 写完后追加，不改判据与既有字段）
    manifest_path = out_root / "manifest.json"
    if manifest_path.is_file():
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        payload.setdefault("experiment", {})
        payload["experiment"].update(
            {
                "kind": "v4_low_exposure_replan",
                "decided_by_user_utc_date": "2026-12-18",
                "prereg_exposure_ms_frozen": float(KV4.EXPOSURE_MS),
                "experiment_exposure_ms": exp,
                "criteria_source": "frozen_wrapper_unchanged",
                "p1_probe_file": exp_name,
                "p1_probe_sha256": exp_sha,

                "gate_text_unchanged": (
                    "G1′/G2–G5/G6′ 与 §3.1 中止条件均为冻结原文；本实验只替换扫描曝光"
                ),
            }
        )
        _write_json(manifest_path, payload)
        _log_experiment_marker(out_root, exp, exp_sha, exp_name)

    return int(rc)


def _log_experiment_marker(out_root: Path, exp_ms: float, probe_sha: str, probe_name: str) -> None:
    """把实验标记追加到 run_device 已建立的 loguru 文件 sink。"""
    try:
        from loguru import logger

        logger.info(
            "v4 低曝光重做实验：frozen={} ms → experiment={} ms；判据原文不改；P1 {} sha256={}",
            KV4.EXPOSURE_MS,
            exp_ms,
            probe_name,
            probe_sha,
        )
    except Exception:  # 日志写失败不得影响采集结果
        pass


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="v4 低曝光重做实验的设备入口（判据原文复用冻结包装脚本）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--device-released", action="store_true", help="用户已书面放行设备")
    p.add_argument("--playbook-ack", action="store_true", help="确认已读 P1 playbook")
    p.add_argument("--p1-probe", required=True, help="P1 预检产出的 probe_exposure_plan.json")
    p.add_argument("--out", required=True, help="新实验目录（data/debug 下新空目录）")
    p.add_argument("--exposure-ms", type=float, required=True, help="必须等于 P1 预检选定曝光")
    p.add_argument("--slm-number", type=int, default=1)
    p.add_argument("--cam-type", default="daheng")
    p.add_argument("--cam-id", type=int, default=0)
    p.add_argument("--wait-until-idle", type=float, default=900.0)
    p.add_argument("--post-acquire-delay-s", type=float, default=210.0)
    p.add_argument("--optical-path-record", action="append", default=[])
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return run_experiment(args)


if __name__ == "__main__":
    raise SystemExit(main())
