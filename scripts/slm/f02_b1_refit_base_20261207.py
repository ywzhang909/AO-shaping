# -*- coding: utf-8 -*-
"""F02 B-1 物理预测真实重拟合的准备与留档入口（离线，不碰设备）。

背景
----
``docs/dev/train_split_forward_model_refit_20261203.md`` §2 记录：B-1 lane 只有
经验响应矩阵 R，没有 128 网格的 ``frozen_parameters.json`` 基座。实际排查发现：

1. 合法基座已经存在：``20261124_transfer_geometry_v1/fit_baseline`` 是生产
   ``fit()`` 在 128 网格上、用 6 条 ``split=train`` 探针（另有 6 条独立
   validation）产出的物理 checkpoint，且未被后续产物覆盖。
2. B-1 采集清单缺少 ``full_scale``，12-bit 峰值 ~1586–2400 被历史默认 255
   门控全部判为无效，``geometry()`` 报 ``both ramp axes required``。
3. B-1 清单只有 train / calibration，没有 validation；``fit.load_dataset``
   的历史双折保护会拒绝全 train 数据集。

本脚本只做两件事：在**新派生目录**里补写从 ``config.json::bit_depth`` 推得的
``full_scale=4095``，并把 7 条 train 来源探针（p06 每个 Z5–Z11 各 1 条）显式
划为 validation，使生产脚本 train-only 拟合 + 独立验证评分得以运行；然后调用
未改动的 ``scripts/slm/refit_transfer_forward.py``。原始 npz / manifest /
历史 checkpoint / 冻结阈值均不修改。

    python scripts/slm/f02_b1_refit_base_20261207.py --dry-run
    python scripts/slm/f02_b1_refit_base_20261207.py

"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from loguru import logger

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from scripts.slm import refit_transfer_forward as refit

SOURCE = ROOT / "data" / "debug" / "slm_transfer" / "b1_single_mode_train_20261203"
BASE_CHECKPOINT = (
    ROOT / "data" / "debug" / "slm_transfer" / "20261124_transfer_geometry_v1"
    / "fit_baseline" / "frozen_parameters.json"
)
DEFAULT_OUT = SOURCE / "derived" / "refit_forward_20261207"
VALIDATION_MODES = (5, 6, 7, 8, 9, 10, 11)
VALIDATION_FILES = (
    "sample_0149.npz",  # p06_Z5_+0.10
    "sample_0153.npz",  # p06_Z6_+0.10
    "sample_0157.npz",  # p06_Z7_+0.10
    "sample_0161.npz",  # p06_Z8_+0.10
    "sample_0165.npz",  # p06_Z9_+0.10
    "sample_0169.npz",  # p06_Z10_+0.10
    "sample_0173.npz",  # p06_Z11_+0.10
)
REQUIRED_CHECKPOINT_KEYS = (
    "defocus_diopter", "origin", "amplitude_center", "amplitude_width",
    "residual_noll_radians", "gain", "background", "sigma_ccd_px",
    "ramp_matrix", "grid_size", "fft_size", "pixel_samples",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_if_unchanged(path: Path, payload: str) -> bool:
    """Write a text artefact once; refuse to silently overwrite a changed copy."""
    data = payload.encode("utf-8")
    if path.exists():
        if path.read_bytes() == data:
            return False
        raise SystemExit(f"derived artefact changed since creation; refusing to overwrite: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return True


def prepare_derived_dataset(source: Path, out: Path) -> tuple[Path, dict[str, Any]]:
    """Create a train-only derived dataset with bit-depth-aware validity gate."""
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    grid = int(config.get("grid", 0))
    bit_depth = int(config.get("bit_depth", 0))
    if grid != 128 or bit_depth <= 0:
        raise SystemExit(f"unexpected capture spec: grid={grid}, bit_depth={bit_depth}")
    full_scale = 2**bit_depth - 1
    if full_scale != 4095:
        raise SystemExit(f"expected Mono12 full scale 4095; got {full_scale}")

    manifest_path = source / "manifest.json"
    raw_rows = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw_rows, list) or not raw_rows:
        raise SystemExit("source manifest is not a non-empty row list")
    sources_by_file = {row.get("file"): row for row in raw_rows}
    if len(sources_by_file) != len(raw_rows):
        raise SystemExit("source manifest has duplicated payload references")
    validation_labels = {
        name: f"p06_Z{mode}_+0.10"
        for name, mode in zip(VALIDATION_FILES, VALIDATION_MODES, strict=True)
    }
    for name, label in validation_labels.items():
        row = sources_by_file.get(name)
        if row is None or row.get("split") != "train" or row.get("label") != label:
            raise SystemExit(f"validation selection mismatch: {name} expected {label}")

    derived = out / "dataset"
    derived.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for row in raw_rows:
        prepared = dict(row)
        prepared["full_scale"] = full_scale
        if prepared["file"] in validation_labels:
            prepared["split"] = "validation"
        rows.append(prepared)
    write_if_unchanged(
        derived / "manifest.json",
        json.dumps(rows, indent=2, ensure_ascii=False) + "\n",
    )
    write_if_unchanged(
        derived / "config.json",
        (source / "config.json").read_text(encoding="utf-8"),
    )

    linked = 0
    for name in sources_by_file:
        src = source / str(name)
        dst = derived / str(name)
        if not src.is_file():
            raise SystemExit(f"source payload missing: {src}")
        if dst.exists():
            if dst.stat().st_size != src.stat().st_size or dst.stat().st_ino != src.stat().st_ino:
                raise SystemExit(f"derived payload is not the original hardlink: {dst}")
            continue
        os.link(src, dst)
        linked += 1

    counts: dict[str, int] = {}
    for row in rows:
        counts[str(row["split"])] = counts.get(str(row["split"]), 0) + 1
    info_path = derived / "derive_manifest.json"
    if info_path.exists():
        info = json.loads(info_path.read_text(encoding="utf-8"))
        if (info.get("derived_manifest_sha256") != sha256(derived / "manifest.json")
                or info.get("source_manifest_sha256") != sha256(manifest_path)
                or info.get("split_counts") != counts):
            raise SystemExit(f"derived dataset no longer matches its provenance: {info_path}")
    else:
        info = {
            "generated": utc_now(),
            "source_dataset": str(source),
            "source_manifest_sha256": sha256(manifest_path),
            "source_config_sha256": sha256(source / "config.json"),
            "derived_dataset": str(derived),
            "derived_manifest_sha256": sha256(derived / "manifest.json"),
            "full_scale": full_scale,
            "full_scale_source": f"config.json::bit_depth={bit_depth} -> 2**{bit_depth}-1",
            "validation_files": [dict(file=name, label=label)
                                 for name, label in validation_labels.items()],
            "validation_rule": "p06 每个 Z5–Z11 取 +0.10 的较低文件序号，共 7 条 train 来源探针；无 test 行",
            "split_counts": counts,
            "hardlinks_created": linked,
            "hardlinks_total": len(sources_by_file),
        }
        write_if_unchanged(
            info_path,
            json.dumps(info, indent=2, ensure_ascii=False) + "\n",
        )
    logger.info(
        f"derived dataset ready: {derived}; splits={counts}; {linked} new hardlinks; "
        f"full_scale={full_scale}"
    )
    return derived, info


def checkpoint_fields(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    missing = [key for key in REQUIRED_CHECKPOINT_KEYS if key not in payload]
    if missing:
        raise SystemExit(f"base checkpoint missing required fields: {missing}")
    if int(payload["grid_size"]) != 128:
        raise SystemExit(f"base checkpoint grid is {payload['grid_size']}, not 128")
    if len(payload["ramp_matrix"]) != 2 or any(
        len(row) != 2 for row in payload["ramp_matrix"]
    ):
        raise SystemExit("base checkpoint ramp_matrix is not 2x2")
    return {
        "path": str(path),
        "sha256": sha256(path),
        "grid_size": int(payload["grid_size"]),
        "fft_size": int(payload["fft_size"]),
        "pixel_samples": int(payload["pixel_samples"]),
        "origin": payload["origin"],
        "defocus_diopter": float(payload["defocus_diopter"]),
        "ramp_matrix": payload["ramp_matrix"],
        "ramp_matrix_shape": [len(payload["ramp_matrix"]), len(payload["ramp_matrix"][0])],
        "residual_noll_radians": payload["residual_noll_radians"],
        "gain": float(payload["gain"]),
        "background": float(payload["background"]),
        "phase_gain": payload.get("phase_gain", 1.0),
        "command_panel_layout": payload.get("command_panel_layout", "control_grid"),
    }


def build_argv(derived: Path, out: Path, checkpoint: Path,
               args: argparse.Namespace) -> list[str]:
    argv = [
        "--dataset", str(derived),
        "--checkpoint", str(checkpoint),
        "--out", str(out / "refit"),
        "--score-splits", "validation",
        "--expect-splits", "train=161,validation=7,calibration=10",
        "--iterations", str(args.iterations),
        "--patience", str(args.patience),
        "--min-delta", str(args.min_delta),
        "--span", str(args.span),
        "--adaptation", args.adaptation,
        "--radiometry", args.radiometry,
        "--device", args.device,
    ]
    if args.dry_run:
        argv.append("--dry-run")
    return argv


def write_artefacts(out: Path, args: argparse.Namespace, derived_info: dict[str, Any],
                    base: dict[str, Any], argv: list[str]) -> None:
    provenance = json.loads((out / "refit" / "refit_provenance.json").read_text(encoding="utf-8"))
    best = json.loads((out / "refit" / "result.json").read_text(encoding="utf-8"))
    metrics = provenance["metrics"]
    gates = provenance["gates"]
    results = {
        "status": "真实 B-1 物理预测重拟合完成",
        "generated": utc_now(),
        "command": "python scripts/slm/f02_b1_refit_base_20261207.py "
                   + ("--dry-run " if args.dry_run else "") + f"--iterations {args.iterations}",
        "refit_transfer_forward_argv": argv,
        "base_checkpoint": base,
        "derived_dataset": derived_info,
        "fit_result": {
            "best_iteration": best.get("iteration"),
            "best_loss": best.get("loss"),
            "base_ramp_matrix": best.get("base_ramp_matrix"),
            "learned_geometry_correction": best.get("learned_geometry_correction"),
        },
        "metrics": metrics,
        "gates": gates,
        "refit_checkpoint": str(out / "refit" / "frozen_parameters.json"),
        "refit_checkpoint_sha256": sha256(out / "refit" / "frozen_parameters.json"),
        "provenance_sha256": sha256(out / "refit" / "refit_provenance.json"),
        "two_pi_source": {
            "phase_gain": base["phase_gain"],
            "encoding_scale": 1023,
            "source": "[slm] two_pi_grayscale 缺省 1023；设备相位表 1064 nm 读数 993 仅诊断，不参与 rad→gray 编码",
            "evidence": [
                "src/ao_shaping/drivers/slm/santec/driver.py:74-92",
                "report/device-calibration/logs/archive/two_pi_grayscale_source_decision_20261119.md",
                "data/debug/slm_transfer/b1_single_mode_train_20261203/manifest.json::panel_gray 最大值 1022/1023",
            ],
        },
        "conclusion": (
            "基座为生产 fit() 在 128 网格、6 条 train + 6 条 validation 上产出的物理 checkpoint；"
            "本次只用 161 条 train 来源探针拟合，7 条 train 来源探针划为独立 validation 评分，"
            "calibration 与 test 均未进入训练掩码。"
        ),
    }
    write_if_unchanged(out / "results.json", json.dumps(results, indent=2, ensure_ascii=False) + "\n")

    base_val = metrics["base"]["validation"]
    refit_val = metrics["refit"]["validation"]
    lines = [
        "# F02 B-1 128 网格物理预测重拟合（2026-12-07）",
        "",
        "## 结论",
        "",
        "真实 B-1 重拟合已完成。基座 checkpoint 由生产 `fit()` 在 128 网格上、"
        "用 6 条 train 探针（另有 6 条独立 validation）生成，本次重拟合只使用 "
        "B-1 的 161 条 train 来源探针，7 条 train 来源探针留作 validation，"
        "calibration 与 test 行从未进入训练掩码。冻结判据、预注册阈值和历史报告均未修改。",
        "",
        f"- validation 相关度：base {base_val['correlation']:.4f} → refit {refit_val['correlation']:.4f}",
        f"- validation 相对 L2：base {base_val['relative_l2']:.4f} → refit {refit_val['relative_l2']:.4f}",
        f"- 门禁：`{json.dumps(gates, ensure_ascii=False)}`",
        "",
        "## 合法基座证据",
        "",
        f"- 路径：`{base['path']}`",
        f"- SHA256：`{base['sha256']}`",
        f"- 网格：`{base['grid_size']}`；ramp_matrix shape：`{base['ramp_matrix_shape']}`",
        f"- origin：`{base['origin']}`；defocus_diopter：`{base['defocus_diopter']}`",
        f"- 2π 来源：`phase_gain={base['phase_gain']}`（historical），rad→gray 编码标度 1023，"
        "设备 1064 nm 相位表读数 993 仅作诊断，不参与编码。",
        "- 生成证据：`data/debug/slm_transfer/20261124_transfer_geometry_v1/fit_baseline/provenance.json` "
        "记录 `dataset=20261124_transfer_geometry_v1`、`train_all=False`、6 train + 6 validation、"
        "`iterations=100`、`device=cpu`。",
        "",
        "## 派生数据与修复",
        "",
        "- 原始 B-1 manifest 缺 `full_scale`，12-bit 峰值被默认 255 门控全部判无效；"
        "派生清单从 `config.json::bit_depth=12` 写入 `full_scale=4095`。",
        "- 原始 B-1 manifest 全为 train；派生清单把 p06 每个 Z5–Z11 的 `+0.10` 低序号行共 7 条"
        "划为 validation，使生产 train-only 拟合与独立评分成立。",
        f"- 派生目录：`{derived_info['derived_dataset']}`",
        f"- 原始 manifest SHA256：`{derived_info['source_manifest_sha256']}`",
        f"- 派生 manifest SHA256：`{derived_info['derived_manifest_sha256']}`",
        f"- 硬链接：`{derived_info['hardlinks_total']}` 个 npz，原始字节不复制不改写。",
        "",
        "## 命令",
        "",
        "```",
        f"{results['command']}",
        "python scripts/slm/refit_transfer_forward.py " + " ".join(argv[:-1] if args.dry_run else argv),
        "```",
        "",
        "## 限制",
        "",
        "- base 与 B-1 分别来自 cam 0 / cam 1，曝光 0.063 / 0.071 ms；"
        "本结果不得解释成算法改善或光路退化。",
        "- 7 条 validation 来自 train 来源探针，不是独立新采集；结论只支持本拟合口径下的相对比较。",
        "",
    ]
    write_if_unchanged(out / "summary.md", "\n".join(lines))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--checkpoint", type=Path, default=BASE_CHECKPOINT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--span", type=int, default=160)
    parser.add_argument("--adaptation", choices=("auto", "full", "alignment"), default="full")
    parser.add_argument("--radiometry", choices=("shared", "exposure"), default="exposure")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    source = args.source.resolve()
    out = args.out.resolve()
    args.checkpoint = args.checkpoint.resolve()
    if args.checkpoint != BASE_CHECKPOINT:
        logger.warning(f"using non-default checkpoint: {args.checkpoint}")
    base = checkpoint_fields(args.checkpoint)
    derived, derived_info = prepare_derived_dataset(source, out)
    argv = build_argv(derived, out, args.checkpoint, args)
    logger.info(f"refit_transfer_forward argv: {' '.join(argv)}")
    code = refit.main(argv)
    if code != 0:
        raise SystemExit(f"refit_transfer_forward returned {code}")
    if args.dry_run:
        return 0
    write_artefacts(out, args, derived_info, base, argv)
    logger.info(f"results and summary written under {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
