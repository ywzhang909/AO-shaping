"""稳态 refit 墙钟：真实 ``OnlineTransferAdapter`` + 缓存后的基，**离线**（不占设备）。

把一场 transfer 会话目录整份复制到 ``--work-dir`` 后再动，避免污染原证据。
每个 refit 的墙钟拆成 ``build_fit_model``（建前向/数据）与 ``fit_loss``
（优化器内部损失调用）两段，用模块内**公开**符号的包装实现。

⚠ 读法：``refit#0`` 含首次 CUDA/JIT 预热与首次基构建（``--no-cache`` 时更是
每次现算 1920² Zernike），**只有稳态轮（#1 之后）的墙钟可比**。本脚本
不导入设备工厂、不打开 SLM/CCD。

``--no-cache`` 是对照组开关：把 ``differentiable_defocus_uniformity.
sampled_mode_basis`` 指回未缓存的 ``mode_basis_cache._compute``，等价于改动前
「每次重建都现算基」的旧路径；默认（缓存开启）才是当前生产代码。

用法
----
``python scripts/slm/mil_transfer_refit_timing_20261130.py \\
    --session <会话目录> --out <json> --repeats 3``
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ao_shaping.gui.slm.closed_loop_shaping import (
    AdaptationPolicy,
    OnlineTransferAdapter,
)
from ao_shaping.tools.slm.transfer import fit as ffit

#: 默认检查点与开场标定数据集（相对仓库根，可用参数覆盖）。
DEFAULT_CHECKPOINT = str(
    ROOT / "data" / "slm_models" / "22030108" / "latest" / "frozen_parameters.json"
)
DEFAULT_SOURCE_DATASET = str(ROOT / "data" / "debug" / "closed_loop_timing_20261128_cuda")

#: 政策固定为 MIL 短跑的节奏（与 ``mil_transfer_rounds_20261130`` 一致）。
FIT_ITERATIONS = 40
FIT_LR = 0.01
DETAIL_CHARS = 80
SCHEMA = "mil-refit-timing/1"


def _install_timers() -> tuple[dict[str, float], Callable[[], None]]:
    """包装 ``build_fit_model`` / ``fit_loss`` 计时，返回（累计表, 还原函数）。"""
    orig_build = ffit.build_fit_model
    orig_loss = ffit.fit_loss
    marks: dict[str, float] = {}

    def build_timed(*args: Any, **kwargs: Any) -> Any:
        started = time.perf_counter()
        try:
            return orig_build(*args, **kwargs)
        finally:
            marks["build"] = marks.get("build", 0.0) + time.perf_counter() - started

    def loss_timed(*args: Any, **kwargs: Any) -> Any:
        started = time.perf_counter()
        try:
            return orig_loss(*args, **kwargs)
        finally:
            marks["loss"] = marks.get("loss", 0.0) + time.perf_counter() - started
            marks["loss_calls"] = marks.get("loss_calls", 0.0) + 1.0

    ffit.build_fit_model = build_timed
    ffit.fit_loss = loss_timed

    def restore() -> None:
        ffit.build_fit_model = orig_build
        ffit.fit_loss = orig_loss

    return marks, restore


def _disable_basis_cache() -> None:
    """``--no-cache`` 对照组：把基缓存摘掉，回到每次重建都现算的旧路径。"""
    from ao_shaping.algorithm.signal_processing import differentiable_defocus_uniformity as ddu
    from ao_shaping.algorithm.signal_processing import mode_basis_cache as mbc

    ddu.sampled_mode_basis = mbc._compute


def _stage_session(session: Path, work_dir: Path | None) -> tuple[Path, bool]:
    """把会话目录复制到 work dir，返回（副本路径, 是否为自建临时目录）。"""
    if work_dir is None:
        root = Path(tempfile.mkdtemp(prefix="mil_refit_timing_"))
        owned = True
    else:
        root = Path(work_dir).expanduser()
        root.mkdir(parents=True, exist_ok=True)
        owned = False
    target = root / "session"
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(session, target)
    return target, owned


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "稳态 refit 墙钟（真实 OnlineTransferAdapter，离线不占设备）；"
            "refit#0 含首次 CUDA/JIT 预热，只有稳态轮可比。"
        ),
        allow_abbrev=False,
    )
    parser.add_argument("--session", required=True, type=Path, help="要计时的 transfer 会话目录")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT, help="在位检查点")
    parser.add_argument("--source-dataset", default=DEFAULT_SOURCE_DATASET, help="开场标定数据集")
    parser.add_argument("--device", default="cuda", help="torch 设备（默认 cuda）")
    parser.add_argument("--repeats", type=int, default=3, help="refit 次数（默认 3）")
    parser.add_argument("--span", type=int, default=110, help="分析窗口半宽（像素，默认 110）")
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="会话副本的父目录（默认系统临时目录下唯一子目录）；结束即删除",
    )
    parser.add_argument("--out", type=Path, default=None, help="JSON 输出路径（不给则只打 stdout）")
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="对照组：关掉基缓存，等价于每次重建都现算 1920² Zernike",
    )
    parser.add_argument("--keep-work", action="store_true", help="保留 work dir（排查用）")
    return parser


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.repeats < 1:
        raise ValueError("--repeats 必须 >= 1")
    session = Path(args.session).expanduser().resolve()
    if not (session / "manifest.json").is_file():
        raise ValueError(f"会话目录缺 manifest.json：{session}")

    cache = not bool(args.no_cache)
    work_session, owned = _stage_session(session, args.work_dir)
    print(f"work dir: {work_session.parent}{' (temp)' if owned else ''}", flush=True)
    rows_on_disk = 0
    seed_error: str | None = None
    counts: list[int] = []
    refits: list[dict[str, Any]] = []
    try:
        rows_on_disk = len(json.loads((work_session / "manifest.json").read_text(encoding="utf-8")))
        print(f"rows on disk: {rows_on_disk}", flush=True)

        if cache:
            print("== basis cache ENABLED ==", flush=True)
        else:
            _disable_basis_cache()
            print("== basis cache DISABLED (baseline) ==", flush=True)

        adapter = OnlineTransferAdapter(
            checkpoint=str(args.checkpoint),
            session_dir=work_session,
            span=int(args.span),
            device=str(args.device),
            policy=AdaptationPolicy(
                iterations=FIT_ITERATIONS,
                lr=FIT_LR,
                min_train_rows=2,
                min_validation_rows=1,
                promotion_margin=0.0,
                refit_every=1,
            ),
            source_dataset=str(args.source_dataset),
        )
        seed_error = getattr(adapter, "seed_error", None)
        counts = list(adapter.counts())
        print(f"seeded: {adapter.seeded} seed_error: {seed_error}", flush=True)
        print(f"counts: {counts}", flush=True)

        marks, restore = _install_timers()
        try:
            for index in range(int(args.repeats)):
                marks.clear()
                started = time.perf_counter()
                result = adapter.refit()
                total_s = time.perf_counter() - started
                build_s = marks.get("build", 0.0)
                loss_s = marks.get("loss", 0.0)
                loss_calls = int(marks.get("loss_calls", 0.0))
                detail = str(result.detail)[:DETAIL_CHARS]
                refits.append(
                    {
                        "index": index,
                        "total_s": round(total_s, 6),
                        "build_s": round(build_s, 6),
                        "loss_s": round(loss_s, 6),
                        "loss_calls": loss_calls,
                        "status": result.status,
                        "detail": detail,
                    }
                )
                print(
                    f"refit#{index}: total={total_s:.3f}s build={build_s:.3f}s "
                    f"loss={loss_s:.3f}s calls={loss_calls} "
                    f"status={result.status} detail={detail}",
                    flush=True,
                )
        finally:
            restore()
    finally:
        if not args.keep_work:
            shutil.rmtree(work_session.parent, ignore_errors=True)

    summary = {
        "schema": SCHEMA,
        "session": str(session),
        "repeats": int(args.repeats),
        "cache": cache,
        "rows_on_disk": rows_on_disk,
        "seed_error": seed_error,
        "counts": counts,
        "refits": refits,
    }
    if args.out is not None:
        out_path = Path(args.out).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        print(f"wrote {out_path}", flush=True)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run(args)
    except ValueError as exc:
        print(f"invalid input: {exc}", file=sys.stderr, flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
