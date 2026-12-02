"""Render one experiment report as a single-file HTML page for artifacts.

报告是实验中唯一能跨会话保留的证据，但在编辑器里读、在手机上读都不方便。
本脚本把 ``report/`` 下的一份 markdown 报告渲染成自包含的 HTML
（图片内联为 ``data:`` URI），再交给 ``magpie-artifacts`` 的
``publish_artifact`` 发布为本机私密页面，多个版本自动保留。

只读报告与其引用的图片，不加载任何设备，也不改报告源文件::

    python scripts/report/render_report_artifact.py report/shape_trials/<dir>/<file>.md

默认输出在报告旁边 ``<stem>.artifact.html``（已 gitignore）。用法与发布步骤见
``docs/dev/report_artifact.md``。
"""

from __future__ import annotations

import argparse
import base64
import dataclasses
import sys
from datetime import datetime
from pathlib import Path

from loguru import logger

from ao_shaping.utils.io.report_html import (
    ImageResolver,
    InlineImage,
    convert_markdown,
    render_report_html,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

#: 能安全内联为 ``data:`` URI 的图片格式。
MIME_BY_SUFFIX: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".svg": "image/svg+xml",
}


def _locate(target: str, report_dir: Path) -> Path | None:
    """Find an image reference: absolute, relative to the report, or to the repo."""
    raw = Path(target)
    candidates = [raw] if raw.is_absolute() else [report_dir / raw, REPO_ROOT / raw]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _build_resolver(
    report_dir: Path,
    *,
    enabled: bool,
    per_image_bytes: int,
    total_bytes: int,
) -> tuple[ImageResolver, dict[str, int]]:
    """Build the image resolver and the running tally of embedded bytes."""
    embedded = {"bytes": 0, "count": 0}
    cache: dict[str, InlineImage] = {}

    def resolve(target: str) -> InlineImage | None:
        if target.startswith(("http://", "https://")):
            return InlineImage(target)
        if not enabled:
            return InlineImage("", note="已用 --no-images 关闭内联")
        path = _locate(target, report_dir)
        if path is None:
            return InlineImage("", note="文件不存在")
        mime = MIME_BY_SUFFIX.get(path.suffix.lower())
        if mime is None:
            return InlineImage("", note=f"{path.suffix or '无扩展名'} 不是可内联的图片格式")
        key = str(path.resolve())
        if key in cache:
            return cache[key]
        size = path.stat().st_size
        if size > per_image_bytes:
            return InlineImage("", note=f"{size / 1e6:.1f} MB 超过单图上限 {per_image_bytes / 1e6:.1f} MB")
        if embedded["bytes"] + size > total_bytes:
            return InlineImage("", note=f"超过整页图片总量上限 {total_bytes / 1e6:.1f} MB")
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        embedded["bytes"] += size
        embedded["count"] += 1
        image = InlineImage(f"data:{mime};base64,{data}")
        cache[key] = image
        return image

    return resolve, embedded


def _source_label(report_path: Path) -> str:
    try:
        return report_path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(report_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="把实验报告 markdown 渲染成可发布为 artifacts 页面的单文件 HTML。",
    )
    parser.add_argument("report", type=Path, help="报告 markdown 路径，如 report/shape_trials/<dir>/<file>.md")
    parser.add_argument("--out", type=Path, help="输出 HTML 路径；默认写在报告旁边 <stem>.artifact.html")
    parser.add_argument("--title", help="覆盖页面标题（默认取报告第一个 # 标题）")
    parser.add_argument("--max-image-mb", type=float, default=4.0, help="单张图片内联上限（MB，默认 4）")
    parser.add_argument("--max-total-image-mb", type=float, default=12.0, help="整页图片内联总量上限（MB，默认 12）")
    parser.add_argument("--no-images", action="store_true", help="不内联图片，只保留占位与文件名")
    args = parser.parse_args(argv)

    report_path = args.report if args.report.is_absolute() else Path.cwd() / args.report
    if not report_path.is_file():
        logger.error(f"报告不存在: {report_path}")
        return 2

    resolver, embedded = _build_resolver(
        report_path.parent,
        enabled=not args.no_images,
        per_image_bytes=int(args.max_image_mb * 1e6),
        total_bytes=int(args.max_total_image_mb * 1e6),
    )
    text = report_path.read_text(encoding="utf-8")
    converted = convert_markdown(text, image_resolver=resolver)
    if args.title:
        converted = dataclasses.replace(converted, title=args.title)

    page = render_report_html(
        converted,
        source_label=_source_label(report_path),
        generated_at=datetime.now().strftime("%Y-%m-%d %H:%M"),
    )
    out_path = args.out or report_path.with_name(f"{report_path.stem}.artifact.html")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(page, encoding="utf-8")

    logger.info(
        f"标题: {converted.title} | 章节: {len([h for h in converted.headings if h[0] == 2])} 个二级 | "
        f"图片: 内联 {embedded['count']} 张 / {embedded['bytes'] / 1e6:.2f} MB, 未内联 {len(converted.image_notes)} 张 | "
        f"页面: {len(page) / 1024:.0f} KiB"
    )
    for note in converted.image_notes:
        logger.warning(f"未内联: {note}")
    logger.info(
        '发布: publish_artifact({"file_path": "<下面这行路径>"})；'
        "同一报告再次渲染后用返回的 id 重新发布，版本自动保留。"
    )
    print(out_path.resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
