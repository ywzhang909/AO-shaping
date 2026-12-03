"""``python -m ao_shaping.tools.slm.phase_speed`` 命令行入口.

参数类 :class:`SpeedConfig` 是本工具 CLI 的**唯一**选项真源; 字段顺序即
``--help`` 顺序. 默认值只写在 dataclass 字段上, ``with_params`` 负责注入
click 选项 (在 ``option(...)`` 里再写 ``default=`` 会 ``TypeError``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import click

from ao_shaping.drivers.ccd.common import CAMERA_TYPE_CHOICES
from ao_shaping.utils.cli.params import option, with_params

from .measure import (
    CAMERA_TRIGGER_SOURCES,
    build_plan_payload,
    run_speed_measurement,
    write_plan,
)


@dataclass
class SpeedConfig:
    """相位变化速度测量 CLI 参数.

    关键默认值说明:
        * ``gray-a=0`` / ``gray-b=993``: 1064nm 台的 2π 典型灰度读数 (设备
          动态查询为准), 覆盖一个完整 2π 相位周期, 平场强度几乎不变 ⇒
          用 ``--pattern blaze`` 才能看到 0 级调制度变化.
        * ``n-frames=60``: 逐帧记录的默认长度; ``fps`` 由实测帧间隔推算.
    """

    out_dir: Annotated[
        Path,
        option("--out-dir", type=click.Path(path_type=Path), help="产物目录 (默认 data/phase_speed)"),
    ] = Path("data/phase_speed")
    slm_number: Annotated[int, option("--slm-number", help="SLM 设备编号 (默认 1)")] = 1
    wavelength_nm: Annotated[
        int, option("--wavelength-nm", help="SLM 工作波长 nm (默认 1064)")
    ] = 1064
    cam_type: Annotated[
        str,
        option(
            "--cam-type",
            type=click.Choice(CAMERA_TYPE_CHOICES),
            help="相机后端类型 (默认 daheng)",
        ),
    ] = "daheng"
    cam_id: Annotated[int, option("--cam-id", help="相机编号 (默认 0)")] = 0
    exposure_ms: Annotated[
        float | None,
        option(
            "--exposure-ms",
            help=(
                "显式设置曝光 ms (默认 None=不在采集前改曝光, 沿用相机构造默认 5.0); "
                "由用户按 SLM 刷新周期选择, 工具不假设整数刷新周期自动对齐"
            ),
        ),
    ] = None
    trigger_output: Annotated[
        bool,
        option(
            "--trigger-output",
            is_flag=True,
            help="采集前打开 SLM Trigger OUT, 结束后关闭 (默认关闭; 仅此开关)",
        ),
    ] = False
    camera_trigger: Annotated[
        str | None,
        option(
            "--camera-trigger",
            type=click.Choice(CAMERA_TRIGGER_SOURCES),
            help=(
                "相机触发源: software=逐帧发软件触发; line0/line2/line3=等待外部硬件沿 "
                "(默认 None=连续采集)"
            ),
        ),
    ] = None
    gray_a: Annotated[int, option("--gray-a", help="阶跃前平场灰度 (默认 0)")] = 0
    gray_b: Annotated[int, option("--gray-b", help="阶跃后平场灰度 (默认 993)")] = 993
    n_frames: Annotated[
        int, option("--n-frames", help="阶跃后采集帧数 (默认 60)")
    ] = 60
    capture_window_s: Annotated[
        float | None,
        option(
            "--capture-window-s",
            help=(
                "阶跃后按墙钟秒数采集: 给定时 n-frames 仅作帧数硬上限, 实际帧数"
                "由真实帧率决定 (ROI 提帧率后仍能覆盖足够长的稳定过程; 默认 None=固定帧数)"
            ),
        ),
    ] = None
    settle_s: Annotated[
        float,
        option("--settle-s", help="写入相位后的额外稳定等待秒数 (默认 0.0, 即不额外等)"),
    ] = 0.0
    pattern: Annotated[
        str,
        option(
            "--pattern",
            type=click.Choice(["flat", "blaze"]),
            help="相位图案: flat=平场两灰度 (0级基本不变); blaze=闪耀光栅深度阶跃 (0级亮度变化)",
        ),
    ] = "flat"
    period_px: Annotated[
        float, option("--period-px", help="blaze 图案的光栅周期 px (默认 16.0)")
    ] = 16.0
    save_frames: Annotated[
        bool,
        option("--save-frames", is_flag=True, help="保存原始帧为 npz (默认关闭)"),
    ] = False
    tag: Annotated[
        str,
        option("--tag", help="产物文件前缀标签 (默认 phase_speed)"),
    ] = "phase_speed"
    baseline_window: Annotated[
        int, option("--baseline-window", help="基准电平用起始帧数 (默认 3)")
    ] = 3
    settle_window: Annotated[
        int, option("--settle-window", help="终值电平用末尾帧数 (默认 3)")
    ] = 3
    settle_fraction: Annotated[
        float, option("--settle-fraction", help="稳定带占阶跃幅度比例 (默认 0.1)")
    ] = 0.1
    response_fraction: Annotated[
        float, option("--response-fraction", help="响应判据占阶跃幅度比例 (默认 0.9)")
    ] = 0.9
    roi_center: Annotated[
        tuple[int, int] | None,
        option(
            "--roi-center",
            type=str,
            help="相机 ROI 中心 (col,row), 如 1103,1228; 默认全帧",
        ),
    ] = None
    roi_size: Annotated[
        tuple[int, int] | None,
        option(
            "--roi-size",
            type=str,
            help="相机 ROI 尺寸 (宽,高), 如 128,128; 默认全帧",
        ),
    ] = None
    metric: Annotated[
        str,
        option(
            "--metric",
            type=click.Choice(["peak", "window_sum"]),
            help="远场指标: peak=中心单像素 (默认); window_sum=中心窗口扣背景求和 (抗单像素噪声)",
        ),
    ] = "peak"
    window_radius: Annotated[
        int,
        option("--window-radius", help="window_sum 窗口半径 px (默认 16)"),
    ] = 16
    reference_mode: Annotated[
        str,
        option(
            "--reference-mode",
            type=click.Choice(["none", "annulus"]),
            help=(
                "参考通道: none=只测 0 级信号 (默认, 旧行为); annulus=同时测 0 级窗口外"
                "环形区均值, 用 signal/reference 消掉面板刷新造成的乘性共模闪烁"
            ),
        ),
    ] = "none"
    reference_inner_px: Annotated[
        int,
        option(
            "--reference-inner-px",
            help="参考环形区内半径 px; <=0 取 window_radius+8 (默认 0)",
        ),
    ] = 0
    reference_outer_px: Annotated[
        int,
        option(
            "--reference-outer-px",
            help="参考环形区外半径 px; <=0 取帧边界 (默认 0)",
        ),
    ] = 0
    zero_center: Annotated[
        tuple[int, int] | None,
        option(
            "--zero-center",
            type=str,
            help="0 级中心 (ROW,COL), 如 1105,1226; 默认 None=逐帧 argmax",
        ),
    ] = None
    dwell_frames: Annotated[
        int,
        option("--dwell-frames", help="驻留稳定判据窗口帧数 (默认 10)"),
    ] = 10
    slope_window: Annotated[
        int,
        option("--slope-window", help="斜率稳定判据窗口帧数 (默认 10)"),
    ] = 10
    slope_stable_windows: Annotated[
        int,
        option("--slope-stable-windows", help="斜率稳定判据需连续满足的窗口数 (默认 5)"),
    ] = 5
    slope_threshold_frac: Annotated[
        float,
        option(
            "--slope-threshold-frac",
            help="斜率阈值占阶跃幅度比例 (默认 0.05); 对绝对电平漂移鲁棒",
        ),
    ] = 0.05
    bit_depth: Annotated[
        int | None,
        option(
            "--bit-depth",
            help="相机输出位深 (8/12/16); 默认 None=不切换, 沿用相机当前位深",
        ),
    ] = None
    plan_only: Annotated[
        bool,
        option(
            "--plan-only",
            is_flag=True,
            help="只写 <tag>_plan.json 后退出, 不打开任何设备 (默认关闭)",
        ),
    ] = False


def _parse_roi_arg(value: str | None) -> tuple[int, int] | None:
    """解析 'X,Y' 形式的 ROI 参数为 (x, y) 元组."""
    if value is None:
        return None
    try:
        parts = value.split(",")
        if len(parts) != 2:
            raise ValueError("必须为 'X,Y' 格式")
        x = int(parts[0].strip())
        y = int(parts[1].strip())
        if x <= 0 or y <= 0:
            raise ValueError("X,Y 必须为正整数")
        return (x, y)
    except Exception as e:
        raise click.BadParameter(f"无效的 ROI 参数 '{value}': {e}")


def _parse_zero_center_arg(value: str | None) -> tuple[int, int] | None:
    """解析 'ROW,COL' 形式的 0 级中心参数为 (row, col) 元组."""
    if value is None:
        return None
    try:
        parts = value.split(",")
        if len(parts) != 2:
            raise ValueError("必须为 'ROW,COL' 格式")
        row = int(parts[0].strip())
        col = int(parts[1].strip())
        if row <= 0 or col <= 0:
            raise ValueError("ROW,COL 必须为正整数")
        return (row, col)
    except Exception as e:
        raise click.BadParameter(f"无效的 0 级中心参数 '{value}': {e}")


def _convert_roi_params(config: SpeedConfig) -> SpeedConfig:
    """解析 CLI 传入的 ROI / 0 级中心字符串参数为元组."""
    from dataclasses import replace

    roi_center = _parse_roi_arg(config.roi_center) if config.roi_center else None
    roi_size = _parse_roi_arg(config.roi_size) if config.roi_size else None
    zero_center = (
        _parse_zero_center_arg(config.zero_center) if config.zero_center else None
    )
    return replace(
        config, roi_center=roi_center, roi_size=roi_size, zero_center=zero_center
    )


@click.command()
@with_params(SpeedConfig, kw_name="config")
def main(config: SpeedConfig) -> None:
    """测量 SLM 相位阶跃后远场 0 级强度随时间的变化, 提取响应/稳定时间.

    ⚠️ 本工具测的是 SLM+CCD **组合系统**的响应: 时间分辨率受相机帧率限制
    (结果报告实测 fps), 不是孤立的 SLM 像素上升时间; 快于单帧间隔的响应无法
    分辨. t=0 定义为写入新相位后的第一帧, 相机曝光/读出延迟已包含在内.

    实用提示: 平场 piston 阶跃 (如 0→993) 在 0 级光强上几乎不可见; 若指标无
    可分辨的跃迁, 结果里响应/稳定时间返回 None. 此时请用 ``--pattern blaze``
    改用闪耀光栅深度阶跃, 让 0 级亮度随相位变化.
    """
    config = _convert_roi_params(config)
    if config.plan_only:
        plan = build_plan_payload(config, status="plan_only")
        path = write_plan(plan, config.out_dir)
        click.echo(f"plan-only: 已写入 {path} (未打开 SLM/CCD)")
        return
    run_speed_measurement(config)


if __name__ == "__main__":
    main()
