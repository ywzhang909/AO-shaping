"""AO-Shaping CLI主入口

提供统一的命令行界面，集成所有优化器和工具。

Usage:
    python main.py [OPTIONS] COMMAND [ARGS]...

Commands (20; the authoritative list is `main --help`, frozen by
tests/ao_shaping/runners/test_cli_contract_freeze.py::EXPECTED_COMMANDS):
    wf                 波前RMS优化器
    pib                轴向光束PIB优化器
    pipeline           串行WF→PIB流水线优化器
    zernike-matrix     Zernike响应矩阵校准
    closed-loop        Zernike响应矩阵闭环优化
    rms-zernike        Zernike RMS优化器
    ga-zernike         GA Zernike优化器
    greedy-zernike     贪婪局部搜索Zernike优化器
    dm-matrix          DM响应矩阵测量
    hadamard-matrix    Hadamard响应矩阵测量
    alt-voltage        R50 交替电压下发
    full-voltage       R50 全通道电压下发
    combined           AdaMOD+SPGD 混合 PIB (legacy)
    slm-pib            SLM Zernike PIB 命令组 (子命令 spgd / heuristic / square)
    slm-gsnet          SLM 方形光斑 SPGD 整形 (freeform)
    slm-gs-refine      GS 预矫正 + 全频随机相位 SPGD 细化
    slm-model-in-loop  物理预测模型闭环校正 + 目标光斑相位合成 (已弃用，仅历史复现)
    slm-transfer-shapes  物理预测模型多形状整形 (model → shaping → replay → record)
    slm-turb-shaping     湍流仿真光束整形实验 (数字孪生闭环 + 相位/光斑动态演化报告)
    slm-lut            SLM LUT 校准 (tools/)
    slm-diagnose       SLM 面板诊断 (tools/)

Examples:
    python main.py --debug wf --epochs 10000
    python main.py --debug pib --cam-id 1 --epochs 5000
    python main.py --debug slm-pib spgd --epochs 100
    python main.py --debug zernike-matrix --n-max 10
"""

from __future__ import annotations

import sys
from pathlib import Path

# 确保src在路径中
SRC_ROOT = Path(__file__).resolve().parent.parent
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import click
from loguru import logger

# Import all runners from runners package
from ao_shaping.runners import (
    alt_voltage_run,
    combined_run,
    dm_matrix_run,
    full_voltage_run,
    ga_zernike_run,
    hadamard_matrix_run,
    greedy_zernike_run,
    pib_run,
    pipeline_run,
    rms_zernike_run,
    slm_gs_refine_run,
    slm_gsnet_run,
    slm_model_in_loop_run,
    slm_pib_run,
    slm_transfer_shapes_run,
    slm_turb_shaping_run,
    wf_run,
    zernike_closed_loop_run,
    zernike_matrix_run,
)

# Tools commands (standalone tools under tools/)
from ao_shaping.tools.slm.panel.diagnose import main as slm_diagnose_run
from ao_shaping.tools.slm.calibration.lut_runner import run as slm_lut_run
from ao_shaping.utils.io.cli_helpers import get_debug_mode


@click.group()
@click.option("--dir", default="data", help="数据保存根目录 (default: data)")
@click.option(
    "--debug",
    is_flag=True,
    default=None,
    help="启用调试模式 (等价于 DEBUG=1: DEBUG 级日志 + 保存 pkl/json/图片等调试产物)",
)
@click.pass_context
def cli(ctx: click.Context, dir: str, debug: bool | None):
    """AO-Shaping自适应光学整形系统 CLI

    提供波前优化、光束整形、全息图生成等功能。

    全局选项:
        --dir    数据保存根目录
        --debug  启用调试模式 (保存调试产物; 亦可 export DEBUG=1 或 DEBUG=true)
    """
    _debug = get_debug_mode() or bool(debug)
    if _debug:
        logger.remove()
        logger.add(sys.stderr, level="DEBUG")
        logger.debug(
            "Debug mode enabled (--debug / DEBUG env) - DEBUG level logging active"
        )
        logger.debug("Debug mode enabled")
    ctx.ensure_object(dict)
    ctx.obj["dir"] = dir
    ctx.obj["debug"] = _debug


# Register subcommands
cli.add_command(wf_run, name="wf")
cli.add_command(pib_run, name="pib")
cli.add_command(pipeline_run, name="pipeline")
cli.add_command(zernike_matrix_run, name="zernike-matrix")
cli.add_command(rms_zernike_run, name="rms-zernike")
cli.add_command(ga_zernike_run, name="ga-zernike")
cli.add_command(greedy_zernike_run, name="greedy-zernike")
cli.add_command(zernike_closed_loop_run, name="closed-loop")
cli.add_command(dm_matrix_run, name="dm-matrix")
cli.add_command(alt_voltage_run, name="alt-voltage")
cli.add_command(full_voltage_run, name="full-voltage")
cli.add_command(combined_run, name="combined")
cli.add_command(slm_lut_run, name="slm-lut")
cli.add_command(slm_diagnose_run, name="slm-diagnose")
cli.add_command(slm_gsnet_run, name="slm-gsnet")
cli.add_command(slm_gs_refine_run, name="slm-gs-refine")
cli.add_command(slm_model_in_loop_run, name="slm-model-in-loop")
cli.add_command(slm_transfer_shapes_run, name="slm-transfer-shapes")
cli.add_command(slm_turb_shaping_run, name="slm-turb-shaping")
cli.add_command(slm_pib_run, name="slm-pib")
cli.add_command(hadamard_matrix_run, name="hadamard-matrix")


# Entry point
if __name__ == "__main__":
    try:
        cli()
    # policy: process boundary -- log the failure for the log file, then re-raise so the CLI's exit status is preserved
    except Exception as e:
        logger.error(f"CLI error: {e}")
        raise
