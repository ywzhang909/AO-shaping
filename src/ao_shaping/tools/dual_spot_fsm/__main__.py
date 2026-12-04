"""无头自检 / 自动整定 CLI：``python -m ao_shaping.tools.dual_spot_fsm ...``。

自检只使用 :class:`SimulatedCamera` 与 :class:`FakeSink`，不访问任何硬件。
流程：模拟相机采集 → 配对 → 处理（暗减 / 阈值 / 质心）→ 增量 PID → 假串口，
输出关键数值（组数、质心、命令、发送帧字节数）与总体 PASS / FAIL。

``tune`` 子命令同样全程离线：数字 FOPDT 阶跃响应 → 拟合 → ZN / Cohen-Coon /
AMIGO 三种整定公式对照，可选继电反馈交叉验证；``--full-chain`` 把选中的
整定系数经 :meth:`ControlWorker.set_pid` 注入模拟相机全链路。
实验设备整定参数（``--hardware`` / ``--port`` / ``--baud``）**仅保留**，不会访问串口。

用法::

    python -m ao_shaping.tools.dual_spot_fsm selfcheck --cameras 1 --frames 10
    python -m ao_shaping.tools.dual_spot_fsm selfcheck --cameras 2 --frames 10
    python -m ao_shaping.tools.dual_spot_fsm tune --method cohen_coon
    python -m ao_shaping.tools.dual_spot_fsm tune --relay --full-chain --frames 20
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable, Mapping

import numpy as np
from loguru import logger

from ao_shaping.drivers.tm.serial_port_fsm import SerialPortFSM
from ao_shaping.tools.dual_spot_fsm._logging import configure_logging
from ao_shaping.tools.dual_spot_fsm.acquisition import AcquisitionWorker
from ao_shaping.tools.dual_spot_fsm.camera import SimulatedCamera
from ao_shaping.tools.dual_spot_fsm.control import ControlWorker
from ao_shaping.tools.dual_spot_fsm.fsm import FakeSink, Fsm, SEND_LENGTH
from ao_shaping.tools.dual_spot_fsm.processing import Processor
from ao_shaping.tools.dual_spot_fsm.types import (
    AcquisitionSettings,
    CameraFrame,
    POSITION_LIMIT,
    PairResult,
)
from ao_shaping.tools.dual_spot_fsm.tuning import (
    ALL_TUNING_METHODS,
    RELAY_TUNING_METHODS,
    TUNING_METHODS,
    PidTuning,
    fit_fopdt_detailed,
    list_methods,
    simulate_fopdt,
    simulate_relay_fopdt,
    tune_from_relay,
    tune_from_step_response,
)

_DEFAULT_SIZE = 400


def _build_simulated_cameras(
    cameras: int, width: int, height: int
) -> list[SimulatedCamera]:
    """构造 1~2 台模拟相机：A 在画面中心，B 沿对角偏移，均带缓动。"""
    sims: list[SimulatedCamera] = []
    logger.debug(
        "模拟相机构造计划 台数={} 尺寸={}x{} 步进=(40.0, 30.0)px",
        cameras, width, height,
    )
    for i in range(cameras):
        cx = width / 2.0 + i * 40.0
        cy = height / 2.0 + i * 30.0
        logger.debug(
            "模拟相机 idx={} 光斑中心=({:.1f}, {:.1f}) 尺寸={}x{}",
            i, cx, cy, width, height,
        )
        sims.append(
            SimulatedCamera(
                i,
                width=width,
                height=height,
                spot=(cx, cy),
                motion=(0.6, 0.4),
                peak_intensity=220.0,
                noise_std=0.0,
                seed=0,
            )
        )
    return sims


def _pair_to_processor(
    proc: Processor,
) -> Callable[[CameraFrame, CameraFrame | None], None]:
    """把采集配对回调接到处理器；单相机时 B 帧用 A 帧替代（B 行 = A）。"""
    def on_pair(a: CameraFrame, b: CameraFrame | None) -> None:
        proc.enqueue(a, a if b is None else b)

    return on_pair


def run_selfcheck(
    cameras: int,
    frames: int,
    width: int = _DEFAULT_SIZE,
    *,
    p: float = 0.5,
    i: float = 0.1,
    d: float = 0.05,
) -> dict:
    """运行一次离线自检，返回结果字典（供 CLI 打印与测试复用）。

    ``p`` / ``i`` / ``d`` 便于 ``tune`` 把整定结果注入同一条链路；默认值为
    历史自检系数，保持既有调用行为不变。
    """
    cameras = 1 if int(cameras) <= 1 else 2
    frames = max(1, int(frames))
    height = width
    logger.debug(
        "selfcheck 开始 相机={} 台 采集组数={} 尺寸={}x{} PID=({:.4f}, {:.4f}, {:.4f})",
        cameras, frames, width, height, p, i, d,
    )

    sink = FakeSink()
    transport = SerialPortFSM(port="FAKE")
    transport.ser = sink
    fsm = Fsm(transport)

    commands: list[tuple[float, float]] = []
    control = ControlWorker(fsm=fsm, cameras=cameras)
    control.on_command_sent = lambda pos: commands.append(pos)

    results: list[PairResult] = []
    warnings: list[str] = []
    proc = Processor(
        on_result=results.append,
        on_control_sample=control.process_sample,
        on_warning=warnings.append,
    )
    worker = AcquisitionWorker(
        on_pair_ready=_pair_to_processor(proc),
        on_warning=warnings.append,
    )

    sims = _build_simulated_cameras(cameras, width, height)
    settings = AcquisitionSettings(
        width=width, height=height, exposure_us=1000.0, simulate=True
    )
    worker.open_cameras(settings, cameras=sims)
    logger.debug(
        "采集已启动 相机={} 台 采集组数上限={} 曝光={}us 尺寸={}x{} 模拟={}",
        len(sims), frames, settings.exposure_us, width, height, settings.simulate,
    )

    ref = (width / 2.0, height / 2.0)
    control.manual_send((0.0, 0.0))
    # 显式下发整定系数（start_loop 内部会再调用一次 set_pid，行为一致）。
    control.set_pid(p, i, d)
    control.start_loop(ref, ref, p=p, i=i, d=d)

    started = time.perf_counter()
    done = worker.run(max_groups=frames)
    elapsed = time.perf_counter() - started
    logger.debug(
        "采集结束 请求组数={} 完成组数={} 耗时={:.3f}s",
        frames, done, elapsed,
    )

    # 等处理线程消化完所有入队帧，避免 shutdown 丢弃未处理的队列。
    drain_deadline = time.monotonic() + 5.0
    while len(results) < done + 1 and time.monotonic() < drain_deadline:
        time.sleep(0.01)
    logger.debug(
        "处理结果排空 结果组数={} 完成组数={}",
        len(results), done,
    )

    worker.close_cameras()
    control.close_port()
    proc.shutdown()

    commands_from_loop = commands[1:] if commands else []
    logger.debug(
        "自检链路关闭 命令条数={} 假串口发送帧={} 每帧字节={} 警告={} 回读={} has_actual={}",
        len(commands), len(sink.sent), SEND_LENGTH, len(warnings),
        fsm.actual, fsm.has_actual,
    )
    if results:
        last = results[-1]
        logger.debug(
            "末组质心 A=({:.2f}, {:.2f}) valid={} B=({:.2f}, {:.2f}) valid={}",
            last.a.centroid[0], last.a.centroid[1], last.a.valid,
            last.b.centroid[0], last.b.centroid[1], last.b.valid,
        )
    if commands:
        logger.debug(
            "手动置零命令=({:.3f}, {:.3f})", commands[0][0], commands[0][1]
        )
    if commands_from_loop:
        logger.debug(
            "闭环命令 条数={} 首=({:.3f}, {:.3f}) 末=({:.3f}, {:.3f})",
            len(commands_from_loop),
            commands_from_loop[0][0], commands_from_loop[0][1],
            commands_from_loop[-1][0], commands_from_loop[-1][1],
        )
    return {
        "cameras": cameras,
        "frames": frames,
        "done": done,
        "elapsed_s": elapsed,
        "results": results,
        "commands": commands_from_loop,
        "manual_command": commands[0] if commands else None,
        "sent_frames": list(sink.sent),
        "warnings": warnings,
        "fsm_actual": fsm.actual,
        "fsm_has_actual": fsm.has_actual,
    }


def run_tuning(
    *,
    k: float = -0.5,
    tau: float = 0.5,
    theta: float = 0.05,
    step_size: float = 100.0,
    duration: float = 4.0,
    fps: float = 200.0,
    noise_std: float = 0.0,
    seed: int | None = 0,
    relay: bool = False,
    relay_amplitude: float = 100.0,
    relay_sign: float = 1.0,
    method_kwargs: Mapping[str, float] | None = None,
) -> dict:
    """离线自动整定：数字 FOPDT 阶跃响应 → 拟合 → 全部阶跃公式对照。

    ``relay=True`` 时追加一段继电反馈仿真，同时给出 ZN 闭环与
    Tyreus-Luyben 两组整定作为独立辨识路径的交叉验证。
    全程只算数字模型，不访问相机 / 串口。

    Args:
        k: 真值过程增益 ``Δy/Δu``（带符号）。
        tau: 真值时间常数（秒）。
        theta: 真值纯延迟（秒）。
        step_size: 命令阶跃幅值 ``Δu``。
        duration: 仿真时长（秒）。
        fps: 采样率（Hz）。
        noise_std: 响应噪声标准差。
        seed: 噪声种子。
        relay: 是否做继电反馈交叉验证。
        relay_amplitude: 继电幅值 ``d``。
        relay_sign: 继电接线符号（``+1`` 对应 ``K<0``）。
        method_kwargs: 公式旋钮（如 ``{"tau_c": 0.05}``）；按公式过滤。

    Returns:
        含 ``times`` / ``response`` / ``fit`` / ``tunings`` / ``relay`` /
        ``relay_tunings`` 的字典，CLI 与报告生成器共用。
    """
    if fps <= 0.0 or duration <= 0.0:
        raise ValueError("fps 与 duration 必须为正")
    n = max(32, int(round(float(duration) * float(fps))))
    times = np.arange(n, dtype=float) / float(fps)
    step_time = 0.2 * float(duration)
    logger.debug(
        "tune 仿真参数 真值 K={} tau={} theta={} 阶跃={} 时长={}s fps={} "
        "噪声={} 种子={} 组数={} 阶跃时刻={:.4f}s relay={}",
        k, tau, theta, step_size, duration, fps, noise_std, seed, n, step_time, relay,
    )

    response = simulate_fopdt(
        times,
        k,
        tau,
        theta,
        step_size,
        step_time=step_time,
        noise_std=noise_std,
        seed=seed,
    )
    fit = fit_fopdt_detailed(times, response, step_size, step_time=step_time)
    logger.debug(
        "FOPDT 拟合诊断 K={:.4f} tau={:.4f} theta={:.4f} 残差={:.4f} N={} dt={:.4f}s",
        fit.k, fit.tau, fit.theta, fit.residual, fit.n_samples, fit.dt,
    )
    tunings = {
        method: tune_from_step_response(
            times,
            response,
            step_size,
            method=method,
            step_time=step_time,
            method_kwargs=method_kwargs,
        )
        for method in TUNING_METHODS
    }
    for method, pid in tunings.items():
        logger.debug(
            "整定结果 方法={} P={:.4f} I={:.4f} D={:.4f}",
            method, pid.p, pid.i, pid.d,
        )

    relay_result: dict[str, float | str] | None = None
    relay_tunings: dict[str, PidTuning] = {}
    if relay:
        y_relay, _ = simulate_relay_fopdt(
            times,
            k,
            tau,
            theta,
            relay_amplitude,
            relay_sign=relay_sign,
        )
        for relay_method in RELAY_TUNING_METHODS:
            relay_tunings[relay_method] = tune_from_relay(
                times,
                y_relay,
                relay_amplitude,
                relay_sign=relay_sign,
                method=relay_method,
            )
        tuned = relay_tunings["ziegler_nichols_relay"]
        relay_result = {
            "p": tuned.p,
            "i": tuned.i,
            "d": tuned.d,
            "ku": float(tuned.ku or 0.0),
            "tu": float(tuned.tu or 0.0),
            "method": tuned.method,
        }
        logger.debug(
            "继电整定结果 幅值={} 符号={} 方法={}",
            relay_amplitude,
            relay_sign,
            {name: (pid.p, pid.i, pid.d) for name, pid in relay_tunings.items()},
        )

    return {
        "source": "digital_fopdt",
        "truth": {"k": float(k), "tau": float(tau), "theta": float(theta)},
        "times": times,
        "response": response,
        "step_time": step_time,
        "step_size": float(step_size),
        "fit": fit.as_dict(),
        "tunings": tunings,
        "relay": relay_result,
        "relay_tunings": relay_tunings,
    }


def _resolve_tuning(tuning: dict, method: str) -> PidTuning:
    """按方法名从 ``run_tuning`` 结果取整定值（阶跃优先，其次继电）。"""
    if method in tuning.get("tunings", {}):
        return tuning["tunings"][method]
    relay_tunings = tuning.get("relay_tunings", {})
    if method in relay_tunings:
        return relay_tunings[method]
    raise ValueError(
        f"未知整定公式: {method}；可用: {', '.join(ALL_TUNING_METHODS)}"
        "（继电方法需同时启用 --relay）"
    )


def run_tuning_full_chain(
    tuning: dict,
    *,
    method: str = "ziegler_nichols",
    cameras: int = 2,
    frames: int = 20,
    width: int = _DEFAULT_SIZE,
) -> dict:
    """把整定系数注入模拟相机 + 假串口全链路，验证 ``set_pid`` 接线。

    这不改变 ``tune`` 的定量结果（拟合仍来自数字 FOPDT），只证明整定值能
    经 :meth:`ControlWorker.set_pid` 进入闭环并产生合法命令帧。
    """
    if method not in ALL_TUNING_METHODS:
        raise ValueError(f"未知整定公式: {method}")
    pid = _resolve_tuning(tuning, method)
    logger.debug(
        "全链路注入 方法={} P={:.4f} I={:.4f} D={:.4f} 相机={} 帧={} 尺寸={}",
        method, pid.p, pid.i, pid.d, cameras, frames, width,
    )
    outcome = run_selfcheck(
        cameras, frames, width, p=pid.p, i=pid.i, d=pid.d
    )
    logger.debug(
        "全链路结果 方法={} 完成组数={} 命令={} 假串口帧={} 警告={}",
        method, outcome["done"], len(outcome["commands"]),
        len(outcome["sent_frames"]), len(outcome["warnings"]),
    )
    return {
        "method": method,
        "p": pid.p,
        "i": pid.i,
        "d": pid.d,
        "commands": len(outcome["commands"]),
        "sent_frames": len(outcome["sent_frames"]),
        "done": outcome["done"],
        "warnings": outcome["warnings"],
    }


def _evaluate(outcome: dict) -> list[tuple[bool, str]]:
    """把自检结果转为 ``(通过, 描述)`` 检查项列表。"""
    checks: list[tuple[bool, str]] = []
    cameras = outcome["cameras"]
    frames = outcome["frames"]

    checks.append(
        (outcome["done"] >= frames, f"完成组数 {outcome['done']}/{frames}")
    )

    results = outcome["results"]
    results_ok = len(results) >= frames
    checks.append((results_ok, f"处理结果 {len(results)} 组"))
    if results_ok:
        last = results[-1]
        a_ok = last.a.valid
        b_ok = last.b.valid if cameras > 1 else True
        checks.append(
            (a_ok and b_ok, f"末组质心有效 A={last.a.valid} B={last.b.valid}")
        )
        checks.append(
            (
                last.a.centroid[0] > 0 and last.a.centroid[1] > 0,
                f"末组 A 质心 ({last.a.centroid[0]:.1f}, {last.a.centroid[1]:.1f})",
            )
        )

    commands = outcome["commands"]
    checks.append(
        (len(commands) >= frames, f"闭环命令 {len(commands)} 条")
    )
    if commands:
        first_cmd, last_cmd = commands[0], commands[-1]
        checks.append(
            (
                abs(first_cmd[0]) <= POSITION_LIMIT
                and abs(last_cmd[0]) <= POSITION_LIMIT,
                f"命令范围首 ({first_cmd[0]:.2f}, {first_cmd[1]:.2f}) "
                f"末 ({last_cmd[0]:.2f}, {last_cmd[1]:.2f})",
            )
        )

    sent = outcome["sent_frames"]
    sent_ok = bool(sent) and all(len(f) == SEND_LENGTH for f in sent)
    checks.append(
        (sent_ok, f"假串口发送 {len(sent)} 帧 × {SEND_LENGTH} 字节")
    )

    checks.append((not outcome["warnings"], f"警告 {len(outcome['warnings'])} 条"))
    return checks


def _print_tuning(outcome: dict) -> None:
    """打印离线整定结果（CLI 呈现层）。"""
    fit = outcome["fit"]
    truth = outcome["truth"]
    print("=== dual_spot_fsm tune (offline digital FOPDT) ===")
    print(
        f"真值          : K={truth['k']:.4f} τ={truth['tau']:.4f} s "
        f"θ={truth['theta']:.4f} s"
    )
    print(
        f"FOPDT 拟合    : K={fit['k']:.4f} τ={fit['tau']:.4f} s "
        f"θ={fit['theta']:.4f} s 残差={fit['residual']:.4f} "
        f"(N={fit['n_samples']}, dt={fit['dt']:.4f} s)"
    )
    print("整定系数（增量式 P / I / D）:")
    for method, pid in outcome["tunings"].items():
        print(f"  {method:<18}: P={pid.p:+.4f} I={pid.i:+.4f} D={pid.d:+.4f}")
    relay_tunings = outcome.get("relay_tunings") or {}
    for method, pid in relay_tunings.items():
        print(
            f"  继电 {method:<15}: P={pid.p:+.4f} I={pid.i:+.4f} "
            f"D={pid.d:+.4f} (Ku={pid.ku:+.4f}, Tu={pid.tu:.4f}s)"
        )
    relay = outcome["relay"]
    if relay is not None and not relay_tunings:
        print(
            f"继电对照      : Ku={relay['ku']:+.4f} Tu={relay['tu']:.4f} s "
            f"P={relay['p']:+.4f} I={relay['i']:+.4f} D={relay['d']:+.4f}"
        )


def _print_methods() -> None:
    """打印全部可选整定方法（``tune --list-methods``）。"""
    print("=== 可用整定方法（--method）===")
    for spec in list_methods():
        print(f"  {spec.name:<24} [{spec.source:<5}] {spec.description}")
    print("旋钮: SIMC 用 --lambda（τc，秒）；IMC 用 --lambda（λ，秒）。")
    print("继电方法需配合 --relay 或单独执行；整定系数按上表换算为增量式 P/I/D。")


@logger.catch(reraise=True)
def main(argv: list[str] | None = None) -> int:
    """CLI 入口，返回进程退出码。"""
    configure_logging()
    parser = argparse.ArgumentParser(
        prog="python -m ao_shaping.tools.dual_spot_fsm",
        description="双目快反 FSM 核心库（无界面 headless 移植）",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    selfcheck = sub.add_parser("selfcheck", help="离线自检（模拟相机 + 假串口）")
    selfcheck.add_argument("--cameras", type=int, default=1, choices=(1, 2))
    selfcheck.add_argument("--frames", type=int, default=10)
    selfcheck.add_argument("--width", type=int, default=_DEFAULT_SIZE)
    selfcheck.add_argument("--quiet", action="store_true", help="仅打印结果摘要")

    tune = sub.add_parser(
        "tune", help="离线自动整定（数字 FOPDT 阶跃响应 / 可选继电对照）"
    )
    tune.add_argument("--k", type=float, default=-0.5, help="过程增益真值（带符号）")
    tune.add_argument("--tau", type=float, default=0.5, help="时间常数真值（秒）")
    tune.add_argument("--theta", type=float, default=0.05, help="纯延迟真值（秒）")
    tune.add_argument("--step-size", type=float, default=100.0, help="命令阶跃幅值")
    tune.add_argument("--duration", type=float, default=4.0, help="仿真时长（秒）")
    tune.add_argument("--fps", type=float, default=200.0, help="采样率（Hz）")
    tune.add_argument("--noise-std", type=float, default=0.0, help="响应噪声标准差")
    tune.add_argument("--seed", type=int, default=0, help="噪声随机种子")
    tune.add_argument(
        "--method", choices=list(ALL_TUNING_METHODS), default="ziegler_nichols",
        help="注入全链路的整定公式（默认 ziegler_nichols；继电方法需配合 --relay）",
    )
    tune.add_argument("--relay", action="store_true", help="追加继电反馈交叉验证")
    tune.add_argument("--relay-amplitude", type=float, default=100.0)
    tune.add_argument("--relay-sign", type=float, default=1.0, choices=(-1.0, 1.0))
    tune.add_argument(
        "--list-methods", action="store_true",
        help="列出全部可用整定方法后退出（不执行整定）",
    )
    tune.add_argument(
        "--lambda", dest="lambda_", type=float, default=None,
        help="鲁棒性旋钮（秒）：SIMC 的 τc / IMC 的 λ；默认取 θ",
    )
    tune.add_argument(
        "--full-chain", action="store_true",
        help="把整定系数经 set_pid 注入模拟相机 + 假串口全链路",
    )
    tune.add_argument("--cameras", type=int, default=2, choices=(1, 2))
    tune.add_argument("--frames", type=int, default=20)
    tune.add_argument("--width", type=int, default=_DEFAULT_SIZE)
    tune.add_argument(
        "--hardware", action="store_true",
        help="预留参数：实验设备整定接口尚未接入，本命令不访问串口",
    )
    tune.add_argument("--port", default="", help="预留参数：实验设备串口（不生效）")
    tune.add_argument("--baud", type=int, default=2000000, help="预留参数：波特率（不生效）")

    args = parser.parse_args(argv)
    logger.debug("CLI 命令={} 参数={}", args.command, vars(args))

    if args.command == "tune":
        if args.hardware or args.port:
            print(
                "注意：--hardware/--port/--baud 仅为实验设备接口预留参数，"
                "本次整定全程离线，不访问任何串口或设备。"
            )
        if args.list_methods:
            _print_methods()
            return 0
        method_kwargs: dict[str, float] = {}
        if args.lambda_ is not None:
            method_kwargs["tau_c"] = args.lambda_
            method_kwargs["lambda_"] = args.lambda_
        tuning = run_tuning(
            k=args.k,
            tau=args.tau,
            theta=args.theta,
            step_size=args.step_size,
            duration=args.duration,
            fps=args.fps,
            noise_std=args.noise_std,
            seed=args.seed,
            relay=args.relay,
            relay_amplitude=args.relay_amplitude,
            relay_sign=args.relay_sign,
            method_kwargs=method_kwargs,
        )
        _print_tuning(tuning)
        if args.full_chain:
            chain = run_tuning_full_chain(
                tuning,
                method=args.method,
                cameras=args.cameras,
                frames=args.frames,
                width=args.width,
            )
            print(
                f"全链路注入    : {chain['method']} "
                f"P={chain['p']:+.4f} I={chain['i']:+.4f} D={chain['d']:+.4f} "
                f"完成 {chain['done']} 组 / 命令 {chain['commands']} 条 / "
                f"假串口 {chain['sent_frames']} 帧 / 警告 {len(chain['warnings'])} 条"
            )
        return 0

    if args.command == "selfcheck":
        outcome = run_selfcheck(args.cameras, args.frames, args.width)
        checks = _evaluate(outcome)
        passed = all(ok for ok, _ in checks)
        print(f"=== dual_spot_fsm selfcheck (--cameras {outcome['cameras']} "
              f"--frames {outcome['frames']}) ===")
        print(f"完成组数      : {outcome['done']}/{outcome['frames']}")
        print(f"耗时          : {outcome['elapsed_s']:.3f} s")
        print(f"处理结果      : {len(outcome['results'])} 组")
        if outcome["results"]:
            last = outcome["results"][-1]
            print(
                f"末组 A 质心   : ({last.a.centroid[0]:.2f}, "
                f"{last.a.centroid[1]:.2f}) valid={last.a.valid}"
            )
            if outcome["cameras"] > 1:
                print(
                    f"末组 B 质心   : ({last.b.centroid[0]:.2f}, "
                    f"{last.b.centroid[1]:.2f}) valid={last.b.valid}"
                )
        print(f"闭环命令      : {len(outcome['commands'])} 条")
        if outcome["commands"]:
            first_cmd = outcome["commands"][0]
            last_cmd = outcome["commands"][-1]
            print(
                f"命令 首       : ({first_cmd[0]:.2f}, {first_cmd[1]:.2f})"
            )
            print(
                f"命令 末       : ({last_cmd[0]:.2f}, {last_cmd[1]:.2f})"
            )
        print(f"假串口发送    : {len(outcome['sent_frames'])} 帧 × "
              f"{SEND_LENGTH} 字节")
        print(f"快反回读      : {outcome['fsm_actual']} "
              f"(has_actual={outcome['fsm_has_actual']})")
        print(f"警告          : {len(outcome['warnings'])} 条")
        if not args.quiet:
            for ok, desc in checks:
                print(f"  [{'PASS' if ok else 'FAIL'}] {desc}")
        print(f"RESULT        : {'PASS' if passed else 'FAIL'}")
        return 0 if passed else 1

    parser.error(f"未知命令 {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
