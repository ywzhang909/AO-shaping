"""离轴初相消融与配对统计。预演只计算合成曲线，实测必须提供本轮回读记录。"""

from __future__ import annotations

import ctypes
import os
import subprocess
import time
import json
import math
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger

from ao_shaping.algorithm.signal_processing.offaxis_cuda_solver import (
    TargetContext,
    cosine_lr_schedule,
    wirtinger_adam_step_inplace,
)
from ao_shaping.algorithm.signal_processing.offaxis_physical_shaper import (
    OffAxisPhysicalShaper,
)
from ao_shaping.utils.image.offaxis_roi import TargetSpec
from ao_shaping.utils.slm.offaxis_calibration import Stage1Calibration

ROOT = Path("data/debug/analytic_init_evidence_20261226")
SOURCE = Path(
    "data/debug/dynamic_closed_loop_20261223/stage01_20261223T124749Z/record.json"
)
SHAPES = ("square", "circle", "ring", "cross")
STEPS = (0, 3, 6, 12, 24, 48)
INITS = ("zero", "random", "gs", "analytic")
OPTS = ("search", "wirtinger")
SEED = 20261226
Row = dict[str, Any]


def save(path: Path, data: Any) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8"
    )
    tmp.replace(path)


def schedule(unit: str) -> Iterator[tuple[TargetSpec, int, str, str]]:
    # 正反块之间轮换形状，避免相邻同臂。
    sizes = (50, 75, 100) if unit == "E4" else (75,)
    offsets = (0, -40, 40) if unit == "E4" else (0,)
    arms = (
        [(i, o) for i in INITS for o in OPTS]
        if unit == "E1"
        else [("zero", "wirtinger"), ("analytic", "wirtinger")]
    )
    for h in sizes:
        for x in offsets:
            for rep in range(3):
                for j, shape in enumerate(SHAPES):
                    spec = TargetSpec(
                        shape=shape, half_w_px=h, half_h_px=h, offset_x_px=x
                    )
                    for init, opt in arms[::-1] if (j + rep) % 2 else arms:
                        yield spec, rep, init, opt


def hit(a: TargetSpec, b: TargetSpec) -> bool:
    return (
        a.shape == b.shape
        and max(abs(a.half_w_px - b.half_w_px), abs(a.half_h_px - b.half_h_px)) <= 10
    )


def drift(a: float | None, b: float | None) -> str:
    if a is None or b is None or a <= 0:
        return "drift_unknown"
    return "excluded" if abs(b - a) / a > 0.25 else "ok"


def timing(t1: float, t2: float, t3: float | None, wall: float) -> Row:
    error = abs(t1 + t2 + (t3 or 0) - wall) / wall
    status = (
        "timing_drift" if error > 0.05 else ("offline_partial" if t3 is None else "ok")
    )
    return dict(
        t1_ms=t1, t2_ms=t2, t3_ms=t3, wall_ms=wall, relative_error=error, status=status
    )


def verified(path: Path) -> Row:
    cfg = json.loads(path.read_text(encoding="utf8"))
    if (
        not all(
            cfg.get(k)
            for k in ("round_id", "ccd_serial", "drive_id", "verified_at_utc")
        )
        or cfg.get("camera") != "daheng"
        or cfg.get("verified") is not True
    ):
        raise ValueError(
            "需要同轮大恒CCD核实记录，含round_id、ccd_serial、drive_id、verified_at_utc、camera=daheng、verified=true"
        )
    for key in ("ccd_exposure_ms", "ccd_gain_db"):
        v = cfg.get(key)
        if (
            type(v) not in (int, float)
            or not math.isfinite(v)
            or v < 0
            or (key == "ccd_exposure_ms" and not v)
        ):
            raise ValueError(f"缺少有效的同轮回读 {key}")
    return cfg


def scan_config(path: Path) -> Row:
    """真机仅接受同目录的成功扫描记录，避免单独编辑配置后更换设备或档位。"""
    cfg = verified(path)
    record = json.loads(
        path.with_name("optical_path_record.json").read_text(encoding="utf8")
    )
    rows = json.loads(path.with_name("exposure_scan.json").read_text(encoding="utf8"))
    keys = (
        "isolated_usb",
        "slm_serial",
        "drive_id",
        "ccd_serial",
        "ccd_exposure_ms",
        "ccd_gain_db",
        "verified_at_utc",
        "round_id",
    )
    if (
        path.parent.resolve().name != cfg["round_id"]
        or "error" in record
        or not all(
            record.get(k) is True
            for k in (
                "opened",
                "close_returned",
                "slm_closed",
                "ccd_closed",
                "lock_released",
            )
        )
        or any(k not in cfg or cfg[k] != record.get(k) for k in keys)
        or not any(
            r["eligible"]
            and not r["probe"]
            and r["applied_ms"] == cfg["ccd_exposure_ms"]
            and set(r["phases"]) == {"zero", "square"}
            and all(p["valid"] for p in r["phases"].values())
            for r in rows
        )
    ):
        raise ValueError("同轮扫描、身份或退出记录不匹配")
    return cfg


def usb_binding() -> str:
    """只查PnP。实例、端口和本次接入时间共同标记一次物理隔离，重插即失效。"""
    cmd = r"""
    $ErrorActionPreference='Stop'
    $all = @(Get-PnpDevice -PresentOnly)
    $boards = @($all | Where-Object { $_.InstanceId -match '^USB\\VID_0403&PID_(601F|601E|FFFF)\\' })
    $interfaces = @($all | Where-Object { $_.FriendlyName -match 'FT60[01X]' -or $_.InstanceId -match '^USB\\VID_0403&PID_601F&MI_00\\' })
    if ($boards.Count -ne 1 -or $interfaces.Count -ne 1) { throw 'Expected exactly one FT601 and one interface' }
    $b=$boards[0]; $i=$interfaces[0]
    if ($b.Status -ne 'OK' -or $i.Status -ne 'OK' -or $b.InstanceId -notmatch '^USB\\VID_0403&PID_601F\\' -or $i.InstanceId -notmatch '^USB\\VID_0403&PID_601F&MI_00\\') { throw 'FT601 unavailable' }
    $parent=(Get-PnpDeviceProperty -InstanceId $i.InstanceId -KeyName DEVPKEY_Device_Parent).Data
    $port=(Get-PnpDeviceProperty -InstanceId $b.InstanceId -KeyName DEVPKEY_Device_LocationPaths).Data
    $arrival=(Get-PnpDeviceProperty -InstanceId $b.InstanceId -KeyName DEVPKEY_Device_LastArrivalDate).Data
    if ($parent -ne $b.InstanceId -or !$port -or !$arrival) { throw 'Incomplete FT601 binding' }
    Write-Output ($b.InstanceId + '|' + @($port)[0] + '|' + $arrival.ToUniversalTime().Ticks)
    """
    return subprocess.check_output(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", cmd], text=True
    ).strip()


def check_settings(cam: Any, ms: float, row: Row) -> None:
    dev = cam.cam
    row.update(
        requested_ms=ms,
        ccd_exposure_ms=float(cam.get_exposure_time_ms()),
        ccd_gain_db=cam._float_from_readback(dev.Gain.get()),
        gain_auto=cam._int_from_readback(dev.GainAuto.get()),
        exposure_auto=cam._int_from_readback(dev.ExposureAuto.get()),
    )
    for key in ("ccd_gain_db", "ccd_exposure_ms"):
        if row[key] is not None and not math.isfinite(row[key]):
            row[key] = str(row[key])
            raise RuntimeError(f"相机回读异常 {key}")
    if (
        cam.bit_depth != 12
        or row["gain_auto"] != 0
        or row["exposure_auto"] != 0
        or row["ccd_gain_db"] is None
        or not math.isclose(row["ccd_gain_db"], 0, abs_tol=1e-6)
        or not math.isclose(row["ccd_exposure_ms"], ms, abs_tol=1e-6)
    ):
        raise RuntimeError(f"相机回读不符 {row}")


def checked(label: str, code: int) -> None:
    if code != 0:
        raise RuntimeError(f"{label} error {code}")


def read_board(slm: Any, expected: Row, record: Row) -> int:
    """严格检查每次SDK返回值，禁止用选板序号或缓存值回退。"""
    sdk, number = slm._slm, slm.slm_number
    drive, option, serial = (ctypes.create_string_buffer(64) for _ in range(3))
    checked("ReadSDO", sdk.SLM_Ctrl_ReadSDO(number, drive, option))
    record["drive_id"] = drive.value.decode("ascii").strip()
    if record["drive_id"] != expected["drive_board_id"]:
        raise RuntimeError("SLM驱动板身份不符")
    checked("ReadSD", sdk.SLM_Ctrl_ReadSD(number, serial))
    record["slm_serial"] = serial.value.decode("ascii").strip()
    if record["slm_serial"] != expected["serial_number"]:
        raise RuntimeError("SLM序列号不符")
    record["wavelength_gray"] = slm.get_wavelength_info()
    if tuple(record["wavelength_gray"]) != (1064, 993):
        raise RuntimeError("SLM波长或相位灰度不符")
    temperatures = slm.temperature
    # ReadT用无符号指针承载有符号十分之一摄氏度，拒绝负温回绕。
    if len(temperatures) != 2 or not all(0 < t < 2**31 / 10 for t in temperatures):
        raise RuntimeError("SLM读温异常")
    record["temperature"] = temperatures
    mode, slot = ctypes.c_uint32(), ctypes.c_uint32()
    checked("ReadVI", sdk.SLM_Ctrl_ReadVI(number, ctypes.byref(mode)))
    if mode.value != 0:
        raise RuntimeError("SLM未处于内存模式")
    code = sdk.SLM_Ctrl_ReadDS(number, ctypes.byref(slot))
    if code == 1:  # 均匀灰度显示时无活动槽
        return 2
    checked("ReadDS", code)
    return slot.value


@contextmanager
def isolated_board(slm: Any, binding: str, expected: Row, record: Row) -> Iterator[int]:
    if not binding or usb_binding() != binding or slm.slm_number != 1:
        raise PermissionError("旧板物理隔离记录与当前USB连接不符")
    sdk = slm._slm
    checked("Open", sdk.SLM_Ctrl_Open(1))
    try:
        slm.is_open = True
        time.sleep(2.5)
        slot = read_board(slm, expected, record)
        if usb_binding() != binding:
            raise PermissionError("验板期间USB连接改变")
        yield slot
    finally:
        slm.is_open = False
        checked("Close", sdk.SLM_Ctrl_Close(1))
        record["slm_closed"] = True


@contextmanager
def hardware(
    out: Path, cal: Stage1Calibration, cfg: Row, *, scan_record: Row | None = None
) -> Iterator[Any]:
    from ao_shaping.tools.kernels.device_mutex import (
        DeviceLock,
        find_device_using_processes,
    )
    from ao_shaping.tools.slm.ws_opmpc.bench import RealWSOPMPCBench

    record = (
        scan_record
        if scan_record is not None
        else dict(config=cfg, calibration=asdict(cal))
    )
    record.update(opened=False, close_returned=False)
    try:
        stage = json.loads(SOURCE.read_text(encoding="utf8"))["stage0"]
        expected = stage["slm"]
        ids = dict(
            drive_id=expected["drive_board_id"],
            slm_serial=expected["serial_number"],
            ccd_serial=stage["camera"]["serial_number"],
        )
        if (
            any(
                not isinstance(v, str) or not v.isalnum() or cfg.get(k) != v
                for k, v in ids.items()
            )
            or cfg["ccd_gain_db"] != 0
        ):
            raise PermissionError("历史身份或固定增益不匹配")
        binding = cfg.get("isolated_usb")
        if not binding or usb_binding() != binding:
            raise PermissionError("缺少本次旧板独占连接确认或连接已变更")
        record["isolated_usb"] = binding
        ms = cfg["ccd_exposure_ms"]
        bench = RealWSOPMPCBench(replace(cal, recommended_start_exposure_ms=ms))
        lock = DeviceLock.default("bench")
        if not lock.acquire(timeout=3600):
            raise BlockingIOError("台架锁被占用")
        try:
            time.sleep(210)
            if find_device_using_processes(exclude_pids=(os.getpid(), os.getppid())):
                raise BlockingIOError("台架设备被占用")
            from ao_shaping.drivers.ccd.common import create_camera
            from ao_shaping.drivers.ccd.daheng.constants import GxAccessStatus
            from ao_shaping.drivers.slm.santec import Santec

            cam = create_camera("daheng", 0, exposure_time_ms=ms, bit_depth=12)
            _, devices = cam.device_manager.update_device_list()
            matches = [d for d in devices if d.get("sn") == ids["ccd_serial"]]
            if len(matches) != 1:
                raise RuntimeError("未唯一枚举到原台架大恒CCD")
            if matches[0].get("access_status") != GxAccessStatus.READWRITE.value:
                raise BlockingIOError("大恒CCD被占用或未确认可写")
            slm = Santec(slm_number=1, wavelength=1064, video_mode=0)
            with isolated_board(slm, binding, expected, record) as slot:
                bench._slm, bench._last_slot, bench._cam = slm, slot, cam
                try:
                    # 直接按已枚举序列号打开一次，避开initialize的占用重试。
                    try:
                        cam.cam = cam.device_manager.open_device_by_sn(
                            ids["ccd_serial"]
                        )
                    except Exception as exc:
                        if "-10002" not in str(exc) and (
                            "REPEAT_OPENED" in str(exc)
                            or "device has been open" in str(exc)
                        ):
                            raise BlockingIOError("大恒CCD被占用") from exc
                        raise
                    record["ccd_serial"] = cam.cam.DeviceSerialNumber.get()
                    if record["ccd_serial"] != ids["ccd_serial"]:
                        raise RuntimeError("CCD身份不符")
                    cam._configure_opened_device(ids["ccd_serial"], matches[0])
                    cam.cam.GainAuto.set(0)
                    cam.cam.ExposureAuto.set(0)
                    cam.cam.Gain.set(0.0)
                    bench.set_exposure_ms(ms)
                    check_settings(cam, ms, record)
                    record["opened"] = True
                    yield bench
                    check_settings(cam, bench.exposure_ms, record)
                    read_board(slm, expected, record.setdefault("end_board", {}))
                    if usb_binding() != binding:
                        raise PermissionError("采集期间USB连接改变")
                finally:
                    # 专用同步取流没有后台线程。通用close会吞掉SDK停流和关闭异常。
                    if cam.cam is not None:
                        device, cam.cam = cam.cam, None
                        try:
                            if cam._acquisition_on:
                                device.stream_off()
                                cam._acquisition_on = False
                        finally:
                            device.close_device()
                            record["ccd_closed"] = True
                gray = bench.current_gray()
                if gray is not None:
                    bench.push_phase(np.zeros_like(gray))
        finally:
            lock.release()
            record["lock_released"] = True
        record["close_returned"] = True
    except BaseException as exc:
        record["error"] = repr(exc)
        raise
    finally:
        record["end_utc"] = datetime.now(UTC).isoformat()
        if scan_record is None:
            save(out / "optical_path_record.json", record)


def resize(t: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    return F.interpolate(t[None, None], size=size, mode="area")[0, 0]


def norm(t: torch.Tensor) -> torch.Tensor:
    return t / t.sum().clamp_min(1e-12)


def initial(
    s: OffAxisPhysicalShaper, c: TargetContext, name: str, g: torch.Generator
) -> torch.Tensor:
    if name == "analytic":
        return s.smooth_quadratic_init(c.spec)
    if name == "zero":
        return torch.zeros_like(s.mask_t)
    p = (
        torch.rand(s.mask_t.shape, device=s.device, generator=g)
        * (2 * math.pi)
        * s.mask_t
    )
    if name == "random":
        return p
    # GS 的探测面幅度约束通过实测雅可比映射回 FFT 网格。
    idx = s._fft_idx
    target = resize(c.target_t, (s.eval_h, s.eval_w)).flatten()
    power = p.new_zeros(s.fft_size**2)
    for k in ("00", "01", "10", "11"):
        power.scatter_add_(
            0, getattr(idx, "i" + k).flatten(), target * getattr(idx, "w" + k).flatten()
        )
    amp = power.view(s.fft_size, s.fft_size).sqrt()
    for _ in range(8):
        field = torch.fft.fft2(torch.polar(s._amp_eff_t, p), s=amp.shape)
        back = torch.fft.ifft2(torch.polar(amp, field.angle()))
        p = back[: s.ctrl_grid, : s.ctrl_grid].angle() * s.mask_t
    return p


def search(
    s: OffAxisPhysicalShaper,
    p: torch.Tensor,
    target: torch.Tensor,
    lr: float,
    g: torch.Generator,
) -> torch.Tensor:
    """双向随机搜索，按归一化振幅误差保留三者中最优者。"""
    d = torch.randn((1, 1, 16, 16), generator=g, device=s.device)
    delta = F.interpolate(d, size=p.shape, mode="bicubic")[0, 0] * lr * s.mask_t
    candidates = (p, p + delta, p - delta)
    losses = torch.stack(
        [
            (s.forward_roi_128(q).sqrt() - target.sqrt()).square().sum()
            for q in candidates
        ]
    )
    return candidates[int(losses.argmin())]


class Trial:
    def __init__(self, out: Path, cal: Stage1Calibration, bench: Any = None) -> None:
        self.out, self.cal, self.bench = out, cal, bench
        self.s = OffAxisPhysicalShaper(cal)
        self.cache: dict[str, tuple[TargetSpec, torch.Tensor]] = {}
        self.lrs = torch.tensor(cosine_lr_schedule(24, 0.35), device=self.s.device)
        self.plan = (
            self.s._get_or_capture_cuda_graph(24, 0.85, 0.98)
            if self.s.use_cuda_graph
            else None
        )
        if bench and self.plan is None:
            raise RuntimeError("E7真机计时需要CUDA Graph")

    def sync(self) -> None:
        if self.s.device.type == "cuda":
            torch.cuda.synchronize(self.s.device)

    def capture(
        self, gray: np.ndarray, path: str, displayed: float | None = None
    ) -> np.ndarray:
        t = self.bench.push_phase(gray) if displayed is None else displayed
        frame = self.bench.grab_after_settle(t, settle_s=0.12, discard_frames=1)
        np.save(self.out / "raw" / path, frame)
        if frame.shape != self.cal.ccd_size[::-1]:
            raise RuntimeError("CCD未返回全幅")
        x, y = self.cal.roi_center
        w, h = self.cal.roi_size
        roi = frame[y - h // 2 : y + h // 2, x - w // 2 : x + w // 2]
        if roi.max() >= 4095 or roi.max() <= np.median(roi) + 5:
            raise RuntimeError("离轴ROI饱和或无信号，重新核实同轮曝光")
        return roi

    def measure(
        self,
        c: TargetContext,
        p: torch.Tensor,
        key: str,
        gray: np.ndarray | None = None,
        displayed: float | None = None,
    ) -> tuple[Row, torch.Tensor]:
        if self.bench:
            frame = self.capture(
                gray if gray is not None else self.s.compose_panel_gray(p)[0],
                key,
                displayed,
            )
        else:
            model = resize(self.s.forward_roi_128(p), c.target_t.shape)
            frame = (
                (model / model.max().clamp_min(1e-12) * 3200 + 15)
                .round()
                .cpu()
                .numpy()
                .astype(np.uint16)
            )
        metrics, excess, _ = self.s.evaluate_roi_gpu(frame, c, need_preview=False)
        return dict(
            cv=metrics.core_cv_bgsub,
            pearson=metrics.target_pearson_roi,
            passes_gate=metrics.passes_gate(),
        ), excess

    def reference(self, key: str) -> float | None:
        if self.bench is None:
            return None
        gray, _ = self.s.compose_panel_gray(torch.zeros_like(self.s.mask_t))
        return float(self.capture(gray, key).max())

    def first(
        self,
        c: TargetContext,
        init: str,
        p: torch.Tensor,
        excess: torch.Tensor,
        opt: str,
        g: torch.Generator,
    ) -> tuple[Row, torch.Tensor, np.ndarray, float | None]:
        s, plan = self.s, self.plan
        if plan is not None and opt == "wirtinger":
            plan.lr_vec.copy_(self.lrs)
            plan.c128_f.copy_(c.core_128_f_t)
            plan.c128_cnt.copy_(c.core_128_count_t)
            plan.aberr.copy_(s._aberration_phase_t)
            plan.amp_eff.copy_(s._amp_eff_t)
        self.sync()
        start = perf_counter()
        if init == "analytic":
            p = s.smooth_quadratic_init(c.spec)
            self.sync()
        a = perf_counter()
        eff = s.update_effective_target_citl_gpu(c.target_t, c, excess)
        target = norm(resize(eff, (s.eval_h, s.eval_w)))
        if opt == "search":
            for lr in cosine_lr_schedule(24, 0.35):
                p = search(s, p, target, lr, g)
        elif plan is not None:
            plan.p.copy_(p)
            plan.amp_t.copy_((target + 1e-12).sqrt())
            plan.supp_f.copy_(target >= 0.15 * target.max())
            plan.graph.replay()
            p = plan.p
        else:
            p, _ = s.optimize_phase(eff, c.core_f_t, p, steps=24)
        self.sync()
        b = perf_counter()
        gray, _ = s.compose_panel_gray(p)
        end = perf_counter()
        displayed = self.bench.push_phase(gray) if self.bench else None
        stop = perf_counter()
        times = timing(
            (b - a) * 1000,
            (a - start + end - b) * 1000,
            (stop - end) * 1000 if self.bench else None,
            (stop - start) * 1000,
        )
        times["solver"] = (
            "search"
            if opt == "search"
            else ("cuda_graph" if plan is not None else "eager")
        )
        return times, p.clone(), gray, displayed

    def curve(
        self,
        c: TargetContext,
        p: torch.Tensor,
        opt: str,
        g: torch.Generator,
        excess: torch.Tensor,
        key: str,
        init: str,
    ) -> tuple[dict[int, Row], Row]:
        s = self.s
        points = {}
        eff = c.target_t
        times = {}
        for base in (0, 24):
            start_phase = p.clone()
            state = g.get_state()
            eff = s.update_effective_target_citl_gpu(eff, c, excess)
            target = norm(resize(eff, (s.eval_h, s.eval_w)))
            amp = (target + 1e-12).sqrt()
            support = (target >= 0.15 * target.max()).float()
            m, v = torch.zeros_like(p), torch.zeros_like(p)
            for step, lr in enumerate(cosine_lr_schedule(24, 0.35), 1):
                n = base + step
                self.sync()
                start = perf_counter()
                if opt == "search":
                    p = search(s, p, target, lr, g)
                else:
                    wirtinger_adam_step_inplace(
                        p=p,
                        m=m,
                        v=v,
                        amp_t=amp,
                        supp_f=support,
                        c128_f=c.core_128_f_t,
                        c128_cnt=c.core_128_count_t,
                        aberr=s._aberration_phase_t,
                        amp_eff=s._amp_eff_t,
                        d_inten=s._d_inten_buf,
                        d_tv=s._d_tv_buf,
                        lr_scalar=lr,
                        step_i=step,
                        beta1=0.85,
                        beta2=0.98,
                        **s._step_kwargs(),
                    )
                self.sync()
                elapsed = (perf_counter() - start) * 1000
                if n == 24:
                    # 同一起点、校正帧、随机序列和退火表重放完整首帧，独立于逐步观测开销。
                    g.set_state(state)
                    times, p, gray, displayed = self.first(
                        c, init, start_phase, excess, opt, g
                    )
                    point, excess = self.measure(c, p, f"{key}_{n}", gray, displayed)
                else:
                    point, _ = self.measure(c, p, f"{key}_{n}")
                point["step_ms"] = elapsed
                points[n] = point
        return points, times

    def run_arm(
        self, index: int, unit: str, spec: TargetSpec, rep: int, init: str, opt: str
    ) -> Row:
        key = f"{unit}_{index:03}"
        s = self.s
        c = s.prepare_target_context(spec, s.roi_h, s.roi_w)
        seed = SEED + rep * 10 + SHAPES.index(spec.shape)
        g = torch.Generator(device=s.device).manual_seed(seed)
        pre = self.reference(key + "_before")
        p = initial(s, c, init, g)
        cache_hit = False
        if unit == "E4" and init == "analytic" and spec.shape in self.cache:
            prev, q = self.cache[spec.shape]
            cache_hit = hit(prev, spec)
            if cache_hit:
                p = s.shift_phase_analytically(
                    q,
                    (
                        spec.offset_x_px - prev.offset_x_px,
                        spec.offset_y_px - prev.offset_y_px,
                    ),
                )
        zero, excess = self.measure(c, p, key + "_0")
        row = dict(
            key=key,
            spec=asdict(spec),
            repeat=rep,
            init=init,
            opt=opt,
            seed=seed,
            cache_hit=cache_hit,
        )
        g.manual_seed(seed + 1000)
        if unit == "E1":
            if self.bench and init == "analytic" and opt == "wirtinger":
                pred = (
                    (
                        norm(resize(s.forward_roi_128(p), excess.shape))
                        - norm(c.target_t)
                    )
                    .cpu()
                    .numpy()
                )
                meas = (norm(excess) - norm(c.target_t)).cpu().numpy()
                np.savez(
                    self.out / "raw" / (key + "_residual.npz"),
                    predicted=pred,
                    measured=meas,
                )
                row["r"] = (
                    float(np.corrcoef(pred.ravel(), meas.ravel())[0, 1])
                    if pred.std() and meas.std()
                    else None
                )
            curve, times = self.curve(c, p, opt, g, excess, key, init)
            row["curve"] = {0: zero, **curve}
            row["timing"] = times
            row["cv"] = curve[24]["cv"]
        else:
            eff = s.update_effective_target_citl_gpu(c.target_t, c, excess)
            p, _ = s.optimize_phase(eff, c.core_f_t, p, steps=24)
            point, _ = self.measure(c, p, key + "_24")
            row["cv"] = point["cv"]
            if init == "analytic":
                self.cache[spec.shape] = (spec, p)
        post = self.reference(key + "_after")
        row.update(reference_peaks=[pre, post], drift=drift(pre, post))
        if row["drift"] == "excluded" and unit == "E4" and init == "analytic":
            self.cache.pop(spec.shape, None)
        return row

    def pairs(self) -> Iterator[Row]:
        s = self.s
        for j in range(20):
            spec = TargetSpec(shape=SHAPES[(j // 2) % 4], half_w_px=75, half_h_px=75)
            c = s.prepare_target_context(spec, s.roi_h, s.roi_w)
            if spec.shape not in self.cache:
                q, _ = s.optimize_phase(
                    c.target_t, c.core_f_t, s.smooth_quadratic_init(spec), steps=24
                )
                self.cache[spec.shape] = (spec, q)
            for mode in ("hot", "full") if j % 2 == 0 else ("full", "hot"):
                key = f"E5_{j:02}_{mode}"
                pre = self.reference(key + "_before")
                self.sync()
                start = perf_counter()
                prev, q = self.cache[spec.shape]
                cached = mode == "hot" and hit(prev, spec)
                p = q if cached else s.smooth_quadratic_init(spec)
                p, _ = s.optimize_phase(
                    c.target_t, c.core_f_t, p, steps=12 if cached else 24
                )
                gray, _ = s.compose_panel_gray(p)
                displayed = self.bench.push_phase(gray)
                elapsed = (perf_counter() - start) * 1000
                point, _ = self.measure(c, p, key, gray, displayed)
                post = self.reference(key + "_after")
                yield dict(
                    key=key,
                    pair=j,
                    shape=spec.shape,
                    mode=mode,
                    cache_hit=cached,
                    wall_ms=elapsed,
                    reference_peaks=[pre, post],
                    drift=drift(pre, post),
                    **point,
                )


def bootstrap(delta: list[float]) -> Row:
    if not delta:
        return dict(n=0, passed=None)
    draws = np.random.default_rng(SEED).choice(delta, (10000, len(delta)))
    lo, hi = np.percentile(np.median(draws, axis=1), [2.5, 97.5])
    return dict(
        n=len(delta),
        median=float(np.median(delta)),
        ci95=[float(lo), float(hi)],
        passed=bool(hi < 0),
    )


def stats(rows: list[Row], unit: str) -> Row:
    valid = [r for r in rows if r["drift"] != "excluded"]
    if unit == "E5":
        pairs = {(r["pair"], r["mode"]): r["wall_ms"] for r in valid}
        return dict(
            hot_minus_full_ms=[
                pairs[j, "hot"] - pairs[j, "full"]
                for j in range(20)
                if (j, "hot") in pairs and (j, "full") in pairs
            ]
        )
    lookup = {
        (
            r["spec"]["shape"],
            r["spec"]["half_w_px"],
            r["spec"]["offset_x_px"],
            r["repeat"],
            r["init"],
            r["opt"],
        ): r
        for r in valid
    }
    if unit == "E4":
        cells = []
        for shape in SHAPES:
            for h in (50, 75, 100):
                for x in (0, -40, 40):
                    pairs = [
                        [
                            lookup.get((shape, h, x, j, i, "wirtinger"))
                            for i in ("zero", "analytic")
                        ]
                        for j in range(3)
                    ]
                    values = [(a["cv"], b["cv"]) for a, b in pairs if a and b]
                    rsd = gain = None
                    if len(values) == 3:
                        a, b = np.array(values).T
                        rsd = float(b.std(ddof=1) / b.mean()) if b.mean() > 0 else None
                        gain = float(np.median(a - b))
                    cells.append(dict(shape=shape, h=h, x=x, rsd=rsd, gain=gain))
        return dict(
            M4=cells,
            passed=all(
                r["rsd"] is not None and r["rsd"] <= 0.15 and r["gain"] > 0
                for r in cells
            ),
        )
    m1 = []
    delta = {i: [] for i in INITS}
    for k, r in lookup.items():
        if r["init"] == "analytic" and (base := lookup.get((*k[:4], "zero", k[-1]))):
            threshold = base["curve"][48]["cv"]
            n = next((i for i, v in r["curve"].items() if v["cv"] <= threshold), None)
            m1.append(
                dict(
                    key=r["key"],
                    threshold=threshold,
                    n_star=n,
                    passed=n is not None and n <= 24,
                    partial=n is not None and 12 < n <= 24,
                )
            )
        if r["opt"] == "wirtinger" and (other := lookup.get((*k[:-1], "search"))):
            delta[r["init"]].append(r["cv"] - other["cv"])
    corr = [r["r"] for r in valid if r.get("r") is not None]
    verdict = (
        "abort"
        if corr and min(corr) < 0.4
        else (
            "incomplete"
            if len(corr) != 12
            else ("model" if min(corr) >= 0.6 else "observation")
        )
    )
    return dict(
        M1=m1,
        M2={i: bootstrap(d) for i, d in delta.items()},
        M3=dict(r=corr, status=verdict),
        E3=dict(
            status="missing_real_CITL_B",
            analytic=[
                dict(key=r["key"], cv=[r["curve"][n]["cv"] for n in STEPS])
                for r in valid
                if r["init"] == "analytic"
            ],
        ),
    )


@torch.no_grad()
def run(unit: str = "E1", cfg: Row | None = None) -> Path:
    from contextlib import nullcontext

    cal = Stage1Calibration.from_record_file(SOURCE)
    out = ROOT / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True, exist_ok=False)
    (out / "raw").mkdir()
    logger.info("输出目录 {}", out)
    save(
        out / "config.json",
        dict(
            unit=unit,
            mode="execute" if cfg else "dry_run",
            calibration=asdict(cal),
            steps=STEPS,
            search="bidirectional_random_amplitude",
            gs_iterations=8,
            seed=SEED,
            ccd=cfg,
        ),
    )
    rows = []
    trial = Trial(out, cal)
    if cfg is not None and trial.plan is None:
        raise RuntimeError("真机需要CUDA Graph")
    with hardware(out, cal, cfg) if cfg is not None else nullcontext(None) as bench:
        trial.bench = bench
        stream = (
            trial.pairs()
            if unit == "E5"
            else (
                trial.run_arm(j, unit, *args) for j, args in enumerate(schedule(unit))
            )
        )
        with (out / "rows.jsonl").open("x", encoding="utf8") as f:
            for row in stream:
                f.write(json.dumps(row, allow_nan=False) + "\n")
                f.flush()
                rows.append(row)
    result = (
        stats(rows, unit)
        if cfg
        else dict(
            E2="requires_measurement", E3="missing_real_CITL_B", E7="offline_no_usb"
        )
    )
    save(
        out / "record.json",
        dict(
            mode="execute" if cfg else "dry_run",
            unit=unit,
            count=len(rows),
            result=result,
        ),
    )
    return out
