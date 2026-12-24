"""MiiCam 实时链路延迟真机探针 (README: 临时脚本, 不参与 CI)。

测量两种取帧路径的交付滞后与重复交付:

- ``latest``: ``read_latest()`` —— 修复后实时链路 (sources.RealCameraSource._read_raw 首选路径)
- ``queue``:  ``get_numpy_image(1, skip_first=False)`` —— 修复前链路 (SDK 队列逐帧交付)

每组设置: 先取预热帧, 再连续取 N 帧, 每帧记录
  * 交付后 ``latest_frame_age()`` (帧解码完成 → 交付 的秒数; latest 路径) 或
    "此帧与交付时刻之间隔了多少个帧周期" 的等价量 (queue 路径按 sequence 差 × 帧周期)
  * sequence 是否严格递增, 重复交付次数
  * 取帧耗时

用法::

    python tests/ao_shaping/gui/mosquito_tracker/latency_probe_miicam.py [--frames 200] [--cam-id 0]
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT / "src"))

from ao_shaping.drivers.ccd.miicam.driver import MIICamera  # noqa: E402


def _pct(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=float), q)) if values else float("nan")


def _summary(name: str, latencies_ms: list[float], duplicates: int, frames: int,
             interval_ms: list[float] | None = None) -> dict:
    out = {
        "path": name,
        "frames": frames,
        "duplicates": duplicates,
        "duplicate_rate": duplicates / frames if frames else float("nan"),
        "latency_ms": {
            "median": statistics.median(latencies_ms) if latencies_ms else float("nan"),
            "p95": _pct(latencies_ms, 95),
            "max": max(latencies_ms) if latencies_ms else float("nan"),
            "mean": statistics.fmean(latencies_ms) if latencies_ms else float("nan"),
        },
    }
    if interval_ms:
        out["delivery_interval_ms"] = {
            "median": statistics.median(interval_ms),
            "p95": _pct(interval_ms, 95),
        }
    return out


def device_info(cam: MIICamera) -> dict:
    info: dict = {
        "class": type(cam).__name__,
        "displayname": getattr(cam, "displayname", None),
        "model": getattr(cam, "model", None),
        "pnp_id": getattr(cam, "id", None),
        "pixel_size_um": getattr(cam, "pixel_size_um", None),
        "bit_depth": getattr(cam, "bit_depth", None),
        "supports_callback_stream": getattr(cam, "supports_callback_stream", None),
    }
    for label, getter in (
        ("displayname", lambda: getattr(cam, "_displayname", None)),
        ("model", lambda: getattr(cam, "_model", None)),
        ("resolution", lambda: (cam.cam_width, cam.cam_height)),
        ("sensor_fps", lambda: cam.cam.get_framerate()),
        ("window", lambda: cam.get_window()),
        ("exposure_ms", lambda: cam.get_exposure_time_ms()),
        ("exposure_range_ms", lambda: cam.get_exposure_range()),
    ):
        try:
            value = getter()
            if isinstance(value, (tuple, list)):
                value = [int(v) if isinstance(v, (int, np.integer)) else float(v) for v in value]
            info[label] = value
        except Exception as exc:  # 宽捕获: 某些型号无该回读
            info[label] = f"ERR {type(exc).__name__}: {exc}"
    return info


def measure_latest(cam: MIICamera, frames: int, period_s: float,
                   warmup: int = 20) -> dict:
    """修复后路径: read_latest() + latest_frame_age()。"""
    for _ in range(warmup):
        cam.read_latest()
        time.sleep(period_s)

    lat: list[float] = []
    intervals: list[float] = []
    duplicates = 0
    last_seq = None
    last_t = None
    seq_ok = True
    stats_before = cam.latest_frame_stats()
    stale_before = stats_before.get("stale", 0)
    t_end = time.perf_counter() + frames * period_s * 3 + 5.0
    while len(lat) < frames and time.perf_counter() < t_end:
        res = cam.read_latest()
        now = time.perf_counter()
        if res is None:
            time.sleep(period_s)
            continue
        _, seq = res
        age = cam.latest_frame_age()
        if age is not None:
            lat.append(age * 1000.0)
        if last_seq is not None:
            if seq == last_seq:
                duplicates += 1
            elif seq < last_seq:
                seq_ok = False
            if last_t is not None:
                intervals.append((now - last_t) * 1000.0)
        last_seq, last_t = seq, now
        time.sleep(period_s)

    stats = cam.latest_frame_stats()
    out = _summary("latest(read_latest)", lat, duplicates, len(lat), intervals)
    out["sequence_monotonic"] = seq_ok
    out["latest_stats"] = stats
    out["stale_calls_in_group"] = stats.get("stale", 0) - stale_before
    out["callback_frames_in_group"] = stats.get("frames", 0) - stats_before.get("frames", 0)
    return out


def measure_queue(cam: MIICamera, frames: int, period_s: float,
                  warmup: int = 20) -> dict:
    """修复前路径: get_numpy_image(1, skip_first=False)。

    SDK 队列按到达顺序交付; 消费速度 < 采集速度时交付的是积压旧帧。
    每帧取三个量:
      * 取帧阻塞时长 (交付等待)
      * 交付瞬间, 槽位最新帧比交付帧新多少个 sequence
        → 交付帧滞后 = 8 x 槽位差 x 帧周期 + 剩余 age (8 = 往返 4 次 read_latest,
          每次间隔约 2 个帧周期; 保守, 只用于「交付帧被判陈旧的比例」)
      * 跨帧 sequence 是否递增 (重复交付检测)
    """
    for _ in range(warmup):
        cam.get_numpy_image(1, skip_first=False)
        time.sleep(period_s)

    stall: list[float] = []
    delivered_fresh: list[float] = []   # 交付帧相对槽位前沿的滞后 (ms)
    intervals: list[float] = []
    seq_ok = True
    stale_delivery = 0
    last_seq = None
    last_dup_t = None
    t_end = time.perf_counter() + frames * period_s * 3 + 5.0
    while len(stall) < frames and time.perf_counter() < t_end:
        t0 = time.perf_counter()
        cam.get_numpy_image(1, skip_first=False)
        t1 = time.perf_counter()
        stall.append((t1 - t0) * 1000.0)
        pre = cam.read_latest()
        post = cam.read_latest()
        if pre is None or post is None:
            continue
        pre_seq, post_seq = pre[1], post[1]
        if last_seq is not None:
            if post_seq < pre_seq or post_seq < last_seq:
                seq_ok = False
            # 交付帧比调用返回后的槽位前沿旧: 至少落后 (post_seq - pre_seq) 帧
            if post_seq > pre_seq:
                stale_delivery += 1
            if last_dup_t is not None:
                intervals.append((t1 - last_dup_t) * 1000.0)
        delivered_fresh.append(max(post_seq - pre_seq, 0) * period_s * 1000.0)
        last_seq = post_seq
        last_dup_t = t1
        time.sleep(period_s)

    out = _summary("queue(get_numpy_image)", delivered_fresh, stale_delivery,
                   len(delivered_fresh), intervals)
    out["latency_kind"] = (
        "交付帧滞后 = 槽位前沿 - 交付帧 的序列差 x 帧周期 (交付瞬间后测量, 下界估计)"
    )
    out["stall_ms"] = {
        "median": statistics.median(stall) if stall else float("nan"),
        "p95": _pct(stall, 95),
        "max": max(stall) if stall else float("nan"),
    }
    out["sequence_monotonic"] = seq_ok
    out["latest_stats"] = cam.latest_frame_stats()
    return out


def queue_probe_capture(cam: MIICamera, out_dir: Path, frames: int = 3,
                        timeout_s: float = 5.0) -> dict:
    """队列路径下取帧进记录器的实际滞后。

    ``get_numpy_image`` 只交付帧, 不交付 sequence; 要拿到「这一帧有多旧」只能是
    「取帧后槽位前沿前进了多少」—— 在相机对秒表/计时器时它直接等于背景的当前
    时间减去帧内时间。这里同时保存帧与取帧前后的槽位信息。
    """
    records = []
    for i in range(frames):
        pre = cam.read_latest()
        t0 = time.perf_counter()
        img = cam.get_numpy_image(1, skip_first=False)
        t1 = time.perf_counter()
        post = cam.read_latest()
        name = f"queue_frame_{i:02d}.npy"
        np.save(out_dir / name, np.asarray(img))
        records.append({
            "file": name,
            "wall_clock": datetime.now().isoformat(timespec="microseconds"),
            "t_return": t1,
            "stall_ms": (t1 - t0) * 1000.0,
            "slot_seq_before": None if pre is None else pre[1],
            "slot_seq_after": None if post is None else post[1],
            "slot_age_after_ms": (cam.latest_frame_age() or 0.0) * 1000.0,
        })
    return {"frames": records}


def drain_queue_rate(cam: MIICamera, n: int = 40) -> dict:
    """排队取帧的吞吐: 连续 get_numpy_image 交付 N 帧要多久 (无消费间隙)。

    不 sleep 时队列被追赶 (追赶速度 = 交付耗时); 这与 GUI 的拉取方式一致。
    """
    t0 = time.perf_counter()
    for _ in range(n):
        cam.get_numpy_image(1, skip_first=False)
    dt = time.perf_counter() - t0
    return {"frames": n, "elapsed_s": dt, "fps": n / dt}


def sample_live_delivery(cam: MIICamera, source, samples: int = 30) -> dict:
    """真实 GUI 拉取路径 (RealCameraSource.read) 的帧间序列前进情况。

    队列路径不会把 sequence 交给调用方, 因此用一个紧跟其后的 read_latest 读 slot:
    「相机在这段时间里出了多少新帧」与「调用方拿到多少帧」之比即滞留组织程度。
    """
    call_ms: list[float] = []
    ages: list[float] = []
    frame_progress: list[int] = []
    duplicates = 0
    last_seq = None
    for _ in range(samples):
        t0 = time.perf_counter()
        source.read()
        t1 = time.perf_counter()
        seq = cam.read_latest()[1]
        age = cam.latest_frame_age() or 0.0
        call_ms.append((t1 - t0) * 1000.0)
        ages.append(age * 1000.0)
        if last_seq is not None:
            frame_progress.append(seq - last_seq)
            if seq == last_seq:
                duplicates += 1
        last_seq = seq
        time.sleep(0.02)
    return {
        "samples": samples,
        "read_call_ms": {
            "median": statistics.median(call_ms),
            "p95": _pct(call_ms, 95),
        },
        "served_frame_age_ms": {
            "median": statistics.median(ages),
            "p95": _pct(ages, 95),
            "max": max(ages),
        },
        "slot_sequence_advance_per_read": {
            "median": statistics.median(frame_progress) if frame_progress else None,
            "max": max(frame_progress) if frame_progress else None,
        },
        "duplicate_sequence_deliveries": duplicates,
    }


def measure_drains_source(cam: MIICamera, frames: int, period_s: float) -> dict:
    """queue 路径: 「取完立刻再取一次」看到的 sequence 不前进 = 队列已经清空。

    SDK 队列深度 = 4 (MIICAM_OPTION_FRAME_DEQUE_LENGTH): 消费的耗时如果超过
    4 个帧周期, 队列追不上, 交付的就是与采集同步、只有一帧解码延迟的实时帧;
    反之队列一直积压。
    """
    stall: list[float] = []
    t_end = time.perf_counter() + frames * period_s * 6 + 10.0
    while len(stall) < frames and time.perf_counter() < t_end:
        t0 = time.perf_counter()
        cam.get_numpy_image(1, skip_first=False)
        t1 = time.perf_counter()
        stall.append((t1 - t0) * 1000.0)
        time.sleep(period_s)
    dry_calls = 0
    t_dry0 = time.perf_counter()
    for _ in range(20):
        cam.get_numpy_image(1, skip_first=False)
        dry_calls += 1
    return {
        "frames": len(stall),
        "stall_ms": {
            "median": statistics.median(stall) if stall else float("nan"),
            "p95": _pct(stall, 95),
            "max": max(stall) if stall else float("nan"),
        },
        "unthrottled_20_pulls_s": time.perf_counter() - t_dry0,
        "note": "交付间隔超过 4 个帧周期时, SDK 队列 (深度 4) 无法积压, 交付即前沿帧",
    }


def run_setting(cam: MIICamera, exposure_ms: float, frames: int,
                period_s: float) -> dict:
    applied = cam.set_exposure_ms(exposure_ms)
    time.sleep(0.5)
    info = device_info(cam)
    latest = measure_latest(cam, frames, period_s)
    queue = measure_queue(cam, frames, period_s)
    queue["drain_rate"] = drain_queue_rate(cam)
    queue["drain_analysis"] = measure_drains_source(cam, max(frames // 2, 60), period_s)
    return {
        "requested_exposure_ms": exposure_ms,
        "applied_exposure_ms": applied,
        "info": info,
        "latest": latest,
        "queue": queue,
    }


def cycle_signature(frame: np.ndarray) -> float:
    """帧内容指纹 (mean 绝对差 / val), 把 uint8 数组变成可比较的标量, 绕开逐帧对象身份。"""
    mapped = _BIJECTION[np.asarray(frame)]
    return float(np.abs(mapped[1:] - mapped[:-1]).mean())


_BIJECTION: np.ndarray = np.zeros(65536, dtype=np.float64)


def setup_bijection() -> None:
    """装满 65536 个值的确定双射 (逐字节可逆), 使 content diff 还能反推出字节差。"""
    free = list(range(65536))
    rng = np.random.default_rng(20261218)
    rng.shuffle(free)
    _BIJECTION[:] = free


def _match_lags(delivered_sig: np.ndarray, delivered_at: np.ndarray,
                keys: np.ndarray, written: np.ndarray) -> dict:
    """单向因果匹配: 交付帧只允许匹配「写入时刻 ≤ 交付时刻」的登记帧。

    相邻帧内容在噪声底以上互不相同 (真机实测 433 个 unique 指纹 / 433 帧),
    因此内容指纹可以当作帧身份; 先按指纹精度 (±1e-5) 与因果约束 (0 ≤ lag ≤ 1 s)
    建二分图, 再匈牙利求最大匹配, 每帧只配一次。
    """
    from scipy.optimize import linear_sum_assignment

    dt = delivered_at[:, None] - written[None, :]
    close = np.abs(delivered_sig[:, None] - keys[None, :]) < 1e-5
    causal = (dt >= 0.0) & (dt <= 1.0)
    cost = np.where(close & causal, dt, 1e6)
    rows, cols = linear_sum_assignment(cost)
    ok = cost[rows, cols] < 1e6
    lags = dt[rows[ok], cols[ok]] * 1000.0
    return {
        "matched": int(ok.sum()),
        "delivered": int(len(delivered_sig)),
        "unique_keys": int(len(keys)),
        "lag_ms": {
            "median": statistics.median(lags) if lags.size else float("nan"),
            "p95": _pct(lags.tolist(), 95),
            "max": float(lags.max()) if lags.size else float("nan"),
            "p05": _pct(lags.tolist(), 5),
        },
    }


def measure_true_chain_lag(cam: MIICamera, frames: int,
                           poll_s: float = 0.03) -> dict:
    """修复后链路 (交付的是回调槽位里的那个 uint8 数组) 的端到端内部滞后。"""
    table: dict = {}

    stamps: list[float] = []

    def on_frame(image) -> None:
        table.setdefault(cycle_signature(image), time.perf_counter())
        stamps.append(time.perf_counter())

    cam.start_stream(on_frame)
    time.sleep(1.5)  # 回调线程首轮要跑满 1.5~2 s 才进入稳定输出 (真机实测)
    # 轮询预算按「槽位 sequence 前进速率」算 —— 它才是可被观察到的帧率
    # (回调被调用次数包含被过滤的非 IMAGE 事件, 不能当帧率)。
    seq0 = cam.latest_frame_stats().get("frames", 0)
    t_rate0 = time.perf_counter()
    time.sleep(0.5)
    fps = (cam.latest_frame_stats().get("frames", 0) - seq0) / (time.perf_counter() - t_rate0)
    budget = frames / max(fps, 1.0) * 4 + 10.0
    delivered = []
    dup_sequences = 0
    # 1 kHz 轮询: 每读到一次**新 sequence** 就是该帧被交付的采样点; 同一 sequence 被
    # 重复读到时只计一次 (那只是读取间隔 < 帧周期), --poll-s 控制两帧之间的停顿。
    last_seq = None
    t_end = time.perf_counter() + budget
    while len(delivered) < frames and time.perf_counter() < t_end:
        res = cam.read_latest()
        if res is None:
            time.sleep(0.001)
            continue
        if res[1] == last_seq:
            dup_sequences += 1
            continue
        last_seq = res[1]
        delivered.append((time.perf_counter(), cycle_signature(res[0])))
        if poll_s:
            time.sleep(poll_s)
    cam.stop_stream()
    write_interval_ms = (np.diff(stamps) * 1000.0).tolist() if len(stamps) > 1 else []
    keys = np.array(list(table.keys()))
    written = np.array([table[k] for k in keys])
    out = _match_lags(np.array([d[1] for d in delivered]),
                      np.array([d[0] for d in delivered]), keys, written)
    out["slot_seq_rate_s"] = fps
    out["sequence_advances"] = len(delivered)
    out["duplicate_sequence_reads"] = dup_sequences
    if write_interval_ms:
        out["frame_interval_ms"] = {"median": statistics.median(write_interval_ms)}
    return out


def measure_queue_chain_lag(cam: MIICamera, frames: int,
                            poll_s: float = 0.03) -> dict:
    """修复前链路 (队列交付) 的端到端内部滞后, 同一匹配法。"""
    table: dict = {}

    def on_frame(image) -> None:
        sig = cycle_signature(image)
        if sig not in table:
            table[sig] = time.perf_counter()

    cam.start_stream(on_frame)
    time.sleep(0.5)
    seq0 = cam.latest_frame_stats().get("frames", 0)
    t_rate0 = time.perf_counter()
    time.sleep(0.5)
    fps = (cam.latest_frame_stats().get("frames", 0) - seq0) / (time.perf_counter() - t_rate0)
    got = []
    t_end = time.perf_counter() + frames / max(fps, 1.0) * 4 + 10.0
    while len(got) < frames and time.perf_counter() < t_end:
        img = cam.get_numpy_image(1, skip_first=False)
        got.append((time.perf_counter(), cycle_signature(img)))
        time.sleep(poll_s)
    cam.stop_stream()
    keys = np.array(list(table.keys()))
    written = np.array([table[k] for k in keys])
    return _match_lags(np.array([g[1] for g in got]),
                       np.array([g[0] for g in got]), keys, written)


def write_timer_page(out_dir: Path) -> Path:
    page = out_dir / "timer_page.html"
    page.write_text(
        """<!doctype html><meta charset="utf-8"><title>MiiCam latency timer</title>
<body style="margin:0;background:#000;color:#0f0;font-family:Consolas,monospace">
<div id="t" style="font-size:min(28vw,40vh);text-align:center;line-height:100vh"></div>
<script>
function draw(){const d=new Date();document.getElementById('t').textContent=
 d.toTimeString().slice(0,8)+'.'+String(d.getMilliseconds()).padStart(3,'0');
 requestAnimationFrame(draw);}draw();
</script>""",
        encoding="utf-8",
    )
    return page


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--cam-id", type=int, default=0)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    out_dir = Path(args.out) if args.out else (
        REPO_ROOT / "data" / "debug" / f"miicam_latency_{datetime.now():%Y%m%d_%H%M%S}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    devices = MIICamera.get_cam_list()
    print(f"[enum] {len(devices)} device(s)")
    for i, d in enumerate(devices):
        print(f"  [{i}] displayname={getattr(d, 'displayname', None)} "
              f"id={getattr(d, 'id', None)}")

    results: dict = {"started": datetime.now().isoformat(), "out_dir": str(out_dir)}

    # 第一段: 真实 GUI 链路 RealCameraSource (修复后)。单独开相机, 结束后释放,
    # 因为 MiiCam 是独占设备, 同一进程内二次 StartPullModeWithCallback 会报资源占用。
    from ao_shaping.gui.mosquito_tracker.sources import (
        CameraSourceSpec,
        RealCameraSource,
    )

    source = RealCameraSource(CameraSourceSpec("miicam", str(args.cam_id)),
                              exposure_time_ms=5.0)
    source.open()
    try:
        gui_cam = source._camera  # 仅用于读取槽位/延迟, 不另行开相机
        source_read = sample_live_delivery(gui_cam, source, samples=60)
        source_read["exposure_ms"] = source.exposure_ms()
        source_read["gui_displays_latest_path"] = callable(
            getattr(gui_cam, "read_latest", None)) and (
            gui_cam.read_latest() is not None)
        results["device"] = device_info(gui_cam)
        results["gui_source_latest"] = source_read
        print(json.dumps(source_read, indent=2, ensure_ascii=False, default=str))
    finally:
        source.close()
    results["gui_source_released"] = True

    # 第二段: 端到端独立探针 (内容指纹 + 匈牙利匹配), 修复后/修复前同一匹配法
    setup_bijection()
    probe_cam = MIICamera(cam_id=args.cam_id, exposure_time_ms=5.0)
    try:
        probe_cam.open()
        after = measure_true_chain_lag(probe_cam, 300, poll_s=0.0)
        results["e2e_internal_latest"] = after
        print("[e2e] latest:", json.dumps(after, ensure_ascii=False))
        before = measure_queue_chain_lag(probe_cam, 300)
        results["e2e_internal_queue"] = before
        print("[e2e] queue:", json.dumps(before, ensure_ascii=False))
    finally:
        probe_cam.close()
    results["timer_page"] = str(write_timer_page(out_dir))
    time.sleep(1.0)
    (out_dir / "latency_probe.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    time.sleep(1.0)

    cam = MIICamera(cam_id=args.cam_id, exposure_time_ms=20.0)
    try:
        cam.open()
        cam.start_stream(None)  # 修复后实时链路: SDK 回调推帧, 槽位覆盖
        results["device"] = device_info(cam)
        print(json.dumps(results["device"], indent=2, ensure_ascii=False, default=str))

        # 队列路径下的原样帧: 报告里肉眼核对变化 (切过曝光的画面更好认)
        cam.set_exposure_ms(20.0)
        time.sleep(0.5)
        results["queue_capture_default"] = queue_probe_capture(cam, out_dir)

        # 帧周期实测量: latest 交付间隔
        calib = measure_latest(cam, 60, 0.002, warmup=20)
        period_ms = calib.get("delivery_interval_ms", {}).get("median") or 33.0
        period = max(period_ms / 1000.0, 0.001)
        results["measured_frame_period_ms"] = period_ms
        print(f"[calib] frame period ~ {period_ms:.2f} ms")

        settings = [
            (5.0, "short_exposure"),
            (20.0, "default"),
            (150.0, "long_exposure"),
        ]
        runs = []
        for exp, label in settings:
            print(f"[run] {label}: exposure {exp} ms, frames={args.frames}")
            r = run_setting(cam, exp, args.frames, period)
            r["label"] = label
            r["assumed_period_ms"] = period * 1000.0
            if label == "long_exposure":
                results["queue_capture_long"] = queue_probe_capture(cam, out_dir)
            runs.append(r)
            print(json.dumps({k: v for k, v in r.items() if k != "info"},
                             indent=2, ensure_ascii=False, default=str))
        results["runs"] = runs
        results["calib_latest"] = calib
    finally:
        try:
            cam.stop_stream()
        except Exception as exc:
            print(f"[warn] stop_stream: {exc}")
        cam.close()
        results["released"] = True
        results["finished"] = datetime.now().isoformat()
        (out_dir / "latency_probe.json").write_text(
            json.dumps(results, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        print(f"[out] {out_dir / 'latency_probe.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
