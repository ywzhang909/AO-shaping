# -*- coding: utf-8 -*-
"""采集 ``target_phase_predict_20261211.py`` 生成的相位盘（上机包装层）。

用途
----
主会话工具在 ``data/debug/target_phase_tool_20261211/phases`` 生成 cross/star
的 ``*_phase_rad.npy``、``*_gray993.npy``、``*_seed.npz``、``target_*.npy``、
``camera_xy.npy`` 与 ``manifest.json``。本脚本只负责上机回放与采集，不复算相位、
不修改相位盘：

* **直接下发 gray993**：``gray993`` 已按 ``wrap(phi, 2pi) -> round(phi*993/2pi)``
  编码，驱动 ``display_data`` 收到的是面板灰度本身；不经过驱动的 1023 弧度编码。
* **历史参考常数只认 manifest**：目标中心/边长、零级中心/半径全部取自生成本批
  相位盘的 ``manifest.json``，本脚本不硬编码这些量。
* **完整证据**：每帧保存相机原生 dtype 的整幅 ``.npy``；每次下发同时保存实际
  灰度盘及其 SHA-256（``Recorder.save_phase``），并复核灰度文件与 manifest 一致。
* **锁**：仓库根 ``bench.lock`` 由本脚本用 ``O_CREAT|O_EXCL`` 原子创建取得；
  只在文件里的 token 等于自己的 token 时才删除，绝不释放别人的锁。等锁由
  ``--wait-until-idle`` 控制，拿到后按 ``--post-acquire-delay-s``（默认 210 s）
  持锁空等，避免 SLM 背对背 open/close。
* **设备纪律**：打开设备前检查占用相机的其它 Python 采集进程（MCP 服务不算）；
  设备 ``-10002 未找到USB设备`` 只判一次即停，不重试。

采集计划（10 帧，与旧采集器一致）
--------------------------------
1. 探针调制验证 3 帧（dark / flat / Z4 defocus）
2. 曝光窗口收敛（峰值 2000–3600、饱和像素 0、最多 8 次）并冻结分母 1 帧
3. 每形状 3 帧：0 相位 → transfer → inversion（灰度直接来自 ``*_gray993.npy``）

用法（仓库根，项目 .venv）::

    .\\.venv\\Scripts\\python.exe scripts/slm/target_phase_tool_capture_20261211.py \\
        --plates-dir data/debug/target_phase_tool_20261211/phases --dry-run

    .\\.venv\\Scripts\\python.exe scripts/slm/target_phase_tool_capture_20261211.py \\
        --plates-dir data/debug/target_phase_tool_20261211/phases \\
        --wait-until-idle 900 --post-acquire-delay-s 210
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from loguru import logger

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.slm import target_phase_inversion_bench_capture_20261211 as legacy
from scripts.slm.target_phase_offzero_geometry_20261211 import geometry_report

SELF_PATH = Path(__file__).resolve()
REPO_BENCH_LOCK = REPO_ROOT / "bench.lock"
DEFAULT_OUT = REPO_ROOT / "data/debug/target_phase_tool_20261211/capture"

TARGET_SHAPES = ("cross", "star")
#: 打印标签 → 生成工具的文件标签。``inverted`` 盘在采集侧记为 ``inversion``。
PLATE_LABELS = (("transfer", "transfer"), ("inverted", "inversion"))
TWO_PI_GRAY = 993
#: 相机采集占用者的命令行关键字（MCP 服务另行排除）。
CAMERA_OCCUPIER_KEYWORDS = (
    "daheng",
    "gxipy",
    "ao_shaping.drivers.ccd",
    "ao_shaping.drivers.santec",
    "scripts/slm/",
    "src/ao_shaping/gui/",
)
MCP_MARKERS = ("mcp", "modelcontextprotocol", "model-context-protocol")

#: 本台上机硬约束：只在已打开的同一 handle 内核对，不新增探针 open。
EXPECTED_CAM_TYPE = "daheng"
EXPECTED_CAM_ID = 0
EXPECTED_CAM_IP = "169.254.220.100"
EXPECTED_CAM_BIT_DEPTH = 12  # Mono12
EXPECTED_CAM_FULL_SHAPE_WH = (int(legacy.CCD_SHAPE[1]), int(legacy.CCD_SHAPE[0]))
EXPECTED_SLM_NUMBER = 1
EXPECTED_SLM_WAVELENGTH_NM = 1064
EXPECTED_SLM_DRIVE_BOARD = "22030108"


class PlateValidationError(RuntimeError):
    """相位盘/清单不满足回放前提。"""


class DeviceAbsentHardStop(RuntimeError):
    """设备报 -10002 / 未找到USB设备；只判一次，不重试。"""


class CameraBusyStop(RuntimeError):
    """持锁复查时仍有别的 Python 采集进程占用相机。"""


class DeviceIdentityError(RuntimeError):
    """已打开句柄上的只读身份核对与硬约束不符。"""


# --------------------------------------------------------------------------- #
# 离线校验
# --------------------------------------------------------------------------- #
def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _gray993(phase: np.ndarray) -> np.ndarray:
    """与生成工具一致的 993 灰度编码；用于无文件可查的探针相位。"""
    wrapped = np.remainder(np.asarray(phase, dtype=np.float64), 2 * np.pi)
    return np.rint(wrapped * (TWO_PI_GRAY / (2 * np.pi))).astype(np.uint16)


def _load_manifest(plates_dir: Path) -> dict[str, Any]:
    path = plates_dir / "manifest.json"
    if not path.is_file():
        raise PlateValidationError(f"缺少生成清单: {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    missing = [key for key in ("geometry", "files", "gray_encoding")
               if key not in manifest]
    if missing:
        raise PlateValidationError(f"manifest 缺少键: {missing}")
    if str(TWO_PI_GRAY) not in str(manifest["gray_encoding"]):
        raise PlateValidationError(
            f"gray_encoding 不是 {TWO_PI_GRAY} 编码: {manifest['gray_encoding']!r}")
    geometry = manifest["geometry"]
    for key in ("target_centre_xy", "target_side_px", "zero_order_centre_xy",
                "zero_order_radius_px"):
        if key not in geometry:
            raise PlateValidationError(f"manifest.geometry 缺少 {key}")
    return manifest


def _file_record(path: Path, manifest_files: dict[str, Any]) -> dict[str, Any]:
    """按 manifest 记录核验文件 SHA、shape、dtype；清单外的文件单独记录。"""
    if not path.is_file():
        raise PlateValidationError(f"缺少文件: {path}")
    record = manifest_files.get(path.name)
    if record is None:
        raise PlateValidationError(f"manifest.files 未登记 {path.name}")
    sha = _sha256_file(path)
    if sha != record.get("sha256"):
        raise PlateValidationError(
            f"{path.name} SHA 不符: 文件 {sha} vs manifest {record.get('sha256')}")
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    if list(array.shape) != list(record.get("shape", [])):
        raise PlateValidationError(
            f"{path.name} shape 不符: {array.shape} vs {record.get('shape')}")
    if str(array.dtype) != str(record.get("dtype")):
        raise PlateValidationError(
            f"{path.name} dtype 不符: {array.dtype} vs {record.get('dtype')}")
    return {"path": str(path.resolve()), "sha256": sha,
            "shape": list(array.shape), "dtype": str(array.dtype)}


@dataclass
class PlateSet:
    manifest: dict[str, Any]
    manifest_sha256: str
    plates: dict[str, dict[str, np.ndarray]]
    gray: dict[str, dict[str, np.ndarray]]
    targets: dict[str, np.ndarray]
    camera_xy: np.ndarray
    panel_shape: tuple[int, int]
    records: dict[str, dict[str, Any]]
    geometry: dict[str, Any]


def load_plates(plates_dir: Path) -> PlateSet:
    manifest = _load_manifest(plates_dir)
    manifest_files = manifest["files"]
    records: dict[str, dict[str, Any]] = {}
    plates: dict[str, dict[str, np.ndarray]] = {}
    gray: dict[str, dict[str, np.ndarray]] = {}
    targets: dict[str, np.ndarray] = {}
    panel_shape: tuple[int, int] | None = None

    camera_path = plates_dir / "camera_xy.npy"
    records[camera_path.name] = _file_record(camera_path, manifest_files)
    camera_xy = np.load(camera_path, allow_pickle=False)
    if camera_xy.ndim != 3 or camera_xy.shape[-1] != 2 or not np.isfinite(camera_xy).all():
        raise PlateValidationError(f"camera_xy 非法: {camera_xy.shape} {camera_xy.dtype}")

    for shape in TARGET_SHAPES:
        plates[shape] = {}
        gray[shape] = {}
        for label, variant in PLATE_LABELS:
            phase_path = plates_dir / f"{shape}_{label}_phase_rad.npy"
            gray_path = plates_dir / f"{shape}_{label}_gray993.npy"
            records[phase_path.name] = _file_record(phase_path, manifest_files)
            records[gray_path.name] = _file_record(gray_path, manifest_files)
            phase = np.load(phase_path, allow_pickle=False)
            gray_arr = np.load(gray_path, allow_pickle=False)
            if phase.ndim != 2 or phase.dtype != np.float64 or not np.isfinite(phase).all():
                raise PlateValidationError(f"{phase_path.name} 须为有限 float64 二维弧度盘")
            if gray_arr.shape != phase.shape or gray_arr.dtype != np.uint16:
                raise PlateValidationError(
                    f"{gray_path.name} 须为 uint16 且与相位盘同形状")
            if int(gray_arr.max()) > TWO_PI_GRAY:
                raise PlateValidationError(
                    f"{gray_path.name} 灰度越界: max={int(gray_arr.max())} > {TWO_PI_GRAY}")
            if not np.array_equal(_gray993(phase), gray_arr):
                raise PlateValidationError(
                    f"{gray_path.name} 与 gray993(相位) 不一致，拒绝回放")
            if panel_shape is None:
                panel_shape = tuple(int(v) for v in phase.shape)
            elif tuple(phase.shape) != panel_shape:
                raise PlateValidationError(
                    f"{phase_path.name} 面板形状 {phase.shape} != {panel_shape}")
            plates[shape][variant] = phase
            gray[shape][variant] = gray_arr

        target_path = plates_dir / f"target_{shape}.npy"
        records[target_path.name] = _file_record(target_path, manifest_files)
        target = np.load(target_path, allow_pickle=False)
        if target.dtype != np.float32 or not np.isfinite(target).all() or target.min() < 0:
            raise PlateValidationError(f"{target_path.name} 须为有限非负 float32")
        if target.shape != camera_xy.shape[:2]:
            raise PlateValidationError(
                f"{target_path.name} shape {target.shape} != camera window {camera_xy.shape[:2]}")
        targets[shape] = target

        seed_path = plates_dir / f"{shape}_seed.npz"
        if not seed_path.is_file():
            raise PlateValidationError(f"缺少种子盘: {seed_path}")
        with np.load(seed_path, allow_pickle=False) as seed:
            if "model_phase" not in seed.files or "target" not in seed.files:
                raise PlateValidationError(f"{seed_path.name} 缺少 model_phase/target")
            if not np.array_equal(np.asarray(seed["target"]), target):
                raise PlateValidationError(f"{seed_path.name} 的 target 与 target_{shape}.npy 不一致")
            seed_phase = np.asarray(seed["model_phase"])
            if seed_phase.ndim != 2:
                raise PlateValidationError(f"{seed_path.name} 的 model_phase 须为二维")
            seed_meta = {"shape": list(seed_phase.shape), "dtype": str(seed_phase.dtype)}
        records[seed_path.name] = {
            "path": str(seed_path.resolve()), "sha256": _sha256_file(seed_path),
            **seed_meta,
            "note": "seed npz 不在 manifest.files 中，按内容与 target 交叉核验",
        }

    assert panel_shape is not None
    geometry = manifest["geometry"]
    centre = tuple(float(v) for v in geometry["target_centre_xy"])
    side = float(geometry["target_side_px"])
    zero_xy = tuple(float(v) for v in geometry["zero_order_centre_xy"])
    zero_radius = float(geometry["zero_order_radius_px"])
    recomputed = geometry_report(
        camera_xy, centre_xy=centre, side_px=side,
        zero_xy=zero_xy, zero_radius_px=zero_radius,
    )
    if recomputed["zero_disc_target_box_overlap"]:
        raise PlateValidationError("目标包围盒与零级盘重叠，拒绝采集")
    if not (recomputed["target_inside_full_ccd"]
            and recomputed["software_window_inside_full_ccd"]
            and recomputed["software_window_covers_target"]):
        raise PlateValidationError("目标/软件窗不在全幅 CCD 内或窗未覆盖目标")
    if float(recomputed["target_box_to_zero_disc_clearance_px"]) < 0:
        raise PlateValidationError("目标与零级间距为负")

    # manifest.files 登记了全部 npy（含 grid / final）；未单独加载的也核验完整性。
    for name in sorted(manifest_files):
        if name not in records:
            records[name] = _file_record(plates_dir / name, manifest_files)

    return PlateSet(
        manifest=manifest,
        manifest_sha256=_sha256_file(plates_dir / "manifest.json"),
        plates=plates,
        gray=gray,
        targets=targets,
        camera_xy=camera_xy,
        panel_shape=panel_shape,
        records=records,
        geometry=recomputed,
    )


def build_args(plate_set: PlateSet, ns: argparse.Namespace) -> SimpleNamespace:
    """旧采集器阶段函数所需的参数视图；几何常数全部来自 manifest。"""
    geometry = plate_set.manifest["geometry"]
    panel_h, panel_w = plate_set.panel_shape
    return SimpleNamespace(
        plates_dir=Path(ns.plates_dir),
        out_dir=Path(ns.out_dir) if ns.out_dir else DEFAULT_OUT,
        panel_h=panel_h,
        panel_w=panel_w,
        settle_s=float(ns.settle_s),
        exposure_dark=float(ns.exposure_dark),
        exposure_probe=float(ns.exposure_probe),
        exposure_a=float(ns.exposure_a),
        probe_amplitude=float(ns.probe_amplitude),
        probe_radius=int(ns.probe_radius),
        probe_center=[float(panel_w) / 2.0, float(panel_h) / 2.0],
        bit_depth=int(ns.bit_depth),
        core_radius=float(ns.core_radius),
        zero_order_radius=float(geometry["zero_order_radius_px"]),
        target_centre=[float(v) for v in geometry["target_centre_xy"]],
        target_side=float(geometry["target_side_px"]),
    )


# --------------------------------------------------------------------------- #
# 显示路径：gray993 直接下发
# --------------------------------------------------------------------------- #
_GRAY_BY_PHASE_SHA: dict[str, np.ndarray] = {}


def _preload_gray_lookup(plate_set: PlateSet) -> None:
    _GRAY_BY_PHASE_SHA.clear()
    for shape in TARGET_SHAPES:
        for _, variant in PLATE_LABELS:
            key = legacy._sha256_array(np.asarray(plate_set.plates[shape][variant],
                                                  dtype=np.float64))
            _GRAY_BY_PHASE_SHA[key] = plate_set.gray[shape][variant]


def _display_and_grab(cam: Any, slm: Any, phase_rad: np.ndarray,
                      settle_s: float) -> tuple[np.ndarray, np.ndarray]:
    """替换旧采集器的局部适配：整盘 gray993 直接用，不做 1023 弧度编码。"""
    key = legacy._sha256_array(np.asarray(phase_rad, dtype=np.float64))
    gray = _GRAY_BY_PHASE_SHA.get(key)
    if gray is None:
        gray = _gray993(phase_rad)
    gray = np.ascontiguousarray(gray, dtype=np.uint16)
    if gray.ndim != 2 or int(gray.max()) > TWO_PI_GRAY:
        raise RuntimeError(f"灰度盘非法: shape={gray.shape} max={int(gray.max())}")
    slm.display_data(gray)
    time.sleep(float(settle_s))
    return legacy._read_frame(cam), gray


def _run_exposure_stage(cam: Any, slm: Any, rec: legacy.Recorder,
                        args: SimpleNamespace
                        ) -> tuple[float, np.ndarray, dict[str, Any], np.ndarray]:
    """执行旧曝光搜索，并把每次尝试的整帧与灰度落盘。

    只局部替换 ``legacy._display_and_grab``；搜索步长/门限/最大次数仍由旧函数
    决定，本包装层不改变收敛行为。
    """
    original = legacy._display_and_grab
    full_scale = float(2 ** int(args.bit_depth) - 1)
    counter = {"n": 0}
    last: dict[str, np.ndarray] = {}

    def logged(c: Any, s: Any, phase_rad: np.ndarray, settle_s: float
               ) -> tuple[np.ndarray, np.ndarray]:
        counter["n"] += 1
        frame, gray = _display_and_grab(c, s, phase_rad, settle_s)
        exposure_readback = float(c.get_exposure_time_ms())
        label = f"exposure_attempt_{counter['n']:02d}"
        rec.save_frame(
            frame, rel_path=f"exposure/attempt_{counter['n']:02d}_flat.npy",
            label=label, role="zero",
            extra={"attempt": counter["n"], "exposure_ms": exposure_readback,
                   "peak": int(frame.max()),
                   "saturation_px": int((np.asarray(frame) >= full_scale).sum())})
        rec.save_phase(gray, f"phases/exposure/attempt_{counter['n']:02d}_gray.npy",
                       label, phase_rad)
        rec.flush()
        last["gray"] = np.asarray(gray).copy()
        return frame, gray

    legacy._display_and_grab = logged
    try:
        exposure, flat, diag = legacy._determine_exposure_window(
            cam, slm, args, float(args.settle_s))
    finally:
        legacy._display_and_grab = original
    if "gray" not in last:
        raise legacy.CaptureHardStop("曝光搜索没有产生任何帧")
    return exposure, flat, diag, last["gray"]


# --------------------------------------------------------------------------- #
# 仓库根 bench.lock：原子创建 + token 所有权
# --------------------------------------------------------------------------- #
@dataclass
class RepoBenchLock:
    path: Path
    token: str

    @classmethod
    def acquire(cls, path: Path, *, wait_s: float, poll_s: float = 5.0,
                note: str = "") -> "RepoBenchLock | None":
        deadline = time.monotonic() + max(0.0, float(wait_s))
        while True:
            token = uuid.uuid4().hex
            payload = json.dumps({
                "token": token,
                "pid": os.getpid(),
                "script": str(SELF_PATH),
                "acquired_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "note": note,
            }, ensure_ascii=False).encode("utf-8")
            try:
                fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            except FileExistsError:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    logger.error("[lock] 等待 {:.0f}s 仍未取得 {}；不删除他人锁", wait_s, path)
                    return None
                logger.info("[lock] {} 被占（{}），{:.0f}s 后重试；剩余 {:.0f}s",
                            path, _describe_lock(path), min(poll_s, remaining), remaining)
                time.sleep(min(poll_s, remaining))
                continue
            with os.fdopen(fd, "wb") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            logger.info("[lock] 原子创建 {}，token={}", path, token)
            return cls(path=path, token=token)

    def release(self) -> bool:
        """只删除 token 属于自己的锁；返回是否真的删除。"""
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            logger.error("[lock] 无法读取 {}，保留文件不删", self.path)
            return False
        if data.get("token") != self.token:
            logger.error("[lock] {} 的 token 已易主，拒绝释放", self.path)
            return False
        try:
            self.path.unlink()
        except OSError:
            logger.exception("[lock] 删除 {} 失败", self.path)
            return False
        logger.info("[lock] 已释放自己的锁 token={}", self.token)
        return True


def _describe_lock(path: Path) -> str:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "内容不可读"
    return f"pid={data.get('pid')} script={data.get('script')}"


def _camera_occupiers() -> list[Any]:
    """检查占用相机的其它 Python 采集进程；MCP 服务不算采集。"""
    from ao_shaping.tools.kernels.device_mutex import (
        query_windows_python_processes,
        select_device_using_processes,
    )

    processes = query_windows_python_processes()
    hits = select_device_using_processes(
        processes, keywords=CAMERA_OCCUPIER_KEYWORDS, own_paths=())
    return [p for p in hits
            if not any(marker in p.cmdline.lower() for marker in MCP_MARKERS)]


def _wait_for_camera_idle(deadline: float, poll_s: float = 5.0) -> list[Any]:
    """在 deadline 前只等待相机采集进程退出；超时返回最后一次命中。

    不触碰任何锁文件：占用者还在时由调用方先等，空了才去原子创建 repo 锁。
    """
    while True:
        hits = _camera_occupiers()
        if not hits:
            return []
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return hits
        logger.info("[camera] {} 个 Python 进程占用相机，等待 {:.0f}s 后复查（剩余 {:.0f}s）",
                    len(hits), min(poll_s, remaining), remaining)
        for proc in hits:
            logger.info("  pid={} ppid={} {}", proc.pid, proc.ppid, proc.cmdline)
        time.sleep(min(poll_s, remaining))


# --------------------------------------------------------------------------- #
# 设备打开：一次即判，-10002 不重试
# --------------------------------------------------------------------------- #
def _open_once(device: Any, label: str) -> None:
    try:
        device.open()
    except Exception as exc:  # 需要识别 -10002 并原样停手
        text = f"{type(exc).__name__}: {exc}"
        if _looks_absent(text):
            raise DeviceAbsentHardStop(
                f"{label} -10002/未找到USB设备，只判一次不重试: {text}") from exc
        raise


def _looks_absent(text: str) -> bool:
    return "-10002" in text or "未找到USB设备" in text


# --------------------------------------------------------------------------- #
# 已打开句柄上的只读身份核对（不新增 open / 不重新枚举）
# --------------------------------------------------------------------------- #
def _camera_ip_from_open_handle(cam: Any) -> tuple[str | None, str | None]:
    """从已打开相机缓存的 DeviceManager 设备列表读 IP。

    ``get_device_info()`` 只返回 ``update_device_list()`` 的缓存，不触发 SDK 枚举，
    更不打开设备；没有该缓存（如 REPEAT_OPENED 重试分支新建了 DeviceManager）
    时返回 ``(None, 原因)``，绝不为了 IP 重跑一次枚举。
    """
    manager = getattr(cam, "_device_manager", None)
    if manager is None:
        return None, "相机没有缓存的 DeviceManager，无可读 IP metadata"
    getter = getattr(manager, "get_device_info", None)
    if getter is None:
        return None, "DeviceManager 无 get_device_info，无可读 IP metadata"
    try:
        infos = getter()
    except Exception as exc:  # 只读 metadata 失败不能中断身份记录
        return None, f"get_device_info 失败: {type(exc).__name__}: {exc}"
    if not infos:
        return None, "DeviceManager 缓存列表为空（未在本进程内枚举过）"
    serial = getattr(cam, "serial_number", None)
    for info in infos:
        if serial is not None and str(info.get("sn")) == str(serial):
            ip = info.get("ip")
            return (str(ip) if ip else None,
                    None if ip else "SDK 缓存条目的 ip 字段为空")
    return None, f"缓存列表中没有 sn={serial!r} 的条目"


def _verify_device_identity(cam: Any, slm: Any, ns: argparse.Namespace,
                            wavelength_info: Any = None) -> dict[str, Any]:
    """在已打开的两个 handle 上只读核对硬约束，缺字段记 null + 原因。

    只读来源：
    * 相机: ``serial_number`` / ``model_name`` / ``bit_depth`` (PixelFormat 回读) /
      ``get_window()`` (Width/Height/OffsetX/OffsetY 回读) / DeviceManager 缓存 IP；
    * SLM: ``require_drive_board()`` 已缓存的 ``drive_board_status()``。

    不调用 ``get_serial_number()`` 等会再做一次板 ID 读取的接口；不新增 open。
    """
    unavailable: dict[str, str] = {}

    cam_serial = getattr(cam, "serial_number", None)
    cam_model = getattr(cam, "model_name", None)
    cam_bit_depth = getattr(cam, "bit_depth", None)
    if cam_bit_depth is None:
        unavailable["camera.bit_depth"] = "设备未回读 PixelFormat，位深未知"

    window: dict[str, Any] | None = None
    try:
        (width, height), centre = cam.get_window()
        window = {
            "width_px": int(width),
            "height_px": int(height),
            "centre_px": [float(centre[0]), float(centre[1])],
            "source": "device Width/Height/OffsetX/OffsetY readback",
        }
    except Exception as exc:  # 只读 ROI 回读失败不静默冒充全幅
        unavailable["camera.window"] = f"get_window 不可用: {type(exc).__name__}: {exc}"

    ip, ip_reason = _camera_ip_from_open_handle(cam)
    if ip is None and ip_reason:
        unavailable["camera.ip"] = ip_reason

    status = None
    try:
        status = slm.drive_board_status()
    except Exception as exc:
        unavailable["slm.drive_board_status"] = f"{type(exc).__name__}: {exc}"
    drive_board_id = getattr(status, "drive_board_id", None) if status is not None else None
    if drive_board_id is None:
        unavailable.setdefault(
            "slm.drive_board_id",
            "未记录 canonical 驱动板 ID（require_drive_board 未给出）")

    checks: dict[str, bool | None] = {
        "camera.cam_type": str(ns.cam_type) == EXPECTED_CAM_TYPE,
        "camera.cam_id": int(ns.cam_id) == EXPECTED_CAM_ID,
        "camera.ip": (ip == EXPECTED_CAM_IP) if ip is not None else None,
        "camera.bit_depth": (int(cam_bit_depth) == EXPECTED_CAM_BIT_DEPTH
                             if cam_bit_depth is not None else None),
        "camera.full_shape": (
            [window["width_px"], window["height_px"]] == list(EXPECTED_CAM_FULL_SHAPE_WH)
            if window is not None else None),
        "slm.number": int(ns.slm_number) == EXPECTED_SLM_NUMBER,
        "slm.wavelength_nm": int(ns.slm_wavelength) == EXPECTED_SLM_WAVELENGTH_NM,
        "slm.drive_board_id": (drive_board_id == EXPECTED_SLM_DRIVE_BOARD
                               if drive_board_id is not None else None),
    }
    mismatches = sorted(name for name, ok in checks.items() if ok is False)

    return {
        "checked_on_open_handle": True,
        "extra_probe_open": False,
        "expected": {
            "cam_type": EXPECTED_CAM_TYPE,
            "cam_id": EXPECTED_CAM_ID,
            "ip": EXPECTED_CAM_IP,
            "bit_depth": EXPECTED_CAM_BIT_DEPTH,
            "full_shape_wh": list(EXPECTED_CAM_FULL_SHAPE_WH),
            "slm_number": EXPECTED_SLM_NUMBER,
            "slm_wavelength_nm": EXPECTED_SLM_WAVELENGTH_NM,
            "slm_drive_board_id": EXPECTED_SLM_DRIVE_BOARD,
        },
        "actual": {
            "camera": {
                "cam_type": str(ns.cam_type),
                "cam_id": int(ns.cam_id),
                "serial_number": cam_serial,
                "model_name": cam_model,
                "bit_depth": cam_bit_depth,
                "window": window,
                "ip": ip,
            },
            "slm": {
                "slm_number": int(ns.slm_number),
                "wavelength_nm": int(ns.slm_wavelength),
                "wavelength_info": list(wavelength_info) if wavelength_info else None,
                "drive_board_id": drive_board_id,
                "option_board_id": getattr(status, "option_board_id", None),
                "serial_source": getattr(status, "source", None),
                "drive_board_ok": None if status is None else bool(getattr(status, "ok", False)),
                "detail": getattr(status, "detail", None),
            },
        },
        "checks": checks,
        "mismatches": mismatches,
        "unavailable": unavailable,
        "pass": not mismatches,
    }


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _close_device_state(device: Any | None, label: str, opened: bool,
                        errors: list[str]) -> dict[str, Any]:
    """按**真实 opened 标志**关闭设备；任何失败只记录，不抛出。"""
    record: dict[str, Any] = {
        "label": label,
        "constructed": device is not None,
        "opened": bool(opened),
        "attempted": False,
        "closed": False,
        "at_utc": None,
        "error": None,
        "skipped_reason": None,
    }
    if device is None:
        record["skipped_reason"] = "对象未构造"
        return record
    if not opened:
        record["skipped_reason"] = "未成功打开，无需关闭"
        return record
    record["attempted"] = True
    try:
        device.close()
        record["closed"] = True
    except Exception as exc:  # 关闭失败要落盘，且不得覆盖主错误
        record["error"] = f"{type(exc).__name__}: {exc}"
        errors.append(f"{label}: {exc!r}")
        logger.exception("[release] 关闭 {} 失败（继续收尾）", label)
    finally:
        record["at_utc"] = _utc_now()
    return record


def _shutdown_sequence(cam: Any | None, slm: Any | None, *,
                       cam_opened: bool, slm_opened: bool,
                       slm_reset_enabled: bool,
                       panel_shape: tuple[int, int],
                       lock: Any | None,
                       close_errors: list[str]) -> dict[str, Any]:
    """收尾顺序: SLM gray0 复位 → SLM close → 相机 close → repo 锁释放。

    gray0 只对**成功打开且驱动板可用**的 SLM 执行，把面板恢复成全零 uint16。
    每一步失败都只记进 ``close_errors`` 与返回记录，绝不抛出覆盖主错误。
    """
    sequence: list[str] = []
    flat: dict[str, Any] = {
        "attempted": False,
        "ok": None,
        "value": 0,
        "dtype": "uint16",
        "shape": [int(panel_shape[0]), int(panel_shape[1])],
        "started_at_utc": None,
        "finished_at_utc": None,
        "error": None,
        "skipped_reason": None,
    }
    if slm is None or not slm_opened:
        flat["skipped_reason"] = "SLM 未成功打开，跳过 gray0 复位"
    elif not slm_reset_enabled:
        flat["skipped_reason"] = "SLM 驱动板不可用，跳过 gray0 复位"
    else:
        flat["attempted"] = True
        flat["started_at_utc"] = _utc_now()
        try:
            zeros = np.zeros((int(panel_shape[0]), int(panel_shape[1])),
                             dtype=np.uint16)
            slm.display_data(zeros)
            flat["ok"] = True
        except Exception as exc:  # 复位失败不能阻止关闭与放锁
            flat["ok"] = False
            flat["error"] = f"{type(exc).__name__}: {exc}"
            close_errors.append(f"SLM gray0: {exc!r}")
            logger.exception("[release] SLM gray0 复位失败（继续关闭）")
        finally:
            flat["finished_at_utc"] = _utc_now()
    sequence.append("slm_flat_gray0")

    slm_state = _close_device_state(slm, "SLM", slm_opened, close_errors)
    sequence.append("slm_close")
    cam_state = _close_device_state(cam, "相机", cam_opened, close_errors)
    sequence.append("camera_close")

    lock_release: dict[str, Any] = {
        "attempted": lock is not None,
        "released": False,
        "at_utc": None,
        "error": None,
    }
    if lock is not None:
        try:
            lock_release["released"] = bool(lock.release())
        except Exception as exc:  # 放锁失败同样只记录
            lock_release["error"] = f"{type(exc).__name__}: {exc}"
            close_errors.append(f"bench.lock: {exc!r}")
            logger.exception("[release] 释放 bench.lock 失败")
        finally:
            if lock_release["released"]:
                lock_release["at_utc"] = _utc_now()
    sequence.append("lock_release")

    return {
        "sequence": sequence,
        "slm_flat_gray0": flat,
        "devices": {"slm": slm_state, "camera": cam_state},
        "lock_release": lock_release,
        "closed_normally": not close_errors,
        "close_errors": list(close_errors),
    }


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def _live_command(ns: argparse.Namespace, args: SimpleNamespace) -> str:
    argv = [
        sys.executable, str(SELF_PATH),
        "--plates-dir", str(Path(ns.plates_dir).resolve()),
        "--out-dir", str(args.out_dir.resolve()),
        "--wait-until-idle", f"{float(ns.wait_until_idle):g}",
        "--post-acquire-delay-s", f"{float(ns.post_acquire_delay_s):g}",
    ]
    return subprocess.list2cmdline(argv)


def _dry_run(plate_set: PlateSet, ns: argparse.Namespace, args: SimpleNamespace) -> int:
    logger.info("[dry-run] 面板 {}，目标 {}，零级中心 {} r={}",
                plate_set.panel_shape,
                plate_set.geometry["target_centre_xy"],
                plate_set.geometry["zero_order_centre_xy"],
                plate_set.geometry["zero_order_radius_px"])
    for name in sorted(plate_set.records):
        rec = plate_set.records[name]
        logger.info("[verify] {:<32} shape={} dtype={} sha256={}", name,
                    tuple(rec["shape"]), rec["dtype"], rec["sha256"][:16])
    for shape in TARGET_SHAPES:
        logger.info("[verify] {} target={} seed={}", shape,
                    plate_set.targets[shape].shape,
                    plate_set.records[f"{shape}_seed.npz"]["shape"])
    logger.info("[identity] 期望（默认参数）: cam_type={} cam_id={} ip={} bit_depth={} "
                "full_shape_wh={} | slm #{} wavelength={}nm drive_board={}",
                EXPECTED_CAM_TYPE, EXPECTED_CAM_ID, EXPECTED_CAM_IP,
                EXPECTED_CAM_BIT_DEPTH, list(EXPECTED_CAM_FULL_SHAPE_WH),
                EXPECTED_SLM_NUMBER, EXPECTED_SLM_WAVELENGTH_NM,
                EXPECTED_SLM_DRIVE_BOARD)
    logger.info("[identity] 上机时只在已打开句柄内只读核对，不新增探针 open；"
                "IP/驱动板 ID 等不可取得则记 null + 原因")
    logger.info("[plan] 探针 3 帧 + 曝光/冻结 1 帧 + 每形状 3 帧 = 10 帧；"
                "曝光门 {}–{} 峰值、饱和=0、最多 {} 次；漂移限 {} px",
                legacy.EXPOSURE_PEAK_MIN, legacy.EXPOSURE_PEAK_MAX,
                legacy.EXPOSURE_MAX_ATTEMPTS, legacy.DRIFT_MAX_PX)
    logger.info("[dry-run] 未开硬件、未取锁、未写输出。上机命令：")
    logger.info("[command] {}", _live_command(ns, args))
    return 0


def _run_live(plate_set: PlateSet, ns: argparse.Namespace, args: SimpleNamespace) -> int:
    out_dir = Path(args.out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        logger.error("[out] {} 非空，拒绝覆盖已有采集", out_dir)
        return 3
    out_dir.mkdir(parents=True, exist_ok=True)

    deadline = time.monotonic() + max(0.0, float(ns.wait_until_idle))
    hits = _wait_for_camera_idle(deadline)
    if hits:
        logger.error("[camera] 等待 {:.0f}s 后仍有 {} 个占用相机的 Python 进程，停手：",
                     float(ns.wait_until_idle), len(hits))
        for proc in hits:
            logger.error("  pid={} ppid={} {}", proc.pid, proc.ppid, proc.cmdline)
        return 3

    lock = None
    try:
        lock = RepoBenchLock.acquire(
            REPO_BENCH_LOCK, wait_s=max(0.0, deadline - time.monotonic()),
            note="target_phase_tool_capture_20261211")
    except OSError as exc:
        logger.error("[lock] 创建 {} 失败: {}", REPO_BENCH_LOCK, exc)
        return 3
    if lock is None:
        return 3

    cam = slm = None
    #: 构造 != 打开：只有 open() 成功才置真；gray0 复位另需驱动板可用。
    cam_opened = False
    slm_opened = False
    slm_usable = False
    rec: legacy.Recorder | None = None
    manifest: dict[str, Any] = {}
    close_errors: list[str] = []
    try:
        if float(ns.post_acquire_delay_s) > 0:
            logger.info("[lock] 持锁空等 {:.1f}s（SLM 两次开关间隔 >200s）",
                        float(ns.post_acquire_delay_s))
            time.sleep(float(ns.post_acquire_delay_s))
        hits = _camera_occupiers()
        if hits:
            raise CameraBusyStop(
                f"持锁 {float(ns.post_acquire_delay_s):.0f}s 后仍有 {len(hits)} 个"
                f" Python 进程占用相机")
        baseline = legacy._repo_lock_state()
        manifest = {
            "task": "target_phase_tool_capture_20261211",
            "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "git_head": legacy._git_head(),
            "mode": "live",
            "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(ns).items()},
            "device": {"slm_number": ns.slm_number, "cam_type": ns.cam_type,
                       "cam_id": ns.cam_id, "bit_depth": ns.bit_depth,
                       "panel_shape": list(plate_set.panel_shape)},
            "plates_dir": str(Path(ns.plates_dir).resolve()),
            "plates_manifest_sha256": plate_set.manifest_sha256,
            "plates_manifest": plate_set.manifest,
            "plates": plate_set.records,
            "gray_display": {
                "encoding": plate_set.manifest["gray_encoding"],
                "path": "display_data(gray993) direct; no 1023 radian re-encoding",
            },
            "geometry_preflight": plate_set.geometry,
            "frozen_criteria": {
                "ee_roi": "↑ 为好（分母为采集前冻结的全帧总能量）",
                "cv": "↓ 为好（核心区变异系数）",
                "target_pearson": "↑ 为好（与目标形状 Pearson）",
                "verdict": "三指标联合同向才算赢",
            },
            "concurrency": {
                "repo_root_bench_lock_baseline": baseline,
                "lock_token": lock.token,
                "wait_until_idle_s": float(ns.wait_until_idle),
                "post_acquire_delay_s": float(ns.post_acquire_delay_s),
            },
            "frames": [], "exposure": {}, "probe": None,
            "frozen_denominators": None, "plan_results": None,
            "capture_complete": False,
        }
        rec = legacy.Recorder(out_dir, manifest)
        legacy._display_and_grab = _display_and_grab

        from ao_shaping.drivers.ccd.common import create_camera
        from ao_shaping.drivers.slm.santec import Santec

        cam = create_camera(ns.cam_type, ns.cam_id,
                            exposure_time_ms=args.exposure_probe,
                            bit_depth=args.bit_depth)
        _open_once(cam, "相机")
        cam_opened = True
        slm = Santec(slm_number=ns.slm_number, wavelength=ns.slm_wavelength,
                     video_mode=0)
        _open_once(slm, "SLM")
        slm_opened = True
        slm.require_drive_board()
        slm_usable = True
        wavelength_info = list(slm.get_wavelength_info())
        manifest["device"]["wavelength_info"] = wavelength_info
        logger.info("[device] 相机与 SLM 已打开（一次 open）")

        identity = _verify_device_identity(cam, slm, ns, wavelength_info)
        manifest["device"]["identity"] = identity
        cam_actual = identity["actual"]["camera"]
        slm_actual = identity["actual"]["slm"]
        logger.info(
            "[identity] camera type={} id={} sn={} ip={} bit={} window={}x{} | "
            "slm #{} drive_board={} source={} | mismatches={} unavailable={}",
            cam_actual["cam_type"], cam_actual["cam_id"], cam_actual["serial_number"],
            cam_actual["ip"], cam_actual["bit_depth"],
            None if cam_actual["window"] is None else cam_actual["window"]["width_px"],
            None if cam_actual["window"] is None else cam_actual["window"]["height_px"],
            slm_actual["slm_number"], slm_actual["drive_board_id"],
            slm_actual["serial_source"], identity["mismatches"],
            sorted(identity["unavailable"]))
        if not identity["pass"]:
            raise DeviceIdentityError(
                "已打开句柄身份核对不符（未新增 open）: "
                + ", ".join(identity["mismatches"]))

        probe = legacy._stage_probe(cam, slm, rec, args)
        manifest["probe"] = probe
        rec.flush()
        logger.info("[probe] pass={} centroid_delta={:.2f}px peak_ratio={:.3f}",
                    probe["pass"], probe["centroid_delta_px"], probe["peak_ratio"])
        if not probe["pass"]:
            raise legacy.CaptureHardStop("探针两帧远场无可测差异 → 停手")

        exposure, flat_frame, exposure_diag, final_gray = _run_exposure_stage(
            cam, slm, rec, args)
        manifest["exposure_window"] = exposure_diag
        manifest["exposure_ms"] = exposure
        rec.save_frame(flat_frame, rel_path="flat/exposure_flat.npy",
                       label="flat_exposure", role="zero",
                       extra={"exposure_ms": exposure,
                              "peak": int(flat_frame.max()),
                              "converged_attempt": exposure_diag.get("converged_attempt")})
        rec.save_phase(final_gray, "phases/flat/exposure_flat_gray.npy",
                       "flat_exposure",
                       np.zeros((args.panel_h, args.panel_w), dtype=np.float64))
        frozen = legacy._freeze_denominators(
            flat_frame, plate_set.camera_xy, legacy._measure_spot(flat_frame), args)
        manifest["frozen_denominators"] = frozen
        rec.flush()

        plan_results = legacy._capture_plan(
            cam, slm, rec, args, plate_set.camera_xy, frozen,
            plate_set.plates, exposure_ms=exposure)
        manifest["plan_results"] = plan_results
        wins: dict[str, bool] = {}
        for shape in TARGET_SHAPES:
            d = plan_results[shape]["delta_inversion_vs_transfer"]
            wins[shape] = bool(d["d_ee_roi"] > 0 and d["d_cv"] < 0
                               and d["d_target_pearson"] > 0)
        manifest["verdicts"] = {
            shape: {"inversion_wins": wins[shape],
                    **plan_results[shape]["delta_inversion_vs_transfer"],
                    "criteria": "EE_ROI↑ AND core CV↓ AND target Pearson↑"}
            for shape in TARGET_SHAPES
        }
        manifest["capture_complete"] = True
        rec.flush()
        logger.info("[done] 采集完成，输出 {}", out_dir)
        return 0
    except DeviceAbsentHardStop as exc:
        manifest["stop_reason"] = str(exc)
        logger.error("[device] {}", exc)
        if rec is not None:
            rec.flush()
        return 4
    except CameraBusyStop as exc:
        manifest["stop_reason"] = str(exc)
        logger.error("[camera] {}", exc)
        if rec is not None:
            rec.flush()
        return 3
    except DeviceIdentityError as exc:
        manifest["stop_reason"] = str(exc)
        logger.error("[identity] {}", exc)
        if rec is not None:
            rec.flush()
        return 5
    except (legacy.SentinelError, legacy.CaptureHardStop) as exc:
        manifest["stop_reason"] = str(exc)
        logger.error("[gate] {}", exc)
        if rec is not None:
            rec.flush()
        return 2
    except Exception as exc:  # 落盘后按失败退出
        manifest["stop_reason"] = repr(exc)
        if _looks_absent(f"{type(exc).__name__}: {exc}"):
            logger.error("[device] -10002/未找到USB设备，只判一次不重试: {!r}", exc)
            if rec is not None:
                try:
                    rec.flush()
                except Exception:
                    logger.exception("[fail] 写 manifest 失败")
            return 4
        logger.exception("[fail] 采集异常")
        if rec is not None:
            try:
                rec.flush()
            except Exception:
                logger.exception("[fail] 写 manifest 失败")
        return 1
    finally:
        # 顺序固定: gray0 -> SLM close -> 相机 close -> repo 锁释放。
        shutdown = _shutdown_sequence(
            cam, slm,
            cam_opened=cam_opened, slm_opened=slm_opened,
            slm_reset_enabled=slm_usable,
            panel_shape=(args.panel_h, args.panel_w),
            lock=lock, close_errors=close_errors)
        released_at = shutdown["lock_release"]["at_utc"] or _utc_now()
        release_record = {
            "released_at_utc": released_at,
            "release_sequence": ("SLM gray0 -> SLM close -> camera close -> "
                                 "bench.lock release"),
            "shutdown": shutdown,
            "devices": {
                "slm": {"number": int(ns.slm_number),
                        "wavelength_nm": int(ns.slm_wavelength),
                        **shutdown["devices"]["slm"]},
                "camera": {"type": ns.cam_type, "cam_id": int(ns.cam_id),
                           **shutdown["devices"]["camera"]},
            },
            "closed_normally": shutdown["closed_normally"],
            "close_errors": close_errors,
            "lock_path": str(REPO_BENCH_LOCK),
            "lock_token": lock.token if lock is not None else None,
            "lock_released": shutdown["lock_release"]["released"],
            "lock_released_at_utc": shutdown["lock_release"]["at_utc"],
            "capture_complete": bool(manifest.get("capture_complete", False)),
            "stop_reason": manifest.get("stop_reason"),
            "identity": {
                "checked_on_open_handle": True,
                "extra_probe_open": False,
                "pass": (manifest.get("device", {}).get("identity") or {}).get("pass"),
                "mismatches": (manifest.get("device", {}).get("identity") or {}).get("mismatches"),
                "unavailable": (manifest.get("device", {}).get("identity") or {}).get("unavailable"),
            },
        }
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "device_release.json").write_text(
                json.dumps(release_record, ensure_ascii=False, indent=2),
                encoding="utf-8")
        except OSError:
            logger.exception("[release] 写释放记录失败")
        logger.info("[release] at={} gray0={} slm_closed={} camera_closed={} "
                    "lock_released={} capture_complete={}", released_at,
                    shutdown["slm_flat_gray0"]["ok"],
                    shutdown["devices"]["slm"]["closed"],
                    shutdown["devices"]["camera"]["closed"],
                    shutdown["lock_release"]["released"],
                    release_record["capture_complete"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="回放 target_phase_predict_20261211 的 gray993 相位盘并采集")
    parser.add_argument("--plates-dir", type=Path, required=True,
                        help="生成工具输出目录（含 manifest.json 与相位/灰度盘）")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help=f"采集输出目录（默认 {DEFAULT_OUT}）")
    parser.add_argument("--cam-type", default="daheng")
    parser.add_argument("--cam-id", type=int, default=0)
    parser.add_argument("--bit-depth", type=int, default=12)
    parser.add_argument("--slm-number", type=int, default=1)
    parser.add_argument("--slm-wavelength", type=int, default=1064)
    parser.add_argument("--settle-s", type=float, default=0.5)
    parser.add_argument("--exposure-dark", type=float, default=0.02)
    parser.add_argument("--exposure-probe", type=float, default=0.15)
    parser.add_argument("--exposure-a", type=float, default=0.2,
                        help="曝光窗口初始值；收敛门仍为 2000–3600 峰值、饱和 0")
    parser.add_argument("--core-radius", type=float, default=120.0)
    parser.add_argument("--probe-amplitude", type=float, default=1.0)
    parser.add_argument("--probe-radius", type=int, default=240)
    parser.add_argument("--wait-until-idle", type=float, default=900.0,
                        help="等待仓库根 bench.lock 的最长秒数")
    parser.add_argument("--post-acquire-delay-s", type=float, default=210.0,
                        help="拿到锁后持锁空等秒数（SLM 背对背 open 保护）")
    parser.add_argument("--dry-run", action="store_true",
                        help="离线校验相位盘/灰度/哈希并打印上机命令，不开硬件")
    ns = parser.parse_args(argv)

    logger.remove()
    logger.add(sys.stderr, level="INFO",
               format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {message}")

    try:
        plate_set = load_plates(Path(ns.plates_dir))
    except (PlateValidationError, OSError, ValueError) as exc:
        logger.error("[plates] {}", exc)
        return 1
    args = build_args(plate_set, ns)
    if ns.out_dir is None:
        args.out_dir = DEFAULT_OUT
    _preload_gray_lookup(plate_set)

    if ns.dry_run:
        return _dry_run(plate_set, ns, args)
    return _run_live(plate_set, ns, args)


if __name__ == "__main__":
    raise SystemExit(main())
