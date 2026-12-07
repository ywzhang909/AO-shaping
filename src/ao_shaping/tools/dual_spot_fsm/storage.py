"""存储：与 storage.cpp 完全一致的文本格式（无 Qt 版本）。

基准目录默认是当前工作目录（可用环境变量 ``DUAL_SPOT_FSM_DATA_DIR``
覆盖），在其中自动创建 ``UPC`` 与 ``Savedata``。

文件格式：

- ``UPC/DarkA.txt``、``UPC/DarkB.txt``：首行宽高，随后逐像素灰度值
- ``UPC/Centroid.txt``：首行宽高，随后两行 A/B 标定质心
- ``UPC/FSMPosition.txt``：快反标定位置 X、Y
- ``UPC/centroids.json``：按相机序列号保存的质心配置（JSON 对象，
  根节点以序列号为键，条目含 ``x`` / ``y`` / ``width`` / ``height``）
- ``UPC/axis_mapping.json``：A/B 相机各自的坐标方向（``swap_xy`` /
  ``flip_x`` / ``flip_y``）；文件缺失视为恒等映射，损坏时告警且回退恒等
- ``Savedata/Position_*.txt``：首行 ``group ax ay bx by dx dy valid``，
  随后逐帧追加位置行

单相机模式：``Centroid.txt`` 的 B 行直接写 A 的值（读回时两个质心相同），
``DarkB.txt`` 变为可选；调用时传 ``single_camera=True`` 即启用该语义。
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from loguru import logger

from ao_shaping.tools.dual_spot_fsm.axis_mapping import (
    IDENTITY_MAPPING,
    AxisMapping,
)
from ao_shaping.tools.dual_spot_fsm.types import POSITION_LIMIT, Point

POSITION_HEADER = "group ax ay bx by dx dy valid\n"


@dataclass
class CentroidRecord:
    """按相机序列号保存的质心记录。

    Attributes:
        centroid: 质心坐标（像素）。
        size: 质心对应的开窗尺寸（宽、高，像素）。
        time: 记录时刻（ISO 字符串，可为空）。仅用于会话内展示，
            **不写入** ``centroids.json``。
    """

    centroid: tuple[float, float]
    size: tuple[int, int]
    time: str = ""


def _default_base_dir() -> Path:
    """默认数据目录：环境变量优先，否则用当前工作目录。"""
    env = os.environ.get("DUAL_SPOT_FSM_DATA_DIR")
    if env:
        logger.debug("数据目录取自环境变量 DUAL_SPOT_FSM_DATA_DIR={}", env)
        return Path(env)
    base = Path.cwd()
    logger.debug("数据目录回退到当前工作目录 {}", base)
    return base


def _centroid_record_from_entry(
    serial: str, entry: object
) -> CentroidRecord | None:
    """把 ``centroids.json`` 的一条条目解析成 :class:`CentroidRecord`。

    字段缺失、类型不符、质心越界或非有限时返回 ``None``（调用方负责告警并
    跳过该条目）。

    Args:
        serial: 相机序列号（仅用于日志上下文）。
        entry: JSON 条目（期望是含 ``x``/``y``/``width``/``height`` 的对象）。

    Returns:
        解析出的记录；数据非法时为 ``None``。
    """
    if not isinstance(entry, dict):
        return None
    values: dict[str, object] = entry
    raw_x = values.get("x")
    raw_y = values.get("y")
    raw_width = values.get("width")
    raw_height = values.get("height")
    if isinstance(raw_x, bool) or isinstance(raw_y, bool):
        return None
    if isinstance(raw_width, bool) or isinstance(raw_height, bool):
        return None
    if not isinstance(raw_x, (int, float)) or not isinstance(raw_y, (int, float)):
        return None
    if not isinstance(raw_width, (int, float)) or not isinstance(raw_height, (int, float)):
        return None

    x = float(raw_x)
    y = float(raw_y)
    width = int(raw_width)
    height = int(raw_height)
    if not (math.isfinite(x) and math.isfinite(y)) or width < 0 or height < 0:
        return None
    if x < 0 or y < 0 or (width > 0 and x >= width) or (height > 0 and y >= height):
        return None
    raw_time = values.get("time")
    time_text = raw_time if isinstance(raw_time, str) else ""
    return CentroidRecord(centroid=(x, y), size=(width, height), time=time_text)


def _axis_mapping_payload(mapping: AxisMapping) -> dict[str, bool]:
    """把一份坐标方向配置转成 JSON 条目。"""
    return {
        "swap_xy": bool(mapping.swap_xy),
        "flip_x": bool(mapping.flip_x),
        "flip_y": bool(mapping.flip_y),
    }


def _axis_mapping_from_entry(entry: object) -> AxisMapping | None:
    """解析单侧坐标方向条目；字段缺失按 ``False``，类型错误则拒绝。"""
    if not isinstance(entry, dict):
        return None
    values: dict[str, object] = entry
    flags: dict[str, bool] = {}
    for key in ("swap_xy", "flip_x", "flip_y"):
        value = values.get(key, False)
        if not isinstance(value, bool):
            return None
        flags[key] = value
    return AxisMapping(
        swap_xy=flags["swap_xy"],
        flip_x=flags["flip_x"],
        flip_y=flags["flip_y"],
    )


class Storage:
    """对应 storage.h 的 Storage 命名空间（普通 Python 类，无 Qt 依赖）。"""

    def __init__(self, base: str | Path | None = None) -> None:
        self.base = Path(base) if base is not None else _default_base_dir()
        logger.debug("Storage 初始化：base={}", self.base)

    # ---- 路径 ---------------------------------------------------------
    def _folder(self, name: str) -> Path:
        path = self.base / name
        path.mkdir(parents=True, exist_ok=True)
        logger.debug("确保目录存在：{}", path)
        return path

    def upc_path(self, name: str) -> Path:
        """返回 ``UPC/`` 下的文件路径（目录不存在时创建）。"""
        return self._folder("UPC") / name

    def save_data_path(self, name: str) -> Path:
        """返回 ``Savedata/`` 下的文件路径（目录不存在时创建）。"""
        return self._folder("Savedata") / name

    # ---- 图像 ---------------------------------------------------------
    def save_image(self, path: str | Path, image: np.ndarray | None) -> bool:
        """以 ``宽 高\\n`` 加 ``%d`` 像素值写出 uint8 单通道图（原子替换）。"""
        if image is None or image.dtype != np.uint8 or image.ndim != 2:
            logger.debug(
                "跳过保存图像（输入不符合 uint8 单通道）：path={} dtype={} ndim={}",
                path,
                None if image is None else image.dtype,
                None if image is None else image.ndim,
            )
            return False
        path = Path(path)
        tmp = path.with_name(path.name + ".tmp")
        logger.debug("写入图像 tmp={} 尺寸={}", tmp, (int(image.shape[1]), int(image.shape[0])))
        try:
            with open(tmp, "w", encoding="utf-8") as handle:
                handle.write(f"{image.shape[1]} {image.shape[0]}\n")
                np.savetxt(handle, image, fmt="%d", delimiter=" ")
            logger.debug("图像写入完成 tmp={} 数据行数={}", tmp, int(image.shape[0]))
            os.replace(tmp, path)
            logger.debug("图像原子替换完成 path={}", path)
            return True
        except OSError:
            logger.exception("保存图像失败 path={}", path)
            try:
                tmp.unlink(missing_ok=True)
            except OSError as cleanup_exc:
                logger.opt(exception=cleanup_exc).debug("清理临时文件失败 {}", tmp)
            return False

    def load_image(
        self, path: str | Path, expected: tuple[int, int]
    ) -> np.ndarray | None:
        """读取图像文件；令牌数、尺寸或像素范围不符时返回 ``None``。"""
        file_path = Path(path)
        try:
            tokens = file_path.read_text(encoding="utf-8").split()
        except OSError as exc:
            logger.opt(exception=exc).debug("读取图像失败（文件不可读，可恢复） path={}", file_path)
            return None
        if len(tokens) < 2:
            logger.debug("读取图像失败：令牌数不足 path={} 令牌数={}", file_path, len(tokens))
            return None
        try:
            width = int(tokens[0])
            height = int(tokens[1])
        except ValueError as exc:
            logger.opt(exception=exc).debug(
                "读取图像失败：宽高非整数 path={} w={!r} h={!r}",
                file_path,
                tokens[0],
                tokens[1],
            )
            return None
        if width <= 0 or height <= 0 or (width, height) != (
            int(expected[0]),
            int(expected[1]),
        ):
            logger.debug(
                "读取图像失败：尺寸不符 path={} 读到={}x{} 期望={}x{}",
                file_path,
                width,
                height,
                int(expected[0]),
                int(expected[1]),
            )
            return None
        values = tokens[2:]
        # 与 C++ 相同：多出的任何字节都视为文件无效。
        if len(values) != width * height:
            logger.debug(
                "读取图像失败：像素数不符 path={} 像素数={} 期望={} ({}x{})",
                file_path,
                len(values),
                width * height,
                width,
                height,
            )
            return None
        try:
            data = np.array([int(v) for v in values], dtype=np.int64)
        except ValueError as exc:
            logger.opt(exception=exc).debug("读取图像失败：像素值非整数 path={}", file_path)
            return None
        if np.any(data < 0) or np.any(data > 255):
            logger.debug(
                "读取图像失败：像素越界 path={} min={} max={}",
                file_path,
                int(data.min()),
                int(data.max()),
            )
            return None
        logger.debug("读取图像完成 path={} 尺寸={} 像素数={}", file_path, (width, height), data.size)
        return data.astype(np.uint8).reshape(height, width)

    def save_dark(
        self, a: np.ndarray, b: np.ndarray | None = None
    ) -> bool:
        """保存 A/B 暗场；``b`` 为 ``None`` 时只写 ``DarkA.txt``（单相机模式）。"""
        if b is None:
            logger.debug("保存暗场：单相机模式，仅写 DarkA.txt")
            return self.save_image(self.upc_path("DarkA.txt"), a)
        logger.debug("保存暗场：A/B 双通道")
        return self.save_image(self.upc_path("DarkA.txt"), a) and self.save_image(
            self.upc_path("DarkB.txt"), b
        )

    def load_dark(
        self, expected: tuple[int, int], single_camera: bool = False
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """读取 A/B 暗场。

        单相机模式下 ``DarkB.txt`` 可选：缺失时用 A 作为 B。
        """
        first = self.load_image(self.upc_path("DarkA.txt"), expected)
        if first is None:
            logger.debug("读取暗场失败：DarkA.txt 不可用，返回 None")
            return None
        second = self.load_image(self.upc_path("DarkB.txt"), expected)
        if second is None:
            if single_camera:
                logger.debug("读取暗场：单相机模式且 DarkB.txt 不可用，复用 DarkA")
                second = first
            else:
                logger.debug("读取暗场失败：双相机模式缺少 DarkB.txt，返回 None")
                return None
        logger.debug("读取暗场完成 尺寸={}", (int(expected[0]), int(expected[1])))
        return first, second

    # ---- 质心标定 -----------------------------------------------------
    @staticmethod
    def _number(value: float) -> str:
        # QTextStream::setRealNumberPrecision(12) -> 12 位有效数字
        return f"{float(value):.12g}"

    def save_centroid(
        self,
        a: Point,
        b: Point | None,
        size: tuple[int, int],
        single_camera: bool = False,
    ) -> bool:
        """保存 A/B 质心标定。

        单相机模式（``single_camera=True`` 或 ``b is None``）下 B 行写 A 的值。
        """
        if single_camera or b is None:
            logger.debug(
                "保存质心标定：单相机/缺 B，B 行写 A 值 single_camera={}", single_camera
            )
            b = a
        path = self.upc_path("Centroid.txt")
        tmp = path.with_name(path.name + ".tmp")
        logger.debug(
            "写入质心标定 tmp={} size={}x{} single_camera={}",
            tmp,
            int(size[0]),
            int(size[1]),
            single_camera,
        )
        try:
            with open(tmp, "w", encoding="utf-8") as handle:
                handle.write(f"{int(size[0])} {int(size[1])}\n")
                handle.write(f"{self._number(a[0])} {self._number(a[1])}\n")
                handle.write(f"{self._number(b[0])} {self._number(b[1])}\n")
            logger.debug("质心标定写入完成 tmp={} 数据行数=3", tmp)
            os.replace(tmp, path)
            logger.debug("质心标定原子替换完成 path={}", path)
            return True
        except OSError:
            logger.exception("保存质心标定失败 path={}", path)
            try:
                tmp.unlink(missing_ok=True)
            except OSError as cleanup_exc:
                logger.opt(exception=cleanup_exc).debug("清理临时文件失败 {}", tmp)
            return False

    def load_centroid(
        self, expected: tuple[int, int], single_camera: bool = False
    ) -> tuple[Point, Point] | None:
        """读取 A/B 质心标定；尺寸不符、越界或非有限值返回 ``None``。

        单相机模式下忽略 B 行，直接返回 ``(A, A)``。
        """
        path = self.upc_path("Centroid.txt")
        try:
            tokens = path.read_text(encoding="utf-8").split()
        except OSError as exc:
            logger.opt(exception=exc).debug(
                "读取质心标定失败（文件不可读，可恢复） path={}", path
            )
            return None
        if len(tokens) < 6:
            logger.debug(
                "读取质心标定失败：令牌数不足 path={} 令牌数={} 期望>=6", path, len(tokens)
            )
            return None
        try:
            w = int(tokens[0])
            h = int(tokens[1])
            ax, ay, bx, by = (float(tokens[i]) for i in range(2, 6))
        except ValueError as exc:
            logger.opt(exception=exc).debug("读取质心标定失败：数值解析失败 path={}", path)
            return None
        width, height = int(expected[0]), int(expected[1])
        if (w, h) != (width, height):
            logger.debug(
                "读取质心标定失败：尺寸不符 path={} 读到={}x{} 期望={}x{}",
                path,
                w,
                h,
                width,
                height,
            )
            return None
        for value in (ax, ay, bx, by):
            if not math.isfinite(value):
                logger.debug("读取质心标定失败：存在非有限值 path={} 值={}", path, (ax, ay, bx, by))
                return None
        if (
            ax < 0
            or ay < 0
            or bx < 0
            or by < 0
            or ax >= width
            or bx >= width
            or ay >= height
            or by >= height
        ):
            logger.debug(
                "读取质心标定失败：质心越界 path={} A={} B={} 尺寸={}x{}",
                path,
                (ax, ay),
                (bx, by),
                width,
                height,
            )
            return None
        if single_camera:
            logger.debug("读取质心标定完成（单相机，B 复用 A） path={}", path)
            return (ax, ay), (ax, ay)
        logger.debug("读取质心标定完成 path={} A={} B={}", path, (ax, ay), (bx, by))
        return (ax, ay), (bx, by)

    # ---- 快反位置 -----------------------------------------------------
    def save_fsm(self, position: Point) -> bool:
        """保存快反标定位置 X/Y（原子替换）。"""
        path = self.upc_path("FSMPosition.txt")
        tmp = path.with_name(path.name + ".tmp")
        logger.debug("写入快反位置 tmp={} X={} Y={}", tmp, position[0], position[1])
        try:
            with open(tmp, "w", encoding="utf-8") as handle:
                handle.write(
                    f"{self._number(position[0])} {self._number(position[1])}\n"
                )
            logger.debug("快反位置写入完成 tmp={} 数据行数=1", tmp)
            os.replace(tmp, path)
            logger.debug("快反位置原子替换完成 path={}", path)
            return True
        except OSError:
            logger.exception("保存快反位置失败 path={}", path)
            try:
                tmp.unlink(missing_ok=True)
            except OSError as cleanup_exc:
                logger.opt(exception=cleanup_exc).debug("清理临时文件失败 {}", tmp)
            return False

    def load_fsm(self, path: str | Path) -> Point | None:
        """读取快反位置；超出协议行程或非有限值返回 ``None``。"""
        file_path = Path(path)
        try:
            tokens = file_path.read_text(encoding="utf-8").split()
        except OSError as exc:
            logger.opt(exception=exc).debug("读取快反位置失败（文件不可读，可恢复） path={}", file_path)
            return None
        if len(tokens) < 2:
            logger.debug("读取快反位置失败：令牌数不足 path={} 令牌数={}", file_path, len(tokens))
            return None
        try:
            x = float(tokens[0])
            y = float(tokens[1])
        except ValueError as exc:
            logger.opt(exception=exc).debug("读取快反位置失败：数值解析失败 path={}", file_path)
            return None
        if not math.isfinite(x) or not math.isfinite(y):
            logger.debug("读取快反位置失败：非有限值 path={} X={} Y={}", file_path, x, y)
            return None
        if x < -POSITION_LIMIT or x > POSITION_LIMIT or y < -POSITION_LIMIT or y > POSITION_LIMIT:
            logger.debug("读取快反位置失败：超出协议行程 path={} X={} Y={}", file_path, x, y)
            return None
        logger.debug("读取快反位置完成 path={} X={} Y={}", file_path, x, y)
        return x, y

    # ---- 位置记录 -----------------------------------------------------
    def create_position_file(self, name: str) -> Path | None:
        """在 ``Savedata/`` 下新建位置文件并写入固定表头（原子替换）。"""
        path = self.save_data_path(name)
        tmp = path.with_name(path.name + ".tmp")
        logger.debug("创建位置文件 tmp={} 目标={}", tmp, path)
        try:
            with open(tmp, "w", encoding="utf-8") as handle:
                handle.write(POSITION_HEADER)
            logger.debug("位置文件表头写入完成 tmp={} 数据行数=1", tmp)
            os.replace(tmp, path)
            logger.debug("位置文件原子替换完成 path={}", path)
            return path
        except OSError:
            logger.exception("创建位置文件失败 path={}", path)
            try:
                tmp.unlink(missing_ok=True)
            except OSError as cleanup_exc:
                logger.opt(exception=cleanup_exc).debug("清理临时文件失败 {}", tmp)
            return None

    def append_position_row(
        self,
        name: str,
        group: int,
        a: Point,
        b: Point,
        dx: float,
        dy: float,
        valid: bool,
    ) -> bool:
        """向位置文件追加一行 ``group ax ay bx by dx dy valid``。"""
        path = self.save_data_path(name)
        logger.debug(
            "追加位置行 path={} group={} A={} B={} d=({}, {}) valid={}",
            path,
            int(group),
            a,
            b,
            float(dx),
            float(dy),
            bool(valid),
        )
        try:
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(
                    "%d %f %f %f %f %f %f %d\n"
                    % (
                        int(group),
                        float(a[0]),
                        float(a[1]),
                        float(b[0]),
                        float(b[1]),
                        float(dx),
                        float(dy),
                        1 if valid else 0,
                    )
                )
            logger.debug("追加位置行完成 path={} group={} 追加行数=1", path, int(group))
            return True
        except OSError:
            logger.exception("追加位置行失败 path={} group={}", path, int(group))
            return False

    # ---- 按序列号的质心配置 -------------------------------------------
    def save_centroid_config(self, records: dict[str, CentroidRecord]) -> bool:
        """把按相机序列号索引的质心记录写入 ``UPC/centroids.json``（原子替换）。

        JSON 根节点以相机序列号为键，条目为 ``{"x", "y", "width", "height"}``；
        记录里的 ``time`` 仅用于会话内展示，**不写入**文件。非有限坐标的条目
        会被跳过（保持文件为合法 JSON）。

        Args:
            records: 序列号 → 质心记录。

        Returns:
            写入是否成功。
        """
        path = self.upc_path("centroids.json")
        tmp = path.with_name(path.name + ".tmp")
        payload: dict[str, dict[str, float | int]] = {}
        for serial, record in records.items():
            x = float(record.centroid[0])
            y = float(record.centroid[1])
            if not (math.isfinite(x) and math.isfinite(y)):
                logger.warning(
                    "跳过非有限质心记录：serial={} centroid={}", serial, record.centroid
                )
                continue
            payload[str(serial)] = {
                "x": x,
                "y": y,
                "width": int(record.size[0]),
                "height": int(record.size[1]),
            }
        logger.debug("写入质心配置 tmp={} 条目数={}", tmp, len(payload))
        try:
            with open(tmp, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
            os.replace(tmp, path)
            logger.debug("质心配置原子替换完成 path={} 条目数={}", path, len(payload))
            return True
        except (OSError, TypeError, ValueError):
            logger.exception("保存质心配置失败 path={}", path)
            try:
                tmp.unlink(missing_ok=True)
            except OSError as cleanup_exc:
                logger.opt(exception=cleanup_exc).debug("清理临时文件失败 {}", tmp)
            return False

    def load_centroid_config(self, records: dict[str, CentroidRecord]) -> bool:
        """读取 ``UPC/centroids.json`` 并填充 ``records``。

        逐条校验字段存在且类型正确（并与 C++ 一致地拒绝越界质心）；坏数据
        跳过并告警，不向调用方（GUI）抛异常。

        Args:
            records: 待填充的字典（读取前先清空）。

        Returns:
            是否成功读取（文件缺失、无法解析或根节点不是对象时返回 ``False``）。
        """
        path = self.upc_path("centroids.json")
        try:
            raw = path.read_text(encoding="utf-8")
        except OSError as exc:
            logger.opt(exception=exc).debug(
                "读取质心配置失败（文件不存在或不可读，可恢复） path={}", path
            )
            return False
        try:
            document = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            logger.opt(exception=exc).warning(
                "读取质心配置失败：JSON 解析错误 path={}", path
            )
            return False
        if not isinstance(document, dict):
            logger.warning("读取质心配置失败：根节点不是对象 path={}", path)
            return False

        records.clear()
        for serial, entry in document.items():
            record = _centroid_record_from_entry(serial, entry)
            if record is None:
                logger.warning("跳过无效的质心配置条目：serial={} 条目={}", serial, entry)
                continue
            records[str(serial)] = record
        logger.debug("读取质心配置完成 path={} 条目数={}", path, len(records))
        return True


    # ---- 坐标方向 -----------------------------------------------------
    def save_axis_mappings(self, mappings: tuple[AxisMapping, AxisMapping]) -> bool:
        """保存 A/B 每相机坐标方向到 ``UPC/axis_mapping.json``（原子替换）。

        Args:
            mappings: ``(A 侧配置, B 侧配置)``，顺序固定。

        Returns:
            写入是否成功；失败不留下半截文件。
        """
        path = self.upc_path("axis_mapping.json")
        tmp = path.with_name(path.name + ".tmp")
        a_mapping, b_mapping = mappings
        payload = {
            "A": _axis_mapping_payload(a_mapping),
            "B": _axis_mapping_payload(b_mapping),
        }
        logger.debug("写入坐标方向配置 tmp={} payload={}", tmp, payload)
        try:
            with open(tmp, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
            os.replace(tmp, path)
            logger.debug("坐标方向配置原子替换完成 path={}", path)
            return True
        except (OSError, TypeError, ValueError):
            logger.exception("保存坐标方向配置失败 path={}", path)
            try:
                tmp.unlink(missing_ok=True)
            except OSError as cleanup_exc:
                logger.opt(exception=cleanup_exc).debug("清理临时文件失败 {}", tmp)
            return False

    def load_axis_mappings(self) -> tuple[tuple[AxisMapping, AxisMapping], bool]:
        """读取 ``UPC/axis_mapping.json``，返回 ``((A, B), 是否有效)``。

        文件缺失是可恢复状态：返回恒等映射且 ``ok=True``。文件损坏（JSON
        非法、根节点不是对象或某一侧字段类型错误）时告警并返回恒等映射、
        ``ok=False``；调用方须据此保持闭环停止，绝不静默沿用可疑方向。
        """
        path = self.upc_path("axis_mapping.json")
        try:
            raw = path.read_text(encoding="utf-8")
        except OSError as exc:
            logger.opt(exception=exc).debug(
                "坐标方向配置缺失或不可读（可恢复，按恒等处理） path={}", path
            )
            return (IDENTITY_MAPPING, IDENTITY_MAPPING), True
        try:
            document = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            logger.opt(exception=exc).warning(
                "坐标方向配置损坏：JSON 解析错误 path={}（保持闭环停止）", path
            )
            return (IDENTITY_MAPPING, IDENTITY_MAPPING), False
        if not isinstance(document, dict):
            logger.warning(
                "坐标方向配置损坏：根节点不是对象 path={}（保持闭环停止）", path
            )
            return (IDENTITY_MAPPING, IDENTITY_MAPPING), False

        parsed: list[AxisMapping] = []
        for side in ("A", "B"):
            mapping = _axis_mapping_from_entry(document.get(side))
            if mapping is None:
                logger.warning(
                    "坐标方向配置损坏：{} 侧条目非法 path={}（保持闭环停止）",
                    side,
                    path,
                )
                return (IDENTITY_MAPPING, IDENTITY_MAPPING), False
            parsed.append(mapping)
        logger.debug("读取坐标方向配置完成 path={} A={} B={}", path, parsed[0], parsed[1])
        return (parsed[0], parsed[1]), True


def program_dir() -> Path:
    """程序数据目录（与 C++ ``applicationDirPath`` 对应）。"""
    return _default_base_dir()
