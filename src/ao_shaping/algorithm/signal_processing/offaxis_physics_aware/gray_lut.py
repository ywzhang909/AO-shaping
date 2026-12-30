"""物理灰度域的实测振幅 + 相位 LUT（离线 PyTorch）。

设计约束：

* **物理灰度不是 8bit 示例**：每个 :class:`GrayLut` 显式携带 ``bit_depth``
  与 ``is_measured`` / ``provenance`` 元数据。合成数据只能显式标记为未实测；
  默认的 torch 适配器要求 ``is_measured=True``，除非调用方明确传入
  ``allow_unmeasured=True``。
* **不假造标定**：从 ``.npz`` 读取时必须带完整元数据，缺字段直接报错，不做
  任何默认填充或猜测。
* **精确匹配候选灰度**：候选灰度必须在 LUT 中存在；``positions_for`` 用
  ``searchsorted`` 精确查找，找不到即报错，不做最近邻插值冒充实测值。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ao_shaping.utils.slm.offaxis_calibration import ENCODING_SCALE

__all__ = [
    "ENCODING_SCALE",
    "PHYSICAL_BIT_DEPTH",
    "PHYSICAL_TWO_PI_GRAY",
    "GrayLut",
    "TorchGrayLut",
    "make_demo_8bit_gray_lut",
]

#: Santec SLM-200 面板物理位深为 10bit（最大灰度码 1023）。
PHYSICAL_BIT_DEPTH = 10
#: 项目配置中 2π 对应的物理灰度（不是 1023）。
PHYSICAL_TWO_PI_GRAY = int(ENCODING_SCALE)


def _require_1d(name: str, value: np.ndarray) -> np.ndarray:
    arr = np.asarray(value)
    if arr.ndim != 1:
        raise ValueError(f"{name} 必须是一维数组，实际 ndim={arr.ndim}")
    if arr.size == 0:
        raise ValueError(f"{name} 不能为空")
    return arr


def _freeze_array(arr: np.ndarray) -> np.ndarray:
    arr.setflags(write=False)
    return arr


@dataclass(frozen=True)
class GrayLut:
    """物理灰度 -> 实测振幅 / 相位（弧度）查找表。

    Attributes:
        gray_codes: 严格递增的非负整数物理灰度码，必须落在
            ``[0, (1 << bit_depth) - 1]`` 内。
        amplitude: 与 ``gray_codes`` 等长的非负有限实测振幅。
        phase_rad: 与 ``gray_codes`` 等长的有限实测相位（弧度）。
        bit_depth: 灰度域位深（物理 SLM 为 10；8 仅可用于明确标记的示例）。
        provenance: 非空来源说明（文件 / 采集批次 / 测试夹具说明）。
        is_measured: 是否来自真实标定采集。默认路径不允许合成 LUT 冒充实测。
    """

    gray_codes: np.ndarray
    amplitude: np.ndarray
    phase_rad: np.ndarray
    bit_depth: int
    provenance: str
    is_measured: bool

    def __post_init__(self) -> None:
        if isinstance(self.bit_depth, bool) or not isinstance(self.bit_depth, int):
            raise ValueError(f"bit_depth 必须是整数，实际 {self.bit_depth!r}")
        if not 1 <= self.bit_depth <= 16:
            raise ValueError(f"bit_depth 必须在 [1, 16] 内，实际 {self.bit_depth}")
        if self.is_measured and self.bit_depth != PHYSICAL_BIT_DEPTH:
            raise ValueError("本设备实测标定仅接受10bit物理灰度")
        if not isinstance(self.is_measured, bool):
            raise ValueError("is_measured 必须是 bool")
        if not isinstance(self.provenance, str) or not self.provenance.strip():
            raise ValueError("provenance 必须是非空字符串，不能省略标定来源")

        raw_codes = _require_1d("gray_codes", self.gray_codes)
        if np.issubdtype(raw_codes.dtype, np.bool_) or not np.issubdtype(
            raw_codes.dtype, np.integer
        ):
            raise ValueError("gray_codes 必须是整数类型，不能用浮点或布尔")
        codes = raw_codes.astype(np.int64, copy=True)
        if np.any(codes < 0):
            raise ValueError("gray_codes 不能包含负值")
        max_code = (1 << self.bit_depth) - 1
        if int(codes.max()) > max_code:
            raise ValueError(
                f"gray_codes 最大值 {int(codes.max())} 超出 "
                f"{self.bit_depth}bit 灰度域上限 {max_code}"
            )
        if codes.size > 1 and np.any(np.diff(codes) <= 0):
            raise ValueError("gray_codes 必须严格递增且不重复")

        amp_raw = _require_1d("amplitude", self.amplitude)
        phase_raw = _require_1d("phase_rad", self.phase_rad)
        if amp_raw.size != codes.size or phase_raw.size != codes.size:
            raise ValueError(
                "gray_codes / amplitude / phase_rad 长度必须一致: "
                f"{codes.size} / {amp_raw.size} / {phase_raw.size}"
            )
        if np.iscomplexobj(amp_raw) or np.iscomplexobj(phase_raw):
            raise ValueError("振幅和相位必须是实数")
        amp = amp_raw.astype(np.float64, copy=True)
        phase = phase_raw.astype(np.float64, copy=True)
        if not np.all(np.isfinite(amp)):
            raise ValueError("amplitude 必须全部有限")
        if np.any(amp < 0):
            raise ValueError("amplitude 不能为负")
        if not np.all(np.isfinite(phase)):
            raise ValueError("phase_rad 必须全部有限")

        object.__setattr__(self, "gray_codes", _freeze_array(codes))
        object.__setattr__(self, "amplitude", _freeze_array(amp))
        object.__setattr__(self, "phase_rad", _freeze_array(phase))
        object.__setattr__(self, "provenance", self.provenance.strip())

    def __len__(self) -> int:
        return int(self.gray_codes.size)

    @property
    def max_gray_code(self) -> int:
        """当前位深允许的最大物理灰度码。"""
        return (1 << self.bit_depth) - 1

    def positions_for(self, gray_codes: np.ndarray | Sequence[int] | int) -> np.ndarray:
        """把物理灰度码映射到 LUT 下标；不在 LUT 中则抛出 ``ValueError``。"""
        raw = np.asarray(gray_codes)
        if np.issubdtype(raw.dtype, np.bool_) or not np.issubdtype(
            raw.dtype, np.integer
        ):
            raise ValueError("待查 gray_codes 必须是整数")
        flat = raw.reshape(-1).astype(np.int64, copy=False)
        if flat.size == 0:
            return np.empty(raw.shape, dtype=np.int64)
        pos = np.searchsorted(self.gray_codes, flat)
        valid = pos < self.gray_codes.size
        if np.any(valid):
            valid[valid] = self.gray_codes[pos[valid]] == flat[valid]
        if not np.all(valid):
            missing = sorted({int(v) for v in flat[~valid]})
            raise ValueError(f"候选灰度不在实测 LUT 中: {missing}")
        return pos.astype(np.int64, copy=False).reshape(raw.shape)

    @classmethod
    def from_npz(cls, path: str | Path, *, require_measured: bool = True) -> GrayLut:
        """从带完整元数据的 ``.npz`` 读取 LUT，缺元数据即报错。"""
        required = {
            "gray_codes",
            "amplitude",
            "phase_rad",
            "bit_depth",
            "provenance",
            "is_measured",
        }
        with np.load(Path(path), allow_pickle=False) as data:
            missing = sorted(required.difference(data.files))
            if missing:
                raise ValueError(f"LUT npz 缺少必要元数据字段: {missing}")
            bit_raw = np.asarray(data["bit_depth"])
            if bit_raw.size != 1 or not np.issubdtype(bit_raw.dtype, np.integer):
                raise ValueError("bit_depth 必须是整数标量")
            bit_depth = int(bit_raw.reshape(-1)[0])
            prov_raw = np.asarray(data["provenance"])
            if prov_raw.size != 1 or prov_raw.dtype.kind != "U":
                raise ValueError("provenance 必须是标量字符串")
            provenance = str(prov_raw.reshape(-1)[0])
            meas_raw = np.asarray(data["is_measured"])
            if meas_raw.size != 1:
                raise ValueError("is_measured 必须是标量")
            meas_val = meas_raw.reshape(-1)[0]
            if isinstance(meas_val, (bool, np.bool_)):
                is_measured = bool(meas_val)
            elif np.issubdtype(meas_raw.dtype, np.integer) and meas_val in (0, 1):
                is_measured = bool(int(meas_val))
            else:
                raise ValueError("is_measured 必须是 bool 或 0/1 整数")
            lut = cls(
                gray_codes=data["gray_codes"],
                amplitude=data["amplitude"],
                phase_rad=data["phase_rad"],
                bit_depth=bit_depth,
                provenance=provenance,
                is_measured=is_measured,
            )
        if require_measured and not lut.is_measured:
            raise ValueError("LUT 未标记为实测标定（is_measured=False）")
        return lut


class TorchGrayLut:
    """把 :class:`GrayLut` 转成常驻 torch 的复场查找表。"""

    def __init__(
        self,
        lut: GrayLut,
        *,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
        allow_unmeasured: bool = False,
    ) -> None:
        if not isinstance(lut, GrayLut):
            raise TypeError("lut 必须是 GrayLut")
        if not lut.is_measured and not allow_unmeasured:
            raise ValueError(
                "LUT 未标记为实测标定（is_measured=False）；"
                "若确实用于示例/测试，请显式传入 allow_unmeasured=True"
            )
        if dtype is None:
            dtype = torch.float32
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("dtype 只支持 torch.float32 或 torch.float64")
        self.lut = lut
        self.bit_depth = lut.bit_depth
        self.is_measured = lut.is_measured
        self.provenance = lut.provenance
        self.device = (
            torch.device(device) if device is not None else torch.device("cpu")
        )
        self.dtype = dtype
        self.gray_codes = torch.tensor(
            lut.gray_codes, dtype=torch.long, device=self.device
        )
        self.amplitude = torch.tensor(lut.amplitude, dtype=dtype, device=self.device)
        self.phase_rad = torch.tensor(lut.phase_rad, dtype=dtype, device=self.device)
        self.real = self.amplitude * torch.cos(self.phase_rad)
        self.imag = self.amplitude * torch.sin(self.phase_rad)
        self.complex_field = torch.complex(self.real, self.imag)

    @classmethod
    def from_gray_lut(
        cls,
        lut: GrayLut,
        *,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
        allow_unmeasured: bool = False,
    ) -> TorchGrayLut:
        return cls(
            lut,
            device=device,
            dtype=dtype,
            allow_unmeasured=allow_unmeasured,
        )

    @property
    def max_gray_code(self) -> int:
        return self.lut.max_gray_code

    def positions_of(
        self, gray_codes: torch.Tensor | np.ndarray | Sequence[int] | int
    ) -> torch.Tensor:
        """物理灰度码 -> LUT 下标（int64 torch 张量，位于 LUT 设备）。"""
        if isinstance(gray_codes, torch.Tensor):
            raw = gray_codes.detach().cpu().numpy()
        else:
            raw = np.asarray(gray_codes)
        pos = self.lut.positions_for(raw)
        return torch.as_tensor(pos, dtype=torch.long, device=self.device)


def make_demo_8bit_gray_lut(num_levels: int = 256) -> GrayLut:
    """生成 **明确标记为未实测** 的 8bit 示例 LUT（不是标定数据）。

    该函数只服务于离线示例 / 测试；返回的 ``is_measured=False``，默认
    :class:`TorchGrayLut` 会拒绝它，除非显式允许未实测。
    """
    if isinstance(num_levels, bool) or not isinstance(num_levels, int):
        raise ValueError("num_levels 必须是整数")
    if not 2 <= num_levels <= 256:
        raise ValueError("num_levels 必须在 [2, 256] 内")
    codes = np.linspace(0, 255, num_levels)
    codes = np.rint(codes).astype(np.int64)
    if np.unique(codes).size != codes.size:
        raise ValueError("num_levels 采样后灰度码出现重复")
    normalized = codes.astype(np.float64) / 255.0
    amplitude = 0.5 + 0.5 * np.cos(np.pi * normalized)
    phase_rad = 2.0 * np.pi * normalized
    return GrayLut(
        gray_codes=codes,
        amplitude=amplitude,
        phase_rad=phase_rad,
        bit_depth=8,
        provenance="synthetic_example_8bit: idealized ramp (NOT measured calibration)",
        is_measured=False,
    )
