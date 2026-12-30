"""离轴物理感知的离散灰度可微路径（Gumbel–Softmax 硬采样直通梯度）。

本包只提供离线 PyTorch 计算链路，不打开任何相机 / SLM / 硬件设备：

* :mod:`gray_lut` 定义物理灰度域的实测振幅 + 相位查找表（LUT），显式区分
  实测标定与 8bit 示例，拒绝把合成数据伪装成标定。
* :mod:`gumbel_gray` 在局部稀疏候选灰度上用 Gumbel–Softmax 硬采样直通梯度
  组合复场；确定性推理直接输出整数物理灰度。
* :mod:`forward` 提供光瞳强度与远场强度损失，支持对候选 logits 反传。

公开名字直接从这里导入即可，例如::

    from ao_shaping.algorithm.signal_processing.offaxis_physics_aware import (
        GrayLut,
        TorchGrayLut,
        LocalGrayCandidates,
        SparseGrayField,
        far_field_intensity_loss,
    )
"""

from __future__ import annotations

from ao_shaping.algorithm.signal_processing.offaxis_physics_aware.forward import (
    far_field_intensity,
    far_field_intensity_loss,
    field_intensity,
    offaxis_physics_loss,
    pupil_intensity,
    pupil_intensity_loss,
)
from ao_shaping.algorithm.signal_processing.offaxis_physics_aware.gray_lut import (
    PHYSICAL_BIT_DEPTH,
    PHYSICAL_TWO_PI_GRAY,
    GrayLut,
    TorchGrayLut,
    make_demo_8bit_gray_lut,
)
from ao_shaping.algorithm.signal_processing.offaxis_physics_aware.gumbel_gray import (
    GrayFieldOutput,
    LocalGrayCandidates,
    SparseGrayField,
    deterministic_gray_selection,
    gumbel_softmax_hard,
)

__all__ = [
    "PHYSICAL_BIT_DEPTH",
    "PHYSICAL_TWO_PI_GRAY",
    "GrayFieldOutput",
    "GrayLut",
    "LocalGrayCandidates",
    "SparseGrayField",
    "TorchGrayLut",
    "deterministic_gray_selection",
    "far_field_intensity",
    "far_field_intensity_loss",
    "field_intensity",
    "gumbel_softmax_hard",
    "make_demo_8bit_gray_lut",
    "offaxis_physics_loss",
    "pupil_intensity",
    "pupil_intensity_loss",
]
