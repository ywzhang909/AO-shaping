"""#205 第 196 批特征化网: 冻结 ``load_dll`` 对 fake CDLL 的完整绑定面。

驱动 DLL 无法离线加载, 64 个 ``restype``/``argtypes`` 绑定此前零覆盖; 任何
逐字拆分若漂移 (漏绑/错类型) 必须在这里红, 而不是在实验现场。
"""
from __future__ import annotations

import hashlib
import json

from ao_shaping.drivers.wfs import _thorlab_wfs

_GOLDEN_DIGEST = "ee180e64e75fa19626899c59c06ff2f5f812ca10c5c3671f679e3cfd88dbb1e9"
_GOLDEN_NAMES = [
    "WFS_AverageImage", "WFS_AverageImageRolling", "WFS_CalcBeamCentroidDia",
    "WFS_CalcFourierOptometric", "WFS_CalcImageMinMax", "WFS_CalcMeanRmsNoise",
    "WFS_CalcReconstrDeviations", "WFS_CalcSpotToReferenceDeviations",
    "WFS_CalcSpotsCentrDiaIntens", "WFS_CalcWavefront",
    "WFS_CalcWavefrontStatistics", "WFS_CheckHighspeedCentroids",
    "WFS_ConfigureCam", "WFS_ConvertWavefrontWaves",
    "WFS_CreateDefaultUserReference", "WFS_CutImageNoiseFloor", "WFS_DoSphericalRef",
    "WFS_Flip2DArray", "WFS_GetBlackLevelOffset", "WFS_GetExposureTime",
    "WFS_GetExposureTimeRange", "WFS_GetInstrumentInfo",
    "WFS_GetInstrumentListInfo", "WFS_GetInstrumentListLen", "WFS_GetLine",
    "WFS_GetLineView", "WFS_GetMasterGain", "WFS_GetMasterGainRange",
    "WFS_GetMlaCount", "WFS_GetMlaData", "WFS_GetMlaData2", "WFS_GetPupil",
    "WFS_GetReferencePlane", "WFS_GetSpotCentroids", "WFS_GetSpotDeviations",
    "WFS_GetSpotDiaStatistics", "WFS_GetSpotDiameters", "WFS_GetSpotIntensities",
    "WFS_GetSpotReferencePositions", "WFS_GetSpotfieldImageCopy", "WFS_GetStatus",
    "WFS_GetTriggerMode", "WFS_GetXYScale", "WFS_LoadUserRefFile",
    "WFS_SaveUserRefFile", "WFS_SelectMla", "WFS_SetBlackLevelOffset",
    "WFS_SetCalcSpotsToUserReference", "WFS_SetExposureTime",
    "WFS_SetHighspeedMode", "WFS_SetMasterGain", "WFS_SetPupil",
    "WFS_SetReferencePlane", "WFS_SetSpotsToUserReference", "WFS_SetTriggerMode",
    "WFS_TakeSpotfieldImage", "WFS_TakeSpotfieldImageAutoExpos", "WFS_close",
    "WFS_error_message", "WFS_error_query", "WFS_init", "WFS_reset",
    "WFS_revision_query", "WFS_self_test",
]


class _Fn:
    def __init__(self) -> None:
        self.restype = None
        self.argtypes = None


class _Dll:
    def __init__(self) -> None:
        self.fns: dict[str, _Fn] = {}

    def __getattr__(self, name: str) -> _Fn:
        if name.startswith("__"):
            raise AttributeError(name)
        return self.fns.setdefault(name, _Fn())


def _norm(t: object) -> str:
    """ctypes 类型的稳定名: 模块别名按身份匹配, POINTER 递归, 其余取 __name__。

    不用 repr —— numpy/ctypes 的类 repr 跨环境 (本机 ~/.local vs CI 容器) 漂移。
    """
    for alias_name, alias in vars(_thorlab_wfs).items():
        if alias is t and (alias_name[0].isupper() or alias_name.startswith("Arr")):
            return alias_name
    inner = getattr(t, "_type_", None)
    if inner is not None:
        return f"POINTER({_norm(inner)})"
    return getattr(t, "__name__", repr(t))


def _binding_table(dll: _Dll) -> dict:
    return {
        k: [
            _norm(v.restype),
            [_norm(t) for t in v.argtypes] if v.argtypes is not None else None,
        ]
        for k, v in dll.fns.items()
    }


def test_load_dll_binding_surface_frozen(monkeypatch) -> None:
    dll = _Dll()

    class _FakeCdll:
        def LoadLibrary(self, path: str) -> _Dll:
            return dll

    monkeypatch.setattr(_thorlab_wfs, "cdll", _FakeCdll())
    assert _thorlab_wfs.load_dll() is dll

    table = _binding_table(dll)
    assert sorted(table) == _GOLDEN_NAMES
    canon = json.dumps(table, sort_keys=True, ensure_ascii=False)
    assert hashlib.sha256(canon.encode()).hexdigest() == _GOLDEN_DIGEST
