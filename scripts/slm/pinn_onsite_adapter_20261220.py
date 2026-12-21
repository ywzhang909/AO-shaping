"""PINN 相位 → 面板灰度盘 → 实机采集 → 冻结三指标评估的样板脚本（2026-12-20）。

本脚本分六个阶段：

* ``generate``：把上游 PINN 的 ``phi``（1000×1000）缩放为 240×240 控制网格，
  用 12-14 冻结链路的 ``to_panel`` + ``gray993`` 编码成 1200×1920 灰度盘；
  上游 npz / 权重 SHA256 锁定，输出 manifest 与六盘预注册 plan。
* ``check``：校验生成盘的 shape/dtype/SHA256 与灰度→相位解码往返误差。
* ``capture``：只做 plan 校验 + 设备锁只读检查 + 上机前置门只读检查 + 命令构造；
  默认 dry-run，不获取锁、不打开 SDK。真正执行需要显式
  ``--execute --device-release --confirm RUN``，且上机前置门必须 PASS、
  设备锁空闲、探针盘校验通过，否则一律 BLOCKED，不输出可放行结论。
* ``evaluate``：复用 ``legacy._measure_spot`` / ``legacy._group_metrics``
  与 12-14 冻结口径，对任意 capture 目录复算未扣减三指标；对 12-14 黄金样本
  强制与 ``analysis_v4.json`` 逐位比对。
* ``replay``：只用既有真实帧做只读重放，按「形状 × 方法」分别取中位数，
  联合胜出以同形状 transfer 为参照；缺参照帧时该组合记 ``None``（证据缺口），
  不得记为胜利。
* ``offline-pipeline``：冻结探针盘相位 → ``FrozenDefocusForward`` 台架前向
  → 模拟帧 → 同一冻结三指标，并把上游 DT / 星形 600px 掩膜一并过一遍。
  该链路**只是离线体模**，不是实测帧，不得据此宣称实机可达。

关于目标映射：issue-269 明确列出四个独立目标（上游 DT 字母、上游星形、主仓库
十字、主仓库星形）。本样板只生成上游 DT / 星形的 PINN 相位盘；**不把上游 DT
映射到冻结 cross 槽位**。上游目标的 600px 掩膜已在 ``freeze-targets`` 中单独
冻结并登记 SHA256，本脚本不伪造掩膜、不改写任何冻结判据。

所有 numpy 运算用 ``.venv\\Scripts\\python.exe`` 运行。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from scipy.ndimage import zoom

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
SCRIPTS_SLM = ROOT / "scripts" / "slm"
for _p in (ROOT, SRC, SCRIPTS_SLM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ao_shaping.algorithm.signal_processing.multishape_objective import (
    ShapeObjective,
)
from ao_shaping.tools.slm.transfer.capture import to_panel
from scripts.slm import target_phase_inversion_bench_capture_20261211 as legacy
from target_phase_net_20261214 import export_plates

GRID = 240
PANEL_SHAPE = (1200, 1920)
GRAY_FOR_2PI = 993.0
UPSTREAM_DIR = ROOT / "data" / "debug" / "pinn_upstream_repro_20261216"
FROZEN_BASE = ROOT / "data" / "debug" / "target_phase_net_machine_20261214" / "comparison_v4"
FROZEN_PLAN_PATH = FROZEN_BASE / "comparison_plan_v4.json"
FORMAL_CAPTURE = FROZEN_BASE / "formal_capture"
FROZEN_ANALYSIS = FORMAL_CAPTURE / "analysis_v4.json"
#: 只读重放实际使用的相位/目标盘目录：真实存在这一批（含 camera_xy 与四个目标掩膜）。
PLATES_DIR = ROOT / "data" / "debug" / "target_phase_offzero_20261211" / "phases"
#: 历史登记路径（dump 目录已删除），仅用于报告说明，不再读取；相位参照一律用 PLATES_DIR。
DUMP_PLATES = ROOT / "dump" / "data_debug" / "target_phase_adapt_20261214" / "phases_20261214"
#: 上机前置门的机读结果（四项物理前置 + 冻结分母/几何门）；缺失或非 PASS 时不得放行实机。
PREFLIGHT_PATH = ROOT / "data" / "debug" / "target_phase_offline_audit_20261222" / "preflight.json"
OUT_DIR = ROOT / "data" / "debug" / "pinn_onsite_adapter_20261220"
#: 六步光路探测探针盘的真实存放位置；manifest 中记录的目标路径只作 SHA 依据。
#: 2026-12-21 复核实测：`network_plates_v4/probe_plate/` 已不在工作树（git 中仅存
#: manifest.json 一条记录，目录本身缺失），探针盘的唯一实际落点是 debug 批次根目录，
#: 因此以它为冻结探针清单来源，并在记录里标注原显式路径已失效。
PROBE_PLATE_DIR = ROOT / "data" / "debug" / "target_phase_net_machine_20261214" / "probe_plate"
FROZEN_PROBE_MANIFEST = PROBE_PLATE_DIR / "manifest.json"
#: 旧登记路径（12-14 冻结批次时的写法），仅用于报告说明，不再读取。
LEGACY_PROBE_MANIFEST = FROZEN_BASE / "network_plates_v4" / "probe_plate" / "manifest.json"
#: 12-14 冻结前向的强度侧 nuisance 拟合（离线体模只读入这条记录，不改写）。
NUISANCE_FIT = FROZEN_BASE / "network_plates_v4" / "nuisance_fit.json"

#: 12-14 冻结几何（CCD xy），上游目标掩膜按同一中心与边长落到 CCD 网格。
FROZEN_GEOMETRY = {
    "ccd_shape_hw": (1944, 2592),
    "target_centre_xy": (1654.8, 1107.1),
    "target_side_px": 600,
}
#: 上游目标图只取 50% 平顶边界作为软边：>0.5 为外壳，收紧后的字形要单独给出。
TARGET_SPEC_SOFT = 0.5

#: 上游权重与 npz 的 SHA256 锁定（summary.json 中的作者权重 SHA）。
TARGET_SPECS: dict[str, dict[str, str]] = {
    "dt": {
        "npz": str(UPSTREAM_DIR / "dt_pretrained.npz"),
        "npz_sha256": "fabb5fbd87c8a8d3e878f731edcd06e8611151eff907e2fd5d81ed7103ea3f9e",
        "weights_sha256": "8861bf5ecfc3f2f039448d3a47a308de9108b4874b1f61d988d16f047985691a",
        "upstream_image": "images/DT.png",
    },
    "star": {
        "npz": str(UPSTREAM_DIR / "star_pretrained.npz"),
        "npz_sha256": "6887b5420a4003ac071a221cc2915112ea08b715f197a692bc8a46bb4c73bc0f",
        "weights_sha256": "ddd3fee364f46d8a55164205794410b5ef259701cd0411002f797683fcd282b8",
        "upstream_image": "images/star.png",
    },
}

#: 在盘冻结灰盘；cross_net / star_net 灰盘已缺失，禁止引用。
#: 相位参照一律指向真实存在的 PLATES_DIR（历史 dump 路径已删除）；phase_sha256 为全量哈希。
ON_DISK_PLATES: dict[str, dict[str, str]] = {
    "cross_transfer": {
        "gray_path": str(ROOT / "data" / "debug" / "target_phase_tool_20261211" / "phases" / "cross_transfer_gray993.npy"),
        "gray_sha256": "25ffe48b63e42a33f2c457458c3d55a64f3a11398da5a3131a878e4addc63526",
        "phase_path": str(PLATES_DIR / "cross_transfer_phase_rad.npy"),
        "phase_sha256": "f71877104bd55a3c8d1b2ef068cc2d2239f7b4d02fa71de9ce6d78a3eb522aa0",
        "target": "cross",
    },
    "star_transfer": {
        "gray_path": str(ROOT / "data" / "debug" / "target_phase_tool_20261211" / "phases" / "star_transfer_gray993.npy"),
        "gray_sha256": "2e31e7ac53a317ab4d1c187657b97be984cdab1fdc4c920750e1fe42201eb085",
        "phase_path": str(PLATES_DIR / "star_transfer_phase_rad.npy"),
        "phase_sha256": "9ccb92dba992ecd57e4491d20bf1ffc5e4a3ec88a3dbaa99de20894863843a5c",
        "target": "star",
    },
    "cross_net_tto": {
        "gray_path": str(FROZEN_BASE / "network_plates_v4" / "cross" / "net_tto_gray993.npy"),
        "gray_sha256": "80de947485d7357c39c0a2de933ed08a199e711a67862cb6a50fab4b25c8b799",
        "phase_path": str(PLATES_DIR / "cross_inverted_phase_rad.npy"),
        "phase_sha256": "fae5dc2e79472ea1178c3b6f7b29dc4b5e3151d8b096d1d3805f681fbbda8c9b",
        "target": "cross",
    },
    "star_net_tto": {
        "gray_path": str(FROZEN_BASE / "network_plates_v4" / "star" / "net_tto_gray993.npy"),
        "gray_sha256": "5d05f17af00f064e74a2f9b62891168e8f03805bcf9db2b0466645757076b2bb",
        "phase_path": str(PLATES_DIR / "star_inverted_phase_rad.npy"),
        "phase_sha256": "04ff4dfceaf2a8f5b71e8e4ee9dd16279ba64cf9343d1f4b04a2fa79e272acb9",
        "target": "star",
    },
}
EXCLUDED_PLATES = ("cross_net", "star_net")
GOLD_METHODS = ("net", "net_tto", "transfer")

#: 上游目标掩膜冻结：字形阈值取目标图 50% 满伏值；最小可分辨笔画 6 CCD px。
TARGET_LEVEL = 0.5
TARGET_MIN_STROKE_PX = 6


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def file_record(path: Path) -> dict[str, Any]:
    """复用 12-14 文件记录：字节 SHA + 数组 shape/dtype。"""
    return export_plates.file_record(Path(path))


def require_sha(path: Path, expected: str, label: str) -> str:
    if not Path(path).exists():
        raise FileNotFoundError(f"{label} 不存在：{path}")
    actual = sha256(path)
    if not actual.startswith(expected):
        raise ValueError(f"{label} SHA256 不符：{actual[:16]} 不以 {expected} 开头：{path}")
    return actual


def zoom_to_grid(phi: np.ndarray, grid: int = GRID) -> np.ndarray:
    """1000×1000 上游 phi → grid×grid 控制网格（order=3, mode=nearest）。"""
    arr = np.asarray(phi, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"上游 phi 必须是方阵，得到 {arr.shape}")
    factor = float(grid) / float(arr.shape[0])
    out = np.asarray(zoom(arr, factor, order=3, mode="nearest"), dtype=np.float64)
    if out.shape != (grid, grid):
        raise ValueError(f"缩放后网格 {out.shape} 不是 {(grid, grid)}")
    return np.ascontiguousarray(out)


def encode_plate(grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """控制网格 → 面板弧度（float64）+ 993 灰度盘（uint16）。"""
    panel = np.ascontiguousarray(to_panel(grid), dtype=np.float64)
    if panel.shape != PANEL_SHAPE:
        raise ValueError(f"面板展开得到 {panel.shape}，应为 {PANEL_SHAPE}")
    gray = export_plates.gray993(panel)
    if gray.shape != PANEL_SHAPE or gray.dtype != np.dtype("uint16"):
        raise ValueError(f"灰度盘格式不符：{gray.shape} {gray.dtype}")
    return panel, gray


def panel_to_control(panel: np.ndarray) -> np.ndarray:
    """面板弧度 → 控制网格（与 12-14 ``to_panel`` 平铺语义互逆）。"""
    arr = np.asarray(panel, dtype=np.float64)
    if arr.shape != PANEL_SHAPE:
        raise ValueError(f"面板形状不符：{arr.shape}")
    pitch = 1920 // GRID
    ctrl = np.zeros((GRID, GRID), dtype=np.float64)
    rows = min(arr.shape[0] // pitch, GRID)
    ctrl[:rows] = arr[::pitch, ::pitch][:rows]
    return np.ascontiguousarray(ctrl)


def wrap_error(a: np.ndarray, b: np.ndarray) -> float:
    """环绕相位差的最大绝对值（rad）。"""
    d = np.remainder(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64) + np.pi, 2 * np.pi) - np.pi
    return float(np.abs(d).max())


def plate_dir(target: str, out: Path = OUT_DIR) -> Path:
    return out / "plates" / f"{target}_pinn"


def load_upstream_target(name: str) -> np.ndarray:
    """读上游 npz 的 ``target`` 场，按 50% 满伏值归一化到 [0,1]（行序为图像行序）。"""
    spec = TARGET_SPECS.get(name)
    if spec is None:
        raise ValueError(f"未知目标：{name}")
    npz_path = Path(spec["npz"])
    require_sha(npz_path, spec["npz_sha256"], f"{name} npz")
    with np.load(npz_path, allow_pickle=False) as z:
        field = np.asarray(z["target"], dtype=np.float64)
    if field.ndim != 2 or not np.isfinite(field).all():
        raise ValueError(f"{name} 目标场非法：{field.shape}")
    peak = float(field.max())
    if peak <= 0:
        raise ValueError(f"{name} 目标场峰值为 {peak}")
    return field / peak


def normalized_bbox(mask: np.ndarray) -> dict[str, int]:
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        raise ValueError("掩膜为空")
    return {"y0": int(ys.min()), "y1": int(ys.max()), "x0": int(xs.min()), "x1": int(xs.max())}


def _odd_centred_interval(centre: float, width: int, limit: int) -> tuple[int, int]:
    """以 ``centre`` 为中心取 ``width`` 宽整数区间，裁进 ``[0, limit)`` 并保持宽度。"""
    start = int(np.floor(centre - (width - 1) / 2.0))
    start = min(max(start, 0), limit - width)
    return start, start + width


def map_target_to_ccd(field: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """把上游目标场缩放到 CCD 冻结几何：字形外框居中于冻结目标中心，最长边 = ``target_side_px``。

    只做几何映射（最近邻，保二值），不做平滑、不填充：字形保持原样，其余为 0。
    """
    level = TARGET_LEVEL
    letter = field > level
    full = field > (level * TARGET_SPEC_SOFT)
    letter_bbox = normalized_bbox(letter)
    full_bbox = normalized_bbox(full)
    h = letter_bbox["y1"] - letter_bbox["y0"] + 1
    w = letter_bbox["x1"] - letter_bbox["x0"] + 1
    side = int(FROZEN_GEOMETRY["target_side_px"])
    scale = side / float(max(h, w))
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))
    if min(new_h, new_w) < TARGET_MIN_STROKE_PX * 2:
        raise ValueError(f"缩放后字形 {new_h}×{new_w} 小于最小可分辨尺寸")

    crop = np.asarray(
        zoom(letter[letter_bbox["y0"]: letter_bbox["y1"] + 1,
                    letter_bbox["x0"]: letter_bbox["x1"] + 1].astype(np.float64),
             (new_h / h, new_w / w), order=0) > 0.5,
        dtype=bool,
    )
    ccd_h, ccd_w = FROZEN_GEOMETRY["ccd_shape_hw"]
    centre_x, centre_y = FROZEN_GEOMETRY["target_centre_xy"]
    y0, _ = _odd_centred_interval(centre_y, new_h, ccd_h)
    x0, _ = _odd_centred_interval(centre_x, new_w, ccd_w)
    mask = np.zeros((ccd_h, ccd_w), dtype=np.float32)
    mask[y0: y0 + new_h, x0: x0 + new_w] = crop.astype(np.float32)
    if int(mask.sum()) == 0:
        raise ValueError("映射后的掩膜为空")

    ys, xs = np.nonzero(mask > 0.5)
    soft_pixels = int(np.count_nonzero((mask > 0) & (mask < 0.5)))
    box = normalized_bbox(mask > 0.5)
    info = {
        "level": level,
        "letter_bbox_in_target": letter_bbox,
        "full_field_bbox_in_target": full_bbox,
        "source_size": [h, w],
        "scale_to_target_side": scale,
        "mapped_size": [new_h, new_w],
        "maps_into_frozen_side": bool(max(new_h, new_w) == side and min(new_h, new_w) <= side),
        "mapped_bbox_in_ccd": box,
        "mapped_box_centre_xy": [(box["x0"] + box["x1"]) / 2.0, (box["y0"] + box["y1"]) / 2.0],
        "mapped_centroid_xy": [float(xs.mean()), float(ys.mean())],
        "frozen_centre_xy": [centre_x, centre_y],
        "box_centre_offset_px": [
            (box["x0"] + box["x1"]) / 2.0 - centre_x,
            (box["y0"] + box["y1"]) / 2.0 - centre_y,
        ],
        "centroid_offset_px": [float(xs.mean()) - centre_x, float(ys.mean()) - centre_y],
        "area_px": int(mask.sum()),
        "area_fraction_of_side_box": float(mask.sum()) / float(side * side),
        "aspect_ratio_w_over_h": float(w) / float(h),
        "soft_edge_pixels": soft_pixels,
        "interpolation": "nearest(order=0)",
        "row_order": "image_row_major",
    }
    return mask, info


def freeze_targets(targets: list[str], out: Path) -> dict[str, Any]:
    """把上游 DT / 星形目标按冻结几何落到 CCD 网格，写掩膜并登记 SHA256。"""
    dest = out / "targets"
    dest.mkdir(parents=True, exist_ok=True)
    entries: dict[str, Any] = {}
    masks: dict[str, np.ndarray] = {}
    for name in targets:
        if name not in TARGET_SPECS:
            raise ValueError(f"未知目标：{name}")
        field = load_upstream_target(name)
        mask, info = map_target_to_ccd(field)
        path = dest / f"target_{name}_600px.npy"
        np.save(path, mask, allow_pickle=False)
        loaded = np.load(path, allow_pickle=False)
        if loaded.shape != mask.shape or loaded.dtype != np.float32 or not np.array_equal(loaded, mask):
            raise ValueError(f"{name} 掩膜写盘往返不一致")
        ShapeObjective(loaded)  # 提前暴露冻结核心为空一类错误
        entries[name] = {
            "file": path.name,
            "shape": list(mask.shape),
            "dtype": str(mask.dtype),
            "sha256": sha256(path),
            "npz": TARGET_SPECS[name]["npz"],
            "npz_sha256": TARGET_SPECS[name]["npz_sha256"],
            "upstream_image": TARGET_SPECS[name].get("upstream_image", ""),
            **info,
        }
        masks[name] = mask

    union = np.zeros_like(next(iter(masks.values())))
    for mask in masks.values():
        union = np.maximum(union, mask)
    entries_union = None
    if len(masks) == 2:
        overlap = int(((masks[targets[0]] > 0.5) & (masks[targets[1]] > 0.5)).sum())
        entries_union = {"overlap_px": overlap, "union_area_px": int(union.sum())}

    manifest = {
        "schema": "pinn-onsite-targets/v1",
        "frozen_utc": now_utc(),
        "source": (
            "data/debug/pinn_upstream_repro_20261216/{dt,star}_pretrained.npz::target，"
            "按 50% 满伏值归一化后二值化"
        ),
        "mapping_rule": (
            "字形外框中心对齐冻结目标中心；最长边缩放到 target_side_px；"
            "最近邻插值保二值；不做平滑、不填充、不按质心位移"
        ),
        "geometry": {
            "ccd_shape_hw": list(FROZEN_GEOMETRY["ccd_shape_hw"]),
            "target_centre_xy": list(FROZEN_GEOMETRY["target_centre_xy"]),
            "target_side_px": int(FROZEN_GEOMETRY["target_side_px"]),
            "coordinate_system": "CCD_xy_not_SLM_xy",
            "frozen_plan": str(FROZEN_PLAN_PATH),
            "frozen_plan_sha256": sha256(FROZEN_PLAN_PATH),
        },
        "targets": entries,
        "cross_target_check": entries_union,
        "note": (
            "上游目标掩膜只做几何映射，不改写任何冻结判据；DT 字母与主仓库十字是两个独立目标，"
            "DT 掩膜不得替换冻结 cross 槽位。"
        ),
    }
    manifest_path = dest / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"freeze_targets 写出 {manifest_path}")
    return manifest


def generate(targets: list[str], out: Path) -> dict[str, Any]:
    """离线生成 PINN 灰度盘 + manifest + 六盘预注册 plan。"""
    out.mkdir(parents=True, exist_ok=True)
    generated: dict[str, Any] = {}
    for target in targets:
        spec = TARGET_SPECS.get(target)
        if spec is None:
            raise ValueError(f"未知目标：{target}")
        npz_path = Path(spec["npz"])
        require_sha(npz_path, spec["npz_sha256"], f"{target} npz")
        summary = json.loads((UPSTREAM_DIR / "summary.json").read_text(encoding="utf-8"))
        weight_sha = summary["results"][target]["pretrained"]["weights_sha256"]
        if weight_sha != spec["weights_sha256"]:
            raise ValueError(f"{target} 权重 SHA256 与锁定值不符：{weight_sha}")

        with np.load(npz_path, allow_pickle=False) as z:
            phi = z["phi"]
        grid = zoom_to_grid(phi)
        panel, gray = encode_plate(grid)
        decoded = panel_to_control(gray.astype(np.float64) * (2 * np.pi / GRAY_FOR_2PI))
        err = wrap_error(decoded[:150], grid[:150])
        if err > (2 * np.pi / GRAY_FOR_2PI) + 1e-9:
            raise ValueError(f"{target} 灰度解码往返误差 {err:.6f} rad 超过量化上限")

        dest = plate_dir(target, out)
        dest.mkdir(parents=True, exist_ok=True)
        arrays = {
            "grid_240.npy": grid,
            "phase_rad.npy": panel,
            "gray993.npy": gray,
        }
        records: dict[str, Any] = {}
        for name, arr in arrays.items():
            path = dest / name
            np.save(path, arr, allow_pickle=False)
            records[name] = file_record(path)
        generated[target] = {
            "npz_sha256": sha256(npz_path),
            "weights_sha256": weight_sha,
            "upstream_image": spec["upstream_image"],
            "files": records,
            "decode_roundtrip_max_error_rad": err,
            "decode_control_rows": 150,
        }

    plan = build_plan(generated, out)
    manifest = {
        "schema": "pinn-onsite-adapter/v1",
        "targets_frozen": (out / "targets" / "manifest.json").exists(),
        "generated_utc": now_utc(),
        "upstream_commit": "fc0339866bbe3dac3ad537e3c2ead5230476296f",
        "chain": "phi(1000x1000) -> zoom(order=3,mode=nearest) -> 240x240 -> to_panel -> gray993",
        "gray_for_2pi": GRAY_FOR_2PI,
        "targets": generated,
        "plan_path": str(plan),
        "plan_sha256": sha256(plan),
        "note": (
            "仅生成相位盘；上游 DT/星形的 600px 映射掩膜须在采集前冻结并登记 SHA256，"
            "本脚本不伪造掩膜。DT 字母不映射到冻结 cross 槽位（issue-269 四目标）。"
        ),
    }
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    logger_print(f"generate 完成：{len(generated)} 个 PINN 盘，plan={plan}")
    return manifest


def build_plan(generated: dict[str, Any], out: Path) -> Path:
    """复用 12-14 冻结几何构造六盘 plan；只引用存在的盘。"""
    frozen = json.loads(FROZEN_PLAN_PATH.read_text(encoding="utf-8"))
    plates: dict[str, Any] = {}
    for target in generated:
        label = f"{target}_pinn"
        dest = plate_dir(target, out)
        rec = generated[target]["files"]
        plates[label] = {
            "gray_path": str(dest / "gray993.npy"),
            "gray_sha256": rec["gray993.npy"]["sha256"],
            "phase_path": str(dest / "phase_rad.npy"),
            "phase_sha256": rec["phase_rad.npy"]["sha256"],
            "target": target,
        }
    for label, spec in ON_DISK_PLATES.items():
        gray_path = Path(spec["gray_path"])
        phase_path = Path(spec["phase_path"])
        if not gray_path.exists():
            raise FileNotFoundError(f"在盘冻结盘缺失：{label} 灰盘 {gray_path}")
        plates[label] = {
            "gray_path": str(gray_path),
            "gray_sha256": require_sha(gray_path, spec["gray_sha256"], f"{label} gray"),
            "phase_path": str(phase_path),
            "phase_sha256": spec["phase_sha256"],
            "phase_reference_available": phase_path.exists(),
            "target": spec["target"],
        }
    if len(plates) != 6:
        raise ValueError(f"六盘 plan 要求恰好 6 盘，得到 {len(plates)}")
    plan = {
        "schema": "pinn-onsite-adapter/plan-v1",
        "status": "PRE_REGISTRATION_DRAFT",
        "device_release": False,
        "generated_utc": now_utc(),
        "geometry": frozen["geometry"],
        "candidate_exposures_ms": frozen["candidate_exposures_ms"],
        "flat_exposure_ms": 0.022,
        "gate": {"window_peak_min": 2000, "window_peak_max": 3600, "saturated_px": 0},
        "preferred_margin": {"window_peak_min": 2050, "window_peak_max": 3450},
        "plates": plates,
        "excluded_plates": list(EXCLUDED_PLATES),
        "excluded_reason": "cross_net / star_net 灰盘缺失，禁止引用",
        "target_mapping": {
            "dt_pinn": "上游 DT 字母（issue-269 独立目标，非冻结 cross）",
            "star_pinn": "上游星形（issue-269 独立目标，非主仓库 star）",
            "cross_transfer": "主仓库十字",
            "star_transfer": "主仓库星形",
            "cross_net_tto": "主仓库十字",
            "star_net_tto": "主仓库星形",
        },
        "target_masks_pending": [
            m for m in ("dt", "star") if not (out / "targets" / f"target_{m}_600px.npy").exists()
        ],
        "target_masks": {
            m: {
                "path": str(out / "targets" / f"target_{m}_600px.npy"),
                "sha256": sha256(out / "targets" / f"target_{m}_600px.npy"),
            }
            for m in ("dt", "star")
            if (out / "targets" / f"target_{m}_600px.npy").exists()
        },
        "target_masks_manifest": str(out / "targets" / "manifest.json"),

        "frozen_chain_reference": (
            "scripts/slm/target_phase_net_20261214/machine_capture_v4.py:compare; "
            "scripts/slm/target_phase_inversion_bench_capture_20261211.py:_freeze_denominators/_group_metrics"
        ),
    }
    path = out / "comparison_plan.json"
    path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def check(plan_path: Path, out: Path) -> dict[str, Any]:
    """校验生成盘与 plan：shape/dtype/SHA/解码往返 + 缺失盘门禁。"""
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    result: dict[str, Any] = {"plan": str(plan_path), "plates": {}, "pass": True}
    if len(plan.get("plates", {})) != 6:
        raise ValueError("六盘 plan 要求恰好 6 盘")
    if any(name in plan["plates"] for name in EXCLUDED_PLATES):
        raise ValueError("plan 引用了缺失的 cross_net / star_net 灰盘")
    for label, item in plan["plates"].items():
        gray_path, phase_path = Path(item["gray_path"]), Path(item["phase_path"])
        gray_rec = file_record(gray_path)
        ok = (
            gray_rec["sha256"].startswith(item["gray_sha256"])
            and gray_rec["shape"] == list(PANEL_SHAPE)
            and gray_rec["dtype"] == "uint16"
        )
        entry: dict[str, Any] = {"gray": gray_rec, "pass": bool(ok)}
        if phase_path.exists():
            phase_rec = file_record(phase_path)
            ok = bool(
                ok
                and phase_rec["sha256"].startswith(item["phase_sha256"])
                and phase_rec["shape"] == list(PANEL_SHAPE)
                and phase_rec["dtype"] == "float64"
            )
            entry["phase"] = phase_rec
        else:
            entry["phase"] = {"path": str(phase_path), "available": False}
        if label.endswith("_pinn"):
            if not phase_path.exists():
                raise FileNotFoundError(f"{label} 相位盘缺失：{phase_path}")
            ctrl = panel_to_control(np.load(phase_path, allow_pickle=False))
            gray = np.load(gray_path, allow_pickle=False)
            decoded = panel_to_control(gray.astype(np.float64) * (2 * np.pi / GRAY_FOR_2PI))
            err = wrap_error(decoded[:150], ctrl[:150])
            entry["decode_roundtrip_max_error_rad"] = err
            ok = bool(ok and err <= (2 * np.pi / GRAY_FOR_2PI) + 1e-9)
        entry["pass"] = ok
        result["plates"][label] = entry
        result["pass"] = bool(result["pass"] and entry["pass"])
    check_path = out / "check.json"
    check_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    logger_print(f"check {'PASS' if result['pass'] else 'FAIL'}：{check_path}")
    return result


def freeze_one(flat: np.ndarray, xy: np.ndarray, spot: Any, args: Any,
               objectives: dict[str, ShapeObjective]) -> dict[str, Any]:
    """逐帧冻结分母：与 legacy._freeze_denominators 同口径，目标可任意命名。"""
    total = float(np.asarray(flat, dtype=np.float64).sum())
    cx, cy = float(spot.centroid_x), float(spot.centroid_y)
    sampled = legacy._sample_window(flat, xy)
    means: dict[str, float] = {}
    for shape, objective in objectives.items():
        core_vals = sampled[objective.core]
        if core_vals.size == 0:
            raise ValueError(f"{shape}: 冻结核心掩膜为空")
        value = float(core_vals.mean())
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{shape}: 平场核心均值非法 {value}")
        means[shape] = value
    return {
        "total_energy": total,
        "flat_core_mean_by_shape": means,
        "flat_centroid_xy": [cx, cy],
        "zero_order_radius_px": float(args.zero_order_radius),
        "dark_level_estimated": legacy._corner_dark_level(flat),
    }


def load_frozen_ex(capture: Path, factor: float, plates_dir: Path,
                   objectives: dict[str, ShapeObjective]) -> tuple[dict[str, Any], dict[str, Any]]:
    """从三帧平场冻结分母；口径与 analyze_machine_v4.load_frozen 一致。"""
    args = SimpleNamespace(
        zero_order_radius=40.0,
        plates_dir=str(plates_dir),
        target_centre=(1654.8, 1107.1),
        target_side=600.0,
    )
    xy_path = plates_dir / "camera_xy.npy"
    xy = np.load(xy_path, allow_pickle=False)
    rows = json.loads((capture / "capture_manifest.json").read_text(encoding="utf-8"))
    flat_paths = [Path(r["path"]) for r in rows["frames"] if r["label"].startswith("flat_")]
    if len(flat_paths) != 3:
        raise ValueError("v4 平场门禁帧必须恰好 3 帧")
    per_frame = []
    for p in flat_paths:
        path = p if p.is_absolute() else ROOT / p
        arr = np.load(path, allow_pickle=False)
        per_frame.append(freeze_one(arr, xy, legacy._measure_spot(arr), args, objectives))
    frozen = {
        "total_energy": float(np.median([f["total_energy"] for f in per_frame])) * factor,
        "flat_core_mean_by_shape": {
            shape: float(np.median([f["flat_core_mean_by_shape"][shape] for f in per_frame])) * factor
            for shape in objectives
        },
        "flat_centroid_xy": list(np.median(
            np.asarray([f["flat_centroid_xy"] for f in per_frame], dtype=np.float64), axis=0)),
        "zero_order_radius_px": 40.0,
        "dark_level_estimated": float(np.median(
            [f["dark_level_estimated"] for f in per_frame])) * factor,
    }
    provenance = {
        "camera_xy_path": str(xy_path),
        "camera_xy_sha256": sha256(xy_path),
        "plates_dir": str(plates_dir),
        "flat_frame_sha256": [sha256(p if p.is_absolute() else ROOT / p) for p in flat_paths],
        "extrapolation_factor": factor,
    }
    return frozen, provenance


def joint_win(candidate: dict[str, float], reference: dict[str, float]) -> bool:
    return bool(
        candidate["ee_roi"] > reference["ee_roi"]
        and candidate["cv"] < reference["cv"]
        and candidate["target_pearson"] > reference["target_pearson"]
    )


def median_of(rows: list[dict[str, Any]], key: str) -> float:
    return float(np.median([r["metrics"][key] for r in rows]))


METRIC_KEYS = ("ee_roi", "cv", "target_pearson")


def replay(capture: Path, plates_dir: Path, out: Path) -> dict[str, Any]:
    """只用既有真实帧做只读重放：形状 × 方法分别取中位数，不混形状、不重算分母。"""
    capture = Path(capture).resolve()
    plates_dir = Path(plates_dir).resolve()
    cfg = json.loads((capture / "frozen_config.json").read_text(encoding="utf-8"))
    factor = float(cfg["flat_extrapolation_factor"])
    exposure, flat_exp = float(cfg["exposure_ms"]), float(cfg["flat_exposure_ms"])
    if abs(factor - exposure / flat_exp) > 1e-9 * max(1.0, factor):
        raise ValueError(f"冻结系数 {factor} 与 E_new/E_flat_new={exposure / flat_exp} 不一致")

    xy = np.load(plates_dir / "camera_xy.npy", allow_pickle=False)
    objectives = {s: ShapeObjective(np.load(plates_dir / f"target_{s}.npy", allow_pickle=False))
                  for s in ("cross", "star")}
    frozen, provenance = load_frozen_ex(capture, factor, plates_dir, objectives)

    rows = json.loads((capture / "capture_manifest.json").read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = []
    sha_count = sha_bad = 0
    for row in rows["frames"]:
        label = row["label"]
        path = Path(row["path"])
        path = path if path.is_absolute() else ROOT / path
        if label.startswith(("flat_", "flatlin_")) or "_" not in label:
            continue
        actual = sha256(path)
        sha_count += 1
        sha_bad += int(actual != row["sha256"])
        shape = "cross" if label.startswith("cross_") else "star"
        method = label.rsplit("_", 1)[0].split("_", 1)[1]
        repeat = int(label.rsplit("_", 1)[1])
        if shape not in objectives:
            raise ValueError(f"帧 {label} 的目标 {shape} 没有冻结掩膜")
        frame = np.load(path, allow_pickle=False)
        metrics = legacy._group_metrics(frame, xy, objectives[shape], frozen, shape)
        records.append({
            "label": label, "shape": shape, "method": method, "repeat": repeat,
            "exposure_ms": row["exposure_ms"], "sha256": actual, "metrics": metrics,
        })

    methods = tuple(m for m in GOLD_METHODS if any(r["method"] == m for r in records))
    grouped = {m: [r for r in records if r["method"] == m] for m in methods}
    group_table: dict[str, dict[str, Any]] = {}
    for shape in sorted({r["shape"] for r in records}):
        shape_rows = {m: [r for r in grouped[m] if r["shape"] == shape] for m in methods}
        ref_rows = shape_rows.get("transfer") or []
        ref_med = ({k: median_of(ref_rows, k) for k in METRIC_KEYS} if ref_rows else None)
        table: dict[str, Any] = {}
        for m in methods:
            if not shape_rows[m]:
                continue
            med = {k: median_of(shape_rows[m], k) for k in METRIC_KEYS}
            entry: dict[str, Any] = dict(med)
            entry["n"] = len(shape_rows[m])
            if m == "transfer":
                entry["beats_transfer_joint"] = None
                entry["role"] = "参照组"
            elif ref_med is None:
                entry["beats_transfer_joint"] = None
                entry["reason"] = "该形状缺 transfer 参照帧，联合胜出不可判定"
            else:
                entry["beats_transfer_joint"] = joint_win(med, ref_med)
            table[m] = entry
        group_table[shape] = table
    pair_index = {(r["shape"], r["repeat"]): r for r in grouped.get("transfer", [])}
    instance_wins: dict[str, Any] = {}
    for method in methods:
        if method == "transfer":
            continue
        pairs = []
        for r in grouped[method]:
            ref = pair_index.get((r["shape"], r["repeat"]))
            if ref is None:
                continue
            pairs.append({
                "label": r["label"],
                "win": joint_win(r["metrics"], ref["metrics"]),
                "ee_up": bool(r["metrics"]["ee_roi"] > ref["metrics"]["ee_roi"]),
                "cv_down": bool(r["metrics"]["cv"] < ref["metrics"]["cv"]),
                "pearson_up": bool(r["metrics"]["target_pearson"] > ref["metrics"]["target_pearson"]),
            })
        instance_wins[method] = {
            "total": len(pairs), "joint_wins": sum(p["win"] for p in pairs),
        }


    measures = {
        r["label"]: {
            "shape": r["shape"], "method": r["method"], "repeat": r["repeat"],
            "exposure_ms": r["exposure_ms"], "sha256": r["sha256"],
            **{k: r["metrics"][k] for k in METRIC_KEYS},
        }
        for r in records
    }
    verdict = {
        "criteria": "ee_roi↑ 且 cv↓ 且 target_pearson↑ 三项同时优于同形状 transfer 中位数",
        "reference_method": "transfer",
        "per_shape": group_table,
        "any_shape_beats_transfer": any(
            v.get("beats_transfer_joint") is True
            for shape_table in group_table.values() for v in shape_table.values()),
        "covered_shapes": sorted(group_table),
        "upstream_targets_without_measured_frames": ["dt", "star(upstream)"],
        "note": (
            "只覆盖主仓库 cross / star 两形状的既有实测帧；上游 DT、上游星形目标、"
            "以及 PINN 灰度盘在机上从未显示过，四目标胜出结论无从判定。"
        ),
    }
    result: dict[str, Any] = {
        "stage": "replay",
        "utc": now_utc(),
        "source_label": "measured (12-14 formal_capture)，只读重放",
        "capture_dir": str(capture),
        "config_sha256": sha256(capture / "frozen_config.json"),
        "plates_dir": str(plates_dir),
        "exposure_ms": exposure,
        "flat_exposure_ms": flat_exp,
        "extrapolation_factor": factor,
        "frozen_denominators": frozen,
        "provenance": provenance,
        "metric_source": cfg.get("metric_source"),
        "sha_verify": {"count": sha_count, "bad": sha_bad},
        "table_frozen_criteria": measures,
        "group_table_by_shape": group_table,
        "instance_joint_wins": instance_wins,
        "verdict": verdict,
        "negative_result_disclosure": (
            "分母按平场曝光线性外推到整形帧曝光，未做背景扣除；"
            "三指标为 12-14 冻结口径，扣零级 / 扣背景诊断只并列展示，不构成翻案。"
        ),
    }
    out.mkdir(parents=True, exist_ok=True)
    path = out / "replay.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    logger_print(f"replay 写出 {path}")
    return result


def _render_at_phase(forward: Any, phase: np.ndarray, nu: Any, params: Any) -> np.ndarray:
    """同一冻结前向在给定相位上的相机窗渲染（模拟帧来源唯一，可复现）。"""
    import torch
    from target_phase_net_20261214 import core as netcore

    grid = int(np.asarray(phase).shape[0])
    tensor = torch.as_tensor(np.asarray(phase, dtype=np.float32))
    with torch.no_grad():
        out = netcore.render(forward, tensor, nu, params=params, grid=grid)
    return out.detach().cpu().numpy().astype(np.float64)


def offline_pipeline(targets: tuple[str, ...], out: Path) -> dict[str, Any]:
    """冻结探针相位 → 台架前向 → 模拟帧 → 冻结三指标；纯离线体模，不是实测。"""
    from target_phase_net_20261214 import core as netcore

    out = Path(out)
    probe = probe_plate_record()
    if not probe["pass"]:
        raise RuntimeError("探针盘未通过 SHA 校验，离线 pipeline 拒绝运行：" + probe["reason"])

    manifest = json.loads((OUT_DIR / "targets" / "manifest.json").read_text(encoding="utf-8"))
    unknown = [t for t in targets if t not in manifest["targets"]]
    if unknown:
        raise ValueError(f"目标 {unknown} 没有冻结 600px 掩膜，先跑 freeze-targets")

    # 模拟帧用 12-14 冻结板型：192×192 窗、800 px 跨度、同一冻结分母口径。
    xy = netcore.camera_window()
    params = netcore.load_base_parameters()
    forward = netcore.build_forward(params, xy, device="cpu")
    fit = json.loads(NUISANCE_FIT.read_text(encoding="utf-8"))
    nu = netcore.Nuisance(**{k: (tuple(v) if isinstance(v, list) else v)
                             for k, v in fit["nuisance"].items()})
    probe_model = np.load(PROBE_PLATE_DIR / "model_phase.npy", allow_pickle=False)
    if probe_model.shape != (GRID, GRID):
        raise ValueError(f"探针模型相位形状 {probe_model.shape} 与控制网格 ({GRID}, {GRID}) 不符")
    sim_np = _render_at_phase(forward, probe_model, nu, params)
    # 零假设基线：同一前向、同一 nuisance 下的**零相位**帧（不是缺失灰盘，也不是 blaze 比值）。
    null_np = _render_at_phase(forward, np.zeros_like(probe_model), nu, params)

    total_energy = float(sim_np.sum())
    frozen: dict[str, Any] = {
        "total_energy": total_energy,
        "flat_core_mean_by_shape": {},
        "flat_centroid_xy": list(netcore.TARGET_CENTRE),
        "zero_order_radius_px": 40.0,
        "dark_level_estimated": 0.0,
        "zero_order_xy": list(netcore.ZERO_ORDER_CENTRE_XY),
    }

    per_target: dict[str, Any] = {}
    for name in targets:
        path = OUT_DIR / "targets" / manifest["targets"][name]["file"]
        full = np.load(path, allow_pickle=False)
        if tuple(full.shape) != tuple(netcore.CCD_SHAPE):
            raise ValueError(f"{name} 掩膜形状 {full.shape} 与冻结 CCD 形状 {netcore.CCD_SHAPE} 不符")
        window = np.asarray(legacy._sample_window(full, xy), dtype=np.float32)
        objective = ShapeObjective(window)
        if not objective.box.any():
            raise ValueError(f"{name} 目标在 800 px 软件窗内没有能量")
        core_mean = float(sim_np[objective.core].mean())
        frozen["flat_core_mean_by_shape"][name] = core_mean
        per_target[name] = {
            "metrics": netcore.frozen_metrics(sim_np, window, denominator=total_energy,
                                              core_denominator=core_mean),
            "target_sha256": manifest["targets"][name]["sha256"],
            "target_area_px": float(window.sum()),
        }

    zero = legacy._energy_in_disc(sim_np, netcore.ZERO_ORDER_CENTRE_XY[0],
                                  netcore.ZERO_ORDER_CENTRE_XY[1], 40.0)
    null_total = float(null_np.sum())
    null_window = {}
    for name in targets:
        path = OUT_DIR / "targets" / manifest["targets"][name]["file"]
        window = np.asarray(legacy._sample_window(
            np.load(path, allow_pickle=False), xy), dtype=np.float32)
        objective = ShapeObjective(window)
        null_window[name] = {
            "metrics": netcore.frozen_metrics(
                null_np, window, denominator=null_total,
                core_denominator=float(null_np[objective.core].mean())),
            "denominator_total_energy": null_total,
        }
    result = {
        "stage": "offline-pipeline",
        "utc": now_utc(),
        "source_label": "simulated_frozen_forward（12-14 冻结前向 + nuisance 拟合），不是实测帧",
        "probe_plate_pass": probe["pass"],
        "probe_phase_sha256": sha256(PROBE_PLATE_DIR / "phase_rad.npy"),
        "camera_window": {
            "grid": netcore.CAMERA_GRID, "span_px": netcore.WINDOW_SPAN_PX,
            "centre_xy": list(netcore.TARGET_CENTRE),
            "camera_xy_sha256": hashlib.sha256(np.ascontiguousarray(xy).tobytes()).hexdigest(),
        },
        "nuisance_source": {"path": str(NUISANCE_FIT), "sha256": sha256(NUISANCE_FIT)},
        "frozen_denominators": frozen,
        "zero_order_fraction": float(zero / max(total_energy, 1e-12)),
        "simulated_frame_sha256": hashlib.sha256(np.ascontiguousarray(
            sim_np, dtype=np.float64).tobytes()).hexdigest(),
        "simulated_frame_shape": list(sim_np.shape),
        "targets_requested": list(targets),
        "per_target": per_target,
        "zero_hypothesis": {
            "definition": (
                "同一冻结前向 / 同一 nuisance 下的零相位帧作为同帧基线；"
                "不引用任何缺失灰盘、不把 blaze 当基线、不与实测帧混算"
            ),
            "zero_phase_frame_sha256": hashlib.sha256(
                np.ascontiguousarray(null_np, dtype=np.float64).tobytes()).hexdigest(),
            "zero_order_fraction_in_probe_frame": float(zero / max(total_energy, 1e-12)),
            "per_target": null_window,
        },
        "diagnostics_only": [
            "ee_roi_light / core_cv_light（扣台基）、zero_order_fraction、blaze 比值只作诊断列，不翻案。",
        ],
        "negative_result_disclosure": (
            "该链路是离线体模：相位取自冻结探针盘、帧由冻结前向渲染，与真实光路无因果保证；"
            "任何据此得出的四目标胜出结论都不成立，实机判定必须以上机实测帧为准。"
        ),
    }
    out.mkdir(parents=True, exist_ok=True)
    path = out / "offline_pipeline.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    logger_print(f"offline-pipeline 写出 {path}")
    return result


def evaluate(capture: Path, plates_dir: Path, out: Path,
             targets: dict[str, Path] | None = None) -> dict[str, Any]:
    """用冻结口径复算三指标；对黄金样本强制逐位比对（group_medians 为跨形状汇总，仅校验用）。"""
    capture = Path(capture).resolve()
    plates_dir = Path(plates_dir).resolve()
    cfg = json.loads((capture / "frozen_config.json").read_text(encoding="utf-8"))
    factor = float(cfg["flat_extrapolation_factor"])
    exposure, flat_exp = float(cfg["exposure_ms"]), float(cfg["flat_exposure_ms"])
    if abs(factor - exposure / flat_exp) > 1e-9 * max(1.0, factor):
        raise ValueError(f"冻结系数 {factor} 与 E_new/E_flat_new={exposure / flat_exp} 不一致")

    xy = np.load(plates_dir / "camera_xy.npy", allow_pickle=False)
    objectives = {s: ShapeObjective(np.load(plates_dir / f"target_{s}.npy", allow_pickle=False))
                  for s in ("cross", "star")}
    frozen, provenance = load_frozen_ex(capture, factor, plates_dir, objectives)

    rows = json.loads((capture / "capture_manifest.json").read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = []
    sha_count = sha_bad = 0
    for row in rows["frames"]:
        label = row["label"]
        path = Path(row["path"])
        path = path if path.is_absolute() else ROOT / path
        if label.startswith(("flat_", "flatlin_")) or "_" not in label:
            continue
        actual = sha256(path)
        sha_count += 1
        sha_bad += int(actual != row["sha256"])
        shape = "cross" if label.startswith("cross_") else "star"
        method = label.rsplit("_", 1)[0].split("_", 1)[1]
        repeat = int(label.rsplit("_", 1)[1])
        if shape not in objectives:
            raise ValueError(f"帧 {label} 的目标 {shape} 没有冻结掩膜")
        frame = np.load(path, allow_pickle=False)
        metrics = legacy._group_metrics(frame, xy, objectives[shape], frozen, shape)
        records.append({
            "label": label, "shape": shape, "method": method, "repeat": repeat,
            "exposure_ms": row["exposure_ms"], "sha256": actual, "metrics": metrics,
        })

    methods = tuple(m for m in GOLD_METHODS if any(r["method"] == m for r in records))
    grouped = {m: [r for r in records if r["method"] == m] for m in methods}
    medians = {m: {k: median_of(grouped[m], k) for k in METRIC_KEYS} for m in methods}
    reference = medians.get("transfer")
    group_joint_win = ({m: joint_win(medians[m], reference)
                        for m in methods if m != "transfer" and reference})
    result: dict[str, Any] = {
        "capture_dir": str(capture),
        "config_sha256": sha256(capture / "frozen_config.json"),
        "exposure_ms": exposure,
        "flat_exposure_ms": flat_exp,
        "extrapolation_factor": factor,
        "frozen_denominators": frozen,
        "provenance": provenance,
        "metric_source": cfg.get("metric_source"),
        "negative_result_disclosure": (
            "分子帧曝光 E_new 与平场分母曝光 E_flat_new 不同；"
            "分母由 E_flat_new 线性外推到 E_new，未做背景扣除。"
        ),
        "sha_verify": {"count": sha_count, "bad": sha_bad},
        "group_medians": medians,
        "group_joint_win": group_joint_win,
        "records": records,
    }
    gold_check = compare_gold(result)
    result["gold_check"] = gold_check
    out.mkdir(parents=True, exist_ok=True)
    result_path = out / "analysis_recomputed.json"
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    logger_print(f"evaluate 写出 {result_path}；gold_check={gold_check['status']}")
    if gold_check["status"] == "FAIL":
        raise ValueError("黄金样本复算与 analysis_v4.json 不一致：" + json.dumps(gold_check, ensure_ascii=False))
    return result


def compare_gold(result: dict[str, Any]) -> dict[str, Any]:
    """12-14 黄金样本强制逐位比对；非黄金样本返回 SKIP。"""
    if not FROZEN_ANALYSIS.exists() or Path(result["capture_dir"]) != FORMAL_CAPTURE:
        return {"status": "SKIP", "reason": "非 12-14 黄金样本"}
    gold = json.loads(FROZEN_ANALYSIS.read_text(encoding="utf-8"))
    diffs: list[str] = []
    for key in ("exposure_ms", "flat_exposure_ms", "extrapolation_factor"):
        if result[key] != gold[key]:
            diffs.append(f"{key}: {result[key]} != {gold[key]}")
    for method in GOLD_METHODS:
        for metric in ("ee_roi", "cv", "target_pearson"):
            a, b = result["group_medians"][method][metric], gold["group_medians"][method][metric]
            if a != b:
                diffs.append(f"{method}.{metric}: {a!r} != {b!r}")
    if result["group_joint_win"] != gold["group_joint_win"]:
        diffs.append("group_joint_win 不一致")
    if result["sha_verify"] != gold["sha_verify"]:
        diffs.append("sha_verify 不一致")
    for key in ("total_energy", "zero_order_radius_px", "flat_centroid_xy"):
        if result["frozen_denominators"][key] != gold["frozen_denominators"][key]:
            diffs.append(f"frozen.{key} 不一致")
    for shape in ("cross", "star"):
        a = result["frozen_denominators"]["flat_core_mean_by_shape"][shape]
        b = gold["frozen_denominators"]["flat_core_mean_by_shape"][shape]
        if a != b:
            diffs.append(f"frozen.flat_core_mean.{shape}: {a!r} != {b!r}")
    return {
        "status": "PASS" if not diffs else "FAIL",
        "compared": "analysis_v4.json group_medians / group_joint_win / sha_verify / frozen_denominators",
        "diffs": diffs,
    }


def probe_plate_record() -> dict[str, Any]:
    """定位并逐字节校验六步光路探测探针盘（只读，不占设备）。

    探针盘的真实位置在 ``PROBE_PLATE_DIR``；冻结 manifest 记录的是同一组字节的
    目标路径。两者 SHA 一致即视为恢复，不复制、不改写。
    """
    manifest_path = FROZEN_PROBE_MANIFEST
    rec: dict[str, Any] = {
        "manifest": str(manifest_path),
        "dir": str(PROBE_PLATE_DIR),
        "legacy_manifest_registered": str(LEGACY_PROBE_MANIFEST),
        "legacy_manifest_present": LEGACY_PROBE_MANIFEST.exists(),
        "files": {},
        "pass": False,
        "reason": "",
    }
    if not manifest_path.exists():
        rec["reason"] = f"六步光路探测探针盘 manifest 缺失：{manifest_path}"
        return rec
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = manifest.get("files", {})
    if not expected:
        rec["reason"] = "探针盘 manifest 未登记任何文件"
        return rec
    bad: list[str] = []
    for name, item in expected.items():
        path = PROBE_PLATE_DIR / name
        entry: dict[str, Any] = {"path": str(path), "exists": path.exists()}
        if path.exists():
            actual = sha256(path)
            entry["sha256"] = actual
            entry["expected_sha256"] = item["sha256"]
            if actual != item["sha256"]:
                bad.append(f"{name} SHA 不符（{actual[:12]} != {item['sha256'][:12]}）")
        else:
            bad.append(f"{name} 缺失")
        rec["files"][name] = entry
    rec["pass"] = not bad
    rec["reason"] = "探针盘已恢复并通过 SHA 校验" if not bad else "探针盘未恢复：" + "；".join(bad)
    return rec


def _preflight_status() -> dict[str, Any]:
    """只读上机前置门 JSON；缺失或未通过都记为阻断，不静默放行。"""
    path = PREFLIGHT_PATH
    entry: dict[str, Any] = {
        "path": str(path),
        "exists": path.exists(),
        "verdict": None,
        "hard_fail": [],
        "not_evaluable": [],
        "pass": False,
        "reason": "",
    }
    if not path.exists():
        entry["reason"] = f"缺少上机前置门结果: {path}"
        return entry
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        entry["reason"] = f"上机前置门结果不可读: {exc}"
        return entry
    entry["verdict"] = data.get("verdict")
    entry["hard_fail"] = data.get("hard_fail") or []
    entry["not_evaluable"] = data.get("not_evaluable") or []
    entry["pass"] = data.get("verdict") == "PASS" and not entry["hard_fail"] and not entry["not_evaluable"]
    if not entry["pass"]:
        entry["reason"] = (
            f"上机前置门未通过: verdict={entry['verdict']!r}, "
            f"hard_fail={entry['hard_fail']!r}, not_evaluable={entry['not_evaluable']!r}"
        )
    return entry


def capture_status(plan_path: Path, execute: bool, device_release: bool, confirm: str) -> dict[str, Any]:
    """只读校验 plan + 设备锁 + 上机前置门，构造 12-14 冻结链命令；默认不占设备。"""
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    if plan.get("device_release") is not False:
        raise ValueError("plan 必须保持 device_release=false，由用户显式放行")
    if len(plan.get("plates", {})) != 6:
        raise ValueError("六盘 plan 要求恰好 6 盘")
    for label, item in plan["plates"].items():
        gray_path = Path(item["gray_path"])
        if not gray_path.exists() or not sha256(gray_path).startswith(item["gray_sha256"]):
            raise ValueError(f"盘 {label} 缺失或 SHA 不符")
    from ao_shaping.tools.kernels.device_mutex import DeviceLock

    lock = DeviceLock.default("bench")
    status = {
        "plan": str(plan_path),
        "plan_sha256": sha256(plan_path),
        "lock_held": bool(lock.is_locked()),
        "lock_holder": lock.holder() if lock.is_locked() else None,
        "device_release": device_release,
        "execute": execute,
        "confirm": confirm,
        "commands": [],
        "blockers": [],
    }
    py = sys.executable
    probe_dir = OUT_DIR / "probe_observe"
    formal_dir = OUT_DIR / "formal_capture"
    probe = probe_plate_record()
    status["probe_plate"] = probe
    if not probe["pass"]:
        status["blockers"].append(probe["reason"])
    preflight = _preflight_status()
    status["preflight"] = preflight
    if not preflight["pass"]:
        status["blockers"].append(preflight["reason"])
    gray_arg = probe["files"].get("gray993.npy", {}).get("path", "<FROZEN_PROBE_GRAY>")
    grid_arg = probe["files"].get("model_phase.npy", {}).get("path", "<FROZEN_PROBE_GRID>")
    status["commands"] = [
        f"{py} scripts/slm/target_phase_net_20261214/machine_capture.py observe --out {probe_dir} "
        f'--probe-gray "{gray_arg}" --probe-grid "{grid_arg}"',
        f"{py} scripts/slm/target_phase_net_20261214/machine_capture_v4.py compare --out {formal_dir} "
        f"--plan {plan_path} --flat-exposure-ms 0.022 --repeats 5",
    ]
    if status["lock_held"]:
        status["blockers"].append(f"设备锁被占用：{status['lock_holder']}")
    if execute:
        if not device_release or confirm != "RUN":
            status["blockers"].append("实机执行需同时提供 --device-release 与 --confirm RUN")
        status["status"] = "BLOCKED" if status["blockers"] else "READY"
    else:
        status["status"] = "DRY_RUN"
    return status


def logger_print(message: str) -> None:
    from loguru import logger

    logger.info(message)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)

    p_gen = sub.add_parser("generate", help="离线生成 PINN 灰度盘 + plan")
    p_gen.add_argument("--targets", nargs="+", default=["dt", "star"], choices=list(TARGET_SPECS))
    p_gen.add_argument("--out", type=Path, default=OUT_DIR)

    p_tgt = sub.add_parser("freeze-targets", help="把上游 DT / 星形目标按冻结几何落到 CCD 网格并登记 SHA256")
    p_tgt.add_argument("--targets", nargs="+", default=["dt", "star"], choices=list(TARGET_SPECS))
    p_tgt.add_argument("--out", type=Path, default=OUT_DIR)

    p_check = sub.add_parser("check", help="校验盘与 plan")
    p_check.add_argument("--plan", type=Path, default=OUT_DIR / "comparison_plan.json")
    p_check.add_argument("--out", type=Path, default=OUT_DIR)

    p_capture = sub.add_parser("capture", help="plan 校验 + 设备只读检查 + 命令构造（默认 dry-run）")
    p_capture.add_argument("--plan", type=Path, default=OUT_DIR / "comparison_plan.json")
    p_capture.add_argument("--execute", action="store_true")
    p_capture.add_argument("--device-release", action="store_true")
    p_capture.add_argument("--confirm", default="")

    p_eval = sub.add_parser("evaluate", help="冻结三指标复算")
    p_eval.add_argument("--capture-dir", type=Path, default=FORMAL_CAPTURE)
    p_eval.add_argument("--plates-dir", type=Path, default=PLATES_DIR)
    p_eval.add_argument("--out", type=Path, default=OUT_DIR / "evaluation")
    p_eval.add_argument("--targets-json", type=Path, default=None,
                        help="可选：目标名 → 401×401 掩膜 npy 路径的 JSON")

    p_replay = sub.add_parser("replay", help="既有真实帧只读重放：形状 × 方法冻结三指标表")
    p_replay.add_argument("--capture-dir", type=Path, default=FORMAL_CAPTURE)
    p_replay.add_argument("--plates-dir", type=Path, default=PLATES_DIR)
    p_replay.add_argument("--out", type=Path, default=OUT_DIR / "replay")

    p_off = sub.add_parser("offline-pipeline",
                           help="冻结探针相位 → 台架前向 → 模拟帧 → 冻结三指标（离线体模）")
    p_off.add_argument("--targets", nargs="+", default=["dt", "star"], choices=list(TARGET_SPECS))
    p_off.add_argument("--out", type=Path, default=OUT_DIR / "offline_pipeline")

    args = parser.parse_args(argv)
    if args.stage == "generate":
        generate(args.targets, args.out)
    elif args.stage == "freeze-targets":
        freeze_targets(args.targets, args.out)
    elif args.stage == "check":
        result = check(args.plan, args.out)
        return 0 if result["pass"] else 1
    elif args.stage == "capture":
        status = capture_status(args.plan, args.execute, args.device_release, args.confirm)
        print(json.dumps(status, ensure_ascii=False, indent=2))
        return 0 if status["status"] != "BLOCKED" else 2
    elif args.stage == "evaluate":
        targets = None
        if args.targets_json is not None:
            targets = {k: Path(v) for k, v in json.loads(
                Path(args.targets_json).read_text(encoding="utf-8")).items()}
        evaluate(args.capture_dir, args.plates_dir, args.out, targets)
    elif args.stage == "replay":
        replay(args.capture_dir, args.plates_dir, args.out)
    elif args.stage == "offline-pipeline":
        offline_pipeline(tuple(args.targets), args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
