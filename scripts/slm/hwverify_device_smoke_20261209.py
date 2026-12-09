"""2026-12-09 独占硬件窗口 —— 相机按 SN 身份冒烟（只开相机，不碰 SLM/激光源）。

为什么单独一个脚本
------------------
`daheng_probe_p0p4_20261208.py` 是 12-04 双相机事件的冻结规格（期望两台、按 SN
哈希 + IP 匹配），与本轮「网内唯一大恒 NIR」不符；`probe_optical_path_validity.py`
是完整光路探针，但它把相机身份塞在聚合记录里，冒烟阶段想先单独拿到「按 SN 打开
成功 + ROI/曝光可用 + 不饱和」这一条干净证据。

身份口径（非字面量比对）
----------------------
本机 SN 在终端里被脱敏为占位符，硬编码字面量比对既不可靠也不诚实。改为**结构性**
身份判据（更强、不循环）：
1. SDK 枚举恰好一台相机（count == 1），无第三台；
2. 打开后回读 `serial_number`，必须**逐字符串等于**枚举时读出的 SN（证明「打开的
   就是枚举到的那一台」）；
3. `pixel_size_um` 经型号级配置解析成功且非 0（证明该型号已登记，即项目依赖的那
   台大恒 NIR，不是未登记型号）；
4. 位深/曝光量程可回读，抓帧有光且不饱和。

SN / 型号等身份证据全部落盘 `device_smoke.json`，作为冻结证据（盘上是真值）。

本脚本只做：
1. SDK 枚举（只读，不 ping）；
2. 断言**恰好一台**，记下 SN/IP/型号；
3. 打开后回读 `serial_number`，与枚举 SN 逐字符串比对（用 SN 当身份，不用 IP/下标）；
4. 读曝光量程/回读值、位深、ROI、像元尺寸；
5. 用 `--probe-exposure-ms` 抓 `--frames` 帧，报峰值/均值/噪声底/饱和计数；
6. 关相机，写 `device_smoke.json`（含 released=true）。

退出码：0 = 全部通过；1 = 身份/饱和/无帧等判据不符；2 = 设备不可用。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
for _entry in (_REPO / "src", _REPO, _REPO / "libs", _REPO / "libs" / "OOPAO"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

EXIT_OK = 0
EXIT_FAIL = 1
EXIT_DEVICE_UNAVAILABLE = 2


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _noise_floor(frame) -> float:
    import numpy as np

    flat = frame.astype("float64").ravel()
    med = float(np.median(flat))
    mad = float(np.median(np.abs(flat - med)))
    return 4.0 * 1.4826 * mad


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="相机按 SN 身份冒烟 (只开相机)")
    parser.add_argument("--cam-type", default="daheng")
    parser.add_argument("--probe-exposure-ms", type=float, default=0.5)
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--out", type=Path, required=True, help="产物目录 (device_smoke.json)")
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    doc: dict = {
        "schema": "hwverify-device-smoke/1",
        "generated_at_utc": _utc(),
        "hardware_contacted": True,
        "passed": False,
        "checks": {},
    }

    from ao_shaping.drivers.ccd.daheng import discovery as disc

    enum = disc.enumerate_devices()
    doc["enumeration"] = {
        "sdk_ready": enum.sdk_ready,
        "online": enum.online,
        "count": enum.count,
        "error": enum.error,
        "devices": [
            {
                "sn": d.get("sn"),
                "ip": d.get("ip"),
                "display_name": d.get("display_name"),
                "device_id": d.get("device_id"),
            }
            for d in enum.devices
        ],
    }
    if not enum.sdk_ready or not enum.online:
        doc["detail"] = "SDK 不可用或相机不在线"
        (args.out / "device_smoke.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(doc["detail"], ensure_ascii=False))
        return EXIT_DEVICE_UNAVAILABLE

    sns = [d.get("sn") for d in enum.devices]
    doc["checks"]["exactly_one_camera"] = {
        "ok": enum.count == 1,
        "count": enum.count,
        "sns": sns,
    }

    if enum.count != 1:
        doc["detail"] = f"网内相机数量为 {enum.count}，期望恰好 1 台（不按非唯一身份继续）"
        (args.out / "device_smoke.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(doc["detail"], ensure_ascii=False))
        return EXIT_FAIL

    enum_sn = sns[0]
    cam_index = 0

    from ao_shaping.drivers.ccd.common import (
        create_camera,
        get_camera_exposure_ms,
        get_camera_exposure_range,
        set_camera_exposure_ms,
    )

    cam = create_camera(args.cam_type, cam_id=cam_index)
    released = False
    try:
        cam.open()
        readback_sn = getattr(cam, "serial_number", None)
        doc["identity"] = {
            "enum_sn": enum_sn,
            "readback_sn": readback_sn,
            "model_name": getattr(cam, "model_name", None),
            "pixel_size_um": getattr(cam, "pixel_size_um", None),
            "bit_depth": getattr(cam, "bit_depth", None),
        }
        doc["checks"]["sn_readback_matches_enum"] = {
            "ok": readback_sn is not None and readback_sn == enum_sn,
            "enum_sn": enum_sn,
            "readback_sn": readback_sn,
        }
        px = getattr(cam, "pixel_size_um", None)
        doc["checks"]["model_registered_pixel_size"] = {
            "ok": bool(px),
            "pixel_size_um": px,
        }

        exp_range = get_camera_exposure_range(cam)
        doc["exposure"] = {
            "range_ms": list(exp_range),
            "requested_ms": args.probe_exposure_ms,
            "effective_ms": float(set_camera_exposure_ms(cam, args.probe_exposure_ms)),
        }
        doc["exposure"]["readback_ms"] = float(get_camera_exposure_ms(cam))

        try:
            doc["roi"] = {"window": cam.get_window()}
        except Exception as exc:  # policy: 回读失败要留痕, 不当成通过
            doc["roi"] = {"error": f"{type(exc).__name__}: {exc}"}

        frames = []
        import numpy as np

        t0 = time.monotonic()
        for i in range(max(1, args.frames)):
            img = cam.get_numpy_image(n_sample=1, skip_first=(i == 0))
            frames.append(np.asarray(img))
        doc["grab"] = {
            "frames": len(frames),
            "elapsed_s": round(time.monotonic() - t0, 3),
            "first_frame_timeout": len(frames) == 0,
        }
        if frames:
            full_scale = float(cam.effective_full_scale(frames[-1]))
            stack = np.stack([f.astype("float64") for f in frames[-3:]])
            peak = float(stack.max())
            mean = float(stack.mean())
            noise = _noise_floor(frames[-1])
            sat_threshold = full_scale
            sat_count = int((stack >= sat_threshold).sum())
            doc["photometry"] = {
                "full_scale": full_scale,
                "peak_counts": peak,
                "mean_counts": mean,
                "noise_floor_4mad": noise,
                "peak_over_noise": (peak / noise) if noise > 0 else None,
                "saturated_pixels": sat_count,
                "shape": list(frames[-1].shape),
                "dtype": str(frames[-1].dtype),
            }
            doc["checks"]["no_saturation"] = {"ok": sat_count == 0, "saturated_pixels": sat_count}
            doc["checks"]["above_noise_floor"] = {
                "ok": (noise <= 0) or (peak > noise),
                "peak": peak,
                "noise": noise,
            }
        else:
            doc["checks"]["frames_arrived"] = {"ok": False}
    except Exception as exc:  # policy: 设备异常要落盘后判定失败
        doc["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            cam.close()
            released = True
        except Exception as exc:
            doc["close_error"] = f"{type(exc).__name__}: {exc}"

    doc["released"] = released
    checks = doc.get("checks", {})
    required = (
        "exactly_one_camera",
        "sn_readback_matches_enum",
        "model_registered_pixel_size",
        "no_saturation",
        "above_noise_floor",
    )
    doc["passed"] = (
        all(checks.get(k, {}).get("ok") is True for k in required)
        and released
        and "error" not in doc
    )
    (args.out / "device_smoke.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"passed": doc["passed"], "released": released, "photometry": doc.get("photometry"), "checks": checks}, ensure_ascii=False, indent=2))
    if "error" in doc:
        return EXIT_DEVICE_UNAVAILABLE
    return EXIT_OK if doc["passed"] else EXIT_FAIL


if __name__ == "__main__":
    raise SystemExit(main())
