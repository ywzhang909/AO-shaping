"""storage 文本格式、原子写入与单相机语义测试（无 Qt / 无硬件）。"""

from __future__ import annotations

import numpy as np
import pytest

from ao_shaping.tools.dual_spot_fsm.storage import POSITION_HEADER, Storage
from ao_shaping.tools.dual_spot_fsm.types import POSITION_LIMIT


@pytest.fixture()
def storage(tmp_path):
    return Storage(tmp_path)


# ---- 图像 --------------------------------------------------------------
def test_save_load_image_roundtrip(storage):
    image = np.arange(6 * 5, dtype=np.uint8).reshape(5, 6)
    path = storage.upc_path("test.txt")
    assert storage.save_image(path, image)
    loaded = storage.load_image(path, (6, 5))
    assert loaded is not None
    assert np.array_equal(loaded, image)


def test_save_image_exact_layout(storage):
    image = np.arange(6 * 5, dtype=np.uint8).reshape(5, 6)
    path = storage.upc_path("test.txt")
    assert storage.save_image(path, image)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "6 5"
    assert lines[1] == "0 1 2 3 4 5"
    assert lines[5] == "24 25 26 27 28 29"


def test_save_image_uses_tmp_then_replace(storage):
    image = np.zeros((2, 2), dtype=np.uint8)
    path = storage.upc_path("test.txt")
    assert storage.save_image(path, image)
    assert path.exists()
    assert not path.with_name(path.name + ".tmp").exists()


def test_save_image_failure_leaves_no_tmp(storage, monkeypatch):
    image = np.zeros((2, 2), dtype=np.uint8)
    path = storage.upc_path("test.txt")

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(
        "ao_shaping.tools.dual_spot_fsm.storage.np.savetxt", boom
    )
    assert storage.save_image(path, image) is False
    assert not path.exists()
    assert not path.with_name(path.name + ".tmp").exists()


def test_save_image_rejects_bad_arrays(storage):
    path = storage.upc_path("test.txt")
    assert storage.save_image(path, None) is False
    assert storage.save_image(path, np.zeros((2, 2), dtype=np.uint16)) is False
    assert storage.save_image(path, np.zeros((2, 2, 1), dtype=np.uint8)) is False


def test_load_image_wrong_size(storage):
    storage.save_image(
        storage.upc_path("test.txt"), np.zeros((5, 6), dtype=np.uint8)
    )
    path = storage.upc_path("test.txt")
    assert storage.load_image(path, (4, 5)) is None
    assert storage.load_image(path, (6, 4)) is None


def test_load_image_extra_garbage(storage):
    path = storage.upc_path("test.txt")
    path.write_text("6 5\n" + " ".join(["0"] * 30) + " 9\n", encoding="utf-8")
    assert storage.load_image(path, (6, 5)) is None


def test_load_image_bad_values(storage):
    path = storage.upc_path("test.txt")
    path.write_text("6 5\n" + " ".join(["0"] * 29 + ["256"]), encoding="utf-8")
    assert storage.load_image(path, (6, 5)) is None

    path.write_text("6 5\n" + " ".join(["0"] * 29 + ["-1"]), encoding="utf-8")
    assert storage.load_image(path, (6, 5)) is None

    path.write_text("6 5\n" + " ".join(["0"] * 29 + ["x"]), encoding="utf-8")
    assert storage.load_image(path, (6, 5)) is None


def test_load_image_bad_header(storage):
    path = storage.upc_path("test.txt")
    path.write_text("0 5\n" + " ".join(["0"] * 30), encoding="utf-8")
    assert storage.load_image(path, (0, 5)) is None
    path.write_text("6\n" + " ".join(["0"] * 30), encoding="utf-8")
    assert storage.load_image(path, (6, 5)) is None


# ---- 暗场 --------------------------------------------------------------
def test_save_dark_load(storage):
    a = np.full((4, 4), 10, dtype=np.uint8)
    b = np.full((4, 4), 20, dtype=np.uint8)
    assert storage.save_dark(a, b)
    loaded = storage.load_dark((4, 4))
    assert loaded is not None
    la, lb = loaded
    assert np.array_equal(la, a) and np.array_equal(lb, b)


def test_load_dark_partial_two_camera(storage):
    a = np.full((4, 4), 10, dtype=np.uint8)
    storage.save_image(storage.upc_path("DarkA.txt"), a)
    assert storage.load_dark((4, 4)) is None


def test_single_camera_dark_b_optional(storage):
    a = np.full((4, 4), 10, dtype=np.uint8)
    assert storage.save_dark(a)
    assert not storage.upc_path("DarkB.txt").exists()
    assert storage.load_dark((4, 4)) is None
    loaded = storage.load_dark((4, 4), single_camera=True)
    assert loaded is not None
    assert np.array_equal(loaded[0], a) and np.array_equal(loaded[1], a)


# ---- 质心标定 ----------------------------------------------------------
def test_centroid_roundtrip_validation(storage):
    assert storage.save_centroid((1.5, 2.5), (100.25, 200.75), (400, 400))
    loaded = storage.load_centroid((400, 400))
    assert loaded is not None
    assert loaded[0][0] == pytest.approx(1.5)
    assert loaded[1][1] == pytest.approx(200.75)


def test_centroid_exact_layout(storage):
    assert storage.save_centroid(
        (1.2345678901234, 2.5), (300.25, 400.5), (400, 400)
    )
    lines = storage.upc_path("Centroid.txt").read_text(
        encoding="utf-8"
    ).splitlines()
    assert lines[0] == "400 400"
    assert lines[1] == "1.23456789012 2.5"
    assert lines[2] == "300.25 400.5"
    assert not storage.upc_path("Centroid.txt.tmp").exists()


def test_centroid_size_mismatch(storage):
    storage.save_centroid((1.5, 2.5), (100.25, 200.75), (400, 400))
    assert storage.load_centroid((300, 300)) is None


def test_centroid_out_of_bounds(storage):
    path = storage.upc_path("Centroid.txt")
    path.write_text("400 400\n-1.0 0.0\n100.0 100.0\n", encoding="utf-8")
    assert storage.load_centroid((400, 400)) is None

    path.write_text("400 400\n400.0 0.0\n100.0 100.0\n", encoding="utf-8")
    assert storage.load_centroid((400, 400)) is None

    path.write_text("400 400\n1.0 nan\n100.0 100.0\n", encoding="utf-8")
    assert storage.load_centroid((400, 400)) is None


def test_centroid_single_camera_b_row_equals_a(storage):
    assert storage.save_centroid((1.5, 2.5), None, (400, 400), single_camera=True)
    lines = storage.upc_path("Centroid.txt").read_text(
        encoding="utf-8"
    ).splitlines()
    assert lines[2] == lines[1]
    assert storage.load_centroid((400, 400), single_camera=True) == (
        (1.5, 2.5),
        (1.5, 2.5),
    )


# ---- 快反位置 ----------------------------------------------------------
def test_fsm_roundtrip(storage):
    assert storage.save_fsm((123.45, -67.89))
    path = storage.upc_path("FSMPosition.txt")
    assert storage.load_fsm(path) == pytest.approx((123.45, -67.89))
    assert path.read_text(encoding="utf-8") == "123.45 -67.89\n"


def test_fsm_out_of_range(storage):
    path = storage.upc_path("FSMPosition.txt")
    path.write_text(f"{POSITION_LIMIT + 0.5} 0.0\n", encoding="utf-8")
    assert storage.load_fsm(path) is None
    path.write_text(f"{-POSITION_LIMIT - 0.5} 0.0\n", encoding="utf-8")
    assert storage.load_fsm(path) is None
    path.write_text("1e999 0.0\n", encoding="utf-8")
    assert storage.load_fsm(path) is None
    inside = POSITION_LIMIT - 1.0
    path.write_text(f"{inside} {-inside}\n", encoding="utf-8")
    assert storage.load_fsm(path) == (inside, -inside)


def test_fsm_range_boundary_follows_position_limit(storage):
    """接受/拒绝边界来自 ``types.POSITION_LIMIT``，而非散落的字面 1000。"""
    path = storage.upc_path("FSMPosition.txt")
    path.write_text(f"{POSITION_LIMIT} {-POSITION_LIMIT}\n", encoding="utf-8")
    assert storage.load_fsm(path) == (POSITION_LIMIT, -POSITION_LIMIT)
    path.write_text(f"{POSITION_LIMIT + 0.5} 0.0\n", encoding="utf-8")
    assert storage.load_fsm(path) is None


# ---- 位置记录 ----------------------------------------------------------
def test_position_file_header(storage):
    path = storage.create_position_file("Position_test.txt")
    assert path is not None
    assert path.read_text(encoding="utf-8") == POSITION_HEADER
    assert not path.with_name(path.name + ".tmp").exists()


def test_position_row_format_and_append(storage):
    path = storage.create_position_file("Position_test.txt")
    assert path is not None
    assert storage.append_position_row(
        "Position_test.txt",
        group=42,
        a=(1.5, 2.5),
        b=(4.5, 5.5),
        dx=1.0,
        dy=1.0,
        valid=True,
    )
    assert storage.append_position_row(
        "Position_test.txt",
        group=43,
        a=(2.5, 3.5),
        b=(5.5, 6.5),
        dx=2.0,
        dy=2.0,
        valid=False,
    )
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "group ax ay bx by dx dy valid"
    assert (
        lines[1]
        == "42 1.500000 2.500000 4.500000 5.500000 1.000000 1.000000 1"
    )
    assert (
        lines[2]
        == "43 2.500000 3.500000 5.500000 6.500000 2.000000 2.000000 0"
    )
