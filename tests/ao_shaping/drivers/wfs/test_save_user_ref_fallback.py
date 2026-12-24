"""离线回归: WFS20 参考文件前缀兜底与按修改时间选最新备份."""
from __future__ import annotations

import os
from ctypes import c_ulong
from pathlib import Path
from unittest.mock import MagicMock, patch

from ao_shaping.drivers.wfs import ThorlabWFS
from ao_shaping.drivers.wfs.thorlab_wfs import MlaRes


def test_save_user_ref_finds_wfs20_prefixed_file(tmp_path: Path) -> None:
    """DLL 实际写 WFS20_<serial>_*.ref 时, 兜底应找到并挑最新的一份."""
    ref_dir = tmp_path / "refs"
    ref_dir.mkdir()
    serial = "M01234567"
    old = ref_dir / f"WFS20_{serial}_MLA150M-5C_2.ref"
    old.write_bytes(b"old")
    new = ref_dir / f"WFS20_{serial}_MLA150M-5C_2_extra.ref"
    new.write_bytes(b"new")
    os.utime(old, (1000, 1000))
    os.utime(new, (2000, 2000))

    wfs = ThorlabWFS(MlaRes.Res512)
    wfs.serial_num = serial
    wfs._instrument_handle = c_ulong(0x100)
    wfs._image_captured = True
    lib = MagicMock()
    lib.WFS_SetSpotsToUserReference.return_value = 0
    lib.WFS_SaveUserRefFile.return_value = 0

    with (patch.object(ThorlabWFS, "_lib", property(lambda self: lib)),
          patch.object(wfs, "_get_ref_default_dir", return_value=ref_dir),
          patch.object(wfs, "_get_ref_filename",
                       return_value="WFS_expected_missing.ref")):
        backup = wfs.save_user_ref(backup_dir=tmp_path / "backup")

    assert backup is not None
    assert backup.exists()
    assert backup.read_bytes() == b"new"
