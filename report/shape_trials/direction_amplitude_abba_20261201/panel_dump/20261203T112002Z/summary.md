fingerprint: 24d7a8cdbbae3ebc7fe97d48257db0a567ba64651dc2d7f0fa751bcf4dfccd8f
addressing_fingerprint: c1a9af4154973dea5b9d30bb7fea25b8d8e52344818e40bdf29ee0a644117152

# SLM 面板态只读 dump（SLM #1）

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/panel_state_dump_20261128.py`](../../../../../scripts/slm/panel_state_dump_20261128.py)
> **复现命令**: `python scripts/slm/panel_state_dump_20261128.py`
> **运行环境**: 硬件
> **说明**: SLM #1 面板态只读 dump 摘要（schema panel-state-dump/v1，生成时间 20261203T112002Z，overall_status ok、failed_reads 1）；硬件只读采集，不改动面板态。
<!-- provenance:end -->

- 生成时间（UTC）: 20261203T112002Z
- 记录 schema: panel-state-dump/v1
- overall_status: ok
- failed_reads: 1

## 核心判据

- 判定 ok: True
- identity 核心成功项: ['product_name', 'version', 'product_serial_drive', 'product_serial_option']
- state 核心: {'video_mode': True, 'current_grayscale': True, 'displayed_memory_number': True}
- 寻址全表成功: True

## 面板身份 / 显示状态

| 键 | ok | status | value |
| --- | --- | --- | --- |
| identity.display_info | False | None | null |
| identity.product_name | True | 0 | LCOS-SLM-001 |
| identity.version | True | 0 | DLL:0250,Drive:0322,Option:0321,FPGA:0110 |
| identity.product_serial_drive | True | 0 | 240236000005 |
| identity.product_serial_option | True | 0 | 240236000005 |
| identity.lcos_serial_drive | True | 0 | KB1881T050 |
| identity.lcos_serial_option | True | 0 | KB1881T050 |
| identity.serial_drive_option | True | 0 | ["22030108", "23020027"] |
| identity.serial_drive | True | 0 | 22030108 |
| identity.serial_option | True | 0 | 23020027 |
| state.video_mode | True | 0 | 0 |
| state.current_grayscale | True | 0 | 0 |
| state.displayed_memory_number | True | 0 | 26 |
| state.wavelength_info | True | 0 | {"wavelength_nm": 1064, "phase_x100": 206, "phase_deg": 2.06} |

## 寻址表

- 表区间读取: {"start": 1, "stop": 128}
- 帧间隔（ReadMW）: 0
- 表顺序（ReadTC，0=desc / 1=asc）: 0
- 表映射 1..128: 成功 128/128，失败表 []

| table | ok | status | memory |
| --- | --- | --- | --- |
| 1 | True | 0 | 1 |
| 2 | True | 0 | 2 |
| 3 | True | 0 | 3 |
| 4 | True | 0 | 4 |
| 5 | True | 0 | 5 |
| 6 | True | 0 | 6 |
| 7 | True | 0 | 7 |
| 8 | True | 0 | 8 |
| 9 | True | 0 | 9 |
| 10 | True | 0 | 10 |
| 11 | True | 0 | 11 |
| 12 | True | 0 | 12 |
| 13 | True | 0 | 13 |
| 14 | True | 0 | 14 |
| 15 | True | 0 | 15 |
| 16 | True | 0 | 16 |
| 17 | True | 0 | 17 |
| 18 | True | 0 | 18 |
| 19 | True | 0 | 19 |
| 20 | True | 0 | 20 |
| 21 | True | 0 | 21 |
| 22 | True | 0 | 22 |
| 23 | True | 0 | 23 |
| 24 | True | 0 | 24 |
| 25 | True | 0 | 25 |
| 26 | True | 0 | 26 |
| 27 | True | 0 | 27 |
| 28 | True | 0 | 28 |
| 29 | True | 0 | 29 |
| 30 | True | 0 | 30 |
| 31 | True | 0 | 31 |
| 32 | True | 0 | 32 |
| 33 | True | 0 | 33 |
| 34 | True | 0 | 34 |
| 35 | True | 0 | 35 |
| 36 | True | 0 | 36 |
| 37 | True | 0 | 37 |
| 38 | True | 0 | 38 |
| 39 | True | 0 | 39 |
| 40 | True | 0 | 40 |
| 41 | True | 0 | 41 |
| 42 | True | 0 | 42 |
| 43 | True | 0 | 43 |
| 44 | True | 0 | 44 |
| 45 | True | 0 | 45 |
| 46 | True | 0 | 46 |
| 47 | True | 0 | 47 |
| 48 | True | 0 | 48 |
| 49 | True | 0 | 49 |
| 50 | True | 0 | 50 |
| 51 | True | 0 | 51 |
| 52 | True | 0 | 52 |
| 53 | True | 0 | 53 |
| 54 | True | 0 | 54 |
| 55 | True | 0 | 55 |
| 56 | True | 0 | 56 |
| 57 | True | 0 | 57 |
| 58 | True | 0 | 58 |
| 59 | True | 0 | 59 |
| 60 | True | 0 | 60 |
| 61 | True | 0 | 61 |
| 62 | True | 0 | 62 |
| 63 | True | 0 | 63 |
| 64 | True | 0 | 64 |
| 65 | True | 0 | 65 |
| 66 | True | 0 | 66 |
| 67 | True | 0 | 67 |
| 68 | True | 0 | 68 |
| 69 | True | 0 | 69 |
| 70 | True | 0 | 70 |
| 71 | True | 0 | 71 |
| 72 | True | 0 | 72 |
| 73 | True | 0 | 73 |
| 74 | True | 0 | 74 |
| 75 | True | 0 | 75 |
| 76 | True | 0 | 76 |
| 77 | True | 0 | 77 |
| 78 | True | 0 | 78 |
| 79 | True | 0 | 79 |
| 80 | True | 0 | 80 |
| 81 | True | 0 | 81 |
| 82 | True | 0 | 82 |
| 83 | True | 0 | 83 |
| 84 | True | 0 | 84 |
| 85 | True | 0 | 85 |
| 86 | True | 0 | 86 |
| 87 | True | 0 | 87 |
| 88 | True | 0 | 88 |
| 89 | True | 0 | 89 |
| 90 | True | 0 | 90 |
| 91 | True | 0 | 91 |
| 92 | True | 0 | 92 |
| 93 | True | 0 | 93 |
| 94 | True | 0 | 94 |
| 95 | True | 0 | 95 |
| 96 | True | 0 | 96 |
| 97 | True | 0 | 97 |
| 98 | True | 0 | 98 |
| 99 | True | 0 | 99 |
| 100 | True | 0 | 100 |
| 101 | True | 0 | 101 |
| 102 | True | 0 | 102 |
| 103 | True | 0 | 103 |
| 104 | True | 0 | 104 |
| 105 | True | 0 | 105 |
| 106 | True | 0 | 106 |
| 107 | True | 0 | 107 |
| 108 | True | 0 | 108 |
| 109 | True | 0 | 109 |
| 110 | True | 0 | 110 |
| 111 | True | 0 | 111 |
| 112 | True | 0 | 112 |
| 113 | True | 0 | 113 |
| 114 | True | 0 | 114 |
| 115 | True | 0 | 115 |
| 116 | True | 0 | 116 |
| 117 | True | 0 | 117 |
| 118 | True | 0 | 118 |
| 119 | True | 0 | 119 |
| 120 | True | 0 | 120 |
| 121 | True | 0 | 121 |
| 122 | True | 0 | 122 |
| 123 | True | 0 | 123 |
| 124 | True | 0 | 124 |
| 125 | True | 0 | 125 |
| 126 | True | 0 | 126 |
| 127 | True | 0 | 127 |
| 128 | True | 0 | 128 |

## 指纹组成

| 字段 | 值 |
| --- | --- |
| video_mode | 0 |
| grayscale | 0 |
| displayed_memory | 26 |
| table_range | {"start": 1, "stop": 128} |
| frame_interval | 0 |
| order | 0 |
| tables | {"1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9, "10": 10, "11": 11, "12": 12, "13": 13, "14": 14, "15": 15, "16": 16, "17": 17, "18": 18, "19": 19, "20": 20, "21": 21, "22": 22, "23": 23, "24": 24, "25": 25, "26": 26, "27": 27, "28": 28, "29": 29, "30": 30, "31": 31, "32": 32, "33": 33, "34": 34, "35": 35, "36": 36, "37": 37, "38": 38, "39": 39, "40": 40, "41": 41, "42": 42, "43": 43, "44": 44, "45": 45, "46": 46, "47": 47, "48": 48, "49": 49, "50": 50, "51": 51, "52": 52, "53": 53, "54": 54, "55": 55, "56": 56, "57": 57, "58": 58, "59": 59, "60": 60, "61": 61, "62": 62, "63": 63, "64": 64, "65": 65, "66": 66, "67": 67, "68": 68, "69": 69, "70": 70, "71": 71, "72": 72, "73": 73, "74": 74, "75": 75, "76": 76, "77": 77, "78": 78, "79": 79, "80": 80, "81": 81, "82": 82, "83": 83, "84": 84, "85": 85, "86": 86, "87": 87, "88": 88, "89": 89, "90": 90, "91": 91, "92": 92, "93": 93, "94": 94, "95": 95, "96": 96, "97": 97, "98": 98, "99": 99, "100": 100, "101": 101, "102": 102, "103": 103, "104": 104, "105": 105, "106": 106, "107": 107, "108": 108, "109": 109, "110": 110, "111": 111, "112": 112, "113": 113, "114": 114, "115": 115, "116": 116, "117": 117, "118": 118, "119": 119, "120": 120, "121": 121, "122": 122, "123": 123, "124": 124, "125": 125, "126": 126, "127": 127, "128": 128} |
| os_orientation | {"status": "ok", "codes": [0]} |
| version | DLL:0250,Drive:0322,Option:0321,FPGA:0110 |
| product_serial_drive | 240236000005 |
| product_serial_option | 240236000005 |

## 显示拓扑（Windows）

| device_name | width_px | height_px | orientation_code |
| --- | --- | --- | --- |
| \\.\DISPLAY1 | 2560 | 1600 | 0 |

## 失败项

- identity.display_info

## 设备占用与释放

- SLM_Ctrl_Open status: 0
- SLM_Ctrl_ReadSU 就绪轮询次数: 1
- SLM_Ctrl_Close status: 0
- slm_released: True
- bench_lock: released
- residual_processes: 0 (module=SLMFunc.dll, 明细=[])
- 全程只读: True
