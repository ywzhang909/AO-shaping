# 段 2 四块冻结相位盘：登记路径修正与身份确认（2026-12-18）

> **性质**：登记层修正记录。只改「登记指向哪条路径、按什么方式核对」，冻结 SHA-256 与相位数值一字未改，未重算相位、未改动任何 `.npy` 内容。
> **授权**：2026-12-18 用户裁定——按排查结果修正登记到经验证存在的路径；修正前逐盘按 SHA-256 确认身份，无法确认的不强行登记。
> **设备纪律**：全程未打开 SLM / CCD / 激光，未取 `bench.lock`，未发起 `--live`，未运行任何采集脚本。

## 1. 排查结论（本文件据以登记的依据）

1. **路径只在产物目录找，漏了生成输入目录**：`merged_segments_capture_diag_AB_20261218.md` 的 A-2 全库检索只按文件名找 `*_gray993.npy`，`transfer` 两盘因此只在 `target_phase_tool_20261211/phases`（产物目录）下找过，没有回到生成它们的输入目录核对。
2. **`transfer` 两盘的源相位盘仍在磁盘上**：`report/shape_trials/target_phase_tool_20261211/commands.md`「离线生成」一节写明，该批次的 `--observation-phase` 就是 `data/debug/target_phase_offzero_20261211/phases/{cross,star}_transfer_phase_rad.npy`。这两个文件当前存在（18 432 128 B，`float64`，1200×1920），且 `{star,cross}_final_phase_rad.npy` 与其字节完全相同（§3 指纹）。
3. **`net_tto` 两盘是从未离开过的**：`disk` 上的 `net_tto_gray993.npy` 直接按 SHA-256 命中冻结值，无需重建。
4. **同名但不同批次的文件不得顶替**：`target_phase_adapt_20261214`（适配批）与 `target_phase_inversion_20261210`（早期反演批）下的同名 `*_transfer_gray993.npy` 内容与冻结值不同（`merged_segments_capture_diag_AB_20261218.md` A-2 表），登记不得指向它们。

## 2. 四盘逐个身份确认

确认口径：能直接读到灰度码字节就直比文件 SHA-256；灰度码盘不在磁盘上的，把冻结量化（先包裹到 `[0, 2π)`，再四舍五入到 0..993）作用在登记的源相位盘上，按 `np.save` 字节口径重算 SHA-256 再比对。

| 盘键 | 登记方式 | 登记路径（经验证存在） | 冻结 SHA-256 | 本地核对结果 |
|---|---|---|---|---|
| `star_net_tto` | 产物 | `data/debug/target_phase_net_machine_20261214/comparison_v4/network_plates_v4/star/net_tto_gray993.npy` | `5d05f17af00f064e74a2f9b62891168e8f03805bcf9db2b0466645757076b2bb` | 磁盘直比一致 |
| `cross_net_tto` | 产物 | `…/network_plates_v4/cross/net_tto_gray993.npy` | `80de947485d7357c39c0a2de933ed08a199e711a67862cb6a50fab4b25c8b799` | 磁盘直比一致 |
| `star_transfer` | 重建 | `data/debug/target_phase_offzero_20261211/phases/star_transfer_phase_rad.npy` | `2e31e7ac53a317ab4d1c187657b97be984cdab1fdc4c920750e1fe42201eb085` | 重建字节一致（源盘 SHA-256 `9ccb92dba992ecd5…`） |
| `cross_transfer` | 重建 | `data/debug/target_phase_offzero_20261211/phases/cross_transfer_phase_rad.npy` | `25ffe48b63e42a33f2c457458c3d55a64f3a11398da5a3131a878e4addc63526` | 重建字节一致（源盘 SHA-256 `f71877104bd55a3c…`） |

**待定项：无。** 四盘身份均可确认，没有需要单独挂起的盘。

**「路径修正而非内容变更」的反证**：登记的源相位盘 `{star,cross}_transfer_phase_rad.npy` 与同目录 `{star,cross}_final_phase_rad.npy` 是**逐字节相同的文件**——`star` 两份同为 `9ccb92dba992ecd57e4491d20bf1ffc5e4a3ec88a3dbaa99de20894863843a5c`，`cross` 两份同为 `f71877104bd55a3c8d1b2ef068cc2d2239f7b4d02fa71de9ce6d78a3eb522aa0`（均 18 432 128 B）。也就是说，`phases/` 下的 `transfer` 与 `final` 两个名字指向同一份相位，这批产物从未被重新计算或改写；本次修正只把登记从已消失的 `target_phase_tool_20261211/phases/*_gray993.npy` 指回其生成输入，内容层面零变更。

补充：`net_tto` 两盘的源相位盘存在于提交 `841ea654` 的 git 对象库（`net_tto_phase_rad.npy`，`af4ef3afb34b2ef5…` / `79239983c855d7cf…`），把冻结量化作用其上同样逐位得到冻结灰度码；这两块不是必须重建的盘，记录在此只作旁证。

## 3. 可复现核对（照抄即可跑）

以下命令在仓库根目录执行，使用仓库自带的虚拟环境即可，输出四行 `MATCH`。

```bash
.\.venv\Scripts\python.exe -c "import hashlib,io,numpy as np;R='data/debug/target_phase_net_machine_20261214/comparison_v4/network_plates_v4';T='data/debug/target_phase_offzero_20261211/phases';g=lambda p:np.rint(np.remainder(np.load(p),2*np.pi)*(993.0/(2*np.pi))).astype(np.uint16);s=lambda a:hashlib.sha256((lambda b:(np.save(b,a,allow_pickle=False),b.getvalue())[1])(io.BytesIO())).hexdigest();f=lambda p:hashlib.sha256(open(p,'rb').read()).hexdigest();exp={'star_net_tto':('5d05f17af00f064e74a2f9b62891168e8f03805bcf9db2b0466645757076b2bb',lambda:f(R+'/star/net_tto_gray993.npy')),'cross_net_tto':('80de947485d7357c39c0a2de933ed08a199e711a67862cb6a50fab4b25c8b799',lambda:f(R+'/cross/net_tto_gray993.npy')),'star_transfer':('2e31e7ac53a317ab4d1c187657b97be984cdab1fdc4c920750e1fe42201eb085',lambda:s(g(T+'/star_transfer_phase_rad.npy'))),'cross_transfer':('25ffe48b63e42a33f2c457458c3d55a64f3a11398da5a3131a878e4addc63526',lambda:s(g(T+'/cross_transfer_phase_rad.npy')))};[print(k,'MATCH' if v[1]()==v[0] else 'MISMATCH') for k,v in exp.items()]"
```

编排脚本自带的核对（同一判据，另含路径登记完整性）：

```bash
.\.venv\Scripts\python.exe scripts\slm\merged_segments_capture_20261217.py --onsite-check
```

`zero_order_plates` 一项应为 `ok: true`，四盘显示 `disk` 或 `from_source` 与 12 位哈希前缀。

源相位盘指纹（供复核「登记的就是这一份」）：

| 文件 | 字节数 | SHA-256 |
|---|---|---|
| `data/debug/target_phase_offzero_20261211/phases/star_transfer_phase_rad.npy` | 18 432 128 | `9ccb92dba992ecd57e4491d20bf1ffc5e4a3ec88a3dbaa99de20894863843a5c` |
| `data/debug/target_phase_offzero_20261211/phases/star_final_phase_rad.npy`（同字节副本） | 18 432 128 | `9ccb92dba992ecd57e4491d20bf1ffc5e4a3ec88a3dbaa99de20894863843a5c` |
| `data/debug/target_phase_offzero_20261211/phases/cross_transfer_phase_rad.npy` | 18 432 128 | `f71877104bd55a3c8d1b2ef068cc2d2239f7b4d02fa71de9ce6d78a3eb522aa0` |
| `data/debug/target_phase_offzero_20261211/phases/cross_final_phase_rad.npy`（同字节副本） | 18 432 128 | `f71877104bd55a3c8d1b2ef068cc2d2239f7b4d02fa71de9ce6d78a3eb522aa0` |

注意：`reproduction_phases/` 下同名源盘与上面不是同一份（`star` `50b0fc3e3550d19d…`、`cross` `ae26651058a78212…`），却同样量化出冻结灰度码——说明冻结灰度码对这两份输入不敏感，但登记只认 `phases/` 这一份，避免口径漂移。

## 4. 改动清单（逐文件：改了哪一行、原值、新值、依据）

| 文件 | 位置 | 原值 | 新值 | 依据 |
|---|---|---|---|---|
| `docs/dev/plans/zero_order_suppression_same_exposure_pair_20261215.md` | §1.3 标题 | `### 1.3 冻结相位盘与SHA-256（gray993，取自v4既有文件）` | `### 1.3 冻结相位盘与 SHA-256（灰度码字节，冻结值不变）` | 冻结值未变，登记方式分「产物 / 重建」两栏（§2） |
| 同上 | §1.3 表格 | 四行「盘键 / gray993路径 / SHA-256」 | 增加「登记方式」列；`net_tto` 两行路径不变；`star_transfer`、`cross_transfer` 两行路径改为 `target_phase_offzero_20261211/phases/{star,cross}_transfer_phase_rad.npy` 并标「重建」 | `target_phase_tool_20261211/phases` 下灰度码盘已不在磁盘；生成命令指定的输入目录文件在（§1 第 2 条） |
| 同上 | §1.3 表后 | 无 | 新增「登记口径」三条：产物直比 / 重建比对 / 不得用同名异批文件顶替 | §2、§3 |
| 同上 | §0 清单第 17 行 | `` - [ ] **相位盘只校验不生成**：`star_net_tto`、`cross_net_tto`、`star_transfer`、`cross_transfer`四个gray993盘的SHA取自v4既有文件，脚本只做SHA校验、不生成新盘。 `` | 同一句话改为「四个灰度码盘的 SHA-256 取自 v4 既有文件，脚本只做 SHA 校验；`transfer` 两盘按冻结量化从登记的源相位盘重建字节后比对，不生成新盘、不改冻结值」 | 登记方式改变后原文的「只做 SHA 校验」不再覆盖 `transfer` 两盘 |
| `docs/dev/plans/p4_three_route_plate_list_prereg_20261217.md` | §1.2 表「transfer 基线」行 | 路径 `` `data/debug/target_phase_tool_20261211/phases/{star,cross}_transfer_gray993.npy` ``，归属依据「该目录清单记录 `gate_radius_panel_px = 487.0`、`transfer_steps = 60`」 | 路径改为 `` `data/debug/target_phase_offzero_20261211/phases/{star,cross}_transfer_phase_rad.npy`（灰度码按冻结量化重建） ``，归属依据改述为源盘与 `final_phase_rad.npy` 同字节、重建灰度码逐位等于冻结值 | §2、§3；`gate_radius_panel_px`/`transfer_steps` 属 `target_phase_tool` 目录清单的元数据，与该盘内容无关，不再作为归属依据 |
| `scripts/slm/merged_segments_capture_20261217.py` | `ZERO_ORDER_PLATES` | 每盘一个 `path`（`transfer` 指向 `target_phase_tool_20261211/phases/*_gray993.npy`） | 每盘改为 `gray993_path`（冻结产物原路径，保留）+ `sha256`（冻结值，未改）+ `source_path`（源相位盘）+ 可选 `source_sha256` | §2 |
| 同上 | 新增 `PLATE_REGISTRATION_MODES` | 无 | 四盘登记方式：`net_tto` 为 `product`，`transfer` 为 `derive` | §1、§2 |
| 同上 | `verify_zero_order_plates()` | 只做「文件存在且 SHA-256 相等」 | 两级核对：灰度码盘在则直比；不在则按冻结 `gray993` 对 `source_path` 重建后比字节；结果显示 `disk` / `from_source` | §2；灰度码盘属本地产物，会话恢复后可能缺失，门禁不能因此误判为盘已损坏 |
| 同上 | 新增 `gray993()`、`_array_sha256()` | 无 | 冻结量化与 `np.save` 字节口径哈希 | 与 `target_phase_predict_20261211.gray993` 同式，保证重建字节可比 |
| `docs/dev/plans/merged_segments_capture_readonly_diagnostics_20261218.md` | §A 标题下 | 无 | 加一段「后续（2026-12-18，同日）」指向本文件 | 只追加，不改本节原表 |
| `docs/dev/plans/merged_segments_capture_diag_AB_20261218.md` | §A 标题下 | 无 | 加一段「后续（2026-12-18，同日）」说明只按产物目录检索的缺口 | 只追加，不改本节原表与结论 |

未改动：四个冻结 SHA-256、任何 `.npy` 内容、`zero_order_suppression_pair_20261215.py` 的判据、`merged_segments_capture_plate_restore_record_20261218.md` 与 `merged_segments_capture_plate_reproduction_20261218.md` 的历史结论（两份都写明 `transfer` 盘由 `offzero` 源盘量化得到，与本结论一致）。

## 5. 校验命令与退出码

| 步骤 | 命令 | 退出码 |
|---|---|---|
| 语法 | `.\.venv\Scripts\python.exe -m py_compile scripts/slm/merged_segments_capture_20261217.py` | 0 |
| 静态检查 | `.\\.venv\\Scripts\\python.exe -m ruff check scripts/slm/merged_segments_capture_20261217.py tests/test_merged_segments_offline_selfcheck_20261218.py tests/test_merged_segments_capture_20261217.py` | 0（All checks passed!） |
| 定向测试 | `.\\.venv\\Scripts\\python.exe -m pytest tests/test_merged_segments_capture_20261217.py tests/test_merged_segments_offline_selfcheck_20261218.py tests/test_pupil_gate_g1_date_20261218.py -q` | 0（53 passed in 4.91s） |
| 离线自检 | `.\\.venv\\Scripts\\python.exe scripts\\slm\\merged_segments_capture_20261217.py --onsite-check` | 0（`zero_order_plates` 等五项 `ok: true`，`preflight_evidence` 为 `null`，未给 `--preflight-json`） |

实际执行时间 2026-12-18；`--onsite-check` 的四盘明细：

```
star_net_tto=disk(5d05f17af00f)；cross_net_tto=disk(80de947485d7)
star_transfer=disk(2e31e7ac53a3)；cross_transfer=disk(25ffe48b63e4)
```

## 6. 边界

- 四块冻结相位盘仍属本地产物，不入库；`data*` 忽略规则未改。
- 灰度码盘缺失时门禁会在核对结果里显示 `from_source`，仍要求重建字节等于冻结值，不放宽任何判据。
- 本修正只影响登记与核对路径，不改变段 2 的曝光、判据、序列或门限。
