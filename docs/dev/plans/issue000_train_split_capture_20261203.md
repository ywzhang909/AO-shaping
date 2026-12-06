# 同光路 7 模单模 train 划分采集实验清单（2026-12-03）

## 0. 当前设备占用声明

- 截至 2026-12-03 22:07，本次工作只做过**只读**检查：PnP 枚举、大恒 SDK `update_device_list()` 枚举、
  读取 `bench.lock` 文件、读取历史 `optical_path_record.json` / `manifest.json`。
- **未 `open()` 任何 SLM / CCD，未动激光；未占用设备，无需释放。**
- 采集执行期间的预期占用见 §4；脚本结束时会在 `.capture_done` / `device_lock.json` 中记录释放状态。

## 1. 目标与离线就绪状态

- 目的：为物理预测模型重拟合补 `split=train` 的 7 模单模数据。现有 `b1_single_mode_20261130`
  全部是 `test` / `calibration`，不能用于训练（训练用 test 会污染验证集打分）。
- 脚本：`scripts/slm/single_mode_abba_capture_20261130.py`，已加 `--split {test,train,validation}`（默认 `test`），
  提交 `dbc22c5f`。自检通过：`.venv\Scripts\python.exe scripts\slm\single_mode_abba_capture_20261130.py --self-test`。
- plan-only 默认参数：`modes=(5..11) amp=±0.1 rad repeats=6 frames=5`，
  `probes=168 frames=840 (+ 标定段 5 探针)`；参考历史 manifest 为 168 ABBA + 10 calibration = 178 行。
- `--out data/debug/slm_transfer/b1_single_mode_train_20261203` 目前不存在；`bench.lock` 当前不存在（空闲）。

## 2. 实验前只读核对（不要跳过第 2 项）

```powershell
Set-Location "D:\Projects\TIFO\AO-shaping"
# 1) SLM 通过 FTDI FT601 桥接；PnP 里只应看到 FTDI FT601，不应有第二个串口设备
Get-PnpDevice -PresentOnly -ErrorAction SilentlyContinue |
  Where-Object { $_.FriendlyName -match 'Santec|SLM|FTDI|USB Serial|Daheng|MER2' } |
  Select-Object Status, Class, FriendlyName | Format-Table -AutoSize

# 2) 相机按位置索引打开，必须确认 index 1 才是光路相机 FJB24112232
.venv\Scripts\python.exe -c "from ao_shaping.drivers.ccd.daheng.driver import DahengCamera; c=DahengCamera(0); s,d=c.device_manager.update_device_list(); print('state=',s); [print(i,x.get('sn'),x.get('ip'),'user_id=',repr(x.get('user_id'))) for i,x in enumerate(d)]"
```

当前实测（2026-12-03 22:06）：

| index | 序列号 | IP | user_id |
|---|---|---|---|
| 0 | `FJB24112219` | 169.254.32.101 | `test` |
| 1 | `FJB24112232` | 169.254.220.100 | `''` |

> 🔴 历史 B-1 用 `--cam-id 0` 时只有一台相机在线；现在 index 0 是另一台相机。本次必须用
> **`--cam-id 1`**。若上面枚举顺序变了，**停手并重新确认**正确 index，不要照抄命令。
>
> 光路依据：`data/debug/grid1920_recalibration_20261203/session_20261203_132059/optical_path_record.json`
> （SLM #1 22030108 @1064 nm，daheng 相机，曝光 0.05 ms，grid 1920，分析中心 (1226, 1105)）。

## 3. 执行命令

```bash
.venv\Scripts\python.exe scripts/slm/single_mode_abba_capture_20261130.py --out data/debug/slm_transfer/b1_single_mode_train_20261203 --split train --cam-id 1 --execute
```

注意：

- 不加 `--repeats`（默认 6 → 168 个 ABBA 探针）；不要复用已有 `--out` 目录（脚本用 `exist_ok=False`）。
- 激光不由脚本控制，请按实验室常规确认激光处于可采集状态；若 0 级过强导致看不到整形图案，
  只在**未加倾斜/离焦相位**时轻微过曝，并把过曝事实写进本次 optical-path record。
- 本脚本**没有** `--post-acquire-delay-s`；`bench.lock` 目前空闲，直接执行即可。若别的会话正持锁，
  等它释放后再跑，不要与本脚本背对背连开 SLM（#1 间隔 <200 s 会假死）。
- 若报 `SantecError ... -10002 未找到USB设备`：这是物理层故障，不是锁冲突，**停止并报给用户**，
  不要反复 `open()` 重试。

## 4. 执行期间的占用报告（请在回复里逐项填写）

- **占用设备**：SLM #1（22030108）/ Daheng CCD（FJB24112232，cam_id=1）/ 激光（脚本不控制）。
- **做了什么**：同光路 7 模（Z5–Z11）单模 ABBA 采集，`split=train`，168 探针 × 5 帧 = 840 帧，
  加 10 个标定帧。
- **何时释放**：以输出目录 `device_lock.json` 的 `lock.released_utc` / `.capture_done` 时间戳为准。
- **是否正常关闭**：检查 `device_lock.json` 中 `lock.released=true` 且 `release_error=null`；
  若有异常，明确写出错误码与处置。

## 5. 采集完成后交回检查（我会执行，用户无需跑）

1. 校验 `.capture_done` 存在、`early_stopped=false`；
2. 校验 `manifest.json`：`split=train` 168 行、`calibration` 10 行，模式覆盖 Z5–Z11；
3. 校验 `config.json`：`cam_id=1`、`split=train`、`slm_number=1`，script hash 与 HEAD 一致；
4. 跑 `refit_transfer_forward.py --dry-run`（只读），确认只用 `train` 行、C 的秩从 4 提升到 7；
5. 再决定是否需要 optimizer step，不自动宣称效果提升。

## 6. 当前阻塞

- 未完成本采集前，重拟合只能停在“4 个方向、C 秩 4、零空间维 3”的证据阶段，不写任何改善结论。
