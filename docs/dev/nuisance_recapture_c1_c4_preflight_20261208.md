# Pre-flight 检查清单：C1–C4 设备采集（2026-12-08）

**适用脚本**：`scripts/slm/nuisance_recapture_c1_c4_20261208.py`
**依据**：`docs/dev/nuisance_prereg_20261208.md` §6（冻结采集规格）
**性质**：设备入口前的强制核对表。任一项不满足即**停手**，不得带病上机。

---

## 0. 前提（缺一不可）

| 编号 | 条件 | 证据 / 命令 | 状态 |
|---|---|---|---|
| P1 | 设备验证车道 r3 同参重采已释放设备 | `data/.../device_lock.json`：`slm_released=true`、`residual_processes.count=0` | ☐ |
| P2 | 主工作树无 `bench.lock` | `Test-Path bench.lock` → `False` | ☐ |
| P3 | lead 已明确下达 C1–C4 启动指令 | 会话内明示 | ☐ |
| P4 | 释放确认文件已落盘，`--r3-release-marker` 指向它 | 文件含 `r3` 且声明 `released`/`释放` | ☐ |

> 脚本对 P4 做硬校验：`--preverify-only` / `--execute` 在标记缺失或未声明释放时
> 打印 `REFUSE: ... 未接触设备` 并以退出码 `2` 退出，**不会打开任何设备**。

## 1. 离线自检（上机前必须全部通过）

| 编号 | 检查 | 命令 | 通过判据 |
|---|---|---|---|
| O1 | 语法编译 | `python -m py_compile scripts/slm/nuisance_recapture_c1_c4_20261208.py` | 退出码 0 |
| O2 | 静态检查 | `ruff check scripts/slm/nuisance_recapture_c1_c4_20261208.py` | `All checks passed!` |
| O3 | 无 BOM / CRLF 污染 | 读首 3 字节非 `EF BB BF` | 通过 |
| O4 | 计划 dry-run | `--plan-only --out <dir>` | 四段 `validate_plan` 全过，退出码 0 |
| O5 | 离线清单 | `--preflight --out <dir>` | 退出码 0，`preflight.json` 落盘 |
| O6 | 原语自检 | `--self-test` | `self-test PASS`，退出码 0 |
| O7 | 参数解析 | `--help` / 非法段拒绝 | 退出码 0 / `REFUSE` + 2 |

## 2. 设备与光路口径

| 编号 | 项 | 要求 |
|---|---|---|
| D1 | 相机身份 | 唯一枚举 + 按 SN `open_device_by_sn`；**禁** `cam_id`/IP 作身份；枚举到 `169.254.32.101` 即停手 |
| D2 | SN 常量 | `FJB24112232`（与历史逐字一致） |
| D3 | SLM 会话间隔 | SLM #1 相邻 open/close ≥200 s；排队场景 `--post-acquire-delay-s 210` |
| D4 | 面板双读门 | 采集前跑，`addressing_fingerprint` 与 2026-11-28 基线逐位一致方可进入 |
| D5 | 曝光锁 | `0.08 ms`，与 run8/run7 同窗口同曝光 |
| D6 | 窗口 | `crop_origin_xy=[1164,1040]`、`crop=128`（取自冻结设计） |
| D7 | 物理 2π 灰度 | 由 `capture.capture` 经 `Santec.get_wavelength_info()[1]` 写入 `config.json` 与 manifest；期望 993/994，**只作诊断** |
| D8 | 稳定门 | `n_stable=3 / tol=0.02 / max_wait=15.0 / discard=3`；**不得**关掉或缩短 |

## 3. 目录与只读输入

| 编号 | 项 | 要求 |
|---|---|---|
| F1 | 输出目录 | 每段全新 `data/capture/<SEGMENT_SUBDIR>_<UTC 时间戳>`；脚本拒绝非空目录 |
| F2 | 段别名 | `nuisance_c1_flat` / `nuisance_c2_direction` / `nuisance_c3_aberration` / `nuisance_c4_driftref` |
| F3 | 输入只读 | `direction_design.json`（含同名 `.npz`）、`blocks.csv`、run8 `manifest.json`；SHA-256 记入 `preflight.json` |
| F4 | 不覆盖历史 | 绝不写入 run7/run8/既有 `data/analysis/*` |

## 4. 每段停止汇报点（stop-and-report）

**每段结束都必须停止**，不得自动串到下一段；下一段须重新调用脚本并再次核对 P1–P4。

段顺序与检查项：

1. **C1 平坦参考**（2 态 × 2 块 × 镜像 ABBA，20 帧/探针）
   - 核对 `config.json` 的 `exposure_lock_ms`、`slm_physical_two_pi_gray`、`panel_gate.json`。
   - 离线：`raw_frozen` 两态无相位/平坦相位的基线差、背景分位。
2. **C2 单方向已知注入**（E1/E2/E3 × 0.03/0.06/0.09，ABBA ≥2 块，逐探针帧数按 run7 blocks.csv）
   - 报告 E2/E3 的 `cos` / `β`（`raw_frozen`）；注入回收率（no_comp/comp）。
   - `diff_snr≥6`、饱和=0、漂移≤1 px。
3. **C3 低阶像差锚定**（Z5–Z11 × 0.03/0.06/0.09 相位 RMS，ABBA 2 块，37 帧/探针）
   - 报告每个 Z 模式在非平坦参考下的可辨识性（方向余弦/响应）。
4. **C4 漂移参考长序列**（86 态 × 20 帧）
   - 报告 G3 留一参考 `rms/range`；未达 `≤0.3` 则补偿后 CI 继续 `diagnostic_only`。

## 5. 失败处置（立即停手，保留现场）

| 情形 | 处置 |
|---|---|
| 相机/SLM 返回 `-1000` / `-10002` | 立即中止、不重试；人工复位（断电重上电 → 换 USB 口 → 等枚举 → 先只读 panel_state_dump） |
| 面板双读门指纹不符 | 中止采集，落 `panel_gate.json`，报 lead |
| 冻结门禁或预注册门槛失败 | 原样报告，**不得**改阈值/插值/缩短 settle |
| 采集中断 | 目录不可复用；删该段目录后重采 |
| 设备释放异常 | 报 `slm_released`、`residual_processes.count`、`bench.lock` 证据 |

## 6. 收尾（每段 / 全部完成）

- 干净释放：`slm_released=true`、`residual_processes.count=0`、`bench.lock` 不存在。
- 产物：`config.json`、`manifest.json`、`probe_plan.json`、`device_lock.json`、`panel_gate.json`、`sample_*.npz`。
- 交付时原文给出完整命令、退出码、通过/失败数与关键数值片段。
- 不 commit、不改历史报告、不改 `scripts/_common/provenance.py`。
