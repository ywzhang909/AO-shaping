---
name: gige-frame-drop-triage
version: 0.1.0
description: "Triage INCOMPLETE frame drops on a GigE camera (Daheng MER2-507-23GM) in a software-triggered closed loop: the bandwidth-vs-payload verdict, the cost-ordered L0 to L4 mitigation ladder, and the 'root cause is control-period vs SimFsm lag, not PID gain' finding. Use when a GigE capture returns INCOMPLETE / status=-1, when sizing ROI or frame rate against dropped frames, or before raising FSM control rate. The method doc stays at ../../../docs/dev/gige_soft_trigger_bandwidth.md; this skill is the do-it-only distillation."
---

# GigE 软件触发闭环丢帧排障

**目的**：GigE 相机全幅大 payload 下间歇 `INCOMPLETE` 时，按成本从低到高把带宽补齐，
且**不误改成驱动**、**不误怪 PID 增益**。

**唯一口径源（不改它）**：[`../../../docs/dev/gige_soft_trigger_bandwidth.md`](../../../docs/dev/gige_soft_trigger_bandwidth.md)
＋ `report/hardware_checks/daheng_camera_ae_trigger_fix_20261204.md`。本文只给判据与命令。

## 0. 一句话判据
`get_image` 返回 `raw_image.get_status() != GxFrameStatusList.SUCCESS`（典型 `status=-1`）即「丢帧」。
丢帧率随**单帧 payload 单调上升**、随**链路有效带宽**上升而下降；payload 落进带宽预算即消失。
实测边界：全幅 `1296×972`≈1.2 MB/帧 → `INCOMPLETE` 10/10；缩到 `320×240`≈76 KB/帧 → 10/10 正常。

## 1. 别做错的两件事（反复确认的失败经验）
- **不改驱动**：三种软件侧缓解（重发触发 / 超时重试+冲缓存 / 开流清触发计数）对问题机
  **0/3 有效**；`INCOMPLETE` 是设备/SDK 侧带宽问题，驱动界等待跳坏帧至 deadline 抛
  `CameraError` 是**正确设计**，改它只会把丢帧变无声挂死。
- **不怪 PID 增益**：同一组 AMIGO/ZN PID（P=26.4152、I=326.3625、D=0.5345）下，
  仅把 FSM 控制率从 50/100 Hz 提到 200 Hz 就改变收敛结论。**先补带宽/提帧率，再谈增益**
  （根因是控制周期与 `SimFsm` 纯滞后失配，不是 PID 整定）。

## 2. 分级应对（成本递增，逐级验证再升级）
| 级 | 手段 | 副作用 | 先决 |
|---|---|---|---|
| **L0**（首选，零改动） | `reset_window` 缩 ROI（**用回读生效值**）＋降帧率＋加长超时＋沿用双帧配对丢帧 | 分辨率↓ / 视场↓ / 时间分辨率↓ | 光斑能落进缩小 ROI |
| **L1** | `GevSCPSPacketSize`/`GevSCPD`、jumbo MTU 9000、链路速率协商 1 Gbps、精简元数据 | 不改视场，取值待实测 | L0 后视场/帧率仍不够 |
| **L2** | 独立/直连网卡、关中断调节、CPU 亲和、关网卡节能 | 影响主机全局网络 | L0+L1 不足 |
| **L3** | 下采样+上采样质心、只读 ROI、双机 A/B 分时 | 分辨率↓ / 分时摊薄 | 实时预算吃紧 |
| **L4 不做** | 不动驱动、不做 2×2 binning、不引入硬件触发 | — | — |

## 3. 可照做命令 / 门禁
```bash
# 离线自检（不碰 SLM/激光/FSM，只占相机，遵守 hardware_discipline）
python -m ao_shaping.tools.ccd.exposure_check            # 先确认曝光/漂移状态
```
- 改 ROI：`reset_window` 在**停流态**配置窗口，改完消费 `EXPOSURE_CHANGE_DISCARD_FRAMES=3` 帧避开流水线残留。
- L0 验收：该 ROI 连采 N 帧，`INCOMPLETE==0` 且 `SUCCESS==N`，并记录该 ROI 实测稳定帧率 ≥ 闭环所需。

## 4. 首帧超时 / 零帧事件：先判别再下结论
来源：`report/shape_trials/daheng_first_frame_timeout_20261208T1117Z/`（探针 `scripts/ccd/daheng_first_frame_timeout_probe_20261208.py`）。
连续模式首帧超时（`CONTINUOUS_FRAME_TIMEOUT_S=5.0`）**不等于** INCOMPLETE；先区分「零帧到达」与「帧到达但坏」。
- **只读优先**：用原始 gxipy，按 SN（sha256 前缀）选设备，禁用 IP / `cam_id`；**不调驱动 `initialize()`**（会写 `TriggerMode=False` 与缓冲数，抹掉现场）。
- **写前快照**：`TriggerMode`/`TriggerSource`/`StreamAnnouncedBufferCount`/`StreamBufferHandlingMode`/窗口/`payload_size` 先落盘，再做任何配置写。
- **无写通道计数器**：只 `stream_on` + 5 s 取帧 + `stream_off`，前后读 `StreamDelivered/Incomplete/Lost FrameCount`、`StreamDeliveredPacketCount`；逐帧打印 `get_status()`。

| 观察 | 判定 |
|---|---|
| delivered=0、incomplete=0、packet=0 | 零帧到达（触发态 / 链路未开流）；禁止写「INCOMPLETE 丢帧」 |
| delivered>0、incomplete>0 | 帧到达但坏 → 回 §0–§2 带宽阶梯 |
| packet>0、delivered=0 | 包到未组帧：payload / 链路不匹配 |
| 取到 SUCCESS | 现场是瞬态；**不得据此否定历史事件** |

- **双作用域判读（硬性）**：每个猜想分两列写 `证实 / 排除 / 仍无法判别`——「历史事件现场」与「当前在线相机」。当前健康只能「排除」当前列；历史列缺逐帧 status / 寄存器回读时写「仍无法判别」。
- **计数器读点假象**：小窗下计数器增量可能为 0（约 1 s 批量刷新），以 `before_stream_on → after_stream_off` 会话级口径为准。
- **对照机**：另一台相机成功不证明目标相机历史状态（哈希不同）；触发态写 Off 只在快照读到 On 且获授权后做，且不得反推「当时必为 On」。

## 5. 何时不要用
USB3/CoaXPress 相机；连续采集非软件触发；payload 本就在带宽预算内（先回 §0 判据确认是真丢帧）。
