"""蚊虫运动目标识别算法（实时在线版，与离线权威实现同口径）。

算法来源：``laser-mosquito-kill/scripts/mosquito_tracking/detection.py``
（本机 ``D:\\Projects\\laser-mosquito-kill``），默认参数与判据逐项照录：

1. **冻结中值背景**：检测窗口之前 ``bg_frames=360`` 帧的逐像素中值，生成后全程冻结，
   不随帧更新（避免慢速目标被自己吸收）；预卷帧不足 ``bg_min_frames=20`` 报错。
2. **归一化残差**：``D = max(I - B, 0)``（float32，无 uint8 回绕），
   ``headroom = 255 - B``，``R = clip(D / (headroom + 1e-6), 0, 1)``
   （仅 ``headroom > headroom_min=8`` 的像素参与），``G = R ** gamma``（0.55）。
3. **双门限**：``mask = (G >= thr=0.32) & (D >= raw_floor_eff)``，8 连通域，
   ``raw_floor_eff = max(raw_floor=8, noise_floor_k=8 × 背景时间σ)``；时间σ由预卷
   背景栈逐像素 ``mean|frame - median|`` 的空间中位估计（高斯换算），权威 AVI
   背景σ≈0 时自动退化为原门限，MiiCam 30ms 实测σ≈3 时等效门限≈24，抑制噪声误检。
   ``thr=0.32`` 依据 2026-12-15 MiiCam 正例 + USB 静态空场负例联合实测：USB 5 分钟
   128 个误检框 score 上限 0.2744；MiiCam 短采确认命中 score 下限 0.327、长采
   下限 0.521。取 0.32 落在两者之间并离噪声上限留出余量（0.30 余量仅 0.026）。
   ``raw_floor=8`` 与 ``noise_floor_k=8`` 依据 2026-12-18 USB 静态空场复测：背景灰度
   约 3（headroom≈252）时 thr=0.30 等效差 D≈28 已足够，但低于 raw_floor 的
   1–64 px 细碎噪声仍需门限兜底；权威 AVI 真目标窗口（100 帧预卷、400 帧评估）
   整套新默认（thr 0.30→0.32、raw_floor 4→8、noise_floor_k 6→8、min_area 1→2）
   后命中帧 111→105（约 −5%）；icspring 实采 600 帧（90 帧预卷、260 帧评估）命中帧
   95→98。换取静态空场误检与短曝光噪声更稳。
   ``area >= max(min_area=2, ceil(noise_area_k=6 × σ²))``、``bbox_w/h <= max_dim=64``，
   bbox 内背景最大值或中值 ``>= bg_bright_max=240`` 的连通块丢弃（静态灯/灯晕）。
   2026-12-19 增补：``bg_bright_max`` 只看**背景图**，漏掉「亮区晚于背景出现」「背景
   较亮但 <240 再叠帧内抬升」两类。故再加帧自身判据：连通域帧灰度最大值
   ``>= frame_bright_max=200``，或帧灰度 ``>= saturated_gray=250`` 的像素占比
   ``>= frame_saturated_frac=0.25``，即丢弃——亮区/过曝区不再被报成目标（仿真实测
   200–255 的 5–25 px 块改前每帧误检 1 个、改后 0；真蚊虫暗底帧峰值仅约 35，留 5 倍
   余量不误伤）。
   ``min_area=2``：USB 静态空场的误检连通域多为 1 px 单点，面积下限 1 会把它们全部
   放进双帧确认；提高到 2 后单像素噪点被直接拒掉，而真实目标（≥9 px）不受影响。
4. **曝光突变保护与恢复**：以抽样平均亮度的**相邻帧变化**
   ``mean_step = |mean_t - mean_{t-1}|`` 为触发口径：``mean_step > exposure_jump_mean_abs=5``
   判该帧无效（产生任何检测之前），不重置背景；随后连续帧满足
   ``mean_step <= exposure_stable_mean_abs=1`` 判稳帧，连续达到 ``exposure_stable_seconds``
   （fps 已知）或 ``exposure_stable_frames``（fps 未知）后置 ``exposure_recovery_ready``
   通知采集线程重建冻结背景并清空跟踪状态继续识别；中途再出现跳变则稳帧计数清零。
   恢复期内记下**跳变前的稳定基线**，若亮度回落到基线以内（``<= jump``）则立即撤销
   恢复期、不请求重建——单帧毛刺/黑帧后的回弹与自动曝光来回振荡不再误触发；
   只有新电平相对基线稳定且超出跳变门限才请求重建（真实、持续的电平迁移）。
   缓慢亮度漂移（每帧 ``mean_step <= jump``，即使相对背景的累计偏移较大）不再判无效，
   也不再触发重建。旧口径的 ``drift_guard_frac`` 触发与
   ``mean|I-B| > exposure_guard_mean_abs`` 判据均已废弃；``exposure_guard_mean_abs`` 与
   ``background_brightness_offset`` 仅作诊断统计保留（报告并列口径，不构成翻案）。
   ``exposure_jump_mean_abs`` 依据权威 AVI（60 fps，场景均值非平稳 38→5 灰度）实测：
   稳态相邻帧均差 p95=0.55（噪声远低于 1），真实曝光/照明事件单帧跳变 16–20；
   取 5.0 落在稳态噪声与真实事件之间（该视频上仅 1.9% 帧超过，均属事件段）。
5. **双帧确认**：tentative 只在**紧邻的下一绝对帧**（``f2 == f1 + 1``）且距离
   ``<= seed_gate_px=12`` 时确认，确认后不保留未确认种子。
6. **速度预测一对一关联**：``gate = gate_px=12 + gate_speed_px=0.5 · dt · |v|``，
   预测点只用于门限判定、永不写成观测；全局贪心按距离升序，已确认轨迹优先于 tentative；
   速度平滑 ``v <- 0.5·v_inst + 0.5·v_prev``；连续漏检 ``> max_misses=8`` 终止轨迹。
7. 每个观测点的 ``score`` 取连通块内 ``G`` 峰值，``cx/cy`` 取以 ``G`` 为权的加权质心。
8. **帧间位移速度门控**：关联配对在确认/续轨前过滤，每帧平均位移须落在
   ``speed_gate_limits(cfg, fps)`` 闭区间内：``fps`` 已知按 px/s 口径换算
   （默认 ``min_speed_px_s=0``、``max_speed_px_s=240``，60 fps 即 0–4 px/帧），
   未知时回退 px/帧口径（``min_displacement_px=0``、``max_displacement_px=4``）。
   下限取 0：真实视频中 165/267 对相邻观测质心位移恰为 0，任何正下限都会删掉
   大量真实观测；「不过慢」由紧邻帧双帧确认与 tentative 过期保证。高于上限的
   跳变配对拒绝确认/续轨，被拒检测不成为 tentative。

9. **多帧持续静止判定**：已确认轨迹若连续多帧位移始终低于
   ``static_displacement_px=0.5``，达到 ``static_frames_required(cfg, fps)``
   后判定为静态亮点/噪声，拒绝该帧观测并结束轨迹、累计拒绝数。
   ``fps`` 已知按 ``static_seconds=0.25`` 换算（60 fps 即 15 帧），未知回退
   ``static_frames=15``。依据：权威轨迹静止段最长 7 帧（0.117 s @60 fps），
   默认阈值留出约 2 倍余量，不误伤真实蚊虫的短暂停顿。

在线版只做一件事：把「当前帧」的已确认最近目标交给界面，绝不把预测点当检测。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import time
from typing import Sequence

import cv2
import numpy as np
from loguru import logger

from ao_shaping.gui.mosquito_tracker.association import (
    AssociationConfig,
    KalmanXY,
    TrackState,
    associate,
    estimate_global_translation,
)
from ao_shaping.gui.mosquito_tracker.foreign_tracker import (
    ForeignAlert,
    ForeignObjectTracker,
)
from ao_shaping.gui.mosquito_tracker.scene_analysis import SceneAnalyzer
from ao_shaping.gui.mosquito_tracker.scene_background import (
    SceneBackground,
    SceneBackgroundConfig,
)
from ao_shaping.gui.mosquito_tracker.spot_detector import Spot, SpotDetector
from ao_shaping.utils.image import background_ops, region_ops

#: 曝光突变判定的抽样步长（权威实现同值）。
EXPOSURE_SAMPLE_STRIDE = 4

#: 动态背景窗口的可配置帧数范围。
DYNAMIC_BG_MIN_FRAMES = 5
DYNAMIC_BG_MAX_FRAMES = 360

#: CLAHE 对象按 ``(clip_limit, tile_grid)`` 复用；条目上限只为防参数来回切换时无限增长。
_CLAHE_CACHE: dict[tuple[float, int], cv2.CLAHE] = {}
_CLAHE_CACHE_LIMIT = 8


@dataclass(frozen=True)
class DetectionConfig:
    """冻结背景检测与跟踪参数；默认值即权威实现文档记录的默认值。"""

    # 计算后端（阈值/增强/背景/连通域等已接入 utils.image 算子的执行位置）。
    # 默认 "cpu"：与历史上纯 numpy/OpenCV 实现逐位等价，保证权威 AVI 逐帧一致；
    # "gpu" 强制 CUDA，"auto" 按 CUDA 可用性选择（算子内部不可用时自动回退 CPU）。
    # utils 的 auto 只看 CUDA 可用性、不看尺寸/传输开销；CPU 更快的算子显式写 "cpu"。
    compute_backend: str = "cpu"

    # 背景
    bg_frames: int = 360  # 60 fps 下 6 s 预卷
    bg_min_frames: int = 20
    # 动态背景（默认关闭）：开启后维护最近 dynamic_bg_frames 个已确认无目标
    # 干净帧的逐像素众数背景，窗口满后在后台重建；关闭时保持冻结中值背景语义。
    dynamic_background: bool = False
    dynamic_bg_frames: int = 30

    # 残差 / 双门限
    gamma: float = 0.55
    # 2026-12-15 联合标定：USB 静态空场误检 score ≤ 0.2744，MiiCam 已确认命中
    # score ≥ 0.327（短采）/ 0.521（长采）；0.30 是两者之间的可分门限。
    # 2026-12-18 现场复核：静态空场仍报出 score 0.204–0.274 的检测（低背景 + 高
    # headroom 条件下，thr=0.30 等效原始差 D≈28，不足以拦住静态结构），故把门限
    # 上移到 0.32（该环境等效 D≈31.7）；权威 AVI 真目标命中 111→105/400 帧。
    thr: float = 0.32
    # 绝对残差门限 D（灰度）：与归一化门限同时生效。
    # USB 静态空场真实误检的原始差多在 12–19 灰度区间。
    # 2026-12-18：4→8，抬高帧间噪声底噪（σ≈2–3 时 8σ 与 8 取大者，低噪声时
    # 也不低于 8 灰度）；权威 AVI 真目标窗口命中 111→105（thr 0.32）→102（+8）。
    raw_floor: float = 8.0
    headroom_min: int = 8
    # 数值门限组总开关。关闭后该组不参与判定，默认开启保持历史语义。
    thresholds_enabled: bool = True
    size_constraints_enabled: bool = True
    exposure_gain_limits_enabled: bool = True
    association_gates_enabled: bool = True
    motion_limits_enabled: bool = True
    exposure_guard_limits_enabled: bool = True
    # 背景噪声自适应底噪：帧间残差还须 >= noise_floor_k × 背景帧估计的时间噪声σ。
    # 依据（MiiCam 30 ms 实测，2688×1520）：时间σ≈2.6–2.9 灰度；thr=0.30 在背景
    # ≈50 时等效 raw≈23，6σ≈16–17 进一步压低低背景区域的 1 px 连通域。
    # 权威 AVI 窗口时间σ很小，6σ 低于其原始等效门限，271 观测保持一致。0 表示关闭。
    # 2026-12-18：默认 6→8，抬高帧间噪声（σ≈2.6–3.2）时的实际底噪。
    # 显式开关：关闭后无论 k 取何值都不计算 k·σ 底噪（保留 k=0 的旧关闭口径）。
    noise_floor_enabled: bool = True
    noise_floor_k: float = 8.0
    # 高噪声场景的面积下限：连通域面积还须 >= noise_area_k × σ²（取整向上）。
    # MiiCam 实测 σ≈3 → 下限≈54 px，覆盖约 95% 的 1–4 px 颗粒误检；真实亮斑
    # 面积数百至数千 px 不受影响；权威 AVI σ≈0 时退化为原 min_area。0 表示关闭。
    # 面积下限不按 ``noise_area_k × σ²`` 抬升（2026-12-18 起改由残差图的局部统计
    # 决定，见 ``residual_noise_sigma``/``anomaly_floor``）。保留字段以保持接口兼容。
    noise_area_k: float = 6.0

    # ---- 曝光增益归一化与残差时间统计（2026-12-18）----
    # 预卷内的时间 σ 会把「光照/曝光整体涨落」误当成噪声：模拟 ±15% 正弦增益抖动
    # 时 σ 由 2.46 升到 2.97–5.37，noise_floor_k(8)·σ 与 noise_area_k(6)·σ² 一起把
    # 真机尺度的 9×9 目标整块滤掉（检测率 0.95 → 0.22 → 0.00/帧）。改为：
    #   1) ``exposure_gain(frame, bg)`` 用抽样亮度加权最小二乘比估计整帧增益 g(t)，
    #      残差按 ``I - g(t)·B`` 计算，增益抖落即被抵消（g(t) 估计只由亮度加权，
    #      目标面积占比 <0.1% 时几乎不受影响；暗场量化跳不动亮像素主导的估计）；
    #   2) ``residual_noise_sigma`` 只看最近 ``residual_sigma_window`` 帧残差的
    #      MAD，得到当前真实噪声，不受预卷期内光照波动污染（实测 ±35% 抖动下
    #      残差时间 σ 恒为 2.97，与 0% 抖动一致）。
    # g(t) 夹在 [exposure_gain_min, exposure_gain_max]：超出视为曝光突变，交给
    # 既有曝光重置链路，而不是把背景整体强行拉平。
    exposure_gain_min: float = 0.35
    exposure_gain_max: float = 2.5
    # 显式开关：关闭后不维护残差时间噪声统计，sigma_res 固定为 0。
    residual_sigma_enabled: bool = True
    residual_sigma_window: int = 30
    residual_sigma_min: float = 0.5
    # 结构告警门限：目标/背景的峰值比低于此值说明画面大范围偏离冻结背景（增益
    # 或照明突变），此时把 ``raw_floor`` 放宽到 ``anomaly_k·σ_res``，避免背景反照
    # 差凭空冒出上千像素的「伪目标」；正常画面峰值比 1.5–3 远高于门限，不触发。
    # 显式开关：关闭后不计算结构化异常底噪（保留 k=0 的旧关闭口径）。
    anomaly_floor_enabled: bool = True
    anomaly_k: float = 8.0
    # 峰值比门限（残差峰值 / 残差中值）：低于它认为整幅画面在偏离冻结背景。
    anomaly_threshold: float = 12.0
    # 关掉后 g(t) 恒为 1，退回原「I - B」口径（用于对照与旧行为复现）。
    exposure_normalize: bool = True
    # 门限对**增益变化率**的响应：``eff_floor = max(floors) · (1 + gain_rate_k·λ)``，
    # λ 是逐帧 ``|δg|/g`` 的指数平滑均值（每帧）。照明快速跳变（λ 大）时收紧门限，
    # 照明缓慢漂移（λ→0）时回到名义门限；这正是「随画面整体亮度变化率调整」。
    # 显式开关：关闭后不累计 λ、门限不随增益变化率收紧（k=0 仍可单独关闭）。
    gain_rate_enabled: bool = True
    gain_rate_k: float = 60.0
    gain_rate_alpha: float = 0.2

    # ---- 可选算子分支（默认关闭或选原路径；仅在显式选择时改变链路）----
    # 所有分支只加在既有判定/跟踪链路之上：双帧确认、预测只用于关联、速度/位移
    # 硬门限、多帧静止拒绝、目标锁定与曝光跳变前基线撤销均不回退。
    spot_detector_enabled: bool = False
    scene_background_mode: str = "legacy"  # legacy | mean | mog2
    scene_analysis_enabled: bool = False
    association_mode: str = "greedy"  # greedy | global | shake
    foreign_tracker_enabled: bool = False

    # ---- 画面对比度增强（默认关闭，不动原始帧；只作用于送进检测链路的副本）----
    # CLAHE 分块直方图均衡：把被微弱残差占据的低动态范围摊开到 0..255，让弱目标
    # 在 ``raw_floor``（绝对灰度门限）上更容易过线。关闭时链路与原实现逐位一致。
    enhance_contrast: bool = False
    # 分块网格（列×行）。目标本身只有 40–150 px 时，块必须与之相当才能在局部
    # 直方图里「看见」它：8×8（约 138×79 px/块）几乎不改动画面，16×16（约
    # 69×39 px/块）开始有效，32×32 及以上则会把亮斑晕圈拆成多个连通域而虚警
    # （2026-12-18 在 motivation 三视频实测：16×16 弱目标检出 +26% 且零虚警，
    # 32×32 出现 693 个多余检测）。
    enhance_tile_grid: int = 16
    # CLAHE clipLimit：越大越激进。4.0 在 16×16 下收益最佳且未引入虚警。
    enhance_clip_limit: float = 4.0
    # 增强后重新估计每帧基线并扣除，避免均衡把整体亮度偏移喂进残差。
    enhance_recenter: bool = True

    # ---- 残差降噪（默认关闭；在残差图上做，不碰原始帧）----
    # 5×5 中值：抹掉孤立噪点。**仅适用于目标明显大于 5 px 的场景**：2026-12-18
    # 实测在 motivation 弱目标视频（亮斑仅 40–50 px、3×3 核）上开启后检出帧
    # 183→0，中值把小于核的目标整个抹平。小目标场景请用 residual_blur 而非此项。
    residual_median: bool = False
    # 3×3 盒式模糊：压细分噪声、平缓拖尾；比中值温和得多，小目标仍能保留
    # （同批实测 183→0 仅发生在中值，3×3 模糊保持不变）。
    residual_blur: bool = False

    # ---- 诊断日志（默认关闭；开启后每帧打一条结构化 debug 行）----
    # 记录画面统计、残差统计、检出/确认数与跟踪门控计数，用于逐帧比对增强与否。
    debug_log: bool = False
    # 阶段耗时收集（默认关闭）：开启后 ``DetectorPipeline.analyze`` 逐段计时，
    # 结果只写进 ``FrameAnalysis.stage_ms``（另按 ``stage_timing_log`` 决定是否打日志），
    # 供消融脚本读取。关闭时整条链路上只多一次布尔判断，基线耗时不受影响。
    stage_timing: bool = False
    # 阶段耗时是否同时打 debug 日志（仅在 ``stage_timing`` 开启时生效）。
    stage_timing_log: bool = False
    # 每 N 帧打一条，避免高帧率刷屏。
    debug_log_every: int = 1
    debug_log_every_enabled: bool = True

    # 连通域过滤；min_area 同时也是面积下限的绝对值（σ≈0 时的下限）。
    # 2026-12-18：1→2，拒绝单像素孤点（USB 静态空场误检里 1 px 占多数）。
    min_area: int = 2
    max_dim: int = 64
    # 亮背景过滤开关：关闭后不再检查背景块最大值/中值（bg_bright_max 保留作参数）。
    bg_bright_enabled: bool = True
    bg_bright_max: int = 240
    # ---- 帧亮度/饱和门控（2026-12-19，抑制亮区/过曝区误检）----
    # ``bg_bright_max`` 只看**背景图**：只覆盖「亮区拍背景时已在场」。亮/饱和小块
    # 晚于背景出现（灯亮、眩光进入视场）时背景处是暗的，``headroom≈255`` 使残差
    # ``R=D/headroom`` 很大而被报成目标；背景「较亮但 <240」再叠帧内亮度抬升也会
    # 漏过。故在**帧自身**亮度上再加一道：连通域内帧像素最大值 ``>= frame_bright_max``
    # 即判为亮区伪影丢弃。真蚊虫靠散射光在暗底上的帧灰度峰值仅约 35（由
    # ``score>=0.327``：``G=(D/252)^0.55`` 反解 ``D≈33``，背景≈3）；200 的下限对
    # 真目标留 5 倍余量，却把 200–255 的灯点/反光整块拒掉（无对应分数损失）。
    # 仿真实测：200/230/255 的 5–25 px 块改前每帧各误检 1 个，改后归 0。
    frame_bright_max: int = 200
    # 第二道：连通域内帧像素 ``>= saturated_gray`` 的占比 ``>= frame_saturated_frac``
    # 即判为过曝块丢弃。真目标在暗底上几乎没有灰度为 250+ 的像素（占比≈0）；
    # 过曝块的饱和平顶占比接近 1。0 或 1.01 可分别关闭「帧亮度」或「饱和占比」其中一道。
    saturated_gray: int = 250
    frame_saturated_frac: float = 0.25
    # 帧亮度/饱和两道门控的独立开关；默认开启，与既有哨兵值口径并存。
    frame_bright_enabled: bool = True
    frame_saturated_enabled: bool = True
    # ---- 建立背景阶段的近过曝区域掩膜（2026-12-23）----
    # 既有饱和门控只检查连通域内的当前帧像素，饱和核本身因 headroom<=headroom_min
    # 不进入残差，留下的光晕环/拖尾常落在 comp 之外而漏过（实测 112 例 bbox 外扩
    # 2 px 后帧峰值>=200）。因此在建立背景时就将近过曝像素及其光晕掩掉：
    # 这些像素不参与背景估计，也不进入候选掩膜与检测，动态背景重建时重算。
    # 帧亮度/饱和门控保留作为运行期兜底。
    # highlight_gray=240 依据：8 bit 传感器满量程 255，>=240 即余量<=15（<6% 量程），
    # 作为削顶风险的保守界限；与既有 bg_bright_max=240、saturated_gray=250 同量级。
    highlight_mask_enabled: bool = True
    highlight_gray: int = 240
    # 预卷帧中近过曝帧占比的下限；0 表示任意一帧近过曝即掩掉该像素。
    highlight_frame_frac: float = 0.0
    # 光晕/ Bloom 外扩半径（像素，5×5 核对应 2）；依据静态误检 bbox 外扩 2 px
    # 后亮像素落在外环的实测。0 表示不外扩。
    highlight_dilate: int = 2
    # ---- 局部纹理相对残差门控（2026-12-19，抑制冻结背景高纹理区的静态反光误检）----
    # 定点反光/背景边缘在相邻帧间只抖动 1–2 灰度，却在金属导轨、线缆、标签等
    # 高纹理区持续产生 2–6 px、原始残差 D≈10–40 的连通域；真实前景目标相对同一
    # 局部背景是突出异常。判据：连通域峰值原始残差 D_max 须
    # ``>= texture_min_ratio × (局部背景结构尺度 + 1)``；结构尺度取背景图在连通域
    # 外扩 texture_pad 像素邻域内的 ``max(灰度 std, Sobel 梯度幅值 p90)``——std 覆盖
    # 随机纹理，梯度 p90 覆盖低 std 但高边缘对比的细亮线/导轨（UVC 误检
    # raw/(grad_p90+1) 最大 1.07，AVI 真目标最小 6.8；raw/(std+1) 分别为 6.69 / 22.67）。
    # 全暗平坦背景（结构尺度≈0）退化为 D_max >= texture_min_ratio，不会误伤暗底真目标；
    # 关闭开关后等价旧行为。
    texture_gate_enabled: bool = True
    texture_min_ratio: float = 3.0
    texture_pad: int = 7
    # 核心重定位开关：关闭后超尺寸连通域一律丢弃；开启时仍按 core_frac<1 生效。
    core_relocate_enabled: bool = True
    # 头部核心重定位：1.0 = 关闭（超尺寸连通域照旧丢弃）；<1.0 时对超过 max_dim
    # 的连通域以「峰值增强残差 × core_frac」为核门限在域内重新取最大核，
    # 避免细长反光杆/拖尾把框撑大后被过滤。
    core_frac: float = 1.0

    # 曝光突变保护（唯一触发口径：相邻帧平均亮度跳变）。
    # ``exposure_guard_mean_abs`` 与 ``background_brightness_offset`` 不再参与判定，
    # 仅作诊断统计（报告里并列口径，不构成翻案）。
    exposure_guard_mean_abs: float = 6.0
    # 相邻帧平均亮度跳变门限（灰度）：超过判该帧无效，随后连续稳帧达阈值重建背景。
    # 依据权威 AVI 实测：稳态相邻帧均差 p95=0.55（噪声远低于 1），真实曝光/照明事件
    # 单帧跳变 16–20；取 5.0 介于两者之间，该视频上仅 1.9% 帧超过（均属事件段）。
    exposure_jump_mean_abs: float = 5.0
    # 曝光跳变判定与自动恢复的总开关；关闭后不进入恢复期、不请求重建背景。
    exposure_jump_recovery_enabled: bool = True
    # 曝光突变后自动恢复：相邻帧平均亮度变化不超过该值视为稳帧（灰度）
    exposure_stable_mean_abs: float = 1.0
    # fps 已知时的连续稳帧时长；fps 未知回退帧数
    exposure_stable_seconds: float = 1.0
    exposure_stable_frames: int = 20

    # 跟踪
    # 门控基础半径。2026-12-18 在 data/capture/motivation 三视频（1100×630 @20 fps）
    # 实测：确认率随 gate 呈阶跃 —— 12 → 40 → 80 时每视频 track id 数分别是
    # 229/181/367 → 5/8/15 → 1/1/2，80 以上再无收益。12 只覆盖 60 fps 的
    # 4 px/帧口径，20 fps 下真实帧间位移 12.5 px/帧（p95 25 px）直接超门。
    seed_gate_px: float = 40.0
    gate_px: float = 40.0
    gate_speed_px: float = 0.5
    velocity_alpha: float = 0.5
    max_misses: int = 8
    # 目标锁定：界面目标持续取上一帧同一轨迹的观测，只有该轨迹本帧无观测时才
    # 回到「离画面中心最近」。避免多个已确认目标并存时目标框在亮核/细线间跳动。
    target_lock: bool = True

    # 帧间位移速度门控（两种口径；fps 未知时只用 px/帧口径）。
    # 依据：真实 AVI 事件 7 的 267 对相邻观测中 165 对质心位移恰为 0、最大 2.86 px/帧，
    # 故下限取 0（不删真实静止/亚像素观测）；上限原取 4 px/帧（60 fps 折算 240 px/s）。
    # 2026-12-18 复标定：motivation 三视频帧间位移 p50 12.5 px/帧、p95 25 px/帧、
    # 最大 75–88 px（跨帧瞬跳）。上限 4 px/帧时放哪都只剩 215–398 帧确认，
    # 40 px/帧（800 px/s @20 fps）即可恢复到 99% 以上，故按 20 fps 口径取 800 px/s；
    # px/帧口径同步放到 40，两种口径不再互相矛盾。
    min_displacement_px: float = 0.0
    max_displacement_px: float = 40.0
    min_speed_px_s: float = 0.0
    max_speed_px_s: float = 800.0

    # 多帧持续静止判定。fps 已知用 static_seconds 换算帧数，未知回退 static_frames。
    # 依据：权威轨迹相邻观测位移 <0.5 px 的最长连续静止段 7 帧（60 fps 下 0.117 s），
    # 原默认 0.25 s / 15 帧留约 2 倍余量。2026-12-18 复标定：motivation 视频为
    # 20 fps，0.25 s 只剩 5 帧，静止稍久再启动就会被 static_track_ends 误杀；
    # 改为 1.0 s（20 fps 下 20 帧、60 fps 下 60 帧），相对 7 帧饱和静止段仍有
    # 近 3 倍余量，静止蚊子不会因此被提前结束。
    static_enabled: bool = True
    static_displacement_px: float = 0.5
    static_seconds: float = 1.0
    static_frames: int = 60

    def validate(self) -> None:
        for name in (
            "thresholds_enabled",
            "size_constraints_enabled",
            "exposure_gain_limits_enabled",
            "association_gates_enabled",
            "motion_limits_enabled",
            "exposure_guard_limits_enabled",
            "noise_floor_enabled",
            "residual_sigma_enabled",
            "gain_rate_enabled",
            "anomaly_floor_enabled",
            "bg_bright_enabled",
            "frame_bright_enabled",
            "frame_saturated_enabled",
            "highlight_mask_enabled",
            "texture_gate_enabled",
            "core_relocate_enabled",
            "exposure_jump_recovery_enabled",
            "debug_log_every_enabled",
            "spot_detector_enabled",
            "scene_analysis_enabled",
            "foreign_tracker_enabled",
        ):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} 必须是布尔值")
        if self.scene_background_mode not in ("legacy", "mean", "mog2"):
            raise ValueError("scene_background_mode 必须是 legacy / mean / mog2")
        if self.association_mode not in ("greedy", "global", "shake"):
            raise ValueError("association_mode 必须是 greedy / global / shake")
        if self.compute_backend not in ("auto", "cpu", "gpu"):
            raise ValueError("compute_backend 必须是 auto / cpu / gpu")
        if self.bg_frames < self.bg_min_frames:
            raise ValueError("bg_frames 不能小于 bg_min_frames")
        if self.bg_min_frames < 1:
            raise ValueError("bg_min_frames 必须 >= 1")
        if isinstance(self.dynamic_bg_frames, bool) or not isinstance(
            self.dynamic_bg_frames, int
        ):
            raise ValueError("dynamic_bg_frames 必须是整数")
        if not DYNAMIC_BG_MIN_FRAMES <= self.dynamic_bg_frames <= DYNAMIC_BG_MAX_FRAMES:
            raise ValueError(
                f"dynamic_bg_frames 必须在 {DYNAMIC_BG_MIN_FRAMES}–{DYNAMIC_BG_MAX_FRAMES} 内"
            )
        if not 0.0 < self.gamma <= 1.0:
            raise ValueError("gamma 必须在 (0, 1] 内（<1 放大弱残差）")
        if not 0.0 < self.thr <= 1.0:
            raise ValueError("thr 必须在 (0, 1] 内")
        if self.raw_floor < 0:
            raise ValueError("raw_floor 必须 >= 0")
        if self.noise_floor_k < 0:
            raise ValueError("noise_floor_k 必须 >= 0")
        if self.noise_area_k < 0:
            raise ValueError("noise_area_k 必须 >= 0")
        if not math.isfinite(self.exposure_gain_min) or self.exposure_gain_min <= 0:
            raise ValueError("exposure_gain_min 必须为正有限数")
        if not math.isfinite(self.exposure_gain_max) or self.exposure_gain_max <= self.exposure_gain_min:
            raise ValueError("exposure_gain_max 必须 > exposure_gain_min")
        if not math.isfinite(self.residual_sigma_min) or self.residual_sigma_min < 0:
            raise ValueError("residual_sigma_min 必须为非负有限数")
        if not math.isfinite(self.residual_sigma_window) or self.residual_sigma_window < 2:
            raise ValueError("residual_sigma_window 必须 >= 2 帧（时间差分）")
        if not math.isfinite(self.anomaly_k) or self.anomaly_k < 0:
            raise ValueError("anomaly_k 必须为非负有限数")
        if not math.isfinite(self.anomaly_threshold) or self.anomaly_threshold <= 1.0:
            raise ValueError("anomaly_threshold 必须 > 1")
        if not math.isfinite(self.gain_rate_k) or self.gain_rate_k < 0:
            raise ValueError("gain_rate_k 必须为非负有限数")
        if not math.isfinite(self.gain_rate_alpha) or not 0.0 <= self.gain_rate_alpha < 1.0:
            raise ValueError("gain_rate_alpha 必须在 [0, 1) 内")
        if self.headroom_min < 0:
            raise ValueError("headroom_min 必须 >= 0")
        if self.min_area < 1:
            raise ValueError("min_area 必须 >= 1")
        if self.max_dim < 1:
            raise ValueError("max_dim 必须 >= 1")
        if not 0 <= self.bg_bright_max <= 255:
            raise ValueError("bg_bright_max 必须在 [0, 255]")
        if not 0 <= self.frame_bright_max <= 255:
            raise ValueError("frame_bright_max 必须在 [0, 255]")
        if not 0 <= self.saturated_gray <= 255:
            raise ValueError("saturated_gray 必须在 [0, 255]")
        if not 0.0 <= self.frame_saturated_frac <= 1.0:
            raise ValueError("frame_saturated_frac 必须在 [0, 1] 内")
        if type(self.highlight_gray) is not int or not 0 <= self.highlight_gray <= 255:
            raise ValueError("highlight_gray 必须在 [0, 255]")
        if type(self.highlight_frame_frac) not in (int, float) or not 0.0 <= self.highlight_frame_frac <= 1.0:
            raise ValueError("highlight_frame_frac 必须在 [0, 1] 内")
        if type(self.highlight_dilate) is not int or not 0 <= self.highlight_dilate <= 16:
            raise ValueError("highlight_dilate 必须在 [0, 16]")
        if not math.isfinite(self.texture_min_ratio) or self.texture_min_ratio < 0:
            raise ValueError("texture_min_ratio 必须为非负有限数")
        if isinstance(self.texture_pad, bool) or not isinstance(self.texture_pad, int) or self.texture_pad < 0:
            raise ValueError("texture_pad 必须为非负整数")
        if not 0.0 < self.core_frac <= 1.0:
            raise ValueError("core_frac 必须在 (0, 1] 内")
        if not math.isfinite(self.enhance_clip_limit) or self.enhance_clip_limit <= 0:
            raise ValueError("enhance_clip_limit 必须为正有限数（CLAHE clipLimit）")
        if self.enhance_tile_grid < 1:
            raise ValueError("enhance_tile_grid 必须 >= 1")
        if self.debug_log_every < 1:
            raise ValueError("debug_log_every 必须 >= 1")
        if self.exposure_guard_mean_abs <= 0:
            raise ValueError("exposure_guard_mean_abs 必须 > 0（仅诊断，不参与判定）")
        if not math.isfinite(self.exposure_jump_mean_abs) or self.exposure_jump_mean_abs <= 0:
            raise ValueError("exposure_jump_mean_abs 必须为正有限数")
        if self.exposure_stable_mean_abs <= 0:
            raise ValueError("exposure_stable_mean_abs 必须 > 0")
        if not math.isfinite(self.exposure_stable_seconds) or self.exposure_stable_seconds <= 0:
            raise ValueError("exposure_stable_seconds 必须为正有限数")
        if self.exposure_stable_frames < 1:
            raise ValueError("exposure_stable_frames 必须 >= 1")
        if self.seed_gate_px <= 0 or self.gate_px <= 0:
            raise ValueError("门限必须 > 0")
        if self.gate_speed_px < 0:
            raise ValueError("gate_speed_px 必须 >= 0")
        if not 0.0 <= self.velocity_alpha <= 1.0:
            raise ValueError("velocity_alpha 必须在 [0, 1]")
        if self.max_misses < 0:
            raise ValueError("max_misses 必须 >= 0")
        if self.min_displacement_px < 0:
            raise ValueError("min_displacement_px 必须 >= 0")
        if self.max_displacement_px < self.min_displacement_px:
            raise ValueError("max_displacement_px 必须 >= min_displacement_px")
        if self.min_speed_px_s < 0:
            raise ValueError("min_speed_px_s 必须 >= 0")
        if self.max_speed_px_s < self.min_speed_px_s:
            raise ValueError("max_speed_px_s 必须 >= min_speed_px_s")
        if self.static_displacement_px < 0:
            raise ValueError("static_displacement_px 必须 >= 0")
        if not math.isfinite(self.static_seconds) or self.static_seconds <= 0:
            raise ValueError("static_seconds 必须为正有限数")
        if self.static_frames < 2:
            raise ValueError("static_frames 必须 >= 2（多帧判定）")


DEFAULT_CONFIG = DetectionConfig()

#: 快速抖动小目标预设（icspring 螺丝钉等「一直在、周期性快速位移」目标）。
#: 只作为可显式选择的运行时预设，不改写全局默认：权威 AVI 与 MiiCam 仍按默认口径。
JITTER_CONFIG = replace(
    DEFAULT_CONFIG,
    thr=0.35,
    min_area=4,
    max_dim=20,
    gate_px=60.0,
    gate_speed_px=1.0,
    seed_gate_px=70.0,
    max_displacement_px=120.0,
    max_speed_px_s=1400.0,
    max_misses=16,
    target_lock=True,
)
JITTER_CONFIG.validate()

#: 抖动·优先连续预设（困在杆状/细长反光结构上的目标）：
#: 以头部核心重定位（core_frac=0.5）剥离细长拖尾、最小面积 8 px 滤掉零碎噪点、
#: 最长丢跟帧数放宽到 24。仅显式选择生效，不改写全局默认与快速抖动预设。
CONTINUITY_CONFIG = replace(
    DEFAULT_CONFIG,
    core_relocate_enabled=True,
    core_frac=0.5,
    min_area=8,
    max_misses=24,
)
CONTINUITY_CONFIG.validate()


def speed_gate_limits(
    cfg: DetectionConfig, fps: float | None = None
) -> tuple[float, float]:
    """返回当前口径的每帧位移门限 ``(min_px_per_frame, max_px_per_frame)``。

    - ``fps`` 已知且 > 0：按 px/s 口径换算，``1 帧 = 1/fps 秒``，
      即 ``(min_speed_px_s / fps, max_speed_px_s / fps)``。
    - ``fps`` 未知（None 或 <= 0）：回退到 px/帧口径
      ``(min_displacement_px, max_displacement_px)``。
    """
    if fps is not None and fps > 0:
        if not cfg.motion_limits_enabled:
            return (0.0, float("inf"))
        return (cfg.min_speed_px_s / fps, cfg.max_speed_px_s / fps)
    if not cfg.motion_limits_enabled:
        return (0.0, float("inf"))
    return (cfg.min_displacement_px, cfg.max_displacement_px)


def static_frames_required(cfg: DetectionConfig, fps: float | None = None) -> int:
    """持续静止判定的连续帧阈值；关闭时返回 0。

    ``fps`` 已知且为正：按秒换算并向上取整（帧率变化自动等效）；未知/非法：
    回退显式帧数 ``static_frames``。两者都不低于 2，保证「多帧」语义。
    """
    if not cfg.static_enabled:
        return 0
    if fps is not None and fps > 0:
        return max(2, math.ceil(cfg.static_seconds * fps))
    return max(2, cfg.static_frames)


def displacement_gate(
    cfg: DetectionConfig,
    dx: float,
    dy: float,
    *,
    fps: float | None = None,
    dt_frames: int = 1,
) -> bool:
    """判断一次位移是否通过速度门控（闭区间，含边界）。

    位移按 ``dt_frames`` 归一为每帧平均位移 ``hypot(dx, dy) / dt_frames``，
    再与 :func:`speed_gate_limits` 比较；低于下限（静止/噪声）或高于上限（跳变）
    返回 ``False``。
    """
    if dt_frames < 1:
        raise ValueError("dt_frames 必须 >= 1")
    step_px = math.hypot(dx, dy) / dt_frames
    lo, hi = speed_gate_limits(cfg, fps)
    return lo <= step_px <= hi


@dataclass(frozen=True)
class Background:
    """冻结中值背景及其派生常量（每帧复用，避免重复算 headroom）。"""

    image: np.ndarray  # uint8 (H, W)
    as_float: np.ndarray  # float32
    inv_headroom: np.ndarray  # float32；unsupported 像素为 0
    supported: np.ndarray  # bool
    n_frames: int
    stats_p1_p50_p99: tuple[int, int, int]
    # 预卷帧时间噪声的空间中位 σ（灰度）；0 表示未估计（如旧调用方直接构造）
    noise_sigma: float = 0.0
    # 建立背景时检出的近过曝区域掩膜（bool）；None 视为无掩膜（旧调用方兼容）
    highlight_mask: np.ndarray | None = None
    # 高光掩膜是否非空（显式传入则沿用；否则按掩膜计算一次，供热路径快速返回）
    has_highlight: bool | None = None

    def __post_init__(self) -> None:
        if self.has_highlight is None:
            object.__setattr__(
                self,
                "has_highlight",
                self.highlight_mask is not None
                and bool(np.any(self.highlight_mask)),
            )

    def info(self) -> dict[str, object]:
        highlight_px = 0 if self.highlight_mask is None else int(np.count_nonzero(self.highlight_mask))
        total_px = int(self.image.size)
        return {
            "n_frames": self.n_frames,
            "stats_p1_p50_p99": list(self.stats_p1_p50_p99),
            "shape": list(self.image.shape),
            "noise_sigma": round(float(self.noise_sigma), 3),
            "highlight_px": highlight_px,
            "highlight_frac": round(highlight_px / total_px, 6) if total_px else 0.0,
        }


def build_background(
    frames: Sequence[np.ndarray],
    cfg: DetectionConfig = DEFAULT_CONFIG,
    *,
    row_band: int = 16,
) -> Background:
    """由预卷帧的逐像素中值生成冻结背景。

    ``frames`` 必须是同尺寸 ``uint8`` 灰度帧。按行带分块求中值，控制峰值内存：
    整栈保持 ``uint8``，中值只在 ``row_band`` 行上展开为 ``uint16``。
    """
    if len(frames) < cfg.bg_min_frames:
        raise ValueError(
            f"预卷帧不足：需要 >= {cfg.bg_min_frames} 帧，实际 {len(frames)} 帧"
        )
    first = frames[0]
    if first.ndim != 2 or first.dtype != np.uint8:
        raise ValueError(f"背景帧必须是 uint8 灰度，收到 {first.dtype} {first.shape}")
    shape = first.shape
    if any(frame.shape != shape for frame in frames):
        raise ValueError("背景帧尺寸不一致，无法求逐像素中值")

    acc = BackgroundAccumulator(shape, len(frames))
    for frame in frames:
        acc.add(frame)
    return acc.build(cfg, row_band=row_band)


def _median_contiguous(
    hwn: np.ndarray, *, row_band: int = 16, backend: str = "cpu"
) -> np.ndarray:
    """``(H, W, N)`` C 连续 uint8 栈的逐像素中值，与 ``np.median(...).astype(np.uint8)`` 逐像素一致。

    分区沿**连续末轴**推进，内存访问局部性最优（``np.partition`` 的整行
    拷贝与选择都落在连续缓冲上）。偶数 N 时取 ``(lo + hi) // 2``，与
    ``np.median`` 的 float64 均值截断在整数上等价。``row_band`` 按行分块，
    把分区工作区限制在约 ``2 * row_band * W * N`` 字节。
    """
    height, width, n = hwn.shape
    hi_k = n // 2
    lo_k = hi_k if n % 2 else hi_k - 1
    kth = [hi_k] if lo_k == hi_k else [lo_k, hi_k]
    if backend == "gpu":
        # (H, W, N) 连续栈 → utils 的 (N, H, W)，moveaxis 回看仍是 C 连续视图。
        return background_ops.median_uint8(
            np.moveaxis(hwn, -1, 0), row_band=row_band, backend="gpu"
        )
    image = np.empty((height, width), dtype=np.uint8)
    for y0 in range(0, height, row_band):
        y1 = min(height, y0 + row_band)
        part = np.partition(hwn[y0:y1], kth, axis=-1)
        if lo_k == hi_k:
            image[y0:y1] = part[..., hi_k]
        else:
            total = part[..., lo_k].astype(np.uint16)
            total += part[..., hi_k]
            total >>= 1
            image[y0:y1] = total
    return image


def median_uint8(
    stack: np.ndarray, *, row_band: int = 16, backend: str = "cpu"
) -> np.ndarray:
    """``(N, H, W)`` uint8 栈的逐像素中值，与 ``np.median(...).astype(np.uint8)`` 逐像素一致。

    偶数 N 时 ``np.median`` 取两中间值的 float64 均值再截断，等价于整数
    ``(lo + hi) // 2``；这里用 uint8 ``np.partition`` + uint16 求和，不产生 float64 栈。
    ``transpose`` 为零拷贝视图；后续按 ``row_band`` 行分块在末轴上分区。
    预卷热路径请直接用连续 ``(H, W, N)`` 布局（``BackgroundAccumulator``）。
    """
    n, height, width = stack.shape
    if n < 1:
        raise ValueError("栈为空，无法求中值")
    return _median_contiguous(
        stack.transpose(1, 2, 0), row_band=row_band, backend=backend
    )


def _mode_contiguous(
    hwn: np.ndarray, *, row_band: int = 16, backend: str = "cpu"
) -> np.ndarray:
    """``(H, W, N)`` C 连续 uint8 栈的逐像素众数（平局取并列值中位数）。

    众数定义：出现次数最多的灰度值。若多个灰度值并列最高频（如均匀分布时
    所有值都只出现一次），取这些并列值的整数中位数：奇数个并列值取中间值，
    偶数个取两中间值的 ``(lo + hi) // 2``（与 :func:`median_uint8` 的偶数口径
    一致）。因此所有值互不相同时退化为逐像素中值。

    按 ``row_band`` 行分块，只在末轴上排序与扫描；峰值内存随行带大小有界
    （比中值分区多几份同带工作区，但远小于整幅 float64 栈）。
    """
    height, width, n = hwn.shape
    if n < 1:
        raise ValueError("栈为空，无法求众数")
    if backend == "gpu":
        return background_ops.mode_uint8(
            np.moveaxis(hwn, -1, 0), row_band=row_band, backend="gpu"
        )
    image = np.empty((height, width), dtype=np.uint8)
    for y0 in range(0, height, row_band):
        y1 = min(height, y0 + row_band)
        band = hwn[y0:y1]
        h = y1 - y0
        # 排序后相同值连续成 run；run 长度 = 该值出现次数。
        ordered = np.sort(band, axis=-1)
        idx = np.arange(n, dtype=np.int32)
        starts = np.empty((h, width, n), dtype=bool)
        starts[..., 0] = True
        np.not_equal(ordered[..., 1:], ordered[..., :-1], out=starts[..., 1:])
        # 每个位置所属 run 的起点下标。
        run_start = np.maximum.accumulate(
            np.where(starts, idx, np.int32(0)), axis=-1
        )
        # 严格位于该位置之后的下一 run 起点下标（没有则为 n）。
        next_start = np.where(starts, idx, np.int32(n))
        after = np.empty_like(next_start)
        after[..., :-1] = next_start[..., 1:]
        after[..., -1] = n
        run_end = np.minimum.accumulate(after[..., ::-1], axis=-1)[..., ::-1]
        run_len = run_end - run_start  # int32 (h, W, N)
        max_len = run_len.max(axis=-1, keepdims=True)
        selected = run_len == max_len
        # 所有最高频 run 长度同为 max_len，故各并列值在 selected 中出现次数
        # 相等；直接取 selected 元素（已升序）的中位即等于并列值的中位。
        cum = np.cumsum(selected, axis=-1, dtype=np.int32)
        total = cum[..., -1]
        lo_rank = (total - 1) // 2
        hi_rank = total // 2
        lo_pos = np.argmax(cum > lo_rank[..., None], axis=-1)
        hi_pos = np.argmax(cum > hi_rank[..., None], axis=-1)
        lo_val = np.take_along_axis(ordered, lo_pos[..., None], axis=-1)[..., 0]
        hi_val = np.take_along_axis(ordered, hi_pos[..., None], axis=-1)[..., 0]
        total_val = lo_val.astype(np.uint16)
        total_val += hi_val
        total_val >>= 1
        image[y0:y1] = total_val
    return image


def mode_uint8(
    stack: np.ndarray, *, row_band: int = 16, backend: str = "cpu"
) -> np.ndarray:
    """``(N, H, W)`` uint8 栈的逐像素众数；平局取并列值整数中位数。

    ``transpose`` 为零拷贝视图，逐行带在末轴上排序（同 :func:`median_uint8`）。
    空栈、非 3 维或非 uint8 输入抛 ``ValueError``。
    """
    if stack.ndim != 3:
        raise ValueError(f"众数栈必须是 3 维 (N, H, W)，收到 {stack.ndim} 维")
    n, _height, _width = stack.shape
    if n < 1:
        raise ValueError("栈为空，无法求众数")
    if stack.dtype != np.uint8:
        raise ValueError(f"众数栈必须是 uint8，收到 {stack.dtype}")
    return _mode_contiguous(
        stack.transpose(1, 2, 0), row_band=row_band, backend=backend
    )


def build_mode_background(
    stack: np.ndarray,
    cfg: DetectionConfig = DEFAULT_CONFIG,
    *,
    row_band: int = 16,
) -> Background:
    """由 ``(H, W, N)`` uint8 连续栈构建逐像素众数背景（动态背景构建入口）。"""
    if stack.ndim != 3 or stack.dtype != np.uint8:
        raise ValueError(
            f"众数背景栈必须是 (H, W, N) uint8，收到 {stack.dtype} {stack.shape}"
        )
    if stack.shape[-1] < 1:
        raise ValueError("栈为空，无法求众数")
    _, _, highlight_mask = highlight_stats_from_frames(
        stack, cfg, row_band=row_band
    )
    image = _mode_contiguous(stack, row_band=row_band, backend=cfg.compute_backend)
    image[highlight_mask] = 0
    noise_sigma = _estimate_noise_sigma(stack, image, row_band=row_band, exclude=highlight_mask)
    return _make_background(
        image,
        cfg,
        n_frames=int(stack.shape[-1]),
        noise_sigma=noise_sigma,
        highlight_mask=highlight_mask,
    )


class DynamicBackgroundWindow:
    """最近 ``capacity`` 个确认干净帧的环形缓冲（供动态逐像素众数背景使用）。

    预先分配 ``(H, W, capacity)`` C 连续 uint8 栈：未满时顺序写入，满后覆盖
    最旧槽位（环形回卷）。逐像素众数与帧顺序无关，回卷后直接对整栈求众数。
    每次重置（``clear``）递增 :attr:`generation`，在途后台构建据此与窗口身份
    一起判定过期结果并丢弃。
    """

    def __init__(self, shape: tuple[int, int], capacity: int) -> None:
        if int(capacity) <= 0:
            raise ValueError("capacity 必须 > 0")
        self._shape = (int(shape[0]), int(shape[1]))
        self._capacity = int(capacity)
        self._stack = np.empty(self._shape + (self._capacity,), dtype=np.uint8)
        self._count = 0
        self._write_pos = 0
        # 自上次启动构建（或清空）以来新增的干净帧数：满 capacity 才再次触发。
        self._since_build = 0
        self._generation = 0

    @property
    def shape(self) -> tuple[int, int]:
        return self._shape

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def count(self) -> int:
        return self._count

    @property
    def full(self) -> bool:
        return self._count >= self._capacity

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def rebuild_due(self) -> bool:
        """窗口已满且又积累了足够新干净帧（至少再次周转一个窗口）。"""
        return self._count >= self._capacity and self._since_build >= self._capacity

    def add(self, frame: np.ndarray) -> None:
        if frame.ndim != 2 or frame.dtype != np.uint8:
            raise ValueError(f"动态背景帧必须是 uint8 灰度，收到 {frame.dtype} {frame.shape}")
        if frame.shape != self._shape:
            raise ValueError("动态背景帧尺寸不一致")
        if self._count < self._capacity:
            self._stack[..., self._count] = frame
            self._count += 1
        else:
            self._stack[..., self._write_pos] = frame
            self._write_pos = (self._write_pos + 1) % self._capacity
        self._since_build += 1

    def clear(self) -> None:
        self._count = 0
        self._write_pos = 0
        self._since_build = 0
        self._generation += 1

    def snapshot(self) -> np.ndarray:
        """返回当前已填充帧的连续 ``(H, W, count)`` 副本（供后台构建读）。"""
        if self._count == 0:
            raise ValueError("动态背景窗口为空")
        if self._count < self._capacity:
            return np.ascontiguousarray(self._stack[..., : self._count])
        # 满窗时栈内是环形顺序，众数对顺序不敏感，直接整体拷贝。
        return self._stack.copy()

    def begin_build(self) -> tuple[np.ndarray, int] | None:
        """若到期则取快照并把新帧计数清零；否则返回 ``None``。"""
        if not self.rebuild_due:
            return None
        snapshot = self.snapshot()
        generation = self._generation
        self._since_build = 0
        return snapshot, generation

    def build(
        self, cfg: DetectionConfig = DEFAULT_CONFIG, *, row_band: int = 16
    ) -> Background:
        if not self.full:
            raise ValueError(
                f"动态背景窗口未满：需要 {self._capacity} 帧，实际 {self._count} 帧"
            )
        return build_mode_background(self.snapshot(), cfg, row_band=row_band)


class BackgroundAccumulator:
    """预分配 ``(H, W, N)`` C 连续 uint8 栈，逐帧写入；避免“帧列表 + 栈拷贝”双份缓冲。

    帧平面按 ``stack[..., i]`` 写入（沿末轴 strided，单帧 2 MiB 拷贝），中值
    构建沿同一末轴分区，所需工作区约为 ``row_band`` 行，把构建峰值压到约
    ``2 * row_band * W * N`` 字节。默认 ``row_band=16`` 在 1920×1080×360 口径下
    构建峰值约 23 MiB。
    """

    def __init__(self, shape: tuple[int, int], capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity 必须 > 0")
        self._shape = (int(shape[0]), int(shape[1]))
        self._stack = np.empty(self._shape + (int(capacity),), dtype=np.uint8)
        self._count = 0

    @property
    def shape(self) -> tuple[int, int]:
        return self._shape

    @property
    def count(self) -> int:
        return self._count

    @property
    def capacity(self) -> int:
        return int(self._stack.shape[-1])

    def add(self, frame: np.ndarray) -> None:
        if frame.ndim != 2 or frame.dtype != np.uint8:
            raise ValueError(f"背景帧必须是 uint8 灰度，收到 {frame.dtype} {frame.shape}")
        if frame.shape != self._shape:
            raise ValueError("背景帧尺寸不一致，无法求逐像素中值")
        if self._count >= self.capacity:
            raise ValueError("背景帧已满")
        self._stack[..., self._count] = frame
        self._count += 1

    def build(self, cfg: DetectionConfig = DEFAULT_CONFIG, *, row_band: int = 16) -> Background:
        if self._count < cfg.bg_min_frames:
            raise ValueError(
                f"预卷帧不足：需要 >= {cfg.bg_min_frames} 帧，实际 {self._count} 帧"
            )
        stack = self._stack[..., : self._count]
        _, _, highlight_mask = highlight_stats_from_frames(
            stack, cfg, row_band=row_band
        )
        image = _median_contiguous(
            stack,
            row_band=row_band,
            backend=cfg.compute_backend,
        )
        image[highlight_mask] = 0
        noise_sigma = _estimate_noise_sigma(
            stack, image, row_band=row_band, exclude=highlight_mask
        )
        background = _make_background(
            image,
            cfg,
            n_frames=self._count,
            noise_sigma=noise_sigma,
            highlight_mask=highlight_mask,
        )
        logger.debug(
            "冻结背景就绪: n={} {} p50={} noise_sigma={:.2f} highlight_px={}",
            self._count,
            self._shape,
            background.stats_p1_p50_p99[1],
            background.noise_sigma,
            int(np.count_nonzero(highlight_mask)),
        )
        return background


def _estimate_noise_sigma(
    hwn: np.ndarray, image: np.ndarray, *, row_band: int = 16, exclude: np.ndarray | None = None
) -> float:
    """由背景栈估计逐帧时间噪声 σ（灰度）。

    每个像素取 ``mean|frame - median|``，对全画面取中位（避免运动目标/局部亮区
    抬高估计），再按高斯关系 ``σ = sqrt(pi/2) * E|X - μ|`` 换算。
    """
    height, width, _n = hwn.shape
    image16 = image.astype(np.int16)
    dev = np.empty((height, width), dtype=np.float32)
    for y0 in range(0, height, row_band):
        y1 = min(height, y0 + row_band)
        band = hwn[y0:y1].astype(np.int16)
        band -= image16[y0:y1, :, None]
        np.abs(band, out=band)
        dev[y0:y1] = band.mean(axis=-1, dtype=np.float32)
    if exclude is not None and exclude.any():
        dev = dev[~exclude]
        if not dev.size:
            return 0.0
    return float(np.median(dev)) * 1.2533141373155


def highlight_stats_from_frames(
    hwn: np.ndarray,
    cfg: DetectionConfig = DEFAULT_CONFIG,
    *,
    row_band: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """由建立背景的 ``(H, W, N)`` uint8 栈计算近过曝统计。

    返回 ``(near, core, mask)``：``near`` 为逐像素近过曝帧数，``core`` 为满足
    ``highlight_frame_frac`` 的核心像素，``mask`` 为按 ``highlight_dilate`` 外扩后的
    最终掩膜。按行带统计避免为整栈再分配一份全幅布尔图。
    """
    height, width, n = hwn.shape
    near = np.zeros((height, width), dtype=np.int32)
    if not cfg.highlight_mask_enabled or n == 0:
        empty = np.zeros((height, width), dtype=bool)
        return near, empty, empty
    gray = np.uint8(cfg.highlight_gray)
    for y0 in range(0, height, row_band):
        y1 = min(height, y0 + row_band)
        # 逐像素求 >= gray 的帧数；单带临时布尔图大小 ≈ row_band * W * N。
        near[y0:y1] = np.count_nonzero(hwn[y0:y1] >= gray, axis=2)
    core = near > 0 if cfg.highlight_frame_frac == 0 else near / n >= cfg.highlight_frame_frac
    mask = core
    if cfg.highlight_dilate > 0 and core.any():
        size = 2 * int(cfg.highlight_dilate) + 1
        mask = cv2.dilate(core.astype(np.uint8), np.ones((size, size), np.uint8)) > 0
    return near, core, mask


def _make_background(
    image: np.ndarray,
    cfg: DetectionConfig,
    *,
    n_frames: int,
    noise_sigma: float = 0.0,
    highlight_mask: np.ndarray | None = None,
) -> Background:
    image = np.ascontiguousarray(image, dtype=np.uint8)
    bg_f = image.astype(np.float32)
    headroom = 255.0 - bg_f
    if highlight_mask is None:
        highlight_mask = np.zeros(image.shape, dtype=bool)
    else:
        highlight_mask = np.ascontiguousarray(highlight_mask, dtype=bool)
    supported = (
        (not cfg.thresholds_enabled) | (headroom > float(cfg.headroom_min))
    ) & ~highlight_mask
    inv_headroom = np.where(supported, 1.0 / (headroom + 1e-6), 0.0).astype(np.float32)
    valid = image[~highlight_mask] if highlight_mask.any() else image
    stats = (
        int(np.percentile(valid, 1)),
        int(np.median(valid)),
        int(np.percentile(valid, 99)),
    ) if valid.size else (0, 0, 0)
    return Background(
        image=image,
        as_float=bg_f,
        inv_headroom=inv_headroom,
        supported=supported,
        n_frames=n_frames,
        stats_p1_p50_p99=stats,
        noise_sigma=noise_sigma,
        highlight_mask=highlight_mask,
    )


@dataclass(frozen=True)
class Detection:
    """单个候选斑点（坐标为源帧像素坐标，y 向下）。"""

    cx: float
    cy: float
    bbox_x: int
    bbox_y: int
    bbox_w: int
    bbox_h: int
    area: int
    score: float

    def as_dict(self) -> dict[str, float | int]:
        return {
            "cx": self.cx,
            "cy": self.cy,
            "bbox_x": self.bbox_x,
            "bbox_y": self.bbox_y,
            "bbox_w": self.bbox_w,
            "bbox_h": self.bbox_h,
            "area": self.area,
            "score": self.score,
        }


@dataclass(frozen=True)
class Observation:
    """轨迹上的一个观测点（只记录真实检测，不含预测点）。"""

    track_id: int
    frame_index: int
    cx: float
    cy: float
    bbox_x: int
    bbox_y: int
    bbox_w: int
    bbox_h: int
    area: int
    score: float

    @classmethod
    def from_detection(cls, track_id: int, frame_index: int, det: Detection) -> "Observation":
        return cls(
            track_id=track_id,
            frame_index=frame_index,
            cx=det.cx,
            cy=det.cy,
            bbox_x=det.bbox_x,
            bbox_y=det.bbox_y,
            bbox_w=det.bbox_w,
            bbox_h=det.bbox_h,
            area=det.area,
            score=det.score,
        )

    def as_dict(self) -> dict[str, float | int]:
        return {
            "track_id": self.track_id,
            "frame_index": self.frame_index,
            "cx": self.cx,
            "cy": self.cy,
            "bbox_x": self.bbox_x,
            "bbox_y": self.bbox_y,
            "bbox_w": self.bbox_w,
            "bbox_h": self.bbox_h,
            "area": self.area,
            "score": self.score,
        }


def enhance_frame(frame: np.ndarray, cfg: DetectionConfig) -> np.ndarray:
    """画面对比度增强：CLAHE 摊开动态范围，可选重新对中基线。

    只返回送给检测链路的副本，**调用方原始帧不变**。``enhance_contrast`` 关闭时
    直接返回入参本身（零拷贝，行为与原实现逐位一致）。

    ``enhance_recenter`` 用于抵消均衡后的整体亮度偏移：取增强帧的中位灰度作为
    新基线并在 ``uint8`` 上平移回原位，使 ``raw_floor``（绝对灰度门限）仍按原始
    口径生效，而不是被均衡结果虚高或压低。
    """
    if not cfg.enhance_contrast:
        return frame
    enhanced = _enhance_frame_cached(frame, cfg)
    if cfg.enhance_recenter:
        baseline = int(np.median(frame))
        shift = baseline - int(np.median(enhanced))
        if shift != 0:
            shifted = enhanced.astype(np.int16)
            shifted += shift
            np.clip(shifted, 0, 255, out=shifted)
            enhanced = shifted.astype(np.uint8)
    return enhanced


def _enhance_frame_cached(frame: np.ndarray, cfg: DetectionConfig) -> np.ndarray:
    """按 ``(clip_limit, tile_grid)`` 复用 CLAHE 对象后应用。

    ``cv2.CLAHE`` 只是配置对象，构造时不做逐像素工作；每帧重建纯属浪费。
    缓存只按参数键存在，参数一变立即换新对象，输出与「每次新建」逐位一致。
    """
    key = (float(cfg.enhance_clip_limit), int(cfg.enhance_tile_grid))
    cached = _CLAHE_CACHE.get(key)
    if cached is None:
        cached = cv2.createCLAHE(clipLimit=key[0], tileGridSize=(key[1], key[1]))
        if len(_CLAHE_CACHE) >= _CLAHE_CACHE_LIMIT:
            _CLAHE_CACHE.clear()
        _CLAHE_CACHE[key] = cached
    return cached.apply(frame)


def denoise_residual(
    residual: np.ndarray, cfg: DetectionConfig
) -> np.ndarray:
    """残差图降噪：可选 5×5 中值与 3×3 盒式模糊，顺序为「先中值后模糊」。

    只在 ``(D, G)`` 的**原始残差**上做，再从干净的 D 重算 G，保证双门限口径
    一致；而不是对已经 gamma 压缩的增强图做滤波（那会在阈值附近引入非线性抬升）。
    关闭时直接返回入参本身。
    """
    if not cfg.residual_median and not cfg.residual_blur:
        return residual
    out = cv2.medianBlur(residual, 5) if cfg.residual_median else residual
    if cfg.residual_blur:
        out = cv2.blur(out, (3, 3))
    return out


def _residual_stats(diff: np.ndarray) -> dict[str, float]:
    """残差统计（供诊断日志）：中位、p99、p999、最大值与门限以上像素占比。"""
    sample = diff[::4, ::4]
    return {
        "med": round(float(np.median(sample)), 2),
        "p99": round(float(np.percentile(sample, 99)), 2),
        "p999": round(float(np.percentile(sample, 99.9)), 2),
        "max": round(float(sample.max()), 1),
    }


def residual_maps(
    frame: np.ndarray,
    bg: Background,
    cfg: DetectionConfig,
    *,
    gain: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """返回 ``(D, G)``：原始残差（0..255 浮点）与归一化 Gamma 增强残差（0..1）。

    残差按**当前帧曝光增益**归一：``D = max(I - g·B, 0)``，``g`` 由
    :func:`exposure_gain` 给出（整帧中值比，夹在配置区间内）；``g = 1`` 时与旧
    实现逐位一致。有状态调用方（:class:`DetectorPipeline`）会传入当前 g 并复用
    同一次抽样结果，无状态调用方默认 1.0。
    """
    if gain == 1.0:
        diff = np.subtract(frame, bg.as_float, dtype=np.float32)
    else:
        diff = np.subtract(frame, bg.as_float * np.float32(gain), dtype=np.float32)
    np.maximum(diff, 0.0, out=diff)
    if bg.highlight_mask is not None:
        diff[bg.highlight_mask] = 0
    diff = denoise_residual(diff, cfg)
    if bg.highlight_mask is not None and (cfg.residual_median or cfg.residual_blur):
        diff[bg.highlight_mask] = 0
    ratio = diff * bg.inv_headroom
    np.clip(ratio, 0.0, 1.0, out=ratio)
    enhanced = np.power(ratio, cfg.gamma)
    return diff, enhanced


def exposure_gain(
    frame: np.ndarray,
    bg: Background,
    cfg: DetectionConfig = DEFAULT_CONFIG,
    stride: int = EXPOSURE_SAMPLE_STRIDE,
) -> float:
    """整帧曝光/照明增益 ``g = Σ(I·B) / Σ(B²)``（抽样，夹在配置区间内）。

    用亮度加权的**最小二乘比值**而不是中值比：暗场中位灰度只有 6–8 个离散值，
    中值比会随 1 个灰度的量化跳动估出 0.857/1.143 的伪增益，按 ``g·B`` 相减后
    把亮背景结构整体抬高或压低 14%，在高纹理区凭空放大出大量残差。最小二乘对
    亮像素加权（B² 权重），暗区量化跳动的贡献可忽略；实测静态 UVC 帧估计稳定在
    0.995–1.003（中值比 0.857–1.333）。抽到全黑（``Σ(B²)=0``）等退化情形回退
    1.0，不做任何归一；目标面积占比 <0.1% 时对估计无影响。
    """
    if not cfg.exposure_normalize:
        return 1.0
    step = max(1, int(stride))
    span = (slice(None, None, step),) * 2
    cur = frame[span].astype(np.float64, copy=False)
    ref = bg.as_float[span].astype(np.float64, copy=False)
    denom = float(np.dot(ref.ravel(), ref.ravel()))
    if denom <= 0.0:
        return 1.0
    num = float(np.dot(cur.ravel(), ref.ravel()))
    if num <= 0.0:
        return 1.0
    return float(np.clip(num / denom, cfg.exposure_gain_min, cfg.exposure_gain_max) if cfg.exposure_gain_limits_enabled else num / denom)


def residual_noise_sigma(
    residuals: Sequence[np.ndarray], cfg: DetectionConfig = DEFAULT_CONFIG
) -> float:
    """由最近若干帧残差的**时间差分** MAD 估计当前噪声 σ。

    与预卷内 ``noise_sigma`` 不同，这里只量「亮度已经按增益归一之后」仍在抖动的
    部分：照明涨落被 g(t) 抵消，剩下的是真实传感器/量化噪声。样本不足 2 帧时
    回退 0（由调用方用预卷 σ 兜底）。
    """
    if len(residuals) < 2:
        return 0.0
    sample = max(1, len(residuals) // 8)
    dive = np.abs(np.diff(residuals, axis=0))  # (N-1, H, W)
    dive = dive[:, ::sample, ::sample]
    return float(1.4826 * np.median(dive)) / 2.0**0.5


def anomaly_floor(
    raw: np.ndarray,
    sigma: float,
    cfg: DetectionConfig = DEFAULT_CONFIG,
) -> float | None:
    """大范围偏离冻结背景时的额外门限；正常画面返回 None。

    判据：残差峰值 / 残差中值（峰值比）低于 ``anomaly_threshold`` 即认为整幅画面
    都在偏离背景（增益/照明突变），此时门限放宽到 ``anomaly_k·σ``。中位取全图
    一半像素，目标占比极小时不会把「有目标」误认成「背景整体抬升」。
    """
    if not cfg.anomaly_floor_enabled or cfg.anomaly_k <= 0 or sigma <= 0:
        return None
    med = float(np.median(raw[::4, ::4]))
    peak = float(raw.max())
    if peak <= 0.0 or peak / max(med, 1e-6) >= cfg.anomaly_threshold:
        return None
    return float(cfg.anomaly_k * sigma)



def exposure_mean_abs(
    frame: np.ndarray, bg: Background, stride: int = EXPOSURE_SAMPLE_STRIDE
) -> float:
    """抽样 ``mean|I - B|``，用于全局曝光突变判定。"""
    diff = frame[::stride, ::stride].astype(np.int16) - bg.image[::stride, ::stride]
    np.abs(diff, out=diff)
    if bg.highlight_mask is not None:
        diff = diff[~bg.highlight_mask[::stride, ::stride]]
    return float(diff.mean()) if diff.size else 0.0


def sampled_mean_brightness(frame: np.ndarray, stride: int = EXPOSURE_SAMPLE_STRIDE) -> float:
    """抽样整帧平均亮度（用于曝光突变后的稳帧判定）。"""
    return float(frame[::stride, ::stride].mean(dtype=np.float64))


def background_brightness_offset(
    frame: np.ndarray, bg: Background, stride: int = EXPOSURE_SAMPLE_STRIDE
) -> float:
    """抽样 ``|mean(I) - mean(B)|``：背景整体亮度失配量（带符号漂移的绝对值）。

    与 :func:`exposure_mean_abs` 的区别是局部目标/噪声会互相抵消，只反映整幅
    亮度是否还对得上冻结背景，因此适合判定「慢了但没停」的曝光/光源漂移。
    """
    span = (slice(None, None, max(1, int(stride))),) * 2
    if bg.highlight_mask is not None:
        valid = ~bg.highlight_mask[span]
        return abs(float(frame[span][valid].mean()) - float(bg.image[span][valid].mean())) if valid.any() else 0.0
    return abs(
        float(frame[span].mean(dtype=np.float64))
        - float(bg.image[span].mean(dtype=np.float64))
    )


def raw_floor_threshold(bg: Background, cfg: DetectionConfig) -> float:
    """双门限里的绝对残差门限 D：``max(raw_floor, noise_floor_k·σ)``。"""
    raw_floor = float(cfg.raw_floor) if cfg.thresholds_enabled else 0.0
    if cfg.noise_floor_enabled and cfg.noise_floor_k > 0 and bg.noise_sigma > 0:
        raw_floor = max(raw_floor, float(cfg.noise_floor_k) * bg.noise_sigma)
    return raw_floor


def adaptive_raw_floor(
    bg: Background,
    cfg: DetectionConfig,
    raw: np.ndarray,
    *,
    sigma_res: float = 0.0,
    gain_rate: float = 0.0,
) -> float:
    """当前帧实际使用的原始残差门限 D（随画面整体亮度变化率调整）。

    ``floor = max(raw_floor_threshold, ④) · (1 + gain_rate_k·λ)``，其中
    ④ 取以下额外约束的最大值：

    - ``noise_floor_k·σ_res``：最近若干帧残差（已按增益归一）的时间噪声，
      取代预卷 σ —— 预卷 σ 会把光照涨落一起计成噪声；
    - :func:`anomaly_floor`：画面大范围偏离冻结背景（峰值比低）时的 8σ 保护。

    ``λ``（逐帧增益变化率）只做**收紧**：照明快速跳变时门限抬高，缓慢漂移时
    回到名义值。``sigma_res``/``gain_rate`` 都为 0 时退化为 ``raw_floor_threshold``。
    """
    floor = raw_floor_threshold(bg, cfg)
    if cfg.noise_floor_enabled and sigma_res > 0 and cfg.noise_floor_k > 0:
        floor = max(floor, float(cfg.noise_floor_k) * float(sigma_res))
    extra = anomaly_floor(raw, sigma_res, cfg)
    if extra is not None:
        floor = max(floor, extra)
    if cfg.gain_rate_enabled and gain_rate > 0 and cfg.gain_rate_k > 0:
        floor *= 1.0 + float(cfg.gain_rate_k) * float(gain_rate)
    return float(floor)


def mask_from_residuals(
    raw: np.ndarray, enhanced: np.ndarray, bg: Background, cfg: DetectionConfig
) -> np.ndarray:
    """双门限（G ≥ thr 且 D ≥ D_eff）的布尔掩膜；**不含**自适应门限。

    这是最基础的静态口径（``D_eff = raw_floor_threshold``），保持向后兼容；
    判定链路实际使用的条目请用 :func:`detection_criteria`，它有唯一实现。
    """
    mask = ((enhanced >= cfg.thr) if cfg.thresholds_enabled else np.ones_like(enhanced, dtype=bool)) & ((raw >= raw_floor_threshold(bg, cfg)) if cfg.thresholds_enabled else np.ones_like(raw, dtype=bool))
    return _exclude_highlight_mask(mask, bg)


def _exclude_highlight_mask(mask: np.ndarray, bg: Background) -> np.ndarray:
    """从候选掩膜中剔除建立背景阶段检出的近过曝区域（显示与判定共用）。"""
    highlight = bg.highlight_mask
    if highlight is None or not bg.has_highlight:
        return mask
    idx = np.flatnonzero(highlight)
    if idx.size == 0:
        return mask
    out = mask.copy()
    out.ravel()[idx] = 0
    return out


#: 判定链路（:func:`detect` 与 :class:`DetectorPipeline.analyze` 的 ``processed``）
#: 共用的唯一双门限实现。返回值 ``(mask, raw)``：``raw`` 是需要复用的原始残差，
#: 调用方拿到可直接转成显示掩膜，避免同一条链路上重复算残差。
def detection_criteria(
    frame: np.ndarray,
    bg: Background,
    cfg: DetectionConfig = DEFAULT_CONFIG,
    *,
    gain: float = 1.0,
    sigma_res: float = 0.0,
    gain_rate: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """判定的唯一口径：``(G >= thr) & (D >= adaptive_raw_floor)``，附带原始残差。

    2026-12-18 起 :func:`detect` 与界面「处理后」掩膜都走这里：此前
    ``DetectorPipeline.analyze(want_processed=True)`` 手写了一遍同样的判定，且引用
    了未赋值的局部变量 ``raw_s``（``UnboundLocalError``），既重复又出错。现在只有
    一份实现，显示与真实判定不可能再漂移。
    """
    raw, enhanced = residual_maps(frame, bg, cfg, gain=gain)
    floor = adaptive_raw_floor(bg, cfg, raw, sigma_res=sigma_res, gain_rate=gain_rate)
    mask = _dual_threshold_mask(raw, enhanced, cfg, floor)
    return _exclude_highlight_mask(mask, bg), raw, enhanced


def _detection_criteria_sparse(
    frame: np.ndarray,
    bg: Background,
    cfg: DetectionConfig = DEFAULT_CONFIG,
    *,
    gain: float = 1.0,
    sigma_res: float = 0.0,
    gain_rate: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """实时热路径的判定：与 :func:`detection_criteria` 逐位一致，但只算候选像素。

    全分辨率热路径改走 OpenCV 多线程算术：uint8 帧直接与 float32 背景相减到
    CV_32F（与 ``np.subtract(dtype=float32)`` 逐位一致）并取正。昂贵算子只作用于
    稀疏候选：先按原始门限取候选坐标，无候选立即返回；有候选才在这些坐标上算
    ``min(raw * inv_headroom, 1) ** gamma`` 并筛 ``>= thr``（与整幅
    ``cv2.multiply`` + ``THRESH_TRUNC`` + ``np.power`` 逐位一致）。
    未写 ``enhanced`` 的位置保持未初始化：下游只读取连通域内部像素，它们全部落在
    ``mask`` 内（``mask`` 由连通域输入产生），不会读到其它位置。
    仅适用于关闭残差降噪默认配置；调用方在启用降噪时回退 :func:`detection_criteria`。
    """
    if gain == 1.0:
        diff = cv2.subtract(frame, bg.as_float, dtype=cv2.CV_32F)
    else:
        diff = cv2.subtract(
            frame, bg.as_float * np.float32(gain), dtype=cv2.CV_32F
        )
    # diff 此后不再使用，阈值化就地写回省一次整幅 float32 分配。
    raw = cv2.threshold(diff, 0.0, 0.0, cv2.THRESH_TOZERO, dst=diff)[1]
    if bg.highlight_mask is not None:
        raw[bg.highlight_mask] = 0
    floor = adaptive_raw_floor(bg, cfg, raw, sigma_res=sigma_res, gain_rate=gain_rate)
    coarse = cv2.compare(raw, float(floor), cv2.CMP_GE)
    if cv2.countNonZero(coarse) == 0:
        # 空候选：下游 detect_from_criteria 见空掩膜立即返回，不读 enhanced；
        # 不分配整幅图，仅返回形状 (0, 0) 的占位数组。
        return np.zeros(raw.shape, dtype=bool), raw, np.empty((0, 0), dtype=raw.dtype)
    enhanced = np.empty_like(raw)
    pts = cv2.findNonZero(coarse)
    if pts.ndim == 3:
        pts = pts[:, 0, :]
    rows = pts[:, 1]
    cols = pts[:, 0]
    # 只在候选像素上复现 ratio = min(raw*inv_headroom, 1)；候选恒为正，
    # 与整幅 cv2.multiply + THRESH_TRUNC 逐位一致，省掉两张全幅浮点图。
    ratio_vals = raw[rows, cols] * bg.inv_headroom[rows, cols]
    ratio_vals = np.minimum(ratio_vals, np.float32(1.0))
    values = np.power(ratio_vals, cfg.gamma)
    keep = (values >= np.float32(cfg.thr)) if cfg.thresholds_enabled else np.ones(values.shape, dtype=bool)
    mask = np.zeros(raw.shape, dtype=bool)
    mask[rows[keep], cols[keep]] = True
    enhanced[rows[keep], cols[keep]] = values[keep]
    return _exclude_highlight_mask(mask, bg), raw, enhanced


def _dual_threshold_mask(
    raw: np.ndarray,
    enhanced: np.ndarray,
    cfg: DetectionConfig,
    floor: float,
) -> np.ndarray:
    """``(G >= thr) & (D >= floor)``；先取大范围低门限的 ``D >= floor``，再在里面
    细化 ``G >= thr``。

    结果与逐元素 ``(a >= t1) & (b >= t2)`` 逐位一致，但避免为整幅画面再做一次
    全分辨率 ``float32`` 比较：残差图上「超过原始门限」的像素通常远少于 1%
    （静态空场几乎为零），细化只落在这些坐标上。残差为空时直接返回同尺寸的空
    ``bool`` 掩膜。
    """
    coarse = raw >= floor
    if not bool(coarse.any()):
        return np.zeros(raw.shape, dtype=bool)
    return coarse & ((enhanced >= cfg.thr) if cfg.thresholds_enabled else np.ones_like(enhanced, dtype=bool))


def detection_mask(
    frame: np.ndarray,
    bg: Background,
    cfg: DetectionConfig = DEFAULT_CONFIG,
    *,
    gain: float = 1.0,
    sigma_res: float = 0.0,
    gain_rate: float = 0.0,
) -> np.ndarray:
    """判定用的阈值降噪二值掩膜（``uint8`` 0/255），供界面「处理后」显示。

    与 :func:`detect` 走**同一个** :func:`detection_criteria`，因此画面上亮着的
    就是被判定链路当作候选前景的像素。``gain``/``sigma_res``/``gain_rate`` 与
    :func:`detect` 同名同义；实时界面请把 pipeline 当帧的实测值传进来，否则会
    系统性低估（增益归一与自适应门限没生效）。只用于诊断显示，``0``/``255``
    两档便于直观看背景是否扣干净。
    """
    mask, _raw, _enhanced = detection_criteria(
        frame, bg, cfg, gain=gain, sigma_res=sigma_res, gain_rate=gain_rate
    )
    return np.where(mask, 255, 0).astype(np.uint8)


def detect(
    frame: np.ndarray,
    bg: Background,
    cfg: DetectionConfig = DEFAULT_CONFIG,
    *,
    gain: float = 1.0,
    sigma_res: float = 0.0,
    gain_rate: float = 0.0,
    return_maps: bool = False,
) -> list[Detection] | tuple[list[Detection], np.ndarray]:
    """单帧双门限分割 + 8 连通域 + 面积/尺寸/亮背景过滤。

    ``gain`` 是当前帧曝光增益（见 :func:`exposure_gain`）；``sigma_res`` /
    ``gain_rate`` 由有状态调用方（:class:`DetectorPipeline`）维护，用于
    「随画面整体亮度变化率调整」门限（见 :func:`adaptive_raw_floor`）。三者取默认
    值时行为与旧实现一致。``return_maps`` 为真时同时返回本次实际使用的原始残差
    ``D``，供诊断掩膜复用同一次计算。
    """
    mask, raw, enhanced = detection_criteria(
        frame,
        bg,
        cfg,
        gain=gain,
        sigma_res=sigma_res,
        gain_rate=gain_rate,
    )
    detections = _detections_from_mask(mask, frame, enhanced, bg, cfg, raw=raw)
    if return_maps:
        return detections, raw
    return detections


def detect_from_criteria(
    mask: np.ndarray,
    enhanced_frame: np.ndarray,
    enhanced: np.ndarray,
    background: Background,
    cfg: DetectionConfig = DEFAULT_CONFIG,
    *,
    raw: np.ndarray | None = None,
    gain: float = 1.0,
) -> list[Detection]:
    """把 :func:`detection_criteria` 的结果直接转成检测列表（不再重算残差）。

    实时链路上 ``analyze`` 已判定一次；再调 :func:`detect` 会把整条残差链路
    （全分辨率减法、gamma、双门限）按同一参数算第二遍。这里复用 ``mask``、
    原始帧、``enhanced`` 与 :class:`Background`，结果与 ``detect(..., return_maps=False)``
    逐项一致。``raw`` / ``gain`` 供局部纹理相对残差门控读取连通域峰值残差；
    未传 ``raw`` 时仅按 ``gain`` 在连通域内补算该峰值（不重算整幅残差）。
    """
    return _detections_from_mask(
        mask, enhanced_frame, enhanced, background, cfg, raw=raw, gain=gain
    )


def _frame_is_bright(frame: np.ndarray, comp: np.ndarray, cfg: DetectionConfig) -> bool:
    """连通域（``comp`` 布尔掩膜）在**当前帧**上是否亮到判为亮区/过曝伪影。

    两道判据任一命中即判亮：帧灰度最大值 ``>= frame_bright_max``（灯点/反光），
    或帧灰度 ``>= saturated_gray`` 的像素占比 ``>= frame_saturated_frac``（过曝
    平顶）。见 :class:`DetectionConfig` 的 ``frame_bright_max`` 段说明。
    """
    px = frame[comp]
    if px.size == 0:
        return False
    # frame_bright_max=255 作为关闭帧亮度最大值的哨兵（255 是合法上界，无法用越界值表示关闭）；
    # 默认 200 时生效，把 200–255 的灯点/反光拒掉。
    if (
        cfg.frame_bright_enabled
        and cfg.frame_bright_max < 255
        and int(px.max()) >= cfg.frame_bright_max
    ):
        return True
    if cfg.frame_saturated_enabled and cfg.frame_saturated_frac <= 1.0:
        frac = float(np.count_nonzero(px >= cfg.saturated_gray)) / float(px.size)
        if frac >= cfg.frame_saturated_frac:
            return True
    return False


def _background_texture_patch(
    bg: Background, bbox: tuple[int, int, int, int], pad: int
) -> np.ndarray:
    """连通域外扩 ``pad`` 像素后的背景窗口（按图像边界裁剪）。"""
    x, y, w, h = bbox
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(bg.image.shape[1], x + w + pad)
    y1 = min(bg.image.shape[0], y + h + pad)
    return bg.image[y0:y1, x0:x1]


def _background_texture_scale(
    bg: Background,
    bbox: tuple[int, int, int, int],
    pad: int,
    cfg: DetectionConfig = DEFAULT_CONFIG,
) -> float:
    """连通域外扩 ``pad`` 像素的背景局部结构尺度（灰度）。

    取邻域内背景灰度的空间标准差与 Sobel 梯度幅值 p90 的较大者：前者衡量
    随机/块状纹理的起伏幅度，后者衡量细亮线、导轨边缘等「低 std 高对比」结构。
    梯度分位数走 ``utils.image.region_ops.gradient_quantile``；CPU 后端与本地
    ``cv2.Sobel + np.percentile`` 逐位一致，GPU 后端同样等价。
    """
    patch = _background_texture_patch(bg, bbox, pad)
    if patch.size == 0:
        return 0.0
    std = float(patch.std())
    grad_p90 = region_ops.gradient_quantile(
        patch, 0.90, backend=cfg.compute_backend
    )
    if not math.isfinite(grad_p90):
        grad_p90 = 0.0
    return max(std, grad_p90)


def _blocked_by_background_texture(
    bg: Background,
    bbox: tuple[int, int, int, int],
    raw_peak: float,
    cfg: DetectionConfig,
) -> bool:
    """局部纹理相对残差门控：峰值残差未突出于局部背景结构即判静态伪影。

    判据 ``raw_peak < texture_min_ratio × (局部背景结构尺度 + 1)``。平坦暗背景
    （尺度≈0）退化为 ``raw_peak < texture_min_ratio``，低于既有 raw_floor 与
    真目标残差；金属导轨/线缆/标签等高纹理或高梯度背景则要求残差明显超过
    背景自身的空间起伏/边缘对比，从而拒掉 1–2 灰度量化抖动造成的静态反光。

    结构尺度 ``max(std, grad_p90) >= std``：先按 ``std`` 做严格小于早判，
    命中即必然阻塞并跳过梯度分位数；未命中再按完整尺度判定。
    """
    if not cfg.texture_gate_enabled or cfg.texture_min_ratio <= 0.0:
        return False
    ratio = float(cfg.texture_min_ratio)
    patch = _background_texture_patch(bg, bbox, int(cfg.texture_pad))
    std = float(patch.std()) if patch.size else 0.0
    if float(raw_peak) < ratio * (std + 1.0):
        return True
    if patch.size == 0:
        return False
    scale = _background_texture_scale(bg, bbox, int(cfg.texture_pad), cfg)
    return float(raw_peak) < ratio * (scale + 1.0)


def _component_raw_peak(
    raw: np.ndarray | None,
    frame: np.ndarray,
    bg: Background,
    gain: float,
    bbox: tuple[int, int, int, int],
    comp: np.ndarray,
) -> float:
    """连通域（bbox 内 ``comp`` 掩膜）峰值原始残差 ``D = max(I - g·B, 0)``。"""
    x, y, w, h = bbox
    if raw is not None:
        px = raw[y : y + h, x : x + w][comp]
    else:
        frame_patch = frame[y : y + h, x : x + w].astype(np.float32, copy=False)
        bg_patch = bg.as_float[y : y + h, x : x + w]
        if gain == 1.0:
            px = np.maximum(frame_patch - bg_patch, 0.0)[comp]
        else:
            px = np.maximum(
                frame_patch - bg_patch * np.float32(gain), 0.0
            )[comp]
    if px.size == 0:
        return 0.0
    return float(px.max())


def _components(
    mask: np.ndarray, cfg: DetectionConfig
) -> tuple[int, np.ndarray, np.ndarray]:
    """二值掩膜的 8 连通域，返回 ``(count, labels, stats)``；``stats`` 含背景行 0。

    接入 ``utils.image.region_ops.connected_components`` 并跳过全图标签重排：
    CPU/GPU 两种后端的标签与五列统计均与 ``cv2.connectedComponentsWithStats``
    逐位一致，默认 ``compute_backend='cpu'`` 保持权威 AVI 逐帧等价。标签编号
    顺序由调用方按 ``stats`` 的左上角坐标恢复，不改动整幅标签图。
    """
    result = region_ops.connected_components(
        mask, connectivity=8, backend=cfg.compute_backend, preserve_order=True
    )
    # utils 的 count 不含背景；下游循环沿用 cv2 语义（含背景标签 0），故 +1。
    return int(result.count) + 1, result.labels, result.stats


def _canonical_labels(mask: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """按连通域首像素光栅序返回标签，等价于原全图标签重排后的编号顺序。

    只遍历掩膜的前景像素，跳过整幅标签图的重映射；与旧版重排结果逐位一致。
    """
    pixels = np.flatnonzero(mask)
    if pixels.size == 0:
        return np.empty(0, dtype=np.int32)
    unique, first = np.unique(labels.ravel()[pixels], return_index=True)
    return unique[np.argsort(first)]


def _detections_from_mask(
    mask: np.ndarray,
    frame: np.ndarray,
    enhanced: np.ndarray,
    bg: Background,
    cfg: DetectionConfig,
    *,
    raw: np.ndarray | None = None,
    gain: float = 1.0,
) -> list[Detection]:
    """连通域 + 面积/尺寸/亮背景/帧亮度/纹理相对残差过滤，把二值掩膜转成检测。"""
    if not bool(mask.any()):
        return []
    n_labels, labels, cc_stats = _components(mask, cfg)
    # 面积下限不再随预卷 σ 抬升：预卷 σ 混入了光照涨落（±35% 抖动时被抬到 132 px，
    # 真机尺度 9×9 目标整块被滤掉）。连通域的噪声甄别已由双门限 + 峰值比告警完成。
    min_area = max(int(cfg.min_area), 1) if cfg.size_constraints_enabled else 0
    detections: list[Detection] = []
    for label in _canonical_labels(mask, labels):
        x, y, w, h, area = (int(v) for v in cc_stats[label])
        if area < min_area:
            continue
        if cfg.size_constraints_enabled and (w > cfg.max_dim or h > cfg.max_dim):
            if not cfg.core_relocate_enabled or cfg.core_frac >= 1.0:
                continue
            core = _relocate_core(
                labels, frame, enhanced, label, (x, y, w, h), bg, cfg, min_area,
                raw=raw, gain=gain,
            )
            if core is not None:
                detections.append(core)
            continue
        detection = _component_detection(
            labels, frame, enhanced, label, (x, y, w, h), area, bg, cfg,
            raw=raw, gain=gain,
        )
        if detection is not None:
            detections.append(detection)
    if bg.highlight_mask is not None:
        detections = [d for d in detections if not bg.highlight_mask[int(d.cy), int(d.cx)]]
    return _spot_detector_filter(detections, frame, mask, cfg)


def _spot_detector_filter(
    detections: list[Detection],
    frame: np.ndarray,
    mask: np.ndarray,
    cfg: DetectionConfig,
) -> list[Detection]:
    """可选光斑复核：用 SpotDetector 的圆形度/局部阈值再筛一遍既有检测。

    只做**追加过滤**，不新增检测、不改坐标，也不替代亮度/纹理门控；关闭时
    原样返回。开启后同一连通域必须同时被 SpotDetector 接受才进入跟踪。
    """
    if not cfg.spot_detector_enabled or not detections:
        return detections
    spots = SpotDetector().detect(frame, foreground_mask=(mask > 0).astype(np.uint8))
    if not spots:
        return []
    accepted: list[Detection] = []
    for det in detections:
        for spot in spots:
            if not (0 <= spot.x < frame.shape[1] and 0 <= spot.y < frame.shape[0]):
                continue
            if abs(spot.x - det.cx) <= max(det.bbox_w, 4) / 2.0 and (
                abs(spot.y - det.cy) <= max(det.bbox_h, 4) / 2.0
            ):
                accepted.append(det)
                break
    return accepted


def _component_detection(
    labels: np.ndarray,
    frame: np.ndarray,
    enhanced: np.ndarray,
    label: int,
    bbox: tuple[int, int, int, int],
    area: int,
    bg: Background,
    cfg: DetectionConfig,
    *,
    raw: np.ndarray | None = None,
    gain: float = 1.0,
) -> Detection | None:
    """按口径（亮背景 + 帧亮度 + 局部纹理相对残差过滤 + 加权质心）把连通域转成检测。"""
    x, y, w, h = bbox
    bg_patch = bg.image[y : y + h, x : x + w]
    if cfg.bg_bright_enabled and int(bg_patch.max()) >= cfg.bg_bright_max:
        return None
    if cfg.bg_bright_enabled and int(np.median(bg_patch)) >= cfg.bg_bright_max:
        return None
    comp = labels[y : y + h, x : x + w] == label
    if _frame_is_bright(frame[y : y + h, x : x + w], comp, cfg):
        return None
    raw_peak = _component_raw_peak(raw, frame, bg, gain, bbox, comp)
    if _blocked_by_background_texture(bg, bbox, raw_peak, cfg):
        return None
    ys, xs = np.nonzero(comp)
    weights = enhanced[y : y + h, x : x + w][comp]
    weight_sum = float(weights.sum())
    if weight_sum <= 0.0:
        return None
    cx = x + float((xs * weights).sum() / weight_sum)
    cy = y + float((ys * weights).sum() / weight_sum)
    return Detection(
        cx=round(cx, 3),
        cy=round(cy, 3),
        bbox_x=x,
        bbox_y=y,
        bbox_w=w,
        bbox_h=h,
        area=area,
        score=round(float(weights.max()), 4),
    )


def _relocate_core(
    labels: np.ndarray,
    frame: np.ndarray,
    enhanced: np.ndarray,
    label: int,
    bbox: tuple[int, int, int, int],
    bg: Background,
    cfg: DetectionConfig,
    min_area: int,
    *,
    raw: np.ndarray | None = None,
    gain: float = 1.0,
) -> Detection | None:
    """超尺寸连通域的头部核心重定位（``core_frac < 1`` 时启用）。

    在该连通域内部以「该域增强峰值 × core_frac」为核门限取 8 连通核，
    过滤面积/边长/亮背景/帧亮度/局部纹理相对残差后返回面积最大的核；
    无可接受核时返回 ``None``。
    """
    x, y, w, h = bbox
    region_enh = enhanced[y : y + h, x : x + w]
    frame_region = frame[y : y + h, x : x + w]
    comp = labels[y : y + h, x : x + w] == label
    comp_weights = region_enh[comp]
    if comp_weights.size == 0:
        return None
    peak = float(comp_weights.max())
    core_mask = np.zeros_like(comp)
    core_mask[comp] = comp_weights >= cfg.core_frac * peak
    if not bool(core_mask.any()):
        return None
    n_cores, core_labels, core_stats = _components(core_mask, cfg)
    best: Detection | None = None
    for core_label in _canonical_labels(core_mask, core_labels):
        cx0, cy0, cw, ch, ca = (int(v) for v in core_stats[core_label])
        if cfg.size_constraints_enabled and (ca < min_area or cw > cfg.max_dim or ch > cfg.max_dim):
            continue
        gx, gy = x + cx0, y + cy0
        bg_patch = bg.image[gy : gy + ch, gx : gx + cw]
        if cfg.bg_bright_enabled and int(bg_patch.max()) >= cfg.bg_bright_max:
            continue
        if cfg.bg_bright_enabled and int(np.median(bg_patch)) >= cfg.bg_bright_max:
            continue
        sub = core_labels[cy0 : cy0 + ch, cx0 : cx0 + cw] == core_label
        if _frame_is_bright(frame_region[cy0 : cy0 + ch, cx0 : cx0 + cw], sub, cfg):
            continue
        sub_bbox = (gx, gy, cw, ch)
        raw_peak = _component_raw_peak(raw, frame, bg, gain, sub_bbox, sub)
        if _blocked_by_background_texture(bg, sub_bbox, raw_peak, cfg):
            continue
        sub_enh = region_enh[cy0 : cy0 + ch, cx0 : cx0 + cw]
        ys, xs = np.nonzero(sub)
        weights = sub_enh[sub]
        weight_sum = float(weights.sum())
        if weight_sum <= 0.0:
            continue
        cx = gx + float((xs * weights).sum() / weight_sum)
        cy = gy + float((ys * weights).sum() / weight_sum)
        detection = Detection(
            cx=round(cx, 3),
            cy=round(cy, 3),
            bbox_x=gx,
            bbox_y=gy,
            bbox_w=cw,
            bbox_h=ch,
            area=ca,
            score=round(float(weights.max()), 4),
        )
        if best is None or detection.area > best.area:
            best = detection
    return best


@dataclass
class _Tentative:
    """未确认的种子：等绝对帧号紧邻的下一帧检测。"""

    first_frame: int
    det: Detection


@dataclass
class _TrackState:
    track_id: int
    last_frame: int
    last_cx: float
    last_cy: float
    vx: float
    vy: float
    misses: int = 0
    static_run_frames: int = 0
    last_observation: Observation | None = None


class Tracker:
    """观测级多目标跟踪：双帧确认 + 速度预测一对一贪心关联。

    - 确认硬性要求 ``f2 == f1 + 1``；帧号断开的两个检测永远不能组成轨迹。
    - tentatives 只在下一帧存活一次，帧末无条件丢弃未确认者。
    - 已确认轨迹按速度外推用于门限判定；预测点永不写入观测。
    """

    def __init__(self, cfg: DetectionConfig = DEFAULT_CONFIG) -> None:
        self._cfg = cfg
        self._active: list[_TrackState] = []
        self._tentatives: list[_Tentative] = []
        self._next_id = 1
        self._finished_ids = 0
        self._gate_rejections = 0
        self._static_rejections = 0
        self._static_track_ends = 0
        self._last_gray: np.ndarray | None = None
        self._last_association_shift: tuple[float, float] = (0.0, 0.0)

    @property
    def last_association_shift(self) -> tuple[float, float]:
        """最近一帧相位相关估计的全局平移（仅平移补偿分支使用）。"""
        return self._last_association_shift

    @property
    def gate_rejections(self) -> int:
        """因帧间位移超出速度门限被拒绝的配对数（累计，reset 清零）。"""
        return self._gate_rejections

    @property
    def active_track_count(self) -> int:
        return len(self._active)

    @property
    def static_rejections(self) -> int:
        """因持续静止被拒绝的观测帧数（累计，reset 清零）。"""
        return self._static_rejections

    @property
    def static_track_ends(self) -> int:
        """因持续静止被结束的轨迹数（累计，reset 清零）。"""
        return self._static_track_ends

    def reset(self) -> None:
        self._active.clear()
        self._tentatives.clear()
        self._next_id = 1
        self._finished_ids = 0
        self._gate_rejections = 0
        self._static_rejections = 0
        self._static_track_ends = 0
        self._last_gray = None
        self._last_association_shift = (0.0, 0.0)

    def step(
        self,
        frame_index: int,
        detections: Sequence[Detection],
        fps: float | None = None,
        *,
        gray: np.ndarray | None = None,
    ) -> list[Observation]:
        """推进一帧，返回本帧由**真实检测**产生的观测（已确认轨迹 + 新确认）。

        ``fps`` 给定时帧间位移门控按 px/s 口径换算成 px/帧；未知时回退 px/帧口径。
        ``gray`` 只在平移补偿分支用于相位相关估计；不传时该分支退化为全局指派。
        """
        cfg = self._cfg
        required_static = static_frames_required(cfg, fps)
        emitted: list[Observation] = []
        matched_tracks: set[int] = set()
        static_ended: set[int] = set()
        matched_tentatives: list[tuple[int, int]] = []
        used_det: set[int] = set()

        shift_x, shift_y = 0.0, 0.0
        if cfg.association_mode == "shake" and gray is not None:
            if self._last_gray is not None:
                shift_x, shift_y = estimate_global_translation(
                    self._last_gray, gray
                )
            self._last_gray = np.asarray(gray).copy()
        self._last_association_shift = (shift_x, shift_y)

        # (dist, kind, target_idx, det_idx)；kind=1 已确认轨迹，0=tentative。
        candidates: list[tuple[float, int, int, int]] = []
        matched: list[tuple[int, int, int]] = []  # (kind, target_idx, det_idx)
        used_target: set[tuple[int, int]] = set()

        if cfg.association_mode == "greedy":
            for ti, track in enumerate(self._active):
                dt = frame_index - track.last_frame
                if dt <= 0:
                    continue
                speed = math.hypot(track.vx, track.vy)
                gate = (cfg.gate_px + cfg.gate_speed_px * dt * speed) if cfg.association_gates_enabled else float("inf")
                pred_x = track.last_cx + track.vx * dt
                pred_y = track.last_cy + track.vy * dt
                for di, det in enumerate(detections):
                    dist = math.hypot(det.cx - pred_x, det.cy - pred_y)
                    if dist <= gate:
                        candidates.append((dist, 1, ti, di))
            for ti, tent in enumerate(self._tentatives):
                if tent.first_frame != frame_index - 1:
                    continue
                for di, det in enumerate(detections):
                    dist = math.hypot(
                        det.cx - tent.det.cx, det.cy - tent.det.cy
                    )
                    if (not cfg.association_gates_enabled) or dist <= cfg.seed_gate_px:
                        candidates.append((dist, 0, ti, di))

            # 排序（对齐权威 detection.py:758-760）：已确认轨迹（kind=1）先于
            # tentative（kind=0），同类内按距离升序。一个检测不会同时“延续轨迹”
            # 和“确认 tentative”，所以已确认轨迹即使在更远处也会先拿到检测。
            candidates.sort(
                key=lambda item: (0 if item[1] == 1 else 1, item[0], item[2], item[3])
            )
            for _dist, kind, ti, di in candidates:
                if di in used_det or (kind, ti) in used_target:
                    continue
                used_det.add(di)
                used_target.add((kind, ti))
                matched.append((kind, ti, di))
        else:
            # 全局指派：预测位置只参与门限；配对后仍走同一套硬门限/静止拒绝。
            active_indices = [
                ti
                for ti, track in enumerate(self._active)
                if frame_index - track.last_frame > 0
            ]
            tracks: list[TrackState] = []
            for ti in active_indices:
                track = self._active[ti]
                dt = frame_index - track.last_frame
                kf = KalmanXY(
                    track.last_cx + track.vx * dt + shift_x,
                    track.last_cy + track.vy * dt + shift_y,
                )
                kf.state[2] = float(track.vx)
                kf.state[3] = float(track.vy)
                tracks.append(TrackState(track_id=track.track_id, kf=kf))
            spots = [
                Spot(
                    x=det.cx,
                    y=det.cy,
                    area=det.area,
                    bbox=(det.bbox_x, det.bbox_y, det.bbox_w, det.bbox_h),
                    peak=det.score,
                    score=det.score,
                )
                for det in detections
            ]
            assign_cfg = AssociationConfig(
                use_mahalanobis=False,
                gate_distance=cfg.gate_px + cfg.seed_gate_px,
            )
            for track_idx, det_idx in associate(tracks, spots, assign_cfg):
                matched.append((1, active_indices[track_idx], det_idx))
                used_det.add(det_idx)
            tent_candidates: list[tuple[float, int, int]] = []
            for ti, tent in enumerate(self._tentatives):
                if tent.first_frame != frame_index - 1:
                    continue
                for di, det in enumerate(detections):
                    if di in used_det:
                        continue
                    dist = math.hypot(
                        det.cx - tent.det.cx - shift_x,
                        det.cy - tent.det.cy - shift_y,
                    )
                    if (not cfg.association_gates_enabled) or dist <= cfg.seed_gate_px:
                        tent_candidates.append((dist, ti, di))
            tent_candidates.sort(key=lambda item: (item[0], item[1], item[2]))
            for _dist, ti, di in tent_candidates:
                if di in used_det or (0, ti) in used_target:
                    continue
                used_det.add(di)
                used_target.add((0, ti))
                matched.append((0, ti, di))

        # 帧间位移门控：贪心配对之后、确认/续轨之前过滤。被拒绝的配对不归还检测
        # （di 已记入 used_det），因此既不会确认/续轨，也不会重新生成 tentative。
        for kind, ti, di in matched:
            det = detections[di]
            if kind == 1:
                track = self._active[ti]
                dt = frame_index - track.last_frame
                dx = det.cx - track.last_cx
                dy = det.cy - track.last_cy
            else:
                tent = self._tentatives[ti]
                dt = frame_index - tent.first_frame
                dx = det.cx - tent.det.cx
                dy = det.cy - tent.det.cy
            if dt < 1 or not displacement_gate(cfg, dx, dy, fps=fps, dt_frames=dt):
                self._gate_rejections += 1
                continue
            if kind == 1:
                if required_static and math.hypot(dx, dy) < cfg.static_displacement_px:
                    # 缺帧打断连续性：只在当前帧重新起算，避免把不确定间隔算作静止。
                    run = track.static_run_frames + 1 if dt == 1 else 1
                    if run >= required_static:
                        self._static_rejections += 1
                        static_ended.add(ti)
                        continue
                    track.static_run_frames = run
                else:
                    track.static_run_frames = 0
                matched_tracks.add(ti)
                self._advance(track, frame_index, det, emitted)
            else:
                matched_tentatives.append((ti, di))

        for ti, di in matched_tentatives:
            tent = self._tentatives[ti]
            det = detections[di]
            seed_run = (
                1
                if required_static
                and math.hypot(det.cx - tent.det.cx, det.cy - tent.det.cy)
                < cfg.static_displacement_px
                else 0
            )
            self._confirm(tent, frame_index, det, emitted, static_run=seed_run)

        # 未确认的 tentative 一律过期：只允许在紧邻下一帧确认一次。
        self._tentatives = []
        for di, det in enumerate(detections):
            if di not in used_det:
                self._tentatives.append(_Tentative(first_frame=frame_index, det=det))

        alive: list[_TrackState] = []
        for ti, track in enumerate(self._active):
            if ti in static_ended:
                self._static_track_ends += 1
                self._finished_ids += 1
                continue
            if ti not in matched_tracks and frame_index > track.last_frame:
                track.misses += 1
            if cfg.association_gates_enabled and track.misses > cfg.max_misses:
                self._finished_ids += 1
            else:
                alive.append(track)
        self._active = alive
        return emitted

    def _advance(
        self,
        track: _TrackState,
        frame_index: int,
        det: Detection,
        emitted: list[Observation],
    ) -> None:
        cfg = self._cfg
        dt = frame_index - track.last_frame
        vx_inst = (det.cx - track.last_cx) / dt
        vy_inst = (det.cy - track.last_cy) / dt
        track.vx = (cfg.velocity_alpha * vx_inst + (1.0 - cfg.velocity_alpha) * track.vx) if cfg.association_gates_enabled else vx_inst
        track.vy = (cfg.velocity_alpha * vy_inst + (1.0 - cfg.velocity_alpha) * track.vy) if cfg.association_gates_enabled else vy_inst
        track.last_frame = frame_index
        track.last_cx = det.cx
        track.last_cy = det.cy
        track.misses = 0
        observation = Observation.from_detection(track.track_id, frame_index, det)
        track.last_observation = observation
        emitted.append(observation)

    def _confirm(
        self,
        tentative: _Tentative,
        frame_index: int,
        det: Detection,
        emitted: list[Observation],
        *,
        static_run: int = 0,
    ) -> None:
        track_id = self._next_id
        self._next_id += 1
        dt = frame_index - tentative.first_frame
        velocity_x = (det.cx - tentative.det.cx) / dt
        velocity_y = (det.cy - tentative.det.cy) / dt
        # 对齐权威 detection.py:797-813：确认时同时发出**种子观测**（tentative.first_frame
        # 处，seed_obs）与**本帧观测**（current_obs）。种子观测进入 emitted 供离线导出/计数，
        # 但其 frame_index 是上一帧，渲染层（FrameAnalysis.current_confirmations）会把它过滤掉，
        # 避免在当帧画出上一帧的框；右侧 target/Δ 也只取本帧确认（见 analyze）。
        seed_observation = Observation.from_detection(
            track_id, tentative.first_frame, tentative.det
        )
        observation = Observation.from_detection(track_id, frame_index, det)
        self._active.append(
            _TrackState(
                track_id=track_id,
                last_frame=frame_index,
                last_cx=det.cx,
                last_cy=det.cy,
                vx=velocity_x,
                vy=velocity_y,
                misses=0,
                static_run_frames=static_run,
                last_observation=observation,
            )
        )
        emitted.extend((seed_observation, observation))


@dataclass(frozen=True)
class FrameAnalysis:
    """一帧的完整判定结果（界面只消费本对象，不重新跑算法）。"""

    frame_index: int
    valid: bool
    invalid_reason: str
    detections: tuple[Detection, ...]
    confirmed: tuple[Observation, ...]
    target: Observation | None
    center: tuple[float, float]
    delta: tuple[float, float] | None
    # 判定用阈值降噪掩膜（uint8 0/255）；仅当调用方要求诊断图时才计算，否则 None。
    processed: np.ndarray | None = None
    # 可选分支的诊断输出；默认空，关闭分支时不影响任何既有判定。
    scene_spot_count: int = 0
    local_added: int = 0
    foreign_alerts: tuple[ForeignAlert, ...] = ()
    # 阶段耗时（毫秒）：``DetectionConfig.stage_timing`` 开启时按 ``background /
    # enhance / criteria / detect / track`` 分段收集；关闭时为空。
    stage_ms: dict[str, float] | None = None

    @property
    def current_confirmations(self) -> tuple[Observation, ...]:
        """本帧真实发生的观测（``frame_index == 当前绝对帧号``）。

        ``confirmed`` 与权威实现一致，确认帧会同时含上一帧的种子观测；
        渲染/录像画框必须只取本属性，避免在当帧画出上一帧的框。
        """
        return tuple(obs for obs in self.confirmed if obs.frame_index == self.frame_index)

    def target_as_dict(self) -> dict[str, float | int] | None:
        return None if self.target is None else self.target.as_dict()


class _NullStageTimer:
    """阶段计时关闭时的空实现：``analyze`` 内的计时调用无需分支。"""

    def start(self, _name: str) -> None:
        return None

    def stop(self, _name: str) -> None:
        return None

    def total_ms(self) -> float:
        return 0.0

    def snapshot(self) -> dict[str, float] | None:
        return None


_NULL_TIMING = _NullStageTimer()


class _StageTimer:
    """``analyze`` 的阶段计时收集器（``DetectionConfig.stage_timing`` 开启时用）。

    同一阶段被多次调用时累加；关闭时由 :data:`_NULL_TIMING` 替代，
    使计时调用点不含条件分支，基线耗时只多两次空方法调用。
    """

    def __init__(self) -> None:
        self._values: dict[str, float] = {}
        self._start: float | None = None
        self._total_start = time.perf_counter()

    def start(self, name: str) -> None:
        self._start = time.perf_counter()

    def stop(self, name: str) -> None:
        if self._start is None:
            return
        self._values[name] = self._values.get(name, 0.0) + (
            time.perf_counter() - self._start
        ) * 1000.0
        self._start = None

    def total_ms(self) -> float:
        return (time.perf_counter() - self._total_start) * 1000.0

    def snapshot(self) -> dict[str, float]:
        return dict(self._values)


class DetectorPipeline:
    """冻结背景 → 单帧检测 → 双帧确认跟踪 → 选最近确认目标。

    界面语义：``target`` 永远来自本帧已确认轨迹的真实观测；没有检测就是 ``None``，
    绝不以预测点代替。
    """

    def __init__(self, cfg: DetectionConfig = DEFAULT_CONFIG) -> None:
        cfg.validate()
        self._cfg = cfg
        self._background: Background | None = None
        self._tracker = Tracker(cfg)
        self._exposure_guard_frames = 0
        self._exposure_stable_frames = 0
        self._exposure_recovery_ready = False
        self._exposure_recovering = False
        self._exposure_last_mean: float | None = None
        #: 本恢复期的「跳变前稳定基线」：首次跳变时记录，之后跳变不覆盖。
        #: 恢复期内若亮度回到该基线以内（单帧毛刺/黑帧回弹），撤销恢复期，
        #: 不请求重建；只有新电平相对基线稳定且超出跳变门限才重建。
        self._exposure_jump_baseline: float | None = None
        #: 动态背景关闭时，曝光跳变稳定后不自动重建，仅置该标志提示可手动重建。
        self._exposure_manual_rebuild_suggested = False
        self._last_target_id: int | None = None
        # 自适应门限状态：最近残差（按增益归一）的环形缓冲 + 增益变化率平滑值
        self._residual_history: list[np.ndarray] = []
        self._sigma_res = 0.0
        self._gain_last: float | None = None
        self._gain_rate = 0.0
        # 动态背景状态：最近 N 个确认干净帧的环形窗口（按需创建）与更新计数。
        self._dynamic_window: DynamicBackgroundWindow | None = None
        self._dynamic_updates = 0
        self._background_is_dynamic = False
        # 可选算子分支：默认全部不创建，确保原链路零额外计算。
        self._scene_background: SceneBackground | None = None
        self._scene_analyzer: SceneAnalyzer | None = None
        self._foreign_tracker: ForeignObjectTracker | None = None
        self._reset_optional_modules()
        #: 最近一次 ``analyze`` 的阶段耗时（仅 ``stage_timing`` 开启时写入）。
        self._last_stage_ms: dict[str, float] | None = None

    def _reset_optional_modules(self) -> None:
        """按当前配置创建/清空可选分支状态；默认关闭时全部为 ``None``。"""
        cfg = self._cfg
        if cfg.scene_background_mode == "legacy":
            self._scene_background = None
        else:
            self._scene_background = SceneBackground(
                SceneBackgroundConfig(mode=cfg.scene_background_mode)
            )
        self._scene_analyzer = (
            SceneAnalyzer()
            if cfg.scene_analysis_enabled or cfg.foreign_tracker_enabled
            else None
        )
        self._foreign_tracker = (
            ForeignObjectTracker() if cfg.foreign_tracker_enabled else None
        )

    @property
    def scene_background_mode(self) -> str:
        return self._cfg.scene_background_mode

    @property
    def scene_background_jump_events(self) -> int:
        """可选背景模型记录的亮度/对比度跳变次数（legacy 恒为 0）。"""
        return (
            0
            if self._scene_background is None
            else int(self._scene_background.jump_events)
        )

    @property
    def last_association_shift(self) -> tuple[float, float]:
        """最近一次相位相关估计的全局平移（非 shake 模式恒为 0）。"""
        return self._tracker.last_association_shift

    @property
    def exposure_guard_active(self) -> bool:
        return self._exposure_guard_frames > 0

    @property
    def exposure_stable_frames(self) -> int:
        return self._exposure_stable_frames

    @property
    def exposure_recovery_ready(self) -> bool:
        """曝光突变后连续稳帧已达阈值，调用方应重建冻结背景并继续检测。

        仅在动态建立背景开启时置位；关闭时恢复期照常结束但不请求重建。
        """
        return self._exposure_recovery_ready

    @property
    def exposure_rebuild_suggested(self) -> bool:
        """曝光跳变稳定后因动态背景关闭未自动重建（提示可手动重建）。"""
        return self._exposure_manual_rebuild_suggested

    def _select_target(
        self, current: Sequence[Observation], center: tuple[float, float]
    ) -> Observation | None:
        """选目标：默认锁定上一帧轨迹；该轨迹缺席时回退最近中心。"""
        chosen = select_sticky(
            current, center, self._last_target_id, self._cfg.target_lock
        )
        self._last_target_id = None if chosen is None else chosen.track_id
        return chosen

    def _exposure_stable_required(self, fps: float | None) -> int:
        if fps is not None and math.isfinite(fps) and fps > 0:
            return max(1, int(round(self._cfg.exposure_stable_seconds * fps)))
        return max(1, int(self._cfg.exposure_stable_frames)) if self._cfg.exposure_guard_limits_enabled else 0

    @property
    def config(self) -> DetectionConfig:
        return self._cfg

    @property
    def background(self) -> Background | None:
        return self._background

    @property
    def dynamic_window(self) -> DynamicBackgroundWindow | None:
        """当前动态背景窗口（未启用动态背景或尚无干净帧时为 ``None``）。"""
        return self._dynamic_window

    @property
    def dynamic_bg_updates(self) -> int:
        """已采纳的动态众数背景次数（重建/改参数后归零）。"""
        return self._dynamic_updates

    @property
    def background_is_dynamic(self) -> bool:
        """当前生效背景是否为动态众数背景。"""
        return self._background_is_dynamic

    @property
    def gate_rejections(self) -> int:
        return self._tracker.gate_rejections

    @property
    def static_rejections(self) -> int:
        return self._tracker.static_rejections

    @property
    def static_track_ends(self) -> int:
        return self._tracker.static_track_ends

    @property
    def center(self) -> tuple[float, float] | None:
        if self._background is None:
            return None
        height, width = self._background.image.shape
        return ((width - 1) / 2.0, (height - 1) / 2.0)

    @property
    def stage_ms(self) -> dict[str, float] | None:
        """最近一次 ``analyze`` 的阶段耗时（毫秒），消融脚本直接读取。

        仅 ``DetectionConfig.stage_timing`` 开启且已跑过一帧时非空；键为
        ``background`` / ``enhance`` / ``criteria`` / ``detect`` / ``track``，
        外加 ``total``。
        """
        return None if self._last_stage_ms is None else dict(self._last_stage_ms)

    def set_background(self, frames: Sequence[np.ndarray]) -> Background:
        """生成并冻结背景；同时清空跟踪状态（几何/曝光变化后必须重建）。"""
        return self.adopt_background(build_background(frames, self._cfg))

    def adopt_background(self, background: Background) -> Background:
        """冻结已建好的背景（如 :class:`BackgroundAccumulator` 产物），并清空跟踪状态。"""
        self._background = background
        self._tracker.reset()
        self._exposure_guard_frames = 0
        self._exposure_stable_frames = 0
        self._exposure_recovery_ready = False
        self._exposure_recovering = False
        self._exposure_last_mean = None
        self._exposure_jump_baseline = None
        self._exposure_manual_rebuild_suggested = False
        self._last_target_id = None
        self._residual_history.clear()
        self._sigma_res = 0.0
        self._gain_last = None
        self._gain_rate = 0.0
        # 既有重建路径（静态预卷/曝光/几何/参数）一律清空动态窗口与动态状态。
        if self._dynamic_window is not None:
            self._dynamic_window.clear()
        self._dynamic_window = None
        self._dynamic_updates = 0
        self._background_is_dynamic = False
        self._reset_optional_modules()
        return self._background

    def adopt_dynamic_background(self, background: Background) -> Background:
        """仅替换背景图（动态众数背景），不清空跟踪/曝光保护状态。"""
        if not self._cfg.dynamic_background:
            raise RuntimeError("动态建立背景已关闭，拒绝采纳动态背景结果")
        if self._background is not None and background.image.shape != self._background.image.shape:
            raise ValueError(
                f"动态背景尺寸 {background.image.shape} 与当前背景 "
                f"{self._background.image.shape} 不一致"
            )
        if self._background is not None and not np.array_equal(
            self._background.highlight_mask, background.highlight_mask
        ):
            self._exposure_last_mean = None
            self._residual_history.clear()
            self._sigma_res = 0.0
        self._background = background
        self._background_is_dynamic = True
        self._dynamic_updates += 1
        return background

    def reset_tracking(self) -> None:
        self._tracker.reset()

    def analyze(
        self,
        frame: np.ndarray,
        frame_index: int,
        fps: float | None = None,
        *,
        want_processed: bool = False,
    ) -> FrameAnalysis:
        """分析一帧；``fps`` 可选，传给跟踪器的帧间位移速度门控。

        帧率未知时回退 px/帧门限，行为与旧调用兼容。``want_processed`` 为真时
        额外把判定用的阈值降噪掩膜写进 ``FrameAnalysis.processed``；默认关闭，
        实时链路不做这份拷贝。
        """
        bg = self._background
        if bg is None:
            raise RuntimeError("背景尚未建立")
        if frame.shape != bg.image.shape:
            raise ValueError(
                f"帧尺寸 {frame.shape} 与背景 {bg.image.shape} 不一致，必须先重建背景"
            )
        cfg = self._cfg
        height, width = frame.shape
        center = ((width - 1) / 2.0, (height - 1) / 2.0)
        timer = _StageTimer() if cfg.stage_timing else _NULL_TIMING

        timer.start("background")
        highlight = bg.highlight_mask
        if highlight is not None and highlight.any():
            sample = (slice(None, None, EXPOSURE_SAMPLE_STRIDE),) * 2
            values = frame[sample][~highlight[sample]]
            mean_now = float(values.mean()) if values.size else 0.0
        else:
            highlight = None
            mean_now = sampled_mean_brightness(frame)
        previous_mean = self._exposure_last_mean
        self._exposure_last_mean = mean_now
        mean_step = (
            abs(mean_now - previous_mean) if previous_mean is not None else None
        )
        # 诊断余量：旧口径残差只用于报告的并列统计，不参与无效/重建判定。
        mean_abs = exposure_mean_abs(frame, bg)
        bg_offset = background_brightness_offset(frame, bg)
        timer.stop("background")
        jumped = (
            cfg.exposure_jump_recovery_enabled
            and mean_step is not None
            and cfg.exposure_guard_limits_enabled
            and mean_step > cfg.exposure_jump_mean_abs
        )
        if jumped:
            # 唯一触发口径：相邻帧平均亮度跳变。该帧在产生任何检测前判无效，
            # 进入恢复期并清零稳帧计数（首帧无上一帧，不触发）。
            if not self._exposure_recovering:
                # 记下本次恢复期出发前的稳定基线；恢复期内再次跳变不覆盖，
                # 用于区分「真实换电平」与「单帧毛刺/黑帧后回弹」。
                self._exposure_jump_baseline = previous_mean
            self._exposure_recovering = True
            self._exposure_guard_frames += 1
            self._exposure_stable_frames = 0
            self._exposure_recovery_ready = False
        elif self._exposure_recovering:
            # 恢复期：连续帧相邻亮度变化不超过稳帧门限才累计稳定帧；
            # 中途出现跳变会走上面的跳变分支清零重新累计。
            self._exposure_guard_frames += 1
            if (not cfg.exposure_guard_limits_enabled) or (mean_step is not None and mean_step <= cfg.exposure_stable_mean_abs):
                self._exposure_stable_frames += 1
            else:
                self._exposure_stable_frames = 0

        # 恢复期先做「回到基线」撤销检查：亮度已回落到跳变前基线以内
        # （单帧毛刺/黑帧后的回弹、自动曝光来回振荡），说明不存在持久的
        # 电平迁移，立即撤销恢复期——静画面不再因瞬时扰动误触发重建。
        if (
            self._exposure_recovering
            and self._exposure_jump_baseline is not None
            and abs(mean_now - self._exposure_jump_baseline) <= cfg.exposure_jump_mean_abs
        ):
            self._exposure_recovering = False
            self._exposure_guard_frames = 0
            self._exposure_stable_frames = 0
            self._exposure_recovery_ready = False
            self._exposure_jump_baseline = None

        if self._exposure_recovering:
            required = self._exposure_stable_required(fps)
            # 只有「新电平稳定且相对基线超出跳变门限」才请求重建：既排除
            # 单帧毛刺，也排除「跳变后回到原电平」的瞬时扰动。
            if (
                self._exposure_stable_frames >= required
                and not self._exposure_recovery_ready
                and self._exposure_jump_baseline is not None
                and abs(mean_now - self._exposure_jump_baseline) > cfg.exposure_jump_mean_abs
            ):
                if cfg.dynamic_background:
                    self._exposure_recovery_ready = True
                    logger.info(
                        "曝光跳变后画面已稳定 {}/{} 帧（基线 {:.2f}→{:.2f}，"
                        "Δ={:.2f}），请求重建冻结背景",
                        self._exposure_stable_frames,
                        required,
                        self._exposure_jump_baseline,
                        mean_now,
                        mean_now - self._exposure_jump_baseline,
                    )
                else:
                    # 动态建立背景关闭：不自动重建，仅结束恢复期并提示手动重建。
                    logger.info(
                        "曝光跳变后画面已稳定 {}/{} 帧（基线 {:.2f}→{:.2f}，"
                        "Δ={:.2f}），动态背景已关闭，不自动重建（可手动重建）",
                        self._exposure_stable_frames,
                        required,
                        self._exposure_jump_baseline,
                        mean_now,
                        mean_now - self._exposure_jump_baseline,
                    )
                    self._exposure_manual_rebuild_suggested = True
                    self._exposure_recovering = False
                    self._exposure_guard_frames = 0
                    self._exposure_stable_frames = 0
                    self._exposure_jump_baseline = None
                    self._exposure_recovery_ready = False
                    self._tracker.step(frame_index, [], fps=fps)
                    return FrameAnalysis(
                        frame_index=frame_index,
                        valid=False,
                        invalid_reason=(
                            "曝光突变后画面已稳定；动态建立背景已关闭，"
                            "未自动重建背景，可手动重建"
                        ),
                        detections=(),
                        confirmed=(),
                        target=None,
                        center=center,
                        delta=None,
                        stage_ms=timer.snapshot(),
                    )
        if self._exposure_recovering:
            # 恢复期内画面相对旧背景仍可能失配：重建完成前不产生检测。
            self._tracker.step(frame_index, [], fps=fps)
            required = self._exposure_stable_required(fps)
            if jumped:
                reason = (
                    f"曝光突变（相邻帧Δ均值={mean_step:.2f} > "
                    f"{cfg.exposure_jump_mean_abs:g}；诊断 mean|I-B|={mean_abs:.2f}，"
                    f"背景偏置={bg_offset:.2f}）"
                )
            else:
                reason = (
                    f"曝光突变恢复中（相邻帧Δ均值={mean_step:.2f}；"
                    f"诊断 mean|I-B|={mean_abs:.2f}，背景偏置={bg_offset:.2f}）"
                )
            if self._exposure_recovery_ready:
                reason += (
                    f"·画面已稳定 {self._exposure_stable_frames}/{required} 帧，重建背景"
                )
            else:
                reason += f"·稳帧 {self._exposure_stable_frames}/{required}（Δ均值={mean_step:.2f}）"
            return FrameAnalysis(
                frame_index=frame_index,
                valid=False,
                invalid_reason=reason,
                detections=(),
                confirmed=(),
                target=None,
                center=center,
                delta=None,
                stage_ms=timer.snapshot(),
            )

        # 非恢复期：缓慢亮度漂移（相邻帧差异不超跳变门限）照常检测，不重建背景。
        self._exposure_guard_frames = 0
        self._exposure_stable_frames = 0
        self._exposure_recovery_ready = False

        # 对比度增强只作用于送进检测链路的副本；入参 frame 保持原样。
        timer.start("enhance")
        # 保留原帧供动态窗口重新识别高光。
        work = frame if highlight is None else frame.copy()
        if highlight is not None:
            work[highlight] = 0
        work = enhance_frame(work, cfg)
        if highlight is not None:
            work[highlight] = 0
        gain = self._update_gain(work, bg, cfg)
        timer.stop("enhance")
        # 本帧判定用的统计量在 _update_residual_sigma 之前快照：processed 必须与
        # detect() 用的是同一组 (sigma_res, gain_rate)，否则显示与判定会漂移。
        sigma_res = self._sigma_res
        gain_rate = self._gain_rate
        if cfg.residual_median or cfg.residual_blur:
            timer.start("criteria")
            mask, raw_residual, enhanced = detection_criteria(
                work,
                bg,
                cfg,
                gain=gain,
                sigma_res=sigma_res,
                gain_rate=gain_rate,
            )
            timer.stop("criteria")
        else:
            timer.start("criteria")
            mask, raw_residual, enhanced = _detection_criteria_sparse(
                work,
                bg,
                cfg,
                gain=gain,
                sigma_res=sigma_res,
                gain_rate=gain_rate,
            )
            timer.stop("criteria")
        timer.start("detect")
        detections = detect_from_criteria(
            mask, work, enhanced, bg, cfg, raw=raw_residual, gain=gain
        )
        scene_spot_count = 0
        local_added = 0
        foreign_alerts: tuple[ForeignAlert, ...] = ()
        if self._scene_background is not None:
            # 可选背景分支：只在模型已有有效前景时做位置门控；预热期空掩膜不丢检测。
            fg_mask = self._scene_background.apply(work, exclude_mask=bg.highlight_mask)
            if fg_mask is not None and np.any(fg_mask > 0):
                fg_h, fg_w = fg_mask.shape[:2]
                kept: list[Detection] = []
                for det in detections:
                    x = min(fg_w - 1, max(0, int(det.cx)))
                    y = min(fg_h - 1, max(0, int(det.cy)))
                    if fg_mask[y, x] > 0:
                        kept.append(det)
                detections = kept
        if self._scene_analyzer is not None:
            scene = self._scene_analyzer.detect(
                work, foreground_mask=(mask > 0).astype(np.uint8)
            )
            spots = scene.spots
            additions = spots[-scene.local_added:] if scene.local_added else []
            if highlight is not None:
                spots = [s for s in spots if not highlight[int(s.y), int(s.x)]]
                additions = [s for s in additions if not highlight[int(s.y), int(s.x)]]
            scene_spot_count = len(spots)
            local_added = len(additions)
            if cfg.scene_analysis_enabled and local_added:
                # 局部白顶帽补检只追加新光斑，不覆盖既有检测与坐标。
                for spot in additions:
                    x, y, w, h = spot.bbox
                    detections.append(
                        Detection(
                            cx=float(spot.x),
                            cy=float(spot.y),
                            bbox_x=int(x),
                            bbox_y=int(y),
                            bbox_w=max(1, int(w)),
                            bbox_h=max(1, int(h)),
                            area=max(1, int(spot.area)),
                            score=float(spot.score),
                        )
                    )
            if cfg.foreign_tracker_enabled and self._foreign_tracker is not None:
                foreign_alerts = tuple(
                    self._foreign_tracker.update(
                        scene.foreign,
                        frame_index=frame_index,
                        image_area=float(height * width),
                    )
                )
        timer.stop("detect")
        timer.start("track")
        self._update_residual_sigma(work, bg, gain)
        observations = self._tracker.step(
            frame_index,
            detections,
            fps=fps,
            gray=(work if cfg.association_mode == "shake" else None),
        )
        # target/Δ 只取**本帧确认**的观测：确认帧的 emitted 还含上一帧种子观测，
        # 不能把它当成本帧目标（否则右侧读数与画面不同步）。
        current = tuple(obs for obs in observations if obs.frame_index == frame_index)
        target = self._select_target(current, center)
        delta = None if target is None else (target.cx - center[0], target.cy - center[1])
        if cfg.debug_log and (not cfg.debug_log_every_enabled or frame_index % cfg.debug_log_every == 0):
            self._log_frame(frame_index, frame, work, bg, cfg, detections, current)
        processed = None
        if want_processed:
            # 与判定同一次计算的结果：本次 ``mask`` 就是「处理后」掩膜，不再重算。
            processed = np.where(mask, 255, 0).astype(np.uint8)
        timer.stop("track")
        stage_ms = timer.snapshot()
        if stage_ms is not None:
            stage_ms["total"] = timer.total_ms()
            self._last_stage_ms = stage_ms
            if cfg.stage_timing_log:
                logger.debug(
                    "frame={} stage_ms={}",
                    frame_index,
                    ", ".join(
                        f"{name}={value:.2f}" for name, value in sorted(stage_ms.items())
                    ),
                )
        analysis = FrameAnalysis(
            frame_index=frame_index,
            valid=True,
            invalid_reason="",
            detections=tuple(detections),
            confirmed=tuple(observations),
            target=target,
            center=center,
            delta=delta,
            processed=processed,
            scene_spot_count=scene_spot_count,
            local_added=local_added,
            foreign_alerts=foreign_alerts,
            stage_ms=stage_ms,
        )
        self._ingest_clean_frame(frame, analysis)
        return analysis

    def _ingest_clean_frame(self, frame: np.ndarray, analysis: FrameAnalysis) -> None:
        """确认干净帧（有效、无候选、无确认观测、无目标）进入动态背景窗口。

        无效帧（曝光跳变/漂移保护）在 analyze 早退，不会到这里；因此曝光切换
        与恢复阶段的帧天然被排除在动态窗口外。
        """
        cfg = self._cfg
        if not cfg.dynamic_background:
            return
        if (
            not analysis.valid
            or analysis.detections
            or analysis.confirmed
            or analysis.target is not None
        ):
            return
        window = self._dynamic_window
        if window is None or window.shape != frame.shape:
            if window is not None:
                window.clear()
            window = DynamicBackgroundWindow(frame.shape, cfg.dynamic_bg_frames)
            self._dynamic_window = window
        window.add(frame)

    def _update_gain(
        self, work: np.ndarray, bg: Background, cfg: DetectionConfig
    ) -> float:
        """刷新并返回本帧曝光增益 g(t)，同时更新其逐帧变化率（指数平滑）。"""
        gain = exposure_gain(work, bg, cfg)
        if not cfg.gain_rate_enabled:
            self._gain_rate = 0.0
        elif self._gain_last is not None and self._gain_last > 0 and gain > 0:
            rate = abs(gain - self._gain_last) / self._gain_last
            alpha = float(cfg.gain_rate_alpha)
            self._gain_rate = alpha * rate + (1.0 - alpha) * self._gain_rate
        self._gain_last = gain
        return gain

    def _update_residual_sigma(
        self,
        work: np.ndarray,
        bg: Background,
        gain: float,
    ) -> None:
        """把本帧残差（按增益归一、抽样降采样后）压入环形缓冲并刷新 σ_res。

        缓冲只保留最近 ``residual_sigma_window`` 帧。残差已做光照归一，时间差分
        里剩下的就是真实噪声，因此 σ_res 不会随光照涨落虚高。
        """
        cfg = self._cfg
        if not cfg.residual_sigma_enabled:
            self._residual_history.clear()
            self._sigma_res = 0.0
            return
        window = max(2, int(cfg.residual_sigma_window))
        col_step = max(1, work.shape[1] // 160)
        row_step = max(1, work.shape[0] // 90)
        work_s = work[::row_step, ::col_step].astype(np.float32)
        ref_s = bg.as_float[::row_step, ::col_step]
        if gain != 1.0:
            ref_s = ref_s * np.float32(gain)
        diff = work_s - ref_s
        np.maximum(diff, 0.0, out=diff)
        self._residual_history.append(diff)
        if len(self._residual_history) > window:
            del self._residual_history[0 : len(self._residual_history) - window]
        sigma = residual_noise_sigma(self._residual_history, cfg)
        self._sigma_res = float(max(sigma, cfg.residual_sigma_min))

    def _log_frame(
        self,
        frame_index: int,
        raw: np.ndarray,
        work: np.ndarray,
        bg: Background,
        cfg: DetectionConfig,
        detections: Sequence[Detection],
        current: Sequence[Observation],
    ) -> None:
        """每帧一条结构化诊断日志：画面、残差、检出与跟踪门控。

        「画面对比度」用 p1/p50/p99 与动态范围（p99-p1）刻画；增强前后并列打印，
        便于直接看出 CLAHE 把多少灰度区间摊开了。「残差」用 4 倍抽样统计，
        代价可忽略；``det``/``cur`` 分别是当帧候选数与本帧真实确认观测数。
        """
        diff, _enh = residual_maps(work, bg, cfg)
        res = _residual_stats(diff)
        logger.debug(
            "frame={} raw[p50={:.0f} p999={:.0f} p9999={:.0f} max={:.0f}] "
            "work[p50={:.0f} p999={:.0f} max={:.0f}] "
            "resid[med={} p99={} p999={} max={}] det={} cur={} "
            "tracks={} gate_rej={} static_rej={}/{} ({})",
            frame_index,
            float(np.median(raw)), float(np.percentile(raw, 99.9)),
            float(np.percentile(raw, 99.99)), float(raw.max()),
            float(np.median(work)), float(np.percentile(work, 99.9)), float(work.max()),
            res["med"], res["p99"], res["p999"], res["max"],
            len(detections), len(current),
            self._tracker.active_track_count,
            self._tracker.gate_rejections,
            self._tracker.static_rejections, self._tracker.static_track_ends,
            "enhance on" if cfg.enhance_contrast else "enhance off",
        )

    def apply_config(self, cfg: DetectionConfig, frames: Sequence[np.ndarray] | None = None) -> None:
        """换参数：保留兼容背景并重算派生量，清跟踪、锁定、动态窗口与恢复状态。

        修改高光规则后需重新采集预卷帧；传入 ``frames`` 时直接重建。
        动态窗口与曝光恢复期一律清空/复位，统计缓存归零。
        """
        cfg.validate()
        if any(
            getattr(self._cfg, key) != getattr(cfg, key)
            for key in ("highlight_mask_enabled", "highlight_gray", "highlight_frame_frac", "highlight_dilate")
        ):
            self._background = None
        self._cfg = cfg
        self._tracker = Tracker(cfg)
        self._last_target_id = None
        self._exposure_guard_frames = 0
        self._exposure_stable_frames = 0
        self._exposure_recovery_ready = False
        self._exposure_recovering = False
        self._exposure_last_mean = None
        self._exposure_jump_baseline = None
        self._exposure_manual_rebuild_suggested = False
        self._residual_history.clear()
        self._sigma_res = 0.0
        self._gain_last = None
        self._gain_rate = 0.0
        # 参数变化（可能改变动态背景开关或窗口帧数）：清空旧动态窗口与计数。
        if self._dynamic_window is not None:
            self._dynamic_window.clear()
        self._dynamic_window = None
        self._dynamic_updates = 0
        self._background_is_dynamic = False
        self._reset_optional_modules()
        if frames is not None:
            self.set_background(frames)
        elif self._background is not None:
            old = self._background
            self._background = _make_background(
                old.image,
                cfg,
                n_frames=old.n_frames,
                noise_sigma=old.noise_sigma,
                highlight_mask=old.highlight_mask,
            )


def select_nearest(
    observations: Sequence[Observation], center: tuple[float, float]
) -> Observation | None:
    """多个已确认目标时选与画面中心欧氏距离最近的一个。"""
    if not observations:
        return None
    cx, cy = center
    return min(observations, key=lambda obs: math.hypot(obs.cx - cx, obs.cy - cy))


def select_sticky(
    observations: Sequence[Observation],
    center: tuple[float, float],
    preferred_id: int | None,
    enabled: bool = True,
) -> Observation | None:
    """优先沿用 ``preferred_id`` 对应的观测，缺席时回退离中心最近的目标。

    仅改变界面选目标口径，不改变检测/确认与轨迹生命周期，因此不影响离线权威口径。
    """
    if enabled and preferred_id is not None:
        for obs in observations:
            if obs.track_id == preferred_id:
                return obs
    return select_nearest(observations, center)


def with_bg_frames(cfg: DetectionConfig, bg_frames: int) -> DetectionConfig:
    """返回只改预卷帧数的配置副本（界面「重建背景帧数」用）。

    预卷数低于默认最少帧数时，把 ``bg_min_frames`` 一并下调到该值：
    用户显式要求 N 帧预卷时，不应被默认 20 帧下限挡住（默认仍是 360/20）。
    """
    frames = max(1, int(bg_frames))
    return replace(cfg, bg_frames=frames, bg_min_frames=min(cfg.bg_min_frames, frames))


__all__ = [
    "DEFAULT_CONFIG",
    "JITTER_CONFIG",
    "CONTINUITY_CONFIG",
    "Detection",
    "DetectionConfig",
    "Background",
    "BackgroundAccumulator",
    "DetectionConfig",
    "DetectorPipeline",
    "DynamicBackgroundWindow",
    "DYNAMIC_BG_MIN_FRAMES",
    "DYNAMIC_BG_MAX_FRAMES",
    "FrameAnalysis",
    "Observation",
    "Tracker",
    "build_background",
    "build_mode_background",
    "detect",
    "detection_mask",
    "denoise_residual",
    "displacement_gate",
    "enhance_frame",
    "exposure_mean_abs",
    "background_brightness_offset",
    "median_uint8",
    "mode_uint8",
    "residual_maps",
    "select_nearest",
    "select_sticky",
    "speed_gate_limits",
    "with_bg_frames",
]
