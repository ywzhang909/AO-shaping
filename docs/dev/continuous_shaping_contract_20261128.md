# 持续整形（矩形过渡）实现契约 — 2026-11-28

本文件是两条并行实施车道（核心算法 / GUI）的唯一接口约定。双方只按本文件对接，
不得各自改动对方文件。所有结论已与用户逐项确认（Q1–Q20，全部接受；Q16 停留默认 200 ms）。

## 1. 需求与已确认决策

- 在 Beam Quality 桌面控制台（`ao_shaping.gui.ccd.beam_quality`）**新增第 4 页**
  「持续整形 · 矩形过渡」。页 3 实测闭环整形（`closed_loop_shaping.py` /
  `closed_loop_shaping_page.py` / `closed_loop_bench.py`）**逐位不动**。
- 输入：初始矩形与最终矩形，各自 `centre_x / centre_y / half_width / half_height`
  （CCD 像素，与 `analysis_grid` 同坐标系）。允许不同边长、面积、位置。
- 阶段：`INITIAL`（先把光斑闭环整成初始矩形；实测已达标则跳过）→
  `TRANSITION`（沿路径点逐个闭环达标推进）→ `HOLD`（到达最终矩形后持续保持，
  直到手动停止或异常）。
- 每一次实际下发到 SLM 的相位，都必须有对应 CCD 采集帧与落盘记录；采集失败的
  迭代不得记为已完成。不得只保存算法数组或只画模拟图。
- 路径点：中心/半宽/半高线性插值；默认按最大单步几何变化 ≤ 4 CCD px 自动估算
  步数，用户可覆盖步数、增删路径点。
- 每路径点达标才推进：`relative_l2 ≤ 0.5` 且 `correlation ≥ 0.90` 且帧门禁通过
  （`compare_to_target` 既有指标，阈值首轮硬件干跑校准后冻结进会话 config）。
  未达标跑满每步最大轮次（默认 8）→ **暂停询问**，用户选 重试 / 跳过 / 中止；
  不得自动跳过。
- 相位 warm start：每路径点以上一步已接受相位为起点（`summary.best_phase`），
  配合 `max_step_rad = 2.0` 限步（2026-11-28 复盘由 0.35 上提，见 §10.8）。
- 算法三点增强（默认开启、可单独关闭、关闭项写进会话记录）：
  ① 目标矩形边缘软化（`soften_edge_px > 0` 时生效，0 表示硬边缘）；
  ② 目标幅值归一（`normalize_target_amplitude=True`，目标场均值归一为 1，
  避免面积变化带来跨路径点亮度跳变；`compare_to_target` 自身仍各自均值归一）；
  ③ 轨迹内 warm start + 限步。
- 保持阶段：默认每 1.0 s 采一帧并记录；实测 `relative_l2` 相对该最终路径点最佳值
  恶化 ≥ 0.05 时才触发纠正（用短闭环，轮次 ≤ 3），其余轮次只采集记录。
- 每步停留默认 **200 ms**（用户指定）。保留「不短于像素翻转估时」的物理下限，
  触发时下限生效并写日志。
- 候选策略：新页默认 `candidate_policy="auto"`（页 3 默认 confirm 不变），
  GUI 提供人工确认开关。
- 暂停：面板保持当前相位、不再下发新帧；恢复后从同一路径点同一轮继续。
  停止：停线程、等线程、正常关闭 SLM/CCD；面板保留最后一帧（LCOS 保持型），
  不回零、**不改激光出光状态或功率**。
- SLM 状态/温度：采样前与每路径点、每次保持采样记录温度与状态；相邻读数变化
  > 2 °C 或状态读取异常 → 中止（FAULT）。**不设绝对温度上限**（项目无定义）。
  历史三次采集（short_chain_1 / 官方补采 / retry）都未记录温度与状态，本功能补齐。
- 零级峰中心定位规则：需要零级中心时必须用**零级光斑椭圆拟合中心**，全窗
  `argmax` 不得作为中心（见 `libs/skills/ao-device-handbook/patterns.md`
  「零级峰椭圆拟合中心」）。本功能不新增零级中心判据，若 GUI 显示中心须遵守该规则。
- 落盘：`data/debug/continuous_shaping_<YYYYMMDD>/session_<时间戳>/`，含
  `config.json`、`records.jsonl`、`slm_state.jsonl`、`frames/`、`phases/`、
  `summary.json`。原始帧与相位码全部保存。
- 验收：先 Mock Bench + 离线仿真通过并自动断言，再出硬件实验清单；
  **硬件实测需用户另行授权，本轮任何车道不得打开设备**。

## 2. 文件写入范围

| 车道 | 允许新建/修改 |
|---|---|
| 核心（fixer） | 新建 `src/ao_shaping/gui/slm/continuous_shaping.py`；新建 `src/ao_shaping/gui/slm/continuous_shaping_bench.py`；新建 `tests/ao_shaping/gui/slm/test_continuous_shaping.py` |
| GUI（designer） | 新建 `src/ao_shaping/gui/slm/continuous_shaping_page.py`；新建 `tests/ao_shaping/gui/slm/test_continuous_shaping_page.py`；改 `src/ao_shaping/gui/ccd/beam_quality/shell.py`（仅新增第 4 页注册）；改 `src/ao_shaping/gui/ccd/beam_quality/README.md`（页表加一行） |

双方**都不得**修改：`closed_loop_shaping.py`、`closed_loop_shaping_page.py`、
`closed_loop_bench.py`、`dynamic_shaping*.py`、`src/ao_shaping/tools/slm/transfer/**`、
`FrozenDefocusForward` 默认行为、`scripts/_common/provenance.py`。

## 3. 核心 API（GUI 只依赖这些签名）

模块 `ao_shaping.gui.slm.continuous_shaping`，纯 Python + NumPy，**不 import Qt、
不 import 任何驱动**。

```python
class Stage(str, Enum):
    INITIAL = "initial"
    TRANSITION = "transition"
    HOLD = "hold"

@dataclass(frozen=True)
class RectangleSpec:
    centre_x: float
    centre_y: float
    half_width: float
    half_height: float
    def validate(self) -> None: ...          # 半宽/半高>0、坐标有限
    def lerp(self, other: "RectangleSpec", t: float) -> "RectangleSpec": ...
    def as_dict(self) -> dict[str, float]: ...

@dataclass(frozen=True)
class TrajectoryPlan:
    waypoints: tuple[RectangleSpec, ...]     # 含起点与终点，len >= 2
    @classmethod
    def between(cls, start, final, *, max_step_px: float = 4.0,
                steps: int | None = None) -> "TrajectoryPlan": ...
    def as_dict(self) -> dict[str, Any]: ...

@dataclass(frozen=True)
class AcceptancePolicy:
    max_relative_l2: float = 0.5
    min_correlation: float = 0.90
    hold_degradation: float = 0.05
    dwell_s: float = 0.2
    max_rounds_per_waypoint: int = 8
    max_consecutive_gate_failures: int = 3
    hold_interval_s: float = 1.0
    hold_correction_rounds: int = 3
    soften_edge_px: float = 1.0
    min_cv_field: float = 0.05
    normalize_target_amplitude: bool = True
    max_step_rad: float = 2.0
    max_temperature_step_c: float = 2.0

def build_target(xy: np.ndarray, spec: RectangleSpec, *,
                 soften_edge_px: float = 0.0,
                 normalize_amplitude: bool = True) -> np.ndarray: ...
    # soften_edge_px == 0 时必须与 closed_loop_shaping.target_field(..., shape="rect")
    # 在显式 centre_xy 下逐元素一致（有测试锁定）；>0 用矩形符号距离的平滑过渡。
    # normalize_amplitude=True 时目标场均值归一为 1；目标不覆盖任何网格点要抛 ValueError。

@dataclass(frozen=True)
class SessionEvent:
    kind: str          # 见下
    payload: Any = None

# kind ∈ session_started, stage, waypoint_started, round, frame,
#        waypoint_accepted, waypoint_blocked, waypoint_skipped,
#        hold_sample, hold_correcting, slm_state, paused, resumed,
#        finished, fault, log
# frame 事件 payload 为 dict：{stage, waypoint_index, round_index, metrics,
#   gate_ok, gate_text, exposure_ms, thumbnail(np.ndarray[uint8] 缩略图)}，
# 供 GUI 直接渲染；thumbnail 由核心用纯 NumPy 生成。

@dataclass
class SessionSummary:
    state: str                  # finished | stopped | fault | blocked
    reason: str
    session_dir: str
    waypoints: list[dict[str, Any]]
    hold_samples: int

class ContinuousShapingSession:
    def __init__(self, bench: Any, *, xy: np.ndarray, plan: TrajectoryPlan,
                 policy: AcceptancePolicy, recorder: "SessionRecorder",
                 start_phase: np.ndarray, forward: Any = None,
                 adapter: Any = None, candidate_policy: str = "auto",
                 state_provider: Callable[[], Mapping[str, Any]] | None = None,
                 sleep: Callable[[float], None] = time.sleep,
                 on_event: Callable[[SessionEvent], None] | None = None) -> None: ...
    def run(self) -> SessionSummary: ...      # 在 worker 线程内一次性调用
    def request_pause(self) -> None: ...
    def request_resume(self) -> None: ...
    def request_stop(self) -> None: ...
    def request_retry(self) -> None: ...      # waypoint_blocked 后重试当前路径点
    def request_skip(self) -> None: ...       # 记为未达标跳过并继续
    def request_abort(self) -> None: ...      # 等价停止

class SessionRecorder:
    def __init__(self, root: Path, *, config: Mapping[str, Any]) -> None: ...
    @property
    def root(self) -> Path: ...
    def append(self, record: Mapping[str, Any]) -> None: ...     # records.jsonl
    def save_phase(self, name: str, phase: np.ndarray) -> str: ...
    def save_frame(self, name: str, frame: np.ndarray) -> str: ...
    def append_slm_state(self, state: Mapping[str, Any]) -> None: ...
    def write_summary(self, summary: Mapping[str, Any]) -> None: ...
```

实现要点（核心车道必须遵守）：

1. `ClosedLoopRunner.run()` 每次都会 `bench.open()` / `bench.close()`。持续会话
   **只能开一次设备**（背对背 open/close 会触发 Santec 驱动板假死）。因此在核心内
   实现 `SessionBench` 包装：`open()` 幂等（仅首次真正打开）、`close()` 只在会话
   结束时真正关闭；`apply_phase()` 增加 `dwell_s` 停留与像素翻转下限、并记录每次
   下发；`capture()` 记录每帧。`ClosedLoopRunner` 看到的仍是普通 `Bench`。
2. 每路径点用新的 `ClosedLoopRunner`（`ClosedLoopConfig` 目标开跑即冻结），
   `start_phase` 取上一步 `summary.best_phase`；`max_rounds=policy.max_rounds_per_waypoint`。
   暂停/停止/重试请求必须转发给**当前** runner；注意 runner 的暂停只在轮次边界生效。
3. 达标判定取该路径点 `summary.best_score` 对应轮的 `metrics`
   （`relative_l2` / `correlation`），不能用预测分数。
4. `INITIAL` 阶段即路径点 0；若实测首轮 baseline 已达标则跳过该阶段并记录原因。
5. 温度/状态：每路径点开始、每次保持采样调用 `state_provider` 并落盘；相邻温度
   读数任一通道变化 > `max_temperature_step_c` 或 provider 抛异常 → FAULT 并停止。
   provider 为 None（离线 Mock）时跳过该检查并记录 `"slm_state": "unavailable"`。
6. 全程不控制激光；异常时尽量把 SLM 留在最后已确认相位（沿用 runner 既有行为）。

模块 `ao_shaping.gui.slm.continuous_shaping_bench`（核心车道）：

```python
class SessionHardwareBench(HardwareBench):   # 复用页 3 硬件实现，不改其源码
    def read_slm_state(self) -> dict[str, Any]: ...
    # 返回 {"read_utc": iso, "temperature_c": [..] | None, "status": "ok"|"error",
    #        "error": str | None}
    # 温度走驱动公有 `temperature` 属性；ReadSU 无公有读码接口，用驱动内
    # `_check_status()` 探测，仅记录 ok/异常文本，不新增或修改驱动 API。
    # 设备未打开时返回 {"status": "closed"}，不得因此开设备。
```

## 4. GUI 要求（designer 车道）

- 新页 `ContinuousShapingPage(QWidget)`，构造时**绝不碰设备**；只有用户点「开始」
  并确认后才在 worker 线程创建 bench 与 session。关窗停线程、等线程、关设备。
- 输入区：初始/最终矩形四个参数、步数（自动/覆盖）、阈值、停留 200 ms、保持间隔、
  分析窗口 span、光斑中心参考按钮「以当前实测中心为参考」、曝光、SLM 控制网格边长。
- 展示：实时 CCD 缩略图 + 当前目标矩形轮廓叠加、当前阶段与路径点进度、每轮
  `relative_l2` / `correlation` / 帧门禁结果表格、指标趋势、日志、SLM 温度/状态。
- 控制：开始 / 暂停 / 继续 / 停止；`waypoint_blocked` 时弹出 重试 / 跳过 / 中止。
- 文案用简体中文，术语用「持续整形」「路径点」「保持阶段」「初始矩形」「最终矩形」，
  不出现内部模型黑话；遵循既有页面视觉风格（PySide6，参考页 3 与静态整形页）。
- 设备会话/线程模型与页 3 一致；GUI 单测用假 session，不 import 核心实现也可运行。
- `shell.py` 仅新增第 4 页（标题「持续整形」，懒加载，切页不打断会话），
  README 页表补一行。不要改动既有 4 页行为。

## 5. 验证

- 核心：`tests/ao_shaping/gui/slm/test_continuous_shaping.py` 用 Mock Bench
  （内存相位→仿真远场帧）覆盖：轨迹步数与端点、硬边缘与 `target_field` 一致、
  每次下发都有帧与落盘记录、未达标暂停且不自动跳过、跳过被记录、暂停/继续/停止、
  设备只开一次关一次、保持阶段节流纠正、温度跳变中止、会话目录文件齐全。
- GUI：`test_continuous_shaping_page.py` 离屏（`QT_QPA_PLATFORM=offscreen`）测
  控件默认值、开始确认、事件渲染、blocked 三分支、关窗清理；不碰设备。
- 命令（逐车道，不跑全量；本机 `scipy.fft(workers=-1)` 会挂起）：
  `.venv/Scripts/python.exe -m ruff check <本车道文件>`
  `.venv/Scripts/python.exe -m pytest tests/ao_shaping/gui/slm/test_continuous_shaping.py --import-mode=importlib -q`
- 代码遵守 `docs/dev/coding_conventions.md`（Python 3.12+、绝对导入、类型注解、日志）。
- 全程不得打开 SLM/CCD/激光；完成后在总结中写明「未占用设备」与验证命令、退出码。

## 10. 首轮实测暴露的口径缺陷（2026-11-28，优先于任何再次实验运行）

证据与数值：`report/shape_trials/continuous_shaping_20261128/continuous_shaping_report_20261128.md` §4.2–§4.4。

0. **两条数字撤回**（2026-11-28 复盘；以本条为准，前文与报告旧稿的相反表述作废）：
   - 「偏置是窗口信号均值的 19 倍 / 24760 counts」是**单位伪影**：`1369.94` 是
     counts/ms 速率，`background + bias_counts/0.05 = 68.50 counts` 才是同一曝光下的电平台，
     与实测窗口信号均值 70.7 counts 同量级（≈0.97 倍），不是 19 倍。
   - 「`rel_l2` 被偏置平台钉在 0.77–0.80、与相位无关」是**优化预算伪影**：
     `max_step_rad = 0.35` 的 tanh 信赖域把相位锁在零点附近，放宽到 2.0 rad 后同一 4×4 px
     目标在模型侧可达 `corr 0.90–0.93`（`probe_budget_sweep.py`）。
1. **判据口径（单位拆分，已落地）**：模型 `predict()` 输出 counts/ms，实测帧是 8-bit
   counts（`full_scale=255`）。因此——模型侧（`refine_phase` 的损失、`predict_psf_fwhm`）
   减 `forward_bias(forward, exposure_ms)`；相机侧（`compare_to_target` 的 `bias=`）减
   `measured_frame_bias(frame)`（全帧中位数，帧 counts）。把速率偏置减到实测帧上会把整帧
   裁到 0（`ValueError`），首轮每轮 FAULT 的直接原因之一。判据记录必须同时写明
   `frame_bias` 与 `model_bias`。另：0.05 ms 帧里 30.16% 像素恰为 1 count，
   `window_fraction` 分母被偏置台占据 98%，减偏置前该诊断量不可当光效读。
2. **优化目标（已落地）**：`refine_phase` 的损失改为验收尺度的无量纲式，`predicted_score`
   落在 0–2 且与 `correlation` / `relative_l2` 同向（`analysis/validate_acceptance_scale.py`：
   it=5→300 全程「score 下降 ⇒ corr 上升且 rel_l2 下降」）。旧式 `(1 - corr) + ||p - t||/||t||`
   里 `||p||/||t|| ≈ 907` 把 corr 项压到 0.1%，故旧 `predicted_score` 不能当形状改善证据。
3. **判据退化**：`min_correlation = 0.90` 可被近平坦场骗过（`cv_field = 6e-5` 时
   `np.corrcoef` 给出 0.946）；已加 `cv_field` 下限（默认 0.05）并把
   `cv_prediction`/`cv_measured` 改名为 `cv_field`/`cv_target`（后者是掩膜几何常数 1.3333）。
   注意 `cv_field` 是全网格归一化场的 CV，与 `span` 强相关：span 12 时真实整形场 CV ≈1.3，
   该门只挡真平场，形状好坏由 corr/rel_l2 判。
4. **候选确定性重复（已落地）**：`refine_phase` 入参逐轮全同 + 被拒后回滚同一 `best`，
   冻结 forward 下每轮产出同一候选（实测 7 次下发逐字节相同）。已加 `candidate_digest`
   去重与被拒候选记录。**2026-11-30 补**：回滚后重新生成的相位并不逐字节相同（实测
   `max|Δ| ≤ 1.2e-3 rad`、sha256 不同、Pearson 1.0000），逐字节判等漏掉了 6 轮；
   去重改为「容差判等」——`ClosedLoopConfig.duplicate_candidate_tolerance_rad`（默认
   `0.01` rad，逐像素 `max|Δ|`）+ `rejected_candidate_phases` 保存被拒相位副本，
   `matching_rejected_candidate()` 判等；`tolerance_rad=0` 退化为旧逐字节行为。
5. **目标尺寸 vs PSF（口径已修正）**：零相位 PSF 必须用 **1 px 步长、以检查点
   `origin_xy` 为中心**的专用探针网格量。正确读数：`FWHM_x = 15.53 px`、`FWHM_y = 9.86 px`
   （`probe_registered_ceiling.py`）；在首轮 2 px 步长、span 4 的 5×5 网格上
   `predict_psf_fwhm` 因半高点落在窗外而给出 **4.17 px**（`censored=1`），
   预检据此做的取舍全部错了 2.4–3.8 倍。`MIN_EDGE_TO_PSF_RATIO = 0.5` 只作警告门，
   实验建议 ≥1.0。
6. **边缘软化（已落地）**：`AcceptancePolicy.soften_edge_px = 1.0`、`--soften-edge` 默认 1.0，
   与 §2 「默认开启」对齐。
7. **模型-相机注册偏移（新）**：同一相位下模型预测质心与实测质心差
   `delta(pred − meas) ≈ (+3.6, −6.4) px`；用 9 组 (phase, frame) 以 1 px 网格、
   `span 12` 目标函数拟合得 `registration_shift_ccd_px = (dy, dx) = (6.6, −2.0)`，
   平均 corr 由 0.347 升到 0.923（`probe_registration_fit_fine.py`）。该偏移写入检查点
   参数（派生检查点 `data/debug/closed_loop_timing_20261128_cuda/promoted_0016_reg20261128`，
   `provenance` 段记录来源），**不新开 CLI 旋钮**：任何逐像素比较模型与相机的口径都必须
   带它，靠「换检查点」而不是「跑命令时记得加参数」来保证。
8. **信任域是唯一有效旋钮（新）**：`probe_budget_sweep.py`（half 6 / span 12）：
   `max_step_rad` 0.35 → corr 0.53；0.6 → 0.69/0.72；1.0 → 0.83/0.89；2.0 → 0.90/0.93（PASS）。
   `phase_rms_cap` 在 1.2 / 2.0 / None 下逐位相同（不生效）；迭代 60 与 150 差异很小
   （rms 0.52–0.71）。故 `AcceptancePolicy.max_step_rad` 默认 0.35 → 2.0，
   `phase_rms_cap` 保持 1.2、`step_iterations` 保持 60。
9. **下发几何（2026-11-30 订正，取代「命令相位响应过强约 4×」的旧解释）**：驱动把
   640×640 命令相位以 **1:1 居中补零**进 1200×1920 面板（`WavefrontCorrection.resize_to_panel`
   不插值），而冻结前向一直按「控制网格铺满面板（3 px/样本）」解释——真实相位只落在面板
   中央 640 px，模型却按 1920 px 展开，等价于把相位频率整体压缩 3×。按真实交付几何重建后
   `phase_gain = 1.0` 即可复现实测：`session_20261130` 生产 2 px/13×13 网格上 9 帧
   mean corr `0.9662`（零相位 `0.9651`），而同一检查点按历史 `control_grid` 解释是
   `-0.32`（跨会话同样 0.84 / 0.93）。故新增检查点参数 `command_panel_layout`
   （`control_grid` 默认、逐位保持历史；`center_padded` 复现真实下发）与派生检查点
   `promoted_0016_delivery20261130`（`registration_scale=1.37`、`shift=(9.35,−1.81)`、
   `phase_gain=1.0`）。`phase_gain` / `registration_scale` 保留为可选旋钮，默认 1.0
   使历史基线逐位不变；`gain`/`scale`/`sigma` 三者强退化，读数只能表述为
   「等效标定、非唯一分解」。
   **2026-12-01 补**：`control_grid` 默认只服务于「历史基线逐位不变」。**新会话一律
   `command_panel_layout="center_padded"`**，并把该字段、命令网格尺寸与原子数组哈希写进
   采集记录与检查点。统一口径见
   [unified_shaping_measurement_standard_20261201.md](unified_shaping_measurement_standard_20261201.md) §2.1。
