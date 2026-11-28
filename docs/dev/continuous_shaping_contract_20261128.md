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
  配合 `max_step_rad = 0.35` 限步。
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
    soften_edge_px: float = 0.0
    normalize_target_amplitude: bool = True
    max_step_rad: float = 0.35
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

1. **判据口径**：`compare_to_target` 与 `refine_phase` 目前都不减偏置。检查点里
   `background + bias_counts/exposure = 1369.94` counts-rate，是窗口信号均值（70.7）的 19 倍，
   归一化 `rel_l2` 因此被钉在 0.77–0.80，`max_relative_l2 = 0.5` 在数学上不可达；
   常数场的归一化 `rel_l2` 下限就是 0.8000。相机侧同理：0.05 ms 帧里 30.16% 像素恰为 1 count，
   `window_fraction` 分母被偏置台占据 98%，该诊断量在减偏置前不可当光效读。
2. **优化目标**：`refine_phase` 的 `loss = (1 - corr) + ||p - t|| / ||t||` 用原始量纲，
   `||p||/||t|| ≈ 907`，corr 项只占约 0.1%；迭代 5→300 时 loss 单调下降而验收 corr
   由 −0.0816 恶化到 −0.1924。**loss 与验收指标不同向，`predicted_score` 不能当形状改善证据。**
3. **判据退化**：`min_correlation = 0.90` 可被近平坦场骗过（`cv_field = 6e-5` 时
   `np.corrcoef` 给出 0.946）；需要窗口信号幅度/能量占比下限。`cv_prediction`/`cv_measured`
   在闭环这一路语义互换（后者是掩膜几何常数 1.3333），改名 `cv_field`/`cv_target`。
4. **候选确定性重复**：`refine_phase` 入参逐轮全同 + 被拒后回滚同一 `best`，冻结 forward 下
   每轮产出同一候选（实测 7 次下发逐字节相同）。需去重并转升级分支，不得重复占采集。
5. **目标尺寸**：路径点 0 半宽 2 px 小于模型零相位 `FWHM = 14 px`，可达集窗口 CV 上限
   0.0574 对要求 1.3333。plan-only 需加「目标尺寸 < PSF 拒绝开跑」预检。
6. **本文件 §2 与实现不一致**：边缘软化约定默认开启，但 `AcceptancePolicy.soften_edge_px = 0.0`
   且 `--soften-edge` 默认 0。定口径时一并对齐。

`phase_rms_cap = 1.2` 在 `max_step_rad = 0.35` 下恒定不生效（`rms(δ) ≤ max_step_rad`），
不是本轮瓶颈；调它不会改变候选（已验证逐位相同）。
