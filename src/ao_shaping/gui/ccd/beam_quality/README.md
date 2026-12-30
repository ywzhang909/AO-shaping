# beam_quality — AO-Shaping 桌面控制台 (PySide6)

五项导航的桌面应用，共用一条窄导航栏 (`shell.DesktopShellApp`)：「动态整形」与「闭环整形」是分组页，各用子标签承载原单独页面（2026-12-29 `acd11283` 由 8 个导航项收拢为 5 项）：

| 导航项 | 子标签 | 内容 | 代码 |
|--------|--------|------|------|
| 0 光束质量 | — | **光束质量分析**：实时画面 + 峰值趋势 + 剖面拟合 | `app.BeamQualityApp` |
| 1 动态整形 | SLM动态整形 | **SLM 整形**：页内三个 tab（动态过渡 / 单帧下发 / 开环整形），单帧下发即原「SLM 静态整形」页 | `gui/slm/dynamic_shaping_page.py`（`ShapingPage`，含 `static_shaping_page.StaticShapingPage`） |
| 1 动态整形 | 持续整形 | **持续整形 · 矩形过渡**：初始矩形 → 路径点逐个实测达标推进 → 最终矩形 → 保持阶段；未达标给 重试 / 跳过 / 中止，勾了人工确认候选时给 接受 / 拒绝 | `gui/slm/continuous_shaping_page.py` |
| 2 闭环整形 | 迁移学习闭环整形 | **迁移学习闭环整形**：必设参数 → 校验 → 整场会话 → 分阶段进度；首次选中后台预热 `torch` | `gui/slm/transfer_desktop/` |
| 2 闭环整形 | 实测闭环动态整形 | **实测闭环动态整形**：CCD 实测误差驱动相位更新 + 帧门禁 + 默认人工确认候选（自 `7b18f814` 起） | `gui/slm/closed_loop_shaping_page.py` |
| 2 闭环整形 | 离轴闭环 | **离轴光瞳门控动态闭环整形（WS-OPMPC）** | `gui/slm/ws_opmpc_page.py` |
| 3 历史回放 | — | **历史数据归档回放**：纯离线，不碰设备与 torch | `gui/slm/transfer_desktop/history_replay_page.py` |
| 4 波前校正 | — | **波前校正 SLM 集成界面**：离线预览，不操作设备 | `gui/zernike/correction_page.py` |

窗口顶部有一条「帮助」菜单： 「光束质量操作说明」提供离线采集与快照指引；「关于」（`gui/utils/about.py`）弹出模态对话框，显示版本号（取短 git commit id，打包后的非 git 环境显示「未知」）与指向 GitHub 上迁移学习页用户手册的「帮助文档」链接（用系统浏览器打开，文档不进 exe）。外壳刻意不设自己的状态栏，避免与页 0 的状态栏叠两条。

分组页容器与各子标签页面在首次选中时才创建 (迁移学习闭环整形子标签的 `torch` 由它导入时才拉起)；各页分别管理自己的设备
生命周期与后台作业，切页不打断正在跑的会话或相机流。持续整形连核心会话模块都在点「开始」之后才导入。

迁移学习闭环整形的操作手册见 [docs/GUI/slm/transfer_desktop/transfer_desktop_user_manual.md](../../../../../docs/GUI/slm/transfer_desktop/transfer_desktop_user_manual.md)。

单帧下发 tab 的操作手册见 [docs/GUI/slm/static_shaping_page/static_shaping_page_user_manual.md](../../../../../docs/GUI/slm/static_shaping_page/static_shaping_page_user_manual.md)。

## 启动

```bash
.venv\Scripts\python.exe -m ao_shaping.gui.ccd.beam_quality
# 或
.venv\Scripts\python.exe -c "from ao_shaping.gui.ccd.beam_quality import main; main()"
```

**环境前提**：torch 必须按显卡装好对应 extra（本机 RTX 5080 用
`uv sync --extra torch-cu132`）。选 extra 的第二条规则是**让它自带的 CUDA minor 与
`PATH` 上第一套 CUDA toolkit 一致**：本机 `PATH` 首位是 v13.2（cuBLAS `6.14.11.1340`），
而 torch 2.14.0+cu132 自带的正是 `6.14.11.1340`，两边同源；用 `torch-cu130`（自带
`6.14.11.1300`）时则依赖 `pin_cublas()` 把 cuBLAS 裸名钉到 toolkit 那一份。
**现象**：装错时进程会在 fit / 首次大矩阵乘法处**无声退出**（无 traceback、无报错弹窗），
排查与四种绑定组合的实测见 [`docs/environment.md`](../../../../../docs/environment.md)
§cuBLAS DLL 与 PATH。

单页仍可直接用：`from ao_shaping.gui.ccd.beam_quality import BeamQualityApp`。

## 导航项 0 — 光束质量

复用 `ao_shaping.drivers.ccd.miicam.MIICamera`（回调拉流），不直接接触 SDK。
无硬件时在左侧「类型」选择 **仿真源 (离线)** 即可演示与自检。

| 区域 | 内容 |
|------|------|
| 左 | 源选择 / cam_id / 打开关闭 / 曝光 (0.011–10000 ms) / 多帧平均 / 快照 PNG / 信息 |
| 中上 | 视频 + 质心十字 + 半高包围椭圆 + fps/亮度信息条 |
| 中下 | X/Y 过中心剖面 + 高斯拟合 (显示 σ、FWHM、R²) |
| 右 | 最大亮度趋势折线图 (max 主曲线 + mean)，30 s / 2 min / 10 min / 全部 |

趋势面板提供 **暂停记录**（画面继续刷新，曲线停止增长）、**清空**、
**导出 CSV**（`t_iso, t_rel_s, max, mean, std, cx, cy, sat_ratio`）。

线程与延迟：

- SDK 回调线程 / 仿真线程只把最新帧放进容量 1 的信箱，**满了丢旧帧**；
- UI 线程 30 Hz 取最新一帧分析并显示 —— 处理不过来时跳过中间帧，显示延迟有界；
- 趋势按 5 Hz 采样记录、5 Hz 重绘；
- 相机打开/关闭/改曝光是实验系统上的秒级阻塞操作，走单线程 `QThreadPool`
  后台作业，UI 不冻结，忙碌期间按钮禁用；
- 自动曝光是同一条通道上的闭环：每 1.2 s 取最新原始帧的一个统计量往目标推一步，
  单次限幅 4×，±3% 视为收敛；自动模式下手动曝光控件禁用。

> 参考的 SDK 示例 `miicam_viewer` 采用后台显示线程 + 双缓冲，存在线程失控与显示
> 延迟问题；本包刻意改为「生产者丢帧 + UI 线程消费」的模型。

## 闭环整形 → 迁移学习闭环整形

把 Streamlit 版迁移整形页的参数语义搬到桌面：同一个参数对象
(`tools.slm.transfer.workflow.TransferSession`)、同一条执行入口
(`run_session`)、同一份进度读取 (`gui.slm.transfer_progress.collect_progress`)。
默认值与校验顺序镜像 `gui/slm/shaping_controls.TransferMethod`（该模块 import
streamlit，桌面侧不能依赖，故在 `transfer_desktop/params.py` 逐字镜像并有测试钉住）。

P1 只露出**必设参数**（其余字段按 `TRANSFER_RECIPE` 默认值透传）：

| 分组 | 控件 | 默认 |
|------|------|------|
| ① 设备 | 相机类型 (`daheng` / `miicam` / `sim`)、CCD cam_id、SLM 编号 | daheng / 0 / 1 |
| ② 目标 | 目标形状 (正方形 / 长方形 / 三角形 / 五角星，多选)、目标边长 (CCD px)、载波周期 (面板 px) | 正方形 / 80 / 64 |
| ③ 校验 | 改动即校验：error 红字阻断，warning 黄字提醒 | — |
| ④ 运行 | 运行按钮、会话目录、逐阶段进度表 (阶段名→中文标签取 `params.STAGE_LABELS`) | — |

启动前的硬性条件（任一不满足即禁用运行按钮）：

1. `torch` 可导入（物理预测模型的拟合与可微合成都依赖它）；
2. 相机类型是 `daheng` —— 迁移学习只对大恒相机做过实验验证；
3. 至少选择一个目标形状；
4. `preflight.check_parameters` 无 `error`（例如载波周期低于可表示下限、探针数
   不是 6 的倍数、边长超出采样窗）；
5. 会话目录由 `plan_session_dir()` 规划：`data/debug/slm_transfer/<时间戳>`，
   **只规划不创建** —— `run_session` 自己建目录并拒绝与已有会话合并。

运行链路：点「开始运行」→ `build_session` 生成 `TransferSession` → 单线程
`QThreadPool` 里调 `run_session(session, on_stage=…)` → `on_stage` 经 Qt `Signal`
排队回 UI 线程 → 1 s `QTimer` 轮询 `collect_progress(session.out)` 刷新阶段表。
运行中必设参数控件禁用；结束或失败后统一复位，可再次启动。

## 闭环整形 → 实测闭环动态整形

自 `7b18f814` 起新增的页面（`gui/slm/closed_loop_shaping_page.py`，2026-12-29 `acd11283` 前为独立导航项）：与开环整形页
的唯一区别是**相位下一步往哪走由 CCD 这一帧的实测形状决定** —— 每轮串行
写相位 → 等稳定 → 取新帧 → 帧门禁 → 实测分数 → 接受或回滚。页面构造时不碰
设备，只有操作员点「开始」并确认后，才在专用 worker 线程里打开 SLM/CCD；
关窗时停线程、等线程、关设备。默认「人工确认候选」（每轮停下来等操作员看实测
对比再接受/拒绝）；「自动接受」是显式开关。模型预测分数与实测分数分列显示，
预测只是猜测，不是接受依据。

## 已知限制

- 分辨率超过 1920×1080 时先做 2×2 binning 再分析（坐标已换算回原始像素）。
- 迁移学习闭环整形页暂不暴露高级参数（检查点 / 历史与会话复用 / 跨形状校准 / A–B–B–A 验收 /
  运行中自动曝光 / 设备选择 / 预算类字段），它们按默认值透传；轨迹图与设备
  自动检测为 P2。
- `run_session` 没有取消接口：关窗时最多等 5 s 让在飞作业落地，超时照常关窗
  （会话线程自行结束）。
- 仅在仿真源与离屏环境上做过自动化验证；真实相机 / SLM 需现场确认。
