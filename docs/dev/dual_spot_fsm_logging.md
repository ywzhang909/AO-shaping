# dual_spot_fsm 日志约定（loguru）

> 适用于 `src/ao_shaping/tools/dual_spot_fsm/` 与 `src/ao_shaping/gui/dual_spot_fsm/`。
> 只加日志，不改算法、分支、返回值与数据格式。

## 1. 级别配置

- 环境变量 **`DUAL_SPOT_FSM_LOG_LEVEL`**，取值 `TRACE/DEBUG/INFO/SUCCESS/WARNING/ERROR/CRITICAL`，
  默认 `INFO`；非法值回退 `INFO` 并打印一条 stderr 提示。
- 只有**入口**调用 `configure_logging(...)`（见
  `ao_shaping.tools.dual_spot_fsm._logging`）：它会 `logger.remove()` 并重建一个
  stderr sink（`backtrace=True`、`diagnose=False`）。
- 库模块与 GUI 模块**只** `from loguru import logger`，不修改全局 sink。

```powershell
$env:DUAL_SPOT_FSM_LOG_LEVEL='DEBUG'
python -m ao_shaping.tools.dual_spot_fsm selfcheck --cameras 2 --frames 10
```

## 2. 异常：一律输出完整 traceback

- 捕获异常记录日志时，用 `logger.exception("上下文 {}", 参数)`，或需要非 ERROR 级别时
  用 `logger.opt(exception=exc).warning("上下文 {}", 参数)`。
- **禁止**只打 `exc` 字符串（例如 `logger.warning("...: {}", exc)` 丢了 traceback）。
- 正常可恢复的「文件不存在 / 后端不支持」分支也记日志，但降到 `debug`：
  `logger.opt(exception=exc).debug("...")`。
- 需要向上传播时保留原始 traceback：`raise` 或 `raise ... from exc`。
- 线程主循环 / CLI/GUI 入口用 `@logger.catch(reraise=True)`，崩溃时留下完整堆栈。

## 3. 调试点（按链路）

| 层 | 关键点 |
| --- | --- |
| 相机 | 构造/打开/关闭、ROI 与曝光/增益下发、软件触发分组、取帧形状、配对组号丢弃、fps 更新 |
| 采集 | `open_cameras` 参数、每次 `issue_trigger` 组号、帧到达与组号不匹配、超时、配对回调、连续采集启停 |
| 处理 | 阈值（0..255 与实际放大值）、暗场标定/应用、质心有效性与 min/max/fps（每帧至多一条参数化 debug） |
| 控制 | 误差、限幅抑制、PID 参数变更、闭环启停、串口收发与帧校验失败 |
| 存储 | 文件打开/写入/关闭、路径、行数、读回校验失败原因 |
| 整定 | 阶跃注入、FOPDT 拟合诊断（K/tau/theta/残差）、整定结果、网格/细化迭代 |
| GUI | 按钮动作、状态切换、线程启动/退出；后台线程异常用 `logger.catch` |

热路径（`processing.process_frame`）只加一条参数化 `logger.debug`，不使用逐像素打印。

## 4. 自检

```powershell
$env:DUAL_SPOT_FSM_LOG_LEVEL='DEBUG'
python -m ao_shaping.tools.dual_spot_fsm selfcheck --cameras 1 --frames 5
```
