# 硬件设备纪律（SLM / CCD / 激光）

> 外迁自根 `AGENTS.md`「🔴 必读」。所有 AI 工具与脚本（含后台运行）都必须遵守。

任何占用物理设备的操作（采集、探针、诊断脚本），**开始前和结束后**都必须在回复中
**明确报告**：

1. **占用了什么设备**（SLM #编号 / 相机 / 激光）；
2. **做了什么**；
3. **何时释放**；
4. **是否正常关闭**。

采集类脚本须在后台运行时同样遵守。设备被占用期间**不要并行启动第二个占用同一设备的
进程**（脚本自带 `--wait-until-idle` 时可用）。

**排队接在别的硬件会话后面时**：`--wait-until-idle` 只保证"拿到锁再开设备"，不保证
两次 SLM open/close 之间的间隔。SLM #1 背对背 open/close 间隔 <200 s 会把驱动板打到
假死（只能手动重启），所以排队场景必须再加 `--post-acquire-delay-s 210`：拿到锁后持锁
空等，间隔就不会被别的车道在"释放→我开启"之间插队压短
（`scripts/slm/mil_transfer_rounds_20261130.py` 已实现该开关，口径并入
`docs/dev/next_experiment_plan_20261203.md` §2.1 T-B）。

**设备不可达（`-10002 未找到USB设备`）不是锁冲突**：`lock_released=true` 且报 `SantecError ... -10002`
时，先别重试 `open()` —— 反复 open 失败会继续压驱动板而不恢复枚举。判据是 Windows 侧枚举：
`Get-PnpDevice -PresentOnly | ? { $_.FriendlyName -match 'Santec|SLM|FTDI|USB Serial' }` 与
`Get-CimInstance Win32_SerialPort` 均为空即属物理层（电源/线缆/USB 口/控制器），此时正确动作是
**停手、报给用户、按恢复步骤人工复位**（断电重上电 → 换 USB 口 → 等系统枚举 → 先跑一次只读
`panel_state_dump_20261128.py --execute` 验证 `addressing_fingerprint` 未变）。判定同一故障的旁证：
并行车道在相同时刻以**相同错误码**失败（2026-11-30T12:39Z，两车道同时 `-10002`）。

> 相关：`data_debug_cleanup.py` 的"在飞保护"（`--min-age-hours`，默认 12 h）与
> `scripts/_common/` 下的 `--wait-until-idle` 约定——搬走正在写的 run 会毁掉在飞工作，
> 宁可漏搬，不可搬错。
