fingerprint: None
addressing_fingerprint: None

# SLM 面板态只读 dump（SLM #1）

- 生成时间（UTC）: 20261208T165621Z
- 记录 schema: panel-state-dump/v1
- overall_status: open_failed
- failed_reads: 0

## 核心判据

- 判定 ok: None
- identity 核心成功项: None
- state 核心: None
- 寻址全表成功: None

## 面板身份 / 显示状态

| 键 | ok | status | value |
| --- | --- | --- | --- |

## 寻址表

- 表区间读取: null
- 帧间隔（ReadMW）: null
- 表顺序（ReadTC，0=desc / 1=asc）: null
- 表映射 1..128: 成功 0/0，失败表 []

| table | ok | status | memory |
| --- | --- | --- | --- |

## 指纹组成

| 字段 | 值 |
| --- | --- |

## 显示拓扑（Windows）

- status=null，reason=null

## 失败项

- 无

## 设备占用与释放

- SLM_Ctrl_Open status: -10002
- SLM_Ctrl_ReadSU 就绪轮询次数: None
- SLM_Ctrl_Close status: None
- slm_released: False
- bench_lock: released
- residual_processes: 0 (module=SLMFunc.dll, 明细=[])
- 全程只读: True
