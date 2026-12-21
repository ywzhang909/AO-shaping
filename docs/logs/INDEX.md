# docs/logs —— 已迁出（重定向存根）

> **本文件只是重定向存根，不再维护正文。** 过程流水账（按日记录 / 采集计划与预注册 / 归档）已在搬迁中整体迁到
> `report/<domain>/logs/{daily,plans,archive}/`，与实验产物同处一棵树；`docs/` 只保留本入口以免外部链接失效。

为什么迁走：流水账是**记录**而非指令，与可长期引用的手册/口径分开后，`docs/` 只装现行手册；`report/` 已是实验报告与
记录的落点，流水账和它同域归档后引用路径也更短。

## 各领域落点

domain ∈ `beam-shaping` / `adaptive-optics` / `device-calibration` / `software-infra`，每个域的结构说明见各自的 README：

| 领域 | 覆盖 | 落点 |
|---|---|---|
| beam-shaping | Zernike / GS / model-in-loop / transfer 整形 | [report/beam-shaping/logs/](../../report/beam-shaping/logs/README.md) |
| adaptive-optics | 闭环 / SPGD / 波前 / WFS / DM | [report/adaptive-optics/logs/](../../report/adaptive-optics/logs/README.md) |
| device-calibration | SLM / CCD / 相机 / WFS / 驱动标定与自检 | [report/device-calibration/logs/](../../report/device-calibration/logs/README.md) |
| software-infra | CI / 性能 / 重构 / 仿真后端 / 工程 | [report/software-infra/logs/](../../report/software-infra/logs/README.md) |

旧路径与现在位置的完整对照见 `docs/_docs_migration_manifest.md`（搬迁清单，未入库）。

## 约定（迁出后仍适用）

- 一个领域一天一份：`daily/YYYYMMDD.md`；跨域的日子归主线域，正文互链其它域。
- 计划与预注册放 `plans/`，冻结后的归档放 `archive/`（该域没有对应子目录时不建）。
- 硬件占用按 [`../dev/hardware_discipline.md`](../dev/hardware_discipline.md) 在记录里写明占用/释放。
- 根 `logs/` 仍是**忽略**的临时产物目录，与 `report/` 下的流水账无关。
