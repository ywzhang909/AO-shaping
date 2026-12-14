# docs/logs —— 过程流水账（按领域，纳入版本跟踪）

这里集中放**当日记录 / 按时间叙述的过程**（谁、何时、做了什么、占没占设备、报错与试错）。
它**不承重实验结论**——结论的唯一事实源是 [`report/`](../../report/)，可长期引用的口径与方法学在
[`docs/`](../)。

## 领域

| 目录 | 覆盖 |
|---|---|
| [adaptive-optics/](adaptive-optics/README.md) | 闭环 / SPGD / 波前 / WFS / DM |
| [beam-shaping/](beam-shaping/README.md) | Zernike / GS / model-in-loop / transfer 整形 |
| [device-calibration/](device-calibration/README.md) | SLM / CCD / 相机 / WFS / 驱动标定与自检 |
| [software-infra/](software-infra/README.md) | CI / 性能 / 重构 / 仿真后端 / 工程 |

## 最新

> 迁自 `docs/dev/agent_notes_*.md`（阶段 1，2026-12-14 已执行，21 份按领域归档）。

- 最新：[software-infra/20261213.md](software-infra/20261213.md)
- 设备标定：[device-calibration/20261119.md](device-calibration/20261119.md)
- 整形主线最新：[beam-shaping/20261208.md](beam-shaping/20261208.md)
- 闭环最新：[adaptive-optics/20261108.md](adaptive-optics/20261108.md)

## 约定
- 一个领域一天一份：`<domain>/YYYYMMDD.md`；跨域的日子归主线域，正文互链其它域。
- 硬件占用按 [`../dev/hardware_discipline.md`](../dev/hardware_discipline.md) 在记录里写明占用/释放。
- 根 `logs/` 仍是**忽略**的临时产物目录；只有 `docs/logs/` 入库（见 `.gitignore` 反忽略）。
