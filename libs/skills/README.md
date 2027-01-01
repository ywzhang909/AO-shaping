# libs/skills —— 可照做的经验库索引

每个子目录一份`SKILL.md`（frontmatter `name` + `description`为唯一权威，本表只是入口）。
**入选门槛**：必须是**多次独立验证**的成功/失败经验，单次成功不入。skill只给可直接照做的
判据与命令，**不复制报告正文**（正文在 [`report/`](../../report/)，方法学在 [`docs/`](../../docs/)）。

## 设备与光路
| skill | 何时用 |
|---|---|
| [ao-device-handbook](ao-device-handbook/SKILL.md) | 大恒/Santec SLM-200/MiiCam/Thorlabs WFS/微驱SDK知识（分章节） |
| [ao-optical-path-calibration](ao-optical-path-calibration/SKILL.md) | 任何上硬件实验前的光路探测与设备标定（六步探测、`optical_path_record.json`） |
| [slm-open-close-safety](slm-open-close-safety/SKILL.md) 🆕 | SLM排队/并行采集：背对背 <200s假死、`-10002`物理层判据、断电恢复阶梯 |
| [gige-frame-drop-triage](gige-frame-drop-triage/SKILL.md) 🆕 | GigE软件触发闭环`INCOMPLETE`丢帧：带宽/payload判据、L0→L4分级、别怪PID增益 |

## 测量与判读口径
| skill | 何时用 |
|---|---|
| [ao-diffraction-efficiency](ao-diffraction-efficiency/SKILL.md) | 衍射效率与「可搬光」判定（三分母不可互换、窗口采集前冻结） |
| [shaping-measurement-discipline](shaping-measurement-discipline/SKILL.md) 🆕 | 写/审任何整形报告前：分母/n_eff≠秩/center_padded/1023与993/取代关系台账 |
| [ao-offline-replay-gates](ao-offline-replay-gates/SKILL.md) 🆕 | 离线重判ABBA/run批次：冻结判据只读不改、bootstrap CI、三段式验收 |
| [claim-statistics-discipline](claim-statistics-discipline/SKILL.md) 🆕 | 下任何对比/消融结论前：配对在变化轴上、报效应量非仅p、用R² 非PSNR、排漂移、留负结果 |

## 汇报与表达
| skill | 何时用 |
|---|---|
| [report-deck-authoring](report-deck-authoring/SKILL.md) 🆕 | 把 `report/` 证据做成学术化在线 Slides 汇报稿：版式规格、证据页骨架、术语与光学参数、回写安全、体检脚本 |

## 汇报与表达
| skill | 何时用 |
|---|---|
| [report-deck-authoring](report-deck-authoring/SKILL.md) 🆕 | 把 `report/` 证据做成学术化在线 Slides 汇报稿：版式规格、证据页骨架、术语与光学参数、回写安全、体检脚本 |

## 实验流程与工程
| skill | 何时用 |
|---|---|
| [slm-mil-transfer](slm-mil-transfer/SKILL.md) | SLM model-in-loop /迁移学习实验与阶段报告（`bench_geometry.json`、Zernike sweep、相位包裹门控） |
| [ponytail](ponytail/SKILL.md) | 最小完整改动 + 精简审计（删/并/拆建议）的资深懒开发模式 |
| [shared-worktree-git-safety](shared-worktree-git-safety/SKILL.md) 🆕 | 多会话共用工作树时暂存/提交/回滚（HEAD基底、临时索引对齐、禁`git add -A`） |
| [document-governance](document-governance/SKILL.md) | 文档写入、迁移与归档的完整流程；目录选择、证据状态、报告章节、溯源同步、提交前与CI检查 |
| [report-governance-audit](report-governance-audit/SKILL.md) 🆕 | 审已成文/待提交的 `report/` 与 `docs/` 是否合规：判类分流、门禁命令序列、机器已覆盖硬项、人工核验清单、三档定级 |

> 🆕 = 2026-12-06文档重组从已读证据新增。每条`SKILL.md`顶部「口径源」指向**不改**的方法/规则文档；
> 流程见 [`../../report/software-infra/logs/archive/reorg_plan_20261206.md`](../../report/software-infra/logs/archive/reorg_plan_20261206.md)。
