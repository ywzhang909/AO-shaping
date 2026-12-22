# Agent 规则细则（从根 AGENTS.md 移出）

本文件承载根 [AGENTS.md](../../AGENTS.md) 中引用细则的完整内容，根文件只保留索引与一句话要点。

## 1. SLM 物理 2π 灰度

- **从设备读取**：`Santec.get_wavelength_info()[1]`。1064 nm 典型读数 **993**。
- **严格区分**：radian→gray 编码标度是 **1023**（硬件满量程），与设备读数 993 不是一回事。
  决策记录原在 `docs/dev/two_pi_grayscale_source_decision_20261119.md`，2026-12-20 的文档搬迁时已随流水账迁出 `docs/`（本树不再提供该文件）；结论以本节为准。
- **#238 相关结论**：光学拟合简并、相位反演公式纠错（**勿用**归一化 e0n 的 cos 反演）、串扰不可判定，
  见 `report/<domain>/logs/daily/agent_notes_20261119.md`（流水账，2026-12-20 迁出 `docs/`）与 [../slm/slm_lut.md](../slm/slm_lut.md) §10。

## 2. 渲染层不把 CLI 校验错误当兜底

`campaign_matrix()` 对空形状集合抛 `ValueError` 是它的 **CLI 入参契约**，不是给渲染层兜底用的：

- `campaign_monitor.render_progress_panel` 遇到没有 `plan.shapes` 的旧 journal / 空目录
  （正常历史态，`data/debug/slm_transfer` 下真实存在）必须先判空、跳过建矩阵，并退到读取器合计；
- 对形状名不被本版识别的 `ValueError` 同样降级处理，不得让渲染层因 CLI 契约异常而崩。

（2026-11-20 修；回归测试见
`tests/ao_shaping/gui/slm/test_campaign_monitor.py::test_progress_panel_survives_a_legacy_directory_without_a_plan`。）
