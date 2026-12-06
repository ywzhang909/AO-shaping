# docs/dev/plans —— 数据采集计划（每份必绑 GitHub issue）

本目录只放**面向下一次采集的预注册 / 复测清单 / 实验计划**。两份文档分工：

- **计划（这里）**：采什么、判据、门禁、占用哪些设备。采集前冻结，事后不放宽门禁。
- **结论（report/）**：测出了什么数、推翻了哪条假设。结论的唯一事实源在
  [`report/`](../../../report/)，**不写在这里**。

## 硬性规则

1. **每份计划第一屏必须绑定一个 GitHub issue**（采集目的所在），用
   [`_TEMPLATE.md`](_TEMPLATE.md) 的 `GitHub issue` 头。无 issue = 不允许开始采集。
2. 已有真实 issue 号的，直接写号；新立项的写 `#0（待建）`，并在
   [`issue_manifest.json`](issue_manifest.json) 登记一条 `created:false`，
   凭据恢复后由 `scripts/docs/create_plan_issues.sh` 建号回填。
3. **探索型条目**（还没决定要不要采）也在 manifest 登记 `"kind":"exploration"`，
   推送脚本给它打 `exploration` 标签、建 issue 说明「目的＝要不要采」。
4. 命名：`<issue##>_<语义>_<YYYYMMDD>.md`（占位用 `issue000_`）。
5. 滚动 TODO / issue 状态同步放 [`ROADMAP.md`](ROADMAP.md)，不在这里按日堆文件。

## 从 docs/dev 迁来的计划（阶段 2 执行，见重组方案）

迁移映射见 [`../reorg_plan_20261206.md`](../reorg_plan_20261206.md) §2 表 C。
**本轮未搬**：`hw_window_*` / `*_prereg*` / `*_checklist_*` 仍在 `docs/dev/`，
待用户 OK 后 `git mv` 进本目录并绑定 issue。
