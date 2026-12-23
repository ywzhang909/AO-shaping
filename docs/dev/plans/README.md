# 采集计划编写规范

本目录保留通用[模板](_TEMPLATE.md)、议题绑定清单和路线入口。特定实验计划、预注册和复测清单写入`report/<domain>/logs/plans/`，领域见[报告规则](../../../report/AGENTS.md)。采集前冻结判据，结论写入独立正式报告并回链计划。

## 硬性规则

1. **每份计划第一屏必须绑定一个GitHub issue**（采集目的所在），用
   [`_TEMPLATE.md`](_TEMPLATE.md) 的`GitHub issue`头。无issue = 不允许开始采集。
2. 已有真实issue号的，直接写号；新立项的写`#0（待建）`，并在
   [`issue_manifest.json`](issue_manifest.json) 登记一条`created:false`，
   凭据恢复后由`scripts/docs/create_plan_issues.sh`建号回填。
3. **探索型条目**（还没决定要不要采）也在manifest登记`"kind":"exploration"`，
   推送脚本给它打`exploration`标签、建issue说明「目的＝要不要采」。
4. 命名：`<issue##>_<语义>_<YYYYMMDD>.md`（占位用`issue000_`）。
5. [实验路线](ROADMAP.md)只保留当前优先级、依赖和放行条件。执行过程、议题评论与历史待办归入[过程日志](../../../report/beam-shaping/logs/README.md)。
