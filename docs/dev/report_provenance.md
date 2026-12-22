# Report溯源登记与校验（外迁自`report/AGENTS.md` §3/§5）

> 完整报告规范见 [report/AGENTS.md](../../report/AGENTS.md)。

## 溯源登记（硬性）

`scripts/_common/provenance.py::REPORTS`是唯一映射源，键 = 仓库根相对路径（精确匹配）。

新增/移动报告后同步三处：

| 位置 | 改什么 |
|------|--------|
| `scripts/_common/provenance.py::REPORTS` | 键改新路径；`script`/`extra_scripts`填脚本 |
| `tests/ao_shaping/scripts/test_report_provenance.py::_PREEXISTING_BROKEN` | 键跟着改 |
| 报告正文 | 跑`python scripts/sync_report_provenance.py`重生成溯源块与`report/README.md`索引 |

生成脚本路径常量必须写死新目录（`REPORT_KEY`/`OUT_DIR`/`FIG_DIR`）。

## 校验

```bash
python scripts/sync_report_provenance.py --check
python -m pytest tests/ao_shaping/scripts/test_report_provenance.py -q
ruff check .
```

`test_report_provenance.py`校验：每份报告有且仅有一个溯源块、注册表脚本路径存在、报告内相对链接可解析、索引链接可解析、基线断链合理豁免。

## 实验报告验收

报告开头独立注明类型、领域、实验日期、代码版本、原始数据、冻结判据和以下状态。只按证据填写，未提交代码、缺失数据、未核实依赖均须说明复现限制。

将以下几个维度分开管理。

| 维度 | 可选值 |
|---|---|
| 证据类型 | 实测、仿真、离线分析、文献综述、混合 |
| 复现状态 | 已验证、部分可复现、待验证、历史数据缺失 |
| 实验结论 | 达标、未达标、证据不足、不适用 |
| 文档状态 | 正式、已替代、历史冻结 |

| 章节 | 强制要求 |
|---|---|
| 摘要 | 目的、主要结果、最终判断 |
| 实验目的 | 验证什么问题或假设 |
| 实验条件 | 设备、参数、数据、软件版本 |
| 实验方法 | 算法、对照组、评价方式 |
| 判定依据 | 实验前确定的判据和阈值 |
| 实验结果 | 定量指标、图表、对照结果 |
| 讨论 | 异常、误差、局限性 |
| 结论 | 明确是否达到目标 |
| 复现 | 执行命令、输入数据、依赖版本 |

标明实测、仿真和模型预测各自的来源。指标给出单位，效率和能量占比注明分母与积分区域，跨曝光比较给出归一化方法。诊断值与冻结验收值并列，保留失败结果和原判定。修订写明替代关系，不得事后放宽阈值。计划与数据写入正文，关联脚本字段只放实际代码。手写报告用`HANDWRITTEN`，不得虚构复现命令。
