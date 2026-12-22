# 前向模型差距归因第3轮：离线分析溯源条目

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **运行环境**: 离线；只读 data/debug 已存档实测帧与冻结检查点，未占用 SLM/CCD/激光，未采新数据
> **说明**: 第3轮前向模型差距归因，收口于宽肩真伪检验。已确认：宽肩不是量化台阶（帧为uint16/12-bit，r[20,40)环内中位28 counts、≤18占比0）；不是管线产物（合成参照走同一12-bit管线，噪声σ=17时r[20,40)仅4.35%，且随峰升高反而下降）。undetermined：宽肩只出现在各批references/的11帧（r20_40中位10.18%、r120_300中位14.83%），sweep/var的323帧为0.59%与0.00%，两类帧在r120_300上系统不一致，不是同一测量条件，宽肩来源无法区分。数据不足：模型缺宽肩不成立为暂定结论，新机制族不批；冻结基线仍是默认路径，候选C4/C5/C6一个都没进。教训：按文件名跨批比对帧等于无效比对（同名sweep_x_0007六份md5不同、峰位差244px，其中一份argmax落在近均匀高台），识别一律用md5+批目录+采集参数三元组。补采规格书docs/dev/plans/shoulder_flat_capture_spec_20261221.md仅为待审，未批准、未执行。探针脚本与完整报告留在data/debug/forward_model_gap_attribution_20261221/（git忽略），只在报告头部列出。
<!-- provenance:end -->

本文件只是溯源索引入口。完整报告（git 忽略，留在 data/debug）：

`data/debug/forward_model_gap_attribution_20261221/round3_bg15_psf_shape_and_step2_candidates.md`

## 本车道产物

- 主报告：上述 round3 bg15 报告（含 §5B 宽肩真伪检验、§5C 本轮结束状态）
- 探针脚本与结果 json：同目录 `shoulder_probe/probe_a.py`、`probe_b.py`、`probe_c3.py`、`probe_c3b.py`、`probe_c4.py`、`probe_c5.py` 及对应 json
- 第2步候选脚本与结果：同目录 `step2/step2_candidates.py`、`step2_results.md`、`step2_results.json`
- 补采规格书（待审，未批准、未执行）：`report/beam-shaping/logs/plans/shoulder_flat_capture_spec_20261221.md`

## 判读摘要

- 已确认：宽肩不是量化台阶，也不是取整加暗噪加 clip 的管线产物。
- undetermined：宽肩只出现在各批 references/，sweep/var 帧没有，两类帧在 r120_300 上系统不一致，不是同一测量条件。
- 数据不足：模型缺宽肩不成立为暂定结论，新机制族不批；冻结基线仍是默认路径，候选一个都没进。
