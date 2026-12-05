# S1f 随机抖动归因判读 (issue247-s1f-jitter-attribution-judgment/v1)

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/s1f_jitter_attribution_judge_20261127.py`](../../../../scripts/slm/s1f_jitter_attribution_judge_20261127.py)
> **复现命令**: `python scripts/slm/s1f_jitter_attribution_judge_20261127.py --capture-dir data/experiments/attribution_20261123/s1/s1f_jitter_attribution_20261127/run_01 --out report/shape_trials/s1f_jitter_attribution_20261127/invalid_run01_no_light`
> **运行环境**: 离线判读（run_01 无光，产物作废）
> **说明**: run_01 无光数据的假判读表格，仅作作废证据；§9 光强门禁生效后该会话会被拒判。
<!-- provenance:end -->

> ⚠️ **本判读表作废，不得引用。** `run_01` 采集时**无光**，本表是基于无光数据生成的**假判读**，
> 数值无意义。§9 光强门禁（`MIN_MEAN_INTENSITY`）生效后，该会话的判读会被自动拒判。
> 保留本文件仅作**作废证据链**：证明「无光采集 → 假判读 → 被识别并作废」这一过程。

## 作废证据链（本目录，须保留）

| 文件 | 作用 |
|---|---|
| [`CAPTURE_INVALID_evidence.md`](CAPTURE_INVALID_evidence.md) | 判定采集无效（无光）的证据记录 |
| [`README.md`](README.md) | 本目录说明（作废判读） |
| [`judgment.json`](s1f_jitter_attribution_judgment.json) | 判读机原始输出（作废） |
| [本判读表](s1f_jitter_attribution_judgment_tables.md) | 假判读表格（作废，勿引用） |

**原始采集目录**：`data/experiments/attribution_20261123/s1/s1f_jitter_attribution_20261127/run_01`（96 帧，帧形状 (1944, 2592)，各段 A=24/B=24/flat_head=16/flat_mid=16/flat_tail=16）。

**结论**：本判读表的归因数值（含 0 级参考质心、分段帧统计、抖动分量等）全部作废，不应出现在任何结论性引用中。有效归因见同系列 `run_02` 及后续带光采集的判读。
