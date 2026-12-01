<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/s1e_same_bytes_probe_judge_20261126.py`](../../../scripts/slm/s1e_same_bytes_probe_judge_20261126.py)
> **复现命令**: `python scripts/slm/s1e_same_bytes_probe_judge_20261126.py`
> **数据/关联脚本**: [`scripts/slm/s1e_same_bytes_probe_capture_postfix_20261126.py`](../../../scripts/slm/s1e_same_bytes_probe_capture_postfix_20261126.py)
> **数据/关联脚本**: [`scripts/slm/s1e_same_bytes_probe_capture_20261124.py`](../../../scripts/slm/s1e_same_bytes_probe_capture_20261124.py)
> **运行环境**: 离线
> **说明**: S1e 同字节探针判读结果表格，记录各 pattern 帧内差、轴型与峰值等判读指标
<!-- provenance:end -->

| pattern_id | 数组 | 前驱 | 帧内差 px | dr | dc | dist px | 轴型 | 峰值 | 有效 |
|---|---|---|---|---|---|---|---|---|---|
| flat | flat | — | — | — | — | — | — | — | 参考 |
| `s1e_a1` | H | flat | 0.04 | -1.63 | -93.59 | 93.60 | col-type | 574 | 是 |
| `s1e_a2` | H | H | 0.87 | -1.85 | -94.19 | 94.20 | col-type | 614 | 是 |
| `s1e_b1` | B | H | 0.13 | -0.84 | -59.20 | 59.20 | other | 598 | 是 |
| `s1e_a3` | H | B | 0.66 | -2.13 | -93.32 | 93.34 | col-type | 586 | 是 |
| `s1e_b2` | B | H | 0.52 | -1.09 | -58.56 | 58.57 | other | 548 | 是 |
| `s1e_a4` | H | B | 0.32 | -1.96 | -94.31 | 94.33 | col-type | 623 | 是 |
| flat_mid | flat | — | — | — | — | — | — | — | 参考 |
| `s1e_a5` | H | flat_mid | 0.40 | -3.50 | -95.14 | 95.21 | col-type | 626 | 是 |
| `s1e_b3` | B | H | 0.64 | -3.45 | -58.90 | 59.00 | other | 596 | 是 |
| `s1e_a6` | H | B | 0.41 | -2.40 | -95.11 | 95.15 | col-type | 628 | 是 |
| flat_post | flat | — | — | — | — | — | — | — | 参考 |
