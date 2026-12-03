<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/s1e_same_bytes_probe_judge_20261126.py`](../../../scripts/slm/s1e_same_bytes_probe_judge_20261126.py)
> **复现命令**: `python scripts/slm/s1e_same_bytes_probe_judge_20261126.py`
> **运行环境**: 离线 CPU 判读（读采集目录, 不打开设备）
> **说明**: s1e 同字节复现探针的冻结表格：judge 脚本缺省 --capture-dir/--out-dir 即落到本路径（DEFAULT_OUT_DIR = report/slm/attribution），与 shape_trials 下显式 --out-dir 的同名产物同源；46c70387 把默认产物一并入库却漏登记。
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
