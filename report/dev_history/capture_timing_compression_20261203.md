# 单模 ABBA 采集时间压缩分析（2026-12-03）

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **运行环境**: 离线
<!-- provenance:end -->

> 结论来源：对 `data/debug/slm_transfer/b1_single_mode_train_20261203/manifest.json`（178 行，168 train + 10 calibration）的逐行时钟分解，
> 以及对真实探针 npz 负载的离线写盘计时。全程只读；未占用 SLM、CCD 或激光，未修改任何原始采集数据。
> 数据目录对应的采集已于 `2026-12-03T14:41:37Z` 正常释放设备锁（held_s=1277.236，released=true），本分析不涉及硬件。

## 1. 实测结论

| 指标 | 实测 |
|---|---:|
| 总墙钟（首探针曝光阶梯起 → 末行落盘） | 1247.7 s ≈ 20.8 min |
| 设备锁持有 | 1277.2 s ≈ 21.3 min |
| 样本数 | 178（168 train + 10 calibration） |
| 样本起始→起始 | 均值 7012.9 ms，中位 7024.3 ms |
| 每探针帧数 / 帧曝光+读出 | 5 / 62.2 ms |
| 阶梯读帧 / 样本 | 均值 3.02，最大 6；全部样本曝光一致 0.071 ms |

**每 7.0 s 的样本时间并非花在曝光或 SLM 上**：`frame_end → row_done` 一项就占 **5367.5 ms（均值）/ 901.7 s（总）**，
即 72% 的总时长；帧采集本身只占 325.3 ms/样本（54.7 s 总），曝光阶梯 58.7 ms（9.9 s 总）。

| 段（train 行，n=168） | 均值 | 中位 | 合计 | 占总时长 |
|---|---:|---:|---:|---:|
| 曝光阶梯首→末探针时钟 | 58.7 ms | 48.4 ms | 9.9 s | 0.8% |
| 阶梯末→首帧 | 897.0 ms | 862.9 ms | 150.7 s | 12.1% |
| 5 帧采集跨度 | 325.3 ms | 324.5 ms | 54.7 s | 4.4% |
| **帧末→行落盘** | **5367.5 ms** | **5436.8 ms** | **901.7 s** | **72.3%** |
| 上一行落盘→下一探针阶梯首（全部 177 间隙） | 511.0 ms | 533.3 ms | 90.4 s | 7.2% |

## 2. 根因：npz 压缩写盘背压，不是硬件等待

`src/ao_shaping/tools/slm/transfer/capture.py` 的 `_DatasetWriter` 用单个后台线程串行执行
`np.savez_compressed`（默认压缩级别 6），队列 `MAX_PENDING=3`。实测：

- 单个真实探针负载：`raw_frames` 5×1944×2592 uint16（48.1 MB）+ `frame` 38.4 MB float64 +
  `exposure_probe_frames` 3×1944×2592 uint16（28.8 MB）+ 面板数组 13.2 MB = 原始 **128.6 MB**，
  默认压缩后 18.5 MB；全量 179 个 npz 共 3.24 GB。
- 同一负载离线计时（本机，best of 2）：`savez_compressed` 默认 **11.19 s**，`zipfile` deflate level=1 **1.93 s**，
  不压缩 `savez` 0.23 s（128.6 MB/探针，不可接受）。
- 时钟证据：前 4 个探针的 `frame_end→row_done` 只有 0.32–1.3 s（队列尚未填满），
  从 index 5 起跳到 4.4–6.2 s 并稳定 —— 与「队列容量 3、写盘速度慢于采集、submit 开始阻塞」完全吻合。
- 阶梯末→首帧 897 ms 来自 `adapt_exposure` 每探针重复跑阶梯（reads 均值 3.02）与
  `reset_exposure_time` 的有效曝光变化时丢弃 3 帧；本批曝光自始至终是 0.071 ms，重复阶梯属于纯开销。

## 3. 可压缩项与不可压缩项

| 项 | 判定 | 依据 / 处理 |
|---|---|---|
| npz 默认级别压缩 | **可压缩，最大项** | 改为 deflate level=1，实测单探针 11.19 s → 1.93 s（−83%），文件 18.5 → 23.7 MB（+28%）；数组逐字节一致，`np.load` 与 CRC 均已验证 |
| 每探针重复曝光阶梯 | 可压缩 | 本批曝光恒定 0.071 ms；用 `--exposure-lock-ms 0.071` 可跳过阶梯（该 flag 已存在于 capture 脚本） |
| manifest 每探针全量重写 | 小项 | 178 行 JSON 反复重写，量级远小于 5.37 s；保留以便崩溃后仍可恢复 |
| 5 帧读出波前测量 | 不可压缩（数据契约） | 324.8 ms/样本，且是冻结判据的输入；帧数变化需重新冻结判据 |
| SLM 像素翻转 settle | 不可压缩（物理） | `display_data` 按灰度翻转比例等待 ≤200 ms，是液晶响应，不是软件浪费 |
| 相机曝光+读出 | 不可压缩（物理） | 62.2 ms/帧，5 帧；无同机并行采集第二台相机的条件 |

**预计收益**：把后台写盘级别改为 level=1 后，写盘不再是瓶颈，节拍由 ~7.0 s/样本降到约
2–3 s/样本（估算区间，依据是 5.37 s 段减少约 4 s）；178 探针预计从 21 min 降到 **8–11 min 量级**。
这是基于离线单负载计时的估算，未重新实验验证，不作为已实现的性能提升声明。

## 4. 建议改动（未实施，待共享工作树空出后由本 lane 应用）

`_write_dataset_npz` 内把 `np.savez_compressed(stream, allow_pickle=True, **payload)` 替换为
`zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED, compresslevel=1)` 并逐键
`np.lib.format.write_array`。已离线验证：6 个键全在、`zf.testzip()` 为 None、
`np.load(allow_pickle=True)` 读出的数组与默认压缩文件逐元素相等。

未改动原因：`capture.py` 当前被另一会话修改（1920² 面板映射，diff 66 行）；在共享工作树中并行写同一文件会造成覆盖。
应用改动前需确认该会话已落地，并补一条写盘级别回归测试。

## 5. 结果分析（与物理预测模型重拟合状态）

见 `../../docs/dev/train_split_forward_model_refit_20261203.md`：冻结帧稳定判据的结论不变；
物理预测 `refit_transfer_forward.py` 缺少合法 `frozen_parameters.json` 基座，无法用于本 lane；
已改用 train 划分重建经验响应矩阵 `R`，结果见该文档。
