# 旋转后光瞳中心刀口复测 v3 曝光策略修订与重新冻结准备（2026-12-16）

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/hwverify_pupil_knife_v3_device_ready_20261215.py`](../../../scripts/slm/hwverify_pupil_knife_v3_device_ready_20261215.py)
> **复现命令**: `.venv\Scripts\python.exe scripts/slm/hwverify_pupil_knife_v3_device_ready_20261215.py --dry-run --pre-tune-exposure --out data/capture/pupil_knife_v3_20261216_retry`
> **数据/关联脚本**: [`scripts/slm/hwverify_pupil_knife_v3_20261215.py`](../../../scripts/slm/hwverify_pupil_knife_v3_20261215.py)
> **数据/关联脚本**: [`tests/ao_shaping/scripts/test_hwverify_pupil_knife_v3_device_ready_20261215.py`](../../../tests/ao_shaping/scripts/test_hwverify_pupil_knife_v3_device_ready_20261215.py)
> **数据/关联脚本**: [`scripts/sync_report_provenance.py`](../../../scripts/sync_report_provenance.py)
> **运行环境**: 离线；仅运行包装脚本的dry-run/verify、pytest、py_compile与ruff，未占用SLM/CCD/激光
> **说明**: 旋转后光瞳中心刀口复测v3曝光策略修订与重新冻结准备：新增2026-12-16附文件，扫描前以平场与X/Y首点参考帧预调共同不饱和曝光，扫描期锁曝光且禁止retake，首帧饱和即硬停；G5窗口/曝光/帧数不放宽，G1–G6与V1–V8不变；离线验证通过后仍需用户再次人工放行设备。
<!-- provenance:end -->

**状态**：离线修订与验证已完成；**设备未开、未重跑、未占台架**，等待用户再次人工放行。
**依据**：用户对首次采集失败裁定选择「先调曝光再锁曝光」；新增冻结附文件 [`pupil_centre_knife_recheck_exposure_lock_addendum_v3_20261216.md`](../../beam-shaping/logs/plans/pupil_centre_knife_recheck_exposure_lock_addendum_v3_20261216.md)。
**前次失败记录**：[`pupil_knife_v3_capture_20261216/README.md`](../pupil_knife_v3_capture_20261216/README.md)。

---

## 1. 摘要

本次工作只做离线修订：新增 v3 曝光/重取冻结附文件，修改设备就绪包装脚本，新增显式 `--pre-tune-exposure` 路径并补齐单测。新路径在扫描帧之前用平场与 X/Y 两轴首点半平面斜坡相位调到共同不饱和曝光，随后全程锁定曝光；扫描期不再调用会改变曝光的重取逻辑，任何帧饱和立即硬停。G5 的窗口、曝光、帧数三项冻结值不放宽，G1–G6 与 V1–V8 的名称、顺序、阈值和判定字符串保持不变。

所有验证均为离线：定向 pytest `20 passed`，`py_compile` 与 `ruff` 均为退出码 `0`，`--dry-run` 与 `--verify` 均为退出码 `0`。验证后确认采集目录 `data/capture/pupil_knife_v3_20261216_retry` 不存在、台架锁不存在；没有打开 SLM、CCD 或激光，没有执行 `--device`，没有 commit、push 或 git add。

## 2. 冻结边界与失败裁定

首次采集在平场相位把曝光调为 `0.068 ms`（峰值 `3585 counts`、饱和像素 `0`）后，X 轴首帧因饱和触发重取，把曝光改为 `0.032 ms`；包装脚本按原冻结 G5 中止，退出码 `2`。该次没有扫描帧、没有 `pupil_knife_v3_device_result.json`，G1–G6/V1–V8 全部未判定，不产生中心或半径结论。

| 项目 | 处理 |
|---|---|
| 已冻结 v3 预注册 | 不修改，SHA256 `4d67c2a48c2be9ef18756308a4c019cf79921e2e07cfa0d731c91417f0d14d63` |
| 已冻结 v2 预注册与 V1–V8 | 不修改，V2 原文 SHA256 `efb8157cd19e6b8c82fa4ebf44611d81080d6eb6b1821f0a22a2ad575053cbff` |
| 冻结 v3 判据脚本 | 不修改，SHA256 `4377e026de01805921378aea55b169c36d7bb77800264d13a04c17e30b82f497` |
| 首次失败采集目录 | 只读保留，不覆盖、不补采、不据此补判 |
| G5 两轴条件 | 同窗口、同曝光、同帧数保持原值，不放宽 |
| G1–G6 / V1–V8 | 名称、顺序、阈值与 `DESIGN_GATE_FAILED_V3`、`OFFLINE_CONSISTENT_V3`、`UNCONVERGED_V3` 均不变 |

新增附文件 SHA256 为 `32389017228ce722012352e9eedc39a9f11001b6ae7510efbfe6e5c167a2a110`；附文件正文首屏绑定 issue #267，并明确 #268 当前占用设备，仅作排期说明。

## 3. 新规则与旧路径

| 环节 | 原冻结路径 | 新附文件路径 |
|---|---|---|
| 曝光调整时机 | 仅用平场相位调到目标峰值区间 | 扫描帧前用平场与 X/Y 首点参考帧调到共同不饱和曝光，最多 12 轮 |
| 扫描期曝光 | 每帧可因饱和触发重取并降曝光，暴露漂移风险 | 曝光值锁定，软件不再设置曝光 |
| 饱和处理 | 重取最多 3 次；曝光变化即按 G5 中止 | 单帧只读一次；饱和立即硬停，禁止降曝光续采 |
| 启用方式 | 默认 `--device` | 显式追加 `--pre-tune-exposure`，且冻结附文件必须存在 |
| 判定 | G1–G6 后 V1–V8 | 完全一致，不放宽 |

默认 `--device` 仍保留原平场调曝光与重取路径，便于复现历史命令；本次重跑命令必须带 `--pre-tune-exposure`。若附文件缺失，新路径直接拒绝运行。

代码侧主要变化位于 [`hwverify_pupil_knife_v3_device_ready_20261215.py`](../../../scripts/slm/hwverify_pupil_knife_v3_device_ready_20261215.py)：新增三类参考相位、共同曝光预调函数、锁曝光单帧采集函数；两轴倾斜参考帧与扫描帧在新路径下均走锁曝光分支；冻结 `config.json` 记录 `pre_tune_reference_frames=true`、`scan_exposure_locked=true`、`scan_retake_policy=forbidden_single_read_hard_stop_on_saturation` 且 `retake_helper=null`。

## 4. 离线验证记录

| 验证项 | 命令 | 结果 |
|---|---|---|
| 语法编译 | `.venv\Scripts\python.exe -m py_compile scripts\slm\hwverify_pupil_knife_v3_device_ready_20261215.py tests\ao_shaping\scripts\test_hwverify_pupil_knife_v3_device_ready_20261215.py` | 退出码 `0` |
| 静态检查 | `.venv\Scripts\python.exe -m ruff check scripts/slm/hwverify_pupil_knife_v3_device_ready_20261215.py tests/ao_shaping/scripts/test_hwverify_pupil_knife_v3_device_ready_20261215.py` | `All checks passed!`，退出码 `0` |
| 定向单测 | `.venv\Scripts\python.exe -m pytest tests/ao_shaping/scripts/test_hwverify_pupil_knife_v3_device_ready_20261215.py -q` | `20 passed in 48.52s`，退出码 `0` |
| 离线预演 | `.venv\Scripts\python.exe scripts\slm\hwverify_pupil_knife_v3_device_ready_20261215.py --dry-run --pre-tune-exposure --out data/capture/pupil_knife_v3_20261216_retry --dry-run-out data/debug/target_phase_next_capture_20261215/knife_v3_device_ready_dryrun_retry_20261216.json` | 退出码 `0`；`device_touched=false`、`device_imports_loaded=false` |
| 离线核对 | `.venv\Scripts\python.exe scripts\slm\hwverify_pupil_knife_v3_device_ready_20261215.py --verify --verify-no-cli --verify-out data/debug/target_phase_next_capture_20261215/knife_v3_verify_retry_20261216.md` | 退出码 `0`；`VERIFY_OK_WITH_DOCUMENTED_DEVIATIONS` |
| 附文件登记 | `.venv\Scripts\python.exe -c "import json; json.load(open(r'../../../../../../docs/dev/plans/issue_manifest.json', encoding='utf-8'))"` | `issue_manifest_json=OK`，退出码 `0` |
| 溯源同步 | `.venv\Scripts\python.exe scripts\sync_report_provenance.py` | `headers updated: 1`，退出码 `0` |
| 溯源校验 | `.venv\Scripts\python.exe scripts\sync_report_provenance.py --check` | `headers updated: 0`、`check: clean`，退出码 `0` |
| 溯源测试 | `.venv\Scripts\python.exe -m pytest tests/ao_shaping/scripts/test_report_provenance.py -q` | `21 failed, 1477 passed`，退出码 `1`；失败项均为既有未登记报告与其他路径，本报告条目不在失败列表 |

单测新增覆盖：三类参考帧共同预调、预调轮次与曝光回退、锁曝光帧单次读取、饱和硬停且不设置曝光、附文件路径不调用旧重取助手、dry-run 不加载设备依赖、默认旧路径行为不变。预演产物见 [`knife_v3_device_ready_dryrun_retry_20261216.json`](../../../data/debug/target_phase_next_capture_20261215/knife_v3_device_ready_dryrun_retry_20261216.json)，核对产物见 [`knife_v3_verify_retry_20261216.md`](../../../data/debug/target_phase_next_capture_20261215/knife_v3_verify_retry_20261216.md)。

验证后只读确认：`data/capture/pupil_knife_v3_20261216_retry` 不存在；`C:\Users\zhangh\AppData\Local\Temp\ao_shaping\device_mutex\bench.lock` 不存在。

## 5. 新命令、新目录与再次放行条件

待用户再次人工放行后，唯一允许的采集命令为：

```powershell
.venv\Scripts\python.exe scripts\slm\hwverify_pupil_knife_v3_device_ready_20261215.py --device --pre-tune-exposure --out data/capture/pupil_knife_v3_20261216_retry --exposure-ms 0.1 --wait-until-idle 900 --post-acquire-delay-s 210
```

新输出目录固定为 `data/capture/pupil_knife_v3_20261216_retry`，必须为新目录或空目录；不得写入首次失败目录或 r1 目录。执行前仍须逐项满足：

1. `#268` 零级抑制配对采集已释放设备，台架锁空闲或 `wait_until_idle 900 s` 能等到空闲。
2. 用户再次明确人工释放并放行 SLM #1、Daheng CCD 与激光；本阶段完成不等于授权开设备。
3. 采前模式感知只读门禁与 Windows 设备枚举重新通过；`video_mode=0` 下 `ReadDS=1` 不单独判失败。
4. 锁定曝光下任一参考帧或扫描帧饱和、曝光漂移、帧数或窗口漂移、设备未释放，均立即硬停；不降曝光续采、不 retake 补帧、不混用不同曝光的帧。

## 6. 产物清单

- 新增附文件：`../../../../../../../../beam-shaping/logs/plans/pupil_centre_knife_recheck_exposure_lock_addendum_v3_20261216.md`。
- 修改包装脚本：`scripts/slm/hwverify_pupil_knife_v3_device_ready_20261215.py`（SHA256 `fdb66445c02e52c4ee487214ced0c9ec2d85901d9212c60b59ca8f26a3b15259`）。
- 修改单测：`tests/ao_shaping/scripts/test_hwverify_pupil_knife_v3_device_ready_20261215.py`（SHA256 `5eac4d3a67ca3131f906a57d071bbb0fa31ee301b9d5e08aadbbcd6352135965`）。
- 新增本报告：`report/shape_trials/pupil_knife_v3_exposure_lock_revision_20261216/README.md`。
- 新增离线预演/核对产物：`data/debug/target_phase_next_capture_20261215/knife_v3_device_ready_dryrun_retry_20261216.json`、`data/debug/target_phase_next_capture_20261215/knife_v3_verify_retry_20261216.md`。
- 登记与索引：`../../../../../../docs/dev/plans/issue_manifest.json`、`scripts/_common/provenance.py`、`report/README.md`（由同步脚本更新）。

## 7. 下一步

本阶段到此为止：不执行 `--device`，不占用设备，不修改冻结的 v3/v2 原文，不提交或推送。用户放行且 `#268` 释放设备后，按第 5 节命令重跑；若再次因饱和或曝光漂移中止，保留新目录证据，按附文件硬停纪律提交 needs decision，不自动放宽门禁。
