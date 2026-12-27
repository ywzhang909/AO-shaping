---
类型: 过程日志
领域: device-calibration
日期: 2026-12-25
状态: 已完成（纯脚本修复与离线验证；未占用设备；身份口径待裁定，光瞳几何未标定）
---

# 离轴stage0标定脚本位深与零级定位修复

## 范围与边界

本记录覆盖对`scripts/slm/offaxis_stage0_calib_20261225.py`的纯脚本修复与离线dry-run验证，**未打开设备、未取`DeviceLock`、未触碰激光**。修复前该脚本于2026-12-25 11:52:58 CST执行过一次stage0采集（`data/debug/offaxis_size_20261225/stage0_20261225T115258Z/`），设备已正常释放（`lock_released=true`、`lock_free_after=true`、SLM `close_return=0`）。本记录不改动任何冻结判据、不改写历史报告、不并入新器件车道；**该批stage0数据不可用于后续整形采集**（原因见下）。

## 本轮核验推翻的两条既往判断

此前依据该批stage0数据得出"光强量级已变一个数量级以上、跨会话绝对计数对比不成立"与"零级位置已移动10–12 px"两条判断，经核验**均不成立**，根因在脚本位深与曝光设置：

- **位深**：脚本`open_camera_for_probe`调`create_camera`时未传`bit_depth`，大恒驱动缺省为8 bit（`src/ao_shaping/drivers/ccd/daheng/driver.py`中`CCDParams.bit_depth`默认8），落`MONO8`。落盘帧`ladder_*.npy`与`zero_phase_*.npy`经`np.load`核实dtype全部为`uint8`，峰值上限255。历史对照一律12 bit（12-23瞳孔细扫`bit_depth: 12`、12-24新器件标定`bit_depth=12`、冻结判据`FULL_SCALE=4095`）。因此12-23"0.061 ms峰值2050/1975"与本轮"0.02 ms峰值66"是**8 bit与12 bit两种满量程**，不构成量级漂移证据。
- **零级定位帧饱和**：`zero_phase_*.npy`三帧峰值均为255（满量程），即零级定位全程在饱和帧上完成；削顶帧质心被拉平，`measure_spot`给出的(1373.0, 920.0)与历史(1383, 932)的差异不能作为光路漂移证据。

## 修复的五处缺陷

| 缺陷 | 位置 | 修复 |
|---|---|---|
| 未传位深（根因） | `open_camera_for_probe` | 显式请求`bit_depth=12`并回读设备真值，回读不符即记错、不静默回落；新增`CAMERA_BIT_DEPTH = 12`与`--bit-depth`参数，`record["camera"]`记录`bit_depth`与`full_scale` |
| 零级定位帧写死`1.0 ms`（阶梯最高档，必饱和） | 零级定位段 | 新增`capture_zero_order_frame`：升序扫候选曝光取首个未饱和帧（优先落在建议窗内），全部饱和即抛错、零级坐标不产出；`zero_order`新增`exposure_ms`与`unsaturated`字段；帧数不足时`reproducible=False`并记错，不再用残缺帧算std |
| 键名不一致致`KeyError` | 通过条件段 | `analysis["zero_saturation"]`改为`analysis["zero_saturated"]`（`analyse_ladder`返回键），消除未捕获异常与`all_pass=null` |
| 取锁失败路径签名不符必崩 | 取锁失败分支 | 原以3参调用8参`_write_outputs`（`args`被当成`out`），改为`_write_outputs(args, out, record, config, lock)` |
| dry-run与execute schema不一致 | `_dry_run` | `camera`补`bit_depth`/`full_scale`，`zero_order`补新字段，合成`peak_raw`改用位深推算满量程（原写死4095） |

## 离线验证

均未触碰设备：

- `py_compile`退出码0。
- `--dry-run --out data/debug/offaxis_size_20261225/selftest3`退出码0；`pass_conditions.all_pass=true`，`camera.bit_depth=12`、`camera.full_scale=4095.0`，`ladder_analysis.zero_saturated=true`，`zero_order.exposure_ms=[0.02, 0.02, 0.02]`。

## 时间线

- 11:52:58 CST 修复前stage0采集执行（占用SLM #1与大恒CCD；零级定位、ROI候选选址、11档曝光阶梯），脚本因`KeyError: 'zero_saturation'`退出，设备正常释放。
- 本轮：只读核验仓库与已落盘数据，定位位深与曝光根因；完成上述五处修复与离线dry-run验证。全程未占用设备。

## 未解决问题与移交

1. **身份口径待用户裁定**（阻塞光瞳几何标定）：台上SLM为旧件`22030108`/2π灰度993/驱动板温度37.0/48.8 ℃；而12-24决策卡`slm-identity-20261224`（`data/debug/identity_baseline_20261224/record.json`）已裁定新基准为`22030090`/951，并规定后续新器件采集必须用951编码、旧标度993不得用于新器件数据；12-24探测报告确认台架当前挂旧件。stage0脚本身份门读的是`src/ao_shaping/drivers/AGENTS.md`注册值，故对旧件放行。按旧件993标定须显式写明与该身份基线的替代关系，或等新器件上台再按12-24预注册执行。
2. **光瞳几何标定无可直接复用的冻结方案**：#267的v5预注册（`report/beam-shaping/logs/plans/issue267_pupil_centre_knife_recheck_v5_prereg_20261219.md`）仍为草案、未冻结未放行，§7开放项待裁定且须先过合成可达性门S0；v6（`report/beam-shaping/logs/plans/issue267_pupil_centre_knife_recheck_v6_offline_design_20261221.md`）仅完成离线筛查且三项一致性未过；12-24新器件采集脚本`collect_new_slm_recalib_20261224.py`硬绑新器件身份与951。
3. **零级候选曝光口径待确认**：候选取自`EXPOSURE_LADDER_MS`全档（0.02–1.0 ms）；若12 bit下最低档仍偏暗，脚本退回首档未饱和帧而非报错，该行为是否符合口径需确认。真实工作点只有上机才能确定。
4. **本批stage0数据不可用于后续整形采集**：8 bit、零级帧饱和，须以修复后脚本按12 bit、未饱和零级重采后，方可判定零级是否真的移动。

## 结论与移交

本记录为过程记录，不承重实验结论。已修脚本需上机重采stage0（12 bit、未饱和零级）后方可判定零级位置是否移动；光瞳几何标定须先由用户裁定身份口径并确定方案。结论的唯一事实源是同域正式报告与`docs/`手册。
