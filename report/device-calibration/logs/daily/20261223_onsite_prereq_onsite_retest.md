---
类型: 过程日志
领域: device-calibration
日期: 2026-12-23
状态: 当日重标定与新掩膜复测（仅CCD/SLM，不占DM，不跑冻结三指标整形扫描）
---

# 2026-12-23判据1重标定与判据3/4复测过程记录

## 光路构型与新事实

用户确认今日已大幅度调整光路，闭环可微优化任务另行授权重新扫描。12-16/12-21归档属调整前构型，12-23实测属调整后构型，二者差异不再按同一光路下的「跨会话漂移」解释；判据1按「重新标定光瞳几何」执行，在当前构型下建立双轴+重复+跨会话基准，并明确与旧归档的替代关系。冻结判据文本与冻结资产均未改写。

设备身份：SLM #1 `22030108` @1064nm、2π灰度993；Daheng MER2-507-23GM NIR `FJB24112232`、12bit/4095、2592×1944、曝光下限0.020ms；操作员`zhangh`。全部采集曝光0.025ms（0.03ms曾2px饱和），零饱和，单次`DeviceLock.default("bench")`，退出确认`lock_free=true`、无`bench.lock`。

## 一、判据1重标定首次实采（knife_recal1）

命令：`& .venv/Scripts/python.exe scripts/slm/onsite_retest_20261223.py --skip c3 --skip c4 --out data/debug/onsite_retest_20261223_knife_recal1`，EXIT=0，`status=complete`，`criterion1_go=false`，`criterion1_baseline_met=false`，`lock_free=true`，零饱和，零级中心`(1372,927)`。

- x：中心895.40px、半宽168.71px，4次重复半宽130.96/209.82/165.90/168.14，`repeatability_ok=false`；相对当日晨间基线213.23px差20.88%，相对12-16差54.77%，相对12-21差3.39%。
- y：中心635.60px、半宽180.98px，4次重复半宽186.30/180.92/180.38/176.31，`repeatability_ok=true`；相对当日晨间基线220.24px差17.83%，相对12-16差42.83%，相对12-21差8.94%。
- 相对晨间（08:56Z）同0.025ms平场，零级中心由`(1353,1102)`变为`(1372,927)`（y−175px），峰值由约2047~2376降至1367~1489（约−40%）；亮度下降原因保持未定，不归因于零级耦合重分布。

## 二、完整复测第一次尝试（full1：判据3曝光扫描失败）

命令：`& .venv/Scripts/python.exe scripts/slm/onsite_retest_20261223.py --candidate-root data/debug/onsite_prereq_20261223_mask_redesign_v1 --out data/debug/onsite_retest_20261223_full1`，EXIT=1，`lock_free=true`，无`bench.lock`，零饱和。

- 本次刀口几何（判据1段）：x中心883.26px、半宽176.78px，y中心635.63px、半宽180.24px，双轴`repeatability_ok=true`；x半宽相对12-21归档174.63px差1.23%、y相对166.13px差8.50%，均入10%；相对当日晨间基线差17.09%/18.16%，`criterion1_baseline_met=false`，`criterion1_go=true`（旧归档口径成立，与新光路新基准的替代关系并列标注）。
- 判据3曝光扫描0.15~2.00ms共8档全部零饱和（总峰最高2212），但扣零级后的`target_peak`仅47~230，`bbox`铺满面板（2.00ms为x418~2335、y335~1882），远低于脚本`TARGET_WINDOW_PEAK_MIN=2000`，触发`RuntimeError:曝光扫描未能选出无饱和且峰值入窗的目标曝光档`，判据3/4未执行。
- 对照晨间同口径扫描（`data/debug/onsite_prereq_20261223_criterion3`）：2.00ms时`target_peak`也仅249、总峰1623、零饱和；晨间判据3脚本按「最高无饱和档」选2.00ms。故本次失败系合并脚本缺少该回退分支，非新光学突发异常；按晨间协议补入「无入窗档时取最高无饱和可判读档」回退后重跑，保留峰值入窗优先逻辑。

## 三、新候选掩膜与新/旧口径并列

新候选目录`data/debug/onsite_prereq_20261223_mask_redesign_v1`保存只读评估掩膜与冻结PINN六盘gray993字节副本（SHA见`targets/manifest.json`、`comparison_plan.json`），六盘相位未做第二套编码；新掩膜最小笔画主判据为扫掠圆盘直径140px(dt)/120px(star)（骨架2×EDT p01=122.8/8.2px、p05=123.7/22.4px）；旧口径2×EDT p05为8.0/6.32px，因600px外框内边界像素EDT→0存在几何上限，如实并列、不改名冒充旧p05，不翻案。

## 四、判据状态与判据4门控说明

判据2沿用既有GO，不重测。判据1按新光路重标定口径：knife_recal1重复性与新基准均未通过（NO-GO）；full1双轴重复性通过且旧12-21归档10%内成立，但相对当日晨间新基准差17.09%/18.16%，新旧构型差异不按漂移翻案。判据4需本次运行刀口几何建立新基准后方可判定，冻结判据与扣台基/扣零级诊断口径并列标注，扣减口径不构成翻案。

full2重跑结果见下节（待补录）。
