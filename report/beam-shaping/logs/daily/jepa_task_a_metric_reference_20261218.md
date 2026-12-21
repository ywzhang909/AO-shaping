# 任务 A 主指标 `shape_sum_delta` 的方向依据

**状态**：冻结口径的补充说明（2026-12-18）。本文件只解释指标方向，不修改
协议判据、预算、臂的实现或任何产物。

## 1. 定义

`shape_sum_delta = shape_sum − target_shape_sum`，其中

- `shape_sum = pib_term + uniformity`，`pib_term` 为 ROI 内能量占比（越高越好），
  `uniformity = 1 − u / (1 + u)`（`u` 为 ROI 内强度变异，越高越均匀）；
- `target_shape_sum` 是**理想二值目标掩膜**自身的同口径取值。

三项均由 `ml.zernike.metrics.roi_shape_terms(...)` 原生返回，不自造口径；
协议 §3.3 已把该量定为主指标。

## 2. 为什么该量恒不为正

1. `target_shape_sum` 来自理想二值掩膜：ROI 内强度均匀（`u = 0`，`uniformity = 1`），
   ROI 内能量占比按构造为满值。对它而言，`shape_sum` 取到该口径下的上界。
2. 实测整形结果（平场、GS 多迭代、teacher、学习臂）的 `pib_term` 与 `uniformity`
   都低于该上界：光不能以任意形状无损搬动，窗口外的光无法全部收进 ROI，
   ROI 内的强度分布也无法做到严格均匀。
3. 因此对一切实际结果都有 `shape_sum ≤ target_shape_sum`，即
   `shape_sum_delta ≤ 0`，等号仅在理想情形成立。

协议 §3.3 的实测值可直接印证：36 个 test 场景均值里 flat 的 `pib_term` 0.9893 /
`uniformity` 0.3042、teacher 300 迭代 0.8822 / 0.5968、目标自身 1.6061，没有
一项超过目标自身的 `shape_sum`。

## 3. 为什么方向是 higher

记 `d = shape_sum_delta ≤ 0`。d 越接近 0，`shape_sum` 越接近理想上界，整形
质量越好。对任意两个结果 `d₁ > d₂`（即 `d₂` 更负），有 `shape_sum₁ > shape_sum₂`，
前者更接近目标。故「越接近 0 越好」在数学上等价于「越大越好」，方向记为
`higher`。

反过来若记作 `lower`，则会把「更负」当成「更好」，也就是把离目标更远的
结果判为更优，单侧置换检验的符号整体反向，p 值与小提琴/箱线图的比较都会
指向错误的一侧。

## 4. 与配对检验的相容性

配对检验在同一场景内部做差。同一场景的 `target_shape_sum` 是常数，因此

```
Δshape_sum_delta = shape_sum_delta(臂) − shape_sum_delta(平场)
                  = shape_sum(臂) − shape_sum(平场)
```

两种口径的差值完全相同，说明该指标的配对差等价于 `shape_sum` 本身的差；
换向只影响「差值为正判为优」还是「差值为负判为优」的判断，不影响任何
数值本身。

## 5. 边界

- 该量恒不为正只说明它相对理想上界单调，不构成「绝对增益门槛」；
  结论仍按排序与配对显著性给出，不设绝对阈值。
- 零级扣除等诊断口径不得用于推翻本指标（协议 §3.3 已冻结此约束）。
