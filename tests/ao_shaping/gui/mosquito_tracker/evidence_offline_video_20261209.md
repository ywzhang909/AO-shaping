# 真实 AVI 离线对照证据

日期：2026-12-09。只读源素材 `D:\Projects\laser-mosquito-kill\datasets\mosquito\_2026-12-01_18_23_43_476.avi`，未复制、未改写。1280×1024、60 fps、719410 帧。背景窗口 `[716176,716536)`，检测窗口 `[716536,716852)`。

## 命令与结果

实际 PowerShell 命令（终端退出标记周围误带的反斜杠不影响 Python 退出码）：

```powershell
$log='tests\ao_shaping\gui\mosquito_tracker\offline_video_20261209.log'; & '.\\.venv\\Scripts\\python.exe' -u 'tests\ao_shaping\gui\mosquito_tracker\offline_video_compare_20261209.py' 2>&1 | Tee-Object -FilePath $log | Select-String -NotMatch 'DEBUG|INFO|WARNING'; Write-Host \"OFFLINE_EXIT=$LASTEXITCODE\"
```

退出码：0。六项指标通过 6/6，失败 0；316 帧检测层不一致 0。完整输出见同目录 `offline_video_20261209.log`。

```text
[decode] bg=360 detection=316 elapsed=109.8s
[auth] 轨迹数=4 观测=271 曝光无效帧=0
[ao]   检测层对照 316 帧，不一致 0
[VERDICT] 权威复现：页面 6 项指标逐项一致
[VERDICT] 检测层：316 帧连通域/质心/分数与权威逐项一致
[VERDICT] 本仓库：页面 6 项指标逐项一致（确认已写入 seed+current）
[VERDICT] PASS elapsed=125.3s
\OFFLINE_EXIT=0\
```

## 指标与口径

| 指标 | 页面 | 权威复现 | 本仓库 |
| --- | ---: | ---: | ---: |
| 观测数 | 260 | 260 | 260 |
| 跨度 / px | 97.96 | 97.96 | 97.96 |
| 平均速度 / px/s | 21.93 | 21.93 | 21.93 |
| 峰值 score | 0.8311 | 0.8311 | 0.8311 |
| 缺测段数 | 2 | 2 | 2 |
| 缺测帧数 | 9 | 9 | 9 |

最长轨迹编号 1，绝对帧 `716566–716834`，首点 `(110.52,141.875)`，末点 `(179.187,72.009)`。跨度为首末点直线距离 `97.96129258538804 px`；平均速度为跨度除以时间跨度 `21.931632668370455 px/s`，不是路径速度。路径长度 `119.21692941455522 px`，路径速度 `26.69035733161684 px/s`；最大缺口 8 帧。

## seed 修正与当帧显示

早期实现只发 current，曾产生 259 条观测。现已按权威 `detection.py:797–813` 改为确认时补发 seed + current，seed 保持其原始绝对帧号。`FrameAnalysis.confirmed` 用于导出计数；`current_confirmations` 只含 `frame_index == analysis.frame_index` 的观测，界面叠加与当前目标/Δ 使用这一口径。历史 259 结果已被本次 260 结果取代。

检测回归 `test_confirmation_counts_seed_but_render_filter_excludes_it` 同时锁定两项行为。修正后聚焦测试命令及输出：

```powershell
$env:AO_ALLOW_HOST_PYTEST='1'; & '.\.venv\Scripts\python.exe' -m pytest --confcutdir=tests\ao_shaping\gui\mosquito_tracker tests\ao_shaping\gui\mosquito_tracker -q --import-mode=importlib 2>&1 | Select-Object -Last 20; Write-Host "FOCUSED_PYTEST_EXIT=$LASTEXITCODE"
```

```text
43 passed in 11.61s
FOCUSED_PYTEST_EXIT=0
```

上面是录像功能接入前的测试结果；最终录像验证见 `evidence.md` 最新一节。本次离线对照未占用相机、SLM 或激光。
