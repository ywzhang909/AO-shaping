# 命令与退出码记录

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **运行环境**: 离线
<!-- provenance:end -->

全部命令工作目录为 `D:\Projects\TIFO\AO-shaping`。只列与实验、修改验证和交付直接相关的执行命令；文件阅读、工具检索不计为实验命令。日志副本见 `evidence/`。

## 相位生成

初次运行命令：

```powershell
.\.venv\Scripts\python.exe scripts/slm/target_phase_offzero_plates_20261211.py *> C:/Users/zhangh/AppData/Local/Temp/opencode/offzero_generate.log
```

退出码 1；失败原因 `AttributeError: 'FrozenDefocusParameters' object has no attribute 'origin'`。已将字段纠正为 `origin_xy`，此时未占用硬件。

第一次修正后运行：

```powershell
.\.venv\Scripts\python.exe scripts/slm/target_phase_offzero_plates_20261211.py *> C:/Users/zhangh/AppData/Local/Temp/opencode/offzero_generate_retry.log
```

PowerShell 包装退出码 1，日志实际已生成两种形状相位与完整 manifest，无 Python traceback。日志输出到 stderr 的重定向使本次包装状态不宜作为程序退出码证据，因此另外使用明确传回子进程状态的包装在独立目录复现：

```powershell
.\.venv\Scripts\python.exe -c "import subprocess,sys;from pathlib import Path;p=Path('C:/Users/zhangh/AppData/Local/Temp/opencode/offzero_generate_verified.log');r=subprocess.run([sys.executable,'scripts/slm/target_phase_offzero_plates_20261211.py','--out-dir','data/debug/target_phase_offzero_20261211/reproduction_phases'],stdout=p.open('wb'),stderr=subprocess.STDOUT);print('GENERATION_EXIT',r.returncode);sys.exit(r.returncode)"
```

验证包装退出码 0，关键输出 `GENERATION_EXIT 0`。通过/失败数不适用于连续优化程序；是否成功以程序退出码和输出清单为准。

## 干运行与硬件

硬件前的干运行：

```powershell
.\.venv\Scripts\python.exe -c "import subprocess,sys;from pathlib import Path;p=Path('C:/Users/zhangh/AppData/Local/Temp/opencode/offzero_dryrun.log');r=subprocess.run([sys.executable,'scripts/slm/target_phase_inversion_bench_capture_20261211.py','--dry-run','--out-dir','data/debug/target_phase_offzero_20261211/dry_run'],stdout=p.open('wb'),stderr=subprocess.STDOUT);print('DRY_RUN_EXIT',r.returncode);sys.exit(r.returncode)"
```

退出码 0，关键输出 `DRY_RUN_EXIT 0`。干运行结果均为模拟数据。

实际硬件命令（已经执行，不要为了查看结果再次运行）：

```powershell
.\.venv\Scripts\python.exe -c "import subprocess,sys;from pathlib import Path;p=Path('C:/Users/zhangh/AppData/Local/Temp/opencode/offzero_live.log');r=subprocess.run([sys.executable,'scripts/slm/target_phase_inversion_bench_capture_20261211.py','--out-dir','data/debug/target_phase_offzero_20261211/live','--cam-id','0','--post-acquire-delay-s','210'],stdout=p.open('wb'),stderr=subprocess.STDOUT);print('HARDWARE_EXIT',r.returncode);sys.exit(r.returncode)"
```

退出码 0，关键输出 `HARDWARE_EXIT 0`；两形状联合获胜 0 / 2，数据质量通过后产生的实验负结果。`SLM #1 driveboardID: 22030108`，`Open cam FJB24112232 success. width=2592, height=1944`，`成功关闭SLM #1`。设备释放 JSON 单独记录正常关闭。

元数据字段纠正后的最终干运行：

```powershell
.\.venv\Scripts\python.exe -c "import subprocess,sys;from pathlib import Path;p=Path('C:/Users/zhangh/AppData/Local/Temp/opencode/offzero_dryrun_verified.log');r=subprocess.run([sys.executable,'scripts/slm/target_phase_inversion_bench_capture_20261211.py','--dry-run','--out-dir','data/debug/target_phase_offzero_20261211/dry_run_verified'],stdout=p.open('wb'),stderr=subprocess.STDOUT);print('DRY_RUN_EXIT',r.returncode);sys.exit(r.returncode)"
```

退出码 0，`DRY_RUN_EXIT 0`；没有再次打开设备。

## 原始数据复核

初次复核命令：

```powershell
.\.venv\Scripts\python.exe scripts/slm/target_phase_offzero_audit_20261211.py data/debug/target_phase_offzero_20261211/live
```

程序退出码 1；19 项原始文件清单中 13 通过、6 个尺寸字段失败，18 个指标全部重算一致。修正前清单保留，可重现首次审计失败。

保留原清单后修正元数据并复核：

```powershell
.\.venv\Scripts\python.exe -c "import subprocess,sys;from pathlib import Path;p=Path('C:/Users/zhangh/AppData/Local/Temp/opencode/offzero_audit.log');r=subprocess.run([sys.executable,'scripts/slm/target_phase_offzero_audit_20261211.py','data/debug/target_phase_offzero_20261211/live','--repair-shape-metadata'],stdout=p.open('wb'),stderr=subprocess.STDOUT);print('AUDIT_EXIT',r.returncode);sys.exit(r.returncode)"
```

退出码 0，`AUDIT_EXIT 0`；19 原始文件 ok / 0 bad；18 指标一致 / 0 不一致。修正不写任何原始 `.npy`，逐项修正记录与原清单均留存。

## 定向检查

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ao_shaping/scripts/test_target_phase_offzero_20261211.py -q
```

初次退出码 1：`1 failed, 3 passed in 7.02s`，测试目标过小导致核心腐蚀后仅有一个像素、标准差为零；增大测试目标后退出码 0：`4 passed in 1.09s`。没有运行全套测试。

```powershell
.\.venv\Scripts\python.exe -m ruff check scripts/slm/target_phase_offzero_plates_20261211.py scripts/slm/target_phase_offzero_geometry_20261211.py scripts/slm/target_phase_inversion_bench_capture_20261211.py scripts/slm/target_phase_inversion_20261210_bench_plates.py tests/ao_shaping/scripts/test_target_phase_offzero_20261211.py
```

初次退出码 1：12 个未使用的 E402 noqa；移除后退出码 0：`All checks passed!`。

## 溯源、渲染与提交

```powershell
.\.venv\Scripts\python.exe scripts/sync_report_provenance.py --check
```

基线退出码 0：346 registered reports，headers updated 0，check clean。其他会话的未登记报告只报告为提示，没有修改其内容。

最终溯源、渲染、完整定向检查和提交的命令及退出码见本文件末尾补充记录。

```powershell
.\.venv\Scripts\python.exe scripts/sync_report_provenance.py
.\.venv\Scripts\python.exe scripts/sync_report_provenance.py --check
.\.venv\Scripts\python.exe -m ruff check scripts/slm/target_phase_offzero_plates_20261211.py scripts/slm/target_phase_offzero_geometry_20261211.py scripts/slm/target_phase_offzero_audit_20261211.py scripts/slm/target_phase_inversion_bench_capture_20261211.py scripts/slm/target_phase_inversion_20261210_bench_plates.py tests/ao_shaping/scripts/test_target_phase_offzero_20261211.py scripts/_common/provenance.py
.\.venv\Scripts\python.exe -m pytest tests/ao_shaping/scripts/test_target_phase_offzero_20261211.py -q
```

四条命令退出码均为 0。同步：347 registered reports，headers updated 1；检查：headers updated 0、check clean；ruff：All checks passed!；pytest：4 passed in 2.36s。命令附录与另一会话的报告未登记，仅警告，不修改其内容。

```powershell
graphify update .
.\.venv\Scripts\python.exe scripts/report/render_report_artifact.py report/shape_trials/target_phase_offzero_20261211/README.md
```

图谱更新仅更新本地忽略的派生产物，不纳入提交。报告页面仅呈现证据，不重算指标。发布使用 `magpie-artifacts.publish_artifact`，不生成公共分享链接。

仅本任务提交采用隔离的临时 Git 索引和临时 Git 工作目录；两个共享文件从 HEAD 加入本任务新增条目后提交，实际主工作树和其他会话修改保持原样。提交命令形态严格为 `git commit -F <message-file> --only -- <本任务路径...>`；没有提交 `.gitignore`，没有执行 push。

```powershell
.\.venv\Scripts\python.exe C:/Users/zhangh/AppData/Local/Temp/opencode/commit_offzero_lane.py
```

此脚本输出完整的 `COMMIT_COMMAND`、`COMMIT_ID` 和提交文件数；最终提交号由交付消息提供。临时目录仅用于 Git 投影，没有移动本会话工作目录。
