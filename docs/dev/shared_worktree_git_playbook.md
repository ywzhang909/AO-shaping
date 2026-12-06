# 共享工作树并行会话 Git 规程（playbook）

**适用场景**：多个 OpenCode 会话共用本仓库主工作树（未加隔离 worktree）并行改动时，
暂存、提交、恢复各自车道的改动。历史事故集中在 2026-11-08 → 11-19，共约 10 起，
全部源于下列坑之一。**新会话在暂存/恢复前必读本文件。**

关联：[hardware_discipline.md](hardware_discipline.md)（设备占用）、
[engineering_discipline.md](engineering_discipline.md)、全局 `~/.config/opencode/AGENTS.md` 中的 autocrlf 规则。

---

## 1. 基底原则：一切 hunk 以 HEAD 为基底

`git diff`（不带 `--cached`）比的是 **工作树对索引**，不是对 HEAD。若索引里已暂存
了别的会话/自己早先的块，行号与 hunk 内容都会错位，按行号回放可能把已提交的其它
会话代码一起回滚（事故：`flat_frame`/`shutil` 等行被误删进 blob）。

```powershell
# 正确：一律用 HEAD 基底取 hunk
git diff -U0 HEAD -- <file>
```

### 1.1 恢复路径内容：`git checkout -- <path>` 恢复的是**索引**，不是 HEAD

当你自己的改动（含错误版本）已被 `git add` 暂存，再 `git checkout -- <path>` 得到的
是**索引里的那份**，即把坏版本原样还回来，看似"恢复"实则无效。要从 HEAD 重置
工作树与索引，必须显式指定来源：

```powershell
git checkout HEAD -- <path>     # 工作树 + 索引一起回 HEAD
```

（对应 `restore --source=HEAD --staged --worktree`。）判据：`git diff --quiet HEAD -- <path>`
exit 0 且 `git diff --quiet -- <path>` exit 0 才真干净。

### 1.2 字节级删除字典条目：条目闭合是 `},` 不是 `}`

按行删除 `_PREEXISTING_BROKEN` 这类 `dict[str, dict[str, str]]` 的条目时，若以
`lines[i].strip() == b"}"` 找闭合，会**跳过**条目自己的 `    },`（strip 为 `},`），
一路扫到字典最外层 `}`，把整段尾部连同字典闭合括号一起删掉，留下未闭合的 `{`
（`SyntaxError: '{' was never closed`）。找条目闭合须匹配 `strip() == b"},"`，
并断言该行恰为 4 空格缩进（内层 tuple 闭合是 8 空格、strip 为 `),`）。删除后必须
`ast.parse` 自检。

## 2. hunk 拆分与 blob 重建（cacheinfo 法）

把一行改动从混合 diff 里拆出来、单独暂存：

1. 用 `git diff -U0 HEAD -- <file>` 取出只属于本线的 hunk；
2. 重建目标 blob：**HEAD 版本行 + 只属本线的 hunk**；
3. 写 blob 时必须走**字节模式**（见下），然后：

```powershell
git update-index --cacheinfo 100644,<sha>,<path>
```

4. 验证：`git diff <sha> <path>` 之外，`git diff` 工作树对索引的剩余 diff
   应**只含对方会话的改动**。

### ⚠ stdin CRLF 坑（Windows）

`git hash-object -w --stdin` 从 PowerShell 管道收文本时，`\n` 会被写成 `\r\n`，
造成**全文件假 diff**。必须以 **bytes** 传入，不能用文本管道。Python
`subprocess.run([...], input=b"...")` 或写临时二进制文件后
`git hash-object -w <tmpfile>` 均可。

### 2.1 索引里已有他车道暂存块时：临时索引提交

主索引一旦被他车道暂存了文件，`git commit -- <path>` 仍会用**工作树**内容提交本车道路径
（会把同文件里对方的 hunk 一起带走），而 `git update-index --cacheinfo` 只改主索引、不隔离提交。
做法是用独立索引提交，主索引原样不动：

```powershell
$idx = "$env:TEMP\opencode\index_lane"
$env:GIT_INDEX_FILE = $idx
git read-tree HEAD
git update-index --cacheinfo 100644,<blob>,<path>          # 已有条目
git update-index --add --cacheinfo 100644,<blob>,<path>    # 新文件
git commit -F <message-file>
Remove-Item Env:\GIT_INDEX_FILE
```

**提交后必须对齐主索引**，否则 `git status` 会显示本车道修复的**反向** diff（`D ` / `MM`），
别人一次 `git commit` 就会把它回滚：

```powershell
$sha = (git rev-parse "HEAD:<path>").Trim()
git update-index --cacheinfo "100644,$sha,<path>"          # 已跟踪
git update-index --add --cacheinfo "100644,$sha,<path>"    # 本提交新建的文件
```

（2026-11-28 实测：临时索引提交后未对齐，`closed_loop_shaping.py` 显示 `MM` 且缓存 diff 是
删除本车道修复；对齐后只剩他车道的工作树改动。）

## 3. 逐路径 add 不够时：整文件让渡

同文件内两条车道的 hunk 交错（例：位深契约 Lane B 与曝光契约出现在同一批改动里），
按 hunk 拆分风险高于收益。此时**整文件让给持有该文件主责的车道**，本线改动以补丁
形式交对方合入，不抢暂存区。

## 4. 危险操作前的保护快照（`git stash create`）

删除/回滚/大范围 checkout 前先做不触碰工作树的快照：

```powershell
$sha = git stash create "WIP snapshot <purpose>"   # 不修改工作树、不进 stash 栈
git rev-parse $sha:<path>                           # 目标文件的 blob 哈希
```

恢复时用**临时索引 + `git checkout-index`** 写回，并逐文件校验 blob 哈希：

```powershell
git hash-object <path>          # 应等于 git rev-parse <snapshot>:<path>
```

### ⚠ 两个已知坑

- `git checkout-index` 写出的是 **LF 字节**；本仓库 `core.autocrlf=true` 下
  `git status` 会把 ~700 个未改动文件报成 modified。**禁止用
  `git checkout -- .` 修复**（会静默回滚全部真实未提交改动），只允许
  `git checkout -- <specific paths>` 逐路径归一。
- `git stash restore --worktree` **不会创建未跟踪文件**：恢复车道后必须核对
  快照里的 untracked 清单，缺失文件手工补建。
- **gitub/master 合并会自动 stash 且不自动恢复**：合并结束必须显式从 stash
  恢复本线车道，否则改动悬空丢失。

## 5. 提交与推送

- 并行会话下提交**必须逐路径 `git add`**，禁止 `git add -A` / `git add .`
  （会把对方车道一起卷入）。
- `git add` 必须与 `git commit -F <msg> -- <paths>` **在同一轮收口**，不要让本车道
  改动躺在共享索引里过夜：别车道一次 `git commit`（或 `--amend`）就会把它们整批带走。
  提交后立刻核对 `git diff --cached --name-only`，应只剩他车道的条目。
- PowerShell 下 git push 的 refspec 冒号会被解析吞掉；推送本地分支覆盖远端时
  refspec 要整体加引号：`git push origin "refs/heads/x:refs/heads/x"`。
- **含 Markdown 反引号的文本不要走 PowerShell 双引号 here-string**（`@"..."@`）：
  反引号是转义符，`` `report/README.md` `` 会被吃成 `eport/README.md`。写这类文本
  用文件写入工具生成 `.py` 脚本再执行，或改用单引号 here-string（`@'...'@`）。
- 管道读取 loguru 输出（如 `sync_report_provenance.py --check`）时，rich 会按 80 列
  折行，路径被切成两行，`Select-String` 只会看到 `- report/` 半截。先
  `$env:COLUMNS="240"` 再跑，或写文件后按行拼接再判断，别看截断预览下结论。

## 6. 相关已定决策（勿重开）

- gitub 分叉已对齐：推进走**隔离 worktree + cherry-pick**，不在主树 rebase。
- 同父双合并提交的功能分支并入用 **cherry-pick**。
- 合并前先提交/快照本地改动，再动共享分支。

---

**记录**：2026-11-25 由 /reflect 从跨会话记忆收敛（事故时间跨度 11-08 → 11-19）。
新事故请按 [agent_notes 当日记录](../logs/beam-shaping/agent_notes_20261123.md) 约定追加，并同步更新本文件。
