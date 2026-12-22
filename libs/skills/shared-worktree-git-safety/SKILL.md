---
name: shared-worktree-git-safety
version: 0.1.0
description: "Safe git staging/commit/rollback when multiple OpenCode sessions share one repo worktree (no isolated branch): HEAD-based hunks, why 'git checkout -- path' restores the INDEX not HEAD, the temp-index commit + mandatory main-index realign, the dict-close '}, ' byte-delete trap, stash-create snapshots, and the NEVER-git-add-A rule. Use before any git add/checkout/reset/merge/rollback in a repo that has many active worktrees or parallel lanes. Distills ../../../docs/dev/shared_worktree_git_playbook.md (~10 documented incidents, 2026-11-08 to 11-19)."
---

# 共享工作树并行会话 Git 安全

**目的**：多会话共用一个工作树时，暂存/提交/回滚只动自己车道，不把别人的改动卷走或悄悄回滚。

**口径源（不改它，AGENTS.md 引用它）**：[`../../../docs/dev/shared_worktree_git_playbook.md`](../../../docs/dev/shared_worktree_git_playbook.md)
＋ [`AGENTS.md`](../../../AGENTS.md)。本 skill 只给照做顺序，不复制事故全文。

## 0. 三条铁律（违反即事故）
1. **禁 `git add -A` / `git add .`**：会把别车道改动卷入。只逐路径 `git add`。
2. **`git add` 与 `git commit -F <msg> -- <paths>` 同一轮收口**：改动不在共享索引过夜，否则别人一次
   `git commit`/`--amend` 整批带走。提交后立刻 `git diff --cached --name-only`，应只剩他车道条目。
3. **一切 hunk 以 HEAD 为基底**：`git diff`（无 `--cached`）比的是**工作树对索引**不是对 HEAD；
   索引已被别人暂存时行号错位，按行回放会误提交/回滚别人代码。取 hunk 用 `git diff -U0 HEAD -- <file>`。

## 1. 恢复路径：`git checkout -- <path>` 恢复的是**索引**不是 HEAD
自己（含错误版本）已 `git add`，再 `git checkout -- <path>` 会把**坏版本原样还回**（看似恢复实则无效）。
要从 HEAD 重置工作树+索引：`git checkout HEAD -- <path>`。
判据：`git diff --quiet HEAD -- <path>` **且** `git diff --quiet -- <path>` 都 exit 0 才真干净。

## 2. 索引已有他车道暂存块时：临时索引提交 + 必须对齐主索引
```bash
export GIT_INDEX_FILE="$TMP/index_lane"   # Windows 同名 env
git read-tree HEAD
git update-index --add --cacheinfo 100644,<blob>,<path>   # 新文件用 --add
git commit -F <msg-file>
unset GIT_INDEX_FILE
# ⚠ 提交后必须把主索引对齐到 HEAD，否则 git status 显示本车道修复的【反向】diff，别人一次 commit 就回滚：
sha=$(git rev-parse "HEAD:<path>")
git update-index --add --cacheinfo "100644,$sha,<path>"
```
- 重建 blob 走**字节模式**：`git hash-object -w <tmpfile>` 或 Python `input=b"..."`；
  经 shell 管道喂 stdin 会把 `\n` 写成 `\r\n` → 全文件假 diff。
- 同文件两条车道 hunk 交错时**不要按 hunk 拆**，整文件让给主责车道，本线以补丁交对方合入。

## 3. 危险操作前快照 / 已知坑
- 删除/回滚/大范围 checkout 前做不碰工作树的快照：`sha=$(git stash create "WIP")`（不入栈），
  逐文件 `git hash-object <path>` == `git rev-parse <sha>:<path>` 校验。
- `git checkout-index` 写出 **LF 字节**：本仓 `core.autocrlf=true` 下会把 ~700 未改文件报成 modified。
  **禁 `git checkout -- .` 修复**（静默回滚全部真实未提交改动），只逐路径 `git checkout -- <p>` 归一。
- `git stash restore --worktree` **不创建未跟踪文件**：恢复后须核对快照 untracked 清单，缺的手工补。
- **GitHub/master 合并会自动 stash 且不自动恢复**：合并结束显式从 stash 恢复本车道，否则改动悬空丢失。
- 字节删字典条目：闭合是 `},` 不是 `}`；以 `strip()==b"}"` 找闭合会扫到字典最外层把整段尾删空 →
  `SyntaxError`。匹配 `strip()==b"},"` 且断言 4 空格缩进，删后 `ast.parse` 自检。

## 4. 何时不要用
单会话独占工作树（无并行车道）；纯查询类 git 操作（log/diff 只读）。
