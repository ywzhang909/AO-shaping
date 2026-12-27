# 在线稿回写与恢复

适用于已发布、正在被别人同时查看的在线 Slides（`lark-cli slides`，语法细节回指内置 `ppt` 技能）。

## 1. 只有一条稳路径

```powershell
Set-Location -LiteralPath "<工作目录>";      # lark-cli 只吃 CWD 相对路径
lark-cli slides +xml-get --presentation <ID> -o "vNN_raw.xml"          # 先存快照（--raw 不能与 -o 同用）
lark-cli slides +add-slide --presentation <ID> --slide "@./page.xml" --before-slide-id <旧页ID>
lark-cli slides +xml-get --presentation <ID> -o "vNN+1_raw.xml"        # 回读，确认新页落位、无重复
lark-cli slides +delete-slide --presentation <ID> --slide-id <旧页ID>
lark-cli slides +screenshot --presentation <ID> --slide-number "13,14" --output-dir "./shots"
```

改标题、改段落、改版式一律「加新页 → 删旧页」。旧页原文先用脚本 `dump_page` 取回（含讲稿），
新页 XML 不写持久 `id`。

## 2. 踩过的坑（都真发生过）

| 现象 | 原因 | 处置 |
|---|---|---|
| 眉标、页码出现两遍 | `+update-slide`／`+replace-slide` 是**合并语义**，新文本追加进旧块 | 只能靠新页替换；已污染就走 history 回滚 |
| 页面多出一份相同副本 | `+add-slide` 被 lint 拒绝（如 4000153）时页面**往往已落库** | 回读按「眉标 + 标题」签名定位，删掉多余副本 |
| 删页报 3350001 | 增删后既有页 `slide_id` 被重排，旧 ID 失效 | 每次操作后回读取当前 ID 再删 |
| 全稿重编号后页码错乱 | 一次性改 18 页页码，服务端把眉标与页码合成双份 | 用附录页承载新增内容，不动正文编号 |
| 删页被拒且反复失败 | 幽灵页 | 记下 ID 忽略，不再尝试 |

## 3. 快照与复核

- 每轮动稿保存 `vNN_raw.xml`，用 `scripts/page_audit.py` 体检：页数、眉标/页码、重复文本、越界块、图片清单。
- 判断改稿成功看三件事：页数符合预期、每条新措辞恰好 1 次、旧措辞 0 次。

## 4. PowerShell 约束

- 无 heredoc；多行 XML 一律写成 `.xml` 文件再用 `@` 传入，`@` 后路径要加引号。
- `> err.json 2> err.json` 同文件重定向会报「being used by another process」，分开写文件。
- `python -c` 带中文引号易被折断：复杂逻辑写 `.py` 再运行。
