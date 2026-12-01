# Sub Agent 登记表（registry）

> **这份文件解决什么问题**：M1 起会有成百上千个 Sub Agent。「某个符号是谁做的」「某个文件被谁改过」
> 「出问题时该找谁」「哪些 Agent 的产物可以复用」—— 全靠这里回答。
>
> **核心是 `session` 字段**：同一个 Sub Agent 会话可以被 follow-up 续上，
> 也就是说未来的 Agent **不必从零重建上下文**，可以直接找到当年干活的那一个。

---

## 1. 文件

| 文件 | 作用 |
| --- | --- |
| `docs/agents/registry.jsonl` | **登记表本体**。一行一个 JSON 对象，**只追加** |
| `docs/agents/README.md` | 本文件：字段定义、写入规约、查询方法 |
| `docs/agents/query.py` | 查询助手（不依赖第三方库） |

## 2. 字段定义

| 字段 | 必填 | 说明 |
| --- | --- | --- |
| `id` | ✅ | **稳定句柄** `SA-0001` 形式。写进 `coverage.csv` 的 `owner` 列、`ADR`、提交信息 |
| `session` | ✅ | Sub Agent 会话 ID（`ses_...`）。**用于 follow-up 续接** |
| `role` | ✅ | `E1`–`E5`（非开发者型）/ `build`（构建打包）/ `impl`（实现型）/ `test`（测试型）/ `pm`（PM 本人） |
| `task` | ✅ | 任务 ID：实现型为 `T-<符号名>`，非开发者型为 `E<n>-<名字>` |
| `title` | ✅ | 一句话说明这个 Agent 干了什么 |
| `status` | ✅ | `dispatched` → `doing` → `done` / `failed` / `reverted` |
| `symbols` | | 涉及的 CUDA 符号（实现型必填）。**与 `coverage.csv` 的 `symbol` 列同名** |
| `files` | ✅ | 产出或修改的文件（相对仓库根）。**白名单范围内** |
| `branch` | ✅ | 工作的分支 |
| `dispatched` / `finished` | | ISO 8601 时间戳 |
| `commits` | | 该 Agent 产出落在哪个提交（PM 统一提交，所以这里记最终 SHA） |
| `verified` | | PM 是否已验收：`true` / `false` / `null`（未验收） |
| `reuse` | | **可复用产物**：这个 Agent 的什么值得后来者直接用 |
| `pitfalls` | | **踩过的坑**：后来者必须知道的教训（这是最贵的知识） |

## 3. 写入规约（PM 负责，Sub Agent 不写）

1. **派单前**：PM 先在 `registry.jsonl` 追加一行 `status:"dispatched"`，拿到 `session` 后回填 `id`。
   → **任何时刻都能回答「现在谁在干什么」**。
2. **验收后**：PM 把该行更新为 `status:"done"`、`verified:true`、`finished`、实际 `commits`、
   以及 PM 在验收过程中发现的 `pitfalls`。
3. **失败/回退**：改为 `status:"failed"` 或 `"reverted"`，并在 `pitfalls` 里写明原因。
4. **只追加，不重写**：`registry.jsonl` 每行是一个 Agent，**不修改历史行**；状态变更用追加新行 +
   `supersedes` 字段表达，或直接就地更新最后一行（PM 自负其责）。**历史周报只追加不重写**的规矩同样适用。

> ⚠️ **写这个文件只能用 `python3`（或 `git checkout` / `git apply`），禁止用 PowerShell 的文本管道**
> （`Get-Content | Set-Content`、`git show | Out-File` 等）—— PowerShell 会按控制台代码页重编码并
> 改写换行，**中文与 UTF-8 会被破坏，git blob 哈希也会变**。PM 已在 2026-12-01 因此损坏过一次本文件。
>
> 正确姿势（幂等追加/更新）：
>
> ```bash
> python3 - <<'PY'
> import json, io
> P = 'docs/agents/registry.jsonl'
> rows = [json.loads(l) for l in io.open(P, encoding='utf-8') if l.strip()]
> rows.append({...新行...})
> with io.open(P, 'w', encoding='utf-8', newline='\n') as fh:
>     for r in rows:
>         fh.write(json.dumps(r, ensure_ascii=False) + "\n")
> PY
> ```
>
> 写完**必须**校验：
> `python3 -c "import json;[json.loads(l) for l in open('docs/agents/registry.jsonl',encoding='utf-8') if l.strip()]"`

### 3.1 修改现有文件时的一般规矩（同样适用于本仓库其它文件）

- 改动**已在 git 里**的文件 → 用 `git checkout <commit> -- <path>`（字节精确），
  **不要**用 `git show | Out-File` 导出后再写回。
- 改完**逐个校验 blob 哈希**：`git hash-object <file>` 应等于 `git rev-parse HEAD:<path>`。
- PowerShell 适合**读**与**调 git**，不适合**写**含中文或需要精确字节的文本文件。

## 4. 查询

```bash
# 谁做过某个符号？（实现型派单前必查，防止重复实现）
python3 docs/agents/query.py --symbol cudaMalloc

# 某个会话干了什么？
python3 docs/agents/query.py --session ses_dd0a9441dffeSCg8YZtpoigBwO

# 某个文件被谁碰过？（出问题时定位）
python3 docs/agents/query.py --file tests/differential/

# 当前在跑什么？
python3 docs/agents/query.py --status doing

# 某个角色有哪些历史 Agent 可复用？
python3 docs/agents/query.py --role impl

# 谁踩过某个坑？
python3 docs/agents/query.py --pitfall

# 全部（简表）
python3 docs/agents/query.py --list
```

## 5. 与 `coverage.csv` 的关系

- `coverage.csv` 的 `owner` 列填 **`id`（`SA-xxxx`）**，不是 session ID —— 句柄要短、稳定、可读。
- 「某个符号是否已被认领」= 查 `registry.jsonl` 里 `symbols` 含该符号且 `status` 不是 `failed`/`reverted` 的行。
- `AGENTS.md` §4.3 的「认领即登记」在这里落地：**认领 = 在 registry 追加一行 + 在 coverage.csv 填 owner**。

## 6. 分支归属

`docs/agents/` 属于**分支数据**（与 `docs/callgraph/`、`docs/reports/` 同类），
**不是** `main` 拥有的共享规范 —— 每个分支维护自己那条开发线上的 Agent 账。
（`AGENTS.md` §10.1 已就此写明。）
