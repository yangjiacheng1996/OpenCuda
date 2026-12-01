# MiniMax Token Plan · 配额查询（PM 专用）

> `AGENTS.md` §0.4 只留**规则**（查什么、何时停手）；**参考资料**在这里。

## 为什么需要它

Agent 撞上 Token Plan 上限时的中断是**静默且昂贵**的：可能已经跑了几十分钟、
写了文件、甚至准备提交，然后被一刀切断。2026-12-01 的 M1 有 **3 个 Agent** 这样死的
（2 个文件已落盘但未验证、1 个零产出）。

**额度是外部约束，PM 必须主动管理**，不能等 Agent 报错才知道。

## 用法

```bash
python3 tools/quota/minimax_quota.py            # 一屏摘要
python3 tools/quota/minimax_quota.py --quiet    # 只出一行（派单前用这个）
python3 tools/quota/minimax_quota.py --json     # 机器可读
```

退出码即决策：

| 码 | 判定 | 含义 |
| --- | --- | --- |
| `0` | `DISPATCH_OK` | 可派单 |
| `1` | `HOLD_DISPATCH` | 5 小时窗口已用 ≥ 80% → 停止派新单，当前任务跑完为止 |
| `2` | `STOP_ALL` | 周额度耗尽 → 全部停止 |
| `3` | — | 查询失败 → 按「额度未知」保守处理 |

## 为什么必须是纯 HTTP

**用模型查额度等于用额度查额度。** 这个工具走一次 HTTP GET，**不消耗任何模型 token**。

## 数据源与鉴权

```text
GET https://api.minimaxi.com/v1/token_plan/remains
Authorization: Bearer <Subscription Key>
```

- `minimax.io`（国际站）用同一个 key 返回 `invalid api key` → **必须用 `minimaxi.com`**；
- Key 从环境变量 `MINIMAX_API_KEY` / `OPENCUDA_AUTH_FILE`，或 OpenCode 的
  `~/.local/share/opencode/auth.json` 的 `minimax-cn-coding-plan` 条目读取 —— **不入库、不写盘**；
- ⚠️ **OpenCode 的凭据在 Windows 家目录，WSL 的 `~` 里没有** → 在 WSL 里跑本脚本时
  会去 `/mnt/c/Users/*/.local/share/opencode/auth.json` 找（已支持）。
  **但自动化里建议直接用 Windows 侧**（冷启动快、且不会因为找不到 Key 而误判成「额度未知」）。
- 必须是 **Subscription Key**（`sk-cp-` 前缀）；普通按量计费 API Key 会 401/403。

## 额度窗口的实测边界

| 项 | 值 | 依据 |
| --- | --- | --- |
| 5 小时窗口 | 每日 **0 / 5 / 10 / 15 / 20** 点整切换 | API `start_time`/`end_time`（实测 `10:00 → 15:00`） |
| 周窗口 | **周一 00:00 → 下周一 00:00** | API `weekly_start_time`/`weekly_end_time`（实测 2026-11-30 Monday → 2026-12-07 Monday） |
| 周加成 | `weekly_boost_permille = 1500` → **1.5 倍** | API 返回值 |

## ⚠️ 字段语义陷阱

| 字段 | 真实含义 | 坑 |
| --- | --- | --- |
| `current_interval_usage_count` | **剩余量**，不是已用量 | 名字骗人；多个第三方脚本都栽在这 |
| `current_interval_total_count` | 窗口总次数 | 对 `general`（文本模型）**返回 0** —— 配额未 provision（已知 issue #48） |
| **`current_interval_remaining_percent`** | **剩余百分比** | ✅ **唯一可靠判据** |
| **`current_weekly_remaining_percent`** | **剩余百分比** | ✅ **唯一可靠判据** |

**判定规则**：一律用 `*_remaining_percent`；「已用%」= `100 - 剩余%`。
次数型额度（video / image 等）才用 `total_count` / `usage_count`。

**交叉验证**：video 模型 `total=3, usage=0, remaining_percent=100`
→ 证实 `usage_count` 是**剩余量**（不是已用）。
同时也证实 `general` 的 count 字段全是 0 → **对它必须用百分比**。

> 若照搬「`usage_count` 是已用量」，对 `general` 会算出「已用 0%」→
> **永远判定为可派单** → 精准撞上 2056。

## 周额度「快耗尽」的判据

**剩余 ≤ 0.5% 即视为耗尽**（不是「≤ 0」）。

- 剩下千分之一在实务上就是耗尽 —— 按「≤ 0」判会漏过它 → 继续派单 → 精准撞 2056；
- 0.5% 是接口整数精度的一半格，边界无歧义。

（这条是 `test_minimax_quota.py` 的边界测试抓出来的。）

## 自检

```bash
python3 tools/quota/test_minimax_quota.py
```

25 项断言，**不联网**，用构造数据验证判定逻辑（阈值边界、周额度优先级、
字段缺失兜底、刷新点计算、空列表不崩）。

## 两个环境坑

1. **Windows 控制台默认是 GBK** → 打印中文/emoji 会抛 `UnicodeEncodeError`
   → 一次**成功**的查询被输出编码变成**失败**。脚本已强制 stdout/stderr 用 UTF-8。
2. **检查器不能包含它要找的凭据** → 早期版本把账号密码硬编码进脚本，
   `git grep` 把脚本自己搜出来了（假阳性）。
   现在凭据**运行时**从 `.harness/prompt/password.md` 读（该文件被 `.gitignore` 挡住）。
   且只取「密码/密钥/token」字段的值；标识类（用户名）只在够长时才查 ——
   Linux 用户名（如 `lucy`）会合法地出现在文档的路径示例里。
