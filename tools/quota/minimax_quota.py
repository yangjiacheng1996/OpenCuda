#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MiniMax Token Plan 配额查询（PM 专用）

为什么要它
----------
Agent 撞到「Token Plan 用量上限」（错误码 2056）时，**中断是静默的**：
Agent 已经跑了几十分钟、写了文件、甚至准备提交，突然被切断 ——
本轮 M1 就有 3 个 Agent 这样死的（其中 2 个文件已落盘但未验证）。
有了这个脚本，PM 可以在**派单之前**就知道额度状态，而不是事后复盘。

设计目标：**最小成本**
----------------------------
① 纯 HTTP GET，**不消耗任何模型 token** —— 这是最关键的一点：
   用模型去查额度等于用额度查额度。
② 输出**极简**（默认一屏以内），便于直接粘进会话。
③ 零第三方依赖（只用标准库），Windows / WSL 两侧都能跑。

数据源
------
MiniMax 官方 Token Plan 用量接口：

    GET https://api.minimaxi.com/v1/token_plan/remains
    Authorization: Bearer <Subscription Key>

两个域名（`minimaxi.com` 国内站 / `minimax.io` 国际站）路由到同一后端。
**必须用 Subscription Key**（`sk-cp-` 前缀），普通按量计费 API Key 会返回 401/403。

Key 从哪来
----------
按顺序尝试（**都不入库、不写盘**）：
1. 环境变量 `MINIMAX_API_KEY`
2. OpenCode 的凭据文件 `~/.local/share/opencode/auth.json` 的
   `minimax-cn-coding-plan` 条目 —— 即本会话正在用的 provider

判定语义（⚠️ 字段名有坑）
--------------------------
`current_interval_usage_count` **不是已用量**，是**剩余量**；
而且对「按百分比计费」的套餐（general / 文本模型），
`current_interval_total_count` 与 `current_interval_usage_count` **都返回 0**
（配额未 provision，见 GitHub issue #48）。

→ **唯一可靠的判据是 `current_interval_remaining_percent` /
   `current_weekly_remaining_percent`。**
   次数型额度才用 `total_count` / `usage_count`。

阈值（人类指定，2026-12-01）
--------------------------
- 5 小时窗口用量 ≥ **80%** → **不再派新任务**，当前任务跑完即止，等下一个刷新点
- **周额度耗尽** → **全部停止**

退出码（便于脚本化）
------------------
    0 = 可派单（5h 与周额度都充足）
    1 = 5 小时窗口 ≥ 80% 已用 → 停止派新单，等刷新点
    2 = 周额度耗尽 → 全部停止
    3 = 查询失败（网络 / 鉴权 / 响应异常）

用法
----
    python3 tools/quota/minimax_quota.py            # 一屏摘要
    python3 tools/quota/minimax_quota.py --json     # 机器可读
    python3 tools/quota/minimax_quota.py --quiet    # 只出一行结论（最省）
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

# ⚠️ **Windows 控制台默认是 GBK** → 直接 print 中文/emoji 会抛 UnicodeEncodeError。
#    强制 stdout/stderr 用 UTF-8（errors='replace' 兜底，绝不让输出成为失败原因）。
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# ── 配置 ────────────────────────────────────────────────────────────────────

API_HOSTS = (
    "https://api.minimaxi.com",   # 国内站
    "https://api.minimax.io",     # 国际站
)
REMAINS_PATH = "/v1/token_plan/remains"

# 人类指定的阈值
THRESHOLD_INTERVAL_USED_PCT = 80   # 5h 窗口「已用」≥ 80% → 停止派新单
# 周额度：剩余 ≤ 0 → 全部停止

# 刷新点（人类指定）：每日 0/5/10/15/20 点
REFRESH_HOURS = (0, 5, 10, 15, 20)

# 关注的模型分组：general = 文本/编码模型（Agent 用的就是这个）
PRIMARY_MODEL = "general"

AUTH_CANDIDATES = (
    # 显式指定（最优先）
    "~/.local/share/opencode/auth.json",
    "~/.config/opencode/auth.json",
    # ── WSL 侧：OpenCode 的凭据在【Windows】家目录里 ──
    #    WSL 的 ~ 是 /home/<user>，那里没有 auth.json →
    #    从 /mnt/c/Users/* 找。少了这一段，WSL 里跑本脚本会永远「找不到 Key」。
    "/mnt/c/Users/*/.local/share/opencode/auth.json",
    "/mnt/c/Users/*/.config/opencode/auth.json",
)


# ── 取 Key ──────────────────────────────────────────────────────────────────

def _read_auth_json(path):
    """从 OpenCode 的 auth.json 里挖出 MiniMax 的 Subscription Key。"""
    try:
        with open(os.path.expanduser(path), encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception:
        return None
    # 键名按优先级尝试；兼容不同 opencode 版本的命名
    for name in ("minimax-cn-coding-plan", "minimax-cn", "minimax",
                 "minimax-coding-plan", "minimax-cn-coding"):
        entry = data.get(name)
        if isinstance(entry, dict):
            key = entry.get("key")
            if key:
                return key
        elif isinstance(entry, str) and entry:
            return entry
    return None


def resolve_key(explicit=None):
    """返回 (key, 来源说明)；找不到返回 (None, 原因)。"""
    if explicit:
        return explicit, "命令行参数"
    env = os.environ.get("MINIMAX_API_KEY") or os.environ.get("MINIMAX_TOKEN_PLAN_KEY")
    if env:
        return env, "环境变量 MINIMAX_API_KEY"

    # 显式指定的凭据文件
    for var in ("OPENCUDA_AUTH_FILE", "OPENCODE_AUTH_FILE"):
        p = os.environ.get(var)
        if p:
            key = _read_auth_json(p)
            if key:
                return key, "环境变量 %s" % var

    import glob
    for pattern in AUTH_CANDIDATES:
        for path in sorted(glob.glob(os.path.expanduser(pattern))):
            key = _read_auth_json(path)
            if key:
                return key, path
    return None, ("未找到 Subscription Key（设 MINIMAX_API_KEY / OPENCUDA_AUTH_FILE，"
                   "或确认 OpenCode 的 auth.json 在本机能找到）")


# ── 查接口 ──────────────────────────────────────────────────────────────────

def fetch_remains(key, timeout=20):
    """GET /v1/token_plan/remains，返回 (data, host)；失败返回 (None, 错误描述)。"""
    last_err = "未知错误"
    for host in API_HOSTS:
        url = host + REMAINS_PATH
        req = urllib.request.Request(
            url,
            headers={
                "Authorization": "Bearer " + key,
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            last_err = "HTTP %s @ %s" % (exc.code, host)
            continue
        except Exception as exc:                       # 网络层失败
            last_err = "%s @ %s" % (type(exc).__name__, host)
            continue

        try:
            body = json.loads(raw)
        except Exception:
            last_err = "响应不是 JSON @ %s" % host
            continue

        base = body.get("base_resp") or {}
        if base.get("status_code", 0) != 0:
            last_err = "接口报错 %s @ %s" % (base.get("status_msg"), host)
            continue

        return body.get("model_remains") or [], host

    return None, last_err


# ── 判定 ────────────────────────────────────────────────────────────────────

def _pct(entry, key):
    v = entry.get(key)
    return v if isinstance(v, (int, float)) else None


def _ts(ms):
    if not isinstance(ms, (int, float)) or ms <= 0:
        return None
    return time.strftime("%m-%d %H:%M", time.localtime(ms / 1000))


def next_refresh(now=None):
    """下一个刷新点（本地时间）。人类指定：每日 0/5/10/15/20 点。

    注意：``time.localtime`` 返回 tuple，不能直接加秒数 —— 一律用时间戳算。
    """
    now_ts = time.time() if now is None else now
    local = time.localtime(now_ts)
    midnight = time.mktime((local.tm_year, local.tm_mon, local.tm_mday, 0, 0, 0, 0, 0, -1))
    for h in REFRESH_HOURS:
        cand = midnight + h * 3600
        if cand > now_ts:
            return time.strftime("%Y-%m-%d %H:%M", time.localtime(cand))
    # 今日已过最后一个点 → 明日 0 点
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(midnight + 86400))


def evaluate(entries):
    """返回判定结果字典。

    判据只用 *_remaining_percent（次数型额度才用 count，见模块 docstring）。
    """
    primary = None
    for e in entries:
        if e.get("model_name") == PRIMARY_MODEL:
            primary = e
            break
    if primary is None:
        primary = entries[0] if entries else {}

    interval_left = _pct(primary, "current_interval_remaining_percent")
    weekly_left = _pct(primary, "current_weekly_remaining_percent")

    # 已用百分比 = 100 - 剩余百分比
    interval_used = None if interval_left is None else 100.0 - interval_left
    weekly_used = None if weekly_left is None else 100.0 - weekly_left

    # 周额度耗尽 → 全部停止
    # ⚠️ 判据是「剩余 ≤ 0.5%」而不是「≤ 0」：剩余 0.1% 实质上已耗尽，
    #    但按「≤ 0」判会漏过它 → 继续派单 → 撞 2056。
    #    阈值取 0.5%：接口的百分比是整数精度，0.5 是一半格，不会有歧义。
    if weekly_left is not None and weekly_left <= 0.5:
        verdict, code = "STOP_ALL", 2
    # 5h 窗口已用 ≥ 80% → 停止派新单
    elif interval_used is not None and interval_used >= THRESHOLD_INTERVAL_USED_PCT:
        verdict, code = "HOLD_DISPATCH", 1
    else:
        verdict, code = "DISPATCH_OK", 0

    return {
        "verdict": verdict,
        "exit_code": code,
        "model_name": primary.get("model_name", "?"),
        "interval_remaining_pct": interval_left,
        "interval_used_pct": interval_used,
        "interval_status": primary.get("current_interval_status"),
        "interval_start": _ts(primary.get("start_time")),
        "interval_end": _ts(primary.get("end_time")),
        "weekly_remaining_pct": weekly_left,
        "weekly_used_pct": weekly_used,
        "weekly_status": primary.get("current_weekly_status"),
        "weekly_start": _ts(primary.get("weekly_start_time")),
        "weekly_end": _ts(primary.get("weekly_end_time")),
        "weekly_boost_permille": primary.get("weekly_boost_permille"),
        "next_refresh": next_refresh(),
        "threshold_pct": THRESHOLD_INTERVAL_USED_PCT,
        "all_models": [
            {
                "model_name": e.get("model_name"),
                "interval_remaining_pct": _pct(e, "current_interval_remaining_percent"),
                "weekly_remaining_pct": _pct(e, "current_weekly_remaining_percent"),
            }
            for e in entries
        ],
    }


# ── 输出 ────────────────────────────────────────────────────────────────────

def render(r, host=None, key_src=None):
    L = []
    L.append("MiniMax Token Plan · 配额")
    L.append("=" * 56)

    def row(label, left, used, end):
        if left is None:
            L.append("  %-10s 用量未知（该额度按次数计且未 provision）" % label)
            return
        L.append("  %-10s 已用 %5.1f%%  剩余 %5.1f%%   窗口至 %s"
                 % (label, used, left, end or "?"))

    row("5 小时窗口", r["interval_remaining_pct"], r["interval_used_pct"], r["interval_end"])
    row("周窗口", r["weekly_remaining_pct"], r["weekly_used_pct"], r["weekly_end"])

    if r["weekly_boost_permille"]:
        L.append("  %-10s ×%.2f 加成" % ("周加成", r["weekly_boost_permille"] / 1000.0))
    L.append("  %-10s %s" % ("下一刷新点", r["next_refresh"]))
    if host:
        L.append("  %-10s %s" % ("数据源", host))
    if key_src:
        L.append("  %-10s %s" % ("Key 来源", key_src))

    L.append("-" * 56)
    msg = {
        "DISPATCH_OK": "可以派单",
        "HOLD_DISPATCH": "5h 窗口已用 ≥ %d%% → 【停止派新单】，当前任务跑完即止，等 %s"
                         % (r["threshold_pct"], r["next_refresh"]),
        "STOP_ALL": "周额度已耗尽 → 【全部停止】",
    }[r["verdict"]]
    L.append("判定：%s" % msg)
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description="MiniMax Token Plan 配额查询（PM 专用）")
    ap.add_argument("--key", help="Subscription Key（默认从环境变量 / OpenCode 的 auth.json 找）")
    ap.add_argument("--json", action="store_true", help="机器可读输出")
    ap.add_argument("--quiet", action="store_true", help="只出一行结论（最省）")
    args = ap.parse_args(argv)

    key, src = resolve_key(args.key)
    if not key:
        if args.json:
            print(json.dumps({"error": src}, ensure_ascii=False))
        else:
            print("[FAIL] %s" % src, file=sys.stderr)
        return 3

    entries, host = fetch_remains(key)
    if entries is None:
        if args.json:
            print(json.dumps({"error": host}, ensure_ascii=False))
        else:
            print("[FAIL] 查询失败：%s" % host, file=sys.stderr)
        return 3

    r = evaluate(entries)
    r["host"] = host
    r["key_source"] = src

    if args.json:
        print(json.dumps(r, ensure_ascii=False, indent=2))
    elif args.quiet:
        print("%s  5h已用%s%% 周已用%s%%  下次刷新 %s"
              % (r["verdict"],
                 ("%.0f" % r["interval_used_pct"]) if r["interval_used_pct"] is not None else "?",
                 ("%.0f" % r["weekly_used_pct"]) if r["weekly_used_pct"] is not None else "?",
                 r["next_refresh"]))
    else:
        print(render(r, host, src))

    return r["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
