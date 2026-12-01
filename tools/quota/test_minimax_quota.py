#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""配额判定的边界测试（不联网，用构造数据）

要验证的是**判定逻辑**，不是接口 —— 接口已经实测过了。
"""
import sys, os, importlib.util

# ⚠️ Windows 控制台默认 GBK → 打印中文/emoji 会抛 UnicodeEncodeError
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "mq", os.path.join(HERE, "minimax_quota.py"))
mq = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mq)

FAILS = []

def check(name, got, want):
    ok = (got == want)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}: got={got} want={want}")
    if not ok:
        FAILS.append(name)

def entry(name, interval_left, weekly_left, status=1):
    return {
        "model_name": name,
        "current_interval_remaining_percent": interval_left,
        "current_weekly_remaining_percent": weekly_left,
        "current_interval_status": status,
        "current_weekly_status": status,
        "current_interval_total_count": 0,
        "current_interval_usage_count": 0,
        "current_weekly_total_count": 0,
        "current_weekly_usage_count": 0,
        "start_time": 1796090400000,
        "end_time": 1796108400000,
        "weekly_start_time": 1795968000000,
        "weekly_end_time": 1796572800000,
        "remains_time": 1000,
        "weekly_remains_time": 1000,
        "weekly_boost_permille": 1500,
    }

print("=== 1. 阈值边界：5h 剩余百分比 → 判定 ===")
# 阈值：已用 >= 80% → HOLD。已用 = 100 - 剩余。
#   剩余 100% → 已用 0%  → DISPATCH_OK
#   剩余 21% → 已用 79% → DISPATCH_OK（未到 80）
#   剩余 20% → 已用 80% → HOLD（正好到阈值）
#   剩余  0% → 已用 100% → HOLD
for left, want_verdict, want_code in [
    (100, "DISPATCH_OK", 0),
    (21,  "DISPATCH_OK", 0),
    (20,  "HOLD_DISPATCH", 1),
    (1,   "HOLD_DISPATCH", 1),
    (0,   "HOLD_DISPATCH", 1),
]:
    r = mq.evaluate([entry("general", left, 78)])
    check(f"5h 剩余 {left}%", (r["verdict"], r["exit_code"]), (want_verdict, want_code))

print()
print("=== 2. 周额度耗尽 → STOP_ALL（优先级高于 5h）===")
for left, weekly_left, want in [
    (0,  0,    ("STOP_ALL", 2)),      # 两个都耗尽
    (0,  0.1,  ("STOP_ALL", 2)),      # 周刚归零（0.1% 实质已耗尽）
    (0,  0.5,  ("STOP_ALL", 2)),      # 阈值边界：0.5% 也算耗尽
    (100, 0,   ("STOP_ALL", 2)),      # 5h 满但周耗尽
    (0,  1,    ("HOLD_DISPATCH", 1)), # 周还剩 1% → 未耗尽，只 HOLD
    (0,  0.6,  ("HOLD_DISPATCH", 1)), # 0.6% > 0.5 → 未耗尽
]:
    r = mq.evaluate([entry("general", left, weekly_left)])
    check(f"5h 剩 {left}% / 周剩 {weekly_left}%", (r["verdict"], r["exit_code"]), want)

print()
print("=== 3. 周额度与 5h 独立：5h 耗尽但周充足 → 只 HOLD，不 STOP ===")
r = mq.evaluate([entry("general", 0, 78)])
check("5h 0% / 周 78%", (r["verdict"], r["exit_code"]), ("HOLD_DISPATCH", 1))

print()
print("=== 4. 已用% 的计算方向（usage_count 是剩余量，不能反）===")
r = mq.evaluate([entry("general", 78, 78)])
check("剩余 78% → 已用 22%", r["interval_used_pct"], 22.0)
check("剩余 78% → 周已用 22%", r["weekly_used_pct"], 22.0)

print()
print("=== 5. 缺字段时的兜底（remaining_percent 为 None）===")
e = entry("general", 78, 78)
del e["current_interval_remaining_percent"]
r = mq.evaluate([e])
# 5h 未知 → 不能误判成 HOLD，也不能误判成 STOP；周充足 → 应 DISPATCH_OK
check("5h 未知 / 周 78%", (r["verdict"], r["exit_code"]), ("DISPATCH_OK", 0))

e2 = entry("general", 78, 78)
del e2["current_weekly_remaining_percent"]
r2 = mq.evaluate([e2])
# 周未知 → 不能判 STOP_ALL（保守：仍 HOLD/OK 由 5h 决定）
check("周未知 / 5h 78%", r2["verdict"] in ("DISPATCH_OK", "HOLD_DISPATCH"), True)

print()
print("=== 6. general 缺失时回退到第一个条目 ===")
r = mq.evaluate([entry("video", 100, 100)])
check("无 general → 用 video", r["model_name"], "video")
check("无 general → 判定", (r["verdict"], r["exit_code"]), ("DISPATCH_OK", 0))

print()
print("=== 7. 刷新点计算（人类指定 0/5/10/15/20 点）===")
import time as _t
def refresh_at(ts):
    return mq.next_refresh(ts)
# 2026-12-01 13:42 本地时间 → 下一个应为 15:00
base = _t.mktime((2026, 12, 1, 13, 42, 0, 0, 0, -1))
check("13:42 → 15:00", refresh_at(base), "2026-12-01 15:00")
check("04:59 → 05:00", refresh_at(_t.mktime((2026,12,1,4,59,0,0,0,-1))), "2026-12-01 05:00")
check("05:00 → 10:00", refresh_at(_t.mktime((2026,12,1,5,0,0,0,0,-1))), "2026-12-01 10:00")
check("20:00 → 次日 00:00", refresh_at(_t.mktime((2026,12,1,20,0,0,0,0,-1))), "2026-12-02 00:00")
check("23:59 → 次日 00:00", refresh_at(_t.mktime((2026,12,1,23,59,0,0,0,-1))), "2026-12-02 00:00")

print()
print("=== 8. 空列表不崩 ===")
r = mq.evaluate([])
check("空列表 → 不崩", isinstance(r, dict), True)

print()
if FAILS:
    print(f"❌ {len(FAILS)} 项失败: {FAILS}")
    sys.exit(1)
print("✅ 全部通过")
