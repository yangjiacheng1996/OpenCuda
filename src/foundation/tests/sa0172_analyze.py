#!/usr/bin/env python3
"""SA-0172 — performance-variance statistics analysis (pure stdlib).

Reads a `sa0172_run_variance.sh` run dir, parses the VERBATIM probe logs
(sa0166 text / sa0169 vision / sa0167 gemm-shapes), and produces the
per-axis statistics + significance verdicts required by the taskbook:

  per metric x stack : N, mean, sample stddev, CV, median, min, max
  gap                : ratio FULL/OFFICIAL + signed diff (metric units)
  significance       : taskbook rule on pooled stddev —
                         |diff| > 2*pooled_sd        -> SIGNAL (real)
                         pooled_sd < |diff| <= 2*sd  -> WEAK  (band)
                         |diff| <= pooled_sd         -> NOISE (variance)
                       plus Welch t (t, df, two-sided p via the regularized
                       incomplete beta — no scipy in the venv) and Cohen's d.
  token gates        : cross-stack agreement of REAL-TOKENS / S6a-TOKENS /
                       GENERATE-TOKENS (correctness anchor during measurement;
                       divergence = red flag, not variance).
  thermal covariate  : Pearson r between per-run post-run GPU temperature and
                       the metric (per stack) — supports/refutes the thermal
                       noise hypothesis (SA-0170 pitfall 7 family).

Output: `<rundir>/variance_stats.md` + console.  Exit 0 = analysis ran
(parse misses are reported as MISSING rows, never silent).

Usage:
  python3 sa0172_analyze.py --rundir <run dir> [--out <stats.md>]
"""
import argparse
import glob
import math
import os
import re
import sys

# ------------------------------------------------------------- statistics --


def mean(xs):
    return sum(xs) / len(xs)


def stdev(xs):
    """Sample stddev (n-1)."""
    n = len(xs)
    if n < 2:
        return float("nan")
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))


def median(xs):
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return float("nan")
    mx, my = mean(xs), mean(ys)
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if sx == 0 or sy == 0:
        return float("nan")
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy)


def _betacf(a, b, x):
    """Continued fraction for the incomplete beta (Numerical Recipes)."""
    MAXIT, EPS, FPMIN = 300, 3e-14, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < FPMIN:
        d = FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < EPS:
            break
    return h


def _betainc(a, b, x):
    """Regularized incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
             + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lbeta) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbeta) * _betacf(b, a, 1.0 - x) / b


def t_two_sided_p(t, df):
    """P(|T_df| >= |t|) = I_{df/(df+t^2)}(df/2, 1/2)."""
    if not (df > 0) or math.isnan(t):
        return float("nan")
    return _betainc(df / 2.0, 0.5, df / (df + t * t))


def welch(x1, x2):
    """Welch t-test + Cohen's d + taskbook pooled-sd rule.

    Returns dict(n1, n2, m1, m2, sd1, sd2, cv1, cv2, diff, ratio,
    pooled_sd, d_cohen, t, df, p, verdict).  diff = m1 - m2 (FULL - OFFICIAL
    when called with x1=FULL, x2=OFFICIAL).  verdict per taskbook:
    SIGNAL if |diff| > 2*pooled_sd; WEAK if pooled_sd < |diff| <= 2*pooled_sd;
    NOISE if |diff| <= pooled_sd.
    """
    n1, n2 = len(x1), len(x2)
    m1, m2 = mean(x1), mean(x2)
    sd1, sd2 = stdev(x1), stdev(x2)
    pooled = math.sqrt(((n1 - 1) * sd1 ** 2 + (n2 - 1) * sd2 ** 2)
                       / (n1 + n2 - 2))
    diff = m1 - m2
    v1, v2 = sd1 ** 2 / n1, sd2 ** 2 / n2
    denom = math.sqrt(v1 + v2) if (v1 + v2) > 0 else float("nan")
    t = diff / denom if denom and not math.isnan(denom) else float("nan")
    df = ((v1 + v2) ** 2 / (v1 ** 2 / (n1 - 1) + v2 ** 2 / (n2 - 1))
          if (v1 ** 2 / (n1 - 1) + v2 ** 2 / (n2 - 1)) > 0 else float("nan"))
    p = t_two_sided_p(t, df) if df == df else float("nan")
    d_cohen = diff / pooled if pooled > 0 else float("nan")
    ad = abs(diff)
    if pooled <= 0:
        verdict = "SIGNAL" if ad > 0 else "IDENTICAL"
    elif ad > 2 * pooled:
        verdict = "SIGNAL"
    elif ad > pooled:
        verdict = "WEAK"
    else:
        verdict = "NOISE"
    return dict(n1=n1, n2=n2, m1=m1, m2=m2, sd1=sd1, sd2=sd2,
                cv1=sd1 / m1 if m1 else float("nan"),
                cv2=sd2 / m2 if m2 else float("nan"),
                diff=diff, ratio=(m1 / m2 if m2 else float("nan")),
                pooled_sd=pooled, d=d_cohen, t=t, df=df, p=p,
                verdict=verdict)


def fmt(x, nd=2):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    return f"{x:.{nd}f}"


# ------------------------------------------------------------- log parsing --

RX_TEXT_PREFILL = re.compile(r"^PREFILL ms: median=([\d.]+)")
RX_TEXT_DECODE = re.compile(r"^DECODE ms/token: .*throughput=([\d.]+) tok/s")
RX_TEXT_GEN = re.compile(r"^GENERATE wall_ms=([\d.]+) tokens=(\d+) tok/s=([\d.]+)")
RX_TEXT_GENTOK = re.compile(r"^GENERATE-TOKENS (\[.*\])")
RX_V_TOWER = re.compile(r"^S2-VISION-TOWER wall_med=([\d.]+)ms")
RX_V_PREFILL = re.compile(r"^S3-PREFILL wall_med=([\d.]+)ms")
RX_V_DECODE = re.compile(r"^S5-DECODE .*throughput=([\d.]+) tok/s")
RX_V_PREFILL4 = re.compile(r"^S6a-PREFILL4 wall_med=([\d.]+)ms")
RX_V_PAGES = re.compile(r"^S6b-SUMMARY .*pages/s=([\d.]+)")
RX_V_REALTOK = re.compile(r"^REAL-TOKENS (\[.*\])")
RX_V_S6ATOK = re.compile(r"^S6a-TOKENS (\[.*\])")
RX_GEMM = re.compile(
    r"^PGEMM (\S+) (bf16|fp32) (linear|mm) m=(\d+) n=(\d+) k=(\d+) "
    r"dev_us=([\d.]+) tflops=([\d.]+)")


def read_lines(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.read().splitlines()
    except OSError:
        return []


def parse_run(path):
    """One probe log -> {metric: value} + tokens dict."""
    out = {}
    toks = {}
    for ln in read_lines(path):
        m = RX_TEXT_PREFILL.match(ln)
        if m:
            out.setdefault("text_prefill_ms", float(m.group(1)))
            continue
        m = RX_TEXT_DECODE.match(ln)
        if m:
            out.setdefault("text_decode_toks", float(m.group(1)))
            continue
        m = RX_TEXT_GEN.match(ln)
        if m:
            out.setdefault("text_generate_toks", float(m.group(3)))
            out.setdefault("text_generate_wall_ms", float(m.group(1)))
            continue
        m = RX_TEXT_GENTOK.match(ln)
        if m:
            toks.setdefault("generate", m.group(1))
            continue
        m = RX_V_TOWER.match(ln)
        if m:
            out.setdefault("vision_tower_ms", float(m.group(1)))
            continue
        m = RX_V_PREFILL.match(ln)
        if m:
            out.setdefault("vision_prefill_ms", float(m.group(1)))
            continue
        m = RX_V_DECODE.match(ln)
        if m:
            out.setdefault("vision_decode_toks", float(m.group(1)))
            continue
        m = RX_V_PREFILL4.match(ln)
        if m:
            out.setdefault("vision_prefill4_ms", float(m.group(1)))
            continue
        m = RX_V_PAGES.match(ln)
        if m:
            out.setdefault("vision_pages_s", float(m.group(1)))
            continue
        m = RX_V_REALTOK.match(ln)
        if m:
            toks.setdefault("real", m.group(1))
            continue
        m = RX_V_S6ATOK.match(ln)
        if m:
            toks.setdefault("s6a", m.group(1))
            continue
        m = RX_GEMM.match(ln)
        if m:
            fam, dt, route = m.group(1), m.group(2), m.group(3)
            key = f"gemm_{fam}_{dt}_{route}_us"
            out.setdefault(key, float(m.group(7)))
            continue
    return out, toks


def load_run_dir(rundir):
    """-> data[(axis, stack)][metric] = [(run_idx, value, temp_after)],
    tokens[(axis, stack)] = {tokname: set(values)}, manifest rows."""
    manifest = []
    mpath = os.path.join(rundir, "manifest.tsv")
    for ln in read_lines(mpath):
        parts = ln.split("\t")
        if len(parts) == 8:
            manifest.append(dict(zip(
                ("axis", "kind", "stack", "idx", "rc", "dur_s",
                 "temp_after", "log"), parts)))
    data, tokens = {}, {}
    temps = {}
    for row in manifest:
        if row["kind"] != "meas" or int(row["rc"]) != 0:
            continue
        vals, toks = parse_run(row["log"])
        key = (row["axis"], row["stack"])
        t_after = float(row["temp_after"]) if row["temp_after"] else float("nan")
        slot = data.setdefault(key, {})
        tslot = temps.setdefault(key, {})
        for metric, v in vals.items():
            slot.setdefault(metric, []).append((int(row["idx"]), v, t_after))
            tslot.setdefault(metric, []).append(t_after)
        if toks:
            tslot2 = tokens.setdefault(key, {})
            for name, val in toks.items():
                tslot2.setdefault(name, set()).add(val)
    return data, tokens, manifest


# ------------------------------------------------------------------ report --

# metric -> (label, unit, kind, short)
# kind: latency=lower-better / throughput=higher-better
METRICS = {
    "text_prefill_ms":      ("文本 prefill (Qwen2.5-1.5B, 121tok prompt)", "ms", "latency", "text-prefill"),
    "text_decode_toks":     ("文本 decode", "tok/s", "throughput", "text-decode"),
    "text_generate_toks":   ("文本 generate (框架路径)", "tok/s", "throughput", "text-generate"),
    "text_generate_wall_ms": ("文本 generate wall", "ms", "latency", "text-genwall"),
    "vision_tower_ms":      ("视觉 tower (MinerU qwen2_vl)", "ms", "latency", "vis-tower"),
    "vision_prefill_ms":    ("视觉 prefill wall", "ms", "latency", "vis-prefill"),
    "vision_prefill4_ms":   ("视觉 prefill4 (4 图)", "ms", "latency", "vis-prefill4"),
    "vision_pages_s":       ("多页顺序吞吐", "pages/s", "throughput", "vis-pages"),
    "vision_decode_toks":   ("视觉 decode", "tok/s", "throughput", "vis-decode"),
}
GEMM_FAMILIES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_up", "down",
                 "lm_head"]
GEMM_DTYPES = ["bf16"]
GEMM_ROUTES = ["linear", "mm"]


def metric_stats(data, axis, metric):
    """Returns (stats, off_vals, full_vals, temp_corr) or None if missing."""
    off_rows = data.get((axis, "official"), {}).get(metric, [])
    full_rows = data.get((axis, "full"), {}).get(metric, [])
    if not off_rows or not full_rows:
        return None
    off = [v for _, v, _ in off_rows]
    full = [v for _, v, _ in full_rows]
    st = welch(full, off)          # diff = FULL - OFFICIAL
    # thermal covariate: pearson(temp_after, value) per stack (pooled pairs)
    temps_off = [t for _, _, t in off_rows]
    temps_full = [t for _, _, t in full_rows]
    r_off = pearson(temps_off, off)
    r_full = pearson(temps_full, full)
    return st, off, full, r_off, r_full


def gemm_metric_stats(data, fam, dt, route):
    metric = f"gemm_{fam}_{dt}_{route}_us"
    off_rows = data.get(("gemm", "official"), {}).get(metric, [])
    full_rows = data.get(("gemm", "full"), {}).get(metric, [])
    if not off_rows or not full_rows:
        return None
    off = [v for _, v, _ in off_rows]
    full = [v for _, v, _ in full_rows]
    st = welch(full, off)
    return st, off, full


def verdict_glyph(v):
    return {"SIGNAL": "🔴 SIGNAL", "WEAK": "🟡 WEAK", "NOISE": "🟢 NOISE",
            "IDENTICAL": "⚪ IDENTICAL"}.get(v, v)


def dist_table_lines(entries):
    """Distribution table: | 指标 | 栈 | N | mean | sd | CV | median | min |
    max | — the taskbook's full per-axis statistic set (mean±stddev+CV+
    median+min/max), one row per metric x stack."""
    out = ["| 指标 | 栈 | N | mean | sd | CV | median | min | max |",
           "|---|---|---|---|---|---|---|---|---|"]
    for label, unit, off, full in entries:
        for stack_name, vals in (("官方", off), ("FULL", full)):
            if not vals:
                out.append(f"| {label} ({unit}) | {stack_name} | 0 | — | — | — | — | — | — |")
                continue
            m = mean(vals)
            sd = stdev(vals)
            cv = sd / m * 100 if m else float("nan")
            out.append(f"| {label} ({unit}) | {stack_name} | {len(vals)} | "
                       f"{fmt(m)} | {fmt(sd)} | {fmt(cv, 1)}% | "
                       f"{fmt(median(vals))} | {fmt(min(vals))} | "
                       f"{fmt(max(vals))} |")
    return out


def build_report(rundir, data, tokens, manifest):
    L = []
    ap = L.append
    ap("# SA-0172 · 性能方差 characterization（统计分析报告）")
    ap("")
    ap(f"- run dir: `{rundir}`")
    meas = [r for r in manifest if r["kind"] == "meas" and int(r["rc"]) == 0]
    smoke = [r for r in manifest if r["kind"] == "smoke"]
    ap(f"- measured runs: {len(meas)} (smoke discarded: {len(smoke)})")
    ap("- 方法学：交错 A/B（对序每轮翻转）+ 冷却（idle check + cooldown）+ "
       "N-run 统计；判定 = 合并 stddev 规则（|Δ|>2·sd→SIGNAL / sd<|Δ|≤2·sd→WEAK / "
       "≤sd→NOISE）+ Welch t（双侧 p，不完全贝塔）+ Cohen's d。")
    ap("")

    # ---- env summary ----
    env = read_lines(os.path.join(rundir, "env.csv"))
    rows = [ln.split(",") for ln in env if ln.count(",") >= 8]
    post_rows = [r for r in rows if r[0].startswith("post-")]
    if post_rows:
        temps = [float(r[3]) for r in post_rows if r[3] not in ("", "N/A")]
        smc = [float(r[4]) for r in post_rows if r[4] not in ("", "N/A")]
        if temps:
            ap(f"- 环境（post-run 采样 n={len(temps)}）：GPU 温度 "
               f"{min(temps):.0f}–{max(temps):.0f}°C · SM 时钟 "
               f"{min(smc):.0f}–{max(smc):.0f} MHz（热漂移协变量已逐 run 记录，"
               "见各轴 r(温度, 值) 列）")
            ap("")

    # ---- per-axis tables ----
    for axis in ("text", "vision"):
        axis_data = data.get((axis, "official"), {}) or data.get((axis, "full"), {})
        metrics = [m for m in METRICS if m.startswith(axis) and
                   any(k[0] == axis for k in data)]
        if not metrics:
            continue
        ap(f"## {axis.upper()} 轴")
        ap("")
        ap("| 指标 | 单位 | 官方 mean±sd (CV) | FULL mean±sd (CV) | "
           "比值 F/O | Δ (F−O) | 合并sd | d | t (df) | p | 判定 | r温度(O/F) |")
        ap("|---|---|---|---|---|---|---|---|---|---|---|---|")
        dist_entries = []
        for metric in metrics:
            res = metric_stats(data, axis, metric)
            label, unit, kind, _short = METRICS[metric]
            if res is None:
                ap(f"| {label} | {unit} | MISSING | MISSING | — | — | — | — | — | — | ⚠ 数据缺失 | — |")
                continue
            st, off, full, r_off, r_full = res
            dist_entries.append((label, unit, off, full))
            ap(f"| {label} | {unit} | {fmt(st['m2'])}±{fmt(st['sd2'])} "
               f"({fmt(st['cv2']*100,1)}%) | {fmt(st['m1'])}±{fmt(st['sd1'])} "
               f"({fmt(st['cv1']*100,1)}%) | {fmt(st['ratio'],3)} | "
               f"{fmt(st['diff'])} | {fmt(st['pooled_sd'])} | {fmt(st['d'])} | "
               f"{fmt(st['t'])} ({fmt(st['df'],1)}) | {fmt(st['p'],4)} | "
               f"{verdict_glyph(st['verdict'])} | {fmt(r_off)}/{fmt(r_full)} | "
               f"(n={st['n2']}/{st['n1']})")
        ap("")
        ap("注：比值 = FULL mean / official mean（latency >1 = 我方慢；"
           "throughput <1 = 我方慢）。判定作用于 Δ 的**绝对值 vs 合并 stddev**"
           "（方向由比值读出）。")
        ap("")
        if dist_entries:
            ap("### 分布统计（mean / sd / CV / median / min / max）")
            ap("")
            L.extend(dist_table_lines(dist_entries))
            ap("")

    # ---- GEMM table ----
    ap("## 单 GEMM 微基准（m=121 模型路径形状，dev_us，cuda events）")
    ap("")
    for dt in GEMM_DTYPES:
        for route in GEMM_ROUTES:
            rlabel = "linear（模型路由：Lt+bias）" if route == "linear" else "mm(x, w.t())（classic T/N）"
            ap(f"### {dt} · {rlabel}")
            ap("")
            ap("| 形状族 | 官方 mean±sd (CV) | FULL mean±sd (CV) | 比值 F/O | "
               "Δ (F−O) µs | 合并sd | d | t (df) | p | 判定 |")
            ap("|---|---|---|---|---|---|---|---|---|---|")
            dist_entries = []
            for fam in GEMM_FAMILIES:
                res = gemm_metric_stats(data, fam, dt, route)
                if res is None:
                    ap(f"| {fam} | MISSING | MISSING | — | — | — | — | — | — | ⚠ 缺失 |")
                    continue
                st, off, full = res
                dist_entries.append((fam, "µs", off, full))
                ap(f"| {fam} | {fmt(st['m2'],1)}±{fmt(st['sd2'],1)} "
                   f"({fmt(st['cv2']*100,1)}%) | {fmt(st['m1'],1)}±{fmt(st['sd1'],1)} "
                   f"({fmt(st['cv1']*100,1)}%) | {fmt(st['ratio'],3)} | "
                   f"{fmt(st['diff'],1)} | {fmt(st['pooled_sd'],1)} | "
                   f"{fmt(st['d'])} | {fmt(st['t'])} ({fmt(st['df'],1)}) | "
                   f"{fmt(st['p'],4)} | {verdict_glyph(st['verdict'])} |")
            ap("")
            if dist_entries:
                ap(f"分布统计（{dt} {route}）：")
                ap("")
                L.extend(dist_table_lines(dist_entries))
                ap("")

    # ---- token gates ----
    ap("## 跨栈 token 门（测量期间的正确性锚）")
    ap("")
    gate_names = [("real", "MinerU REAL-TOKENS (OCR HELLO)"),
                  ("s6a", "MinerU S6a-TOKENS (4 图)"),
                  ("generate", "文本 GENERATE-TOKENS (64 tok)")]
    for name, label in gate_names:
        vals = set()
        for (axis, stack), tmap in tokens.items():
            if name in tmap:
                vals |= tmap[name]
        if not vals:
            ap(f"- {label}: （本 run 未出现）")
            continue
        agree = len(vals) == 1
        ap(f"- {label}: {'AGREE（跨栈跨 run 恒同）' if agree else 'DIVERGE ⚠'}"
           + ("" if agree else f" — {len(vals)} 个不同值: {sorted(vals)[:4]}"))
    ap("")

    # ---- per-run raw appendix ----
    ap("## 附录 · 逐 run 原始值")
    ap("")
    for axis in ("text", "vision"):
        if not any(k[0] == axis for k in data):
            continue
        ap(f"### {axis}")
        ap("")
        metrics = [m for m in METRICS if m.startswith(axis)]
        if not metrics:
            continue
        idxs = sorted({i for s in ("official", "full") for m in metrics
                       for i, _, _ in data.get((axis, s), {}).get(m, [])})
        hdr = "| run | " + " | ".join(
            f"{METRICS[m][3]}·O" for m in metrics) + " | " + \
            " | ".join(f"{METRICS[m][3]}·F" for m in metrics) + " |"
        ap(hdr)
        ap("|---" * (2 * len(metrics) + 1) + "|")
        for i in idxs:
            cells = [str(i)]
            for stack in ("official", "full"):
                for m in metrics:
                    v = next((v for j, v, _ in
                              data.get((axis, stack), {}).get(m, []) if j == i),
                             None)
                    cells.append(fmt(v, 2) if v is not None else "—")
            ap("| " + " | ".join(cells) + " |")
        ap("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rundir", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rundir = os.path.abspath(args.rundir)
    if not os.path.isdir(rundir):
        print(f"rundir not found: {rundir}", file=sys.stderr)
        return 2
    data, tokens, manifest = load_run_dir(rundir)
    report = build_report(rundir, data, tokens, manifest)
    out = args.out or os.path.join(rundir, "variance_stats.md")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(report + "\n")
    print(report)
    print(f"\n[written: {out}]", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())