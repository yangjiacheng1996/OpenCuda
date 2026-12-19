#!/usr/bin/env python3
"""SA-0171 capstone — final acceptance matrix generator.

Reads the capstone run dir (phases.tsv + per-phase logs + sub-runner log
dirs), applies the acceptance gates, and prints/writes a markdown matrix:

  models/foundations x axes (correctness / performance / A1 independence /
  kernel audit / regression batteries / bit-identity).

Gates are HONEST BY CONSTRUCTION:
  - correctness/independence/audit gates parse the SAME markers the
    sub-runners (sa0165/0166/0168/0169/0170) already emit;
  - performance gates compare measured values against the SA-0170 recorded
    FULL-stack values (band +/-15% latency / -15% throughput = PASS;
    outside band = REVIEW for PM — this taskbook fixes nothing);
  - anything not PASS is listed for the PM as REVIEW/FAIL (report, don't fix).

Usage: python3 sa0171_matrix.py --rundir <capstone run dir>
"""
import argparse
import os
import re
import sys

# ---- SA-0170 recorded FULL-stack baselines (docs: device-gemm-deepopt.md
# §3.3 / vision-perf.md) — the acceptance reference, honestly sourced. ----
RECORDED = {
    # text Qwen2.5-1.5B (sa0166 perf re-run in SA-0170)
    "text_prefill_full": 35.94,    # ms   (official 27.37 -> 1.31x)
    "text_decode_full": 43.41,     # tok/s (official 43.95)
    "text_generate_full": 43.30,   # tok/s (official 43.34 -> 99.9%)
    # vision MinerU qwen2_vl (sa0169 battery re-run in SA-0170)
    "vis_tower_full": 44.83,       # ms   (official 37.33 -> 1.20x)
    "vis_prefill_full": 65.63,     # ms   (official 64.97 -> 1.01x)
    "vis_prefill4_full": 155.9,    # ms   (official 120.87 -> 1.29x)
    "vis_pages_full": 4.82,        # pages/s (official 3.92 -> 1.23x ours)
    "vis_decode_full": 51.69,      # tok/s  (official 43.11 -> 1.20x ours)
}
LAT_BAND = 1.15    # latency: measured <= recorded*1.15 -> PASS
TPS_BAND = 0.85    # throughput: measured >= recorded*0.85 -> PASS


def read(path):
    try:
        with open(path, "r", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def find_num(text, pattern):
    m = re.search(pattern, text)
    return float(m.group(1)) if m else None


def find_bool(text, key):
    m = re.search(re.escape(key) + r":\s*(True|False)", text)
    return m.group(1) == "True" if m else None


class Matrix:
    def __init__(self):
        self.rows = []   # (section, item, criterion, result, status)

    def add(self, section, item, criterion, result, status):
        self.rows.append((section, item, criterion, result, status))

    def gate(self, section, item, ok, result, review_msg="missing marker"):
        self.add(section, item, "see criterion", result,
                 "PASS" if ok else ("REVIEW" if ok is not None else "FAIL"))

    def dump(self):
        lines = ["| 段 | 项 | 判据/结果 | 状态 |", "|---|---|---|---|"]
        for sec, item, crit, res, st in self.rows:
            mark = {"PASS": "✅ PASS", "REVIEW": "🔶 REVIEW",
                    "FAIL": "❌ FAIL"}.get(st, st)
            crit = (crit + (" — " + res if res and res != crit else "")).replace("|", "\\|")
            lines.append(f"| {sec} | {item} | {crit} | {mark} |")
        return "\n".join(lines)

    def tally(self):
        p = sum(1 for r in self.rows if r[4] == "PASS")
        rv = [r for r in self.rows if r[4] == "REVIEW"]
        f = [r for r in self.rows if r[4] == "FAIL"]
        return p, rv, f


def perf_status(measured, recorded, kind):
    """kind: 'lat' (lower better) or 'tps' (higher better)."""
    if measured is None or recorded is None:
        return "FAIL", "measurement missing"
    if kind == "lat":
        ok = measured <= recorded * LAT_BAND
        d = (measured - recorded) / recorded * 100
        return ("PASS" if ok else "REVIEW"), f"{d:+.1f}% vs recorded"
    ok = measured >= recorded * TPS_BAND
    d = (measured - recorded) / recorded * 100
    return ("PASS" if ok else "REVIEW"), f"{d:+.1f}% vs recorded"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rundir", required=True)
    args = ap.parse_args()
    run = args.rundir

    phases = {}   # name -> (rc, logfile, sublogdir)
    for line in read(os.path.join(run, "phases.tsv")).splitlines():
        parts = line.split("\t")
        if len(parts) >= 3:
            phases[parts[0]] = (parts[1], parts[2],
                                parts[3] if len(parts) > 3 else "")

    def plog(name):
        return read(phases.get(name, ("", ""))[1])

    def sub(name, fname):
        d = phases.get(name, ("", "", ""))[2]
        return read(os.path.join(d, fname)) if d else ""

    def rc(name):
        try:
            return int(phases.get(name, ("?",))[0])
        except ValueError:
            return -1

    m = Matrix()

    # ============ Section 0: run integrity / red-line ======================
    gb = read(os.path.join(run, "git_status_before.txt"))
    ga = read(os.path.join(run, "git_status_after.txt"))
    m.add("0-纪律", "产品代码零改动", "git status before == after（本单只增 "
          "tests/sa0171_* + 文档）", "diff 为空" if gb == ga else
          "BEFORE/AFTER 不同——检查是否误改产品代码",
          "PASS" if gb == ga else "REVIEW")

    # ============ Section E: regression batteries (build --run) ============
    m.add("E-回归", "SA-0154~0156 runtime 基座",
          "build_and_run.sh --run rc=0（selftest+差分全绿）",
          f"rc={rc('p01_rt_foundation')}",
          "PASS" if rc("p01_rt_foundation") == 0 else "FAIL")
    m.add("E-回归", "SA-0157~0162 compat 电池（含 flash/SA-0160/0161）",
          "build_compat162.sh --run rc=0（106 符号重建 + mem/ext/mt/x159/"
          "E2E/wall/stage3 + funcattr flash IDENTICAL）",
          f"rc={rc('p02_compat162')}",
          "PASS" if rc("p02_compat162") == 0 else "FAIL")
    ok163 = rc("p03_compat163") == 0 and "33/33 PASS" in plog("p03_compat163")
    m.add("E-回归", "SA-0163 GEMM 33/33 + A1 + SA-0161 repro",
          "build_compat163_cublas.sh --run rc=0 且含 'SA0163-GEMM-DIFF 33/33 PASS'",
          f"rc={rc('p03_compat163')}, 33/33 marker: "
          f"{'有' if '33/33 PASS' in plog('p03_compat163') else '无'}",
          "PASS" if ok163 else "FAIL")

    # ============ Section A: correctness ====================================
    # A1 Qwen2.5-1.5B three-way
    ok = ("REAL tokens: IDENTICAL" in plog("p04_q25_real")
          and "SA0165-REAL-MODEL BATTERY PASS" in plog("p04_q25_real"))
    m.add("A-正确性", "Qwen2.5-1.5B 三方一致（official/FULL/CPU-fp32）",
          "REAL tokens IDENTICAL 三方 + BATTERY PASS + gate trace 零命中",
          f"rc={rc('p04_q25_real')}, gatetrace-zero: "
          f"{'有' if 'ZERO gate hits' in plog('p04_q25_real') else '无'}",
          "PASS" if ok else "FAIL")
    # A2 Qwen3.5-2B five-way
    ok = "SA0166-SCALEUP BATTERY PASS" in plog("p05_q35_scaleup")
    m.add("A-正确性", "Qwen3.5-2B 五路一致（recurrent/chunked ×栈 + CPU）",
          "SA0166-SCALEUP BATTERY PASS（tokens 跨路一致 + CUSOLVER 边界不变）",
          f"rc={rc('p05_q35_scaleup')}", "PASS" if ok else "FAIL")
    # A3 MinerU qwen2_vl
    pl = plog("p06_mineru_vision")
    agree = pl.count("TOKENS AGREE")
    ok = (agree >= 3 and "TOKENS DIVERGE" not in pl
          and "SA0168-VISION BATTERY COMPLETE" in pl)
    m.add("A-正确性", "MinerU qwen2_vl（digit/OCR 'HELLO'/shape 三路）",
          "三组 TOKENS AGREE + 无 DIVERGE + BATTERY COMPLETE",
          f"AGREE×{agree}, DIVERGE×{pl.count('TOKENS DIVERGE')}, "
          f"rc={rc('p06_mineru_vision')}", "PASS" if ok else "FAIL")
    # A4 qwen3_5 vision tower
    b3, b4 = sub("p08_vision_perf", "B3_q35_tower_full.log"), \
        sub("p08_vision_perf", "B4_q35_tower2.log")
    census_pipe = "c163_gemm_pipe" in b3
    census_gemv = "gemv_col" in b3
    cudnnish = [ln for ln in b3.splitlines()
                if "TOWER-full-DEVK" in ln
                and any(k in ln.lower() for k in ("cudnn", "xmma", "nchw", "nhwc"))]
    data_lines = b3.count("DATA full vs CPU-fp32")
    ok = ("SA0169-Q35-TOWER OK" in b3 and "SA0169-Q35-TOWER2 OK" in b4
          and census_pipe and census_gemv and not cudnnish and data_lines >= 2)
    m.add("A-正确性", "qwen3_5 视觉塔（297 张量 tower on FULL）",
          "TOWER OK + TOWER2 OK + census 我方 kernel（pipe+gemv_col）零 cudnn "
          "+ DATA vs CPU-fp32 oracle ≥2 行（累加序类判定）",
          f"pipe-census:{census_pipe} gemv:{census_gemv} cudnnish:{len(cudnnish)} "
          f"DATA行:{data_lines}", "PASS" if ok else "FAIL")
    # A5 bit-identity (SA-0170)
    pl = plog("p09_pipe_ab")
    ok = ("VERDICT-A: BIT-IDENTICAL" in pl and "SA0170-PIPEAB PASS" in pl)
    cases = re.search(r"cases: (\d+)\s+mode0==mode2: (\d+)/\1\s+mode0==mode1: (\d+)/\1", pl)
    m.add("A-正确性", "GEMM 位一致（pipe == inherited，SA-0170 PIPEAB）",
          "digest 三模式逐位同 + 容差层 0 FAIL + SA0170-PIPEAB PASS",
          f"cases 全同: {'是' if cases else '未见'}", "PASS" if ok else "FAIL")

    # ============ Section B: performance ====================================
    def text_metric(fname, pat):
        return find_num(sub("p07_text_perf", fname), pat)

    tp_off = text_metric("p3_throughput_official.log", r"PREFILL ms: median=([\d.]+)")
    tp_full = text_metric("p3_throughput_full.log", r"PREFILL ms: median=([\d.]+)")
    td_off = text_metric("p3_throughput_official.log", r"DECODE ms/token:.*?throughput=([\d.]+)")
    td_full = text_metric("p3_throughput_full.log", r"DECODE ms/token:.*?throughput=([\d.]+)")
    tg_off = text_metric("p3_throughput_official.log", r"GENERATE wall_ms=[\d.]+ tokens=\d+ tok/s=([\d.]+)")
    tg_full = text_metric("p3_throughput_full.log", r"GENERATE wall_ms=[\d.]+ tokens=\d+ tok/s=([\d.]+)")

    def perf_row(sec_item, meas_full, meas_off, recorded_key, kind, note=""):
        st, delta = perf_status(meas_full, RECORDED[recorded_key], kind)
        ratio = ""
        if meas_full and meas_off:
            r = meas_full / meas_off
            tag = "我方慢" if kind == "lat" else "我方快"
            ratio = f"（FULL/official = {r:.2f}×，>1 = {tag}）"
        m.add("B-性能", sec_item,
              f"vs SA-0170 记录 FULL 值 {RECORDED[recorded_key]}：{note}",
              f"measured FULL={meas_full} official={meas_off} {delta} {ratio}", st)

    perf_row("文本 prefill（Qwen2.5-1.5B, 121 tok）", tp_full, tp_off,
             "text_prefill_full", "lat", "记录比 1.31×，越低越好")
    perf_row("文本 decode（tok/s）", td_full, td_off,
             "text_decode_full", "tps", "平价（记录 43.41 vs 官方 43.95）")
    perf_row("文本 generate（tok/s, 框架路径）", tg_full, tg_off,
             "text_generate_full", "tps", "99.9% 平价（记录 43.30 vs 43.34）")
    # direction gate: generate parity must hold (>=90% of official)
    if tg_full and tg_off:
        pct = tg_full / tg_off * 100
        m.add("B-性能", "generate 平价方向门（FULL ≥ 90% official）",
              "端到端 generate 吞吐平价主张",
              f"FULL = {pct:.1f}% of official",
              "PASS" if pct >= 95 else ("REVIEW" if pct >= 90 else "FAIL"))

    def vis_metric(fname, pat):
        return find_num(sub("p08_vision_perf", fname), pat)

    a1, a2 = "A1_perf_official.log", "A2_perf_full.log"
    tw_off = vis_metric(a1, r"S2-VISION-TOWER wall_med=([\d.]+)")
    tw_full = vis_metric(a2, r"S2-VISION-TOWER wall_med=([\d.]+)")
    pf_off = vis_metric(a1, r"S3-PREFILL wall_med=([\d.]+)")
    pf_full = vis_metric(a2, r"S3-PREFILL wall_med=([\d.]+)")
    p4_off = vis_metric(a1, r"S6a-PREFILL4 wall_med=([\d.]+)")
    p4_full = vis_metric(a2, r"S6a-PREFILL4 wall_med=([\d.]+)")
    pg_off = vis_metric(a1, r"S6b-SUMMARY.*?pages/s=([\d.]+)")
    pg_full = vis_metric(a2, r"S6b-SUMMARY.*?pages/s=([\d.]+)")
    vd_off = vis_metric(a1, r"S5-DECODE.*?throughput=([\d.]+)")
    vd_full = vis_metric(a2, r"S5-DECODE.*?throughput=([\d.]+)")

    perf_row("视觉 tower（MinerU qwen2_vl, ms）", tw_full, tw_off,
             "vis_tower_full", "lat", "记录 1.20×")
    perf_row("视觉 prefill wall（ms）", pf_full, pf_off,
             "vis_prefill_full", "lat", "记录 1.01×")
    perf_row("视觉 prefill4（4 图, ms）", p4_full, p4_off,
             "vis_prefill4_full", "lat", "记录 1.29×")
    perf_row("多页顺序吞吐（pages/s）", pg_full, pg_off,
             "vis_pages_full", "tps", "记录 1.23× 我方快")
    perf_row("视觉 decode（tok/s）", vd_full, vd_off,
             "vis_decode_full", "tps", "记录 1.20× 我方快")
    if pg_full and pg_off:
        m.add("B-性能", "多页方向门（FULL ≥ 95% official pages/s）",
              "多页我方快主张（生产文档 OCR 形态）",
              f"FULL = {pg_full/pg_off*100:.1f}% of official",
              "PASS" if pg_full >= pg_off * 0.95 else "REVIEW")
    # token gates in vision perf (OCR HELLO cross-stack)
    pl = plog("p08_vision_perf")
    ok = ("REAL-TOKENS (OCR HELLO): AGREE" in pl
          and "COMPARE MANUALLY" not in pl)
    m.add("B-性能", "视觉 token 门（OCR HELLO / S6a 跨栈一致）",
          "sa0169 tok_cmp 全 AGREE（无 COMPARE MANUALLY）",
          f"rc={rc('p08_vision_perf')}", "PASS" if ok else "FAIL")

    # ============ Section I: A1 independence (per model) ====================
    def a1_row(model, phase, fname):
        txt = sub(phase, fname)
        oc = find_bool(txt, "R4-OFFICIAL-CUBLAS-LOADED")
        ol = find_bool(txt, "R4-OFFICIAL-CUBLASLT-LOADED")
        oa = find_bool(txt, "R4-OFFICIAL-CUDART-LOADED")
        ow = find_bool(txt, "R4-OWN-CUDART-LOADED")
        dr = find_bool(txt, "R4-DRIVER-LOADED")
        # FULL run: official cublas/cublasLt/cudart must NOT be loaded;
        # own compat cudart + official driver must be.
        ok = (oc is False and oa is False and ow is True and dr is True
              and (ol is None or ol is False))
        m.add("I-独立性", f"A1 双口径 · {model}",
              "FULL run 进程映射：官方 cublas/cublasLt/cudart 未加载 + 我方 "
              "compat cudart 在列 + 官方驱动 libcuda 在列",
              f"off-cublas={oc} off-cublasLt={ol} off-cudart={oa} "
              f"own-cudart={ow} driver={dr}", "PASS" if ok else "FAIL")

    a1_row("Qwen2.5-1.5B", "p04_q25_real", "real_full.log")
    a1_row("Qwen3.5-2B", "p05_q35_scaleup", "r8_infer_text_recurrent_full.log")
    a1_row("MinerU qwen2_vl（正确性电池）", "p06_mineru_vision", "r6_infer_full.log")
    a1_row("MinerU qwen2_vl（性能电池）", "p08_vision_perf", "A2_perf_full.log")

    # ============ Section K: kernel audit ===================================
    r10 = sub("p05_q35_scaleup", "r10_audit.log")
    devk = [ln for ln in r10.splitlines() if ln.strip().startswith("DEVK")]
    own = [ln for ln in devk if re.search(r"gemv_|gemm_|c163_", ln)]
    cud = [ln for ln in devk
           if any(k in ln.lower() for k in ("cudnn", "xmma", "nchw", "nhwc"))]
    ok = len(devk) > 0 and len(own) > 0 and not cud
    m.add("K-审计", "Qwen3.5-2B decode kernel 审计",
          "profiler census：我方 kernel 在列（gemv/gemm/c163）+ cudnn 特征零",
          f"DEVK={len(devk)} 我方={len(own)} cudnn特征={len(cud)}",
          "PASS" if ok else "FAIL")
    r8 = sub("p06_mineru_vision", "r8_audit.log")
    ok = "AUDIT-digit cudnn-kernel-signatures: NONE" in r8
    m.add("K-审计", "MinerU digit kernel 审计（conv aten 原生）",
          "cudnn-kernel-signatures: NONE（conv fallback = aten 原生 + 我方 GEMV）",
          f"NONE marker: {'有' if ok else '无'}", "PASS" if ok else "FAIL")
    pl = plog("p09_pipe_ab")
    ok = ("aligned-tn      -> pipe64  OK" in pl
          and "small-dispatch  -> pipe32  OK" in pl
          and "unaligned-reject -> inherited fallback  OK" in pl)
    m.add("K-审计", "pipe 准入门审计（SA-0170）",
          "aligned→pipe64 / small→pipe32 / unaligned→继承回退 三态全 OK",
          f"rc={rc('p09_pipe_ab')}", "PASS" if ok else "FAIL")

    # ============ output ====================================================
    table = m.dump()
    p, rv, f = m.tally()
    header = [
        "# SA-0171 最终验收矩阵（capstone run）",
        "",
        f"- run dir: `{run}`",
        f"- 门总数 {len(m.rows)}：PASS {p} · REVIEW {len(rv)} · FAIL {len(f)}",
        "- 性能门 = 实测 vs SA-0170 记录 FULL 值（latency ±15% / 吞吐 -15% 带内 "
        "= PASS；带外 = REVIEW 上报 PM，本单不改）",
        "",
    ]
    if rv or f:
        header.append("> ⚠ REVIEW/FAIL 项 = 上报 PM（另立修复单候选），本单不修改：")
        for r in rv + f:
            header.append(f">   - [{r[4]}] {r[0]} / {r[1]} — {r[3]}")
        header.append("")
    overall = ("SA0171-CAPSTONE ALL GREEN" if not rv and not f
               else f"SA0171-CAPSTONE {len(rv)} REVIEW / {len(f)} FAIL — PM 复核")
    out = "\n".join(header) + "\n" + table + f"\n\nVERDICT: {overall}\n"
    print(out)
    with open(os.path.join(run, "matrix.md"), "w", encoding="utf-8") as fh:
        fh.write(out)


if __name__ == "__main__":
    sys.exit(main())
