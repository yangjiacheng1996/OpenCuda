#!/usr/bin/env python3
"""SA-0172 analyzer self-test (no GPU; synthetic data only).

Checks:
  1. module imports (syntax);
  2. statistics: known Welch t / p-value pairs (textbook values), Cohen's d,
     pooled-sd verdict rule boundaries;
  3. parsers: each probe's exact log line format -> expected metric values;
  4. end-to-end: synthetic run dir (manifest + 15x2 fake logs per axis) ->
     report generated, tables non-empty, token gate AGREE.
"""
import importlib.util
import math
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "sa0172_analyze", os.path.join(HERE, "sa0172_analyze.py"))
an = importlib.util.module_from_spec(spec)
spec.loader.exec_module(an)

fails = []


def check(name, cond, detail=""):
    status = "OK " if cond else "FAIL"
    print(f"[{status}] {name} {detail}")
    if not cond:
        fails.append(name)


# ---- 1. Welch t / p-value against textbook values --------------------------
# t = 2.0, df = 28 -> two-sided p ~= 0.0556 (R: 2*pt(-2, 28) = 0.05562)
p = an.t_two_sided_p(2.0, 28)
check("t_two_sided_p(2.0, 28) ~= 0.0556", abs(p - 0.05562) < 5e-4, f"got {p:.5f}")
# t = 2.048, df = 28 -> p ~= 0.05 (critical value)
p = an.t_two_sided_p(2.048, 28)
check("t_two_sided_p(2.048, 28) ~= 0.05", abs(p - 0.05) < 1e-3, f"got {p:.5f}")
# t = 0 -> p = 1
check("t_two_sided_p(0, 30) == 1", abs(an.t_two_sided_p(0.0, 30) - 1.0) < 1e-12)
# large |t| -> p ~ 0
check("t_two_sided_p(10, 28) < 1e-8", an.t_two_sided_p(10.0, 28) < 1e-8)

# known two-sample example (Welch): x1=[27.5,29.0,28.3,27.9,28.8] (mean 28.3),
# x2=[35.1,36.0,35.4,36.2,35.8] (mean 35.7)  -> diff = +7.4, p tiny
x1 = [27.5, 29.0, 28.3, 27.9, 28.8]
x2 = [35.1, 36.0, 35.4, 36.2, 35.8]
st = an.welch(x2, x1)   # diff = mean(x2)-mean(x1) ~ +7.4
check("welch diff ~ 7.4", abs(st["diff"] - 7.4) < 0.01, f"got {st['diff']:.3f}")
check("welch SIGNAL verdict", st["verdict"] == "SIGNAL", st["verdict"])
check("welch p < 1e-6", st["p"] < 1e-6, f"got {st['p']:.2e}")
# Cohen's d huge
check("cohen d > 5", st["d"] > 5, f"got {st['d']:.1f}")

# NOISE boundary: identical distributions shifted by < pooled sd
import random
random.seed(7)
a = [10 + random.gauss(0, 1) for _ in range(15)]
b = [10.5 + random.gauss(0, 1) for _ in range(15)]
st = an.welch(b, a)
check("noise band verdict NOISE or WEAK", st["verdict"] in ("NOISE", "WEAK"),
      f"diff={st['diff']:.2f} pooled={st['pooled_sd']:.2f} -> {st['verdict']}")

# ---- 2. parsers ------------------------------------------------------------
lines_text = [
    "S166-PERF torch=2.14.1 stack=full model=/x",
    "PREFILL ms: median=35.94 all=['35.90', '35.94'] logits_shape=(1, 128, 151936) DIGEST abc123",
    "DECODE tokens=[1, 2, 3]",
    "DECODE ms/token: median=22.95 mean=23.01 throughput=43.41 tok/s (total 1449.5ms over 63 forwards; token#1 from prefill logits)",
    "GENERATE wall_ms=1477.3 tokens=64 tok/s=43.32",
    "GENERATE-TOKENS [12095, 13, 576]",
    "VERDICT: SA0166-PERF OK",
]
d, t = an.parse_run.__wrapped__ if hasattr(an.parse_run, "__wrapped__") else (None, None)
# parse_run reads from a path; emulate via a temp file
with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False,
                                 encoding="utf-8") as fh:
    fh.write("\n".join(lines_text))
    tmp = fh.name
vals, toks = an.parse_run(tmp)
os.unlink(tmp)
check("text prefill parsed", vals.get("text_prefill_ms") == 35.94, str(vals))
check("text decode parsed", vals.get("text_decode_toks") == 43.41)
check("text generate parsed", vals.get("text_generate_toks") == 43.32
      and vals.get("text_generate_wall_ms") == 1477.3)
check("text generate tokens captured", toks.get("generate") == "[12095, 13, 576]")

lines_vision = [
    "S2-VISION-TOWER wall_med=44.830ms wall_all=['44.8'] dev_med=44.0ms",
    "S3-PREFILL wall_med=65.630ms wall_all=[] dev_med=64.0ms first_tok=50712 DIGEST R1 deadbeef",
    "S5-DECODE ms/tok_med=19.342 throughput=51.69 tok/s (31 forwards, 600.1ms) tokens=[1]",
    "S6a-PREFILL4 wall_med=155.900ms dev_med=150.0ms",
    "S6b-SUMMARY total_ms_med=810.5 pages/s=4.82 page_wall_med=190.2ms tok/s=58.30",
    "REAL-TOKENS [50712, 1593, 151645]",
    "S6a-TOKENS [50712, 1593]",
    "VERDICT: SA0169-VISION-PERF OK",
]
with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False,
                                 encoding="utf-8") as fh:
    fh.write("\n".join(lines_vision))
    tmp = fh.name
vals, toks = an.parse_run(tmp)
os.unlink(tmp)
check("vision tower parsed", vals.get("vision_tower_ms") == 44.83)
check("vision prefill parsed", vals.get("vision_prefill_ms") == 65.63)
check("vision decode parsed", vals.get("vision_decode_toks") == 51.69)
check("vision prefill4 parsed", vals.get("vision_prefill4_ms") == 155.9)
check("vision pages/s parsed", vals.get("vision_pages_s") == 4.82)
check("vision real tokens", toks.get("real") == "[50712, 1593, 151645]")

lines_gemm = [
    "S167-PREFILL torch=2.14.1 suite=shapes",
    "PGEMM q_proj bf16 linear m=121 n=1536 k=1536 dev_us=48.2 tflops=1.21",
    "PGEMM down bf16 linear m=121 n=1536 k=8960 dev_us=180.5 tflops=18.4",
    "PGEMM lm_head fp32 linear m=121 n=151936 k=1536 dev_us=9000.1 tflops=0.6",
    "S167-PREFILL-DONE",
]
with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False,
                                 encoding="utf-8") as fh:
    fh.write("\n".join(lines_gemm))
    tmp = fh.name
vals, toks = an.parse_run(tmp)
os.unlink(tmp)
check("gemm q_proj bf16 parsed", vals.get("gemm_q_proj_bf16_linear_us") == 48.2)
check("gemm down bf16 parsed", vals.get("gemm_down_bf16_linear_us") == 180.5)
check("gemm fp32 parsed", vals.get("gemm_lm_head_fp32_linear_us") == 9000.1)

# ---- 3. end-to-end synthetic run dir ---------------------------------------
tmpdir = tempfile.mkdtemp(prefix="sa0172_selftest_")
runs = []
man = []
for axis, maker in (
    ("text", lambda i, s: lines_text),
    ("vision", lambda i, s: lines_vision),
):
    for stack, base in (("official", 30.0), ("full", 36.0)):
        for i in range(1, 16):
            # jitter per run so stddev > 0; full slower by a fixed amount
            jitter = ((i * 7 + (0 if stack == "official" else 3)) % 5 - 2) * 0.1
            body = maker(i, stack)
            if axis == "text":
                body = [ln.replace("median=35.94", f"median={base + jitter:.2f}")
                        .replace("throughput=43.41", f"throughput={50 - base / 2 + jitter:.2f}")
                        .replace("tok/s=43.32", f"tok/s={50 - base / 2 + jitter:.2f}")
                        for ln in body]
            log = os.path.join(tmpdir, f"{axis}_meas_{stack}_{i:02d}.log")
            with open(log, "w", encoding="utf-8") as fh:
                fh.write("\n".join(body))
            man.append(f"{axis}\tmeas\t{stack}\t{i}\t0\t30\t45\t{log}")
            runs.append(log)
# gemm logs
for stack, base in (("official", 100.0), ("full", 180.0)):
    for i in range(1, 16):
        jitter = ((i * 3) % 5 - 2) * 0.5
        body = [f"PGEMM {fam} bf16 linear m=121 n=1536 k=1536 "
                f"dev_us={base + jitter + 10 * k:.1f} tflops=1.0"
                for k, fam in enumerate(("q_proj", "k_proj", "down", "lm_head"))]
        log = os.path.join(tmpdir, f"gemm_meas_{stack}_{i:02d}.log")
        with open(log, "w", encoding="utf-8") as fh:
            fh.write("\n".join(body))
        man.append(f"gemm\tmeas\t{stack}\t{i}\t0\t15\t44\t{log}")

with open(os.path.join(tmpdir, "manifest.tsv"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(man) + "\n")
with open(os.path.join(tmpdir, "env.csv"), "w", encoding="utf-8") as fh:
    fh.write("pre-test,1,2026-12-19T00:00:00,45,1980,8001,20,10,100\n"
             "post-test,2,2026-12-19T00:01:00,47,1980,8001,25,12,120\n")

data, tokens, manifest = an.load_run_dir(tmpdir)
report = an.build_report(tmpdir, data, tokens, manifest)
check("report non-trivial", len(report) > 2000, f"{len(report)} chars")
check("report has text table", "text_prefill" in report or "文本 prefill" in report)
check("report has gemm table", "lm_head" in report)
check("report token gate AGREE", "AGREE" in report)
check("report has SIGNAL for big gap", "SIGNAL" in report)

# cleanup
import shutil
shutil.rmtree(tmpdir)

print()
if fails:
    print(f"SELFTEST FAIL: {len(fails)}: {fails}")
    sys.exit(1)
print("SELFTEST ALL OK")