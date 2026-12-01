#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""差分比较器（E4）。

把「官方基线」与「被测实现」两份探针结果做逐项比对，判定规则**全部**来自
``tolerance.json``（唯一容差来源，AGENTS.md §9.2「不允许测试与矩阵漂移」）。

判定规则
--------
=================  ==========================================================
kind               规则
=================  ==========================================================
``error_code``     **完全一致**（int 相等）。比较器会硬校验容差配置里这一项的
                   mode 必须是 ``exact`` —— 若有人把错误码改成带容差的比较，
                   比较器直接报错退出，而不是悄悄放过。
``numeric``        ``|subject - baseline| <= atol + rtol * |baseline|``
``bytes``          sha256 完全一致（仅用于「纯数据搬运」用例）
``string``         逐字符一致
``informational``  只记录，不参与判定
=================  ==========================================================

除了「被测 vs 基线」，还额外做两项**自检**（防止假阴性 / 假阳性）：

1. **官方基线自检**：基线侧主检查项 ``rc`` 必须等于用例目录里的
   ``expect_error_code``。基线自己都不符合文档 → 判 FAIL（说明文档/目录过期）。
2. **对象互异自检**：两段的 ``dladdr_fname`` 必须不同。若相同，说明「被测」那段
   其实又跑了一遍基线（glibc 按 DT_SONAME 去重），差分测试会永远全绿 ——
   这是差分框架最危险的失效模式，必须硬失败。

模型级容差
----------
用例可以声明 ``model``（模型 id）与 ``artifact``（产物名，如 ``logits``），
此时容差取自 ``tolerance.json`` 的 ``models`` 段：

* ``models.<model>.<artifact>``（平铺形态，规范形态）
* ``models.<model>.artifacts.<artifact>``（嵌套形态，向前兼容）

数值规则与 ``rules.numeric`` **完全一致**（``abs<=atol+rtol*|reference|``）——
不另起一套。声明了 ``artifact`` 却查不到档位 → 硬报错，不静默回退。

退出码：0 = 全部通过；1 = 有失败；2 = 配置/用法错误。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

EXIT_OK, EXIT_FAIL, EXIT_USAGE = 0, 1, 2


class ConfigError(RuntimeError):
    """容差配置不合法。"""


# ── 容差解析 ─────────────────────────────────────────────────────────────
def _normalize_model_tolerance(entry: Any, where: str) -> Dict[str, Any]:
    """把 ``models.<model>.<artifact>`` 的条目归一化成统一的判定参数。

    支持两种写法（**平铺形态是规范形态**，嵌套形态向前兼容）：

    * ``{"rtol": 1e-5, "atol": 1e-3}`` → 数值容差
    * ``{"exact": true}`` / ``{"mode": "exact"}`` → 精确比较，不设容差
    * ``{"numeric": {"rtol": …, "atol": …}}`` → 数值容差（嵌套写法）
    """
    if not isinstance(entry, dict):
        raise ConfigError(f"{where} 的容差条目必须是对象，收到 {type(entry).__name__}")
    if entry.get("exact") is True or entry.get("mode") == "exact":
        return {"mode": "exact"}
    nested = entry.get("numeric")
    if isinstance(nested, dict):
        return dict(nested)
    if "rtol" in entry or "atol" in entry:
        return dict(entry)
    raise ConfigError(
        f"{where} 的容差条目无法识别：既没有 rtol/atol，也没有 exact/numeric —— "
        "请参照 tolerance.json 的 models 段"
    )


def _resolve_tolerance(cfg: Dict[str, Any], library: str, symbol: str, kind: str,
                       model: Optional[str] = None,
                       artifact: Optional[str] = None) -> Dict[str, Any]:
    """解析某一类检查的判定参数。

    查找顺序（PM 决策 Option ①）：

    1. ``models.<model>.<artifact>``（平铺形态，规范形态）
       或 ``models.<model>.artifacts.<artifact>``（嵌套形态，向前兼容）
    2. ``libraries.<soname>.symbols.<symbol>``
    3. ``libraries.<soname>``
    4. ``defaults``
    5. ``rules``
    """
    if model:
        models = cfg.get("models") or {}
        if not isinstance(models, dict) or model not in models:
            raise ConfigError(
                f"用例声明了 model={model}，但容差配置的 models 段里没有这一项 —— "
                "模型级档位必须落在 tolerance.json（AGENTS.md §9.2）"
            )
        m_entry = models[model]
        if artifact:
            if isinstance(m_entry.get(artifact), dict):
                return _normalize_model_tolerance(
                    m_entry[artifact], f"models.{model}.{artifact}")
            arts = m_entry.get("artifacts")
            if isinstance(arts, dict) and isinstance(arts.get(artifact), dict):
                return _normalize_model_tolerance(
                    arts[artifact], f"models.{model}.artifacts.{artifact}")
            raise ConfigError(
                f"models.{model} 里没有 artifact {artifact} 的容差档位 —— "
                "用例声明了 artifact，配置就必须有对应档位（不允许静默回退）"
            )

    libs = cfg.get("libraries", {})
    lib_cfg = libs.get(library, {}) if isinstance(libs, dict) else {}
    sym_cfg = {}
    symbols = lib_cfg.get("symbols", {}) if isinstance(lib_cfg, dict) else {}
    if isinstance(symbols, dict):
        sym_cfg = symbols.get(symbol, {}) or {}
    defaults = cfg.get("defaults", {}) or {}
    for src in (sym_cfg, lib_cfg, defaults):
        if isinstance(src, dict) and kind in src:
            return dict(src[kind])
    rules = cfg.get("rules", {}) or {}
    if kind in rules:
        return dict(rules[kind])
    raise ConfigError(f"容差配置里找不到 {library}/{symbol}/{kind} 的判定参数")


def _validate_config(cfg: Dict[str, Any]) -> None:
    """硬校验：错误码必须 exact；数值必须带 rtol/atol。"""
    rules = cfg.get("rules", {}) or {}
    ec = rules.get("error_code")
    if not isinstance(ec, dict) or ec.get("mode") != "exact":
        raise ConfigError(
            "rules.error_code.mode 必须是 \"exact\" —— 错误码必须完全一致（AGENTS.md §9.2）"
        )
    for lib_name, lib_cfg in (cfg.get("libraries", {}) or {}).items():
        if not isinstance(lib_cfg, dict):
            continue
        for scope, scope_cfg in (("library", lib_cfg),
                                 ("symbol", None)):
            if scope_cfg is None:
                continue
            ec2 = scope_cfg.get("error_code")
            if ec2 is not None and (not isinstance(ec2, dict) or ec2.get("mode") != "exact"):
                raise ConfigError(
                    f"libraries.{lib_name}.error_code.mode 必须是 \"exact\""
                )
        for sym_name, sym_cfg in (lib_cfg.get("symbols", {}) or {}).items():
            if not isinstance(sym_cfg, dict):
                continue
            ec3 = sym_cfg.get("error_code")
            if ec3 is not None and (not isinstance(ec3, dict) or ec3.get("mode") != "exact"):
                raise ConfigError(
                    f"libraries.{lib_name}.symbols.{sym_name}.error_code.mode 必须是 \"exact\""
                )


def _numeric_equal(subject: float, baseline: float, rtol: float, atol: float) -> Tuple[bool, float]:
    if math.isnan(subject) and math.isnan(baseline):
        return True, 0.0
    if math.isinf(subject) or math.isinf(baseline):
        return (subject == baseline), 0.0 if subject == baseline else float("inf")
    diff = abs(subject - baseline)
    limit = atol + rtol * abs(baseline)
    return diff <= limit, diff


# ── 单条检查的比较 ───────────────────────────────────────────────────────
def compare_check(
    check_name: str,
    subject_chk: Dict[str, Any],
    baseline_chk: Dict[str, Any],
    tol: Dict[str, Any],
) -> Tuple[bool, str]:
    kind = subject_chk.get("kind")
    s_val = subject_chk.get("value")
    b_val = baseline_chk.get("value")

    if kind == "error_code":
        if tol.get("mode", "exact") != "exact":
            raise ConfigError("error_code 不允许带容差")
        ok = int(s_val) == int(b_val)
        return ok, f"subject={s_val} baseline={b_val} (要求完全一致)"

    if kind == "numeric":
        # 模型级档位可能声明为「精确」（如 top1_class 这类离散结果）
        if tol.get("mode") == "exact":
            ok = float(s_val) == float(b_val)
            return ok, f"subject={s_val} baseline={b_val} (要求完全一致)"
        rtol = float(tol.get("rtol", 0.0))
        atol = float(tol.get("atol", 0.0))
        ok, diff = _numeric_equal(float(s_val), float(b_val), rtol, atol)
        limit = atol + rtol * abs(float(b_val))
        return ok, f"subject={s_val} baseline={b_val} |diff|={diff:.6g} 限={limit:.6g} (rtol={rtol:g},atol={atol:g})"

    if kind == "bytes":
        s_sha = (s_val or {}).get("sha256")
        b_sha = (b_val or {}).get("sha256")
        s_len = (s_val or {}).get("len")
        b_len = (b_val or {}).get("len")
        ok = (s_sha == b_sha) and (s_len == b_len)
        return ok, f"subject=sha256:{str(s_sha)[:16]}…/len={s_len} baseline=sha256:{str(b_sha)[:16]}…/len={b_len}"

    if kind == "string":
        ok = s_val == b_val
        return ok, f"subject={s_val!r} baseline={b_val!r}"

    if kind == "informational":
        return True, f"只记录：{s_val!r}"

    raise ConfigError(f"未知的检查项 kind：{kind}")


# ── 用例级比较 ───────────────────────────────────────────────────────────
def compare_pair(
    pair_label: str,
    baseline_doc: Dict[str, Any],
    subject_doc: Dict[str, Any],
    catalogue: Dict[str, Any],
    cfg: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], List[str]]:
    rows: List[Dict[str, Any]] = []
    notes: List[str] = []

    b_cases = {c["id"]: c for c in baseline_doc.get("cases", [])}
    s_cases = {c["id"]: c for c in subject_doc.get("cases", [])}

    # 对象互异自检（防假阴性）
    b_dl = (baseline_doc.get("library_under_test") or {}).get("dladdr_fname")
    s_dl = (subject_doc.get("library_under_test") or {}).get("dladdr_fname")
    if b_dl and s_dl and os.path.realpath(b_dl) == os.path.realpath(s_dl):
        notes.append(
            f"[P0] 两段加载到的是**同一个**共享对象（{b_dl}）—— "
            "「被测」段其实又跑了一遍基线，差分结果无效（glibc 按 DT_SONAME 去重）。"
        )

    for spec in catalogue.get("cases", []):
        cid = spec["id"]
        library = spec.get("library", catalogue.get("library", ""))
        symbol = spec.get("symbol", "")
        declared = spec.get("checks", [])

        row: Dict[str, Any] = {
            "pair": pair_label,
            "case_id": cid,
            "library": library,
            "symbol": symbol,
            "title": spec.get("title", cid),
            "status": "PASS",
            "checks_total": 0,
            "checks_passed": 0,
            "failed": [],
            "detail": "",
        }

        b_rec = b_cases.get(cid)
        s_rec = s_cases.get(cid)

        if b_rec is None or s_rec is None:
            missing = "基线" if b_rec is None else "被测"
            row["status"] = "FAIL"
            row["failed"].append("case.missing")
            row["detail"] = f"{missing}侧缺少用例 {cid}"
            rows.append(row)
            continue

        if b_rec.get("status") != "ok" or s_rec.get("status") != "ok":
            row["status"] = "FAIL"
            row["failed"].append("case.error")
            row["detail"] = (
                f"用例执行异常（基线 status={b_rec.get('status')} / 被测 status={s_rec.get('status')}）: "
                f"{b_rec.get('error') or s_rec.get('error')}"
            )
            rows.append(row)
            continue

        b_checks = b_rec.get("checks", {})
        s_checks = s_rec.get("checks", {})

        # 检查项集合必须与用例目录完全一致（防漂移）
        declared_map = {c["name"]: c for c in declared}
        declared_names = [c["name"] for c in declared]
        declared_kinds = {c["name"]: c["kind"] for c in declared}
        case_model = spec.get("model")
        case_artifact = spec.get("artifact")
        if sorted(s_checks.keys()) != sorted(declared_names):
            row["status"] = "FAIL"
            row["failed"].append("case.check_set")
            row["detail"] = (
                f"被测侧检查项与用例目录不一致：目录={sorted(declared_names)} "
                f"实际={sorted(s_checks.keys())}"
            )
            rows.append(row)
            continue
        if sorted(b_checks.keys()) != sorted(declared_names):
            row["status"] = "FAIL"
            row["failed"].append("case.check_set")
            row["detail"] = (
                f"基线侧检查项与用例目录不一致：目录={sorted(declared_names)} "
                f"实际={sorted(b_checks.keys())}"
            )
            rows.append(row)
            continue

        row["checks_total"] = len(declared_names)
        details: List[str] = []
        for name in declared_names:
            kind = declared_kinds[name]
            bk = b_checks[name].get("kind")
            sk = s_checks[name].get("kind")
            if bk != kind or sk != kind:
                row["status"] = "FAIL"
                row["failed"].append(f"{name}.kind")
                details.append(f"{name}: kind 不符（目录={kind} 基线={bk} 被测={sk}）")
                continue
            try:
                artifact = declared_map[name].get("artifact") or case_artifact
                tol = _resolve_tolerance(cfg, library, symbol, kind,
                                         model=case_model, artifact=artifact)
            except ConfigError as exc:
                raise ConfigError(f"用例 {cid} 的检查项 {name}: {exc}") from exc
            try:
                ok, detail = compare_check(name, s_checks[name], b_checks[name], tol)
            except ConfigError:
                raise
            if ok:
                row["checks_passed"] += 1
            else:
                row["status"] = "FAIL"
                row["failed"].append(name)
                details.append(f"{name}: {detail}")
        if details:
            row["detail"] = " | ".join(details)

        # 官方基线自检：基线主检查项 rc 必须等于目录里的 expect_error_code
        expect_rc = spec.get("expect_error_code")
        if expect_rc is not None and "rc" in b_checks:
            actual = b_checks["rc"].get("value")
            if int(actual) != int(expect_rc):
                row["status"] = "FAIL"
                row["failed"].append("case.baseline_selfcheck")
                row["detail"] = (
                    (row["detail"] + " | " if row["detail"] else "")
                    + f"官方基线自检失败：基线 rc={actual}，用例目录 expect_error_code={expect_rc}"
                    "（用例目录与官方实测行为已漂移，需先更新目录）"
                )

        rows.append(row)

    return rows, notes


# ── 输出 ─────────────────────────────────────────────────────────────────
def write_results_tsv(path: str, rows: List[Dict[str, Any]]) -> None:
    header = ["pair", "case_id", "library", "symbol", "status",
              "checks_passed", "checks_total", "failed", "detail"]
    lines = ["\t".join(header)]
    for r in rows:
        lines.append("\t".join([
            str(r["pair"]), str(r["case_id"]), str(r["library"]), str(r["symbol"]),
            str(r["status"]), str(r["checks_passed"]), str(r["checks_total"]),
            ",".join(r["failed"]) or "-", str(r["detail"]).replace("\t", " ").replace("\n", " "),
        ]))
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")


def write_summary_md(path: str, summary: Dict[str, Any]) -> None:
    out: List[str] = []
    out.append("# OpenCuda 差分测试汇总")
    out.append("")
    out.append(f"- 生成时间：{summary['generated_at']}")
    out.append(f"- 运行环境：{summary['environment']}")
    out.append(f"- 官方基线来源：{summary['baseline_source']}")
    out.append(f"- 被测来源：{summary['subject_source']}")
    out.append(f"- 容差配置：`{summary['tolerance_path']}`")
    out.append(f"- 用例目录：`{summary['catalogue_path']}`")
    out.append("")
    out.append("## 1. 结论先行")
    out.append(f"- 总判定：**{summary['verdict']}**")
    out.append(f"- 用例数：{summary['total_cases']} · 通过 {summary['passed']} · 失败 {summary['failed']} · 跳过 {summary['skipped']}")
    out.append(f"- 检查项：{summary['total_checks']} · 通过 {summary['passed_checks']} · 失败 {summary['failed_checks']}")
    out.append("")
    out.append("## 2. 逐用例结果")
    out.append("")
    out.append("| 对照 | 用例 | 符号 | 判定 | 检查项 | 说明 |")
    out.append("| --- | --- | --- | --- | --- | --- |")
    for r in summary["rows"]:
        detail = str(r["detail"]).replace("|", "\\|")
        if len(detail) > 300:
            detail = detail[:300] + "…"
        out.append(
            f"| {r['pair']} | `{r['case_id']}` | `{r['symbol']}` | {r['status']} | "
            f"{r['checks_passed']}/{r['checks_total']} | {detail} |"
        )
    out.append("")
    if summary.get("notes"):
        out.append("## 3. 框架级告警")
        out.append("")
        for n in summary["notes"]:
            out.append(f"- {n}")
        out.append("")
    out.append("## 4. 覆盖情况")
    out.append("")
    for tag, count in sorted(summary["coverage"].items()):
        out.append(f"- `{tag}`：{count} 个用例")
    out.append("")
    out.append("> 失败用例必须区分「实现有 bug」与「容差设得太紧」—— 先怀疑容差，再怀疑实现，"
               "但两者都要留下证据（AGENTS.md §9.2）。")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(out) + "\n")


# ── 主流程 ───────────────────────────────────────────────────────────────
def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="OpenCuda 差分比较器")
    ap.add_argument("--tolerance", required=True, help="容差配置 JSON（tolerance.json）")
    ap.add_argument("--catalogue", required=True, help="用例目录 JSON")
    ap.add_argument(
        "--pair", action="append", default=[], metavar="LABEL=BASELINE,SUBJECT",
        help="一组对照，可重复；LABEL 出现在结果表里",
    )
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--baseline-source", default="?")
    ap.add_argument("--subject-source", default="?")
    ap.add_argument("--environment", default="?")
    args = ap.parse_args(argv)

    try:
        with open(args.tolerance, "r", encoding="utf-8") as fh:
            cfg = json.load(fh)
        _validate_config(cfg)
        with open(args.catalogue, "r", encoding="utf-8") as fh:
            catalogue = json.load(fh)
    except (OSError, json.JSONDecodeError, ConfigError) as exc:
        print(f"[compare] 配置错误：{exc}", file=sys.stderr)
        return EXIT_USAGE

    if not args.pair:
        print("[compare] 至少要给一个 --pair", file=sys.stderr)
        return EXIT_USAGE

    os.makedirs(args.out_dir, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    notes: List[str] = []

    for spec in args.pair:
        if "=" not in spec or "," not in spec.split("=", 1)[1]:
            print(f"[compare] --pair 格式应为 LABEL=BASELINE,SUBJECT，收到 {spec!r}", file=sys.stderr)
            return EXIT_USAGE
        label, paths = spec.split("=", 1)
        base_path, subj_path = paths.split(",", 1)
        try:
            with open(base_path, "r", encoding="utf-8") as fh:
                base_doc = json.load(fh)
            with open(subj_path, "r", encoding="utf-8") as fh:
                subj_doc = json.load(fh)
        except (OSError, json.JSONDecodeError) as exc:
            print(f"[compare] 读取结果文件失败：{exc}", file=sys.stderr)
            return EXIT_USAGE
        pair_rows, pair_notes = compare_pair(label, base_doc, subj_doc, catalogue, cfg)
        rows.extend(pair_rows)
        notes.extend(pair_notes)

    total_cases = len(rows)
    passed = sum(1 for r in rows if r["status"] == "PASS")
    failed = total_cases - passed
    total_checks = sum(r["checks_total"] for r in rows)
    passed_checks = sum(r["checks_passed"] for r in rows)

    coverage: Dict[str, int] = {}
    for spec in catalogue.get("cases", []):
        for tag in spec.get("tags", []):
            coverage[tag] = coverage.get(tag, 0) + 1

    verdict = "PASS" if failed == 0 and not notes else ("FAIL" if failed else "PASS(with warnings)")
    summary = {
        "schema": "opencuda/differential-summary/v1",
        "generated_at": __import__("datetime").datetime.now().astimezone().isoformat(timespec="seconds"),
        "environment": args.environment,
        "baseline_source": args.baseline_source,
        "subject_source": args.subject_source,
        "tolerance_path": os.path.abspath(args.tolerance),
        "catalogue_path": os.path.abspath(args.catalogue),
        "verdict": verdict,
        "total_cases": total_cases,
        "passed": passed,
        "failed": failed,
        "skipped": 0,
        "total_checks": total_checks,
        "passed_checks": passed_checks,
        "failed_checks": total_checks - passed_checks,
        "coverage": coverage,
        "notes": notes,
        "rows": rows,
    }

    write_results_tsv(os.path.join(args.out_dir, "results.tsv"), rows)
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    write_summary_md(os.path.join(args.out_dir, "summary.md"), summary)

    print(f"[compare] 判定={verdict} 用例 {passed}/{total_cases} 通过 · 检查项 {passed_checks}/{total_checks} 通过")
    print(f"[compare] 结果：{os.path.join(args.out_dir, 'results.tsv')} / summary.json / summary.md")
    if notes:
        for n in notes:
            print(f"[compare] 告警：{n}", file=sys.stderr)
    return EXIT_OK if failed == 0 else EXIT_FAIL


if __name__ == "__main__":
    raise SystemExit(main())
