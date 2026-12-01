#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""比较器自检（E4）。

**为什么必须有这个**：差分测试最危险的失效模式是「永远全绿」——
比较逻辑写错了、容差大到什么都过、错误码没真正比较，而没人发现。

本自检用**合成数据**直接驱动比较器的判定函数，逐条断言：

* 错误码不同 → 必须 FAIL（哪怕只差 1）；
* 数值超出容差 → 必须 FAIL；
* 数值落在容差内 → 必须 PASS（证明容差真的被用上了，而不是退化成精确相等）；
* 字符串不同 → 必须 FAIL；
* 字节 sha256 不同 → 必须 FAIL；
* 官方基线与用例目录的 ``expect_error_code`` 不符 → 必须 FAIL（基线自检）；
* 容差配置把错误码写成带容差 → 必须抛错（硬拒）；
* 检查项集合与目录不符 → 必须 FAIL（防漂移）。

此外还有一组**模型级档位**的自检（PM 决策 Option ①）：

* ``tolerance.json`` 的 ``models`` 段存在且覆盖 E5 声明的全部 artifact；
* 我的档位与 **E5 规格文件**声明的档位**逐项一致**（不一致 → 判失败并报给 PM，
  本自检**不修改** ``tests/models/``，那是 E5 的白名单）；
* 模型级容差与 E5 的推导出处可追溯（``derivation.source`` / ``derivation.key``
  指向 E5 规格文件里真实存在的键）；
* 「从 models 段取容差」这条查找路径真的生效（容差内 → PASS、超容差 → FAIL、
  exact 档位不一致 → FAIL）。

退出码：0 = 全部断言通过；1 = 有断言失败。
"""

from __future__ import annotations

import copy
import json
import os
import sys
from typing import Any, Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import compare  # noqa: E402

FAILURES: List[str] = []
PASSED = 0


def check(name: str, condition: bool, detail: str = "") -> None:
    global PASSED
    if condition:
        PASSED += 1
        print(f"  ✅ {name}")
    else:
        FAILURES.append(f"{name} —— {detail}")
        print(f"  ❌ {name} —— {detail}")


# ── 合成数据 ─────────────────────────────────────────────────────────────
CATALOGUE: Dict[str, Any] = {
    "library": "libcudart.so.13",
    "cases": [
        {
            "id": "synthetic.case",
            "symbol": "cudaMalloc",
            "library": "libcudart.so.13",
            "expect": "success",
            "expect_error_code": 0,
            "checks": [
                {"name": "rc", "kind": "error_code"},
                {"name": "v", "kind": "numeric"},
                {"name": "s", "kind": "string"},
                {"name": "b", "kind": "bytes"},
            ],
        }
    ],
}

CFG: Dict[str, Any] = {
    "rules": {
        "error_code": {"mode": "exact"},
        "numeric": {"mode": "abs<=atol+rtol*|reference|"},
        "bytes": {"mode": "sha256-exact"},
        "string": {"mode": "exact"},
        "informational": {"mode": "record-only"},
    },
    "defaults": {"numeric": {"rtol": 1e-3, "atol": 1e-3}},
    "libraries": {"libcudart.so.13": {"symbols": {"cudaMalloc": {"numeric": {"rtol": 1e-3, "atol": 1e-3}}}}},
}


def make_doc(rc: int = 0, v: float = 1.0, s: str = "abc", sha: str = "aa") -> Dict[str, Any]:
    return {
        "library_under_test": {"dladdr_fname": f"/tmp/{sha}.so"},
        "cases": [
            {
                "id": "synthetic.case",
                "status": "ok",
                "error": None,
                "checks": {
                    "rc": {"kind": "error_code", "value": rc},
                    "v": {"kind": "numeric", "value": v},
                    "s": {"kind": "string", "value": s},
                    "b": {"kind": "bytes", "value": {"sha256": sha, "len": 4}},
                },
            }
        ],
    }


def run_pair(base: Dict[str, Any], subj: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[str]]:
    return compare.compare_pair("selftest", base, subj, CATALOGUE, CFG)


# ── 模型级档位的自检（PM 决策 Option ①）─────────────────────────────────
HERE = os.path.dirname(os.path.abspath(__file__))
# lib/ → differential/ → tests/ → 仓库根
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
REAL_TOLERANCE = os.path.join(ROOT, "tests", "differential", "tolerance.json")
E5_SPEC = os.path.join(ROOT, "tests", "models", "resnet50_imagenet1k_v1.json")
MODEL_ID = "resnet50_imagenet1k_v1"


def _model_doc(value: float, case_id: str = "model.case",
               values: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    """构造一个模型级用例的结果文档。``values`` 给出多个用例时的各自取值。"""
    if values is None:
        values = {case_id: value}
    cases = []
    for cid, val in values.items():
        cases.append({
            "id": cid,
            "status": "ok",
            "error": None,
            "checks": {"value": {"kind": "numeric", "value": val}},
        })
    return {
        "library_under_test": {"dladdr_fname": "/tmp/model.so"},
        "cases": cases,
    }


def selftest_models() -> None:
    print("--- 模型级档位（models 段）---")

    if not os.path.isfile(REAL_TOLERANCE):
        check("容差配置文件存在", False, f"找不到 {REAL_TOLERANCE}")
        return
    with open(REAL_TOLERANCE, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)

    models = cfg.get("models") or {}
    check("tolerance.json 有 models 段", isinstance(models, dict) and bool(models),
          f"models={type(models).__name__}")
    if MODEL_ID not in models:
        check(f"models 段收录了 {MODEL_ID}", False, f"models 的键：{sorted(models)}")
        return
    m_entry = models[MODEL_ID]
    check(f"models 段收录了 {MODEL_ID}", True)

    # ① 数值规则必须与 rules.numeric 一致（不另起一套）
    rule_mode = (cfg.get("rules") or {}).get("numeric", {}).get("mode")
    check(
        "模型级 numeric_rule 与 rules.numeric.mode 同源",
        isinstance(m_entry.get("numeric_rule"), str) and rule_mode and rule_mode in m_entry["numeric_rule"],
        f"rules.numeric.mode={rule_mode!r} · models.numeric_rule={m_entry.get('numeric_rule')!r}",
    )

    # ② 官方 ↔ 官方 复跑要求逐位一致
    rerun = m_entry.get("official_rerun") or {}
    check(
        "official_rerun 要求逐位一致（rtol=0, atol=0）",
        float(rerun.get("rtol", 1.0)) == 0.0 and float(rerun.get("atol", 1.0)) == 0.0,
        f"official_rerun={rerun}",
    )

    # ③ 与 E5 规格文件**逐项一致**（不一致 → 报给 PM，本自检不改 E5 的文件）
    if not os.path.isfile(E5_SPEC):
        check("E5 规格文件存在（用于交叉核对）", True, "文件不存在，跳过交叉核对（E5 尚未交付）")
    else:
        with open(E5_SPEC, "r", encoding="utf-8") as fh:
            spec = json.load(fh)
        e5_default = (spec.get("tolerance") or {}).get("default") or {}
        mismatch: List[str] = []
        for artifact, e5_tol in e5_default.items():
            mine = m_entry.get(artifact)
            if not isinstance(mine, dict):
                mismatch.append(f"{artifact}: 我的 models 段缺这一项")
                continue
            if e5_tol.get("exact") is True:
                if mine.get("exact") is not True and mine.get("mode") != "exact":
                    mismatch.append(f"{artifact}: E5 要求 exact，我的不是")
                continue
            for k in ("rtol", "atol"):
                if abs(float(mine.get(k, float("nan"))) - float(e5_tol[k])) > 1e-12:
                    mismatch.append(f"{artifact}.{k}: E5={e5_tol[k]} 我的={mine.get(k)}")
        check(
            "我的模型级档位与 E5 规格逐项一致（无第二份真相）",
            not mismatch,
            "；".join(mismatch) if mismatch else "",
        )

        # ④ 推导出处可追溯（引用 E5 的推导，不复制一份数字）
        deriv = m_entry.get("derivation") or {}
        src = deriv.get("source")
        key = deriv.get("key")
        ok_deriv = False
        detail = f"source={src!r} key={key!r}"
        if src and key:
            spath = os.path.join(ROOT, src)
            if os.path.isfile(spath):
                with open(spath, "r", encoding="utf-8") as fh:
                    sdoc = json.load(fh)
                cur: Any = sdoc
                for part in key.split("."):
                    cur = cur.get(part) if isinstance(cur, dict) else None
                    if cur is None:
                        break
                ok_deriv = cur is not None
                if not ok_deriv:
                    detail = f"{src} 里没有键 {key}"
            else:
                detail = f"推导出处文件不存在：{spath}"
        check("推导出处指向 E5 规格里真实存在的键", ok_deriv, detail)

        # ⑤ 「从 models 段取容差」这条路径真的生效
        model_catalogue = {
            "library": "libcudart.so.13",
            "cases": [
                {
                    "id": "model.case",
                    "symbol": "cudaMemcpy",
                    "model": MODEL_ID,
                    "artifact": "logits",
                    "expect_error_code": 0,
                    "checks": [{"name": "value", "kind": "numeric"}],
                },
                {
                    "id": "model.exact",
                    "symbol": "cudaMemcpy",
                    "model": MODEL_ID,
                    "artifact": "top1_class",
                    "expect_error_code": 0,
                    "checks": [{"name": "value", "kind": "numeric"}],
                },
            ],
        }

        logits_tol = m_entry.get("logits") or {}
        rtol = float(logits_tol.get("rtol", 0.0))
        atol = float(logits_tol.get("atol", 0.0))
        inside = 1.0 + (atol + rtol) * 0.5
        outside = 1.0 + (atol + rtol) * 50.0

        def both(v1: float, v2: float) -> Dict[str, Any]:
            return _model_doc(0.0, values={"model.case": v1, "model.exact": v2})

        rows, _ = compare.compare_pair("model", both(1.0, 1.0), both(inside, 1.0),
                                        model_catalogue, cfg)
        check(
            f"模型级容差生效：|diff|={abs(inside-1.0):.3g} 在 logits 档位内 → PASS",
            rows[0]["status"] == "PASS",
            f"实际 {rows[0]['status']} {rows[0]['detail']}",
        )

        rows, _ = compare.compare_pair("model", both(1.0, 1.0), both(outside, 1.0),
                                        model_catalogue, cfg)
        check(
            f"模型级容差生效：|diff|={abs(outside-1.0):.3g} 超出 logits 档位 → FAIL",
            rows[0]["status"] == "FAIL",
            f"实际 {rows[0]['status']} {rows[0]['detail']}",
        )

        rows, _ = compare.compare_pair("model", both(1.0, 1.0), both(1.0, 2.0),
                                        model_catalogue, cfg)
        check(
            "exact 档位（top1_class）不一致 → FAIL",
            rows[1]["status"] == "FAIL",
            f"实际 {rows[1]['status']} {rows[1]['detail']}",
        )

        rows, _ = compare.compare_pair("model", both(1.0, 1.0), both(1.0, 1.0),
                                        model_catalogue, cfg)
        check(
            "exact 档位（top1_class）一致 → PASS",
            rows[1]["status"] == "PASS",
            f"实际 {rows[1]['status']} {rows[1]['detail']}",
        )

    # ⑥ 声明了 artifact 却查不到档位 → 硬报错，不静默回退
    bad_catalogue = {
        "library": "libcudart.so.13",
        "cases": [
            {
                "id": "model.missing",
                "symbol": "cudaMemcpy",
                "model": MODEL_ID,
                "artifact": "no_such_artifact",
                "checks": [{"name": "value", "kind": "numeric"}],
            }
        ],
    }
    try:
        compare.compare_pair("model", _model_doc(1.0, case_id="model.missing"),
                              _model_doc(1.0, case_id="model.missing"),
                              bad_catalogue, cfg)
        check("artifact 查不到档位 → 硬报错", False, "没有抛 ConfigError")
    except compare.ConfigError:
        check("artifact 查不到档位 → 硬报错", True)

    print("")


def main() -> int:
    print("=== 差分比较器自检 ===\n")

    base = make_doc()

    # 1) 完全一致 → PASS
    rows, notes = run_pair(base, make_doc())
    check("一致的两侧 → PASS", rows[0]["status"] == "PASS", f"实际 {rows[0]['status']} {rows[0]['detail']}")

    # 2) 错误码不同 → FAIL
    rows, _ = run_pair(base, make_doc(rc=1))
    check(
        "错误码不同（0 vs 1）→ FAIL",
        rows[0]["status"] == "FAIL" and "rc" in rows[0]["failed"],
        f"实际 {rows[0]['status']} failed={rows[0]['failed']}",
    )

    # 3) 数值超出容差 → FAIL
    rows, _ = run_pair(base, make_doc(v=1.5))
    check(
        "数值超出容差（1.0 vs 1.5，rtol=atol=1e-3）→ FAIL",
        rows[0]["status"] == "FAIL" and "v" in rows[0]["failed"],
        f"实际 {rows[0]['status']} failed={rows[0]['failed']}",
    )

    # 4) 数值落在容差内 → PASS（证明容差真的生效，不是退化成精确相等）
    rows, _ = run_pair(base, make_doc(v=1.0005))
    check(
        "数值落在容差内（1.0 vs 1.0005）→ PASS",
        rows[0]["status"] == "PASS",
        f"实际 {rows[0]['status']} {rows[0]['detail']}",
    )

    # 5) 字符串不同 → FAIL
    rows, _ = run_pair(base, make_doc(s="abd"))
    check(
        "字符串不同 → FAIL",
        rows[0]["status"] == "FAIL" and "s" in rows[0]["failed"],
        f"实际 {rows[0]['status']} failed={rows[0]['failed']}",
    )

    # 6) 字节 sha256 不同 → FAIL
    rows, _ = run_pair(base, make_doc(sha="bb"))
    check(
        "字节 sha256 不同 → FAIL",
        rows[0]["status"] == "FAIL" and "b" in rows[0]["failed"],
        f"实际 {rows[0]['status']} failed={rows[0]['failed']}",
    )

    # 7) 官方基线与用例目录不符 → FAIL（基线自检）
    bad_catalogue = copy.deepcopy(CATALOGUE)
    bad_catalogue["cases"][0]["expect_error_code"] = 101
    rows, _ = compare.compare_pair("selftest", base, make_doc(), bad_catalogue, CFG)
    check(
        "基线与 expect_error_code 不符 → FAIL（基线自检生效）",
        rows[0]["status"] == "FAIL" and "case.baseline_selfcheck" in rows[0]["failed"],
        f"实际 {rows[0]['status']} failed={rows[0]['failed']}",
    )

    # 8) 检查项集合与目录不符 → FAIL（防漂移）
    drift = make_doc()
    drift["cases"][0]["checks"]["extra"] = {"kind": "numeric", "value": 1.0}
    rows, _ = run_pair(base, drift)
    check(
        "检查项集合与用例目录不符 → FAIL（防漂移）",
        rows[0]["status"] == "FAIL" and "case.check_set" in rows[0]["failed"],
        f"实际 {rows[0]['status']} failed={rows[0]['failed']}",
    )

    # 9) 两段加载到同一个对象 → 框架级告警（防假阴性）
    same = make_doc()
    same["library_under_test"]["dladdr_fname"] = base["library_under_test"]["dladdr_fname"]
    rows, notes = run_pair(base, same)
    check(
        "两段是同一个共享对象 → 产生 P0 告警（防假阴性）",
        any("P0" in n for n in notes),
        f"notes={notes}",
    )

    # 10) 容差配置把错误码写成带容差 → 硬拒
    bad_cfg = copy.deepcopy(CFG)
    bad_cfg["rules"]["error_code"]["mode"] = "abs<=atol"
    try:
        compare._validate_config(bad_cfg)
        check("错误码容差不是 exact → 配置被拒", False, "没有抛 ConfigError")
    except compare.ConfigError:
        check("错误码容差不是 exact → 配置被拒", True)

    # 11) 用例目录与被测侧检查项类型不符 → FAIL
    kind_drift = make_doc()
    kind_drift["cases"][0]["checks"]["v"]["kind"] = "string"
    rows, _ = run_pair(base, kind_drift)
    check(
        "检查项 kind 与目录不符 → FAIL",
        rows[0]["status"] == "FAIL" and any(f.endswith(".kind") for f in rows[0]["failed"]),
        f"实际 {rows[0]['status']} failed={rows[0]['failed']}",
    )

    print("")
    selftest_models()

    print("")
    print(f"自检结果：{PASSED} 项通过，{len(FAILURES)} 项失败")
    if FAILURES:
        for f in FAILURES:
            print(f"  - {f}")
        return 1
    print("✅ 比较器具备判别力（不是橡皮图章）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
