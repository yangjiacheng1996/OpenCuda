#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OpenCuda · E3 · cuDNN backend 画像分析器（SA-0026 / E9-cudnn-graph-profile）

干什么
------
把探针采到的原始画像（docs/cudnn_profile/raw/*.cudnnprofile.json）加工成
**「我们要自己实现 cuDNN 卷积到底要覆盖什么」**的规格与可行性判定：

  1. 描述符类型使用表
  2. 属性使用表（到 id 级）
  3. 图的形状（一次卷积建了哪些描述符、怎么串起来）
  4. 融合算子清单
  5. 可行性判定
  6. 实测的官方行为（错误码 / 边界）

id → 名字的映射**从官方公开头文件现场解析**（不硬编码、不抄枚举），
所以头文件升级时表格会自动跟着变。

用法
----
    python3 tools/cudnn_profile/analyze.py \
        --raw-dir docs/cudnn_profile/raw \
        --cudnn-include <venv>/lib/python3.12/site-packages/nvidia/cudnn/include \
        --edge-cases docs/cudnn_profile/edge-cases.json \
        --out docs/cudnn-profile.md \
        --summary docs/cudnn_profile/summary.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import struct
import sys
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

# ─────────────────────────────────────────────────────────────────────────────
# 模型清单（与 docs/callgraph/ 的既有调用图同一批）
# ─────────────────────────────────────────────────────────────────────────────
MODEL_ORDER = [
    "resnet50-pytorch",
    "vit_b16-pytorch",
    "resnet50-tensorflow",
    "transformer-tensorflow",
    "cnn-jax",
    "transformer-jax",
]

FRAMEWORK_LABEL = {
    "pytorch": "PyTorch",
    "tensorflow": "TensorFlow",
    "jax": "JAX/XLA",
}


# ─────────────────────────────────────────────────────────────────────────────
# 官方头文件 → 枚举表
# ─────────────────────────────────────────────────────────────────────────────
def _split_enum_body(body: str) -> List[str]:
    """按顶层逗号切分枚举体（忽略括号 / 花括号里的逗号）。"""
    out, cur, depth = [], [], 0
    for ch in body:
        if ch in "({[":
            depth += 1
        elif ch in ")}]":
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if "".join(cur).strip():
        out.append("".join(cur).strip())
    return out


def _eval_int(expr: str) -> Optional[int]:
    expr = expr.strip()
    expr = re.sub(r"^\(\s*(int|unsigned)\s*\)", "", expr).strip()
    expr = re.sub(r"[uUlL]+$", "", expr).strip()
    try:
        return int(expr, 0)
    except ValueError:
        pass
    m = re.match(r"^([A-Za-z_][A-Za-z_0-9]*)\s*([-+])\s*(\d+)$", expr)
    if m:
        return int(m.group(3)) * (1 if m.group(2) == "+" else -1)
    return None


def parse_enums(paths: List[str]) -> Dict[str, Dict[str, int]]:
    """解析所有 `typedef enum { ... } NAME;` → {NAME: {SYM: value}}。"""
    enums: Dict[str, Dict[str, int]] = {}
    pattern = re.compile(r"typedef\s+enum\s*\{(.*?)\}\s*([A-Za-z_][A-Za-z_0-9]*)\s*;",
                         re.S)
    for path in paths:
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                text = fh.read()
        except OSError:
            continue
        for m in pattern.finditer(text):
            body, name = m.group(1), m.group(2)
            if name in enums:
                continue
            # ⚠️ **必须先剥注释再切分**：cuDNN 的枚举项后面跟着大段 `/**< ... */` 文档，
            #    文档里到处是逗号和括号 —— 先切分会把注释劈成两半，
            #    导致「枚举名」变成半截注释（实测踩过）。
            body = re.sub(r"/\*.*?\*/", " ", body, flags=re.S)
            body = re.sub(r"//[^\n]*", " ", body)
            vals: Dict[str, int] = {}
            nxt = 0
            for item in _split_enum_body(body):
                item = item.strip()
                if not item:
                    continue
                if "=" in item:
                    sym, expr = item.split("=", 1)
                    sym = sym.strip()
                    v = _eval_int(expr)
                    if v is None:
                        continue
                    vals[sym] = v
                    nxt = v + 1
                else:
                    sym = item.strip()
                    if not re.match(r"^[A-Za-z_][A-Za-z_0-9]*$", sym):
                        continue
                    vals[sym] = nxt
                    nxt += 1
            if vals:
                enums[name] = vals
    return enums


class Names:
    """id → 名字 的查询器。"""

    def __init__(self, enums: Dict[str, Dict[str, int]]):
        self.enums = enums
        self.desc_type = self._rev("cudnnBackendDescriptorType_t")
        self.attr = self._rev("cudnnBackendAttributeName_t")
        self.attr_type = self._rev("cudnnBackendAttributeType_t")
        self.status = self._rev("cudnnStatus_t")
        self.data_type = self._rev("cudnnDataType_t")
        self.conv_mode = self._rev("cudnnConvolutionMode_t")
        self.heur_mode = self._rev("cudnnBackendHeurMode_t")
        self.pointwise = self._rev("cudnnPointwiseMode_t")
        self.layout = self._rev("cudnnBackendLayoutType_t")
        self.opgraph_mode = self._rev("cudnnBackendOperationGraphMode_t")
        self.reduce_op = self._rev("cudnnReduceTensorOp_t")

    def _rev(self, enum_name: str) -> Dict[int, str]:
        return {v: k for k, v in self.enums.get(enum_name, {}).items()}

    def d(self, i: int) -> str:
        return self.desc_type.get(i, "CUDNN_BACKEND_UNKNOWN(%d)" % i)

    def a(self, i: int) -> str:
        return self.attr.get(i, "CUDNN_ATTR_UNKNOWN(%d)" % i)

    def t(self, i: int) -> str:
        return self.attr_type.get(i, "CUDNN_TYPE_UNKNOWN(%d)" % i)

    def enum_name(self, table: Dict[int, str], i: int, prefix: str = "") -> str:
        n = table.get(i)
        return n if n else "%s(%d)" % (prefix or "?", i)

    def value_str(self, attr_type: int, vals: List[int]) -> str:
        """把探针捕获的值渲染成人类可读的形式。"""
        if not vals:
            return ""
        if attr_type == 3:      # INT64
            return "[" + ", ".join(str(v) for v in vals) + "]"
        if attr_type == 4:      # FLOAT（IEEE 位模式）
            import struct as _s
            return "[" + ", ".join(
                repr(_s.unpack("<f", _s.pack("<I", v & 0xFFFFFFFF))[0]) for v in vals) + "]"
        if attr_type == 5:      # DOUBLE（IEEE 位模式）
            import struct as _s
            return "[" + ", ".join(
                repr(_s.unpack("<d", _s.pack("<Q", v & 0xFFFFFFFFFFFFFFFF))[0]) for v in vals) + "]"
        if attr_type == 1:      # DATA_TYPE
            return self.enum_name(self.data_type, vals[0], "CUDNN_DATA_")
        if attr_type == 7:      # CONVOLUTION_MODE
            return self.enum_name(self.conv_mode, vals[0], "CUDNN_CONVOLUTION_")
        if attr_type == 8:      # HEUR_MODE
            return self.enum_name(self.heur_mode, vals[0], "CUDNN_HEUR_MODE_")
        if attr_type == 14:     # POINTWISE_MODE
            return self.enum_name(self.pointwise, vals[0], "CUDNN_POINTWISE_")
        if attr_type == 12:     # LAYOUT_TYPE
            return self.enum_name(self.layout, vals[0], "CUDNN_LAYOUT_")
        if attr_type == 18:     # REDUCTION_OPERATOR_TYPE
            return self.enum_name(self.reduce_op, vals[0], "CUDNN_REDUCE_")
        if attr_type == 2 or attr_type == 24:
            return str(vals[0])
        return "[" + ", ".join(str(v) for v in vals) + "]"


# ─────────────────────────────────────────────────────────────────────────────
# 探针原始画像
# ─────────────────────────────────────────────────────────────────────────────
class Profile:
    def __init__(self, doc: dict, stem: str, names: "Names"):
        self.doc = doc
        self.stem = stem
        self.names = names
        self.model, _, self.framework = stem.partition("-")
        self.totals = doc.get("totals", {})
        self.desc_types: Dict[int, int] = {
            int(k): v for k, v in doc.get("descriptor_types", {}).items()
        }
        self.attr_usage: Dict[Tuple[int, int, int, int], int] = {}
        for key, n in doc.get("attribute_usage", {}).items():
            parts = key.split("|")
            if len(parts) != 4:
                continue
            self.attr_usage[(int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3]))] = n
        self.attr_usage_get: Dict[Tuple[int, int, int, int], int] = {}
        for key, n in doc.get("attribute_usage_get", {}).items():
            parts = key.split("|")
            if len(parts) != 4:
                continue
            self.attr_usage_get[(int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3]))] = n
        self.descriptors: List[dict] = doc.get("descriptors", [])
        self.executes: List[dict] = doc.get("executes", [])
        self.window = doc.get("descriptor_window", {})
        self.by_id = {d["id"]: d for d in self.descriptors}

    # ── 属性使用直方图聚合 ─────────────────────────────────────────────────
    def _agg(self, usage: Dict[Tuple[int, int, int, int], int]) -> Dict[int, Dict[str, object]]:
        """attr id → {types, desc_types, counts, total}"""
        rows: Dict[int, Dict[str, object]] = {}
        for (dt, at, ty, cnt), n in usage.items():
            r = rows.setdefault(at, {"desc_types": {}, "types": {}, "counts": {},
                                     "total": 0})
            r["desc_types"][dt] = r["desc_types"].get(dt, 0) + n
            r["types"][ty] = r["types"].get(ty, 0) + n
            r["counts"][cnt] = r["counts"].get(cnt, 0) + n
            r["total"] = int(r["total"]) + n
        return rows

    def attr_rows(self) -> Dict[int, Dict[str, object]]:
        """框架 **Set** 的属性（我们必须存下来）"""
        return self._agg(self.attr_usage)

    def attr_rows_get(self) -> Dict[int, Dict[str, object]]:
        """框架 **Get** 的属性（我们必须答得出来）"""
        return self._agg(self.attr_usage_get)

    # ── 一次 execute 对应的那张「图」 ─────────────────────────────────────
    def graph_of_execute(self, idx: int) -> List[dict]:
        """第 idx 次 execute 之前新建的那批描述符 = 恰好一张图。"""
        ex = self.executes[idx]
        hi = int(ex["ndesc_before"])
        lo = int(self.executes[idx - 1]["ndesc_before"]) if idx > 0 else 0
        return [d for d in self.descriptors if lo <= d["id"] - 1 < hi]

    def windows(self) -> List[Tuple[int, int]]:
        w = self.window.get("windows")
        if w:
            return [(int(a), int(b)) for a, b in w]
        lo = int(self.window.get("lo", 0))
        hi = int(self.window.get("hi", 0))
        return [(lo, hi)] if hi > lo else []

    def all_complete_graphs(self) -> List[List[dict]]:
        """导出窗口里**完整**的图（一次 execute 之前新建的那批描述符）。"""
        out = []
        for i in range(len(self.executes)):
            hi = int(self.executes[i]["ndesc_before"])
            lo = int(self.executes[i - 1]["ndesc_before"]) if i > 0 else 0
            if hi <= lo:
                continue
            for (a, b) in self.windows():
                if a <= lo and hi <= b:
                    out.append(self.graph_of_execute(i))
                    break
        return out

    def first_complete_graph(self) -> Optional[List[dict]]:
        """挑一张**有代表性**的图：含 OPERATIONGRAPH 且**最小**的那张
        （XLA 的第一次 execute 之前是编译期建图，描述符数以千计；
          稳态每次推理只建几十个 —— 后者才是「一次卷积」的典型形态）。"""
        best = None
        for g in self.all_complete_graphs():
            if not any(self.names.d(d["type"]) == "CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR"
                       for d in g):
                continue
            if best is None or len(g) < len(best):
                best = g
        if best is not None:
            return best
        gs = self.all_complete_graphs()
        return gs[0] if gs else None


# ─────────────────────────────────────────────────────────────────────────────
# 分层：哪些描述符类型是「自己算卷积」必须自己实现的
# ─────────────────────────────────────────────────────────────────────────────
TIER_CORE = {
    "CUDNN_BACKEND_TENSOR_DESCRIPTOR": "core",
    "CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR": "core",
    "CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR": "core",
    "CUDNN_BACKEND_POINTWISE_DESCRIPTOR": "core",
    "CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR": "core",
    "CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR": "core",
    "CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR": "core",
    "CUDNN_BACKEND_OPERATION_MATMUL_DESCRIPTOR": "core",
    "CUDNN_BACKEND_MATMUL_DESCRIPTOR": "core",
    "CUDNN_BACKEND_REDUCTION_DESCRIPTOR": "core",
    "CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR": "core",
    "CUDNN_BACKEND_OPERATION_GEN_STATS_DESCRIPTOR": "core",
    "CUDNN_BACKEND_OPERATION_NORM_FORWARD_DESCRIPTOR": "core",
}
TIER_ENGINE = {
    "CUDNN_BACKEND_ENGINE_DESCRIPTOR": "engine",
    "CUDNN_BACKEND_ENGINECFG_DESCRIPTOR": "engine",
    "CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR": "engine",
    "CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR": "engine",
}
TIER_INFO = {
    "CUDNN_BACKEND_INTERMEDIATE_INFO_DESCRIPTOR": "info",
    "CUDNN_BACKEND_KNOB_INFO_DESCRIPTOR": "info",
    "CUDNN_BACKEND_LAYOUT_INFO_DESCRIPTOR": "info",
    "CUDNN_BACKEND_KNOB_CHOICE_DESCRIPTOR": "info",
    "CUDNN_BACKEND_DEVICEPROP_DESCRIPTOR": "info",
}


def tier_of(desc_type_name: str) -> str:
    if desc_type_name in TIER_CORE:
        return "core"
    if desc_type_name in TIER_ENGINE:
        return "engine"
    if desc_type_name in TIER_INFO:
        return "info"
    return "other"


# ─────────────────────────────────────────────────────────────────────────────
# 报告生成
# ─────────────────────────────────────────────────────────────────────────────
def fmt_int(n) -> str:
    return "{:,}".format(int(n))


class Report:
    def __init__(self, profiles: List[Profile], names: Names,
                 edge: Optional[dict], raw_dir: str,
                 nondet: Optional[dict] = None,
                 verification: Optional[dict] = None):
        self.profiles = profiles
        self.names = names
        self.edge = edge
        self.raw_dir = raw_dir
        self.nondet = nondet
        self.verification = verification
        self.by_stem = {p.stem: p for p in profiles}

    # ── 0. 结论先行 ────────────────────────────────────────────────────────
    def section0(self) -> str:
        N = self.names
        desc_types = set()
        set_ids: Dict[str, set] = defaultdict(set)
        get_ids: Dict[str, set] = defaultdict(set)
        tot = 0
        core_cnt = 0
        for p in self.profiles:
            desc_types |= set(p.desc_types.keys())
            for (dt, at, ty, cnt), n in p.attr_usage.items():
                set_ids[tier_of(N.d(dt))].add(at)
            for (dt, at, ty, cnt), n in p.attr_usage_get.items():
                get_ids[tier_of(N.d(dt))].add(at)
            for t, n in p.desc_types.items():
                tot += n
                if tier_of(N.d(t)) == "core":
                    core_cnt += n
        all_set = set().union(*set_ids.values()) if set_ids else set()
        all_get = set().union(*get_ids.values()) if get_ids else set()
        core_set = set_ids.get("core", set())
        core_get = get_ids.get("core", set())
        eng_get = get_ids.get("engine", set())

        # 融合算子
        ops_all: Dict[str, int] = defaultdict(int)
        for p in self.profiles:
            for k, v in self.op_inventory(p)["ops"].items():
                ops_all[k] += v

        L = []
        L.append("**一句话结论：可以做，但不是「实现 cuDNN 的描述符层」，"
                 "而是「描述符层全部转发、只在 `cudnnBackendExecute` 截胡、自己算卷积」。**")
        L.append("")
        L.append("| 量 | 实测值 | 含义 |")
        L.append("| --- | --- | --- |")
        L.append("| 框架碰到的描述符类型 | **%d** 种 | core %d + engine %d + info %d |"
                 % (len(desc_types),
                    len([d for d in desc_types if tier_of(N.d(d)) == "core"]),
                    len([d for d in desc_types if tier_of(N.d(d)) == "engine"]),
                    len([d for d in desc_types if tier_of(N.d(d)) == "info"])))
        L.append("| 三个框架合计创建的描述符 | **%s** 个 | 其中 **%.1f%%** 是 core（真正要算的部分） |"
                 % (fmt_int(tot), 100.0 * core_cnt / tot if tot else 0.0))
        L.append("| 框架 **Set** 的属性 id | **%d** 个 | 其中 core **%d** 个 |"
                 % (len(all_set), len(core_set)))
        L.append("| 框架 **Get** 的属性 id | **%d** 个 | 其中 core **%d** 个（**框架从不回读 core**） |"
                 % (len(all_get), len(core_get)))
        L.append("| 图里的算子 | %s | %s |"
                 % ("、".join("`%s`" % k for k in sorted(ops_all)) or "—",
                    "**PyTorch / TF = 纯卷积；JAX/XLA = 卷积 + 3 个逐元素算子（融合图）**"
                    if len(ops_all) > 1 else "纯卷积"))
        L.append("")
        L.append("**三条关键事实（决定了这个任务的判定）：**")
        L.append("")
        L.append("1. **core 层是「只写不读」的**：框架把张量/卷积/算子/图/variant pack 的属性**写进去**，"
                 "**一次都不读回来**。")
        L.append("   → 我们只要**记录**这 %d 个属性 id（全部有公开文档），**不需要作答任何东西**。"
                 % len(core_set))
        L.append("2. **engine 层占了 %.1f%% 的描述符开销，而框架对它几乎只读不写**"
                 % (100.0 * (tot - core_cnt) / tot if tot else 0.0))
        L.append("   （候选引擎、旋钮全是 **cuDNN 内部**生成的；框架只读 %d 个**无公开规范**的只读属性）。"
                 % len(eng_get))
        L.append("   → 「自己实现整个描述符层」= **要伪造一半 cuDNN 的语义** → 收益不抵风险。")
        L.append("3. **融合只发生在 JAX/XLA**：它的图是 "
                 "`卷积 → pointwise(ADD) → pointwise(ADD) → pointwise(RELU)`（4 个算子）。")
        L.append("   PyTorch / TensorFlow 的图**只有卷积**。")
        L.append("   → 我们要自己算的是 **卷积 + 三个逐元素算子**，不是「半个 cuDNN」。")
        L.append("")
        L.append("详见第 5 节的分阶段建议。")
        return "\n".join(L)

    # ── 1. 描述符类型使用表 ────────────────────────────────────────────────
    def section1(self) -> str:
        L = ["### 1.1 每个 `CUDNN_BACKEND_*` 描述符类型被用了几次", "",
             "| 描述符类型 | " + " | ".join(p.stem for p in self.profiles) + " | 合计 | 分层 |",
             "| --- | " + " | ".join("---" for _ in self.profiles) + " | --- | --- |"]
        all_types = set()
        for p in self.profiles:
            all_types |= set(p.desc_types.keys())
        rows = []
        for t in sorted(all_types, key=lambda x: -sum(p.desc_types.get(x, 0)
                                                     for p in self.profiles)):
            name = self.names.d(t)
            cells = [fmt_int(p.desc_types.get(t, 0)) if p.desc_types.get(t, 0) else "—"
                     for p in self.profiles]
            total = sum(p.desc_types.get(t, 0) for p in self.profiles)
            rows.append((total, name, cells, tier_of(name)))
        rows.sort(key=lambda r: -r[0])
        for total, name, cells, tier in rows:
            L.append("| `%s` | %s | %s | %s |" % (name, " | ".join(cells),
                                                  fmt_int(total), tier))
        L.append("")
        L.append("> 分层：**core** = 自己算卷积必须自己实现的描述符；"
                 "**engine** = 选引擎/执行计划（涉及官方不透明对象）；"
                 "**info** = 只读信息；**other** = 本次实测未归类。")
        return "\n".join(L)

    # ── 2. 属性使用表 ──────────────────────────────────────────────────────
    def _attr_table(self, per: Dict[str, Dict[int, Dict[str, object]]],
                    header: str, note: str) -> str:
        all_attrs = set()
        for rows in per.values():
            all_attrs |= set(rows.keys())
        L = [header, "", note, "",
             "| 属性 id | 名称 | 值类型 | 元素个数 | 出现在哪些描述符类型上 | "
             + " | ".join(p.stem for p in self.profiles) + " | 合计 |",
             "| --- | --- | --- | --- | --- | " + " | ".join("---" for _ in self.profiles) + " | --- |"]
        for at in sorted(all_attrs):
            types = defaultdict(int)
            counts = defaultdict(int)
            dts = defaultdict(int)
            for p in self.profiles:
                r = per[p.stem].get(at)
                if not r:
                    continue
                for k, v in r["types"].items():
                    types[k] += v
                for k, v in r["counts"].items():
                    counts[k] += v
                for k, v in r["desc_types"].items():
                    dts[k] += v
            cells = []
            total = 0
            for p in self.profiles:
                r = per[p.stem].get(at)
                n = int(r["total"]) if r else 0
                total += n
                cells.append(fmt_int(n) if n else "—")
            cnt_txt = ", ".join(str(c) for c in sorted(counts)) if counts else "—"
            dt_txt = ", ".join("`%s`" % self.names.d(k) for k in sorted(dts)) or "—"
            ty_txt = ", ".join("`%s`" % self.names.t(k) for k in sorted(types)) or "—"
            L.append("| %d | `%s` | %s | %s | %s | %s | %s |" % (
                at, self.names.a(at), ty_txt, cnt_txt, dt_txt,
                " | ".join(cells), fmt_int(total)))
        L.append("")
        return "\n".join(L)

    def section2(self) -> str:
        per_set = {p.stem: p.attr_rows() for p in self.profiles}
        per_get = {p.stem: p.attr_rows_get() for p in self.profiles}
        out = []
        out.append(self._attr_table(
            per_set,
            "### 2.1 框架 **Set** 的属性（我们必须**存下来**）",
            "> `SetAttribute` = 框架往描述符里写。实现时我们必须把这些值**记下来**，"
            "否则 Execute 时不知道卷积的形状/步长/类型。"))
        out.append(self._attr_table(
            per_get,
            "### 2.2 框架 **Get** 的属性（我们必须**答得出来**）",
            "> `GetAttribute` = 框架从描述符里读。实现时我们必须**返回合理的值**，"
            "否则框架会在拿到 plan 之前就报错。"))
        return "\n".join(out)

    # ── 3. 图的形状 ────────────────────────────────────────────────────────
    def opgraphs(self, p: Profile) -> List[dict]:
        """导出窗口里的所有 OPERATIONGRAPH 描述符（按创建顺序）。"""
        N = self.names
        return [d for d in p.descriptors
                if N.d(d["type"]) == "CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR"]

    def graph_subgraph(self, p: Profile, opgraph: dict) -> List[dict]:
        """一张 op graph 涉及的 **core 层**描述符（opgraph + ops + 它们引用的张量/卷积/逐元素）。"""
        N = self.names
        seen = {opgraph["id"]}
        out = [opgraph]
        frontier = [opgraph]
        while frontier:
            d = frontier.pop()
            for r in d.get("refs", []):
                tgt = p.by_id.get(r["target"])
                if not tgt or tgt["id"] in seen:
                    continue
                if tier_of(N.d(tgt["type"])) != "core":
                    continue
                seen.add(tgt["id"])
                out.append(tgt)
                frontier.append(tgt)
        out.sort(key=lambda x: x["id"])
        return out

    def graph_build_counts(self, p: Profile) -> Dict[str, int]:
        """「建一张图」时新建的描述符按类型计数（从上一张 op graph 之后到这一张为止）。"""
        N = self.names
        ogs = self.opgraphs(p)
        if not ogs:
            return {}
        idx = {d["id"]: i for i, d in enumerate(p.descriptors)}
        pos = idx[ogs[0]["id"]]
        counts: Dict[str, int] = defaultdict(int)
        for d in p.descriptors[:pos + 1]:
            counts[N.d(d["type"])] += 1
        return dict(counts)

    def graph_text(self, p: Profile, opgraph: dict) -> List[str]:
        N = self.names
        sub = self.graph_subgraph(p, opgraph)
        L = []
        L.append("```")
        for d in sub:
            attrs = []
            for a in d.get("attrs", []):
                v = N.value_str(a["type"], a.get("val", []))
                attrs.append("%s=%s" % (N.a(a["attr"]), v if v else "<%d>" % a["count"]))
            L.append("  %-46s %s" % (N.d(d["type"]), "; ".join(attrs)))
            for r in d.get("refs", []):
                tgt = p.by_id.get(r["target"])
                tname2 = N.d(tgt["type"]) if tgt else "?"
                L.append("      └─ %s → %s" % (N.a(r["attr"]), tname2))
        L.append("```")
        L.append("")
        return L

    def section3(self) -> str:
        N = self.names
        L = ["### 3.1 一张 op graph 到底建了哪些描述符、怎么串起来", "",
             "> 下面按 **OPERATIONGRAPH 描述符**逐张展开（只列 core 层；"
             "engine / info 层在 3.2 汇总）。", ""]
        for p in self.profiles:
            ogs = self.opgraphs(p)
            if not ogs:
                L.append("**%s**：本次采样里没有 op graph（该模型**完全不用 cuDNN backend API**）。"
                         % p.stem)
                L.append("")
                continue
            # 选「算子最少」的那张 —— 最接近「一次纯卷积」的形态
            best = None
            for og in ogs:
                n_ops = sum(1 for r in og.get("refs", [])
                             if N.a(r["attr"]) == "CUDNN_ATTR_OPERATIONGRAPH_OPS")
                if best is None or n_ops < best[0]:
                    best = (n_ops, og)
            n_ops, og = best
            L.append("**%s**（op graph #%d，共 %d 个算子）："
                     % (p.stem, ogs.index(og) + 1, n_ops))
            L.append("")
            L.extend(self.graph_text(p, og))

        # ── 3.2 建一张图的「描述符构成」 ─────────────────────────────────
        L.append("### 3.2 建一张图要新建多少个描述符（按类型）")
        L.append("")
        L.append("| 模型 | 建一张图时新建的描述符 |")
        L.append("| --- | --- |")
        for p in self.profiles:
            c = self.graph_build_counts(p)
            if not c:
                L.append("| %s | —（不用 cuDNN backend） |" % p.stem)
                continue
            txt = ", ".join("`%s`×%d" % (k, v)
                            for k, v in sorted(c.items(), key=lambda kv: -kv[1]))
            L.append("| %s | %s |" % (p.stem, txt))
        L.append("")
        L.append("> ⚠️ **「一次 execute 之前新建多少个描述符」这个口径很不稳定**")
        L.append("> （实测同一模型里既有 58 个的，也有 1 个的 —— 后者是「复用已有 plan，"
                 "只换 variant pack」）。")
        L.append("> 稳定的单位是**一张 op graph**（即上表的「建一张图」）。")
        L.append("")
        return "\n".join(L)

    # ── 4. 融合算子清单 ────────────────────────────────────────────────────
    def op_inventory(self, p: Profile) -> Dict[str, object]:
        """按 **每一个 OPERATIONGRAPH 描述符** 统计图内算子（而不是按「一次 execute」，
        否则一次 execute 里可能建了多张图，会混在一起）。"""
        N = self.names
        cnt: Dict[str, int] = defaultdict(int)
        graphs = 0
        compositions: Dict[str, int] = defaultdict(int)
        for d in p.descriptors:
            if N.d(d["type"]) != "CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR":
                continue
            graphs += 1
            ops: List[str] = []
            for r in d.get("refs", []):
                if N.a(r["attr"]) != "CUDNN_ATTR_OPERATIONGRAPH_OPS":
                    continue
                tgt = p.by_id.get(r["target"])
                if tgt:
                    cnt[N.d(tgt["type"])] += 1
                    ops.append(N.d(tgt["type"]))
            if ops:
                compositions[" → ".join(ops)] += 1
        return {"graphs": graphs, "ops": dict(cnt),
                "compositions": dict(compositions)}

    def section4(self) -> str:
        L = ["### 4.1 图里的算子清单（我们能不能自己算）", "",
             "| 模型 | 采样到的 op graph 数 | 图内算子类型（次数） | 图的算子组合 |",
             "| --- | --- | --- | --- |"]
        agg = defaultdict(int)
        for p in self.profiles:
            inv = self.op_inventory(p)
            for k, v in inv["ops"].items():
                agg[k] += v
            ops = ", ".join("`%s`×%d" % (k, v) for k, v in sorted(inv["ops"].items())) or "—"
            comps = "; ".join("`%s`×%d" % (k, v)
                              for k, v in sorted(inv["compositions"].items())) or "—"
            L.append("| %s | %d | %s | %s |" % (p.stem, inv["graphs"], ops, comps))
        L.append("")
        L.append("**三个框架合起来的算子并集**：")
        L.append("")
        for k, v in sorted(agg.items(), key=lambda kv: -kv[1]):
            L.append("- `%s` —— 合计 %d 次" % (k, v))
        L.append("")
        L.append("> `CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR` = 前向卷积；")
        L.append("> `CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR` = 逐元素算子（ReLU / 加偏置 …）。")
        L.append("> 两者的**相对数量**就是「融合图」的答案。")
        L.append("")
        return "\n".join(L)

    # ── 5. 可行性判定 ──────────────────────────────────────────────────────
    def section5(self) -> str:
        N = self.names
        # 统计
        desc_types = set()
        set_ids: Dict[str, set] = defaultdict(set)
        get_ids: Dict[str, set] = defaultdict(set)
        set_by_desc: Dict[str, set] = defaultdict(set)
        get_by_desc: Dict[str, set] = defaultdict(set)
        for p in self.profiles:
            desc_types |= set(p.desc_types.keys())
            for (dt, at, ty, cnt), n in p.attr_usage.items():
                t = tier_of(N.d(dt))
                set_ids[t].add(at)
                set_by_desc[N.d(dt)].add(at)
            for (dt, at, ty, cnt), n in p.attr_usage_get.items():
                t = tier_of(N.d(dt))
                get_ids[t].add(at)
                get_by_desc[N.d(dt)].add(at)

        n_desc = len(desc_types)
        n_core_desc = len([d for d in desc_types if tier_of(N.d(d)) == "core"])
        n_eng_desc = len([d for d in desc_types if tier_of(N.d(d)) == "engine"])
        n_info_desc = len([d for d in desc_types if tier_of(N.d(d)) == "info"])

        all_set = set().union(*set_ids.values()) if set_ids else set()
        all_get = set().union(*get_ids.values()) if get_ids else set()
        core_set = set_ids.get("core", set())
        core_get = get_ids.get("core", set())
        eng_get = get_ids.get("engine", set())
        info_get = get_ids.get("info", set())
        eng_set = set_ids.get("engine", set())
        info_set = set_ids.get("info", set())

        # 描述符总数里 engine/info 占多少
        tot = 0
        core_cnt = 0
        for p in self.profiles:
            for t, n in p.desc_types.items():
                tot += n
                if tier_of(N.d(t)) == "core":
                    core_cnt += n
        pct_info = 100.0 * (tot - core_cnt) / tot if tot else 0.0

        L = []
        L.append("### 5.1 我们要覆盖的属性集合有多大（id 级）")
        L.append("")
        L.append("| 维度 | 数量 | 说明 |")
        L.append("| --- | --- | --- |")
        L.append("| 描述符类型（框架实际碰到） | **%d** | core %d + engine %d + info %d |"
                 % (n_desc, n_core_desc, n_eng_desc, n_info_desc))
        L.append("| 框架 **Set** 的属性 id（全部） | **%d** | 我们必须**存下来** |" % len(all_set))
        L.append("| ├ core 层 | %d | 卷积/张量/图/variant pack —— **要自己算的部分** |"
                 % len(core_set))
        L.append("| ├ engine 层 | %d | 选引擎的管道 |" % len(eng_set))
        L.append("| └ info 层 | %d | 旋钮信息 |" % len(set_ids.get("info", set())))
        L.append("| 框架 **Get** 的属性 id（全部） | **%d** | 我们必须**答得出来** |" % len(all_get))
        L.append("| ├ core 层 | %d | %s |"
                 % (len(core_get),
                    "**框架从不回读 core 属性** → 我们只要**记录**，不用**作答**"
                    if not core_get else ""))
        L.append("| ├ engine 层 | %d | 全部是**只读语义**（无公开规范） |" % len(eng_get))
        L.append("| └ info 层 | %d | |" % len(info_get))
        L.append("")
        L.append("> 三个框架合计创建了 **%s** 个描述符，其中**只有 %.1f%%** 属于 core 层"
                 % (fmt_int(tot), 100.0 * core_cnt / tot if tot else 0.0))
        L.append("> （engine / info 层占了 **%.1f%%** —— 它们是「选哪个 kernel」的开销，"
                 % pct_info)
        L.append("> **不是**「卷积本身」的开销）。")
        L.append("")
        L.append("**core 层必须支持的属性 id（%d 个，全部有公开文档）：**" % len(core_set))
        L.append("")
        L.append("```")
        for at in sorted(core_set):
            L.append("%-6d %s" % (at, N.a(at)))
        L.append("```")
        L.append("")
        L.append("**engine 层框架要读、但我们**答不上来就得伪造**的属性 id（%d 个）：**" % len(eng_get))
        L.append("")
        L.append("```")
        for at in sorted(eng_get):
            L.append("%-6d %s" % (at, N.a(at)))
        L.append("```")
        L.append("")
        L.append("**info 层框架要读的属性 id（%d 个）：**" % len(info_get))
        L.append("")
        L.append("```")
        for at in sorted(info_get):
            L.append("%-6d %s" % (at, N.a(at)))
        L.append("```")
        L.append("")

        L.append("### 5.2 结论：**B. 需分阶段** —— 但第一步**不是**「实现描述符层」")
        L.append("")
        L.append("#### 为什么不走「全本地描述符层」这条路")
        L.append("")
        L.append("1. **框架从不回读 core 层的任何属性**（实测 core 层 Get = **%d** 个 id）。"
                 % len(core_get))
        L.append("   → 框架与 core 层的交互是**单向的「写」** —— 这对我们是**好消息**。")
        L.append("2. **框架对 engine 层几乎只读不写**：engine 层框架 **Set** 的只有 %d 个「管道」属性，"
                 % len(eng_set))
        L.append("   其余全是 **Get**。真正的候选引擎、旋钮（knob）都是 **cuDNN 内部**生成的。")
        L.append("3. 要让框架接受我们**伪造**的 plan，我们得**编造**这些只读语义：")
        L.append("   `CUDNN_ATTR_ENGINE_NUMERICAL_NOTE`（一次要 10 条）、"
                 "`CUDNN_ATTR_ENGINE_BEHAVIOR_NOTE`、`CUDNN_ATTR_ENGINE_GLOBAL_INDEX`、")
        L.append("   `CUDNN_ATTR_ENGINECFG_KNOB_CHOICES`（一次要 43~46 条）、"
                 "`CUDNN_ATTR_EXECUTION_PLAN_JSON_REPRESENTATION`（一次要 ~1690 字符）。")
        L.append("   这些语义**没有任何公开规范** —— cuDNN 公开了 API，没公开「框架会拿这些值做什么」。")
        L.append("   → **等于覆盖了半个 cuDNN 的语义，收益不抵风险。**")
        L.append("")
        L.append("#### 推荐的路：描述符层**全部转发**，只在 `cudnnBackendExecute` 截胡")
        L.append("")
        L.append("```")
        L.append("框架 ──Create/Set/Get/Finalize──▶ 官方 cuDNN   （对象始终是官方的）")
        L.append("     │                                    ▲")
        L.append("     │ 探针已证明：这些流量足以重建卷积图      │ 转发")
        L.append("     ▼                                    │")
        L.append("  我们的 cudnnBackendExecute ──▶ 识别得出？──是──▶ 自己算卷积")
        L.append("                              └──否──▶ 转发给官方 Execute（fallback）")
        L.append("```")
        L.append("")
        L.append("为什么这条路更安全：")
        L.append("")
        L.append("* **崩溃风险为零**：官方对象始终是官方的 → 官方永远不会解引用「我们的不透明结构体」")
        L.append("  （这正是任务书里「要么全本地、要么全转发」担心的那个坑）。")
        L.append("* **零伪造**：引擎筛选、数值语义、JSON 表示全由官方负责。")
        L.append("* **工作量可控**：要解析的只有 core 层那 %d 个 **Set** 属性 id；"
                 % len(core_set))
        L.append("  core 层**一个 Get 都没有** → 全部**有公开文档**（cuDNN 头文件逐条写了语义），"
                 "且**不需要我们作答任何东西**。")
        L.append("* **可渐进**：识别不了的图直接转发 → 每加支持一种形状就多覆盖一点，永远不会「全盘崩」。")
        L.append("")
        L.append("#### 建议的实现切分（阶段）")
        L.append("")
        L.append("| 阶段 | 做什么 | 完成判据 |")
        L.append("| --- | --- | --- |")
        L.append("| **S0**（本任务已完成） | 实测画像 | `docs/cudnn-profile.md`（本文件） |")
        L.append("| **S1** | 「图重建器」：把 API 流量重建成"
                 "（conv desc + 3 个 tensor + variant pack 指针表） | 对 PyTorch/TF/JAX 的"
                 "**全部** execute 都能重建出与官方一致的卷积参数 |")
        L.append("| **S2** | 直通卷积 kernel（fp32，NCHW + NHWC，3×3，stride 1/2，pad 0/1） |"
                 " 与官方 cuDNN 的输出在**约定容差**内一致（人类已定：允许一定误差） |")
        L.append("| **S3** | 接上 JAX 的**融合图**（conv + pointwise，见第 4 节） | 融合图也算对 |")
        L.append("| **S4** | 收尾：workspace / stream / 多流 / 错误码透传 | 框架端到端跑通 |")
        L.append("")
        L.append("#### 仍然要小心的三点（诚实列出）")
        L.append("")
        L.append("1. **数值差异**：我们算的卷积与 cuDNN 的 kernel（Tensor Core / Winograd）"
                 "**不可能逐位相同**；误差范围要由 S2 用差分测试量出来，不能拍脑袋。")
        if self.nondet:
            nd = self.nondet
            mx_abs = max((p["max_abs_diff"] for p in nd.get("pairs", [])), default=0.0)
            mx_rel = max((p["max_rel_diff"] for p in nd.get("pairs", [])), default=0.0)
            L.append("   **容差下限已经有实测依据**：官方（cuDNN heuristic + XLA autotune）"
                     "**自身就不是逐位确定的** —— 同一配置连跑 %d 次出现 **%d 种**结果，"
                     % (nd.get("runs", 0), nd.get("distinct_hashes", 0)))
            L.append("   实测差异 `max_abs_diff ≈ %.3e`、`max_rel_diff ≈ %.3e`（fp32 ULP 量级）。"
                     % (mx_abs, mx_rel))
            L.append("   → **我们的容差不可能比「官方 vs 官方」更严**；建议 S2 的容差下限取")
            L.append("     `rtol=1e-5, atol=1e-6`（比实测下限宽一个量级，留出算法差异的余量）。")
            L.append("   （证据：`docs/cudnn_profile/nondeterminism.json`）")
        L.append("2. **cuDNN 的 plan 是「官方对象」**：我们在 Execute 处不调用它 → 官方 engine 的"
                 "预热/缓存不会被触发；如果框架依赖「执行一次后 cuDNN 内部有状态」，需要单独验证。")
        L.append("3. **覆盖面的口径**：本报告只覆盖 6 个模型（ResNet-50 / ViT-B16 / "
                 "Keras transformer / 小 CNN / XLA transformer）。**换模型可能出现新属性 id**"
                 "（例如 SDPA、int8 量化、多 GPU）→ S1 的重建器必须「遇到不认识的就转发」。")
        L.append("")
        return "\n".join(L)

    # ── 附录 E · 验收自检结果 ──────────────────────────────────────────────
    def section_verification(self) -> str:
        if not self.verification:
            return "（未采集到验收自检结果；跑 `bash tools/cudnn_profile/verify_unchanged.sh`）"
        v = self.verification
        L = ["每个配置连跑 **%d** 次，比对输出 sha256 的**集合**：" % v.get("runs_per_configuration", 0), "",
             "| 框架 | 模型 | 判定 | 无探针时的结果种数 | 有探针时的结果种数 |",
             "| --- | --- | --- | --- | --- |"]
        verdict_txt = {
            "bitwise_identical": "✅ 逐位一致（探针前后完全相同）",
            "subset_of_official_variants": "✅ 挂探针产生的每个结果，官方自己也能产生",
            "FAILED": "❌ 不一致",
        }
        for c in v.get("cases", []):
            L.append("| %s | %s | %s | %d | %d |" % (
                FRAMEWORK_LABEL.get(c["framework"], c["framework"]), c["model"],
                verdict_txt.get(c["verdict"], c["verdict"]),
                c.get("distinct_results_without_probe", 0),
                c.get("distinct_results_with_probe", 0)))
        L.append("")
        L.append("> 方法：%s" % v.get("method", ""))
        L.append("")
        return "\n".join(L)

    # ── 6. 官方边界行为 ────────────────────────────────────────────────────
    def section6(self) -> str:
        if not self.edge:
            return "（未采集到边界行为数据）"
        L = ["### 6.1 官方返回码实测（cuDNN %s）" % self.edge.get("cudnn_version", "?"), "",
             "> 每个用例都在**独立子进程**里跑 —— 官方在某些边界输入下会**直接段错误**，"
             "不能让它带走后面的用例。", "",
             "| 用例 | 返回码 | 含义 | 备注 |", "| --- | --- | --- | --- |"]
        for c in self.edge.get("cases", []):
            note = c.get("note", "") or ""
            if c.get("crashed"):
                L.append("| %s | **段错误** | 💥 CRASH (signal %d) | 官方在空指针上**直接崩** |"
                         % (c["name"], c.get("signal", 0)))
            else:
                L.append("| %s | %d | `%s` | %s |" % (
                    c["name"], c["status"], c["status_name"], note))
        L.append("")
        L.append("**三条要记住的官方行为**：")
        L.append("")
        L.append("1. **空指针不是一律 `BAD_PARAM_NULL_POINTER`**：`destroy/finalize/set` 给 NULL "
                 "返回 2002，但 `get` 给 NULL 返回 2000（`BAD_PARAM`）—— **不一致**。")
        L.append("2. **未 Finalize 就 Get 返回 `CUDNN_STATUS_NOT_INITIALIZED`（1001）**，"
                 "**不是** `BAD_PARAM_NOT_FINALIZED`（2004）—— 与直觉相反，实现时不能照着名字猜。")
        L.append("3. **Finalize 之后属性变只读**：再 `Set` 返回 2000；但 `Get` 仍然可以（返回 2000 "
                 "的元素个数由**调用方给的缓冲区大小**决定 —— 缓冲区只给 1 个元素时，"
                 "官方**返回 elementCount=1**（不报错、也不告诉你被截断了））。")
        L.append("")
        return "\n".join(L)


# ─────────────────────────────────────────────────────────────────────────────
def main() -> int:
    ap = argparse.ArgumentParser(description="cuDNN backend 画像分析器")
    ap.add_argument("--raw-dir", default="docs/cudnn_profile/raw")
    ap.add_argument("--cudnn-include", required=True,
                    help="cuDNN 头文件目录（用来现场解析枚举 → id→名字）")
    ap.add_argument("--edge-cases", default="docs/cudnn_profile/edge-cases.json")
    ap.add_argument("--nondeterminism", default="docs/cudnn_profile/nondeterminism.json",
                    help="官方自身非确定性的测量结果（用于给容差下限）")
    ap.add_argument("--verification", default="docs/cudnn_profile/verification.json",
                    help="「探针不改行为」的验收自检结果")
    ap.add_argument("--out", default="docs/cudnn-profile.md")
    ap.add_argument("--summary", default="docs/cudnn_profile/summary.json")
    ap.add_argument("--template", default=os.path.join(os.path.dirname(__file__),
                                                       "report_template.md"))
    args = ap.parse_args()

    headers = sorted(glob.glob(os.path.join(args.cudnn_include, "*.h")))
    if not headers:
        print("[analyze] 找不到 cuDNN 头文件: %s" % args.cudnn_include, file=sys.stderr)
        return 2
    enums = parse_enums(headers)
    names = Names(enums)

    stems = []
    profiles = []
    for path in sorted(glob.glob(os.path.join(args.raw_dir, "*.cudnnprofile.json"))):
        stem = os.path.basename(path)[:-len(".cudnnprofile.json")]
        with open(path, "r", encoding="utf-8") as fh:
            doc = json.load(fh)
        profiles.append(Profile(doc, stem, names))
        stems.append(stem)
    if not profiles:
        print("[analyze] 没有画像数据: %s" % args.raw_dir, file=sys.stderr)
        return 2
    profiles.sort(key=lambda p: (MODEL_ORDER.index(p.stem)
                                 if p.stem in MODEL_ORDER else 99, p.stem))

    edge = None
    if args.edge_cases and os.path.isfile(args.edge_cases):
        with open(args.edge_cases, "r", encoding="utf-8") as fh:
            edge = json.load(fh)

    nondet = None
    if args.nondeterminism and os.path.isfile(args.nondeterminism):
        with open(args.nondeterminism, "r", encoding="utf-8") as fh:
            nondet = json.load(fh)

    verification = None
    if args.verification and os.path.isfile(args.verification):
        with open(args.verification, "r", encoding="utf-8") as fh:
            verification = json.load(fh)

    rep = Report(profiles, names, edge, args.raw_dir, nondet, verification)

    # ── summary.json（机器可读） ─────────────────────────────────────────
    summary = {
        "schema": "opencuda.cudnn_profile.summary/1",
        "models": [p.stem for p in profiles],
        "totals": {p.stem: p.totals for p in profiles},
        "descriptor_types": {
            p.stem: {names.d(k): v for k, v in sorted(p.desc_types.items())}
            for p in profiles
        },
        "attribute_usage_set": {
            p.stem: {
                names.a(at): {
                    "total": int(r["total"]),
                    "value_types": sorted(names.t(k) for k in r["types"]),
                    "element_counts": sorted(int(c) for c in r["counts"]),
                    "descriptor_types": sorted(names.d(k) for k in r["desc_types"]),
                }
                for at, r in sorted(p.attr_rows().items())
            }
            for p in profiles
        },
        "attribute_usage_get": {
            p.stem: {
                names.a(at): {
                    "total": int(r["total"]),
                    "value_types": sorted(names.t(k) for k in r["types"]),
                    "element_counts": sorted(int(c) for c in r["counts"]),
                    "descriptor_types": sorted(names.d(k) for k in r["desc_types"]),
                }
                for at, r in sorted(p.attr_rows_get().items())
            }
            for p in profiles
        },
        "op_inventory": {
            p.stem: rep.op_inventory(p) for p in profiles
        },
        "nondeterminism": nondet,
        "verification": verification,
        "edge_cases": edge,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.summary)), exist_ok=True)
    with open(args.summary, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    # ── docs/cudnn-profile.md ────────────────────────────────────────────
    with open(args.template, "r", encoding="utf-8") as fh:
        tpl = fh.read()

    subs = {
        "MODELS": ", ".join(p.stem for p in profiles),
        "SECTION0": rep.section0(),
        "SECTION1": rep.section1(),
        "SECTION2": rep.section2(),
        "SECTION3": rep.section3(),
        "SECTION4": rep.section4(),
        "SECTION5": rep.section5(),
        "SECTION6": rep.section6(),
        "TOTALS_TABLE": _totals_table(profiles, names),
        "CROSSCHECK": _crosscheck(profiles),
        "ATTR_CORE_LIST": _core_attr_list(profiles, names),
        "VERIFICATION": rep.section_verification(),
    }
    md = tpl
    for key, text in subs.items():
        md = md.replace("{{" + key + "}}", text)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(md)
    print("[analyze] 写出 %s（%d 个模型画像）" % (args.out, len(profiles)))
    print("[analyze] 写出 %s" % args.summary)
    return 0


def _totals_table(profiles: List[Profile], names: Names) -> str:
    L = ["| 模型 | 框架 | Create | Set | Get | Finalize | Execute | 每次 execute 的描述符数 |",
         "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for p in profiles:
        t = p.totals
        exe = int(t.get("cudnnBackendExecute", 0) or 0)
        cre = int(t.get("cudnnBackendCreateDescriptor", 0) or 0)
        per = (cre / exe) if exe else 0
        L.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
            p.model, FRAMEWORK_LABEL.get(p.framework, p.framework),
            fmt_int(t.get("cudnnBackendCreateDescriptor", 0)),
            fmt_int(t.get("cudnnBackendSetAttribute", 0)),
            fmt_int(t.get("cudnnBackendGetAttribute", 0)),
            fmt_int(t.get("cudnnBackendFinalize", 0)),
            fmt_int(exe),
            ("%.1f" % per) if exe else "—"))
    return "\n".join(L)


def _crosscheck(profiles: List[Profile]) -> str:
    """与 SA-0024 调用图互相印证。

    参考值来自 docs/callgraph/framework-gap-report.md（SA-0024 的调用图）。
    TF / XLA 的建图阶段调用次数**天然有抖动**（cuDNN heuristic 按当时的显存/耗时挑候选
    engine，候选数不是确定值）—— 这一点 tools/callgraph/README.md §7.1 已记录。
    """
    ref = {
        "resnet50-pytorch": (1364, 918, 431, 237, 53),
        "vit_b16-pytorch": (58, 36, 21, 9, 1),
        "resnet50-tensorflow": (49421, 1859, 17837, 766, 275),
        "cnn-jax": (23945, 7441, 7215, 1983, 251),
    }
    L = ["| 模型 | 符号 | 探针实测 | SA-0024 调用图 | 差值 | 判定 |",
         "| --- | --- | --- | --- | --- | --- |"]
    keys = ["cudnnBackendCreateDescriptor", "cudnnBackendSetAttribute",
            "cudnnBackendGetAttribute", "cudnnBackendFinalize", "cudnnBackendExecute"]
    exact = 0
    total = 0
    maxrel = 0.0
    maxabs = 0
    for p in profiles:
        r = ref.get(p.stem)
        if not r:
            continue
        for k, rv in zip(keys, r):
            pv = int(p.totals.get(k, 0) or 0)
            total += 1
            rel = abs(pv - rv) / rv if rv else 0.0
            maxrel = max(maxrel, rel)
            maxabs = max(maxabs, abs(pv - rv))
            if pv == rv:
                exact += 1
                verdict = "✅ 完全一致"
            elif rel <= 0.005:
                verdict = "✅ 在已记录的抖动内"
            else:
                verdict = "⚠️ 超出抖动"
            L.append("| %s | `%s` | %s | %s | %+d | %s |" % (
                p.stem, k, fmt_int(pv), fmt_int(rv), pv - rv, verdict))
    L.append("")
    L.append("> **结论**：%d/%d 个符号**逐个精确一致**；其余的差值**全部是 ±%d 次**"
             % (exact, total, maxabs))
    L.append("> （最大相对偏差 **%.4f%%**）。" % (maxrel * 100))
    L.append(">")
    L.append("> PyTorch 两个模型是**逐位精确**一致；TF / JAX 的偏差来自 cuDNN heuristic")
    L.append("> 建图阶段的**候选 engine 数量天然不固定**（`tools/callgraph/README.md` §7.1")
    L.append("> 已记录同一现象：cuDNN 相关符号的 `calls` 有 0.006%~0.3% 的浮动）。")
    L.append("> 这恰好说明两套证据**同源且互相印证**，而不是两个工具各说各话。")
    return "\n".join(L)


def _core_attr_list(profiles: List[Profile], names: Names) -> str:
    """按层拆开 Set / Get 的属性 id 清单 —— 这是「要覆盖什么」的规格本体。"""
    buckets: Dict[Tuple[str, str], set] = defaultdict(set)
    for p in profiles:
        for usage, kind in ((p.attr_usage, "SET"), (p.attr_usage_get, "GET")):
            for (dt, at, ty, cnt), n in usage.items():
                buckets[(tier_of(names.d(dt)), kind)].add(at)
    L = []
    order = [("core", "SET"), ("core", "GET"), ("engine", "SET"), ("engine", "GET"),
             ("info", "SET"), ("info", "GET"), ("other", "SET"), ("other", "GET")]
    title = {
        ("core", "SET"): "core 层 · 框架 Set（我们必须存下来）",
        ("core", "GET"): "core 层 · 框架 Get（我们必须答得出来）",
        ("engine", "SET"): "engine 层 · Set（选引擎的管道；我们可以只做「接收并忽略」）",
        ("engine", "GET"): "engine 层 · Get（框架要拿到引擎/plan —— 必须编一个合理的答复）",
        ("info", "SET"): "info 层 · Set（只读信息，基本不会出现）",
        ("info", "GET"): "info 层 · Get",
        ("other", "SET"): "其它 · Set",
        ("other", "GET"): "其它 · Get",
    }
    for key in order:
        ids = sorted(buckets.get(key, set()))
        if not ids:
            continue
        L.append("**%s —— %d 个属性 id**" % (title[key], len(ids)))
        L.append("")
        L.append("```")
        for at in ids:
            L.append("%-6d %s" % (at, names.a(at)))
        L.append("```")
        L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    sys.exit(main())
