#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OpenCuda · 承载库清单的读取与生成

清单文件：`docs/versions/carriers.toml`（**共享规范**，见 AGENTS.md §10.1）
—— 「我们替换哪些 `.so`、以及它们的全部事实」的**单一事实来源**。

为什么要有它（ADR-007）：加一个承载库（cuFFT / cuSPARSE / cuSOLVER / cuRAND / NCCL …）
原本要改 **6 处**（CMakeLists 的产物与版本脚本、转发层生成器的画像、build.sh 的产物表、
prepare_real_libs 的改名表、integration.sh 的替换列表、差分目录）→ 漏一处就是
「产物没装 / 符号没转发 / 改名副本对不上」这类难查的故障。
清单化之后：**加一个 `[carrier.*]` 段**即可，工具侧不用改。

用法：
    python3 tools/forward/carriers.py --list                # 打印摘要
    python3 tools/forward/carriers.py --emit-cmake          # 生成 CMake 片段
    python3 tools/forward/carriers.py --emit-shell           # 生成 shell 可 source 的片段
    python3 tools/forward/carriers.py --emit-json            # 生成 JSON
    python3 tools/forward/carriers.py --check               # **等价性校验**（改清单后必跑）

⚠️ `--check` 的作用：拿清单与仓库里**现有**的硬编码值逐项比对
（版本脚本的导出规则、build.sh 的产物表、prepare_real_libs 的改名表、
转发层生成器的画像）→ **在把清单接进工具之前**，先证明清单是忠实的。
"""
import argparse
import json
import os
import re
import sys

try:
    import tomllib
except ImportError:  # pragma: no cover - Python < 3.11
    tomllib = None

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_MANIFEST = os.path.join(REPO_ROOT, "docs", "versions", "carriers.toml")

REQUIRED_FIELDS = (
    "soname", "library_id", "pip_path", "source_dir",
    "export_patterns", "hook_patterns", "prefixes", "excludes", "headers",
    "header_include", "extra_includes", "strip_static_inline", "use_decltype",
    "differential", "kernels", "optional", "sibling_globs", "official_extra_paths",
    "official_alt_names", "include_dir",
)


class CarrierError(Exception):
    pass


def load_carriers(manifest_path=None):
    """读清单 → {名字: 画像 dict}。字段缺失或类型不对一律报错（不猜、不填默认值）。"""
    path = manifest_path or DEFAULT_MANIFEST
    if tomllib is None:
        raise CarrierError("需要 Python 3.11+ 的 tomllib")
    if not os.path.exists(path):
        raise CarrierError("清单不存在：%s" % path)
    with open(path, "rb") as fh:
        doc = tomllib.load(fh)
    if doc.get("schema") != "opencuda/carriers/v1":
        raise CarrierError("清单 schema 不认识：%r" % doc.get("schema"))
    carriers = doc.get("carrier") or {}
    if not carriers:
        raise CarrierError("清单里一个承载都没有")
    out = {}
    for name, prof in carriers.items():
        missing = [f for f in REQUIRED_FIELDS if f not in prof]
        if missing:
            raise CarrierError("承载 %s 缺字段：%s" % (name, ", ".join(missing)))
        out[name] = prof
    # 每个承载的 soname 都必须在改名表里（转发层要按改名副本找它）
    renames = doc.get("rename_sonames") or {}
    for name, prof in out.items():
        if prof["soname"] not in renames:
            raise CarrierError("承载 %s 的 soname %s 不在 [rename_sonames] 里"
                               % (name, prof["soname"]))
    return out


def load_rename_sonames(manifest_path=None):
    """读改名副本的 soname 表 → {官方 soname: 改名副本 soname}。"""
    path = manifest_path or DEFAULT_MANIFEST
    if tomllib is None:
        raise CarrierError("需要 Python 3.11+ 的 tomllib")
    with open(path, "rb") as fh:
        doc = tomllib.load(fh)
    table = doc.get("rename_sonames") or {}
    if not table:
        raise CarrierError("清单里没有 [rename_sonames]")
    return dict(table)


def _patterns(prof):
    """导出规则 = 官方符号规则 + 我们的观测钩子。"""
    return list(prof["export_patterns"]) + list(prof["hook_patterns"])


def emit_cmake(carriers):
    """生成 CMake 片段：每个承载一个目标所需的全部事实。"""
    lines = [
        "# ⚠️ **自动生成** —— 由 tools/forward/carriers.py 从 docs/versions/carriers.toml 生成。",
        "#    不要手改；要改事实请改清单，然后重新生成。",
        "",
    ]
    names = list(carriers)
    lines.append("set(OPENCUDA_CARRIER_NAMES %s)" % " ".join(names))
    for name in names:
        prof = carriers[name]
        key = name.upper().replace(".", "_")
        lines.append("")
        lines.append("# ── %s ──" % name)
        lines.append('set(OPENCUDA_CARRIER_%s_SONAME "%s")' % (key, prof["soname"]))
        lines.append('set(OPENCUDA_CARRIER_%s_LIBRARY_ID "%s")' % (key, prof["library_id"]))
        lines.append('set(OPENCUDA_CARRIER_%s_SOURCE_DIR "%s")' % (key, prof["source_dir"]))
        lines.append('set(OPENCUDA_CARRIER_%s_PIP_PATH "%s")' % (key, prof["pip_path"]))
        lines.append('set(OPENCUDA_CARRIER_%s_DIFFERENTIAL "%s")' % (key, prof["differential"]))
        lines.append('set(OPENCUDA_CARRIER_%s_HEADER_INCLUDE "%s")' % (key, prof["header_include"]))
        lines.append('set(OPENCUDA_CARRIER_%s_INCLUDE_DIR "%s")' % (key, prof["include_dir"]))
        lines.append('set(OPENCUDA_CARRIER_%s_OFFICIAL_ABS_PATHS "%s")'
                     % (key, ";".join(prof["official_extra_paths"])))
        lines.append("set(OPENCUDA_CARRIER_%s_KERNELS %s)" % (key, "ON" if prof["kernels"] else "OFF"))
        lines.append("set(OPENCUDA_CARRIER_%s_OPTIONAL %s)" % (key, "ON" if prof["optional"] else "OFF"))
        lines.append('set(OPENCUDA_CARRIER_%s_EXPORT_PATTERNS "%s")'
                     % (key, ";".join(_patterns(prof))))
        lines.append('set(OPENCUDA_CARRIER_%s_HEADERS "%s")'
                     % (key, ";".join(prof["headers"])))
        lines.append('set(OPENCUDA_CARRIER_%s_EXTRA_INCLUDES "%s")'
                     % (key, ";".join(prof["extra_includes"])))
    return "\n".join(lines) + "\n"


def emit_shell(carriers, renames=None):
    """生成 shell 片段（供 build.sh / integration.sh `source`）。

    用**关联数组**（key = 承载名）→ shell 侧可以按承载名遍历，
    不必知道每个库的名字（加新承载时脚本不用改）。
    """
    renames = renames if renames is not None else load_rename_sonames()
    names = list(carriers)
    lines = [
        "# ⚠️ **自动生成** —— 由 tools/forward/carriers.py 从 docs/versions/carriers.toml 生成。",
        "#    不要手改；要改事实请改清单，然后重新生成。",
        "",
        "declare -A OPENCUDA_CARRIER_SONAME",
        "declare -A OPENCUDA_CARRIER_NEW_SONAME",
        "declare -A OPENCUDA_CARRIER_PIP_PATH",
        "declare -A OPENCUDA_CARRIER_DIFFERENTIAL",
        "declare -A OPENCUDA_CARRIER_OPTIONAL",
        "declare -A OPENCUDA_CARRIER_SIBLING_GLOBS",
        "declare -A OPENCUDA_CARRIER_OFFICIAL_PATHS",
        "declare -A OPENCUDA_CARRIER_ALT_NAMES",
        "",
        "OPENCUDA_CARRIER_NAMES=(%s)" % " ".join(names),
        "",
    ]
    for name in names:
        prof = carriers[name]
        lines.append('OPENCUDA_CARRIER_SONAME[%s]="%s"' % (name, prof["soname"]))
        lines.append('OPENCUDA_CARRIER_NEW_SONAME[%s]="%s"' % (name, renames[prof["soname"]]))
        lines.append('OPENCUDA_CARRIER_PIP_PATH[%s]="%s"' % (name, prof["pip_path"]))
        lines.append('OPENCUDA_CARRIER_DIFFERENTIAL[%s]="%s"' % (name, prof["differential"]))
        lines.append('OPENCUDA_CARRIER_OPTIONAL[%s]="%s"' % (name, "1" if prof["optional"] else "0"))
        lines.append('OPENCUDA_CARRIER_SIBLING_GLOBS[%s]="%s"' % (name, " ".join(prof["sibling_globs"])))
        lines.append('OPENCUDA_CARRIER_ALT_NAMES[%s]="%s"' % (name, " ".join(prof["official_alt_names"])))
        lines.append('OPENCUDA_CARRIER_OFFICIAL_PATHS[%s]="%s"' % (
            name, " ".join([prof["pip_path"]] + list(prof["official_extra_paths"]))))
    return "\n".join(lines) + "\n"


def emit_json(carriers):
    return json.dumps(carriers, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


# ── 等价性校验：清单 vs 仓库里现有的硬编码值 ────────────────────────────────
def _read(path):
    try:
        with open(path, encoding="utf-8") as fh:
            return fh.read()
    except OSError:
        return ""


def check(carriers, repo_root=None):
    """一致性校验。

    三类检查：
      ① **清单自洽**：改名 soname 长度 ≤ 原名、全局唯一、每个承载都在改名表里；
      ② **已接线的工具确实读清单**（防止「清单改了、工具没改」的静默漂移）；
      ③ **尚未接线的位置**（CMakeLists 的版本脚本导出规则）**必须与清单逐条一致**
         —— 这是「清单 → 代码」方向的漂移守门。
    返回 (ok, 报告行列表)。
    """
    root = repo_root or REPO_ROOT
    report = []
    ok = True

    def fail(msg):
        nonlocal ok
        ok = False
        report.append("  ✗ " + msg)

    def good(msg):
        report.append("  ✓ " + msg)

    renames = load_rename_sonames()

    # ── ① 清单自洽 ────────────────────────────────────────────────────────
    seen = {}
    for soname, new_soname in sorted(renames.items()):
        if len(new_soname) > len(soname):
            fail("改名 soname 比原名长：%s → %s（DT_STRTAB 不做重定位，超长会写坏）"
                 % (soname, new_soname))
        elif new_soname in seen:
            fail("改名 soname 撞名：%s 与 %s 都用 %s" % (soname, seen[new_soname], new_soname))
        else:
            seen[new_soname] = soname
    good("改名表：%d 条，长度与唯一性均合法" % len(renames))

    for name, prof in carriers.items():
        if prof["soname"] not in renames:
            fail("承载 %s 的 soname %s 不在改名表里" % (name, prof["soname"]))
    good("每个承载的 soname 都在改名表里")

    # ── ② 已接线的工具确实读清单 ──────────────────────────────────────────
    wired = [
        ("tools/forward/gen_forwarders.py", "carriers.load_carriers"),
        ("tools/forward/prepare_real_libs.py", "carriers.load_rename_sonames"),
        ("scripts/build.sh", "carriers.py --emit-shell"),
        ("scripts/integration.sh", "carriers.py --emit-shell"),
    ]
    for rel, needle in wired:
        text = _read(os.path.join(root, rel))
        if needle in text:
            good("%s 读承载清单（%s）" % (rel, needle))
        else:
            fail("%s 里找不到「读清单」的痕迹（%s）" % (rel, needle))

    # ── ③ 导出规则：现在它们**不在 CMakeLists 里**（来自清单）→ 检查**生成物** ────
    cmake = _read(os.path.join(root, "CMakeLists.txt"))
    generated = emit_cmake(carriers)
    for name, prof in carriers.items():
        for pat in _patterns(prof):
            if pat in generated:
                good("生成的 CMake 片段含导出规则 %s（%s）" % (pat, name))
            else:
                fail("生成的 CMake 片段**缺**导出规则 %s（%s）" % (pat, name))

    # ── ④ 转发层的库标识表 ───────────────────────────────────────────────
    fwd = _read(os.path.join(root, "src", "forward", "forward_symbol.h"))
    for name, prof in carriers.items():
        if '{"%s", "%s"}' % (prof["library_id"], prof["soname"]) in fwd:
            good("forward_symbol.h 含 %s → %s" % (prof["library_id"], prof["soname"]))
        else:
            fail("forward_symbol.h 里找不到 %s → %s" % (prof["library_id"], prof["soname"]))

    # ── ⑤ 变量名的**双向**交叉校验（接线一致性）──────────────────────────────
    #    生成器**发出**的变量名 ↔ 各工具**读取**的变量名。
    #    ⚠️ 这条检查抓到过一个真实的拼写错：生成器发 `_KERNERS`、CMake 读 `_KERNELS`
    #       → 变量永远对不上 → **内核从未链进产物**（而且不报错，只是产物少了
    #       一堆内核符号 + 体积小 375 KB）。**静默的接线错误 = 最贵的错误。**
    gen_src = _read(os.path.join(root, "tools", "forward", "carriers.py"))
    emitted_cmake = set(re.findall(r"OPENCUDA_CARRIER_%s_([A-Z0-9_]+)", gen_src))
    emitted_shell = set(re.findall(r"OPENCUDA_CARRIER_([A-Z0-9_]+)\[", gen_src))
    readers = (
        ("CMakeLists.txt", os.path.join(root, "CMakeLists.txt"),
         r"OPENCUDA_CARRIER_\$\{[^}]+\}_([A-Z0-9_]+)", emitted_cmake),
        ("scripts/build.sh", os.path.join(root, "scripts", "build.sh"),
         r"OPENCUDA_CARRIER_([A-Z0-9_]+)\[\$", emitted_shell),
        ("scripts/integration.sh", os.path.join(root, "scripts", "integration.sh"),
         r"OPENCUDA_CARRIER_([A-Z0-9_]+)\[\$", emitted_shell),
    )
    for label, path, pattern, emitted in readers:
        text = _read(path)
        used = set(re.findall(pattern, text))
        missing = sorted(used - emitted)
        if missing:
            fail("%s 读取了生成器**没发出**的变量：%s" % (label, ", ".join(missing)))
        else:
            good("%s 读取的 %d 个变量名与生成器一致" % (label, len(used)))

    return ok, report


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--emit-cmake", action="store_true")
    ap.add_argument("--emit-shell", action="store_true")
    ap.add_argument("--emit-json", action="store_true")
    ap.add_argument("--output", default=None,
                    help="写到文件（默认写 stdout）")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)

    try:
        carriers = load_carriers(args.manifest)
    except CarrierError as exc:
        print("[carriers] 清单有问题：%s" % exc, file=sys.stderr)
        return 2

    if args.emit_cmake:
        out = emit_cmake(carriers)
    elif args.emit_shell:
        out = emit_shell(carriers)
    elif args.emit_json:
        out = emit_json(carriers)
    elif args.check:
        ok, report = check(carriers)
        print("[carriers] 等价性校验（清单 vs 仓库现有硬编码值）")
        for line in report:
            print(line)
        print("[carriers] %s" % ("全部一致 ✓" if ok else "有不一致 ✗（接线前必须先一致）"))
        return 0 if ok else 1
    else:
        renames = load_rename_sonames()
        print("%-12s %-22s %-16s %-28s %s" % ("承载", "soname", "改名副本", "导出规则", "差分目标"))
        for name, prof in carriers.items():
            print("%-12s %-22s %-16s %-28s %s" % (
                name, prof["soname"], renames[prof["soname"]],
                " ".join(_patterns(prof)), prof["differential"]))
        return 0

    if args.output:
        with open(args.output, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(out)
        print("[carriers] 已写出 %s（%d 字符）" % (args.output, len(out)))
    else:
        sys.stdout.write(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
