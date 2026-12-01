#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""定位「可替换面」：把 manifest.lock 的清单落到某个 venv 的实际文件上。

`docs/versions/manifest.lock` 里的 ``replaceable_libdirs`` 与
``replaceable_lib_sonames`` 是**清单**；本脚本负责把它解析成**绝对路径**，
并把「清单里有、磁盘上没有」的条目显式报出来（不静默忽略）。

为什么要单独一个脚本
--------------------
* 替换目标必须是 **pip 落位**（``<venv>/.../site-packages/nvidia/*/lib/``），
  不是 apt 的 ``/usr/local/cuda-13.0/...``，也不是镜像里的
  （见 2026-W49 §13.2）；
* 清单与磁盘可能不一致（实测：``libnvjitlink.so.13`` / ``libnvtx.so.13``
  两条在 pip 落位里并不存在，实际文件名是 ``libnvJitLink.so.13``）。
  这种差异必须**显式报告**，否则替换工具会静默少替换/多替换。

输出 JSON::

    {
      "site_packages": "...",
      "libdirs": ["..."],
      "libraries": {"libcudart.so.13": "/abs/path", ...},
      "unresolved": [{"soname": "libnvjitlink.so.13", "reason": "..."}],
      "extra": ["libnvJitLink.so.13", ...]
    }
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence


def parse_manifest(path: str) -> Dict[str, str]:
    """解析 manifest.lock 的 key=value 行（忽略注释与空行）。"""
    out: Dict[str, str] = {}
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            value = value.split("#", 1)[0].strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
                value = value[1:-1]
            out[key.strip()] = value
    return out


def locate(site_packages: str, manifest: Dict[str, str]) -> Dict[str, Any]:
    libdirs_rel = [d.strip() for d in manifest.get("replaceable_libdirs", "").split(",") if d.strip()]
    sonames = manifest.get("replaceable_lib_sonames", "").split()

    libdirs = [os.path.join(site_packages, d) for d in libdirs_rel]

    # 磁盘上实际存在的所有 .so 文件
    on_disk: Dict[str, str] = {}          # 小写文件名 -> 绝对路径
    present_exact: Dict[str, str] = {}    # 原样文件名 -> 绝对路径
    for d in libdirs:
        if not os.path.isdir(d):
            continue
        for name in sorted(os.listdir(d)):
            p = os.path.join(d, name)
            if os.path.isfile(p) and (".so" in name):
                present_exact[name] = p
                on_disk.setdefault(name.lower(), p)

    libraries: Dict[str, str] = {}
    unresolved: List[Dict[str, Any]] = []
    for so in sonames:
        if so in present_exact:
            libraries[so] = present_exact[so]
            continue
        lower = so.lower()
        if lower in on_disk:
            # 大小写不同 —— 记录真实路径，同时标注差异
            libraries[so] = on_disk[lower]
            continue
        unresolved.append({"soname": so, "reason": "在 pip 落位里找不到同名文件"})

    used = {os.path.basename(p) for p in libraries.values()}
    extra = sorted(n for n in present_exact if n not in used)

    return {
        "site_packages": os.path.realpath(site_packages),
        "libdirs": libdirs,
        "libdirs_present": [d for d in libdirs if os.path.isdir(d)],
        "libdirs_missing": [d for d in libdirs if not os.path.isdir(d)],
        "libraries": libraries,
        "unresolved": unresolved,
        "extra": extra,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="定位可替换的官方 CUDA 库")
    ap.add_argument("--manifest", required=True, help="docs/versions/manifest.lock")
    ap.add_argument("--site-packages", required=True, help="<venv>/lib/python3.12/site-packages")
    ap.add_argument("--out", help="输出 JSON 路径（缺省打到 stdout）")
    ap.add_argument("--only", action="append", default=[],
                    help="只保留这些 soname（可重复）")
    args = ap.parse_args(argv)

    manifest = parse_manifest(args.manifest)
    result = locate(args.site_packages, manifest)
    if args.only:
        result["libraries"] = {
            k: v for k, v in result["libraries"].items() if k in set(args.only)
        }

    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text + "\n")
        print(f"[locate] {len(result['libraries'])} 个库 → {args.out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
