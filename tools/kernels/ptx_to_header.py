#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 nvcc 产出的 PTX 文件转成一个 C 头文件（字符串字面量）。

为什么需要它
------------
自写内核（``src/kernels/*.cu``）**不进 .so 的代码段**，而是编译成 PTX，
运行时由 CUDA 驱动用 ``cuModuleLoadData`` 加载（理由见 CMakeLists.txt
「CUDA toolkit（可选）」一节的架构说明）。

PTX 必须**内嵌**进产物，不能作为旁边的 ``.ptx`` 文件存在：
差分框架会把产物目录整体搬走，产物必须能单独拷贝使用。

输出形如::

    static const char kgemm_kernel_ptx[] =
        "// generated ...\\n"
        ".version 8.7\\n"
        ...;
    static const std::size_t kgemm_kernel_ptx_size = sizeof(kgemm_kernel_ptx) - 1;

用法::

    python3 tools/kernels/ptx_to_header.py --ptx <in.ptx> --out <out.h> --symbol <name>

``--symbol`` 给的是**基名**（例如 ``gemm_kernel``），生成的变量名是
``k<symbol>_ptx`` 与 ``k<symbol>_ptx_size``。

确定性
------
输出**不含时间戳、不含绝对路径**（只含 PTX 的 basename）——
这样同一份 PTX 永远生成逐字节相同的头文件（可复现构建，AGENTS.md §7.3）。
"""

import argparse
import os
import sys

# 生成的头文件里，字符串字面量每行的最大字符数。
# 太长的行会让编译器解析变慢，也会让人工 review 时难读。
_CHUNK = 92


def _escape(data: bytes) -> str:
    """把字节序列转成 C 字符串字面量的内容（**不含**两侧的引号）。

    只转义必须转义的：``"``、``\\``、换行、制表符，以及所有不可打印字节。
    不可打印字节用**三位八进制**（``\\ooo``）而不是 ``\\xNN`` ——
    因为 ``\\x`` 后面紧跟十六进制数字时，C 的解析器会把那个数字一起吃掉
    （``"\\x41"`` 后面跟 ``"B"`` 会变成一个字符）。
    """
    out = []
    for b in data:
        if b == 0x22:      # "
            out.append('\\"')
        elif b == 0x5C:    # \
            out.append('\\\\')
        elif b == 0x0A:    # \n
            out.append('\\n')
        elif b == 0x09:    # \t
            out.append('\\t')
        elif 0x20 <= b <= 0x7E:
            out.append(chr(b))
        else:
            out.append('\\%03o' % b)
    return ''.join(out)


def _chunks(text: str):
    """把转义后的文本按 ``_CHUNK`` 切成多行（每行是 C 的相邻字符串字面量）。"""
    lines = []
    cur = []
    cur_len = 0
    for piece in _split_escaped(text):
        if cur_len + len(piece) > _CHUNK and cur:
            lines.append(''.join(cur))
            cur = []
            cur_len = 0
        cur.append(piece)
        cur_len += len(piece)
    if cur:
        lines.append(''.join(cur))
    return lines


def _split_escaped(text: str):
    """按**转义后的单元**切分，保证不会把一个转义序列劈成两半。"""
    i = 0
    n = len(text)
    while i < n:
        if text[i] == '\\':
            # 形如 \n \t \" \\ \ooo —— 长度 2 或 4
            if i + 3 < n and text[i + 1].isdigit():
                piece = text[i:i + 4]
                i += 4
            else:
                piece = text[i:i + 2]
                i += 2
            yield piece
        else:
            yield text[i]
            i += 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="PTX → C 头文件（内嵌用）")
    ap.add_argument("--ptx", required=True, help="输入的 .ptx 文件")
    ap.add_argument("--out", required=True, help="输出的 .h 文件")
    ap.add_argument("--symbol", required=True,
                    help="基名，例如 gemm_kernel → 变量 kgemm_kernel_ptx")
    args = ap.parse_args(argv)

    if not os.path.isfile(args.ptx):
        print("错误：找不到 PTX 文件：%s" % args.ptx, file=sys.stderr)
        return 2
    with open(args.ptx, "rb") as fh:
        data = fh.read()
    if not data.strip():
        print("错误：PTX 文件是空的：%s" % args.ptx, file=sys.stderr)
        return 2

    guard = "OPENCUDA_GENERATED_PTX_%s_H_" % args.symbol.upper()
    escaped = _escape(data)
    body = _chunks(escaped)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("// 自动生成 —— 不要手改。\n")
        fh.write("//\n")
        fh.write("// 源：%s（由 nvcc -ptx 产生）\n" % os.path.basename(args.ptx))
        fh.write("// 用途：内嵌进 .so，运行时交给 CUDA 驱动 cuModuleLoadData 加载。\n")
        fh.write("//\n")
        fh.write("// ⚠️ 本文件**不含**时间戳与绝对路径 → 同一份 PTX 永远生成逐字节相同的头文件。\n")
        fh.write("\n")
        fh.write("#ifndef %s\n#define %s\n\n" % (guard, guard))
        fh.write("#include <cstddef>\n\n")
        fh.write("namespace opencuda {\nnamespace kernels {\n\n")
        fh.write("// %s 的 PTX 文本（字符串末尾的 NUL 不计入 size）。\n" % args.symbol)
        fh.write("static const char k%s_ptx[] =\n" % args.symbol)
        for line in body:
            fh.write('    "%s"\n' % line)
        fh.write("    ;\n\n")
        fh.write("static const std::size_t k%s_ptx_size = sizeof(k%s_ptx) - 1;\n\n"
                 % (args.symbol, args.symbol))
        fh.write("}  // namespace kernels\n}  // namespace opencuda\n\n")
        fh.write("#endif  // %s\n" % guard)

    print("[ptx_to_header] %s → %s（PTX %d 字节 / %d 行）"
          % (os.path.basename(args.ptx), os.path.basename(args.out), len(data), len(body)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
