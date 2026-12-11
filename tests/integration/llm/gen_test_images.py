#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 2.3 · 生成 MinerU 测试文档图像（PIL + DejaVuSans，确定性）。
   4 类页面：纯文本 / 表格 / 公式 / 混合。A4 @150dpi (1240x1754)，白底黑字。
   用途：VLM(A/B) 对照输入 —— 对比的是官方 vs OpenCuda 在同一输入上的输出，
   图像内容本身不需完美，但需是 MinerU 可解析的真实文档样式。"""
import os, sys
from PIL import Image, ImageDraw, ImageFont

# 输出目录：argv[1]（阶段 2.3 实测用 ~/phase23/test_images）
OUT = os.path.expanduser(sys.argv[1]) if len(sys.argv) > 1 else os.path.expanduser("~/phase23/test_images")
os.makedirs(OUT, exist_ok=True)
W, H = 1240, 1754  # A4 @150dpi
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_M = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"

def font(sz, bold=False, mono=False):
    p = FONT_M if mono else (FONT_B if bold else FONT)
    if not os.path.exists(p):
        p = FONT
    if not os.path.exists(p):
        return ImageFont.load_default()  # 无系统 TTF 时的最后回退
    return ImageFont.truetype(p, sz)

def new_page():
    img = Image.new("RGB", (W, H), "white")
    return img, ImageDraw.Draw(img)

def wrap(text, fnt, draw, max_w):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if draw.textlength(t, font=fnt) <= max_w:
            cur = t
        else:
            if cur: lines.append(cur)
            cur = w
    if cur: lines.append(cur)
    return lines

# ── 页 1：纯文本（科技文档段落）────────────────────────────────────────
def page_text():
    img, d = new_page()
    d.text((90, 80), "Chapter 7: Neural Network Acceleration", font=font(40, bold=True), fill="black")
    d.line([(90, 140), (W-90, 140)], fill="black", width=2)
    body = [
        "General matrix multiplication is the computational backbone of modern deep learning. "
        "A typical transformer block contains four large linear projections for attention and "
        "three gated linear units for the feed-forward network. Each projection is a matrix "
        "multiply whose dimensions range from a few hundred to over fifty thousand.",
        "On a GPU, these operations are dispatched through cuBLAS and cuBLASLt. The library "
        "selects kernels based on shape, dtype, and epilogue fusion. When a compatible kernel "
        "exists, the work is executed locally; otherwise it is forwarded to the reference "
        "implementation. Correctness is verified by differential testing against the official "
        "stack under a fixed random seed.",
        "The half-precision path uses tensor cores with WMMA tiles. Accumulation order differs "
        "from the reference, so results are compared within a tolerance rather than bitwise. "
        "Token-level greedy decoding provides a discrete, reproducible end-to-end signal.",
    ]
    y = 180
    f = font(26)
    for para in body:
        for ln in wrap(para, f, d, W-180):
            d.text((90, y), ln, font=f, fill="black"); y += 40
        y += 24
    d.text((90, H-90), "— 1 —", font=font(22), fill="black")
    img.save(f"{OUT}/page_text.png")

# ── 页 2：表格（带网格线）──────────────────────────────────────────────
def page_table():
    img, d = new_page()
    d.text((90, 80), "Table 3: Kernel Latency Comparison (ms)", font=font(36, bold=True), fill="black")
    rows = [
        ["Operator", "Shape (MxKxN)", "dtype", "Official", "OpenCuda"],
        ["GemmEx", "4096x4096x4096", "fp16", "0.82", "0.85"],
        ["GemmEx", "2048x8192x2048", "fp16", "1.31", "1.28"],
        ["LtMatmul", "512x4096x14336", "bf16", "0.44", "0.47"],
        ["GemmEx", "8192x8192x512", "bf16", "0.61", "0.63"],
        ["Gemv", "1x4096x4096", "fp16", "0.09", "0.10"],
        ["LtMatmul", "2048x2048x2048", "fp16", "0.27", "0.29"],
    ]
    f = font(24); fb = font(24, bold=True)
    x0, y0 = 90, 170
    col_w = [220, 320, 110, 180, 180]
    row_h = 64
    # 表头
    x = x0
    for j, cell in enumerate(rows[0]):
        d.text((x+12, y0+18), cell, font=fb, fill="black"); x += col_w[j]
    # 网格
    total_w = sum(col_w); total_h = row_h * len(rows)
    d.rectangle([x0, y0, x0+total_w, y0+total_h], outline="black", width=2)
    for i in range(1, len(rows)):
        d.line([(x0, y0+i*row_h), (x0+total_w, y0+i*row_h)], fill="black", width=1)
    x = x0
    for w in col_w[:-1]:
        x += w; d.line([(x, y0), (x, y0+total_h)], fill="black", width=1)
    # 数据行
    for i, row in enumerate(rows[1:], start=1):
        x = x0
        for j, cell in enumerate(row):
            d.text((x+12, y0+i*row_h+18), cell, font=f, fill="black"); x += col_w[j]
    d.text((90, y0+total_h+50), "All measurements on RTX 4070 Laptop, CUDA 13.0, -O2 build.",
           font=font(22), fill="black")
    img.save(f"{OUT}/page_table.png")

# ── 页 3：公式（数学文档）──────────────────────────────────────────────
def page_formula():
    img, d = new_page()
    d.text((90, 80), "Section 2: Mathematical Foundations", font=font(36, bold=True), fill="black")
    f = font(28); fm = font(26, mono=True)
    y = 170
    blocks = [
        ("text", "The attention mechanism is defined as:"),
        ("formula", "Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V"),
        ("text", "where Q, K, V are the query, key, and value matrices, and d_k is the key dimension."),
        ("text", "The feed-forward network uses a gated linear unit:"),
        ("formula", "FFN(x) = (x W_gate ⊙ GELU(x W_up)) W_down"),
        ("text", "Layer normalization stabilizes the activations:"),
        ("formula", "LayerNorm(x) = (x - mean(x)) / sqrt(var(x) + eps) ⊙ gamma + beta"),
        ("text", "The softmax over the vocabulary produces a probability distribution:"),
        ("formula", "p_i = exp(z_i) / sum_j exp(z_j)"),
        ("text", "Gradient descent updates the weights W as follows:"),
        ("formula", "W_{t+1} = W_t - eta * grad(W_t)"),
    ]
    for kind, content in blocks:
        if kind == "text":
            for ln in wrap(content, f, d, W-180):
                d.text((90, y), ln, font=f, fill="black"); y += 42
        else:
            d.text((140, y), content, font=fm, fill="black"); y += 52
        y += 10
    img.save(f"{OUT}/page_formula.png")

# ── 页 4：混合（标题+文本+小表+公式）───────────────────────────────────
def page_mixed():
    img, d = new_page()
    d.text((90, 80), "Report: Differential Testing Summary", font=font(38, bold=True), fill="black")
    d.line([(90, 138), (W-90, 138)], fill="black", width=2)
    f = font(25)
    y = 175
    for ln in wrap("This report summarizes the differential testing campaign between the official "
                   "CUDA toolkit and the OpenCuda reimplementation. Coverage is tracked per symbol "
                   "with tolerance-based comparison.", f, d, W-180):
        d.text((90, y), ln, font=f, fill="black"); y += 38
    y += 20
    # 小表
    d.text((90, y), "Result Snapshot", font=font(28, bold=True), fill="black"); y += 50
    small = [["Library", "Symbols", "T share"],
             ["libcudart", "512", "61%"],
             ["libcublas", "384", "58%"],
             ["libcublasLt", "256", "52%"],
             ["libcudnn", "442", "49%"]]
    fs = font(22); x0 = 120; col = [220, 160, 140]; rh = 50
    for i, row in enumerate(small):
        x = x0
        for j, cell in enumerate(row):
            d.text((x, y), cell, font=(fs if i else font(22, bold=True)), fill="black"); x += col[j]
        y += rh
    d.rectangle([x0-10, y-rh*len(small)-8, x0+sum(col)+10, y-8], outline="black", width=2)
    y += 30
    for ln in wrap("Key finding: all GEMM faces of the LLM lifeline are computed locally, with "
                   "token-identical greedy output on Qwen2.5-1.5B fp16.", f, d, W-180):
        d.text((90, y), ln, font=f, fill="black"); y += 38
    img.save(f"{OUT}/page_mixed.png")

page_text(); page_table(); page_formula(); page_mixed()
print("生成完成:", sorted(os.listdir(OUT)))
for fn in sorted(os.listdir(OUT)):
    p = f"{OUT}/{fn}"
    print(f"  {fn}: {Image.open(p).size}  {os.path.getsize(p)//1024} KB")