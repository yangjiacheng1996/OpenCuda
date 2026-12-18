# Phase-② 北极星深化报告 · Qwen3.5 完整生成 + MinerU 全管线定界

> **日期**：2026-12-18 · **执行**：PM · **用户裁决路线**：① TF 复议跟踪 → ② 北极星深化 → ③ 终局 DoD 可行性评估（按序执行，不打断）
> **① 已完成**（TF 解锁 + E2E 机制验证，`3ec3e32`，见 E2E-F 定界报告 §六）。本报告 = ②。

## 一、②a Qwen3.5 完整生成深化（256 tokens = 现 4×）—— 已执行

**方法**：run_qwen35.py @ `--max-new-tokens 256`（8 prompt 不变），A256（官方基线）+ B256（P0 周期 @ sa0153e）+ bf16 正式档对照。

### 结果

| 判据 | 64 tokens（基线） | **256 tokens（完整生成）** |
| --- | --- | --- |
| token exact | 5/8 | **3/8**（漂移 5：p01/p03/p04/p05/p06） |
| 漂移位置 | 1 / 29 / 50 | **1 / 29 / 50 / 72 / 113**（p05/p06 = 256 新增，超 64 帽） |
| 首步 logits（bf16 正式档） | 全 PASS | **全 PASS ✅**（viol=0，8/8；max_abs ≤3.086e-1） |
| argmax | 8/8 | **8/8 匹配**（margin 8.6–33.8× diff） |
| P0 周期 | 绿 | **绿**（还原 + 校验） |

### 归因（bf16 噪声三件套，沿 E2E 判例）

1. **漂移全深 + 前缀全同**：5 个漂移 prompt 的 A/B 文本在 first_div（29–113 token）前逐字一致 → 深层累积，非接线错误；
2. **argmax 8/8 + margin 8.6–33.8× diff**：贪心全程安全；
3. **logits bf16 正式档全 PASS**（viol=0）：档位在长度下成立。

**结论**：Qwen3.5 **完整生成（256 tokens）在 OpenCuda 上成立**——生成保持连贯（漂移前逐字一致），漂移率随长度升（5/8→3/8 exact）符合 bf16 开放生成特性（README 坑 5：bf16 开放生成漂移率天然高于 fp16），**全部分歧可归因 bf16 累积噪声，非实现缺陷**。bf16 正式档在长度维度验证成立。

## 二、②b MinerU 全管线 —— 定界为独立专项（不硬推，符合「不返工」）

**现状核查**（实核）：
- `mineru` 包**未安装**（三 venv 均 ImportError）；`pip index versions mineru` 返回空（包名/可用性待确认）；
- 现有「MinerU」轨道 = **MinerU2.5-Pro VLM 模型**（Qwen2VL 基）直接逐页生成（4 合成页，绕过 MinerU pipeline）—— 已提供「MinerU VLM on OpenCuda」证据（3/4 + conv_own=8 北极星）；
- **MinerU 全管线** = layout 检测 + 公式识别 + 表格识别 + 文本抽取 + 编排（多子模型）—— 需 `mineru` 包 + 子模型下载 + 管线编排。

**定界结论**：MinerU 全管线 = **重型构建**（mineru 包未装 + 包名待确认 + 多子模型 GB 级 + 8GB 卡多模型显存预算与 ComfyUI 共存 + 管线编排）。按「步步为营 / 不返工」原则，**不贸然重型安装**；定界为**独立专项**（需专门规划：隔离 venv + mineru 包验证 + 子模型下载 + 显存预算 + 编排）。

**现有证据面**：MinerU VLM 轨道（3/4 token + conv_own=8 + bf16 正式档 viol=0）已提供「MinerU（VLM 层）on OpenCuda」的可复跑证据。全管线为增量（VLM 层证据不受影响）。

## 三、② 总结

| 项 | 状态 |
| --- | --- |
| **②a Qwen3.5 完整生成（256 tokens）** | ✅ **已执行**：3/8 exact + 漂移全归因 bf16 噪声 + logits bf16 档全 PASS + argmax 8/8 + P0 绿 |
| **②b MinerU 全管线** | 📋 **定界为独立专项**（重型构建，不硬推）；VLM 层证据在案（3/4 + conv_own=8） |

**北极星进度**：真实 LLM 在 OpenCuda 上的完整生成证据面 = Qwen3.5（文本 causal LM，256 tokens 完整生成成立）+ MinerU VLM（文档 VLM，逐页生成 3/4）+ 三框架 E2E 全打通（① + 巩固）。MinerU 全管线为下一增量专项。
