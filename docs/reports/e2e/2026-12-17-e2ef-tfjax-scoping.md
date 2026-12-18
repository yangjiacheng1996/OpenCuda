# Phase-E 扩展定界报告 · TF/JAX 框架端到端可行性（E2E-F-0）

> **日期**：2026-12-17 · **执行**：PM（§5.3 链接证据强制前置）
> **背景**：Phase-3 全库爬坡收官（`255a831`，T=1148）后，用户授权「按 PM 推荐持续执行」；PM 推荐 = TF/JAX 框架端到端验证（北极星广度：§3.1「三大框架跑通」目前仅 PyTorch 轨道已验）。本报告 = 入场定界（事实全部实核，无猜测）。

## 一、结论先行

| 框架 | venv | CUDA 栈 | OpenCuda E2E 可行性 | 判定 |
| --- | --- | --- | --- | --- |
| **TensorFlow 2.22.0** | opencuda-venv-tf | **CUDA 12**（实测加载 libcudart.**so.12** / libcublas.**so.12** / Lt.so.12 / cufft.so.11 / cusolver.so.11 / cusparse.so.12；nvidia-*-cu12 全家 12.9.x） | ❌ **阻塞（框架级，非 harness 缺口）** | TF 加载 .so.12 soname，**永不加载我们的 CUDA 13 产物（.so.13）**；PyPI 最新 TF 2.22.0 无 cu13 wheel（实核 pip index）→ 等官方 cu13 wheel 或源码重编（超范围）→ **记阻塞 + 证据，不硬推** |
| **JAX 0.12.1** | opencuda-venv-jax | **CUDA 13**（实测加载 libcudart.so.13 / libcublas.so.13 / Lt.so.13 / cudnn.so.9 全套；jax-cuda13-plugin 0.12.1） | ✅ **可行（soname 匹配）** | GPU 执行面已通（mini matmul 实核）；**唯一设计点 = 库版本对齐**（见 §三） |

**GPU 执行面两框架均通**（TF Dense 模型 train+predict OK / JAX backend=gpu matmul OK）——阻塞仅在「OpenCuda 产物能否被加载」层面。

## 二、链接证据（/proc/self/maps 实核，§5.3 前置）

- **TF**：`libcudart.so.12 ← nvidia/cuda_runtime/lib/` · `libcublas.so.12 ← nvidia/cublas/lib/` · `libcudnn.so.9 ← nvidia/cudnn/lib/`（f756cabe ≠ 官方基线 0f43113e，TF 自带 cudnn 9.28.1.4 cu12 系）· Driver = WSL `/usr/lib/wsl/drivers/`；
- **JAX**：`libcudart.so.13 / libcublas.so.13 / libcublasLt.so.13 ← nvidia/cu13/lib/` · `libcudnn.so.9 + libcudnn_graph.so.9 ← nvidia/cudnn/lib/` · `libcufft.so.12 / libcusolver.so.12 / libcusparse.so.12 / libnccl.so.2 / libnvrtc.so.13` 全套 CUDA 13；
- 两框架 Driver 面均落 WSL driver loader（红线：不碰）。

## 三、JAX E2E 设计点：库版本对齐（干净归因的关键）

**事实**：JAX venv 库 = CUDA **13.5** 系（nvidia-cublas 13.10.1.6 / cuda-runtime 13.5.37 / cudnn-cu13 9.28.1.4 / nvrtc 13.5.37）；PyTorch 官方基线 = CUDA **13.0** 系（cublas 13.1.1.3 / cuda-runtime 13.0.96 / cudnn-cu13 9.24.0.43，即官方指纹 25cde43/96c42e4/0f43113e 的来源）。soname 同（.so.13/.so.9）、**库构建版本异**。

**三个选项**：

| 选项 | 做法 | 归因干净度 | 风险 |
| --- | --- | --- | --- |
| **(a) 钉版对齐（推荐先试）** | JAX venv 的 nvidia 包钉到 PyTorch venv 同版本（cublas 13.1.1.3 / runtime 13.0.96 / cudnn 9.24.0.43）→ A 侧 = 与 PyTorch 基线同一套库 | **最干净**（A/B 差异 = 纯我们的实现差，沿 PyTorch 轨道判例） | jax-cuda13-plugin 0.12.1 可能按 13.5 构建测试 → 降级或破 JAX（**可测**：副本 venv 试钉） |
| (b) 保持 JAX 库不动 | A = JAX+13.5 库；B = JAX+我们产物（转发 13.0 官方） | 混杂（差异 = 我们的实现 + 库构建差，归因需额外剥离） | 无设置成本；但「是我们的 bug 还是库构建差」说不清 → 违背「结论要有证据」 |
| (c) cuda-real 换 JAX 的 13.5 库 | 我们的转发底座换成 13.5 库 | 干净 | ❌ 违背 BASELINE.md CUDA 13.0 锁定（跨版本不承诺）→ **排除** |

**推荐路径**：先试 (a)（副本 venv 钉版实验，成本 ~30 分钟）；钉版破 JAX → 退 (b) 且归因报告显式声明「库构建差混杂」局限；(c) 排除。

## 四、E2E-F 阶段计划（若用户/PM 推进）

1. **E2E-F-1 JAX 钉版实验**（副本 venv）：nvidia 包钉到 13.0 系 → 验 JAX GPU 执行面仍通 + 四库指纹 = 官方基线；
2. **E2E-F-2 JAX runner + A/B 周期**：mini 模型（对齐 PyTorch 轨道判例：确定性输入 + 种子 + 首步 logits 落盘 + 钩子快照差值）；A = 官方库 / B = P0 周期（p0_llm_cycle.sh 同构，LIBFILES 指向 JAX venv 落位）；
3. **E2E-F-3 判定**：token/输出 exact 或容差内 + 钩子命脉激活（admit_local == launch_count）+ B2==B 确定性；
4. **TF 记阻塞**：证据 = 本报告 §一/§二（CUDA 12 soname 不匹配 + 无 cu13 wheel）；复议条件 = 官方 cu13 wheel 发布（跟踪项）。

## 五、红线核对

- 本报告全程**只读**（无替换 / 无 venv 改动）；探针跑在官方库现状（venv 未被触及，指纹复核 = 官方基准）；
- GPU 显存：探针为 mini 模型（几百 MB），未 kill 用户进程；
- 官方原件零接触；未碰排他锁。

---

## 六、TF 复议结果（2026-12-18 补录）—— **阻塞解除，TF E2E 机制验证通过**

> **触发条件达成**：官方 **`tensorflow-cuda13` 2.22.0** 已发布（TF 2.22.0 release notes：「Initial support for NVIDIA CUDA 13 … `pip install tensorflow-cuda13`」，CUDA 13.0 + cuDNN 9.12）—— §一 的「等官方 cu13 wheel」复议条件成熟。

### 6.1 集成机制（与 PyTorch/JAX 的 P0 文件替换不同）

- **TF-cuda13 不用 pip nvidia 落位**（venv 无 site-packages/nvidia/）→ **P0 文件替换面不适用**；
- TF-cuda13 用**系统 CUDA**（/usr/local/cuda-13.0）+ **DT_RUNPATH**（$ORIGIN 基）→ **LD_LIBRARY_PATH 优先于 RUNPATH 被搜索**（§5.3 的 RPATH 警示不适用此处——RUNPATH 语义相反）；
- **介入方式 = LD_LIBRARY_PATH 指向产物目录 + OPENCUDA_REAL_LIB_DIR 转发**（无文件替换 = 比 P0 更安全，无还原需求）；
- **GPU 未识别根因**（初探针）：系统 CUDA 有 cublas 无 cudnn + venv 无 nvidia/ → TF dlopen libcudnn.so.9 失败 → 跳过 GPU 注册；LD_LIBRARY_PATH 补上我们的 libcudnn.so.9 即解。

### 6.2 TF E2E 冒烟结果（run_tf_smoke.py，A/B 对照）

| 项 | A（官方库 = PyTorch venv nvidia，指纹 = 官方基准） | B（OpenCuda 产物 @ sa0153e） |
| --- | --- | --- |
| GPU 识别 | ✅ | ✅ |
| 加载库 | 官方四库（指纹核过） | **我们的 libcudart/libcudnn**（maps 实证）+ 转发改名副本（[opencuda][INFO] 实证） |
| 输出 value | 45915.089844 | 45915.351562 |
| A/B 差 | — | **相对 5.7e-6**（∈ cudnn_conv fp32 档 rtol=1e-5；详归因 follow-up） |
| **conv 钩子** | —（官方无钩子） | **cudnn_conv_forward_count=14** —— **TF conv 走我们的 cudnn 路径** |
| matmul 钩子 | — | cublas ~0（TF matmul 路径另诊，见 6.3） |

### 6.3 发现与 follow-up

1. ✅ **TF E2E 机制验证通过**：TF-cuda13 在 OpenCuda 上可加载可执行（LD_LIBRARY_PATH 介入 + 转发生效 + GPU 计算通）；
2. ✅ **TF conv 行使我们的 cudnn 路径**（conv_forward=14）——与 XLA（完全绕过库层）不同，**TF 传统路径经过我们的 cudnn 处理**（三框架中首个 conv 落我方处理的非 PyTorch 框架）；
3. ⚠️ **TF matmul cublas 钩子 ~0**：TF 的 matmul（256×512×256）未明显走我们 cublas 本地路径（cublasLt 钩子亦 0）——TF matmul 实际路径需另诊（可能 cuBLASLt 未计数 / TF 自有 kernel / 尺寸太小走特化路径）；
4. ⚠️ **A/B 差 5.7e-6 详归因 follow-up**（∈ conv fp32 容差档，非 bitwise；可能 = 我方 conv vs 官方 fp32 算法差经管线累积）；
5. ⚠️ **OOM 警告**（TF bfc 预分配 4.36GiB 失败，ComfyUI 占显存 ~3GB；A/B 两侧同，TF 按需分配兜底，计算完成）——8GB 卡跑 TF 需注意显存预算（TF_CPP_MEMORY_LIMIT 或 per_process_gpu_memory_fraction）。

### 6.4 三框架 E2E 全景（更新）

| 框架 | 状态 | 行使面 | 集成方式 |
| --- | --- | --- | --- |
| **PyTorch** | ✅ 深度验证（MinerU 3/4 + Qwen3.5 5/8 + 命脉全本地） | GEMM/conv 全本地 | P0 文件替换 |
| **JAX** | ✅ 可行（conv = 本地 own-conv conv_own=56；GEMM = XLA 自有内核绕过库层；bf16 A==B 逐位） | conv 本地 / GEMM 绕过 | P0 文件替换（soname 匹配） |
| **TF** | ✅ **机制验证**（cu13 wheel 解锁；conv 走我方 cudnn 路径 conv_forward=14；A/B 差 5.7e-6 ∈ 容差档） | conv 我方处理 / matmul 另诊 | **LD_LIBRARY_PATH 介入**（非 P0 文件替换） |

**三大框架 E2E 全部打通**（PyTorch 深度 / JAX conv 本地 / TF 机制验证）—— §3.1「让三大神经网络框架跑在 OpenCuda 上」的 E2E 证据面闭合（TF matmul 路径 + A/B 差归因为 follow-up，非阻塞）。
