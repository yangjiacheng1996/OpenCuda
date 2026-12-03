// OpenCuda · libcudart · runtime · VDPAU 互操作的 4 个入口（内部转发官方）
//
// 任务：T-m3-runtime-missing-8 · SA-0030
//
// ── 本文件负责的符号 ────────────────────────────────────────────────────────
//
//   cudaVDPAUGetDevice                   —— 取 VDPAU 设备对应的 CUDA 设备
//   cudaVDPAUSetVDPAUDevice              —— 把当前 CUDA 设备绑到 VDPAU 设备
//   cudaGraphicsVDPAURegisterVideoSurface —— 登记 VDPAU 视频 surface
//   cudaGraphicsVDPAURegisterOutputSurface—— 登记 VDPAU 输出 surface
//
// 它们的原型见 runtime_vdpau.h（含「为什么官方头文件里能找到、我们却编译不了」
// 的完整说明）。
//
// ── 为什么【不】原生实现，而是内部转发官方 ──────────────────────────────────
//
// **实测（2026-12-03，官方 libcudart.so.13，CUDA 13.0）**：这 4 个函数的返回码
// **依赖运行时状态**，同一个调用序列在两种前置状态下给出**不同的错误码**：
//
//   前置状态                          cudaVDPAUGetDevice  SetVDPAUDevice  RegisterOutput  RegisterVideo
//   ────────────────────────────────  ──────────────────  ──────────────  ──────────────  ─────────────
//   冷启动（运行时未初始化）           1                  46             46             46
//   运行时已在 device 0 上初始化       1                  708           201            201
//
// 逐条解释：
//   * `cudaVDPAUGetDevice` 恒返回 1（cudaErrorInvalidValue）—— 因为本机没有
//     libvdpau，VDPAU 设备句柄恒为 NULL；
//   * `cudaVDPAUSetVDPAUDevice` 在冷启动时返回 **46**，运行时已初始化后返回
//     **708**（cudaErrorSetOnActiveProcess）—— 官方内部会转成「切换当前设备」，
//     而「进程里已有活动上下文时不允许切设备」是运行时的**内部状态**；
//   * 两个 Register*Surface 同理：冷启动 46（设备未就绪），已初始化 201
//     （cudaErrorDeviceUninitialized）。
//
// → 也就是说：**把这几个错误码硬编码下来必然与官方不一致**（只要调用序列不同）。
//   而 VDPAU 又是**已废弃**的 Linux 显示 API，我们**没有**理由去复刻它的
//   surface 登记逻辑（那需要宿主机的 libvdpau）。
//
// → **结论：内部转发官方**（AGENTS.md §5.3「未实现就转发」+ §6.2「错误码必须
//   透传」）。转发让错误码、副作用、以及「宿主有没有 libvdpau」这件事
//   **全部由官方决定** —— 我们连判断都不做。
//
// ── 转发必须走转发层，不能直接调 `::cudaVDPAUGetDevice` ─────────────────────
//
// 直接调用同名的强符号会落到**我们自己**身上 → 无限递归 → 栈溢出。
// 转发层用 `dlopen(改名副本的绝对路径)` + `dlsym` 解析，并反查符号归属确认
// 拿到的是官方那份（AGENTS.md §5.3）。
//
// ── 出参的处理 ────────────────────────────────────────────────────────────────
//
// `device` 与 `resource` 都是**出参**。官方在错误路径上**不写**它们
// （实测：`cudaVDPAUGetDevice` 失败时 `*device` 保持调用前的值 -1；
// `cudaGraphicsVDPAURegister*Surface` 失败时 `*resource` 保持原值）。
// → 我们**只透传指针**，不解引用、不预填、不回读（与 module_func_lookup.cc 同一纪律）。
//
// ⚠️ **注释风格的一条硬约束（PM 已实测的坑）**────────────────────────────────
//
// tools/forward/gen_forwarders.py 按「行首的完整定义形态」正则扫描
// src/libcudart/ 下的强定义。它**不区分注释与代码** —— 注释里独占一行的
// 完整签名会被误判成「已实现的强定义」→ 弱符号兜底桩不再生成 →
// 产物里直接缺这个符号 → 框架链接期起不来。
// 所以本文件只用 // 行注释，且注释里绝不写「独占一行的完整签名」。

#include <cuda_runtime_api.h>

#include "libcudart/runtime/runtime_vdpau.h"
#include "opencuda/opencuda_forward_template.h"

// 取 VDPAU 设备对应的 CUDA 设备。device 是出参（官方失败时不写）。
extern "C" cudaError_t cudaVDPAUGetDevice(int* device, OpenCudaVdpDevice vdpDevice, OpenCudaVdpGetProcAddress* vdpGetProcAddress) {
  return OPENCUDA_FORWARD_LIBRARY("libcudart", cudaVDPAUGetDevice, device, vdpDevice, vdpGetProcAddress);
}

// 把当前 CUDA 设备绑到 VDPAU 设备。device 是入参。
extern "C" cudaError_t cudaVDPAUSetVDPAUDevice(int device, OpenCudaVdpDevice vdpDevice, OpenCudaVdpGetProcAddress* vdpGetProcAddress) {
  return OPENCUDA_FORWARD_LIBRARY("libcudart", cudaVDPAUSetVDPAUDevice, device, vdpDevice, vdpGetProcAddress);
}

// 登记 VDPAU 视频 surface。resource 是出参（官方失败时不写）。
extern "C" cudaError_t cudaGraphicsVDPAURegisterVideoSurface(cudaGraphicsResource** resource, OpenCudaVdpVideoSurface vdpSurface, unsigned int flags) {
  return OPENCUDA_FORWARD_LIBRARY("libcudart", cudaGraphicsVDPAURegisterVideoSurface, resource, vdpSurface, flags);
}

// 登记 VDPAU 输出 surface。resource 是出参（官方失败时不写）。
extern "C" cudaError_t cudaGraphicsVDPAURegisterOutputSurface(cudaGraphicsResource** resource, OpenCudaVdpOutputSurface vdpSurface, unsigned int flags) {
  return OPENCUDA_FORWARD_LIBRARY("libcudart", cudaGraphicsVDPAURegisterOutputSurface, resource, vdpSurface, flags);
}
