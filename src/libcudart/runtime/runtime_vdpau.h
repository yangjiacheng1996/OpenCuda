// OpenCuda · libcudart · runtime · VDPAU 互操作的**本地类型与原型声明**
//
// 任务：T-m3-runtime-missing-8 · SA-0030
//
// ── 这 4 个符号为什么「官方有、我们连兜底都没有」 ────────────────────────────
//
// 官方公开头文件 `cuda_vdpau_interop.h` 声明了 VDPAU 互操作的 4 个 runtime 入口，
// 但它第一行就 `#include <vdpau/vdpau.h>` —— 那是 **libvdpau**（X11 的视频解码 API，
// 早已废弃）的头文件：
//
//   * 它**不在** CUDA toolkit 里（实测：/usr/local/cuda-13.0/**/include/ 下无 vdpau/）；
//   * 它**不是** CUDA 的依赖（装 cuda-toolkit-13-0 不会带它）；
//   * 本机**没有安装** libvdpau-dev（实测：`/usr/include/vdpau.h` 与
//     `/usr/local/cuda-13.0/**/include/vdpau.h` 均不存在）。
//
// 而转发兜底桩的生成器（tools/forward/gen_forwarders.py）的 `_HEADERS` 里
// **没有** `cuda_vdpau_interop.h` —— 正因为包含它需要 libvdpau 的头，
// 把它列进去会让**没装 libvdpau-dev 的机器直接编译失败**。
//
// → 结果：这 4 个符号既没有兜底桩，也没有强定义 → `full_surface.csv` 里
//   `binding=missing` → **动态链接期就失败** → 任何用到它们的程序起不来。
//
// ── 本文件做什么 ──────────────────────────────────────────────────────────────
//
// 按 AGENTS.md §7.2「引用 NVIDIA 官方头文件时，只复制**声明**（API 签名），
// 不复制实现」，把官方 `cuda_vdpau_interop.h` 里的 4 条**原型**逐字抄下来，
// 并为 4 个 libvdpau 类型提供**本地的等价声明**（本项目自己的 typedef，
// 不引用 libvdpau 的头 → 编译期不依赖 libvdpau 是否安装）。
//
// ── 为什么本地类型声明是 ABI 安全的 ──────────────────────────────────────────
//
// libvdpau（vdpau.h）里这 4 个类型的定义是：
//
//   VdpDevice         = void*                        （8 字节）
//   VdpVideoSurface   = void*                        （8 字节）
//   VdpOutputSurface  = void*                        （8 字节）
//   VdpGetProcAddress = int (*)(const char*, void**) （8 字节，函数指针）
//
// **全部是指针大小**。在 x86-64 SysV 调用约定下，指针与函数指针的传参方式
// 完全一致（都进整数寄存器 rdi/rsi/rdx/rcx），栈上传参时的对齐也一样。
// → 即便 libvdpau 将来改了这些 typedef 的细节，**ABI 也不会漂移**。
//
// ── 但我们【不】原生实现这 4 个函数 ───────────────────────────────────────────
//
// 见 runtime_vdpau.cc 的说明：官方行为**依赖运行时状态**，实测两套错误码
// （冷启动 vs 运行时已初始化），原生复刻必然与官方不一致 → 只能内部转发官方。
//
// ⚠️ **注释风格的一条硬约束（PM 已实测的坑）**────────────────────────────────
//
// tools/forward/gen_forwarders.py 按「行首的完整定义形态」正则扫描
// src/libcudart/ 下的强定义。它**不区分注释与代码** —— 注释里独占一行的
// 完整签名会被误判成「已实现的强定义」→ 弱符号兜底桩不再生成 →
// 产物里直接缺这个符号 → 框架链接期起不来。
// 所以本文件只用 // 行注释，且注释里绝不写「独占一行的完整签名」。

#ifndef OPENCUDA_LIBCUDART_RUNTIME_RUNTIME_VDPAU_H_
#define OPENCUDA_LIBCUDART_RUNTIME_RUNTIME_VDPAU_H_

#include <cuda_runtime_api.h>

// ── libvdpau 的 4 个类型（本项目的等价声明） ─────────────────────────────────
//
// 名字都加了 `OpenCuda` 前缀，避免与「将来真的装了 libvdpau、且调用方同时
// include 了 vdpau/vdpau.h」时的类型名冲突。
//
// ⚠️ 这 4 个 typedef 只用于**声明**我们自己的原型；它们不参与任何 ABI 决策
//    以外的事情（全部是指针大小，见上面的说明）。
typedef void* OpenCudaVdpDevice;
typedef void* OpenCudaVdpVideoSurface;
typedef void* OpenCudaVdpOutputSurface;
typedef int (*OpenCudaVdpGetProcAddressFn)(const char* name, void** func);
typedef OpenCudaVdpGetProcAddressFn* OpenCudaVdpGetProcAddress;

extern "C" {

// 出处：cuda_vdpau_interop.h:87
//   extern __host__ cudaError_t CUDARTAPI cudaVDPAUGetDevice(int *device,
//       VdpDevice vdpDevice, VdpGetProcAddress *vdpGetProcAddress);
cudaError_t cudaVDPAUGetDevice(int* device, OpenCudaVdpDevice vdpDevice,
                               OpenCudaVdpGetProcAddress* vdpGetProcAddress);

// 出处：cuda_vdpau_interop.h:118
//   extern __host__ cudaError_t CUDARTAPI cudaVDPAUSetVDPAUDevice(int device,
//       VdpDevice vdpDevice, VdpGetProcAddress *vdpGetProcAddress);
cudaError_t cudaVDPAUSetVDPAUDevice(int device, OpenCudaVdpDevice vdpDevice,
                                    OpenCudaVdpGetProcAddress* vdpGetProcAddress);

// 出处：cuda_vdpau_interop.h:155
//   extern __host__ cudaError_t CUDARTAPI cudaGraphicsVDPAURegisterVideoSurface(
//       struct cudaGraphicsResource **resource, VdpVideoSurface vdpSurface,
//       unsigned int flags);
cudaError_t cudaGraphicsVDPAURegisterVideoSurface(cudaGraphicsResource** resource,
                                                   OpenCudaVdpVideoSurface vdpSurface,
                                                   unsigned int flags);

// 出处：cuda_vdpau_interop.h:192
//   extern __host__ cudaError_t CUDARTAPI cudaGraphicsVDPAURegisterOutputSurface(
//       struct cudaGraphicsResource **resource, VdpOutputSurface vdpSurface,
//       unsigned int flags);
cudaError_t cudaGraphicsVDPAURegisterOutputSurface(cudaGraphicsResource** resource,
                                                    OpenCudaVdpOutputSurface vdpSurface,
                                                    unsigned int flags);

}  // extern "C"

#endif  // OPENCUDA_LIBCUDART_RUNTIME_RUNTIME_VDPAU_H_
