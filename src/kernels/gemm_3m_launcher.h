// OpenCuda · 自写内核 · 复数 GEMM 3m（Karatsuba）的辅助内核启动器 + 临时缓冲
// 管理（SA-0116 · EP→real 质量批）
//
// 任务：T-cublas-gemm3m-localization · SA-0116
//
// ── 这个文件解决什么问题 ──────────────────────────────────────────────────────
//
// 3m 本地路径 = split（拆部+求和，2 颗）+ 实数 GEMM ×3（复用 LaunchGemmFp32/
// Fp64，不在本文件）+ combine（重组写回，2 颗）。本文件提供：
//
//   1. split / combine 的主机侧启动器（驱动 API 运行时 dlopen / 当前上下文 /
//      模块按上下文缓存 —— 与 gemm_complex_launcher 同款三条硬约束）；
//   2. **9 块临时设备缓冲的 stream-ordered 管理**（红线 F 的核心）：
//      cuMemAllocAsync / cuMemFreeAsync 全部在**同一条 cublas stream** 上 →
//      定序由 stream 保证（SA-0116 probe_3m_buf 钉死：NULL/legacy 流可用、
//      free→realloc 无竞争、1TiB 失败 rc=2 + 清理路径健康、纯 enqueue 7.7µs/轮
//      vs 同步路径 560µs）；
//   3. 失败注入钩子（单测的缓冲失败路径：SetGemm3mAllocFailInject）。
//
// ⚠ 本启动器**不导出**任何 opencuda_* 文件作用域钩子（会被编进三个产物 →
//   撞名）；观测计数走 namespaced 函数 Gemm3mSplitLaunchCount() /
//   Gemm3mCombineLaunchCount()；钩子由 src/libcudart/cublas/ 的实现文件导出。

#ifndef OPENCUDA_KERNELS_GEMM_3M_LAUNCHER_H_
#define OPENCUDA_KERNELS_GEMM_3M_LAUNCHER_H_

#include <cstddef>  // size_t
#include <cstdint>

#include <cuComplex.h>  // cuComplex / cuDoubleComplex

#include "kernels/gemm_launcher.h"  // kGemmNoContext（共享同一定义）

namespace opencuda {
namespace kernels {

// 「3m 临时缓冲分配失败」哨兵（与 kGemmNoContext = -1 同款：负数无歧义，
// CUresult 全部 ≥ 0）。上层语义 = **转发放行**（一个内核都还没启动）。
constexpr int kGemm3mBufFail = -2;

// ── split 内核的问题描述 ──────────────────────────────────────────────────────
// 存储矩阵（rows × cols 列主序，ld = lda_in）→ 紧凑列主序（ld = rows）的
// ar / ai / u = ar + ai 三块实数缓冲。
struct Gemm3mSplitC32Problem {
  const void* a = nullptr;   // cuComplex*（存储矩阵）
  float* ar = nullptr;       // 实部（紧凑）
  float* ai = nullptr;       // 虚部（紧凑）
  float* u = nullptr;        // ar + ai（紧凑）
  int rows = 0;              // 存储矩阵行数
  int cols = 0;              // 存储矩阵列数
  int lda_in = 0;            // 存储矩阵的 leading dimension（≥ rows）
  void* stream = nullptr;
};

struct Gemm3mSplitZ64Problem {
  const void* a = nullptr;    // cuDoubleComplex*
  double* ar = nullptr;
  double* ai = nullptr;
  double* u = nullptr;
  int rows = 0;
  int cols = 0;
  int lda_in = 0;
  void* stream = nullptr;
};

// 启动一次 split。返回值语义同 LaunchGemmFp32（0 / kGemmNoContext / CUresult）。
int LaunchGemm3mSplitC32(const Gemm3mSplitC32Problem& problem);
int LaunchGemm3mSplitZ64(const Gemm3mSplitZ64Problem& problem);

// ── combine 内核的问题描述 ────────────────────────────────────────────────────
// (m1, m2, m3)（m × n 紧凑列主序，ld = m）+ C → D（复数标量乘写回；d 通常 == c）。
struct Gemm3mCombineC32Problem {
  const float* m1 = nullptr;
  const float* m2 = nullptr;
  const float* m3 = nullptr;
  const cuComplex* c = nullptr;
  cuComplex* d = nullptr;
  int m = 0;
  int n = 0;
  int ldc = 0;               // C / D 的 leading dimension
  cuComplex alpha{0.0f, 0.0f};
  cuComplex beta{0.0f, 0.0f};
  void* stream = nullptr;
};

struct Gemm3mCombineZ64Problem {
  const double* m1 = nullptr;
  const double* m2 = nullptr;
  const double* m3 = nullptr;
  const cuDoubleComplex* c = nullptr;
  cuDoubleComplex* d = nullptr;
  int m = 0;
  int n = 0;
  int ldc = 0;
  cuDoubleComplex alpha{0.0, 0.0};
  cuDoubleComplex beta{0.0, 0.0};
  void* stream = nullptr;
};

// 启动一次 combine。返回值语义同上。
int LaunchGemm3mCombineC32(const Gemm3mCombineC32Problem& problem);
int LaunchGemm3mCombineZ64(const Gemm3mCombineZ64Problem& problem);

// 本进程内 split / combine 内核实际启动次数（观测钩子）。
uint64_t Gemm3mSplitLaunchCount();
uint64_t Gemm3mCombineLaunchCount();

// ── 9 块临时缓冲的 stream-ordered 管理（红线 F）──────────────────────────────
//
// 设计（SA-0116 probe_3m_buf 钉死后定稿）：
//   * 分配 = cuMemAllocAsync（stream-ordered，**无主机同步停顿**）；
//   * 释放 = cuMemFreeAsync（同 stream → 驱动保证在先前 stream 工作完成后才
//     真正回收 —— 无 use-after-free，无主机停顿）；
//   * NULL stream（legacy 默认流）**可用**（探针 B1–B5 实证）→ 无需同步回退；
//   * 任一 alloc 失败 → 释放已分配的（同 stream）→ 返回 kGemm3mBufFail →
//     上层**转发放行**（一个内核都还没启动，转发安全）—— 绝不崩。
struct Gemm3mScratchSet {
  static constexpr int kCount = 9;  // ar, ai, u, br, bi, v, m1, m2, m3
  // CUdeviceptr（= unsigned long long，cuda.h 定义）—— 头文件不引 cuda.h
  // （与 gemm_launcher.h 同款轻依赖；stream 也用 void* 承载）。
  unsigned long long ptr[kCount] = {};
  size_t bytes[kCount] = {};
  int allocated = 0;

  // 按 sizes 分配（全部在 stream 上）。返回：
  //   0               = 全部成功；
  //   kGemmNoContext  = 无当前上下文（上层转发放行）；
  //   kGemm3mBufFail  = 分配失败（已释放已分配的；上层转发放行）。
  // sizes[i] == 0 → 该块跳过（防御；准入保证 m/n/k > 0 时不会发生）。
  int Allocate(const size_t* sizes, void* stream);
  // 释放已分配的全部（stream-ordered；在 combine 入队之后调用 → 驱动定序）。
  void FreeAll(void* stream);
};

// 失败注入（单测的缓冲失败路径）：index >= 0 → 每次 Gemm3mScratchSet::Allocate
// 调用中槽位 index 的分配直接失败（模拟该块 OOM；index=0 → 首块失败；
// index=4 → 前 4 块已分配后失败 → 清理路径）；index < 0 → 取消注入（默认）。
// 生产路径永不调用（恒 -1）。注入计数是全局原子 —— 单测单线程使用，并发
// 语义不承诺。
void SetGemm3mAllocFailInject(int index);

}  // namespace kernels
}  // namespace opencuda

#endif  // OPENCUDA_KERNELS_GEMM_3M_LAUNCHER_H_
