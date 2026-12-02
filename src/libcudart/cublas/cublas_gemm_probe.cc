// OpenCuda · cuBLAS · **经典** API 的观测钩子（本地路径 vs 转发路径）
//
// 任务：T-m2-classic-gemm · SA-0020
//
// ── 这个文件为什么存在 ─────────────────────────────────────────────────────
//
// **转发路径与本地路径的返回值与数值完全一样**（本地路径必须与官方一致才有
// 意义）→ 光看结果**分不出**走的是哪条路。
//
// 所以每个产物都要有一个「本地路径实际启动过多少次内核」的计数，
// 单元测试在调用前后对比它，才能**证明**走的是本地路径。
//
// libcublasLt.so.13 已经有这样的钩子（opencuda_gemm_fp32_launch_count，
// 定义在 src/kernels/gemm_launcher.cc 的末尾）。
//
// ⚠️ **本文件的符号名必须与它不同** —— 三个产物的导出符号集必须**两两不相交**
//    （scripts/build.sh 的产物体检会判 FAIL）。
//    所以这里叫 opencuda_cublas_gemm_fp32_launch_count，
//    与 libcublasLt 那边的 opencuda_gemm_fp32_launch_count **不重名**。
//
// ⚠️ **不要**把本文件挪出 src/libcudart/cublas/ —— CMakeLists.txt 用
//    「目录 → 产物」的映射切分三个产物：
//      src/libcudart/cublas/   → libcublas.so.13
//      src/libcudart/cublaslt/ → libcublasLt.so.13
//    放错目录 → 符号进了错的那个产物 → 导出集重叠。
//
// 版本脚本（CMakeLists.txt 里的 opencuda_cublas.map）的 global 列表含
// opencuda_* → 本符号会被 libcublas.so.13 正常导出。

#include <cstdint>

#include "kernels/gemm_launcher.h"

// 产物侧的观测入口：本地路径实际启动过多少次内核。
extern "C" uint64_t opencuda_cublas_gemm_fp32_launch_count(void) {
  return opencuda::kernels::GemmFp32LaunchCount();
}
