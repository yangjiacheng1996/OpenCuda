// OpenCuda · 单元测试 · CUDA **驱动 API** 的最小测试夹具
//
// 任务：T-m2-gemm-fp32 · SA-0019
//
// ── 为什么测试也要自己 dlopen 驱动 ──────────────────────────────────────────
//
// 单元测试可执行文件**不链接** libcuda（CMakeLists.txt 里 opencuda_unit_tests
// 只链 opencuda_core + tests/unit/** + src/kernels/*.cc）。
// 而且**不应该**链接：
//
//   * 走 cudart 会让测试进程里多出一套 cudart 实例；
//   * 走「链接 libcuda」会在测试二进制的 NEEDED 里出现 libcuda.so.1 ——
//     那本身没问题，但本项目的纪律是「驱动 API 一律运行时 dlopen + dlsym」
//     （src/kernels/gemm_launcher.cc 就是这么做的），测试要与被测代码走**同一条路**，
//     否则测的就不是被测的那条路了。
//
// 所以这里用与启动器**完全相同**的方式：dlopen("libcuda.so.1") + dlsym。
//
// ⚠️ 一个**必须**记住的坑（PM 实测）：
//   `cuCtxCreate` 在 CUDA 13 是废弃的 v1（两参数版）—— 用 dlsym 拿到它之后
//   按三参数调用 → flags 是垃圾值 → 下一次调用报
//   CUDA_ERROR_INVALID_CONTEXT(201)。
//   → 本文件用 `cuDevicePrimaryCtxRetain` + `cuCtxSetCurrent`，
//     这也是框架（PyTorch / cudart）与差分探针实际走的路。

#ifndef OPENCUDA_TESTS_UNIT_KERNELS_CUDA_DRIVER_TEST_SUPPORT_H_
#define OPENCUDA_TESTS_UNIT_KERNELS_CUDA_DRIVER_TEST_SUPPORT_H_

#include <cuda.h>

#include <dlfcn.h>

#include <cstddef>
#include <cstdio>

namespace opencuda {
namespace kernel_test {

// 驱动 API 的函数指针（全部 dlsym —— 见文件头的说明）。
struct DriverApi {
  CUresult (*init)(unsigned int flags) = nullptr;
  CUresult (*device_get)(int* device, int ordinal) = nullptr;
  CUresult (*device_primary_ctx_retain)(CUcontext* ctx, int device) = nullptr;
  CUresult (*ctx_set_current)(CUcontext ctx) = nullptr;
  CUresult (*ctx_get_current)(CUcontext* ctx) = nullptr;
  CUresult (*mem_alloc_v2)(CUdeviceptr* ptr, size_t bytes) = nullptr;
  CUresult (*mem_free_v2)(CUdeviceptr ptr) = nullptr;
  CUresult (*memcpy_htod_v2)(CUdeviceptr dst, const void* src, size_t bytes) = nullptr;
  CUresult (*memcpy_dtoh_v2)(void* dst, CUdeviceptr src, size_t bytes) = nullptr;
  CUresult (*stream_synchronize)(CUstream stream) = nullptr;
  bool ok = false;
};

// 取驱动 API（进程内只解析一次）。
inline const DriverApi& GetDriver() {
  static DriverApi api;
  static bool tried = false;
  if (!tried) {
    tried = true;
    void* handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) {
      std::fprintf(stderr, "    [driver] dlopen(libcuda.so.1) 失败: %s\n", dlerror());
      return api;
    }
    api.init = reinterpret_cast<decltype(api.init)>(dlsym(handle, "cuInit"));
    api.device_get = reinterpret_cast<decltype(api.device_get)>(dlsym(handle, "cuDeviceGet"));
    api.device_primary_ctx_retain =
        reinterpret_cast<decltype(api.device_primary_ctx_retain)>(
            dlsym(handle, "cuDevicePrimaryCtxRetain"));
    api.ctx_set_current = reinterpret_cast<decltype(api.ctx_set_current)>(
        dlsym(handle, "cuCtxSetCurrent"));
    api.ctx_get_current = reinterpret_cast<decltype(api.ctx_get_current)>(
        dlsym(handle, "cuCtxGetCurrent"));
    api.mem_alloc_v2 = reinterpret_cast<decltype(api.mem_alloc_v2)>(
        dlsym(handle, "cuMemAlloc_v2"));
    api.mem_free_v2 = reinterpret_cast<decltype(api.mem_free_v2)>(
        dlsym(handle, "cuMemFree_v2"));
    api.memcpy_htod_v2 = reinterpret_cast<decltype(api.memcpy_htod_v2)>(
        dlsym(handle, "cuMemcpyHtoD_v2"));
    api.memcpy_dtoh_v2 = reinterpret_cast<decltype(api.memcpy_dtoh_v2)>(
        dlsym(handle, "cuMemcpyDtoH_v2"));
    api.stream_synchronize = reinterpret_cast<decltype(api.stream_synchronize)>(
        dlsym(handle, "cuStreamSynchronize"));
    api.ok = api.init != nullptr && api.device_get != nullptr &&
             api.device_primary_ctx_retain != nullptr && api.ctx_set_current != nullptr &&
             api.ctx_get_current != nullptr && api.mem_alloc_v2 != nullptr &&
             api.mem_free_v2 != nullptr && api.memcpy_htod_v2 != nullptr &&
             api.memcpy_dtoh_v2 != nullptr && api.stream_synchronize != nullptr;
    if (!api.ok) {
      std::fprintf(stderr, "    [driver] libcuda.so.1 里缺少必需的符号\n");
    }
  }
  return api;
}

// 建一个上下文并设为当前（进程内只做一次）。
//
// 用 primary context —— 与 cudart / PyTorch / 差分探针一致。
inline bool EnsureCurrentContext() {
  const DriverApi& api = GetDriver();
  if (!api.ok) {
    return false;
  }
  static CUcontext context = nullptr;
  if (context == nullptr) {
    if (api.init(0) != CUDA_SUCCESS) {
      return false;
    }
    int device = 0;
    if (api.device_get(&device, 0) != CUDA_SUCCESS) {
      return false;
    }
    if (api.device_primary_ctx_retain(&context, device) != CUDA_SUCCESS) {
      return false;
    }
  }
  if (api.ctx_set_current(context) != CUDA_SUCCESS) {
    return false;
  }
  CUcontext current = nullptr;
  return api.ctx_get_current(&current) == CUDA_SUCCESS && current == context;
}

}  // namespace kernel_test
}  // namespace opencuda

#endif  // OPENCUDA_TESTS_UNIT_KERNELS_CUDA_DRIVER_TEST_SUPPORT_H_
