#include "common/common_error.h"

#include <cstdio>
#include <unordered_map>

namespace opencuda {
namespace common {
namespace {

// 错误码 → 官方枚举名。
//
// 数值取自 CUDA 13.0 的公开头文件 driver_types.h（只抄声明与枚举值，
// 不抄实现 —— AGENTS.md §7.2）。这里只列**转发层与框架排查时真正会见到**的一批，
// 不是全量枚举：全量表会在每次 CUDA 升版时变成一个维护负担，
// 而缺失的码会走下面的兜底分支（"cudaError(<数值>)"），信息不丢。
const std::unordered_map<int, const char*>& ErrorNameTable() {
  static const std::unordered_map<int, const char*>* table =
      new std::unordered_map<int, const char*>{
          {0, "cudaSuccess"},
          {1, "cudaErrorInvalidValue"},
          {2, "cudaErrorMemoryAllocation"},
          {3, "cudaErrorInitializationError"},
          {4, "cudaErrorCudartUnloading"},
          {9, "cudaErrorInvalidConfiguration"},
          {12, "cudaErrorInvalidPitchValue"},
          {13, "cudaErrorInvalidSymbol"},
          {16, "cudaErrorInvalidHostPointer"},
          {17, "cudaErrorInvalidDevicePointer"},
          {21, "cudaErrorInvalidMemcpyDirection"},
          {22, "cudaErrorAddressOfConstant"},
          {25, "cudaErrorSynchronizationError"},
          {31, "cudaErrorNotYetImplemented"},
          {32, "cudaErrorMemoryValueTooLarge"},
          {34, "cudaErrorStubLibrary"},
          {35, "cudaErrorInsufficientDriver"},
          {36, "cudaErrorCallRequiresNewerDriver"},
          {52, "cudaErrorMissingConfiguration"},
          {53, "cudaErrorPriorLaunchFailure"},
          {65, "cudaErrorLaunchMaxDepthExceeded"},
          {98, "cudaErrorInvalidDeviceFunction"},
          {100, "cudaErrorNoDevice"},
          {101, "cudaErrorInvalidDevice"},
          {102, "cudaErrorDeviceNotLicensed"},
          {103, "cudaErrorSoftwareValidityNotEstablished"},
          {127, "cudaErrorStartupFailure"},
          {200, "cudaErrorInvalidKernelImage"},
          {201, "cudaErrorDeviceUninitialized"},
          {205, "cudaErrorMapBufferObjectFailed"},
          {206, "cudaErrorUnmapBufferObjectFailed"},
          {207, "cudaErrorArrayIsMapped"},
          {208, "cudaErrorAlreadyMapped"},
          {209, "cudaErrorNoKernelImageForDevice"},
          {210, "cudaErrorAlreadyAcquired"},
          {211, "cudaErrorNotMapped"},
          {212, "cudaErrorNotMappedAsArray"},
          {213, "cudaErrorNotMappedAsPointer"},
          {214, "cudaErrorECCUncorrectable"},
          {221, "cudaErrorJitCompilerNotFound"},
          {301, "cudaErrorFileNotFound"},
          {302, "cudaErrorSharedObjectSymbolNotFound"},
          {400, "cudaErrorInvalidResourceHandle"},
          {500, "cudaErrorSymbolNotFound"},
          {600, "cudaErrorNotReady"},
          {999, "cudaErrorUnknown"},
      };
  return *table;
}

}  // namespace

std::string CudaErrorName(int cuda_error) {
  const auto& table = ErrorNameTable();
  auto it = table.find(cuda_error);
  if (it != table.end()) {
    return std::string(it->second);
  }
  // 未知码：保留数值，信息不丢。
  char buf[48];
  std::snprintf(buf, sizeof(buf), "cudaError(%d)", cuda_error);
  return std::string(buf);
}

}  // namespace common
}  // namespace opencuda
