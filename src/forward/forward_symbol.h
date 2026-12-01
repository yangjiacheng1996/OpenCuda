// OpenCuda · 转发层 · 符号解析
//
// §5.3 六条机制里的第三条：**懒加载 + 缓存**。
//
// 本文件把「库标识 → 官方 soname → 加载器 → 符号」这条链串起来。
//
// 对外契约在 include/opencuda/opencuda_forward.h；实现在 forward_symbol.cc。

#ifndef OPENCUDA_FORWARD_SYMBOL_H_
#define OPENCUDA_FORWARD_SYMBOL_H_

#include <cstddef>
#include <cstring>
#include <string>

#include "forward/forward_library.h"
#include "opencuda/opencuda_forward.h"

namespace opencuda {
namespace forward {
namespace detail {

// 库标识 ↔ 官方 soname。
//
// 左侧用 coverage.csv 的 library 列取值（SSOT 见 docs/callgraph/coverage.csv），
// 右侧取自 docs/versions/manifest.lock 的 replaceable_lib_sonames。
//
// 「官方实现」那一侧要能覆盖**全部** replaceable 库 —— 因为 M1 的转发兜底
// 不只针对 libcudart：cuBLAS/cuDNN 等在 M2/M3 也要走同一条机制。
struct LibraryMapping {
  const char* library;
  const char* soname;
};

inline constexpr LibraryMapping kMappings[] = {
    {"libcudart", "libcudart.so.13"},
    {"cublas", "libcublas.so.13"},
    {"cublasLt", "libcublasLt.so.13"},
    {"cudnn", "libcudnn.so.9"},
    {"cufft", "libcufft.so.12"},
    {"curand", "libcurand.so.10"},
    {"cusparse", "libcusparse.so.12"},
    {"cusolver", "libcusolver.so.12"},
    {"nccl", "libnccl.so.2"},
    {"cufile", "libcufile.so.0"},
    {"nvrtc", "libnvrtc.so.13"},
};

inline constexpr size_t kMappingCount = sizeof(kMappings) / sizeof(kMappings[0]);

}  // namespace detail
}  // namespace forward
}  // namespace opencuda

#endif  // OPENCUDA_FORWARD_SYMBOL_H_
