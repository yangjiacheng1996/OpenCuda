// OpenCuda · cuDNN · 错误串 + 库属性（SA-0107 · 类 (i) 可本地化子集批）
//
// 任务：T-class1-localizable-subset · SA-0107
//
// ── 本文件负责的符号（2 个）────────────────────────────────────────────────────
//
//   cudnnGetErrorString —— 本地常量表（公开枚举 → 错误名串，真本地）
//   cudnnGetProperty    —— hybrid（经官方 getter 读版本 + 我们的解码逻辑）
//
// ── 判定依据（triage §3.2 类 (i)「版本/错误/串」行；任务书 §一）─────────────────
//
//   * GetErrorString：cudnnStatus_t（cudnn_graph.h:156-215 公开枚举）→ 静态
//     错误名串。纯函数（枚举值 → 常量表），无状态 → 真本地。表内容以**官方库
//     实际返回逐项硬断言**（验证矩阵 #2；探针 ~/sa0107/probe_sa0107.out 覆盖
//     全部 49 个枚举值 + 未定义 1/2/999/1999/2020/3999/5999/99999/-1）：
//     未定义码两侧都回 "CUDNN_UNKNOWN_STATUS"（非 NULL）—— 本表逐项复刻。
//   * GetProperty：libraryPropertyType（MAJOR/MINOR/PATCH，library_types.h
//     公开枚举，经 cudnn_graph.h:69 引入）→ 版本分量。解码（v/10000、
//     (v/100)%100、v%100）是**我们的**纯函数；版本状态经官方 getter 读
//     （hybrid）。官方实测：type∈{0,1,2} → rc=0 + {9,24,0}（= 92400 解码 ✓）；
//     非法 type / NULL 出参 → rc=2000（CUDNN_STATUS_BAD_PARAM）且**不写出参**
//     （哨兵保持 —— §9.2.1 第 5 条）。
//     ⚠️ 版本解析**不打 cudnnGetVersion 的点**（ResolveAs 直解，不经过我们的
//     cudnnGetVersion 强定义）—— 否则每次 GetProperty 都会污染 coverage.csv
//     里 cudnnGetVersion 的 calls 计数（cudnn_conv_exec.cc 文件头同款纪律）。
//
// ── 同族判「台账」的邻居（本批不做，理由见交付报告 §判定表）──────────────────────
//
//   cudnnGetLastErrorString / cudnnQueryRuntimeError（官方线程局部状态）、
//   cudnnSet/GetCallback（进程级回调注册状态）、cudnnGetStream（句柄状态读）、
//   VersionCheck 家族 ×5（输入 = 官方子库加载状态，无公开 getter）、
//   cudnnGetCudartVersion / cudnnGetMaxDeviceVersion（官方构建事实，无公开
//   常量锚 —— 实测 13030 / 1210，≠ 基线 toolkit 版本）。
//
// ── 注释与签名的写法（PM 已实测的坑，别改）────────────────────────────────────
//
// tools/forward/gen_forwarders.py 的 discover_implemented() 用正则扫
// src/libcudart/** 下的强定义，据此跳过为这些符号生成弱桩：
//   * 真正的定义**必须能被「行首完整定义形态」的正则认出**（定义写在一行里）；
//   * 块注释里独占一行的完整签名会被误判 → 本文件只用 // 行注释，
//     且不在注释里写出完整形态的签名。

#include <cudnn.h>

#include <mutex>

#include "forward/forward_dispatch.h"

namespace {

// 基线常量：**公开宏** CUDNN_VERSION（cudnn_version_v9.h:63 =
// CUDNN_MAJOR*10000 + CUDNN_MINOR*100 + CUDNN_PATCHLEVEL；本环境 9.24.0 →
// 92400，与 SA-0102 cudnn_get_version.cc 的回退值同源）。只在官方改名副本
// 解析不到时使用（fallback 计数 +1）—— 绝不伪造其它值。
constexpr size_t kBaselineCudnnVersion = CUDNN_VERSION;

// 官方改名副本的 cudnnGetVersion（公开头声明；只读版本事实）。
using GetVersionFn = size_t (*)();

GetVersionFn ResolveOfficialGetVersion() {
  return opencuda::forward::ResolveAs<GetVersionFn>("cudnnGetVersion", "cudnn");
}

// ── 观测计数（纯观测，零行为影响）──────────────────────────────────────────────
struct ErrorStringStats {
  std::mutex mutex;
  unsigned long long table_local = 0;   // GetErrorString 本地表作答次数
  unsigned long long prop_local = 0;    // GetProperty 我们作答的次数
  unsigned long long prop_from_official = 0;  // 版本值来自官方副本的次数
  unsigned long long prop_fallback = 0;       // 回退基线常量的次数
};

ErrorStringStats& ErrorStringStatsRef() {
  static ErrorStringStats* stats = new ErrorStringStats();
  return *stats;
}

// ── 错误名表（内容 = 官方库实际返回，逐项硬断言见单测）──────────────────────────
//
// 键用**公开枚举常量**（cudnn_graph.h）而非手写数字 → 官方若改枚举值，
// 单测期即暴露。⚠️ 唯一例外：2001（CUDNN_STATUS_INVALID_VALUE，公开头标了
// deprecated 属性 —— 用它做键会触发 -Wdeprecated-declarations，违反零警告
// 纪律）→ 数字键 + 注释锚定出处；单测对 2001 与官方逐字节硬断言兜底。
struct ErrorEntry {
  int code;
  const char* name;
};

constexpr ErrorEntry kErrorTable[] = {
    {CUDNN_STATUS_SUCCESS, "CUDNN_STATUS_SUCCESS"},
    {CUDNN_STATUS_NOT_INITIALIZED, "CUDNN_STATUS_NOT_INITIALIZED"},
    {CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH,
     "CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH"},
    {CUDNN_STATUS_SERIALIZATION_VERSION_MISMATCH,
     "CUDNN_STATUS_SERIALIZATION_VERSION_MISMATCH"},
    {CUDNN_STATUS_DEPRECATED, "CUDNN_STATUS_DEPRECATED"},
    {CUDNN_STATUS_LICENSE_ERROR, "CUDNN_STATUS_LICENSE_ERROR"},
    {CUDNN_STATUS_RUNTIME_IN_PROGRESS, "CUDNN_STATUS_RUNTIME_IN_PROGRESS"},
    {CUDNN_STATUS_RUNTIME_FP_OVERFLOW, "CUDNN_STATUS_RUNTIME_FP_OVERFLOW"},
    {CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED,
     "CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED"},
    {CUDNN_STATUS_BAD_PARAM, "CUDNN_STATUS_BAD_PARAM"},
    // 2001 = CUDNN_STATUS_INVALID_VALUE（cudnn_graph.h 公开头的 deprecated
    // 别名块，值独立于 2000/2002）—— 官方实测串 = 枚举名（探针）。
    {2001, "CUDNN_STATUS_INVALID_VALUE"},
    {CUDNN_STATUS_BAD_PARAM_NULL_POINTER, "CUDNN_STATUS_BAD_PARAM_NULL_POINTER"},
    {CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER,
     "CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER"},
    {CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED, "CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED"},
    {CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND, "CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND"},
    {CUDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT,
     "CUDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT"},
    {CUDNN_STATUS_BAD_PARAM_STREAM_MISMATCH,
     "CUDNN_STATUS_BAD_PARAM_STREAM_MISMATCH"},
    {CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH, "CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH"},
    {CUDNN_STATUS_BAD_PARAM_DUPLICATED_ENTRIES,
     "CUDNN_STATUS_BAD_PARAM_DUPLICATED_ENTRIES"},
    {CUDNN_STATUS_BAD_PARAM_ATTRIBUTE_TYPE, "CUDNN_STATUS_BAD_PARAM_ATTRIBUTE_TYPE"},
    {CUDNN_STATUS_BAD_PARAM_CUDA_GRAPH_MISMATCH,
     "CUDNN_STATUS_BAD_PARAM_CUDA_GRAPH_MISMATCH"},
    {CUDNN_STATUS_BAD_PARAM_DESCRIPTOR_TYPE,
     "CUDNN_STATUS_BAD_PARAM_DESCRIPTOR_TYPE"},
    {CUDNN_STATUS_NOT_SUPPORTED, "CUDNN_STATUS_NOT_SUPPORTED"},
    {CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN,
     "CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN"},
    {CUDNN_STATUS_NOT_SUPPORTED_SHAPE, "CUDNN_STATUS_NOT_SUPPORTED_SHAPE"},
    {CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE, "CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE"},
    {CUDNN_STATUS_NOT_SUPPORTED_LAYOUT, "CUDNN_STATUS_NOT_SUPPORTED_LAYOUT"},
    {CUDNN_STATUS_NOT_SUPPORTED_INCOMPATIBLE_CUDA_DRIVER,
     "CUDNN_STATUS_NOT_SUPPORTED_INCOMPATIBLE_CUDA_DRIVER"},
    {CUDNN_STATUS_NOT_SUPPORTED_INCOMPATIBLE_CUDART,
     "CUDNN_STATUS_NOT_SUPPORTED_INCOMPATIBLE_CUDART"},
    {CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH,
     "CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH"},
    {CUDNN_STATUS_NOT_SUPPORTED_RUNTIME_PREREQUISITE_MISSING,
     "CUDNN_STATUS_NOT_SUPPORTED_RUNTIME_PREREQUISITE_MISSING"},
    {CUDNN_STATUS_NOT_SUPPORTED_SUBLIBRARY_UNAVAILABLE,
     "CUDNN_STATUS_NOT_SUPPORTED_SUBLIBRARY_UNAVAILABLE"},
    {CUDNN_STATUS_NOT_SUPPORTED_SHARED_MEMORY_INSUFFICIENT,
     "CUDNN_STATUS_NOT_SUPPORTED_SHARED_MEMORY_INSUFFICIENT"},
    {CUDNN_STATUS_NOT_SUPPORTED_PADDING, "CUDNN_STATUS_NOT_SUPPORTED_PADDING"},
    {CUDNN_STATUS_NOT_SUPPORTED_BAD_LAUNCH_PARAM,
     "CUDNN_STATUS_NOT_SUPPORTED_BAD_LAUNCH_PARAM"},
    {CUDNN_STATUS_NOT_SUPPORTED_CUDA_GRAPH_NATIVE_API,
     "CUDNN_STATUS_NOT_SUPPORTED_CUDA_GRAPH_NATIVE_API"},
    {CUDNN_STATUS_NOT_SUPPORTED_INVALID_DYNAMIC_SHAPE,
     "CUDNN_STATUS_NOT_SUPPORTED_INVALID_DYNAMIC_SHAPE"},
    {CUDNN_STATUS_INTERNAL_ERROR, "CUDNN_STATUS_INTERNAL_ERROR"},
    {CUDNN_STATUS_INTERNAL_ERROR_COMPILATION_FAILED,
     "CUDNN_STATUS_INTERNAL_ERROR_COMPILATION_FAILED"},
    {CUDNN_STATUS_INTERNAL_ERROR_UNEXPECTED_VALUE,
     "CUDNN_STATUS_INTERNAL_ERROR_UNEXPECTED_VALUE"},
    {CUDNN_STATUS_INTERNAL_ERROR_HOST_ALLOCATION_FAILED,
     "CUDNN_STATUS_INTERNAL_ERROR_HOST_ALLOCATION_FAILED"},
    {CUDNN_STATUS_INTERNAL_ERROR_DEVICE_ALLOCATION_FAILED,
     "CUDNN_STATUS_INTERNAL_ERROR_DEVICE_ALLOCATION_FAILED"},
    {CUDNN_STATUS_INTERNAL_ERROR_BAD_LAUNCH_PARAM,
     "CUDNN_STATUS_INTERNAL_ERROR_BAD_LAUNCH_PARAM"},
    {CUDNN_STATUS_INTERNAL_ERROR_TEXTURE_CREATION_FAILED,
     "CUDNN_STATUS_INTERNAL_ERROR_TEXTURE_CREATION_FAILED"},
    {CUDNN_STATUS_EXECUTION_FAILED, "CUDNN_STATUS_EXECUTION_FAILED"},
    {CUDNN_STATUS_EXECUTION_FAILED_CUDA_DRIVER,
     "CUDNN_STATUS_EXECUTION_FAILED_CUDA_DRIVER"},
    {CUDNN_STATUS_EXECUTION_FAILED_CUBLAS, "CUDNN_STATUS_EXECUTION_FAILED_CUBLAS"},
    {CUDNN_STATUS_EXECUTION_FAILED_CUDART, "CUDNN_STATUS_EXECUTION_FAILED_CUDART"},
    {CUDNN_STATUS_EXECUTION_FAILED_CURAND, "CUDNN_STATUS_EXECUTION_FAILED_CURAND"},
};
constexpr int kErrorTableSize =
    static_cast<int>(sizeof(kErrorTable) / sizeof(kErrorTable[0]));
constexpr char kUnknownStatus[] = "CUDNN_UNKNOWN_STATUS";

const char* LookupErrorString(int code) {
  for (int i = 0; i < kErrorTableSize; ++i) {
    if (kErrorTable[i].code == code) {
      return kErrorTable[i].name;
    }
  }
  return kUnknownStatus;
}

}  // namespace

// 状态码 → 人类可读错误名串。本地常量表（公开枚举 → 官方实测串）；
// 未定义码 → "CUDNN_UNKNOWN_STATUS"（官方实测，非 NULL）。
extern "C" const char* cudnnGetErrorString(cudnnStatus_t status) {
  {
    ErrorStringStats& stats = ErrorStringStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.table_local;
  }
  opencuda::forward::RecordCall("cudnn", "cudnnGetErrorString",
                                /*forwarded=*/false);
  return LookupErrorString(static_cast<int>(status));
}

// 查询库属性（MAJOR/MINOR/PATCH 版本分量）。hybrid：版本状态经官方 getter 读
// （ResolveAs 直解官方副本的 cudnnGetVersion —— 不打它的点，见文件头），
// 解码是我们的纯函数；解析不到 → 回退基线常量 CUDNN_VERSION + fallback 计数。
// 错误语义（官方实测）：非法 type / NULL 出参 → CUDNN_STATUS_BAD_PARAM(2000)
// 且**不写出参**（哨兵保持 —— §9.2.1 第 5 条）。
extern "C" cudnnStatus_t cudnnGetProperty(libraryPropertyType type, int* value) {
  ErrorStringStats& stats = ErrorStringStatsRef();
  if (value == nullptr) {
    {
      std::lock_guard<std::mutex> lock(stats.mutex);
      ++stats.prop_local;
    }
    opencuda::forward::RecordCall("cudnn", "cudnnGetProperty",
                                  /*forwarded=*/false);
    return CUDNN_STATUS_BAD_PARAM;
  }
  if (type != MAJOR_VERSION && type != MINOR_VERSION && type != PATCH_LEVEL) {
    {
      std::lock_guard<std::mutex> lock(stats.mutex);
      ++stats.prop_local;
    }
    opencuda::forward::RecordCall("cudnn", "cudnnGetProperty",
                                  /*forwarded=*/false);
    return CUDNN_STATUS_BAD_PARAM;
  }
  size_t version = 0;
  GetVersionFn official = ResolveOfficialGetVersion();
  if (official != nullptr) {
    version = official();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.prop_local;
    ++stats.prop_from_official;
  } else {
    version = kBaselineCudnnVersion;
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.prop_local;
    ++stats.prop_fallback;
  }
  int decoded = 0;
  if (type == MAJOR_VERSION) {
    decoded = static_cast<int>(version / 10000);
  } else if (type == MINOR_VERSION) {
    decoded = static_cast<int>((version / 100) % 100);
  } else {
    decoded = static_cast<int>(version % 100);
  }
  *value = decoded;
  opencuda::forward::RecordCall("cudnn", "cudnnGetProperty",
                                /*forwarded=*/false);
  return CUDNN_STATUS_SUCCESS;
}

// ── 对外观测钩子（cudnn 产物 hook_patterns = opencuda_cudnn_*，已覆盖）──────────

// GetErrorString 本地表作答的累计次数。
extern "C" unsigned long long opencuda_cudnn_errorstring_local_count(void) {
  ErrorStringStats& stats = ErrorStringStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.table_local;
}

// GetProperty 我们作答的累计次数。
extern "C" unsigned long long opencuda_cudnn_getproperty_local_count(void) {
  ErrorStringStats& stats = ErrorStringStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.prop_local;
}

// GetProperty 版本值来自官方改名副本的累计次数。
extern "C" unsigned long long opencuda_cudnn_getproperty_from_official_count(void) {
  ErrorStringStats& stats = ErrorStringStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.prop_from_official;
}

// GetProperty 回退基线常量的累计次数（正常部署恒为 0）。
extern "C" unsigned long long opencuda_cudnn_getproperty_fallback_count(void) {
  ErrorStringStats& stats = ErrorStringStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.prop_fallback;
}

// 清空全部计数（单测/差分每个用例开始前调用）。
extern "C" void opencuda_cudnn_errorstring_admit_reset_stats(void) {
  ErrorStringStats& stats = ErrorStringStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  stats.table_local = 0;
  stats.prop_local = 0;
  stats.prop_from_official = 0;
  stats.prop_fallback = 0;
}