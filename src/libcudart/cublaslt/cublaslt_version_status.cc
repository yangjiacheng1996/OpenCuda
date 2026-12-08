// OpenCuda · cuBLASLt · 版本/状态/错误族（SA-0107 · 类 (i) 可本地化子集批）
//
// 任务：T-class1-localizable-subset · SA-0107
//
// ── 本文件负责的符号（5 个）────────────────────────────────────────────────────
//
//   cublasLtGetVersion       —— grounding（SA-0102 cudnnGetVersion 同款模式）
//   cublasLtGetCudartVersion —— grounding（同上；锚 = 基线 toolkit 的 CUDART_VERSION）
//   cublasLtGetProperty      —— hybrid（经官方 getter 读版本 + 我们的解码逻辑）
//   cublasLtGetStatusName    —— 本地常量表（公开枚举 → 名字字符串）
//   cublasLtGetStatusString  —— 本地常量表（公开枚举 → 描述字符串）
//
// ── 判定依据（triage §3.2 类 (i)「版本/状态/错误 5」逐符号；任务书 §一）──────────
//
//   * GetVersion / GetCudartVersion：库级版本事实查询。T 形态 = grounding：
//     值 = 官方改名副本的实测值（经 ResolveAs），解析不到 → 回退**基线常量**
//     （公开宏 CUBLAS_VER_* / CUDART_VERSION，非手写数字）+ fallback 计数。
//     与 SA-0102 cudnnGetVersion 同一论证：返回值的消费者（框架）按它做
//     API 路径选择；写死常量会在副本版本漂移时静默给出错误答案，纯转发壳
//     则没有任何「我们的语义」（d_d）。grounding 的语义 = 「报告转发目标的
//     版本；目标缺失时回退基线锁定值，绝不伪造其它值」。
//   * GetProperty：libraryPropertyType（MAJOR/MINOR/PATCH，library_types.h:158-163
//     公开枚举）→ 版本分量。解码逻辑（v/10000、(v/100)%100、v%100）是**我们的**
//     纯函数；版本状态经官方 getter 读（hybrid，任务书 §一 判定规则第 1 条）。
//     官方实测（探针 ~/sa0107/probe_sa0107.out）：type∈{0,1,2} → rc=0 +
//     {13,1,1}（= 130101 解码 ✓）；非法 type / NULL 出参 → rc=7
//     （CUBLAS_STATUS_INVALID_VALUE）且**不写出参**（哨兵保持）。
//   * GetStatusName / GetStatusString：cublasStatus_t（cublas_api.h:89-100 公开
//     枚举，10 个值）→ 静态字符串。纯函数（枚举值 → 常量表），无状态 → 真本地。
//     表内容以**官方库实际返回逐项硬断言**（验证矩阵 #2；探针覆盖全部 10 个
//     枚举值 + 空隙值 2/4/5/6/9/10/12/17/99/999/-1）：未定义码两侧都回
//     "unrecognized status"（非 NULL）—— 本表逐项复刻。
//     ⚠️ 与 libcublas 的 cublasGetStatusName/String（SA-0082 已 T，强转发）
//     是**不同符号**（不同产物）；本表只对本产物的官方副本（libcublasLt）
//     负责，探针已逐项核对一致。
//
// ── grounding 的打点与计数（SA-0102 同款）──────────────────────────────────────
//
//   本地路径（含「问官方副本要值」）→ RecordCall("cublasLt", <符号>, false)：
//   这个调用由我们强定义作答。fallback（官方副本解析不到）单独计数 ——
//   fallback > 0 = 改名副本缺失，要查部署（正常部署恒为 0）。
//
// ── 注释与签名的写法（PM 已实测的坑，别改）────────────────────────────────────
//
// tools/forward/gen_forwarders.py 的 discover_implemented() 用正则扫
// src/libcudart/** 下的强定义，据此跳过为这些符号生成弱桩：
//   * 真正的定义**必须能被「行首完整定义形态」的正则认出**（定义写在一行里）；
//   * 块注释里独占一行的完整签名会被误判 → 本文件只用 // 行注释，
//     且不在注释里写出完整形态的签名。

#include <cublasLt.h>

#include <mutex>

#include "forward/forward_dispatch.h"

namespace {

// ── 基线常量（**公开宏**，不是手写数字；cublasLt.h 包含链可见，已实测）──────────
//
//   CUBLAS_VER_*   —— cublas_api.h:82-86（本环境 CUDA 13.0 toolkit → 13/1/1）
//   CUDART_VERSION —— cuda_runtime_api.h（经 cublas_api.h → driver_types.h 链
//                     可见；基线锁定 CUDA 13.0 → 13000，与 SA-0082 实测一致）
constexpr size_t kBaselineCublasLtVersion =
    CUBLAS_VER_MAJOR * 10000 + CUBLAS_VER_MINOR * 100 + CUBLAS_VER_PATCH;
constexpr size_t kBaselineCudartVersion = CUDART_VERSION;

// 官方改名副本的裸函数指针类型（公开头声明 → 与官方实现一致）。
using GetVersionFn = size_t (*)();
using GetCudartVersionFn = size_t (*)();

GetVersionFn ResolveOfficialLtVersion() {
  return opencuda::forward::ResolveAs<GetVersionFn>("cublasLtGetVersion",
                                                    "cublasLt");
}

GetCudartVersionFn ResolveOfficialLtCudartVersion() {
  return opencuda::forward::ResolveAs<GetCudartVersionFn>(
      "cublasLtGetCudartVersion", "cublasLt");
}

// ── 观测计数（纯观测，零行为影响；SA-0092/0102 同款形态）────────────────────────
//
// grounding 族（GetVersion / GetCudartVersion / GetProperty 共用一组）：
//   local        —— 我们作答的次数（值来自官方副本或回退常量）
//   from_official—— 值来自官方改名副本的次数
//   fallback     —— 解析不到 → 回退基线常量的次数（正常部署恒为 0）
// 表族（GetStatusName / GetStatusString 共用）：
//   table_local  —— 本地表作答的次数
struct VersionStatusStats {
  std::mutex mutex;
  unsigned long long local = 0;
  unsigned long long from_official = 0;
  unsigned long long fallback = 0;
  unsigned long long table_local = 0;
};

VersionStatusStats& VersionStatusStatsRef() {
  static VersionStatusStats* stats = new VersionStatusStats();
  return *stats;
}

enum GroundingOutcome {
  kGroundingOfficial,  // 值来自官方改名副本
  kGroundingFallback,  // 解析不到 → 回退基线常量
  kGroundingError,     // 参数错误路径（只计 local，不算 fallback）
};

void NoteGrounding(GroundingOutcome outcome) {
  try {
    VersionStatusStats& stats = VersionStatusStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.local;
    if (outcome == kGroundingOfficial) {
      ++stats.from_official;
    } else if (outcome == kGroundingFallback) {
      ++stats.fallback;
    }
  } catch (...) {
  }
}

void NoteTableLocal() {
  try {
    VersionStatusStats& stats = VersionStatusStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.table_local;
  } catch (...) {
  }
}

// ── 状态字符串表（内容 = 官方库实际返回，逐项硬断言见单测）──────────────────────
//
// 键用**公开枚举常量**（cublas_api.h）而非手写数字 → 官方若改枚举值，
// 编译期/单测期即暴露，不会静默漂移。
// 未定义码 → "unrecognized status"（官方实测：Name 与 String 同串，非 NULL）。
struct StatusEntry {
  int code;
  const char* name;
  const char* description;
};

constexpr StatusEntry kStatusTable[] = {
    {CUBLAS_STATUS_SUCCESS, "CUBLAS_STATUS_SUCCESS", "success"},
    {CUBLAS_STATUS_NOT_INITIALIZED, "CUBLAS_STATUS_NOT_INITIALIZED",
     "the library was not initialized"},
    {CUBLAS_STATUS_ALLOC_FAILED, "CUBLAS_STATUS_ALLOC_FAILED",
     "the resource allocation failed"},
    {CUBLAS_STATUS_INVALID_VALUE, "CUBLAS_STATUS_INVALID_VALUE",
     "an unsupported value or parameter was passed to the function"},
    {CUBLAS_STATUS_ARCH_MISMATCH, "CUBLAS_STATUS_ARCH_MISMATCH",
     "the function requires an architectural feature absent from the device"},
    {CUBLAS_STATUS_MAPPING_ERROR, "CUBLAS_STATUS_MAPPING_ERROR",
     "an access to GPU memory space failed"},
    {CUBLAS_STATUS_EXECUTION_FAILED, "CUBLAS_STATUS_EXECUTION_FAILED",
     "the function failed to launch on the GPU"},
    {CUBLAS_STATUS_INTERNAL_ERROR, "CUBLAS_STATUS_INTERNAL_ERROR",
     "an internal operation failed"},
    {CUBLAS_STATUS_NOT_SUPPORTED, "CUBLAS_STATUS_NOT_SUPPORTED",
     "the requested functionality is not supported"},
    {CUBLAS_STATUS_LICENSE_ERROR, "CUBLAS_STATUS_LICENSE_ERROR",
     "the license check failed"},
};
constexpr int kStatusTableSize = static_cast<int>(sizeof(kStatusTable) /
                                                   sizeof(kStatusTable[0]));
constexpr char kUnrecognized[] = "unrecognized status";

const char* LookupStatusName(int code) {
  for (int i = 0; i < kStatusTableSize; ++i) {
    if (kStatusTable[i].code == code) {
      return kStatusTable[i].name;
    }
  }
  return kUnrecognized;
}

const char* LookupStatusString(int code) {
  for (int i = 0; i < kStatusTableSize; ++i) {
    if (kStatusTable[i].code == code) {
      return kStatusTable[i].description;
    }
  }
  return kUnrecognized;
}

}  // namespace

// 返回 cuBLASLt 库版本（CUBLAS_VER_MAJOR*10000 + MINOR*100 + PATCH，公开编码）。
// 值 = 官方改名副本的实测值；解析不到 → 回退基线常量（公开宏）+ fallback 计数。
// ⚠️ 签名写在一行里（gen_forwarders.py 的自动扫描要认出它是「已实现的强定义」）。
extern "C" size_t cublasLtGetVersion(void) {
  size_t value = 0;
  GetVersionFn official = ResolveOfficialLtVersion();
  if (official != nullptr) {
    value = official();
    NoteGrounding(kGroundingOfficial);
  } else {
    value = kBaselineCublasLtVersion;
    NoteGrounding(kGroundingFallback);
  }
  // 本地路径要手动打点（转发层即探针，§6.2）。
  opencuda::forward::RecordCall("cublasLt", "cublasLtGetVersion",
                                /*forwarded=*/false);
  return value;
}

// 返回 cuBLASLt 静态链接的 CUDA Runtime 版本。grounding 同款：
// 值 = 官方改名副本实测值（本环境 13000，探针实证）；解析不到 → 回退
// 基线常量 CUDART_VERSION（BASELINE 锁定 CUDA 13.0 → 13000）。
extern "C" size_t cublasLtGetCudartVersion(void) {
  size_t value = 0;
  GetCudartVersionFn official = ResolveOfficialLtCudartVersion();
  if (official != nullptr) {
    value = official();
    NoteGrounding(kGroundingOfficial);
  } else {
    value = kBaselineCudartVersion;
    NoteGrounding(kGroundingFallback);
  }
  opencuda::forward::RecordCall("cublasLt", "cublasLtGetCudartVersion",
                                /*forwarded=*/false);
  return value;
}

// 查询库属性（MAJOR/MINOR/PATCH 版本分量）。hybrid：版本状态经官方 getter 读
// （ResolveAs 解析官方副本的 cublasLtGetVersion，解析不到回退基线常量），
// 解码（v/10000、(v/100)%100、v%100）是我们的纯函数。
// 错误语义（官方实测）：非法 type / NULL 出参 → CUBLAS_STATUS_INVALID_VALUE(7)
// 且**不写出参**（哨兵保持 —— §9.2.1 第 5 条）。
extern "C" cublasStatus_t cublasLtGetProperty(libraryPropertyType type, int* value) {
  if (value == nullptr) {
    NoteGrounding(kGroundingError);
    opencuda::forward::RecordCall("cublasLt", "cublasLtGetProperty",
                                  /*forwarded=*/false);
    return CUBLAS_STATUS_INVALID_VALUE;
  }
  if (type != MAJOR_VERSION && type != MINOR_VERSION && type != PATCH_LEVEL) {
    NoteGrounding(kGroundingError);
    opencuda::forward::RecordCall("cublasLt", "cublasLtGetProperty",
                                  /*forwarded=*/false);
    return CUBLAS_STATUS_INVALID_VALUE;
  }
  size_t version = 0;
  GetVersionFn official = ResolveOfficialLtVersion();
  if (official != nullptr) {
    version = official();
    NoteGrounding(kGroundingOfficial);
  } else {
    version = kBaselineCublasLtVersion;
    NoteGrounding(kGroundingFallback);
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
  opencuda::forward::RecordCall("cublasLt", "cublasLtGetProperty",
                                /*forwarded=*/false);
  return CUBLAS_STATUS_SUCCESS;
}

// 状态码 → 枚举名字符串。本地常量表（公开枚举 → 官方实测字符串）；
// 未定义码 → "unrecognized status"（官方实测，非 NULL）。
extern "C" const char* cublasLtGetStatusName(cublasStatus_t status) {
  NoteTableLocal();
  opencuda::forward::RecordCall("cublasLt", "cublasLtGetStatusName",
                                /*forwarded=*/false);
  return LookupStatusName(static_cast<int>(status));
}

// 状态码 → 描述字符串。同上（未定义码 → "unrecognized status"）。
extern "C" const char* cublasLtGetStatusString(cublasStatus_t status) {
  NoteTableLocal();
  opencuda::forward::RecordCall("cublasLt", "cublasLtGetStatusString",
                                /*forwarded=*/false);
  return LookupStatusString(static_cast<int>(status));
}

// ── 对外观测钩子（cublasLt 产物 hook_patterns = opencuda_*，已覆盖；零行为变化）──

// grounding 族我们作答的累计次数。
extern "C" unsigned long long opencuda_cublaslt_versionstat_local_count(void) {
  VersionStatusStats& stats = VersionStatusStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.local;
}

// 值来自官方改名副本的累计次数。
extern "C" unsigned long long opencuda_cublaslt_versionstat_from_official_count(void) {
  VersionStatusStats& stats = VersionStatusStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.from_official;
}

// 回退基线常量的累计次数（正常部署恒为 0；> 0 = 改名副本缺失，要查部署）。
extern "C" unsigned long long opencuda_cublaslt_versionstat_fallback_count(void) {
  VersionStatusStats& stats = VersionStatusStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.fallback;
}

// 本地表作答的累计次数。
extern "C" unsigned long long opencuda_cublaslt_versionstat_table_local_count(void) {
  VersionStatusStats& stats = VersionStatusStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.table_local;
}

// 清空全部计数（单测/差分每个用例开始前调用）。
extern "C" void opencuda_cublaslt_versionstat_admit_reset_stats(void) {
  VersionStatusStats& stats = VersionStatusStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  stats.local = 0;
  stats.from_official = 0;
  stats.fallback = 0;
  stats.table_local = 0;
}