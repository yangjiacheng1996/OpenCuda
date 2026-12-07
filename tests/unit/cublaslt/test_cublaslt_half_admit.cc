// OpenCuda · 单元测试 · cublasLtMatmul 半精度 BIAS 路径的路由矩阵（SA-0095）
//
// 任务：T-admission-integration-llm · SA-0095
//
// ── 这个文件测什么 ──────────────────────────────────────────────────────────
//
// SA-0095 把准入扩到半精度 BIAS 路径（fp16/bf16 × COL × BIAS × compute 32F ×
// alpha=1/beta=0 × (TRANSA,TRANSB) ∈ {(N,N),(T,N)}），路由到 SA-0094 的
// WMMA 内核。本文件是**路由矩阵**的全覆盖：
//
//   → local（本地内核真的启动 + D 真的被写成 bias=1.0）：
//     1. fp16 COL BIAS（显式 BIAS_DATA_TYPE=R_16F，TRANSA=N）→ gemm_half +1
//     2. fp16 COL BIAS（BIAS_DATA_TYPE 未设置=-1；TRANSA=T —— torch 真实形态）
//        → gemm_half +1（默认 bias 类型放行 + T 转置放行双双钉死）
//     3. bf16 COL BIAS → gemm_bf16 +1（fp16 计数不动）
//   → forward（对应的新 reason 计数 +1，local 与 launch 都不动）：
//     4. fp16 ROW BIAS             → layout_order_half（ROW+BIAS 官方 rc=15）
//     5. fp32 COL BIAS             → layout_type_half（官方支持但我们未验证）
//     6. A fp16 + D fp32 混合 BIAS → layout_type_half
//     7. fp16 COL BIAS + (T,T)     → trans_half（未差分包络）
//     8. fp16 COL BIAS + alpha=2   → alpha_beta_half
//     9. fp16 COL BIAS + bias 指针未设置 → bias_pointer_null（官方 rc=7 实测）
//     10. fp16 COL BIAS + bias 类型=R_32F → bias_data_type（官方 rc=7 实测）
//   → 既有判据不动（旧 reason 逐字保持）：
//     11. fp16 + DEFAULT epilogue → layout_type（旧判据，改动前同因由）
//     12. fp16 + RELU epilogue    → epilogue（旧判据，非 {DEFAULT,BIAS}）
//   → 枚举契约：
//     13. 旧 24 个 reason 的值与名字逐字不动；新 7 个追加在 24–30。
//
// fp32 既有路径的 local 行为由 test_cublaslt_admit_counters.cc 的
// SupportedConfigCountsLocalOnly 继续覆盖（本文件不重复 —— 全量只增不减）。
//
// ── 硬规矩对照（§9.2.1）──────────────────────────────────────────────────────
//   * 第 2 条：用例自清理（句柄/描述符/布局/设备缓冲用完即销毁）；
//   * 第 3 条：官方会段错误的路径不进用例 —— 本文件的转发用例全部经 Phase 0
//     探针实测安全（~/sa0095/official_probe_results.jsonl：NULL bias 指针 →
//     matmul rc=7 不崩；bias 类型不匹配 → heuristic rc=7 不崩；ROW+BIAS →
//     heuristic rc=15 不崩）；
//   * 计数断言一律用**前后差值**（进程内累计值）。
//
// ── 为什么测的是「产物」而不是源文件 ────────────────────────────────────────
// 与 test_cublaslt_admit_counters.cc 同一套路：dlopen 产物 libcublasLt.so.13
// → dlsym cublasLtMatmul + opencuda_* 钩子；官方对象走改名副本。

#include <cublasLt.h>

#include <dlfcn.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "cublaslt/cublas_test_support.h"
#include "kernels/cuda_driver_test_support.h"
#include "libcudart/cublaslt/cublaslt_admit_stats.h"
#include "test_framework.h"

namespace {

using opencuda::cublas_test::kCublasLtSoname;
using opencuda::cublas_test::OfficialSymbol;
using opencuda::kernel_test::DriverApi;
using opencuda::kernel_test::EnsureCurrentContext;
using opencuda::kernel_test::GetDriver;

// ── 产物定位（与 test_cublaslt_admit_counters.cc 同款）───────────────────────

std::string ExecutableDir() {
  char buffer[4096];
  const ssize_t n = ::readlink("/proc/self/exe", buffer, sizeof(buffer) - 1);
  if (n <= 0) {
    return std::string();
  }
  buffer[n] = '\0';
  const std::string path(buffer);
  const size_t slash = path.find_last_of('/');
  if (slash == std::string::npos) {
    return std::string();
  }
  return path.substr(0, slash);
}

std::string ProductPath() {
  const std::string dir = ExecutableDir();
  if (dir.empty()) {
    return std::string();
  }
  const std::string path = dir + "/libcublasLt.so.13";
  return opencuda::common::FileExists(path) ? path : std::string();
}

void* ProductHandle() {
  static void* handle = nullptr;
  static bool tried = false;
  if (!tried) {
    tried = true;
    const std::string path = ProductPath();
    if (!path.empty()) {
      handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    }
  }
  return handle;
}

// ── 产物侧符号 ───────────────────────────────────────────────────────────────

using ProductMatmulFn = decltype(&::cublasLtMatmul);

ProductMatmulFn ProductMatmul() {
  void* handle = ProductHandle();
  if (handle == nullptr) {
    return nullptr;
  }
  return reinterpret_cast<ProductMatmulFn>(dlsym(handle, "cublasLtMatmul"));
}

using RejectCountFn = unsigned long long (*)(int);
using LocalCountFn = unsigned long long (*)(void);
using LaunchCountFn = uint64_t (*)(void);

RejectCountFn ProductRejectCount() {
  void* handle = ProductHandle();
  return handle == nullptr
             ? nullptr
             : reinterpret_cast<RejectCountFn>(
                   dlsym(handle, "opencuda_cublaslt_admit_reject_count"));
}
LocalCountFn ProductLocalCount() {
  void* handle = ProductHandle();
  return handle == nullptr
             ? nullptr
             : reinterpret_cast<LocalCountFn>(
                   dlsym(handle, "opencuda_cublaslt_admit_local_count"));
}
LaunchCountFn ProductFp32LaunchCount() {
  void* handle = ProductHandle();
  return handle == nullptr
             ? nullptr
             : reinterpret_cast<LaunchCountFn>(
                   dlsym(handle, "opencuda_gemm_fp32_launch_count"));
}
LaunchCountFn ProductHalfLaunchCount() {
  void* handle = ProductHandle();
  return handle == nullptr
             ? nullptr
             : reinterpret_cast<LaunchCountFn>(
                   dlsym(handle, "opencuda_gemm_half_launch_count"));
}
LaunchCountFn ProductBf16LaunchCount() {
  void* handle = ProductHandle();
  return handle == nullptr
             ? nullptr
             : reinterpret_cast<LaunchCountFn>(
                   dlsym(handle, "opencuda_gemm_bf16_launch_count"));
}

// 本文件用到的全部钩子（一次取齐；缺任何一个 → 用例 SKIP）。
struct Hooks {
  ProductMatmulFn matmul = nullptr;
  RejectCountFn reject_count = nullptr;
  LocalCountFn local_count = nullptr;
  LaunchCountFn fp32_launch = nullptr;
  LaunchCountFn half_launch = nullptr;
  LaunchCountFn bf16_launch = nullptr;
};

bool ResolveHooks(Hooks* hooks, std::string* error) {
  hooks->matmul = ProductMatmul();
  hooks->reject_count = ProductRejectCount();
  hooks->local_count = ProductLocalCount();
  hooks->fp32_launch = ProductFp32LaunchCount();
  hooks->half_launch = ProductHalfLaunchCount();
  hooks->bf16_launch = ProductBf16LaunchCount();
  if (hooks->matmul == nullptr || hooks->reject_count == nullptr ||
      hooks->local_count == nullptr || hooks->fp32_launch == nullptr ||
      hooks->half_launch == nullptr || hooks->bf16_launch == nullptr) {
    *error = "产物里缺少 cublasLtMatmul / 准入计数 / gemm launch 钩子";
    return false;
  }
  return true;
}

// GPU 用例的统一前置（产物 + 改名副本 + CUDA 上下文）。
bool GpuPrerequisites(std::string* error) {
  if (ProductHandle() == nullptr) {
    *error = "找不到（或 dlopen 失败）本项目的产物 libcublasLt.so.13";
    return false;
  }
  if (OfficialSymbol<decltype(&::cublasLtCreate)>(kCublasLtSoname,
                                                  "cublasLtCreate") == nullptr) {
    *error = "cuBLASLt 的改名副本未准备（先跑 tools/forward/prepare_real_libs.py）";
    return false;
  }
  if (!EnsureCurrentContext()) {
    *error = "建不出 CUDA 上下文（当前环境没有可用 GPU？）";
    return false;
  }
  return true;
}

// 全部 reason 的计数快照（差值断言用）。
struct RejectSnapshot {
  unsigned long long values[opencuda::cublaslt::kAdmitRejectReasonCount] = {};
  unsigned long long local = 0;
};

RejectSnapshot SnapshotAll(const Hooks& hooks) {
  RejectSnapshot snapshot;
  for (int reason = 0; reason < opencuda::cublaslt::kAdmitRejectReasonCount;
       ++reason) {
    snapshot.values[reason] = hooks.reject_count(reason);
  }
  snapshot.local = hooks.local_count();
  return snapshot;
}

// 返回「快照之间除了 allowed 之外哪些计数变了」的描述（失败消息用；
// 无变化返回空串）。allowed = kAdmitRejectNone 时表示「全都不许变」。
std::string DiffRejectsExcept(const RejectSnapshot& before,
                              const RejectSnapshot& after, int allowed,
                              bool include_local = true) {
  std::string out;
  for (int reason = 0; reason < opencuda::cublaslt::kAdmitRejectReasonCount;
       ++reason) {
    if (reason == allowed) {
      continue;
    }
    if (before.values[reason] != after.values[reason]) {
      out += opencuda::cublaslt::AdmitRejectReasonName(reason);
      out += ": ";
      out += std::to_string(before.values[reason]);
      out += " -> ";
      out += std::to_string(after.values[reason]);
      out += "; ";
    }
  }
  if (include_local && before.local != after.local) {
    out += "local: ";
    out += std::to_string(before.local);
    out += " -> ";
    out += std::to_string(after.local);
  }
  return out;
}

// ── 官方对象（改名副本）+ 设备缓冲 ───────────────────────────────────────────

using LtCreateFn = decltype(&::cublasLtCreate);
using LtDestroyFn = decltype(&::cublasLtDestroy);
using DescCreateFn = decltype(&::cublasLtMatmulDescCreate);
using DescSetFn = decltype(&::cublasLtMatmulDescSetAttribute);
using DescDestroyFn = decltype(&::cublasLtMatmulDescDestroy);
using LayoutCreateFn = decltype(&::cublasLtMatrixLayoutCreate);
using LayoutDestroyFn = decltype(&::cublasLtMatrixLayoutDestroy);
using LayoutSetFn = decltype(&::cublasLtMatrixLayoutSetAttribute);

// 一套测试配置的完整描述。
struct RoutingOptions {
  cudaDataType_t elem = CUDA_R_16F;  // A/B/C 元素类型
  cudaDataType_t d_elem = CUDA_R_16F;  // D 元素类型（默认同 elem；混合用例改）
  int order = CUBLASLT_ORDER_COL;    // 布局主序
  uint32_t epilogue = static_cast<uint32_t>(CUBLASLT_EPILOGUE_BIAS);
  int32_t trans_a = CUBLAS_OP_N;
  int32_t trans_b = CUBLAS_OP_N;
  bool set_bias_pointer = true;     // 设 BIAS_POINTER 吗
  bool set_bias_data_type = true;   // 设 BIAS_DATA_TYPE 吗
  bool bias_data_type_explicit = false;  // true → 用 value 原值（含 0=R_32F）
  int32_t bias_data_type_value = 0;      // false 时 → 用 elem 的值
  // 形状（cublasLt 语义：op(A) m×k，op(B) k×n，C/D m×n）。
  int64_t m = 4, k = 8, n = 6;
};

struct RoutingSetup {
  cublasLtHandle_t handle = nullptr;
  cublasLtMatmulDesc_t desc = nullptr;
  cublasLtMatrixLayout_t a = nullptr;
  cublasLtMatrixLayout_t b = nullptr;
  cublasLtMatrixLayout_t c = nullptr;
  cublasLtMatrixLayout_t d = nullptr;
  // 设备缓冲（A/B/C/D + bias）。
  CUdeviceptr a_buf = 0;
  CUdeviceptr b_buf = 0;
  CUdeviceptr c_buf = 0;
  CUdeviceptr d_buf = 0;
  CUdeviceptr bias_buf = 0;
  cudaDataType_t elem = CUDA_R_16F;  // A/B/C 类型（D 断言用）
  size_t elem_size = 2;
  int64_t m = 0, n = 0;  // D 的元素数 = m*n（断言用）
  // matmul 入参（alpha/beta 是 HOST 指针 —— POINTER_MODE=HOST）。
  float alpha = 1.0f;
  float beta = 0.0f;
};

size_t ElemSize(cudaDataType_t type) {
  switch (type) {
    case CUDA_R_16F:
    case CUDA_R_16BF:
      return 2;
    case CUDA_R_32F:
      return 4;
    default:
      return 0;
  }
}

// 「1.0」在 fp16/bf16 里的位模式（local 用例的 D 断言用；两类型都精确）。
uint16_t OneBits(cudaDataType_t type) {
  return (type == CUDA_R_16BF) ? 0x3F80 : 0x3C00;
}

// 造一套官方对象 + 设备缓冲。bias 内容 = 1.0（A/B/C/D 清零）→ local 路径的
// 确定性结果 D = alpha*0 + (beta=0 不读 C) + bias = 1.0。
bool BuildRoutingSetup(const RoutingOptions& opts, RoutingSetup* out,
                       std::string* error) {
  LtCreateFn lt_create =
      OfficialSymbol<LtCreateFn>(kCublasLtSoname, "cublasLtCreate");
  DescCreateFn desc_create =
      OfficialSymbol<DescCreateFn>(kCublasLtSoname, "cublasLtMatmulDescCreate");
  DescSetFn desc_set =
      OfficialSymbol<DescSetFn>(kCublasLtSoname, "cublasLtMatmulDescSetAttribute");
  LayoutCreateFn layout_create =
      OfficialSymbol<LayoutCreateFn>(kCublasLtSoname, "cublasLtMatrixLayoutCreate");
  LayoutSetFn layout_set =
      OfficialSymbol<LayoutSetFn>(kCublasLtSoname, "cublasLtMatrixLayoutSetAttribute");
  if (lt_create == nullptr || desc_create == nullptr || desc_set == nullptr ||
      layout_create == nullptr || layout_set == nullptr) {
    *error = "cuBLASLt 的改名副本未准备（或符号缺失）";
    return false;
  }
  const size_t elem = ElemSize(opts.elem);
  const size_t d_elem_size = ElemSize(opts.d_elem);
  if (elem == 0 || d_elem_size == 0) {
    *error = "不支持的测试元素类型";
    return false;
  }
  out->elem = opts.elem;
  out->elem_size = elem;
  out->m = opts.m;
  out->n = opts.n;

  const DriverApi& api = GetDriver();
  if (!api.ok) {
    *error = "CUDA 驱动不可用";
    return false;
  }

  if (lt_create(&out->handle) != CUBLAS_STATUS_SUCCESS ||
      out->handle == nullptr) {
    *error = "cublasLtCreate 失败";
    return false;
  }
  if (desc_create(&out->desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) !=
          CUBLAS_STATUS_SUCCESS ||
      out->desc == nullptr) {
    *error = "cublasLtMatmulDescCreate 失败";
    return false;
  }
  if (desc_set(out->desc, CUBLASLT_MATMUL_DESC_TRANSA, &opts.trans_a,
               sizeof(opts.trans_a)) != CUBLAS_STATUS_SUCCESS ||
      desc_set(out->desc, CUBLASLT_MATMUL_DESC_TRANSB, &opts.trans_b,
               sizeof(opts.trans_b)) != CUBLAS_STATUS_SUCCESS ||
      desc_set(out->desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &opts.epilogue,
               sizeof(opts.epilogue)) != CUBLAS_STATUS_SUCCESS) {
    *error = "cublasLtMatmulDescSetAttribute 失败";
    return false;
  }

  // bias 缓冲 + 指针 + 数据类型（按选项）。bias 类型默认跟 A/B/C 的 elem。
  if (opts.set_bias_pointer) {
    if (api.mem_alloc_v2(&out->bias_buf,
                         static_cast<size_t>(opts.m) * elem) != CUDA_SUCCESS) {
      *error = "bias 缓冲分配失败";
      return false;
    }
    const void* bias_ptr = reinterpret_cast<const void*>(out->bias_buf);
    if (desc_set(out->desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr,
                 sizeof(bias_ptr)) != CUBLAS_STATUS_SUCCESS) {
      *error = "BIAS_POINTER 设置失败";
      return false;
    }
    if (elem == 2) {
      const uint16_t one_bits = OneBits(opts.elem);
      std::vector<uint16_t> ones(static_cast<size_t>(opts.m), one_bits);
      if (api.memcpy_htod_v2(out->bias_buf, ones.data(), ones.size() * 2) !=
          CUDA_SUCCESS) {
        *error = "bias 填充失败";
        return false;
      }
    } else {
      std::vector<float> ones_f(static_cast<size_t>(opts.m), 1.0f);
      if (api.memcpy_htod_v2(out->bias_buf, ones_f.data(),
                             ones_f.size() * sizeof(float)) != CUDA_SUCCESS) {
        *error = "bias 填充失败";
        return false;
      }
    }
  }
  if (opts.set_bias_data_type) {
    const int32_t bdt = opts.bias_data_type_explicit
                            ? opts.bias_data_type_value
                            : static_cast<int32_t>(opts.elem);
    if (desc_set(out->desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bdt,
                 sizeof(bdt)) != CUBLAS_STATUS_SUCCESS) {
      *error = "BIAS_DATA_TYPE 设置失败";
      return false;
    }
  }

  // 布局（存储形状；trans=T → A 存 k×m、B 存 n×k，否则 A 存 m×k、B 存 k×n；
  // C/D 恒 m×n）。
  const int64_t a_rows = (opts.trans_a == CUBLAS_OP_T) ? opts.k : opts.m;
  const int64_t a_cols = (opts.trans_a == CUBLAS_OP_T) ? opts.m : opts.k;
  const int64_t b_rows = (opts.trans_b == CUBLAS_OP_T) ? opts.n : opts.k;
  const int64_t b_cols = (opts.trans_b == CUBLAS_OP_T) ? opts.k : opts.n;
  struct LayoutSpec {
    cublasLtMatrixLayout_t* slot;
    cudaDataType_t type;
    int64_t rows;
    int64_t cols;
  };
  const LayoutSpec specs[] = {
      {&out->a, opts.elem, a_rows, a_cols},
      {&out->b, opts.elem, b_rows, b_cols},
      {&out->c, opts.elem, opts.m, opts.n},
      {&out->d, opts.d_elem, opts.m, opts.n},
  };
  for (const LayoutSpec& spec : specs) {
    // LD：COL → ≥rows；ROW → ≥cols（取紧值）。
    const int64_t ld =
        (opts.order == CUBLASLT_ORDER_ROW) ? spec.cols : spec.rows;
    if (layout_create(spec.slot, spec.type, static_cast<uint64_t>(spec.rows),
                      static_cast<uint64_t>(spec.cols), ld) !=
        CUBLAS_STATUS_SUCCESS) {
      *error = "cublasLtMatrixLayoutCreate 失败";
      return false;
    }
    const int32_t order = opts.order;
    if (layout_set(*spec.slot, CUBLASLT_MATRIX_LAYOUT_ORDER, &order,
                   sizeof(order)) != CUBLAS_STATUS_SUCCESS) {
      *error = "LAYOUT ORDER 设置失败";
      return false;
    }
  }

  // 设备缓冲 A/B/C/D（清零 —— D==bias 断言依赖 A/B 为零、C 不被读）。
  const size_t a_count = static_cast<size_t>(opts.m) * opts.k;
  const size_t b_count = static_cast<size_t>(opts.k) * opts.n;
  const size_t cd_count = static_cast<size_t>(opts.m) * opts.n;
  std::vector<uint8_t> zeros_a(a_count * elem, 0);
  std::vector<uint8_t> zeros_b(b_count * elem, 0);
  std::vector<uint8_t> zeros_c(cd_count * elem, 0);
  std::vector<uint8_t> zeros_d(cd_count * d_elem_size, 0);
  if (api.mem_alloc_v2(&out->a_buf, a_count * elem) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&out->b_buf, b_count * elem) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&out->c_buf, cd_count * elem) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&out->d_buf, cd_count * d_elem_size) != CUDA_SUCCESS) {
    *error = "设备缓冲分配失败";
    return false;
  }
  if (api.memcpy_htod_v2(out->a_buf, zeros_a.data(), zeros_a.size()) !=
          CUDA_SUCCESS ||
      api.memcpy_htod_v2(out->b_buf, zeros_b.data(), zeros_b.size()) !=
          CUDA_SUCCESS ||
      api.memcpy_htod_v2(out->c_buf, zeros_c.data(), zeros_c.size()) !=
          CUDA_SUCCESS ||
      api.memcpy_htod_v2(out->d_buf, zeros_d.data(), zeros_d.size()) !=
          CUDA_SUCCESS) {
    *error = "设备缓冲填充失败";
    return false;
  }
  return true;
}

void DestroyRoutingSetup(RoutingSetup* item) {
  LayoutDestroyFn layout_destroy = OfficialSymbol<LayoutDestroyFn>(
      kCublasLtSoname, "cublasLtMatrixLayoutDestroy");
  DescDestroyFn desc_destroy =
      OfficialSymbol<DescDestroyFn>(kCublasLtSoname, "cublasLtMatmulDescDestroy");
  LtDestroyFn lt_destroy =
      OfficialSymbol<LtDestroyFn>(kCublasLtSoname, "cublasLtDestroy");
  if (layout_destroy != nullptr) {
    layout_destroy(item->a);
    layout_destroy(item->b);
    layout_destroy(item->c);
    layout_destroy(item->d);
  }
  if (desc_destroy != nullptr) {
    desc_destroy(item->desc);
  }
  if (lt_destroy != nullptr && item->handle != nullptr) {
    lt_destroy(item->handle);
  }
  const DriverApi& api = GetDriver();
  if (api.ok) {
    if (item->a_buf != 0) api.mem_free_v2(item->a_buf);
    if (item->b_buf != 0) api.mem_free_v2(item->b_buf);
    if (item->c_buf != 0) api.mem_free_v2(item->c_buf);
    if (item->d_buf != 0) api.mem_free_v2(item->d_buf);
    if (item->bias_buf != 0) api.mem_free_v2(item->bias_buf);
  }
}

// 调一次产物的 cublasLtMatmul（algo=NULL / 无 workspace —— 与既有测试同款）。
cublasStatus_t CallRoutingMatmul(const Hooks& hooks, RoutingSetup* setup) {
  return hooks.matmul(setup->handle, setup->desc, &setup->alpha,
                      reinterpret_cast<const void*>(setup->a_buf), setup->a,
                      reinterpret_cast<const void*>(setup->b_buf), setup->b,
                      &setup->beta,
                      reinterpret_cast<const void*>(setup->c_buf), setup->c,
                      reinterpret_cast<void*>(setup->d_buf), setup->d,
                      /*algo=*/nullptr, /*workspace=*/nullptr,
                      /*workspaceSizeInBytes=*/0,
                      /*stream=*/static_cast<cudaStream_t>(0));
}

// D 是否全部等于「1.0」的位模式（local 用例：A/B 零 + bias=1.0 + beta=0
// → 确定性结果 D≡1.0；不等说明内核没写 / 写错 / bias 没加）。
bool DMatchesOneBits(const RoutingSetup& setup) {
  const size_t count = static_cast<size_t>(setup.m) * setup.n;
  std::vector<uint16_t> bits(count, 0);
  const DriverApi& api = GetDriver();
  if (api.memcpy_dtoh_v2(bits.data(), setup.d_buf, count * 2) != CUDA_SUCCESS) {
    return false;
  }
  const uint16_t one = OneBits(setup.elem);
  for (const uint16_t bit : bits) {
    if (bit != one) {
      return false;
    }
  }
  return true;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 1–3. 已验证组合 → local（内核真的启动 + D 真的被写成 bias）
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasLtHalfAdmit, Fp16ColBiasExplicitRoutesToLocal) {
  Hooks hooks;
  std::string error;
  if (!GpuPrerequisites(&error) || !ResolveHooks(&hooks, &error)) {
    SKIP_TEST(error);
  }
  RoutingOptions opts;  // 默认：fp16 COL BIAS，显式 bias 类型，(N,N)
  RoutingSetup setup;
  if (!BuildRoutingSetup(opts, &setup, &error)) {
    SKIP_TEST(error);
  }

  const RejectSnapshot before = SnapshotAll(hooks);
  const uint64_t fp32_b = hooks.fp32_launch();
  const uint64_t half_b = hooks.half_launch();
  const uint64_t bf16_b = hooks.bf16_launch();

  const cublasStatus_t rc = CallRoutingMatmul(hooks, &setup);
  GetDriver().stream_synchronize(nullptr);

  const RejectSnapshot after = SnapshotAll(hooks);
  // 放行 → 拒绝计数一个都不动；local +1；gemm_half +1（fp32/bf16 不动）。
  EXPECT_TRUE(DiffRejectsExcept(before, after,
                                opencuda::cublaslt::kAdmitRejectNone,
                                /*include_local=*/false)
                  .empty());
  EXPECT_EQ(after.local - before.local, static_cast<unsigned long long>(1));
  EXPECT_EQ(hooks.half_launch() - half_b, static_cast<uint64_t>(1));
  EXPECT_EQ(hooks.fp32_launch() - fp32_b, static_cast<uint64_t>(0));
  EXPECT_EQ(hooks.bf16_launch() - bf16_b, static_cast<uint64_t>(0));
  EXPECT_EQ(static_cast<int>(rc), static_cast<int>(CUBLAS_STATUS_SUCCESS));
  // 「内核真的算了」的确定性证据：A/B 零 + bias=1.0 → D≡1.0。
  EXPECT_TRUE(DMatchesOneBits(setup));

  DestroyRoutingSetup(&setup);
}

TEST(CublasLtHalfAdmit, Fp16ColBiasDefaultTypeAndTransTTorchShapeRoutesToLocal) {
  // torch 的真实形态（官方 trace 实证）：BIAS_DATA_TYPE 可能未设置（默认 -1）
  // + TRANSA=T（行主序→列主序的角色互换映射）。两者都必须放行。
  Hooks hooks;
  std::string error;
  if (!GpuPrerequisites(&error) || !ResolveHooks(&hooks, &error)) {
    SKIP_TEST(error);
  }
  RoutingOptions opts;
  opts.set_bias_data_type = false;      // 未设置 → getter 读回 -1（默认）
  opts.trans_a = CUBLAS_OP_T;           // torch 真实派发
  RoutingSetup setup;
  if (!BuildRoutingSetup(opts, &setup, &error)) {
    SKIP_TEST(error);
  }

  const RejectSnapshot before = SnapshotAll(hooks);
  const uint64_t half_b = hooks.half_launch();

  const cublasStatus_t rc = CallRoutingMatmul(hooks, &setup);
  GetDriver().stream_synchronize(nullptr);

  const RejectSnapshot after = SnapshotAll(hooks);
  EXPECT_TRUE(DiffRejectsExcept(before, after,
                                opencuda::cublaslt::kAdmitRejectNone,
                                /*include_local=*/false)
                  .empty());
  EXPECT_EQ(after.local - before.local, static_cast<unsigned long long>(1));
  EXPECT_EQ(hooks.half_launch() - half_b, static_cast<uint64_t>(1));
  EXPECT_EQ(static_cast<int>(rc), static_cast<int>(CUBLAS_STATUS_SUCCESS));
  EXPECT_TRUE(DMatchesOneBits(setup));

  DestroyRoutingSetup(&setup);
}

TEST(CublasLtHalfAdmit, Bf16ColBiasRoutesToBf16Kernel) {
  Hooks hooks;
  std::string error;
  if (!GpuPrerequisites(&error) || !ResolveHooks(&hooks, &error)) {
    SKIP_TEST(error);
  }
  RoutingOptions opts;
  opts.elem = CUDA_R_16BF;
  opts.d_elem = CUDA_R_16BF;
  RoutingSetup setup;
  if (!BuildRoutingSetup(opts, &setup, &error)) {
    SKIP_TEST(error);
  }

  const RejectSnapshot before = SnapshotAll(hooks);
  const uint64_t half_b = hooks.half_launch();
  const uint64_t bf16_b = hooks.bf16_launch();

  const cublasStatus_t rc = CallRoutingMatmul(hooks, &setup);
  GetDriver().stream_synchronize(nullptr);

  const RejectSnapshot after = SnapshotAll(hooks);
  EXPECT_TRUE(DiffRejectsExcept(before, after,
                                opencuda::cublaslt::kAdmitRejectNone,
                                /*include_local=*/false)
                  .empty());
  EXPECT_EQ(after.local - before.local, static_cast<unsigned long long>(1));
  // bf16 → bf16 内核；fp16 计数**不动**（分开计数的路由正确性）。
  EXPECT_EQ(hooks.bf16_launch() - bf16_b, static_cast<uint64_t>(1));
  EXPECT_EQ(hooks.half_launch() - half_b, static_cast<uint64_t>(0));
  EXPECT_EQ(static_cast<int>(rc), static_cast<int>(CUBLAS_STATUS_SUCCESS));
  EXPECT_TRUE(DMatchesOneBits(setup));

  DestroyRoutingSetup(&setup);
}

// ════════════════════════════════════════════════════════════════════════════
// 4–10. 未验证/禁止组合 → forward（新 reason 计数 +1，其余全不动）
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasLtHalfAdmit, RowBiasForwardsWithLayoutOrderHalfReason) {
  // ROW+BIAS：官方 NOT_SUPPORTED（heuristic rc=15，SA-0094 §4 + 本批 q3 复核）
  // —— 严禁放行（我们「算成功」而官方报错 = 静默行为分歧）。
  Hooks hooks;
  std::string error;
  if (!GpuPrerequisites(&error) || !ResolveHooks(&hooks, &error)) {
    SKIP_TEST(error);
  }
  RoutingOptions opts;
  opts.order = CUBLASLT_ORDER_ROW;
  RoutingSetup setup;
  if (!BuildRoutingSetup(opts, &setup, &error)) {
    SKIP_TEST(error);
  }

  const RejectSnapshot before = SnapshotAll(hooks);
  const uint64_t half_b = hooks.half_launch();
  const uint64_t bf16_b = hooks.bf16_launch();

  const cublasStatus_t rc = CallRoutingMatmul(hooks, &setup);
  GetDriver().stream_synchronize(nullptr);

  const RejectSnapshot after = SnapshotAll(hooks);
  EXPECT_EQ(after.values[opencuda::cublaslt::kAdmitRejectLayoutOrderHalf] -
                before.values[opencuda::cublaslt::kAdmitRejectLayoutOrderHalf],
            static_cast<unsigned long long>(1));
  EXPECT_TRUE(DiffRejectsExcept(
                  before, after,
                  opencuda::cublaslt::kAdmitRejectLayoutOrderHalf)
                  .empty());
  EXPECT_EQ(hooks.half_launch() - half_b, static_cast<uint64_t>(0));
  EXPECT_EQ(hooks.bf16_launch() - bf16_b, static_cast<uint64_t>(0));
  (void)rc;  // 官方回 NOT_SUPPORTED(15)（实测）—— 转发路径的返回值由官方决定。

  DestroyRoutingSetup(&setup);
}

TEST(CublasLtHalfAdmit, Fp32BiasForwardsWithLayoutTypeHalfReason) {
  // fp32+BIAS：官方支持（本批 q4 实测 rc=0）但我们内核未验证（SA-0094 §9
  // 只覆盖 fp16→fp16 / bf16→bf16）→ 继续转发。
  Hooks hooks;
  std::string error;
  if (!GpuPrerequisites(&error) || !ResolveHooks(&hooks, &error)) {
    SKIP_TEST(error);
  }
  RoutingOptions opts;
  opts.elem = CUDA_R_32F;
  opts.d_elem = CUDA_R_32F;
  RoutingSetup setup;
  if (!BuildRoutingSetup(opts, &setup, &error)) {
    SKIP_TEST(error);
  }

  const RejectSnapshot before = SnapshotAll(hooks);
  const uint64_t fp32_b = hooks.fp32_launch();

  const cublasStatus_t rc = CallRoutingMatmul(hooks, &setup);
  GetDriver().stream_synchronize(nullptr);

  const RejectSnapshot after = SnapshotAll(hooks);
  EXPECT_EQ(after.values[opencuda::cublaslt::kAdmitRejectLayoutTypeHalf] -
                before.values[opencuda::cublaslt::kAdmitRejectLayoutTypeHalf],
            static_cast<unsigned long long>(1));
  EXPECT_TRUE(DiffRejectsExcept(
                  before, after, opencuda::cublaslt::kAdmitRejectLayoutTypeHalf)
                  .empty());
  EXPECT_EQ(hooks.fp32_launch() - fp32_b, static_cast<uint64_t>(0));
  (void)rc;

  DestroyRoutingSetup(&setup);
}

TEST(CublasLtHalfAdmit, MixedHalfFp32BiasForwardsWithLayoutTypeHalfReason) {
  // A/B/C fp16 + D fp32（混合 dtype）：内核未做（SA-0094 §9）→ 转发。
  Hooks hooks;
  std::string error;
  if (!GpuPrerequisites(&error) || !ResolveHooks(&hooks, &error)) {
    SKIP_TEST(error);
  }
  RoutingOptions opts;
  opts.elem = CUDA_R_16F;
  opts.d_elem = CUDA_R_32F;
  RoutingSetup setup;
  if (!BuildRoutingSetup(opts, &setup, &error)) {
    SKIP_TEST(error);
  }

  const RejectSnapshot before = SnapshotAll(hooks);

  const cublasStatus_t rc = CallRoutingMatmul(hooks, &setup);
  GetDriver().stream_synchronize(nullptr);

  const RejectSnapshot after = SnapshotAll(hooks);
  EXPECT_EQ(after.values[opencuda::cublaslt::kAdmitRejectLayoutTypeHalf] -
                before.values[opencuda::cublaslt::kAdmitRejectLayoutTypeHalf],
            static_cast<unsigned long long>(1));
  EXPECT_TRUE(DiffRejectsExcept(
                  before, after, opencuda::cublaslt::kAdmitRejectLayoutTypeHalf)
                  .empty());
  (void)rc;

  DestroyRoutingSetup(&setup);
}

TEST(CublasLtHalfAdmit, TransTTForwardsWithTransHalfReason) {
  // (T,T)：只有单测覆盖、未差分（验证面 = {(N,N),(T,N)}）→ 转发。
  Hooks hooks;
  std::string error;
  if (!GpuPrerequisites(&error) || !ResolveHooks(&hooks, &error)) {
    SKIP_TEST(error);
  }
  RoutingOptions opts;
  opts.trans_a = CUBLAS_OP_T;
  opts.trans_b = CUBLAS_OP_T;
  RoutingSetup setup;
  if (!BuildRoutingSetup(opts, &setup, &error)) {
    SKIP_TEST(error);
  }

  const RejectSnapshot before = SnapshotAll(hooks);

  const cublasStatus_t rc = CallRoutingMatmul(hooks, &setup);
  GetDriver().stream_synchronize(nullptr);

  const RejectSnapshot after = SnapshotAll(hooks);
  EXPECT_EQ(after.values[opencuda::cublaslt::kAdmitRejectTransHalf] -
                before.values[opencuda::cublaslt::kAdmitRejectTransHalf],
            static_cast<unsigned long long>(1));
  EXPECT_TRUE(DiffRejectsExcept(before, after,
                                opencuda::cublaslt::kAdmitRejectTransHalf)
                  .empty());
  (void)rc;

  DestroyRoutingSetup(&setup);
}

TEST(CublasLtHalfAdmit, AlphaTwoForwardsWithAlphaBetaHalfReason) {
  // alpha=2：差分只验证过 1.0/0.0 → 转发。
  Hooks hooks;
  std::string error;
  if (!GpuPrerequisites(&error) || !ResolveHooks(&hooks, &error)) {
    SKIP_TEST(error);
  }
  RoutingOptions opts;
  RoutingSetup setup;
  if (!BuildRoutingSetup(opts, &setup, &error)) {
    SKIP_TEST(error);
  }
  setup.alpha = 2.0f;

  const RejectSnapshot before = SnapshotAll(hooks);

  const cublasStatus_t rc = CallRoutingMatmul(hooks, &setup);
  GetDriver().stream_synchronize(nullptr);

  const RejectSnapshot after = SnapshotAll(hooks);
  EXPECT_EQ(after.values[opencuda::cublaslt::kAdmitRejectAlphaBetaHalf] -
                before.values[opencuda::cublaslt::kAdmitRejectAlphaBetaHalf],
            static_cast<unsigned long long>(1));
  EXPECT_TRUE(DiffRejectsExcept(before, after,
                                opencuda::cublaslt::kAdmitRejectAlphaBetaHalf)
                  .empty());
  (void)rc;

  DestroyRoutingSetup(&setup);
}

TEST(CublasLtHalfAdmit, BiasPointerNullForwardsWithReason) {
  // BIAS epilogue 但 bias 指针未设置（默认 NULL）：官方 matmul 回
  // INVALID_VALUE(7)（本批 q2b 实测，不崩）→ 必须转发（放行 = 静默分歧）。
  Hooks hooks;
  std::string error;
  if (!GpuPrerequisites(&error) || !ResolveHooks(&hooks, &error)) {
    SKIP_TEST(error);
  }
  RoutingOptions opts;
  opts.set_bias_pointer = false;
  RoutingSetup setup;
  if (!BuildRoutingSetup(opts, &setup, &error)) {
    SKIP_TEST(error);
  }

  const RejectSnapshot before = SnapshotAll(hooks);

  const cublasStatus_t rc = CallRoutingMatmul(hooks, &setup);
  GetDriver().stream_synchronize(nullptr);

  const RejectSnapshot after = SnapshotAll(hooks);
  EXPECT_EQ(after.values[opencuda::cublaslt::kAdmitRejectBiasPointerNull] -
                before.values[opencuda::cublaslt::kAdmitRejectBiasPointerNull],
            static_cast<unsigned long long>(1));
  EXPECT_TRUE(DiffRejectsExcept(before, after,
                                opencuda::cublaslt::kAdmitRejectBiasPointerNull)
                  .empty());
  (void)rc;

  DestroyRoutingSetup(&setup);
}

TEST(CublasLtHalfAdmit, BiasDataTypeMismatchForwardsWithReason) {
  // bias 类型 R_32F ≠ D 类型 R_16F：官方 heuristic 回 INVALID_VALUE(7)
  // （本批 q5 实测，不崩）→ 转发。
  Hooks hooks;
  std::string error;
  if (!GpuPrerequisites(&error) || !ResolveHooks(&hooks, &error)) {
    SKIP_TEST(error);
  }
  RoutingOptions opts;
  opts.bias_data_type_explicit = true;
  opts.bias_data_type_value = static_cast<int32_t>(CUDA_R_32F);
  RoutingSetup setup;
  if (!BuildRoutingSetup(opts, &setup, &error)) {
    SKIP_TEST(error);
  }

  const RejectSnapshot before = SnapshotAll(hooks);

  const cublasStatus_t rc = CallRoutingMatmul(hooks, &setup);
  GetDriver().stream_synchronize(nullptr);

  const RejectSnapshot after = SnapshotAll(hooks);
  EXPECT_EQ(after.values[opencuda::cublaslt::kAdmitRejectBiasDataType] -
                before.values[opencuda::cublaslt::kAdmitRejectBiasDataType],
            static_cast<unsigned long long>(1));
  EXPECT_TRUE(DiffRejectsExcept(before, after,
                                opencuda::cublaslt::kAdmitRejectBiasDataType)
                  .empty());
  (void)rc;

  DestroyRoutingSetup(&setup);
}

// ════════════════════════════════════════════════════════════════════════════
// 11–12. 既有判据不动（旧 reason 逐字保持 —— fp32 路径判据零变化的旁证）
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasLtHalfAdmit, Fp16DefaultEpilogueStillForwardsWithLayoutTypeReason) {
  // fp16 + DEFAULT：改动前被旧判据 #13（layout_type）拒 —— 改动后必须同因由
  // （半精度扩展只动 BIAS 路径，不动 fp32 路径的判据）。
  Hooks hooks;
  std::string error;
  if (!GpuPrerequisites(&error) || !ResolveHooks(&hooks, &error)) {
    SKIP_TEST(error);
  }
  RoutingOptions opts;
  opts.epilogue = static_cast<uint32_t>(CUBLASLT_EPILOGUE_DEFAULT);
  opts.set_bias_pointer = false;
  opts.set_bias_data_type = false;
  RoutingSetup setup;
  if (!BuildRoutingSetup(opts, &setup, &error)) {
    SKIP_TEST(error);
  }

  const RejectSnapshot before = SnapshotAll(hooks);

  const cublasStatus_t rc = CallRoutingMatmul(hooks, &setup);
  GetDriver().stream_synchronize(nullptr);

  const RejectSnapshot after = SnapshotAll(hooks);
  EXPECT_EQ(after.values[opencuda::cublaslt::kAdmitRejectLayoutType] -
                before.values[opencuda::cublaslt::kAdmitRejectLayoutType],
            static_cast<unsigned long long>(1));
  EXPECT_TRUE(DiffRejectsExcept(before, after,
                                opencuda::cublaslt::kAdmitRejectLayoutType)
                  .empty());
  (void)rc;

  DestroyRoutingSetup(&setup);
}

TEST(CublasLtHalfAdmit, ReluEpilogueStillForwardsWithEpilogueReason) {
  // RELU（非 {DEFAULT, BIAS}）：旧判据 #8（epilogue）原样保持。
  Hooks hooks;
  std::string error;
  if (!GpuPrerequisites(&error) || !ResolveHooks(&hooks, &error)) {
    SKIP_TEST(error);
  }
  RoutingOptions opts;
  opts.epilogue = static_cast<uint32_t>(CUBLASLT_EPILOGUE_RELU);
  opts.set_bias_pointer = false;
  opts.set_bias_data_type = false;
  RoutingSetup setup;
  if (!BuildRoutingSetup(opts, &setup, &error)) {
    SKIP_TEST(error);
  }

  const RejectSnapshot before = SnapshotAll(hooks);

  const cublasStatus_t rc = CallRoutingMatmul(hooks, &setup);
  GetDriver().stream_synchronize(nullptr);

  const RejectSnapshot after = SnapshotAll(hooks);
  EXPECT_EQ(after.values[opencuda::cublaslt::kAdmitRejectEpilogue] -
                before.values[opencuda::cublaslt::kAdmitRejectEpilogue],
            static_cast<unsigned long long>(1));
  EXPECT_TRUE(DiffRejectsExcept(before, after,
                                opencuda::cublaslt::kAdmitRejectEpilogue)
                  .empty());
  (void)rc;

  DestroyRoutingSetup(&setup);
}

// ════════════════════════════════════════════════════════════════════════════
// 13. 枚举契约：旧 24 个逐字不动；新 7 个追加在 24–30（只追加不改动）
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasLtHalfAdmit, ReasonEnumLayoutIsAppendOnly) {
  // 旧 24 个（SA-0092 的值与名字 —— 逐字对照，一个都不许动）。
  static const char* const kLegacy[24] = {
      "null_handle",       "null_desc",
      "null_pointer",      "desc_read_failed",
      "compute_type",      "scale_type",
      "pointer_mode",      "epilogue",
      "trans_a",           "trans_b",
      "trans_c",           "layout_read_failed",
      "layout_type",       "layout_order",
      "batch_count",       "leading_dim",
      "shape_mn",          "shape_a",
      "shape_k",           "shape_b",
      "shape_c",           "dim_too_large",
      "ld_too_large",      "launch_no_context",
  };
  for (int i = 0; i < 24; ++i) {
    EXPECT_TRUE(std::strcmp(opencuda::cublaslt::AdmitRejectReasonName(i),
                            kLegacy[i]) == 0);
  }
  // 新 7 个（SA-0095，追加在 24–30）。
  static const char* const kNew[7] = {
      "layout_type_half",      "layout_order_half",
      "trans_half",            "alpha_beta_half",
      "bias_desc_read_failed", "bias_pointer_null",
      "bias_data_type",
  };
  for (int i = 0; i < 7; ++i) {
    EXPECT_TRUE(std::strcmp(
                    opencuda::cublaslt::AdmitRejectReasonName(24 + i),
                    kNew[i]) == 0);
  }
  // 总数 = 31；越界返回 "unknown"。
  EXPECT_EQ(opencuda::cublaslt::kAdmitRejectReasonCount, 31);
  EXPECT_TRUE(std::strcmp(opencuda::cublaslt::AdmitRejectReasonName(-1),
                          "unknown") == 0);
  EXPECT_TRUE(std::strcmp(opencuda::cublaslt::AdmitRejectReasonName(31),
                          "unknown") == 0);
}
