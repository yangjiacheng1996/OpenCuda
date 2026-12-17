// OpenCuda · 单元测试 · cublasLtMatrixTransform 的**入口行为**（本地路径 vs
// 转发路径）+ 数值（vs 官方 / vs CPU 参照 双独立互证）
//
// 任务：T-cublaslt-matrixtransform · SA-0153
//
// ── 这个文件测什么 ──────────────────────────────────────────────────────────
//
//   1. **准入面内**（fp32 / COL·ROW / TRANSA·TRANSB ∈ {N,T} / HOST 标量 /
//      batch=1 / 非空非别名）→ 走**本地路径**（自研内核）：
//      rc=0 + 钩子 Δ（local+1 / forward=0 / launch+1 —— 路径判据，坑①）+
//      数值 vs CPU 参照（容差 + 精确配置 bitwise）+ vs 官方（bitwise）+
//      重跑确定性 ×5 bitwise；
//   2. **准入面外**（POINTER_MODE=DEVICE / dtype≠fp32 / A==B / C 别名 /
//      NULL handle / NULL Cdesc）→ **原样转发**：拒绝原因 Δ + forward Δ +
//      launch Δ=0 + rc 与官方**完全一致** + 输出与官方 bitwise 一致；
//   3. **NaN「不读」语义**（alpha=0 不读 A / beta=0 不读 B / 双零写 0 /
//      C 永不读 —— 官方 tol.log N1–N4 钉死）vs 官方 bitwise；
//   4. **绑定申报**：产物里 cublasLtMatrixTransform = STB_GLOBAL（强定义，
//      不再是弱桩）+ 观测钩子齐备 —— **本测试不依赖官方副本**（场景 A 也跑）。
//
// ── 为什么测的是「产物」而不是源文件 ────────────────────────────────────────
//
// 单元测试可执行文件**不链接** src/libcudart/**（CMakeLists.txt 里
// opencuda_unit_tests 只链 opencuda_core + tests/unit/** + src/kernels/*.cc）。
// 所以本文件 dlopen **产物** libcublasLt.so.13 → dlsym 取它的
// cublasLtMatrixTransform → 直接调它（与 test_cublaslt_matmul.cc 同一套路）。
//
// ── 纪律（历批坑全适用）────────────────────────────────────────────────────
//
//   * 描述符/句柄/布局都用**官方改名副本**创建（cublas_test_support.h 的
//     OfficialSymbol）—— 我们的实现读的是同一批对象，转发路径也落到同一份
//     官方实现 → 两侧完全可比；
//   * **不**替换任何官方库（本文件不碰 lib/ 目录）；
//   * **不**调用官方会段错误的形态（NULL transformDesc/Adesc/Bdesc/alpha/
//     beta —— SA-0153 探针 e_* 实测；红线 D：官方段错误路径不进共享套件）；
//   * cublasStatus_t 成功=0，**禁 !rc**；
//   * 容差走 test_tolerance_path.h（hermetic 三级解析）；
//   * 每个用例开始前 reset 钩子计数（互不干扰）。

#include <cublasLt.h>

#include <dlfcn.h>
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "cublaslt/cublas_test_support.h"
#include "kernels/cuda_driver_test_support.h"
#include "kernels/gemm_tolerance.h"
#include "test_framework.h"

namespace {

using opencuda::cublas_test::kCublasLtSoname;
using opencuda::cublas_test::OfficialSymbol;
using opencuda::cublas_test::QueryDynamicSymbol;
using opencuda::cublas_test::SymbolBinding;
using opencuda::kernel_test::DriverApi;
using opencuda::kernel_test::EnsureCurrentContext;
using opencuda::kernel_test::GetDriver;
using opencuda::kernel_test::LoadFp32Tolerance;
using opencuda::kernel_test::Tolerance;

// 产物与本测试可执行文件在同一个目录（CMake 的输出目录）。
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

// 产物里的 cublasLtMatrixTransform（我们的实现）。
using ProductTransformFn = decltype(&::cublasLtMatrixTransform);
ProductTransformFn ProductTransform() {
  void* handle = ProductHandle();
  if (handle == nullptr) {
    return nullptr;
  }
  return reinterpret_cast<ProductTransformFn>(dlsym(handle, "cublasLtMatrixTransform"));
}

// 产物里的观测钩子（路径判据 —— SA-0151 坑①）。
using CountFn = unsigned long long (*)(void);
using RejectCountFn = unsigned long long (*)(int);
using VoidFn = void (*)(void);

CountFn ProductLocalCount() {
  void* handle = ProductHandle();
  return handle == nullptr ? nullptr
                           : reinterpret_cast<CountFn>(
                                 dlsym(handle, "opencuda_cublaslt_transform_local_count"));
}
CountFn ProductForwardCount() {
  void* handle = ProductHandle();
  return handle == nullptr ? nullptr
                           : reinterpret_cast<CountFn>(
                                 dlsym(handle, "opencuda_cublaslt_transform_forward_count"));
}
RejectCountFn ProductRejectCount() {
  void* handle = ProductHandle();
  return handle == nullptr ? nullptr
                           : reinterpret_cast<RejectCountFn>(
                                 dlsym(handle, "opencuda_cublaslt_transform_reject_count"));
}
CountFn ProductLaunchCount() {
  void* handle = ProductHandle();
  return handle == nullptr ? nullptr
                           : reinterpret_cast<CountFn>(
                                 dlsym(handle, "opencuda_lt_transform_launch_count"));
}
VoidFn ProductResetStats() {
  void* handle = ProductHandle();
  return handle == nullptr ? nullptr
                           : reinterpret_cast<VoidFn>(
                                 dlsym(handle, "opencuda_cublaslt_transform_reset_stats"));
}

// 拒绝原因枚举值（与 cublaslt_matrix_transform_stats.h 同序 —— 测试侧镜像，
// 数值契约由该头文件声明「只追加不改动」）。
constexpr int kRejectNullHandle = 0;
constexpr int kRejectNullDesc = 1;
constexpr int kRejectNullPointer = 2;
constexpr int kRejectAliasedInput = 3;
constexpr int kRejectAliasedOutput = 4;
constexpr int kRejectDescReadFailed = 5;
constexpr int kRejectScaleType = 6;
constexpr int kRejectPointerMode = 7;
constexpr int kRejectTransA = 8;
constexpr int kRejectTransB = 9;
constexpr int kRejectLayoutReadFailed = 10;
constexpr int kRejectLayoutType = 11;
constexpr int kRejectLayoutOrder = 12;
constexpr int kRejectBatchCount = 13;
constexpr int kRejectBatchMode = 14;
constexpr int kRejectPlaneOffset = 15;
constexpr int kRejectLeadingDim = 16;
constexpr int kRejectShape = 17;
constexpr int kRejectDimTooLarge = 18;
constexpr int kRejectLaunchNoContext = 19;

// ── 官方那一份的裸函数指针（从改名副本里 dlsym）─────────────────────────────
using LtCreateFn = decltype(&::cublasLtCreate);
using LtDestroyFn = decltype(&::cublasLtDestroy);
using TDescCreateFn = decltype(&::cublasLtMatrixTransformDescCreate);
using TDescSetFn = decltype(&::cublasLtMatrixTransformDescSetAttribute);
using TDescDestroyFn = decltype(&::cublasLtMatrixTransformDescDestroy);
using LayoutCreateFn = decltype(&::cublasLtMatrixLayoutCreate);
using LayoutSetFn = decltype(&::cublasLtMatrixLayoutSetAttribute);
using LayoutDestroyFn = decltype(&::cublasLtMatrixLayoutDestroy);
using OfficialTransformFn = decltype(&::cublasLtMatrixTransform);

LtCreateFn OfficialLtCreate() {
  return OfficialSymbol<LtCreateFn>(kCublasLtSoname, "cublasLtCreate");
}
LtDestroyFn OfficialLtDestroy() {
  return OfficialSymbol<LtDestroyFn>(kCublasLtSoname, "cublasLtDestroy");
}
TDescCreateFn OfficialTDescCreate() {
  return OfficialSymbol<TDescCreateFn>(kCublasLtSoname, "cublasLtMatrixTransformDescCreate");
}
TDescSetFn OfficialTDescSet() {
  return OfficialSymbol<TDescSetFn>(kCublasLtSoname, "cublasLtMatrixTransformDescSetAttribute");
}
TDescDestroyFn OfficialTDescDestroy() {
  return OfficialSymbol<TDescDestroyFn>(kCublasLtSoname, "cublasLtMatrixTransformDescDestroy");
}
LayoutCreateFn OfficialLayoutCreate() {
  return OfficialSymbol<LayoutCreateFn>(kCublasLtSoname, "cublasLtMatrixLayoutCreate");
}
LayoutSetFn OfficialLayoutSet() {
  return OfficialSymbol<LayoutSetFn>(kCublasLtSoname, "cublasLtMatrixLayoutSetAttribute");
}
LayoutDestroyFn OfficialLayoutDestroy() {
  return OfficialSymbol<LayoutDestroyFn>(kCublasLtSoname, "cublasLtMatrixLayoutDestroy");
}
OfficialTransformFn OfficialTransform() {
  return OfficialSymbol<OfficialTransformFn>(kCublasLtSoname, "cublasLtMatrixTransform");
}

// ── 配置 ────────────────────────────────────────────────────────────────────
struct TfConfig {
  int rows = 4;
  int cols = 3;
  int pad = 0;  // ld 相对 packed 的富余（验证 ld 处理）
  bool trans_a = false;
  bool trans_b = false;
  int order_a = CUBLASLT_ORDER_COL;
  int order_b = CUBLASLT_ORDER_COL;
  int order_c = CUBLASLT_ORDER_COL;
  int type = CUDA_R_32F;   // 布局数据类型
  int scale = CUDA_R_32F;  // transformDesc 的 scale type
  int pointer_mode = CUBLASLT_POINTER_MODE_HOST;
  float alpha = 1.5f;
  float beta = 0.25f;
  bool nan_a = false;   // A 填 NaN（「不读」语义探针）
  bool nan_b = false;   // B 填 NaN
  float c_prefill = 777.0f;  // C 的预填值（padding 区保持它 → 验证「只写逻辑区」）
  bool a_eq_b = false;  // A 与 B 共用同一缓冲（要求 A/B 布局参数一致）
  bool c_eq_a = false;  // C 与 A 共用同一缓冲（要求 C/A 布局参数一致）
};

// 存储矩阵几何（与准入实现/内核同一套公式）。
struct StoredGeom {
  int srows = 0;
  int scols = 0;
  int64_t ld = 0;
  int64_t elems = 0;  // 存储元素数（COL: (scols-1)*ld + srows；ROW: srows*ld）
};

StoredGeom CalcStored(int rows, int cols, bool trans, int order, int pad) {
  StoredGeom g;
  g.srows = trans ? cols : rows;
  g.scols = trans ? rows : cols;
  g.ld = (order == CUBLASLT_ORDER_ROW ? static_cast<int64_t>(g.scols)
                                      : static_cast<int64_t>(g.srows)) +
         pad;
  g.elems = (order == CUBLASLT_ORDER_ROW)
                ? static_cast<int64_t>(g.srows) * g.ld
                : (static_cast<int64_t>(g.scols > 0 ? g.scols - 1 : 0) * g.ld + g.srows);
  return g;
}

int64_t StoredIndex(int sr, int sc, int order, int64_t ld) {
  return order == CUBLASLT_ORDER_ROW ? static_cast<int64_t>(sr) * ld + sc
                                     : static_cast<int64_t>(sc) * ld + sr;
}

// 逻辑值 op(M)(r, c)（转置对调分量）。
float LogicalAt(const std::vector<float>& stored, bool trans, int order, int64_t ld, int r,
                int c) {
  const int sr = trans ? c : r;
  const int sc = trans ? r : c;
  return stored[static_cast<size_t>(StoredIndex(sr, sc, order, ld))];
}

// 填充存储缓冲：值 = base + sr*100 + sc（fp32 精确）；nan_fill → 全 NaN。
void FillStoredPattern(std::vector<float>* buf, const StoredGeom& g, int order, int base,
                       bool nan_fill) {
  buf->assign(static_cast<size_t>(g.elems) + 8, nan_fill ? std::nanf("")
                                                         : static_cast<float>(base));
  if (nan_fill) {
    return;
  }
  for (int sr = 0; sr < g.srows; ++sr) {
    for (int sc = 0; sc < g.scols; ++sc) {
      (*buf)[static_cast<size_t>(StoredIndex(sr, sc, order, g.ld))] =
          static_cast<float>(base + sr * 100 + sc);
    }
  }
}

// ── 官方对象（desc/布局/句柄；全部经改名副本创建）───────────────────────────
struct OfficialTf {
  cublasLtHandle_t handle = nullptr;
  cublasLtMatrixTransformDesc_t tdesc = nullptr;
  cublasLtMatrixLayout_t a = nullptr;
  cublasLtMatrixLayout_t b = nullptr;
  cublasLtMatrixLayout_t c = nullptr;
};

bool BuildOfficialTf(const TfConfig& cfg, const StoredGeom& ga, const StoredGeom& gb,
                     const StoredGeom& gc, OfficialTf* out, std::string* error) {
  *out = OfficialTf();
  LtCreateFn lt_create = OfficialLtCreate();
  TDescCreateFn tdesc_create = OfficialTDescCreate();
  TDescSetFn tdesc_set = OfficialTDescSet();
  LayoutCreateFn layout_create = OfficialLayoutCreate();
  LayoutSetFn layout_set = OfficialLayoutSet();
  if (lt_create == nullptr || tdesc_create == nullptr || tdesc_set == nullptr ||
      layout_create == nullptr || layout_set == nullptr) {
    *error = "cuBLASLt 的改名副本未准备（或符号缺失）";
    return false;
  }
  if (lt_create(&out->handle) != CUBLAS_STATUS_SUCCESS || out->handle == nullptr) {
    *error = "cublasLtCreate 失败";
    return false;
  }
  if (tdesc_create(&out->tdesc, static_cast<cudaDataType_t>(cfg.scale)) !=
          CUBLAS_STATUS_SUCCESS ||
      out->tdesc == nullptr) {
    *error = "cublasLtMatrixTransformDescCreate 失败";
    return false;
  }
  if (cfg.pointer_mode != CUBLASLT_POINTER_MODE_HOST) {
    const int32_t mode = cfg.pointer_mode;
    if (tdesc_set(out->tdesc, CUBLASLT_MATRIX_TRANSFORM_DESC_POINTER_MODE, &mode,
                  sizeof(mode)) != CUBLAS_STATUS_SUCCESS) {
      *error = "SetAttribute(POINTER_MODE) 失败";
      return false;
    }
  }
  if (cfg.trans_a) {
    const int32_t v = CUBLAS_OP_T;
    if (tdesc_set(out->tdesc, CUBLASLT_MATRIX_TRANSFORM_DESC_TRANSA, &v, sizeof(v)) !=
        CUBLAS_STATUS_SUCCESS) {
      *error = "SetAttribute(TRANSA) 失败";
      return false;
    }
  }
  if (cfg.trans_b) {
    const int32_t v = CUBLAS_OP_T;
    if (tdesc_set(out->tdesc, CUBLASLT_MATRIX_TRANSFORM_DESC_TRANSB, &v, sizeof(v)) !=
        CUBLAS_STATUS_SUCCESS) {
      *error = "SetAttribute(TRANSB) 失败";
      return false;
    }
  }
  struct Slot {
    cublasLtMatrixLayout_t* dst;
    const StoredGeom* g;
    int order;
  };
  const Slot slots[] = {
      {&out->a, &ga, cfg.order_a}, {&out->b, &gb, cfg.order_b}, {&out->c, &gc, cfg.order_c},
  };
  for (const Slot& slot : slots) {
    if (layout_create(slot.dst, static_cast<cudaDataType_t>(cfg.type),
                      static_cast<uint64_t>(slot.g->srows),
                      static_cast<uint64_t>(slot.g->scols), slot.g->ld) !=
        CUBLAS_STATUS_SUCCESS) {
      *error = "cublasLtMatrixLayoutCreate 失败";
      return false;
    }
    const int32_t order = slot.order;
    if (layout_set(*slot.dst, CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order)) !=
        CUBLAS_STATUS_SUCCESS) {
      *error = "SetAttribute(ORDER) 失败";
      return false;
    }
  }
  return true;
}

void DestroyOfficialTf(OfficialTf* item) {
  LayoutDestroyFn layout_destroy = OfficialLayoutDestroy();
  TDescDestroyFn tdesc_destroy = OfficialTDescDestroy();
  LtDestroyFn lt_destroy = OfficialLtDestroy();
  if (layout_destroy != nullptr) {
    layout_destroy(item->a);
    layout_destroy(item->b);
    layout_destroy(item->c);
  }
  if (tdesc_destroy != nullptr) {
    tdesc_destroy(item->tdesc);
  }
  if (lt_destroy != nullptr && item->handle != nullptr) {
    lt_destroy(item->handle);
  }
  *item = OfficialTf();
}

// ── 设备缓冲 ────────────────────────────────────────────────────────────────
struct TfBuffers {
  CUdeviceptr a = 0;
  CUdeviceptr b = 0;  // a_eq_b 时 == a
  CUdeviceptr c = 0;  // c_eq_a 时 == a
  CUdeviceptr dalpha = 0;
  CUdeviceptr dbeta = 0;
  std::vector<float> a_host;
  std::vector<float> b_host;
  std::vector<float> c_host;
  int64_t c_elems = 0;  // 回读元素数（C 的逻辑存储元素数）
};

// 缓冲按 fp32 尺寸分配（elem 4B）再 ×2 富余 —— 对 half（2B）/double（8B）
// 布局也够（本文件的非 fp32 用例只 half）。
bool PrepareTfBuffers(const TfConfig& cfg, const StoredGeom& ga, const StoredGeom& gb,
                      const StoredGeom& gc, TfBuffers* out, std::string* error) {
  const DriverApi& api = GetDriver();
  if (!api.ok) {
    *error = "CUDA 驱动不可用";
    return false;
  }
  FillStoredPattern(&out->a_host, ga, cfg.order_a, 1000, cfg.nan_a);
  if (cfg.a_eq_b) {
    out->b_host = out->a_host;  // 同缓冲同内容（要求 A/B 布局参数一致）
  } else {
    FillStoredPattern(&out->b_host, gb, cfg.order_b, 5000, cfg.nan_b);
  }
  out->c_host.assign(static_cast<size_t>(gc.elems) + 8, cfg.c_prefill);
  out->c_elems = gc.elems;

  const size_t a_bytes = (static_cast<size_t>(ga.elems) + 8) * 8;
  if (api.mem_alloc_v2(&out->a, a_bytes) != CUDA_SUCCESS) {
    *error = "cuMemAlloc_v2(A) 失败";
    return false;
  }
  out->b = cfg.a_eq_b ? out->a : CUdeviceptr(0);
  if (!cfg.a_eq_b) {
    const size_t b_bytes = (static_cast<size_t>(gb.elems) + 8) * 8;
    if (api.mem_alloc_v2(&out->b, b_bytes) != CUDA_SUCCESS) {
      *error = "cuMemAlloc_v2(B) 失败";
      return false;
    }
  }
  out->c = cfg.c_eq_a ? out->a : CUdeviceptr(0);
  if (!cfg.c_eq_a) {
    const size_t c_bytes = (static_cast<size_t>(gc.elems) + 8) * 8;
    if (api.mem_alloc_v2(&out->c, c_bytes) != CUDA_SUCCESS) {
      *error = "cuMemAlloc_v2(C) 失败";
      return false;
    }
  }
  if (cfg.pointer_mode == CUBLASLT_POINTER_MODE_DEVICE) {
    if (api.mem_alloc_v2(&out->dalpha, 8) != CUDA_SUCCESS ||
        api.mem_alloc_v2(&out->dbeta, 8) != CUDA_SUCCESS) {
      *error = "cuMemAlloc_v2(alpha/beta) 失败";
      return false;
    }
  }
  return true;
}

void FreeTfBuffers(TfBuffers* item) {
  const DriverApi& api = GetDriver();
  if (!api.ok) {
    return;
  }
  if (item->a != 0) api.mem_free_v2(item->a);
  if (item->b != 0 && item->b != item->a) api.mem_free_v2(item->b);
  if (item->c != 0 && item->c != item->a) api.mem_free_v2(item->c);
  if (item->dalpha != 0) api.mem_free_v2(item->dalpha);
  if (item->dbeta != 0) api.mem_free_v2(item->dbeta);
  *item = TfBuffers();
}

struct TfRunResult {
  cublasStatus_t rc = CUBLAS_STATUS_SUCCESS;
  std::vector<float> c_out;
};

// 跑一次（每次跑前**重灌初始内容** → 各次运行互不依赖；C 是纯输出 ——
// N4 探针钉死官方不读 C）。fn = 产物或官方那份。
bool RunTf(ProductTransformFn fn, const OfficialTf& objs, const TfConfig& cfg,
           TfBuffers* bufs, TfRunResult* result, std::string* error) {
  const DriverApi& api = GetDriver();
  if (api.memcpy_htod_v2(bufs->a, bufs->a_host.data(),
                         bufs->a_host.size() * sizeof(float)) != CUDA_SUCCESS ||
      (!cfg.a_eq_b &&
       api.memcpy_htod_v2(bufs->b, bufs->b_host.data(),
                          bufs->b_host.size() * sizeof(float)) != CUDA_SUCCESS) ||
      (!cfg.c_eq_a &&
       api.memcpy_htod_v2(bufs->c, bufs->c_host.data(),
                          bufs->c_host.size() * sizeof(float)) != CUDA_SUCCESS)) {
    *error = "上传初始内容失败";
    return false;
  }
  const void* alpha_arg = &cfg.alpha;
  const void* beta_arg = &cfg.beta;
  if (cfg.pointer_mode == CUBLASLT_POINTER_MODE_DEVICE) {
    if (api.memcpy_htod_v2(bufs->dalpha, &cfg.alpha, sizeof(float)) != CUDA_SUCCESS ||
        api.memcpy_htod_v2(bufs->dbeta, &cfg.beta, sizeof(float)) != CUDA_SUCCESS) {
      *error = "上传 alpha/beta（设备）失败";
      return false;
    }
    alpha_arg = reinterpret_cast<const void*>(bufs->dalpha);
    beta_arg = reinterpret_cast<const void*>(bufs->dbeta);
  }
  result->rc = fn(objs.handle, objs.tdesc, alpha_arg, reinterpret_cast<const void*>(bufs->a),
                  objs.a, beta_arg, reinterpret_cast<const void*>(bufs->b), objs.b,
                  reinterpret_cast<void*>(bufs->c), objs.c, static_cast<cudaStream_t>(0));
  api.stream_synchronize(nullptr);
  result->c_out.assign(static_cast<size_t>(bufs->c_elems), 0.0f);
  if (api.memcpy_dtoh_v2(result->c_out.data(), bufs->c,
                         result->c_out.size() * sizeof(float)) != CUDA_SUCCESS) {
    *error = "回读 C 失败";
    return false;
  }
  return true;
}

// ── CPU 参照（布局转换数学的直接翻译；double 计算 = 独立验证的一腿）────────
//
// NaN「不读」语义镜像（官方 N1–N4 钉死）：alpha==0 → A 项 = 0（不读）；
// beta==0 → B 项 = 0；双零 → 全 0；C 永不读（参照的 C 只在逻辑位写入，
// padding 区保持预填值 —— 与「内核只写逻辑区」对账）。
void RefTfCpu(const TfConfig& cfg, const std::vector<float>& a_host,
              const std::vector<float>& b_host, const StoredGeom& ga, const StoredGeom& gb,
              const StoredGeom& gc, std::vector<float>* c_ref) {
  // 精确尺寸（= gc.elems）：所有逻辑位写入的下标都 < elems（COL:
  // (cols-1)*ld+rows-1；ROW: (rows-1)*ld+cols-1）→ 无需富余，且与回读缓冲
  // 同长（比对函数先查长度）。
  c_ref->assign(static_cast<size_t>(gc.elems), cfg.c_prefill);
  for (int r = 0; r < cfg.rows; ++r) {
    for (int c = 0; c < cfg.cols; ++c) {
      double av = 0.0;
      double bv = 0.0;
      if (cfg.alpha != 0.0f) {
        av = static_cast<double>(LogicalAt(a_host, cfg.trans_a, cfg.order_a, ga.ld, r, c));
      }
      if (cfg.beta != 0.0f) {
        bv = static_cast<double>(LogicalAt(b_host, cfg.trans_b, cfg.order_b, gb.ld, r, c));
      }
      const double val = static_cast<double>(cfg.alpha) * av + static_cast<double>(cfg.beta) * bv;
      (*c_ref)[static_cast<size_t>(StoredIndex(r, c, cfg.order_c, gc.ld))] =
          static_cast<float>(val);
    }
  }
}

// ── 比对工具 ────────────────────────────────────────────────────────────────
//
// 容差比对：NaN==NaN 视为一致（payload 不比）；其余 |got-want| ≤ atol+rtol|want|。
int CompareBuffersTolerance(const std::vector<float>& got, const std::vector<float>& want,
                            const Tolerance& tolerance, std::string* message) {
  if (got.size() != want.size()) {
    *message = "长度不一致";
    return 1;
  }
  int bad = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    const double g = got[i];
    const double w = want[i];
    if (std::isnan(g) || std::isnan(w)) {
      if (std::isnan(g) != std::isnan(w)) {
        if (bad == 0) {
          *message = "第 " + std::to_string(i) + " 个元素 NaN 不一致";
        }
        ++bad;
      }
      continue;
    }
    const double limit = tolerance.atol + tolerance.rtol * std::fabs(w);
    if (std::fabs(g - w) > limit) {
      if (bad == 0) {
        *message = "第 " + std::to_string(i) + " 个元素超差：实际 " + std::to_string(g) +
                   "，期望 " + std::to_string(w);
      }
      ++bad;
    }
  }
  return bad;
}

// bitwise 比对：位模式全等（NaN 视为与 NaN 一致 —— payload 不比，避免
// 平台相关 NaN 编码误报；「真 bitwise」的确定性断言用 CompareBuffersExact）。
int CompareBuffersBitwise(const std::vector<float>& got, const std::vector<float>& want,
                          std::string* message) {
  if (got.size() != want.size()) {
    *message = "长度不一致";
    return 1;
  }
  int bad = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    uint32_t gb = 0;
    uint32_t wb = 0;
    std::memcpy(&gb, &got[i], sizeof(gb));
    std::memcpy(&wb, &want[i], sizeof(wb));
    const bool nan_pair = std::isnan(got[i]) && std::isnan(want[i]);
    if (gb != wb && !nan_pair) {
      if (bad == 0) {
        *message = "第 " + std::to_string(i) + " 个元素位模式不一致：实际 " +
                   std::to_string(got[i]) + "，期望 " + std::to_string(want[i]);
      }
      ++bad;
    }
  }
  return bad;
}

// 严格 bitwise（连 NaN payload 都比 —— 确定性断言专用：同一内核重跑）。
int CompareBuffersExact(const std::vector<float>& got, const std::vector<float>& want,
                        std::string* message) {
  if (got.size() != want.size()) {
    *message = "长度不一致";
    return 1;
  }
  int bad = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    uint32_t gb = 0;
    uint32_t wb = 0;
    std::memcpy(&gb, &got[i], sizeof(gb));
    std::memcpy(&wb, &want[i], sizeof(wb));
    if (gb != wb) {
      if (bad == 0) {
        *message = "第 " + std::to_string(i) + " 个元素位模式不一致";
      }
      ++bad;
    }
  }
  return bad;
}

// 断言「输出无 NaN」（NaN 不读语义）。
int CountNan(const std::vector<float>& v) {
  int n = 0;
  for (float x : v) {
    if (std::isnan(x)) {
      ++n;
    }
  }
  return n;
}

// ── 测试夹具：一次搭建（产物 + 钩子 + 容差 + 官方副本 + 上下文 + 对象 + 缓冲）──
struct TfFixture {
  ProductTransformFn product = nullptr;
  OfficialTransformFn official = nullptr;
  CountFn local_count = nullptr;
  CountFn forward_count = nullptr;
  RejectCountFn reject_count = nullptr;
  CountFn launch_count = nullptr;
  VoidFn reset_stats = nullptr;
  Tolerance tolerance;
  OfficialTf objs;
  TfBuffers bufs;
  StoredGeom ga;
  StoredGeom gb;
  StoredGeom gc;
};

// 搭建夹具；失败原因写 *error（调用方 SKIP）。cfg 决定几何/类型/模式。
bool BuildFixture(const TfConfig& cfg, TfFixture* fx, std::string* error) {
  fx->product = ProductTransform();
  fx->local_count = ProductLocalCount();
  fx->forward_count = ProductForwardCount();
  fx->reject_count = ProductRejectCount();
  fx->launch_count = ProductLaunchCount();
  fx->reset_stats = ProductResetStats();
  if (fx->product == nullptr || fx->local_count == nullptr ||
      fx->forward_count == nullptr || fx->reject_count == nullptr ||
      fx->launch_count == nullptr || fx->reset_stats == nullptr) {
    *error = "产物缺 cublasLtMatrixTransform 或观测钩子";
    return false;
  }
  if (!LoadFp32Tolerance(&fx->tolerance)) {
    *error = "读不到 tolerance.json 的 fp32 档位" +
             ::opencuda::test::LastToleranceResolveTrace();
    return false;
  }
  fx->official = OfficialTransform();
  if (fx->official == nullptr) {
    *error = "改名副本里缺 cublasLtMatrixTransform";
    return false;
  }
  if (!EnsureCurrentContext()) {
    *error = "建不出 CUDA 上下文（当前环境没有可用 GPU？）";
    return false;
  }
  fx->ga = CalcStored(cfg.rows, cfg.cols, cfg.trans_a, cfg.order_a, cfg.pad);
  fx->gb = CalcStored(cfg.rows, cfg.cols, cfg.trans_b, cfg.order_b, cfg.pad);
  fx->gc = CalcStored(cfg.rows, cfg.cols, false, cfg.order_c, cfg.pad);
  if (!BuildOfficialTf(cfg, fx->ga, fx->gb, fx->gc, &fx->objs, error)) {
    return false;
  }
  if (!PrepareTfBuffers(cfg, fx->ga, fx->gb, fx->gc, &fx->bufs, error)) {
    DestroyOfficialTf(&fx->objs);
    return false;
  }
  return true;
}

void DestroyFixture(TfFixture* fx) {
  FreeTfBuffers(&fx->bufs);
  DestroyOfficialTf(&fx->objs);
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 1. 准入面内：fp32 COL→COL → 本地路径（数值三方 + 确定性 ×5）
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasLtMatrixTransform, LocalFp32ColColMatchesReferenceAndOfficial) {
  TfConfig cfg;  // 4x3 pad=3 COL/COL/COL N/N alpha=1.5 beta=0.25（精确可表示）
  TfFixture fx;
  std::string error;
  if (!BuildFixture(cfg, &fx, &error)) {
    SKIP_TEST(error);
  }

  fx.reset_stats();
  // ⚠️ launch 计数**无 reset 钩子**（进程内累计）→ 用 Δ（before/after）；
  // local/forward/reject 有 reset_stats → reset 后绝对值即 Δ。
  const uint64_t launch0 = fx.launch_count();
  TfRunResult prod;
  if (!RunTf(fx.product, fx.objs, cfg, &fx.bufs, &prod, &error)) {
    DestroyFixture(&fx);
    SKIP_TEST(error);
  }

  // 路径判据（坑①）：本地 → local+1 / forward=0 / launch+1。
  EXPECT_EQ(fx.local_count(), 1ULL);
  EXPECT_EQ(fx.forward_count(), 0ULL);
  EXPECT_EQ(fx.launch_count() - launch0, 1ULL);
  EXPECT_EQ(static_cast<int>(prod.rc), static_cast<int>(CUBLAS_STATUS_SUCCESS));

  // vs CPU 参照（double 独立一腿）：容差 + 精确配置 bitwise。
  std::vector<float> ref;
  RefTfCpu(cfg, fx.bufs.a_host, fx.bufs.b_host, fx.ga, fx.gb, fx.gc, &ref);
  std::string message;
  const int bad_tol = CompareBuffersTolerance(prod.c_out, ref, fx.tolerance, &message);
  if (bad_tol != 0) {
    std::fprintf(stderr, "    [transform] vs 参照：%d/%zu 超差；首个：%s\n", bad_tol,
                 prod.c_out.size(), message.c_str());
  }
  EXPECT_EQ(bad_tol, 0);
  const int bad_bits = CompareBuffersBitwise(prod.c_out, ref, &message);
  if (bad_bits != 0) {
    std::fprintf(stderr, "    [transform] vs 参照（bitwise）：%d/%zu 不一致；首个：%s\n",
                 bad_bits, prod.c_out.size(), message.c_str());
  }
  EXPECT_EQ(bad_bits, 0);

  // vs 官方（同一改名副本；精确配置 → bitwise）。
  TfRunResult off;
  if (!RunTf(fx.official, fx.objs, cfg, &fx.bufs, &off, &error)) {
    DestroyFixture(&fx);
    SKIP_TEST(error);
  }
  EXPECT_EQ(static_cast<int>(off.rc), static_cast<int>(CUBLAS_STATUS_SUCCESS));
  const int bad_off = CompareBuffersBitwise(prod.c_out, off.c_out, &message);
  if (bad_off != 0) {
    std::fprintf(stderr, "    [transform] vs 官方（bitwise）：%d/%zu 不一致；首个：%s\n",
                 bad_off, prod.c_out.size(), message.c_str());
  }
  EXPECT_EQ(bad_off, 0);

  // 确定性 ×5：重跑 5 次，与首次 bitwise 全等（内核无 atomic、逐元素独立）。
  for (int i = 0; i < 5; ++i) {
    TfRunResult rerun;
    if (!RunTf(fx.product, fx.objs, cfg, &fx.bufs, &rerun, &error)) {
      EXPECT_TRUE(false);
      break;
    }
    const int bad_rerun = CompareBuffersExact(prod.c_out, rerun.c_out, &message);
    if (bad_rerun != 0) {
      std::fprintf(stderr, "    [transform] 确定性第 %d 次：%d 个元素位模式不一致\n", i,
                   bad_rerun);
    }
    EXPECT_EQ(bad_rerun, 0);
  }
  EXPECT_EQ(fx.launch_count() - launch0, 6ULL);  // 1 首次 + 5 重跑

  DestroyFixture(&fx);
}

// ════════════════════════════════════════════════════════════════════════════
// 2. 准入面内：转置 + 混合内存序 → 本地路径（两个子配置）
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasLtMatrixTransform, TransposedAndRowMajorMatchesReference) {
  // 子配置 1：TRANSA=T，A ROW / B COL / C ROW，pad=2，alpha=-2.5 beta=3.75。
  // 子配置 2：TRANSB=T，A COL / B ROW / C COL，alpha=1 beta=1。
  const TfConfig configs[] = {
      [] {
        TfConfig c;
        c.rows = 5;
        c.cols = 4;
        c.pad = 2;
        c.trans_a = true;
        c.order_a = CUBLASLT_ORDER_ROW;
        c.order_b = CUBLASLT_ORDER_COL;
        c.order_c = CUBLASLT_ORDER_ROW;
        c.alpha = -2.5f;
        c.beta = 3.75f;
        return c;
      }(),
      [] {
        TfConfig c;
        c.rows = 3;
        c.cols = 6;
        c.pad = 1;
        c.trans_b = true;
        c.order_a = CUBLASLT_ORDER_COL;
        c.order_b = CUBLASLT_ORDER_ROW;
        c.order_c = CUBLASLT_ORDER_COL;
        c.alpha = 1.0f;
        c.beta = 1.0f;
        return c;
      }(),
  };
  for (const TfConfig& cfg : configs) {
    TfFixture fx;
    std::string error;
    if (!BuildFixture(cfg, &fx, &error)) {
      DestroyFixture(&fx);
      SKIP_TEST(error);
    }
    fx.reset_stats();
    const uint64_t launch0 = fx.launch_count();
    TfRunResult prod;
    if (!RunTf(fx.product, fx.objs, cfg, &fx.bufs, &prod, &error)) {
      DestroyFixture(&fx);
      SKIP_TEST(error);
    }
    EXPECT_EQ(fx.local_count(), 1ULL);
    EXPECT_EQ(fx.forward_count(), 0ULL);
    EXPECT_EQ(fx.launch_count() - launch0, 1ULL);
    EXPECT_EQ(static_cast<int>(prod.rc), static_cast<int>(CUBLAS_STATUS_SUCCESS));

    std::vector<float> ref;
    RefTfCpu(cfg, fx.bufs.a_host, fx.bufs.b_host, fx.ga, fx.gb, fx.gc, &ref);
    std::string message;
    const int bad_tol = CompareBuffersTolerance(prod.c_out, ref, fx.tolerance, &message);
    if (bad_tol != 0) {
      std::fprintf(stderr, "    [transform] 转置/行主序 vs 参照：%d/%zu 超差；首个：%s\n",
                   bad_tol, prod.c_out.size(), message.c_str());
    }
    EXPECT_EQ(bad_tol, 0);
    // 精确可表示（整数值 × 0.25 粒度系数）→ bitwise。
    EXPECT_EQ(CompareBuffersBitwise(prod.c_out, ref, &message), 0);

    TfRunResult off;
    if (!RunTf(fx.official, fx.objs, cfg, &fx.bufs, &off, &error)) {
      DestroyFixture(&fx);
      SKIP_TEST(error);
    }
    EXPECT_EQ(CompareBuffersBitwise(prod.c_out, off.c_out, &message), 0);
    DestroyFixture(&fx);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 3. 准入面外：POINTER_MODE=DEVICE → 转发（rc/输出与官方一致 + 拒绝计数）
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasLtMatrixTransform, DevicePointerModeIsForwarded) {
  TfConfig cfg;
  cfg.pointer_mode = CUBLASLT_POINTER_MODE_DEVICE;  // alpha/beta 在设备内存
  TfFixture fx;
  std::string error;
  if (!BuildFixture(cfg, &fx, &error)) {
    SKIP_TEST(error);
  }

  // 官方先跑（基线）。
  TfRunResult off;
  if (!RunTf(fx.official, fx.objs, cfg, &fx.bufs, &off, &error)) {
    DestroyFixture(&fx);
    SKIP_TEST(error);
  }

  fx.reset_stats();
  const uint64_t launch0 = fx.launch_count();
  TfRunResult prod;
  if (!RunTf(fx.product, fx.objs, cfg, &fx.bufs, &prod, &error)) {
    DestroyFixture(&fx);
    SKIP_TEST(error);
  }

  // 路径判据：拒绝(pointer_mode) +1 / forward +1 / 本地路径零启动。
  EXPECT_EQ(fx.reject_count(kRejectPointerMode), 1ULL);
  EXPECT_EQ(fx.forward_count(), 1ULL);
  EXPECT_EQ(fx.local_count(), 0ULL);
  EXPECT_EQ(fx.launch_count() - launch0, 0ULL);
  // rc 与官方**完全一致**（§6.2）。
  EXPECT_EQ(static_cast<int>(prod.rc), static_cast<int>(off.rc));
  // 转发 = 同一官方引擎 → 输出 bitwise 一致。
  std::string message;
  EXPECT_EQ(CompareBuffersBitwise(prod.c_out, off.c_out, &message), 0);

  DestroyFixture(&fx);
}

// ════════════════════════════════════════════════════════════════════════════
// 4. 准入面外：dtype≠fp32（half）→ 转发
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasLtMatrixTransform, UnsupportedTypeIsForwarded) {
  TfConfig cfg;
  cfg.type = CUDA_R_16F;  // 官方支持（dtype.log）但 v1 准入面只收 fp32
  // 缓冲按 fp32 尺寸分配（富余 ×2）→ half 布局读取安全；内容 = fp32 位模式
  //（对 half 是确定性的位模式 → 两侧跑同一官方引擎 → bitwise 可比）。
  TfFixture fx;
  std::string error;
  if (!BuildFixture(cfg, &fx, &error)) {
    SKIP_TEST(error);
  }

  TfRunResult off;
  if (!RunTf(fx.official, fx.objs, cfg, &fx.bufs, &off, &error)) {
    DestroyFixture(&fx);
    SKIP_TEST(error);
  }

  fx.reset_stats();
  const uint64_t launch0 = fx.launch_count();
  TfRunResult prod;
  if (!RunTf(fx.product, fx.objs, cfg, &fx.bufs, &prod, &error)) {
    DestroyFixture(&fx);
    SKIP_TEST(error);
  }

  EXPECT_EQ(fx.reject_count(kRejectLayoutType), 1ULL);
  EXPECT_EQ(fx.forward_count(), 1ULL);
  EXPECT_EQ(fx.local_count(), 0ULL);
  EXPECT_EQ(fx.launch_count() - launch0, 0ULL);
  EXPECT_EQ(static_cast<int>(prod.rc), static_cast<int>(off.rc));
  std::string message;
  EXPECT_EQ(CompareBuffersBitwise(prod.c_out, off.c_out, &message), 0);

  DestroyFixture(&fx);
}

// ════════════════════════════════════════════════════════════════════════════
// 5. 准入面外：别名输入（A==B → 官方 7；C==A → 官方 0 同映射）→ 转发
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasLtMatrixTransform, AliasedInputsAreForwarded) {
  // 子用例 1：A == B（同一缓冲；A/B 布局参数一致）→ 官方 INVALID_VALUE(7)
  //（探针 ab_same 实测；**优雅失败，共享套件安全**）。
  {
    TfConfig cfg;
    cfg.a_eq_b = true;
    TfFixture fx;
    std::string error;
    if (!BuildFixture(cfg, &fx, &error)) {
      SKIP_TEST(error);
    }
    TfRunResult off;
    if (!RunTf(fx.official, fx.objs, cfg, &fx.bufs, &off, &error)) {
      DestroyFixture(&fx);
      SKIP_TEST(error);
    }
    fx.reset_stats();
    const uint64_t launch0 = fx.launch_count();
    TfRunResult prod;
    if (!RunTf(fx.product, fx.objs, cfg, &fx.bufs, &prod, &error)) {
      DestroyFixture(&fx);
      SKIP_TEST(error);
    }
    EXPECT_EQ(fx.reject_count(kRejectAliasedInput), 1ULL);
    EXPECT_EQ(fx.forward_count(), 1ULL);
    EXPECT_EQ(fx.launch_count() - launch0, 0ULL);
    EXPECT_EQ(static_cast<int>(prod.rc), static_cast<int>(off.rc));
    EXPECT_EQ(static_cast<int>(off.rc), static_cast<int>(CUBLAS_STATUS_INVALID_VALUE));
    DestroyFixture(&fx);
  }
  // 子用例 2：C == A（同映射 COL/N —— 官方支持原地，e_inplace_ca 实测 rc=0）
  // → 我们不校验映射等价 → 转发，rc 与官方一致。
  {
    TfConfig cfg;
    cfg.c_eq_a = true;
    TfFixture fx;
    std::string error;
    if (!BuildFixture(cfg, &fx, &error)) {
      SKIP_TEST(error);
    }
    TfRunResult off;
    if (!RunTf(fx.official, fx.objs, cfg, &fx.bufs, &off, &error)) {
      DestroyFixture(&fx);
      SKIP_TEST(error);
    }
    fx.reset_stats();
    const uint64_t launch0 = fx.launch_count();
    TfRunResult prod;
    if (!RunTf(fx.product, fx.objs, cfg, &fx.bufs, &prod, &error)) {
      DestroyFixture(&fx);
      SKIP_TEST(error);
    }
    EXPECT_EQ(fx.reject_count(kRejectAliasedOutput), 1ULL);
    EXPECT_EQ(fx.forward_count(), 1ULL);
    EXPECT_EQ(fx.launch_count() - launch0, 0ULL);
    EXPECT_EQ(static_cast<int>(prod.rc), static_cast<int>(off.rc));
    EXPECT_EQ(static_cast<int>(off.rc), static_cast<int>(CUBLAS_STATUS_SUCCESS));
    std::string message;
    EXPECT_EQ(CompareBuffersBitwise(prod.c_out, off.c_out, &message), 0);
    DestroyFixture(&fx);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 6. 准入面外：NULL handle / NULL Cdesc → 转发（rc 与官方一致）
//
// ⚠️ 只测**官方优雅失败**的形态（红线 D）：NULL transformDesc/Adesc/Bdesc/
// alpha/beta 官方会段错误/中毒上下文（SA-0153 探针 e_* 实测）→ **不进共享
// 套件**（那些形态准入面同样拒绝转发 —— 路由由计数单测的 reject 枚举保证）。
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasLtMatrixTransform, NullPointerModesForwarded) {
  TfConfig cfg;
  TfFixture fx;
  std::string error;
  if (!BuildFixture(cfg, &fx, &error)) {
    SKIP_TEST(error);
  }

  // 子用例 1：NULL handle（desc/布局/缓冲全有效）→ 官方 NOT_INITIALIZED(1)。
  {
    fx.reset_stats();
    const uint64_t launch0 = fx.launch_count();
    TfRunResult prod;
    // 直接调（不走 RunTf —— handle 置空是调用参数，不是配置）。
    // 重灌初始内容 → 调 → 同步。
    const DriverApi& api = GetDriver();
    api.memcpy_htod_v2(fx.bufs.a, fx.bufs.a_host.data(),
                       fx.bufs.a_host.size() * sizeof(float));
    api.memcpy_htod_v2(fx.bufs.b, fx.bufs.b_host.data(),
                       fx.bufs.b_host.size() * sizeof(float));
    api.memcpy_htod_v2(fx.bufs.c, fx.bufs.c_host.data(),
                       fx.bufs.c_host.size() * sizeof(float));
    prod.rc = fx.product(nullptr, fx.objs.tdesc, &cfg.alpha,
                         reinterpret_cast<const void*>(fx.bufs.a), fx.objs.a, &cfg.beta,
                         reinterpret_cast<const void*>(fx.bufs.b), fx.objs.b,
                         reinterpret_cast<void*>(fx.bufs.c), fx.objs.c,
                         static_cast<cudaStream_t>(0));
    api.stream_synchronize(nullptr);
    prod.c_out.assign(static_cast<size_t>(fx.bufs.c_elems), 0.0f);
    api.memcpy_dtoh_v2(prod.c_out.data(), fx.bufs.c,
                       prod.c_out.size() * sizeof(float));
    EXPECT_EQ(fx.reject_count(kRejectNullHandle), 1ULL);
    EXPECT_EQ(fx.forward_count(), 1ULL);
    EXPECT_EQ(fx.launch_count() - launch0, 0ULL);
    EXPECT_EQ(static_cast<int>(prod.rc), static_cast<int>(CUBLAS_STATUS_NOT_INITIALIZED));
  }

  // 子用例 2：NULL Cdesc（其余有效）→ 官方 INVALID_VALUE(7)。
  {
    fx.reset_stats();
    const uint64_t launch0 = fx.launch_count();
    TfRunResult prod;
    prod.rc = fx.product(fx.objs.handle, fx.objs.tdesc, &cfg.alpha,
                         reinterpret_cast<const void*>(fx.bufs.a), fx.objs.a, &cfg.beta,
                         reinterpret_cast<const void*>(fx.bufs.b), fx.objs.b,
                         reinterpret_cast<void*>(fx.bufs.c), nullptr,
                         static_cast<cudaStream_t>(0));
    // 官方侧同形态（互证 rc）。
    TfRunResult off;
    off.rc = fx.official(fx.objs.handle, fx.objs.tdesc, &cfg.alpha,
                         reinterpret_cast<const void*>(fx.bufs.a), fx.objs.a, &cfg.beta,
                         reinterpret_cast<const void*>(fx.bufs.b), fx.objs.b,
                         reinterpret_cast<void*>(fx.bufs.c), nullptr,
                         static_cast<cudaStream_t>(0));
    EXPECT_EQ(fx.reject_count(kRejectNullDesc), 1ULL);
    EXPECT_EQ(fx.forward_count(), 1ULL);
    EXPECT_EQ(fx.launch_count() - launch0, 0ULL);
    EXPECT_EQ(static_cast<int>(prod.rc), static_cast<int>(off.rc));
    EXPECT_EQ(static_cast<int>(off.rc), static_cast<int>(CUBLAS_STATUS_INVALID_VALUE));
  }

  DestroyFixture(&fx);
}

// ════════════════════════════════════════════════════════════════════════════
// 7. 绑定申报：产物里 cublasLtMatrixTransform = STB_GLOBAL + 钩子齐备
//
// ⚠️ 本测试**不依赖官方副本**（场景 A 无 OPENCUDA_REAL_LIB_DIR 也跑）。
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasLtMatrixTransform, BindingIsStrongGlobalAndHooksExist) {
  const std::string path = ProductPath();
  if (path.empty()) {
    SKIP_TEST("找不到（或 dlopen 失败）本项目的产物 libcublasLt.so.13");
  }
  const opencuda::cublas_test::DynamicSymbolInfo info =
      QueryDynamicSymbol(path, "cublasLtMatrixTransform");
  if (info.binding == SymbolBinding::kNotFound || !info.defined) {
    SKIP_TEST("产物动态符号表里查不到 cublasLtMatrixTransform");
  }
  // W→T 的核心申报：强定义（STB_GLOBAL），不再是弱兜底桩（STB_WEAK）。
  EXPECT_TRUE(info.binding == SymbolBinding::kGlobal);
  EXPECT_TRUE(info.is_function);

  // 观测钩子齐备（路径判据的基础）。
  EXPECT_TRUE(ProductTransform() != nullptr);
  EXPECT_TRUE(ProductLocalCount() != nullptr);
  EXPECT_TRUE(ProductForwardCount() != nullptr);
  EXPECT_TRUE(ProductRejectCount() != nullptr);
  EXPECT_TRUE(ProductLaunchCount() != nullptr);
  EXPECT_TRUE(ProductResetStats() != nullptr);
}

// ════════════════════════════════════════════════════════════════════════════
// 8. NaN「不读」语义（官方 N1–N4 钉死）：本地路径 vs 官方 bitwise
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasLtMatrixTransform, AlphaBetaZeroNoReadSemantics) {
  struct Sub {
    const char* name;
    float alpha;
    float beta;
    bool nan_a;
    bool nan_b;
  };
  const Sub subs[] = {
      {"alpha0_Anan", 0.0f, 0.25f, true, false},   // N1：A 全 NaN → 输出干净
      {"beta0_Bnan", 1.5f, 0.0f, false, true},     // N2：B 全 NaN → 输出干净
      {"ab0_both_nan", 0.0f, 0.0f, true, true},    // N3：双零 → 全 0（C 也不读）
  };
  for (const Sub& sub : subs) {
    TfConfig cfg;
    cfg.alpha = sub.alpha;
    cfg.beta = sub.beta;
    cfg.nan_a = sub.nan_a;
    cfg.nan_b = sub.nan_b;
    TfFixture fx;
    std::string error;
    if (!BuildFixture(cfg, &fx, &error)) {
      DestroyFixture(&fx);
      SKIP_TEST(error);
    }
    fx.reset_stats();
    const uint64_t launch0 = fx.launch_count();
    TfRunResult prod;
    if (!RunTf(fx.product, fx.objs, cfg, &fx.bufs, &prod, &error)) {
      DestroyFixture(&fx);
      SKIP_TEST(error);
    }
    EXPECT_EQ(fx.local_count(), 1ULL);  // 准入面内（NaN 不影响准入）
    EXPECT_EQ(fx.launch_count() - launch0, 1ULL);
    EXPECT_EQ(static_cast<int>(prod.rc), static_cast<int>(CUBLAS_STATUS_SUCCESS));
    // 输出无 NaN（官方 N1/N2/N3 实测干净）。
    const int nan_count = CountNan(prod.c_out);
    if (nan_count != 0) {
      std::fprintf(stderr, "    [transform] %s：输出含 %d 个 NaN\n", sub.name, nan_count);
    }
    EXPECT_EQ(nan_count, 0);

    // vs 官方 bitwise（同一语义 → 逐位一致）。
    TfRunResult off;
    if (!RunTf(fx.official, fx.objs, cfg, &fx.bufs, &off, &error)) {
      DestroyFixture(&fx);
      SKIP_TEST(error);
    }
    std::string message;
    if (CompareBuffersBitwise(prod.c_out, off.c_out, &message) != 0) {
      std::fprintf(stderr, "    [transform] %s vs 官方：%s\n", sub.name, message.c_str());
    }
    EXPECT_EQ(CompareBuffersBitwise(prod.c_out, off.c_out, &message), 0);

    // vs CPU 参照（参照镜像「不读」语义）：容差。
    std::vector<float> ref;
    RefTfCpu(cfg, fx.bufs.a_host, fx.bufs.b_host, fx.ga, fx.gb, fx.gc, &ref);
    EXPECT_EQ(CompareBuffersTolerance(prod.c_out, ref, fx.tolerance, &message), 0);
    DestroyFixture(&fx);
  }
}
