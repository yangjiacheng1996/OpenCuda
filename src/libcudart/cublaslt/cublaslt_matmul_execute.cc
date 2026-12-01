// OpenCuda · cuBLASLt · GEMM 的执行（自研内核优先，不支持则原样转发）
//
// 任务：T-m2-gemm-fp32 · SA-0019
//
// ── 本文件负责的符号 ────────────────────────────────────────────────────────
//
//   cublasLtMatmul —— cuBLASLt 的矩阵乘入口
//                      （coverage.csv：P1，实测 1 次；PyTorch 实际用的入口）
//
// ── 归属哪个库 ──────────────────────────────────────────────────────────────
//
// 官方实测（nm -D，pip 落位 nvidia/cu13/lib）：
//
//   libcublasLt.so.13  导出 cublasLtMatmul
//   libcublas.so.13    【不】导出 cublasLtMatmul
//
// → 本符号必须走库标识 "cublasLt"（转发层映射到官方 soname libcublasLt.so.13）。
//
//   ⚠️ 用错库标识不只是「解析不到」：dlsym(handle, sym) 会**顺着依赖**找，
//      所以用 "cublas" 去解析 cublasLtMatmul 反而可能**解析到**
//      （在 libcublasLt 的改名副本里）—— 然后被转发层的**归属自检**拒绝
//      （§5.3：符号必须属于本次加载的那份库）→ 转发失败。
//      归属自检在这里是**保护**，不是障碍。
//
// ── M2 第二阶段：从「纯转发」改成「自研内核优先」──────────────────────────
//
// M2 阶段一：8 个符号全部转发。
// M2 阶段二（本任务）：**只**把 cublasLtMatmul 改成「能自己算就自己算，
// 不能算就原样转发」。fp16 / bf16 / TF32 / 批量 / epilogue / split-K
// **一律走转发**。
//
// ── 本地路径的准入条件（全部满足才走本地路径）────────────────────────────
//
// 描述符（公开 getter 读，不解引用官方的不透明结构体 —— §7.2 红线）：
//
//   COMPUTE_TYPE  == CUBLAS_COMPUTE_32F
//   SCALE_TYPE    == CUDA_R_32F
//   POINTER_MODE  == CUBLASLT_POINTER_MODE_HOST
//   EPILOGUE      == CUBLASLT_EPILOGUE_DEFAULT
//   TRANSA/TRANSB ∈ {CUBLAS_OP_N, CUBLAS_OP_T}
//   TRANSC        == CUBLAS_OP_N（官方也只支持 N）
//
// 布局（A / B / C / D 四个）：
//
//   TYPE  == CUDA_R_32F
//   ORDER ∈ {CUBLASLT_ORDER_COL, CUBLASLT_ORDER_ROW}
//   BATCH_COUNT == 1
//   LD ≥ 该布局在当前主序下的「行数或列数」（存储矩阵的）
//
// 形状（**layout 描述的是存储矩阵**，与
// tests/differential/lib/probe_cublas.py 的 resolve_layout() 一致）：
//
//   D：rows=m, cols=n（D 不转置）
//   C：rows=m, cols=n
//   A：trans=N → rows=m, cols=k；trans=T → rows=k, cols=m
//   B：trans=N → rows=k, cols=n；trans=T → rows=n, cols=k
//
// 另外：m / n / k 必须都 > 0；A / B / C / D 与 alpha / beta 指针都非空；
// lightHandle 非空（官方对 NULL handle 返回 NOT_INITIALIZED 且不崩 → 走转发）。
//
// ⚠️ **属性读不到 → 转发放行，不要猜**（§11.4 的判断顺序）。
//    （实测：CUDA 13.0 的官方**支持**读这些属性；字节宽度必须对 ——
//      ROWS/COLS 是 uint64_t、LD 是 int64_t、TYPE/ORDER/BATCH_COUNT 是 32 位、
//      描述符的 COMPUTE_TYPE/SCALE_TYPE/POINTER_MODE/TRANSA/TRANSB/TRANSC 是
//      int32_t、EPILOGUE 是 uint32_t。宽度给错官方会返回
//      CUBLAS_STATUS_INVALID_VALUE(7) —— 实测踩过。）
//
// ── 转发路径 ────────────────────────────────────────────────────────────────
//
// 参数与返回值**原样透传**（§5.3「不要伪造成功」）。
//
// ⚠️ **不加参数校验**：官方在 operationDesc == NULL 时会**段错误**（实测，SA-0015），
//    所以**绝不能**去解引用 desc，也**不要**写「desc 为空就返回 INVALID_VALUE」
//    这种校验 —— 那与官方不一致。本文件对 desc / 布局 / 指针的一律处理都是
//    「**转发放行**」，让官方自己去面对那些输入 → 行为与官方逐字一致。
//
// ── 注释风格的一条硬约束（PM 已实测的坑）────────────────────────────────────
//
// tools/forward/gen_forwarders.py 用正则扫 src/libcudart/** 下的强定义，
// 以便跳过为这些符号生成弱符号兜底桩。该正则按「行首的完整定义形态」匹配，
// 因此**块注释里独占一行的签名会被误判**成已实现 → 该符号不再生成兜底桩
// → 产物里缺这个符号 → 框架链接期起不来。
//
// 所以本文件**只用 // 行注释**，并且不在注释里写出完整形态的签名。

#include <cublasLt.h>
#include <cuda.h>   // 只取 CUresult 枚举（不调用任何驱动函数）

#include <cstdint>

#include "forward/forward_dispatch.h"
#include "kernels/gemm_launcher.h"
#include "opencuda/opencuda_forward_template.h"

namespace {

// 官方的两个公开 getter（**不解引用**官方的不透明结构体 —— §7.2 红线）。
//
// 走转发层解析（绝对路径 dlopen 改名副本 + 归属自检 + 缓存），
// 与转发层自己的兜底桩落到同一份官方实现上。
using DescGetAttributeFn = decltype(&::cublasLtMatmulDescGetAttribute);
using LayoutGetAttributeFn = decltype(&::cublasLtMatrixLayoutGetAttribute);

DescGetAttributeFn ResolveDescGetter() {
  return opencuda::forward::ResolveAs<DescGetAttributeFn>(
      "cublasLtMatmulDescGetAttribute", "cublasLt");
}

LayoutGetAttributeFn ResolveLayoutGetter() {
  return opencuda::forward::ResolveAs<LayoutGetAttributeFn>(
      "cublasLtMatrixLayoutGetAttribute", "cublasLt");
}

// 读一个 32 位的描述符属性。成功返回 true。
bool ReadDescInt32(cublasLtMatmulDesc_t desc, cublasLtMatmulDescAttributes_t attr,
                    int32_t* out) {
  DescGetAttributeFn getter = ResolveDescGetter();
  if (getter == nullptr) {
    return false;
  }
  size_t written = 0;
  if (getter(desc, attr, out, sizeof(*out), &written) != CUBLAS_STATUS_SUCCESS) {
    return false;
  }
  return written == sizeof(*out);
}

// 读一个 32 位的布局属性。成功返回 true。
bool ReadLayoutInt32(cublasLtMatrixLayout_t layout,
                      cublasLtMatrixLayoutAttribute_t attr, int32_t* out) {
  LayoutGetAttributeFn getter = ResolveLayoutGetter();
  if (getter == nullptr) {
    return false;
  }
  size_t written = 0;
  if (getter(layout, attr, out, sizeof(*out), &written) != CUBLAS_STATUS_SUCCESS) {
    return false;
  }
  return written == sizeof(*out);
}

// 读一个 32 位（无符号）的描述符属性。成功返回 true。
bool ReadDescUint32(cublasLtMatmulDesc_t desc, cublasLtMatmulDescAttributes_t attr,
                    uint32_t* out) {
  DescGetAttributeFn getter = ResolveDescGetter();
  if (getter == nullptr) {
    return false;
  }
  size_t written = 0;
  if (getter(desc, attr, out, sizeof(*out), &written) != CUBLAS_STATUS_SUCCESS) {
    return false;
  }
  return written == sizeof(*out);
}

// 读一个 64 位的布局属性（ROWS / COLS 是 uint64_t，LD 是 int64_t）。成功返回 true。
bool ReadLayoutInt64(cublasLtMatrixLayout_t layout,
                      cublasLtMatrixLayoutAttribute_t attr, int64_t* out) {
  LayoutGetAttributeFn getter = ResolveLayoutGetter();
  if (getter == nullptr) {
    return false;
  }
  size_t written = 0;
  if (getter(layout, attr, out, sizeof(*out), &written) != CUBLAS_STATUS_SUCCESS) {
    return false;
  }
  return written == sizeof(*out);
}

// 一个矩阵布局的公开属性。
struct LayoutInfo {
  int32_t order = 0;
  int32_t type = 0;
  int64_t rows = 0;
  int64_t cols = 0;
  int64_t ld = 0;
  int32_t batch_count = 0;
};

// 读齐一个布局的全部属性。任一项读不到 → 返回 false（→ 转发放行）。
bool ReadLayout(cublasLtMatrixLayout_t layout, LayoutInfo* out) {
  if (layout == nullptr) {
    return false;
  }
  uint64_t rows = 0;
  uint64_t cols = 0;
  if (!ReadLayoutInt32(layout, CUBLASLT_MATRIX_LAYOUT_TYPE, &out->type)) {
    return false;
  }
  if (!ReadLayoutInt32(layout, CUBLASLT_MATRIX_LAYOUT_ORDER, &out->order)) {
    return false;
  }
  if (!ReadLayoutInt64(layout, CUBLASLT_MATRIX_LAYOUT_ROWS,
                        reinterpret_cast<int64_t*>(&rows))) {
    return false;
  }
  if (!ReadLayoutInt64(layout, CUBLASLT_MATRIX_LAYOUT_COLS,
                        reinterpret_cast<int64_t*>(&cols))) {
    return false;
  }
  if (!ReadLayoutInt64(layout, CUBLASLT_MATRIX_LAYOUT_LD, &out->ld)) {
    return false;
  }
  if (!ReadLayoutInt32(layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                       &out->batch_count)) {
    return false;
  }
  out->rows = static_cast<int64_t>(rows);
  out->cols = static_cast<int64_t>(cols);
  return true;
}

// 布局的主序是否被支持、类型是否是 fp32、批次数是否是 1。
bool LayoutIsSupported(const LayoutInfo& layout) {
  if (layout.type != CUDA_R_32F) {
    return false;
  }
  if (layout.order != CUBLASLT_ORDER_COL && layout.order != CUBLASLT_ORDER_ROW) {
    return false;
  }
  if (layout.batch_count != 1) {
    return false;
  }
  return true;
}

// leading dimension 是否够用（存储矩阵的）。
//
// ROW 主序：行距 = ld，必须 ≥ 列数；
// COL 主序：列距 = ld，必须 ≥ 行数。
bool LeadingDimensionIsValid(const LayoutInfo& layout) {
  if (layout.ld < 0) {
    return false;
  }
  if (layout.order == CUBLASLT_ORDER_ROW) {
    return layout.ld >= layout.cols;
  }
  return layout.ld >= layout.rows;
}

// 准入判断 + 组装本地 GEMM 描述。
//
// 返回 false → **转发放行**（官方自己处理那些输入）。
bool TryBuildLocalProblem(cublasLtHandle_t lightHandle,
                          cublasLtMatmulDesc_t computeDesc, const void* alpha,
                          const void* a_ptr, cublasLtMatrixLayout_t a_desc,
                          const void* b_ptr, cublasLtMatrixLayout_t b_desc,
                          const void* beta, const void* c_ptr,
                          cublasLtMatrixLayout_t c_desc, void* d_ptr,
                          cublasLtMatrixLayout_t d_desc,
                          opencuda::kernels::GemmProblem* problem) {
  // 官方对 NULL handle 返回 NOT_INITIALIZED(1) 且不崩 → 交给官方。
  if (lightHandle == nullptr) {
    return false;
  }
  // 官方在 desc / 布局为 NULL 时会段错误 → **绝不能**解引用 → 交给官方。
  if (computeDesc == nullptr || a_desc == nullptr || b_desc == nullptr ||
      c_desc == nullptr || d_desc == nullptr) {
    return false;
  }
  // 指针为空 → 官方自己处理（可能是段错误，也可能是错误码）。
  if (alpha == nullptr || beta == nullptr || a_ptr == nullptr || b_ptr == nullptr ||
      c_ptr == nullptr || d_ptr == nullptr) {
    return false;
  }

  // ── 描述符属性 ───────────────────────────────────────────────────────────
  int32_t compute_type = 0;
  int32_t scale_type = 0;
  int32_t pointer_mode = 0;
  int32_t trans_a = 0;
  int32_t trans_b = 0;
  int32_t trans_c = 0;
  uint32_t epilogue = 0;
  if (!ReadDescInt32(computeDesc, CUBLASLT_MATMUL_DESC_COMPUTE_TYPE, &compute_type)) {
    return false;
  }
  if (!ReadDescInt32(computeDesc, CUBLASLT_MATMUL_DESC_SCALE_TYPE, &scale_type)) {
    return false;
  }
  if (!ReadDescInt32(computeDesc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pointer_mode)) {
    return false;
  }
  if (!ReadDescInt32(computeDesc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a)) {
    return false;
  }
  if (!ReadDescInt32(computeDesc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b)) {
    return false;
  }
  if (!ReadDescInt32(computeDesc, CUBLASLT_MATMUL_DESC_TRANSC, &trans_c)) {
    return false;
  }
  if (!ReadDescUint32(computeDesc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue)) {
    return false;
  }

  if (compute_type != CUBLAS_COMPUTE_32F) {
    return false;
  }
  if (scale_type != CUDA_R_32F) {
    return false;
  }
  if (pointer_mode != CUBLASLT_POINTER_MODE_HOST) {
    return false;
  }
  if (epilogue != CUBLASLT_EPILOGUE_DEFAULT) {
    return false;
  }
  if (trans_a != CUBLAS_OP_N && trans_a != CUBLAS_OP_T) {
    return false;
  }
  if (trans_b != CUBLAS_OP_N && trans_b != CUBLAS_OP_T) {
    return false;
  }
  if (trans_c != CUBLAS_OP_N) {
    return false;
  }

  // ── 布局属性 ─────────────────────────────────────────────────────────────
  LayoutInfo layout_a;
  LayoutInfo layout_b;
  LayoutInfo layout_c;
  LayoutInfo layout_d;
  if (!ReadLayout(a_desc, &layout_a) || !ReadLayout(b_desc, &layout_b) ||
      !ReadLayout(c_desc, &layout_c) || !ReadLayout(d_desc, &layout_d)) {
    return false;
  }
  if (!LayoutIsSupported(layout_a) || !LayoutIsSupported(layout_b) ||
      !LayoutIsSupported(layout_c) || !LayoutIsSupported(layout_d)) {
    return false;
  }
  if (!LeadingDimensionIsValid(layout_a) || !LeadingDimensionIsValid(layout_b) ||
      !LeadingDimensionIsValid(layout_c) || !LeadingDimensionIsValid(layout_d)) {
    return false;
  }

  // ── 形状 ─────────────────────────────────────────────────────────────────
  //
  // **layout 描述的是存储矩阵**（与 resolve_layout() 一致）：
  //   D：m×n；C：m×n；
  //   A：trans=N → m×k；trans=T → k×m；
  //   B：trans=N → k×n；trans=T → n×k。
  const int64_t m = layout_d.rows;
  const int64_t n = layout_d.cols;
  if (m <= 0 || n <= 0) {
    return false;
  }
  int64_t k = 0;
  if (trans_a == CUBLAS_OP_N) {
    if (layout_a.rows != m) {
      return false;
    }
    k = layout_a.cols;
  } else {
    if (layout_a.cols != m) {
      return false;
    }
    k = layout_a.rows;
  }
  if (k <= 0) {
    return false;
  }
  if (trans_b == CUBLAS_OP_N) {
    if (layout_b.rows != k || layout_b.cols != n) {
      return false;
    }
  } else {
    if (layout_b.rows != n || layout_b.cols != k) {
      return false;
    }
  }
  if (layout_c.rows != m || layout_c.cols != n) {
    return false;
  }

  // ── 尺寸上限 ─────────────────────────────────────────────────────────────
  //
  // 内核参数是 int32 → 超过 INT32_MAX 就转发放行（官方自己会报错）。
  constexpr int64_t kMaxDimension = 2147483647;
  if (m > kMaxDimension || n > kMaxDimension || k > kMaxDimension) {
    return false;
  }
  if (layout_a.ld > kMaxDimension || layout_b.ld > kMaxDimension ||
      layout_c.ld > kMaxDimension || layout_d.ld > kMaxDimension) {
    return false;
  }

  // ── 组装 ─────────────────────────────────────────────────────────────────
  problem->a = a_ptr;
  problem->b = b_ptr;
  problem->c = c_ptr;
  problem->d = d_ptr;
  problem->m = static_cast<int>(m);
  problem->n = static_cast<int>(n);
  problem->k = static_cast<int>(k);
  problem->lda = static_cast<int>(layout_a.ld);
  problem->ldb = static_cast<int>(layout_b.ld);
  problem->ldc = static_cast<int>(layout_c.ld);
  problem->ldd = static_cast<int>(layout_d.ld);
  problem->trans_a = (trans_a == CUBLAS_OP_T);
  problem->trans_b = (trans_b == CUBLAS_OP_T);
  problem->row_major_a = (layout_a.order == CUBLASLT_ORDER_ROW);
  problem->row_major_b = (layout_b.order == CUBLASLT_ORDER_ROW);
  problem->row_major_c = (layout_c.order == CUBLASLT_ORDER_ROW);
  problem->row_major_d = (layout_d.order == CUBLASLT_ORDER_ROW);
  problem->alpha = *static_cast<const float*>(alpha);
  problem->beta = *static_cast<const float*>(beta);
  return true;
}

// 驱动错误码 → cublasStatus_t（**固定**映射，不伪造成功）。
//
//   「环境类」错误（没有上下文 / 未初始化 / 设备没了）→ NOT_INITIALIZED(1)
//     —— 与官方对 NULL handle 的返回值同族，框架的恢复路径能对上；
//   其余（非法地址 / 启动失败 / 内存不足 / 模块加载失败 …）→ EXECUTION_FAILED(13)
//     —— 官方在 GEMM 执行失败时也落在这个档。
cublasStatus_t MapDriverErrorToCublasStatus(int driver_error) {
  switch (driver_error) {
    case CUDA_ERROR_INVALID_CONTEXT:
    case CUDA_ERROR_NOT_INITIALIZED:
    case CUDA_ERROR_DEINITIALIZED:
    case CUDA_ERROR_NO_DEVICE:
    case CUDA_ERROR_INVALID_DEVICE:
      return CUBLAS_STATUS_NOT_INITIALIZED;
    default:
      return CUBLAS_STATUS_EXECUTION_FAILED;
  }
}

}  // namespace

// 执行一次矩阵乘：D = alpha * op(A) * op(B) + beta * C。
//
// 分派顺序：
//   1. 准入判断（描述符 / 布局 / 指针 / 形状 / dtype）→ 不满足就**转发**；
//   2. 满足 → 调自研内核启动器；
//   3. 启动器返回 0 → SUCCESS；返回驱动错误 → 映射成真实的 cublasStatus_t；
//      返回「无当前上下文」→ 转发放行。
//
// ⚠️ 签名写在一行里（gen_forwarders.py 的自动扫描要认出它是「已实现的强定义」）。
extern "C" cublasStatus_t cublasLtMatmul(cublasLtHandle_t lightHandle, cublasLtMatmulDesc_t computeDesc, const void* alpha, const void* A, cublasLtMatrixLayout_t Adesc, const void* B, cublasLtMatrixLayout_t Bdesc, const void* beta, const void* C, cublasLtMatrixLayout_t Cdesc, void* D, cublasLtMatrixLayout_t Ddesc, const cublasLtMatmulAlgo_t* algo, void* workspace, size_t workspaceSizeInBytes, cudaStream_t stream) {
  opencuda::kernels::GemmProblem problem;
  if (TryBuildLocalProblem(lightHandle, computeDesc, alpha, A, Adesc, B, Bdesc,
                            beta, C, Cdesc, D, Ddesc, &problem)) {
    problem.stream = reinterpret_cast<void*>(stream);
    const int rc = opencuda::kernels::LaunchGemmFp32(problem);
    if (rc == 0) {
      // 本地路径要**手动打点**（转发层即探针，§6.2）。
      opencuda::forward::RecordCall("cublasLt", "cublasLtMatmul", /*forwarded=*/false);
      return CUBLAS_STATUS_SUCCESS;
    }
    if (rc != opencuda::kernels::kGemmNoContext) {
      // 驱动错误**绝不吞掉**：映射成真实的 cublasStatus_t，不伪造成功。
      opencuda::forward::RecordCall("cublasLt", "cublasLtMatmul", /*forwarded=*/false);
      return MapDriverErrorToCublasStatus(rc);
    }
    // 没有当前上下文 → 转发放行。
  }
  return OPENCUDA_FORWARD_LIBRARY("cublasLt", cublasLtMatmul, lightHandle, computeDesc, alpha, A, Adesc, B, Bdesc, beta, C, Cdesc, D, Ddesc, algo, workspace, workspaceSizeInBytes, stream);
}
