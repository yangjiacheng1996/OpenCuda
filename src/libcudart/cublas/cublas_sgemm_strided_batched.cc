// OpenCuda · cuBLAS · 经典 **批量** GEMM 入口（自研内核优先，不支持则原样转发）
//
// 任务：T-m2-classic-gemm-more · SA-0021
//
// ── 本文件负责的符号 ────────────────────────────────────────────────────────
//
//   cublasSgemmStridedBatched —— 经典 cuBLAS 的 strided-batched GEMM
//                                （fp32 · **列主序**）
//
// ── 与 cublasSgemm_v2（SA-0020）的关系 ─────────────────────────────────────
//
// 数学**完全一样**，只多了「批次」这一维：
//
//   第 i 批：C_i = alpha * op(A_i) * op(B_i) + beta * C_i
//            A_i = A + i * strideA
//            B_i = B + i * strideB
//            C_i = C + i * strideC
//
// ⚠️ **stride 的单位是「元素个数」，不是字节**（官方公开文档：
//    "strideA ... the stride between two consecutive matrices"；
//    公开头文件里类型是 long long int）。
//    差一个「× sizeof(float)」就会指到完全错误的地方（静默错误）。
//
// 实现方式：对批次循环，**每批调一次内核**（指针按 stride 偏移）。
// 我们的内核一次只算一个矩阵 → 批次维只能在外面循环。
//
// ── 为什么不需要新数学 ─────────────────────────────────────────────────────
//
// 复用的就是 SA-0020 已经落地的那颗自研内核（src/kernels/gemm_kernel.cu，
// Kahan 补偿累加）。本文件只做「准入判断 + 指针偏移 + 循环」。
//
// ── 归属哪个库 ──────────────────────────────────────────────────────────────
//
// 官方实测（nm -D，CUDA 13.0 的 libcublas.so.13）：
//
//   libcublas.so.13    导出 cublasSgemmStridedBatched
//   libcublasLt.so.13  【不】导出它
//
// → 库标识必须是 "cublas"（不是 "cublasLt"）：转发层按库标识找官方 soname。
//
// ── 列主序约定（与 cublasSgemm_v2 逐字一致）──────────────────────────────────
//
//   矩阵     存储形状（**列主序**）             ld 的下限
//   ───────  ──────────────────────────────────   ─────────
//   A        transa == N → m×k                   lda ≥ m
//            transa == T → k×m                   lda ≥ k
//   B        transb == N → k×n                   ldb ≥ k
//            transb == T → n×k                   ldb ≥ n
//   C        m×n                                ldc ≥ m
//
// 列主序的线性下标 = 行 + 列 * ld。
//
// ── handle 怎么用（**红线**：绝不解引用官方的结构体）──────────────────────
//
// 与 SA-0020 完全一致：只用**公开 getter**
//
//   当前 stream   ← cublasGetStream_v2
//   pointer mode  ← cublasGetPointerMode_v2
//
// pointer mode ≠ CUBLAS_POINTER_MODE_HOST → **转发放行**
// （那时 alpha / beta 指向设备内存，`*alpha` 会读到非法地址）。
//
// ── 准入条件（任一不满足 → **原样转发**给官方）─────────────────────────────
//
//  1. handle 非空
//  2. alpha / beta / A / B / C 全部非空
//  3. transa / transb ∈ {CUBLAS_OP_N, CUBLAS_OP_T}
//  4. m > 0 且 n > 0 且 k > 0
//  5. batchCount > 0
//  6. pointer mode == CUBLAS_POINTER_MODE_HOST
//  7. lda / ldb / ldc 够用（见上表）
//  8. 尺寸不超过 int32（内核参数是 int32）
//  9. strideA / strideB / strideC ≥ 0，且**最后一个批次**的偏移不溢出
//
// 「不满足就转发」而不是「自己报错」的理由见 ADR-003 §2.2：
// 官方的行为是**唯一真相**，框架按 cublasStatus_t 的**具体值**分支。
//
// ── 转发路径 ────────────────────────────────────────────────────────────────
//
// 参数与返回值**原样透传**（§5.3「不要伪造成功」）。
//
// ── 注释风格的一条硬约束（PM 已实测的坑）────────────────────────────────────
//
// tools/forward/gen_forwarders.py 用正则扫 src/libcudart/** 下的强定义，
// 以便跳过为这些符号生成弱符号兜底桩。该正则按「行首的完整定义形态」匹配，
// 因此**块注释里独占一行的签名会被误判**成已实现 → 该符号不再生成兜底桩
// → 产物里缺这个符号 → 框架链接期起不来。
//
// 所以本文件**只用 // 行注释**，并且不在注释里写出完整形态的签名。

#include <cublas_api.h>
#include <cuda.h>   // 只取 CUresult 枚举（不调用任何驱动函数）

#include <cstdint>

#include "forward/forward_dispatch.h"
#include "kernels/gemm_launcher.h"
#include "opencuda/opencuda_forward_template.h"

namespace {

// ── 官方的两个公开 getter（**不解引用**官方的不透明结构体 —— §7.2 红线）───
//
// 走转发层解析（绝对路径 dlopen 改名副本 + 归属自检 + 缓存），
// 与转发层自己的兜底桩落到同一份官方实现上。
using GetStreamFn = decltype(&::cublasGetStream_v2);
using GetPointerModeFn = decltype(&::cublasGetPointerMode_v2);

GetStreamFn ResolveGetStream() {
  return opencuda::forward::ResolveAs<GetStreamFn>("cublasGetStream_v2", "cublas");
}

GetPointerModeFn ResolveGetPointerMode() {
  return opencuda::forward::ResolveAs<GetPointerModeFn>("cublasGetPointerMode_v2", "cublas");
}

// 驱动错误码 → cublasStatus_t（**固定**映射，不伪造成功）。
//
// 与 src/libcudart/cublas/cublas_sgemm_v2.cc 的同名映射**逐条一致**
// （ADR-003 §2.4）：
//   「环境类」错误（没有上下文 / 未初始化 / 设备没了）→ NOT_INITIALIZED(1)
//   其余（非法地址 / 启动失败 / 内存不足 / 模块加载失败 …）→ EXECUTION_FAILED(13)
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

// 第 i 批相对基址的偏移（**元素个数**）。
//
// ⚠️ stride 是 long long、i 是 int → i * stride **必须在 64 位里算**。
//    在 int 里算会溢出 → 指针落到完全错误的地方（静默错误）。
//
// ⚠️ **负 stride 不自己实现**：官方是否支持、以及负 stride 下的指针算术
//    语义都没有公开文档依据 → 转发放行，让官方自己处理（§7.1 的「不猜」）。
//
// 返回 false → 偏移算不出来（负 stride / 乘法溢出 / 字节偏移放不下）
//             → 调用方转发放行。
bool ComputeBatchOffset(int batch_index, long long stride, int64_t* out_elements) {
  if (stride < 0) {
    return false;
  }
  if (stride == 0) {
    // 多批共享同一块矩阵 —— 我们的循环天然支持（偏移恒为 0）。
    *out_elements = 0;
    return true;
  }
  const int64_t step = static_cast<int64_t>(stride);
  const int64_t index = static_cast<int64_t>(batch_index);
  if (index > 0 && step > (INT64_MAX / index)) {
    return false;   // 乘法溢出
  }
  const int64_t elements = index * step;
  // 字节偏移 = elements * sizeof(float) → 字节偏移也必须放得下。
  if (elements > (INT64_MAX / static_cast<int64_t>(sizeof(float)))) {
    return false;
  }
  *out_elements = elements;
  return true;
}

// 一个批次描述：维度 / ld / 转置 / alpha / beta（指针基址不含批次偏移）。
struct BatchShape {
  int m = 0;
  int n = 0;
  int k = 0;
  int lda = 0;
  int ldb = 0;
  int ldc = 0;
  bool trans_a = false;
  bool trans_b = false;
  float alpha = 1.0f;
  float beta = 0.0f;
};

// 准入判断 + 组装「第 0 批」的 GEMM 描述。
//
// 返回 false → **转发放行**（官方自己处理那些输入）。
bool TryBuildLocalBatchProblem(cublasHandle_t handle, cublasOperation_t transa,
                               cublasOperation_t transb, int m, int n, int k,
                               const float* alpha, const float* a_ptr, int lda,
                               long long stride_a, const float* b_ptr, int ldb,
                               long long stride_b, const float* beta, float* c_ptr,
                               int ldc, long long stride_c, int batch_count,
                               BatchShape* shape) {
  // ① handle 非空：官方对 NULL handle 返回 NOT_INITIALIZED 且不崩 → 交给官方。
  if (handle == nullptr) {
    return false;
  }
  // ② 指针非空：官方自己面对那些输入（可能报错，也可能段错误）。
  if (alpha == nullptr || beta == nullptr || a_ptr == nullptr || b_ptr == nullptr ||
      c_ptr == nullptr) {
    return false;
  }
  // ③ 转置方式：只支持 N 与 T（CUBLAS_OP_C / CUBLAS_OP_CONJG 官方语义不同）。
  if (transa != CUBLAS_OP_N && transa != CUBLAS_OP_T) {
    return false;
  }
  if (transb != CUBLAS_OP_N && transb != CUBLAS_OP_T) {
    return false;
  }
  // ④ 维度必须为正（零维度的语义由官方定义 → 转发）。
  if (m <= 0 || n <= 0 || k <= 0) {
    return false;
  }
  // ⑤ 批次必须为正（batchCount == 0 的语义由官方定义 → 转发）。
  if (batch_count <= 0) {
    return false;
  }

  // ⑥ pointer mode 必须是 HOST（否则 alpha / beta 指向设备内存，不能解引用）。
  GetPointerModeFn get_pointer_mode = ResolveGetPointerMode();
  if (get_pointer_mode == nullptr) {
    return false;
  }
  cublasPointerMode_t pointer_mode = CUBLAS_POINTER_MODE_DEVICE;
  if (get_pointer_mode(handle, &pointer_mode) != CUBLAS_STATUS_SUCCESS) {
    return false;
  }
  if (pointer_mode != CUBLAS_POINTER_MODE_HOST) {
    return false;
  }

  // ⑦ leading dimension 是否够用（**存储矩阵**的行数，经典 API 是列主序）。
  const int a_rows = (transa == CUBLAS_OP_N) ? m : k;
  const int b_rows = (transb == CUBLAS_OP_N) ? k : n;
  if (lda < a_rows || ldb < b_rows || ldc < m) {
    return false;
  }

  // ⑧ 尺寸上限：内核参数是 int32。
  //
  // ⚠️ 本 API 的尺寸参数本身就是 int（官方签名如此）→ 值域天然落在 int32 内。
  //    这里仍显式查一遍（用 int64 中转，避免 -Wtype-limits 把「恒假」当告警），
  //    目的是把「内核参数是 int32」这条前提**钉在代码里**。
  constexpr int64_t kMaxDimension = 2147483647;
  const int64_t m64 = static_cast<int64_t>(m);
  const int64_t n64 = static_cast<int64_t>(n);
  const int64_t k64 = static_cast<int64_t>(k);
  const int64_t lda64 = static_cast<int64_t>(lda);
  const int64_t ldb64 = static_cast<int64_t>(ldb);
  const int64_t ldc64 = static_cast<int64_t>(ldc);
  if (m64 > kMaxDimension || n64 > kMaxDimension || k64 > kMaxDimension ||
      lda64 > kMaxDimension || ldb64 > kMaxDimension || ldc64 > kMaxDimension) {
    return false;
  }

  // ⑨ stride 合法性 + **最后一个批次**的偏移不能溢出。
  //
  // 只查最后一批就够：偏移随批次下标单调递增（stride ≥ 0）。
  int64_t offset_a = 0;
  int64_t offset_b = 0;
  int64_t offset_c = 0;
  const int last_batch = batch_count - 1;
  if (!ComputeBatchOffset(last_batch, stride_a, &offset_a) ||
      !ComputeBatchOffset(last_batch, stride_b, &offset_b) ||
      !ComputeBatchOffset(last_batch, stride_c, &offset_c)) {
    return false;
  }

  // ── 组装（列主序：row_major_* 全部为 false）───────────────────────────────
  shape->m = m;
  shape->n = n;
  shape->k = k;
  shape->lda = lda;
  shape->ldb = ldb;
  shape->ldc = ldc;
  shape->trans_a = (transa == CUBLAS_OP_T);
  shape->trans_b = (transb == CUBLAS_OP_T);
  shape->alpha = *alpha;
  shape->beta = *beta;
  return true;
}

// 跑完整个批次循环。
//
// 返回值：
//   0                    → 全部批次都入队成功；
//   kGemmNoContext       → 没有当前上下文（**尚未执行任何一批**）→ 上层转发放行；
//   其他非 0             → CUresult（驱动错误码），原样透传给上层。
//
// ⚠️ **为什么「没有上下文」只能在第 0 批出现**：上下文是**进程级**的状态，
//    第 0 批能启动就说明上下文在；之后的批次不可能再没有上下文。
//    → 第 0 批返回「没有上下文」时我们**一个批次都还没算** → 转发放行是安全的
//      （不会出现「本地算了一半又转发」→ 结果被算两遍）。
int RunLocalBatches(const BatchShape& shape, const float* a_base, long long stride_a,
                    const float* b_base, long long stride_b, float* c_base,
                    long long stride_c, int batch_count, void* stream) {
  for (int i = 0; i < batch_count; ++i) {
    int64_t offset_a = 0;
    int64_t offset_b = 0;
    int64_t offset_c = 0;
    // 准入阶段已经验过「不会失败」，这里重新算一遍只是因为要拿到具体偏移。
    ComputeBatchOffset(i, stride_a, &offset_a);
    ComputeBatchOffset(i, stride_b, &offset_b);
    ComputeBatchOffset(i, stride_c, &offset_c);

    const float* a_i = a_base + offset_a;
    const float* b_i = b_base + offset_b;
    float* c_i = c_base + offset_c;

    opencuda::kernels::GemmProblem problem;
    problem.a = a_i;
    problem.b = b_i;
    problem.c = c_i;
    problem.d = c_i;   // 经典 API 是 **in-place**（C 既是输入也是输出）
    problem.m = shape.m;
    problem.n = shape.n;
    problem.k = shape.k;
    problem.lda = shape.lda;
    problem.ldb = shape.ldb;
    problem.ldc = shape.ldc;
    problem.ldd = shape.ldc;   // C 与 D 同指针 → ldd 必须与 ldc 相同
    problem.trans_a = shape.trans_a;
    problem.trans_b = shape.trans_b;
    problem.row_major_a = false;
    problem.row_major_b = false;
    problem.row_major_c = false;
    problem.row_major_d = false;
    problem.alpha = shape.alpha;
    problem.beta = shape.beta;
    problem.stream = stream;

    const int rc = opencuda::kernels::LaunchGemmFp32(problem);
    if (rc == 0) {
      continue;
    }
    return rc;
  }
  return 0;
}

}  // namespace

// 执行一批经典的 strided-batched GEMM：每批独立算 C_i = alpha*op(A_i)*op(B_i) + beta*C_i。
//
// 分派顺序：
//   1. 准入判断（handle / 指针 / 转置 / 维度 / 批次 / pointer mode / ld / stride）→ 不满足就**转发**；
//   2. 满足 → 对批次循环调自研内核启动器（stream 取自官方的公开 getter）；
//   3. 启动器返回 0 → SUCCESS；返回驱动错误 → 映射成真实的 cublasStatus_t；
//      返回「无当前上下文」→ 转发放行。
//
// ⚠️ 签名写在一行里（gen_forwarders.py 的自动扫描要认出它是「已实现的强定义」）。
extern "C" cublasStatus_t cublasSgemmStridedBatched(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const float* alpha, const float* A, int lda, long long strideA, const float* B, int ldb, long long strideB, const float* beta, float* C, int ldc, long long strideC, int batchCount) {
  BatchShape shape;
  if (TryBuildLocalBatchProblem(handle, transa, transb, m, n, k, alpha, A, lda, strideA,
                                B, ldb, strideB, beta, C, ldc, strideC, batchCount,
                                &shape)) {
    // 当前 stream：走**公开 getter**，不解引用 handle（§7.2 红线）。
    // 读不到 → 不走本地路径（转发放行）。
    GetStreamFn get_stream = ResolveGetStream();
    if (get_stream != nullptr) {
      cudaStream_t stream = nullptr;
      if (get_stream(handle, &stream) == CUBLAS_STATUS_SUCCESS) {
        const int rc = RunLocalBatches(shape, A, strideA, B, strideB, C, strideC,
                                        batchCount, reinterpret_cast<void*>(stream));
        if (rc == 0) {
          // 本地路径要**手动打点**（转发层即探针，§6.2）。
          opencuda::forward::RecordCall("cublas", "cublasSgemmStridedBatched", /*forwarded=*/false);
          return CUBLAS_STATUS_SUCCESS;
        }
        if (rc != opencuda::kernels::kGemmNoContext) {
          // 驱动错误**绝不吞掉**：映射成真实的 cublasStatus_t，不伪造成功。
          opencuda::forward::RecordCall("cublas", "cublasSgemmStridedBatched", /*forwarded=*/false);
          return MapDriverErrorToCublasStatus(rc);
        }
        // 没有当前上下文（且一个批次都还没算）→ 转发放行。
      }
    }
  }
  return OPENCUDA_FORWARD_LIBRARY("cublas", cublasSgemmStridedBatched, handle, transa, transb, m, n, k, alpha, A, lda, strideA, B, ldb, strideB, beta, C, ldc, strideC, batchCount);
}
