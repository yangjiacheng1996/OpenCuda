// OpenCuda · cuBLASLt · cublasLtMatrixTransform 的布局转换（自研内核优先，
// 不支持则原样转发）
//
// 任务：T-cublaslt-matrixtransform · SA-0153（Phase-3 全库爬坡队列最后一项）
//
// ── 本文件负责的符号 ────────────────────────────────────────────────────────
//
//   cublasLtMatrixTransform —— 「Matrix layout conversion helper」：
//   C = alpha·op(A) + beta·op(B)（改内存序 / 缩放平移；头文件公开文档，
//   cublasLt.h L1029-L1041）。full_surface：obs=1 calls=0（TF/JAX 加载期
//   观测）；爬坡价值 = ADR-006 终局（全部导出函数自研）+ 队列清空。
//
// ── 归属哪个库 ──────────────────────────────────────────────────────────────
//
// 官方实测（nm -D）：libcublasLt.so.13 导出 cublasLtMatrixTransform；
// libcublas.so.13 **不**导出 → 库标识 "cublasLt"（与 cublasLtMatmul 同款，
// 用错标识会被转发层的归属自检拒绝 —— 那里的注释有完整论证）。
//
// ── hybrid 准入（SA-0153 探针钉死；~/sa0153/probe_out/ 全量）────────────────
//
// desc 可读性（hybrid 的前提）：transformDesc / 三个布局都是官方分配，
// 但**官方 getter 导出**（cublasLtMatrixTransformDescGetAttribute /
// cublasLtMatrixLayoutGetAttribute）→ 经转发层（改名副本 dlopen + 归属自检）
// 读字段，**不解引用官方的不透明结构体**（§7.2 红线）。探针钉死：
//   * getter **不依赖上下文**（desc.log 阶段 1：无上下文 rc=0 全可读）；
//   * transform 调用**之后**复读仍 rc=0（阶段 3 —— 无状态依赖门控，坑⑦
//     的「目标使用形态验证」通过）；
//   * 字节宽度：transformDesc 四属性 int32；布局 TYPE/ORDER/BATCH_COUNT/
//     BATCH_MODE 4 字节、ROWS/COLS int64（官方按 uint64 写，宽度同）、
//     LD/PLANE_OFFSET int64（desc.log 的 written 字段逐一核对）。
//
// 语义（sem.log：transA × transB × orderA × orderB × orderC × pad = 64 组合
// **全 rc=0 且与 CPU 参照 bitwise 全等**）：逻辑形状 = Cdesc 的 rows×cols；
// op(A)/op(B) 必须同形；存储下标 = ROW ? 行*ld+列 : 列*ld+行；转置对调分量。
//
// NaN「不读」语义（tol.log N1–N4 钉死）：alpha==0 不读 A；beta==0 不读 B；
// 双零 → 写 0.0；C 永不读。内核照做（lt_transform_kernel.cu）。
//
// 本地路径的准入条件（全部满足才走本地路径；**逐条有探针证据**）：
//
//   * handle / transformDesc / Adesc / Bdesc / Cdesc / alpha / beta / A / B / C
//     全部非空 —— 官方对 NULL transformDesc/Adesc/Bdesc/alpha/beta **段错误**、
//     对 NULL A/B 回 0 但设备侧异步故障中毒上下文、对 NULL handle 回 1、
//     对 NULL Cdesc/C 回 7（e_* 探针逐形态实测）→ 空指针族**一律转发**；
//   * A != B（官方回 7，ab_same 实测）；C 不与 A/B 别名（官方同映射回 0 /
//     异映射回 15 —— e_inplace_ca/e_inplace_diff；我们不校验映射等价 → 转发）；
//   * transformDesc：SCALE_TYPE == CUDA_R_32F；POINTER_MODE == HOST；
//     TRANSA/TRANSB ∈ {CUBLAS_OP_N, CUBLAS_OP_T}（OP_C → 官方 7；
//     OP_CONJG(3) → 官方 0 但 v1 不收；POINTER_MODE 2/3/4 官方回 0 语义未钉死）；
//   * 布局 A/B/C：TYPE == CUDA_R_32F（官方另支持 16F/16BF/64F —— dtype.log，
//     v1 只收 fp32）；ORDER ∈ {COL, ROW}（COL32 → 官方 15）；
//     BATCH_COUNT == 1（strided batch 官方支持且精确 —— batch.log，v1 不收）；
//     BATCH_MODE == STRIDED（POINTER_ARRAY 未探针）；PLANE_OFFSET == 0
//     （planar-complex 面：头文件 L1164 自曝 batch stride bug + 本探针实测
//     回 15（bug.log）→ 转发，bug 面天然隔离）；
//     LD ≥ 存储矩阵的行数（COL）/列数（ROW）且 ≥ 0（官方对 ld 不足回 0 但
//     GIGO —— e_ld_small → 保守转发）；
//   * 形状：op(A) == op(B) == C 的 rows×cols（不一致官方回 7 —— shape.log）；
//     rows/cols ≥ 1（rows=0 → 官方 7；cols=0 → 官方 0 no-op —— 形态不一致）；
//   * rows / cols / LD ≤ INT32_MAX（内核参数是 int）。
//
// 容差：vs 官方 + vs CPU 参照双独立互证（单测）；官方自身 vs double 参照
// maxAbs ≤ 2.9e-6 @ 值域 ~10（tol.log）→ fp32 档（rtol 1e-5 / atol 1e-4）
// 余量巨大。精确可表示配置（整数值 + 1.5/0.25 类系数）→ 三方 bitwise 全等。
//
// ── 转发路径 ────────────────────────────────────────────────────────────────
//
// 参数与返回值**原样透传**（§5.3「不要伪造成功」）。**不加参数校验**：
// 官方在 NULL transformDesc/Adesc/Bdesc/alpha/beta 时会**段错误**（实测），
// 所以绝不能解引用它们 —— 空指针族一律「转发放行」，让官方自己面对。
//
// ── 注释风格的一条硬约束（PM 已实测的坑）────────────────────────────────────
//
// tools/forward/gen_forwarders.py 用正则扫 src/libcudart/** 下的强定义，
// 按「行首的完整定义形态」匹配。块注释里独占一行的签名会被误判 → 本文件
// **只用 // 行注释**，并且不在注释里写出完整形态的签名（签名只在定义处
// 出现一次，写在一行里）。

#include <cublasLt.h>
#include <cuda.h>  // 只取 CUresult 枚举（不调用任何驱动函数）

#include <cstdint>
#include <mutex>
#include <string>

#include "forward/forward_dispatch.h"
#include "kernels/lt_transform_launcher.h"
#include "libcudart/cublaslt/cublaslt_matrix_transform_stats.h"
#include "opencuda/opencuda_forward_template.h"

namespace {

// ── 准入拒绝的 per-reason 计数（SA-0153 · 纯观测，零行为变化）────────────────
//
// 形态与 cublaslt_matmul_execute.cc 的 AdmitStats 一致（堆上单例 + 互斥量；
// 摘要每次计数后重建）。**为什么不是同一个结构**：那个在匿名命名空间里、
// 本批白名单不可改 → transform 家族自建（cudnn_rnn_stats 判例），
// 钩子名 opencuda_cublaslt_transform_*（见文件尾）。
struct TransformStats {
  std::mutex mutex;
  unsigned long long reject[opencuda::cublaslt::kTransformRejectReasonCount] = {};
  unsigned long long local = 0;    // 准入通过、进入本地启动路径的次数
  unsigned long long forward = 0;  // 转发给官方的次数（拒绝 → 转发 一一对应）
  std::string summary;             // 「name=count;...;local=N;forward=N」
};

TransformStats& TransformStatsRef() {
  static TransformStats* stats = new TransformStats();
  return *stats;
}

// 重建摘要（调用方必须持锁）。
void RebuildTransformSummaryLocked(TransformStats* stats) {
  std::string out;
  for (int reason = 0; reason < opencuda::cublaslt::kTransformRejectReasonCount;
       ++reason) {
    if (reason > 0) {
      out += ';';
    }
    out += opencuda::cublaslt::TransformRejectReasonName(reason);
    out += '=';
    out += std::to_string(stats->reject[reason]);
  }
  out += ";local=";
  out += std::to_string(stats->local);
  out += ";forward=";
  out += std::to_string(stats->forward);
  stats->summary = std::move(out);
}

// 记一次准入拒绝（reason 越界则丢弃 —— 防御）。任何异常都不许影响行为。
void NoteTransformReject(int reason) {
  if (reason < 0 || reason >= opencuda::cublaslt::kTransformRejectReasonCount) {
    return;
  }
  try {
    TransformStats& stats = TransformStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.reject[reason];
    RebuildTransformSummaryLocked(&stats);
  } catch (...) {
  }
}

// 记一次准入通过 / 一次转发（纯观测；异常不许影响行为）。
void NoteTransformLocal() {
  try {
    TransformStats& stats = TransformStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.local;
    RebuildTransformSummaryLocked(&stats);
  } catch (...) {
  }
}

void NoteTransformForward() {
  try {
    TransformStats& stats = TransformStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.forward;
    RebuildTransformSummaryLocked(&stats);
  } catch (...) {
  }
}

// ── 官方的公开 getter（**不解引用**官方的不透明结构体 —— §7.2 红线）────────
//
// 走转发层解析（绝对路径 dlopen 改名副本 + 归属自检 + 缓存）。
using TransformDescGetAttributeFn =
    decltype(&::cublasLtMatrixTransformDescGetAttribute);
using MatrixLayoutGetAttributeFn = decltype(&::cublasLtMatrixLayoutGetAttribute);

TransformDescGetAttributeFn ResolveTransformDescGetter() {
  return opencuda::forward::ResolveAs<TransformDescGetAttributeFn>(
      "cublasLtMatrixTransformDescGetAttribute", "cublasLt");
}

MatrixLayoutGetAttributeFn ResolveLayoutGetter() {
  return opencuda::forward::ResolveAs<MatrixLayoutGetAttributeFn>(
      "cublasLtMatrixLayoutGetAttribute", "cublasLt");
}

// 读一个 32 位的 transformDesc 属性。成功返回 true。
bool ReadTransformDescInt32(cublasLtMatrixTransformDesc_t desc,
                            cublasLtMatrixTransformDescAttributes_t attr, int32_t* out) {
  TransformDescGetAttributeFn getter = ResolveTransformDescGetter();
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
  MatrixLayoutGetAttributeFn getter = ResolveLayoutGetter();
  if (getter == nullptr) {
    return false;
  }
  size_t written = 0;
  if (getter(layout, attr, out, sizeof(*out), &written) != CUBLAS_STATUS_SUCCESS) {
    return false;
  }
  return written == sizeof(*out);
}

// 读一个 64 位的布局属性（ROWS/COLS 官方按 uint64 写、LD/PLANE_OFFSET 按
// int64 写 —— 宽度都是 8 字节，desc.log 的 written 字段逐一核对过）。
bool ReadLayoutInt64(cublasLtMatrixLayout_t layout,
                     cublasLtMatrixLayoutAttribute_t attr, int64_t* out) {
  MatrixLayoutGetAttributeFn getter = ResolveLayoutGetter();
  if (getter == nullptr) {
    return false;
  }
  size_t written = 0;
  if (getter(layout, attr, out, sizeof(*out), &written) != CUBLAS_STATUS_SUCCESS) {
    return false;
  }
  return written == sizeof(*out);
}

// 一个矩阵布局的公开属性（transform 准入要读的字段全集）。
struct TransformLayoutInfo {
  int32_t type = 0;
  int32_t order = 0;
  int64_t rows = 0;
  int64_t cols = 0;
  int64_t ld = 0;
  int32_t batch_count = 0;
  int32_t batch_mode = 0;
  int64_t plane_offset = 0;
};

// 读齐一个布局的全部准入字段。任一项读不到 → 返回 false（→ 转发放行）。
bool ReadTransformLayout(cublasLtMatrixLayout_t layout, TransformLayoutInfo* out) {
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
  if (!ReadLayoutInt32(layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &out->batch_count)) {
    return false;
  }
  if (!ReadLayoutInt32(layout, CUBLASLT_MATRIX_LAYOUT_BATCH_MODE, &out->batch_mode)) {
    return false;
  }
  if (!ReadLayoutInt64(layout, CUBLASLT_MATRIX_LAYOUT_PLANE_OFFSET, &out->plane_offset)) {
    return false;
  }
  out->rows = static_cast<int64_t>(rows);
  out->cols = static_cast<int64_t>(cols);
  return true;
}

// leading dimension 是否够用（存储矩阵的；与 cublaslt_matmul_execute.cc 的
// LeadingDimensionIsValid 同构）。
bool LeadingDimensionIsValid(const TransformLayoutInfo& layout) {
  if (layout.ld < 0) {
    return false;
  }
  if (layout.order == CUBLASLT_ORDER_ROW) {
    return layout.ld >= layout.cols;
  }
  return layout.ld >= layout.rows;
}

// 准入判断 + 组装本地转换描述。
//
// 返回 false → **转发放行**（官方自己处理那些输入）。
// reject：首个拒绝原因的出参（纯观测；每个 return false 都先写对应原因，
// 与判定短路语义一致：一次调用最多一个原因）。
bool TryBuildLocalTransform(cublasLtHandle_t lightHandle,
                            cublasLtMatrixTransformDesc_t transformDesc,
                            const void* alpha, const void* a_ptr,
                            cublasLtMatrixLayout_t a_desc, const void* beta,
                            const void* b_ptr, cublasLtMatrixLayout_t b_desc, void* c_ptr,
                            cublasLtMatrixLayout_t c_desc,
                            opencuda::kernels::LtTransformProblem* local,
                            int* reject) {
  auto reject_with = [reject](int reason) {
    if (reject != nullptr) {
      *reject = reason;
    }
    return false;
  };

  // 官方对 NULL handle 返回 NOT_INITIALIZED(1) 且不崩 → 交给官方。
  if (lightHandle == nullptr) {
    return reject_with(opencuda::cublaslt::kTransformRejectNullHandle);
  }
  // 官方在 NULL transformDesc/Adesc/Bdesc 时**段错误**、NULL Cdesc 回 7
  //（e_* 探针实测）→ 绝不能解引用 → 交给官方。
  if (transformDesc == nullptr || a_desc == nullptr || b_desc == nullptr ||
      c_desc == nullptr) {
    return reject_with(opencuda::cublaslt::kTransformRejectNullDesc);
  }
  // alpha/beta：NULL → 官方段错误（HOST 态实测）；A/B：NULL → 官方回 0 但
  // 设备侧异步故障中毒上下文（e_null_a/e_null_b）；C：NULL → 官方回 7。
  // 全部交给官方。
  if (alpha == nullptr || beta == nullptr || a_ptr == nullptr || b_ptr == nullptr ||
      c_ptr == nullptr) {
    return reject_with(opencuda::cublaslt::kTransformRejectNullPointer);
  }
  // A == B：官方回 INVALID_VALUE(7)（ab_same 实测）→ 转发保持行为一致。
  if (a_ptr == b_ptr) {
    return reject_with(opencuda::cublaslt::kTransformRejectAliasedInput);
  }
  // C 与 A/B 别名：官方同映射回 0（e_inplace_ca）/ 异映射回 15
  //（e_inplace_diff）—— 我们不校验映射等价 → 一律转发。
  if (c_ptr == a_ptr || c_ptr == b_ptr) {
    return reject_with(opencuda::cublaslt::kTransformRejectAliasedOutput);
  }

  // ── transformDesc 属性（读不到 → 不猜 → 转发，§11.4）─────────────────────
  int32_t scale_type = 0;
  int32_t pointer_mode = 0;
  int32_t trans_a = 0;
  int32_t trans_b = 0;
  if (!ReadTransformDescInt32(transformDesc, CUBLASLT_MATRIX_TRANSFORM_DESC_SCALE_TYPE,
                              &scale_type)) {
    return reject_with(opencuda::cublaslt::kTransformRejectDescReadFailed);
  }
  if (!ReadTransformDescInt32(transformDesc, CUBLASLT_MATRIX_TRANSFORM_DESC_POINTER_MODE,
                              &pointer_mode)) {
    return reject_with(opencuda::cublaslt::kTransformRejectDescReadFailed);
  }
  if (!ReadTransformDescInt32(transformDesc, CUBLASLT_MATRIX_TRANSFORM_DESC_TRANSA,
                              &trans_a)) {
    return reject_with(opencuda::cublaslt::kTransformRejectDescReadFailed);
  }
  if (!ReadTransformDescInt32(transformDesc, CUBLASLT_MATRIX_TRANSFORM_DESC_TRANSB,
                              &trans_b)) {
    return reject_with(opencuda::cublaslt::kTransformRejectDescReadFailed);
  }

  if (scale_type != CUDA_R_32F) {
    return reject_with(opencuda::cublaslt::kTransformRejectScaleType);
  }
  if (pointer_mode != CUBLASLT_POINTER_MODE_HOST) {
    return reject_with(opencuda::cublaslt::kTransformRejectPointerMode);
  }
  if (trans_a != CUBLAS_OP_N && trans_a != CUBLAS_OP_T) {
    return reject_with(opencuda::cublaslt::kTransformRejectTransA);
  }
  if (trans_b != CUBLAS_OP_N && trans_b != CUBLAS_OP_T) {
    return reject_with(opencuda::cublaslt::kTransformRejectTransB);
  }

  // ── 布局属性（A / B / C 三个）─────────────────────────────────────────────
  TransformLayoutInfo layout_a;
  TransformLayoutInfo layout_b;
  TransformLayoutInfo layout_c;
  if (!ReadTransformLayout(a_desc, &layout_a) || !ReadTransformLayout(b_desc, &layout_b) ||
      !ReadTransformLayout(c_desc, &layout_c)) {
    return reject_with(opencuda::cublaslt::kTransformRejectLayoutReadFailed);
  }
  const TransformLayoutInfo* layouts[3] = {&layout_a, &layout_b, &layout_c};
  for (const TransformLayoutInfo* layout : layouts) {
    if (layout->type != CUDA_R_32F) {
      return reject_with(opencuda::cublaslt::kTransformRejectLayoutType);
    }
    if (layout->order != CUBLASLT_ORDER_COL && layout->order != CUBLASLT_ORDER_ROW) {
      return reject_with(opencuda::cublaslt::kTransformRejectLayoutOrder);
    }
    if (layout->batch_count != 1) {
      return reject_with(opencuda::cublaslt::kTransformRejectBatchCount);
    }
    if (layout->batch_mode != CUBLASLT_BATCH_MODE_STRIDED) {
      return reject_with(opencuda::cublaslt::kTransformRejectBatchMode);
    }
    if (layout->plane_offset != 0) {
      return reject_with(opencuda::cublaslt::kTransformRejectPlaneOffset);
    }
    if (!LeadingDimensionIsValid(*layout)) {
      return reject_with(opencuda::cublaslt::kTransformRejectLeadingDim);
    }
  }

  // ── 形状 ─────────────────────────────────────────────────────────────────
  //
  // 逻辑形状 = Cdesc 的 rows×cols（sem.log 64 组合钉死）；op(A)/op(B) 必须
  // 同形：trans=N → 存储即 rows×cols；trans=T → 存储是 cols×rows。
  const int64_t rows = layout_c.rows;
  const int64_t cols = layout_c.cols;
  if (rows <= 0 || cols <= 0) {
    // rows=0 → 官方 7；cols=0 → 官方 0 no-op（shape.log）—— 形态不一致，转发。
    return reject_with(opencuda::cublaslt::kTransformRejectShape);
  }
  if (trans_a == CUBLAS_OP_N) {
    if (layout_a.rows != rows || layout_a.cols != cols) {
      return reject_with(opencuda::cublaslt::kTransformRejectShape);
    }
  } else {
    if (layout_a.cols != rows || layout_a.rows != cols) {
      return reject_with(opencuda::cublaslt::kTransformRejectShape);
    }
  }
  if (trans_b == CUBLAS_OP_N) {
    if (layout_b.rows != rows || layout_b.cols != cols) {
      return reject_with(opencuda::cublaslt::kTransformRejectShape);
    }
  } else {
    if (layout_b.cols != rows || layout_b.rows != cols) {
      return reject_with(opencuda::cublaslt::kTransformRejectShape);
    }
  }

  // ── 尺寸上限（内核的 rows/cols 参数是 int；LD 一并钉在 int32 内 ——
  //    头文件：「Usually only values that can be expressed as int32_t」）────
  constexpr int64_t kMaxDimension = 2147483647;
  if (rows > kMaxDimension || cols > kMaxDimension || layout_a.rows > kMaxDimension ||
      layout_a.cols > kMaxDimension || layout_b.rows > kMaxDimension ||
      layout_b.cols > kMaxDimension || layout_a.ld > kMaxDimension ||
      layout_b.ld > kMaxDimension || layout_c.ld > kMaxDimension) {
    return reject_with(opencuda::cublaslt::kTransformRejectDimTooLarge);
  }

  // ── 组装（POINTER_MODE==HOST 已由上面保证 → 主机侧解引用安全）────────────
  local->a = a_ptr;
  local->b = b_ptr;
  local->c = c_ptr;
  local->rows = static_cast<int>(rows);
  local->cols = static_cast<int>(cols);
  local->lda = layout_a.ld;
  local->ldb = layout_b.ld;
  local->ldc = layout_c.ld;
  local->trans_a = (trans_a == CUBLAS_OP_T);
  local->trans_b = (trans_b == CUBLAS_OP_T);
  local->row_major_a = (layout_a.order == CUBLASLT_ORDER_ROW);
  local->row_major_b = (layout_b.order == CUBLASLT_ORDER_ROW);
  local->row_major_c = (layout_c.order == CUBLASLT_ORDER_ROW);
  local->alpha = *static_cast<const float*>(alpha);
  local->beta = *static_cast<const float*>(beta);
  return true;
}

// 驱动错误码 → cublasStatus_t（**固定**映射，不伪造成功；与
// cublaslt_matmul_execute.cc 的同款函数一致 —— 那个在匿名命名空间里，
// 本批白名单不可改 → 这里自带一份）。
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

// ── 对外观测钩子（SA-0153 · opencuda_ 前缀 → 被 libcublasLt 版本脚本放行；
//    零行为变化）──────────────────────────────────────────────────────────────
//
// 契约与 opencuda_cublaslt_admit_* 一致：**只读计数，绝不影响准入判定、
// 转发行为与返回值**；计数是进程内累计值。
// 用途：路径判据（SA-0151 坑①：bitwise 一致先疑同一路径，钩子计数才是
// 判据）—— local/forward/reject 三个 Δ 把「走的哪条路」从猜测变成数据。

// 某个准入拒绝原因的累计次数。reason 取 cublaslt_matrix_transform_stats.h
// 的枚举值；越界（负数或 >= kTransformRejectReasonCount）返回 0。
extern "C" unsigned long long opencuda_cublaslt_transform_reject_count(int reason) {
  if (reason < 0 || reason >= opencuda::cublaslt::kTransformRejectReasonCount) {
    return 0;
  }
  TransformStats& stats = TransformStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.reject[reason];
}

// 准入**通过**（进入本地启动路径）的累计次数。
extern "C" unsigned long long opencuda_cublaslt_transform_local_count(void) {
  TransformStats& stats = TransformStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.local;
}

// 转发给官方的累计次数（与拒绝一一对应 + launch_no_context 分支）。
extern "C" unsigned long long opencuda_cublaslt_transform_forward_count(void) {
  TransformStats& stats = TransformStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.forward;
}

// 一行摘要（「name=count;...;local=N;forward=N」）。返回内部缓冲的指针：
// 调用方**不得**保存，也**不得**跨线程使用（与 admit 摘要同契约）。
extern "C" const char* opencuda_cublaslt_transform_reject_summary(void) {
  TransformStats& stats = TransformStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.summary.c_str();
}

// 清空全部计数与摘要（单测/差分每个用例开始前调用，保证互不干扰）。
extern "C" void opencuda_cublaslt_transform_reset_stats(void) {
  TransformStats& stats = TransformStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  for (int reason = 0; reason < opencuda::cublaslt::kTransformRejectReasonCount;
       ++reason) {
    stats.reject[reason] = 0;
  }
  stats.local = 0;
  stats.forward = 0;
  stats.summary.clear();
}

// 执行一次布局转换：C = alpha * op(A) + beta * op(B)。
//
// 分派顺序：
//   1. 准入判断（空指针/别名 → 描述符 → 布局 → 形状 → 尺寸）→ 不满足就转发；
//   2. 满足 → LaunchLtTransformFp32（fp32 布局转换核）；
//   3. 启动器返回 0 → SUCCESS；驱动错误 → 映射成真实的 cublasStatus_t；
//      「无当前上下文」→ 转发放行。
//
// ⚠️ 签名写在一行里（gen_forwarders.py 的自动扫描要认出它是「已实现的强定义」）。
extern "C" cublasStatus_t cublasLtMatrixTransform(cublasLtHandle_t lightHandle, cublasLtMatrixTransformDesc_t transformDesc, const void* alpha, const void* A, cublasLtMatrixLayout_t Adesc, const void* beta, const void* B, cublasLtMatrixLayout_t Bdesc, void* C, cublasLtMatrixLayout_t Cdesc, cudaStream_t stream) {
  opencuda::kernels::LtTransformProblem local;
  int reject = opencuda::cublaslt::kTransformRejectNone;
  if (TryBuildLocalTransform(lightHandle, transformDesc, alpha, A, Adesc, beta, B, Bdesc,
                             C, Cdesc, &local, &reject)) {
    NoteTransformLocal();
    local.stream = reinterpret_cast<void*>(stream);
    int rc = opencuda::kernels::LaunchLtTransformFp32(local);
    if (rc == 0) {
      // 本地路径要**手动打点**（转发层即探针，§6.2）。
      opencuda::forward::RecordCall("cublasLt", "cublasLtMatrixTransform",
                                    /*forwarded=*/false);
      return CUBLAS_STATUS_SUCCESS;
    }
    if (rc != opencuda::kernels::kLtTransformNoContext) {
      // 驱动错误**绝不吞掉**：映射成真实的 cublasStatus_t，不伪造成功。
      opencuda::forward::RecordCall("cublasLt", "cublasLtMatrixTransform",
                                    /*forwarded=*/false);
      return MapDriverErrorToCublasStatus(rc);
    }
    // 没有当前上下文 → 转发放行（准入已过，但同为「没走本地路径」的静默
    // 分支 → 单独计数，归因才完整）。
    NoteTransformReject(opencuda::cublaslt::kTransformRejectLaunchNoContext);
  } else if (reject != opencuda::cublaslt::kTransformRejectNone) {
    NoteTransformReject(reject);
  }
  NoteTransformForward();
  return OPENCUDA_FORWARD_LIBRARY("cublasLt", cublasLtMatrixTransform, lightHandle,
                                  transformDesc, alpha, A, Adesc, beta, B, Bdesc, C, Cdesc,
                                  stream);
}
