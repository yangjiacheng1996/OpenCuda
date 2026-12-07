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
// M2 阶段二（SA-0019）：**只**把 cublasLtMatmul 改成「能自己算就自己算，
// 不能算就原样转发」。当时 fp16 / bf16 / TF32 / 批量 / epilogue / split-K
// **一律走转发**。
//
// ── SA-0095（T-admission-integration-llm）：半精度 BIAS 路径接入 ──────────
//
// SA-0094 造好并差分验证了 fp16/bf16 WMMA GEMM（fp32 累加 + bias epilogue）。
// 本批把准入扩到 **LLM FC 的真实形状组合**（只放行已验证组合，其余继续转发）：
//
//   EPILOGUE == CUBLASLT_EPILOGUE_BIAS 且满足全部半精度判据（见下）
//     → LaunchGemmHalf / LaunchGemmBf16（按 D 的类型）；
//   其余（fp32 DEFAULT 既有路径 / ROW+BIAS / 混合 dtype / 未验证转置或
//   alpha/beta / bias 指针或类型异常 …）→ 原样转发（行为一致性红线）。
//
// 半精度判据的「已验证」边界（证据：SA-0094 报告 §4/§5/§9 + 本批 Phase 0
// 探针 ~/sa0095/official_probe_results.jsonl + 官方 cublasLt trace 日志
// ~/sa0095/cublaslt_log/ + 本批 T 面差分 ~/sa0095/t_diff/）：
//
//   * dtype：A/B/C/D 同一半精度类型（fp16 或 bf16）—— SA-0094 §9 覆盖清单；
//   * 主序：全 COL —— torch 的实际派发主序（官方 trace 的 ld==rows 模式 +
//     「ROW+BIAS 官方 rc=15」的逻辑闭合）；ROW+BIAS 官方不支持（实测），
//     放行 = 静默行为分歧 → 严禁；
//   * 转置：(TRANSA, TRANSB) ∈ {(N,N), (T,N)} —— torch 的真实派发是
//     (T, N)（行主序→列主序的角色互换映射，官方 trace 实证 transa=OP_T；
//     SA-0094 报告「torch 无转置」的说法被该证据更正）；(N,N) 由 SA-0094
//     320 跑差分验证，(T,N) 由本批 T 面差分验证；(T,T)/(N,T) 只有单测覆盖、
//     未差分 → 转发；
//   * alpha/beta：== 1.0 / 0.0 —— 差分只验证过这一对（SA-0094 §4/§5 探针；
//     torch 的 gemm_and_bias 也恰是这一对：官方 trace beta=0 + preload dump
//     alpha=1.0）；
//   * bias 指针：非空（官方对 NULL bias 指针的 matmul 回 INVALID_VALUE(7)，
//     实测 —— 放行会静默分歧）；
//   * bias 数据类型：== D 的类型，或未设置（默认 -1；头文件文档「bias 元素
//     类型 = 输出矩阵类型」+ 实测未设置与显式同类型逐位一致）；其它值官方
//     heuristic 直接回 INVALID_VALUE(7)（实测）→ 转发。
//
// ── 本地路径的准入条件（全部满足才走本地路径）────────────────────────────
//
// 描述符（公开 getter 读，不解引用官方的不透明结构体 —— §7.2 红线）：
//
//   COMPUTE_TYPE  == CUBLAS_COMPUTE_32F
//   SCALE_TYPE    == CUDA_R_32F
//   POINTER_MODE  == CUBLASLT_POINTER_MODE_HOST
//   EPILOGUE      == CUBLASLT_EPILOGUE_DEFAULT（fp32 路径）
//                    或 CUBLASLT_EPILOGUE_BIAS（半精度路径，另加上述判据）
//   TRANSA/TRANSB ∈ {CUBLAS_OP_N, CUBLAS_OP_T}
//   TRANSC        == CUBLAS_OP_N（官方也只支持 N）
//
// 布局（A / B / C / D 四个）：
//
//   fp32 路径：TYPE == CUDA_R_32F；ORDER ∈ {COL, ROW}；BATCH_COUNT == 1
//   半精度路径：TYPE 同一 ∈ {R_16F, R_16BF}；ORDER 全 COL；BATCH_COUNT == 1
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
#include <mutex>
#include <string>

#include "forward/forward_dispatch.h"
#include "kernels/gemm_half_launcher.h"
#include "kernels/gemm_launcher.h"
#include "libcudart/cublaslt/cublaslt_admit_stats.h"
#include "opencuda/opencuda_forward_template.h"

namespace {

// ── 准入拒绝的 per-reason 计数（SA-0092 · 纯观测，零行为变化）────────────────
//
// 动机：SA-0089 观察-4 —— 「自研 GEMM 为什么没被旗舰模型走到」只能推断为
// 准入转发，无法定位是哪条判据拒的。这里给每条判据一个计数器：
// **拒绝即对应计数 +1，放行不计**；准入通过另计 local_count（分母）。
//
// 形态与 cudnn 的 ConvStats（cudnn_backend_execute.cc）一致：堆上单例 +
// 互斥量（避免静态析构顺序问题；多线程框架下不撕裂计数）。
// 摘要字符串每次计数后重建（拒绝是低频事件，成本可忽略）。
struct AdmitStats {
  std::mutex mutex;
  unsigned long long reject[opencuda::cublaslt::kAdmitRejectReasonCount] = {};
  unsigned long long local = 0;  // 准入通过、进入本地启动路径的次数
  std::string summary;           // 「name=count;...;local=N」一行摘要（缓存）
};

AdmitStats& AdmitStatsRef() {
  static AdmitStats* stats = new AdmitStats();
  return *stats;
}

// 重建摘要（调用方必须持锁）。
void RebuildAdmitSummaryLocked(AdmitStats* stats) {
  std::string out;
  for (int reason = 0; reason < opencuda::cublaslt::kAdmitRejectReasonCount;
       ++reason) {
    if (reason > 0) {
      out += ';';
    }
    out += opencuda::cublaslt::AdmitRejectReasonName(reason);
    out += '=';
    out += std::to_string(stats->reject[reason]);
  }
  out += ";local=";
  out += std::to_string(stats->local);
  stats->summary = std::move(out);
}

// 记一次准入拒绝（reason 越界则丢弃 —— 防御，正常路径不会越界）。
// 任何异常都不许影响 cublasLtMatmul 的行为。
void NoteAdmitReject(int reason) {
  if (reason < 0 || reason >= opencuda::cublaslt::kAdmitRejectReasonCount) {
    return;
  }
  try {
    AdmitStats& stats = AdmitStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.reject[reason];
    RebuildAdmitSummaryLocked(&stats);
  } catch (...) {
  }
}

// 记一次准入通过（进入本地启动路径；之后启动成不成就绪由 gemm 的
// launch 计数与 launch_no_context 计数回答）。任何异常都不许影响行为。
void NoteAdmitLocal() {
  try {
    AdmitStats& stats = AdmitStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.local;
    RebuildAdmitSummaryLocked(&stats);
  } catch (...) {
  }
}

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

// 读一个指针大小的描述符属性（BIAS_POINTER 等；SA-0095）。成功返回 true。
// ⚠️ 只读指针值本身，绝不解引用（§7.2 红线 —— 指针指向设备内存）。
bool ReadDescPointer(cublasLtMatmulDesc_t desc,
                     cublasLtMatmulDescAttributes_t attr, const void** out) {
  DescGetAttributeFn getter = ResolveDescGetter();
  if (getter == nullptr) {
    return false;
  }
  void* raw = nullptr;
  size_t written = 0;
  if (getter(desc, attr, &raw, sizeof(raw), &written) !=
      CUBLAS_STATUS_SUCCESS) {
    return false;
  }
  if (written != sizeof(raw)) {
    return false;
  }
  *out = raw;
  return true;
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

// 布局的批次数是否是 1；check_type_order=true 时还查「类型是 fp32、主序受支持」。
//
// reject：失败时写入具体判据（SA-0092 · 纯观测）。
// ⚠️ check_type_order=true（fp32 路径，SA-0095 起）时三个检查的先后与返回值
// 和加 reject / 加半精度路径之前完全一致 —— 判定行为零变化。半精度路径
// （SA-0095）传 false：类型/主序改在函数尾部用新 reason 查（枚举顺序 =
// 检查顺序、只追加），这里只保留批次检查。
bool LayoutIsSupported(const LayoutInfo& layout, int* reject,
                       bool check_type_order) {
  if (check_type_order) {
    if (layout.type != CUDA_R_32F) {
      if (reject != nullptr) *reject = opencuda::cublaslt::kAdmitRejectLayoutType;
      return false;
    }
    if (layout.order != CUBLASLT_ORDER_COL &&
        layout.order != CUBLASLT_ORDER_ROW) {
      if (reject != nullptr) *reject = opencuda::cublaslt::kAdmitRejectLayoutOrder;
      return false;
    }
  }
  if (layout.batch_count != 1) {
    if (reject != nullptr) *reject = opencuda::cublaslt::kAdmitRejectBatchCount;
    return false;
  }
  return true;
}

// 本地路径的产物（SA-0095）：准入通过后走哪个内核。
//
//   kFp32           → LaunchGemmFp32(fp32)      —— SA-0019 既有路径；
//   kHalf / kBf16   → LaunchGemmHalf/Bf16(half) —— SA-0094 内核，按 D 的类型。
struct LocalGemm {
  enum Kind { kFp32, kHalf, kBf16 };
  Kind kind = kFp32;
  opencuda::kernels::GemmProblem fp32;
  opencuda::kernels::GemmHalfProblem half;
};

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
//
// reject：首个拒绝原因的出参（SA-0092 · 纯观测）—— 每个 return false 都先
// 把对应原因写进去，调用方据此记 per-reason 计数。**判定本身一字未改**：
// reject 只是「为什么拒」的旁观记录，不影响任何分支的走向。
//
// SA-0095：出参从 GemmProblem* 改为 LocalGemm*（fp32 / 半精度两条路径的
// 产物）；epilogue == BIAS 时走半精度判据（新 reason 全部追加在既有 23 条
// 检查之后执行 —— 枚举顺序 = 检查顺序、只追加）。
bool TryBuildLocalProblem(cublasLtHandle_t lightHandle,
                          cublasLtMatmulDesc_t computeDesc, const void* alpha,
                          const void* a_ptr, cublasLtMatrixLayout_t a_desc,
                          const void* b_ptr, cublasLtMatrixLayout_t b_desc,
                          const void* beta, const void* c_ptr,
                          cublasLtMatrixLayout_t c_desc, void* d_ptr,
                          cublasLtMatrixLayout_t d_desc,
                          LocalGemm* local,
                          int* reject) {
  // 记录首个拒绝原因（与判定短路语义一致：一次调用最多一个原因）。
  auto reject_with = [reject](int reason) {
    if (reject != nullptr) {
      *reject = reason;
    }
    return false;
  };

  // 官方对 NULL handle 返回 NOT_INITIALIZED(1) 且不崩 → 交给官方。
  if (lightHandle == nullptr) {
    return reject_with(opencuda::cublaslt::kAdmitRejectNullHandle);
  }
  // 官方在 desc / 布局为 NULL 时会段错误 → **绝不能**解引用 → 交给官方。
  if (computeDesc == nullptr || a_desc == nullptr || b_desc == nullptr ||
      c_desc == nullptr || d_desc == nullptr) {
    return reject_with(opencuda::cublaslt::kAdmitRejectNullDesc);
  }
  // 指针为空 → 官方自己处理（可能是段错误，也可能是错误码）。
  if (alpha == nullptr || beta == nullptr || a_ptr == nullptr || b_ptr == nullptr ||
      c_ptr == nullptr || d_ptr == nullptr) {
    return reject_with(opencuda::cublaslt::kAdmitRejectNullPointer);
  }

  // ── 描述符属性 ───────────────────────────────────────────────────────────
  int32_t compute_type = 0;
  int32_t scale_type = 0;
  int32_t pointer_mode = 0;
  int32_t trans_a = 0;
  int32_t trans_b = 0;
  int32_t trans_c = 0;
  uint32_t epilogue = 0;
  // 七个属性任一读不到 → 不猜 → 转发（§11.4）。读失败归为一个原因类
  // （desc_read_failed）：「读不到」与「值不满足判据」是两件事，后者各有
  // 专属原因（下面逐个判）。
  if (!ReadDescInt32(computeDesc, CUBLASLT_MATMUL_DESC_COMPUTE_TYPE, &compute_type)) {
    return reject_with(opencuda::cublaslt::kAdmitRejectDescReadFailed);
  }
  if (!ReadDescInt32(computeDesc, CUBLASLT_MATMUL_DESC_SCALE_TYPE, &scale_type)) {
    return reject_with(opencuda::cublaslt::kAdmitRejectDescReadFailed);
  }
  if (!ReadDescInt32(computeDesc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pointer_mode)) {
    return reject_with(opencuda::cublaslt::kAdmitRejectDescReadFailed);
  }
  if (!ReadDescInt32(computeDesc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a)) {
    return reject_with(opencuda::cublaslt::kAdmitRejectDescReadFailed);
  }
  if (!ReadDescInt32(computeDesc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b)) {
    return reject_with(opencuda::cublaslt::kAdmitRejectDescReadFailed);
  }
  if (!ReadDescInt32(computeDesc, CUBLASLT_MATMUL_DESC_TRANSC, &trans_c)) {
    return reject_with(opencuda::cublaslt::kAdmitRejectDescReadFailed);
  }
  if (!ReadDescUint32(computeDesc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue)) {
    return reject_with(opencuda::cublaslt::kAdmitRejectDescReadFailed);
  }

  if (compute_type != CUBLAS_COMPUTE_32F) {
    return reject_with(opencuda::cublaslt::kAdmitRejectComputeType);
  }
  if (scale_type != CUDA_R_32F) {
    return reject_with(opencuda::cublaslt::kAdmitRejectScaleType);
  }
  if (pointer_mode != CUBLASLT_POINTER_MODE_HOST) {
    return reject_with(opencuda::cublaslt::kAdmitRejectPointerMode);
  }
  // epilogue 决定路径（SA-0095）：DEFAULT → fp32 路径（判据逐字不变）；
  // BIAS → 半精度路径（专属判据全部排在本函数尾部、用追加的新 reason）；
  // 其它值 → 转发（reason 与改动前一致：epilogue）。
  const bool half_path =
      (epilogue == static_cast<uint32_t>(CUBLASLT_EPILOGUE_BIAS));
  if (!half_path &&
      epilogue != static_cast<uint32_t>(CUBLASLT_EPILOGUE_DEFAULT)) {
    return reject_with(opencuda::cublaslt::kAdmitRejectEpilogue);
  }
  if (trans_a != CUBLAS_OP_N && trans_a != CUBLAS_OP_T) {
    return reject_with(opencuda::cublaslt::kAdmitRejectTransA);
  }
  if (trans_b != CUBLAS_OP_N && trans_b != CUBLAS_OP_T) {
    return reject_with(opencuda::cublaslt::kAdmitRejectTransB);
  }
  if (trans_c != CUBLAS_OP_N) {
    return reject_with(opencuda::cublaslt::kAdmitRejectTransC);
  }

  // ── 布局属性 ─────────────────────────────────────────────────────────────
  LayoutInfo layout_a;
  LayoutInfo layout_b;
  LayoutInfo layout_c;
  LayoutInfo layout_d;
  if (!ReadLayout(a_desc, &layout_a) || !ReadLayout(b_desc, &layout_b) ||
      !ReadLayout(c_desc, &layout_c) || !ReadLayout(d_desc, &layout_d)) {
    return reject_with(opencuda::cublaslt::kAdmitRejectLayoutReadFailed);
  }
  // ⚠️ 下面两个循环与原来的「四个 || 连写」**求值顺序完全一致**
  //（a→b→c→d，每个布局先查 type 再查 order 再查 batch，全部布局的
  //  type/order/batch 都过了才查 LD）—— 改成循环只为把失败判据写进
  //  reject（观测），判定行为零变化。
  //  SA-0095：半精度路径（half_path）在这一段只查 batch —— 类型/主序的
  //  半精度判据挪到函数尾部用新 reason 查（枚举顺序 = 检查顺序、只追加）；
  //  fp32 路径（check_type_order=true）的求值顺序逐字不变。
  const LayoutInfo* layouts[4] = {&layout_a, &layout_b, &layout_c, &layout_d};
  for (const LayoutInfo* layout : layouts) {
    if (!LayoutIsSupported(*layout, reject, /*check_type_order=*/!half_path)) {
      return false;
    }
  }
  for (const LayoutInfo* layout : layouts) {
    if (!LeadingDimensionIsValid(*layout)) {
      return reject_with(opencuda::cublaslt::kAdmitRejectLeadingDim);
    }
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
    return reject_with(opencuda::cublaslt::kAdmitRejectShapeMN);
  }
  int64_t k = 0;
  if (trans_a == CUBLAS_OP_N) {
    if (layout_a.rows != m) {
      return reject_with(opencuda::cublaslt::kAdmitRejectShapeA);
    }
    k = layout_a.cols;
  } else {
    if (layout_a.cols != m) {
      return reject_with(opencuda::cublaslt::kAdmitRejectShapeA);
    }
    k = layout_a.rows;
  }
  if (k <= 0) {
    return reject_with(opencuda::cublaslt::kAdmitRejectShapeK);
  }
  if (trans_b == CUBLAS_OP_N) {
    if (layout_b.rows != k || layout_b.cols != n) {
      return reject_with(opencuda::cublaslt::kAdmitRejectShapeB);
    }
  } else {
    if (layout_b.rows != n || layout_b.cols != k) {
      return reject_with(opencuda::cublaslt::kAdmitRejectShapeB);
    }
  }
  if (layout_c.rows != m || layout_c.cols != n) {
    return reject_with(opencuda::cublaslt::kAdmitRejectShapeC);
  }

  // ── 尺寸上限 ─────────────────────────────────────────────────────────────
  //
  // 内核参数是 int32 → 超过 INT32_MAX 就转发放行（官方自己会报错）。
  constexpr int64_t kMaxDimension = 2147483647;
  if (m > kMaxDimension || n > kMaxDimension || k > kMaxDimension) {
    return reject_with(opencuda::cublaslt::kAdmitRejectDimTooLarge);
  }
  if (layout_a.ld > kMaxDimension || layout_b.ld > kMaxDimension ||
      layout_c.ld > kMaxDimension || layout_d.ld > kMaxDimension) {
    return reject_with(opencuda::cublaslt::kAdmitRejectLdTooLarge);
  }

  // ── 半精度 BIAS 路径专属判据（SA-0095）────────────────────────────────────
  //
  // 全部排在既有 23 条检查之后执行 —— 新 reason 枚举值 24–30（枚举顺序 =
  // 检查顺序、只追加契约）。每条的「已验证」边界与证据见文件头注释。
  if (half_path) {
    // (24) 类型：A/B/C/D 必须同一半精度类型（fp16 或 bf16）。混合类型 /
    //      fp32+BIAS（官方支持但我们内核未验证，SA-0094 §9）→ 转发。
    const int32_t d_type = layout_d.type;
    if ((d_type != CUDA_R_16F && d_type != CUDA_R_16BF) ||
        layout_a.type != d_type || layout_b.type != d_type ||
        layout_c.type != d_type) {
      return reject_with(opencuda::cublaslt::kAdmitRejectLayoutTypeHalf);
    }
    // (25) 主序：全 COL。ROW+BIAS 官方 NOT_SUPPORTED（实测 heuristic rc=15，
    //      SA-0094 §4 + 本批 q3 复核）—— 放行 = 我们「算成功」而官方报错，
    //      静默行为分歧 → 严禁。
    for (const LayoutInfo* layout : layouts) {
      if (layout->order != CUBLASLT_ORDER_COL) {
        return reject_with(opencuda::cublaslt::kAdmitRejectLayoutOrderHalf);
      }
    }
    // (26) 转置：TRANSB 必须 N；TRANSA ∈ {N, T}。差分验证面 = {(N,N),
    //      (T,N)}：(N,N) 由 SA-0094 320 跑验证，(T,N) 由本批 T 面差分验证
    //      （torch 的真实派发是 (T,N) —— 官方 trace 实证）。(T,T)/(N,T)
    //      只有单测覆盖、未差分 → 转发。
    if (trans_b != CUBLAS_OP_N ||
        (trans_a != CUBLAS_OP_N && trans_a != CUBLAS_OP_T)) {
      return reject_with(opencuda::cublaslt::kAdmitRejectTransHalf);
    }
    // (27) alpha/beta：必须 1.0 / 0.0 —— 差分只验证过这一对（SA-0094 §4/§5；
    //      torch 的 gemm_and_bias 恰是这一对）。POINTER_MODE==HOST 已由判据
    //      (7) 保证 → 主机侧解引用安全。
    const float alpha_val = *static_cast<const float*>(alpha);
    const float beta_val = *static_cast<const float*>(beta);
    if (alpha_val != 1.0f || beta_val != 0.0f) {
      return reject_with(opencuda::cublaslt::kAdmitRejectAlphaBetaHalf);
    }
    // (28/29) bias 指针：公开 getter 读（不解引用官方结构体）；读不到 →
    //      不猜 → 转发；为空 → 转发（官方 matmul 回 INVALID_VALUE(7) 实测，
    //      放行会静默分歧）。
    const void* bias_ptr = nullptr;
    if (!ReadDescPointer(computeDesc, CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                         &bias_ptr)) {
      return reject_with(opencuda::cublaslt::kAdmitRejectBiasDescReadFailed);
    }
    if (bias_ptr == nullptr) {
      return reject_with(opencuda::cublaslt::kAdmitRejectBiasPointerNull);
    }
    // (30) bias 数据类型：== D 的类型，或未设置（默认 -1）。头文件文档：
    //      「bias 元素类型 = 输出矩阵类型」（default: -1）；实测（本批 q1/q2）
    //      未设置与显式同类型**逐位一致**；其它值官方 heuristic 直接回
    //      INVALID_VALUE(7)（q5/q6 实测）→ 转发。
    int32_t bias_data_type = 0;
    if (!ReadDescInt32(computeDesc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,
                       &bias_data_type)) {
      return reject_with(opencuda::cublaslt::kAdmitRejectBiasDescReadFailed);
    }
    constexpr int32_t kBiasDataTypeUnset = -1;  // 头文件文档的默认值
    if (bias_data_type != static_cast<int32_t>(d_type) &&
        bias_data_type != kBiasDataTypeUnset) {
      return reject_with(opencuda::cublaslt::kAdmitRejectBiasDataType);
    }

    // ── 组装（半精度路径）──────────────────────────────────────────────────
    local->kind = (d_type == CUDA_R_16BF) ? LocalGemm::kBf16 : LocalGemm::kHalf;
    opencuda::kernels::GemmHalfProblem& half = local->half;
    half.a = a_ptr;
    half.b = b_ptr;
    half.c = c_ptr;
    half.d = d_ptr;
    half.m = static_cast<int>(m);
    half.n = static_cast<int>(n);
    half.k = static_cast<int>(k);
    half.lda = static_cast<int>(layout_a.ld);
    half.ldb = static_cast<int>(layout_b.ld);
    half.ldc = static_cast<int>(layout_c.ld);
    half.ldd = static_cast<int>(layout_d.ld);
    half.trans_a = (trans_a == CUBLAS_OP_T);
    half.trans_b = false;      // (26) 已保证 N
    half.row_major_a = false;  // (25) 已保证全 COL
    half.row_major_b = false;
    half.row_major_c = false;
    half.row_major_d = false;
    half.alpha = alpha_val;
    half.beta = beta_val;
    half.bias = bias_ptr;
    return true;
  }

  // ── 组装（fp32 路径 —— 与 SA-0095 改动前逐字一致）──────────────────────────
  local->kind = LocalGemm::kFp32;
  opencuda::kernels::GemmProblem& problem = local->fp32;
  problem.a = a_ptr;
  problem.b = b_ptr;
  problem.c = c_ptr;
  problem.d = d_ptr;
  problem.m = static_cast<int>(m);
  problem.n = static_cast<int>(n);
  problem.k = static_cast<int>(k);
  problem.lda = static_cast<int>(layout_a.ld);
  problem.ldb = static_cast<int>(layout_b.ld);
  problem.ldc = static_cast<int>(layout_c.ld);
  problem.ldd = static_cast<int>(layout_d.ld);
  problem.trans_a = (trans_a == CUBLAS_OP_T);
  problem.trans_b = (trans_b == CUBLAS_OP_T);
  problem.row_major_a = (layout_a.order == CUBLASLT_ORDER_ROW);
  problem.row_major_b = (layout_b.order == CUBLASLT_ORDER_ROW);
  problem.row_major_c = (layout_c.order == CUBLASLT_ORDER_ROW);
  problem.row_major_d = (layout_d.order == CUBLASLT_ORDER_ROW);
  problem.alpha = *static_cast<const float*>(alpha);
  problem.beta = *static_cast<const float*>(beta);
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

// ── 对外观测钩子（SA-0092 · opencuda_ 前缀 → 被版本脚本导出；零行为变化）──────
//
// 契约与 cudnn 的观测钩子一致：**只读计数，绝不影响 cublasLtMatmul 的
// 准入判定、转发行为与返回值**；计数是进程内累计值。
// 用途：SA-0093（准入扩展批）要回答「旗舰模型的 FC 形状到底被哪条判据拒了」
// —— 拒绝计数 + 摘要把这个问题从猜测变成数据（SA-0089 观察-4）。

// 某个准入拒绝原因的累计次数。reason 取 cublaslt_admit_stats.h 的枚举值；
// 越界（负数或 >= kAdmitRejectReasonCount）返回 0。
extern "C" unsigned long long opencuda_cublaslt_admit_reject_count(int reason) {
  if (reason < 0 || reason >= opencuda::cublaslt::kAdmitRejectReasonCount) {
    return 0;
  }
  AdmitStats& stats = AdmitStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.reject[reason];
}

// 准入**通过**（进入本地启动路径）的累计次数 —— 拒绝计数的分母。
extern "C" unsigned long long opencuda_cublaslt_admit_local_count(void) {
  AdmitStats& stats = AdmitStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.local;
}

// 一行摘要（「name=count;...;name=count;local=N」，全部原因按枚举顺序）。
// 返回内部缓冲的指针：调用方**不得**保存，也**不得**跨线程使用 ——
// 它是观测用途，下一次计数会覆盖它（与 cudnn 的 last_reason 同契约）。
extern "C" const char* opencuda_cublaslt_admit_reject_summary(void) {
  AdmitStats& stats = AdmitStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.summary.c_str();
}

// 清空全部准入计数与摘要（单测/差分每个用例开始前调用，保证互不干扰）。
extern "C" void opencuda_cublaslt_admit_reset_stats(void) {
  AdmitStats& stats = AdmitStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  for (int reason = 0; reason < opencuda::cublaslt::kAdmitRejectReasonCount;
       ++reason) {
    stats.reject[reason] = 0;
  }
  stats.local = 0;
  stats.summary.clear();
}

// 执行一次矩阵乘：D = alpha * op(A) * op(B) + beta * C。
//
// 分派顺序：
//   1. 准入判断（描述符 / 布局 / 指针 / 形状 / dtype）→ 不满足就**转发**；
//   2. 满足 → 按准入产物调自研内核启动器（SA-0095：fp32 → LaunchGemmFp32；
//      半精度 BIAS 路径 → LaunchGemmHalf / LaunchGemmBf16，按 D 的类型）；
//   3. 启动器返回 0 → SUCCESS；返回驱动错误 → 映射成真实的 cublasStatus_t；
//      返回「无当前上下文」→ 转发放行。
//
// ⚠️ 签名写在一行里（gen_forwarders.py 的自动扫描要认出它是「已实现的强定义」）。
extern "C" cublasStatus_t cublasLtMatmul(cublasLtHandle_t lightHandle, cublasLtMatmulDesc_t computeDesc, const void* alpha, const void* A, cublasLtMatrixLayout_t Adesc, const void* B, cublasLtMatrixLayout_t Bdesc, const void* beta, const void* C, cublasLtMatrixLayout_t Cdesc, void* D, cublasLtMatrixLayout_t Ddesc, const cublasLtMatmulAlgo_t* algo, void* workspace, size_t workspaceSizeInBytes, cudaStream_t stream) {
  LocalGemm local;
  // SA-0092 · 纯观测：记下首个拒绝原因（判定本身零变化）。
  int reject = opencuda::cublaslt::kAdmitRejectNone;
  if (TryBuildLocalProblem(lightHandle, computeDesc, alpha, A, Adesc, B, Bdesc,
                            beta, C, Cdesc, D, Ddesc, &local, &reject)) {
    // 准入通过（计入分母）；之后启动成不成就绪由 gemm 的 launch 计数与
    // launch_no_context 计数回答。
    NoteAdmitLocal();
    int rc;
    if (local.kind == LocalGemm::kFp32) {
      local.fp32.stream = reinterpret_cast<void*>(stream);
      rc = opencuda::kernels::LaunchGemmFp32(local.fp32);
    } else if (local.kind == LocalGemm::kHalf) {
      local.half.stream = reinterpret_cast<void*>(stream);
      rc = opencuda::kernels::LaunchGemmHalf(local.half);
    } else {
      local.half.stream = reinterpret_cast<void*>(stream);
      rc = opencuda::kernels::LaunchGemmBf16(local.half);
    }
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
    // 没有当前上下文 → 转发放行。这不是准入拒绝（准入已过），但同为
    // 「没走本地路径」的静默分支 → 单独计数，归因才完整（SA-0092）。
    NoteAdmitReject(opencuda::cublaslt::kAdmitRejectLaunchNoContext);
  } else if (reject != opencuda::cublaslt::kAdmitRejectNone) {
    NoteAdmitReject(reject);
  }
  return OPENCUDA_FORWARD_LIBRARY("cublasLt", cublasLtMatmul, lightHandle, computeDesc, alpha, A, Adesc, B, Bdesc, beta, C, Cdesc, D, Ddesc, algo, workspace, workspaceSizeInBytes, stream);
}
