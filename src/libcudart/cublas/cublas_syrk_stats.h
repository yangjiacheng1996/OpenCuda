// OpenCuda · cuBLAS · **syrk/syr2k/syrkx/Ex 对称 rank-k/rank-2k update 族**
// （(S|D|C|Z)syrk{,_v2,_v2_64} 12 + (S|D|C|Z)syrkx{,_64} 8 + CsyrkEx{,_64}/
// Csyrk3mEx{,_64} 4 + (S|D|C|Z)syr2k{,_v2,_v2_64} 12 —— 36 符号）准入拒绝的
// per-reason 计数（纯观测 · SA-0129）
//
// ── 这个文件解决什么问题 ──────────────────────────────────────────────────────
//
//   SA-0129 给 syrk/syr2k/syrkx/Ex 36 个 W 符号加强定义（阶段 3 批 5）：
//   * (S|D|C|Z)syrk{,_v2,_v2_64}（12）+ (S|D|C|Z)syrkx{,_64}（8，**无 v1/无宏** ——
//     纯 v2 形态）+ CsyrkEx{,_64}/Csyrk3mEx{,_64}（4，**仅 C 型** —— 混合精度扩展
//     文档 §2.8.16/17：cuComplex 计算，支持 (C_8I→C_32F)/(C_32F→C_32F)；3m = Gauss
//     降维算法）+ (S|D|C|Z)syr2k{,_v2,_v2_64}（12）。
//   * **cublasXt{syrk,syrkx,syr2k} 12 个排除** = SA-0103 §3.4-a 范围尾政策
//     （多 GPU 编排超出单卡目标平台；trsm/symm-hemm 先例）—— 不动。
//   * 签名：syrk v2 = (handle, uplo, trans, n, k, alpha*, A, lda, beta*, C, ldc)；
//     syr2k/syrkx v2 = (handle, uplo, trans, n, k, alpha*, A, lda, B, ldb, beta*, C, ldc)；
//     Ex = (handle, uplo, trans, n, k, alpha(cuComplex*), A(void*), Atype, lda,
//     beta(cuComplex*), C(void*), Ctype, ldc)；v1 base（仅 syrk/syr2k）= char uplo/trans、
//     alpha/beta 传值、无 handle、void 返回、默认流。
//   * 本地路径 = **新内核 syrk_kernel.cu**（4 入口 syrkupd_{f32,f64,c32,z64}；
//     op 运行时分派 syrk/syr2k/syrkx；一输出元素一线程 grid-stride；**只写 uplo
//     三角，另一三角不动**（sem/tri 探针 unchanged=6 钉死）；固定序 → 跨运行逐位自洽）。
//   * 容差口径（沿 SA-0124~0128）：探针实测裕量（良态，~/sa0129/out/tol_*）
//     → 单测容差 fp32 族（S/C）rtol=1e-5 / fp64 族（D/Z）rtol=1e-10（3mEx 路径
//     按 ex 探针标定另申报）；**复数对照必须容差**（SA-0118 坑#2）；跨运行自洽 =
//     本地固定序逐位一致。
//   * 语义（全部 SA-0129 探针钉死，~/sa0129/probe/ + out/）：
//     - **公式**：syrk C = α·op(A)op(A)ᵀ + βC；syr2k C = α(op(A)op(B)ᵀ +
//       op(B)op(A)ᵀ) + βC（双项 two=1 命中，two=0/-1 不中）；syrkx C =
//       α·op(A)op(B)ᵀ + βC（**单项** AB —— two=1 命中，two=-1(BA) 不中；文档
//       §2.7.9）。op(A)：trans=N → A（lda×k）；trans=T/C → Aᵀ（lda×n）。
//     - **trans=C ≡ trans=T（无共轭！）**：tc 探针 bitwise_same=1（C/Z × syrk/syr2k/
//       syrkx）；sem 假设网格 conjT=0 fconj=0 命中（conjT=1 全不中）—— **cuBLAS ≠
//       BLAS 教科书**（netlib csyrk trans=C 是 Hermitian；geru/gerc 教训重演）。
//       本族**全程无共轭**（与 symm/hemm 的 hemm 共轭镜像不同）。
//     - **三角写入**：只写 uplo 三角（L：i≥j；U：i≤j）；**另一三角不读不写不动**
//       （sem/tri/v1 探针 writerule unchanged=100%；mirror/zero/refopp=0）——
//       syrkx 结果一般不对称也照样只写单三角（文档「对称性由调用方保证」）。
//     - **alpha/beta 状态机（ab 探针 17 子案例 ×4 类型钉死 —— ⚠ 实数/复数不同！）**：
//       β 项存在 ⟺ β 非精确零 **且**（实数：β 非 NaN；复数：无 NaN 例外 —— 朴素）。
//       实数（S/D）：β=NaN → **β 项 = 0（不读 C）**（a1_bnan_csent α=1∧β=NaN∧C=7 →
//       2 = α·prod；a0_bnan_csent → 0）；β=inf → 读（a0binf_csent → inf = inf·7）。
//       复数（C/Z）：β=NaN → **朴素 NaN 传播**（a1_bnan_csent → (NaN,NaN)；
//       a0_bnan_csent → (NaN,NaN)）—— 与实数不同（族间差异实证，禁外推）。
//       β==0（精确零；复数 = 两分量皆零）→ **不读 C**（a1b0_cnan → 有限 = α·prod）。
//       α==0∧β==0（精确零）→ **更新三角 := 0**（a0b0_cnan C=NaN → 0 = 写零不读；
//       a0b0_csent C=7 → 0 —— 沿 symm/hemm 先例的写零分支；有限 A 下与「自然 falls
//       through 0·prod」不可区分 —— A=NaN 角点未探针，如实标注）。
//       α=NaN / β=inf 等 → 朴素 IEEE 传播（anan_b1 → NaN；a1_binf → NaN = inf·0）。
//     - **lda/ldb/ldc**：trans=N lda≥max(1,n) / trans=T/C lda≥max(1,k)；ldb 同 A；
//       ldc≥max(1,n)（违规官方 rc=7 XERBLA param 号逐族实证 —— deg 探针）。
//     - **n/k 边界**：deg/k0 探针实证（n=0/k=0 官方行为；负数 rc=7）。
//     - **NULL 形态**：deg 探针逐参数实证（nullhandle/nullalpha/nullbeta/nullA/
//       nullB/nullC/nullCb0 —— rc 形态可能不同步：同步拒 vs 异步 fault）。
//     - **混叠**：alias 探针 C==A / C==B 实证（官方静默损坏 → 转发忠实，
//       getri/trsm/symm-hemm 先例）。
//     - **v1 legacy（仅 syrk/syr2k 8 个）**：char uplo 'l/L/u/U'、trans 'n/N/t/T/c/C'
//       （v1/v1deg 探针实证大小写与非法 char 行为）；alpha/beta **传值**；无 handle；
//       void 返回；默认流。v1 毒化面 v1 探针实证（poison_clean）。
//     - **_v2_64 ≡ v2 逐位**（var264 探针）。**Ex_64 ≡ Ex 逐位**（ex_64 探针）。
//     - **Ex 准入**：Atype==CUDA_C_32F ∧ Ctype==CUDA_C_32F → 本地（cuComplex 内核）；
//       其它组合（含 C_8I）→ 转发 + ex_type 计数（hybrid 正常面 —— 沿 SA-0116
//       Cgemm3mEx 准入先例）。3mEx 本地 = 标准复数 syrk（Karatsuba 数值差按 ex 探针
//       标定容差另申报 —— 算法变体非语义变体）。
//   与 SA-0097/0105/0111~0128 同款动机：「自研路径为什么没被走到」只能推断为
//   准入转发、无法定位是哪条判据拒的 → 每条判据一个计数器。
//
// ── 红线（本文件只加观测）──────────────────────────────────────────────────────
//
//   * 计数**绝不影响**准入判定、转发行为与返回值；
//   * 每条判据一个计数器：拒绝即对应计数 +1，放行不计（准入通过单独计入 local；
//     s/d/c/z 四类型各一个 local 计数 + syrk/syr2k/syrkx/ex 四操作各一个 local
//     计数 —— 单测路由证明；Ex/3mEx 只贡献 c）。
//
// ── 枚举的稳定性（对外契约，与 cublas_trsm_stats.h / cublas_symmhemm_stats.h 同款）──
//
//   * 数值**只追加不改动**：新判据的新原因加在 kSyrkRejectReasonCount 之前；
//   * 外部工具用 opencuda_cublas_syrk_reject_count(int) 按数值取计数，
//     用 opencuda_cublas_syrk_reject_summary() 拿「名字=数值」的一行摘要。
//
// ── 检查顺序（首个拒绝即计数，短路语义；= 枚举顺序）────────────────────────────
//
//   null_handle → null_pointer → uplo_invalid → trans_invalid → shape_nonpositive →
//   leading_dim → dim_too_large → pointer_mode → stream → aliasing → ex_type →
//   driver_launch
//
//   ⚠ driver_launch 不是「准入拒绝」而是「本地路径执行失败」（入队/启动中途）：
//   启动失败可能已部分入队 → 绝不转发。列进同一套计数器只为归因完整。
//
// ── 官方行为锚点（2026-12-14 实测，~/sa0129/out/，一进程一 case）───────────────
//
//   * deg/ex 探针逐参数 rc + sync rc + XERBLA param 号（stderr 行）实证 ——
//     锚点数据落盘后在交付报告 §2 汇总（此处只列已钉死的关键项）。
//   * 无当前上下文（启动器 kGemmNoContext）→ 转发放行、**不计原因**（沿
//     SA-0117~0128 先例：环境状态不是准入拒绝）。

#ifndef OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_SYRK_STATS_H_
#define OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_SYRK_STATS_H_

#include <mutex>
#include <string>

namespace opencuda {
namespace cublas {

// 哨兵：「还没记下任何原因」（准入通过或外部传错）。
constexpr int kSyrkRejectNone = -1;

// 准入拒绝原因（顺序 = 检查顺序；只追加不改动 —— 见文件头）。
enum SyrkRejectReason {
  kSyrkRejectNullHandle = 0,   // v2/_v2_64/ex handle == nullptr（官方 rc=1 不崩 → 转发）
  kSyrkRejectNullPointer,      // alpha / beta / A / B / C 任一 nullptr（官方 rc 形态逐参数
                               // deg 探针实证 —— 同步拒 vs 异步 fault 不同；转发忠实）
  kSyrkRejectUploInvalid,      // uplo ∉ {L, U}（含 FULL=2/非法 —— 官方 rc=7 XERBLA）
  kSyrkRejectTransInvalid,     // trans ∉ {N, T, C}（官方 rc=7 XERBLA；⚠ C ≡ T 无共轭 ——
                               // tc 探针钉死，C 本地准入）
  kSyrkRejectShapeNonPositive, // n <= 0 或 k <= 0（官方 n/k=0 no-op 或 βC 语义、<0 rc=7
                               // —— deg/k0 探针实证后转发）
  kSyrkRejectLeadingDim,       // lda/ldb/ldc 不足（trans=N lda≥n / T/C lda≥k；ldc≥n；
                               // 官方 rc=7 XERBLA param 号 deg 探针实证）
  kSyrkRejectDimTooLarge,      // 维度 / A·B·C 跨度 > INT32_MAX（内核 int 形参 UB 防线；
                               // _64 变体超位转发）
  kSyrkRejectPointerMode,      // pointer mode != HOST（DEVICE → 转发；hybrid 正常面，
                               // 非 EP —— ptrmode 探针官方 DEVICE 与 HOST 逐位一致）
  kSyrkRejectStream,           // 公开 getter 读不到 stream
  kSyrkRejectAliasing,         // C==A / C==B 混叠 → 转发；官方混叠行为 alias 探针实证
                               // （静默损坏 → 忠实官方含其 bug；getri/trsm/symm-hemm 先例）
  kSyrkRejectExType,           // Ex/3mEx 的 Atype/Ctype 组合 ≠ (C_32F, C_32F) → 转发
                               // （hybrid 正常面 —— 沿 SA-0116 Cgemm3mEx 准入先例；
                               // C_8I 等混合精度组合不在本地路径）
  kSyrkRejectDriverLaunch,     // 内核启动失败（可能已部分入队 → 绝不转发）

  // 哨兵 = 原因总数（新原因加在这一行**之前**，数值只追加不改动）。
  kSyrkRejectReasonCount,
};

// 原因名（与枚举同序；索引 = 枚举值）。越界返回 "unknown"。
inline const char* SyrkRejectReasonName(int reason) {
  static const char* const kNames[] = {
      "null_handle",
      "null_pointer",
      "uplo_invalid",
      "trans_invalid",
      "shape_nonpositive",
      "leading_dim",
      "dim_too_large",
      "pointer_mode",
      "stream",
      "aliasing",
      "ex_type",
      "driver_launch",
  };
  if (reason < 0 || reason >= kSyrkRejectReasonCount) {
    return "unknown";
  }
  return kNames[reason];
}

// ── 共享计数体（形态与 cublas_symmhemm_stats.h 同款 + 分操作计数）────────────────

struct SyrkStats {
  std::mutex mutex;
  unsigned long long reject[kSyrkRejectReasonCount] = {};
  unsigned long long local = 0;       // 准入通过、进入本地路径的总次数
  unsigned long long s_local = 0;     // 其中 S 类型（fp32）
  unsigned long long d_local = 0;     // 其中 D 类型（fp64）
  unsigned long long c_local = 0;     // 其中 C 类型（cuComplex；含 Ex/3mEx）
  unsigned long long z_local = 0;     // 其中 Z 类型（cuDoubleComplex）
  unsigned long long syrk_local = 0;  // 其中 syrk 操作（v1/v2/_v2_64/Ex/3mEx）
  unsigned long long syr2k_local = 0; // 其中 syr2k 操作（v1/v2/_v2_64）
  unsigned long long syrkx_local = 0; // 其中 syrkx 操作（v2/_64）
  unsigned long long ex_local = 0;    // 其中 Ex 操作（CsyrkEx{,_64} + Csyrk3mEx{,_64}）
  std::string summary;                // 「name=count;...;local=N」一行摘要（缓存）
};

inline SyrkStats& SyrkStatsRef() {
  static SyrkStats* stats = new SyrkStats();
  return *stats;
}

// 重建摘要（调用方必须持锁）。
inline void RebuildSyrkSummaryLocked(SyrkStats* stats) {
  std::string out;
  for (int reason = 0; reason < kSyrkRejectReasonCount; ++reason) {
    if (reason > 0) {
      out += ';';
    }
    out += SyrkRejectReasonName(reason);
    out += '=';
    out += std::to_string(stats->reject[reason]);
  }
  out += ";local=";
  out += std::to_string(stats->local);
  stats->summary = std::move(out);
}

// 记一次准入拒绝（reason 越界则丢弃 —— 防御，正常路径不会越界）。
inline void NoteSyrkReject(int reason) {
  if (reason < 0 || reason >= kSyrkRejectReasonCount) {
    return;
  }
  try {
    SyrkStats& stats = SyrkStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.reject[reason];
    RebuildSyrkSummaryLocked(&stats);
  } catch (...) {
  }
}

// 类型标识（local 计数分类型；Ex/3mEx 只贡献 c）。
enum SyrkTypeFam { kSyrkTS = 0, kSyrkTD, kSyrkTC, kSyrkTZ };

// 操作标识（local 计数分操作）。
enum SyrkOpFam { kSyrkOpSyrk = 0, kSyrkOpSyr2k, kSyrkOpSyrkx, kSyrkOpEx };

// 记一次准入通过（type + op 分类型；local = 总数）。任何异常都不许影响行为。
inline void NoteSyrkLocal(int type, int op) {
  try {
    SyrkStats& stats = SyrkStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.local;
    switch (type) {
      case kSyrkTS: ++stats.s_local; break;
      case kSyrkTD: ++stats.d_local; break;
      case kSyrkTC: ++stats.c_local; break;
      case kSyrkTZ: ++stats.z_local; break;
      default: break;
    }
    switch (op) {
      case kSyrkOpSyrk: ++stats.syrk_local; break;
      case kSyrkOpSyr2k: ++stats.syr2k_local; break;
      case kSyrkOpSyrkx: ++stats.syrkx_local; break;
      case kSyrkOpEx: ++stats.ex_local; break;
      default: break;
    }
    RebuildSyrkSummaryLocked(&stats);
  } catch (...) {
  }
}

}  // namespace cublas
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_SYRK_STATS_H_
