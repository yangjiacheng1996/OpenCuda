// OpenCuda · cuBLAS · **her 族 Hermitian rank-update**（(C|Z)her{,_v2,_v2_64} 6 +
// (C|Z)her2{,_v2,_v2_64} 6 + (C|Z)her2k{,_v2,_v2_64} 6 + (C|Z)herk{,_v2,_v2_64} 6 +
// (C|Z)herkx{,_64} 4 + CherkEx{,_64}/Cherk3mEx{,_64} 4 —— 32 符号）准入拒绝的
// per-reason 计数（纯观测 · SA-0132）
//
// ── 这个文件解决什么问题 ──────────────────────────────────────────────────────
//
//   SA-0132 给 her 族 32 个 W 符号加强定义（阶段 3 批 8）：
//   * (C|Z)her{,_v2,_v2_64}（6）+ (C|Z)her2{,_v2,_v2_64}（6）—— 向量 rank-update，
//     **原地更新 A**（her α real / her2 α complex；无 β）；
//   * (C|Z)her2k{,_v2,_v2_64}（6，α complex β real）+ (C|Z)herk{,_v2,_v2_64}（6，
//     α/β real）+ (C|Z)herkx{,_64}（4，α complex β real 单项）+ CherkEx{,_64}/
//     Cherk3mEx{,_64}（4，**仅 C 型** —— α/β real float*；混合精度扩展文档
//     §2.8.16/17 同款：(C_32F→C_32F) 本地 ≡ Cherk_v2 逐位 / 其它组合转发 hybrid /
//     不支持组合官方 rc=15）。
//   * **cublasXt{Ch,Z}her{,2k,k,kx} 6 个排除** = SA-0103 §3.4-a 范围尾政策
//     （多 GPU 编排超出单卡目标平台；trsm/symm-hemm/syrk/trmm 先例）—— 不动。
//   * 签名：her v2 = (handle, uplo, n, alpha*[real], x, incx, A, lda)；
//     her2 v2 = (handle, uplo, n, alpha*[complex], x, incx, y, incy, A, lda)；
//     her2k/herkx v2 = (handle, uplo, trans, n, k, alpha*, A, lda, B, ldb, beta*, C, ldc)；
//     herk v2 = (handle, uplo, trans, n, k, alpha*[real], A, lda, beta*[real], C, ldc)；
//     Ex = (handle, uplo, trans, n, k, alpha*[real float*], A(void*), Atype, lda,
//     beta*[real float*], C(void*), Ctype, ldc)；v1 base（her/her2/herk/her2k 8 个）
//     = char uplo/trans、alpha/beta 传值、无 handle、void 返回、默认流。
//   * 本地路径 = **新内核 her_kernel.cu**（10 入口 = 5 op × {c32,z64}；
//     一输出元素一线程 grid-stride；**只写 uplo 三角，另一三角不读不写不动**；
//     **对角 im 强制 +0（α≠0 路径）**；**α==0 短路**（her/her2 A 不动 / 矩阵 op
//     β==0 写零 / β≠0 β·C 原样）；固定序 → 跨运行逐位自洽）。
//   * 容差口径（沿 SA-0124~0131）：探针实测裕量（良态，~/sa0132/out/htol_*）
//     → C ≤1.3e-7 / Z ≤3.7e-16 → 单测容差 fp32（C）rtol=1e-5（≥77×）/
//     fp64（Z）rtol=1e-10（»1e5×）；3mEx 路径 Karatsuba 差 ~4.8e-8 同档覆盖；
//     **复数对照必须容差**（SA-0118 坑#2）；跨运行自洽 = 本地固定序逐位一致。
//   * 语义（全部 SA-0132 探针钉死，~/sa0132/probe/ + out/）：
//     - **公式**：her C=A+α·x·xᴴ（conj j 因子）；her2 A+α·x·yᴴ+conj(α)·y·xᴴ；
//       her2k α·op(A)op(B)ᴴ+conj(α)·op(B)op(A)ᴴ+βC；herk α·op(A)op(A)ᴴ+βC；
//       herkx α·op(A)op(B)ᴴ+βC（**单项**）。op(A)：trans=N → A（n×k@lda）；
//       **trans=C ≡ T → 共轭转置（conj camp —— ≠ syrk 族无共轭！hkt 探针
//       T≡C 逐位）**（k×n@lda）。
//     - **对角虚部**：α≠0 → 结果对角 im := +0.0（bitwise；**即使数学非实也强制**
//       —— hdiag_C_hkx_nonreal (2,-2)→(2,0)；β·C 对角 im 也清零）；α==0 →
//       her/her2 A 不动（x/y 不读）；矩阵 op β==0 写零 / β≠0 β·C 原样（对角 im
//       保留 —— hdiag breal (5,777)→(5,777)）。
//     - **β 状态机**：β 项存在 ⟺ β ≠ 精确零（**NaN → 存在 → 朴素 NaN** —— β 实
//       标量但矩阵复数 → 分支跟矩阵元素类型；inf → 存在）。β==0 → C 不读。
//     - **lda/ldb/ldc/incx**：trans=N lda≥max(1,n) / trans=C/T lda≥max(1,k)；
//       ldb 同 A；ldc≥max(1,n)；incx/incy≥1（违规官方 rc=7 XERBLA param 号
//       deg 探针逐族实证：uplo=1/trans=2/n=2|3/k=4/lda=7/ldb=9/ldc=10(herk)|
//       12(h2k,hkx)/incx=5 —— **handle 不计**）。
//     - **n/k 边界**：n=0/k=0 官方 rc=0（no-op / β 项语义）；<0 rc=7 → 全转发。
//     - **NULL 形态**：handle → rc=1；alpha/beta/C → rc=7 同步拒；x/y/A/B(矩阵)
//       → rc=0 + 异步 fault 700（her 的 NULL A 例外：rc=0 干净 —— 逐参数 deg/
//       null 探针实证）。
//     - **混叠**：矩阵 op C==A/C==B 官方静默损坏（e=1.0）→ 转发忠实；her/her2
//       x⊂A 重叠官方正确但本内核竞态 → 范围重叠检测转发。
//     - **v1 legacy（8 个）**：char uplo 'l/L/u/U'、trans 'n/N/t/T/c/C'；
//       alpha/beta **传值**；无 handle；void 返回；默认流。非法 char → 官方
//       XERBLA no-op C 不变（v1deg 探针）→ 转发。v1 不毒化（v1pois 探针 sanity
//       = fp 噪声）。v1 ≡ v2 逐位（v1sem 探针 ×4 op ×2T）。
//     - **_v2_64 ≡ v2 逐位**（hvar64 探针 ×5 op ×2T）。**Ex_64 ≡ Ex 逐位**。
//     - **Ex 准入**：Atype==CUDA_C_32F ∧ Ctype==CUDA_C_32F → 本地（cuComplex 内核
//       ≡ Cherk_v2 逐位 —— hex_c32f 探针钉死）；其它组合（含 C_8I —— rc=0 支持
//       但布局未钉死，observed=0 不本地化）→ 转发 + ex_type 计数（hybrid 正常面
//       —— 沿 SA-0116/0129 先例）。不支持组合官方 rc=15 NOT_SUPPORTED（转发忠实）。
//       3mEx 本地 = 标准复数 herk（Karatsuba 数值差 ~4.8e-8 —— hex_3m 探针；
//       算法变体非语义变体 —— 报告如实申报）。
//   与 SA-0097/0105/0111~0131 同款动机：「自研路径为什么没被走到」只能推断为
//   准入转发、无法定位是哪条判据拒的 → 每条判据一个计数器。
//
// ── 红线（本文件只加观测）──────────────────────────────────────────────────────
//
//   * 计数**绝不影响**准入判定、转发行为与返回值；
//   * 每条判据一个计数器：拒绝即对应计数 +1，放行不计（准入通过单独计入 local；
//     c/z 两类型各一个 local 计数 + her/her2/her2k/herk/herkx/ex 六操作各一个
//     local 计数 —— 单测路由证明；Ex/3mEx 只贡献 c 与 ex）。
//
// ── 枚举的稳定性（对外契约，与 cublas_syrk_stats.h 同款）──
//
//   * 数值**只追加不改动**：新判据的新原因加在 kHerRejectReasonCount 之前；
//   * 外部工具用 opencuda_cublas_her_reject_count(int) 按数值取计数，
//     用 opencuda_cublas_her_reject_summary() 拿「名字=数值」的一行摘要。
//
// ── 检查顺序（首个拒绝即计数，短路语义；= 枚举顺序）────────────────────────────
//
//   null_handle → null_pointer → uplo_invalid → trans_invalid → shape_nonpositive →
//   incx_invalid → leading_dim → dim_too_large → pointer_mode → stream → aliasing →
//   ex_type → driver_launch
//
//   ⚠ driver_launch 不是「准入拒绝」而是「本地路径执行失败」（入队/启动中途）：
//   启动失败可能已部分入队 → 绝不转发。列进同一套计数器只为归因完整。
//
// ── 官方行为锚点（2026-12-15 实测，~/sa0132/out/，一进程一 case）───────────────
//
//   * deg/null 探针逐参数 rc + sync rc + XERBLA param 号（stderr 行）实证 ——
//     锚点数据落盘后在交付报告 §2 汇总（此处只列已钉死的关键项）。
//   * 无当前上下文（启动器 kGemmNoContext）→ 转发放行、**不计原因**（沿
//     SA-0117~0131 先例：环境状态不是准入拒绝）。

#ifndef OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_HER_STATS_H_
#define OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_HER_STATS_H_

#include <mutex>
#include <string>

namespace opencuda {
namespace cublas {

// 哨兵：「还没记下任何原因」（准入通过或外部传错）。
constexpr int kHerRejectNone = -1;

// 准入拒绝原因（顺序 = 检查顺序；只追加不改动 —— 见文件头）。
enum HerRejectReason {
  kHerRejectNullHandle = 0,   // v2/_v2_64/ex handle == nullptr（官方 rc=1 不崩 → 转发）
  kHerRejectNullPointer,      // alpha / beta / A / B / C / x / y 任一 nullptr（官方 rc
                              // 形态逐参数 null 探针实证 —— 同步拒 rc=7 vs 异步 fault
                              // 700 不同；her 的 NULL A 例外 rc=0 干净；转发忠实）
  kHerRejectUploInvalid,      // uplo ∉ {L, U}（含 FULL=2/非法 —— 官方 rc=7 XERBLA
                              // 「param 1」；deg 探针）
  kHerRejectTransInvalid,     // trans ∉ {N, T, C}（官方 rc=7 XERBLA「param 2」；
                              // **T 与 C 都接受且 ≡ 共轭**（hkt 探针 T≡C 逐位）→
                              // 归一 1 本地准入）
  kHerRejectShapeNonPositive, // n <= 0 或 k <= 0（官方 n=0 no-op / k=0 β 项语义、
                              // <0 rc=7 —— deg 探针实证后转发）
  kHerRejectIncxInvalid,      // incx/incy < 1（=0 官方 rc=7 XERBLA「param 5」；
                              // <0 官方接受但读取模式非朴素 —— hinc0/hnegincx 探针；
                              // 都不本地）
  kHerRejectLeadingDim,       // lda/ldb/ldc 不足（trans=N lda≥n / T/C lda≥k；ldc≥n；
                              // 官方 rc=7 XERBLA param 7/9/10(herk)|12(h2k,hkx)
                              // deg 探针逐族实证）
  kHerRejectDimTooLarge,      // 维度 / A·B·C·x·y 跨度 > INT32_MAX（内核 int 形参
                              // UB 防线；_64 变体超位转发）
  kHerRejectPointerMode,      // pointer mode != HOST（DEVICE → 转发；hybrid 正常面，
                              // 非 EP —— hptr 探针官方 DEVICE 与 HOST 逐位一致 ×10）
  kHerRejectStream,           // 公开 getter 读不到 stream
  kHerRejectAliasing,         // 矩阵 op C==A/C==B（官方静默损坏 → 转发忠实）；
                              // her/her2 x/y 与 A 范围重叠（官方正确但本内核竞态
                              // —— halias 探针；转发 = 官方结果语义无损）
  kHerRejectExType,           // Ex/3mEx 的 Atype/Ctype 组合 ≠ (C_32F, C_32F) → 转发
                              // （hybrid 正常面 —— 沿 SA-0116/0129 先例；C_8I 官方
                              // rc=0 支持但布局未钉死、observed=0 不本地化；不支持
                              // 组合官方 rc=15）
  kHerRejectDriverLaunch,     // 内核启动失败（可能已部分入队 → 绝不转发）

  // 哨兵 = 原因总数（新原因加在这一行**之前**，数值只追加不改动）。
  kHerRejectReasonCount,
};

// 原因名（与枚举同序；索引 = 枚举值）。越界返回 "unknown"。
inline const char* HerRejectReasonName(int reason) {
  static const char* const kNames[] = {
      "null_handle",
      "null_pointer",
      "uplo_invalid",
      "trans_invalid",
      "shape_nonpositive",
      "incx_invalid",
      "leading_dim",
      "dim_too_large",
      "pointer_mode",
      "stream",
      "aliasing",
      "ex_type",
      "driver_launch",
  };
  if (reason < 0 || reason >= kHerRejectReasonCount) {
    return "unknown";
  }
  return kNames[reason];
}

// ── 共享计数体（形态与 cublas_syrk_stats.h 同款 + 分操作计数）──────────────────

struct HerStats {
  std::mutex mutex;
  unsigned long long reject[kHerRejectReasonCount] = {};
  unsigned long long local = 0;        // 准入通过、进入本地路径的总次数
  unsigned long long c_local = 0;      // 其中 C 类型（cuComplex；含 Ex/3mEx）
  unsigned long long z_local = 0;      // 其中 Z 类型（cuDoubleComplex）
  unsigned long long her_local = 0;    // 其中 her 操作（v1/v2/_v2_64）
  unsigned long long her2_local = 0;   // 其中 her2 操作（v1/v2/_v2_64）
  unsigned long long her2k_local = 0;  // 其中 her2k 操作（v1/v2/_v2_64）
  unsigned long long herk_local = 0;   // 其中 herk 操作（v1/v2/_v2_64）
  unsigned long long herkx_local = 0;  // 其中 herkx 操作（v2/_64）
  unsigned long long ex_local = 0;     // 其中 Ex 操作（CherkEx{,_64} + Cherk3mEx{,_64}）
  std::string summary;                 // 「name=count;...;local=N」一行摘要（缓存）
};

inline HerStats& HerStatsRef() {
  static HerStats* stats = new HerStats();
  return *stats;
}

// 重建摘要（调用方必须持锁）。
inline void RebuildHerSummaryLocked(HerStats* stats) {
  std::string out;
  for (int reason = 0; reason < kHerRejectReasonCount; ++reason) {
    if (reason > 0) {
      out += ';';
    }
    out += HerRejectReasonName(reason);
    out += '=';
    out += std::to_string(stats->reject[reason]);
  }
  out += ";local=";
  out += std::to_string(stats->local);
  stats->summary = std::move(out);
}

// 记一次准入拒绝（reason 越界则丢弃 —— 防御，正常路径不会越界）。
inline void NoteHerReject(int reason) {
  if (reason < 0 || reason >= kHerRejectReasonCount) {
    return;
  }
  try {
    HerStats& stats = HerStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.reject[reason];
    RebuildHerSummaryLocked(&stats);
  } catch (...) {
  }
}

// 类型标识（local 计数分类型；her 族仅 C/Z；Ex/3mEx 只贡献 c）。
enum HerTypeFam { kHerTC = 0, kHerTZ };

// 操作标识（local 计数分操作）。
enum HerOpFam { kHerOpHer = 0, kHerOpHer2, kHerOpHer2k, kHerOpHerk, kHerOpHerkx, kHerOpEx };

// 记一次准入通过（type + op 分类型；local = 总数）。任何异常都不许影响行为。
inline void NoteHerLocal(int type, int op) {
  try {
    HerStats& stats = HerStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.local;
    switch (type) {
      case kHerTC: ++stats.c_local; break;
      case kHerTZ: ++stats.z_local; break;
      default: break;
    }
    switch (op) {
      case kHerOpHer: ++stats.her_local; break;
      case kHerOpHer2: ++stats.her2_local; break;
      case kHerOpHer2k: ++stats.her2k_local; break;
      case kHerOpHerk: ++stats.herk_local; break;
      case kHerOpHerkx: ++stats.herkx_local; break;
      case kHerOpEx: ++stats.ex_local; break;
      default: break;
    }
    RebuildHerSummaryLocked(&stats);
  } catch (...) {
  }
}

}  // namespace cublas
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_HER_STATS_H_