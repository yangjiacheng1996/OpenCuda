// OpenCuda · cuBLAS · 经典 **matvec 标准格式族**（symv / trmv / gbmv × {v1 base,
// _v2, _v2_64} —— 34 符号）准入拒绝的 per-reason 计数（纯观测 · SA-0120）
//
// ── 这个文件解决什么问题 ──────────────────────────────────────────────────────
//
//   SA-0120 给 V1 L2 matvec 标准格式 34 个 W 符号加强定义（阶段 1 批次 1/3）：
//   * symv 10：Ssymv{,_v2,_v2_64} Dsymv{,_v2,_v2_64} Csymv{_v2,_v2_64}
//     Zsymv{_v2,_v2_64}（C/Z 的 v1 base 不在 W 面 —— legacy cublas.h 只声明
//     S/D symv；full_surface W 行实核）。
//   * trmv 12：(S|D|C|Z)trmv{,_v2,_v2_64}（**无 alpha/beta** —— 签名异于 gemv/symv）。
//   * gbmv 12：(S|D|C|Z)gbmv{,_v2,_v2_64}。
//   * 本地路径 = **新内核 matvec_std_kernel.cu**（3 族 × 4 类型 = 12 入口 +
//     trmv copy ×4；block-per-output + 固定树归约 → 跨运行逐位自洽）。
//     symv/gbmv 有 alpha/beta（状态机逐族不同，见下）；trmv 无标量 + in-place
//     固有 → 两阶段（copy x→scratch + compute）。
//   * 容差口径（matvec = BLAS-2 矩阵运算惯例，沿 SA-0118 gemv）：探针实测裕量
//     symv S 6.1e-8 / D 1.3e-15 / C 1.6e-7；trmv S 1.5e-7 / C 6.8e-7；
//     gbmv S 5.8e-8 / C 2.0e-7 → 单测容差 fp32 rtol=1e-5（≥15×）/ fp64
//     rtol=1e-10（»1000×）；**复数对照必须容差**（SA-0118 坑#2：官方 C 族
//     gemv 有跨进程 1-ulp 抖动 —— 本族 det 探针 S 三族 5/5 逐位稳定，但复数
//     对照一律容差，不赌）；跨运行自洽 = 本地固定序逐位一致（单测断言）。
//   * 状态机（逐族探针钉死 —— **三族互不相同，且都 ≠ gemv/hpmv**；SA-0118
//     坑#1 / SA-0119 教训的家族内延续）：
//     - symv：alpha==0 **也恒读 A/x**（0·NaN 传播）；beta==0 不读 y；
//       a0b0（clean）→ y = 0·acc = 0。
//     - gbmv：(alpha==0 ∧ beta≠0) → **不读 A/x**（y = beta·y）；其余恒读 A/x；
//       beta≠0 才读 y；a0b0 → y = 0·acc（NaN 传播）。
//     - trmv：无标量 → 无状态机；全量覆写（y 只写不读）。
//     与 gemv（alpha==0 短路 A/x）、hpmv（beta==0 恒读 A/x）都不同 —— 三个
//     不同的状态机。内核逐族复刻（observable 逐组合单测断言）。
//   与 SA-0097/0105/0111~0119 同款动机：「自研路径为什么没被走到」只能推断为
//   准入转发、无法定位是哪条判据拒的 → 每条判据一个计数器。
//
// ── 红线（本文件只加观测）──────────────────────────────────────────────────────
//
//   * 计数**绝不影响**准入判定、转发行为与返回值；
//   * 每条判据一个计数器：拒绝即对应计数 +1，放行不计（准入通过单独计入 local；
//     symv/trmv/gbmv 三族 + s/d/c/z 四类型各一个 local 计数 —— 单测路由证明）。
//
// ── 枚举的稳定性（对外契约，与 cublas_gemv_stats.h 同款）───────────────────────
//
//   * 数值**只追加不改动**：新判据的新原因加在 kMatvecStdRejectReasonCount 之前；
//   * 外部工具用 opencuda_cublas_matvecstd_reject_count(int) 按数值取计数，
//     用 opencuda_cublas_matvecstd_reject_summary() 拿「名字=数值」的一行摘要。
//
// ── 检查顺序（首个拒绝即计数，短路语义；= 枚举顺序）────────────────────────────
//
//   null_handle → null_pointer → uplo_invalid → trans_unsupported → diag_invalid →
//   shape_nonpositive → inc_not_one → band_invalid → leading_dim → dim_too_large →
//   inplace → device_mode → stream → driver_launch
//
//   各族实际经过的子集：
//   * symv：①②③⑥⑦⑨⑩⑪⑫⑬（无 trans/diag/band；⑪ inplace = x==y 转发）。
//   * trmv：①②③④⑤⑥⑦⑨⑩⑬（**无 ⑪** —— in-place 是固有模式，内核 scratch
//     两阶段本地支持；**无 ⑫** —— 无标量 → 指针模式无关，DEVICE 模式也本地）。
//   * gbmv：①②④⑥⑦⑧⑨⑩⑪⑫⑬（无 uplo/diag；⑧ band = kl/ku < 0）。
//   ⚠ driver_launch 不是「准入拒绝」而是「本地路径执行失败」（入队/启动中途）：
//   启动失败可能已部分入队 → 绝不转发。列进同一套计数器只为归因完整。
//
// ── 官方行为锚点（2026-12-10 实测，~/sa0120/probe/ + out/，一进程一 case）──────
//
//   * NULL handle（仅 v2）：**三族都 rc=1 不崩**（nullhandle_symv/trmv/gbmv
//     逐族探针 —— 与 SA-0119 混合 gemv 的段错误不同！但逐族探过、不外推）→ 转发。
//   * NULL 数据指针：**三族都 rc=0 no-op**（deg_symv/trmv/gbmv null_x —— 与
//     gemv 的 rc=7 不同！）→ 转发（沿 SA-0117 纪律不进共享套件）。
//   * n=0 / m=0 / n=0：rc=0 no-op（deg_* n0/m0）→ 转发（可进共享套件）。
//   * incx/incy ≠ 1：**三族都 rc=0 且 no-op**（deg_symv incx2/incy2 changed=0；
//     deg_trmv/gbmv incx2 同 —— 与 gemv 的「任意步长正确」不同！官方静默忽略）
//     → 转发；共享套件只断言 rc + 计数（不钉 no-op quirk 的 y 值）。
//   * incx=0：rc=7（deg_symv incx0 —— XERBLA；cuBLAS 文档 §2.6.1 错误表
//     「incx == 0 or incy == 0 → INVALID_VALUE」）→ 转发。
//   * uplo 非法（含 CUBLAS_FILL_MODE_FULL=2）：**三族都 rc=7 XERBLA**（deg_*
//     uplo7/uplo2_full —— 与 gemv 的 trans 不校验不同！）→ 转发；套件只断言
//     rc + 计数（不钉 y quirk）。
//   * trans 非法（=7）：trmv/gbmv rc=7 XERBLA（deg_trmv trans7 / deg_gbmv
//     trans7）；复数 trans=C = 共轭转置（sem_trmv C trans=C e_conj=0 /
//     sem_gbmv_cb C C e_conj=0 + imp_gbmv_ccplx 虚部符号）—— 内核不表达共轭
//     → 转发（沿 SA-0118/0119 先例；实数 C 官方按 T 也转发，SA-0021 先例）。
//   * diag 非法（=7）：trmv rc=7 XERBLA（deg_trmv diag7）。cuBLAS diag 只有
//     NON_UNIT/UNIT 两值（library_types.h 实核 —— **无 LAPACK 的 'D'**；v1
//     char 'd'/'D' → XERBLA no-op，v1_trmv diag=d/D 探针）。
//   * lda < n（symv/trmv）/ lda < kl+ku+1（gbmv）：rc=7（deg_* lda_bad /
//     deg_gbmv lda_small —— cuBLAS 文档错误表「lda < kl+ku+1 → INVALID_VALUE」）
//     → 转发（可进共享套件）。
//   * kl < 0 / ku < 0（gbmv）：rc=7（deg_gbmv kl_neg/ku_neg —— 文档错误表）
//     → 转发。
//   * DEVICE 指针模式：symv/gbmv 官方工作正确（devmode_symv/gbmv rc=0 ——
//     **设备标量缓冲**，SA-0117 坑#2 纪律）→ 沿 d3 政策一律转发。trmv 无标量
//     → 指针模式无关 → 本地不查（DEVICE 模式也本地；单测验证）。
//   * in-place（x==y）：官方三族都正确（sem_trmv 8 组合 in-place / inplace_symv_fix
//     / sem_gbmv S inplace 全 PASS）→ symv/gbmv 本地准入拒绝（x==y → 转发；
//     block-per-output 内核读 x 写 y 有跨 block 竞态）；trmv in-place 固有 →
//     内核 scratch 两阶段本地支持（n ≤ 262144）。
//   * v1 legacy：char uplo 'l'/'L'/'u'/'U' 都工作（v1_symv_fix 4 全 PASS）；
//     trmv char uplo/trans/diag ∈ {n,N,u,U,t,T}（v1_trmv_fix l/n/n + U/T/U
//     PASS；'d'/'D' → XERBLA no-op）；gbmv 'n' 工作（v1_gbmv PASS）。官方 v1
//     毒化共享堆（SA-0111~0117 纪律）→ 单测不调官方 v1（CPU 参照）；v1 本地
//     路径 = 内核异步（v1sync2 先例）。
//   * gbmv 布局（cuBLAS 文档 §2.6.1 + 脉冲探针 imp_gbmv_n/t/tns/ccplx 钉死）：
//     A 恒 m×n（**非 netlib 的 trans 换维**）；slot = ku+(i-j)+j*lda；band
//     i-j ∈ [-ku, kl]；trans=T/C → x 长 m、y 长 n；C = 共轭。
//   * 无当前上下文（启动器 kGemmNoContext）→ 转发放行、**不计原因**（沿
//     SA-0117 hpmv / SA-0118 gemv 先例：环境状态不是准入拒绝）。

#ifndef OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_MATVEC_STD_STATS_H_
#define OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_MATVEC_STD_STATS_H_

#include <mutex>
#include <string>

namespace opencuda {
namespace cublas {

// 哨兵：「还没记下任何原因」（准入通过或外部传错）。
constexpr int kMatvecStdRejectNone = -1;

// 准入拒绝原因（顺序 = 检查顺序；只追加不改动 —— 见文件头）。
enum MatvecStdRejectReason {
  kMatvecStdRejectNullHandle = 0,    // v2 handle == nullptr（三族官方都 rc=1 不崩）
  kMatvecStdRejectNullPointer,       // alpha/beta/A/x/y（或 trmv 的 A/x）任一 nullptr
                                     // （三族官方 rc=0 no-op —— 与 gemv 的 rc=7 不同）
  kMatvecStdRejectUploInvalid,       // uplo ∉ {L, U}（含 FULL=2/非法 —— 三族官方
                                     // 都 rc=7 XERBLA；与 gemv 的 trans 不校验不同）
  kMatvecStdRejectTransUnsupported,  // trans ∉ {N, T}（复数 C=共轭转置内核不表达；
                                     // 实数 C=按 T 但沿先例转发；非法枚举官方 rc=7）
  kMatvecStdRejectDiagInvalid,       // trmv diag ∉ {NON_UNIT, UNIT}（官方 rc=7；
                                     // cuBLAS 无 'D'）
  kMatvecStdRejectShapeNonPositive,  // n <= 0（symv/trmv）/ m <= 0 || n <= 0（gbmv）
                                     // （官方 rc=0 no-op）
  kMatvecStdRejectIncNotOne,         // incx != 1（symv/gbmv 还查 incy）—— 官方
                                     // rc=0 且 no-op（与 gemv 的任意步长不同）
  kMatvecStdRejectBandInvalid,       // gbmv kl < 0 || ku < 0（官方 rc=7）
  kMatvecStdRejectLeadingDim,        // symv/trmv lda < n / gbmv lda < kl+ku+1（官方 rc=7）
  kMatvecStdRejectDimTooLarge,       // 维度 > INT32_MAX 或 A 跨度/scratch 超限
                                     // （trmv n > 262144 → scratch 装不下 → 转发）
  kMatvecStdRejectInplace,           // symv/gbmv x == y（官方正确支持 —— 但本地
                                     // block-per-output 内核有跨 block 竞态 → 转发）
  kMatvecStdRejectDeviceMode,        // DEVICE 指针模式（symv/gbmv；d3 政策一律
                                     // 转发；trmv 无标量不查）
  kMatvecStdRejectStream,            // v2 公开 getter 读不到 stream
  kMatvecStdRejectDriverLaunch,      // 内核启动失败（可能已部分入队 → 绝不转发）

  // 哨兵 = 原因总数（新原因加在这一行**之前**，数值只追加不改动）。
  kMatvecStdRejectReasonCount,
};

// 原因名（与枚举同序；索引 = 枚举值）。越界返回 "unknown"。
inline const char* MatvecStdRejectReasonName(int reason) {
  static const char* const kNames[] = {
      "null_handle",
      "null_pointer",
      "uplo_invalid",
      "trans_unsupported",
      "diag_invalid",
      "shape_nonpositive",
      "inc_not_one",
      "band_invalid",
      "leading_dim",
      "dim_too_large",
      "inplace",
      "device_mode",
      "stream",
      "driver_launch",
  };
  if (reason < 0 || reason >= kMatvecStdRejectReasonCount) {
    return "unknown";
  }
  return kNames[reason];
}

// ── 共享计数体（形态与 cublas_gemv_stats.h 同款）──────────────────────────────

struct MatvecStdStats {
  std::mutex mutex;
  unsigned long long reject[kMatvecStdRejectReasonCount] = {};
  unsigned long long local = 0;        // 准入通过、进入本地路径的总次数
  unsigned long long symv_local = 0;   // 其中 symv 族
  unsigned long long trmv_local = 0;   // 其中 trmv 族
  unsigned long long gbmv_local = 0;   // 其中 gbmv 族
  unsigned long long s_local = 0;      // 其中 S 类型（fp32）
  unsigned long long d_local = 0;      // 其中 D 类型（fp64）
  unsigned long long c_local = 0;      // 其中 C 类型（cuComplex）
  unsigned long long z_local = 0;      // 其中 Z 类型（cuDoubleComplex）
  std::string summary;                 // 「name=count;...;local=N」一行摘要（缓存）
};

inline MatvecStdStats& MatvecStdStatsRef() {
  static MatvecStdStats* stats = new MatvecStdStats();
  return *stats;
}

// 重建摘要（调用方必须持锁）。
inline void RebuildMatvecStdSummaryLocked(MatvecStdStats* stats) {
  std::string out;
  for (int reason = 0; reason < kMatvecStdRejectReasonCount; ++reason) {
    if (reason > 0) {
      out += ';';
    }
    out += MatvecStdRejectReasonName(reason);
    out += '=';
    out += std::to_string(stats->reject[reason]);
  }
  out += ";local=";
  out += std::to_string(stats->local);
  stats->summary = std::move(out);
}

// 记一次准入拒绝（reason 越界则丢弃 —— 防御，正常路径不会越界）。
inline void NoteMatvecStdReject(int reason) {
  if (reason < 0 || reason >= kMatvecStdRejectReasonCount) {
    return;
  }
  try {
    MatvecStdStats& stats = MatvecStdStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.reject[reason];
    RebuildMatvecStdSummaryLocked(&stats);
  } catch (...) {
  }
}

// 族标识（local 计数分族）。
enum MatvecStdFamily { kMatvecStdFamSymv = 0, kMatvecStdFamTrmv, kMatvecStdFamGbmv };
// 类型标识（local 计数分类型）。
enum MatvecStdTypeFam { kMatvecStdTS = 0, kMatvecStdTD, kMatvecStdTC, kMatvecStdTZ };

// 记一次准入通过（family + type 分族；local = 总数）。任何异常都不许影响行为。
inline void NoteMatvecStdLocal(int family, int type) {
  try {
    MatvecStdStats& stats = MatvecStdStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.local;
    switch (family) {
      case kMatvecStdFamSymv: ++stats.symv_local; break;
      case kMatvecStdFamTrmv: ++stats.trmv_local; break;
      case kMatvecStdFamGbmv: ++stats.gbmv_local; break;
      default: break;
    }
    switch (type) {
      case kMatvecStdTS: ++stats.s_local; break;
      case kMatvecStdTD: ++stats.d_local; break;
      case kMatvecStdTC: ++stats.c_local; break;
      case kMatvecStdTZ: ++stats.z_local; break;
      default: break;
    }
    RebuildMatvecStdSummaryLocked(&stats);
  } catch (...) {
  }
}

}  // namespace cublas
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_MATVEC_STD_STATS_H_