// OpenCuda · cuBLAS · 经典 **rank-k update 族**（ger/gerc/geru/syr/syr2/hpr/
// hpr2 × {v1 base, _v2, _v2_64} —— 50 符号）准入拒绝的 per-reason 计数
// （纯观测 · SA-0121）
//
// ── 这个文件解决什么问题 ──────────────────────────────────────────────────────
//
//   SA-0121 给 V1 L2 rank-k update 50 个 W 符号加强定义（阶段 1 批次 2/3）：
//   * ger 6：cublas{S,D}ger{,_v2,_v2_64}（rank-1，实数）。
//   * gerc 6 / geru 6：cublas{C,Z}gerc{,_v2,_v2_64} / cublas{C,Z}geru{,_v2,_v2_64}
//     （gerc：A += alpha·x·conj(y)ᵀ；geru v2：A += alpha·conj(x)·yᵀ）。
//     **v1 geru 无共轭（= ger 语义）** —— v1 legacy 怪癖，探针钉死
//     （v1 geru_z_dump：x=1+2i,y=1+i → 官方 = x·y = -1+3i，非 conj(x)·y）。
//   * syr 10 / syr2 10：cublas{S,D}{syr,syr2}{,_v2,_v2_64}（6+6）+
//     cublas{C,Z}{syr,syr2}{_v2,_v2_64}（4+4；C/Z 的 v1 base 不在 W 面 ——
//     legacy cublas.h 只声明 S/D syr/syr2，full_surface W 行实核）。
//   * hpr 6 / hpr2 6：cublas{C,Z}hpr{,_v2,_v2_64} / cublas{C,Z}hpr2{,_v2,_v2_64}
//     （**packed** 存储，无 lda 形参；hpr alpha **实数** / hpr2 alpha 复数；
//     对角虚部强制 0 —— 探针 + 文档 §2.6.22 双证）。
//   * 本地路径 = **新内核 update_rankk_kernel.cu**（16 入口：ger ×4 + syr ×4 +
//     syr2 ×4 + hpr ×2 + hpr2 ×2；元素级无归约 → ger grid-stride / 其余
//     column-per-block；每元素恰一线程读改写 → 无跨元素竞态）。
//   * **FMA 结构逐族钉死（实数族逐位口径）**：ger = fma(alpha*x, y, A)；
//     syr = fma(alpha, x*x, A)；syr2 = 嵌套 fma —— 探针 100% 命中（3072/3072
//     ×3 + 528/528 ×2）。**三族结构互不相同** —— 逐族扫描，不可外推。
//     复数 / hpr / hpr2 = 容差口径（SA-0118 坑#2：复数对照必须容差）。
//   * **状态机（五族逐族探针钉死 —— 恰好一致）**：alpha==0 → A/AP 完全不动
//     （不读 x/y、不写）。与 matvec symv（恒读）不同！与 gemv（短路）同侧。
//   与 SA-0097/0105/0111~0120 同款动机：「自研路径为什么没被走到」只能推断为
//   准入转发、无法定位是哪条判据拒的 → 每条判据一个计数器。
//
// ── 红线（本文件只加观测）──────────────────────────────────────────────────────
//
//   * 计数**绝不影响**准入判定、转发行为与返回值；
//   * 每条判据一个计数器：拒绝即对应计数 +1，放行不计（准入通过单独计入 local；
//     七族 + s/d/c/z 四类型各一个 local 计数 —— 单测路由证明）。
//
// ── 枚举的稳定性（对外契约，与 cublas_matvecstd_stats.h 同款）──────────────────
//
//   * 数值**只追加不改动**：新判据的新原因加在 kRankUpdRejectReasonCount 之前；
//   * 外部工具用 opencuda_cublas_rankkupd_reject_count(int) 按数值取计数，
//     用 opencuda_cublas_rankkupd_reject_summary() 拿「名字=数值」的一行摘要。
//
// ── 检查顺序（首个拒绝即计数，短路语义；= 枚举顺序）────────────────────────────
//
//   null_handle → null_pointer → uplo_invalid → shape_nonpositive → inc_not_one →
//   leading_dim → dim_too_large → alias → device_mode → stream → driver_launch
//
//   各族实际经过的子集：
//   * ger/gerc/geru：①②④⑤⑥⑦⑧⑨⑩⑪（无 uplo/leading_dim 之外…ger 有 lda：
//     ①②④⑤⑥⑦⑧⑨⑩⑪ —— ⑥ = m,n>0；⑤ = incx,incy==1；⑥ leading_dim = lda>=m）。
//   * syr/syr2：①②③④⑤⑥⑦⑧⑨⑩⑪（③ uplo∈{L,U}；⑥ leading_dim = lda>=n）。
//   * hpr/hpr2：①②③④⑤⑦⑧⑨⑩⑪（**无 ⑥** —— packed 无 lda 形参）。
//   ⚠ driver_launch 不是「准入拒绝」而是「本地路径执行失败」（入队/启动中途）：
//   启动失败可能已部分入队 → 绝不转发。列进同一套计数器只为归因完整。
//
// ── 官方行为锚点（2026-12-10 实测，~/sa0121/probe/ + out/，一进程一 case）──────
//
//   * NULL handle（仅 v2）：五族都 rc=1 不崩（deg_nullhandle 逐族探针）→ 转发。
//   * NULL 数据指针：五族都 **rc=0 no-op 但毒化后续 cublasCreate（rc=1）**
//     （poison_nulldata 逐族探针 —— SA-0120 坑#3 同款再现！）→ 转发；
//     **绝不进共享套件**。
//   * n=0 / m=0：rc=0 no-op（deg_* n0/m0）→ 转发（可进共享套件）。
//   * 负维度：rc=7 XERBLA（deg_ger neg_m / deg_syr neg_n —— 「parameter number
//     1/2 had an illegal value」）→ 转发。
//   * incx/incy ≠ 1：**rc=0 且正确计算（A_changed=1）** —— 官方接受任意步长
//     （与 matvec symv/gbmv/trmv 的「rc=0 no-op」**不同**！逐族探针纪律再现）；
//     本地内核只 inc=1 → 转发（步长正确性未单独钉 —— x 全同值分不出 stride；
//     如实标注）。incx=0 → rc=7 → 转发。
//   * uplo 非法（=7 / FULL=2）：四族（syr/syr2/hpr/hpr2）都 rc=7 XERBLA
//     （deg_* uplo7/uplofull）→ 转发。
//   * lda 不足（ger lda<m / syr,syr2 lda<n）：rc=7（deg_* lda_small/lda_zero）
//     → 转发。hpr/hpr2 无 lda。
//   * DEVICE 指针模式：五族官方都 rc=0 工作（deg_devicemode —— 设备标量缓冲，
//     SA-0117 坑#2 纪律）→ 沿 d3 政策一律转发。
//   * x==A 别名：官方 rc=0 接受（deg_alias）—— 本地内核有跨线程竞态
//     （x[i]=A(i,0) 被其他线程写）→ 准入转发（alias）。
//   * _v2_64 超位（n=2^40）：ger rc=7 / syr rc=7 / hpr rc=15（NOT_SUPPORTED）
//     → 转发（dim_too_large）。
//   * v1 legacy：char uplo 'l'/'L'/'u'/'U' 工作；'x' → XERBLA no-op
//     （v1 syr_uplo_bad/hpr_uplo_bad）。**v1 geru = ger（无共轭）**。官方 v1
//     毒化共享堆（SA-0111~0117 纪律）→ 单测不调官方 v1（CPU 参照）。
//
// ── packed 布局（SA-0120 坑#1/#10/#11 纪律：探针 + 文档双锚定）────────────────
//
//   lower（i>=j）：slot = i + j*(2n-j-1)/2；upper（i<=j）：slot = j(j+1)/2 + i
//   （0-based）。脉冲探针 4/4 命中（pulse_hpr C/Z × L/U，质数脉冲逐槽解码）+
//   cuBLAS 文档 §2.6.22/23 概念锚定（按列无间隙、n(n+1)/2、「对角虚部假定并
//   置零」原文）。**与 SA-0120 gbmv 的「cuBLAS ≠ netlib」相反：这里 cuBLAS ==
//   LAPACK 公式**（实测钉死，不凭记忆 —— 双锚定都做了）。

#ifndef OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_RANKUPD_STATS_H_
#define OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_RANKUPD_STATS_H_

#include <mutex>
#include <string>

namespace opencuda {
namespace cublas {

// 哨兵：「还没记下任何原因」（准入通过或外部传错）。
constexpr int kRankUpdRejectNone = -1;

// 准入拒绝原因（顺序 = 检查顺序；只追加不改动 —— 见文件头）。
enum RankUpdRejectReason {
  kRankUpdRejectNullHandle = 0,   // v2 handle == nullptr（五族官方都 rc=1 不崩）
  kRankUpdRejectNullPointer,      // alpha/A/x/y（或 hpr 的 AP）任一 nullptr（官方
                                  // rc=0 no-op 但毒化后续 create —— 绝不进套件）
  kRankUpdRejectUploInvalid,      // uplo ∉ {L, U}（syr/syr2/hpr/hpr2；含 FULL=2/
                                  // 非法 —— 官方 rc=7 XERBLA）
  kRankUpdRejectShapeNonPositive, // n <= 0（syr/syr2/hpr/hpr2）/ m <= 0 || n <= 0
                                  // （ger 族）（n=0 官方 rc=0 no-op；负数 rc=7）
  kRankUpdRejectIncNotOne,        // incx != 1（ger/syr2/hpr2 还查 incy）—— 官方
                                  // rc=0 且正确计算（与 matvec 的 no-op 不同！）；
                                  // 本地内核只 inc=1 → 转发。incx=0 官方 rc=7
  kRankUpdRejectLeadingDim,       // ger lda < m / syr,syr2 lda < n（官方 rc=7；
                                  // hpr/hpr2 无 lda 不查）
  kRankUpdRejectDimTooLarge,      // 维度 > INT32_MAX 或 A 跨度 / packed 长度
                                  // n(n+1)/2 超 INT32_MAX（_64 变体超位 → 转发）
  kRankUpdRejectAlias,            // x == A 或 y == A（官方 rc=0 接受；本地内核
                                  // 有跨线程竞态 —— x[i]=A(i,0) 被其他线程写）
  kRankUpdRejectDeviceMode,       // DEVICE 指针模式（五族官方都工作；d3 政策
                                  // 一律转发）
  kRankUpdRejectStream,           // v2 公开 getter 读不到 stream
  kRankUpdRejectDriverLaunch,     // 内核启动失败（可能已部分入队 → 绝不转发）

  // 哨兵 = 原因总数（新原因加在这一行**之前**，数值只追加不改动）。
  kRankUpdRejectReasonCount,
};

// 原因名（与枚举同序；索引 = 枚举值）。越界返回 "unknown"。
inline const char* RankUpdRejectReasonName(int reason) {
  static const char* const kNames[] = {
      "null_handle",
      "null_pointer",
      "uplo_invalid",
      "shape_nonpositive",
      "inc_not_one",
      "leading_dim",
      "dim_too_large",
      "alias",
      "device_mode",
      "stream",
      "driver_launch",
  };
  if (reason < 0 || reason >= kRankUpdRejectReasonCount) {
    return "unknown";
  }
  return kNames[reason];
}

// ── 共享计数体（形态与 cublas_matvecstd_stats.h 同款）──────────────────────────

struct RankUpdStats {
  std::mutex mutex;
  unsigned long long reject[kRankUpdRejectReasonCount] = {};
  unsigned long long local = 0;       // 准入通过、进入本地路径的总次数
  unsigned long long ger_local = 0;   // 其中 ger 族（含 v1 geru —— 无共轭）
  unsigned long long gerc_local = 0;  // 其中 gerc 族
  unsigned long long geru_local = 0;  // 其中 geru 族（v2；v1 geru 计入 ger）
  unsigned long long syr_local = 0;   // 其中 syr 族
  unsigned long long syr2_local = 0;  // 其中 syr2 族
  unsigned long long hpr_local = 0;   // 其中 hpr 族
  unsigned long long hpr2_local = 0;  // 其中 hpr2 族
  unsigned long long s_local = 0;     // 其中 S 类型（fp32）
  unsigned long long d_local = 0;     // 其中 D 类型（fp64）
  unsigned long long c_local = 0;     // 其中 C 类型（cuComplex）
  unsigned long long z_local = 0;     // 其中 Z 类型（cuDoubleComplex）
  std::string summary;                // 「name=count;...;local=N」一行摘要（缓存）
};

inline RankUpdStats& RankUpdStatsRef() {
  static RankUpdStats* stats = new RankUpdStats();
  return *stats;
}

// 重建摘要（调用方必须持锁）。
inline void RebuildRankUpdSummaryLocked(RankUpdStats* stats) {
  std::string out;
  for (int reason = 0; reason < kRankUpdRejectReasonCount; ++reason) {
    if (reason > 0) {
      out += ';';
    }
    out += RankUpdRejectReasonName(reason);
    out += '=';
    out += std::to_string(stats->reject[reason]);
  }
  out += ";local=";
  out += std::to_string(stats->local);
  stats->summary = std::move(out);
}

// 记一次准入拒绝（reason 越界则丢弃 —— 防御，正常路径不会越界）。
inline void NoteRankUpdReject(int reason) {
  if (reason < 0 || reason >= kRankUpdRejectReasonCount) {
    return;
  }
  try {
    RankUpdStats& stats = RankUpdStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.reject[reason];
    RebuildRankUpdSummaryLocked(&stats);
  } catch (...) {
  }
}

// 族标识（local 计数分族）。
enum RankUpdFamily {
  kRankUpdFamGer = 0,
  kRankUpdFamGerc,
  kRankUpdFamGera,  // geru（'u' 与保留字冲突风险 → 用 Gera 槽位名，值=geru）
  kRankUpdFamSyr,
  kRankUpdFamSyr2,
  kRankUpdFamHpr,
  kRankUpdFamHpr2,
};
// 类型标识（local 计数分类型）。
enum RankUpdTypeFam { kRankUpdTS = 0, kRankUpdTD, kRankUpdTC, kRankUpdTZ };

// 记一次准入通过（family + type 分族；local = 总数）。任何异常都不许影响行为。
inline void NoteRankUpdLocal(int family, int type) {
  try {
    RankUpdStats& stats = RankUpdStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.local;
    switch (family) {
      case kRankUpdFamGer: ++stats.ger_local; break;
      case kRankUpdFamGerc: ++stats.gerc_local; break;
      case kRankUpdFamGera: ++stats.geru_local; break;
      case kRankUpdFamSyr: ++stats.syr_local; break;
      case kRankUpdFamSyr2: ++stats.syr2_local; break;
      case kRankUpdFamHpr: ++stats.hpr_local; break;
      case kRankUpdFamHpr2: ++stats.hpr2_local; break;
      default: break;
    }
    switch (type) {
      case kRankUpdTS: ++stats.s_local; break;
      case kRankUpdTD: ++stats.d_local; break;
      case kRankUpdTC: ++stats.c_local; break;
      case kRankUpdTZ: ++stats.z_local; break;
      default: break;
    }
    RebuildRankUpdSummaryLocked(&stats);
  } catch (...) {
  }
}

}  // namespace cublas
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_RANKUPD_STATS_H_