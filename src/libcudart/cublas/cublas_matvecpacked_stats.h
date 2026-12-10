// OpenCuda · cuBLAS · 经典 **matvec packed/banded 族**（tbmv 三角 band / tpmv packed
// 三角 / sbmv 对称 band / hbmv Hermitian band / hemv Hermitian 满矩阵 × {v1 base,
// _v2, _v2_64} —— 42 符号）准入拒绝的 per-reason 计数（纯观测 · SA-0122）
//
// ── 这个文件解决什么问题 ──────────────────────────────────────────────────────
//
//   SA-0122 给 V1 L2 matvec packed/banded 42 个 W 符号加强定义（阶段 1 收官批）：
//   * tbmv 12：(S|D|C|Z)tbmv{,_v2,_v2_64}（**无 alpha/beta** —— x := op(A)·x in-place）。
//   * tpmv 12：(S|D|C|Z)tpmv{,_v2,_v2_64}（**无 alpha/beta**，packed 三角）。
//   * sbmv 6：{S,D}sbmv{,_v2,_v2_64}（对称 band）。
//   * hbmv 6 / hemv 6：(C|Z)hbmv/hemv{,_v2,_v2_64}（Hermitian；hemv = **满矩阵**
//     lda≥max(1,n) —— 非 packed/band，文档 §2.6.17 + 头文件实核）。
//   * 本地路径 = **新内核 matvec_packed_kernel.cu**（18 入口；tbmv/tpmv 经 scratch
//     两阶段，同 SA-0120 trmv）。
//   * 容差口径（matvec = BLAS-2 惯例，沿 SA-0120/0121）：探针实测裕量 tbmv S 3.5e-8 /
//     C 7.5e-9；tpmv S 3.4e-8；sbmv S 5.8e-8 / D 0；hbmv C 4.0e-8 / Z 0；
//     hemv C 3.4e-8 / Z 0 → 单测容差 fp32 rtol=1e-5（≥15×）/ fp64 rtol=1e-10（»1000×）；
//     **复数对照必须容差**（SA-0118 坑#2）；跨运行自洽 = 本地固定序逐位一致
//     （det ×5 族 5/5 进程逐位稳定 —— 探针实证）。
//   * 状态机（逐族探针钉死 —— **sbmv/hbmv/hemv 三族一致 = symv 风格**；SA-0122 §3）：
//     alpha==0 **也恒读 A/x**（0·NaN 传播）；beta==0 不读 y；a0b0（clean）→ y=0。
//     **与 gbmv（a0∧b1 不读 A/x）不同！与 symv（SA-0120）相同！**
//     tbmv/tpmv：无标量 → 无状态机。
//   与 SA-0097/0105/0111~0121 同款动机：「自研路径为什么没被走到」只能推断为
//   准入转发、无法定位是哪条判据拒的 → 每条判据一个计数器。
//
// ── 红线（本文件只加观测）──────────────────────────────────────────────────────
//
//   * 计数**绝不影响**准入判定、转发行为与返回值；
//   * 每条判据一个计数器：拒绝即对应计数 +1，放行不计（准入通过单独计入 local；
//     五族 + s/d/c/z 四类型各一个 local 计数 —— 单测路由证明）。
//
// ── 枚举的稳定性（对外契约，与 cublas_matvecstd_stats.h 同款）───────────────────
//
//   * 数值**只追加不改动**：新判据的新原因加在 kMatvecPbRejectReasonCount 之前；
//   * 外部工具用 opencuda_cublas_matvecpacked_reject_count(int) 按数值取计数，
//     用 opencuda_cublas_matvecpacked_reject_summary() 拿「名字=数值」的一行摘要。
//
// ── 检查顺序（首个拒绝即计数，短路语义；= 枚举顺序）────────────────────────────
//
//   null_handle → null_pointer → uplo_invalid → trans_unsupported → diag_invalid →
//   shape_nonpositive → inc_not_one → band_invalid → leading_dim → dim_too_large →
//   alias → device_mode → stream → driver_launch
//
//   各族实际经过的子集：
//   * tbmv：①②③④⑤⑥⑦⑧⑨⑩⑬（**无 ⑪ alias** —— in-place 固有；**无 ⑫** —— 无标量，
//     DEVICE 模式也本地；⑦ k≥0；⑨ lda≥k+1；⑩ 含 scratch 容量 n≤262144）。
//   * tpmv：①②③④⑤⑥⑧⑨⑩⑬（**无 ⑦** —— packed 无 k；⑨ 无 lda 检查）。
//   * sbmv：①②③⑥⑦⑧⑨⑩⑪⑫⑬（无 trans/diag；⑪ x==y；⑫ HOST）。
//   * hbmv：同 sbmv。
//   * hemv：①②③⑥⑧⑨⑩⑪⑫⑬（**无 ⑦** —— 满矩阵无 k；⑨ lda≥max(1,n)）。
//   ⚠ driver_launch 不是「准入拒绝」而是「本地路径执行失败」（入队/启动中途）：
//   启动失败可能已部分入队 → 绝不转发。列进同一套计数器只为归因完整。
//
// ── 官方行为锚点（2026-12-10 实测，~/sa0122/probe/ + out/，一进程一 case）──────
//
//   * NULL handle（仅 v2）：**五族都 rc=1 不崩**（nullhandle_* 逐族探针）→ 转发。
//   * NULL 数据指针（**逐族不同 —— SA-0122 新发现，不可外推**）：
//     - tbmv/tpmv/hbmv：A/x NULL → rc=0 no-op 但**毒化后续 cublasCreate**（poisoned=YES）；
//     - sbmv：A NULL → rc=0 **不毒化**；x NULL → rc=0 **毒化**；alpha NULL → rc=7 不毒化；
//     - hemv：A/x NULL → **rc=7（校验！）不毒化**。
//     → 五族全部转发（null_pointer）；**绝不进共享套件**（SA-0120/0121 坑#3 纪律）。
//   * n=0：五族 rc=0 no-op → 转发（可进共享套件）。负维 → rc=7（XERBLA）。
//   * incx/incy ≠ 1：**五族都 rc=0 且正确计算**（incchk_sbmv CORRECT=1 / incchk_tbmv
//     x 被改 —— 与 matvec std 族（symv/trmv/gbmv）的 no-op **不同**！与 update 族相同）
//     → 本地只 inc=1，其余转发（转发后官方正确计算，行为一致）。incx=0 → rc=7。
//   * uplo 非法（含 FULL=2）：五族 rc=7 XERBLA → 转发。
//   * trans 非法（=7）：tbmv/tpmv rc=7；复数 trans=C = 共轭转置（sem_tbmv C L/C
//     e_conj≈0 vs e_plain=0.375 / sem_tpmv C L/C e_conj≈0 vs e_plain=2.63 钉死）
//     —— 内核不表达共轭转置 → 转发（沿 SA-0120 先例；实数 C 官方按 T 也转发）。
//   * diag 非法（=7）：tbmv/tpmv rc=7。cuBLAS diag 只有 NON_UNIT/UNIT（**无 'D'**）。
//   * k<0（tbmv/sbmv/hbmv）：rc=7 → 转发。
//   * lda 不足（tbmv/sbmv/hbmv lda<k+1；hemv lda<max(1,n)）：rc=7 → 转发。
//   * x==y 别名（sbmv/hbmv/hemv）：官方 rc=0 接受（结果含竞态类未定义）→ 本地
//     block-per-output 内核读 x 写 y 有跨 block 竞态 → 转发（alias）。
//   * DEVICE 指针模式：五族官方都工作（devmode_* rc=0 + 值正确 —— sbmv/hbmv/hemv
//     设备标量缓冲；tbmv/tpmv 无标量指针模式无关）→ sbmv/hbmv/hemv 沿 d3 政策转发；
//     tbmv/tpmv 本地不查（DEVICE 模式也本地；单测验证）。
//   * 布局（脉冲探针金标准 + 文档双锚定，SA-0122 §3 决策#1/#2/#3）：
//     - tbmv/sbmv/hbmv band：uplo=L → slot=(i-j)+j·lda，band 0≤i-j≤k；
//       uplo=U → slot=k+(i-j)+j·lda，band -k≤i-j≤0；
//     - tpmv packed = LAPACK 0-based：L → i+j(2n-j-1)/2（i≥j）；U → j(j+1)/2+i（i≤j）；
//     - hbmv/hemv Hermitian：镜像 = conj(stored)；**对角虚部强制 0**（存储 7 → 输出 0）；
//     - hemv = **满矩阵**（lda≥max(1,n)，无 k）—— 任务书「packed」标签复核：只有
//       tpmv 是真 packed（SA-0122 §3 决策#0）。
//   * 官方 v1 **hemv 毒化到堆损坏级**（v1_hemv → malloc(): corrupted top size → abort
//     RC=134 —— SA-0122 新证据）→ 单测 v1 一律只调产物 + CPU 参照（SA-0111~0117 纪律）。
//   * 无当前上下文（启动器 kGemmNoContext）→ 转发放行、**不计原因**（沿先例）。

#ifndef OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_MATVEC_PACKED_STATS_H_
#define OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_MATVEC_PACKED_STATS_H_

#include <mutex>
#include <string>

namespace opencuda {
namespace cublas {

// 哨兵：「还没记下任何原因」（准入通过或外部传错）。
constexpr int kMatvecPbRejectNone = -1;

// 准入拒绝原因（顺序 = 检查顺序；只追加不改动 —— 见文件头）。
enum MatvecPbRejectReason {
  kMatvecPbRejectNullHandle = 0,    // v2 handle == nullptr（五族官方都 rc=1 不崩）
  kMatvecPbRejectNullPointer,       // alpha/beta/A/AP/x/y 任一 nullptr（五族 rc 逐族不同：
                                    // tbmv/tpmv/hbmv rc=0 毒化 / sbmv 混合 / hemv rc=7）
  kMatvecPbRejectUploInvalid,       // uplo ∉ {L, U}（含 FULL=2/非法 —— 五族官方 rc=7）
  kMatvecPbRejectTransUnsupported,  // trans ∉ {N, T}（tbmv/tpmv；复数 C=共轭转置内核不表达；
                                    // 实数 C=按 T 但沿先例转发；非法枚举官方 rc=7）
  kMatvecPbRejectDiagInvalid,       // tbmv/tpmv diag ∉ {NON_UNIT, UNIT}（官方 rc=7；cuBLAS 无 'D'）
  kMatvecPbRejectShapeNonPositive,  // n <= 0（五族；官方 rc=0 no-op）
  kMatvecPbRejectIncNotOne,         // incx != 1（sbmv/hbmv/hemv 还查 incy）—— 官方 rc=0
                                    // 且**正确计算**（与 matvec std 族的 no-op 不同）
  kMatvecPbRejectBandInvalid,       // tbmv/sbmv/hbmv k < 0（官方 rc=7）
  kMatvecPbRejectLeadingDim,        // tbmv/sbmv/hbmv lda < k+1 / hemv lda < max(1,n)（官方 rc=7）
  kMatvecPbRejectDimTooLarge,       // 维度 > INT32_MAX 或 A 跨度/scratch 超限
                                    // （tbmv/tpmv n > 262144 → scratch 装不下 → 转发）
  kMatvecPbRejectAlias,             // sbmv/hbmv/hemv x == y（官方 rc=0 接受 —— 但本地
                                    // block-per-output 内核有跨 block 竞态 → 转发）
  kMatvecPbRejectDeviceMode,        // DEVICE 指针模式（sbmv/hbmv/hemv；d3 政策一律转发；
                                    // tbmv/tpmv 无标量不查 —— DEVICE 也本地）
  kMatvecPbRejectStream,            // v2 公开 getter 读不到 stream
  kMatvecPbRejectDriverLaunch,      // 内核启动失败（可能已部分入队 → 绝不转发）

  // 哨兵 = 原因总数（新原因加在这一行**之前**，数值只追加不改动）。
  kMatvecPbRejectReasonCount,
};

// 原因名（与枚举同序；索引 = 枚举值）。越界返回 "unknown"。
inline const char* MatvecPbRejectReasonName(int reason) {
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
      "alias",
      "device_mode",
      "stream",
      "driver_launch",
  };
  if (reason < 0 || reason >= kMatvecPbRejectReasonCount) {
    return "unknown";
  }
  return kNames[reason];
}

// ── 共享计数体（形态与 cublas_matvecstd_stats.h 同款）──────────────────────────

struct MatvecPbStats {
  std::mutex mutex;
  unsigned long long reject[kMatvecPbRejectReasonCount] = {};
  unsigned long long local = 0;         // 准入通过、进入本地路径的总次数
  unsigned long long tbmv_local = 0;    // 其中 tbmv 族
  unsigned long long tpmv_local = 0;    // 其中 tpmv 族
  unsigned long long sbmv_local = 0;    // 其中 sbmv 族
  unsigned long long hbmv_local = 0;    // 其中 hbmv 族
  unsigned long long hemv_local = 0;    // 其中 hemv 族
  unsigned long long s_local = 0;       // 其中 S 类型（fp32）
  unsigned long long d_local = 0;       // 其中 D 类型（fp64）
  unsigned long long c_local = 0;       // 其中 C 类型（cuComplex）
  unsigned long long z_local = 0;       // 其中 Z 类型（cuDoubleComplex）
  std::string summary;                  // 「name=count;...;local=N」一行摘要（缓存）
};

inline MatvecPbStats& MatvecPbStatsRef() {
  static MatvecPbStats* stats = new MatvecPbStats();
  return *stats;
}

// 重建摘要（调用方必须持锁）。
inline void RebuildMatvecPbSummaryLocked(MatvecPbStats* stats) {
  std::string out;
  for (int reason = 0; reason < kMatvecPbRejectReasonCount; ++reason) {
    if (reason > 0) {
      out += ';';
    }
    out += MatvecPbRejectReasonName(reason);
    out += '=';
    out += std::to_string(stats->reject[reason]);
  }
  out += ";local=";
  out += std::to_string(stats->local);
  stats->summary = std::move(out);
}

// 记一次准入拒绝（reason 越界则丢弃 —— 防御，正常路径不会越界）。
inline void NoteMatvecPbReject(int reason) {
  if (reason < 0 || reason >= kMatvecPbRejectReasonCount) {
    return;
  }
  try {
    MatvecPbStats& stats = MatvecPbStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.reject[reason];
    RebuildMatvecPbSummaryLocked(&stats);
  } catch (...) {
  }
}

// 族标识（local 计数分族）。
enum MatvecPbFamily {
  kMatvecPbFamTbmv = 0,
  kMatvecPbFamTpmv,
  kMatvecPbFamSbmv,
  kMatvecPbFamHbmv,
  kMatvecPbFamHemv,
};
// 类型标识（local 计数分类型）。
enum MatvecPbTypeFam { kMatvecPbTS = 0, kMatvecPbTD, kMatvecPbTC, kMatvecPbTZ };

// 记一次准入通过（family + type 分族；local = 总数）。任何异常都不许影响行为。
inline void NoteMatvecPbLocal(int family, int type) {
  try {
    MatvecPbStats& stats = MatvecPbStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.local;
    switch (family) {
      case kMatvecPbFamTbmv: ++stats.tbmv_local; break;
      case kMatvecPbFamTpmv: ++stats.tpmv_local; break;
      case kMatvecPbFamSbmv: ++stats.sbmv_local; break;
      case kMatvecPbFamHbmv: ++stats.hbmv_local; break;
      case kMatvecPbFamHemv: ++stats.hemv_local; break;
      default: break;
    }
    switch (type) {
      case kMatvecPbTS: ++stats.s_local; break;
      case kMatvecPbTD: ++stats.d_local; break;
      case kMatvecPbTC: ++stats.c_local; break;
      case kMatvecPbTZ: ++stats.z_local; break;
      default: break;
    }
    RebuildMatvecPbSummaryLocked(&stats);
  } catch (...) {
  }
}

}  // namespace cublas
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_MATVEC_PACKED_STATS_H_
