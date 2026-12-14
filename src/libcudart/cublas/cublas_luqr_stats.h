// OpenCuda · cuBLAS · **LU/QR batched 族**（(S|D|C|Z){getrf,getri,getrs}Batched —— 12 符号）
// 准入拒绝的 per-reason 计数（纯观测 · SA-0125）
//
// ── 这个文件解决什么问题 ──────────────────────────────────────────────────────
//
//   SA-0125 给 LU/QR batched 12 个 W 符号加强定义（阶段 3 攻坚难尾第二批）：
//   * (S|D|C|Z){getrf,getri,getrs}Batched（full_surface W 行实核 12 个；**无 _v2/_64 变体**）。
//   * **batched 数组面**：Aarray/P/info/Carray/Barray/devIpiv 全设备指针/数组。
//   * 本地路径 = **新内核 lu_batched_kernel.cu**（12 入口；一矩阵一线程 grid-stride；
//     矩阵内串行递推 —— SA-0124 坑#6）。
//   * **info 逐操作不一致（本批核心难点，文档+实证双确认）**：
//     - getrf/getri：info = **设备** int 数组[batchSize]，逐矩阵（0 成功 / k 奇异 1-based）；
//       内核写。
//     - getrs：info = **host** int **标量**（只 info[0]；0 成功 / -j 第 j 参数非法）；
//       **family 层 host 写**（内核不碰）。
//   * **pivot = 第一最大 |a|**（实数 fabs / 复数模 sqrt(re²+im²)；判别探针 min_pivot 钉死
//     按模非实部/非 L1）；P 1-based **总写**；LU 格式 = LAPACK 原地（L 对角下倍乘子 /
//     U 对角上含对角）；lda 只读写 n×n 块（padding 不动）。
//   * **奇异**：getrf 停（部分 LU）+info=k；getri rc=0+info=k+C=inf/nan；getrs rc=0+info=0
//     +B=inf/nan（朴素除零复刻）。准入**不**拒奇异（合法输入，官方也 rc=0）。
//   * **getri C==A 混叠**：官方支持（in-place 求逆）→ 本地 Method B 非混叠安全 → **混叠转发**
//     （窄准入，非 EP）。
//   * 容差口径（沿 SA-0124 trsv）：探针实测裕量（良态）fp32（S/C）getrf≤3.9e-7 /
//     getri≤1.4e-7 / getrs≤1.1e-7 → rtol=1e-5（≥25×）；fp64（D/Z）≤6e-16 → rtol=1e-10。
//     **复数对照必须容差**（SA-0118 坑#2）；跨运行自洽 = 本地固定序逐位一致（det 5 进程）。
//   与 SA-0097/0105/0111~0124 同款动机：「自研路径为什么没被走到」只能推断为准入转发、
//   无法定位是哪条判据拒的 → 每条判据一个计数器。
//
// ── 红线（本文件只加观测）──────────────────────────────────────────────────────
//
//   * 计数**绝不影响**准入判定、转发行为与返回值；
//   * 每条判据一个计数器：拒绝即对应计数 +1，放行不计（准入通过单独计入 local；
//     s/d/c/z 四类型各一个 local 计数 —— 单测路由证明）。
//
// ── 枚举的稳定性（对外契约，与 cublas_trsv_stats.h 同款）───────────────────────
//
//   * 数值**只追加不改动**：新判据的新原因加在 kLuqrRejectReasonCount 之前；
//   * 外部工具用 opencuda_cublas_luqr_reject_count(int) 按数值取计数，
//     用 opencuda_cublas_luqr_reject_summary() 拿「名字=数值」的一行摘要。
//
// ── 检查顺序（首个拒绝即计数，短路语义；= 枚举顺序）────────────────────────────
//
//   null_handle → shape_nonpositive → leading_dim → batch_nonpositive → null_pointer →
//   trans_invalid → nrhs_nonpositive → stream → device_array → aliasing → driver_launch
//
//   ⚠ driver_launch 不是「准入拒绝」而是「本地路径执行失败」（入队/启动中途）：
//   启动失败可能已部分入队 → 绝不转发。列进同一套计数器只为归因完整。
//   ⚠ device_array 含「无当前上下文 / 流捕获中 / DtoH 失败 / 条目空指针」（读回校验失败）
//   —— 沿 gemm_batched ReadDevicePtrArray 先例。aliasing 仅 getri（C==A）。
//
// ── 官方行为锚点（2026-12-11 实测，~/sa0125/out/，一进程一 case）───────────────
//
//   * NULL handle：rc=1（NOT_INITIALIZED）不崩（deg_nullHandle）→ 转发。
//   * n=0：rc=0 no-op（deg_n0 / deg_rs_n0）；n<0：rc=7 XERBLA（deg_nneg「parameter -1」）→ 转发。
//   * lda<n：rc=7（deg_ldasmall）；getrs ldb<n：rc=7 info=-8（min_getrs2 ldasmall）→ 转发。
//   * batchSize=0：getrf/getri rc=0 no-op（deg_batch0）；getrs **rc=13** EXECUTION_FAILED
//     （min_getrs2 batch0）；batchSize<0：rc=7（deg_batchneg）→ 转发。
//   * NULL Aarray/P/info（getrf/getri）/ Carray（getri）/ Barray/devIpiv（getrs）：rc=0 no-op
//     不崩（deg_nullA/P/Info、deg_ri_nullC/P、min_getrs2 nullB/nullIpiv）→ 转发。
//   * NULL 条目（Aarray[b]=NULL）：getrf rc=0 no-op 不崩（deg_nullEntry）→ 转发。
//   * getrs trans 非法（枚举 7）：rc=7 info=-1（min_getrs2 trans7）→ 转发。
//   * getrs nrhs=0：rc=0 no-op（min_getrs2 nrhs0）→ 转发。
//   * getrs info = **host 标量**（succ2：batch=2 只写 info[0]，[1] 保持初值 999；文档
//     cuBLAS 13.4/12.9/11.3/9.2 多版本「info | host | output」）；**device info → 官方段错误**
//     （min_getrs CONFIG=0/1/2 崩，CONFIG=4 host info 正确）—— 本批最关键钉死。
//   * 奇异：getrf info=k（1-based）+部分 LU+rc=0（sing_S：行重复→info=2，列零→info=1）；
//     getri rc=0+info=k+C=inf/nan（sing_S getri_sing）；getrs rc=0+info=0+B=inf/nan
//     （sing_S getrs_sing info_host=[0,999] 标量不报逐矩阵奇异）。
//   * getri C==A 混叠：官方支持（getri_S/C/Z alias_vs_ref relerr 同非混叠）→ 转发。
//   * pivot 平手：第一最大 |a|（tie_S/C：行0/1 平手→行0；行2/3→行2；官方 P == ref_firstmax）；
//     复数按模非实部/非 L1（min_pivot A/B：官方选 |a|max 行）。
//   * 无当前上下文（启动器 kGemmNoContext）→ 转发放行、**不计原因**（沿 SA-0117~0124 先例）。

#ifndef OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_LUQR_STATS_H_
#define OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_LUQR_STATS_H_

#include <mutex>
#include <string>

namespace opencuda {
namespace cublas {

// 哨兵：「还没记下任何原因」（准入通过或外部传错）。
constexpr int kLuqrRejectNone = -1;

// 准入拒绝原因（顺序 = 检查顺序；只追加不改动 —— 见文件头）。
enum LuqrRejectReason {
  kLuqrRejectNullHandle = 0,   // handle == nullptr（官方 rc=1 不崩）
  kLuqrRejectShapeNonPositive, // n <= 0（n=0 官方 rc=0 no-op；n<0 官方 rc=7）
  kLuqrRejectLeadingDim,       // lda<n（getrf/getri/getrs）；getri ldc<n；getrs ldb<n（官方 rc=7）
  kLuqrRejectBatchNonPositive, // batchSize <= 0（getrf/getri rc=0；getrs rc=13；batch<0 rc=7）
  kLuqrRejectNullPointer,      // Aarray/P/info/Carray/Barray/devIpiv 任一 nullptr；getrs info
                               // nullptr（官方 rc=0 no-op —— 与 trmv/trsv 族同）
  kLuqrRejectTransInvalid,     // getrs trans ∉ {N, T, C}（官方 rc=7 info=-1）
  kLuqrRejectNrhsNonPositive,  // getrs nrhs <= 0（官方 rc=0 no-op）
  kLuqrRejectStream,           // v2 公开 getter 读不到 stream
  kLuqrRejectDeviceArray,      // 读回校验失败（无上下文 / 捕获中 / DtoH 失败 / 条目空指针）
  kLuqrRejectAliasing,         // getri Carray[b] == Aarray[b]（官方支持混叠；本地转发）
  kLuqrRejectDriverLaunch,     // 内核启动失败（可能已部分入队 → 绝不转发）

  // 哨兵 = 原因总数（新原因加在这一行**之前**，数值只追加不改动）。
  kLuqrRejectReasonCount,
};

// 原因名（与枚举同序；索引 = 枚举值）。越界返回 "unknown"。
inline const char* LuqrRejectReasonName(int reason) {
  static const char* const kNames[] = {
      "null_handle",
      "shape_nonpositive",
      "leading_dim",
      "batch_nonpositive",
      "null_pointer",
      "trans_invalid",
      "nrhs_nonpositive",
      "stream",
      "device_array",
      "aliasing",
      "driver_launch",
  };
  if (reason < 0 || reason >= kLuqrRejectReasonCount) {
    return "unknown";
  }
  return kNames[reason];
}

// ── 共享计数体（形态与 cublas_trsv_stats.h 同款）──────────────────────────────────

struct LuqrStats {
  std::mutex mutex;
  unsigned long long reject[kLuqrRejectReasonCount] = {};
  unsigned long long local = 0;   // 准入通过、进入本地路径的总次数
  unsigned long long s_local = 0; // 其中 S 类型（fp32）
  unsigned long long d_local = 0; // 其中 D 类型（fp64）
  unsigned long long c_local = 0; // 其中 C 类型（cuComplex）
  unsigned long long z_local = 0; // 其中 Z 类型（cuDoubleComplex）
  std::string summary;            // 「name=count;...;local=N」一行摘要（缓存）
};

inline LuqrStats& LuqrStatsRef() {
  static LuqrStats* stats = new LuqrStats();
  return *stats;
}

// 重建摘要（调用方必须持锁）。
inline void RebuildLuqrSummaryLocked(LuqrStats* stats) {
  std::string out;
  for (int reason = 0; reason < kLuqrRejectReasonCount; ++reason) {
    if (reason > 0) {
      out += ';';
    }
    out += LuqrRejectReasonName(reason);
    out += '=';
    out += std::to_string(stats->reject[reason]);
  }
  out += ";local=";
  out += std::to_string(stats->local);
  stats->summary = std::move(out);
}

// 记一次准入拒绝（reason 越界则丢弃 —— 防御，正常路径不会越界）。
inline void NoteLuqrReject(int reason) {
  if (reason < 0 || reason >= kLuqrRejectReasonCount) {
    return;
  }
  try {
    LuqrStats& stats = LuqrStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.reject[reason];
    RebuildLuqrSummaryLocked(&stats);
  } catch (...) {
  }
}

// 类型标识（local 计数分类型）。
enum LuqrTypeFam { kLuqrTS = 0, kLuqrTD, kLuqrTC, kLuqrTZ };

// 记一次准入通过（type 分类型；local = 总数）。任何异常都不许影响行为。
inline void NoteLuqrLocal(int type) {
  try {
    LuqrStats& stats = LuqrStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.local;
    switch (type) {
      case kLuqrTS: ++stats.s_local; break;
      case kLuqrTD: ++stats.d_local; break;
      case kLuqrTC: ++stats.c_local; break;
      case kLuqrTZ: ++stats.z_local; break;
      default: break;
    }
    RebuildLuqrSummaryLocked(&stats);
  } catch (...) {
  }
}

}  // namespace cublas
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_LUQR_STATS_H_