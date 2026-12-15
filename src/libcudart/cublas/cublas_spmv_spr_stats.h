// OpenCuda · cuBLAS · **spmv/spr/spr2 对称 packed 族**
// （{S,D}spmv{,_v2,_v2_64} + {S,D}spr{,_v2,_v2_64} + {S,D}spr2{,_v2,_v2_64} —— 18 符号）
// 准入拒绝的 per-reason 计数（纯观测 · SA-0135）
//
// ── 这个文件解决什么问题 ──────────────────────────────────────────────────────
//
//   SA-0135 给 spmv/spr/spr2 对称 packed 族 18 个 W 符号加强定义（阶段 3 批 11）：
//   * {S,D}spmv{,_v2,_v2_64} 6 + {S,D}spr{,_v2,_v2_64} 6 + {S,D}spr2{,_v2,_v2_64} 6。
//   * **仅实数**（复数无此族 —— fact-base 实核 + cublas_api.h 实核）。
//   * spmv 有 α/β（v2 指针 → pointer mode 面存在；v1 传值）；**spr/spr2 无 beta**
//     （签名头文件实核 —— 任务书「spr/spr2 有 αβ」描述与 cublas_api.h 不符）。
//   * 本地路径 = **新内核 spmv_spr_kernel.cu**（spmv 镜像读取 + M-E 状态机；
//     spr/spr2 packed 更新 c2/d1 FMA 结构逐位；布局 H0 = SA-0134/SA-0121 同款）。
//   * 容差口径：spmv = matvec 族容差（tol_* 探针 480 组合：S worst 1.2e-7 →
//     rtol=1e-5 裕量 83×；D 2.5e-16 → rtol=1e-10 裕量 »1e5×）；spr/spr2 = **逐位**
//     （c2/d1 结构 28/28 × 4 组合钉死 —— SA-0121 实数 update 族逐位先例）。
//   * 语义（全部 SA-0135 探针钉死，~/sa0135/out/）：
//     - packed 布局 H0（列主序 LAPACK 0-based）：anchor（symm 逐位锚）+ mirror
//       （非对称判别）+ spr/spr2 H1 对照全分离。
//     - spmv 镜像读取（M0）：三角外转置交换读 (j,i)（symm 先例 packed 形态）。
//     - spmv α/β 状态机 M-E：β==0 → y=α·sum（朴素读 AP/x 不读 y）；α==0∧β≠0 →
//       y=β·y（不读 AP/x）；其余朴素全读。⚠ 与 symm α0β0 写零、symv 恒读都不同。
//     - spr FMA c2 = fma(α·x_i, x_j, old)（⚠ ≠ SA-0121 syr 的 c1 结构）；
//       spr2 FMA d1 = fma(α·y_i, x_j, fma(α·x_i, y_j, old))（= syr2 同款）。
//     - spr/spr2 α==0 → AP 完全不动（不读 x 不写）。
//     - 写域严格 n(n+1)/2（NaN padding 审计 8/8 保持）。
//     - **incx/incy**：=1 本地；=0 → rc=7（spmv XERBLA p6/p9；spr p5）；≥2 官方
//       真 stride / 负值官方自有效果 → 本地只支持 1，余转发。
//     - **混叠**：y==x / x==AP / y==AP —— 官方不校验（rc=0 输出未定义，alias_*
//       探针）→ 本地 overlap 判据拒绝转发（精确保持官方行为）。
//     - **NULL**：handle → rc=1 不崩不毒化；AP/x/y → rc=0 但**毒化 create**
//       （异步 fault 族 —— null_* 探针 13 case）→ 绝不本地、绝不进共享套件；
//       alpha/beta → rc=7 同步拒（干净）。
//     - **v1 legacy**：值级正确（1.2e-7/1.7e-7）；**不毒化**（v1_poison：v1 后
//       create+v2 正确 —— 与 trsv/tpsv/symm 同，异于 v1 hemv 先例）。
//     - _v2_64 与 v2 **逐位一致**（v264_* 探针 6/6）→ 纯 int64 包装。
//     - XERBLA param（不含 handle；spmv：uplo p1 / n p2 / incx p6 / incy p9；
//       spr：uplo p1 / n p2 / incx p5）—— 转发后官方自己打印。
//   与 SA-0097/0105/0111~0134 同款动机：「自研路径为什么没被走到」只能推断为
//   准入转发、无法定位是哪条判据拒的 → 每条判据一个计数器。
//
// ── 红线（本文件只加观测）──────────────────────────────────────────────────────
//
//   * 计数**绝不影响**准入判定、转发行为与返回值；
//   * 每条判据一个计数器：拒绝即对应计数 +1，放行不计（准入通过单独计入 local；
//     s/d 两类型 × spmv/spr/spr2 三操作各一个 local 计数 —— 单测路由证明）。
//
// ── 钩子命名（本批申报的惯例）──────────────────────────────────────────────────
//
//   **三操作各自一套**：opencuda_cublas_spmv_{local,s_local,d_local}_count /
//   reject_count(int) / reject_summary / admit_reset_stats 与
//   opencuda_cublas_spr_* / opencuda_cublas_spr2_* 同款（carriers hook_patterns
//   ["opencuda_cublas_*"] 已覆盖，不改 carriers.toml）。三套钩子共享本 stats
//   结构（**任一套 reset 清三套** —— SA-0134 两操作同款惯例的三操作扩展）。
//
// ── 枚举的稳定性（对外契约，与 cublas_tpsv_tbsv_stats.h 同款）───────────────────
//
//   * 数值**只追加不改动**：新判据的新原因加在 kSpmvSprRejectReasonCount 之前；
//   * 外部工具用 opencuda_cublas_{spmv,spr,spr2}_reject_count(int) 按数值取计数，
//     用 opencuda_cublas_{spmv,spr,spr2}_reject_summary() 拿「名字=数值」的一行摘要。
//
// ── 检查顺序（首个拒绝即计数，短路语义；= 枚举顺序）────────────────────────────
//
//   null_handle → null_pointer → uplo_invalid → shape_nonpositive → inc_not_one →
//   dim_too_large → overlap → pointer_mode → stream → driver_launch
//
//   ⚠ dim_too_large 在 overlap **之前**：跨度/维度先钳到 INT32_MAX 以内，overlap
//   的字节数计算（n·esz / 跨度·esz）才不会溢出。
//
//   ⚠ driver_launch 不是「准入拒绝」而是「本地路径执行失败」（入队/启动中途）：
//   启动失败可能已部分入队 → 绝不转发。列进同一套计数器只为归因完整。

#ifndef OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_SPMV_SPR_STATS_H_
#define OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_SPMV_SPR_STATS_H_

#include <mutex>
#include <string>

namespace opencuda {
namespace cublas {

// 哨兵：「还没记下任何原因」（准入通过或外部传错）。
constexpr int kSpmvSprRejectNone = -1;

// 准入拒绝原因（顺序 = 检查顺序；只追加不改动 —— 见文件头）。
// 三操作共享一套枚举（spr 不产生与 y 相关的差异判据）。
enum SpmvSprRejectReason {
  kSpmvSprRejectNullHandle = 0,  // v2 handle == nullptr（官方 rc=1 不崩不毒化）
  kSpmvSprRejectNullPointer,     // AP/x/y/alpha/beta 任一 nullptr（官方：AP/x/y →
                                 // rc=0 但毒化 create；alpha/beta → rc=7 同步拒 ——
                                 // 都转发忠实；**绝不本地**）
  kSpmvSprRejectUploInvalid,     // uplo ∉ {L, U}（含 FULL=2/非法 —— 官方 rc=7 XERBLA p1）
  kSpmvSprRejectShapeNonPositive,  // n <= 0（n=0 官方 rc=0 no-op；n<0 官方 rc=7 p2）
  kSpmvSprRejectIncNotOne,       // incx/incy != 1（官方 =0 rc=7（spmv p6/p9、spr p5）；
                                 // ≥2 真 stride / 负值官方自有效果 —— 本地只收 1，余转发）
  kSpmvSprRejectDimTooLarge,     // 维度 / 跨度 > INT32_MAX（内核 int 索引 UB 防线；
                                 // 先于 overlap —— 跨度钳位后字节数计算不溢出）
  kSpmvSprRejectOverlap,         // AP/x/y 地址区间两两重叠（官方不校验输出未定义 ——
                                 // 转发精确保持官方行为；spmv 3 对 / spr 1 对 / spr2 3 对）
  kSpmvSprRejectPointerMode,     // v2 指针模式 != HOST（DEVICE 官方工作且与 HOST 逐位
                                 // 一致 —— pm_* 探针 → 转发 = hybrid 正常面，非 EP）
  kSpmvSprRejectStream,          // v2 公开 getter 读不到 stream
  kSpmvSprRejectDriverLaunch,    // 内核启动失败（可能已部分入队 → 绝不转发）

  // 哨兵 = 原因总数（新原因加在这一行**之前**，数值只追加不改动）。
  kSpmvSprRejectReasonCount,
};

// 原因名（与枚举同序；索引 = 枚举值）。越界返回 "unknown"。
inline const char* SpmvSprRejectReasonName(int reason) {
  static const char* const kNames[] = {
      "null_handle",
      "null_pointer",
      "uplo_invalid",
      "shape_nonpositive",
      "inc_not_one",
      "dim_too_large",
      "overlap",
      "pointer_mode",
      "stream",
      "driver_launch",
  };
  if (reason < 0 || reason >= kSpmvSprRejectReasonCount) {
    return "unknown";
  }
  return kNames[reason];
}

// ── 共享计数体（形态与 cublas_tpsv_tbsv_stats.h 同款；三操作 × 两类型 local 分开）───

struct SpmvSprStats {
  std::mutex mutex;
  unsigned long long reject[kSpmvSprRejectReasonCount] = {};
  unsigned long long spmv_local = 0;  // spmv 准入通过、进入本地路径的总次数
  unsigned long long spmv_s_local = 0;
  unsigned long long spmv_d_local = 0;
  unsigned long long spr_local = 0;  // spr 同上
  unsigned long long spr_s_local = 0;
  unsigned long long spr_d_local = 0;
  unsigned long long spr2_local = 0;  // spr2 同上
  unsigned long long spr2_s_local = 0;
  unsigned long long spr2_d_local = 0;
  std::string summary;  // 「name=count;...;spmv_local=N;spr_local=M;spr2_local=K」一行摘要（缓存）
};

inline SpmvSprStats& SpmvSprStatsRef() {
  static SpmvSprStats* stats = new SpmvSprStats();
  return *stats;
}

// 重建摘要（调用方必须持锁）。
inline void RebuildSpmvSprSummaryLocked(SpmvSprStats* stats) {
  std::string out;
  for (int reason = 0; reason < kSpmvSprRejectReasonCount; ++reason) {
    if (reason > 0) {
      out += ';';
    }
    out += SpmvSprRejectReasonName(reason);
    out += '=';
    out += std::to_string(stats->reject[reason]);
  }
  out += ";spmv_local=";
  out += std::to_string(stats->spmv_local);
  out += ";spr_local=";
  out += std::to_string(stats->spr_local);
  out += ";spr2_local=";
  out += std::to_string(stats->spr2_local);
  stats->summary = std::move(out);
}

// 记一次准入拒绝（reason 越界则丢弃 —— 防御，正常路径不会越界）。
inline void NoteSpmvSprReject(int reason) {
  if (reason < 0 || reason >= kSpmvSprRejectReasonCount) {
    return;
  }
  try {
    SpmvSprStats& stats = SpmvSprStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.reject[reason];
    RebuildSpmvSprSummaryLocked(&stats);
  } catch (...) {
  }
}

// 操作标识（local 计数分操作）。
enum SpmvSprOp { kSpmvSprOpSpmv = 0, kSpmvSprOpSpr, kSpmvSprOpSpr2 };

// 类型标识（local 计数分类型；仅实数 S/D）。
enum SpmvSprTypeFam { kSpmvSprTS = 0, kSpmvSprTD };

// 记一次准入通过（op × type 分类型；local = 该操作总数）。任何异常都不许影响行为。
inline void NoteSpmvSprLocal(int op, int type) {
  try {
    SpmvSprStats& stats = SpmvSprStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    unsigned long long* total = nullptr;
    unsigned long long* per_type = nullptr;
    if (op == kSpmvSprOpSpr) {
      total = &stats.spr_local;
      per_type = (type == kSpmvSprTS) ? &stats.spr_s_local : &stats.spr_d_local;
    } else if (op == kSpmvSprOpSpr2) {
      total = &stats.spr2_local;
      per_type = (type == kSpmvSprTS) ? &stats.spr2_s_local : &stats.spr2_d_local;
    } else {
      total = &stats.spmv_local;
      per_type = (type == kSpmvSprTS) ? &stats.spmv_s_local : &stats.spmv_d_local;
    }
    ++*total;
    if (type == kSpmvSprTS || type == kSpmvSprTD) {
      ++*per_type;
    }
    RebuildSpmvSprSummaryLocked(&stats);
  } catch (...) {
  }
}

}  // namespace cublas
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_SPMV_SPR_STATS_H_
