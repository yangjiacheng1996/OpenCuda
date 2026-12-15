// OpenCuda · 自写内核 · spmv 对称 packed 矩阵向量乘 + spr/spr2 对称 packed rank-1/2 更新
// （{S,D}spmv{,_v2,_v2_64} + {S,D}spr{,_v2,_v2_64} + {S,D}spr2{,_v2,_v2_64} 的本地路径）
//
// 任务：T-cublas-v1-l3-spmvsprs · SA-0135（阶段 3 批 11：spmv/spr/spr2 18 符号）
//
// ── 为什么是独立内核（复用预判复核结论，2026-12-15 —— 第 14 次预警的答复）──────
//
//   PM 预判「packed 槽访问器 SA-0134 同款布局 + symm/syr 结构扩展候选」。复核：
//   * tpsv_tbsv_kernel.cu 的 TpsvElement 是**求解语义**（trans/diag/前代回代方向）——
//     spmv 是 matvec（无 trans/diag；镜像读取；α/β 状态机）；spr/spr2 是 packed
//     **更新**（column-per-block 写回）—— 三者并行结构与数据流都不同；
//   * update_rankk_kernel.cu 的 UpdPackedSlot 布局公式相同（H0），但 hpr/hpr2 是
//     **复数 Hermitian**（共轭 + 对角虚部强制 0 + alpha 复数）—— spr/spr2 是
//     **实数对称**（无共轭、无对角特殊路径、alpha 实数、FMA 结构逐位不同）；
//   * symmhemm_kernel.cu 的镜像读取是**完整矩阵**（lda 寻址）—— packed 镜像读取
//     需要槽公式 + 转置交换（结构不同）。
//   → **独立新内核**（布局公式同源 H0 = SA-0134/SA-0121 钉死，但访问器/主体全新）。
//   既有内核/启动器/实现文件**零改动**（红线）。
//
// ── 语义（全部 SA-0135 探针钉死，2026-12-15，~/sa0135/probe/ + out/）────────────
//
//   **packed 存储布局（H0，锚定钉死）**：L = 列主序下三角 packed：列 j 存 rows
//   j..n-1，slot(i,j) = i + j(2n-j-1)/2（i>=j）；U = 列主序上三角 packed：列 j 存
//   rows 0..j，slot(i,j) = j(j+1)/2 + i（i<=j）。证据：anchor_*（官方 symm 完整矩阵
//   锚 vs spmv packed **逐位一致** S/D × L/U）+ mirror_*（非对称判别：M0+H0 e=0，
//   只读存储 e=106/112、行主序 H1 e=4.0 全分离）+ spr/spr2 H1 对照 e~7e10 全分离。
//   ⚠ 与 SA-0134 tpsv / SA-0121 hpr 同款公式（cuBLAS packed 全族一致）。
//
//   **spmv（y := α·A·x + β·y）= 镜像读取（symm 先例 packed 形态）**：
//   Aeff(i,j) = 读 uplo 三角存储值；三角外**转置交换**读 (j,i)（镜像补齐 →
//   Aeff 对称）。⚠ (max,min) 公式对 U 不等价于转置交换 —— 探针首版 bug 已修
//   （sa0135_common.h 注释）。
//   **α/β 状态机 M-E（11 case × 4 组合钉死；⚠ 与 symm α0β0 写零语义、symv 恒读
//   都不同 —— 禁外推纪律的回报）**：
//     β==0        → y[i] = α·sum_i（**朴素读 AP/x** —— α=0 时 0·NaN=NaN 仍传播；
//                    **不读 y**）；
//     α==0∧β≠0   → y[i] = β·y[i]（**完全不读 AP/x**）；
//     其余        → y[i] = α·sum_i + β·y[i]（朴素全读；NaN/inf 自然传播；
//                    β=inf∧y=0 → inf·0 = NaN）。
//   sum_i = Σ_j Aeff(i,j)·x[j]（j 升序朴素；matvec 族容差口径 —— 官方内部
//   归约序不可知，tol_S worst 1.2e-7 / tol_D 2.5e-16，480 组合标定）。
//
//   **spr（AP := α·x·xᵀ + AP）—— 无 beta（签名头文件实核；任务书「spr 有 αβ」
//   描述与 cublas_api.h 不符，第 N 次预设纠正实例）**：
//   只更新 uplo 三角（packed 全部 n(n+1)/2 槽都在三角内 → 全槽更新；**写域严格
//   n(n+1)/2** —— NaN padding 审计 8/8 保持）。**FMA 结构 c2 = fma(α·x_i, x_j,
//   old)** —— S/D × L/U 全 28/28 **逐位**钉死。⚠ **与 SA-0121 syr 的 c1 结构
//   fma(α, x_i·x_j, old) 不同**（packed 与完整矩阵版舍入结构异 —— 禁外推实证）。
//   **状态机：α==0 → AP 完全不动**（不读 x 不写 AP —— a0_* 4 组合；SA-0121 先例
//   packed 形态重验）。
//
//   **spr2（AP := α·(x·yᵀ + y·xᵀ) + AP）—— 无 beta**：
//   **FMA 结构 d1 = fma(α·y_i, x_j, fma(α·x_i, y_j, old))**（嵌套；内层 = x·y 项）
//   —— S/D × L/U 全 28/28 **逐位**钉死（与 SA-0121 syr2 同款 —— 双项序探针：
//   镜像嵌套 d2 24-26/28 分离）。**状态机：α==0 → AP 完全不动**（同 spr）。
//
// ── 并行与确定性 ─────────────────────────────────────────────────────────────────
//
//   spmv：一输出元素一线程 grid-stride（元素间独立；y[i] 单写者；AP/x 只读 →
//   无竞态 —— **混叠 y==x / y==AP / x==AP 由准入 overlap 判据拒绝转发**，官方
//   不校验输出垃圾（alias_* 探针 rc=0）→ 转发精确保持）。固定求和序 → 跨运行
//   逐位自洽。O(n²) 单输出线程串行累加 —— 性能非目标（§3.3；observed=0）。
//   spr/spr2：column-per-block（grid=n；block=256；线程走该列三角元素）—— 每槽
//   恰一个线程读改写 → 无跨元素竞态（in-place AP 固有安全；x/y==AP 混叠同上
//   准入拒绝）。逐位结构 → 跨运行逐位自洽。
//
// ── 形参顺序 = 启动器 spmv_spr_launcher.cc 的 kernel_params 顺序（逐字一致）──────
//   extern "C" 必须（PTX 里是 C 名，cuModuleGetFunction 按 C 名找）。
//   注释风格：只用 // 行注释。

namespace opencuda {
namespace kernels {
namespace spmvSpr_detail {

// ── FMA 助手（spr c2 / spr2 d1 结构；显式 fma 防nvcc 收缩歧义）──────────────────
template <typename T>
__device__ __forceinline__ T SpFma(T a, T b, T c);
template <>
__device__ __forceinline__ float SpFma<float>(float a, float b, float c) {
  return fmaf(a, b, c);
}
template <>
__device__ __forceinline__ double SpFma<double>(double a, double b, double c) {
  return fma(a, b, c);
}

// ── packed 槽公式（H0 = SA-0134 tpsv / SA-0121 hpr 同款；size_t 防溢出）────────
// L：i>=j → slot = i + j(2n-j-1)/2；U：i<=j → slot = j(j+1)/2 + i。
__device__ __forceinline__ size_t SpPackedSlot(int i, int j, int n, int uplo) {
  if (uplo == 0) {
    return (size_t)i + (size_t)j * (2 * (size_t)n - (size_t)j - 1) / 2;
  }
  return (size_t)j * (size_t)(j + 1) / 2 + (size_t)i;
}

// ── spmv 镜像元素访问器（M0：读 uplo 三角；三角外转置交换读 (j,i)）──────────────
// 交换后必在三角内（L：i<j → (j,i) 行 j>列 i；U：i>j → (j,i) 行 j<列 i）——
// 无二次检查。
template <typename T>
__device__ __forceinline__ T SpmvElement(const T* ap, int n, int uplo, int i, int j) {
  const bool in = (uplo == 0) ? (i >= j) : (i <= j);
  const int r = in ? i : j;
  const int c = in ? j : i;
  return ap[SpPackedSlot(r, c, n, uplo)];
}

// ── spmv 主体（一输出元素一线程 grid-stride；M-E 状态机）────────────────────────
// ⚠ 分支序：β==0 先判（M-E 钉死 —— a0b0_apxnan 证明 β==0 分支朴素读 AP/x，
//   与 α==0∧β≠0 分支的「完全不读 AP/x」相反）。
template <typename T>
__device__ __forceinline__ void SpmvBody(const T* ap, const T* x, T* y, int n, int uplo,
                                         T alpha, T beta) {
  const int stride = gridDim.x * blockDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    if (beta == 0) {
      // M-E 分支 1：y = α·sum（朴素读 AP/x；不读 y）。
      T sum = static_cast<T>(0);
      for (int j = 0; j < n; ++j) {
        sum = static_cast<T>(sum + SpmvElement<T>(ap, n, uplo, i, j) * x[j]);
      }
      y[i] = static_cast<T>(alpha * sum);
    } else if (alpha == 0) {
      // M-E 分支 2：y = β·y（完全不读 AP/x）。
      y[i] = static_cast<T>(beta * y[i]);
    } else {
      // 朴素全读。
      T sum = static_cast<T>(0);
      for (int j = 0; j < n; ++j) {
        sum = static_cast<T>(sum + SpmvElement<T>(ap, n, uplo, i, j) * x[j]);
      }
      y[i] = static_cast<T>(alpha * sum + beta * y[i]);
    }
  }
}

// ── spr 主体（column-per-block；α==0 早退；c2 结构逐位）─────────────────────────
template <typename T>
__device__ __forceinline__ void SprBody(T* ap, const T* x, int n, int uplo, T alpha) {
  if (alpha == 0) {
    return;  // 状态机：α==0 → AP 完全不动（不读 x 不写）。
  }
  const int j = static_cast<int>(blockIdx.x);
  if (j >= n) {
    return;
  }
  const int i_lo = (uplo == 0) ? j : 0;      // L: i >= j；U: i <= j
  const int i_hi = (uplo == 0) ? n : j + 1;  // 上界（开区间）
  const T xj = x[j];
  for (int i = i_lo + static_cast<int>(threadIdx.x); i < i_hi;
       i += static_cast<int>(blockDim.x)) {
    const size_t slot = SpPackedSlot(i, j, n, uplo);
    ap[slot] = SpFma<T>(static_cast<T>(alpha * x[i]), xj, ap[slot]);
  }
}

// ── spr2 主体（column-per-block；α==0 早退；d1 嵌套结构逐位 —— 内层 = x·y 项）──
template <typename T>
__device__ __forceinline__ void Spr2Body(T* ap, const T* x, const T* y, int n, int uplo,
                                         T alpha) {
  if (alpha == 0) {
    return;  // 状态机：α==0 → AP 完全不动。
  }
  const int j = static_cast<int>(blockIdx.x);
  if (j >= n) {
    return;
  }
  const int i_lo = (uplo == 0) ? j : 0;
  const int i_hi = (uplo == 0) ? n : j + 1;
  const T xj = x[j];
  const T yj = y[j];
  for (int i = i_lo + static_cast<int>(threadIdx.x); i < i_hi;
       i += static_cast<int>(blockDim.x)) {
    const size_t slot = SpPackedSlot(i, j, n, uplo);
    ap[slot] = SpFma<T>(static_cast<T>(alpha * y[i]), xj,
                        SpFma<T>(static_cast<T>(alpha * x[i]), yj, ap[slot]));
  }
}

}  // namespace spmvSpr_detail
}  // namespace kernels
}  // namespace opencuda

// ════════════════════════════════════════════════════════════════════════════
// extern "C" 入口（6 个 = 3 操作 × 2 类型 —— 仅实数 S/D；复数无此族）。
// 形参顺序 = 启动器 kernel_params（逐字一致）。
// grid：spmv = min(ceil(n/256), 65535) grid-stride block=256；spr/spr2 = grid=n
// column-per-block block=256 —— 启动器保证；内核用 gridDim/blockDim 自适应。
// ════════════════════════════════════════════════════════════════════════════

// ── spmv（7 形参：ap, x, y, n, uplo, alpha, beta）──
extern "C" __global__ void spmv_f32(const float* ap, const float* x, float* y, int n, int uplo,
                                    float alpha, float beta) {
  opencuda::kernels::spmvSpr_detail::SpmvBody<float>(ap, x, y, n, uplo, alpha, beta);
}
extern "C" __global__ void spmv_f64(const double* ap, const double* x, double* y, int n, int uplo,
                                    double alpha, double beta) {
  opencuda::kernels::spmvSpr_detail::SpmvBody<double>(ap, x, y, n, uplo, alpha, beta);
}

// ── spr（5 形参：ap, x, n, uplo, alpha）──
extern "C" __global__ void spr_f32(float* ap, const float* x, int n, int uplo, float alpha) {
  opencuda::kernels::spmvSpr_detail::SprBody<float>(ap, x, n, uplo, alpha);
}
extern "C" __global__ void spr_f64(double* ap, const double* x, int n, int uplo, double alpha) {
  opencuda::kernels::spmvSpr_detail::SprBody<double>(ap, x, n, uplo, alpha);
}

// ── spr2（6 形参：ap, x, y, n, uplo, alpha）──
extern "C" __global__ void spr2_f32(float* ap, const float* x, const float* y, int n, int uplo,
                                    float alpha) {
  opencuda::kernels::spmvSpr_detail::Spr2Body<float>(ap, x, y, n, uplo, alpha);
}
extern "C" __global__ void spr2_f64(double* ap, const double* x, const double* y, int n, int uplo,
                                    double alpha) {
  opencuda::kernels::spmvSpr_detail::Spr2Body<double>(ap, x, y, n, uplo, alpha);
}
