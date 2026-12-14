// OpenCuda · 自写内核 · symm/hemm 对称/Hermitian 矩阵乘（C := α·A·B + βC / C := α·B·A + βC）
//
// 任务：T-cublas-v1-l3-symmhemm · SA-0128（阶段 3 批 4：symm 12 + hemm 6 = 18 符号 W→T）
//
// ── 语义（全部 SA-0128 探针钉死，2026-12-14，~/sa0128/probe/ + out/）────────────────
//
//   symm/hemm(side, uplo, m, n, alpha, A, lda, B, ldb, beta, C, ldc)：
//     side=L：C = α·A·B + βC —— A m×m（对称/Hermitian），B m×n（ldb≥m），C m×n（ldc≥m）。
//     side=R：C = α·B·A + βC —— A n×n（lda≥n），B m×n，C m×n。k = side=L?m:n。
//     **无 trans/diag**（≠ trsm/gemm）；C 既读（βC）既写（输出）in/out；A/B 只读。
//
//   **三角读取（本族核心语义 —— tri/sem/semstore 探针钉死）**：
//     uplo 选「被引用三角」（L：i≥j；U：i≤j）；**另一三角不读存储，按镜像/共轭镜像补齐**：
//     symm：Aeff(i,j) = 三角内 ? A(i,j) : A(j,i)（镜像，无共轭 —— sem_S/D/C/Z 全
//       side×uplo mirror* 命中，zero/full 不中；tri mirror=100%）。
//     hemm：Aeff(i,j) = 三角内 ? (i==j ? re(A(i,i)) : A(i,j)) : conj(A(j,i))
//       （共轭镜像 + **对角虚部忽略** —— tri mirCz=100% + diagan=zeroed ×3；
//       sem_C/Z mirrorC* 命中）。镜像读取天然产出 Hermitian 阵 → side=R 无额外
//       A^H（数学不可观测 —— mirCz side=R 直接命中）。
//     semstore（双三角正确存储）二次判别：mirror≡full（对称阵两读法同值）vs zero
//     不中 —— 与镜像语义自洽。
//
//   **alpha/beta 状态机（ab 探针钉死 —— ⚠ 初版结论被单测证伪后修正，见下）**：
//     α==0 ∧ β==0（精确零；复数 = 两分量皆零）→ **C := 0**（写零且**不读 C** ——
//       a0b0_cnan C=NaN → 输出全零；a0b0_csent C=7 → 输出 0）。
//       ⚠ 初版探针按子案例名字解析 α/β（find("_b0") 对 "a0b0_csent" 不命中 →
//       β 实际 = 1）→ 「不写 C」结论出自误解析案例；单测（显式 Set）证伪：官方
//       **写 0**。修正版探针（显式结构体）钉死上述语义。
//     β==0（精确，α≠0）→ **不读 C**（输出 = α·sum 有限 —— a1b0_cnan C=NaN →
//       输出有限；内核以 0 代入复刻）。
//     否则朴素 IEEE：C 被读被写；α=NaN / β=NaN（非精确零对）→ 全 NaN 自然传播
//       （anan_b0_c0 / a0_bnan_c0）。
//
//   **A/B/C padding（lda/ldb/ldc > 最小）不读不写**（pad 探针 6/6 字节级不变）。
//
//   **混叠（C==A / C==B）官方静默损坏**（alias 探针 relerr 0.12~0.55）→ family 层
//   混叠转发（trsm/getri 先例：忠实官方含其 bug）—— 内核不处理混叠（准入已拒）。
//
// ── gemm 内核复用复核结论（任务书 §首 ⚠ 第 7 次纠正记录 —— SA-0128 复核 = 独立）──
//
//   PM 预判「gemm 内核族 = symm/hemm 复用候选」。复核结论：**独立实现**，理由：
//   ① 三角读取/共轭镜像/对角虚部忽略语义在 gemm 的 trans/flag 面**不可表达**
//      （gemm_kernel 无 uplo 概念 —— 只读复核 gemm_launcher.h GemmFlag 面）；
//   ② 复用路径必须「先把 A  symmetrize 到临时缓冲再调 gemm」→ 新增 symmetrize
//      内核 + 每次调用设备临时分配（新失败模式 + 分配成本 + 失败语义）—— 比直接
//      内核更复杂更脆；
//   ③ 先例：trsm_kernel.cu（SA-0126）同为「有自身语义的矩阵运算族 → 专门内核」；
//   ④ 性能非目标（§3.3；observed=0 —— full_surface 实核）。
//
// ── 并行与确定性（本文件的核心设计）────────────────────────────────────────────────
//
//   **一输出元素一线程 grid-stride**（thread t 处理元素 t, t+stride, ...；元素间
//   独立 —— C(i,j) 只被拥有它的线程读写 → 无竞态、无 scratch）。每元素固定序累加
//   （l = 0..k-1 顺序）→ **跨运行逐位自洽**（与线程调度无关）。
//   C in/out 安全：每线程先读自己的 C(i,j)（βC 项）后写 —— 单线程内无竞态。
//   累加：S/C = fp32（朴素顺序）；D/Z = fp64（复数 re/im 分量序固定 → 确定性）。
//   复杂度 O(m·n·k) 单线程/元素 —— 性能非目标；observed=0。
//   m·n ≤ INT32_MAX 由 family 准入保证（C 跨度检查 (n-1)*ldc + m ≤ INT32_MAX 且
//   ldc ≥ m ⟹ m·n ≤ INT32_MAX）→ int 索引安全。
//
// ── 形参顺序 = 启动器 symmhemm_launcher.cc 的 kernel_params 顺序（逐字一致）────────
//   extern "C" 必须（PTX 里是 C 名，cuModuleGetFunction 按 C 名找）。
//   注释风格：只用 // 行注释。
//   grid-stride：grid=min(ceil(m·n/256), 65535) block=256。

#include <cuComplex.h>  // cuComplex（=float2）/ cuDoubleComplex（=double2）

namespace opencuda {
namespace kernels {
namespace symmhemm_detail {

// ── 标量运算 traits（T = float / double / cuComplex / cuDoubleComplex）──────────
// 模式沿 trsm_kernel.cu / trsv_kernel.cu（独立 traits —— 不改既有内核件）。

template <typename T>
__device__ __forceinline__ T ShZero() {
  return static_cast<T>(0);
}
template <>
__device__ __forceinline__ cuComplex ShZero<cuComplex>() {
  cuComplex z;
  z.x = 0.0f;
  z.y = 0.0f;
  return z;
}
template <>
__device__ __forceinline__ cuDoubleComplex ShZero<cuDoubleComplex>() {
  cuDoubleComplex z;
  z.x = 0.0;
  z.y = 0.0;
  return z;
}

template <typename T>
__device__ __forceinline__ T ShMul(T a, T b) {
  return static_cast<T>(a * b);
}
template <>
__device__ __forceinline__ cuComplex ShMul<cuComplex>(cuComplex a, cuComplex b) {
  cuComplex r;
  r.x = a.x * b.x - a.y * b.y;
  r.y = a.x * b.y + a.y * b.x;
  return r;
}
template <>
__device__ __forceinline__ cuDoubleComplex ShMul<cuDoubleComplex>(cuDoubleComplex a,
                                                                  cuDoubleComplex b) {
  cuDoubleComplex r;
  r.x = a.x * b.x - a.y * b.y;
  r.y = a.x * b.y + a.y * b.x;
  return r;
}

template <typename T>
__device__ __forceinline__ T ShAdd(T a, T b) {
  return static_cast<T>(a + b);
}
template <>
__device__ __forceinline__ cuComplex ShAdd<cuComplex>(cuComplex a, cuComplex b) {
  cuComplex r;
  r.x = a.x + b.x;
  r.y = a.y + b.y;
  return r;
}
template <>
__device__ __forceinline__ cuDoubleComplex ShAdd<cuDoubleComplex>(cuDoubleComplex a,
                                                                  cuDoubleComplex b) {
  cuDoubleComplex r;
  r.x = a.x + b.x;
  r.y = a.y + b.y;
  return r;
}

// 共轭（实数 = 恒等；复数 = 虚部取反 —— 沿 TrsmConj 先例）。hemm 镜像支用。
template <typename T>
__device__ __forceinline__ T ShConj(T v) {
  return v;
}
template <>
__device__ __forceinline__ cuComplex ShConj<cuComplex>(cuComplex v) {
  cuComplex r;
  r.x = v.x;
  r.y = -v.y;
  return r;
}
template <>
__device__ __forceinline__ cuDoubleComplex ShConj<cuDoubleComplex>(cuDoubleComplex v) {
  cuDoubleComplex r;
  r.x = v.x;
  r.y = -v.y;
  return r;
}

// 实部（hemm 对角虚部忽略 —— tri diagan=zeroed 探针；实数 = 恒等）。
template <typename T>
__device__ __forceinline__ T ShRealPart(T v) {
  return v;
}
template <>
__device__ __forceinline__ cuComplex ShRealPart<cuComplex>(cuComplex v) {
  cuComplex r;
  r.x = v.x;
  r.y = 0.0f;
  return r;
}
template <>
__device__ __forceinline__ cuDoubleComplex ShRealPart<cuDoubleComplex>(cuDoubleComplex v) {
  cuDoubleComplex r;
  r.x = v.x;
  r.y = 0.0;
  return r;
}

// 精确零判别（α==0∧β==0 短路 —— ab a0b0_csent 探针；复数 = 两分量皆零）。
template <typename T>
__device__ __forceinline__ bool ShIsZero(T v) {
  return v == static_cast<T>(0);
}
template <>
__device__ __forceinline__ bool ShIsZero<cuComplex>(cuComplex v) {
  return v.x == 0.0f && v.y == 0.0f;
}
template <>
__device__ __forceinline__ bool ShIsZero<cuDoubleComplex>(cuDoubleComplex v) {
  return v.x == 0.0 && v.y == 0.0;
}

// ── Aeff 元素访问（三角读取 —— 本族核心语义；探针钉死见文件头）──────────────────
//   inTri(uplo,L：i≥j；U：i≤j) → symm: A(i,j)；hemm: i==j ? re(A(i,i)) : A(i,j)。
//   三角外 → symm: A(j,i)（镜像）；hemm: conj(A(j,i))（共轭镜像）。
//   列主序：A(r,c) 存 slot = r + c*lda。
template <typename T>
__device__ __forceinline__ T ShAeff(const T* a, int lda, int i, int j, int uplo, int herm) {
  const bool inTri = (uplo == 0) ? (i >= j) : (i <= j);
  if (inTri) {
    T v = a[(size_t)i + (size_t)j * lda];
    if (herm && i == j) {
      v = ShRealPart<T>(v);
    }
    return v;
  }
  T v = a[(size_t)j + (size_t)i * lda];  // 镜像
  if (herm) {
    v = ShConj<T>(v);
  }
  return v;
}

// ── 单输出元素（idx = 列主序 C 线性索引；i = idx%m，j = idx/m）───────────────────
// side=L：C(i,j) = α·Σ_l Aeff(i,l)·B(l,j) + β·C(i,j)（k=m）。
// side=R：C(i,j) = α·Σ_l B(i,l)·Aeff(l,j) + β·C(i,j)（k=n）。
// 固定序累加 → 跨运行逐位自洽。C(i,j) 先读（βC）后写 —— 同线程无竞态。
// ⚠ betaZero（β 精确零）→ **不读 C**（以 0 代入 —— 官方 β=0 不读 C，NaN 不传播；
//   SA-0128 ab 探针 a1b0_cnan 钉死：C=NaN → 输出有限 = α·sum）。
template <typename T>
__device__ __forceinline__ void ShComputeOne(const T* a, const T* b, T* c, T alpha, T beta,
                                             bool betaZero, int m, int n, int lda, int ldb,
                                             int ldc, int side, int uplo, int herm, int idx) {
  const int i = idx % m;
  const int j = idx / m;
  const int k = (side == 0) ? m : n;
  T sum = ShZero<T>();
  if (side == 0) {
    for (int l = 0; l < k; ++l) {
      sum = ShAdd<T>(sum, ShMul<T>(ShAeff<T>(a, lda, i, l, uplo, herm),
                                   b[(size_t)l + (size_t)j * ldb]));
    }
  } else {
    for (int l = 0; l < k; ++l) {
      sum = ShAdd<T>(sum, ShMul<T>(b[(size_t)i + (size_t)l * ldb],
                                   ShAeff<T>(a, lda, l, j, uplo, herm)));
    }
  }
  T& dst = c[(size_t)i + (size_t)j * ldc];
  const T old = betaZero ? ShZero<T>() : dst;  // β=0 → 不读 C（官方同）
  dst = ShAdd<T>(ShMul<T>(alpha, sum), ShMul<T>(beta, old));
}

}  // namespace symmhemm_detail
}  // namespace kernels
}  // namespace opencuda

// ════════════════════════════════════════════════════════════════════════════
// extern "C" 入口（4 个 = symmhemm_mm_{f32,f64,c32,z64}；symm/hemm 共用 —— herm
// 运行时分派）。形参顺序 = 启动器 kernel_params（13 个，逐字一致）。
// ════════════════════════════════════════════════════════════════════════════

// 一输出元素一线程 grid-stride（m·n 元素）。
// **α==0∧β==0（精确零；复数两分量皆零）→ C := 0**（写零且**不读 C** —— 官方同：
//   a0b0_cnan C=NaN → 输出全零；a0b0_csent C=7 → 输出 0；SA-0128 ab 探针钉死。
//   ⚠ 初版「短路不写」被单测证伪 —— 官方写 0，不是留着不动）。
// 其余：朴素计算；β 精确零 → 不读 C（ShComputeOne betaZero 分支 —— a1b0_cnan）。
#define SH_DEFINE_MM(SUF, T)                                                              \
  extern "C" __global__ void symmhemm_mm_##SUF(const T* a, const T* b, T* c, T alpha,      \
                                               T beta, int m, int n, int lda, int ldb,     \
                                               int ldc, int side, int uplo, int herm) {    \
    const int total = m * n;                                                               \
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;                                 \
    const int stride = gridDim.x * blockDim.x;                                             \
    if (opencuda::kernels::symmhemm_detail::ShIsZero<T>(alpha) &&                          \
        opencuda::kernels::symmhemm_detail::ShIsZero<T>(beta)) {                           \
      for (int idx = tid; idx < total; idx += stride) {                                    \
        const int i = idx % m;                                                             \
        const int j = idx / m;                                                             \
        c[(size_t)i + (size_t)j * ldc] =                                                   \
            opencuda::kernels::symmhemm_detail::ShZero<T>();                               \
      }                                                                                    \
      return;                                                                              \
    }                                                                                      \
    const bool betaZero = opencuda::kernels::symmhemm_detail::ShIsZero<T>(beta);           \
    for (int idx = tid; idx < total; idx += stride) {                                      \
      opencuda::kernels::symmhemm_detail::ShComputeOne<T>(                                 \
          a, b, c, alpha, beta, betaZero, m, n, lda, ldb, ldc, side, uplo, herm, idx);     \
    }                                                                                      \
  }

SH_DEFINE_MM(f32, float)
SH_DEFINE_MM(f64, double)
SH_DEFINE_MM(c32, cuComplex)
SH_DEFINE_MM(z64, cuDoubleComplex)

#undef SH_DEFINE_MM
