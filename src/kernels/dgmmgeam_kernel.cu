// OpenCuda · 自写内核 · dgmm 对角乘 + geam 通用矩阵加（逐元素族 · SA-0131）
//
// 任务：T-cublas-v1-l3-dgmmgeam · SA-0131（阶段 3 批 7：dgmm 8 + geam 8 = 16 符号）
//
// ── 语义（全部 SA-0131 探针钉死，2026-12-14，~/sa0131/probe/ + out/）────────────────
//
//   **dgmm（签名实核 cublas_api.h L5306-5394：无 alpha！）**：
//     (handle, mode, m, n, A, lda, x, incx, C, ldc)
//     mode=0（SIDE_LEFT）：C(i,j) = A(i,j) · x[i·incx]（**逐行乘** —— diag(x)·A，
//       x 消费 m 个；dsem_S/D/C/Z_0 errRow≈0 钉死）；
//     mode=1（SIDE_RIGHT）：C(i,j) = A(i,j) · x[j·incx]（**逐列乘** —— A·diag(x)，
//       x 消费 n 个；dsem_*_1 errCol≈0 钉死）。
//     incx≥1 = 标准公式 x[idx·incx]（dinc incx∈{2,3} 钉死）；**incx≤0 由 family
//     层转发**（incx=0 官方 x[0] 重复可用但无框架价值；负 incx 官方读取模式 =
//     ptr[(m-1-i)·|incx|] 非朴素公式 —— dnegincx 钉死，转发忠实）。
//     无 alpha/beta → **pointer mode 无关**（dptr 探针 dev_same_as_host=1 ×4T）。
//
//   **geam（签名实核 cublas_api.h L5078-5183）**：
//     (handle, transa, transb, m, n, alpha, A, lda, beta, B, ldb, C, ldc)
//     C := α·op(A) + β·op(B)；op(X)(i,j)：trans=N → X(i,j)@ld；T/C → X(j,i)@ld；
//     **trans=C → 取出的存储值共轭**（gsem 探针 errConj≈0 全 9 组合 × C/Z 钉死；
//     **≠ syrk 族无共轭 —— 与 trmm 同 camp（A^H）；逐族独立探针，勿外推**）。
//     实数 T≡C（共轭=恒等）。
//
//   **geam α/β 状态机（gAB 探针 15 variant × 4T 钉死 —— 本族核心语义）**：
//     α==0（IEEE ==；**-0.0 同零**，a0negnan 钉死；**复数 = 实部与虚部都为零**，
//     a0im5nan α=(0,5)+A=NaN → nan=15 = 官方读了 A → (0,5) 非零，round3 钉死）
//       → **A 不读**，termA 缺席（a0_anan：A=NaN 输出仍 = β·B 有限，nan=0）；
//     β==0（同判定）→ **B 不读**，termB 缺席（b0bnan 钉死）；
//     **α0∧β0 → C := +0 写**（a0b0sent：7 预填 → 0；a0b0cnan：NaN 预填 → 0 被
//     覆盖；a0b0anan：A/B=NaN 也 → 0 —— 完全短路，A/B 都不读；
//     **≠ trmm 的 α0（计算结果非短路）——「加」族独立钉死，任务书红线兑现**）；
//     α/β = NaN/±inf（非零判定外）→ 纯自然 IEEE（anan/bnan 全 NaN；ainf/binf
//     全 ±inf —— A/B 非零时 inf·x 自然传播）。
//     **NULL alpha/beta（HOST 模式）→ 官方当 0 短路**（gnull2：C=β·B / α·A，
//     rc=0 sync=0 干净无 fault ×4T）→ family 层转发忠实。
//     **零的符号**：α0∧β0 写 +0（本内核 DgmmGeamZero）；官方写零的符号未探针
//     （== 判定不可区分 ±0）—— 值级一致（|0-(-0)|=0），符号角点注记报告。
//
//   **混叠/原地（dalias/galias 探针钉死）**：
//     dgmm C==A：官方 S/D 有效块正确但**写 A 的 padding**（pad_777_untouched=0）；
//       **C/Z 官方堆损坏崩溃**（double free or corruption → core dump）—— 毒化！
//       → family 层 C==A / C==x **转发**（忠实官方；C==x 官方正确计算但本内核
//       跨线程读 x 写 C 竞态不可安全表达 —— daliascx 官方正确 ×4T）。
//     geam C==A/B ∧ 对应 trans≠N：**官方 rc=7 静默拒**（catt/ca2/cbt 全 4T，
//     无 XERBLA 输出）；C==A/B ∧ trans=N/N：官方正确计算（can/cb/cab correct=1）。
//       → family 层：混叠 ∧ (ta≠N ∨ tb≠N) 转发（忠实官方 rc=7）；混叠 ∧ N/N
//       **本地**（同元素读写在同线程内 —— 安全且与官方一致）。
//
//   **padding 不读不写**（dpad/gpad：A/B padding 哨兵不变、C padding 不写 ×4T）。
//   **_64 ≡ base 逐位**（dvar64/gvar64 bitwise_same=1 ×4T）。
//   **m/n=0 → 官方 rc=0 no-op**（dbad/gbad c_untouched=1）；m/n<0 → rc=7。
//   **容差**（dtol/gtol 标定）：dgmm 单乘法 S/C ≤5e-8 / D/Z ≤1e-16（D 逐位精确）；
//   geam S ≤3.5e-8 / D 0（α=2,β=-0.5 良态逐位精确）/ C ≤4.4e-8 / Z ≤7.2e-17
//   → 单测容差 fp32 族 rtol=1e-5 / fp64 族 rtol=1e-10（裕量 »100×；**禁 bitwise
//   目标** —— §7.3）。
//
// ── 复用复核（任务书 §首 ⚠ 第 10 次纠正记录）────────────────────────────────────────
//
//   PM 预判「dgmm/geam = 逐元素族，gemm/trsm 族不适用，简单逐元素新内核即可」。
//   **复核结论 = 预判成立，独立实现**（三选一授权中的「独立」）：
//   ① dgmm/geam 无矩阵乘累加 —— 每输出元素一个独立表达式（geam 至多 2 乘 1 加 +
//      α/β 分支）；gemm/trmm/symmhemm/syrk 内核 = 累加递推结构（内层 l 循环 +
//      扫描方向逻辑）—— 不同构，复用 = 绕路；
//   ② geam 的 α/β 短路状态机（α0 不读 A）在累加型内核 flag 面不可表达；
//   ③ 既有内核/启动器/实现文件零改动（红线 B）。性能非目标（observed=0 全族）。
//
// ── 并行与确定性 ─────────────────────────────────────────────────────────────────────
//
//   **一元素一线程 grid-stride**（e = tid, tid+stride, ...；i = e%m，j = e/m ——
//   列主序）：元素间零依赖（dgmm 无累加；geam 每元素独立的 2 乘 1 加）→ 无扫描
//   方向问题、无竞态（混叠安全域由 family 层准入保证：dgmm C==A/x 转发；geam
//   混叠仅 N/N 本地）。每元素计算序固定 → **跨运行逐位自洽**。
//   m·n ≤ INT32_MAX 由 family 准入保证（C 跨度 (n-1)*ldc+m ≤ INT32_MAX ∧ ldc≥m）
//   → int 索引与 total=m*n 安全。
//   复杂度 O(m·n) —— 性能非目标（§3.3）。
//
// ── 形参顺序 = 启动器 dgmmgeam_launcher.cc 的 kernel_params 顺序（逐字一致）──────────
//   extern "C" 必须（PTX 里是 C 名，cuModuleGetFunction 按 C 名找）。
//   注释风格：只用 // 行注释。
//   grid-stride：grid=min(ceil(total/256), 65535) block=256。

#include <cuComplex.h>  // cuComplex（=float2）/ cuDoubleComplex（=double2）

namespace opencuda {
namespace kernels {
namespace dgmmgeam_detail {

// ── 标量运算 traits（T = float / double / cuComplex / cuDoubleComplex）──────────
// 模式沿 trmm_kernel.cu / symmhemm_kernel.cu（独立 traits —— 不改既有内核件）。
// dgmm 只需 Mul；geam 需 Zero/Mul/Add/Conj/IsZero（α/β 短路状态机）。

template <typename T>
__device__ __forceinline__ T DgmmGeamZero() {
  return static_cast<T>(0);
}
template <>
__device__ __forceinline__ cuComplex DgmmGeamZero<cuComplex>() {
  cuComplex z;
  z.x = 0.0f;
  z.y = 0.0f;
  return z;
}
template <>
__device__ __forceinline__ cuDoubleComplex DgmmGeamZero<cuDoubleComplex>() {
  cuDoubleComplex z;
  z.x = 0.0;
  z.y = 0.0;
  return z;
}

template <typename T>
__device__ __forceinline__ T DgmmGeamMul(const T& a, const T& b) {
  return a * b;
}
template <>
__device__ __forceinline__ cuComplex DgmmGeamMul<cuComplex>(const cuComplex& a,
                                                             const cuComplex& b) {
  cuComplex r;
  r.x = a.x * b.x - a.y * b.y;
  r.y = a.x * b.y + a.y * b.x;
  return r;
}
template <>
__device__ __forceinline__ cuDoubleComplex DgmmGeamMul<cuDoubleComplex>(
    const cuDoubleComplex& a, const cuDoubleComplex& b) {
  cuDoubleComplex r;
  r.x = a.x * b.x - a.y * b.y;
  r.y = a.x * b.y + a.y * b.x;
  return r;
}

template <typename T>
__device__ __forceinline__ T DgmmGeamAdd(const T& a, const T& b) {
  return a + b;
}
template <>
__device__ __forceinline__ cuComplex DgmmGeamAdd<cuComplex>(const cuComplex& a,
                                                             const cuComplex& b) {
  cuComplex r;
  r.x = a.x + b.x;
  r.y = a.y + b.y;
  return r;
}
template <>
__device__ __forceinline__ cuDoubleComplex DgmmGeamAdd<cuDoubleComplex>(
    const cuDoubleComplex& a, const cuDoubleComplex& b) {
  cuDoubleComplex r;
  r.x = a.x + b.x;
  r.y = a.y + b.y;
  return r;
}

template <typename T>
__device__ __forceinline__ T DgmmGeamConj(const T& v) {
  return v;  // 实数：共轭 = 恒等。
}
template <>
__device__ __forceinline__ cuComplex DgmmGeamConj<cuComplex>(const cuComplex& v) {
  cuComplex r;
  r.x = v.x;
  r.y = -v.y;
  return r;
}
template <>
__device__ __forceinline__ cuDoubleComplex DgmmGeamConj<cuDoubleComplex>(
    const cuDoubleComplex& v) {
  cuDoubleComplex r;
  r.x = v.x;
  r.y = -v.y;
  return r;
}

// 零判定（IEEE ==：-0.0 == 0 → true —— 与官方一致，a0negnan/b0negnan 钉死；
// 复数 = 实部与虚部都为零 —— a0im5nan/b0im5nan round3 钉死）。
template <typename T>
__device__ __forceinline__ bool DgmmGeamIsZero(const T& v) {
  return v == static_cast<T>(0);
}
template <>
__device__ __forceinline__ bool DgmmGeamIsZero<cuComplex>(const cuComplex& v) {
  return v.x == 0.0f && v.y == 0.0f;
}
template <>
__device__ __forceinline__ bool DgmmGeamIsZero<cuDoubleComplex>(const cuDoubleComplex& v) {
  return v.x == 0.0 && v.y == 0.0;
}

// ── dgmm 单元素计算（mode=0 逐行 x[i·incx]；mode=1 逐列 x[j·incx] —— dsem 钉死）──
template <typename T>
__device__ __forceinline__ void DgmmComputeOne(const T* a, const T* x, T* c, int m, int n,
                                               int lda, int ldc, int incx, int mode, int e) {
  const int i = e % m;
  const int j = e / m;
  const int xi = (mode == 0) ? i : j;
  c[(size_t)i + (size_t)j * ldc] =
      DgmmGeamMul<T>(a[(size_t)i + (size_t)j * lda], x[(size_t)xi * incx]);
}

// ── geam op(X)(i,j)：N → X(i,j)；T/C → X(j,i)；trans=C → 取出值共轭（gsem 钉死）──
template <typename T>
__device__ __forceinline__ T GeamOpEl(const T* x, int ld, int i, int j, int trans) {
  const int r = (trans == 0) ? i : j;
  const int cc = (trans == 0) ? j : i;
  T v = x[(size_t)r + (size_t)cc * ld];
  if (trans == 2) {
    v = DgmmGeamConj<T>(v);
  }
  return v;
}

// ── geam 单元素计算（α/β 短路状态机 —— gAB 探针钉死）────────────────────────────
//   α==0 → A 不读（termA 缺席）；β==0 → B 不读；α0∧β0 → C := +0；
//   否则 C = α·op(A) + β·op(B)（自然 IEEE）。分支模型（非 0+x 累加模型）——
//   避免人工 +0 改变 -0 符号角点。
template <typename T>
__device__ __forceinline__ void GeamComputeOne(const T* a, const T* b, T* c, T alpha, T beta,
                                               int m, int n, int lda, int ldb, int ldc, int ta,
                                               int tb, int e) {
  const int i = e % m;
  const int j = e / m;
  const bool aZero = DgmmGeamIsZero<T>(alpha);
  const bool bZero = DgmmGeamIsZero<T>(beta);
  T result;
  if (!aZero && !bZero) {
    result = DgmmGeamAdd<T>(DgmmGeamMul<T>(alpha, GeamOpEl<T>(a, lda, i, j, ta)),
                            DgmmGeamMul<T>(beta, GeamOpEl<T>(b, ldb, i, j, tb)));
  } else if (!aZero) {
    result = DgmmGeamMul<T>(alpha, GeamOpEl<T>(a, lda, i, j, ta));
  } else if (!bZero) {
    result = DgmmGeamMul<T>(beta, GeamOpEl<T>(b, ldb, i, j, tb));
  } else {
    result = DgmmGeamZero<T>();  // α0∧β0 → C := +0（A/B 不读）。
  }
  c[(size_t)i + (size_t)j * ldc] = result;
}

}  // namespace dgmmgeam_detail
}  // namespace kernels
}  // namespace opencuda

// ════════════════════════════════════════════════════════════════════════════
// extern "C" 入口（8 = dgmm_{f32,f64,c32,z64} + geam_{f32,f64,c32,z64}）。
// 形参顺序 = 启动器 dgmmgeam_launcher.cc 的 kernel_params（逐字一致）。
// ════════════════════════════════════════════════════════════════════════════

// 一元素一线程 grid-stride（total = m·n ≤ INT32_MAX 由 family 准入保证）。
#define DGMMGEAM_DEFINE_DGMM(SUF, T)                                                     \
  extern "C" __global__ void dgmm_##SUF(const T* a, const T* x, T* c, int m, int n,      \
                                        int lda, int ldc, int incx, int mode) {          \
    const int total = m * n;                                                             \
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;                               \
    const int stride = gridDim.x * blockDim.x;                                           \
    for (int e = tid; e < total; e += stride) {                                          \
      opencuda::kernels::dgmmgeam_detail::DgmmComputeOne<T>(a, x, c, m, n, lda, ldc,     \
                                                            incx, mode, e);              \
    }                                                                                    \
  }

DGMMGEAM_DEFINE_DGMM(f32, float)
DGMMGEAM_DEFINE_DGMM(f64, double)
DGMMGEAM_DEFINE_DGMM(c32, cuComplex)
DGMMGEAM_DEFINE_DGMM(z64, cuDoubleComplex)

#undef DGMMGEAM_DEFINE_DGMM

#define DGMMGEAM_DEFINE_GEAM(SUF, T)                                                     \
  extern "C" __global__ void geam_##SUF(const T* a, const T* b, T* c, T alpha, T beta,   \
                                        int m, int n, int lda, int ldb, int ldc, int ta, \
                                        int tb) {                                        \
    const int total = m * n;                                                             \
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;                               \
    const int stride = gridDim.x * blockDim.x;                                           \
    for (int e = tid; e < total; e += stride) {                                          \
      opencuda::kernels::dgmmgeam_detail::GeamComputeOne<T>(a, b, c, alpha, beta, m, n,  \
                                                            lda, ldb, ldc, ta, tb, e);   \
    }                                                                                    \
  }

DGMMGEAM_DEFINE_GEAM(f32, float)
DGMMGEAM_DEFINE_GEAM(f64, double)
DGMMGEAM_DEFINE_GEAM(c32, cuComplex)
DGMMGEAM_DEFINE_GEAM(z64, cuDoubleComplex)

#undef DGMMGEAM_DEFINE_GEAM
