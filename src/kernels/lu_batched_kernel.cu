// OpenCuda · 自写内核 · LU/QR batched 族（getrf/getri/getrs Batched · 部分主元 LU）
//
// 任务：T-cublas-v1-lu-qr-batched · SA-0125（阶段 3 攻坚难尾第二批：12 符号 W→T）
//
// ── 语义（全部 SA-0125 探针钉死，2026-12-11，~/sa0125/probe/ + out/）──────────────
//
//   **LU 格式（LAPACK，原地覆写）**：Aarray[b] 指向 n×n（列主序，slot (i,j)=i+j*lda，
//   lda≥n）；getrf 原地把 A 改写为 L\U —— 对角下 = L 倍乘子（单位对角隐式），
//   对角及以上 = U。fmt_with_official_P 探针：用官方 P 驱动 RefLuWithPivots 复现官方
//   LU（C maxabsdiff=1.8e-7 / Z=4.4e-16 / D **逐位一致**）→ 格式钉死。
//
//   **pivot（P）**：1-based（值域 1..n），**总被写**（单位阵 → [1,2,3,4]；初值 999 消失）。
//   P[b*n+k] = 步 k 的行交换目标（1-based）。**规则 = 第一最大 |a|**（LAPACK IDAMAX）：
//     实数 |a|=fabs；复数 |a|=sqrt(re²+im²)（**判别探针 min_pivot**：col0=[1,3i] 官方选
//     行1=|a|max 非实部max；col0=[2+2i,3i] 官方选行1=|a|max 非 L1=|re|+|im|max → 钉死模）。
//     tie_S/C：行0/1 平手→选行0；行2/3 平手→选行2（第一最大）。**确定性**（det 5 进程
//     逐位一致；tie 3 跑一致）。**内核用平方模 re²+im² 比较（保序等价，避 sqrt 舍入）**。
//
//   **info（逐操作不一致 —— 本批核心难点，文档+实证双确认）**：
//     - getrf：info = **设备** int 数组[batchSize]，逐矩阵：0=成功；k=奇异（U(k,k)=0，
//       **1-based**，奇异步停止分解 → 部分 LU）；rc 恒 0（奇异不报错）。
//     - getri：info = **设备** int 数组[batchSize]，逐矩阵：0=成功；k=奇异。奇异输入 →
//       rc=0 + info=k + C=inf/nan（朴素除零复刻）。
//     - getrs：info = **host** int **标量**（只 info[0]；succ2 探针 batch=2 → 只写[0]，
//       [1] 保持初值）。0=成功；-j=第 j 参数非法（j 1-based 不含 handle：trans=1,n=2,
//       nrhs=3,Aarray=4,lda=5,devIpiv=6,Barray=7,ldb=8）。**host 代码写**（内核不碰 info）；
//       奇异 LU → rc=0 + info=0（标量不报逐矩阵奇异）+ B=inf/nan。
//
//   **getri**：消费 LU+P（1-based）；**A 只读**；C≠A → 本地（逐列解 A·x=e_j，Method B）；
//   **C==A 混叠官方支持**（getri_alias relerr 同非混叠）→ 混叠**转发**（Method B 非混叠安全，
//   混叠会覆写 A 的 LU → 后续列读坏；转发交官方，窄准入非 EP）。
//
//   **getrs**：trans=N（A·X=B）/ T（A^T·X=B）/ C（A^H·X=B 共轭转置；实数 C=T）。**B 原地**
//   （in/out：入参 B，出参解）；**A 只读**。数学：A=P^T·L·U（P·A=L·U）；trans=N → L·U·X=P·B
//   （P·B=按 ipiv 顺序交换，前代 L，回代 U）；trans=T → U^T·L^T·P·X=B（前代 U^T，回代 L^T，
//   P^{-1}=逆序交换）；trans=C → U^H·L^H·P·X=B（同 T 但 U/L 取共轭）。**全部镜像已验证参照
//   RefSolveFromLu**（getrs_S/C/Z vs_ref ~1e-7/1e-16，model 检验 A^(T/H)@X=B 通过）。
//
//   **lda**：只读写 n×n 块；padding（行 n..lda-1）**不动**（lda 探针：NaN 填充全保留）。
//   **奇异**：getrf 停（部分 LU）+info=k；getri/getrs → inf/nan（朴素除零，IEEE 复刻）。
//
// ── 并行与确定性 ───────────────────────────────────────────────────────────────
//
//   单个 LU 分解是**串行递推**（pivot 依赖前步）→ **矩阵内不并行**（SA-0124 坑#6：
//   强行矩阵内并行会竞态）。**并行粒度 = batch 维**：一矩阵一线程（grid-stride），
//   矩阵间独立无竞态。固定求和序（逐项减，非树归约）→ 跨运行逐位自洽（det 5 进程）。
//   复杂度 O(n³) 单线程/矩阵 —— 性能非目标（§3.3）+ observed=0（full_surface 实核）。
//
// ── 形参顺序 = 启动器 lu_batched_launcher.cc 的 kernel_params 顺序（逐字一致）──────
//   extern "C" 必须（PTX 里是 C 名，cuModuleGetFunction 按 C 名找）。注释只用 // 行注释。
//   grid-stride：grid=min(batchSize, cap)，block=256；thread t 处理矩阵 t, t+stride, ...。

#include <cuComplex.h>  // cuComplex（=float2）/ cuDoubleComplex（=double2）

namespace opencuda {
namespace kernels {
namespace luqr_detail {

// ── 标量运算 traits（T = float / double / cuComplex / cuDoubleComplex）──────────
// 复数 = 分量运算（IEEE：除零 → inf/nan 传播 ✓ 奇异语义依赖）。

template <typename T>
__device__ __forceinline__ T LuZero() {
  return static_cast<T>(0);
}
template <>
__device__ __forceinline__ cuComplex LuZero<cuComplex>() {
  cuComplex z;
  z.x = 0.0f;
  z.y = 0.0f;
  return z;
}
template <>
__device__ __forceinline__ cuDoubleComplex LuZero<cuDoubleComplex>() {
  cuDoubleComplex z;
  z.x = 0.0;
  z.y = 0.0;
  return z;
}

template <typename T>
__device__ __forceinline__ T LuOne() {
  return static_cast<T>(1);
}
template <>
__device__ __forceinline__ cuComplex LuOne<cuComplex>() {
  cuComplex z;
  z.x = 1.0f;
  z.y = 0.0f;
  return z;
}
template <>
__device__ __forceinline__ cuDoubleComplex LuOne<cuDoubleComplex>() {
  cuDoubleComplex z;
  z.x = 1.0;
  z.y = 0.0;
  return z;
}

template <typename T>
__device__ __forceinline__ T LuMul(T a, T b) {
  return static_cast<T>(a * b);
}
template <>
__device__ __forceinline__ cuComplex LuMul<cuComplex>(cuComplex a, cuComplex b) {
  cuComplex r;
  r.x = a.x * b.x - a.y * b.y;
  r.y = a.x * b.y + a.y * b.x;
  return r;
}
template <>
__device__ __forceinline__ cuDoubleComplex LuMul<cuDoubleComplex>(cuDoubleComplex a,
                                                                   cuDoubleComplex b) {
  cuDoubleComplex r;
  r.x = a.x * b.x - a.y * b.y;
  r.y = a.x * b.y + a.y * b.x;
  return r;
}

template <typename T>
__device__ __forceinline__ T LuAdd(T a, T b) {
  return static_cast<T>(a + b);
}
template <>
__device__ __forceinline__ cuComplex LuAdd<cuComplex>(cuComplex a, cuComplex b) {
  cuComplex r;
  r.x = a.x + b.x;
  r.y = a.y + b.y;
  return r;
}
template <>
__device__ __forceinline__ cuDoubleComplex LuAdd<cuDoubleComplex>(cuDoubleComplex a,
                                                                   cuDoubleComplex b) {
  cuDoubleComplex r;
  r.x = a.x + b.x;
  r.y = a.y + b.y;
  return r;
}

template <typename T>
__device__ __forceinline__ T LuSub(T a, T b) {
  return static_cast<T>(a - b);
}
template <>
__device__ __forceinline__ cuComplex LuSub<cuComplex>(cuComplex a, cuComplex b) {
  cuComplex r;
  r.x = a.x - b.x;
  r.y = a.y - b.y;
  return r;
}
template <>
__device__ __forceinline__ cuDoubleComplex LuSub<cuDoubleComplex>(cuDoubleComplex a,
                                                                   cuDoubleComplex b) {
  cuDoubleComplex r;
  r.x = a.x - b.x;
  r.y = a.y - b.y;
  return r;
}

template <typename T>
__device__ __forceinline__ T LuDiv(T a, T b) {
  return static_cast<T>(a / b);
}
template <>
__device__ __forceinline__ cuComplex LuDiv<cuComplex>(cuComplex a, cuComplex b) {
  // 复数除法：a/b = a·conj(b)/|b|²（分量序固定 → 确定性）。
  const float denom = b.x * b.x + b.y * b.y;
  cuComplex r;
  r.x = (a.x * b.x + a.y * b.y) / denom;
  r.y = (a.y * b.x - a.x * b.y) / denom;
  return r;
}
template <>
__device__ __forceinline__ cuDoubleComplex LuDiv<cuDoubleComplex>(cuDoubleComplex a,
                                                                   cuDoubleComplex b) {
  const double denom = b.x * b.x + b.y * b.y;
  cuDoubleComplex r;
  r.x = (a.x * b.x + a.y * b.y) / denom;
  r.y = (a.y * b.x - a.x * b.y) / denom;
  return r;
}

// 共轭（实数 = 恒等；复数 = 虚部取反）。trans=C 时对元素取共轭。
template <typename T>
__device__ __forceinline__ T LuConj(T v) {
  return v;
}
template <>
__device__ __forceinline__ cuComplex LuConj<cuComplex>(cuComplex v) {
  cuComplex r;
  r.x = v.x;
  r.y = -v.y;
  return r;
}
template <>
__device__ __forceinline__ cuDoubleComplex LuConj<cuDoubleComplex>(cuDoubleComplex v) {
  cuDoubleComplex r;
  r.x = v.x;
  r.y = -v.y;
  return r;
}

// 平方模 |a|²（pivot 比较用；保序等价 |a|，避 sqrt 舍入；判别探针钉死按模）。
// **重载函数（非模板特化 —— nvcc 对函数模板全特化选取失败，改重载彻底规避）**；
// 统一返回 double（避免 Z 的 float 溢出；良态阵 max 良好分离 → 精度差不影响 pivot）。
__device__ __forceinline__ double LuMag2(float v) {
  return static_cast<double>(v) * static_cast<double>(v);
}
__device__ __forceinline__ double LuMag2(double v) {
  return v * v;
}
__device__ __forceinline__ double LuMag2(cuComplex v) {
  return static_cast<double>(v.x) * v.x + static_cast<double>(v.y) * v.y;
}
__device__ __forceinline__ double LuMag2(cuDoubleComplex v) {
  return v.x * v.x + v.y * v.y;
}

// ── getrf 主体（部分主元 LU；一矩阵一线程；串行递推）────────────────────────────
// A：n×n 列主序（slot (i,j)=i+j*lda，lda≥n），原地改写为 L\U。
// Parray：输出 pivot（1-based，总写）。infoArray：输出逐矩阵 info（0 成功 / k 奇异 1-based）。
template <typename T>
__device__ __forceinline__ void LuGetrfBody(const T* const* Aarray, int* Parray, int* infoArray,
                                            int n, int lda, int b) {
  T* A = const_cast<T*>(Aarray[b]);
  int info = 0;
  for (int k = 0; k < n; ++k) {
    // pivot：第一最大 |a_ik|（i=k..n-1）；平方模比较（保序，自然精度）；平手取先到（严格 >）。
    int p = k;
    auto best = LuMag2(A[k + (size_t)k * lda]);
    for (int i = k + 1; i < n; ++i) {
      const auto v = LuMag2(A[i + (size_t)k * lda]);
      if (v > best) { best = v; p = i; }
    }
    Parray[(size_t)b * n + k] = p + 1;  // 1-based，总写。
    if (best == 0) { info = k + 1; break; }  // 奇异（1-based），停止分解。
    if (p != k) {
      // 交换行 k 与 p（仅 n×n 块，列 0..n-1；padding 不动）。
      for (int j = 0; j < n; ++j) {
        const T tmp = A[k + (size_t)j * lda];
        A[k + (size_t)j * lda] = A[p + (size_t)j * lda];
        A[p + (size_t)j * lda] = tmp;
      }
    }
    // 缩放 + 更新（right-looking；序镜像 RefLu → D 逐位一致的算法/序）。
    const T inv = LuDiv<T>(LuOne<T>(), A[k + (size_t)k * lda]);
    for (int i = k + 1; i < n; ++i) {
      A[i + (size_t)k * lda] = LuMul<T>(A[i + (size_t)k * lda], inv);
      const T f = A[i + (size_t)k * lda];
      for (int j = k + 1; j < n; ++j) {
        A[i + (size_t)j * lda] = LuSub<T>(A[i + (size_t)j * lda], LuMul<T>(f, A[k + (size_t)j * lda]));
      }
    }
  }
  infoArray[b] = info;
}

// ── getri 主体（求逆；一矩阵一线程；C≠A —— 混叠由准入转发）──────────────────────
// A：LU（只读）。Parray：pivot（1-based）。Carray：输出逆（n×n，ldc）。
// Method B（镜像 RefInverseFromLu，getri_S/C/Z vs_ref ~1e-7/1e-16，A@Ainv=I 通过）：
//   逐列 j 解 A·x = e_j（P·A=L·U → L·U·x = P·e_j）：C[:,j]=e_j → 施加 P（交换）→
//   前代 L（升序原地）→ 回代 U（降序原地）。**全程原地写 C[:,j]，无局部数组**（任意 n）。
//   奇异（U(k,k)=0）→ info=k+1（1-based）；C 仍逐列朴素除零 → inf/nan（与官方一致）。
template <typename T>
__device__ __forceinline__ void LuGetriBody(const T* const* Aarray, const int* Parray,
                                            T* const* Carray, int* infoArray, int n, int lda,
                                            int ldc, int b) {
  const T* A = Aarray[b];
  const int* ipiv = Parray + (size_t)b * n;
  T* C = Carray[b];
  int info = 0;
  // 奇异检测（U(k,k)=0 → info=k+1，1-based；与官方 getri_sing 探针一致）。
  for (int k = 0; k < n; ++k) {
    if (LuMag2(A[k + (size_t)k * lda]) == 0) { info = k + 1; break; }
  }
  // 逐列解 A·x = e_j。
  for (int j = 0; j < n; ++j) {
    // C[:,j] = e_j。
    for (int k = 0; k < n; ++k) {
      C[k + (size_t)j * ldc] = (k == j) ? LuOne<T>() : LuZero<T>();
    }
    // 施加 P：P·e_j（k=0..n-1 交换 col[k], col[ipiv[k]-1]；q 由 ipiv 1-based → 0-based）。
    for (int k = 0; k < n; ++k) {
      const int q = ipiv[k] - 1;
      const T tmp = C[k + (size_t)j * ldc];
      C[k + (size_t)j * ldc] = C[q + (size_t)j * ldc];
      C[q + (size_t)j * ldc] = tmp;
    }
    // 前代 L（单位对角；升序原地）：L[i,m]=A[i+m*lda]（i>m）。
    for (int i = 1; i < n; ++i) {
      T s = C[i + (size_t)j * ldc];
      for (int m = 0; m < i; ++m) {
        s = LuSub<T>(s, LuMul<T>(A[i + (size_t)m * lda], C[m + (size_t)j * ldc]));
      }
      C[i + (size_t)j * ldc] = s;
    }
    // 回代 U（降序原地）：U[i,m]=A[i+m*lda]（i≤m）。
    for (int i = n - 1; i >= 0; --i) {
      T s = C[i + (size_t)j * ldc];
      for (int m = i + 1; m < n; ++m) {
        s = LuSub<T>(s, LuMul<T>(A[i + (size_t)m * lda], C[m + (size_t)j * ldc]));
      }
      C[i + (size_t)j * ldc] = LuDiv<T>(s, A[i + (size_t)i * lda]);
    }
  }
  infoArray[b] = info;
}

// ── getrs 主体（求解；一矩阵一线程；B 原地；info 由 host 写 —— 内核不碰）──────────
// A：LU（只读）。devIpiv：pivot（1-based）。Barray：n×nrhs（ldb），原地改写为解。
// trans：0=N（A·X=B）；1=T（A^T·X=B）；2=C（A^H·X=B）。镜像 RefSolveFromLu。
// **全程原地写 B[:,c]，无局部数组**（任意 n）。
template <typename T>
__device__ __forceinline__ void LuGetrsBody(const T* const* Aarray, const int* devIpiv,
                                            T* const* Barray, int trans, int n, int nrhs, int lda,
                                            int ldb, int b) {
  const T* A = Aarray[b];
  const int* ipiv = devIpiv + (size_t)b * n;
  T* B = Barray[b];
  // L[i,m]（i>m）= A[i+m*lda]；U[i,m]（i≤m）= A[i+m*lda]。
  for (int c = 0; c < nrhs; ++c) {
    T* col = B + (size_t)c * ldb;  // 原地列缓冲（col[i] = B[i + c*ldb]）。
    if (trans == 0) {
      // P·col（顺序交换）→ 前代 L（升序）→ 回代 U（降序）。全原地。
      for (int k = 0; k < n; ++k) {
        const int q = ipiv[k] - 1;
        const T tmp = col[k];
        col[k] = col[q];
        col[q] = tmp;
      }
      for (int i = 1; i < n; ++i) {
        T s = col[i];
        for (int m = 0; m < i; ++m) s = LuSub<T>(s, LuMul<T>(A[i + (size_t)m * lda], col[m]));
        col[i] = s;
      }
      for (int i = n - 1; i >= 0; --i) {
        T s = col[i];
        for (int m = i + 1; m < n; ++m) s = LuSub<T>(s, LuMul<T>(A[i + (size_t)m * lda], col[m]));
        col[i] = LuDiv<T>(s, A[i + (size_t)i * lda]);
      }
    } else {
      // trans=T/C：A=P^T·L·U → A^T=U^T·L^T·P（T）/ A^H=U^H·L^H·P（C）。解 U^?·L^?·(P·X)=B。
      // ① 前代 U^?（下三角，升序原地）：U^T[i,m]=U[m,i]=A[m+i*lda]（m<i）；diag=U[i,i]。
      //    C 取共轭。② 回代 L^?（上三角单位，降序原地）：L^T[i,m]=L[m,i]=A[m+i*lda]（m>i）。
      //    ③ P^{-1}·（逆序交换）。全原地 col。
      const bool conj = (trans == 2);
      for (int i = 0; i < n; ++i) {
        T s = col[i];
        for (int m = 0; m < i; ++m) {
          T u = A[m + (size_t)i * lda];  // U[m,i]
          if (conj) u = LuConj<T>(u);
          s = LuSub<T>(s, LuMul<T>(u, col[m]));
        }
        T d = A[i + (size_t)i * lda];  // U[i,i]
        if (conj) d = LuConj<T>(d);
        col[i] = LuDiv<T>(s, d);
      }
      for (int i = n - 1; i >= 0; --i) {
        T s = col[i];
        for (int m = i + 1; m < n; ++m) {
          T l = A[m + (size_t)i * lda];  // L[m,i]
          if (conj) l = LuConj<T>(l);
          s = LuSub<T>(s, LuMul<T>(l, col[m]));
        }
        col[i] = s;  // L 单位对角 → 无除。
      }
      // P^{-1}（逆序交换）。
      for (int k = n - 1; k >= 0; --k) {
        const int q = ipiv[k] - 1;
        const T tmp = col[k];
        col[k] = col[q];
        col[q] = tmp;
      }
    }
  }
  // info 由 host 写（host 标量）—— 内核不碰。
}

}  // namespace luqr_detail
}  // namespace kernels
}  // namespace opencuda

// ════════════════════════════════════════════════════════════════════════════
// extern "C" 入口（12 个 = 3 操作 × 4 类型）。形参顺序 = 启动器 kernel_params。
// grid-stride：一矩阵一线程（thread t 处理矩阵 t, t+stride, ...）。
// ════════════════════════════════════════════════════════════════════════════

#define LUQR_DEFINE_GETRF(SUF, T)                                                       \
  extern "C" __global__ void lu_getrf_##SUF(const T* const* Aarray, int* Parray,        \
                                            int* infoArray, int n, int lda,             \
                                            int batchSize) {                            \
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;                              \
    const int stride = gridDim.x * blockDim.x;                                          \
    for (int b = tid; b < batchSize; b += stride) {                                     \
      opencuda::kernels::luqr_detail::LuGetrfBody<T>(Aarray, Parray, infoArray, n, lda, \
                                                     b);                                \
    }                                                                                    \
  }

#define LUQR_DEFINE_GETRI(SUF, T)                                                       \
  extern "C" __global__ void lu_getri_##SUF(const T* const* Aarray, const int* Parray,  \
                                            T* const* Carray, int* infoArray, int n,    \
                                            int lda, int ldc, int batchSize) {          \
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;                              \
    const int stride = gridDim.x * blockDim.x;                                          \
    for (int b = tid; b < batchSize; b += stride) {                                     \
      opencuda::kernels::luqr_detail::LuGetriBody<T>(Aarray, Parray, Carray, infoArray, \
                                                     n, lda, ldc, b);                   \
    }                                                                                    \
  }

#define LUQR_DEFINE_GETRS(SUF, T)                                                       \
  extern "C" __global__ void lu_getrs_##SUF(const T* const* Aarray, const int* devIpiv, \
                                            T* const* Barray, int trans, int n,         \
                                            int nrhs, int lda, int ldb,                 \
                                            int batchSize) {                            \
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;                              \
    const int stride = gridDim.x * blockDim.x;                                          \
    for (int b = tid; b < batchSize; b += stride) {                                     \
      opencuda::kernels::luqr_detail::LuGetrsBody<T>(Aarray, devIpiv, Barray, trans,    \
                                                     n, nrhs, lda, ldb, b);             \
    }                                                                                    \
  }

LUQR_DEFINE_GETRF(f32, float)
LUQR_DEFINE_GETRF(f64, double)
LUQR_DEFINE_GETRF(c32, cuComplex)
LUQR_DEFINE_GETRF(z64, cuDoubleComplex)

LUQR_DEFINE_GETRI(f32, float)
LUQR_DEFINE_GETRI(f64, double)
LUQR_DEFINE_GETRI(c32, cuComplex)
LUQR_DEFINE_GETRI(z64, cuDoubleComplex)

LUQR_DEFINE_GETRS(f32, float)
LUQR_DEFINE_GETRS(f64, double)
LUQR_DEFINE_GETRS(c32, cuComplex)
LUQR_DEFINE_GETRS(z64, cuDoubleComplex)

#undef LUQR_DEFINE_GETRF
#undef LUQR_DEFINE_GETRI
#undef LUQR_DEFINE_GETRS