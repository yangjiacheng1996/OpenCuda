// OpenCuda · 自写内核 · fp16/bf16 GEMM（fp32 累加 + 可选 bias epilogue）
//
// 任务：T-kernel-fp16-bf16-gemm · SA-0094
//
// ── 语义 ────────────────────────────────────────────────────────────────────
//
//   D(i,j) = alpha * op(A)(i,j·) · op(B)(·,j) + beta * C(i,j) [+ bias(i)]
//
// 下标公式 / 主序约定与 fp32 内核（gemm_kernel.cu）**逐字一致**（那就是验收判据，
// 与 tests/differential/lib/probe_cublas.py 的 resolve_layout() 对齐）：
//
//   opA(i, p)   i<m, p<k
//     ROW major:  trans_a ? A[p*lda + i] : A[i*lda + p]
//     COL major:  trans_a ? A[i*lda + p] : A[p*lda + i]
//   （B / C / D 同理，记忆法：转置会把下标的两个分量对调）
//
// bias：按 D 的**逻辑行** i 索引（bias[i] 加到第 i 行的每一列）——
// 对齐 cublasLt 的 CUBLASLT_EPILOGUE_BIAS（bias 向量长度 = D 的行数 m）。
// **该语义以官方差分为准**（SA-0094 的逐形状差分就是干这个的）。
//
// ── 为什么用 WMMA（选型结论，详见 SA-0094 报告）──────────────────────────────
//
// * fp16 WMMA 需 sm_70+，bf16 WMMA 需 sm_80+ → 本项目 PTX arch = compute_80
//   （CMakeLists 的 OPENCUDA_PTX_ARCH），基线 sm_89（RTX 4070）满足；
// * WMMA 的累加器就是 **fp32** —— 与官方 COMPUTE_32F 路径同语义。
//   fp32 内核避开 tensor core 是因为 TF32 尾数只有 10 位；fp16/bf16 没有
//   那个问题（输入本来就是 fp16/bf16，乘积在 fp32 里精确）；
// * 正确性优先（任务书 §二）：WMMA 把碎片布局藏在 API 后面，比手写
//   inline PTX mma 的寄存器排布**难错**，本批不做性能优化 → 选 WMMA。
//
// ── 三条从 fp32 内核继承的规矩 ──────────────────────────────────────────────
//
// 1. C 与 D 可以是同一个指针（in-place）→ epilogue 里每个元素**先读 C 再写 D**，
//    且每个元素恰好由一个线程负责（读写同线程 → 别名安全）；
// 2. 不用 __restrict__（C/D 可能别名）；
// 3. BLAS 的「不读」约定：alpha == 0 → 不读 A/B；beta == 0 → 不读 C。
//
// ── 分块参数 ─────────────────────────────────────────────────────────────────
//
// 一个 block 算 64×64 的输出块；blockDim = 128（4 个 warp）；
// 每 warp 算 32×32（2×2 个 16×16×16 的 WMMA 碎片）；K 维按 32 分块。
//
// 共享内存：A 块 64×32 + B 块 32×64（元素类型各 2 字节）+ fp32 暂存 64×64
// = 4KB + 4KB + 16KB = 24KB < 48KB 默认上限。
//
// ── GEMV 专用路径（SA-0096 · T-kernel-m1-optimization）──────────────────────
//
// m==1 或 n==1 的形状（decode 的 GEMV-like 主场景）不走 WMMA：64×64 tile 对
// 单行/单列输出浪费 63/64，且 grid 只有几个 block（60 个 SM 吃不饱）。
// 专用路径按「流式矩阵的 p 维是否连续」分两种模式（详见下方 GEMV 注释块）：
//
//   * gemv_row_*（n==1）：输出 D(i,0)，i = 0..m-1 —— 每行一个点积
//     opA(i,:) · opB(:,0) + bias(i)。**torch 真实 decode 派发就是这个方向**
//     （SA-0095 §3.1 官方 trace 实证：m=out_features / n=batch=1 / transa=T /
//     COL / bias 长度 m）；
//   * gemv_col_*（m==1）：输出 D(0,j)，j = 0..n-1 —— 每列一个点积
//     opA(0,:) · opB(:,j) + bias(0)（SA-0094 §8 微基准与 60 形状差分用的方向）。
//
// 模式 1「block-per-output + 归约」：256 线程一个输出（流式矩阵 p 维连续时，
// lane 连续读 → 合并访存）；模式 2「thread-per-output + p 循环」：每线程一个
// 输出（流式矩阵 p 维跨步但沿输出维连续时，线程间合并读 → 仍打满带宽，
// 且无归约）。**为什么必须有模式 2**：ROW 主序 m=1 的 B 是 p 跨步 / j 连续 ——
// 模式 1 对它按列跨步读 → 32–64× 过度 fetch，实测比 WMMA 慢 2–5×（SA-0096
// 第一轮微基准的 m1_row 表）；模式 2 修复后与官方同量级。
//
// 为什么 block-per-output 而不是 tensor core：M=1/N=1 是**带宽瓶颈**不是
// 算力瓶颈 —— 每输出元素读 k 个 A 元素 + 共享一个 k 长的向量；256 线程把
// k 维切给线程做 fp32 累加再块内归约，全局访问全部连续（布局允许时）→ 可打满
// 带宽。归约顺序是**固定的树**（warp shuffle → 8 路跨 warp）→ 确定性可复跑。
//
// 数值语义与 WMMA 路径完全一致：fp32 累加、alpha==0 不读 A/B、beta==0 不读 C、
// C/D 可别名（epilogue 同一线程先读后写）、输出 round-to-nearest 回 T。
// **累加顺序与 WMMA 不同**（线程分片 + 树归约 vs 顺序 K）→ m==1/n==1 形状
// 的结果与优化前不逐位相同，但在既有档位内（SA-0096 报告 §数值差分）。
// m>1 且 n>1 的形状仍走 WMMA 原路径（逐位稳定红线）。

#include "gemm_half_launcher.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <mma.h>

namespace opencuda {
namespace kernels {
// ⚠️ 用**具名** detail 命名空间而不是匿名命名空间：文件末尾的 extern "C"
// 内核入口（全局作用域）要引用这里的模板主体。
namespace gemm_half_detail {

// 分块参数（启动器 gemm_half_launcher.cc 里的常数必须与此一致）。
constexpr int kTileM = 64;
constexpr int kTileN = 64;
constexpr int kTileK = 32;
constexpr int kBlockThreads = 128;   // 4 个 warp
constexpr int kWarpTileM = 32;
constexpr int kWarpTileN = 32;
constexpr int kWmmaM = 16;
constexpr int kWmmaN = 16;
constexpr int kWmmaK = 16;
// GEMV 专用路径：一个 block 一个输出（启动器 gemm_half_launcher.cc 里的
// kGemvBlockThreads 必须与此一致）。
constexpr int kGemvBlockThreads = 256;   // 8 个 warp

// fp32 → T 的转换（round-to-nearest-even，与官方的输出舍入一致；
// 差分验证「输出逐位一致率」时会看到绝大多数元素逐位相同）。
template <typename T>
__device__ __forceinline__ T RoundToType(float value);

template <>
__device__ __forceinline__ __half RoundToType<__half>(float value) {
  return __float2half(value);   // RN
}

template <>
__device__ __forceinline__ __nv_bfloat16 RoundToType<__nv_bfloat16>(float value) {
  return __float2bfloat16_rn(value);
}

// fp32 ← T 的精确解码（无损）。
template <typename T>
__device__ __forceinline__ float DecodeType(T value);

template <>
__device__ __forceinline__ float DecodeType<__half>(__half value) {
  return __half2float(value);
}

template <>
__device__ __forceinline__ float DecodeType<__nv_bfloat16>(__nv_bfloat16 value) {
  return __bfloat162float(value);
}

// 存储矩阵下标（与 fp32 内核逐字一致）：
// rs/cs = 存储矩阵的行/列；ROW → rs*ld+cs；COL → cs*ld+rs。
__device__ __forceinline__ int StoredIndex(bool row_major, int ld, int rs, int cs) {
  return row_major ? (rs * ld + cs) : (cs * ld + rs);
}

// 模板化的内核主体（fp16 / bf16 各实例化一份）。
template <typename T>
__device__ __forceinline__ void GemmHalfBody(
    const T* a_ptr, const T* b_ptr, const T* c_ptr, T* d_ptr, const T* bias_ptr,
    int m, int n, int k, int lda, int ldb, int ldc, int ldd, int flags,
    float alpha, float beta) {
  using namespace nvcuda::wmma;

  const bool trans_a = (flags & kGemmFlagTransA) != 0;
  const bool trans_b = (flags & kGemmFlagTransB) != 0;
  const bool row_a = (flags & kGemmFlagRowMajorA) != 0;
  const bool row_b = (flags & kGemmFlagRowMajorB) != 0;
  const bool row_c = (flags & kGemmFlagRowMajorC) != 0;
  const bool row_d = (flags & kGemmFlagRowMajorD) != 0;
  const bool use_bias = (flags & kGemmHalfFlagBias) != 0;

  // WMMA 的 load/store 要求指针 256 位（32 字节）对齐、ld 是 8 的倍数
  // （16 位类型）→ 共享内存显式 __align__(32)，ld 取 32 / 64（都是 8 的倍数）。
  __shared__ __align__(32) T tile_a[kTileM][kTileK];    // 逻辑 opA 块（m×k 向）
  __shared__ __align__(32) T tile_b[kTileK][kTileN];    // 逻辑 opB 块（k×n 向）
  __shared__ __align__(32) float stage[kTileM][kTileN]; // fp32 累加器暂存

  const int m_begin = blockIdx.y * kTileM;
  const int n_begin = blockIdx.x * kTileN;
  const int tx = threadIdx.x;

  // 「连续的那个下标」：让同一批线程读**连续**的全局内存（与 fp32 内核同推导：
  // p 连续当且仅当 (row_major != trans)）。
  const bool a_p_inner = (row_a != trans_a);
  const bool b_j_inner = (row_b != trans_b);

  // 累加器：每 warp 2×2 个 fp32 碎片。
  fragment<accumulator, kWmmaM, kWmmaN, kWmmaK, float> acc[2][2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      fill_fragment(acc[i][j], 0.0f);
    }
  }

  // alpha == 0 → 不读 A/B（BLAS 约定；alpha 是内核参数 → 全网格一致 → 无发散）。
  if (alpha != 0.0f) {
    for (int k_begin = 0; k_begin < k; k_begin += kTileK) {
      // ── 装载 A 的逻辑块（kTileM × kTileK = 2048 个元素 / 128 线程 = 16 轮）──
#pragma unroll
      for (int t = 0; t < (kTileM * kTileK) / kBlockThreads; ++t) {
        const int linear = tx + t * kBlockThreads;
        int i = 0;
        int p = 0;
        if (a_p_inner) {
          i = linear / kTileK;
          p = linear % kTileK;
        } else {
          p = linear / kTileM;
          i = linear % kTileM;
        }
        const int gi = m_begin + i;
        const int gk = k_begin + p;
        T value = RoundToType<T>(0.0f);
        if (gi < m && gk < k) {
          const int rs = trans_a ? gk : gi;  // 存储矩阵的行
          const int cs = trans_a ? gi : gk;  // 存储矩阵的列
          value = a_ptr[StoredIndex(row_a, lda, rs, cs)];
        }
        tile_a[i][p] = value;  // 越界补 0 → 对累加无贡献
      }

      // ── 装载 B 的逻辑块（kTileK × kTileN = 2048 个元素 / 128 线程 = 16 轮）──
#pragma unroll
      for (int t = 0; t < (kTileK * kTileN) / kBlockThreads; ++t) {
        const int linear = tx + t * kBlockThreads;
        int p = 0;
        int j = 0;
        if (b_j_inner) {
          j = linear % kTileN;
          p = linear / kTileN;
        } else {
          p = linear % kTileK;
          j = linear / kTileK;
        }
        const int gk = k_begin + p;
        const int gj = n_begin + j;
        T value = RoundToType<T>(0.0f);
        if (gk < k && gj < n) {
          const int rs = trans_b ? gj : gk;  // 存储矩阵的行
          const int cs = trans_b ? gk : gj;  // 存储矩阵的列
          value = b_ptr[StoredIndex(row_b, ldb, rs, cs)];
        }
        tile_b[p][j] = value;  // 越界补 0
      }

      __syncthreads();

      // ── WMMA 内积（每 warp 32×32，K 维 2 个碎片步）───────────────────────
      const int warp_id = tx >> 5;
      const int warp_m = (warp_id >> 1) * kWarpTileM;
      const int warp_n = (warp_id & 1) * kWarpTileN;
      // ⚠️ fragment 的模板参数是 <Use, m, n, k, T, Layout> **六个** ——
      //    matrix_a / matrix_b 的 m/n/k 里有一个是占位（也写 16），
      //    少写一个会让 T 落进 int 槽 → 「type name is not allowed」（实测踩过）。
      fragment<matrix_a, 16, 16, 16, T, row_major> a_frag[2];
      fragment<matrix_b, 16, 16, 16, T, row_major> b_frag[2];
#pragma unroll
      for (int kf = 0; kf < kTileK / kWmmaK; ++kf) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          load_matrix_sync(a_frag[i], &tile_a[warp_m + i * kWmmaM][kf * kWmmaK],
                           kTileK);
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          load_matrix_sync(b_frag[j], &tile_b[kf * kWmmaK][warp_n + j * kWmmaN],
                           kTileN);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            mma_sync(acc[i][j], a_frag[i], b_frag[j], acc[i][j]);
          }
        }
      }

      __syncthreads();
    }
  }

  // ── 把 fp32 累加器写到共享暂存（行主序，ld = kTileN）──────────────────────
  {
    const int warp_id = tx >> 5;
    const int warp_m = (warp_id >> 1) * kWarpTileM;
    const int warp_n = (warp_id & 1) * kWarpTileN;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        store_matrix_sync(&stage[warp_m + i * kWmmaM][warp_n + j * kWmmaN],
                          acc[i][j], kTileN, mem_row_major);
      }
    }
  }

  __syncthreads();

  // ── epilogue：D = alpha*acc + beta*C [+ bias]，转回 T 写出 ────────────────
  //
  // 4096 个元素 / 128 线程 = 32 轮；每个元素恰好由一个线程负责
  // → 「先读 C 再写 D」在同线程内完成 → C/D 别名（in-place）安全。
#pragma unroll
  for (int t = 0; t < (kTileM * kTileN) / kBlockThreads; ++t) {
    const int linear = tx + t * kBlockThreads;
    const int i = linear / kTileN;
    const int j = linear % kTileN;
    const int gi = m_begin + i;
    const int gj = n_begin + j;
    if (gi >= m || gj >= n) {
      continue;
    }
    float value = alpha * stage[i][j];
    if (beta != 0.0f) {
      // 先读 C（beta == 0 时**不读** —— C 里可能有 NaN/Inf，官方也不读）。
      const float c_value = DecodeType<T>(
          c_ptr[StoredIndex(row_c, ldc, gi, gj)]);
      value += beta * c_value;
    }
    if (use_bias) {
      value += DecodeType<T>(bias_ptr[gi]);
    }
    d_ptr[StoredIndex(row_d, ldd, gi, gj)] = RoundToType<T>(value);
  }
}

// ── GEMV 专用路径（SA-0096）──────────────────────────────────────────────────
//
// 两个模板主体（row = n==1 / col = m==1）+ 共用的块归约。
// 下标推导与 GemmHalfBody 的 StoredIndex 公式同源（逐字复用其约定），
// 只是把「固定 i（或 j）、遍历 p」的一维访问摊开成 base + p*step 形式：
//
//   gemv_row（n==1，输出 D(i,0)）：
//     opA(i,p)：连续当且仅当 row_a != trans_a（base = i*lda，step 1）；
//               否则跨步（base = i，step = lda）。
//     opB(p,0)：连续当且仅当 row_b == trans_b（base = 0，step 1）；
//               否则跨步（base = 0，step = ldb）。
//     D(i,0) 下标 = row_d ? i*ldd : i；C(i,0) 同理；bias 索引 = i。
//   gemv_col（m==1，输出 D(0,j)）：
//     opA(0,p)：连续当且仅当 !(row_a && trans_a)（base = 0，step 1）；
//               否则跨步（base = 0，step = lda）。
//     opB(p,j)：连续当且仅当 row_b == trans_b（base = j*ldb，step 1）；
//               否则跨步（base = j，step = ldb）。
//     D(0,j) 下标 = row_d ? j : j*ldd；C(0,j) 同理；bias 索引 = 0（m==1）。
//
// torch 真实 decode 派发（row 方向）：COL + transa=T + transb=N →
// a_contig = (0 != 1) = true（base = i*lda）、x_contig = (0 == 0) = true →
// 两个全局访问流都是连续的（A 的第 i 列 + x 本体）→ 全合并访存。

// 256 线程的块归约（fp32 求和）：warp shuffle 树 → 8 个 warp 部分和 →
// 首 warp 再树归约。**顺序固定** → 同一输入永远同一结果（确定性）。
constexpr int kGemvWarps = kGemvBlockThreads / 32;

__device__ __forceinline__ float BlockReduceSum256(float value,
                                                   float* scratch) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xffffffffu, value, offset);
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) {
    scratch[warp] = value;
  }
  __syncthreads();
  if (warp == 0) {
    float partial = (lane < kGemvWarps) ? scratch[lane] : 0.0f;
#pragma unroll
    for (int offset = kGemvWarps / 2; offset > 0; offset >>= 1) {
      partial += __shfl_down_sync(0xffffffffu, partial, offset);
    }
    if (lane == 0) {
      scratch[0] = partial;
    }
  }
  __syncthreads();
  return scratch[0];
}

// ── 两种并行模式（按「流式矩阵的 p 维是否连续」选，host 侧 SelectTarget 同判）──
//
//   模式 1「block-per-output + 归约」：流式矩阵对每个输出沿 p 连续
//     （gemv_row 的 a_contig / gemv_col 的 b_contig）→ 256 线程切 p 维
//     （lane 连续读 → 合并访存）+ 块归约。grid = 输出数。
//   模式 2「thread-per-output + p 循环」：流式矩阵对每个输出沿 p **跨步**、
//     但沿输出维连续（gemv_row 的 A(i,p)=i+p*lda / gemv_col 的 B(p,j)=j+p*ldb）
//     → 每线程负责一个输出、线程间沿输出维连续读（仍合并访存）、无归约。
//     grid = ceil(输出数/256)。共享向量 x 在两种模式里都是广播读（同地址）。
//
// 为什么必须有模式 2（SA-0096 实测）：ROW 主序 m=1 的 B 是「p 跨步 / j 连续」
// （B(p,j)=j+p*ldb）—— 模式 1 对每个输出按列跨步读 → 每 2 字节拉一条 128 字节
// 线 → 32–64× 过度 fetch，实测比 WMMA 还慢 2–5×（m1_row 表）。模式 2 把它变成
// 沿 j 的合并读 → 与官方同量级。
//
// epilogue 与 WMMA 路径逐字同语义：alpha*acc [+ beta*C] [+ bias] → 量化回 T；
// alpha==0 不读 A/B；beta==0 不读 C；C/D 别名安全（同一线程先读后写）。

// gemv_row：n == 1（host 侧保证；防御性再查一次 —— 不信任调用方）。
template <typename T>
__device__ __forceinline__ void GemvRowHalfBody(
    const T* a_ptr, const T* b_ptr, const T* c_ptr, T* d_ptr, const T* bias_ptr,
    int m, int n, int k, int lda, int ldb, int ldc, int ldd, int flags,
    float alpha, float beta) {
  if (n != 1) {
    return;
  }
  const bool trans_a = (flags & kGemmFlagTransA) != 0;
  const bool trans_b = (flags & kGemmFlagTransB) != 0;
  const bool row_a = (flags & kGemmFlagRowMajorA) != 0;
  const bool row_b = (flags & kGemmFlagRowMajorB) != 0;
  const bool row_c = (flags & kGemmFlagRowMajorC) != 0;
  const bool row_d = (flags & kGemmFlagRowMajorD) != 0;
  const bool use_bias = (flags & kGemmHalfFlagBias) != 0;

  // 共享向量 x = opB(p, 0) 的一维化（推导见文件内 GEMV 注释块）。
  const bool x_contig = (row_b == trans_b);
  const int x_step = x_contig ? 1 : ldb;

  // opA(i, p)：连续（row_a != trans_a）→ a[i*lda + p]；跨步 → a[i + p*lda]。
  const bool a_contig = (row_a != trans_a);

  // epilogue（输出行 i 的点积 total → D(i,0)）。两种模式共用。
  auto epilogue = [&](int i, float total) {
    float value = alpha * total;
    if (beta != 0.0f) {
      // beta == 0 时**不读** C（C 里可能有 NaN/Inf，官方也不读）。
      const int c_index = row_c ? i * ldc : i;
      value += beta * DecodeType<T>(c_ptr[c_index]);
    }
    if (use_bias) {
      value += DecodeType<T>(bias_ptr[i]);
    }
    const int d_index = row_d ? i * ldd : i;
    d_ptr[d_index] = RoundToType<T>(value);
  };

  if (a_contig) {
    // 模式 1：block-per-output + 块归约。
    const int i = static_cast<int>(blockIdx.x);
    if (i >= m) {
      return;
    }
    const int tid = threadIdx.x;
    float acc = 0.0f;
    // alpha == 0 → 不读 A/B（BLAS 约定；与 WMMA 路径同款守卫）。
    if (alpha != 0.0f) {
      const int a_base = i * lda;
      for (int p = tid; p < k; p += kGemvBlockThreads) {
        acc += DecodeType<T>(a_ptr[a_base + p]) *
               DecodeType<T>(b_ptr[p * x_step]);
      }
    }
    __shared__ float scratch[kGemvWarps];
    const float total = BlockReduceSum256(acc, scratch);
    if (threadIdx.x == 0) {
      epilogue(i, total);
    }
  } else {
    // 模式 2：thread-per-output（A 跨步但沿 i 连续 → 线程间合并读）。
    for (int i = static_cast<int>(blockIdx.x) * kGemvBlockThreads +
               static_cast<int>(threadIdx.x);
         i < m; i += static_cast<int>(gridDim.x) * kGemvBlockThreads) {
      float acc = 0.0f;
      if (alpha != 0.0f) {
        for (int p = 0; p < k; ++p) {
          acc += DecodeType<T>(a_ptr[i + p * lda]) *
                 DecodeType<T>(b_ptr[p * x_step]);
        }
      }
      epilogue(i, acc);
    }
  }
}

// gemv_col：m == 1（host 侧保证；防御性再查一次）。
template <typename T>
__device__ __forceinline__ void GemvColHalfBody(
    const T* a_ptr, const T* b_ptr, const T* c_ptr, T* d_ptr, const T* bias_ptr,
    int m, int n, int k, int lda, int ldb, int ldc, int ldd, int flags,
    float alpha, float beta) {
  if (m != 1) {
    return;
  }
  const bool trans_a = (flags & kGemmFlagTransA) != 0;
  const bool trans_b = (flags & kGemmFlagTransB) != 0;
  const bool row_a = (flags & kGemmFlagRowMajorA) != 0;
  const bool row_b = (flags & kGemmFlagRowMajorB) != 0;
  const bool row_c = (flags & kGemmFlagRowMajorC) != 0;
  const bool row_d = (flags & kGemmFlagRowMajorD) != 0;
  const bool use_bias = (flags & kGemmHalfFlagBias) != 0;

  // 共享向量 x = opA(0, p)：连续（!(row_a && trans_a)）→ a[p]；跨步 → a[p*lda]。
  const bool x_contig = !(row_a && trans_a);
  const int x_step = x_contig ? 1 : lda;

  // opB(p, j)：连续（row_b == trans_b）→ b[j*ldb + p]；跨步 → b[j + p*ldb]。
  const bool b_contig = (row_b == trans_b);

  // epilogue（输出列 j 的点积 total → D(0,j)）。两种模式共用。
  auto epilogue = [&](int j, float total) {
    float value = alpha * total;
    if (beta != 0.0f) {
      const int c_index = row_c ? j : j * ldc;
      value += beta * DecodeType<T>(c_ptr[c_index]);
    }
    if (use_bias) {
      value += DecodeType<T>(bias_ptr[0]);   // m == 1 → bias 长度 1
    }
    const int d_index = row_d ? j : j * ldd;
    d_ptr[d_index] = RoundToType<T>(value);
  };

  if (b_contig) {
    // 模式 1：block-per-output + 块归约。
    const int j = static_cast<int>(blockIdx.x);
    if (j >= n) {
      return;
    }
    const int tid = threadIdx.x;
    float acc = 0.0f;
    if (alpha != 0.0f) {
      const int b_base = j * ldb;
      for (int p = tid; p < k; p += kGemvBlockThreads) {
        acc += DecodeType<T>(a_ptr[p * x_step]) *
               DecodeType<T>(b_ptr[b_base + p]);
      }
    }
    __shared__ float scratch[kGemvWarps];
    const float total = BlockReduceSum256(acc, scratch);
    if (threadIdx.x == 0) {
      epilogue(j, total);
    }
  } else {
    // 模式 2：thread-per-output（B 跨步但沿 j 连续 → 线程间合并读）。
    for (int j = static_cast<int>(blockIdx.x) * kGemvBlockThreads +
               static_cast<int>(threadIdx.x);
         j < n; j += static_cast<int>(gridDim.x) * kGemvBlockThreads) {
      float acc = 0.0f;
      if (alpha != 0.0f) {
        for (int p = 0; p < k; ++p) {
          acc += DecodeType<T>(a_ptr[p * x_step]) *
                 DecodeType<T>(b_ptr[j + p * ldb]);
        }
      }
      epilogue(j, acc);
    }
  }
}

}  // namespace gemm_half_detail
}  // namespace kernels
}  // namespace opencuda

// ── 两个 extern "C" 入口 ────────────────────────────────────────────────────
//
// extern "C" 是**必须**的：否则 PTX 里是 mangled 名，cuModuleGetFunction
// 按 C 名找不到（SA-0019 实测的坑）。
// 形参顺序 = 启动器 gemm_half_launcher.cc 的 kernel_params 顺序，逐字一致。

extern "C" __global__ __launch_bounds__(128) void
gemm_f16_f32acc(const __half* a_ptr, const __half* b_ptr, const __half* c_ptr,
                __half* d_ptr, const __half* bias_ptr, int m, int n, int k,
                int lda, int ldb, int ldc, int ldd, int flags, float alpha,
                float beta) {
  opencuda::kernels::gemm_half_detail::GemmHalfBody<__half>(
      a_ptr, b_ptr, c_ptr, d_ptr, bias_ptr, m, n, k, lda, ldb, ldc, ldd, flags,
      alpha, beta);
}

extern "C" __global__ __launch_bounds__(128) void
gemm_bf16_f32acc(const __nv_bfloat16* a_ptr, const __nv_bfloat16* b_ptr,
                 const __nv_bfloat16* c_ptr, __nv_bfloat16* d_ptr,
                 const __nv_bfloat16* bias_ptr, int m, int n, int k, int lda,
                 int ldb, int ldc, int ldd, int flags, float alpha, float beta) {
  opencuda::kernels::gemm_half_detail::GemmHalfBody<__nv_bfloat16>(
      a_ptr, b_ptr, c_ptr, d_ptr, bias_ptr, m, n, k, lda, ldb, ldc, ldd, flags,
      alpha, beta);
}

// ── GEMV 专用路径的四个入口（SA-0096）───────────────────────────────────────
//
// 形参顺序与 WMMA 内核**逐字一致**（启动器的参数组装因此可以共用；
// 只有「选哪个函数 + grid 怎么算」不同）。blockDim = 256（见内核注释）。

extern "C" __global__ __launch_bounds__(256) void
gemv_row_f16_f32acc(const __half* a_ptr, const __half* b_ptr,
                    const __half* c_ptr, __half* d_ptr, const __half* bias_ptr,
                    int m, int n, int k, int lda, int ldb, int ldc, int ldd,
                    int flags, float alpha, float beta) {
  opencuda::kernels::gemm_half_detail::GemvRowHalfBody<__half>(
      a_ptr, b_ptr, c_ptr, d_ptr, bias_ptr, m, n, k, lda, ldb, ldc, ldd, flags,
      alpha, beta);
}

extern "C" __global__ __launch_bounds__(256) void
gemv_row_bf16_f32acc(const __nv_bfloat16* a_ptr, const __nv_bfloat16* b_ptr,
                     const __nv_bfloat16* c_ptr, __nv_bfloat16* d_ptr,
                     const __nv_bfloat16* bias_ptr, int m, int n, int k,
                     int lda, int ldb, int ldc, int ldd, int flags, float alpha,
                     float beta) {
  opencuda::kernels::gemm_half_detail::GemvRowHalfBody<__nv_bfloat16>(
      a_ptr, b_ptr, c_ptr, d_ptr, bias_ptr, m, n, k, lda, ldb, ldc, ldd, flags,
      alpha, beta);
}

extern "C" __global__ __launch_bounds__(256) void
gemv_col_f16_f32acc(const __half* a_ptr, const __half* b_ptr,
                    const __half* c_ptr, __half* d_ptr, const __half* bias_ptr,
                    int m, int n, int k, int lda, int ldb, int ldc, int ldd,
                    int flags, float alpha, float beta) {
  opencuda::kernels::gemm_half_detail::GemvColHalfBody<__half>(
      a_ptr, b_ptr, c_ptr, d_ptr, bias_ptr, m, n, k, lda, ldb, ldc, ldd, flags,
      alpha, beta);
}

extern "C" __global__ __launch_bounds__(256) void
gemv_col_bf16_f32acc(const __nv_bfloat16* a_ptr, const __nv_bfloat16* b_ptr,
                     const __nv_bfloat16* c_ptr, __nv_bfloat16* d_ptr,
                     const __nv_bfloat16* bias_ptr, int m, int n, int k,
                     int lda, int ldb, int ldc, int ldd, int flags, float alpha,
                     float beta) {
  opencuda::kernels::gemm_half_detail::GemvColHalfBody<__nv_bfloat16>(
      a_ptr, b_ptr, c_ptr, d_ptr, bias_ptr, m, n, k, lda, ldb, ldc, ldd, flags,
      alpha, beta);
}
