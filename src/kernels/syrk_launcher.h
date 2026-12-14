// OpenCuda · 自写内核 · syrk/syr2k/syrkx 对称 rank-k/rank-2k update 族的主机侧
// 启动器接口（SA-0129）
//
// 任务：T-cublas-v1-l3-syrksyr2k · SA-0129（阶段 3 批 5：36 符号）。
//
// ── 与 symmhemm_launcher.h / trsm_launcher.h 的关系 ─────────────────────────────
//
// 机制**完全同款**（驱动 API + 运行时 dlopen + 按上下文缓存模块），差异：
//
//   1. **一个启动函数**：LaunchSyrk（syrk/syr2k/syrkx 共用同一内核入口 —— op
//      运行时分派；Ex/3mEx 的 (C_32F,C_32F) 本地路径也走这里 —— cuComplex 类型）。
//   2. **alpha + beta 双标量**（族签名含两个指针）：problem.alpha/beta 是
//      **host 指针**（family 层准入已确认 pointer mode == HOST / v1 传值栈地址）；
//      启动器按类型解引用后**按值**传给内核（symmhemm_launcher 同款）。DEVICE
//      指针模式 → family 层转发（hybrid，不进启动器）。
//   3. **C 既读（β 项存在时）既写（uplo 三角）in/out**；A/B 只读。**只写 uplo
//      三角，另一三角不读不写不动**（sem/tri/v1 探针 unchanged=100% 钉死 ——
//      与 symm/hemm 的「镜像读取」不同：本族无镜像，BLAS 单三角语义）。
//   4. **op 标志**：0 = syrk（α·op(A)op(A)ᵀ）；1 = syr2k（α(op(A)op(B)ᵀ +
//      op(B)op(A)ᵀ) 双项）；2 = syrkx（α·op(A)op(B)ᵀ 单项 —— 文档 §2.7.9）。
//   5. **无共轭**（本族核心实证 —— tc 探针 bitwise_same=1 ×12：trans=C ≡
//      trans=T；sem 假设网格 conjT=0 fconj=0 全命中）：trans 归一后只有
//      N（op(A)=A，lda×k）与 T（op(A)=Aᵀ，lda×n）两种取法 —— **与 symm/hemm
//      的 hemm 共轭镜像 / geru-gerc 教训对照：cuBLAS syrk 族全程无共轭，
//      BLAS 教科书（netlib csyrk trans=C = Hermitian）在 cuBLAS 不成立**。
//
// 调用方：cublas syrk 族（cublas_syrk_family.cc）+ 单元测试。

#ifndef OPENCUDA_KERNELS_SYRK_LAUNCHER_H_
#define OPENCUDA_KERNELS_SYRK_LAUNCHER_H_

#include <cstdint>

namespace opencuda {
namespace kernels {

// 类型（与 syrk_kernel.cu 的 extern "C" 入口后缀对应；沿 SymmHemmType 同构）。
enum class SyrkType {
  kF32 = 0,  // S 族：float
  kF64,      // D 族：double
  kC32,      // C 族：cuComplex（含 Ex/3mEx 的 (C_32F,C_32F) 本地路径）
  kZ64,      // Z 族：cuDoubleComplex
};

// 一次 syrk/syr2k/syrkx 的完整描述（C := α·op(A)op(A)ᵀ [+ 双项/单项变体] + βC；
// **只写 uplo 三角**）。
struct SyrkProblem {
  const void* a = nullptr;  // A（trans=N：lda×k 列主序，lda≥n；trans=T：lda×n，lda≥k）
  const void* b = nullptr;  // B（syr2k/syrkx；同 A 形状规则；syrk 时为 nullptr）
  void* c = nullptr;        // C（n×n 逻辑，ldc≥n 列主序；既读（β 项存在时 uplo 三角）
                            // 既写（仅 uplo 三角）；另一三角不读不写不动）
  const void* alpha = nullptr;  // **host 指针**（准入已确认 pointer mode == HOST /
                                // v1 传值栈地址）；启动器按类型解引用后按值传内核
  const void* beta = nullptr;   // **host 指针**（同上）
  int n = 0;                // C 行数 = op(A) 行数（> 0；准入保证）
  int k = 0;                // op(A) 列数（> 0；准入保证 —— k=0 官方语义 = β 项，
                            // 准入转发不本地）
  int lda = 0;              // A leading dimension（trans=N ≥ n；trans=T ≥ k）
  int ldb = 0;              // B leading dimension（syr2k/syrkx；同 lda 规则）
  int ldc = 0;              // C leading dimension（≥ n）
  int trans = 0;            // 0 = N（op(A)=A）；1 = T（op(A)=Aᵀ；**C 已归一为 T**）
  int uplo = 0;             // 0 = LOWER（写 i≥j）；1 = UPPER（写 i≤j）
  int op = 0;               // 0 = syrk；1 = syr2k（双项）；2 = syrkx（单项 AB）
  void* stream = nullptr;   // cudaStream_t（不透明）；nullptr = 默认流
};

// 启动（返回值语义与 LaunchSymmHemm 一致：0 = 成功；kGemmNoContext = 无当前上下文
// （上层应转发放行）；其他 = CUresult 原样透传）。
int LaunchSyrk(SyrkType type, const SyrkProblem& problem);

}  // namespace kernels
}  // namespace opencuda

#endif  // OPENCUDA_KERNELS_SYRK_LAUNCHER_H_
