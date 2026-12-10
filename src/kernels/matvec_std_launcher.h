// OpenCuda · 自写内核 · matvec 标准格式族的**主机侧启动器**接口（SA-0120）
//
// 任务：T-cublas-v1-l2-matvec-std · SA-0120（阶段 1 批次 1/3）。
//
// ── 与 gemv_mixed_launcher.h 的关系 ───────────────────────────────────────────
//
// 机制**完全同款**（驱动 API + 运行时 dlopen + 按上下文缓存模块），差异：
//
//   1. 三族三个启动函数（LaunchMatvecSymv / Trmv / Gbmv）—— 形参/归约维/状态机
//      各异（语义见 matvec_std_kernel.cu 文件头，全部探针钉死）。
//   2. **trmv = 两阶段**（copy x→模块内 scratch + compute 读 scratch 写 x）——
//      trmv 的 x 既读既写（in-place 固有），block-per-output 直接读 x 写 x 有
//      跨 block 竞态；scratch 方案全异步、流捕获安全。n > 262144 → 调用方准入
//      转发（dim_too_large），本启动器不检查。
//   3. alpha/beta 是**主机指针**（指针模式 HOST / v1 栈局部 —— 准入保证），
//      启动器内按类型解引用后传值进内核（LaunchTypedGemm 同款）。
//
// 调用方：cublas matvec 标准格式族（cublas_matvecstd_family.cc）+ 单元测试。

#ifndef OPENCUDA_KERNELS_MATVEC_STD_LAUNCHER_H_
#define OPENCUDA_KERNELS_MATVEC_STD_LAUNCHER_H_

#include <cstdint>

namespace opencuda {
namespace kernels {

// trmv scratch 容量（元素数）—— 内核 g_matvec_scratch 同值（matvec_std_kernel.cu
// 引用本常量）；n 超此限 → cublas 准入转发（dim_too_large）。
constexpr int kMatvecTrmvScratchElems = 262144;

// 类型（与 matvec_std_kernel.cu 的 extern "C" 入口后缀对应）。
enum class MatvecStdType {
  kF32 = 0,  // S 族：float
  kF64,      // D 族：double
  kC32,      // C 族：cuComplex
  kZ64,      // Z 族：cuDoubleComplex
};

// 一次 symv 的完整描述（y[i] = alpha·S·x + beta·y；S = uplo 三角）。
struct MatvecSymvProblem {
  const void* a = nullptr;    // A（n×n 列主序，lda ≥ n；元素类型随 type）
  const void* x = nullptr;    // x（长 n）
  void* y = nullptr;          // y（长 n；in-place 由准入拒绝 —— 内核不表达别名）
  int n = 0;                  // 维度（> 0；准入保证）
  int lda = 0;                // A leading dimension（≥ n）
  int uplo = 0;               // 0 = LOWER；1 = UPPER
  const void* alpha = nullptr;  // 主机标量指针（HOST 模式 / v1 栈）
  const void* beta = nullptr;
  void* stream = nullptr;     // cudaStream_t（不透明）；nullptr = 默认流
};

// 一次 trmv 的完整描述（y := op(A)·x；**x 既读既写** —— 内核经 scratch 两阶段）。
struct MatvecTrmvProblem {
  const void* a = nullptr;  // A（n×n 列主序，lda ≥ n）
  void* x = nullptr;        // x（长 n；既读既写 —— compute 读 scratch 写 x）
  int n = 0;
  int lda = 0;
  int uplo = 0;   // 0 = LOWER；1 = UPPER
  int trans = 0;  // 0 = N；1 = T（C 由准入转发 —— 内核不表达共轭）
  int diag = 0;   // 0 = NON_UNIT；1 = UNIT
  void* stream = nullptr;
};

// 一次 gbmv 的完整描述（A 恒 m×n 带状；trans=N：y 长 m / x 长 n；
// trans=T：y 长 n / x 长 m —— cuBLAS 文档 §2.6.1 + 脉冲探针钉死）。
struct MatvecGbmvProblem {
  const void* a = nullptr;  // A（m×n 列主序带状，lda ≥ kl+ku+1）
  const void* x = nullptr;  // x（trans=N 长 n；trans=T 长 m）
  void* y = nullptr;        // y（trans=N 长 m；trans=T 长 n）
  int m = 0;
  int n = 0;
  int kl = 0;  // 下带宽（≥ 0）
  int ku = 0;  // 上带宽（≥ 0）
  int lda = 0;
  int trans = 0;  // 0 = N；1 = T（C 由准入转发）
  const void* alpha = nullptr;
  const void* beta = nullptr;
  void* stream = nullptr;
};

// 启动（返回值语义与 LaunchGemvMixed 一致：0 = 成功；kGemmNoContext = 无当前
// 上下文（上层应转发放行）；其他 = CUresult 原样透传）。
int LaunchMatvecSymv(MatvecStdType type, const MatvecSymvProblem& problem);
int LaunchMatvecTrmv(MatvecStdType type, const MatvecTrmvProblem& problem);
int LaunchMatvecGbmv(MatvecStdType type, const MatvecGbmvProblem& problem);

}  // namespace kernels
}  // namespace opencuda

#endif  // OPENCUDA_KERNELS_MATVEC_STD_LAUNCHER_H_