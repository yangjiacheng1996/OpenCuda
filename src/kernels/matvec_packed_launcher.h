// OpenCuda · 自写内核 · matvec packed/banded 族的主机侧启动器接口（SA-0122）
//
// 任务：T-cublas-v1-l2-matvec-packed · SA-0122（阶段 1 收官批）。
//
// ── 与 matvec_std_launcher.h 的关系 ────────────────────────────────────────────
//
// 机制**完全同款**（驱动 API + 运行时 dlopen + 按上下文缓存模块），差异：
//
//   1. 五族：tbmv/tpmv（三角 band/packed，**无 alpha/beta，in-place 固有** →
//      copy + compute 两阶段，同 SA-0120 trmv）+ sbmv（对称 band）+ hbmv
//      （Hermitian band）+ hemv（Hermitian 满矩阵 lda≥n）。
//   2. tbmv/tpmv 的 compute 读**模块内 scratch**（copy 阶段已把 x 拷进去）；
//      n > kMatvecPbScratchElems → 调用方准入转发（dim_too_large）。
//   3. alpha/beta 是**主机指针**（指针模式 HOST / v1 栈局部 —— 准入保证），
//      启动器内按类型解引用后传值进内核（matvec_std_launcher 同款）。
//      ⚠ HOST 模式 alpha/beta 必须是主机指针 —— 设备缓冲会让官方/内核在主机侧
//      解引用设备地址（SA-0122 探针实证：官方段错误）。
//
// 调用方：cublas matvec packed/banded 族（cublas_matvecpacked_family.cc）+ 单元测试。

#ifndef OPENCUDA_KERNELS_MATVEC_PACKED_LAUNCHER_H_
#define OPENCUDA_KERNELS_MATVEC_PACKED_LAUNCHER_H_

#include <cstdint>

namespace opencuda {
namespace kernels {

// tbmv/tpmv scratch 容量（元素数）—— 内核 g_matvec_pb_scratch 同值
// （matvec_packed_kernel.cu 引用本常量）；n 超此限 → cublas 准入转发（dim_too_large）。
constexpr int kMatvecPbScratchElems = 262144;

// 类型（与 matvec_packed_kernel.cu 的 extern "C" 入口后缀对应）。
enum class MatvecPbType {
  kF32 = 0,  // S 族：float
  kF64,      // D 族：double
  kC32,      // C 族：cuComplex
  kZ64,      // Z 族：cuDoubleComplex
};

// 一次 tbmv/tpmv 的完整描述（x := op(A)·x；**x 既读既写** —— 内核经 scratch 两阶段）。
struct MatvecPbTriProblem {
  const void* a = nullptr;  // tbmv：band（lda ≥ k+1）；tpmv：packed（n(n+1)/2）
  void* x = nullptr;        // x（长 n；既读既写 —— compute 读 scratch 写 x）
  int n = 0;
  int k = 0;    // tbmv：带宽（≥ 0）；tpmv：无（恒 0）
  int lda = 0;  // tbmv：≥ k+1；tpmv：无（恒 0）
  int uplo = 0;  // 0 = LOWER；1 = UPPER
  int trans = 0;  // 0 = N；1 = T（C 由准入转发 —— 内核不表达共轭转置）
  int diag = 0;   // 0 = NON_UNIT；1 = UNIT
  int packed = 0;  // 0 = tbmv（band）；1 = tpmv（packed）
  void* stream = nullptr;
};

// 一次 sbmv/hbmv 的完整描述（y = alpha·A·x + beta·y；A = 对称/Hermitian band）。
struct MatvecPbBandProblem {
  const void* a = nullptr;  // A（lda × n band；lda ≥ k+1）
  const void* x = nullptr;  // x（长 n）
  void* y = nullptr;        // y（长 n；in-place x==y 由准入拒绝 —— 内核不表达别名）
  int n = 0;
  int k = 0;    // 带宽（≥ 0）
  int lda = 0;  // ≥ k+1
  int uplo = 0;
  const void* alpha = nullptr;  // 主机标量指针（HOST 模式 / v1 栈）
  const void* beta = nullptr;
  void* stream = nullptr;
};

// 一次 hemv 的完整描述（y = alpha·A·x + beta·y；A = Hermitian **满矩阵** lda≥max(1,n)）。
struct MatvecPbHemvProblem {
  const void* a = nullptr;  // A（lda × n；lda ≥ max(1,n)；只读 uplo 三角）
  const void* x = nullptr;
  void* y = nullptr;
  int n = 0;
  int lda = 0;
  int uplo = 0;
  const void* alpha = nullptr;
  const void* beta = nullptr;
  void* stream = nullptr;
};

// 启动（返回值语义与 LaunchMatvecSymv 一致：0 = 成功；kGemmNoContext = 无当前
// 上下文（上层应转发放行）；其他 = CUresult 原样透传）。
int LaunchMatvecPbTriCopy(MatvecPbType type, const MatvecPbTriProblem& problem);
int LaunchMatvecPbTri(MatvecPbType type, const MatvecPbTriProblem& problem);
int LaunchMatvecPbSbmv(MatvecPbType type, const MatvecPbBandProblem& problem);
int LaunchMatvecPbHbmv(MatvecPbType type, const MatvecPbBandProblem& problem);
int LaunchMatvecPbHemv(MatvecPbType type, const MatvecPbHemvProblem& problem);

}  // namespace kernels
}  // namespace opencuda

#endif  // OPENCUDA_KERNELS_MATVEC_PACKED_LAUNCHER_H_
