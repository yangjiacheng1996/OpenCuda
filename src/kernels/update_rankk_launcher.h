// OpenCuda · 自写内核 · rank-k update 族的主机侧启动器接口（SA-0121）
//
// 任务：T-cublas-v1-l2-rankk-update · SA-0121（阶段 1 批次 2/3）。
//
// ── 与 matvec_std_launcher.h 的关系 ───────────────────────────────────────────
//
// 机制**完全同款**（驱动 API + 运行时 dlopen + 按上下文缓存模块），差异：
//
//   1. update 是**元素级**（每元素单次乘加，无 K 维归约）→ 无 block-per-output
//      归约树；ger = grid-stride 全 m×n；syr/syr2/hpr/hpr2 = **column-per-block**
//      （grid = n，block 内线程走三角/列内元素）→ 无跨元素竞态（每元素恰一线程
//      读改写；in-place A 既读既写是语义固有，单元素读改写无竞态 —— 探针确认）。
//   2. **FMA 结构逐族钉死（实数族逐位口径的依据；SA-0121 探针 100% 命中）**：
//      ger：fma(alpha*x[i], y[j], A)；syr：fma(alpha, x[i]*x[j], A)；
//      syr2：fma(alpha*y[i], x[j], fma(alpha*x[i], y[j], A))。
//      复数/hpr/hpr2 数据复数 → 分量朴素（容差口径；结构未逐位钉死）。
//   3. **状态机（五族逐族探针钉死，恰好一致）**：alpha==0 → **A/AP 完全不动**
//      （不读 x/y、不写 —— 与 matvec symv「恒读」不同；内核早退）。
//   4. hpr/hpr2 是 **packed** 存储（无 lda 形参！）：lower idx = i + j(2n-j-1)/2
//      （i>=j）；upper idx = j(j+1)/2 + i（i<=j）—— LAPACK 0-based 公式，探针
//      4/4 命中（C/Z × L/U）+ cuBLAS 文档 §2.6.22/23 概念锚定（按列无间隙、
//      n(n+1)/2、「对角虚部假定并置零」原文）。**对角虚部 → 强制 0**（探针 +
//      文档双证）。
//   5. **v1 geru 无共轭（v1 legacy 怪癖，探针钉死）**：v1 cublasCgeru/Zgeru
//      实测 = ger 语义（x·y，无共轭）；v2 geru = conj(x)·y。调用方（family.cc）
//      对 v1 geru 传 variant=0（plain），v2 geru 传 variant=2。
//
// 调用方：cublas rank-k update 族（cublas_rankkupd_family.cc）+ 单元测试。

#ifndef OPENCUDA_KERNELS_UPDATE_RANKK_LAUNCHER_H_
#define OPENCUDA_KERNELS_UPDATE_RANKK_LAUNCHER_H_

#include <cstdint>

namespace opencuda {
namespace kernels {

// packed 族类型（hpr/hpr2 只有复数两型）。
enum class UpdatePackedType {
  kC32 = 0,  // cuComplex（alpha = float*，实数）
  kZ64,      // cuDoubleComplex（alpha = double*，实数）
};

// ger 族变体（探针钉死的共轭位置）。
enum UpdateGerVariant {
  kUpdateGerPlain = 0,  // A += alpha*x*y^T（ger；**v1/v2 geru 都走这个** —— 无共轭）
  kUpdateGerConjY = 1,  // A += alpha*x*conj(y)^T（gerc）
  kUpdateGerConjX = 2,  // A += alpha*conj(x)*y^T（保留 —— 官方 v1/v2 geru 均无共轭，当前无符号使用）
};

// 一次 ger 族调用的完整描述（A 是 m×n 列主序，in-place 固有）。
struct UpdateGerProblem {
  void* a = nullptr;             // A（m×n 列主序，lda >= m；既读既写）
  const void* x = nullptr;       // x（长 m）
  const void* y = nullptr;       // y（长 n）
  int m = 0;                     // > 0（准入保证）
  int n = 0;
  int lda = 0;                   // >= m
  int variant = 0;               // UpdateGerVariant
  const void* alpha = nullptr;   // 主机标量指针（HOST 模式 / v1 栈；元素类型随 type）
  void* stream = nullptr;        // cudaStream_t（不透明）；nullptr = 默认流
};

// 一次 syr 调用的完整描述（A 是 n×n 列主序，只更新 uplo 三角）。
struct UpdateSyrProblem {
  void* a = nullptr;             // A（n×n 列主序，lda >= n；既读既写）
  const void* x = nullptr;       // x（长 n）
  int n = 0;
  int lda = 0;
  int uplo = 0;                  // 0 = LOWER；1 = UPPER
  const void* alpha = nullptr;
  void* stream = nullptr;
};

// 一次 syr2 调用的完整描述。
struct UpdateSyr2Problem {
  void* a = nullptr;
  const void* x = nullptr;       // x（长 n）
  const void* y = nullptr;       // y（长 n）
  int n = 0;
  int lda = 0;
  int uplo = 0;
  const void* alpha = nullptr;
  void* stream = nullptr;
};

// 一次 hpr 调用的完整描述（**packed**，无 lda；AP 长 n(n+1)/2）。
struct UpdateHprProblem {
  void* ap = nullptr;            // AP（packed；既读既写）
  const void* x = nullptr;       // x（长 n）
  int n = 0;
  int uplo = 0;                  // 0 = LOWER；1 = UPPER
  const void* alpha = nullptr;   // **实数**标量（float*/double* 随 type）
  void* stream = nullptr;
};

// 一次 hpr2 调用的完整描述（**packed**；alpha 复数）。
struct UpdateHpr2Problem {
  void* ap = nullptr;
  const void* x = nullptr;
  const void* y = nullptr;
  int n = 0;
  int uplo = 0;
  const void* alpha = nullptr;   // **复数**标量（cuComplex*/cuDoubleComplex*）
  void* stream = nullptr;
};

// 启动（返回值语义与 LaunchMatvecSymv 一致：0 = 成功；kGemmNoContext = 无当前
// 上下文（上层应转发放行）；其他 = CUresult 原样透传）。
int LaunchUpdateGer(int type, const UpdateGerProblem& problem);
int LaunchUpdateSyr(int type, const UpdateSyrProblem& problem);
int LaunchUpdateSyr2(int type, const UpdateSyr2Problem& problem);
int LaunchUpdateHpr(int packed_type, const UpdateHprProblem& problem);
int LaunchUpdateHpr2(int packed_type, const UpdateHpr2Problem& problem);

}  // namespace kernels
}  // namespace opencuda

#endif  // OPENCUDA_KERNELS_UPDATE_RANKK_LAUNCHER_H_