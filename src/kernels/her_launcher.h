// OpenCuda · 自写内核 · her 族 Hermitian rank-update 的主机侧启动器接口（SA-0132）
//
// 任务：T-cublas-v1-l3-her · SA-0132（阶段 3 批 8：her 族 32 符号）。
//
// ── 与 syrk_launcher.h 的关系 ───────────────────────────────────────────────────
//
// 机制**完全同款**（驱动 API + 运行时 dlopen + 按上下文缓存模块），差异：
//
//   1. **五个启动入口 × 2 类型 = 10 个内核函数**（her/her2/her2k/herk/herkx 各
//      有独立签名 —— 标量类型异构：her/herk 的 α 是 real、her2/her2k/herkx 的 α
//      是 complex、矩阵 op 的 β 全是 real；her/her2 是向量输入 + 原地 A）。
//   2. **alpha/beta 是 host 指针、类型按 (op, type) 解引用**：
//      - her：alpha → float（c32）/ double（z64）；无 beta；
//      - her2：alpha → cuComplex / cuDoubleComplex；无 beta；
//      - her2k/herkx：alpha → complex；beta → real；
//      - herk：alpha/beta → real。
//      family 层准入已确认 pointer mode == HOST（DEVICE → 转发 = hybrid）/
//      v1 传值栈地址。
//   3. **her/her2 原地更新 A**（problem.c == problem.a 同指针；x/y 向量只读）；
//      her2k/herk/herkx 写 C 的 uplo 三角（A/B 只读）。**只写 uplo 三角，另一
//      三角不读不写不动**（全 op otherUntouched=1 钉死）。
//   4. **trans 归一后 0=N / 1=共轭转置**（T 与 C 都归 1 —— hkt 探针 T≡C 逐位
//      钉死；与 syrk 的「C≡T 无共轭」相反 —— 本族是共轭 camp）。
//   5. **op 标志**：0=her；1=her2；2=her2k；3=herk；4=herkx。
//      （Ex 符号 = herk 语义 + void* A/C —— family 层 cast 后走 op=3。）
//
// 调用方：cublas her 族（cublas_her_family.cc）+ 单元测试。

#ifndef OPENCUDA_KERNELS_HER_LAUNCHER_H_
#define OPENCUDA_KERNELS_HER_LAUNCHER_H_

#include <cstdint>

namespace opencuda {
namespace kernels {

// 类型（与 her_kernel.cu 的 extern "C" 入口后缀对应；her 族仅 C/Z 复数型）。
enum class HerType {
  kC32 = 0,  // C 族：cuComplex（含 CherkEx/3mEx 的 (C_32F,C_32F) 本地路径）
  kZ64,      // Z 族：cuDoubleComplex
};

// 一次 her 族调用的完整描述。
struct HerProblem {
  const void* a = nullptr;  // A（矩阵 op：trans=N 存 n×k@lda / trans=1 存 k×n@lda；
                            // her/her2：原地 n×n@lda —— 与 c 同指针）
  const void* b = nullptr;  // B（her2k/herkx；同 A 形状规则；her/herk 时为 nullptr）
  void* c = nullptr;        // C（矩阵 op：n×n 逻辑 @ldc，uplo 三角既读（β 项存在时）
                            // 既写；her/her2：= a（原地））
  const void* x = nullptr;  // x 向量（her/her2；设备缓冲；host 侧只读语义）
  const void* y = nullptr;  // y 向量（her2）
  const void* alpha = nullptr;  // **host 指针**（类型按 (op,type)：her/herk = real
                                // float/double；her2/her2k/herkx = complex）
  const void* beta = nullptr;   // **host 指针**（real float/double；矩阵 op 才有；
                                // her/her2 = nullptr）
  int n = 0;                // C 行数 = op(A) 行数（> 0；准入保证）
  int k = 0;                // op(A) 列数（矩阵 op；> 0；her/her2 = 0）
  int lda = 0;              // A leading dimension（trans=N ≥ n；trans=1 ≥ k）
  int ldb = 0;              // B leading dimension（her2k/herkx；同 lda 规则）
  int ldc = 0;              // C leading dimension（≥ n；her/her2 = lda）
  int incx = 1;             // x 步长（her/her2；≥ 1 准入）
  int incy = 1;             // y 步长（her2；≥ 1 准入）
  int trans = 0;            // 0 = N（op(A)=A）；1 = 共轭转置（T/C 已归一 —— T≡C 钉死）
  int uplo = 0;             // 0 = LOWER（写 i≥j）；1 = UPPER（写 i≤j）
  int op = 0;               // 0=her；1=her2；2=her2k；3=herk；4=herkx
  void* stream = nullptr;   // cudaStream_t（不透明）；nullptr = 默认流
};

// 启动（返回值语义与 LaunchSyrk 一致：0 = 成功；kGemmNoContext = 无当前上下文
// （上层应转发放行）；其他 = CUresult 原样透传）。
int LaunchHer(HerType type, const HerProblem& problem);

}  // namespace kernels
}  // namespace opencuda

#endif  // OPENCUDA_KERNELS_HER_LAUNCHER_H_