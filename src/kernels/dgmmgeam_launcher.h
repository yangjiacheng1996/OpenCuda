// OpenCuda · 自写内核 · dgmm/geam 族的主机侧启动器接口（SA-0131）
//
// 任务：T-cublas-v1-l3-dgmmgeam · SA-0131（阶段 3 批 7：dgmm 8 + geam 8 = 16 符号）。
//
// ── 与 trmm_launcher.h / symmhemm_launcher.h 的关系 ─────────────────────────────
//
// 机制**完全同款**（驱动 API + 运行时 dlopen + 按上下文缓存模块），差异：
//
//   1. **两个启动函数**：LaunchDgmm + LaunchGeam（一个 .cu 里 8 个入口：
//      dgmm_{f32,f64,c32,z64} + geam_{f32,f64,c32,z64}）。
//   2. **逐元素族**（≠ trmm 的向量粒度）：dgmm/geam 都无矩阵乘累加 —— 每个输出
//      元素一个独立表达式 → **一线素程 grid-stride**（元素间零依赖 → 无扫描方向
//      问题；固定计算序 → 跨运行逐位自洽）。
//   3. **dgmm 无 alpha**（签名实核）；x 是设备缓冲向量（incx 步长）。
//   4. **geam alpha/beta 双标量按值传内核**：problem.alpha/beta 是 **host 指针**
//      （family 层准入已确认 pointer mode == HOST）；启动器按类型解引用后按值传
//      （trmm 同款）。DEVICE 指针模式 → family 层转发（hybrid，不进启动器）。
//   5. **原地安全由 family 层准入保证**（dgmm C==A 同元素安全可本地；geam 混叠
//      仅 trans=N/N 本地 —— 见 family 文件头推导）。

#ifndef OPENCUDA_KERNELS_DGMMGEAM_LAUNCHER_H_
#define OPENCUDA_KERNELS_DGMMGEAM_LAUNCHER_H_

#include <cstdint>

namespace opencuda {
namespace kernels {

// 类型（与 dgmmgeam_kernel.cu 的 extern "C" 入口后缀对应；沿 TrmmType 同构）。
enum class DgmmGeamType {
  kF32 = 0,  // S 族：float
  kF64,      // D 族：double
  kC32,      // C 族：cuComplex
  kZ64,      // Z 族：cuDoubleComplex
};

// 一次 dgmm 的完整描述（C := A ⊙ diag 向量；mode 语义 = 探针钉死）。
struct DgmmProblem {
  const void* a = nullptr;    // A（m×n 列主序，lda ≥ m；只读）
  const void* x = nullptr;    // x 向量（设备缓冲；索引 (mode 维)·incx；只读）
  void* c = nullptr;          // C（m×n 列主序，ldc ≥ m；输出；C==A 原地安全）
  int m = 0;                  // 行数（> 0；准入保证）
  int n = 0;                  // 列数（> 0；准入保证）
  int lda = 0;                // A leading dimension（≥ m）
  int ldc = 0;                // C leading dimension（≥ m）
  int incx = 1;               // x 步长（≥ 1；准入保证 —— 超域转发）
  int mode = 0;               // 0 = SIDE_LEFT（逐行乘 C=A·x[i·incx]）；1 = SIDE_RIGHT
                              //（逐列乘 C=A·x[j·incx]）—— dsem 探针 4T×2 钉死
  void* stream = nullptr;     // cudaStream_t（不透明）；nullptr = 默认流
};

// 一次 geam 的完整描述（C := α·op(A) + β·op(B)）。
struct GeamProblem {
  const void* a = nullptr;    // A（trans=N：m×n @lda≥m；T/C：n×m @lda≥n；只读）
  const void* b = nullptr;    // B（同上规则 @ldb）
  void* c = nullptr;          // C（m×n 列主序，ldc ≥ m；输出）
  const void* alpha = nullptr;  // **host 指针**（准入已确认 pointer mode == HOST；
                                // 启动器按类型解引用后按值传内核）
  const void* beta = nullptr;   // 同上
  int m = 0;                  // C 行数（> 0；准入保证）
  int n = 0;                  // C 列数（> 0；准入保证）
  int lda = 0;                // A leading dimension（≥ trans=N?m:n）
  int ldb = 0;                // B leading dimension（≥ transb=N?m:n）
  int ldc = 0;                // C leading dimension（≥ m）
  int ta = 0;                 // 0 = N；1 = T；2 = C（C = 取出值共轭 —— gsem 探针钉死，
                              // 与 trmm A^H 同 camp；≠ syrk 无共轭）
  int tb = 0;                 // 同 ta
  void* stream = nullptr;     // cudaStream_t（不透明）；nullptr = 默认流
};

// 启动（返回值语义与 LaunchTrmm 一致：0 = 成功；kGemmNoContext = 无当前上下文
// （上层应转发放行）；其他 = CUresult 原样透传）。
int LaunchDgmm(DgmmGeamType type, const DgmmProblem& problem);
int LaunchGeam(DgmmGeamType type, const GeamProblem& problem);

}  // namespace kernels
}  // namespace opencuda

#endif  // OPENCUDA_KERNELS_DGMMGEAM_LAUNCHER_H_
