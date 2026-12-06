// OpenCuda · cuBLAS · 配置/状态族第二批（转发实现）
//
// 任务：T-m8-cublas-config-family · SA-0079（stage-3 第三批）
//
// ── 本文件负责的符号（18 个）─────────────────────────────────────────────────
//
//   MathMode 族：            cublasGetMathMode  cublasSetMathMode
//   AtomicsMode 族：         cublasGetAtomicsMode  cublasSetAtomicsMode
//   EmulationStrategy 族：   cublasGetEmulationStrategy  cublasSetEmulationStrategy
//   SpecialValues 族：       cublasGetEmulationSpecialValuesSupport
//                            cublasSetEmulationSpecialValuesSupport
//   MantissaControl 族：     cublasGetFixedPointEmulationMantissaControl
//                            cublasSetFixedPointEmulationMantissaControl
//   MaxMantissaBitCount 族： cublasGetFixedPointEmulationMaxMantissaBitCount
//                            cublasSetFixedPointEmulationMaxMantissaBitCount
//   MantissaBitOffset 族：   cublasGetFixedPointEmulationMantissaBitOffset
//                            cublasSetFixedPointEmulationMantissaBitOffset
//   MantissaBitCountPointer：cublasGetFixedPointEmulationMantissaBitCountPointer
//                            cublasSetFixedPointEmulationMantissaBitCountPointer
//   库级查询：               cublasGetProperty
//   workspace：              cublasSetWorkspace_v2
//
// （handle 生命周期与第一批状态族在 cublas_handle_state.cc / SA-0076，
//   cublasCreate_v2 在 cublas_handle_lifecycle.cc / SA-0014，不在本批。）
//
// ── 归属哪个库（转发时必须说对，否则解析不到）──────────────────────────────
//
// 官方实测（nm -D /usr/local/cuda-13.0/lib64/libcublas.so.13）：18 个符号
// 全部由 libcublas.so.13 导出（T）→ 库标识用 "cublas"（转发层映射到官方
// soname libcublas.so.13，见 src/forward/forward_symbol.h 的映射表）。
//
// ── 设计决策（沿用 SA-0076 实测结论；本批增量实测见
//    docs/reports/surface/SA-0079.md）────────────────────────────────────────
//
// 核心事实不变：状态住在**官方不透明 handle** 里（cublasHandle_t 是官方
// 不透明结构体，转发出去的计算入口只认官方 handle）。由此：
//
//   1. **变更类（Set 族）必须转发** —— 官方 handle 里的状态必须同步变更，
//      否则后续转发的计算入口用到旧配置 = 静默行为分歧。
//   2. **读取类（Get 族、GetProperty）同样转发，不走影子** —— 状态唯一真相源
//      是官方 handle。本批实测进一步支持：官方对每个族的校验顺序/错误码/
//      状态保持语义各不相同（NULL 句柄一律回 1、NULL 出参回 7、非法值回 7
//      且**不破坏已有状态**、SpecialValues 只拒 >16 位的值、MaxBits 只拒负数、
//      BitOffset 什么都不拒）—— 影子方案要逐个复刻这些细节，必然漂移。
//   3. **SetWorkspace 的所有权是官方语义，实测 = 调用方保留**（Destroy 后
//      调用方自己 free 无 double-free；重复 Set 覆盖合法；size=0 与
//      NULL+size>0 均接受）。转发保持这一语义零变更；任何本地实现都等于
//      重新发明所有权规则。
//   4. **MantissaBitCountPointer 是活引用语义**：官方原样存指针（Set 进去
//      的 int* 原样 Get 出来，改指向的内存立即可见；set(NULL) 复位为 NULL）。
//      转发天然保持；影子必须镜像指针存储 + 生命周期契约，风险不可控。
//   5. **不做本地参数校验**（M2 边界，与 cublasCreate_v2 / SA-0076 先例同
//      口径）—— 校验顺序与错误码是官方语义。
//
// ── 任务书预警的三个增量风险点，实测结论（详见 SA-0079.md §3）──────────────
//
//   * GetProperty 的「出参结构体布局」：**13.0 里不存在** —— 实际签名是
//     (libraryPropertyType type, int* value)，无 handle、出参是 int。
//     下面用 static_assert 把这一签名钉死（替代结构体布局检查）。
//   * SetWorkspace 的内存所有权：实测矩阵见 SA-0079.md §3 Q5 —— 调用方保留。
//   * MathMode 的位掩码非法值：官方按「定义位 {1,2,4,8,16} 的任意子集」放行，
//     含未定义位的值回 7 且**不破坏已有状态**（实测 5 接受、32/-1 拒绝）。
//
// ── 注释风格的一条硬约束（PM 已实测的坑）────────────────────────────────────
//
// tools/forward/gen_forwarders.py 用正则扫 src/libcudart/** 下的强定义，
// 以便跳过为这些符号生成弱符号兜底桩。该正则按「行首的完整定义形态」匹配，
// 因此**注释里独占一行的完整签名会被误判**成已实现 → 该符号不再生成兜底桩
// → 产物里缺这个符号 → 框架链接期起不来。
//
// 所以本文件**只用 // 行注释**，并且不在注释里写出完整形态的签名。

#include <cublas_api.h>

#include <type_traits>

#include "opencuda/opencuda_forward_template.h"

// GetProperty 的签名钉死（任务书验收 #4 的替代形态）：13.0 的出参是 int*，
// **不是结构体** —— 任务书预警的「出参结构体布局」风险在本版本不存在。
// 若未来官方改签名（例如换成属性结构体），这条 static_assert 会响亮失败，
// 提醒重新实测（信息量 > 静默，与 SA-0076 的版本号断言同一设计意图）。
static_assert(
    std::is_same<decltype(&::cublasGetProperty),
                 cublasStatus_t (*)(libraryPropertyType, int*)>::value,
    "cublasGetProperty 签名与 13.0 头文件预期不一致 —— 重新实测再改本文件");

// ── MathMode ──────────────────────────────────────────────────────────────────

// 设置 handle 的数学模式（位掩码语义，官方按定义位子集校验）。变更类 → 转发。
extern "C" cublasStatus_t cublasSetMathMode(cublasHandle_t handle,
                                            cublasMath_t mode) {
  return OPENCUDA_FORWARD_LIBRARY("cublas", cublasSetMathMode, handle, mode);
}

// 读取 handle 的数学模式。真相源在官方 handle → 转发读。
extern "C" cublasStatus_t cublasGetMathMode(cublasHandle_t handle,
                                            cublasMath_t* mode) {
  return OPENCUDA_FORWARD_LIBRARY("cublas", cublasGetMathMode, handle, mode);
}

// ── AtomicsMode ───────────────────────────────────────────────────────────────

// 设置 handle 的原子模式（NOT_ALLOWED/ALLOWED）。变更类 → 转发。
extern "C" cublasStatus_t cublasSetAtomicsMode(cublasHandle_t handle,
                                               cublasAtomicsMode_t mode) {
  return OPENCUDA_FORWARD_LIBRARY("cublas", cublasSetAtomicsMode, handle, mode);
}

// 读取 handle 的原子模式。真相源在官方 handle → 转发读。
extern "C" cublasStatus_t cublasGetAtomicsMode(cublasHandle_t handle,
                                               cublasAtomicsMode_t* mode) {
  return OPENCUDA_FORWARD_LIBRARY("cublas", cublasGetAtomicsMode, handle, mode);
}

// ── EmulationStrategy ─────────────────────────────────────────────────────────

// ⚠️ 这两个符号在 C++ 里是**重载名**：除官方 extern "C" 声明（收
// cublasEmulationStrategy_t）外，cublas_api.h 的 #ifdef __cplusplus 段还有
// 一个 static inline 重载（收 cudaEmulationStrategy，另一个枚举）。
// → &::cublasSetEmulationStrategy 有歧义，OPENCUDA_FORWARD_LIBRARY 宏的
//   decltype(&::sym) 解析不了（本批构建实测报错，SA-0079.md §7 坑 1）。
// → 显式写出函数指针类型（与官方 extern "C" 声明逐字节一致）后直接调
//   ForwardCallInLibrary —— 与宏完全同语义（解析 → 归属自检 → 计数 → 透传）。
using SetEmulationStrategyFn =
    cublasStatus_t (*)(cublasHandle_t, cublasEmulationStrategy_t);
using GetEmulationStrategyFn =
    cublasStatus_t (*)(cublasHandle_t, cublasEmulationStrategy_t*);

// 设置 handle 的仿真策略（DEFAULT/PERFORMANT/EAGER）。变更类 → 转发。
extern "C" cublasStatus_t cublasSetEmulationStrategy(
    cublasHandle_t handle, cublasEmulationStrategy_t emulationStrategy) {
  return ::opencuda::forward::ForwardCallInLibrary<SetEmulationStrategyFn>(
      "cublas", "cublasSetEmulationStrategy", handle, emulationStrategy);
}

// 读取 handle 的仿真策略。真相源在官方 handle → 转发读。
extern "C" cublasStatus_t cublasGetEmulationStrategy(
    cublasHandle_t handle, cublasEmulationStrategy_t* emulationStrategy) {
  return ::opencuda::forward::ForwardCallInLibrary<GetEmulationStrategyFn>(
      "cublas", "cublasGetEmulationStrategy", handle, emulationStrategy);
}

// ── EmulationSpecialValuesSupport ─────────────────────────────────────────────

// 设置仿真特殊值支持掩码（官方只拒 >16 位的值，实测见 SA-0079.md）。
extern "C" cublasStatus_t cublasSetEmulationSpecialValuesSupport(
    cublasHandle_t handle, cudaEmulationSpecialValuesSupport mask) {
  return OPENCUDA_FORWARD_LIBRARY("cublas", cublasSetEmulationSpecialValuesSupport,
                                  handle, mask);
}

// 读取仿真特殊值支持掩码（默认 0xFFFF）。真相源在官方 handle → 转发读。
extern "C" cublasStatus_t cublasGetEmulationSpecialValuesSupport(
    cublasHandle_t handle, cudaEmulationSpecialValuesSupport* mask) {
  return OPENCUDA_FORWARD_LIBRARY("cublas", cublasGetEmulationSpecialValuesSupport,
                                  handle, mask);
}

// ── FixedPointEmulationMantissaControl ────────────────────────────────────────

// 设置定点仿真的尾数控制（DYNAMIC/FIXED）。变更类 → 转发。
extern "C" cublasStatus_t cublasSetFixedPointEmulationMantissaControl(
    cublasHandle_t handle, cudaEmulationMantissaControl mantissaControl) {
  return OPENCUDA_FORWARD_LIBRARY("cublas",
                                  cublasSetFixedPointEmulationMantissaControl,
                                  handle, mantissaControl);
}

// 读取定点仿真的尾数控制（默认 DYNAMIC）。真相源在官方 handle → 转发读。
extern "C" cublasStatus_t cublasGetFixedPointEmulationMantissaControl(
    cublasHandle_t handle, cudaEmulationMantissaControl* mantissaControl) {
  return OPENCUDA_FORWARD_LIBRARY("cublas",
                                  cublasGetFixedPointEmulationMantissaControl,
                                  handle, mantissaControl);
}

// ── FixedPointEmulationMaxMantissaBitCount ────────────────────────────────────

// 设置最大尾数位计数（官方只拒负数，上限未观察到，实测见 SA-0079.md）。
extern "C" cublasStatus_t cublasSetFixedPointEmulationMaxMantissaBitCount(
    cublasHandle_t handle, int maxMantissaBitCount) {
  return OPENCUDA_FORWARD_LIBRARY("cublas",
                                  cublasSetFixedPointEmulationMaxMantissaBitCount,
                                  handle, maxMantissaBitCount);
}

// 读取最大尾数位计数（默认 0）。真相源在官方 handle → 转发读。
extern "C" cublasStatus_t cublasGetFixedPointEmulationMaxMantissaBitCount(
    cublasHandle_t handle, int* maxMantissaBitCount) {
  return OPENCUDA_FORWARD_LIBRARY("cublas",
                                  cublasGetFixedPointEmulationMaxMantissaBitCount,
                                  handle, maxMantissaBitCount);
}

// ── FixedPointEmulationMantissaBitOffset ──────────────────────────────────────

// 设置尾数位偏移（官方对任意 int 都接受，含负数，实测见 SA-0079.md）。
extern "C" cublasStatus_t cublasSetFixedPointEmulationMantissaBitOffset(
    cublasHandle_t handle, int mantissaBitOffset) {
  return OPENCUDA_FORWARD_LIBRARY("cublas",
                                  cublasSetFixedPointEmulationMantissaBitOffset,
                                  handle, mantissaBitOffset);
}

// 读取尾数位偏移（默认 0）。真相源在官方 handle → 转发读。
extern "C" cublasStatus_t cublasGetFixedPointEmulationMantissaBitOffset(
    cublasHandle_t handle, int* mantissaBitOffset) {
  return OPENCUDA_FORWARD_LIBRARY("cublas",
                                  cublasGetFixedPointEmulationMantissaBitOffset,
                                  handle, mantissaBitOffset);
}

// ── FixedPointEmulationMantissaBitCountPointer ────────────────────────────────

// 设置「尾数位计数指针」。⚠️ 活引用语义（实测）：官方**原样存指针**，
// 指向的内存由**调用方**负责保持有效（官方不拷贝、不接管所有权）。
// set(NULL) 合法（复位为默认 NULL）。
extern "C" cublasStatus_t cublasSetFixedPointEmulationMantissaBitCountPointer(
    cublasHandle_t handle, int* mantissaBitCount) {
  return OPENCUDA_FORWARD_LIBRARY("cublas",
                                  cublasSetFixedPointEmulationMantissaBitCountPointer,
                                  handle, mantissaBitCount);
}

// 读取「尾数位计数指针」。默认（未 Set 过）出参为 NULL。真相源在官方 handle
// → 转发读。⚠️ 出参指针指向的内存生命周期归调用方（活引用语义）。
extern "C" cublasStatus_t cublasGetFixedPointEmulationMantissaBitCountPointer(
    cublasHandle_t handle, int** mantissaBitCount) {
  return OPENCUDA_FORWARD_LIBRARY("cublas",
                                  cublasGetFixedPointEmulationMantissaBitCountPointer,
                                  handle, mantissaBitCount);
}

// ── 库级查询 ──────────────────────────────────────────────────────────────────

// 查询 cuBLAS 库属性（主/次/补丁版本）。**无 handle 参数**（库级），出参 int*。
extern "C" cublasStatus_t cublasGetProperty(libraryPropertyType type,
                                            int* value) {
  return OPENCUDA_FORWARD_LIBRARY("cublas", cublasGetProperty, type, value);
}

// ── workspace ─────────────────────────────────────────────────────────────────

// 设置 handle 的工作区。⚠️ 所有权语义（实测，SA-0079.md §3 Q5）：
// **调用方保留** —— 官方不接管、不在 Destroy 时释放；重复 Set 覆盖合法；
// size=0 与 NULL+size>0 均接受（rc=0）；NULL handle 回 1。
extern "C" cublasStatus_t cublasSetWorkspace_v2(cublasHandle_t handle,
                                                void* workspace,
                                                size_t workspaceSizeInBytes) {
  return OPENCUDA_FORWARD_LIBRARY("cublas", cublasSetWorkspace_v2, handle,
                                  workspace, workspaceSizeInBytes);
}
