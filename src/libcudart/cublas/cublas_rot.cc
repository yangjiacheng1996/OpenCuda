// OpenCuda · cuBLAS · 经典 **rot 家族**（Givens 旋转 —— 本地路径 = 自写小内核 +
// rotg 实数标量公式；rotm/rotmg/rotg 复数/部分 Ex 按设计转发）
//
// 任务：T-cublas-rot-family · SA-0113（类 (iii) 爬坡第四 batch）
//
// ── 本文件负责的符号（full_surface 实核 42 个；官方 libcublas.so.13 全部导出）──
//
//   rot 族（18）：(S|D|C|Cs|Z|Zd)(rot)_v2 / _v2_64 / v1 base
//   rotg 族（8）：(S|D|C|Z)(rotg)_v2 / v1 base
//   rotm 族（6）：(S|D)(rotm)_v2 / _v2_64 / v1 base
//   rotmg 族（4）：(S|D)(rotmg)_v2 / v1 base
//   Ex（6）：RotEx / RotEx_64 / RotgEx / RotmEx / RotmEx_64 / RotmgEx
//
// 类型 → 元素大小：S=4B（float）· D=8B（double）· C=8B（cuComplex=float2）· Z=16B
// （cuDoubleComplex=double2）。
//
// ── 本地路径范围（值级探针钉死多少就做多少 —— 任务书「超出能力 → 转发」条款）──
//
//   **本地实现（24 个符号；本地路径仅 HOST 指针模式 —— 见下「DEVICE 模式转发」）**：
//   * rot 18 个：三套算术结构全部探针 400/400 逐位钉死（实数 / 复 s / 实 s 复向量，
//     见 rot_kernel.cu 头注）；负步长 = 标准 (n-1-i)·|inc| 约定（negstride 探针逐 op
//     实证，rot 无 scal 式 no-op）；c/s 跟随 handle 指针模式（rotsem 探针：HOST→主机
//     值经 kernel 参数 / DEVICE→设备指针；错误组合官方段错误/毒化 → 转发官方自己面对）。
//   * rotg 实数 4 个（S/D × v2/v1）：公式 = 探针钉死的混合模型（阈值分支 + 链式
//     c/s + z 规则 + 双零特例 + min-subnormal flush —— rot_scalar_formula.h 头注
//     完整记录推导与证据）；HOST 模式主机计算。准入：a/b 有限（inf/nan → 转发：
//     官方产 NaN/Inf 图谱，其中 (inf,inf)→r=NaN 本地公式不覆盖）。
//   * RotEx / RotEx_64 的 6 个同构组合（ex 探针逐位实证与 typed 一致）：
//     (R32,R32,R32,R32)→Srot · (R64,…)→Drot · (C32,C32,C32,…)→Crot（c 取缓冲头
//     4B 实数 —— 探针实证官方同解释）· (C32,C32,R32,C32)→Csrot · (C64,…)→Zrot/Zdrot。
//
//   **DEVICE 指针模式 → 转发（本批关键发现，2026-12-09 probe 钉死）**：官方 cuBLAS 的
//   rot/rotg 在 HOST 与 DEVICE 指针模式下使用**不同 kernel、舍入差 ±1 LSB**（官方自身
//   两模式结果就不一致：rot Crot y[2].im、rotg ~1e-300 输入的 r/s 均 HOST≠DEVICE；
//   rotg 判别实验另证官方 HOST 模式 x*x+y*y **不收缩 FMA**）。本实现单一计算匹配官方
//   HOST 模式；DEVICE 模式的官方舍入净室不可复刻 → **DEVICE 指针模式一律转发官方**
//   （device_mode 计数），保证逐位忠实。HOST 模式（默认、绝大多数调用）走本地内核/公式。
//   v1 legacy 无指针模式（恒主机）→ 不受影响、始终本地。设备内核（rot_kernel.cu 的
//   _da 变体 + op_rotg_f32/f64）因此暂不启用（保留：若官方未来统一两模式舍入可再启用）。
//
//   **按设计转发（18 个 —— 强定义存在但一律转发官方，原因计数见下）**：
//   * rotg 复数 4 个（C/Z × v2/v1）：数学结构已知（c=|a|/||·||、s=c·conj(b/a)、
//     r=(a/|a|)·||·||、仅 a 覆写）但舍入链候选未收敛（rotg3_C 探针证据在案）→
//     本批不做，留后续批次。
//   * rotm 6 个 + rotmg 4 个：rotm 表布局已钉死（param=[flag,h11,h21,h12,h22]；
//     flag=-1/0/1 非退化 param 与文档一致），但**退化角落（系数=0）出现官方
//     trunc 式 quirk**（1.875→1.0，rotm6 探针实证）且 flag∈{2,3,-3,NaN} 行为
//     未建模；rotmg 对 d1/d2=inf **挂起**（degen_25/rotmg5 实证）且 d1'/d2'/x1'
//     覆写公式未推导 → 全部转发（官方自己面对，含挂起）。
//   * RotgEx / RotmEx / RotmgEx（含 _64）：RotgEx 探针输出为不可建模的垃圾值
//     （ex_rotg_R32：rc=0 但输出非 rotg 语义）→ 转发。
//
// ── 归属哪个库 ──────────────────────────────────────────────────────────────
//
// 官方实测（nm -D）：42 个符号全部由 libcublas.so.13 导出；libcublasLt 不导出 →
// 库标识 = "cublas"。钩子 opencuda_cublas_rot_* 只出现在本产物（carriers hook_patterns）。
//
// ── 签名陷阱与注释风格（SA-0097/0105/0111/0112 同款纪律）───────────────────────
//
//   * 兜底转发一律**显式 typedef**（42 个 Fn 手写，逐字对齐 cublas_api.h / cublas.h）；
//   * gen_forwarders.py 按「行首完整定义形态」扫强定义 → 强定义**写在一行里**，
//     且本文件只用 // 行注释、注释里不写任何符号的完整定义形态；
//   * v1 base 名（cublasSrot 等）在 cublas_v2.h 有 #define → _v2 兼容宏，但本文件
//     **不含** cublas_v2.h（只含 cublas_api.h —— 不声明 base 名、无宏）→ 定义不被改写。

#include <cublas_api.h>
#include <cuda.h>  // CUresult / CUstream / CUdeviceptr（不调用任何驱动的头文件函数）

#include <cmath>
#include <cstdint>
#include <dlfcn.h>
#include <mutex>

#include "forward/forward_dispatch.h"
#include "kernels/rot_launcher.h"
#include "kernels/rot_scalar_formula.h"
#include "libcudart/cublas/cublas_rot_stats.h"
#include "opencuda/opencuda_forward_template.h"

namespace {

using opencuda::cublas::NoteRotLocal;
using opencuda::cublas::NoteRotReject;
using opencuda::kernels::RotKind;
using opencuda::kernels::RotProblem;
// RotKind 枚举值（ElemSizeOfRotKind / ExRotComboToKind 用未限定名；符号定义处仍全限定）。
using opencuda::kernels::kRotSrot;
using opencuda::kernels::kRotDrot;
using opencuda::kernels::kRotCrot;
using opencuda::kernels::kRotCsrot;
using opencuda::kernels::kRotZrot;
using opencuda::kernels::kRotZdrot;
using opencuda::kernels::kRotgSrotg;
using opencuda::kernels::kRotgDrotg;

// 拒绝原因短名（枚举在 cublas_rot_stats.h；顺序 = 检查顺序）。
constexpr int kRNullHandle = opencuda::cublas::kRotRejectNullHandle;
constexpr int kRNullPointer = opencuda::cublas::kRotRejectNullPointer;
constexpr int kRNullCs = opencuda::cublas::kRotRejectNullCs;
constexpr int kRNonPositiveN = opencuda::cublas::kRotRejectNonPositiveN;
constexpr int kRZeroInc = opencuda::cublas::kRotRejectZeroInc;
constexpr int kRStrideOverflow = opencuda::cublas::kRotRejectStrideOverflow;
constexpr int kRDeviceMode = opencuda::cublas::kRotRejectDeviceMode;
constexpr int kRStream = opencuda::cublas::kRotRejectStream;
constexpr int kRNonFiniteScalar = opencuda::cublas::kRotRejectNonFiniteScalar;
constexpr int kRExCombo = opencuda::cublas::kRotRejectExCombo;
constexpr int kRDriverLaunch = opencuda::cublas::kRotRejectDriverLaunch;

// ── 42 个官方签名的显式 typedef（逐字对齐 cublas_api.h / cublas.h）─────────────
// v2 rot（6）。
using SrotV2Fn = cublasStatus_t (*)(cublasHandle_t, int, float*, int, float*, int, const float*, const float*);
using DrotV2Fn = cublasStatus_t (*)(cublasHandle_t, int, double*, int, double*, int, const double*, const double*);
using CrotV2Fn = cublasStatus_t (*)(cublasHandle_t, int, cuComplex*, int, cuComplex*, int, const float*, const cuComplex*);
using CsrotV2Fn = cublasStatus_t (*)(cublasHandle_t, int, cuComplex*, int, cuComplex*, int, const float*, const float*);
using ZrotV2Fn = cublasStatus_t (*)(cublasHandle_t, int, cuDoubleComplex*, int, cuDoubleComplex*, int, const double*, const cuDoubleComplex*);
using ZdrotV2Fn = cublasStatus_t (*)(cublasHandle_t, int, cuDoubleComplex*, int, cuDoubleComplex*, int, const double*, const double*);
// v2_64 rot（6）。
using Srot64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, float*, int64_t, float*, int64_t, const float*, const float*);
using Drot64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, double*, int64_t, double*, int64_t, const double*, const double*);
using Crot64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, cuComplex*, int64_t, cuComplex*, int64_t, const float*, const cuComplex*);
using Csrot64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, cuComplex*, int64_t, cuComplex*, int64_t, const float*, const float*);
using Zrot64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, cuDoubleComplex*, int64_t, cuDoubleComplex*, int64_t, const double*, const cuDoubleComplex*);
using Zdrot64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, cuDoubleComplex*, int64_t, cuDoubleComplex*, int64_t, const double*, const double*);
// v1 rot（6）：无 handle、void、c/s 传值。
using SrotV1Fn = void (*)(int, float*, int, float*, int, float, float);
using DrotV1Fn = void (*)(int, double*, int, double*, int, double, double);
using CrotV1Fn = void (*)(int, cuComplex*, int, cuComplex*, int, float, cuComplex);
using CsrotV1Fn = void (*)(int, cuComplex*, int, cuComplex*, int, float, float);
using ZrotV1Fn = void (*)(int, cuDoubleComplex*, int, cuDoubleComplex*, int, double, cuDoubleComplex);
using ZdrotV1Fn = void (*)(int, cuDoubleComplex*, int, cuDoubleComplex*, int, double, double);
// v2 rotg（4）/ v1 rotg（4）。
using SrotgV2Fn = cublasStatus_t (*)(cublasHandle_t, float*, float*, float*, float*);
using DrotgV2Fn = cublasStatus_t (*)(cublasHandle_t, double*, double*, double*, double*);
using CrotgV2Fn = cublasStatus_t (*)(cublasHandle_t, cuComplex*, cuComplex*, float*, cuComplex*);
using ZrotgV2Fn = cublasStatus_t (*)(cublasHandle_t, cuDoubleComplex*, cuDoubleComplex*, double*, cuDoubleComplex*);
using SrotgV1Fn = void (*)(float*, float*, float*, float*);
using DrotgV1Fn = void (*)(double*, double*, double*, double*);
using CrotgV1Fn = void (*)(cuComplex*, cuComplex, float*, cuComplex*);
using ZrotgV1Fn = void (*)(cuDoubleComplex*, cuDoubleComplex, double*, cuDoubleComplex*);
// v2 rotm（2+2）/ v1 rotm（2）。
using SrotmV2Fn = cublasStatus_t (*)(cublasHandle_t, int, float*, int, float*, int, const float*);
using DrotmV2Fn = cublasStatus_t (*)(cublasHandle_t, int, double*, int, double*, int, const double*);
using Srotm64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, float*, int64_t, float*, int64_t, const float*);
using Drotm64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, double*, int64_t, double*, int64_t, const double*);
using SrotmV1Fn = void (*)(int, float*, int, float*, int, const float*);
using DrotmV1Fn = void (*)(int, double*, int, double*, int, const double*);
// v2 rotmg（2）/ v1 rotmg（2）。
using SrotmgV2Fn = cublasStatus_t (*)(cublasHandle_t, float*, float*, float*, const float*, float*);
using DrotmgV2Fn = cublasStatus_t (*)(cublasHandle_t, double*, double*, double*, const double*, double*);
using SrotmgV1Fn = void (*)(float*, float*, float*, const float*, float*);
using DrotmgV1Fn = void (*)(double*, double*, double*, const double*, double*);
// Ex（6）。
using RotExFn = cublasStatus_t (*)(cublasHandle_t, int, void*, cudaDataType, int, void*, cudaDataType, int, const void*, const void*, cudaDataType, cudaDataType);
using RotEx64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, void*, cudaDataType, int64_t, void*, cudaDataType, int64_t, const void*, const void*, cudaDataType, cudaDataType);
using RotgExFn = cublasStatus_t (*)(cublasHandle_t, void*, void*, cudaDataType, void*, void*, cudaDataType, cudaDataType);
using RotmExFn = cublasStatus_t (*)(cublasHandle_t, int, void*, cudaDataType, int, void*, cudaDataType, int, const void*, cudaDataType, cudaDataType);
using RotmEx64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, void*, cudaDataType, int64_t, void*, cudaDataType, int64_t, const void*, cudaDataType, cudaDataType);
using RotmgExFn = cublasStatus_t (*)(cublasHandle_t, void*, cudaDataType, void*, cudaDataType, void*, cudaDataType, const void*, cudaDataType, void*, cudaDataType, cudaDataType);

// ── 官方公开 getter（不解引用官方不透明结构体 —— §7.2 红线）────────────────────
using GetStreamFn = decltype(&::cublasGetStream_v2);
using GetPointerModeFn = decltype(&::cublasGetPointerMode_v2);

GetStreamFn ResolveGetStream() {
  return opencuda::forward::ResolveAs<GetStreamFn>("cublasGetStream_v2", "cublas");
}
GetPointerModeFn ResolveGetPointerMode() {
  return opencuda::forward::ResolveAs<GetPointerModeFn>("cublasGetPointerMode_v2", "cublas");
}

// 驱动错误码 → cublasStatus_t（与 cublas_axpy_scal.cc 同款固定映射）。
cublasStatus_t MapDriverErrorToCublasStatus(int driver_error) {
  switch (driver_error) {
    case CUDA_ERROR_INVALID_CONTEXT:
    case CUDA_ERROR_NOT_INITIALIZED:
    case CUDA_ERROR_DEINITIALIZED:
    case CUDA_ERROR_NO_DEVICE:
    case CUDA_ERROR_INVALID_DEVICE:
      return CUBLAS_STATUS_NOT_INITIALIZED;
    default:
      return CUBLAS_STATUS_EXECUTION_FAILED;
  }
}

// |inc|（inc<0 → ~inc+1，对 INT64_MIN 安全）。
uint64_t AbsInc(int64_t inc) {
  return (inc < 0) ? ((~static_cast<uint64_t>(inc)) + 1ULL) : static_cast<uint64_t>(inc);
}
// 最大槽位（元素单位）= (n-1)·|inc|。n≥1（准入已保证）。溢出 → false。
bool MaxSlot(int64_t n, int64_t inc, uint64_t* out) {
  const uint64_t mag = AbsInc(inc);
  const uint64_t count = static_cast<uint64_t>(n - 1);
  if (mag != 0 && count > UINT64_MAX / mag) return false;
  *out = count * mag;
  return true;
}
// 跨度检查：x 与 y 各自 (最大槽位+1)·元素大小 都要放得进 size_t。
bool CheckSpanFits(int64_t n, int64_t incx, int64_t incy, size_t es) {
  uint64_t slot_x = 0, slot_y = 0;
  if (!MaxSlot(n, incx, &slot_x) || !MaxSlot(n, incy, &slot_y)) return false;
  if (slot_x == UINT64_MAX || slot_y == UINT64_MAX) return false;
  const uint64_t es64 = static_cast<uint64_t>(es);
  if (es64 != 0 && (slot_x + 1) > UINT64_MAX / es64) return false;
  if (es64 != 0 && (slot_y + 1) > UINT64_MAX / es64) return false;
  return true;
}

// kind → 向量元素大小（字节）。rot 的 x/y 同型。
size_t ElemSizeOfRotKind(RotKind kind) {
  switch (kind) {
    case kRotSrot: return 4;   // float
    case kRotDrot: return 8;   // double
    case kRotCrot: return 8;   // cuComplex
    case kRotCsrot: return 8;  // cuComplex
    case kRotZrot: return 16;  // cuDoubleComplex
    case kRotZdrot: return 16; // cuDoubleComplex
    default: return 0;
  }
}

// 查指针模式 → 解析 c/s 投递（HOST=按值 / DEVICE=设备指针）。查询失败 → false
// （调用方转发）。⚠ handle==nullptr：无法查 → 置默认按值投递并返回 true，交给
// TryLocalRot 的 ① null_handle 拒绝 + 计数 + 转发（SA-0112 坑#5 同款）。
bool ResolveRotParamSource(cublasHandle_t handle, const void* c, const void* s,
                           RotProblem* problem) {
  if (handle == nullptr) {
    problem->psrc = opencuda::kernels::kRotParamValue;
    problem->c_value = c;
    problem->s_value = s;
    return true;
  }
  GetPointerModeFn get_pm = ResolveGetPointerMode();
  if (get_pm == nullptr) return false;
  cublasPointerMode_t mode = CUBLAS_POINTER_MODE_HOST;
  if (get_pm(handle, &mode) != CUBLAS_STATUS_SUCCESS) return false;
  if (mode == CUBLAS_POINTER_MODE_DEVICE) {
    problem->psrc = opencuda::kernels::kRotParamDevice;
    problem->c_dev = c;
    problem->s_dev = s;
  } else {
    problem->psrc = opencuda::kernels::kRotParamValue;
    problem->c_value = c;
    problem->s_value = s;
  }
  return true;
}

// ── rot 本地执行核心 ─────────────────────────────────────────────────────────
// 准入（①–⑦，首个拒绝即计数 + 转发）→ 启动内核。problem 已由调用方填好
// （kind/x/y/n/incx/incy + c/s 投递）。c_ptr/s_ptr = 原始 c/s 指针（NULL 检查用；
// v1 传值场景调用方给 &传值参数，永非空）。
// 返回 true → 本地路径完结（*status = 最终返回值，**绝不**再转发）；
// 返回 false → 调用方转发放行（拒绝原因已计数；此时任何启动都没发生）。
bool TryLocalRot(cublasHandle_t handle, bool is_v2, RotProblem& problem, const void* c_ptr,
                 const void* s_ptr, const char* symbol, cublasStatus_t* status) {
  // ① handle 非空（仅 v2；v1 无 handle 参数）。官方对 NULL handle 回 NOT_INITIALIZED(1)。
  if (is_v2 && handle == nullptr) {
    NoteRotReject(kRNullHandle);
    return false;
  }
  // ② 数据指针非空：官方对 NULL x/y（n>0）rc=0 但毒化上下文（degen_1/2 实证）→ 转发。
  if (problem.x == nullptr || problem.y == nullptr) {
    NoteRotReject(kRNullPointer);
    return false;
  }
  // ③ c/s 非空：官方对 NULL c/s 段错误（rotsem cfg1 / degen_3/4 实证）→ 转发。
  if (c_ptr == nullptr || s_ptr == nullptr) {
    NoteRotReject(kRNullCs);
    return false;
  }
  // ④ n ≥ 1：官方对 n ≤ 0 回 rc=0 no-op（degen_11/12 实证健康）→ 转发。
  if (problem.n <= 0) {
    NoteRotReject(kRNonPositiveN);
    return false;
  }
  // ⑤ inc ≠ 0：官方 inc=0 是奇特性（degen_13/14 实证 rc=0 健康）→ 转发。
  if (problem.incx == 0 || problem.incy == 0) {
    NoteRotReject(kRZeroInc);
    return false;
  }
  // ⑥ 跨度/字节总量不溢出 size_t（_64 变体的大 n / 大 |inc| 在这里被拦）。
  if (!CheckSpanFits(problem.n, problem.incx, problem.incy, ElemSizeOfRotKind(problem.kind))) {
    NoteRotReject(kRStrideOverflow);
    return false;
  }
  // ⑥b DEVICE 指针模式 → 转发：官方 device kernel 的舍入与 host 模式差 ±1 LSB
  //    （2026-12-09 probe 实证官方自身 HOST≠DEVICE；净室不可复刻）→ 转发官方保证
  //    逐位忠实。HOST 模式（默认）走本地内核。v1 无指针模式（psrc 恒 Value）不受影响。
  if (problem.psrc == opencuda::kernels::kRotParamDevice) {
    NoteRotReject(kRDeviceMode);
    return false;
  }
  // ⑦ stream：v2 走公开 getter（读不到 → 无法定序 → 转发）；v1 无 handle → legacy
  //    默认流（NULL）。
  CUstream stream = nullptr;
  if (is_v2) {
    GetStreamFn get_stream = ResolveGetStream();
    if (get_stream == nullptr) {
      NoteRotReject(kRStream);
      return false;
    }
    cudaStream_t raw = nullptr;
    if (get_stream(handle, &raw) != CUBLAS_STATUS_SUCCESS) {
      NoteRotReject(kRStream);
      return false;
    }
    stream = reinterpret_cast<CUstream>(raw);
  }
  problem.stream = stream;

  // ── 准入通过 → 启动内核 ──────────────────────────────────────────────────
  const int lrc = opencuda::kernels::LaunchRot(problem);
  if (lrc == opencuda::kernels::kRotNoContext) {
    // 无当前上下文 → 什么都没启动 → 转发放行安全（官方经 handle 自管上下文）。
    return false;
  }
  NoteRotLocal(opencuda::cublas::kRotFamRot);  // 进入本地路径。
  if (lrc == 0) {
    opencuda::forward::RecordCall("cublas", symbol, /*forwarded=*/false);
    *status = CUBLAS_STATUS_SUCCESS;
    return true;
  }
  // 启动失败（**可能已部分入队 → 绝不转发**，转发会二次执行）：计数归因 + 映射真实错误。
  NoteRotReject(kRDriverLaunch);
  opencuda::forward::RecordCall("cublas", symbol, /*forwarded=*/false);
  *status = MapDriverErrorToCublasStatus(lrc);
  return true;
}

// ── rotg 实数本地核心 ────────────────────────────────────────────────────────
// v2：HOST 指针模式 → 主机公式（本地）；DEVICE 指针模式 → 转发（官方 device kernel
// 舍入与 host 差 ±1 LSB，净室不可复刻 —— 见下）。
// 准入：① handle 非空 ② a/b/c/s 非空 ③（仅 HOST）a/b 有限。
bool TryLocalRotgV2(cublasHandle_t handle, void* a, void* b, void* c, void* s, bool is32,
                    const char* symbol, cublasStatus_t* status) {
  // ① handle 非空。官方对 NULL handle 回 NOT_INITIALIZED(1)（degen_17 实证健康）。
  if (handle == nullptr) {
    NoteRotReject(kRNullHandle);
    return false;
  }
  // ② 指针非空：官方对 NULL a/b/c/s 段错误（degen_7-10 实证）→ 转发。
  if (a == nullptr || b == nullptr || c == nullptr || s == nullptr) {
    NoteRotReject(kRNullCs);
    return false;
  }
  // 指针模式。
  GetPointerModeFn get_pm = ResolveGetPointerMode();
  if (get_pm == nullptr) {
    NoteRotReject(kRStream);
    return false;
  }
  cublasPointerMode_t mode = CUBLAS_POINTER_MODE_HOST;
  if (get_pm(handle, &mode) != CUBLAS_STATUS_SUCCESS) {
    NoteRotReject(kRStream);
    return false;
  }
  if (mode == CUBLAS_POINTER_MODE_HOST) {
    // ── HOST：主机公式（与设备内核共享 rot_scalar_formula.h → 逐位一致）──
    // ③ a/b 有限：官方对 inf/nan 产 NaN/Inf 图谱（rotg 探针；(inf,inf)→r=NaN
    //    本地公式不覆盖）→ 转发，官方自己面对。
    bool finite = false;
    if (is32) {
      const float av = *reinterpret_cast<float*>(a);
      const float bv = *reinterpret_cast<float*>(b);
      finite = std::isfinite(av) && std::isfinite(bv);
      if (finite) {
        const auto o = opencuda::kernels::rot_scalar::RotgReal<float>(av, bv);
        *reinterpret_cast<float*>(c) = o.c;
        *reinterpret_cast<float*>(s) = o.s;
        *reinterpret_cast<float*>(a) = o.r;
        *reinterpret_cast<float*>(b) = o.z;
      }
    } else {
      const double av = *reinterpret_cast<double*>(a);
      const double bv = *reinterpret_cast<double*>(b);
      finite = std::isfinite(av) && std::isfinite(bv);
      if (finite) {
        const auto o = opencuda::kernels::rot_scalar::RotgReal<double>(av, bv);
        *reinterpret_cast<double*>(c) = o.c;
        *reinterpret_cast<double*>(s) = o.s;
        *reinterpret_cast<double*>(a) = o.r;
        *reinterpret_cast<double*>(b) = o.z;
      }
    }
    if (!finite) {
      NoteRotReject(kRNonFiniteScalar);
      return false;
    }
    NoteRotLocal(opencuda::cublas::kRotFamRotg);
    opencuda::forward::RecordCall("cublas", symbol, /*forwarded=*/false);
    *status = CUBLAS_STATUS_SUCCESS;
    return true;
  }
  // ── DEVICE 指针模式 → 转发（与 TryLocalRot ⑥b 同理）──────────────────────────
  // 官方 device kernel 的舍入与 host 模式差 ±1 LSB（2026-12-09 probe 实证：rotg
  // ~1e-300 输入官方自身 r/s 在 HOST≠DEVICE；rot Crot y[2].im 同）。净室不可复刻
  // → 转发官方保证逐位忠实。设备内核（op_rotg_f32/f64）因此暂不启用（保留备用）。
  NoteRotReject(kRDeviceMode);
  return false;
}

// v1 rotg 实数：主机公式（v1 无指针模式 → a/b/c/s 恒主机；官方 v1 设备指针段错误
// —— v1_15 实证）。void 返回：准入失败 → 转发官方 v1（官方自己面对）。
template <typename T>
bool RotgRealV1Local(T* a, T* b, T* c, T* s, const char* symbol) {
  if (a == nullptr || b == nullptr || c == nullptr || s == nullptr) {
    NoteRotReject(kRNullCs);
    return false;
  }
  const T av = *a;
  const T bv = *b;
  if (!std::isfinite(av) || !std::isfinite(bv)) {
    NoteRotReject(kRNonFiniteScalar);
    return false;
  }
  const auto o = opencuda::kernels::rot_scalar::RotgReal<T>(av, bv);
  *c = o.c;
  *s = o.s;
  *a = o.r;
  *b = o.z;
  NoteRotLocal(opencuda::cublas::kRotFamRotg);
  opencuda::forward::RecordCall("cublas", symbol, /*forwarded=*/false);
  return true;
}

// Ex rot 组合 → kind（同构六组合才准入；否则 false → 转发，官方回 NOT_SUPPORTED(15)
// —— ex 探针实证）。C32/C64 + csType=同复数型 → Crot/Zrot（c 取缓冲头实数 ——
// 探针逐位实证官方同解释）；+ csType=R32/R64 → Csrot/Zdrot。
bool ExRotComboToKind(cudaDataType xt, cudaDataType yt, cudaDataType cst, cudaDataType et,
                      RotKind* kind) {
  if (xt != yt || xt != et) return false;
  switch (xt) {
    case CUDA_R_32F:
      if (cst == CUDA_R_32F) { *kind = kRotSrot; return true; }
      return false;
    case CUDA_R_64F:
      if (cst == CUDA_R_64F) { *kind = kRotDrot; return true; }
      return false;
    case CUDA_C_32F:
      if (cst == CUDA_C_32F) { *kind = kRotCrot; return true; }
      if (cst == CUDA_R_32F) { *kind = kRotCsrot; return true; }
      return false;
    case CUDA_C_64F:
      if (cst == CUDA_C_64F) { *kind = kRotZrot; return true; }
      if (cst == CUDA_R_64F) { *kind = kRotZdrot; return true; }
      return false;
    default:
      return false;
  }
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// rot · v2 32 位（6 个）—— 强定义写在一行（gen_forwarders 自动剔除弱桩）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSrot_v2(cublasHandle_t handle, int n, float* x, int incx, float* y, int incy, const float* c, const float* s) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  RotProblem problem;
  problem.kind = opencuda::kernels::kRotSrot;
  problem.x = x; problem.y = y; problem.n = n; problem.incx = incx; problem.incy = incy;
  if (ResolveRotParamSource(handle, c, s, &problem) &&
      TryLocalRot(handle, true, problem, c, s, "cublasSrot_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<SrotV2Fn>("cublas", "cublasSrot_v2", handle, n, x, incx, y, incy, c, s);
}

extern "C" cublasStatus_t cublasDrot_v2(cublasHandle_t handle, int n, double* x, int incx, double* y, int incy, const double* c, const double* s) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  RotProblem problem;
  problem.kind = opencuda::kernels::kRotDrot;
  problem.x = x; problem.y = y; problem.n = n; problem.incx = incx; problem.incy = incy;
  if (ResolveRotParamSource(handle, c, s, &problem) &&
      TryLocalRot(handle, true, problem, c, s, "cublasDrot_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<DrotV2Fn>("cublas", "cublasDrot_v2", handle, n, x, incx, y, incy, c, s);
}

extern "C" cublasStatus_t cublasCrot_v2(cublasHandle_t handle, int n, cuComplex* x, int incx, cuComplex* y, int incy, const float* c, const cuComplex* s) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  RotProblem problem;
  problem.kind = opencuda::kernels::kRotCrot;
  problem.x = x; problem.y = y; problem.n = n; problem.incx = incx; problem.incy = incy;
  if (ResolveRotParamSource(handle, c, s, &problem) &&
      TryLocalRot(handle, true, problem, c, s, "cublasCrot_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CrotV2Fn>("cublas", "cublasCrot_v2", handle, n, x, incx, y, incy, c, s);
}

extern "C" cublasStatus_t cublasCsrot_v2(cublasHandle_t handle, int n, cuComplex* x, int incx, cuComplex* y, int incy, const float* c, const float* s) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  RotProblem problem;
  problem.kind = opencuda::kernels::kRotCsrot;
  problem.x = x; problem.y = y; problem.n = n; problem.incx = incx; problem.incy = incy;
  if (ResolveRotParamSource(handle, c, s, &problem) &&
      TryLocalRot(handle, true, problem, c, s, "cublasCsrot_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CsrotV2Fn>("cublas", "cublasCsrot_v2", handle, n, x, incx, y, incy, c, s);
}

extern "C" cublasStatus_t cublasZrot_v2(cublasHandle_t handle, int n, cuDoubleComplex* x, int incx, cuDoubleComplex* y, int incy, const double* c, const cuDoubleComplex* s) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  RotProblem problem;
  problem.kind = opencuda::kernels::kRotZrot;
  problem.x = x; problem.y = y; problem.n = n; problem.incx = incx; problem.incy = incy;
  if (ResolveRotParamSource(handle, c, s, &problem) &&
      TryLocalRot(handle, true, problem, c, s, "cublasZrot_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZrotV2Fn>("cublas", "cublasZrot_v2", handle, n, x, incx, y, incy, c, s);
}

extern "C" cublasStatus_t cublasZdrot_v2(cublasHandle_t handle, int n, cuDoubleComplex* x, int incx, cuDoubleComplex* y, int incy, const double* c, const double* s) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  RotProblem problem;
  problem.kind = opencuda::kernels::kRotZdrot;
  problem.x = x; problem.y = y; problem.n = n; problem.incx = incx; problem.incy = incy;
  if (ResolveRotParamSource(handle, c, s, &problem) &&
      TryLocalRot(handle, true, problem, c, s, "cublasZdrot_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZdrotV2Fn>("cublas", "cublasZdrot_v2", handle, n, x, incx, y, incy, c, s);
}

// ════════════════════════════════════════════════════════════════════════════
// rot · v2 64 位（6 个）—— int64 n/inc（范围检查在⑥）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSrot_v2_64(cublasHandle_t handle, int64_t n, float* x, int64_t incx, float* y, int64_t incy, const float* c, const float* s) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  RotProblem problem;
  problem.kind = opencuda::kernels::kRotSrot;
  problem.x = x; problem.y = y; problem.n = n; problem.incx = incx; problem.incy = incy;
  if (ResolveRotParamSource(handle, c, s, &problem) &&
      TryLocalRot(handle, true, problem, c, s, "cublasSrot_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Srot64Fn>("cublas", "cublasSrot_v2_64", handle, n, x, incx, y, incy, c, s);
}

extern "C" cublasStatus_t cublasDrot_v2_64(cublasHandle_t handle, int64_t n, double* x, int64_t incx, double* y, int64_t incy, const double* c, const double* s) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  RotProblem problem;
  problem.kind = opencuda::kernels::kRotDrot;
  problem.x = x; problem.y = y; problem.n = n; problem.incx = incx; problem.incy = incy;
  if (ResolveRotParamSource(handle, c, s, &problem) &&
      TryLocalRot(handle, true, problem, c, s, "cublasDrot_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Drot64Fn>("cublas", "cublasDrot_v2_64", handle, n, x, incx, y, incy, c, s);
}

extern "C" cublasStatus_t cublasCrot_v2_64(cublasHandle_t handle, int64_t n, cuComplex* x, int64_t incx, cuComplex* y, int64_t incy, const float* c, const cuComplex* s) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  RotProblem problem;
  problem.kind = opencuda::kernels::kRotCrot;
  problem.x = x; problem.y = y; problem.n = n; problem.incx = incx; problem.incy = incy;
  if (ResolveRotParamSource(handle, c, s, &problem) &&
      TryLocalRot(handle, true, problem, c, s, "cublasCrot_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Crot64Fn>("cublas", "cublasCrot_v2_64", handle, n, x, incx, y, incy, c, s);
}

extern "C" cublasStatus_t cublasCsrot_v2_64(cublasHandle_t handle, int64_t n, cuComplex* x, int64_t incx, cuComplex* y, int64_t incy, const float* c, const float* s) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  RotProblem problem;
  problem.kind = opencuda::kernels::kRotCsrot;
  problem.x = x; problem.y = y; problem.n = n; problem.incx = incx; problem.incy = incy;
  if (ResolveRotParamSource(handle, c, s, &problem) &&
      TryLocalRot(handle, true, problem, c, s, "cublasCsrot_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Csrot64Fn>("cublas", "cublasCsrot_v2_64", handle, n, x, incx, y, incy, c, s);
}

extern "C" cublasStatus_t cublasZrot_v2_64(cublasHandle_t handle, int64_t n, cuDoubleComplex* x, int64_t incx, cuDoubleComplex* y, int64_t incy, const double* c, const cuDoubleComplex* s) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  RotProblem problem;
  problem.kind = opencuda::kernels::kRotZrot;
  problem.x = x; problem.y = y; problem.n = n; problem.incx = incx; problem.incy = incy;
  if (ResolveRotParamSource(handle, c, s, &problem) &&
      TryLocalRot(handle, true, problem, c, s, "cublasZrot_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Zrot64Fn>("cublas", "cublasZrot_v2_64", handle, n, x, incx, y, incy, c, s);
}

extern "C" cublasStatus_t cublasZdrot_v2_64(cublasHandle_t handle, int64_t n, cuDoubleComplex* x, int64_t incx, cuDoubleComplex* y, int64_t incy, const double* c, const double* s) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  RotProblem problem;
  problem.kind = opencuda::kernels::kRotZdrot;
  problem.x = x; problem.y = y; problem.n = n; problem.incx = incx; problem.incy = incy;
  if (ResolveRotParamSource(handle, c, s, &problem) &&
      TryLocalRot(handle, true, problem, c, s, "cublasZdrot_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Zdrot64Fn>("cublas", "cublasZdrot_v2_64", handle, n, x, incx, y, incy, c, s);
}

// ════════════════════════════════════════════════════════════════════════════
// rot · v1 legacy（6 个）—— 无 handle、void 返回、c/s 传值 → 按值内核、legacy
// 默认流。c_value/s_value = &传值参数（栈上，启动同步拷走，作用域内有效）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" void cublasSrot(int n, float* x, int incx, float* y, int incy, float sc, float ss) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  RotProblem problem;
  problem.kind = opencuda::kernels::kRotSrot;
  problem.psrc = opencuda::kernels::kRotParamValue;
  problem.c_value = &sc;
  problem.s_value = &ss;
  problem.x = x; problem.y = y; problem.n = n; problem.incx = incx; problem.incy = incy;
  if (TryLocalRot(nullptr, false, problem, &sc, &ss, "cublasSrot", &status)) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<SrotV1Fn>("cublas", "cublasSrot", n, x, incx, y, incy, sc, ss);
}

extern "C" void cublasDrot(int n, double* x, int incx, double* y, int incy, double sc, double ss) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  RotProblem problem;
  problem.kind = opencuda::kernels::kRotDrot;
  problem.psrc = opencuda::kernels::kRotParamValue;
  problem.c_value = &sc;
  problem.s_value = &ss;
  problem.x = x; problem.y = y; problem.n = n; problem.incx = incx; problem.incy = incy;
  if (TryLocalRot(nullptr, false, problem, &sc, &ss, "cublasDrot", &status)) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<DrotV1Fn>("cublas", "cublasDrot", n, x, incx, y, incy, sc, ss);
}

extern "C" void cublasCrot(int n, cuComplex* x, int incx, cuComplex* y, int incy, float c, cuComplex s) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  RotProblem problem;
  problem.kind = opencuda::kernels::kRotCrot;
  problem.psrc = opencuda::kernels::kRotParamValue;
  problem.c_value = &c;
  problem.s_value = &s;
  problem.x = x; problem.y = y; problem.n = n; problem.incx = incx; problem.incy = incy;
  if (TryLocalRot(nullptr, false, problem, &c, &s, "cublasCrot", &status)) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<CrotV1Fn>("cublas", "cublasCrot", n, x, incx, y, incy, c, s);
}

extern "C" void cublasCsrot(int n, cuComplex* x, int incx, cuComplex* y, int incy, float c, float s) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  RotProblem problem;
  problem.kind = opencuda::kernels::kRotCsrot;
  problem.psrc = opencuda::kernels::kRotParamValue;
  problem.c_value = &c;
  problem.s_value = &s;
  problem.x = x; problem.y = y; problem.n = n; problem.incx = incx; problem.incy = incy;
  if (TryLocalRot(nullptr, false, problem, &c, &s, "cublasCsrot", &status)) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<CsrotV1Fn>("cublas", "cublasCsrot", n, x, incx, y, incy, c, s);
}

extern "C" void cublasZrot(int n, cuDoubleComplex* x, int incx, cuDoubleComplex* y, int incy, double sc, cuDoubleComplex cs) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  RotProblem problem;
  problem.kind = opencuda::kernels::kRotZrot;
  problem.psrc = opencuda::kernels::kRotParamValue;
  problem.c_value = &sc;
  problem.s_value = &cs;
  problem.x = x; problem.y = y; problem.n = n; problem.incx = incx; problem.incy = incy;
  if (TryLocalRot(nullptr, false, problem, &sc, &cs, "cublasZrot", &status)) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<ZrotV1Fn>("cublas", "cublasZrot", n, x, incx, y, incy, sc, cs);
}

extern "C" void cublasZdrot(int n, cuDoubleComplex* x, int incx, cuDoubleComplex* y, int incy, double c, double s) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  RotProblem problem;
  problem.kind = opencuda::kernels::kRotZdrot;
  problem.psrc = opencuda::kernels::kRotParamValue;
  problem.c_value = &c;
  problem.s_value = &s;
  problem.x = x; problem.y = y; problem.n = n; problem.incx = incx; problem.incy = incy;
  if (TryLocalRot(nullptr, false, problem, &c, &s, "cublasZdrot", &status)) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<ZdrotV1Fn>("cublas", "cublasZdrot", n, x, incx, y, incy, c, s);
}

// ════════════════════════════════════════════════════════════════════════════
// rotg · v2 实数（2 个）—— HOST 主机公式 / DEVICE 设备内核（TryLocalRotgV2）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSrotg_v2(cublasHandle_t handle, float* a, float* b, float* c, float* s) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalRotgV2(handle, a, b, c, s, /*is32=*/true, "cublasSrotg_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<SrotgV2Fn>("cublas", "cublasSrotg_v2", handle, a, b, c, s);
}

extern "C" cublasStatus_t cublasDrotg_v2(cublasHandle_t handle, double* a, double* b, double* c, double* s) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalRotgV2(handle, a, b, c, s, /*is32=*/false, "cublasDrotg_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<DrotgV2Fn>("cublas", "cublasDrotg_v2", handle, a, b, c, s);
}

// ════════════════════════════════════════════════════════════════════════════
// rotg · v1 legacy 实数（2 个）—— 主机公式（v1 无指针模式；官方 v1 设备指针
// 段错误 —— v1_15 实证）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" void cublasSrotg(float* sa, float* sb, float* sc, float* ss) {
  if (RotgRealV1Local(sa, sb, sc, ss, "cublasSrotg")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<SrotgV1Fn>("cublas", "cublasSrotg", sa, sb, sc, ss);
}

extern "C" void cublasDrotg(double* sa, double* sb, double* sc, double* ss) {
  if (RotgRealV1Local(sa, sb, sc, ss, "cublasDrotg")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<DrotgV1Fn>("cublas", "cublasDrotg", sa, sb, sc, ss);
}

// ════════════════════════════════════════════════════════════════════════════
// rotg · 复数（4 个）—— **按设计转发**（FP 舍入链未钉死 —— 交付报告在案：
// 数学结构 c=|a|/||·||、s=c·conj(b/a)、r=(a/|a|)·||·||、仅 a 覆写；rotg3_C/Z
// 探针证据保留）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasCrotg_v2(cublasHandle_t handle, cuComplex* a, cuComplex* b, float* c, cuComplex* s) {
  return opencuda::forward::ForwardCallInLibrary<CrotgV2Fn>("cublas", "cublasCrotg_v2", handle, a, b, c, s);
}

extern "C" cublasStatus_t cublasZrotg_v2(cublasHandle_t handle, cuDoubleComplex* a, cuDoubleComplex* b, double* c, cuDoubleComplex* s) {
  return opencuda::forward::ForwardCallInLibrary<ZrotgV2Fn>("cublas", "cublasZrotg_v2", handle, a, b, c, s);
}

extern "C" void cublasCrotg(cuComplex* ca, cuComplex cb, float* sc, cuComplex* cs) {
  opencuda::forward::ForwardCallInLibrary<CrotgV1Fn>("cublas", "cublasCrotg", ca, cb, sc, cs);
}

extern "C" void cublasZrotg(cuDoubleComplex* ca, cuDoubleComplex cb, double* sc, cuDoubleComplex* cs) {
  opencuda::forward::ForwardCallInLibrary<ZrotgV1Fn>("cublas", "cublasZrotg", ca, cb, sc, cs);
}

// ════════════════════════════════════════════════════════════════════════════
// rotm（6 个）+ rotmg（4 个）—— **按设计转发**（rotm 退化角落官方 trunc quirk
// —— rotm6 探针实证 1.875→1.0；flag∈{2,3,-3,NaN} 未建模；rotmg d1/d2=inf 挂起
// —— degen_25/rotmg5 实证；d1'/d2'/x1' 覆写公式未推导。交付报告在案）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSrotm_v2(cublasHandle_t handle, int n, float* x, int incx, float* y, int incy, const float* param) {
  return opencuda::forward::ForwardCallInLibrary<SrotmV2Fn>("cublas", "cublasSrotm_v2", handle, n, x, incx, y, incy, param);
}

extern "C" cublasStatus_t cublasDrotm_v2(cublasHandle_t handle, int n, double* x, int incx, double* y, int incy, const double* param) {
  return opencuda::forward::ForwardCallInLibrary<DrotmV2Fn>("cublas", "cublasDrotm_v2", handle, n, x, incx, y, incy, param);
}

extern "C" cublasStatus_t cublasSrotm_v2_64(cublasHandle_t handle, int64_t n, float* x, int64_t incx, float* y, int64_t incy, const float* param) {
  return opencuda::forward::ForwardCallInLibrary<Srotm64Fn>("cublas", "cublasSrotm_v2_64", handle, n, x, incx, y, incy, param);
}

extern "C" cublasStatus_t cublasDrotm_v2_64(cublasHandle_t handle, int64_t n, double* x, int64_t incx, double* y, int64_t incy, const double* param) {
  return opencuda::forward::ForwardCallInLibrary<Drotm64Fn>("cublas", "cublasDrotm_v2_64", handle, n, x, incx, y, incy, param);
}

extern "C" void cublasSrotm(int n, float* x, int incx, float* y, int incy, const float* sparam) {
  opencuda::forward::ForwardCallInLibrary<SrotmV1Fn>("cublas", "cublasSrotm", n, x, incx, y, incy, sparam);
}

extern "C" void cublasDrotm(int n, double* x, int incx, double* y, int incy, const double* sparam) {
  opencuda::forward::ForwardCallInLibrary<DrotmV1Fn>("cublas", "cublasDrotm", n, x, incx, y, incy, sparam);
}

extern "C" cublasStatus_t cublasSrotmg_v2(cublasHandle_t handle, float* d1, float* d2, float* x1, const float* y1, float* param) {
  return opencuda::forward::ForwardCallInLibrary<SrotmgV2Fn>("cublas", "cublasSrotmg_v2", handle, d1, d2, x1, y1, param);
}

extern "C" cublasStatus_t cublasDrotmg_v2(cublasHandle_t handle, double* d1, double* d2, double* x1, const double* y1, double* param) {
  return opencuda::forward::ForwardCallInLibrary<DrotmgV2Fn>("cublas", "cublasDrotmg_v2", handle, d1, d2, x1, y1, param);
}

extern "C" void cublasSrotmg(float* sd1, float* sd2, float* sx1, const float* sy1, float* sparam) {
  opencuda::forward::ForwardCallInLibrary<SrotmgV1Fn>("cublas", "cublasSrotmg", sd1, sd2, sx1, sy1, sparam);
}

extern "C" void cublasDrotmg(double* sd1, double* sd2, double* sx1, const double* sy1, double* sparam) {
  opencuda::forward::ForwardCallInLibrary<DrotmgV1Fn>("cublas", "cublasDrotmg", sd1, sd2, sx1, sy1, sparam);
}

// ════════════════════════════════════════════════════════════════════════════
// Ex（6 个）—— RotEx/RotEx_64 同构六组合复用 typed rot 内核（ex 探针逐位实证）；
// 其余组合转发（官方回 15 或语义不可复用）。RotgEx/RotmEx/RotmgEx 按设计转发
// （RotgEx 探针输出不可建模 —— ex_rotg_R32 垃圾值实证）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasRotEx(cublasHandle_t handle, int n, void* x, cudaDataType xType, int incx, void* y, cudaDataType yType, int incy, const void* c, const void* s, cudaDataType csType, cudaDataType executiontype) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  RotProblem problem;
  if (ExRotComboToKind(xType, yType, csType, executiontype, &problem.kind)) {
    problem.x = x; problem.y = y; problem.n = n; problem.incx = incx; problem.incy = incy;
    if (ResolveRotParamSource(handle, c, s, &problem) &&
        TryLocalRot(handle, true, problem, c, s, "cublasRotEx", &status)) {
      return status;
    }
  } else {
    NoteRotReject(kRExCombo);
  }
  return opencuda::forward::ForwardCallInLibrary<RotExFn>("cublas", "cublasRotEx", handle, n, x, xType, incx, y, yType, incy, c, s, csType, executiontype);
}

extern "C" cublasStatus_t cublasRotEx_64(cublasHandle_t handle, int64_t n, void* x, cudaDataType xType, int64_t incx, void* y, cudaDataType yType, int64_t incy, const void* c, const void* s, cudaDataType csType, cudaDataType executiontype) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  RotProblem problem;
  if (ExRotComboToKind(xType, yType, csType, executiontype, &problem.kind)) {
    problem.x = x; problem.y = y; problem.n = n; problem.incx = incx; problem.incy = incy;
    if (ResolveRotParamSource(handle, c, s, &problem) &&
        TryLocalRot(handle, true, problem, c, s, "cublasRotEx_64", &status)) {
      return status;
    }
  } else {
    NoteRotReject(kRExCombo);
  }
  return opencuda::forward::ForwardCallInLibrary<RotEx64Fn>("cublas", "cublasRotEx_64", handle, n, x, xType, incx, y, yType, incy, c, s, csType, executiontype);
}

extern "C" cublasStatus_t cublasRotgEx(cublasHandle_t handle, void* a, void* b, cudaDataType abType, void* c, void* s, cudaDataType csType, cudaDataType executiontype) {
  return opencuda::forward::ForwardCallInLibrary<RotgExFn>("cublas", "cublasRotgEx", handle, a, b, abType, c, s, csType, executiontype);
}

extern "C" cublasStatus_t cublasRotmEx(cublasHandle_t handle, int n, void* x, cudaDataType xType, int incx, void* y, cudaDataType yType, int incy, const void* param, cudaDataType paramType, cudaDataType executiontype) {
  return opencuda::forward::ForwardCallInLibrary<RotmExFn>("cublas", "cublasRotmEx", handle, n, x, xType, incx, y, yType, incy, param, paramType, executiontype);
}

extern "C" cublasStatus_t cublasRotmEx_64(cublasHandle_t handle, int64_t n, void* x, cudaDataType xType, int64_t incx, void* y, cudaDataType yType, int64_t incy, const void* param, cudaDataType paramType, cudaDataType executiontype) {
  return opencuda::forward::ForwardCallInLibrary<RotmEx64Fn>("cublas", "cublasRotmEx_64", handle, n, x, xType, incx, y, yType, incy, param, paramType, executiontype);
}

extern "C" cublasStatus_t cublasRotmgEx(cublasHandle_t handle, void* d1, cudaDataType d1Type, void* d2, cudaDataType d2Type, void* x1, cudaDataType x1Type, const void* y1, cudaDataType y1Type, void* param, cudaDataType paramType, cudaDataType executiontype) {
  return opencuda::forward::ForwardCallInLibrary<RotmgExFn>("cublas", "cublasRotmgEx", handle, d1, d1Type, d2, d2Type, x1, x1Type, y1, y1Type, param, paramType, executiontype);
}

// ── 对外观测钩子（opencuda_cublas_rot_* → 被 cublas 产物 hook_patterns 导出；零行为变化）──

// rot 族本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_rot_local_count(void) {
  opencuda::cublas::RotStats& stats = opencuda::cublas::RotStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.rot_local;
}
// rotg 族本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_rotg_local_count(void) {
  opencuda::cublas::RotStats& stats = opencuda::cublas::RotStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.rotg_local;
}
// rotm 族本地路径累计次数（本批按设计转发 → 恒 0；路由证明用）。
extern "C" unsigned long long opencuda_cublas_rotm_local_count(void) {
  opencuda::cublas::RotStats& stats = opencuda::cublas::RotStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.rotm_local;
}
// rotmg 族本地路径累计次数（本批按设计转发 → 恒 0；路由证明用）。
extern "C" unsigned long long opencuda_cublas_rotmg_local_count(void) {
  opencuda::cublas::RotStats& stats = opencuda::cublas::RotStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.rotmg_local;
}
// 准入通过（进入本地路径）的总累计次数 = 四族之和。
extern "C" unsigned long long opencuda_cublas_rot_admit_local_count(void) {
  opencuda::cublas::RotStats& stats = opencuda::cublas::RotStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.local;
}
// 某个准入拒绝原因的累计次数。reason 越界返回 0。
extern "C" unsigned long long opencuda_cublas_rot_reject_count(int reason) {
  if (reason < 0 || reason >= opencuda::cublas::kRotRejectReasonCount) {
    return 0;
  }
  opencuda::cublas::RotStats& stats = opencuda::cublas::RotStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.reject[reason];
}
// 一行摘要（「name=count;...;local=N」）。返回内部缓冲指针（调用方不得保存/跨线程）。
extern "C" const char* opencuda_cublas_rot_reject_summary(void) {
  opencuda::cublas::RotStats& stats = opencuda::cublas::RotStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.summary.c_str();
}
// 清空全部准入计数与摘要（单测/差分每个用例开始前调用）。
extern "C" void opencuda_cublas_rot_admit_reset_stats(void) {
  opencuda::cublas::RotStats& stats = opencuda::cublas::RotStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  for (int reason = 0; reason < opencuda::cublas::kRotRejectReasonCount; ++reason) {
    stats.reject[reason] = 0;
  }
  stats.local = 0;
  stats.rot_local = 0;
  stats.rotg_local = 0;
  stats.rotm_local = 0;
  stats.rotmg_local = 0;
  stats.summary.clear();
}
// 内核启动成功总次数（rot + rotg 设备内核；区分「准入通过」与「实际启动」）。
extern "C" unsigned long long opencuda_cublas_rot_launch_count(void) {
  return opencuda::kernels::RotLaunchCount() + opencuda::kernels::RotRotgLaunchCount();
}
