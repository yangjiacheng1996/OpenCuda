// OpenCuda · cuBLAS · 杂项状态/工具族（转发实现）
//
// 任务：T-m8-cublas-misc-state · SA-0082（stage-3 第四批）
//
// ── 本文件负责的符号（10 个）─────────────────────────────────────────────────
//
//   SM 计数目标：    cublasSetSmCountTarget  cublasGetSmCountTarget
//   V1 kernel 流：   cublasSetKernelStream          ← 声明在旧版头 cublas.h
//   库级查询：       cublasGetCudartVersion         ← 返回 size_t、无参数
//   V1 版本：        cublasGetVersion               ← 声明在旧版头 cublas.h
//   Logger 回调族：  cublasLoggerConfigure
//                    cublasSetLoggerCallback  cublasGetLoggerCallback
//   状态字符串：     cublasGetStatusName  cublasGetStatusString
//
// （handle 状态族第一批在 cublas_handle_state.cc / SA-0076，配置族第二批在
//   cublas_config_state.cc / SA-0079，不在本批。）
//
// ── 归属哪个库（转发时必须说对，否则解析不到）──────────────────────────────
//
// 官方实测（nm -D /usr/local/cuda-13.0/lib64/libcublas.so.13）：10 个符号
// 全部由 libcublas.so.13 导出（T）→ 库标识用 "cublas"。
//
// ── 设计决策（沿用 SA-0076/0079 实测结论；本批增量实测见
//    docs/reports/surface/SA-0082.md）────────────────────────────────────────
//
// 1. SmCountTarget 对：状态住官方不透明 handle（与 SA-0076/0079 同形态）→
//    变更类转发、读取类也转发（真相源唯一）。实测官方按「≤ 设备 SM 数」
//    校验（0/1/8 收，64+ 与负数回 7 且**不破坏已有状态**）—— 上限设备相关，
//    影子复刻必漂移，转发天然一致。
// 2. SetKernelStream / GetVersion 是 **V1 旧原型**：声明只在 cublas.h（不在
//    cublas_api.h）。本文件 include <cublas.h> 引用官方声明（不手抄签名）；
//    cublas.h 与 cublas_v2.h 互斥（头文件自带 #error 守卫），且兼容宏
//    （cublasGetVersion → _v2）只存在于 cublas_v2.h → 本 TU 不 include 它，
//    宏碰撞不会发生。下方还有 #ifdef 防御闸：万一未来有头文件把兼容宏带进
//    本 TU，编译期响亮失败（SA-0077 的坑 ① 的正面处置）。
// 3. GetCudartVersion 返回 **size_t 且无参数**：OPENCUDA_FORWARD_LIBRARY 宏
//    的 __VA_ARGS__ 为空会产生尾逗号（模板文件已记载该坑）→ 显式
//    decltype 引用签名直调 ForwardCallInLibrary（与宏完全同语义：解析 →
//    归属自检 → 计数 → 透传）。转发失败时 ForwardFailure<size_t> 给 500。
// 4. Logger 回调族是**进程级全局状态**（不住 handle）：SetLoggerCallback 存
//    的函数指针、LoggerConfigure 的日志开关都是官方库全局量。实测（独立进程）：
//    回调注册后**每次 API 调用都触发**（无需 LoggerConfigure）；
//    set(NULL) 注销后再触发不崩溃；重复注销合法（rc=0）；LoggerConfigure
//    对任意 int 都回 0。转发天然保持全局状态唯一（产物与官方副本是同一
//    底层实例）；任何影子方案都要镜像一张进程级表 = 新的失同步面。
// 5. GetStatusName/String 返回 const char*（官方静态字符串表）：转发返回的
//    就是官方那份指针内容。实测未定义状态码回 "unrecognized status"
//    （非 NULL）—— 本地复刻字符串表必然漂移，转发零风险。
// 6. **不做本地参数校验**（M2 边界，与 SA-0076/0079 同口径）—— 校验顺序
//    与错误码是官方语义。
//
// ── 注释风格的一条硬约束（PM 已实测的坑）────────────────────────────────────
//
// tools/forward/gen_forwarders.py 用正则扫 src/libcudart/** 下的强定义，
// 以便跳过为这些符号生成弱符号兜底桩。该正则按「行首的完整定义形态」匹配，
// 因此**注释里独占一行的完整签名会被误判**成已实现 → 该符号不再生成兜底桩
// → 产物里缺这个符号 → 框架链接期起不来。
//
// 所以本文件**只用 // 行注释**，并且不在注释里写出完整形态的签名。

// ⚠️ include 顺序与选择（V1 声明的唯一来源是 cublas.h，SA-0082 实测）：
//   * cublas.h 自带 cublas_api.h，且与 cublas_v2.h 互斥（#error 守卫）；
//   * V1→V2 兼容宏（cublasGetVersion → cublasGetVersion_v2 等）只在
//     cublas_v2.h 里 → 本 TU 永远不 include cublas_v2.h；
//   * 下面的 #ifdef 闸是双保险：兼容宏若泄漏进本 TU（未来某个公共头改动），
//     编译期立即失败，而不是静默把定义改名成 _v2（SA-0077 坑 ①）。
#include <cublas.h>

#include <type_traits>

// 兼容宏防御闸：本 TU 里这些名字必须是**裸符号名**（未被宏改写成 _v2）。
// 命中任何一个 = cublas_v2.h 的兼容宏泄漏进来了 → 定义会被静默改名。
#ifdef cublasGetVersion
#error "cublasGetVersion 兼容宏泄漏进本 TU（cublas_v2.h 被间接 include 了）—— 停，重新检查 include 链"
#endif
#ifdef cublasCreate
#error "cublas_v2.h 兼容宏泄漏进本 TU —— 停，重新检查 include 链"
#endif
#ifdef cublasDestroy
#error "cublas_v2.h 兼容宏泄漏进本 TU —— 停，重新检查 include 链"
#endif

#include "opencuda/opencuda_forward_template.h"

// ── 签名钉死（本批三个「特别警告」符号；SA-0079 §2.3 同款设计意图）──────────
//
// 若未来官方改签名（V1 原型被移除 / GetCudartVersion 改返回类型等），
// 这些 static_assert 会响亮失败，提醒重新实测。

// V1 版本查询：**无 handle 参数**、单出参（cublas.h:91 的声明形态）。
static_assert(
    std::is_same<decltype(&::cublasGetVersion),
                 cublasStatus_t (*)(int*)>::value,
    "cublasGetVersion(V1) 签名与 13.0 头文件预期不一致 —— 重新实测再改本文件");

// V1 kernel 流：**无 handle 参数**、单 stream 入参（cublas.h:96 的声明形态）。
static_assert(
    std::is_same<decltype(&::cublasSetKernelStream),
                 cublasStatus_t (*)(cudaStream_t)>::value,
    "cublasSetKernelStream 签名与 13.0 头文件预期不一致 —— 重新实测再改本文件");

// 库级 cudart 版本查询：返回 size_t、无参数（cublas_api.h:254 的声明形态）。
static_assert(
    std::is_same<decltype(&::cublasGetCudartVersion),
                 size_t (*)(void)>::value,
    "cublasGetCudartVersion 签名与 13.0 头文件预期不一致 —— 重新实测再改本文件");

// ── SmCountTarget 对（状态住官方 handle）──────────────────────────────────────

// 设置 SM 计数目标。变更类 → 必须到达官方 handle。官方按「≤ 设备 SM 数」
// 校验（上限设备相关，实测见 SA-0082.md §3 Q1）；非法值回 7 且状态保持。
extern "C" cublasStatus_t cublasSetSmCountTarget(cublasHandle_t handle,
                                                 int smCountTarget) {
  return OPENCUDA_FORWARD_LIBRARY("cublas", cublasSetSmCountTarget, handle,
                                  smCountTarget);
}

// 读取 SM 计数目标（默认 0）。真相源在官方 handle → 转发读。
extern "C" cublasStatus_t cublasGetSmCountTarget(cublasHandle_t handle,
                                                 int* smCountTarget) {
  return OPENCUDA_FORWARD_LIBRARY("cublas", cublasGetSmCountTarget, handle,
                                  smCountTarget);
}

// ── V1 旧原型两枚（声明来自 cublas.h）────────────────────────────────────────

// V1 kernel 流设置（无 handle 的旧原型）。实测：NULL 与真实 stream 都回 0，
// 重复设置与复位 NULL 都合法（SA-0082.md §3 Q2）。设置的是 V1 API 用的
// 全局默认流 → 全局状态语义由官方持有，转发保持。
extern "C" cublasStatus_t cublasSetKernelStream(cudaStream_t stream) {
  return OPENCUDA_FORWARD_LIBRARY("cublas", cublasSetKernelStream, stream);
}

// V1 版本查询（无 handle 的旧原型，单出参）。实测值 == CUBLAS_VERSION
// （13.0 下 130101）；NULL 出参回 7（SA-0082.md §3 Q4）。
// ⚠️ 本定义的名字必须是 V1 裸名 —— 上方 #ifdef 闸 + 构建后 nm 双重验证
//    （验收 #1：产物里是 cublasGetVersion 而不是被改写成 _v2）。
extern "C" cublasStatus_t cublasGetVersion(int* version) {
  return OPENCUDA_FORWARD_LIBRARY("cublas", cublasGetVersion, version);
}

// ── 库级查询（无 handle、返回 size_t）────────────────────────────────────────

// 查询所链接 cudart 的版本（实测 13.0 下为 13000）。
// ⚠️ 不用 OPENCUDA_FORWARD_LIBRARY 宏：无参数 → __VA_ARGS__ 为空 → 尾逗号
//    编译失败（模板文件「无参变体」一节记载的同款坑）。显式 decltype
//    引用官方签名直调 ForwardCallInLibrary —— 与宏完全同语义。
extern "C" size_t cublasGetCudartVersion(void) {
  return ::opencuda::forward::ForwardCallInLibrary<
      decltype(&::cublasGetCudartVersion)>("cublas", "cublasGetCudartVersion");
}

// ── Logger 回调族（进程级全局状态）──────────────────────────────────────────

// 配置日志输出（开关 + stdout/stderr + 文件）。实测：官方对任意 int 参数
// 都回 0（SA-0082.md §3 Q6）；logIsOn=1 且给文件名时创建文件并记录**每次
// API 调用**。全局状态 → 转发保持唯一真相源。
extern "C" cublasStatus_t cublasLoggerConfigure(int logIsOn, int logToStdOut,
                                                int logToStdErr,
                                                const char* logFileName) {
  return OPENCUDA_FORWARD_LIBRARY("cublas", cublasLoggerConfigure, logIsOn,
                                  logToStdOut, logToStdErr, logFileName);
}

// 设置用户日志回调。**注册后每次 API 调用都会触发**（实测无需先
// LoggerConfigure，SA-0082.md §3 Q7）；set(NULL) 注销合法且注销后触发
// 不崩溃；重复注销 rc=0。回调指针原样透传给官方（活引用语义：指针指向的
// 代码必须保持有效 —— 与 SA-0079 Q10 的指针语义同型）。
extern "C" cublasStatus_t cublasSetLoggerCallback(
    cublasLogCallback userCallback) {
  return OPENCUDA_FORWARD_LIBRARY("cublas", cublasSetLoggerCallback,
                                  userCallback);
}

// 读取当前用户日志回调（默认 NULL）。NULL 出参回 7（实测，SA-0082.md §3 Q7）。
extern "C" cublasStatus_t cublasGetLoggerCallback(
    cublasLogCallback* userCallback) {
  return OPENCUDA_FORWARD_LIBRARY("cublas", cublasGetLoggerCallback,
                                  userCallback);
}

// ── 状态字符串表（纯查询，返回官方静态字符串）───────────────────────────────

// 状态码 → 枚举名字符串。实测未定义码回 "unrecognized status"（非 NULL，
// SA-0082.md §3 Q8）。返回官方静态字符串 → 转发即逐字节一致。
extern "C" const char* cublasGetStatusName(cublasStatus_t status) {
  return OPENCUDA_FORWARD_LIBRARY("cublas", cublasGetStatusName, status);
}

// 状态码 → 描述字符串。同上，未定义码回 "unrecognized status"。
extern "C" const char* cublasGetStatusString(cublasStatus_t status) {
  return OPENCUDA_FORWARD_LIBRARY("cublas", cublasGetStatusString, status);
}
