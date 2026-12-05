// OpenCuda · cuBLAS · handle 生命周期与状态族（转发实现）
//
// 任务：T-m8-cublas-state-family · SA-0076（stage-3 第一批）
//
// ── 本文件负责的符号（6 个）─────────────────────────────────────────────────
//
//   cublasSetPointerMode_v2   cublasGetPointerMode_v2
//   cublasSetStream_v2        cublasGetStream_v2
//   cublasDestroy_v2          cublasGetVersion_v2
//
// （cublasCreate_v2 在 cublas_handle_lifecycle.cc，SA-0014 的先例，不在本批。）
//
// ── 归属哪个库（转发时必须说对，否则解析不到）──────────────────────────────
//
// 官方实测（nm -D 改名副本 libcuBL.so.13）：6 个符号全部由 libcublas.so.13
// 导出 → 库标识用 "cublas"（转发层映射到官方 soname libcublas.so.13，
// 见 src/forward/forward_symbol.h 的库标识↔soname 映射表）。
// ⚠️ 不要与 libcublasLt.so.13 的 cublasLt* 混淆（那是另一个库、另一个产物）。
//
// ── 设计决策（SA-0076 实测驱动；证据全文见 docs/reports/surface/SA-0076.md）──
//
// 核心事实：状态住在**官方不透明 handle** 里。cublasHandle_t 是官方不透明
// 结构体 —— 我们看不到它的布局，也不能自己造 handle（转发出去的 GEMM 等
// 计算入口只认官方 handle）。由此推出两条结论：
//
//   1. **变更类（Set 族、Destroy）必须转发** —— 官方 handle 里的状态必须
//      同步变更，否则后续转发的 GEMM 会用到旧流/旧模式 = **静默行为分歧**
//      （AGENTS.md §6.2「错误码必须透传」的同构问题：状态也必须透传）。
//      这是正确性问题，不是实现选择。实测依据：Set→Get 往返经官方读回一致、
//      跨 handle 隔离成立（状态确实住在各自 handle 里）。
//
//   2. **读取类（Get 族、GetVersion）同样转发，不走影子登记表** —— 状态唯一
//      真相源是官方 handle。影子方案（Set 时在我们侧记一份，Get 读影子）被
//      否决，理由全部有实测支撑：
//        * 收益仅省一跳转发（dlsym 缓存 + 间接调用，纳秒级；Get 族调用频次
//          17~34 次/推理，可忽略）；
//        * 风险是实打实的失同步面：NULL 句柄官方回 NOT_INITIALIZED(1) 且
//          不写出参（影子无法在不解引用 handle 的前提下复现该校验）；
//          Destroy 后官方对已释放 handle 容忍（rc=0 + 默认值，UAF 语义）；
//          地址复用实测必然发生（create/destroy 循环 8 次全部复用同一地址），
//          影子按地址键控必须保证 Destroy 摘除 + Create 重登记零竞态；
//        * 测试/差分世界不闭合：单测与差分框架会直接 dlopen 官方改名副本
//          创建/变更 handle（现有测试即如此），影子读对「官方侧创建的 handle」
//          必然失同步；转发读在**两个世界都正确**。
//
//   3. **不做本地参数校验**（M2 边界，与 cublasCreate_v2 先例同口径）——
//      校验顺序与错误码是官方语义。实测：NULL 句柄对 Set/Get mode/stream 回
//      NOT_INITIALIZED(1)、对 GetVersion 却接受（只校验出参回 7/0）——
//      凭猜测复现必然出错，转发则天然一致。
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

#include "opencuda/opencuda_forward_template.h"

// 设置 handle 的指针模式（HOST/DEVICE）。变更类 → 必须到达官方 handle。
extern "C" cublasStatus_t cublasSetPointerMode_v2(cublasHandle_t handle,
                                                  cublasPointerMode_t mode) {
  return OPENCUDA_FORWARD_LIBRARY("cublas", cublasSetPointerMode_v2, handle, mode);
}

// 读取 handle 的指针模式。真相源在官方 handle → 转发读。
extern "C" cublasStatus_t cublasGetPointerMode_v2(cublasHandle_t handle,
                                                  cublasPointerMode_t* mode) {
  return OPENCUDA_FORWARD_LIBRARY("cublas", cublasGetPointerMode_v2, handle, mode);
}

// 设置 handle 关联的 stream。变更类 → 必须到达官方 handle。
extern "C" cublasStatus_t cublasSetStream_v2(cublasHandle_t handle,
                                             cudaStream_t streamId) {
  return OPENCUDA_FORWARD_LIBRARY("cublas", cublasSetStream_v2, handle, streamId);
}

// 读取 handle 关联的 stream。真相源在官方 handle → 转发读。
extern "C" cublasStatus_t cublasGetStream_v2(cublasHandle_t handle,
                                             cudaStream_t* streamId) {
  return OPENCUDA_FORWARD_LIBRARY("cublas", cublasGetStream_v2, handle, streamId);
}

// 销毁 handle。生命周期终点 → 转发官方（释放官方侧资源）。
// ⚠️ 非法（伪造）句柄严禁进任何测试/差分 —— 官方会段错误（§9.2.1 第 4 条）；
//    NULL 句柄官方回 NOT_INITIALIZED(1) 且不崩溃（SA-0076 实测）。
extern "C" cublasStatus_t cublasDestroy_v2(cublasHandle_t handle) {
  return OPENCUDA_FORWARD_LIBRARY("cublas", cublasDestroy_v2, handle);
}

// 读取 cuBLAS 库版本。实测：与 handle 无关的库级常量（13.0 下为 130101），
// 但官方仍校验出参（NULL 出参回 INVALID_VALUE）→ 转发以保持错误语义一致。
extern "C" cublasStatus_t cublasGetVersion_v2(cublasHandle_t handle, int* version) {
  return OPENCUDA_FORWARD_LIBRARY("cublas", cublasGetVersion_v2, handle, version);
}