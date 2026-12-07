// OpenCuda · cuDNN · backend 描述符三件套的「纯转发强壳」
//
// 任务：T-m8-cudnn-observed-w2t · SA-0090（stage-3：cudnn observed 面 W→T）
//
// ── 本文件负责的符号（3 个，全部是实测调用图 observed 的转发桩）──────────────
//
//   cudnnBackendCreateDescriptor   observed 1478 次/稳态画像
//   cudnnBackendGetAttribute       observed  452 次
//   cudnnBackendFinalize           observed  302 次
//
// （backend 六件套的另外三个已有归属：Execute = SA-0029 自研 conv（T）；
//   SetAttribute / DestroyDescriptor = SA-0028 的只读记录壳（T）。）
//
// ── 为什么是「纯转发强壳」（设计决策；实测依据见交付说明）────────────────────
//
// ADR-005 的边界法：描述符层全部转发官方，只在 Execute 截胡。本批把
// Create/Get/Finalize 从「自动生成的弱桩」升级为「我们拥有的强定义」，
// 行为与弱桩**逐字节等价**（参数/返回值/出参原样透传），差别只在：
//   * 绑定形态 W → T（框架的版本化引用 cudnnBackend*Description@libcudnn.so.9
//     落到我们的产物上，归属可查、有单测、登记在 full_surface.csv）；
//   * 描述符生命周期自主权进入我们的实现文件（PM 的承诺 §七）。
//
// 三个符号各自「为什么不能本地做」：
//
//   1. CreateDescriptor —— 句柄是**官方不透明结构体**（ADR-005 §1：我们若
//      自建对象，官方 Finalize/Execute 会去解引用它 → 崩）。对象必须始终是
//      官方的 → 创建必须到达官方。
//   2. GetAttribute —— 唯一真相源是官方对象。S1.5 的旁路表（VARIANT_PACK
//      1000/1001/1003）**只读记录、只供 S2 观测**，表里没记的属性若由我们
//      作答 = 错答（任务书 SA-0090 §二 的特别警告）；且框架实际要读的
//      engine/info 层属性大半**无公开规范**（ADR-005 §2 实测：10 个只读
//      属性无文档）→ 本地作答 = 伪造 cuDNN 语义。转发官方是唯一正确解。
//      ⚠️ 与 S 线的关系：cudnn_backend_execute.cc 的 ResolveGetAttribute
//      走转发层解析到**改名副本**（归属自检防解析到我们自己）→ 本强壳
//      不影响 S1 的 plan JSON 读取路径，无自递归。
//   3. Finalize —— engine 配置与 plan JSON 都生成在**官方对象内部**，
//      S1/S2 靠官方 getter 读它 → finalize 必须到达官方，否则重建器
//      读到的是空壳。
//
// ── 不做本地参数校验（SA-0076 §2.3 同口径，本批有实测加持）──────────────────
//
// 校验顺序与错误码是官方语义，且**逐符号分歧**（SA-0090 实测表，
// docs/reports/surface/SA-0090.md §3）：
//   * cudnnBackendCreateDescriptor(type, NULL)  → 官方**段错误**（不进测试）；
//   * cudnnBackendCreateDescriptor(非法 type)   → 4003（不是直觉的 3000）；
//   * cudnnBackendFinalize(NULL)                → 2002；
//   * cudnnBackendGetAttribute(NULL, ...)       → 2000 且**不写出参**；
//   * cudnnBackendGetAttribute(未 finalize)     → 1001 且**不写出参**。
// 凭猜测复现任何一条都会出错；转发则天然一致（框架按具体状态码分支恢复
// 路径，AGENTS.md §6.2「错误码必须透传」的同构要求）。
//
// ── 注释与签名的写法（PM 已实测的坑，别改）─────────────────────────────────
//
// tools/forward/gen_forwarders.py 的 discover_implemented() 用正则扫
// src/libcudart/** 下的强定义，据此跳过为这些符号生成弱桩：
//   * 真正的定义**必须能被「行首完整定义形态」的正则认出**（本文件与
//     cudnn_backend_set_attribute.cc 同款：定义写在一行里）；
//   * 块注释里独占一行的完整签名会被误判 → 本文件只用 // 行注释，
//     且不在注释里写出完整形态的签名。

#include <cudnn.h>

#include "opencuda/opencuda_forward_template.h"

// 按类型分配一个 backend 描述符（对象归官方所有）。
// ⚠️ 出参为 NULL 时官方会段错误（SA-0090 实测）—— 该路径严禁进任何
//    测试/差分（§9.2.1 第 3 条）；我们只转发，不替官方挡。
extern "C" cudnnStatus_t cudnnBackendCreateDescriptor(cudnnBackendDescriptorType_t descriptorType, cudnnBackendDescriptor_t *descriptor) {
  return OPENCUDA_FORWARD_LIBRARY("cudnn", cudnnBackendCreateDescriptor, descriptorType, descriptor);
}

// 读一个（已 finalize 的）描述符属性。真相源在官方对象 → 纯转发。
// ⚠️ S1.5 旁路表不得用来回答本符号（只读观测，见文件头第 2 条）。
extern "C" cudnnStatus_t cudnnBackendGetAttribute(cudnnBackendDescriptor_t const descriptor, cudnnBackendAttributeName_t attributeName, cudnnBackendAttributeType_t attributeType, int64_t requestedElementCount, int64_t *elementCount, void *arrayOfElements) {
  return OPENCUDA_FORWARD_LIBRARY("cudnn", cudnnBackendGetAttribute, descriptor, attributeName, attributeType, requestedElementCount, elementCount, arrayOfElements);
}

// 校验并 finalize 一个描述符（finalize 后属性只读）。engine 配置生成在
// 官方对象内部 → 必须到达官方（S1/S2 的重建器依赖官方 getter 能读到）。
extern "C" cudnnStatus_t cudnnBackendFinalize(cudnnBackendDescriptor_t descriptor) {
  return OPENCUDA_FORWARD_LIBRARY("cudnn", cudnnBackendFinalize, descriptor);
}
