// OpenCuda · cuDNN · legacy（非 backend）张量描述符三件套 + SetStream 的「纯转发强壳」
//
// 任务：T-m8-cudnn-observed-w2t · SA-0090（stage-3：cudnn observed 面 W→T）
//
// ── 本文件负责的符号（4 个，全部是实测调用图 observed 的转发桩）──────────────
//
//   cudnnCreateTensorDescriptor      observed 108 次/稳态画像
//   cudnnDestroyTensorDescriptor     observed 108 次
//   cudnnSetTensorNdDescriptor       observed 108 次
//   cudnnSetStream                   observed 107 次
//
// 这 4 个是 classic（v8 时代遗留）API：张量描述符与句柄流绑定。PyTorch 的
// ResNet-50 路径实测在用（coverage.csv observed），TF 的 ResNet-50 也在用
// （cudnnBatchNormalizationForwardInference 一类 legacy 入口的前置）。
//
// ── 为什么是「纯转发强壳」（设计决策；实测依据见交付说明）────────────────────
//
//   1. 张量描述符三件套 —— 状态（dtype/dims/strides）住在**官方不透明对象**
//      里（cudnnTensorDescriptor_t = struct cudnnTensorStruct*，布局不可见）。
//      SA-0090 实测：官方 Set 之后经官方 Get 读回一致、跨描述符隔离成立
//      → 状态确实各自住在官方对象内，Set 必须到达官方才生效（SA-0076 §2.2
//      对 cublas handle 的同款论证，这里换成 cudnn 的实测）。
//      Create/Destroy 是对象生命周期 → 同样必须到达官方（对象归官方分配/释放）。
//   2. cudnnSetStream —— 流绑定住在**官方不透明 handle** 里。两个具体的
//      「必须到达官方」的理由：
//        a) S 线：cudnn_conv_stream.h 的三态判据靠官方 cudnnGetStream 读
//           handle 的流（S2 自算 conv 用它决定「用哪条流/要不要同步」）——
//           若框架设流的路径不到达官方 handle，S2 会读错流（竞态/错序）；
//        b) 官方兜底：识别不出的图仍转发官方 cudnnBackendExecute，官方在
//           handle 的流上排队 —— 流绑定不同步 = 静默行为分歧。
//      实测：Set 之后官方 GetStream 读回一致、Set(NULL)=默认流语义（rc=0）、
//      跨 handle 隔离成立、NULL handle 回 2000。
//
// ── 不做本地参数校验（SA-0076 §2.3 同口径，本批有实测加持）──────────────────
//
// 官方错误语义**逐符号分歧**（SA-0090 实测表，docs/reports/surface/SA-0090.md）：
//   * cudnnCreateTensorDescriptor(NULL 出参)      → 2000（BAD_PARAM）；
//     ⚠️ 对照：backend 的 cudnnBackendCreateDescriptor(NULL 出参) 是**段错误**
//     —— 同族不同命，凭「家族惯例」猜必然猜错；
//   * cudnnDestroyTensorDescriptor(NULL)          → 0（SUCCESS，容忍）；
//   * cudnnSetTensorNdDescriptor(NULL 描述符)     → 2000；nbDims=0 → 2000；
//   * cudnnSetStream(NULL handle, stream)         → 2000；
//   * cudnnSetStream(handle, NULL)                → 0（NULL = legacy 默认流，合法）。
// 转发则天然一致。
//
// ── 注释与签名的写法（PM 已实测的坑，别改）─────────────────────────────────
//
// tools/forward/gen_forwarders.py 的 discover_implemented() 用正则扫
// src/libcudart/** 下的强定义，据此跳过为这些符号生成弱桩：
//   * 真正的定义**必须能被「行首完整定义形态」的正则认出**（定义写在一行里）；
//   * 块注释里独占一行的完整签名会被误判 → 本文件只用 // 行注释，
//     且不在注释里写出完整形态的签名。

#include <cudnn.h>

#include "opencuda/opencuda_forward_template.h"

// 创建一个张量描述符（对象归官方所有）。
// ⚠️ NULL 出参官方回 2000 不崩溃（实测）—— 但**不要**据此推断 backend 同名
//    形态也安全（那条路径官方段错误，见 cudnn_backend_desc_ops.cc）。
extern "C" cudnnStatus_t cudnnCreateTensorDescriptor(cudnnTensorDescriptor_t *tensorDesc) {
  return OPENCUDA_FORWARD_LIBRARY("cudnn", cudnnCreateTensorDescriptor, tensorDesc);
}

// 销毁张量描述符。NULL 官方容忍（回 0，实测）；伪造句柄严禁进任何测试/差分
// （官方会解引用后段错误，§9.2.1 第 4 条）。
extern "C" cudnnStatus_t cudnnDestroyTensorDescriptor(cudnnTensorDescriptor_t tensorDesc) {
  return OPENCUDA_FORWARD_LIBRARY("cudnn", cudnnDestroyTensorDescriptor, tensorDesc);
}

// 设置张量描述符的格式/类型/维度/步长。状态住在官方对象 → 必须到达官方。
extern "C" cudnnStatus_t cudnnSetTensorNdDescriptor(cudnnTensorDescriptor_t tensorDesc, cudnnDataType_t dataType, int nbDims, const int dimA[], const int strideA[]) {
  return OPENCUDA_FORWARD_LIBRARY("cudnn", cudnnSetTensorNdDescriptor, tensorDesc, dataType, nbDims, dimA, strideA);
}

// 把 handle 关联到 CUDA 流。流绑定住在官方 handle → 必须到达官方
// （S 线的 cudnnGetStream 三态判据与官方兜底 Execute 都读它）。
// NULL 流 = legacy 默认流，官方接受（rc=0，实测）。
extern "C" cudnnStatus_t cudnnSetStream(cudnnHandle_t handle, cudaStream_t streamId) {
  return OPENCUDA_FORWARD_LIBRARY("cudnn", cudnnSetStream, handle, streamId);
}
