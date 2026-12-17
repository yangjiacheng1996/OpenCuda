// OpenCuda · 单元测试 · cuDNN RNN 家族（persistent RNN 引擎面）（SA-0150 · T-cudnn-v1-xl-rnn）
//
// 被测符号（4 个；SA-0152 更新分类）：
//   cudnnBuildRNNDynamic      = **EP → 维持 W typed 弱桩**（C2b 裁决 #3 判例）
//   cudnnRNNForward           = **SA-0151 落地本地路径（W→T，hybrid）**：
//       准入面本地实算（投影 LSTM 时序核）；余量转发。证据链
//       docs/reports/surface/SA-0151.md。
//   cudnnRNNBackwardData_v8   = **SA-0152 落地本地路径（W→T，hybrid）**：
//       准入面本地实算（反向时序核 + 私有 reserve/dump 链）；余量转发。
//       证据链 docs/reports/surface/SA-0152.md。
//   cudnnRNNBackwardWeights_v8= **SA-0152 落地本地路径（W→T，hybrid，仅 ADD）**：
//       同上（SET → 官方 3000 → 转发）。
// 仅 BuildDyn 维持 W（EP）。诚实出口不是失败（任务书 §〇）。
//
// ── 分类证据链（全文 docs/reports/surface/SA-0150.md；此处仅列本文件断言依据）──
//   * BuildRNNDynamic = EP：文档驱动面（PERSIST_DYNAMIC algo desc）本基线不可达
//     （Set→3000，本文件 W5 钉死）；职能 = NVRTC 引擎编译；STANDARD desc 上
//     Build rc=0 但 Forward 输出零变化（零功能增益）；官方日志自曝内部名。
//   * 三计算符号 = hybrid 可行未落地：官方引擎可驱动成功（INFERENCE/TRAIN rc=0；
//     BackwardData rc=0；BackwardWeights ADD rc=0 / SET 3000）；desc 全字段可读；
//     权重布局经 GetRNNWeightParams 解码（9 tile/伪层）；但需新专用时序核 +
//     投影 LSTM 公式经验推导 —— follow-up（任务书「不强撑不注水」）。
//
// ── 三层验证（与 test_cudnn_fops.cc 同构；SA-0151 更新第 1/3 层）──────────────
//   1. **产物绑定**（CudnnRnnBinding）：cudnnRNNForward = STB_GLOBAL（SA-0151
//      W→T）+ 其余 3 符号仍 STB_WEAK（EP/未落地维持 W 的诚实绑定申报）+
//      框架 16 policy 符号仍 STB_WEAK（回归守卫）+ 18 个 rnn 钩子 = STB_GLOBAL。
//      **文件级 ELF 解析**，不需 dlopen / GPU / 改名副本 → 场景 A/B 都跑。
//   2. **接线**（CudnnRnnWiring）：产物 vs 改名副本直调，在**官方行为已探针
//      钉死的优雅失败面**上 rc 完全一致（W1..W5）。⚠️ 本族失败面全优雅（err
//      矩阵：NULL handle/desc/workspace/非法枚举 → 2000，无段错误 —— 与
//      FusedOps 不同），全部可进共享套件。本组 case **不需 GPU/设备缓冲**
//      （NULL handle 先于设备解引用；desc 创建纯宿主）—— 沿 fops 判例但更轻。
//   3. **钩子语义**（CudnnRnnHooksWStubZeroAndFwdFlow；SA-0151 更新）：W 桩
//      3 符号钩子恒 0（不变量保留）；fwd 强定义准入计数开始流动（W1 NULL
//      handle → reject(null_handle)=1 + forwarded=1）。
//
// ── 场景 A/B 双验（红线 C）──────────────────────────────────────────────────────
//   场景 A（无 OPENCUDA_REAL_LIB_DIR、/opt/opencuda/cuda-real 不存在）：
//     绑定测试照跑；接线/钩子测试**优雅 SKIP**（缺改名副本）。
//   场景 B：全套跑。
//
// ── 为什么声明要「转录」而不是 include <cudnn.h> ─────────────────────────────
//
// 单测目标 opencuda_unit_tests 的 include 路径**没有** cuDNN 头目录 → 本文件按
// 官方公开头文件抄录声明（AGENTS.md §7.2「引用官方头文件只复制声明」）。
// 出处：pip nvidia-cudnn-cu13 的官方头 cudnn_adv.h（cuDNN 9.24，version=92400）。
// 数值改动 = 改变测试语义。
//
// ── 语义 grounding（SA-0150 探针钉死；全表 docs/reports/surface/SA-0150.md）──
//
//   * cudnnRNNForward 签名（头文件钉死，⚠️ 与任务书「v6 分立数组」猜测不同 ——
//     纪律②「任务书描述只是路标」）：descriptor 形态（xDesc/yDesc =
//     cudnnRNNDataDescriptor_t；hDesc/cDesc = cudnnTensorDescriptor_t），非分立数组；
//   * 优雅失败面（本文件 W1..W5 期望值来源，全部 err 矩阵探针实证 rc 稳定）：
//     W1 RNNForward NULL handle → 2000；W2 BackwardData NULL handle → 2000；
//     W3 BackwardWeights NULL handle → 2000；W4 BuildRNNDynamic NULL handle → 2000；
//     W5 SetRNNDescriptor_v8 algo=PERSIST_DYNAMIC → 3000（Build 文档驱动面不可达）。

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

#include "cublaslt/cublas_test_support.h"
#include "common/common_path.h"
#include "test_framework.h"

namespace {

using opencuda::cublas_test::QueryDynamicSymbol;
using opencuda::cublas_test::RenamedCopyPath;
using opencuda::cublas_test::SymbolBinding;

// ════════════════════════════════════════════════════════════════════════════
// 官方类型/数值转录（出处：cuDNN 官方公开头 cudnn_adv.h / cudnn_ops.h）
// ════════════════════════════════════════════════════════════════════════════
constexpr int kOcSuccess = 0;
constexpr int kOcBadParam = 2000;
constexpr int kOcNotSupported = 3000;

constexpr int kDataFloat = 0;          // CUDNN_DATA_FLOAT
constexpr int kTensorNchw = 0;         // CUDNN_TENSOR_NCHW
constexpr int kRnnAlgoStandard = 0;    // CUDNN_RNN_ALGO_STANDARD
constexpr int kRnnAlgoPersistDynamic = 2;  // CUDNN_RNN_ALGO_PERSIST_DYNAMIC
constexpr int kRnnModeLstm = 2;        // CUDNN_LSTM
constexpr int kRnnBiasDouble = 2;      // CUDNN_RNN_DOUBLE_BIAS
constexpr int kRnnDirUni = 0;          // CUDNN_UNIDIRECTIONAL
constexpr int kRnnInputLinear = 0;     // CUDNN_LINEAR_INPUT
constexpr int kMathDefault = 0;        // CUDNN_DEFAULT_MATH
constexpr int kFwdInference = 0;       // CUDNN_FWD_MODE_INFERENCE
constexpr int kRnnDataSeqMajorUnpacked = 0;  // CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED
constexpr int kWgradAdd = 0;           // CUDNN_WGRAD_MODE_ADD
constexpr uint32_t kAuxDisabled = 0;   // CUDNN_RNN_PADDED_IO_DISABLED
constexpr uint32_t kAuxEnabled = 1;    // CUDNN_RNN_PADDED_IO_ENABLED (1U << 0)

constexpr char kCudnnSoname[] = "libcudnn.so.9";

const char* kNotReadySkipReason =
    "产物或官方改名副本未就绪（补救：① 先跑 tools/forward/prepare_real_libs.py "
    "准备改名副本；② 或 export OPENCUDA_REAL_LIB_DIR=<含改名副本的目录>）";

// ════════════════════════════════════════════════════════════════════════════
// 函数指针类型（参数/返回按官方声明转录；句柄/desc 用 void* —— ABI 逐位一致）
// ════════════════════════════════════════════════════════════════════════════
using CreateHandleFn = int (*)(void**);
using DestroyHandleFn = int (*)(void*);
using CreateRnnDescFn = int (*)(void**);
using DestroyRnnDescFn = int (*)(void*);
using SetRnnDescV8Fn = int (*)(void*, int, int, int, int, int, int, int, int,
                               int, int, int, int, void*, uint32_t);
using CreateRnnDataDescFn = int (*)(void**);
using DestroyRnnDataDescFn = int (*)(void*);
using SetRnnDataDescFn = int (*)(void*, int, int, int, int, int, const int*, void*);
using CreateTdFn = int (*)(void**);
using DestroyTdFn = int (*)(void*);
using SetTd4Fn = int (*)(void*, int, int, int, int, int, int);
using RnnForwardFn = int (*)(void*, void*, int, const int*, void*, const void*,
                             void*, void*, void*, const void*, void*, void*,
                             const void*, void*, size_t, const void*, size_t,
                             void*, size_t, void*);
using RnnBackwardDataV8Fn = int (*)(void*, void*, const int*, void*, const void*,
                                    const void*, void*, void*, void*, const void*,
                                    const void*, void*, void*, const void*,
                                    const void*, void*, size_t, const void*,
                                    size_t, void*, size_t, void*);
using RnnBackwardWeightsV8Fn = int (*)(void*, void*, int, const int*, void*,
                                       const void*, void*, const void*, void*,
                                       const void*, size_t, void*, size_t, void*,
                                       size_t, void*);
using BuildRnnDynamicFn = int (*)(void*, void*, int);
using CountFn = unsigned long long (*)(void);
using RejectCountFn = unsigned long long (*)(int);
using ResetFn = void (*)(void);
using SummaryFn = const char* (*)(int);

// ════════════════════════════════════════════════════════════════════════════
// 一侧库实例（产物 W 桩侧 / 官方改名副本直调侧）—— 同侧对象同侧消费
// ════════════════════════════════════════════════════════════════════════════
struct Side {
  void* lib = nullptr;
  std::string origin;
  CreateHandleFn create = nullptr;
  DestroyHandleFn destroy = nullptr;
  CreateRnnDescFn create_rnn = nullptr;
  DestroyRnnDescFn destroy_rnn = nullptr;
  SetRnnDescV8Fn set_rnn = nullptr;
  CreateRnnDataDescFn create_rnndata = nullptr;
  DestroyRnnDataDescFn destroy_rnndata = nullptr;
  SetRnnDataDescFn set_rnndata = nullptr;
  CreateTdFn create_td = nullptr;
  DestroyTdFn destroy_td = nullptr;
  SetTd4Fn set_td4 = nullptr;
  RnnForwardFn rnn_forward = nullptr;
  RnnBackwardDataV8Fn bwd_data = nullptr;
  RnnBackwardWeightsV8Fn bwd_weights = nullptr;
  BuildRnnDynamicFn build_dyn = nullptr;
  // 钩子（仅产物侧需要；官方侧留空）
  ResetFn reset = nullptr;
  SummaryFn summary = nullptr;
  CountFn build_local = nullptr, build_forward = nullptr, build_fail = nullptr;
  RejectCountFn build_reject = nullptr;
  CountFn fwd_local = nullptr, fwd_forward = nullptr, fwd_fail = nullptr;
  RejectCountFn fwd_reject = nullptr;
  CountFn bwd_data_local = nullptr, bwd_data_forward = nullptr, bwd_data_fail = nullptr;
  RejectCountFn bwd_data_reject = nullptr;
  CountFn bwd_weights_local = nullptr, bwd_weights_forward = nullptr, bwd_weights_fail = nullptr;
  RejectCountFn bwd_weights_reject = nullptr;

  bool Ready() const {
    return lib && create_rnn && destroy_rnn && set_rnn && create_rnndata &&
           destroy_rnndata && set_rnndata && create_td && destroy_td && set_td4 &&
           rnn_forward && bwd_data && bwd_weights && build_dyn;
  }
  bool HooksReady() const {
    return reset && summary && build_local && build_forward && build_fail &&
           build_reject && fwd_local && fwd_forward && fwd_fail && fwd_reject &&
           bwd_data_local && bwd_data_forward && bwd_data_fail && bwd_data_reject &&
           bwd_weights_local && bwd_weights_forward && bwd_weights_fail && bwd_weights_reject;
  }
};

Side LoadSide(const std::string& path, const std::string& origin) {
  Side s;
  s.origin = origin;
  if (path.empty()) return s;
  s.lib = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!s.lib) return s;
#define LOAD(field, name) s.field = reinterpret_cast<decltype(s.field)>(dlsym(s.lib, name));
  LOAD(create_rnn, "cudnnCreateRNNDescriptor") LOAD(destroy_rnn, "cudnnDestroyRNNDescriptor")
  LOAD(set_rnn, "cudnnSetRNNDescriptor_v8")
  LOAD(create_rnndata, "cudnnCreateRNNDataDescriptor") LOAD(destroy_rnndata, "cudnnDestroyRNNDataDescriptor")
  LOAD(set_rnndata, "cudnnSetRNNDataDescriptor")
  LOAD(create_td, "cudnnCreateTensorDescriptor") LOAD(destroy_td, "cudnnDestroyTensorDescriptor")
  LOAD(set_td4, "cudnnSetTensor4dDescriptor")
  LOAD(rnn_forward, "cudnnRNNForward")
  LOAD(bwd_data, "cudnnRNNBackwardData_v8")
  LOAD(bwd_weights, "cudnnRNNBackwardWeights_v8")
  LOAD(build_dyn, "cudnnBuildRNNDynamic")
#undef LOAD
  return s;
}

std::string ExecutableDir() {
  char buffer[4096];
  const ssize_t n = ::readlink("/proc/self/exe", buffer, sizeof(buffer) - 1);
  if (n <= 0) return std::string();
  buffer[n] = '\0';
  std::string path(buffer);
  const size_t slash = path.find_last_of('/');
  if (slash == std::string::npos) return std::string();
  return path.substr(0, slash);
}

std::string PickCudnnProductPath() {
  const std::string dir = ExecutableDir();
  if (dir.empty()) return std::string();
  const std::string path = dir + "/libcudnn.so.9";
  if (opencuda::common::FileExists(path)) return path;
  return std::string();
}

Side LoadProduct() {
  Side s = LoadSide(PickCudnnProductPath(), "product");
  if (!s.lib) return s;
  s.reset = reinterpret_cast<ResetFn>(dlsym(s.lib, "opencuda_cudnn_rnn_admit_reset_stats"));
  s.summary = reinterpret_cast<SummaryFn>(dlsym(s.lib, "opencuda_cudnn_rnn_admit_reject_summary"));
  s.build_local = reinterpret_cast<CountFn>(dlsym(s.lib, "opencuda_cudnn_rnn_build_dyn_local_count"));
  s.build_forward = reinterpret_cast<CountFn>(dlsym(s.lib, "opencuda_cudnn_rnn_build_dyn_forward_count"));
  s.build_fail = reinterpret_cast<CountFn>(dlsym(s.lib, "opencuda_cudnn_rnn_build_dyn_fail_count"));
  s.build_reject = reinterpret_cast<RejectCountFn>(dlsym(s.lib, "opencuda_cudnn_rnn_build_dyn_admit_reject_count"));
  s.fwd_local = reinterpret_cast<CountFn>(dlsym(s.lib, "opencuda_cudnn_rnn_fwd_local_count"));
  s.fwd_forward = reinterpret_cast<CountFn>(dlsym(s.lib, "opencuda_cudnn_rnn_fwd_forward_count"));
  s.fwd_fail = reinterpret_cast<CountFn>(dlsym(s.lib, "opencuda_cudnn_rnn_fwd_fail_count"));
  s.fwd_reject = reinterpret_cast<RejectCountFn>(dlsym(s.lib, "opencuda_cudnn_rnn_fwd_admit_reject_count"));
  s.bwd_data_local = reinterpret_cast<CountFn>(dlsym(s.lib, "opencuda_cudnn_rnn_bwd_data_local_count"));
  s.bwd_data_forward = reinterpret_cast<CountFn>(dlsym(s.lib, "opencuda_cudnn_rnn_bwd_data_forward_count"));
  s.bwd_data_fail = reinterpret_cast<CountFn>(dlsym(s.lib, "opencuda_cudnn_rnn_bwd_data_fail_count"));
  s.bwd_data_reject = reinterpret_cast<RejectCountFn>(dlsym(s.lib, "opencuda_cudnn_rnn_bwd_data_admit_reject_count"));
  s.bwd_weights_local = reinterpret_cast<CountFn>(dlsym(s.lib, "opencuda_cudnn_rnn_bwd_weights_local_count"));
  s.bwd_weights_forward = reinterpret_cast<CountFn>(dlsym(s.lib, "opencuda_cudnn_rnn_bwd_weights_forward_count"));
  s.bwd_weights_fail = reinterpret_cast<CountFn>(dlsym(s.lib, "opencuda_cudnn_rnn_bwd_weights_fail_count"));
  s.bwd_weights_reject = reinterpret_cast<RejectCountFn>(dlsym(s.lib, "opencuda_cudnn_rnn_bwd_weights_admit_reject_count"));
  return s;
}

Side LoadOfficial() {
  const std::string path = RenamedCopyPath(kCudnnSoname);
  return LoadSide(path, "official(renamed copy)");
}

// ════════════════════════════════════════════════════════════════════════════
// desc 夹具（探针钉死的接受配置：LSTM proj32 uni 1L h128 i32 aux=ENABLED；
// x/y RNNData SEQ_MAJOR_UNPACKED T=4 N=2 Vx=32 Vy=32；h=[1,2,32,1] c=[1,2,128,1]）
// ⚠️ 纯宿主操作 —— 不需 GPU / 设备缓冲。
// ════════════════════════════════════════════════════════════════════════════
struct Descs {
  void* rnn = nullptr;
  void* xd = nullptr;
  void* yd = nullptr;
  void* hd = nullptr;
  void* cd = nullptr;
  int seq[2] = {4, 3};
  float padFill = 0.0f;
  void Free(Side& s) {
    if (rnn) s.destroy_rnn(rnn);
    if (xd) s.destroy_rnndata(xd);
    if (yd) s.destroy_rnndata(yd);
    if (hd) s.destroy_td(hd);
    if (cd) s.destroy_td(cd);
    rnn = xd = yd = hd = cd = nullptr;
  }
  bool Build(Side& s) {
    if (s.create_rnn(&rnn) != kOcSuccess) return false;
    if (s.set_rnn(rnn, kRnnAlgoStandard, kRnnModeLstm, kRnnBiasDouble, kRnnDirUni,
                  kRnnInputLinear, kDataFloat, kDataFloat, kMathDefault,
                  32, 128, 32, 1, nullptr, kAuxEnabled) != kOcSuccess) return false;
    if (s.create_rnndata(&xd) != kOcSuccess) return false;
    if (s.set_rnndata(xd, kDataFloat, kRnnDataSeqMajorUnpacked, 4, 2, 32, seq, &padFill) != kOcSuccess) return false;
    if (s.create_rnndata(&yd) != kOcSuccess) return false;
    if (s.set_rnndata(yd, kDataFloat, kRnnDataSeqMajorUnpacked, 4, 2, 32, seq, &padFill) != kOcSuccess) return false;
    if (s.create_td(&hd) != kOcSuccess) return false;
    if (s.set_td4(hd, kTensorNchw, kDataFloat, 1, 2, 32, 1) != kOcSuccess) return false;
    if (s.create_td(&cd) != kOcSuccess) return false;
    if (s.set_td4(cd, kTensorNchw, kDataFloat, 1, 2, 128, 1) != kOcSuccess) return false;
    return true;
  }
};

// ════════════════════════════════════════════════════════════════════════════
// 测试 1：产物绑定（ELF 解析；场景 A/B 都跑）
// ⚠️ SA-0152 更新：cudnnRNNBackwardData_v8 / cudnnRNNBackwardWeights_v8 落地
//   本地路径（W→T，hybrid）→ 仅 cudnnBuildRNNDynamic 维持 W（EP）。
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnRnnBinding, FourSymbolsWeakAndHooksGlobal) {
  const std::string path = PickCudnnProductPath();
  if (path.empty()) SKIP_TEST("产物 libcudnn.so.9 不在可执行文件目录（先构建）");
  // ① SA-0151：cudnnRNNForward = W→T；SA-0152：BwdData/BwdWeights = W→T →
  //    仅 BuildDyn 维持 W（EP 诚实绑定申报）。
  const char* weak1[] = {
      "cudnnBuildRNNDynamic",
  };
  int weak_defined = 0;
  for (const char* sym : weak1) {
    const opencuda::cublas_test::DynamicSymbolInfo info = QueryDynamicSymbol(path, sym);
    if (info.defined && info.binding == SymbolBinding::kWeak) ++weak_defined;
  }
  EXPECT_EQ(weak_defined, 1);
  const char* global3[] = {
      "cudnnRNNForward",
      "cudnnRNNBackwardData_v8",
      "cudnnRNNBackwardWeights_v8",
  };
  for (const char* sym : global3) {
    const opencuda::cublas_test::DynamicSymbolInfo info = QueryDynamicSymbol(path, sym);
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.binding == SymbolBinding::kGlobal);  // W→T（SA-0151/0152）。
  }
  // ② 框架 16 policy 符号仍 W（本批未触碰的回归守卫；SA-0137 policy 判定不变）。
  const char* weak16[] = {
      "cudnnCreateRNNDescriptor", "cudnnDestroyRNNDescriptor",
      "cudnnSetRNNDescriptor_v8", "cudnnGetRNNDescriptor_v8",
      "cudnnCreateRNNDataDescriptor", "cudnnDestroyRNNDataDescriptor",
      "cudnnSetRNNDataDescriptor", "cudnnGetRNNDataDescriptor",
      "cudnnGetRNNTempSpaceSizes", "cudnnGetRNNWeightSpaceSize",
      "cudnnGetRNNWeightParams", "cudnnGetRNNDropoutLocationsInternal",
      "cudnnRNNGetClip_v8", "cudnnRNNGetClip_v9",
      "cudnnRNNSetClip_v8", "cudnnRNNSetClip_v9",
  };
  int weak16_defined = 0;
  for (const char* sym : weak16) {
    const opencuda::cublas_test::DynamicSymbolInfo info = QueryDynamicSymbol(path, sym);
    if (info.defined && info.binding == SymbolBinding::kWeak) ++weak16_defined;
  }
  EXPECT_EQ(weak16_defined, 16);
  // ③ rnn 钩子 18 个 = STB_GLOBAL（EP/未落地不变量的观测面；恒 0 由 HooksZero 断言）。
  const char* hooks[] = {
      "opencuda_cudnn_rnn_build_dyn_local_count",
      "opencuda_cudnn_rnn_build_dyn_forward_count",
      "opencuda_cudnn_rnn_build_dyn_fail_count",
      "opencuda_cudnn_rnn_build_dyn_admit_reject_count",
      "opencuda_cudnn_rnn_fwd_local_count",
      "opencuda_cudnn_rnn_fwd_forward_count",
      "opencuda_cudnn_rnn_fwd_fail_count",
      "opencuda_cudnn_rnn_fwd_admit_reject_count",
      "opencuda_cudnn_rnn_bwd_data_local_count",
      "opencuda_cudnn_rnn_bwd_data_forward_count",
      "opencuda_cudnn_rnn_bwd_data_fail_count",
      "opencuda_cudnn_rnn_bwd_data_admit_reject_count",
      "opencuda_cudnn_rnn_bwd_weights_local_count",
      "opencuda_cudnn_rnn_bwd_weights_forward_count",
      "opencuda_cudnn_rnn_bwd_weights_fail_count",
      "opencuda_cudnn_rnn_bwd_weights_admit_reject_count",
      "opencuda_cudnn_rnn_admit_reset_stats",
      "opencuda_cudnn_rnn_admit_reject_summary",
  };
  for (const char* sym : hooks) {
    const opencuda::cublas_test::DynamicSymbolInfo info = QueryDynamicSymbol(path, sym);
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.binding == SymbolBinding::kGlobal);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 测试 2：接线（W 桩 vs 改名副本直调，优雅失败面 rc 互证；场景 B）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnRnnWiring, RcParityOnGracefulFailureSurface) {
  Side product = LoadProduct();
  Side official = LoadOfficial();
  if (!product.Ready() || !official.Ready()) SKIP_TEST(kNotReadySkipReason);

  // desc 夹具（两侧各建一套 —— 同侧对象同侧消费）。
  Descs dp, dof;
  if (!dp.Build(product)) SKIP_TEST("产物侧 desc 构建失败");
  if (!dof.Build(official)) { dp.Free(product); SKIP_TEST("官方侧 desc 构建失败"); }

  // W1：RNNForward NULL handle（有效 desc + NULL 数据 —— err0 探针钉死 → 2000）。
  const int w1p = product.rnn_forward(nullptr, dp.rnn, kFwdInference, nullptr,
      dp.xd, nullptr, dp.yd, nullptr, dp.hd, nullptr, nullptr, dp.cd, nullptr,
      nullptr, 0, nullptr, 0, nullptr, 0, nullptr);
  const int w1o = official.rnn_forward(nullptr, dof.rnn, kFwdInference, nullptr,
      dof.xd, nullptr, dof.yd, nullptr, dof.hd, nullptr, nullptr, dof.cd, nullptr,
      nullptr, 0, nullptr, 0, nullptr, 0, nullptr);
  std::printf("    W1 RNNForward NULL handle: product rc=%d official rc=%d\n", w1p, w1o);
  EXPECT_EQ(w1p, w1o);
  EXPECT_EQ(w1o, kOcBadParam);

  // W2：BackwardData_v8 NULL handle（err4 探针钉死 → 2000）。
  const int w2p = product.bwd_data(nullptr, dp.rnn, nullptr, dp.yd, nullptr, nullptr,
      dp.xd, nullptr, dp.hd, nullptr, nullptr, nullptr, dp.cd, nullptr, nullptr,
      nullptr, 0, nullptr, 0, nullptr, 0, nullptr);
  const int w2o = official.bwd_data(nullptr, dof.rnn, nullptr, dof.yd, nullptr, nullptr,
      dof.xd, nullptr, dof.hd, nullptr, nullptr, nullptr, dof.cd, nullptr, nullptr,
      nullptr, 0, nullptr, 0, nullptr, 0, nullptr);
  std::printf("    W2 BackwardData NULL handle: product rc=%d official rc=%d\n", w2p, w2o);
  EXPECT_EQ(w2p, w2o);
  EXPECT_EQ(w2o, kOcBadParam);

  // W3：BackwardWeights_v8 NULL handle（err6 探针钉死 → 2000）。
  const int w3p = product.bwd_weights(nullptr, dp.rnn, kWgradAdd, nullptr, dp.xd,
      nullptr, dp.hd, nullptr, dp.yd, nullptr, 0, nullptr, 0, nullptr, 0, nullptr);
  const int w3o = official.bwd_weights(nullptr, dof.rnn, kWgradAdd, nullptr, dof.xd,
      nullptr, dof.hd, nullptr, dof.yd, nullptr, 0, nullptr, 0, nullptr, 0, nullptr);
  std::printf("    W3 BackwardWeights NULL handle: product rc=%d official rc=%d\n", w3p, w3o);
  EXPECT_EQ(w3p, w3o);
  EXPECT_EQ(w3o, kOcBadParam);

  // W4：BuildRNNDynamic NULL handle（有效 desc；err 探针钉死 → 2000）。
  const int w4p = product.build_dyn(nullptr, dp.rnn, 2);
  const int w4o = official.build_dyn(nullptr, dof.rnn, 2);
  std::printf("    W4 BuildRNNDynamic NULL handle: product rc=%d official rc=%d\n", w4p, w4o);
  EXPECT_EQ(w4p, w4o);
  EXPECT_EQ(w4o, kOcBadParam);

  // W5：SetRNNDescriptor_v8 algo=PERSIST_DYNAMIC → 3000（Build 文档驱动面不可达；
  // builddyn 探针钉死）。policy 符号，但为 BuildRNNDynamic EP 分类的行为证据。
  void* pdp = nullptr;
  product.create_rnn(&pdp);
  const int w5p = pdp ? product.set_rnn(pdp, kRnnAlgoPersistDynamic, kRnnModeLstm,
      kRnnBiasDouble, kRnnDirUni, kRnnInputLinear, kDataFloat, kDataFloat,
      kMathDefault, 32, 128, 32, 1, nullptr, kAuxEnabled) : -1;
  if (pdp) product.destroy_rnn(pdp);
  void* pdo = nullptr;
  official.create_rnn(&pdo);
  const int w5o = pdo ? official.set_rnn(pdo, kRnnAlgoPersistDynamic, kRnnModeLstm,
      kRnnBiasDouble, kRnnDirUni, kRnnInputLinear, kDataFloat, kDataFloat,
      kMathDefault, 32, 128, 32, 1, nullptr, kAuxEnabled) : -1;
  if (pdo) official.destroy_rnn(pdo);
  std::printf("    W5 SetRNNDescriptor PERSIST_DYNAMIC: product rc=%d official rc=%d\n", w5p, w5o);
  EXPECT_EQ(w5p, w5o);
  EXPECT_EQ(w5o, kOcNotSupported);

  dp.Free(product);
  dof.Free(official);
}

// ════════════════════════════════════════════════════════════════════════════
// 测试 3（SA-0152 更新）：W 桩符号（仅 BuildDyn）钩子恒 0 + 三强定义符号准入
// 计数流动。SA-0150 原断言「全钩子恒 0」的前提是 4 符号均无强定义。
// SA-0151 落地 cudnnRNNForward；SA-0152 落地 BwdData/BwdWeights 后：
//   * BuildDyn 仍 W 桩 → 钩子恒 0（不变量保留）；
//   * 三强定义符号：W1/W2/W3（NULL handle）走准入 → reject(null_handle)=1 +
//     forwarded=1 → 官方 2000（rc 互证在测试 2）→ local=fail=0 / 摘要非空。
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnRnnHooksWStubZeroAndFwdFlow, CountersReflectLanding) {
  Side product = LoadProduct();
  Side official = LoadOfficial();
  if (!product.Ready() || !official.Ready()) SKIP_TEST(kNotReadySkipReason);
  if (!product.HooksReady()) SKIP_TEST("rnn 钩子缺失（先构建含 cudnn_rnn_stats.cc 的产物）");

  Descs dp, dof;
  if (!dp.Build(product)) SKIP_TEST("产物侧 desc 构建失败");
  if (!dof.Build(official)) { dp.Free(product); SKIP_TEST("官方侧 desc 构建失败"); }

  product.reset();
  // 跑全部接线 case（产物侧：三计算符号 = 强定义准入路径；BuildDyn = W 桩路径）。
  product.rnn_forward(nullptr, dp.rnn, kFwdInference, nullptr, dp.xd, nullptr,
      dp.yd, nullptr, dp.hd, nullptr, nullptr, dp.cd, nullptr, nullptr, 0,
      nullptr, 0, nullptr, 0, nullptr);
  product.bwd_data(nullptr, dp.rnn, nullptr, dp.yd, nullptr, nullptr, dp.xd,
      nullptr, dp.hd, nullptr, nullptr, nullptr, dp.cd, nullptr, nullptr,
      nullptr, 0, nullptr, 0, nullptr, 0, nullptr);
  product.bwd_weights(nullptr, dp.rnn, kWgradAdd, nullptr, dp.xd, nullptr, dp.hd,
      nullptr, dp.yd, nullptr, 0, nullptr, 0, nullptr, 0, nullptr);
  product.build_dyn(nullptr, dp.rnn, 2);

  // W 桩（仅 BuildDyn）不变量：不经过准入计数 → 钩子恒 0。
  EXPECT_EQ(product.build_local(), (unsigned long long)0);
  EXPECT_EQ(product.build_forward(), (unsigned long long)0);
  EXPECT_EQ(product.build_fail(), (unsigned long long)0);
  EXPECT_EQ(product.build_reject(0), (unsigned long long)0);  // kRejectEpExit = 0

  // 三强定义符号（SA-0151 fwd + SA-0152 bwd×2）：W1/W2/W3 = NULL handle →
  // 准入拒绝（kRejectNullHandle=1）→ 转发放行 → 官方 2000。
  EXPECT_EQ(product.fwd_local(), (unsigned long long)0);
  EXPECT_EQ(product.fwd_forward(), (unsigned long long)1);
  EXPECT_EQ(product.fwd_fail(), (unsigned long long)0);
  EXPECT_EQ(product.fwd_reject(0), (unsigned long long)0);
  EXPECT_EQ(product.fwd_reject(1), (unsigned long long)1);
  EXPECT_EQ(product.bwd_data_local(), (unsigned long long)0);
  EXPECT_EQ(product.bwd_data_forward(), (unsigned long long)1);
  EXPECT_EQ(product.bwd_data_fail(), (unsigned long long)0);
  EXPECT_EQ(product.bwd_data_reject(1), (unsigned long long)1);
  EXPECT_EQ(product.bwd_weights_local(), (unsigned long long)0);
  EXPECT_EQ(product.bwd_weights_forward(), (unsigned long long)1);
  EXPECT_EQ(product.bwd_weights_fail(), (unsigned long long)0);
  EXPECT_EQ(product.bwd_weights_reject(1), (unsigned long long)1);
  // 摘要：三强定义符号非空（含 forwarded=1）；仅 BuildDyn（W 桩）恒空串。
  for (int sym : {1, 2, 3}) {  // kSymFwd / kSymBwdData / kSymBwdWeights
    const char* sm = product.summary(sym);
    ASSERT_TRUE(sm != nullptr);
    EXPECT_TRUE(std::string(sm).find("forwarded=1") != std::string::npos);
  }
  {
    const char* sm = product.summary(0);  // kSymBuildDyn
    ASSERT_TRUE(sm != nullptr);
    EXPECT_TRUE(std::string(sm).empty());
  }

  dp.Free(product);
  dof.Free(official);
}

}  // namespace
