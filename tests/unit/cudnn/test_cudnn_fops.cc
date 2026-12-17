// OpenCuda · 单元测试 · cuDNN FusedOps 融合算子框架族（SA-0149 · T-cudnn-v1-xl-fusedops）
//
// 被测符号（2 个；本批分类 = **双双 EP → 维持 W typed 弱桩**，C2b 裁决 #3 判例）：
//   cudnnMakeFusedOpsPlan   （plan builder —— 「Compiles the plan」= 引擎编译面）
//   cudnnFusedOpsExecute    （plan executor —— 消费不透明编译产物）
// 两者**无强定义**（生成器弱桩继续转发官方）。诚实出口不是失败（任务书 §一）。
//
// ── EP 证据链（全文 docs/reports/surface/SA-0149.md；此处仅列本文件断言依据）──
//   * plan 不透明：plan 算子图/常量绑定**无任何官方 getter**（头文件穷举：仅
//     Create/Destroy/Make/Execute 四函数触碰 cudnnFusedOpsPlan_t；nm 穷举全部
//     子库：FusedOps 导出面恰好 12 符号）→ Execute 本地实算信息论上不可得；
//   * Make 接受谓词 = 官方内部知识：op=3 拒于 !isTensor1C11（**连官方
//     cudnnDeriveBNTensorDescriptor 派生的规范 desc 都被拒**）；op=0 拒于
//     x/w/y nbDims 交叉检查（全 rank-4 显式 Nd setter 仍拒）→ 无公开锚
//     （SA-0107 §3.9/§3.10 判例）；
//   * Make/Execute 硬耦合：Execute 未 Make 先行 → 官方 1001（本文件 W3 钉死）。
//
// ── 三层验证（与 test_cudnn_stf.cc 同构）──────────────────────────────────────
//   1. **产物绑定**（CudnnFopsBinding）：2 符号 = STB_WEAK（EP 维持 W）+
//      框架 10 符号仍 STB_WEAK（本批未触碰的回归守卫）+ 10 个 fops 钩子 =
//      STB_GLOBAL。**文件级 ELF 解析**，不需 dlopen / GPU / 改名副本 → 场景 A/B 都跑。
//   2. **EP 接线**（CudnnFopsEpWiring）：W 桩 vs 改名副本直调，在**官方行为已
//      探针钉死的优雅失败面**上 rc 完全一致（W1..W5）。⚠️ 本基线（cuDNN 9.24 +
//      sm_89）legacy FusedOps 引擎面**无法 Make 成功**（op=0/3 全组合被内部谓词
//      拒；op=1/2/4/6 minimal 拒）→ 无数值可比 → 接线证明 = rc 透传互证
//      （沿 SA-0146 EP wiring 的 rc 面；段错误路径严禁进测试 —— §9.2.1 第 3 条：
//      err 矩阵钉死 Execute NULL plan 官方段错误、op=3 Make 无 desc+ph 段错误，
//      两者都不进本文件）。
//   3. **钩子恒 0**（CudnnFopsHooksZero）：接线调用后 fops 准入钩子全 0
//      （W 桩不经过准入计数 —— EP 不变量）。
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
// 出处：pip nvidia-cudnn-cu13 的官方头 cudnn_cnn.h / cudnn_ops.h / cudnn_graph.h
//（cuDNN 9.24，version=92400）。数值改动 = 改变测试语义。
//
// ── 语义 grounding（SA-0149 探针钉死；全表 docs/reports/surface/SA-0149.md）──
//
//   * Make 签名（头文件钉死，与任务书猜测不同）：
//     (handle, plan, constPack, size_t* workspaceSizeInBytes) —— ws 是**出参**；
//   * Execute 签名：(handle, plan, varPack)；
//   * 优雅失败面（本文件 W1..W5 的期望值来源，全部探针实证 rc 稳定）：
//     W1 op=0 minimal（legacy setter 全 desc + 3 placeholder + variant X/W/Y）
//        → Make 2000（nbDims 交叉谓词 —— 全 rank-4 仍拒）；
//     W2 op=3 BN_MODE + 6 placeholder（无 desc）→ Make 2000（isTensor1C11）；
//     W3 op=3 全 BuildPipe（desc+ph+variant 全有效）未 Make → Execute 1001；
//     W4 同 W3 但 Execute NULL varPack → 2000（NULL 检查先于 1001 门）；
//     W5 Make NULL constPack → 2000。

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
#include "kernels/cuda_driver_test_support.h"
#include "test_framework.h"

namespace {

using opencuda::cublas_test::QueryDynamicSymbol;
using opencuda::cublas_test::RenamedCopyPath;
using opencuda::cublas_test::SymbolBinding;

// ════════════════════════════════════════════════════════════════════════════
// 官方类型/数值转录（出处：cuDNN 官方公开头 cudnn_cnn.h / cudnn_graph.h）
// ════════════════════════════════════════════════════════════════════════════
constexpr int kOcSuccess = 0;
constexpr int kOcNotInitialized = 1001;
constexpr int kOcBadParam = 2000;

constexpr int kDataFloat = 0;       // CUDNN_DATA_FLOAT
constexpr int kTensorNchw = 0;      // CUDNN_TENSOR_NCHW
constexpr int kCrossCorrelation = 1;  // CUDNN_CROSS_CORRELATION
constexpr int kBnSpatial = 1;         // CUDNN_BATCHNORM_SPATIAL
constexpr int kPtr16B = 2;            // CUDNN_PTR_16B_ALIGNED

// cudnnFusedOps_t（7 个固定融合图案；本文件用 0 与 3）
constexpr int kOpsScaleBiasActConvBnstats = 0;
constexpr int kOpsBnFinalizeInference = 3;

// cudnnFusedOpsConstParamLabel_t（本文件用到的槽）
constexpr int kParamXdesc = 0;
constexpr int kParamXdataPh = 1;
constexpr int kParamBnMode = 2;
constexpr int kParamEqscalebiasDesc = 3;
constexpr int kParamEqscalePh = 4;
constexpr int kParamEqbiasPh = 5;
constexpr int kParamConvDesc = 7;
constexpr int kParamWdesc = 8;
constexpr int kParamWdataPh = 9;
constexpr int kParamYdesc = 12;
constexpr int kParamYdataPh = 13;
constexpr int kParamMvDesc = 19;  // BN_SCALEBIAS_MEANVAR_DESC
constexpr int kParamScalePh = 20;
constexpr int kParamBiasPh = 21;
constexpr int kParamRmeanPh = 24;
constexpr int kParamRvarPh = 25;

// cudnnFusedOpsVariantParamLabel_t（本文件用到的槽）
constexpr int kPtrXdata = 0;
constexpr int kPtrEqscale = 1;
constexpr int kPtrEqbias = 2;
constexpr int kPtrWdata = 3;
constexpr int kPtrYdata = 5;
constexpr int kPtrScale = 10;
constexpr int kPtrBias = 11;
constexpr int kPtrRmean = 14;
constexpr int kPtrRvar = 15;
constexpr int kScalarBnEpsilon = 103;

constexpr char kCudnnSoname[] = "libcudnn.so.9";

const char* kNotReadySkipReason =
    "产物或官方改名副本未就绪（补救：① 先跑 tools/forward/prepare_real_libs.py "
    "准备改名副本；② 或 export OPENCUDA_REAL_LIB_DIR=<含改名副本的目录>）";

// ════════════════════════════════════════════════════════════════════════════
// 函数指针类型（参数/返回按官方声明转录；句柄用 void* —— ABI 逐位一致）
// ════════════════════════════════════════════════════════════════════════════
using CreateHandleFn = int (*)(void**);
using DestroyHandleFn = int (*)(void*);
using CreateTdFn = int (*)(void**);
using DestroyTdFn = int (*)(void*);
using SetTd4Fn = int (*)(void*, int, int, int, int, int, int);
using CreateFdFn = int (*)(void**);
using DestroyFdFn = int (*)(void*);
using SetFd4Fn = int (*)(void*, int, int, int, int, int, int);
using CreateCdFn = int (*)(void**);
using DestroyCdFn = int (*)(void*);
using SetCd2Fn = int (*)(void*, int, int, int, int, int, int, int, int);
using CreateCpackFn = int (*)(void**, int);
using DestroyCpackFn = int (*)(void*);
using SetCattrFn = int (*)(void*, int, const void*);
using CreateVpackFn = int (*)(void**, int);
using DestroyVpackFn = int (*)(void*);
using SetVattrFn = int (*)(void*, int, void*);
using CreatePlanFn = int (*)(void**, int);
using DestroyPlanFn = int (*)(void*);
using MakePlanFn = int (*)(void*, void*, void*, size_t*);
using ExecuteFn = int (*)(void*, void*, void*);
using CountFn = unsigned long long (*)(void);
using RejectCountFn = unsigned long long (*)(int);
using ResetFn = void (*)(void);
using SummaryFn = const char* (*)(int);

// ════════════════════════════════════════════════════════════════════════════
// 一侧库实例（产物 W 桩侧 / 官方改名副本直调侧）—— 同侧对象同侧消费
// （单实例一致性；跨实例消费不在本测试的断言面内）
// ════════════════════════════════════════════════════════════════════════════
struct Side {
  void* lib = nullptr;
  std::string origin;
  CreateHandleFn create = nullptr;
  DestroyHandleFn destroy = nullptr;
  CreateTdFn create_td = nullptr;
  DestroyTdFn destroy_td = nullptr;
  SetTd4Fn set_td4 = nullptr;
  CreateFdFn create_fd = nullptr;
  DestroyFdFn destroy_fd = nullptr;
  SetFd4Fn set_fd4 = nullptr;
  CreateCdFn create_cd = nullptr;
  DestroyCdFn destroy_cd = nullptr;
  SetCd2Fn set_cd2 = nullptr;
  CreateCpackFn create_cpack = nullptr;
  DestroyCpackFn destroy_cpack = nullptr;
  SetCattrFn set_cattr = nullptr;
  CreateVpackFn create_vpack = nullptr;
  DestroyVpackFn destroy_vpack = nullptr;
  SetVattrFn set_vattr = nullptr;
  CreatePlanFn create_plan = nullptr;
  DestroyPlanFn destroy_plan = nullptr;
  MakePlanFn make_plan = nullptr;
  ExecuteFn execute = nullptr;
  // 钩子（仅产物侧需要；官方侧留空）
  ResetFn reset = nullptr;
  SummaryFn summary = nullptr;
  CountFn make_local = nullptr, make_forward = nullptr, make_fail = nullptr;
  RejectCountFn make_reject = nullptr;
  CountFn exec_local = nullptr, exec_forward = nullptr, exec_fail = nullptr;
  RejectCountFn exec_reject = nullptr;

  bool Ready() const {
    return lib && create && destroy && create_td && destroy_td && set_td4 &&
           create_fd && destroy_fd && set_fd4 && create_cd && destroy_cd &&
           set_cd2 && create_cpack && destroy_cpack && set_cattr &&
           create_vpack && destroy_vpack && set_vattr && create_plan &&
           destroy_plan && make_plan && execute;
  }
  bool HooksReady() const {
    return reset && summary && make_local && make_forward && make_fail &&
           make_reject && exec_local && exec_forward && exec_fail && exec_reject;
  }
};

Side LoadSide(const std::string& path, const std::string& origin) {
  Side s;
  s.origin = origin;
  if (path.empty()) return s;
  s.lib = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!s.lib) return s;
#define LOAD(field, name) s.field = reinterpret_cast<decltype(s.field)>(dlsym(s.lib, name));
  LOAD(create, "cudnnCreate") LOAD(destroy, "cudnnDestroy")
  LOAD(create_td, "cudnnCreateTensorDescriptor") LOAD(destroy_td, "cudnnDestroyTensorDescriptor")
  LOAD(set_td4, "cudnnSetTensor4dDescriptor")
  LOAD(create_fd, "cudnnCreateFilterDescriptor") LOAD(destroy_fd, "cudnnDestroyFilterDescriptor")
  LOAD(set_fd4, "cudnnSetFilter4dDescriptor")
  LOAD(create_cd, "cudnnCreateConvolutionDescriptor") LOAD(destroy_cd, "cudnnDestroyConvolutionDescriptor")
  LOAD(set_cd2, "cudnnSetConvolution2dDescriptor")
  LOAD(create_cpack, "cudnnCreateFusedOpsConstParamPack") LOAD(destroy_cpack, "cudnnDestroyFusedOpsConstParamPack")
  LOAD(set_cattr, "cudnnSetFusedOpsConstParamPackAttribute")
  LOAD(create_vpack, "cudnnCreateFusedOpsVariantParamPack") LOAD(destroy_vpack, "cudnnDestroyFusedOpsVariantParamPack")
  LOAD(set_vattr, "cudnnSetFusedOpsVariantParamPackAttribute")
  LOAD(create_plan, "cudnnCreateFusedOpsPlan") LOAD(destroy_plan, "cudnnDestroyFusedOpsPlan")
  LOAD(make_plan, "cudnnMakeFusedOpsPlan") LOAD(execute, "cudnnFusedOpsExecute")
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
  s.reset = reinterpret_cast<ResetFn>(dlsym(s.lib, "opencuda_cudnn_fops_admit_reset_stats"));
  s.summary = reinterpret_cast<SummaryFn>(dlsym(s.lib, "opencuda_cudnn_fops_admit_reject_summary"));
  s.make_local = reinterpret_cast<CountFn>(dlsym(s.lib, "opencuda_cudnn_fops_make_plan_local_count"));
  s.make_forward = reinterpret_cast<CountFn>(dlsym(s.lib, "opencuda_cudnn_fops_make_plan_forward_count"));
  s.make_fail = reinterpret_cast<CountFn>(dlsym(s.lib, "opencuda_cudnn_fops_make_plan_fail_count"));
  s.make_reject = reinterpret_cast<RejectCountFn>(dlsym(s.lib, "opencuda_cudnn_fops_make_plan_admit_reject_count"));
  s.exec_local = reinterpret_cast<CountFn>(dlsym(s.lib, "opencuda_cudnn_fops_exec_local_count"));
  s.exec_forward = reinterpret_cast<CountFn>(dlsym(s.lib, "opencuda_cudnn_fops_exec_forward_count"));
  s.exec_fail = reinterpret_cast<CountFn>(dlsym(s.lib, "opencuda_cudnn_fops_exec_fail_count"));
  s.exec_reject = reinterpret_cast<RejectCountFn>(dlsym(s.lib, "opencuda_cudnn_fops_exec_admit_reject_count"));
  return s;
}

Side LoadOfficial() {
  const std::string path = RenamedCopyPath(kCudnnSoname);
  return LoadSide(path, "official(renamed copy)");
}

// ── GPU 夹具（沿 test_cudnn_stf.cc）──────────────────────────────────────────
struct DeviceBuf {
  void* ptr = nullptr;
  size_t bytes = 0;
  ~DeviceBuf() {
    const auto& api = opencuda::kernel_test::GetDriver();
    if (ptr != nullptr && api.mem_free_v2 != nullptr) {
      api.mem_free_v2(static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(ptr)));
    }
  }
};

bool UploadDevice(const void* host, size_t bytes, DeviceBuf* buf, std::string* error) {
  const auto& api = opencuda::kernel_test::GetDriver();
  CUdeviceptr ptr = 0;
  if (api.mem_alloc_v2(&ptr, bytes) != CUDA_SUCCESS) { *error = "cuMemAlloc_v2 失败"; return false; }
  if (api.memcpy_htod_v2(ptr, host, bytes) != CUDA_SUCCESS) {
    *error = "cuMemcpyHtoD_v2 失败";
    api.mem_free_v2(ptr);
    return false;
  }
  buf->ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(ptr));
  buf->bytes = bytes;
  return true;
}

// ════════════════════════════════════════════════════════════════════════════
// W1..W5 case 运行器（镜像 SA-0149 探针的优雅失败面；全部探针实证 rc 稳定）
// ════════════════════════════════════════════════════════════════════════════

// W1：op=0 minimal（BN_MODE + X/W/Y/CONV desc + 3 placeholder + variant X/W/Y）
//     → Make。期望 2000（nbDims 交叉谓词 —— 全 rank-4 显式配置仍拒；探针钉死）。
int RunW1(Side& s, const DeviceBuf& X, const DeviceBuf& W, const DeviceBuf& Y) {
  void* h = nullptr;
  if (s.create(&h) != kOcSuccess) return -1001;
  void *xd = nullptr, *yd = nullptr, *fd = nullptr, *cd = nullptr;
  if (s.create_td(&xd) != kOcSuccess || s.set_td4(xd, kTensorNchw, kDataFloat, 2, 4, 5, 5) != kOcSuccess) return -1002;
  if (s.create_td(&yd) != kOcSuccess || s.set_td4(yd, kTensorNchw, kDataFloat, 2, 4, 5, 5) != kOcSuccess) return -1003;
  if (s.create_fd(&fd) != kOcSuccess || s.set_fd4(fd, kDataFloat, kTensorNchw, 4, 4, 1, 1) != kOcSuccess) return -1004;
  if (s.create_cd(&cd) != kOcSuccess ||
      s.set_cd2(cd, 0, 0, 1, 1, 1, 1, kCrossCorrelation, kDataFloat) != kOcSuccess) return -1005;
  void *cp = nullptr, *vp = nullptr, *plan = nullptr;
  if (s.create_cpack(&cp, kOpsScaleBiasActConvBnstats) != kOcSuccess) return -1006;
  if (s.create_vpack(&vp, kOpsScaleBiasActConvBnstats) != kOcSuccess) return -1007;
  if (s.create_plan(&plan, kOpsScaleBiasActConvBnstats) != kOcSuccess) return -1008;
  int bm = kBnSpatial;
  s.set_cattr(cp, kParamBnMode, &bm);
  s.set_cattr(cp, kParamXdesc, &xd);
  s.set_cattr(cp, kParamWdesc, &fd);
  s.set_cattr(cp, kParamYdesc, &yd);
  s.set_cattr(cp, kParamConvDesc, &cd);
  int ph = kPtr16B;
  s.set_cattr(cp, kParamXdataPh, &ph);
  s.set_cattr(cp, kParamWdataPh, &ph);
  s.set_cattr(cp, kParamYdataPh, &ph);
  s.set_vattr(vp, kPtrXdata, X.ptr);
  s.set_vattr(vp, kPtrWdata, W.ptr);
  s.set_vattr(vp, kPtrYdata, Y.ptr);
  size_t ws = 123456;
  const int rc = s.make_plan(h, plan, cp, &ws);
  // 清理（destroy 按值 —— 纪律⑯；plan 未 Make 直接 destroy 官方 rc=0 —— SA-0137）
  s.destroy_cpack(cp);
  s.destroy_vpack(vp);
  s.destroy_plan(plan);
  s.destroy_td(xd);
  s.destroy_td(yd);
  s.destroy_fd(fd);
  s.destroy_cd(cd);
  s.destroy(h);
  return rc;
}

// W2：op=3 BN_MODE + 6 placeholder（无 desc）→ Make。
//     期望 2000（isTensor1C11 谓词 —— 探针钉死；⚠️ 无 desc 且无 ph 会段错误，
//     此处 ph 恒设 → 优雅面）。
int RunW2(Side& s) {
  void* h = nullptr;
  if (s.create(&h) != kOcSuccess) return -1001;
  void *cp = nullptr, *plan = nullptr;
  if (s.create_cpack(&cp, kOpsBnFinalizeInference) != kOcSuccess) return -1006;
  if (s.create_plan(&plan, kOpsBnFinalizeInference) != kOcSuccess) return -1008;
  int bm = kBnSpatial;
  s.set_cattr(cp, kParamBnMode, &bm);
  int ph = kPtr16B;
  s.set_cattr(cp, kParamEqscalePh, &ph);
  s.set_cattr(cp, kParamEqbiasPh, &ph);
  s.set_cattr(cp, kParamScalePh, &ph);
  s.set_cattr(cp, kParamBiasPh, &ph);
  s.set_cattr(cp, kParamRmeanPh, &ph);
  s.set_cattr(cp, kParamRvarPh, &ph);
  size_t ws = 123456;
  const int rc = s.make_plan(h, plan, cp, &ws);
  s.destroy_cpack(cp);
  s.destroy_plan(plan);
  s.destroy(h);
  return rc;
}

// W3：op=3 全 BuildPipe（BN_MODE + 2 desc + 6 ph + variant 6 指针 + epsilon，
//     设备缓冲全有效）未 Make → Execute。期望 1001（Make/Execute 硬耦合）。
// W4：同 W3 但 Execute NULL varPack → 期望 2000（NULL 检查先于 1001 门）。
int RunW3W4(Side& s, bool nullVarPack,
            const DeviceBuf scale[6], const DeviceBuf eq[6]) {
  void* h = nullptr;
  if (s.create(&h) != kOcSuccess) return -1001;
  void *cp = nullptr, *vp = nullptr, *plan = nullptr;
  if (s.create_cpack(&cp, kOpsBnFinalizeInference) != kOcSuccess) return -1006;
  if (s.create_vpack(&vp, kOpsBnFinalizeInference) != kOcSuccess) return -1007;
  if (s.create_plan(&plan, kOpsBnFinalizeInference) != kOcSuccess) return -1008;
  void *tdEq = nullptr, *tdIn = nullptr;
  if (s.create_td(&tdEq) == kOcSuccess) s.set_td4(tdEq, kTensorNchw, kDataFloat, 1, 8, 1, 1);
  if (s.create_td(&tdIn) == kOcSuccess) s.set_td4(tdIn, kTensorNchw, kDataFloat, 1, 8, 1, 1);
  int bm = kBnSpatial;
  s.set_cattr(cp, kParamBnMode, &bm);
  if (tdEq) s.set_cattr(cp, kParamEqscalebiasDesc, &tdEq);
  if (tdIn) s.set_cattr(cp, kParamMvDesc, &tdIn);
  int ph = kPtr16B;
  s.set_cattr(cp, kParamEqscalePh, &ph);
  s.set_cattr(cp, kParamEqbiasPh, &ph);
  s.set_cattr(cp, kParamScalePh, &ph);
  s.set_cattr(cp, kParamBiasPh, &ph);
  s.set_cattr(cp, kParamRmeanPh, &ph);
  s.set_cattr(cp, kParamRvarPh, &ph);
  // variant：6 指针（scale/bias/rmean/rvar/eqs/eqb —— 顺序沿探针 BuildPipe）
  s.set_vattr(vp, kPtrScale, scale[0].ptr);
  s.set_vattr(vp, kPtrBias, scale[1].ptr);
  s.set_vattr(vp, kPtrRmean, scale[2].ptr);
  s.set_vattr(vp, kPtrRvar, scale[3].ptr);
  s.set_vattr(vp, kPtrEqscale, eq[0].ptr);
  s.set_vattr(vp, kPtrEqbias, eq[1].ptr);
  double eps = 1e-5;
  s.set_vattr(vp, kScalarBnEpsilon, &eps);
  const int rc = s.execute(h, plan, nullVarPack ? nullptr : vp);
  if (tdEq) s.destroy_td(tdEq);
  if (tdIn) s.destroy_td(tdIn);
  s.destroy_cpack(cp);
  s.destroy_vpack(vp);
  s.destroy_plan(plan);
  s.destroy(h);
  return rc;
}

// W5：Make NULL constPack → 期望 2000（验证门先于解引用；探针 err 矩阵钉死）。
int RunW5(Side& s) {
  void* h = nullptr;
  if (s.create(&h) != kOcSuccess) return -1001;
  void* plan = nullptr;
  if (s.create_plan(&plan, kOpsBnFinalizeInference) != kOcSuccess) return -1008;
  size_t ws = 123456;
  const int rc = s.make_plan(h, plan, nullptr, &ws);
  s.destroy_plan(plan);
  s.destroy(h);
  return rc;
}

// ════════════════════════════════════════════════════════════════════════════
// 测试 1：产物绑定（ELF 解析；场景 A/B 都跑）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnFopsBinding, MakeExecWeakAndHooksGlobal) {
  const std::string path = PickCudnnProductPath();
  if (path.empty()) SKIP_TEST("产物 libcudnn.so.9 不在可执行文件目录（先构建）");
  // ① 本批 2 符号 = EP 维持 W（STB_WEAK —— W→T 未发生的诚实绑定申报）。
  const char* weak2[] = {
      "cudnnMakeFusedOpsPlan",
      "cudnnFusedOpsExecute",
  };
  int weak_defined = 0;
  for (const char* sym : weak2) {
    const opencuda::cublas_test::DynamicSymbolInfo info = QueryDynamicSymbol(path, sym);
    if (info.defined && info.binding == SymbolBinding::kWeak) ++weak_defined;
  }
  EXPECT_EQ(weak_defined, 2);
  // ② 框架 10 符号仍 W（本批未触碰的回归守卫；SA-0137 policy 判定不变）。
  const char* weak10[] = {
      "cudnnCreateFusedOpsConstParamPack", "cudnnDestroyFusedOpsConstParamPack",
      "cudnnSetFusedOpsConstParamPackAttribute", "cudnnGetFusedOpsConstParamPackAttribute",
      "cudnnCreateFusedOpsVariantParamPack", "cudnnDestroyFusedOpsVariantParamPack",
      "cudnnSetFusedOpsVariantParamPackAttribute", "cudnnGetFusedOpsVariantParamPackAttribute",
      "cudnnCreateFusedOpsPlan", "cudnnDestroyFusedOpsPlan",
  };
  int weak10_defined = 0;
  for (const char* sym : weak10) {
    const opencuda::cublas_test::DynamicSymbolInfo info = QueryDynamicSymbol(path, sym);
    if (info.defined && info.binding == SymbolBinding::kWeak) ++weak10_defined;
  }
  EXPECT_EQ(weak10_defined, 10);
  // ③ fops 钩子 10 个 = STB_GLOBAL（EP 不变量的观测面；恒 0 由 HooksZero 断言）。
  const char* hooks[] = {
      "opencuda_cudnn_fops_make_plan_local_count",
      "opencuda_cudnn_fops_make_plan_forward_count",
      "opencuda_cudnn_fops_make_plan_fail_count",
      "opencuda_cudnn_fops_make_plan_admit_reject_count",
      "opencuda_cudnn_fops_exec_local_count",
      "opencuda_cudnn_fops_exec_forward_count",
      "opencuda_cudnn_fops_exec_fail_count",
      "opencuda_cudnn_fops_exec_admit_reject_count",
      "opencuda_cudnn_fops_admit_reset_stats",
      "opencuda_cudnn_fops_admit_reject_summary",
  };
  for (const char* sym : hooks) {
    const opencuda::cublas_test::DynamicSymbolInfo info = QueryDynamicSymbol(path, sym);
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.binding == SymbolBinding::kGlobal);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 测试 2：EP 接线（W 桩 vs 改名副本直调，优雅失败面 rc 互证；场景 B）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnFopsEpWiring, RcParityOnGracefulFailureSurface) {
  Side product = LoadProduct();
  Side official = LoadOfficial();
  if (!product.Ready() || !official.Ready()) SKIP_TEST(kNotReadySkipReason);
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");

  // 设备缓冲（W1 的 X/W/Y + W3/W4 的 6 槽；全部有效 —— 纪律⑪/⑮）。
  std::vector<float> xf(200, 0.25f), wf(16, 0.5f), yf(200, -1234.5f);
  std::vector<float> bn6[2];
  for (auto& v : bn6) v.assign(8, 1.0f);
  DeviceBuf X, W, Y;
  DeviceBuf scaleBuf[6], eqBuf[6];  // scale[0..3]=scale/bias/rmean/rvar, eq[0..1]=eqs/eqb
  std::string err;
  ASSERT_TRUE(UploadDevice(xf.data(), xf.size() * 4, &X, &err));
  ASSERT_TRUE(UploadDevice(wf.data(), wf.size() * 4, &W, &err));
  ASSERT_TRUE(UploadDevice(yf.data(), yf.size() * 4, &Y, &err));
  for (int i = 0; i < 4; ++i) ASSERT_TRUE(UploadDevice(bn6[0].data(), bn6[0].size() * 4, &scaleBuf[i], &err));
  for (int i = 0; i < 2; ++i) ASSERT_TRUE(UploadDevice(bn6[1].data(), bn6[1].size() * 4, &eqBuf[i], &err));

  // 五个 case 全部在产物侧（W 桩路径）与官方侧（改名副本直调）各跑一次，
  // rc 互证 + 期望值钉死（期望值来源 = SA-0149 探针实证的优雅失败面）。
  const int w1p = RunW1(product, X, W, Y);
  const int w1o = RunW1(official, X, W, Y);
  std::printf("    W1 op=0 minimal Make: product rc=%d official rc=%d\n", w1p, w1o);
  EXPECT_EQ(w1p, w1o);
  EXPECT_EQ(w1o, kOcBadParam);

  const int w2p = RunW2(product);
  const int w2o = RunW2(official);
  std::printf("    W2 op=3 ph-only Make: product rc=%d official rc=%d\n", w2p, w2o);
  EXPECT_EQ(w2p, w2o);
  EXPECT_EQ(w2o, kOcBadParam);

  const int w3p = RunW3W4(product, false, scaleBuf, eqBuf);
  const int w3o = RunW3W4(official, false, scaleBuf, eqBuf);
  std::printf("    W3 Execute-without-Make: product rc=%d official rc=%d\n", w3p, w3o);
  EXPECT_EQ(w3p, w3o);
  EXPECT_EQ(w3o, kOcNotInitialized);

  const int w4p = RunW3W4(product, true, scaleBuf, eqBuf);
  const int w4o = RunW3W4(official, true, scaleBuf, eqBuf);
  std::printf("    W4 Execute NULL varPack: product rc=%d official rc=%d\n", w4p, w4o);
  EXPECT_EQ(w4p, w4o);
  EXPECT_EQ(w4o, kOcBadParam);

  const int w5p = RunW5(product);
  const int w5o = RunW5(official);
  std::printf("    W5 Make NULL constPack: product rc=%d official rc=%d\n", w5p, w5o);
  EXPECT_EQ(w5p, w5o);
  EXPECT_EQ(w5o, kOcBadParam);
}

// ════════════════════════════════════════════════════════════════════════════
// 测试 3：钩子恒 0（EP 不变量：W 桩不经过准入计数；场景 B）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnFopsHooksZero, AdmitCountersStayZero) {
  Side product = LoadProduct();
  Side official = LoadOfficial();
  if (!product.Ready() || !official.Ready()) SKIP_TEST(kNotReadySkipReason);
  if (!product.HooksReady()) SKIP_TEST("fops 钩子缺失（先构建含 cudnn_fops_stats.cc 的产物）");
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");

  std::vector<float> xf(200, 0.25f), wf(16, 0.5f), yf(200, -1234.5f), bnf(8, 1.0f);
  DeviceBuf X, W, Y, b[6];
  std::string err;
  ASSERT_TRUE(UploadDevice(xf.data(), xf.size() * 4, &X, &err));
  ASSERT_TRUE(UploadDevice(wf.data(), wf.size() * 4, &W, &err));
  ASSERT_TRUE(UploadDevice(yf.data(), yf.size() * 4, &Y, &err));
  for (int i = 0; i < 6; ++i) ASSERT_TRUE(UploadDevice(bnf.data(), bnf.size() * 4, &b[i], &err));

  product.reset();
  // 跑全部 5 个接线 case（产物侧 = W 桩路径）。
  RunW1(product, X, W, Y);
  RunW2(product);
  RunW3W4(product, false, b, b + 4);
  RunW3W4(product, true, b, b + 4);
  RunW5(product);

  // EP 不变量：W 桩不经过准入计数 → 全钩子恒 0。
  EXPECT_EQ(product.make_local(), (unsigned long long)0);
  EXPECT_EQ(product.make_forward(), (unsigned long long)0);
  EXPECT_EQ(product.make_fail(), (unsigned long long)0);
  EXPECT_EQ(product.exec_local(), (unsigned long long)0);
  EXPECT_EQ(product.exec_forward(), (unsigned long long)0);
  EXPECT_EQ(product.exec_fail(), (unsigned long long)0);
  EXPECT_EQ(product.make_reject(0), (unsigned long long)0);  // kRejectEpExit = 0
  EXPECT_EQ(product.exec_reject(0), (unsigned long long)0);
  // 摘要钩子可调用（EP 族 Note* 永不调用 → 摘要恒空串 —— 诚实形态，非缺陷）。
  const char* sm = product.summary(0);
  ASSERT_TRUE(sm != nullptr);
  EXPECT_TRUE(std::string(sm).empty());
}

}  // namespace
