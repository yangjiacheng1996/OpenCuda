// OpenCuda · libcudart · graph · 「图族 A3b：kernel 节点家族」（7 个符号）
//
// 任务：T-m7-graph-a3b-kernel-nodes · SA-0064 · 阶段 2 批次 **图族 A3b**
//
// ── 本文件负责的 7 个符号 ─────────────────────────────────────────────────────
//
//   cudaGraphAddKernelNode             cudaGraphKernelNodeGetParams
//   cudaGraphKernelNodeSetParams       cudaGraphExecKernelNodeSetParams
//   cudaGraphKernelNodeGetAttribute    cudaGraphKernelNodeSetAttribute
//   cudaGraphKernelNodeCopyAttributes
//
// 官方声明见 CUDA 13.0 的 `cuda_runtime_api.h`（只抄声明，不抄实现）。
// 7 个原型**不在本文件复写**（避免 gen_forwarders.py 行扫描误判 —— 见
// graph_a3b.h 的说明）。
//
// ════════════════════════════════════════════════════════════════════════════
// 一、路由表：7 个符号各走哪条路（依据 = cuda.h:160-163 的重命名表 +
//     libcuda.so.1 实测导出表 + SA-0064.md 探针实测，三方核对）
// ════════════════════════════════════════════════════════════════════════════
//
// A · 4 个带 params 的 → **驱动直通 + 56B↔72B 结构体转换**：
//   cudaGraphAddKernelNode           → cuGraphAddKernelNode_v2
//   cudaGraphKernelNodeGetParams     → cuGraphKernelNodeGetParams_v2
//   cudaGraphKernelNodeSetParams     → cuGraphKernelNodeSetParams_v2
//   cudaGraphExecKernelNodeSetParams → cuGraphExecKernelNodeSetParams_v2
//   ⚠ cuda.h:160-163 把 4 个基名重命名到 _v2（基名是旧 v1 56B 形态）；
//     导出表里基名与 _v2 并存，**必须取 _v2**（取错 = 静默 ABI 错配：
//     v1 没有 kern/ctx，驱动按 56B 读 72B 结构体）。
//   ⚠ **func 校验守卫**（官方实测顺序，SA-0064.md §四.1）：
//       params == NULL           → 1  （先于 func 检查 —— params NULL 时
//                                       根本读不到 func）
//       params->func == NULL     → 98 （cudaErrorInvalidDeviceFunction；
//                                        **驱动没有 98 这个码** → 驱动直通
//                                        回 400/1，与官方不一致 → 必须在
//                                        调驱动前自校验）
//     func 非 NULL 但非法 → 官方段错误（内部 cuKernelGetFunction 路径）或 400
//     → 「伪造句柄」类（§9.2.1 第 4 条），不进单测/差分。
//
// B · 3 个 attribute 的 → **纯驱动直通**（驱动侧无 _v2，导出表实测）：
//   cudaGraphKernelNodeGetAttribute   → cuGraphKernelNodeGetAttribute
//   cudaGraphKernelNodeSetAttribute   → cuGraphKernelNodeSetAttribute
//   cudaGraphKernelNodeCopyAttributes → cuGraphKernelNodeCopyAttributes
//   attr 枚举逐值相同（0..14、16；static_assert 钉死）→ static_cast 直传；
//   值联合体两侧同为 64B 同布局 → 指针 reinterpret_cast 直传；
//   错误路径官方全部回 1，与驱动逐项一致 → 纯直通天然同码。
//
// ════════════════════════════════════════════════════════════════════════════
// 二、结构体与枚举的 ABI 钉死（本批的核心：**56B vs 72B 版本陷阱**）
// ════════════════════════════════════════════════════════════════════════════
//
// runtime cudaKernelNodeParams（driver_types.h:3280，**56B**）的 6 个具名段
// 与驱动 CUDA_KERNEL_NODE_PARAMS_v2（cuda.h:1776，**72B**）的**前 10 个字段**
// 逐一同偏移（dim3 的 x/y/z 对应 gridDimX/Y/Z 与 blockDimX/Y/Z）；驱动尾部
// 多出 kern@56 / ctx@64 两个 runtime **没有**的字段 → 不能指针直传，必须
// 逐字段转换（opencuda_cudart_graph_a3b_params_to/from_driver，定义在下方）。
// 版本比对结论（SA-0064.md §二）：v1=56B（= runtime 布局）；v2=v3=72B
// （v3 与 v2 逐字段同布局，仅标签不同）；CUDA_KERNEL_NODE_PARAMS 即 v2。
//
// attribute：cudaLaunchAttributeID ↔ CU_LAUNCH_ATTRIBUTE_* 逐值相同；
// cudaLaunchAttributeValue ↔ CUlaunchAttributeValue 同 64B（pad 打底）。
//
// ════════════════════════════════════════════════════════════════════════════
// 三、驱动 API 全部 dlsym（硬约束，与 graph_lifecycle.cc 相同）
// ════════════════════════════════════════════════════════════════════════════
//
// 构建期**绝不**引用 cuGraph* —— 那会给产物新增 `NEEDED libcuda.so.1` →
// 违反 ADR-002。运行时 dlopen("libcuda.so.1") + dlsym，进程内只解析一次。
// **每个驱动入口单独判空**（猜名字会静默拿到 nullptr —— stage2-batches.md
// §3 第 23 条坑）。
//
// ════════════════════════════════════════════════════════════════════════════
// 四、官方行为实测（2026-12-05 · CUDA 13.0 · RTX 4070 Laptop sm_89）
// ════════════════════════════════════════════════════════════════════════════
//
// 完整实测表（错误路径矩阵、校验顺序、段错误证据、PTX 夹具、官方 func
// 内部转换的证据）见 docs/reports/surface/SA-0064.md。本文件除「驱动未初始化
// → 3」与「params/func 两个守卫」外不做任何入参改写 → 其余返回码与校验
// 顺序天然跟随驱动。

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <dlfcn.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <type_traits>

#include "common/driver_init.h"
#include "common/last_error.h"
#include "libcudart/graph/graph_a3b.h"
#include "opencuda/opencuda_forward_template.h"

namespace {

// ── 驱动 API 的函数指针类型（自己写，不依赖 cuda.h 的宏）──────────────────
//
// ⚠ cuda.h 里 cuGraph* 一批入口会被版本重命名宏改写（cuda.h:160-163）。
//    我们**自己写类型 + 用字符串 dlsym**，就完全不受那些宏影响。
using DriverGraphAddKernelNodeV2Fn =
    CUresult (*)(CUgraphNode*, CUgraph, const CUgraphNode*, size_t, CUDA_KERNEL_NODE_PARAMS_v2*);
using DriverGraphKernelNodeGetParamsV2Fn = CUresult (*)(CUgraphNode, CUDA_KERNEL_NODE_PARAMS_v2*);
using DriverGraphKernelNodeSetParamsV2Fn =
    CUresult (*)(CUgraphNode, const CUDA_KERNEL_NODE_PARAMS_v2*);
using DriverGraphExecKernelNodeSetParamsV2Fn =
    CUresult (*)(CUgraphExec, CUgraphNode, const CUDA_KERNEL_NODE_PARAMS_v2*);
using DriverGraphKernelNodeGetAttributeFn =
    CUresult (*)(CUgraphNode, CUkernelNodeAttrID, CUkernelNodeAttrValue*);
using DriverGraphKernelNodeSetAttributeFn =
    CUresult (*)(CUgraphNode, CUkernelNodeAttrID, const CUkernelNodeAttrValue*);
using DriverGraphKernelNodeCopyAttributesFn = CUresult (*)(CUgraphNode, CUgraphNode);

// 驱动 API 的入口集合（全部 dlsym，构建期不链接）。
struct DriverGraphA3bApi {
  DriverGraphAddKernelNodeV2Fn graph_add_kernel_node = nullptr;
  DriverGraphKernelNodeGetParamsV2Fn graph_kernel_node_get_params = nullptr;
  DriverGraphKernelNodeSetParamsV2Fn graph_kernel_node_set_params = nullptr;
  DriverGraphExecKernelNodeSetParamsV2Fn graph_exec_kernel_node_set_params = nullptr;
  DriverGraphKernelNodeGetAttributeFn graph_kernel_node_get_attribute = nullptr;
  DriverGraphKernelNodeSetAttributeFn graph_kernel_node_set_attribute = nullptr;
  DriverGraphKernelNodeCopyAttributesFn graph_kernel_node_copy_attributes = nullptr;
  bool ok = false;
};

// dlopen libcuda.so.1（进程内只做一次）。库名不是绝对路径（AGENTS.md §8.2；
// 与 graph_lifecycle.cc 的 DriverHandle 同一做法与理由）。
void* DriverHandle() {
  static void* handle = nullptr;
  static bool tried = false;
  if (!tried) {
    tried = true;
    handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
  }
  return handle;
}

// 取驱动 API（进程内只解析一次）。
//
// ⚠ **版本后缀必须取对**（cuda.h:160-163 重命名表 + libcuda.so.1 导出表双重
//   核对；stage2-batches.md §3 第 1 条坑）：4 个 params 系入口的基名是旧
//   v1 56B 形态，当前形态是 _v2（72B）；3 个 attribute 系入口**无 _v2**
//   （导出表实测基名即当前形态）。
const DriverGraphA3bApi& GetDriverApi() {
  static DriverGraphA3bApi api;
  static std::once_flag once;
  std::call_once(once, []() {
    void* handle = DriverHandle();
    if (handle == nullptr) {
      return;
    }
    api.graph_add_kernel_node = reinterpret_cast<DriverGraphAddKernelNodeV2Fn>(
        dlsym(handle, "cuGraphAddKernelNode_v2"));
    api.graph_kernel_node_get_params = reinterpret_cast<DriverGraphKernelNodeGetParamsV2Fn>(
        dlsym(handle, "cuGraphKernelNodeGetParams_v2"));
    api.graph_kernel_node_set_params = reinterpret_cast<DriverGraphKernelNodeSetParamsV2Fn>(
        dlsym(handle, "cuGraphKernelNodeSetParams_v2"));
    api.graph_exec_kernel_node_set_params =
        reinterpret_cast<DriverGraphExecKernelNodeSetParamsV2Fn>(
            dlsym(handle, "cuGraphExecKernelNodeSetParams_v2"));
    api.graph_kernel_node_get_attribute =
        reinterpret_cast<DriverGraphKernelNodeGetAttributeFn>(
            dlsym(handle, "cuGraphKernelNodeGetAttribute"));
    api.graph_kernel_node_set_attribute = reinterpret_cast<DriverGraphKernelNodeSetAttributeFn>(
        dlsym(handle, "cuGraphKernelNodeSetAttribute"));
    api.graph_kernel_node_copy_attributes =
        reinterpret_cast<DriverGraphKernelNodeCopyAttributesFn>(
            dlsym(handle, "cuGraphKernelNodeCopyAttributes"));
    api.ok = api.graph_add_kernel_node != nullptr && api.graph_kernel_node_get_params != nullptr &&
             api.graph_kernel_node_set_params != nullptr &&
             api.graph_exec_kernel_node_set_params != nullptr &&
             api.graph_kernel_node_get_attribute != nullptr &&
             api.graph_kernel_node_set_attribute != nullptr &&
             api.graph_kernel_node_copy_attributes != nullptr;
  });
  return api;
}

// ── CUresult → cudaError_t ──────────────────────────────────────────────────
//
// 与 graph_lifecycle.cc 的 ToCudaError 同一套（static_assert 把「两侧枚举
// 数值对齐」变成编译期事实）。last-error 写点：S2 一切同步失败都写 /
// S3 成功 no-op（common/last_error.h §二）。
// ⚠ 98（cudaErrorInvalidDeviceFunction）**没有驱动侧对应码** —— 它只由本文件
//   的 func 守卫产生（OC_RETURN_ERR 路径），不经这个漏斗。
static_assert(static_cast<int>(CUDA_SUCCESS) == static_cast<int>(cudaSuccess),
              "CUDA_SUCCESS 必须与 cudaSuccess 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_VALUE) == static_cast<int>(cudaErrorInvalidValue),
              "CUDA_ERROR_INVALID_VALUE 必须与 cudaErrorInvalidValue 同值");
static_assert(static_cast<int>(CUDA_ERROR_NOT_INITIALIZED) ==
                  static_cast<int>(cudaErrorInitializationError),
              "CUDA_ERROR_NOT_INITIALIZED 必须与 cudaErrorInitializationError 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_CONTEXT) ==
                  static_cast<int>(cudaErrorDeviceUninitialized),
              "CUDA_ERROR_INVALID_CONTEXT 必须与 cudaErrorDeviceUninitialized 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_HANDLE) ==
                  static_cast<int>(cudaErrorInvalidResourceHandle),
              "CUDA_ERROR_INVALID_HANDLE 必须与 cudaErrorInvalidResourceHandle 同值");
static_assert(static_cast<int>(CUDA_ERROR_OUT_OF_MEMORY) == static_cast<int>(cudaErrorMemoryAllocation),
              "CUDA_ERROR_OUT_OF_MEMORY 必须与 cudaErrorMemoryAllocation 同值");

cudaError_t ToCudaError(CUresult result) {
  // last-error 写点（S2：一切同步失败都写；S3：成功 no-op）。
  const cudaError_t oc_mapped_ = [result] {
    switch (result) {
      case CUDA_SUCCESS:
        return cudaSuccess;
      case CUDA_ERROR_INVALID_VALUE:
        return cudaErrorInvalidValue;
      case CUDA_ERROR_NOT_INITIALIZED:
        return cudaErrorInitializationError;
      case CUDA_ERROR_INVALID_CONTEXT:
        return cudaErrorDeviceUninitialized;
      case CUDA_ERROR_INVALID_HANDLE:
        return cudaErrorInvalidResourceHandle;
      case CUDA_ERROR_OUT_OF_MEMORY:
        return cudaErrorMemoryAllocation;
      default:
        // 其余的码：驱动的 CUresult 与 runtime 的 cudaError_t 数值逐个相同
        // （两套枚举是刻意对齐的）。
        return static_cast<cudaError_t>(static_cast<int>(result));
    }
  }();
  ::opencuda::error::SetThreadLastError(oc_mapped_);
  return oc_mapped_;
}

// ════════════════════════════════════════════════════════════════════════════
// 布局钉死（换 CUDA 版本时若布局漂了，编译期就报错）
// ════════════════════════════════════════════════════════════════════════════

// 不透明句柄：runtime 与 driver 必须是**同一个类型** → 可以直接互传。
static_assert(std::is_same<cudaGraph_t, CUgraph>::value,
              "cudaGraph_t 必须就是 CUgraph（同一个不透明指针类型）");
static_assert(std::is_same<cudaGraphExec_t, CUgraphExec>::value,
              "cudaGraphExec_t 必须就是 CUgraphExec（同一个不透明指针类型）");
static_assert(std::is_same<cudaGraphNode_t, CUgraphNode>::value,
              "cudaGraphNode_t 必须就是 CUgraphNode（同一个不透明指针类型）");

// ── 版本陷阱的主钉：56B（runtime）↔ 72B（驱动 v2/v3）──────────────────────
//
// ① 尺寸：runtime 56B == 驱动 v1 56B（前缀）；驱动 v2 == v3 == 72B；
//    CUDA_KERNEL_NODE_PARAMS 即 v2（typedef）。
static_assert(sizeof(cudaKernelNodeParams) == 56, "cudaKernelNodeParams 必须是 56 字节");
static_assert(sizeof(cudaKernelNodeParams) == sizeof(CUDA_KERNEL_NODE_PARAMS_v1),
              "runtime 结构体必须与驱动 v1（56B 旧形态）同尺寸");
static_assert(sizeof(CUDA_KERNEL_NODE_PARAMS_v2) == 72, "CUDA_KERNEL_NODE_PARAMS_v2 必须是 72 字节");
static_assert(sizeof(CUDA_KERNEL_NODE_PARAMS_v2) == sizeof(CUDA_KERNEL_NODE_PARAMS_v3),
              "v2 与 v3 必须同尺寸（版本比对结论：v3 与 v2 逐字段同布局）");
static_assert(sizeof(CUDA_KERNEL_NODE_PARAMS) == sizeof(CUDA_KERNEL_NODE_PARAMS_v2),
              "CUDA_KERNEL_NODE_PARAMS 必须就是 v2");
//
// ② 前 56B 逐字段同偏移（转换的正确性全押在这组断言上）。
static_assert(offsetof(cudaKernelNodeParams, func) == offsetof(CUDA_KERNEL_NODE_PARAMS_v2, func),
              "func 偏移必须一致");
static_assert(offsetof(cudaKernelNodeParams, gridDim) == offsetof(CUDA_KERNEL_NODE_PARAMS_v2, gridDimX),
              "gridDim.x 必须对齐 gridDimX");
static_assert(offsetof(cudaKernelNodeParams, blockDim) == offsetof(CUDA_KERNEL_NODE_PARAMS_v2, blockDimX),
              "blockDim.x 必须对齐 blockDimX");
static_assert(offsetof(cudaKernelNodeParams, sharedMemBytes) ==
                  offsetof(CUDA_KERNEL_NODE_PARAMS_v2, sharedMemBytes),
              "sharedMemBytes 偏移必须一致");
static_assert(offsetof(cudaKernelNodeParams, kernelParams) ==
                  offsetof(CUDA_KERNEL_NODE_PARAMS_v2, kernelParams),
              "kernelParams 偏移必须一致");
static_assert(offsetof(cudaKernelNodeParams, extra) == offsetof(CUDA_KERNEL_NODE_PARAMS_v2, extra),
              "extra 偏移必须一致");
// dim3 内部：x/y/z 依次 +0/+4/+8 → 与 gridDimX/Y/Z（blockDim 同理）逐一对应。
static_assert(sizeof(dim3) == 12, "dim3 必须是 12 字节");
static_assert(offsetof(dim3, x) == 0 && offsetof(dim3, y) == 4 && offsetof(dim3, z) == 8,
              "dim3 的 x/y/z 必须依次 +0/+4/+8");
//
// ③ 驱动尾部两字段（runtime **没有** → 入向置 NULL / 出向丢弃的事实依据）。
static_assert(offsetof(CUDA_KERNEL_NODE_PARAMS_v2, kern) == 56, "kern 必须在偏移 56");
static_assert(offsetof(CUDA_KERNEL_NODE_PARAMS_v2, ctx) == 64, "ctx 必须在偏移 64");
static_assert(offsetof(CUDA_KERNEL_NODE_PARAMS_v2, extra) == 48, "extra 必须在偏移 48（前缀末端）");

// ── attribute：枚举逐值相同 + 值联合体同布局 ───────────────────────────────
static_assert(static_cast<int>(cudaLaunchAttributeIgnore) ==
                  static_cast<int>(CU_LAUNCH_ATTRIBUTE_IGNORE),
              "attr IGNORE 枚举值必须一致");
static_assert(static_cast<int>(cudaLaunchAttributeAccessPolicyWindow) ==
                  static_cast<int>(CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW),
              "attr ACCESS_POLICY_WINDOW 枚举值必须一致");
static_assert(static_cast<int>(cudaLaunchAttributeCooperative) ==
                  static_cast<int>(CU_LAUNCH_ATTRIBUTE_COOPERATIVE),
              "attr COOPERATIVE 枚举值必须一致");
static_assert(static_cast<int>(cudaLaunchAttributeSynchronizationPolicy) ==
                  static_cast<int>(CU_LAUNCH_ATTRIBUTE_SYNCHRONIZATION_POLICY),
              "attr SYNCHRONIZATION_POLICY 枚举值必须一致");
static_assert(static_cast<int>(cudaLaunchAttributeClusterDimension) ==
                  static_cast<int>(CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION),
              "attr CLUSTER_DIMENSION 枚举值必须一致");
static_assert(static_cast<int>(cudaLaunchAttributeClusterSchedulingPolicyPreference) ==
                  static_cast<int>(CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE),
              "attr CLUSTER_SCHEDULING_POLICY_PREFERENCE 枚举值必须一致");
static_assert(static_cast<int>(cudaLaunchAttributeProgrammaticStreamSerialization) ==
                  static_cast<int>(CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION),
              "attr PROGRAMMATIC_STREAM_SERIALIZATION 枚举值必须一致");
static_assert(static_cast<int>(cudaLaunchAttributeProgrammaticEvent) ==
                  static_cast<int>(CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_EVENT),
              "attr PROGRAMMATIC_EVENT 枚举值必须一致");
static_assert(static_cast<int>(cudaLaunchAttributePriority) ==
                  static_cast<int>(CU_LAUNCH_ATTRIBUTE_PRIORITY),
              "attr PRIORITY 枚举值必须一致");
static_assert(static_cast<int>(cudaLaunchAttributeMemSyncDomainMap) ==
                  static_cast<int>(CU_LAUNCH_ATTRIBUTE_MEM_SYNC_DOMAIN_MAP),
              "attr MEM_SYNC_DOMAIN_MAP 枚举值必须一致");
static_assert(static_cast<int>(cudaLaunchAttributeMemSyncDomain) ==
                  static_cast<int>(CU_LAUNCH_ATTRIBUTE_MEM_SYNC_DOMAIN),
              "attr MEM_SYNC_DOMAIN 枚举值必须一致");
static_assert(static_cast<int>(cudaLaunchAttributePreferredClusterDimension) ==
                  static_cast<int>(CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION),
              "attr PREFERRED_CLUSTER_DIMENSION 枚举值必须一致");
static_assert(static_cast<int>(cudaLaunchAttributeLaunchCompletionEvent) ==
                  static_cast<int>(CU_LAUNCH_ATTRIBUTE_LAUNCH_COMPLETION_EVENT),
              "attr LAUNCH_COMPLETION_EVENT 枚举值必须一致");
static_assert(static_cast<int>(cudaLaunchAttributeDeviceUpdatableKernelNode) ==
                  static_cast<int>(CU_LAUNCH_ATTRIBUTE_DEVICE_UPDATABLE_KERNEL_NODE),
              "attr DEVICE_UPDATABLE_KERNEL_NODE 枚举值必须一致");
static_assert(static_cast<int>(cudaLaunchAttributePreferredSharedMemoryCarveout) ==
                  static_cast<int>(CU_LAUNCH_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT),
              "attr PREFERRED_SHARED_MEMORY_CARVEOUT 枚举值必须一致");
static_assert(static_cast<int>(cudaLaunchAttributeNvlinkUtilCentricScheduling) ==
                  static_cast<int>(CU_LAUNCH_ATTRIBUTE_NVLINK_UTIL_CENTRIC_SCHEDULING),
              "attr NVLINK_UTIL_CENTRIC_SCHEDULING 枚举值必须一致");
static_assert(sizeof(cudaKernelNodeAttrID) == sizeof(CUkernelNodeAttrID) &&
                  sizeof(cudaKernelNodeAttrID) == 4,
              "attr ID 枚举两侧必须同尺寸（4 字节）");
// 值联合体：两侧同 64B（pad 打底）→ 指针可 reinterpret_cast 直传。
static_assert(sizeof(cudaLaunchAttributeValue) == 64, "cudaLaunchAttributeValue 必须是 64 字节");
static_assert(sizeof(cudaLaunchAttributeValue) == sizeof(CUlaunchAttributeValue),
              "attribute 值联合体两侧必须同尺寸");
static_assert(offsetof(cudaLaunchAttributeValue, pad) == 0 &&
                  offsetof(CUlaunchAttributeValue, pad) == 0,
              "attribute 值联合体的 pad 必须都在偏移 0");

// 节点类型枚举：Kernel = 0（两侧同值；GetParams/SetParams 的类型校验用）。
static_assert(static_cast<int>(cudaGraphNodeTypeKernel) ==
                  static_cast<int>(CU_GRAPH_NODE_TYPE_KERNEL),
              "节点类型 Kernel 枚举值必须一致");
static_assert(static_cast<int>(cudaGraphNodeTypeKernel) == 0, "Kernel 节点类型值必须是 0");

// ── ABI 守卫：7 个入口的**参数类型**必须与官方声明逐字一致 ──────────────────
//
// 抄错字段就是**编译错误**，不会变成静默的 ABI 漂移（任务书 §六.3）。
static_assert(std::is_same<decltype(&::cudaGraphAddKernelNode),
                           cudaError_t (*)(cudaGraphNode_t*, cudaGraph_t,
                                           const cudaGraphNode_t*, size_t,
                                           const struct cudaKernelNodeParams*)>::value,
              "cudaGraphAddKernelNode 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphKernelNodeGetParams),
                           cudaError_t (*)(cudaGraphNode_t,
                                           struct cudaKernelNodeParams*)>::value,
              "cudaGraphKernelNodeGetParams 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphKernelNodeSetParams),
                           cudaError_t (*)(cudaGraphNode_t,
                                           const struct cudaKernelNodeParams*)>::value,
              "cudaGraphKernelNodeSetParams 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphExecKernelNodeSetParams),
                           cudaError_t (*)(cudaGraphExec_t, cudaGraphNode_t,
                                           const struct cudaKernelNodeParams*)>::value,
              "cudaGraphExecKernelNodeSetParams 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphKernelNodeGetAttribute),
                           cudaError_t (*)(cudaGraphNode_t, cudaKernelNodeAttrID,
                                           cudaKernelNodeAttrValue*)>::value,
              "cudaGraphKernelNodeGetAttribute 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphKernelNodeSetAttribute),
                           cudaError_t (*)(cudaGraphNode_t, cudaKernelNodeAttrID,
                                           const cudaKernelNodeAttrValue*)>::value,
              "cudaGraphKernelNodeSetAttribute 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphKernelNodeCopyAttributes),
                           cudaError_t (*)(cudaGraphNode_t, cudaGraphNode_t)>::value,
              "cudaGraphKernelNodeCopyAttributes 的参数类型必须与官方声明逐字一致");

// ── 观测钩子的计数 ──────────────────────────────────────────────────────────
std::atomic<uint64_t>& LocalCallCounter() {
  static std::atomic<uint64_t>* counter = new std::atomic<uint64_t>(0);
  return *counter;
}

}  // namespace

namespace opencuda {
namespace cudart {

uint64_t GraphA3bLocalCallCount() {
  return LocalCallCounter().load(std::memory_order_relaxed);
}

}  // namespace cudart
}  // namespace opencuda

// ── 结构体转换钩子本体（4 个直通实现真正使用的函数，不是测试副本）──────────
//
// 为什么是 extern "C" 钩子而不是命名空间函数：单测可执行文件只链
// opencuda_core（显式清单，不含 src/libcudart/**）→ 钩子必须从产物导出
// 才能被 dlsym（`opencuda_` 前缀命中版本脚本 hook_patterns）。
//
// 入向（runtime 56B → 驱动 72B）：前 10 个字段逐一搬；kern/ctx 置 NULL
// （驱动文档 cuda.h:1787-1788：kern 仅 func==NULL 时引用 —— 我们的守卫已保证
//  func 非 NULL；ctx NULL = 「用当前上下文」）。
extern "C" void opencuda_cudart_graph_a3b_params_to_driver(const struct cudaKernelNodeParams *src, CUDA_KERNEL_NODE_PARAMS_v2 *dst) {
  dst->func = reinterpret_cast<CUfunction>(src->func);
  dst->gridDimX = src->gridDim.x;
  dst->gridDimY = src->gridDim.y;
  dst->gridDimZ = src->gridDim.z;
  dst->blockDimX = src->blockDim.x;
  dst->blockDimY = src->blockDim.y;
  dst->blockDimZ = src->blockDim.z;
  dst->sharedMemBytes = src->sharedMemBytes;
  dst->kernelParams = src->kernelParams;
  dst->extra = src->extra;
  dst->kern = nullptr;
  dst->ctx = nullptr;
}

// 出向（驱动 72B → runtime 56B）：前 10 个字段逐一搬回；kern/ctx **丢弃**
// （runtime 结构体没有对应字段 → 调用方永远看不到，无需任何处理）。
extern "C" void opencuda_cudart_graph_a3b_params_from_driver(const CUDA_KERNEL_NODE_PARAMS_v2 *src, struct cudaKernelNodeParams *dst) {
  dst->func = src->func;
  dst->gridDim = dim3(src->gridDimX, src->gridDimY, src->gridDimZ);
  dst->blockDim = dim3(src->blockDimX, src->blockDimY, src->blockDimZ);
  dst->sharedMemBytes = src->sharedMemBytes;
  dst->kernelParams = src->kernelParams;
  dst->extra = src->extra;
}

// ════════════════════════════════════════════════════════════════════════════
// A 组 · 4 个 params 系：驱动直通（_v2）+ func 守卫
// ════════════════════════════════════════════════════════════════════════════

// ── cudaGraphAddKernelNode ───────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:9607）。校验顺序（实测 SA-0064.md §四.1）：
// params NULL → 1；func NULL → 98；其余直通驱动 _v2。
// 出参 pGraphNode：失败时官方不写（哨兵原值保持，实测）→ 我们直通驱动，
// 驱动同样不写（§9.2.1 第 5 条）。
extern "C" cudaError_t cudaGraphAddKernelNode(cudaGraphNode_t *pGraphNode, cudaGraph_t graph, const cudaGraphNode_t *pDependencies, size_t numDependencies, const struct cudaKernelNodeParams *pNodeParams) {
  OPENCUDA_RECORD_LOCAL(cudaGraphAddKernelNode);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA3bApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // 官方守卫①：params NULL → 1（先于 func —— params NULL 时读不到 func）。
  if (pNodeParams == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  // 官方守卫②：func NULL → 98（驱动没有这个码 → 必须先于驱动调用）。
  if (pNodeParams->func == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidDeviceFunction);
  }
  CUDA_KERNEL_NODE_PARAMS_v2 driver_params;
  opencuda_cudart_graph_a3b_params_to_driver(pNodeParams, &driver_params);
  return ToCudaError(api.graph_add_kernel_node(
      reinterpret_cast<CUgraphNode*>(pGraphNode), reinterpret_cast<CUgraph>(graph),
      reinterpret_cast<const CUgraphNode*>(pDependencies), numDependencies, &driver_params));
}

// ── cudaGraphKernelNodeGetParams ─────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:9640）。**纯直通**（错误码实测逐项一致：
// node NULL → 1 / 出参 NULL → 1 / 双 NULL → 1 / 非 kernel 节点 → 1）。
// 出参写入语义：失败时官方**不写** pNodeParams（哨兵原值保持，实测）→
// 我们只在驱动成功时才把局部转换缓冲拷回调用方结构体（§9.2.1 第 5 条：
// 不得用局部变量中转「官方会写的部分」—— 这里驱动失败时一个字节都不写，
// 与官方一致）。
extern "C" cudaError_t cudaGraphKernelNodeGetParams(cudaGraphNode_t node, struct cudaKernelNodeParams *pNodeParams) {
  OPENCUDA_RECORD_LOCAL(cudaGraphKernelNodeGetParams);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA3bApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  CUDA_KERNEL_NODE_PARAMS_v2 driver_params;
  const CUresult result = api.graph_kernel_node_get_params(
      reinterpret_cast<CUgraphNode>(node), &driver_params);
  if (result == CUDA_SUCCESS) {
    // 成功才拷回（失败时调用方结构体保持原值 —— 与官方一致）。
    opencuda_cudart_graph_a3b_params_from_driver(&driver_params, pNodeParams);
  }
  return ToCudaError(result);
}

// ── cudaGraphKernelNodeSetParams ─────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:9667）。守卫与 AddKernelNode 相同（实测
// SA-0064.md §四.2）：params NULL → 1；func NULL → 98（**先于**节点句柄与
// 节点类型校验 —— node NULL + func NULL 实测回 98 而不是 1）。
extern "C" cudaError_t cudaGraphKernelNodeSetParams(cudaGraphNode_t node, const struct cudaKernelNodeParams *pNodeParams) {
  OPENCUDA_RECORD_LOCAL(cudaGraphKernelNodeSetParams);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA3bApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (pNodeParams == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  if (pNodeParams->func == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidDeviceFunction);
  }
  CUDA_KERNEL_NODE_PARAMS_v2 driver_params;
  opencuda_cudart_graph_a3b_params_to_driver(pNodeParams, &driver_params);
  return ToCudaError(api.graph_kernel_node_set_params(reinterpret_cast<CUgraphNode>(node),
                                                      &driver_params));
}

// ── cudaGraphExecKernelNodeSetParams ─────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:11874）。守卫同 SetParams（实测 SA-0064.md
// §四.3）：exec NULL → 98 / node NULL → 98 / 双 NULL → 98 / 真 exec + 真
// 节点（含空节点、launch 之后）+ func NULL → 98 —— 全部经 func 守卫覆盖。
// ⚠ params NULL 时官方**段错误**（内部直接解引用，实测 exit=139）→ 我们
//   回 1（更安全；分歧在「官方崩我们不崩」的不可测路径上，记录在案）。
extern "C" cudaError_t cudaGraphExecKernelNodeSetParams(cudaGraphExec_t hGraphExec, cudaGraphNode_t node, const struct cudaKernelNodeParams *pNodeParams) {
  OPENCUDA_RECORD_LOCAL(cudaGraphExecKernelNodeSetParams);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA3bApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (pNodeParams == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  if (pNodeParams->func == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidDeviceFunction);
  }
  CUDA_KERNEL_NODE_PARAMS_v2 driver_params;
  opencuda_cudart_graph_a3b_params_to_driver(pNodeParams, &driver_params);
  return ToCudaError(api.graph_exec_kernel_node_set_params(
      reinterpret_cast<CUgraphExec>(hGraphExec), reinterpret_cast<CUgraphNode>(node),
      &driver_params));
}

// ════════════════════════════════════════════════════════════════════════════
// B 组 · 3 个 attribute 系：纯驱动直通（无转换）
// ════════════════════════════════════════════════════════════════════════════

// ── cudaGraphKernelNodeGetAttribute ──────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:9710）。attr 与 value 都**原样直传**：
// 枚举逐值相同（static_assert ×16）、值联合体同 64B 同布局（static_assert）。
// 错误路径实测全部 → 1，与驱动逐项一致；失败时官方不写 value_out（哨兵
// 原值保持，实测）→ 驱动同样不写。
extern "C" cudaError_t cudaGraphKernelNodeGetAttribute(cudaGraphNode_t hNode, cudaKernelNodeAttrID attr, cudaKernelNodeAttrValue *value_out) {
  OPENCUDA_RECORD_LOCAL(cudaGraphKernelNodeGetAttribute);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA3bApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_kernel_node_get_attribute(
      reinterpret_cast<CUgraphNode>(hNode), static_cast<CUkernelNodeAttrID>(attr),
      reinterpret_cast<CUkernelNodeAttrValue*>(value_out)));
}

// ── cudaGraphKernelNodeSetAttribute ──────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:9734）。纯直通。错误路径实测：node NULL → 1 /
// 坏 attr → 1 / 非 kernel 节点 → 1（与驱动逐项一致）。
// ⚠ value NULL 时官方**段错误**（内部直接解引用，实测 exit=139）→ 我们直通
//   驱动（驱动对 NULL value 的行为未单独实测；该路径属「两个同时非法」的
//   崩溃类，不进单测/差分，记录在案）。
extern "C" cudaError_t cudaGraphKernelNodeSetAttribute(cudaGraphNode_t hNode, cudaKernelNodeAttrID attr, const cudaKernelNodeAttrValue *value) {
  OPENCUDA_RECORD_LOCAL(cudaGraphKernelNodeSetAttribute);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA3bApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_kernel_node_set_attribute(
      reinterpret_cast<CUgraphNode>(hNode), static_cast<CUkernelNodeAttrID>(attr),
      reinterpret_cast<const CUkernelNodeAttrValue*>(value)));
}

// ── cudaGraphKernelNodeCopyAttributes ────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:9687）：把 src 节点的 attribute 复制到 dst。
// 纯直通。错误路径实测全部 → 1（NULL/NULL、NULL/真、真/NULL、空-空 ——
// 与驱动逐项一致）。
extern "C" cudaError_t cudaGraphKernelNodeCopyAttributes(cudaGraphNode_t hDst, cudaGraphNode_t hSrc) {
  OPENCUDA_RECORD_LOCAL(cudaGraphKernelNodeCopyAttributes);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA3bApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_kernel_node_copy_attributes(reinterpret_cast<CUgraphNode>(hDst),
                                                           reinterpret_cast<CUgraphNode>(hSrc)));
}

// ── 观测钩子（只读计数，不改行为） ──────────────────────────────────────────
//
// 单元测试用它证明「走的是本地路径」而不是「转发给官方」。
// 这个名字不以 `cuda` / `__cuda` 开头 → gen_forwarders.py 不会把它当成
// 「已实现的 CUDA 符号」（与 graph_a2a.cc 的钩子同一做法）。
extern "C" unsigned long long opencuda_cudart_graph_a3b_local_count(void) {
  return static_cast<unsigned long long>(::opencuda::cudart::GraphA3bLocalCallCount());
}
