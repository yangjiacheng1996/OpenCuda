// OpenCuda · libcudart · graph · 「exec 更新 + 通用 setter + 内存节点」（7 个符号）
//
// 任务：T-m7-graph-a3c-exec-update-mem-nodes · SA-0065 · 阶段 2 批次 **图族 A3c**
//
// ── 本文件负责的 7 个符号 ───────────────────────────────────────────────────
//
// exec 更新与通用 setter（3）：
//   cudaGraphExecUpdate        cudaGraphNodeSetParams
//   cudaGraphExecNodeSetParams
//
// 内存节点（4）：
//   cudaGraphAddMemAllocNode        cudaGraphMemAllocNodeGetParams
//   cudaGraphAddMemFreeNode         cudaGraphMemFreeNodeGetParams
//
// 官方声明见 CUDA 13.0 的 `cuda_runtime_api.h`（只抄声明，不抄实现）。7 个原型
// **不在本文件复写**（头文件已随 toolkit 提供，且避免 tools/forward/gen_forwarders.py
// 的行扫描误判 —— 见 graph_capture_chain.h / graph_lifecycle.h 的说明）。
//
// ════════════════════════════════════════════════════════════════════════════
// 一、路由表：7 个符号全部走「驱动直通」（依据 = cuda.h 重命名表 + libcuda.so.1
//     实测导出表 + SA-0065.md §三，三方核对）
// ════════════════════════════════════════════════════════════════════════════
//
//   cudaGraphExecUpdate          → **cuGraphExecUpdate_v2**（cuda.h:158 重命名！
//                                   基名是旧 4 参形态 hErrorNode_out/updateResult_out；
//                                   当前 3 参形态（resultInfo）的导出名是 _v2）
//   cudaGraphNodeSetParams       → cuGraphNodeSetParams（基名）
//   cudaGraphExecNodeSetParams   → cuGraphExecNodeSetParams（基名）
//   cudaGraphAddMemAllocNode     → cuGraphAddMemAllocNode（基名，**无 ctx 尾参**）
//   cudaGraphAddMemFreeNode      → cuGraphAddMemFreeNode（基名，dptr 值直传）
//   cudaGraphMemAllocNodeGetParams → cuGraphMemAllocNodeGetParams（基名）
//   cudaGraphMemFreeNodeGetParams  → cuGraphMemFreeNodeGetParams（基名）
//
//   ⚠ 与 A2b 不同：**只有 ExecUpdate 一个有版本重命名**；其余 6 个在
//   cuda.h:130-250 重命名表里没有条目，libcuda.so.1 导出表实测也只有基名。
//   ⚠ 本批**没有** ctx 尾参差异（A2b 的 memset 才有）→ 参数逐位对齐。
//
// ════════════════════════════════════════════════════════════════════════════
// 二、结构体 ABI 钉死（本批新增的三对 + 一个内嵌结构 —— 任务书 §四 的重点）
// ════════════════════════════════════════════════════════════════════════════
//
// 1. cudaMemAllocNodeParams ↔ CUDA_MEM_ALLOC_NODE_PARAMS（= v1 别名）：
//    poolProps / accessDescs / accessDescCount / bytesize / dptr 五字段同偏移
//    （实测都是 120 字节，SA-0065.md §五.1）→ 指针 reinterpret_cast 直传。
//    ⚠ 版本陷阱核对（SA-0062 的教训）：runtime 的 cudaMemAllocNodeParamsV2 与
//    v1 **逐字节相同**；驱动的 _v2 与 v1 也**逐字节相同**（与 memset 不同 ——
//    memset 的驱动 v2 多 ctx，alloc 的 v2 不多任何东西）→ 四方同布局。
//    ⚠ 内嵌 CUmemPoolProps（88 字节）含 **reserved[54]@34** → 逐字段钉死
//    （allocType@0 / handleTypes@4 / location@8 / win32@16 / maxSize@24 /
//    usage@32 / reserved@34[54]；runtime 的 cudaMemPoolProps 同布局）。
// 2. cudaMemFreeNodeParams ↔ CUDA_MEM_FREE_NODE_PARAMS：单字段 dptr（runtime
//    是 void*、驱动是 CUdeviceptr=unsigned long long，同尺寸 8 字节）→ Add 时
//    值直传（static_cast），GetParams 出参指针 reinterpret_cast。
// 3. cudaGraphExecUpdateResultInfo ↔ CUgraphExecUpdateResultInfo：
//    result / errorNode / errorFromNode 三字段同偏移（24 字节）→ 指针直传。
//    两侧枚举值逐个相同（update result 0x0..0x8；错误码 910 两侧同名同值 ——
//    **上游提案写的 906 是错的**，实测两侧都是 910，SA-0065.md §五.2）。
// 4. cudaGraphNodeParams ↔ CUgraphNodeParams（tagged-union，256 字节）：
//    type / reserved0[3] / 联合体 / reserved2 同布局 → 指针直传，**分派由驱动
//    做**（我们不分派 —— 分派正确性实测见 SA-0065.md §四.4）。
//    ⚠ 已知边界：联合体的 kernel 成员 runtime 是 V2（56B）、驱动是 _v3（更大）
//    —— 那是 A3b（SA-0064）kernel 家族的地盘；本批只测 memset/host/empty 三类
//    分派（任务书 §四），kernel 成员直传的风险已在 SA-0065.md §十 提请 PM。
//
// ════════════════════════════════════════════════════════════════════════════
// 三、驱动 API 全部 dlsym（硬约束，与 graph_a2b.cc 相同）
// ════════════════════════════════════════════════════════════════════════════
//
// 构建期**绝不**引用 cuGraph* —— 那会给产物新增 `NEEDED libcuda.so.1` →
// 违反 ADR-002。运行时 dlopen("libcuda.so.1") + dlsym，进程内只解析一次。
// **每个驱动入口单独判空**（猜名字会静默拿到 nullptr）。
//
// ════════════════════════════════════════════════════════════════════════════
// 四、官方行为实测（2026-12-05 · CUDA 13.0 · RTX 4070 Laptop sm_89）
// ════════════════════════════════════════════════════════════════════════════
//
// 完整实测表（含全部错误路径与校验顺序）见 docs/reports/surface/SA-0065.md。
// 本文件是**纯直通**：不做任何入参改写 / 本地校验 → 返回码与校验顺序天然跟随
// 驱动。要点（实测）：
//   * ExecUpdate 失败码是 **910**（cudaErrorGraphExecUpdateFailure，两侧同名同值），
//     不是上游提案写的 906；resultInfo 的 errorNode 在「节点类型变化」时指向
//     **新图里类型不匹配的节点**，「拓扑变化」时两个节点字段都是 NULL；
//     resultInfo=NULL 是**合法的**（返回 0）。
//   * AddMemAllocNode 的 dptr 在 **Add 时**就被填（不是 launch 时），且跨
//     instantiate/launch 不变；**不需要**先建 mempool（poolProps 是属性不是池
//     句柄）→ 任务书 §四 的「mempool 夹具」实测为**不必需**（建了也一样）。
//   * GraphNodeSetParams 按 params->type 分派：类型与节点不符 → 1；
//     type=Empty 是 no-op 但要求 **union 全零**（带残留 → 1；空节点不校验
//     归属 —— 外来空节点 + 全零 Empty → 0，图级与 exec 级一致）；
//     host 节点要求 fn 非空（Add 时 fn=NULL 合法，Set 时 fn=NULL → 1）。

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
#include "libcudart/graph/graph_a3c.h"
#include "opencuda/opencuda_forward_template.h"

namespace {

// ── 驱动 API 的函数指针类型（自己写，不依赖 cuda.h 的宏）──────────────────
//
// ⚠ cuda.h 里 cuGraph* 一批入口会被版本重命名宏改写（cuda.h:130-250）。我们
//    **自己写类型 + 用字符串 dlsym**，就完全不受那些宏影响。ExecUpdate 取
//    `cuGraphExecUpdate_v2`（重命名表 cuda.h:158）；其余 6 个取基名。
using DriverGraphExecUpdateFn =
    CUresult (*)(CUgraphExec, CUgraph, CUgraphExecUpdateResultInfo*);
using DriverGraphNodeSetParamsFn = CUresult (*)(CUgraphNode, CUgraphNodeParams*);
using DriverGraphExecNodeSetParamsFn =
    CUresult (*)(CUgraphExec, CUgraphNode, CUgraphNodeParams*);
using DriverGraphAddMemAllocNodeFn = CUresult (*)(CUgraphNode*, CUgraph, const CUgraphNode*,
                                                  size_t, CUDA_MEM_ALLOC_NODE_PARAMS*);
using DriverGraphAddMemFreeNodeFn =
    CUresult (*)(CUgraphNode*, CUgraph, const CUgraphNode*, size_t, CUdeviceptr);
using DriverGraphMemAllocNodeGetParamsFn =
    CUresult (*)(CUgraphNode, CUDA_MEM_ALLOC_NODE_PARAMS*);
using DriverGraphMemFreeNodeGetParamsFn = CUresult (*)(CUgraphNode, CUdeviceptr*);

// 驱动 API 的入口集合（全部 dlsym，构建期不链接）。
struct DriverGraphA3cApi {
  DriverGraphExecUpdateFn graph_exec_update = nullptr;
  DriverGraphNodeSetParamsFn graph_node_set_params = nullptr;
  DriverGraphExecNodeSetParamsFn graph_exec_node_set_params = nullptr;
  DriverGraphAddMemAllocNodeFn graph_add_mem_alloc_node = nullptr;
  DriverGraphAddMemFreeNodeFn graph_add_mem_free_node = nullptr;
  DriverGraphMemAllocNodeGetParamsFn graph_mem_alloc_node_get_params = nullptr;
  DriverGraphMemFreeNodeGetParamsFn graph_mem_free_node_get_params = nullptr;
  bool ok = false;
};

// dlopen libcuda.so.1（进程内只做一次）。库名不是绝对路径（AGENTS.md §8.2；
// 与 graph_a2b.cc 的 DriverHandle 同一做法与理由）。
void* DriverHandle() {
  static void* handle = nullptr;
  static bool tried = false;
  if (!tried) {
    tried = true;
    handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
  }
  return handle;
}

// 取驱动 API（进程内只解析一次）。7 个入口逐个判空（§三）。
const DriverGraphA3cApi& GetDriverApi() {
  static DriverGraphA3cApi api;
  static std::once_flag once;
  std::call_once(once, []() {
    void* handle = DriverHandle();
    if (handle == nullptr) {
      return;
    }
    // ⚠ ExecUpdate 取 _v2（cuda.h:158 重命名；基名是旧 4 参形态）。
    api.graph_exec_update = reinterpret_cast<DriverGraphExecUpdateFn>(
        dlsym(handle, "cuGraphExecUpdate_v2"));
    api.graph_node_set_params = reinterpret_cast<DriverGraphNodeSetParamsFn>(
        dlsym(handle, "cuGraphNodeSetParams"));
    api.graph_exec_node_set_params = reinterpret_cast<DriverGraphExecNodeSetParamsFn>(
        dlsym(handle, "cuGraphExecNodeSetParams"));
    api.graph_add_mem_alloc_node = reinterpret_cast<DriverGraphAddMemAllocNodeFn>(
        dlsym(handle, "cuGraphAddMemAllocNode"));
    api.graph_add_mem_free_node = reinterpret_cast<DriverGraphAddMemFreeNodeFn>(
        dlsym(handle, "cuGraphAddMemFreeNode"));
    api.graph_mem_alloc_node_get_params =
        reinterpret_cast<DriverGraphMemAllocNodeGetParamsFn>(
            dlsym(handle, "cuGraphMemAllocNodeGetParams"));
    api.graph_mem_free_node_get_params = reinterpret_cast<DriverGraphMemFreeNodeGetParamsFn>(
        dlsym(handle, "cuGraphMemFreeNodeGetParams"));
    api.ok = api.graph_exec_update != nullptr && api.graph_node_set_params != nullptr &&
             api.graph_exec_node_set_params != nullptr && api.graph_add_mem_alloc_node != nullptr &&
             api.graph_add_mem_free_node != nullptr &&
             api.graph_mem_alloc_node_get_params != nullptr &&
             api.graph_mem_free_node_get_params != nullptr;
  });
  return api;
}

// ── CUresult → cudaError_t ──────────────────────────────────────────────────
//
// 与 graph_a2b.cc 的 ToCudaError 同一套（这一族实测可能返回的码逐个
// static_assert 钉死同值；**含 910** —— 上游提案写的 906 是错的）。
// last-error 写点：S2 一切同步失败都写 / S3 成功 no-op。
static_assert(static_cast<int>(CUDA_SUCCESS) == static_cast<int>(cudaSuccess),
              "CUDA_SUCCESS 必须与 cudaSuccess 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_VALUE) == static_cast<int>(cudaErrorInvalidValue),
              "CUDA_ERROR_INVALID_VALUE 必须与 cudaErrorInvalidValue 同值");
static_assert(static_cast<int>(CUDA_ERROR_OUT_OF_MEMORY) == static_cast<int>(cudaErrorMemoryAllocation),
              "CUDA_ERROR_OUT_OF_MEMORY 必须与 cudaErrorMemoryAllocation 同值");
static_assert(static_cast<int>(CUDA_ERROR_NOT_INITIALIZED) ==
                  static_cast<int>(cudaErrorInitializationError),
              "CUDA_ERROR_NOT_INITIALIZED 必须与 cudaErrorInitializationError 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_CONTEXT) ==
                  static_cast<int>(cudaErrorDeviceUninitialized),
              "CUDA_ERROR_INVALID_CONTEXT 必须与 cudaErrorDeviceUninitialized 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_HANDLE) ==
                  static_cast<int>(cudaErrorInvalidResourceHandle),
              "CUDA_ERROR_INVALID_HANDLE 必须与 cudaErrorInvalidResourceHandle 同值");
static_assert(static_cast<int>(CUDA_ERROR_DEINITIALIZED) == static_cast<int>(cudaErrorCudartUnloading),
              "CUDA_ERROR_DEINITIALIZED 必须与 cudaErrorCudartUnloading 同值");
static_assert(static_cast<int>(CUDA_ERROR_NOT_SUPPORTED) == static_cast<int>(cudaErrorNotSupported),
              "CUDA_ERROR_NOT_SUPPORTED 必须与 cudaErrorNotSupported 同值");
static_assert(static_cast<int>(CUDA_ERROR_UNKNOWN) == static_cast<int>(cudaErrorUnknown),
              "CUDA_ERROR_UNKNOWN 必须与 cudaErrorUnknown 同值");
// ⚠ ExecUpdate 专属：失败码 910（**不是**上游提案写的 906；cuda.h:3134 与
// driver_types.h:1076 实测同值）。
static_assert(static_cast<int>(CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE) ==
                  static_cast<int>(cudaErrorGraphExecUpdateFailure),
              "CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE 必须与 cudaErrorGraphExecUpdateFailure 同值");
static_assert(static_cast<int>(CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE) == 910,
              "GRAPH_EXEC_UPDATE_FAILURE 实测是 910（上游提案的 906 是错的）");

cudaError_t ToCudaError(CUresult result) {
  // last-error 写点（S2：一切同步失败都写；S3：成功 no-op）。
  const cudaError_t oc_mapped_ = [result] {
    switch (result) {
      case CUDA_SUCCESS:
        return cudaSuccess;
      case CUDA_ERROR_INVALID_VALUE:
        return cudaErrorInvalidValue;
      case CUDA_ERROR_OUT_OF_MEMORY:
        return cudaErrorMemoryAllocation;
      case CUDA_ERROR_NOT_INITIALIZED:
        return cudaErrorInitializationError;
      case CUDA_ERROR_INVALID_CONTEXT:
        return cudaErrorDeviceUninitialized;
      case CUDA_ERROR_INVALID_HANDLE:
        return cudaErrorInvalidResourceHandle;
      case CUDA_ERROR_DEINITIALIZED:
        return cudaErrorCudartUnloading;
      case CUDA_ERROR_NOT_SUPPORTED:
        return cudaErrorNotSupported;
      case CUDA_ERROR_UNKNOWN:
        return cudaErrorUnknown;
      case CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE:
        return cudaErrorGraphExecUpdateFailure;
      default:
        // 其余的码：驱动的 CUresult 与 runtime 的 cudaError_t 数值逐个相同
        // （两套枚举是刻意对齐的；graph_lifecycle.cc 已实测 900/901/906 等）。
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

// ── 内存分配节点参数（本批第一对结构体）────────────────────────────────────
//
// runtime 的 cudaMemAllocNodeParams ↔ 驱动的 CUDA_MEM_ALLOC_NODE_PARAMS（= v1
// 别名）：逐字段钉死（五字段同偏移；整体同尺寸 120 字节）→ 指针可直传。
static_assert(sizeof(cudaMemAllocNodeParams) == sizeof(CUDA_MEM_ALLOC_NODE_PARAMS),
              "cudaMemAllocNodeParams 与 CUDA_MEM_ALLOC_NODE_PARAMS 必须同尺寸");
static_assert(offsetof(cudaMemAllocNodeParams, poolProps) ==
                  offsetof(CUDA_MEM_ALLOC_NODE_PARAMS, poolProps),
              "poolProps 偏移必须一致");
static_assert(offsetof(cudaMemAllocNodeParams, accessDescs) ==
                  offsetof(CUDA_MEM_ALLOC_NODE_PARAMS, accessDescs),
              "accessDescs 偏移必须一致");
static_assert(offsetof(cudaMemAllocNodeParams, accessDescCount) ==
                  offsetof(CUDA_MEM_ALLOC_NODE_PARAMS, accessDescCount),
              "accessDescCount 偏移必须一致");
static_assert(offsetof(cudaMemAllocNodeParams, bytesize) ==
                  offsetof(CUDA_MEM_ALLOC_NODE_PARAMS, bytesize),
              "bytesize 偏移必须一致");
static_assert(offsetof(cudaMemAllocNodeParams, dptr) == offsetof(CUDA_MEM_ALLOC_NODE_PARAMS, dptr),
              "dptr 偏移必须一致");
// dptr 的类型不同（void* vs CUdeviceptr=unsigned long long）→ 尺寸必须一致
// 才能直传（x86_64 上都是 8 字节）。
static_assert(sizeof(cudaMemAllocNodeParams::dptr) == sizeof(CUDA_MEM_ALLOC_NODE_PARAMS::dptr),
              "dptr 字段尺寸必须一致（void* vs CUdeviceptr）");

// 版本陷阱核对（SA-0062 的教训：不能想当然）：
//   * runtime 的 cudaMemAllocNodeParamsV2 与 v1 **逐字节相同**（与 memset 的
//     V2 不同 —— 这里没有追加字段）；
//   * 驱动的 CUDA_MEM_ALLOC_NODE_PARAMS_v2 与 v1 也**逐字节相同**（v2 只是
//     联合体里的别名，没有像 memset 那样追加 ctx）。
static_assert(sizeof(cudaMemAllocNodeParamsV2) == sizeof(cudaMemAllocNodeParams),
              "cudaMemAllocNodeParamsV2 必须与 v1 同尺寸（实测逐字节相同）");
static_assert(sizeof(CUDA_MEM_ALLOC_NODE_PARAMS_v2) == sizeof(CUDA_MEM_ALLOC_NODE_PARAMS),
              "CUDA_MEM_ALLOC_NODE_PARAMS_v2 必须与 v1 同尺寸（实测逐字节相同）");

// ── 内嵌的 CUmemPoolProps（含 reserved[54] —— 任务书 §四 点名的布局陷阱）──
//
// runtime 的 cudaMemPoolProps ↔ 驱动的 CUmemPoolProps（= v1 别名）：逐字段钉死。
static_assert(sizeof(cudaMemPoolProps) == sizeof(CUmemPoolProps),
              "cudaMemPoolProps 与 CUmemPoolProps 必须同尺寸");
static_assert(offsetof(cudaMemPoolProps, allocType) == offsetof(CUmemPoolProps, allocType),
              "allocType 偏移必须一致");
static_assert(offsetof(cudaMemPoolProps, handleTypes) == offsetof(CUmemPoolProps, handleTypes),
              "handleTypes 偏移必须一致");
static_assert(offsetof(cudaMemPoolProps, location) == offsetof(CUmemPoolProps, location),
              "location 偏移必须一致");
static_assert(offsetof(cudaMemPoolProps, win32SecurityAttributes) ==
                  offsetof(CUmemPoolProps, win32SecurityAttributes),
              "win32SecurityAttributes 偏移必须一致");
static_assert(offsetof(cudaMemPoolProps, maxSize) == offsetof(CUmemPoolProps, maxSize),
              "maxSize 偏移必须一致");
static_assert(offsetof(cudaMemPoolProps, usage) == offsetof(CUmemPoolProps, usage),
              "usage 偏移必须一致");
static_assert(offsetof(cudaMemPoolProps, reserved) == offsetof(CUmemPoolProps, reserved),
              "reserved 偏移必须一致");
// reserved[54] 的尺寸钉死（任务书 §四 的重点：布局易错就在这里）。
static_assert(sizeof(cudaMemPoolProps::reserved) == 54, "cudaMemPoolProps::reserved 必须是 54 字节");
static_assert(sizeof(CUmemPoolProps::reserved) == 54, "CUmemPoolProps::reserved 必须是 54 字节");
// location 内嵌结构（type + id）也钉一下（两侧都是 8 字节）。
static_assert(sizeof(cudaMemPoolProps::location) == sizeof(CUmemPoolProps::location),
              "location 内嵌结构尺寸必须一致");

// ── 内存释放节点参数（本批第二对结构体）────────────────────────────────────
static_assert(sizeof(cudaMemFreeNodeParams) == sizeof(CUDA_MEM_FREE_NODE_PARAMS),
              "cudaMemFreeNodeParams 与 CUDA_MEM_FREE_NODE_PARAMS 必须同尺寸");
static_assert(offsetof(cudaMemFreeNodeParams, dptr) == offsetof(CUDA_MEM_FREE_NODE_PARAMS, dptr),
              "dptr 偏移必须一致");
static_assert(sizeof(cudaMemFreeNodeParams::dptr) == sizeof(CUDA_MEM_FREE_NODE_PARAMS::dptr),
              "dptr 字段尺寸必须一致（void* vs CUdeviceptr）");

// ── ExecUpdate 的结果信息（本批第三对结构体）───────────────────────────────
static_assert(sizeof(cudaGraphExecUpdateResultInfo) == sizeof(CUgraphExecUpdateResultInfo),
              "cudaGraphExecUpdateResultInfo 与 CUgraphExecUpdateResultInfo 必须同尺寸");
static_assert(offsetof(cudaGraphExecUpdateResultInfo, result) ==
                  offsetof(CUgraphExecUpdateResultInfo, result),
              "result 偏移必须一致");
static_assert(offsetof(cudaGraphExecUpdateResultInfo, errorNode) ==
                  offsetof(CUgraphExecUpdateResultInfo, errorNode),
              "errorNode 偏移必须一致");
static_assert(offsetof(cudaGraphExecUpdateResultInfo, errorFromNode) ==
                  offsetof(CUgraphExecUpdateResultInfo, errorFromNode),
              "errorFromNode 偏移必须一致");
// 两侧枚举值逐个钉死（直传后驱动写的 result 值，runtime 侧必须能解释）。
static_assert(static_cast<int>(cudaGraphExecUpdateSuccess) ==
                  static_cast<int>(CU_GRAPH_EXEC_UPDATE_SUCCESS),
              "update result: Success 两侧同值");
static_assert(static_cast<int>(cudaGraphExecUpdateError) ==
                  static_cast<int>(CU_GRAPH_EXEC_UPDATE_ERROR),
              "update result: Error 两侧同值");
static_assert(static_cast<int>(cudaGraphExecUpdateErrorTopologyChanged) ==
                  static_cast<int>(CU_GRAPH_EXEC_UPDATE_ERROR_TOPOLOGY_CHANGED),
              "update result: TopologyChanged 两侧同值");
static_assert(static_cast<int>(cudaGraphExecUpdateErrorNodeTypeChanged) ==
                  static_cast<int>(CU_GRAPH_EXEC_UPDATE_ERROR_NODE_TYPE_CHANGED),
              "update result: NodeTypeChanged 两侧同值");
static_assert(static_cast<int>(cudaGraphExecUpdateErrorFunctionChanged) ==
                  static_cast<int>(CU_GRAPH_EXEC_UPDATE_ERROR_FUNCTION_CHANGED),
              "update result: FunctionChanged 两侧同值");
static_assert(static_cast<int>(cudaGraphExecUpdateErrorParametersChanged) ==
                  static_cast<int>(CU_GRAPH_EXEC_UPDATE_ERROR_PARAMETERS_CHANGED),
              "update result: ParametersChanged 两侧同值");
static_assert(static_cast<int>(cudaGraphExecUpdateErrorNotSupported) ==
                  static_cast<int>(CU_GRAPH_EXEC_UPDATE_ERROR_NOT_SUPPORTED),
              "update result: NotSupported 两侧同值");
static_assert(static_cast<int>(cudaGraphExecUpdateErrorUnsupportedFunctionChange) ==
                  static_cast<int>(CU_GRAPH_EXEC_UPDATE_ERROR_UNSUPPORTED_FUNCTION_CHANGE),
              "update result: UnsupportedFunctionChange 两侧同值");
static_assert(static_cast<int>(cudaGraphExecUpdateErrorAttributesChanged) ==
                  static_cast<int>(CU_GRAPH_EXEC_UPDATE_ERROR_ATTRIBUTES_CHANGED),
              "update result: AttributesChanged 两侧同值");

// ── tagged-union（通用 setter 的参数结构体）────────────────────────────────
//
// runtime 的 cudaGraphNodeParams ↔ 驱动的 CUgraphNodeParams：整体同尺寸
// （256 字节），type / 联合体 / reserved2 同布局 → 指针可直传，分派由驱动做。
static_assert(sizeof(cudaGraphNodeParams) == sizeof(CUgraphNodeParams),
              "cudaGraphNodeParams 与 CUgraphNodeParams 必须同尺寸");
static_assert(offsetof(cudaGraphNodeParams, type) == offsetof(CUgraphNodeParams, type),
              "type 偏移必须一致");
static_assert(offsetof(cudaGraphNodeParams, reserved2) == offsetof(CUgraphNodeParams, reserved2),
              "reserved2 偏移必须一致");
// 节点类型枚举：本批实测用到的几类两侧同值（分派正确性的前提）。
static_assert(static_cast<int>(cudaGraphNodeTypeMemset) ==
                  static_cast<int>(CU_GRAPH_NODE_TYPE_MEMSET),
              "node type: Memset 两侧同值");
static_assert(static_cast<int>(cudaGraphNodeTypeHost) == CU_GRAPH_NODE_TYPE_HOST,
              "node type: Host 两侧同值");
static_assert(static_cast<int>(cudaGraphNodeTypeEmpty) == CU_GRAPH_NODE_TYPE_EMPTY,
              "node type: Empty 两侧同值");
static_assert(static_cast<int>(cudaGraphNodeTypeMemAlloc) == CU_GRAPH_NODE_TYPE_MEM_ALLOC,
              "node type: MemAlloc 两侧同值");
static_assert(static_cast<int>(cudaGraphNodeTypeMemFree) == CU_GRAPH_NODE_TYPE_MEM_FREE,
              "node type: MemFree 两侧同值");

// ── ABI 守卫：7 个入口的**参数类型**必须与官方声明逐字一致 ────────────────
//
// 抄错字段就是**编译错误**，不会变成静默的 ABI 漂移（任务书 §七）。
static_assert(std::is_same<decltype(&::cudaGraphExecUpdate),
                           cudaError_t (*)(cudaGraphExec_t, cudaGraph_t,
                                           cudaGraphExecUpdateResultInfo*)>::value,
              "cudaGraphExecUpdate 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphNodeSetParams),
                           cudaError_t (*)(cudaGraphNode_t,
                                           struct cudaGraphNodeParams*)>::value,
              "cudaGraphNodeSetParams 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphExecNodeSetParams),
                           cudaError_t (*)(cudaGraphExec_t, cudaGraphNode_t,
                                           struct cudaGraphNodeParams*)>::value,
              "cudaGraphExecNodeSetParams 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphAddMemAllocNode),
                           cudaError_t (*)(cudaGraphNode_t*, cudaGraph_t,
                                           const cudaGraphNode_t*, size_t,
                                           struct cudaMemAllocNodeParams*)>::value,
              "cudaGraphAddMemAllocNode 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphAddMemFreeNode),
                           cudaError_t (*)(cudaGraphNode_t*, cudaGraph_t,
                                           const cudaGraphNode_t*, size_t,
                                           void*)>::value,
              "cudaGraphAddMemFreeNode 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphMemAllocNodeGetParams),
                           cudaError_t (*)(cudaGraphNode_t,
                                           struct cudaMemAllocNodeParams*)>::value,
              "cudaGraphMemAllocNodeGetParams 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphMemFreeNodeGetParams),
                           cudaError_t (*)(cudaGraphNode_t, void*)>::value,
              "cudaGraphMemFreeNodeGetParams 的参数类型必须与官方声明逐字一致");

// ── 观测钩子的计数 ──────────────────────────────────────────────────────────
std::atomic<uint64_t>& LocalCallCounter() {
  static std::atomic<uint64_t>* counter = new std::atomic<uint64_t>(0);
  return *counter;
}

}  // namespace

namespace opencuda {
namespace cudart {

uint64_t GraphA3cLocalCallCount() {
  return LocalCallCounter().load(std::memory_order_relaxed);
}

}  // namespace cudart
}  // namespace opencuda

// ════════════════════════════════════════════════════════════════════════════
// 7 个符号：驱动直通（纯透传 —— 不做任何入参改写 / 本地校验，
// 校验顺序与返回码天然跟随驱动；实测表见 SA-0065.md §四/§七）
// ════════════════════════════════════════════════════════════════════════════

// ── cudaGraphExecUpdate ─────────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:12604）：用 hGraph 的最新参数更新已实例化的
// hGraphExec。失败码 **910**（cudaErrorGraphExecUpdateFailure）；resultInfo
// 回传 result（0=成功 / 2=拓扑变化 / 3=节点类型变化 / ...）与 errorNode。
// ⚠ 驱动取 **cuGraphExecUpdate_v2**（cuda.h:158 重命名；基名是旧 4 参形态）。
// ⚠ 实测（SA-0065.md §四.3）：resultInfo=NULL **合法**（返回 0）；拓扑变化时
//   errorNode/errorFromNode 都是 NULL；节点类型变化时 errorNode = 新图里类型
//   不匹配的节点。
extern "C" cudaError_t cudaGraphExecUpdate(cudaGraphExec_t hGraphExec, cudaGraph_t hGraph, cudaGraphExecUpdateResultInfo *resultInfo) {
  OPENCUDA_RECORD_LOCAL(cudaGraphExecUpdate);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA3cApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_exec_update(reinterpret_cast<CUgraphExec>(hGraphExec),
                                           reinterpret_cast<CUgraph>(hGraph),
                                           reinterpret_cast<CUgraphExecUpdateResultInfo*>(
                                               resultInfo)));
}

// ── cudaGraphNodeSetParams ──────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:12937）：按 nodeParams->type 分派，改节点的
// 参数（通用 setter）。**分派由驱动做**（我们直传统一结构体）。
// ⚠ 实测（SA-0065.md §四.4）：类型与节点不符 → 1；host 节点要求 fn 非空
//   （Add 时 fn=NULL 合法，Set 时 fn=NULL → 1）；type=Empty 是 no-op 但要求
//   **union 全零**（带残留 → 1；空节点不校验归属，外来空节点 + 全零 Empty
//   → 0，emptyq 场景 E1–E7 实测）。
extern "C" cudaError_t cudaGraphNodeSetParams(cudaGraphNode_t node, struct cudaGraphNodeParams *nodeParams) {
  OPENCUDA_RECORD_LOCAL(cudaGraphNodeSetParams);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA3cApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_node_set_params(reinterpret_cast<CUgraphNode>(node),
                                               reinterpret_cast<CUgraphNodeParams*>(nodeParams)));
}

// ── cudaGraphExecNodeSetParams ──────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:12986）：改**已实例化**图里节点的参数。
// ⚠ 实测（SA-0065.md §四.4）：launch 前改 → 新值在 launch 时生效；launch 后
//   改也返回 0 且对后续 launch 生效（与 A2b 的 exec 版一致）；外来节点 +
//   **有意义类型**（如 Memset）→ 1（归属/类型校验）；外来节点 + type=Empty
//   （union 全零）→ **0**（no-op，不校验归属 —— 与图级版一致；union 带残留
//   则 1，emptyq 场景 E1/E2 实测）。
extern "C" cudaError_t cudaGraphExecNodeSetParams(cudaGraphExec_t graphExec, cudaGraphNode_t node, struct cudaGraphNodeParams *nodeParams) {
  OPENCUDA_RECORD_LOCAL(cudaGraphExecNodeSetParams);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA3cApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_exec_node_set_params(reinterpret_cast<CUgraphExec>(graphExec),
                                                    reinterpret_cast<CUgraphNode>(node),
                                                    reinterpret_cast<CUgraphNodeParams*>(
                                                        nodeParams)));
}

// ── cudaGraphAddMemAllocNode ────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:10963）：往图里加一个内存分配节点。
// nodeParams 指针**原样直传**（120 字节，布局已钉死）。驱动的
// cuGraphAddMemAllocNode **没有** ctx 尾参（cuda.h:19810）→ 参数逐位对齐。
// ⚠ 实测（SA-0065.md §四.1）：dptr 在 **Add 时**就被填（不是 launch 时），
//   且跨 instantiate/launch 不变；**不需要**先建 mempool（poolProps 是属性
//   不是池句柄）；bytesize=0 → 1。
extern "C" cudaError_t cudaGraphAddMemAllocNode(cudaGraphNode_t *pGraphNode, cudaGraph_t graph, const cudaGraphNode_t *pDependencies, size_t numDependencies, struct cudaMemAllocNodeParams *nodeParams) {
  OPENCUDA_RECORD_LOCAL(cudaGraphAddMemAllocNode);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA3cApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_add_mem_alloc_node(reinterpret_cast<CUgraphNode*>(pGraphNode),
                                                  reinterpret_cast<CUgraph>(graph),
                                                  reinterpret_cast<const CUgraphNode*>(
                                                      pDependencies),
                                                  numDependencies,
                                                  reinterpret_cast<CUDA_MEM_ALLOC_NODE_PARAMS*>(
                                                      nodeParams)));
}

// ── cudaGraphAddMemFreeNode ─────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:11051）：往图里加一个内存释放节点（释放同图
// alloc 节点的 dptr）。dptr 是**值**（void* → CUdeviceptr，同尺寸 8 字节）→
// static_cast 直传。驱动的 cuGraphAddMemFreeNode 没有 ctx 尾参（cuda.h:19893）。
// ⚠ 实测（SA-0065.md §四.2）：释放「不是 alloc 节点返回的地址」→ 1；同一
//   dptr 释放两次 → 第二次 1；各 NULL 组合 → 1。
extern "C" cudaError_t cudaGraphAddMemFreeNode(cudaGraphNode_t *pGraphNode, cudaGraph_t graph, const cudaGraphNode_t *pDependencies, size_t numDependencies, void *dptr) {
  OPENCUDA_RECORD_LOCAL(cudaGraphAddMemFreeNode);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA3cApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_add_mem_free_node(reinterpret_cast<CUgraphNode*>(pGraphNode),
                                                 reinterpret_cast<CUgraph>(graph),
                                                 reinterpret_cast<const CUgraphNode*>(
                                                     pDependencies),
                                                 numDependencies,
                                                 reinterpret_cast<CUdeviceptr>(dptr)));
}

// ── cudaGraphMemAllocNodeGetParams ──────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:10990）：读 alloc 节点的参数（含 dptr）。
// 出参**原样透传**（§9.2.1 第 5 条：驱动不写时保持调用方原值）。
extern "C" cudaError_t cudaGraphMemAllocNodeGetParams(cudaGraphNode_t node, struct cudaMemAllocNodeParams *params_out) {
  OPENCUDA_RECORD_LOCAL(cudaGraphMemAllocNodeGetParams);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA3cApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_mem_alloc_node_get_params(reinterpret_cast<CUgraphNode>(node),
                                                         reinterpret_cast<
                                                             CUDA_MEM_ALLOC_NODE_PARAMS*>(
                                                             params_out)));
}

// ── cudaGraphMemFreeNodeGetParams ───────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:11075）：读 free 节点要释放的 dptr。
// ⚠ 出参类型是 **void***（不是 void**）：官方把它当「8 字节输出槽的地址」用
//   （调用方传 &my_dptr 的 void* 形态），驱动侧对应 CUdeviceptr* → 同尺寸指针
//   reinterpret_cast 直传；出参**原样透传**（§9.2.1 第 5 条）。
extern "C" cudaError_t cudaGraphMemFreeNodeGetParams(cudaGraphNode_t node, void *dptr_out) {
  OPENCUDA_RECORD_LOCAL(cudaGraphMemFreeNodeGetParams);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA3cApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_mem_free_node_get_params(reinterpret_cast<CUgraphNode>(node),
                                                        reinterpret_cast<CUdeviceptr*>(
                                                            dptr_out)));
}

// ── 观测钩子（只读计数，不改行为） ──────────────────────────────────────────
//
// 单元测试用它证明「走的是本地路径」而不是「转发给官方」。
// 这个名字不以 `cuda` / `__cuda` 开头 → gen_forwarders.py 不会把它当成
// 「已实现的 CUDA 符号」（与 graph_a2b.cc 的钩子同一做法）。
extern "C" unsigned long long opencuda_cudart_graph_a3c_local_count(void) {
  return static_cast<unsigned long long>(::opencuda::cudart::GraphA3cLocalCallCount());
}