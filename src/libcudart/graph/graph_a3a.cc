// OpenCuda · libcudart · graph · 「memcpy 节点家族」（13 个符号）—— 自研实现
//
// 任务：T-m7-graph-a3a-memcpy-nodes · SA-0063 · 阶段 2 批次 **图族 A3a**
//
// ── 本文件负责的 13 个符号 ───────────────────────────────────────────────────
//
// 驱动直通（7）：
//   cudaGraphAddMemcpyNode             cudaGraphAddMemcpyNode1D
//   cudaGraphMemcpyNodeGetParams       cudaGraphMemcpyNodeSetParams
//   cudaGraphMemcpyNodeSetParams1D     cudaGraphExecMemcpyNodeSetParams
//   cudaGraphExecMemcpyNodeSetParams1D
//
// 显式转发（6，论证见 graph_a3a.h 与下文 §六）：
//   cudaGraphAddMemcpyNodeFromSymbol    cudaGraphAddMemcpyNodeToSymbol
//   cudaGraphMemcpyNodeSetParamsFromSymbol   cudaGraphMemcpyNodeSetParamsToSymbol
//   cudaGraphExecMemcpyNodeSetParamsFromSymbol
//   cudaGraphExecMemcpyNodeSetParamsToSymbol
//
// 官方声明见 CUDA 13.0 的 cuda_runtime_api.h（9785/9844/9913/9978/10013/
// 10040/10079/10125/10171/11925/11980/12043/12104 行）。本文件**不复写**那
// 13 条原型：头文件已随 toolkit 提供，且避免 tools/forward/gen_forwarders.py
// 的行扫描把「注释里的完整签名」误判成「已实现的强定义」（它不区分注释与
// 代码，见 graph_capture_chain.h 的说明）。
//
// ════════════════════════════════════════════════════════════════════════════
// 一、路由表：13 个符号各走哪条路（依据 = 官方头文件 + libcuda.so.1 实测导出
//     表 + SA-0063 探针实测，三方核对；完整实测表见 docs/reports/surface/
//     SA-0063.md）
// ════════════════════════════════════════════════════════════════════════════
//
// A · 7 个非符号符号 → **驱动直通 + 实测校验**（本文件的 DriverGraphA3aApi）：
//   cudaGraphAddMemcpyNode            → cuGraphAddMemcpyNode（6 参形态，尾参
//                                       CUcontext ctx —— 传 NULL = 当前上下文）
//   cudaGraphAddMemcpyNode1D          → 同上（1D 只是便利封装：内部拼
//                                       cudaMemcpy3DParms 再走同一条路）
//   cudaGraphMemcpyNodeGetParams      → cuGraphMemcpyNodeGetParams + 读回重建
//   cudaGraphMemcpyNodeSetParams      → cuGraphMemcpyNodeSetParams（2 参，无 ctx）
//   cudaGraphMemcpyNodeSetParams1D    → 同上（1D 封装）
//   cudaGraphExecMemcpyNodeSetParams  → cuGraphExecMemcpyNodeSetParams（4 参，
//                                       尾参 CUcontext ctx —— 传 NULL）
//   cudaGraphExecMemcpyNodeSetParams1D → 同上（1D 封装）
//   ⚠ 这 4 个驱动符号在 libcuda.so.1 的导出表里**都没有 _v2**（nm -D 实测），
//     cuda.h:140-245 的重命名表里也没有它们 → 基名即当前形态。
//
// B · 6 个 FromSymbol/ToSymbol → **显式转发**（强定义 T + 实现体 = 转发）：
//   理由 = symbol → 设备地址的翻译需要 runtime **内部**的 fat-binary 登记表
//   （§六有完整论证与实测）。形态与 cudaMemcpyToSymbol / cudaMemcpyFromSymbol
//   （memory_copy.cc，SA-0009）和 cudaGetSymbolAddress（device_props_misc.cc
//   入口 10，SA-0050/0043 复核）完全一致：**不是**自动弱桩 —— 强定义让我们
//   能把「为什么只转发」留在注释里，也让 full_surface.csv 的 binding = T。
//
// ════════════════════════════════════════════════════════════════════════════
// 二、结构体对：cudaMemcpy3DParms ↔ CUDA_MEMCPY3D（本批实际直通的一对）
// ════════════════════════════════════════════════════════════════════════════
//
// ⚠ **任务书写的核心结构体对（cudaMemcpyNodeParams ↔ CUDA_MEMCPY_NODE_PARAMS）
//   与 CUDA 13.0 的实际声明不符**：这 13 个符号的官方声明用的是
//   cudaMemcpy3DParms（cuda_runtime_api.h:9785/10013/10040/11925 实测抄录）。
//   cudaMemcpyNodeParams 只用于 cudaGraphAddNode 的泛型路径（SA-0056 已钉）。
//   → 本批钉死并直通的是 cudaMemcpy3DParms ↔ CUDA_MEMCPY3D；任务书要求的那对
//     也一并钉死（§五的 static_assert 区，两对的 copyParams 都在偏移 16）。
//
// **两个结构体布局不同**（160 B vs 200 B；驱动侧多 copyCtx/LOD/reserved 等
// 字段、字段顺序也不同）→ **不能 reinterpret_cast 直传**，必须逐字段转换。
// 转换规则全部实测（SA-0063.md §4/§5），要点：
//
//   1. kind → 两侧内存类型（实测，与 cudaMemcpy3D 的「按指针推断」**不同**）：
//        0 H2H → (HOST, HOST)          1 H2D → (HOST, DEVICE)
//        2 D2H → (DEVICE, HOST)        3 D2D → (DEVICE, DEVICE)
//        4 Default → **(UNIFIED, UNIFIED)** ← 不是按指针推断！原始指针值
//          （哪怕是宿主指针）直接进 Device 字段（Y28/A4 实测）。
//   2. HOST 类型 → 指针进 Host 字段、Device=0；DEVICE/UNIFIED → 指针进 Device
//      字段、Host=NULL（A1-A4 驱动侧读回实测）。
//   3. srcPtr.pitch → srcPitch；srcPtr.ysize → srcHeight；srcPos.{x,y,z} →
//      src{XInBytes,Y,Z}；extent.{width,height,depth} → {WidthInBytes,Height,
//      Depth}；srcPtr.xsize **丢弃**（CUDA_MEMCPY3D 无对应字段）。
//   4. 读回重建（GetParams）：ptr = (type==HOST) ? Host : (type==ARRAY ? Array
//      : Device)；pitch/height 原样；**xsize 恒 0**（实测）；kind 由两侧
//      memorytype 反推：(1,1)→0 (1,2)→1 (2,1)→2 (2,2)→3 (4,4)→4。
//
// ════════════════════════════════════════════════════════════════════════════
// 三、校验顺序（全部实测，SA-0063.md §3；「两个同时非法」的判据）
// ════════════════════════════════════════════════════════════════════════════
//
// 结构体 Add / Set / ExecSet（同一套，实测锚点见括号）：
//   ① graph==NULL / node==NULL / exec==NULL / params==NULL        → 1
//      （F1-F3 / C3 / C4 / X15 / R35）
//   ② extent.width==0 / height==0 / depth==0                      → 1
//      （P20 / P14 / P6；**先于 kind**：R3 badkind+W0→1，P10 badkind+D0→1）
//   ③ kind 越界（非 0..4）                                        → 21
//      （P11 / A5 / A99；**先于** 12 级：P12/P13；**后于** ②：R3/P10）
//   ④ 出参节点 NULL（仅 Add 有出参）                              → 1
//      （R6 / R17；**后于 kind**：R7 badkind+NULLout→21）
//   ⑤ 侧别：任一 array 非空，或任一 ptr 为空                      → 1
//      （G1-G4/ARR2/ARR3 array→1【驱动其实支持 array——R13——是 runtime 拒绝】；
//        P15/F10 无源→1；R12 无目的→1；F11 array+ptr 同设→1；
//        **后于 kind**：R2 badkind+NULLptrs→21）
//   ⑥ 每侧（先 src 后 dst）：depth>1 && ysize==0                  → 12
//      （P17 / C10 / Z 64 0 0 1 2）
//      (height>1 || depth>1) && pitch<width                       → 12
//      （P4 / Y25 / Y26 / Z 0 32 2 2 1 / Z 64 32 1 2 1）
//   ⑦ 其余交给驱动（直通天然一致）：
//      ysize!=0 && ysize<height                                   → 1（驱动拒）
//        （Z 64 64 1 2 1 → 1；DV 64 1 64 2 1 → 1）
//      height==1 && depth==1 && 0<pitch<width                     → 1（驱动拒）
//        （P2 / Z 0 32 1 1 1 / Z 64 16 1 1 1；DV6 → 1）
//      kind 说 DEVICE 但指针是宿主（或反之——HOST 字段收任何指针）→ 1（驱动拒）
//        （P21 / A 1 0 0 → 1；DV0 → 1；DV1 dev-ptr-in-HOST → 0）
//      numDeps>0 && deps==NULL                                    → 1（驱动拒，F9）
//
// 1D Add / Set1D / ExecSet1D（便利封装，实测锚点见括号）：
//   ① graph==NULL（Add）/ node==NULL（Set/Exec）/ exec==NULL       → 1
//   ② count==0                                                     → 1
//      （B / F7 / F8 / Y34 / X9；**先于 kind**：F7 count0+badkind→1）
//   ③ kind 越界                                                    → 21
//      （R14 / Y30 / Y33 / X17；**先于 node**：E7 badkind+NULLnode→21）
//   ④ dst==NULL / src==NULL                                        → 1
//      （R15 / R16 / Y35 / X9；**后于 kind**：F6 → 21）
//   ⑤ 出参节点 NULL（仅 Add）                                      → 1（R17）
//   1D 封装拼出的参数恒为 {extent=(count,1,1), pitch=0, ysize=0, pos=0}
//   → ⑥ 的 12 级规则在 1D 下恒不触发（height==1&&depth==1）。
//
// FromSymbol/ToSymbol（6 个，实测锚点见括号）：
//   **符号解析先于一切**：未注册符号（NULL / 0x1234 / 宿主指针 / 设备指针）
//   一律 13（cudaErrorInvalidSymbol），kind 越界 / graph==NULL / node==NULL /
//   exec==NULL 都压不住它（D 系列全 13；R41/R42/R44 全 13；F12-F15 全 13）。
//   → 显式转发后这条「最先」天然成立（我们就是官方那份在算）。
//
// ════════════════════════════════════════════════════════════════════════════
// 四、驱动 API 全部 dlsym（硬约束，与 graph_lifecycle.cc 相同）
// ════════════════════════════════════════════════════════════════════════════
//
// 构建期**绝不**引用 cuGraph*Memcpy* —— 那会给产物新增 `NEEDED
// libcuda.so.1` → 违反 ADR-002。运行时 dlopen("libcuda.so.1") + dlsym，
// 进程内只解析一次。**每个驱动入口单独判空**（猜名字会静默拿到 nullptr ——
// stage2-batches.md §3 第 23 条坑）。
//
// ── 错误码映射 ─────────────────────────────────────────────────────────────
//
// 驱动的 CUresult 与 runtime 的 cudaError_t 数值上这一族可能返回的是逐个相同
// 的（实测：驱动 1 → 官方 1；0 → 0）。12/13/21 是 **runtime 侧**自产的码
// （驱动没有对应物 —— 12 由我们的 ⑥ 产生，13 由转发的官方产生，21 由我们的
// ③ 产生）。→ static_assert 把数值对齐变成编译期事实。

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
#include "libcudart/graph/graph_a3a.h"
#include "opencuda/opencuda_forward_template.h"

namespace {

// ── 驱动 API 的函数指针类型（自己写，不依赖 cuda.h 的宏）──────────────────
//
// ⚠ cuda.h 里 cuGraph* 一批入口会被版本重命名宏改写（cuda.h:140-245）。
// 实测这 4 个 Memcpy 入口**不在**重命名表里、导出表里也**没有 _v2** →
// dlsym 用基名。我们仍自己写类型 + 字符串 dlsym，完全不受宏影响。
using DriverGraphAddMemcpyNodeFn =
    CUresult (*)(CUgraphNode*, CUgraph, const CUgraphNode*, size_t, const CUDA_MEMCPY3D*,
                 CUcontext);
using DriverGraphMemcpyNodeGetParamsFn = CUresult (*)(CUgraphNode, CUDA_MEMCPY3D*);
using DriverGraphMemcpyNodeSetParamsFn = CUresult (*)(CUgraphNode, const CUDA_MEMCPY3D*);
using DriverGraphExecMemcpyNodeSetParamsFn =
    CUresult (*)(CUgraphExec, CUgraphNode, const CUDA_MEMCPY3D*, CUcontext);

// 驱动 API 的入口集合（全部 dlsym，构建期不链接）。
struct DriverGraphA3aApi {
  DriverGraphAddMemcpyNodeFn graph_add_memcpy_node = nullptr;
  DriverGraphMemcpyNodeGetParamsFn graph_memcpy_node_get_params = nullptr;
  DriverGraphMemcpyNodeSetParamsFn graph_memcpy_node_set_params = nullptr;
  DriverGraphExecMemcpyNodeSetParamsFn graph_exec_memcpy_node_set_params = nullptr;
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
const DriverGraphA3aApi& GetDriverApi() {
  static DriverGraphA3aApi api;
  static std::once_flag once;
  std::call_once(once, []() {
    void* handle = DriverHandle();
    if (handle == nullptr) {
      return;
    }
    api.graph_add_memcpy_node = reinterpret_cast<DriverGraphAddMemcpyNodeFn>(
        dlsym(handle, "cuGraphAddMemcpyNode"));
    api.graph_memcpy_node_get_params =
        reinterpret_cast<DriverGraphMemcpyNodeGetParamsFn>(
            dlsym(handle, "cuGraphMemcpyNodeGetParams"));
    api.graph_memcpy_node_set_params =
        reinterpret_cast<DriverGraphMemcpyNodeSetParamsFn>(
            dlsym(handle, "cuGraphMemcpyNodeSetParams"));
    api.graph_exec_memcpy_node_set_params =
        reinterpret_cast<DriverGraphExecMemcpyNodeSetParamsFn>(
            dlsym(handle, "cuGraphExecMemcpyNodeSetParams"));
    api.ok = api.graph_add_memcpy_node != nullptr &&
             api.graph_memcpy_node_get_params != nullptr &&
             api.graph_memcpy_node_set_params != nullptr &&
             api.graph_exec_memcpy_node_set_params != nullptr;
  });
  return api;
}

// ── CUresult → cudaError_t ──────────────────────────────────────────────────
//
// 与 graph_lifecycle.cc 的 ToCudaError 同一套（数值逐个相同 → static_assert
// 钉死）。last-error 写点：S2 一切同步失败都写 / S3 成功 no-op。
static_assert(static_cast<int>(CUDA_SUCCESS) == static_cast<int>(cudaSuccess),
              "CUDA_SUCCESS 必须与 cudaSuccess 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_VALUE) ==
                  static_cast<int>(cudaErrorInvalidValue),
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
// runtime 侧自产码的数值契约（驱动没有对应物；换了 CUDA 版本漂了就是编译错误）。
static_assert(static_cast<int>(cudaErrorInvalidValue) == 1, "cudaErrorInvalidValue == 1");
static_assert(static_cast<int>(cudaErrorInvalidPitchValue) == 12,
              "cudaErrorInvalidPitchValue == 12");
static_assert(static_cast<int>(cudaErrorInvalidSymbol) == 13, "cudaErrorInvalidSymbol == 13");
static_assert(static_cast<int>(cudaErrorInvalidMemcpyDirection) == 21,
              "cudaErrorInvalidMemcpyDirection == 21");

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
// 五、布局钉死（换 CUDA 版本时若布局漂了，编译期就报错）
//
// 数值来源：CUDA 13.0 头文件 + 编译期 offsetof 实测转储
// （docs/reports/surface/SA-0063.md §2 有完整转储）。
// ════════════════════════════════════════════════════════════════════════════

// 不透明句柄：runtime 与 driver 必须是**同一个类型** → 可以直接互传
// （graph_lifecycle.cc 在它的 TU 里也钉了一遍 —— static_assert 跨 TU 不可见，
// 每个 TU 各自钉）。
static_assert(std::is_same<cudaGraph_t, CUgraph>::value,
              "cudaGraph_t 必须就是 CUgraph（同一个不透明指针类型）");
static_assert(std::is_same<cudaGraphExec_t, CUgraphExec>::value,
              "cudaGraphExec_t 必须就是 CUgraphExec（同一个不透明指针类型）");
static_assert(std::is_same<cudaGraphNode_t, CUgraphNode>::value,
              "cudaGraphNode_t 必须就是 CUgraphNode（同一个不透明指针类型）");

// ── cudaMemcpy3DParms（runtime 侧，本批 7 个直通符号的入参/出参）──────────
static_assert(sizeof(cudaMemcpy3DParms) == 160, "cudaMemcpy3DParms 必须 160 字节");
static_assert(offsetof(cudaMemcpy3DParms, srcArray) == 0, "srcArray 偏移必须为 0");
static_assert(offsetof(cudaMemcpy3DParms, srcPos) == 8, "srcPos 偏移必须为 8");
static_assert(offsetof(cudaMemcpy3DParms, srcPtr) == 32, "srcPtr 偏移必须为 32");
static_assert(offsetof(cudaMemcpy3DParms, dstArray) == 64, "dstArray 偏移必须为 64");
static_assert(offsetof(cudaMemcpy3DParms, dstPos) == 72, "dstPos 偏移必须为 72");
static_assert(offsetof(cudaMemcpy3DParms, dstPtr) == 96, "dstPtr 偏移必须为 96");
static_assert(offsetof(cudaMemcpy3DParms, extent) == 128, "extent 偏移必须为 128");
static_assert(offsetof(cudaMemcpy3DParms, kind) == 152, "kind 偏移必须为 152");

// 内嵌小结构体（cudaMemcpy3DParms 的字段类型）：
static_assert(sizeof(cudaPos) == 24, "cudaPos 必须 24 字节");
static_assert(offsetof(cudaPos, x) == 0 && offsetof(cudaPos, y) == 8 &&
                  offsetof(cudaPos, z) == 16,
              "cudaPos 字段偏移必须为 0/8/16");
static_assert(sizeof(cudaPitchedPtr) == 32, "cudaPitchedPtr 必须 32 字节");
static_assert(offsetof(cudaPitchedPtr, ptr) == 0 && offsetof(cudaPitchedPtr, pitch) == 8 &&
                  offsetof(cudaPitchedPtr, xsize) == 16 &&
                  offsetof(cudaPitchedPtr, ysize) == 24,
              "cudaPitchedPtr 字段偏移必须为 0/8/16/24");
static_assert(sizeof(cudaExtent) == 24, "cudaExtent 必须 24 字节");
static_assert(offsetof(cudaExtent, width) == 0 && offsetof(cudaExtent, height) == 8 &&
                  offsetof(cudaExtent, depth) == 16,
              "cudaExtent 字段偏移必须为 0/8/16");

// ── CUDA_MEMCPY3D（驱动侧，直传的载体）────────────────────────────────────
static_assert(sizeof(CUDA_MEMCPY3D) == 200, "CUDA_MEMCPY3D 必须 200 字节");
static_assert(offsetof(CUDA_MEMCPY3D, srcXInBytes) == 0, "srcXInBytes 偏移必须为 0");
static_assert(offsetof(CUDA_MEMCPY3D, srcY) == 8, "srcY 偏移必须为 8");
static_assert(offsetof(CUDA_MEMCPY3D, srcZ) == 16, "srcZ 偏移必须为 16");
static_assert(offsetof(CUDA_MEMCPY3D, srcLOD) == 24, "srcLOD 偏移必须为 24");
static_assert(offsetof(CUDA_MEMCPY3D, srcMemoryType) == 32, "srcMemoryType 偏移必须为 32");
static_assert(offsetof(CUDA_MEMCPY3D, srcHost) == 40, "srcHost 偏移必须为 40");
static_assert(offsetof(CUDA_MEMCPY3D, srcDevice) == 48, "srcDevice 偏移必须为 48");
static_assert(offsetof(CUDA_MEMCPY3D, srcArray) == 56, "srcArray 偏移必须为 56");
static_assert(offsetof(CUDA_MEMCPY3D, reserved0) == 64, "reserved0 偏移必须为 64");
static_assert(offsetof(CUDA_MEMCPY3D, srcPitch) == 72, "srcPitch 偏移必须为 72");
static_assert(offsetof(CUDA_MEMCPY3D, srcHeight) == 80, "srcHeight 偏移必须为 80");
static_assert(offsetof(CUDA_MEMCPY3D, dstXInBytes) == 88, "dstXInBytes 偏移必须为 88");
static_assert(offsetof(CUDA_MEMCPY3D, dstY) == 96, "dstY 偏移必须为 88+8=96");
static_assert(offsetof(CUDA_MEMCPY3D, dstZ) == 104, "dstZ 偏移必须为 104");
static_assert(offsetof(CUDA_MEMCPY3D, dstLOD) == 112, "dstLOD 偏移必须为 112");
static_assert(offsetof(CUDA_MEMCPY3D, dstMemoryType) == 120, "dstMemoryType 偏移必须为 120");
static_assert(offsetof(CUDA_MEMCPY3D, dstHost) == 128, "dstHost 偏移必须为 128");
static_assert(offsetof(CUDA_MEMCPY3D, dstDevice) == 136, "dstDevice 偏移必须为 136");
static_assert(offsetof(CUDA_MEMCPY3D, dstArray) == 144, "dstArray 偏移必须为 144");
static_assert(offsetof(CUDA_MEMCPY3D, reserved1) == 152, "reserved1 偏移必须为 152");
static_assert(offsetof(CUDA_MEMCPY3D, dstPitch) == 160, "dstPitch 偏移必须为 160");
static_assert(offsetof(CUDA_MEMCPY3D, dstHeight) == 168, "dstHeight 偏移必须为 168");
static_assert(offsetof(CUDA_MEMCPY3D, WidthInBytes) == 176, "WidthInBytes 偏移必须为 176");
static_assert(offsetof(CUDA_MEMCPY3D, Height) == 184, "Height 偏移必须为 184");
static_assert(offsetof(CUDA_MEMCPY3D, Depth) == 192, "Depth 偏移必须为 192");

// ── 任务书要求钉死的另一对：cudaMemcpyNodeParams ↔ CUDA_MEMCPY_NODE_PARAMS ──
// （这对服务的是 cudaGraphAddNode 泛型路径 —— SA-0056 已钉联合体本身；这里
//   按任务书 §七.4 把两个结构体各自的布局也钉死。**版本比对**：两对的
//   copyParams 都在偏移 16（runtime 侧 flags(4)+reserved[3](12)，驱动侧
//   flags(4)+reserved(4)+copyCtx(8)）—— 这是两对结构体之间唯一的对应关系。）
static_assert(sizeof(cudaMemcpyNodeParams) == 176, "cudaMemcpyNodeParams 必须 176 字节");
static_assert(offsetof(cudaMemcpyNodeParams, flags) == 0, "flags 偏移必须为 0");
static_assert(offsetof(cudaMemcpyNodeParams, reserved) == 4, "reserved 偏移必须为 4");
static_assert(offsetof(cudaMemcpyNodeParams, copyParams) == 16,
              "cudaMemcpyNodeParams.copyParams 偏移必须为 16");
static_assert(sizeof(CUDA_MEMCPY_NODE_PARAMS) == 216, "CUDA_MEMCPY_NODE_PARAMS 必须 216 字节");
static_assert(offsetof(CUDA_MEMCPY_NODE_PARAMS, flags) == 0, "flags 偏移必须为 0");
static_assert(offsetof(CUDA_MEMCPY_NODE_PARAMS, reserved) == 4, "reserved 偏移必须为 4");
static_assert(offsetof(CUDA_MEMCPY_NODE_PARAMS, copyCtx) == 8, "copyCtx 偏移必须为 8");
static_assert(offsetof(CUDA_MEMCPY_NODE_PARAMS, copyParams) == 16,
              "CUDA_MEMCPY_NODE_PARAMS.copyParams 偏移必须为 16");
// 版本比对：两对的 copyParams 同偏移（16）→ 若未来某个版本只动一侧的
// 前置字段，上面的逐字段断言会先炸。
static_assert(offsetof(cudaMemcpyNodeParams, copyParams) ==
                  offsetof(CUDA_MEMCPY_NODE_PARAMS, copyParams),
              "两对结构体的 copyParams 必须同偏移（版本比对锚点）");

// ── 枚举值契约 ─────────────────────────────────────────────────────────────
static_assert(sizeof(cudaMemcpyKind) == 4 && sizeof(CUmemorytype) == 4,
              "cudaMemcpyKind 与 CUmemorytype 必须同尺寸（都是 int 底层）");
static_assert(static_cast<int>(cudaMemcpyHostToHost) == 0, "H2H == 0");
static_assert(static_cast<int>(cudaMemcpyHostToDevice) == 1, "H2D == 1");
static_assert(static_cast<int>(cudaMemcpyDeviceToHost) == 2, "D2H == 2");
static_assert(static_cast<int>(cudaMemcpyDeviceToDevice) == 3, "D2D == 3");
static_assert(static_cast<int>(cudaMemcpyDefault) == 4, "Default == 4");
static_assert(static_cast<int>(CU_MEMORYTYPE_HOST) == 1, "CU_MEMORYTYPE_HOST == 1");
static_assert(static_cast<int>(CU_MEMORYTYPE_DEVICE) == 2, "CU_MEMORYTYPE_DEVICE == 2");
static_assert(static_cast<int>(CU_MEMORYTYPE_ARRAY) == 3, "CU_MEMORYTYPE_ARRAY == 3");
static_assert(static_cast<int>(CU_MEMORYTYPE_UNIFIED) == 4, "CU_MEMORYTYPE_UNIFIED == 4");

// ── ABI 守卫：13 个入口的**参数类型**必须与官方声明逐字一致 ────────────────
//
// 抄错字段就是**编译错误**，不会变成静默的 ABI 漂移（任务书 §七.4）。
static_assert(std::is_same<decltype(&::cudaGraphAddMemcpyNode),
                           cudaError_t (*)(cudaGraphNode_t*, cudaGraph_t,
                                           const cudaGraphNode_t*, size_t,
                                           const struct cudaMemcpy3DParms*)>::value,
              "cudaGraphAddMemcpyNode 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphAddMemcpyNode1D),
                           cudaError_t (*)(cudaGraphNode_t*, cudaGraph_t,
                                           const cudaGraphNode_t*, size_t, void*,
                                           const void*, size_t,
                                           enum cudaMemcpyKind)>::value,
              "cudaGraphAddMemcpyNode1D 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphAddMemcpyNodeToSymbol),
                           cudaError_t (*)(cudaGraphNode_t*, cudaGraph_t,
                                           const cudaGraphNode_t*, size_t, const void*,
                                           const void*, size_t, size_t,
                                           enum cudaMemcpyKind)>::value,
              "cudaGraphAddMemcpyNodeToSymbol 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphAddMemcpyNodeFromSymbol),
                           cudaError_t (*)(cudaGraphNode_t*, cudaGraph_t,
                                           const cudaGraphNode_t*, size_t, void*,
                                           const void*, size_t, size_t,
                                           enum cudaMemcpyKind)>::value,
              "cudaGraphAddMemcpyNodeFromSymbol 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphMemcpyNodeGetParams),
                           cudaError_t (*)(cudaGraphNode_t,
                                           struct cudaMemcpy3DParms*)>::value,
              "cudaGraphMemcpyNodeGetParams 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphMemcpyNodeSetParams),
                           cudaError_t (*)(cudaGraphNode_t,
                                           const struct cudaMemcpy3DParms*)>::value,
              "cudaGraphMemcpyNodeSetParams 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphMemcpyNodeSetParamsToSymbol),
                           cudaError_t (*)(cudaGraphNode_t, const void*, const void*, size_t,
                                           size_t, enum cudaMemcpyKind)>::value,
              "cudaGraphMemcpyNodeSetParamsToSymbol 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphMemcpyNodeSetParamsFromSymbol),
                           cudaError_t (*)(cudaGraphNode_t, void*, const void*, size_t, size_t,
                                           enum cudaMemcpyKind)>::value,
              "cudaGraphMemcpyNodeSetParamsFromSymbol 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphMemcpyNodeSetParams1D),
                           cudaError_t (*)(cudaGraphNode_t, void*, const void*, size_t,
                                           enum cudaMemcpyKind)>::value,
              "cudaGraphMemcpyNodeSetParams1D 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphExecMemcpyNodeSetParams),
                           cudaError_t (*)(cudaGraphExec_t, cudaGraphNode_t,
                                           const struct cudaMemcpy3DParms*)>::value,
              "cudaGraphExecMemcpyNodeSetParams 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphExecMemcpyNodeSetParamsToSymbol),
                           cudaError_t (*)(cudaGraphExec_t, cudaGraphNode_t, const void*,
                                           const void*, size_t, size_t,
                                           enum cudaMemcpyKind)>::value,
              "cudaGraphExecMemcpyNodeSetParamsToSymbol 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphExecMemcpyNodeSetParamsFromSymbol),
                           cudaError_t (*)(cudaGraphExec_t, cudaGraphNode_t, void*,
                                           const void*, size_t, size_t,
                                           enum cudaMemcpyKind)>::value,
              "cudaGraphExecMemcpyNodeSetParamsFromSymbol 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphExecMemcpyNodeSetParams1D),
                           cudaError_t (*)(cudaGraphExec_t, cudaGraphNode_t, void*,
                                           const void*, size_t,
                                           enum cudaMemcpyKind)>::value,
              "cudaGraphExecMemcpyNodeSetParams1D 的参数类型必须与官方声明逐字一致");

// ── 通用小工具 ──────────────────────────────────────────────────────────────

// kind 是否合法（0..4）。越界 → cudaErrorInvalidMemcpyDirection（21，实测）。
bool KindIsValid(cudaMemcpyKind kind) {
  switch (kind) {
    case cudaMemcpyHostToHost:
    case cudaMemcpyHostToDevice:
    case cudaMemcpyDeviceToHost:
    case cudaMemcpyDeviceToDevice:
    case cudaMemcpyDefault:
      return true;
    default:
      return false;
  }
}

// 结构体参数的 ②③⑤⑥ 级校验（①④ 由各入口自己查 —— 见文件头 §三 的顺序表）。
// 返回 cudaSuccess 表示通过，否则返回要原样返回的错误码。
cudaError_t ValidateStructMemcpyParms(const cudaMemcpy3DParms& p) {
  // ② 零维度 → 1（先于 kind：R3/P10 实测）。
  if (p.extent.width == 0) {
    return cudaErrorInvalidValue;
  }
  if (p.extent.height == 0) {
    return cudaErrorInvalidValue;
  }
  if (p.extent.depth == 0) {
    return cudaErrorInvalidValue;
  }
  // ③ kind 越界 → 21（先于 12 级：P12/P13；后于 ②：R3/P10）。
  if (!KindIsValid(p.kind)) {
    return cudaErrorInvalidMemcpyDirection;
  }
  // ⑤ 侧别 → 1：
  //    array 一律拒绝（实测 runtime → 1；驱动其实支持 —— R13 —— 这是
  //    runtime 层的限制，G1-G4/ARR2/ARR3 全 kind 实测）。
  //    任一侧 ptr 为空 → 1（P15/F10/R12；F11 array+ptr 同设也被 array 规则覆盖）。
  if (p.srcArray != nullptr || p.dstArray != nullptr) {
    return cudaErrorInvalidValue;
  }
  if (p.srcPtr.ptr == nullptr || p.dstPtr.ptr == nullptr) {
    return cudaErrorInvalidValue;
  }
  // ⑥ 每侧（先 src 后 dst —— Y26 实测 dst 侧违规也报 12）的 12 级规则：
  //    R12a: depth>1 && ysize==0            → 12（P17/C10）
  //    R12b: (height>1||depth>1) && pitch<width → 12（P4/Y25/Y26）
  //    ⚠ height==1&&depth==1 时 0<pitch<width **不在这里查** —— 实测它落到
  //      驱动被拒为 1（P2/Z 0 32 1 1 1；DV6），直通天然一致。
  const size_t width = p.extent.width;
  if (p.extent.depth > 1 && p.srcPtr.ysize == 0) {
    return cudaErrorInvalidPitchValue;
  }
  if ((p.extent.height > 1 || p.extent.depth > 1) && p.srcPtr.pitch < width) {
    return cudaErrorInvalidPitchValue;
  }
  if (p.extent.depth > 1 && p.dstPtr.ysize == 0) {
    return cudaErrorInvalidPitchValue;
  }
  if ((p.extent.height > 1 || p.extent.depth > 1) && p.dstPtr.pitch < width) {
    return cudaErrorInvalidPitchValue;
  }
  return cudaSuccess;
}

// cudaMemcpy3DParms → CUDA_MEMCPY3D（转换规则全部实测，见文件头 §二）。
CUDA_MEMCPY3D ConvertMemcpyParms(const cudaMemcpy3DParms& p) {
  CUDA_MEMCPY3D c = {};
  // kind → 两侧内存类型（实测；Default → (UNIFIED, UNIFIED)，**不是**按指针
  // 推断 —— 与 cudaMemcpy3D 的行为不同，Y28/A4 实测）。
  CUmemorytype src_type;
  CUmemorytype dst_type;
  switch (p.kind) {
    case cudaMemcpyHostToHost:
      src_type = CU_MEMORYTYPE_HOST;
      dst_type = CU_MEMORYTYPE_HOST;
      break;
    case cudaMemcpyHostToDevice:
      src_type = CU_MEMORYTYPE_HOST;
      dst_type = CU_MEMORYTYPE_DEVICE;
      break;
    case cudaMemcpyDeviceToHost:
      src_type = CU_MEMORYTYPE_DEVICE;
      dst_type = CU_MEMORYTYPE_HOST;
      break;
    case cudaMemcpyDeviceToDevice:
      src_type = CU_MEMORYTYPE_DEVICE;
      dst_type = CU_MEMORYTYPE_DEVICE;
      break;
    default:  // cudaMemcpyDefault（4）—— 越界值已在 Validate 里被拦下。
      src_type = CU_MEMORYTYPE_UNIFIED;
      dst_type = CU_MEMORYTYPE_UNIFIED;
      break;
  }
  // 源侧：HOST → Host 字段；DEVICE/UNIFIED → Device 字段（原始指针值，
  // 实测含宿主指针 —— Y28/A4）。array 已在 Validate 里拒绝 → 恒 NULL。
  c.srcMemoryType = src_type;
  c.srcHost = (src_type == CU_MEMORYTYPE_HOST) ? p.srcPtr.ptr : nullptr;
  c.srcDevice =
      (src_type == CU_MEMORYTYPE_HOST) ? 0 : reinterpret_cast<CUdeviceptr>(p.srcPtr.ptr);
  c.srcArray = nullptr;
  c.reserved0 = nullptr;
  c.srcPitch = p.srcPtr.pitch;
  c.srcHeight = p.srcPtr.ysize;
  c.srcXInBytes = p.srcPos.x;
  c.srcY = p.srcPos.y;
  c.srcZ = p.srcPos.z;
  c.srcLOD = 0;
  // 目的侧：同上。
  c.dstMemoryType = dst_type;
  c.dstHost = (dst_type == CU_MEMORYTYPE_HOST) ? p.dstPtr.ptr : nullptr;
  c.dstDevice =
      (dst_type == CU_MEMORYTYPE_HOST) ? 0 : reinterpret_cast<CUdeviceptr>(p.dstPtr.ptr);
  c.dstArray = nullptr;
  c.reserved1 = nullptr;
  c.dstPitch = p.dstPtr.pitch;
  c.dstHeight = p.dstPtr.ysize;
  c.dstXInBytes = p.dstPos.x;
  c.dstY = p.dstPos.y;
  c.dstZ = p.dstPos.z;
  c.dstLOD = 0;
  c.WidthInBytes = p.extent.width;
  c.Height = p.extent.height;
  c.Depth = p.extent.depth;
  return c;
}

// 驱动侧 memorytype → 读回时 ptr 字段该填哪个（实测：HOST→Host；
// DEVICE/UNIFIED→Device；ARRAY→Array【不可测角落 —— runtime 的 Add 路径
// 拒绝 array，只有驱动直建的节点才会带上它；按字段语义填，记录在案】）。
void* SidePtrFromDriver(CUmemorytype type, const void* host, CUdeviceptr device,
                        CUarray array) {
  if (type == CU_MEMORYTYPE_HOST) {
    return const_cast<void*>(host);
  }
  if (type == CU_MEMORYTYPE_ARRAY) {
    return reinterpret_cast<void*>(array);
  }
  return reinterpret_cast<void*>(device);
}

// 两侧 memorytype → kind（读回重建，实测：(1,1)→0 (1,2)→1 (2,1)→2 (2,2)→3
// (4,4)→4。其余组合从 runtime 的 Add 路径**构造不出来**（UNIFIED 只来自
// Default 且两侧同型；array 被拒）→ 兜底 Default，记录在案）。
cudaMemcpyKind KindFromDriverTypes(CUmemorytype src, CUmemorytype dst) {
  if (src == CU_MEMORYTYPE_HOST && dst == CU_MEMORYTYPE_HOST) {
    return cudaMemcpyHostToHost;
  }
  if (src == CU_MEMORYTYPE_HOST && dst == CU_MEMORYTYPE_DEVICE) {
    return cudaMemcpyHostToDevice;
  }
  if (src == CU_MEMORYTYPE_DEVICE && dst == CU_MEMORYTYPE_HOST) {
    return cudaMemcpyDeviceToHost;
  }
  if (src == CU_MEMORYTYPE_DEVICE && dst == CU_MEMORYTYPE_DEVICE) {
    return cudaMemcpyDeviceToDevice;
  }
  return cudaMemcpyDefault;
}

// CUDA_MEMCPY3D → cudaMemcpy3DParms（GetParams 的读回重建；xsize 恒 0 ——
// 实测，CUDA_MEMCPY3D 没有对应字段）。
void ReconstructMemcpyParms(const CUDA_MEMCPY3D& c, cudaMemcpy3DParms* out) {
  out->srcArray = (c.srcMemoryType == CU_MEMORYTYPE_ARRAY)
                      ? reinterpret_cast<cudaArray_t>(c.srcArray)
                      : nullptr;
  out->srcPos.x = c.srcXInBytes;
  out->srcPos.y = c.srcY;
  out->srcPos.z = c.srcZ;
  out->srcPtr.ptr = SidePtrFromDriver(c.srcMemoryType, c.srcHost, c.srcDevice, c.srcArray);
  out->srcPtr.pitch = c.srcPitch;
  out->srcPtr.xsize = 0;
  out->srcPtr.ysize = c.srcHeight;
  out->dstArray = (c.dstMemoryType == CU_MEMORYTYPE_ARRAY)
                      ? reinterpret_cast<cudaArray_t>(c.dstArray)
                      : nullptr;
  out->dstPos.x = c.dstXInBytes;
  out->dstPos.y = c.dstY;
  out->dstPos.z = c.dstZ;
  out->dstPtr.ptr = SidePtrFromDriver(c.dstMemoryType, c.dstHost, c.dstDevice, c.dstArray);
  out->dstPtr.pitch = c.dstPitch;
  out->dstPtr.xsize = 0;
  out->dstPtr.ysize = c.dstHeight;
  out->extent.width = c.WidthInBytes;
  out->extent.height = c.Height;
  out->extent.depth = c.Depth;
  out->kind = KindFromDriverTypes(c.srcMemoryType, c.dstMemoryType);
}

// 1D 便利封装 → cudaMemcpy3DParms（实测等价形态：extent=(count,1,1)，
// pitch/xsize/ysize/pos 全 0 —— B/B2 读回对比实测）。
cudaMemcpy3DParms MakeParms1D(void* dst, const void* src, size_t count,
                              cudaMemcpyKind kind) {
  cudaMemcpy3DParms p = {};
  p.srcPtr.ptr = const_cast<void*>(src);
  p.dstPtr.ptr = dst;
  p.extent.width = count;
  p.extent.height = 1;
  p.extent.depth = 1;
  p.kind = kind;
  return p;
}

// ── 观测钩子的计数 ──────────────────────────────────────────────────────────
std::atomic<uint64_t>& LocalCallCounter() {
  static std::atomic<uint64_t>* counter = new std::atomic<uint64_t>(0);
  return *counter;
}

}  // namespace

namespace opencuda {
namespace cudart {

uint64_t GraphA3aLocalCallCount() {
  return LocalCallCounter().load(std::memory_order_relaxed);
}

}  // namespace cudart
}  // namespace opencuda

// ════════════════════════════════════════════════════════════════════════════
// A 组 · 7 个非符号符号：驱动直通 + 实测校验
// ════════════════════════════════════════════════════════════════════════════

// ── cudaGraphAddMemcpyNode ──────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:9785）：按 cudaMemcpy3DParms 往图里加 memcpy
// 节点。校验顺序见文件头 §三（①graph/params → ②零维度 → ③kind → ④出参 →
// ⑤侧别 → ⑥12 级 → ⑦驱动）。
extern "C" cudaError_t cudaGraphAddMemcpyNode(cudaGraphNode_t *pGraphNode, cudaGraph_t graph, const cudaGraphNode_t *pDependencies, size_t numDependencies, const struct cudaMemcpy3DParms *pCopyParams) {
  OPENCUDA_RECORD_LOCAL(cudaGraphAddMemcpyNode);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA3aApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // ① graph / params NULL → 1（F1-F3）。
  if (graph == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  if (pCopyParams == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  // ②③⑤⑥（顺序实测；② 先于 ③ 先于 ⑤ 先于 ⑥）。
  const cudaError_t v = ValidateStructMemcpyParms(*pCopyParams);
  if (v != cudaSuccess) {
    OC_RETURN_ERR(v);
  }
  // ④ 出参节点 NULL → 1（R6；后于 kind：R7）。
  if (pGraphNode == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  const CUDA_MEMCPY3D copy = ConvertMemcpyParms(*pCopyParams);
  // ⑦ 驱动直通（ctx=NULL = 当前上下文 —— H/Y28 实测；deps/numDeps 原样透传，
  // numDeps>0 && deps==NULL 由驱动拒为 1（F9））。
  return ToCudaError(api.graph_add_memcpy_node(
      reinterpret_cast<CUgraphNode*>(pGraphNode), reinterpret_cast<CUgraph>(graph),
      reinterpret_cast<const CUgraphNode*>(pDependencies), numDependencies, &copy, nullptr));
}

// ── cudaGraphAddMemcpyNode1D ────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:9981）：1D 便利封装。实测等价于结构体形态
// {extent=(count,1,1), 其余 0}（B/B2 读回对比）→ 拼参数后走同一条路。
// 校验顺序：①graph → ②count==0 → ③kind → ④dst/src → ⑤出参（F7/F6/R14-R18）。
extern "C" cudaError_t cudaGraphAddMemcpyNode1D(cudaGraphNode_t *pGraphNode, cudaGraph_t graph, const cudaGraphNode_t *pDependencies, size_t numDependencies, void* dst, const void* src, size_t count, enum cudaMemcpyKind kind) {
  OPENCUDA_RECORD_LOCAL(cudaGraphAddMemcpyNode1D);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA3aApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (graph == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  // ② count==0 → 1（B/F7/F8；先于 kind：F7）。
  if (count == 0) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  // ③ kind 越界 → 21（R14/Y30；先于 dst/src：F6 → 21）。
  if (!KindIsValid(kind)) {
    OC_RETURN_ERR(cudaErrorInvalidMemcpyDirection);
  }
  // ④ dst / src NULL → 1（R15/R16）。
  if (dst == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  if (src == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  // ⑤ 出参节点 NULL → 1（R17）。
  if (pGraphNode == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  const cudaMemcpy3DParms p = MakeParms1D(dst, src, count, kind);
  const CUDA_MEMCPY3D copy = ConvertMemcpyParms(p);
  return ToCudaError(api.graph_add_memcpy_node(
      reinterpret_cast<CUgraphNode*>(pGraphNode), reinterpret_cast<CUgraph>(graph),
      reinterpret_cast<const CUgraphNode*>(pDependencies), numDependencies, &copy, nullptr));
}

// ── cudaGraphMemcpyNodeGetParams ────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:10013）：读回 memcpy 节点的参数。
// ① node NULL → 1（R37）；② 出参 NULL → 1（C5）；驱动读 CUDA_MEMCPY3D 后
// 按实测规则重建 cudaMemcpy3DParms（§二.4：xsize 恒 0；kind 由 memorytype
// 反推）。出参**整体覆写**（重建语义 —— 官方读回也是全量重建，xsize=0 即
// 证据；§9.2.1 第 5 条的「原样透传」针对的是驱动不写出参的场景，这里驱动
// 成功即写出全量）。
extern "C" cudaError_t cudaGraphMemcpyNodeGetParams(cudaGraphNode_t node, struct cudaMemcpy3DParms *pNodeParams) {
  OPENCUDA_RECORD_LOCAL(cudaGraphMemcpyNodeGetParams);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA3aApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (node == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  if (pNodeParams == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  CUDA_MEMCPY3D copy = {};
  const CUresult rc =
      api.graph_memcpy_node_get_params(reinterpret_cast<CUgraphNode>(node), &copy);
  if (rc != CUDA_SUCCESS) {
    return ToCudaError(rc);
  }
  ReconstructMemcpyParms(copy, pNodeParams);
  return ToCudaError(rc);
}

// ── cudaGraphMemcpyNodeSetParams ────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:10040）：改节点参数。校验与 Add 同套（无出参
// 级）：①node/params NULL → 1（C4/C3）；②③⑤⑥ 同 Add（ST11/ST12/C2/C7 锚点；
// 失败时节点保留旧参数 —— C2/C7 实测，我们的校验在驱动调用之前 → 天然保留）。
extern "C" cudaError_t cudaGraphMemcpyNodeSetParams(cudaGraphNode_t node, const struct cudaMemcpy3DParms *pNodeParams) {
  OPENCUDA_RECORD_LOCAL(cudaGraphMemcpyNodeSetParams);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA3aApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (node == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  if (pNodeParams == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  const cudaError_t v = ValidateStructMemcpyParms(*pNodeParams);
  if (v != cudaSuccess) {
    OC_RETURN_ERR(v);
  }
  const CUDA_MEMCPY3D copy = ConvertMemcpyParms(*pNodeParams);
  // 驱动侧 SetParams 是 2 参形态（无 ctx —— cuda.h:18893 实测）。
  return ToCudaError(
      api.graph_memcpy_node_set_params(reinterpret_cast<CUgraphNode>(node), &copy));
}

// ── cudaGraphMemcpyNodeSetParams1D ──────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:10171）：1D 便利封装。校验顺序：①node →
// ②count==0 → ③kind → ④dst/src（Y33/Y34/Y35 锚点）。
extern "C" cudaError_t cudaGraphMemcpyNodeSetParams1D(cudaGraphNode_t node, void* dst, const void* src, size_t count, enum cudaMemcpyKind kind) {
  OPENCUDA_RECORD_LOCAL(cudaGraphMemcpyNodeSetParams1D);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA3aApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (node == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  if (count == 0) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  if (!KindIsValid(kind)) {
    OC_RETURN_ERR(cudaErrorInvalidMemcpyDirection);
  }
  if (dst == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  if (src == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  const cudaMemcpy3DParms p = MakeParms1D(dst, src, count, kind);
  const CUDA_MEMCPY3D copy = ConvertMemcpyParms(p);
  return ToCudaError(
      api.graph_memcpy_node_set_params(reinterpret_cast<CUgraphNode>(node), &copy));
}

// ── cudaGraphExecMemcpyNodeSetParams ────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:11925）：改**可执行图**里 memcpy 节点的参数。
// 实测：合法参数下 launch 前/后都能改（ST1/ST7/ST9 → 0；E1/E9 当年的「失败」
// 全是我们探针参数 depth=0 所致，SA-0063.md §7 有完整澄清）。
// 校验顺序：①exec/node/params NULL → 1（X15/R35a）；②零维度 → 1（ST12）；
// ③kind → 21（ST11）；⑤⑥ 同 Add。
extern "C" cudaError_t cudaGraphExecMemcpyNodeSetParams(cudaGraphExec_t hGraphExec, cudaGraphNode_t node, const struct cudaMemcpy3DParms *pNodeParams) {
  OPENCUDA_RECORD_LOCAL(cudaGraphExecMemcpyNodeSetParams);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA3aApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (hGraphExec == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  if (node == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  if (pNodeParams == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  const cudaError_t v = ValidateStructMemcpyParms(*pNodeParams);
  if (v != cudaSuccess) {
    OC_RETURN_ERR(v);
  }
  const CUDA_MEMCPY3D copy = ConvertMemcpyParms(*pNodeParams);
  return ToCudaError(api.graph_exec_memcpy_node_set_params(
      reinterpret_cast<CUgraphExec>(hGraphExec), reinterpret_cast<CUgraphNode>(node), &copy,
      nullptr));
}

// ── cudaGraphExecMemcpyNodeSetParams1D ──────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:12104）：1D 便利封装。校验顺序：①count==0 →
// ②kind → ③exec/node → ④dst/src（X9/X17/E7/R34/R35b 锚点；E7 实测 kind
// 先于 node：badkind+NULLnode → 21）。
extern "C" cudaError_t cudaGraphExecMemcpyNodeSetParams1D(cudaGraphExec_t hGraphExec, cudaGraphNode_t node, void* dst, const void* src, size_t count, enum cudaMemcpyKind kind) {
  OPENCUDA_RECORD_LOCAL(cudaGraphExecMemcpyNodeSetParams1D);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA3aApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // ① count==0 → 1（X9；与 1D Add 同序：F7 实测 count 先于 kind）。
  if (count == 0) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  // ② kind 越界 → 21（X17；先于 node：E7）。
  if (!KindIsValid(kind)) {
    OC_RETURN_ERR(cudaErrorInvalidMemcpyDirection);
  }
  // ③ exec / node NULL → 1（R35b/R34）。
  if (hGraphExec == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  if (node == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  // ④ dst / src NULL → 1（X9）。
  if (dst == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  if (src == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  const cudaMemcpy3DParms p = MakeParms1D(dst, src, count, kind);
  const CUDA_MEMCPY3D copy = ConvertMemcpyParms(p);
  return ToCudaError(api.graph_exec_memcpy_node_set_params(
      reinterpret_cast<CUgraphExec>(hGraphExec), reinterpret_cast<CUgraphNode>(node), &copy,
      nullptr));
}

// ════════════════════════════════════════════════════════════════════════════
// B 组 · 6 个 FromSymbol/ToSymbol：显式转发（强定义 T + 实现体 = 转发）
// ════════════════════════════════════════════════════════════════════════════
//
// ── 为什么这 6 个不能自研（与 cudaGetSymbolAddress 同一依赖，论证复核过）──
//
//   symbol 参数是**主机侧的 device-global 变量桩地址**（nvcc 生成的 host stub
//   给的）。要把它翻译成设备全局地址，必须查 runtime **内部**的 fat-binary
//   登记表（__cudaRegisterFatBinary / __cudaRegisterFatBinaryEnd /
//   __cudaRegisterVar 建立 —— 声明在内部头 crt/host_runtime.h）。三条路
//   逐条判定（device_props_misc.cc 入口 10 的同一套判定，本批复核）：
//     ① 复刻注册表 → ❌ 等于复刻 runtime 内部记账；任何一处对不上都是
//        「静默改变行为」→ 比转发更糟（AGENTS.md §3.4 第 5 条）。
//     ② 驱动侧反查 → ❌ cuModuleGetGlobal 需要「模块句柄 + 符号名」，公开
//        API 里没有「地址 → 名字/模块」的反查（nm -D 复核过驱动导出表）。
//     ③ 自己解 → ❌ 循环依赖（解它也要先有注册表）。
//   → 与 cudaMemcpyToSymbol / cudaMemcpyFromSymbol（memory_copy.cc，SA-0009：
//     「M1 阶段只做转发」）和 cudaGetSymbolAddress / cudaGetSymbolSize
//     （device_props_misc.cc 入口 10/11）是**同一类符号**：依赖 runtime 内部
//     登记表 → 显式转发。
//
// ── 实测（SA-0063 探针 D 系列 / R41-R44，每场景独立进程）──────────────────
//   未注册符号（NULL / 0x1234 / 宿主指针 / 设备指针）× 全 kind（0..4,99）
//   → 一律 **13**（cudaErrorInvalidSymbol），不段错误；且**符号解析先于一
//   切**：graph=NULL（R44）/ node=NULL（R41）/ exec=NULL（R42）/ kind 越界
//   （F12/F15）/ count=0 / offset 任意 —— 全部压不住 13。
//   → 显式转发后这些码**天然一致**（我们就是官方那份在算）；成功路径
//     （注册过的合法符号）同样天然一致。
//
// ── 测试夹具限制（PM 决策，任务书 §五）────────────────────────────────────
//   纯 g++ 单测造不出合法的 device-global 符号（没有 nvcc 的 fat-binary
//   注册）→ 成功路径不进单测，记为已知限制；错误路径（本节）测全。
//   成功路径留给差分（若差分能造出合法符号）或未来的 nvcc 夹具批（PM 另排）。

// ── cudaGraphAddMemcpyNodeFromSymbol ────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:9913）：从设备符号往 dst 拷的节点。
// 文档口径：kind 只允许 D2H / D2D / Default（越界行为在「合法符号」下不可
// 测 —— 解析先失败为 13；转发后天然与官方一致）。
extern "C" cudaError_t cudaGraphAddMemcpyNodeFromSymbol(cudaGraphNode_t* pGraphNode, cudaGraph_t graph, const cudaGraphNode_t* pDependencies, size_t numDependencies, void* dst, const void* symbol, size_t count, size_t offset, enum cudaMemcpyKind kind) {
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return OPENCUDA_FORWARD_CUDA(cudaGraphAddMemcpyNodeFromSymbol, pGraphNode, graph,
                               pDependencies, numDependencies, dst, symbol, count, offset,
                               kind);
}

// ── cudaGraphAddMemcpyNodeToSymbol ──────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:9844）：往设备符号拷的节点。
// 文档口径：kind 只允许 H2D / D2D / Default（同上）。
extern "C" cudaError_t cudaGraphAddMemcpyNodeToSymbol(cudaGraphNode_t *pGraphNode, cudaGraph_t graph, const cudaGraphNode_t *pDependencies, size_t numDependencies, const void* symbol, const void* src, size_t count, size_t offset, enum cudaMemcpyKind kind) {
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return OPENCUDA_FORWARD_CUDA(cudaGraphAddMemcpyNodeToSymbol, pGraphNode, graph,
                               pDependencies, numDependencies, symbol, src, count, offset,
                               kind);
}

// ── cudaGraphMemcpyNodeSetParamsFromSymbol ──────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:10125）：把节点的参数改成「从设备符号拷」。
extern "C" cudaError_t cudaGraphMemcpyNodeSetParamsFromSymbol(cudaGraphNode_t node, void* dst, const void* symbol, size_t count, size_t offset, enum cudaMemcpyKind kind) {
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return OPENCUDA_FORWARD_CUDA(cudaGraphMemcpyNodeSetParamsFromSymbol, node, dst, symbol,
                               count, offset, kind);
}

// ── cudaGraphMemcpyNodeSetParamsToSymbol ────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:10079）：把节点的参数改成「往设备符号拷」。
extern "C" cudaError_t cudaGraphMemcpyNodeSetParamsToSymbol(cudaGraphNode_t node, const void* symbol, const void* src, size_t count, size_t offset, enum cudaMemcpyKind kind) {
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return OPENCUDA_FORWARD_CUDA(cudaGraphMemcpyNodeSetParamsToSymbol, node, symbol, src,
                               count, offset, kind);
}

// ── cudaGraphExecMemcpyNodeSetParamsFromSymbol ──────────────────────────────
//
// 官方声明（cuda_runtime_api.h:12043）：改可执行图里节点为「从设备符号拷」。
extern "C" cudaError_t cudaGraphExecMemcpyNodeSetParamsFromSymbol(cudaGraphExec_t hGraphExec, cudaGraphNode_t node, void* dst, const void* symbol, size_t count, size_t offset, enum cudaMemcpyKind kind) {
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return OPENCUDA_FORWARD_CUDA(cudaGraphExecMemcpyNodeSetParamsFromSymbol, hGraphExec, node,
                               dst, symbol, count, offset, kind);
}

// ── cudaGraphExecMemcpyNodeSetParamsToSymbol ────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:11980）：改可执行图里节点为「往设备符号拷」。
extern "C" cudaError_t cudaGraphExecMemcpyNodeSetParamsToSymbol(cudaGraphExec_t hGraphExec, cudaGraphNode_t node, const void* symbol, const void* src, size_t count, size_t offset, enum cudaMemcpyKind kind) {
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return OPENCUDA_FORWARD_CUDA(cudaGraphExecMemcpyNodeSetParamsToSymbol, hGraphExec, node,
                               symbol, src, count, offset, kind);
}

// ── 观测钩子（只读计数，不改行为） ──────────────────────────────────────────
//
// 单元测试用它证明「走的是本地路径」而不是「转发给官方」。
// 这个名字不以 `cuda` / `__cuda` 开头 → gen_forwarders.py 不会把它当成
// 「已实现的 CUDA 符号」（与 graph_lifecycle.cc 的钩子同一做法）。
extern "C" unsigned long long opencuda_cudart_graph_a3a_local_count(void) {
  return static_cast<unsigned long long>(::opencuda::cudart::GraphA3aLocalCallCount());
}
