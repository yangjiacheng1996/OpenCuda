// OpenCuda · 单元测试 · libcudart「图族 A3a：memcpy 节点家族」（13 个符号）
//
// 任务：T-m7-graph-a3a-memcpy-nodes · SA-0063
//
// ── 这一批在验证什么 ─────────────────────────────────────────────────────────
//
// 这一族**没有数值容差问题**（不搬字节做计算 —— 唯一的「搬」在 exec 数据
// 校验里，那是逐字节比对）→ 验收判据是**行为完全一致**：
//   * 返回码**逐字相等**（含全部错误路径与「两个参数同时非法」的校验顺序）；
//   * **round-trip**（任务书 §七.3）：AddMemcpyNode → GetParams == 构造
//     （xsize 归零 —— 实测重建语义）；SetParams 后再 GetParams == 新值；
//     1D 封装与结构体封装**等价**（读回逐字段相等，驱动侧 CUDA_MEMCPY3D
//     也逐字段相等）；
//   * **驱动侧等价**：两侧建的节点用驱动的 cuGraphMemcpyNodeGetParams 读回，
//     CUDA_MEMCPY3D 逐字段相等（证明转换规则一致，不只是返回码一致）。
//
// ── 验证策略：「同一进程、官方那侧 / 我们那侧、并排比对」 ────────────────────
//
// 与 test_cudart_graph_lifecycle.cc 同一手法：从**产物**（我们那份）与
// **改名副本**（官方那份）各 dlsym 一份，同一进程里对同一类输入各做一次 →
// 比对返回值与出参。⚠ 为什么必须用改名副本：见 cudart_test_support.h。
//
// ── FromSymbol/ToSymbol 的 6 个符号（PM 决策，任务书 §五）────────────────────
//
// 纯 g++ 造不出合法的 device-global 符号（fat-binary 注册需要 nvcc）→
// **成功路径不进本文件**（记为已知限制，见 docs/reports/surface/SA-0063.md
// §8）；**错误路径测全**：未注册符号（NULL / 0x1234 / 宿主指针 / 设备指针）
// × 全 kind × graph/node/exec NULL → 两侧都必须是 13（cudaErrorInvalidSymbol）
// 且**符号解析先于一切其它校验**（实测锚点 R41/R42/R44/D 系列）。
//
// ── 已知会段错误的路径不进本文件（§9.2.1 第 3 条）───────────────────────────
//
// 本批实测没有发现段错误路径（符号家族的非法符号全部安全回 13 —— D 系列
// 实测不崩）。伪造句柄（§9.2.1 第 4 条）一律不用：array 用例用真的
// cudaMallocArray。
//
// ── 前置条件 ────────────────────────────────────────────────────────────────
//
// 改名副本 / 产物没准备好 → SKIP（不是失败）；理由同 cudart_test_support.h。
// GPU 单测要拿 /tmp/opencuda-gpu.lock（任务书 §九）。

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "cublaslt/cublas_test_support.h"  // QueryDynamicSymbol / SymbolBinding（通用 ELF 解析）
#include "cudart/cudart_test_support.h"
#include "test_framework.h"

namespace {

using opencuda::cudart_test::OfficialSymbol;
using opencuda::cudart_test::OwnerPathOf;
using opencuda::cudart_test::ProductSymbol;

// ── 这 13 个符号的函数指针类型（**显式**写，不用 decltype）──────────────────
using GraphAddMemcpyNodeFn = cudaError_t (*)(cudaGraphNode_t*, cudaGraph_t,
                                             const cudaGraphNode_t*, size_t,
                                             const struct cudaMemcpy3DParms*);
using GraphAddMemcpyNode1DFn =
    cudaError_t (*)(cudaGraphNode_t*, cudaGraph_t, const cudaGraphNode_t*, size_t, void*,
                    const void*, size_t, enum cudaMemcpyKind);
using GraphAddMemcpyNodeFromSymbolFn =
    cudaError_t (*)(cudaGraphNode_t*, cudaGraph_t, const cudaGraphNode_t*, size_t, void*,
                    const void*, size_t, size_t, enum cudaMemcpyKind);
using GraphAddMemcpyNodeToSymbolFn =
    cudaError_t (*)(cudaGraphNode_t*, cudaGraph_t, const cudaGraphNode_t*, size_t,
                    const void*, const void*, size_t, size_t, enum cudaMemcpyKind);
using GraphMemcpyNodeGetParamsFn =
    cudaError_t (*)(cudaGraphNode_t, struct cudaMemcpy3DParms*);
using GraphMemcpyNodeSetParamsFn =
    cudaError_t (*)(cudaGraphNode_t, const struct cudaMemcpy3DParms*);
using GraphMemcpyNodeSetParams1DFn =
    cudaError_t (*)(cudaGraphNode_t, void*, const void*, size_t, enum cudaMemcpyKind);
using GraphMemcpyNodeSetParamsFromSymbolFn =
    cudaError_t (*)(cudaGraphNode_t, void*, const void*, size_t, size_t,
                    enum cudaMemcpyKind);
using GraphMemcpyNodeSetParamsToSymbolFn =
    cudaError_t (*)(cudaGraphNode_t, const void*, const void*, size_t, size_t,
                    enum cudaMemcpyKind);
using GraphExecMemcpyNodeSetParamsFn =
    cudaError_t (*)(cudaGraphExec_t, cudaGraphNode_t, const struct cudaMemcpy3DParms*);
using GraphExecMemcpyNodeSetParams1DFn =
    cudaError_t (*)(cudaGraphExec_t, cudaGraphNode_t, void*, const void*, size_t,
                    enum cudaMemcpyKind);
using GraphExecMemcpyNodeSetParamsFromSymbolFn =
    cudaError_t (*)(cudaGraphExec_t, cudaGraphNode_t, void*, const void*, size_t, size_t,
                    enum cudaMemcpyKind);
using GraphExecMemcpyNodeSetParamsToSymbolFn =
    cudaError_t (*)(cudaGraphExec_t, cudaGraphNode_t, const void*, const void*, size_t,
                    size_t, enum cudaMemcpyKind);

// 夹具。
using GraphCreateFn = cudaError_t (*)(cudaGraph_t*, unsigned int);
using GraphDestroyFn = cudaError_t (*)(cudaGraph_t);
using GraphInstantiateFn = cudaError_t (*)(cudaGraphExec_t*, cudaGraph_t,
                                           unsigned long long);
using GraphExecDestroyFn = cudaError_t (*)(cudaGraphExec_t);
using GraphLaunchFn = cudaError_t (*)(cudaGraphExec_t, cudaStream_t);
using StreamCreateFn = cudaError_t (*)(cudaStream_t*);
using StreamDestroyFn = cudaError_t (*)(cudaStream_t);
using StreamSyncFn = cudaError_t (*)(cudaStream_t);
using MallocFn = cudaError_t (*)(void**, size_t);
using FreeFn = cudaError_t (*)(void*);
using MemcpyFn = cudaError_t (*)(void*, const void*, size_t, enum cudaMemcpyKind);
using MallocArrayFn = cudaError_t (*)(cudaArray_t*, const struct cudaChannelFormatDesc*,
                                      size_t, size_t, unsigned int);
using FreeArrayFn = cudaError_t (*)(cudaArray_t);
using GraphNodeTypeFn = cudaError_t (*)(cudaGraphNode_t, enum cudaGraphNodeType*);
using LocalCountFn = unsigned long long (*)(void);

// 驱动侧读回（节点本来就是驱动对象 → 与「哪一份 runtime 建的图」无关；
// 与 test_cudart_graph_lifecycle.cc 的 DriverNodeType 同一手法）。
using DriverGetParamsFn = CUresult (*)(CUgraphNode, CUDA_MEMCPY3D*);
using DriverNodeTypeFn = CUresult (*)(CUgraphNode, CUgraphNodeType*);

// 这 13 个符号（产物级检查 + 计数口径）。
const char* const kThirteenSymbols[] = {
    "cudaGraphAddMemcpyNode",
    "cudaGraphAddMemcpyNode1D",
    "cudaGraphAddMemcpyNodeFromSymbol",
    "cudaGraphAddMemcpyNodeToSymbol",
    "cudaGraphMemcpyNodeGetParams",
    "cudaGraphMemcpyNodeSetParams",
    "cudaGraphMemcpyNodeSetParams1D",
    "cudaGraphMemcpyNodeSetParamsFromSymbol",
    "cudaGraphMemcpyNodeSetParamsToSymbol",
    "cudaGraphExecMemcpyNodeSetParams",
    "cudaGraphExecMemcpyNodeSetParams1D",
    "cudaGraphExecMemcpyNodeSetParamsFromSymbol",
    "cudaGraphExecMemcpyNodeSetParamsToSymbol",
};

// 官方实测（2026-12-05/06，CUDA 13.0 · RTX 4070 Laptop sm_89）的行为常量。
// 完整实测表：docs/reports/surface/SA-0063.md。
constexpr int kSuccess = 0;
constexpr int kInvalidValue = 1;               // cudaErrorInvalidValue
constexpr int kInvalidPitchValue = 12;         // cudaErrorInvalidPitchValue
constexpr int kInvalidSymbol = 13;             // cudaErrorInvalidSymbol
constexpr int kInvalidMemcpyDirection = 21;    // cudaErrorInvalidMemcpyDirection

// ── 「一侧」的完整符号集 ───────────────────────────────────────────────────
struct Side {
  const char* name = "";
  // 13 个目标符号。
  GraphAddMemcpyNodeFn add_memcpy_node = nullptr;
  GraphAddMemcpyNode1DFn add_memcpy_node1d = nullptr;
  GraphAddMemcpyNodeFromSymbolFn add_memcpy_node_from_symbol = nullptr;
  GraphAddMemcpyNodeToSymbolFn add_memcpy_node_to_symbol = nullptr;
  GraphMemcpyNodeGetParamsFn get_params = nullptr;
  GraphMemcpyNodeSetParamsFn set_params = nullptr;
  GraphMemcpyNodeSetParams1DFn set_params1d = nullptr;
  GraphMemcpyNodeSetParamsFromSymbolFn set_params_from_symbol = nullptr;
  GraphMemcpyNodeSetParamsToSymbolFn set_params_to_symbol = nullptr;
  GraphExecMemcpyNodeSetParamsFn exec_set_params = nullptr;
  GraphExecMemcpyNodeSetParams1DFn exec_set_params1d = nullptr;
  GraphExecMemcpyNodeSetParamsFromSymbolFn exec_set_params_from_symbol = nullptr;
  GraphExecMemcpyNodeSetParamsToSymbolFn exec_set_params_to_symbol = nullptr;
  // 夹具。
  GraphCreateFn graph_create = nullptr;
  GraphDestroyFn graph_destroy = nullptr;
  GraphInstantiateFn graph_instantiate = nullptr;
  GraphExecDestroyFn graph_exec_destroy = nullptr;
  GraphLaunchFn graph_launch = nullptr;
  StreamCreateFn stream_create = nullptr;
  StreamDestroyFn stream_destroy = nullptr;
  StreamSyncFn stream_sync = nullptr;
  MallocFn malloc_fn = nullptr;
  FreeFn free_fn = nullptr;
  MemcpyFn memcpy_fn = nullptr;
  MallocArrayFn malloc_array = nullptr;
  FreeArrayFn free_array = nullptr;
  GraphNodeTypeFn node_get_type = nullptr;
  bool ok = false;
};

#define OC_LOAD_SIDE(side, loader)                                                     \
  side.add_memcpy_node = loader<GraphAddMemcpyNodeFn>("cudaGraphAddMemcpyNode");       \
  side.add_memcpy_node1d = loader<GraphAddMemcpyNode1DFn>("cudaGraphAddMemcpyNode1D"); \
  side.add_memcpy_node_from_symbol =                                                   \
      loader<GraphAddMemcpyNodeFromSymbolFn>("cudaGraphAddMemcpyNodeFromSymbol");      \
  side.add_memcpy_node_to_symbol =                                                     \
      loader<GraphAddMemcpyNodeToSymbolFn>("cudaGraphAddMemcpyNodeToSymbol");          \
  side.get_params = loader<GraphMemcpyNodeGetParamsFn>("cudaGraphMemcpyNodeGetParams"); \
  side.set_params = loader<GraphMemcpyNodeSetParamsFn>("cudaGraphMemcpyNodeSetParams"); \
  side.set_params1d =                                                                  \
      loader<GraphMemcpyNodeSetParams1DFn>("cudaGraphMemcpyNodeSetParams1D");          \
  side.set_params_from_symbol =                                                        \
      loader<GraphMemcpyNodeSetParamsFromSymbolFn>(                                    \
          "cudaGraphMemcpyNodeSetParamsFromSymbol");                                   \
  side.set_params_to_symbol =                                                          \
      loader<GraphMemcpyNodeSetParamsToSymbolFn>("cudaGraphMemcpyNodeSetParamsToSymbol"); \
  side.exec_set_params =                                                               \
      loader<GraphExecMemcpyNodeSetParamsFn>("cudaGraphExecMemcpyNodeSetParams");      \
  side.exec_set_params1d =                                                             \
      loader<GraphExecMemcpyNodeSetParams1DFn>("cudaGraphExecMemcpyNodeSetParams1D");  \
  side.exec_set_params_from_symbol =                                                   \
      loader<GraphExecMemcpyNodeSetParamsFromSymbolFn>(                                \
          "cudaGraphExecMemcpyNodeSetParamsFromSymbol");                               \
  side.exec_set_params_to_symbol =                                                     \
      loader<GraphExecMemcpyNodeSetParamsToSymbolFn>(                                  \
          "cudaGraphExecMemcpyNodeSetParamsToSymbol");                                 \
  side.graph_create = loader<GraphCreateFn>("cudaGraphCreate");                        \
  side.graph_destroy = loader<GraphDestroyFn>("cudaGraphDestroy");                     \
  side.graph_instantiate = loader<GraphInstantiateFn>("cudaGraphInstantiate");         \
  side.graph_exec_destroy = loader<GraphExecDestroyFn>("cudaGraphExecDestroy");        \
  side.graph_launch = loader<GraphLaunchFn>("cudaGraphLaunch");                        \
  side.stream_create = loader<StreamCreateFn>("cudaStreamCreate");                     \
  side.stream_destroy = loader<StreamDestroyFn>("cudaStreamDestroy");                  \
  side.stream_sync = loader<StreamSyncFn>("cudaStreamSynchronize");                    \
  side.malloc_fn = loader<MallocFn>("cudaMalloc");                                     \
  side.free_fn = loader<FreeFn>("cudaFree");                                           \
  side.memcpy_fn = loader<MemcpyFn>("cudaMemcpy");                                     \
  side.malloc_array = loader<MallocArrayFn>("cudaMallocArray");                        \
  side.free_array = loader<FreeArrayFn>("cudaFreeArray");                              \
  side.node_get_type = loader<GraphNodeTypeFn>("cudaGraphNodeGetType");

Side LoadOfficial() {
  Side s;
  s.name = "官方";
  OC_LOAD_SIDE(s, OfficialSymbol)
  s.ok = s.add_memcpy_node && s.add_memcpy_node1d && s.add_memcpy_node_from_symbol &&
         s.add_memcpy_node_to_symbol && s.get_params && s.set_params && s.set_params1d &&
         s.set_params_from_symbol && s.set_params_to_symbol && s.exec_set_params &&
         s.exec_set_params1d && s.exec_set_params_from_symbol &&
         s.exec_set_params_to_symbol && s.graph_create && s.graph_destroy &&
         s.graph_instantiate && s.graph_exec_destroy && s.graph_launch &&
         s.stream_create && s.stream_destroy && s.stream_sync && s.malloc_fn &&
         s.free_fn && s.memcpy_fn && s.malloc_array && s.free_array && s.node_get_type;
  return s;
}

Side LoadOurs() {
  Side s;
  s.name = "我们";
  OC_LOAD_SIDE(s, ProductSymbol)
  s.ok = s.add_memcpy_node && s.add_memcpy_node1d && s.add_memcpy_node_from_symbol &&
         s.add_memcpy_node_to_symbol && s.get_params && s.set_params && s.set_params1d &&
         s.set_params_from_symbol && s.set_params_to_symbol && s.exec_set_params &&
         s.exec_set_params1d && s.exec_set_params_from_symbol &&
         s.exec_set_params_to_symbol && s.graph_create && s.graph_destroy &&
         s.graph_instantiate && s.graph_exec_destroy && s.graph_launch &&
         s.stream_create && s.stream_destroy && s.stream_sync && s.malloc_fn &&
         s.free_fn && s.memcpy_fn && s.malloc_array && s.free_array && s.node_get_type;
  return s;
}

// 官方 runtime 必须先初始化（建 primary context）→ 两侧都能用。
bool EnsureRuntimeReady() {
  cudaError_t (*set_device)(int) = OfficialSymbol<cudaError_t (*)(int)>("cudaSetDevice");
  MallocFn malloc_fn = OfficialSymbol<MallocFn>("cudaMalloc");
  FreeFn free_fn = OfficialSymbol<FreeFn>("cudaFree");
  if (set_device == nullptr || malloc_fn == nullptr || free_fn == nullptr) {
    return false;
  }
  if (set_device(0) != cudaSuccess) {
    return false;
  }
  void* probe = nullptr;
  if (malloc_fn(&probe, 16) != cudaSuccess) {
    return false;
  }
  free_fn(probe);
  return true;
}

DriverGetParamsFn DriverGetParams() {
  static DriverGetParamsFn fn = []() -> DriverGetParamsFn {
    void* handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) {
      return nullptr;
    }
    return reinterpret_cast<DriverGetParamsFn>(dlsym(handle, "cuGraphMemcpyNodeGetParams"));
  }();
  return fn;
}

DriverNodeTypeFn DriverNodeType() {
  static DriverNodeTypeFn fn = []() -> DriverNodeTypeFn {
    void* handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) {
      return nullptr;
    }
    return reinterpret_cast<DriverNodeTypeFn>(dlsym(handle, "cuGraphNodeGetType"));
  }();
  return fn;
}

// ── 参数构造与比对 ─────────────────────────────────────────────────────────

// 合法的结构体参数（kind 决定两侧指针的合法组合由调用方保证）。
cudaMemcpy3DParms MakeParms(void* src, void* dst, size_t width, int kind) {
  cudaMemcpy3DParms p = {};
  p.srcPtr.ptr = src;
  p.srcPtr.pitch = width;
  p.srcPtr.ysize = 1;
  p.dstPtr.ptr = dst;
  p.dstPtr.pitch = width;
  p.dstPtr.ysize = 1;
  p.extent.width = width;
  p.extent.height = 1;
  p.extent.depth = 1;
  p.kind = static_cast<cudaMemcpyKind>(kind);
  return p;
}

// 读回比对：全字段相等。⚠ xsize 两侧都必须是 0（实测重建语义 —— 驱动
// CUDA_MEMCPY3D 没有对应字段），所以 xsize 也比（0 == 0）。
bool ParmsEqual(const cudaMemcpy3DParms& a, const cudaMemcpy3DParms& b) {
  return a.srcArray == b.srcArray && a.srcPos.x == b.srcPos.x && a.srcPos.y == b.srcPos.y &&
         a.srcPos.z == b.srcPos.z && a.srcPtr.ptr == b.srcPtr.ptr &&
         a.srcPtr.pitch == b.srcPtr.pitch && a.srcPtr.xsize == b.srcPtr.xsize &&
         a.srcPtr.ysize == b.srcPtr.ysize && a.dstArray == b.dstArray &&
         a.dstPos.x == b.dstPos.x && a.dstPos.y == b.dstPos.y && a.dstPos.z == b.dstPos.z &&
         a.dstPtr.ptr == b.dstPtr.ptr && a.dstPtr.pitch == b.dstPtr.pitch &&
         a.dstPtr.xsize == b.dstPtr.xsize && a.dstPtr.ysize == b.dstPtr.ysize &&
         a.extent.width == b.extent.width && a.extent.height == b.extent.height &&
         a.extent.depth == b.extent.depth && a.kind == b.kind;
}

// 读回与「构造值」比对（xsize 归一化为 0 —— 实测重建会丢 xsize）。
bool ParmsEqualExpected(const cudaMemcpy3DParms& got, const cudaMemcpy3DParms& expected) {
  cudaMemcpy3DParms e = expected;
  e.srcPtr.xsize = 0;
  e.dstPtr.xsize = 0;
  return ParmsEqual(got, e);
}

bool Copy3DEqual(const CUDA_MEMCPY3D& a, const CUDA_MEMCPY3D& b) {
  return a.srcXInBytes == b.srcXInBytes && a.srcY == b.srcY && a.srcZ == b.srcZ &&
         a.srcLOD == b.srcLOD && a.srcMemoryType == b.srcMemoryType &&
         a.srcHost == b.srcHost && a.srcDevice == b.srcDevice && a.srcArray == b.srcArray &&
         a.reserved0 == b.reserved0 && a.srcPitch == b.srcPitch &&
         a.srcHeight == b.srcHeight && a.dstXInBytes == b.dstXInBytes &&
         a.dstY == b.dstY && a.dstZ == b.dstZ && a.dstLOD == b.dstLOD &&
         a.dstMemoryType == b.dstMemoryType && a.dstHost == b.dstHost &&
         a.dstDevice == b.dstDevice && a.dstArray == b.dstArray && a.reserved1 == b.reserved1 &&
         a.dstPitch == b.dstPitch && a.dstHeight == b.dstHeight &&
         a.WidthInBytes == b.WidthInBytes && a.Height == b.Height && a.Depth == b.Depth;
}

// 夹具集（每侧一套，用例自清理）。
struct Fixtures {
  void* hsrc = nullptr;
  void* hdst = nullptr;
  void* ddev = nullptr;
  void* ddev2 = nullptr;
  cudaArray_t arr = nullptr;

  bool Init(const Side& s) {
    hsrc = nullptr;
    if (posix_memalign(&hsrc, 256, 65536) != 0) return false;
    std::memset(hsrc, 0xAB, 65536);
    hdst = nullptr;
    if (posix_memalign(&hdst, 256, 65536) != 0) return false;
    std::memset(hdst, 0xCD, 65536);
    if (s.malloc_fn(&ddev, 65536) != cudaSuccess) return false;
    if (s.malloc_fn(&ddev2, 65536) != cudaSuccess) return false;
    struct cudaChannelFormatDesc desc = {};
    desc.x = 32;
    desc.f = cudaChannelFormatKindFloat;
    if (s.malloc_array(&arr, &desc, 64, 1, 0) != cudaSuccess) return false;
    return true;
  }
  void Cleanup(const Side& s) {
    if (arr != nullptr) {
      s.free_array(arr);
      arr = nullptr;
    }
    if (ddev != nullptr) {
      s.free_fn(ddev);
      ddev = nullptr;
    }
    if (ddev2 != nullptr) {
      s.free_fn(ddev2);
      ddev2 = nullptr;
    }
    free(hsrc);
    free(hdst);
    hsrc = nullptr;
    hdst = nullptr;
  }
};

// kind → 合法的（src, dst）指针组合（实测：kind 说 DEVICE 而指针是宿主 →
// 驱动拒 1；HOST 字段收任何指针 —— DV0/DV1）。
void PointersFor(int kind, const Fixtures& f, void** src, void** dst) {
  switch (kind) {
    case 0:  // H2H
      *src = f.hsrc;
      *dst = f.hdst;
      break;
    case 1:  // H2D
      *src = f.hsrc;
      *dst = f.ddev;
      break;
    case 2:  // D2H
      *src = f.ddev;
      *dst = f.hdst;
      break;
    default:  // 3 D2D / 4 Default
      *src = f.ddev;
      *dst = f.ddev2;
      break;
  }
}

// 两侧各跑一遍「Add → GetParams → 驱动读回」，返回三样东西比对。
struct RoundTripResult {
  int add_rc = -1;
  int get_rc = -1;
  int driver_rc = -1;
  cudaMemcpy3DParms parms = {};
  CUDA_MEMCPY3D copy3d = {};
};

RoundTripResult RunAddGet(const Side& s, const Fixtures& f, int kind, size_t width) {
  RoundTripResult r;
  void* src = nullptr;
  void* dst = nullptr;
  PointersFor(kind, f, &src, &dst);
  const cudaMemcpy3DParms p = MakeParms(src, dst, width, kind);
  cudaGraph_t g = nullptr;
  if (s.graph_create(&g, 0) != cudaSuccess) {
    return r;
  }
  cudaGraphNode_t node = nullptr;
  r.add_rc = static_cast<int>(s.add_memcpy_node(&node, g, nullptr, 0, &p));
  if (r.add_rc == kSuccess && node != nullptr) {
    r.get_rc = static_cast<int>(s.get_params(node, &r.parms));
    DriverGetParamsFn dgp = DriverGetParams();
    if (dgp != nullptr) {
      r.driver_rc = static_cast<int>(
          dgp(reinterpret_cast<CUgraphNode>(node), &r.copy3d));
    }
  }
  s.graph_destroy(g);
  return r;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 产物级：这 13 个符号必须是【强定义】（T），不是弱桩（W）（任务书 §七.2）
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphA3a, ProductExportsThirteenStrongDefinitions) {
  using opencuda::cudart_test::ProductPath;

  const std::string product = ProductPath();
  if (product.empty()) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }

  for (const char* symbol : kThirteenSymbols) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        opencuda::cublas_test::QueryDynamicSymbol(product, symbol);
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.binding == opencuda::cublas_test::SymbolBinding::kGlobal);
  }
}

// ── 产物**不得**在链接期引用驱动 API（本批 dlsym 的 4 个驱动符号）──────────
TEST(GraphA3a, ProductHasNoLinkTimeDriverDependency) {
  using opencuda::cudart_test::ProductPath;

  const std::string product = ProductPath();
  if (product.empty()) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }

  const char* const driver_symbols[] = {
      "cuGraphAddMemcpyNode",
      "cuGraphMemcpyNodeGetParams",
      "cuGraphMemcpyNodeSetParams",
      "cuGraphExecMemcpyNodeSetParams",
  };
  for (const char* symbol : driver_symbols) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        opencuda::cublas_test::QueryDynamicSymbol(product, symbol);
    EXPECT_FALSE(info.defined);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 观测钩子：7 个直通入口计数 +1；6 个转发入口**不**计本地数
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphA3a, LocalImplementationIsUsed) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备（转发链路跑不起来）");
  }
  if (!EnsureRuntimeReady()) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  LocalCountFn count = ProductSymbol<LocalCountFn>("opencuda_cudart_graph_a3a_local_count");
  ASSERT_TRUE(count != nullptr);

  const Side ours = LoadOurs();
  ASSERT_TRUE(ours.ok);

  // ① 7 个直通入口：各一次调用 +1（用 NULL graph 快速失败 —— 计数在入口）。
  const unsigned long long before = count();
  cudaGraph_t g = nullptr;
  ours.graph_create(&g, 0);
  cudaGraphNode_t node = nullptr;
  cudaMemcpy3DParms p = MakeParms(nullptr, nullptr, 64, 1);
  ours.add_memcpy_node(&node, g, nullptr, 0, &p);
  ours.add_memcpy_node1d(&node, g, nullptr, 0, nullptr, nullptr, 0, cudaMemcpyHostToHost);
  cudaMemcpy3DParms back = {};
  ours.get_params(nullptr, &back);
  ours.set_params(nullptr, &p);
  ours.set_params1d(nullptr, nullptr, nullptr, 0, cudaMemcpyHostToHost);
  ours.exec_set_params(nullptr, nullptr, &p);
  ours.exec_set_params1d(nullptr, nullptr, nullptr, nullptr, 0, cudaMemcpyHostToHost);
  const unsigned long long after_pass = count();
  EXPECT_EQ(after_pass, before + 7);

  // ② 6 个转发入口：调用（必然 13 —— 未注册符号）**不**计本地数。
  ours.add_memcpy_node_from_symbol(&node, g, nullptr, 0, nullptr, nullptr, 64, 0,
                                   cudaMemcpyDeviceToHost);
  ours.add_memcpy_node_to_symbol(&node, g, nullptr, 0, nullptr, nullptr, 64, 0,
                                 cudaMemcpyHostToDevice);
  ours.set_params_from_symbol(node, nullptr, nullptr, 64, 0, cudaMemcpyDeviceToHost);
  ours.set_params_to_symbol(node, nullptr, nullptr, 64, 0, cudaMemcpyHostToDevice);
  ours.exec_set_params_from_symbol(nullptr, nullptr, nullptr, nullptr, 64, 0,
                                   cudaMemcpyDeviceToHost);
  ours.exec_set_params_to_symbol(nullptr, nullptr, nullptr, nullptr, 64, 0,
                                 cudaMemcpyHostToDevice);
  const unsigned long long after_fwd = count();
  EXPECT_EQ(after_fwd, after_pass);  // 转发不是本地实现 → 计数不变（诚实口径）

  ours.graph_destroy(g);
}

// ════════════════════════════════════════════════════════════════════════════
// round-trip（任务书 §七.3）：Add → GetParams == 构造（xsize 归零）；
// 全 kind（0..4）；两侧一致 + 驱动侧 CUDA_MEMCPY3D 一致
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphA3a, RoundTripStructAllKinds) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }
  if (!EnsureRuntimeReady()) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  const Side official = LoadOfficial();
  const Side ours = LoadOurs();
  ASSERT_TRUE(official.ok && ours.ok);

  // 归属反查：确认「官方那侧」拿到的确实是改名副本里的符号。
  EXPECT_TRUE(OwnerPathOf(reinterpret_cast<const void*>(official.add_memcpy_node))
                  .find("libcudart") != std::string::npos);

  // ⚠ 夹具**两侧共享**（同一套缓冲区指针）：这样两侧读回的**指针字段也可
  // 逐字段比对**（转换等价的最强证据）。缓冲区只是裸内存 —— 哪一侧建的图
  // 用它无关紧要（都在同一个 primary context 里）。
  Fixtures f;
  ASSERT_TRUE(f.Init(official));

  for (int kind = 0; kind <= 4; ++kind) {
    RoundTripResult ro = RunAddGet(official, f, kind, 64);
    RoundTripResult ru = RunAddGet(ours, f, kind, 64);

    // ① 返回码两侧一致且成功。
    EXPECT_EQ(ro.add_rc, ru.add_rc);
    EXPECT_EQ(ro.add_rc, kSuccess);
    EXPECT_EQ(ro.get_rc, ru.get_rc);
    EXPECT_EQ(ro.get_rc, kSuccess);
    EXPECT_EQ(ro.driver_rc, ru.driver_rc);
    EXPECT_EQ(ro.driver_rc, 0);

    // ② 读回 == 构造（xsize 归零 —— 实测重建语义）。共享夹具 → 两侧 expected
    //    相同。
    void* src = nullptr;
    void* dst = nullptr;
    PointersFor(kind, f, &src, &dst);
    const cudaMemcpy3DParms expected = MakeParms(src, dst, 64, kind);
    EXPECT_TRUE(ParmsEqualExpected(ro.parms, expected));
    EXPECT_TRUE(ParmsEqualExpected(ru.parms, expected));
    // ③ 两侧读回逐字段相等（含指针 —— 共享夹具）。
    EXPECT_TRUE(ParmsEqual(ro.parms, ru.parms));

    // ④ 构造值里 xsize=64（MakeParms 设了）→ 读回必须是 0（实测锚点 P0/A1）。
    EXPECT_EQ(ro.parms.srcPtr.xsize, 0u);
    EXPECT_EQ(ru.parms.srcPtr.xsize, 0u);
    EXPECT_EQ(ro.parms.dstPtr.xsize, 0u);
    EXPECT_EQ(ru.parms.dstPtr.xsize, 0u);

    // ⑤ 驱动侧逐字段一致（转换规则等价的直接证据；共享夹具 → 指针也可比）。
    EXPECT_TRUE(Copy3DEqual(ro.copy3d, ru.copy3d));

    // ⑥ 驱动侧 memorytype 与 kind 的映射（实测锚点 A1-A4/Y28）：
    //    0→(1,1) 1→(1,2) 2→(2,1) 3→(2,2) 4→(4,4)
    const int expected_src_type = (kind == 1 || kind == 0) ? 1 : (kind == 4 ? 4 : 2);
    const int expected_dst_type = (kind == 0 || kind == 2) ? 1 : (kind == 4 ? 4 : 2);
    EXPECT_EQ(static_cast<int>(ro.copy3d.srcMemoryType), expected_src_type);
    EXPECT_EQ(static_cast<int>(ro.copy3d.dstMemoryType), expected_dst_type);
    EXPECT_EQ(static_cast<int>(ru.copy3d.srcMemoryType), expected_src_type);
    EXPECT_EQ(static_cast<int>(ru.copy3d.dstMemoryType), expected_dst_type);
    // Default(4) → 原始指针值进 Device 字段（宿主指针也一样 —— Y28 实测）。
    if (kind == 4) {
      EXPECT_EQ(reinterpret_cast<unsigned long long>(ro.copy3d.srcDevice),
                reinterpret_cast<unsigned long long>(src));
      EXPECT_TRUE(ro.copy3d.srcHost == nullptr);
      EXPECT_EQ(reinterpret_cast<unsigned long long>(ru.copy3d.srcDevice),
                reinterpret_cast<unsigned long long>(src));
      EXPECT_TRUE(ru.copy3d.srcHost == nullptr);
    }
  }

  f.Cleanup(official);
}

// ── 1D 封装与结构体封装等价（任务书 §七.3）──────────────────────────────────
TEST(GraphA3a, RoundTrip1DEquivalentToStruct) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }
  if (!EnsureRuntimeReady()) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  const Side official = LoadOfficial();
  const Side ours = LoadOurs();
  ASSERT_TRUE(official.ok && ours.ok);

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;
    Fixtures f;
    ASSERT_TRUE(f.Init(s));

    // ① 1D 封装（H2D，count=64）。
    cudaGraph_t g = nullptr;
    ASSERT_TRUE(s.graph_create(&g, 0) == cudaSuccess);
    cudaGraphNode_t node1d = nullptr;
    ASSERT_TRUE(s.add_memcpy_node1d(&node1d, g, nullptr, 0, f.ddev, f.hsrc, 64,
                                    cudaMemcpyHostToDevice) == cudaSuccess);
    cudaMemcpy3DParms back1d = {};
    ASSERT_TRUE(s.get_params(node1d, &back1d) == cudaSuccess);

    // ② 结构体封装的等价形态：{extent=(64,1,1), 其余 0}（B/B2 实测等价）。
    cudaMemcpy3DParms sp = {};
    sp.srcPtr.ptr = f.hsrc;
    sp.dstPtr.ptr = f.ddev;
    sp.extent.width = 64;
    sp.extent.height = 1;
    sp.extent.depth = 1;
    sp.kind = cudaMemcpyHostToDevice;
    cudaGraphNode_t nodes = nullptr;
    ASSERT_TRUE(s.add_memcpy_node(&nodes, g, nullptr, 0, &sp) == cudaSuccess);
    cudaMemcpy3DParms backstruct = {};
    ASSERT_TRUE(s.get_params(nodes, &backstruct) == cudaSuccess);

    // ③ 两者读回逐字段相等（1D ≡ 结构体封装）。
    EXPECT_TRUE(ParmsEqual(back1d, backstruct));

    // ④ 1D 读回的形态锚点（B 实测）：pitch=0 / xsize=0 / ysize=0 /
    //    extent=(count,1,1) / pos=0 / kind 保留。
    EXPECT_EQ(back1d.srcPtr.pitch, 0u);
    EXPECT_EQ(back1d.srcPtr.xsize, 0u);
    EXPECT_EQ(back1d.srcPtr.ysize, 0u);
    EXPECT_EQ(back1d.dstPtr.pitch, 0u);
    EXPECT_EQ(back1d.dstPtr.xsize, 0u);
    EXPECT_EQ(back1d.dstPtr.ysize, 0u);
    EXPECT_EQ(back1d.extent.width, 64u);
    EXPECT_EQ(back1d.extent.height, 1u);
    EXPECT_EQ(back1d.extent.depth, 1u);
    EXPECT_EQ(back1d.srcPos.x, 0u);
    EXPECT_EQ(back1d.srcPos.y, 0u);
    EXPECT_EQ(back1d.srcPos.z, 0u);
    EXPECT_EQ(static_cast<int>(back1d.kind), 1);
    EXPECT_TRUE(back1d.srcPtr.ptr == f.hsrc);
    EXPECT_TRUE(back1d.dstPtr.ptr == f.ddev);

    // ⑤ 驱动侧：1D 节点与结构体节点的 CUDA_MEMCPY3D 也逐字段相等。
    DriverGetParamsFn dgp = DriverGetParams();
    ASSERT_TRUE(dgp != nullptr);
    CUDA_MEMCPY3D c1 = {};
    CUDA_MEMCPY3D c2 = {};
    EXPECT_EQ(static_cast<int>(dgp(reinterpret_cast<CUgraphNode>(node1d), &c1)), 0);
    EXPECT_EQ(static_cast<int>(dgp(reinterpret_cast<CUgraphNode>(nodes), &c2)), 0);
    EXPECT_TRUE(Copy3DEqual(c1, c2));
    // 驱动侧锚点（B 实测）：pitch=0 / height=0 / W=64 / H=1 / D=1。
    EXPECT_EQ(c1.srcPitch, 0u);
    EXPECT_EQ(c1.srcHeight, 0u);
    EXPECT_EQ(c1.WidthInBytes, 64u);
    EXPECT_EQ(c1.Height, 1u);
    EXPECT_EQ(c1.Depth, 1u);

    s.graph_destroy(g);
    f.Cleanup(s);
  }
}

// ── SetParams round-trip（任务书 §七.3：SetParams 后再 GetParams == 新值）──
TEST(GraphA3a, SetParamsRoundTrip) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }
  if (!EnsureRuntimeReady()) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  const Side official = LoadOfficial();
  const Side ours = LoadOurs();
  ASSERT_TRUE(official.ok && ours.ok);

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;
    Fixtures f;
    ASSERT_TRUE(f.Init(s));

    cudaGraph_t g = nullptr;
    ASSERT_TRUE(s.graph_create(&g, 0) == cudaSuccess);
    const cudaMemcpy3DParms p1 = MakeParms(f.hsrc, f.ddev, 64, 1);
    cudaGraphNode_t node = nullptr;
    ASSERT_TRUE(s.add_memcpy_node(&node, g, nullptr, 0, &p1) == cudaSuccess);

    // ① SetParams 新值（换方向 + 换宽度）→ GetParams == 新值（C1 实测）。
    const cudaMemcpy3DParms p2 = MakeParms(f.ddev, f.hdst, 128, 2);
    EXPECT_EQ(static_cast<int>(s.set_params(node, &p2)), kSuccess);
    cudaMemcpy3DParms back = {};
    EXPECT_EQ(static_cast<int>(s.get_params(node, &back)), kSuccess);
    EXPECT_TRUE(ParmsEqualExpected(back, p2));

    // ② 非法 SetParams → 码与实测一致，且节点保留旧参数（C2/C7 实测）。
    cudaMemcpy3DParms bad = p2;
    bad.kind = static_cast<cudaMemcpyKind>(99);
    EXPECT_EQ(static_cast<int>(s.set_params(node, &bad)), kInvalidMemcpyDirection);
    cudaMemcpy3DParms back2 = {};
    EXPECT_EQ(static_cast<int>(s.get_params(node, &back2)), kSuccess);
    EXPECT_TRUE(ParmsEqualExpected(back2, p2));

    cudaMemcpy3DParms badw = p2;
    badw.extent.width = 0;
    EXPECT_EQ(static_cast<int>(s.set_params(node, &badw)), kInvalidValue);

    // ③ NULL 参数（C3/C4 实测）。
    EXPECT_EQ(static_cast<int>(s.set_params(node, nullptr)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.set_params(nullptr, &p2)), kInvalidValue);

    s.graph_destroy(g);
    f.Cleanup(s);
  }
}

// ── SetParams1D round-trip（Y32 实测：读回 ext=(count,1,1)、pitch=0）────────
TEST(GraphA3a, SetParams1DRoundTrip) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }
  if (!EnsureRuntimeReady()) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  const Side official = LoadOfficial();
  const Side ours = LoadOurs();
  ASSERT_TRUE(official.ok && ours.ok);

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;
    Fixtures f;
    ASSERT_TRUE(f.Init(s));

    cudaGraph_t g = nullptr;
    ASSERT_TRUE(s.graph_create(&g, 0) == cudaSuccess);
    const cudaMemcpy3DParms p1 = MakeParms(f.hsrc, f.ddev, 64, 1);
    cudaGraphNode_t node = nullptr;
    ASSERT_TRUE(s.add_memcpy_node(&node, g, nullptr, 0, &p1) == cudaSuccess);

    // ① SetParams1D（结构体建的节点也能用 1D 改 —— Y32 实测 rc=0）。
    EXPECT_EQ(static_cast<int>(s.set_params1d(node, f.ddev, f.hsrc, 128,
                                              cudaMemcpyHostToDevice)),
              kSuccess);
    cudaMemcpy3DParms back = {};
    EXPECT_EQ(static_cast<int>(s.get_params(node, &back)), kSuccess);
    EXPECT_EQ(back.extent.width, 128u);
    EXPECT_EQ(back.extent.height, 1u);
    EXPECT_EQ(back.extent.depth, 1u);
    EXPECT_EQ(back.srcPtr.pitch, 0u);
    EXPECT_EQ(back.srcPtr.xsize, 0u);
    EXPECT_EQ(back.srcPtr.ysize, 0u);
    EXPECT_EQ(static_cast<int>(back.kind), 1);
    EXPECT_TRUE(back.srcPtr.ptr == f.hsrc);
    EXPECT_TRUE(back.dstPtr.ptr == f.ddev);

    // ② 错误路径（Y33/Y34/Y35 实测）。
    EXPECT_EQ(static_cast<int>(s.set_params1d(node, f.ddev, f.hsrc, 128,
                                              static_cast<cudaMemcpyKind>(99))),
              kInvalidMemcpyDirection);
    EXPECT_EQ(static_cast<int>(s.set_params1d(node, f.ddev, f.hsrc, 0,
                                              cudaMemcpyHostToDevice)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.set_params1d(node, nullptr, f.hsrc, 64,
                                              cudaMemcpyHostToDevice)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.set_params1d(node, f.ddev, nullptr, 64,
                                              cudaMemcpyHostToDevice)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.set_params1d(nullptr, f.ddev, f.hsrc, 64,
                                              cudaMemcpyHostToDevice)),
              kInvalidValue);

    s.graph_destroy(g);
    f.Cleanup(s);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// Exec round-trip + 数据校验（更新真的生效：launch 后设备缓冲区是新模式）
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphA3a, ExecSetParamsRoundTripAndDataCheck) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }
  if (!EnsureRuntimeReady()) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  const Side official = LoadOfficial();
  const Side ours = LoadOurs();
  ASSERT_TRUE(official.ok && ours.ok);

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;
    Fixtures f;
    ASSERT_TRUE(f.Init(s));
    // 宿主源缓冲区填「字节 i = i & 0xFF」模式（数据校验用）。
    std::memset(f.hsrc, 0, 65536);
    for (size_t i = 0; i < 65536; ++i) {
      static_cast<unsigned char*>(f.hsrc)[i] = static_cast<unsigned char>(i & 0xFF);
    }

    cudaGraph_t g = nullptr;
    ASSERT_TRUE(s.graph_create(&g, 0) == cudaSuccess);
    const cudaMemcpy3DParms p1 = MakeParms(f.hsrc, f.ddev, 64, 1);
    cudaGraphNode_t node = nullptr;
    ASSERT_TRUE(s.add_memcpy_node(&node, g, nullptr, 0, &p1) == cudaSuccess);
    cudaGraphExec_t exec = nullptr;
    ASSERT_TRUE(s.graph_instantiate(&exec, g, 0) == cudaSuccess);

    // ① launch 前 ExecSetParams（W=128）→ 0（ST1 实测）。
    const cudaMemcpy3DParms p2 = MakeParms(f.hsrc, f.ddev, 128, 1);
    EXPECT_EQ(static_cast<int>(s.exec_set_params(exec, node, &p2)), kSuccess);

    // ② launch + sync → 设备缓冲区前 128 字节 == 模式（更新真的生效）。
    cudaStream_t st = nullptr;
    ASSERT_TRUE(s.stream_create(&st) == cudaSuccess);
    EXPECT_EQ(static_cast<int>(s.graph_launch(exec, st)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.stream_sync(st)), kSuccess);
    s.stream_destroy(st);

    void* readback = nullptr;
    // ⚠ D2H 的目的缓冲区必须是**宿主**内存（posix_memalign）—— 用 cudaMalloc
    // （设备内存）当 dst 会让驱动把「D2H」当 D2D 搬，随后宿主解引用直接段错误
    // （本批实测踩到，记入 pitfalls）。
    ASSERT_TRUE(posix_memalign(&readback, 256, 256) == 0);
    EXPECT_EQ(static_cast<int>(s.memcpy_fn(readback, f.ddev, 128, cudaMemcpyDeviceToHost)),
              kSuccess);
    bool data_ok = true;
    for (size_t i = 0; i < 128; ++i) {
      if (static_cast<unsigned char*>(readback)[i] !=
          static_cast<unsigned char>(i & 0xFF)) {
        data_ok = false;
        break;
      }
    }
    EXPECT_TRUE(data_ok);
    free(readback);

    // ③ launch 后再 ExecSetParams（W=64）→ 0（ST7 实测：launch 后也能改）。
    EXPECT_EQ(static_cast<int>(s.exec_set_params(exec, node, &p1)), kSuccess);

    // ④ ExecSetParams1D（合法）→ 0（ST3/ST5 实测）。
    EXPECT_EQ(static_cast<int>(s.exec_set_params1d(exec, node, f.ddev, f.hsrc, 96,
                                                   cudaMemcpyHostToDevice)),
              kSuccess);

    // ⑤ 错误路径（ST11/ST12/X15/X9/R34/R35 实测）。
    cudaMemcpy3DParms bad = p2;
    bad.kind = static_cast<cudaMemcpyKind>(99);
    EXPECT_EQ(static_cast<int>(s.exec_set_params(exec, node, &bad)),
              kInvalidMemcpyDirection);
    cudaMemcpy3DParms d0 = p2;
    d0.extent.depth = 0;
    EXPECT_EQ(static_cast<int>(s.exec_set_params(exec, node, &d0)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.exec_set_params(exec, node, nullptr)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.exec_set_params(exec, nullptr, &p2)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.exec_set_params(nullptr, node, &p2)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.exec_set_params1d(exec, node, f.ddev, f.hsrc, 0,
                                                   cudaMemcpyHostToDevice)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.exec_set_params1d(exec, node, f.ddev, f.hsrc, 64,
                                                   static_cast<cudaMemcpyKind>(7))),
              kInvalidMemcpyDirection);
    EXPECT_EQ(static_cast<int>(s.exec_set_params1d(exec, nullptr, f.ddev, f.hsrc, 64,
                                                   cudaMemcpyHostToDevice)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.exec_set_params1d(nullptr, node, f.ddev, f.hsrc, 64,
                                                   cudaMemcpyHostToDevice)),
              kInvalidValue);

    s.graph_exec_destroy(exec);
    s.graph_destroy(g);
    f.Cleanup(s);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 错误路径全矩阵（任务书 §七.5：含「两个同时非法」的校验顺序；两侧同码）
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphA3a, ErrorPathsStructAddMatchOfficial) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }
  if (!EnsureRuntimeReady()) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  const Side official = LoadOfficial();
  const Side ours = LoadOurs();
  ASSERT_TRUE(official.ok && ours.ok);

  // 每个用例：在给定侧上跑一次 Add，返回码。
  auto RunAdd = [](const Side& s, const cudaMemcpy3DParms* p, cudaGraph_t g,
                   cudaGraphNode_t* out) {
    return static_cast<int>(s.add_memcpy_node(out, g, nullptr, 0, p));
  };

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;
    Fixtures f;
    ASSERT_TRUE(f.Init(s));
    cudaGraph_t g = nullptr;
    ASSERT_TRUE(s.graph_create(&g, 0) == cudaSuccess);
    cudaGraphNode_t node = nullptr;

    // ① graph / params / 出参 NULL（F1-F3 / R6 实测）。
    EXPECT_EQ(RunAdd(s, nullptr, g, &node), kInvalidValue);
    EXPECT_EQ(RunAdd(s, nullptr, nullptr, &node), kInvalidValue);
    {
      const cudaMemcpy3DParms p = MakeParms(f.hsrc, f.ddev, 64, 1);
      EXPECT_EQ(RunAdd(s, &p, g, nullptr), kInvalidValue);
    }

    // ② 零维度（P20/P14/P6 实测；先于 kind —— R3/P10）。
    {
      cudaMemcpy3DParms p = MakeParms(f.hsrc, f.ddev, 0, 1);
      EXPECT_EQ(RunAdd(s, &p, g, &node), kInvalidValue);
    }
    {
      cudaMemcpy3DParms p = MakeParms(f.hsrc, f.ddev, 64, 1);
      p.extent.height = 0;
      EXPECT_EQ(RunAdd(s, &p, g, &node), kInvalidValue);
    }
    {
      cudaMemcpy3DParms p = MakeParms(f.hsrc, f.ddev, 64, 1);
      p.extent.depth = 0;
      EXPECT_EQ(RunAdd(s, &p, g, &node), kInvalidValue);
    }
    // 两个同时非法：bad kind + W=0 → 1（R3：零维度先于 kind）。
    {
      cudaMemcpy3DParms p = MakeParms(f.hsrc, f.ddev, 0, 99);
      EXPECT_EQ(RunAdd(s, &p, g, &node), kInvalidValue);
    }
    // 两个同时非法：bad kind + D=0 → 1（P10）。
    {
      cudaMemcpy3DParms p = MakeParms(f.hsrc, f.ddev, 64, 99);
      p.extent.depth = 0;
      EXPECT_EQ(RunAdd(s, &p, g, &node), kInvalidValue);
    }

    // ③ kind 越界（P11/A5/A99 实测）。
    for (int bad : {5, 6, 99, -1}) {
      cudaMemcpy3DParms p = MakeParms(f.hsrc, f.ddev, 64, bad);
      EXPECT_EQ(RunAdd(s, &p, g, &node), kInvalidMemcpyDirection);
    }
    // 两个同时非法：bad kind + NULL ptrs → 21（R2：kind 先于侧别）。
    {
      const cudaMemcpy3DParms p = MakeParms(nullptr, nullptr, 64, 99);
      EXPECT_EQ(RunAdd(s, &p, g, &node), kInvalidMemcpyDirection);
    }
    // 两个同时非法：bad kind + 出参 NULL → 21（R7：kind 先于出参）。
    {
      const cudaMemcpy3DParms p = MakeParms(f.hsrc, f.ddev, 64, 99);
      EXPECT_EQ(RunAdd(s, &p, g, nullptr), kInvalidMemcpyDirection);
    }

    // ⑤ 侧别（P15/F10/R12/F11/G1 实测）。
    {
      const cudaMemcpy3DParms p = MakeParms(nullptr, f.ddev, 64, 1);  // 无源
      EXPECT_EQ(RunAdd(s, &p, g, &node), kInvalidValue);
    }
    {
      const cudaMemcpy3DParms p = MakeParms(f.hsrc, nullptr, 64, 1);  // 无目的
      EXPECT_EQ(RunAdd(s, &p, g, &node), kInvalidValue);
    }
    {
      // array 侧（真 array —— 不伪造句柄；G1/ARR2 实测 runtime 拒 1，
      // 尽管驱动支持 —— R13）。
      cudaMemcpy3DParms p = MakeParms(nullptr, f.ddev, 16, 3);
      p.srcArray = f.arr;
      EXPECT_EQ(RunAdd(s, &p, g, &node), kInvalidValue);
    }
    {
      cudaMemcpy3DParms p = MakeParms(f.hsrc, nullptr, 16, 3);
      p.dstArray = f.arr;
      EXPECT_EQ(RunAdd(s, &p, g, &node), kInvalidValue);
    }
    {
      // array + ptr 同设（F11 实测）。
      cudaMemcpy3DParms p = MakeParms(f.hsrc, f.ddev, 16, 3);
      p.srcArray = f.arr;
      EXPECT_EQ(RunAdd(s, &p, g, &node), kInvalidValue);
    }

    // ⑥ 12 级（P17/C10/P4/Y25/Y26 实测）。
    {
      cudaMemcpy3DParms p = MakeParms(f.hsrc, f.ddev, 64, 1);
      p.extent.depth = 2;
      p.srcPtr.ysize = 0;
      p.dstPtr.ysize = 0;
      EXPECT_EQ(RunAdd(s, &p, g, &node), kInvalidPitchValue);
    }
    {
      cudaMemcpy3DParms p = MakeParms(f.hsrc, f.ddev, 64, 1);
      p.extent.height = 2;
      p.srcPtr.ysize = 2;
      p.dstPtr.ysize = 2;
      p.srcPtr.pitch = 32;
      p.dstPtr.pitch = 32;
      EXPECT_EQ(RunAdd(s, &p, g, &node), kInvalidPitchValue);
    }
    {
      // 两个同时非法：bad kind + pitch 违规 → 21（P13：kind 先于 12 级）。
      cudaMemcpy3DParms p = MakeParms(f.hsrc, f.ddev, 64, 99);
      p.extent.height = 2;
      p.srcPtr.ysize = 2;
      p.dstPtr.ysize = 2;
      p.srcPtr.pitch = 32;
      p.dstPtr.pitch = 32;
      EXPECT_EQ(RunAdd(s, &p, g, &node), kInvalidMemcpyDirection);
    }
    {
      // 两个同时非法：bad kind + depth>1&&ysize=0 → 21（P12）。
      cudaMemcpy3DParms p = MakeParms(f.hsrc, f.ddev, 64, 99);
      p.extent.depth = 2;
      p.srcPtr.ysize = 0;
      p.dstPtr.ysize = 0;
      EXPECT_EQ(RunAdd(s, &p, g, &node), kInvalidMemcpyDirection);
    }

    // ⑦ 驱动级拒绝（直通天然一致；P21/A 1 0 0/Z 64 64 1 2 1/P2 实测 → 1）。
    {
      // kind=D2D 但源是宿主指针（驱动拒：DEVICE 字段里的宿主指针 —— DV0）。
      cudaMemcpy3DParms p = MakeParms(f.hsrc, f.ddev2, 64, 3);
      EXPECT_EQ(RunAdd(s, &p, g, &node), kInvalidValue);
    }
    {
      // kind=H2D 但目的是宿主指针（同型 —— 实测 A 1 0 0 → 1）。
      cudaMemcpy3DParms p = MakeParms(f.hsrc, f.hdst, 64, 1);
      EXPECT_EQ(RunAdd(s, &p, g, &node), kInvalidValue);
    }
    {
      // ysize < height（驱动拒 SH<H —— Z 64 64 1 2 1 → 1；DV → 1）。
      cudaMemcpy3DParms p = MakeParms(f.hsrc, f.ddev, 64, 1);
      p.extent.height = 2;
      p.srcPtr.ysize = 1;
      p.dstPtr.ysize = 1;
      EXPECT_EQ(RunAdd(s, &p, g, &node), kInvalidValue);
    }
    {
      // h=1,d=1 且 0<pitch<width（驱动拒 —— P2 → 1；DV6 → 1）。
      cudaMemcpy3DParms p = MakeParms(f.hsrc, f.ddev, 64, 1);
      p.srcPtr.pitch = 32;
      p.dstPtr.pitch = 32;
      EXPECT_EQ(RunAdd(s, &p, g, &node), kInvalidValue);
    }
    {
      // numDeps>0 但 deps=NULL（F9 实测 → 1，驱动拒）。
      const cudaMemcpy3DParms p = MakeParms(f.hsrc, f.ddev, 64, 1);
      EXPECT_EQ(static_cast<int>(s.add_memcpy_node(&node, g, nullptr, 1, &p)),
                kInvalidValue);
    }

    // 成功对照（P0 实测 → 0；证明上面的失败不是夹具问题）。
    {
      const cudaMemcpy3DParms p = MakeParms(f.hsrc, f.ddev, 64, 1);
      EXPECT_EQ(RunAdd(s, &p, g, &node), kSuccess);
    }

    s.graph_destroy(g);
    f.Cleanup(s);
  }
}

// ── 1D 家族错误路径（F6-F8/B/R14-R18/Y30-Y35 实测）─────────────────────────
TEST(GraphA3a, ErrorPaths1DMatchOfficial) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }
  if (!EnsureRuntimeReady()) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  const Side official = LoadOfficial();
  const Side ours = LoadOurs();
  ASSERT_TRUE(official.ok && ours.ok);

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;
    Fixtures f;
    ASSERT_TRUE(f.Init(s));
    cudaGraph_t g = nullptr;
    ASSERT_TRUE(s.graph_create(&g, 0) == cudaSuccess);
    cudaGraphNode_t node = nullptr;

    // ① count=0 → 1（B/F8 实测；先于 kind —— F7）。
    EXPECT_EQ(static_cast<int>(s.add_memcpy_node1d(&node, g, nullptr, 0, f.ddev, f.hsrc, 0,
                                                   cudaMemcpyHostToDevice)),
              kInvalidValue);
    // 两个同时非法：count=0 + bad kind → 1（F7）。
    EXPECT_EQ(static_cast<int>(s.add_memcpy_node1d(&node, g, nullptr, 0, f.ddev, f.hsrc, 0,
                                                   static_cast<cudaMemcpyKind>(99))),
              kInvalidValue);
    // ② kind 越界 → 21（R14/Y30 实测）。
    EXPECT_EQ(static_cast<int>(s.add_memcpy_node1d(&node, g, nullptr, 0, f.ddev, f.hsrc, 64,
                                                   static_cast<cudaMemcpyKind>(99))),
              kInvalidMemcpyDirection);
    // 两个同时非法：bad kind + NULL dst/src → 21（F6：kind 先于 NULL）。
    EXPECT_EQ(static_cast<int>(s.add_memcpy_node1d(&node, g, nullptr, 0, nullptr, nullptr, 64,
                                                   static_cast<cudaMemcpyKind>(99))),
              kInvalidMemcpyDirection);
    // ③ dst / src NULL → 1（R15/R16 实测）。
    EXPECT_EQ(static_cast<int>(s.add_memcpy_node1d(&node, g, nullptr, 0, nullptr, f.hsrc, 64,
                                                   cudaMemcpyHostToDevice)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.add_memcpy_node1d(&node, g, nullptr, 0, f.ddev, nullptr, 64,
                                                   cudaMemcpyHostToDevice)),
              kInvalidValue);
    // ④ graph NULL → 1（R18/Y31 实测）。
    EXPECT_EQ(static_cast<int>(s.add_memcpy_node1d(&node, nullptr, nullptr, 0, f.ddev, f.hsrc,
                                                   64, cudaMemcpyHostToDevice)),
              kInvalidValue);
    // ⑤ 出参 NULL → 1（R17 实测）。
    EXPECT_EQ(static_cast<int>(s.add_memcpy_node1d(nullptr, g, nullptr, 0, f.ddev, f.hsrc, 64,
                                                   cudaMemcpyHostToDevice)),
              kInvalidValue);
    // 成功对照（B 实测 → 0）。
    EXPECT_EQ(static_cast<int>(s.add_memcpy_node1d(&node, g, nullptr, 0, f.ddev, f.hsrc, 64,
                                                   cudaMemcpyHostToDevice)),
              kSuccess);

    s.graph_destroy(g);
    f.Cleanup(s);
  }
}

// ── GetParams 错误路径（C5/R37 实测）────────────────────────────────────────
TEST(GraphA3a, ErrorPathsGetParamsMatchOfficial) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }
  if (!EnsureRuntimeReady()) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  const Side official = LoadOfficial();
  const Side ours = LoadOurs();
  ASSERT_TRUE(official.ok && ours.ok);

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;
    Fixtures f;
    ASSERT_TRUE(f.Init(s));
    cudaGraph_t g = nullptr;
    ASSERT_TRUE(s.graph_create(&g, 0) == cudaSuccess);
    const cudaMemcpy3DParms p = MakeParms(f.hsrc, f.ddev, 64, 1);
    cudaGraphNode_t node = nullptr;
    ASSERT_TRUE(s.add_memcpy_node(&node, g, nullptr, 0, &p) == cudaSuccess);
    cudaMemcpy3DParms back = {};

    // ① 出参 NULL → 1（C5 实测）。
    EXPECT_EQ(static_cast<int>(s.get_params(node, nullptr)), kInvalidValue);
    // ② node NULL → 1（R37 实测）。
    EXPECT_EQ(static_cast<int>(s.get_params(nullptr, &back)), kInvalidValue);
    // 成功对照。
    EXPECT_EQ(static_cast<int>(s.get_params(node, &back)), kSuccess);

    s.graph_destroy(g);
    f.Cleanup(s);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// FromSymbol/ToSymbol 家族（6 个）：错误路径全测（任务书 §五/§七.5）
//
// 未注册符号（NULL / 0x1234 / 宿主指针 / 设备指针）→ 两侧都必须是 13，且
// **符号解析先于一切**（kind 越界 / graph NULL / node NULL / exec NULL 都
// 压不住 13 —— D 系列/R41-R44 实测）。成功路径（合法注册符号）纯 g++ 造不
// 出夹具 → 不进本文件（已知限制，SA-0063.md §8）。
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphA3a, SymbolFamilyInvalidSymbolMatchesOfficial) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }
  if (!EnsureRuntimeReady()) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  const Side official = LoadOfficial();
  const Side ours = LoadOurs();
  ASSERT_TRUE(official.ok && ours.ok);

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;
    Fixtures f;
    ASSERT_TRUE(f.Init(s));
    cudaGraph_t g = nullptr;
    ASSERT_TRUE(s.graph_create(&g, 0) == cudaSuccess);
    const cudaMemcpy3DParms p1 = MakeParms(f.hsrc, f.ddev, 64, 1);
    cudaGraphNode_t node = nullptr;
    ASSERT_TRUE(s.add_memcpy_node(&node, g, nullptr, 0, &p1) == cudaSuccess);
    cudaGraphExec_t exec = nullptr;
    ASSERT_TRUE(s.graph_instantiate(&exec, g, 0) == cudaSuccess);
    cudaGraphNode_t out = nullptr;

    // 四种「非法符号」值（D 系列实测：NULL / 0x1234 / 宿主 / 设备 全 13）。
    const void* symbols[] = {nullptr, reinterpret_cast<const void*>(0x1234), f.hsrc, f.ddev};

    for (const void* sym : symbols) {
      // 全 kind（0..4 + 越界 99）都压不住符号解析（D 系列实测全 13）。
      for (int kind : {0, 1, 2, 3, 4, 99}) {
        const auto k = static_cast<cudaMemcpyKind>(kind);
        // Add 家族（From/To × 4 符号值 × 6 kind）。
        EXPECT_EQ(static_cast<int>(s.add_memcpy_node_from_symbol(
                      &out, g, nullptr, 0, f.ddev, sym, 64, 0, k)),
                  kInvalidSymbol);
        EXPECT_EQ(static_cast<int>(s.add_memcpy_node_to_symbol(
                      &out, g, nullptr, 0, sym, f.hsrc, 64, 0, k)),
                  kInvalidSymbol);
        // Set 家族。
        EXPECT_EQ(static_cast<int>(s.set_params_from_symbol(node, f.ddev, sym, 64, 0, k)),
                  kInvalidSymbol);
        EXPECT_EQ(static_cast<int>(s.set_params_to_symbol(node, sym, f.hsrc, 64, 0, k)),
                  kInvalidSymbol);
        // Exec 家族。
        EXPECT_EQ(static_cast<int>(s.exec_set_params_from_symbol(
                      exec, node, f.ddev, sym, 64, 0, k)),
                  kInvalidSymbol);
        EXPECT_EQ(static_cast<int>(s.exec_set_params_to_symbol(
                      exec, node, sym, f.hsrc, 64, 0, k)),
                  kInvalidSymbol);
      }
    }

    // 符号解析先于一切（R41/R42/R44/F12-F15 实测）：
    EXPECT_EQ(static_cast<int>(s.add_memcpy_node_from_symbol(
                  &out, nullptr, nullptr, 0, f.ddev, nullptr, 64, 0, cudaMemcpyDeviceToHost)),
              kInvalidSymbol);  // graph=NULL 压不住 13
    EXPECT_EQ(static_cast<int>(s.set_params_from_symbol(
                  nullptr, f.ddev, nullptr, 64, 0, cudaMemcpyDeviceToHost)),
              kInvalidSymbol);  // node=NULL 压不住 13
    EXPECT_EQ(static_cast<int>(s.exec_set_params_from_symbol(
                  nullptr, node, f.ddev, nullptr, 64, 0, cudaMemcpyDeviceToHost)),
              kInvalidSymbol);  // exec=NULL 压不住 13
    EXPECT_EQ(static_cast<int>(s.add_memcpy_node_to_symbol(
                  &out, g, nullptr, 0, nullptr, nullptr, 0, 16,
                  cudaMemcpyDeviceToHost)),
              kInvalidSymbol);  // count=0 + offset + 非法 kind 组合也压不住

    // 失败后节点保留旧参数（D2 实测：Set 家族失败后 GetParams 不变）。
    cudaMemcpy3DParms back = {};
    EXPECT_EQ(static_cast<int>(s.get_params(node, &back)), kSuccess);
    EXPECT_TRUE(ParmsEqualExpected(back, p1));

    s.graph_exec_destroy(exec);
    s.graph_destroy(g);
    f.Cleanup(s);
  }
}

// ── 节点类型：我们建的节点必须是 Memcpy（驱动侧判）─────────────────────────
TEST(GraphA3a, NodeGetTypeIsMemcpy) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }
  if (!EnsureRuntimeReady()) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  DriverNodeTypeFn dnt = DriverNodeType();
  ASSERT_TRUE(dnt != nullptr);

  const Side official = LoadOfficial();
  const Side ours = LoadOurs();
  ASSERT_TRUE(official.ok && ours.ok);

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;
    Fixtures f;
    ASSERT_TRUE(f.Init(s));
    cudaGraph_t g = nullptr;
    ASSERT_TRUE(s.graph_create(&g, 0) == cudaSuccess);

    cudaGraphNode_t n1 = nullptr;
    const cudaMemcpy3DParms p = MakeParms(f.hsrc, f.ddev, 64, 1);
    ASSERT_TRUE(s.add_memcpy_node(&n1, g, nullptr, 0, &p) == cudaSuccess);
    cudaGraphNode_t n2 = nullptr;
    ASSERT_TRUE(s.add_memcpy_node1d(&n2, g, nullptr, 0, f.ddev, f.hsrc, 64,
                                    cudaMemcpyHostToDevice) == cudaSuccess);

    CUgraphNodeType t1 = static_cast<CUgraphNodeType>(-1);
    CUgraphNodeType t2 = static_cast<CUgraphNodeType>(-1);
    EXPECT_EQ(static_cast<int>(dnt(reinterpret_cast<CUgraphNode>(n1), &t1)), 0);
    EXPECT_EQ(static_cast<int>(dnt(reinterpret_cast<CUgraphNode>(n2), &t2)), 0);
    EXPECT_EQ(static_cast<int>(t1), static_cast<int>(CU_GRAPH_NODE_TYPE_MEMCPY));
    EXPECT_EQ(static_cast<int>(t2), static_cast<int>(CU_GRAPH_NODE_TYPE_MEMCPY));
    // runtime 侧查询也必须是 Memcpy（cudaGraphNodeTypeMemcpy == 1）。
    cudaGraphNodeType rt1 = static_cast<cudaGraphNodeType>(-1);
    cudaGraphNodeType rt2 = static_cast<cudaGraphNodeType>(-1);
    EXPECT_EQ(static_cast<int>(s.node_get_type(n1, &rt1)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.node_get_type(n2, &rt2)), kSuccess);
    EXPECT_EQ(static_cast<int>(rt1), static_cast<int>(cudaGraphNodeTypeMemcpy));
    EXPECT_EQ(static_cast<int>(rt2), static_cast<int>(cudaGraphNodeTypeMemcpy));

    s.graph_destroy(g);
    f.Cleanup(s);
  }
}
