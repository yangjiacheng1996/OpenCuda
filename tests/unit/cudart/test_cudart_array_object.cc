// OpenCuda · 单元测试 · libcudart「array / mipmapped array 对象族」（13 个符号）
//
// 任务：T-m7-array-mipmapped-objects · SA-0048（重派自 SA-0041）
//
// ── 验证策略：「同一进程、官方那侧 / 我们那侧、并排比对」────────────────────
//
// 与 test_cudart_runtime_memset_array.cc 同一套做法：
//   * 从**产物**（我们那份）dlsym 取 13 个符号；
//   * 从**改名副本**（官方那份）dlsym 取对照符号；
//   * 同一输入两边各做一次 → 比对返回值（必须完全相等）与出参（逐字段相等）。
//
// ── 这一批特有的验收点 ───────────────────────────────────────────────────────
//
// 1. **round-trip**：22 种 desc → cudaMallocArray → cudaGetChannelDesc /
//    cudaArrayGetInfo → 逐字段等于输入（正向+反向映射表复合无损）；
// 2. **几何**：1D/2D/3D/cubemap 的 extent 读回（含 depth=0 与 depth>1）；
// 3. **flags**：合法集合保留、非法集合拒绝（逐 API 的实测规则）；
// 4. **校验顺序**：每个符号的「两个参数同时非法」组合，产品码 == 官方码；
// 5. **交叉验证**（任务书 §七.6）：官方建的 array 我们读 == 官方读；
//    我们建的 array 官方读 == 我们读。
//
// ⚠️ **不进单测的输入**（AGENTS.md §9.2.1 第 3 条）：
//   * 二次释放（官方段错误，实测 core dump）；
//   * 伪造句柄（官方段错误）；
//   * mip 句柄混用喂给 array API（官方回 20 不崩，但驱动读的是垃圾字段，
//     属 UB 边缘 → 只进实测表 docs/reports/surface/SA-0041.md，不进单测）。
//
// ── 前置条件 ────────────────────────────────────────────────────────────────
//
// 改名副本没准备好 → SKIP（不是失败）；理由同 cudart_test_support.h。

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

#include "cublaslt/cublas_test_support.h"  // QueryDynamicSymbol / SymbolBinding（通用 ELF 解析）
#include "cudart/cudart_test_support.h"
#include "test_framework.h"

namespace {

using opencuda::cudart_test::OfficialSymbol;
using opencuda::cudart_test::ProductSymbol;

// ── 这 13 个符号的函数指针类型（**显式**写，不用 decltype）─────────────────
using MallocArrayFn = cudaError_t (*)(cudaArray_t*, const cudaChannelFormatDesc*, size_t, size_t,
                                      unsigned int);
using Malloc3DArrayFn = cudaError_t (*)(cudaArray_t*, const cudaChannelFormatDesc*, cudaExtent,
                                        unsigned int);
using FreeArrayFn = cudaError_t (*)(cudaArray_t);
using MallocMipFn = cudaError_t (*)(cudaMipmappedArray_t*, const cudaChannelFormatDesc*,
                                    cudaExtent, unsigned int, unsigned int);
using FreeMipFn = cudaError_t (*)(cudaMipmappedArray_t);
using GetChannelDescFn = cudaError_t (*)(cudaChannelFormatDesc*, cudaArray_const_t);
using ArrayGetInfoFn = cudaError_t (*)(cudaChannelFormatDesc*, cudaExtent*, unsigned int*,
                                       cudaArray_t);
using ArrayGetPlaneFn = cudaError_t (*)(cudaArray_t*, cudaArray_t, unsigned int);
using ArrayMemReqFn = cudaError_t (*)(cudaArrayMemoryRequirements*, cudaArray_t, int);
using ArraySparseFn = cudaError_t (*)(cudaArraySparseProperties*, cudaArray_t);
using MipMemReqFn = cudaError_t (*)(cudaArrayMemoryRequirements*, cudaMipmappedArray_t, int);
using MipSparseFn = cudaError_t (*)(cudaArraySparseProperties*, cudaMipmappedArray_t);
using GetMipLevelFn = cudaError_t (*)(cudaArray_t*, cudaMipmappedArray_const_t, unsigned int);
using LocalCountFn = unsigned long long (*)(void);

// 官方侧辅助（都从改名副本取）—— 只用于准备 / 对照 / 清理。
using SetDeviceFn = cudaError_t (*)(int);
using MallocFn = cudaError_t (*)(void**, size_t);
using FreeFn = cudaError_t (*)(void*);

// 这 13 个符号（产物级检查用）。
const char* const kThirteenSymbols[] = {
    "cudaMallocArray",
    "cudaMalloc3DArray",
    "cudaFreeArray",
    "cudaMallocMipmappedArray",
    "cudaFreeMipmappedArray",
    "cudaGetChannelDesc",
    "cudaArrayGetInfo",
    "cudaArrayGetPlane",
    "cudaArrayGetMemoryRequirements",
    "cudaArrayGetSparseProperties",
    "cudaMipmappedArrayGetMemoryRequirements",
    "cudaMipmappedArrayGetSparseProperties",
    "cudaGetMipmappedArrayLevel",
};

// 官方实测（2026-12-05，CUDA 13.0）的行为常量。
constexpr int kInvalidValue = 1;             // cudaErrorInvalidValue
constexpr int kInvalidChannelDescriptor = 20;  // cudaErrorInvalidChannelDescriptor
constexpr int kInvalidResourceHandle = 400;  // cudaErrorInvalidResourceHandle

// ── 双侧函数表 ───────────────────────────────────────────────────────────────
struct Fns {
  MallocArrayFn malloc_array = nullptr;
  Malloc3DArrayFn malloc3d_array = nullptr;
  FreeArrayFn free_array = nullptr;
  MallocMipFn malloc_mip = nullptr;
  FreeMipFn free_mip = nullptr;
  GetChannelDescFn get_channel_desc = nullptr;
  ArrayGetInfoFn array_get_info = nullptr;
  ArrayGetPlaneFn array_get_plane = nullptr;
  ArrayMemReqFn array_mem_req = nullptr;
  ArraySparseFn array_sparse = nullptr;
  MipMemReqFn mip_mem_req = nullptr;
  MipSparseFn mip_sparse = nullptr;
  GetMipLevelFn get_mip_level = nullptr;
  SetDeviceFn set_device = nullptr;
  MallocFn malloc = nullptr;
  FreeFn free = nullptr;
  bool ok = false;
};

const Fns& Product() {
  static Fns fns;
  static bool tried = false;
  if (!tried) {
    tried = true;
    fns.malloc_array = ProductSymbol<MallocArrayFn>("cudaMallocArray");
    fns.malloc3d_array = ProductSymbol<Malloc3DArrayFn>("cudaMalloc3DArray");
    fns.free_array = ProductSymbol<FreeArrayFn>("cudaFreeArray");
    fns.malloc_mip = ProductSymbol<MallocMipFn>("cudaMallocMipmappedArray");
    fns.free_mip = ProductSymbol<FreeMipFn>("cudaFreeMipmappedArray");
    fns.get_channel_desc = ProductSymbol<GetChannelDescFn>("cudaGetChannelDesc");
    fns.array_get_info = ProductSymbol<ArrayGetInfoFn>("cudaArrayGetInfo");
    fns.array_get_plane = ProductSymbol<ArrayGetPlaneFn>("cudaArrayGetPlane");
    fns.array_mem_req = ProductSymbol<ArrayMemReqFn>("cudaArrayGetMemoryRequirements");
    fns.array_sparse = ProductSymbol<ArraySparseFn>("cudaArrayGetSparseProperties");
    fns.mip_mem_req =
        ProductSymbol<MipMemReqFn>("cudaMipmappedArrayGetMemoryRequirements");
    fns.mip_sparse = ProductSymbol<MipSparseFn>("cudaMipmappedArrayGetSparseProperties");
    fns.get_mip_level = ProductSymbol<GetMipLevelFn>("cudaGetMipmappedArrayLevel");
    fns.set_device = ProductSymbol<SetDeviceFn>("cudaSetDevice");
    fns.malloc = ProductSymbol<MallocFn>("cudaMalloc");
    fns.free = ProductSymbol<FreeFn>("cudaFree");
    fns.ok = fns.malloc_array != nullptr && fns.malloc3d_array != nullptr &&
             fns.free_array != nullptr && fns.malloc_mip != nullptr && fns.free_mip != nullptr &&
             fns.get_channel_desc != nullptr && fns.array_get_info != nullptr &&
             fns.array_get_plane != nullptr && fns.array_mem_req != nullptr &&
             fns.array_sparse != nullptr && fns.mip_mem_req != nullptr &&
             fns.mip_sparse != nullptr && fns.get_mip_level != nullptr;
  }
  return fns;
}

const Fns& Official() {
  static Fns fns;
  static bool tried = false;
  if (!tried) {
    tried = true;
    fns.malloc_array = OfficialSymbol<MallocArrayFn>("cudaMallocArray");
    fns.malloc3d_array = OfficialSymbol<Malloc3DArrayFn>("cudaMalloc3DArray");
    fns.free_array = OfficialSymbol<FreeArrayFn>("cudaFreeArray");
    fns.malloc_mip = OfficialSymbol<MallocMipFn>("cudaMallocMipmappedArray");
    fns.free_mip = OfficialSymbol<FreeMipFn>("cudaFreeMipmappedArray");
    fns.get_channel_desc = OfficialSymbol<GetChannelDescFn>("cudaGetChannelDesc");
    fns.array_get_info = OfficialSymbol<ArrayGetInfoFn>("cudaArrayGetInfo");
    fns.array_get_plane = OfficialSymbol<ArrayGetPlaneFn>("cudaArrayGetPlane");
    fns.array_mem_req = OfficialSymbol<ArrayMemReqFn>("cudaArrayGetMemoryRequirements");
    fns.array_sparse = OfficialSymbol<ArraySparseFn>("cudaArrayGetSparseProperties");
    fns.mip_mem_req =
        OfficialSymbol<MipMemReqFn>("cudaMipmappedArrayGetMemoryRequirements");
    fns.mip_sparse = OfficialSymbol<MipSparseFn>("cudaMipmappedArrayGetSparseProperties");
    fns.get_mip_level = OfficialSymbol<GetMipLevelFn>("cudaGetMipmappedArrayLevel");
    fns.set_device = OfficialSymbol<SetDeviceFn>("cudaSetDevice");
    fns.malloc = OfficialSymbol<MallocFn>("cudaMalloc");
    fns.free = OfficialSymbol<FreeFn>("cudaFree");
    fns.ok = fns.malloc_array != nullptr && fns.malloc3d_array != nullptr &&
             fns.free_array != nullptr && fns.malloc_mip != nullptr && fns.free_mip != nullptr &&
             fns.get_channel_desc != nullptr && fns.array_get_info != nullptr &&
             fns.array_get_plane != nullptr && fns.array_mem_req != nullptr &&
             fns.array_sparse != nullptr && fns.mip_mem_req != nullptr &&
             fns.mip_sparse != nullptr && fns.get_mip_level != nullptr;
  }
  return fns;
}

// 统一的前置检查：产物 + 改名副本 + 官方 runtime 可用。
bool Ready() {
  if (opencuda::cudart_test::OpenProduct() == nullptr) {
    return false;
  }
  if (opencuda::cudart_test::OpenOfficialCopy() == nullptr) {
    return false;
  }
  const Fns& official = Official();
  if (!official.ok) {
    return false;
  }
  if (official.set_device(0) != cudaSuccess) {
    return false;
  }
  void* probe = nullptr;
  if (official.malloc(&probe, 16) != cudaSuccess) {
    return false;
  }
  official.free(probe);
  return true;
}

// ── 小工具 ───────────────────────────────────────────────────────────────────

cudaChannelFormatDesc MkDesc(int x, int y, int z, int w, int f) {
  cudaChannelFormatDesc d;
  d.x = x;
  d.y = y;
  d.z = z;
  d.w = w;
  d.f = static_cast<cudaChannelFormatKind>(f);
  return d;
}

bool DescEquals(const cudaChannelFormatDesc& a, const cudaChannelFormatDesc& b) {
  return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w &&
         static_cast<int>(a.f) == static_cast<int>(b.f);
}

void ExpectDescEq(const cudaChannelFormatDesc& got, const cudaChannelFormatDesc& want,
                  const char* what) {
  EXPECT_EQ(got.x, want.x);
  EXPECT_EQ(got.y, want.y);
  EXPECT_EQ(got.z, want.z);
  EXPECT_EQ(got.w, want.w);
  EXPECT_EQ(static_cast<int>(got.f), static_cast<int>(want.f));
  (void)what;
}

// 用某一侧的 malloc_array 建一个 array，并用**同一侧**的 getinfo/getchdesc 读回。
struct ReadBack {
  int alloc_rc = -12345;
  int info_rc = -12345;
  int desc_rc = -12345;
  cudaChannelFormatDesc info_desc = {};
  cudaExtent extent = {};
  unsigned int flags = 0xdeadbeef;
  cudaChannelFormatDesc desc = {};
};

ReadBack AllocAndRead(const Fns& f, const cudaChannelFormatDesc& desc, size_t width,
                      size_t height, unsigned int flags) {
  ReadBack rb;
  cudaArray_t a = nullptr;
  rb.alloc_rc = static_cast<int>(f.malloc_array(&a, &desc, width, height, flags));
  if (rb.alloc_rc != 0 || a == nullptr) {
    return rb;
  }
  rb.info_rc = static_cast<int>(f.array_get_info(&rb.info_desc, &rb.extent, &rb.flags, a));
  rb.desc_rc = static_cast<int>(f.get_channel_desc(&rb.desc, a));
  f.free_array(a);
  return rb;
}

// ════════════════════════════════════════════════════════════════════════════
// 用例
// ════════════════════════════════════════════════════════════════════════════

TEST(ArrayObject, ProductExportsAllThirteen) {
  if (opencuda::cudart_test::OpenProduct() == nullptr) {
    SKIP_TEST("产物不在可执行文件同目录");
  }
  for (const char* name : kThirteenSymbols) {
    EXPECT_TRUE(ProductSymbol<void*>(name) != nullptr);
  }
  EXPECT_TRUE(
      ProductSymbol<LocalCountFn>("opencuda_cudart_array_object_local_count") != nullptr);
}

TEST(ArrayObject, RoundTripBasicFormats) {
  if (!Ready()) SKIP_TEST("产物 / 改名副本 / 官方 runtime 未就绪");
  const Fns& p = Product();
  const Fns& o = Official();
  // 22 种常用 desc（任务书 §九.1 的 round-trip 集合 + 2/4 通道扩展）。
  const cudaChannelFormatDesc descs[] = {
      MkDesc(8, 0, 0, 0, 0),    // int8
      MkDesc(8, 0, 0, 0, 1),    // uint8
      MkDesc(16, 0, 0, 0, 0),   // int16
      MkDesc(16, 0, 0, 0, 1),   // uint16
      MkDesc(32, 0, 0, 0, 0),   // int32
      MkDesc(32, 0, 0, 0, 1),   // uint32
      MkDesc(16, 0, 0, 0, 2),   // half
      MkDesc(32, 0, 0, 0, 2),   // float
      MkDesc(8, 8, 0, 0, 0),    // short2
      MkDesc(8, 8, 0, 0, 1),    // uchar2
      MkDesc(16, 16, 0, 0, 0),  // int2
      MkDesc(16, 16, 0, 0, 1),  // ushort2
      MkDesc(32, 32, 0, 0, 1),  // uint2
      MkDesc(32, 32, 0, 0, 2),  // float2
      MkDesc(8, 8, 8, 8, 0),    // char4
      MkDesc(8, 8, 8, 8, 1),    // uchar4
      MkDesc(16, 16, 16, 16, 0),  // int4
      MkDesc(16, 16, 16, 16, 1),  // ushort4
      MkDesc(32, 32, 32, 32, 1),  // uint4
      MkDesc(32, 32, 32, 32, 2),  // float4
      MkDesc(16, 16, 16, 16, 2),  // half4
      MkDesc(8, 8, 8, 8, 2),    // 8 位 Float 不存在 → 这个应当被拒（见下）
  };
  // 前 21 种：round-trip 必须无损（官方与产品都验）。
  for (size_t i = 0; i < 21; ++i) {
    const cudaChannelFormatDesc in = descs[i];
    ReadBack po = AllocAndRead(p, in, 64, 16, 0);
    EXPECT_EQ(po.alloc_rc, 0);
    EXPECT_EQ(po.info_rc, 0);
    EXPECT_EQ(po.desc_rc, 0);
    ExpectDescEq(po.info_desc, in, "info");
    ExpectDescEq(po.desc, in, "chdesc");
    EXPECT_EQ(po.extent.width, 64u);
    EXPECT_EQ(po.extent.height, 16u);
    EXPECT_EQ(po.extent.depth, 0u);
    EXPECT_EQ(po.flags, 0u);
    // 官方侧同样无损（对照：证明「输入本身就该 round-trip」）。
    ReadBack oo = AllocAndRead(o, in, 64, 16, 0);
    EXPECT_EQ(oo.alloc_rc, 0);
    ExpectDescEq(oo.info_desc, in, "official-info");
    ExpectDescEq(oo.desc, in, "official-chdesc");
    // 产品与官方逐字段一致。
    EXPECT_TRUE(DescEquals(po.info_desc, oo.info_desc));
    EXPECT_TRUE(DescEquals(po.desc, oo.desc));
  }
  // 第 22 种：8 位 Float → 官方 20，产品也必须 20。
  ReadBack p22 = AllocAndRead(p, descs[21], 64, 16, 0);
  ReadBack o22 = AllocAndRead(o, descs[21], 64, 16, 0);
  EXPECT_EQ(p22.alloc_rc, o22.alloc_rc);
  EXPECT_EQ(p22.alloc_rc, kInvalidChannelDescriptor);
}

TEST(ArrayObject, RoundTripFixedFormats) {
  if (!Ready()) SKIP_TEST("产物 / 改名副本 / 官方 runtime 未就绪");
  const Fns& p = Product();
  const Fns& o = Official();
  // Normalized（kind 5..16）+ 块压缩（17..30）+ 1010102（31）：固定组合。
  const cudaChannelFormatDesc fixed[] = {
      MkDesc(8, 0, 0, 0, 5),      MkDesc(8, 8, 0, 0, 6),      MkDesc(8, 8, 8, 8, 7),
      MkDesc(16, 0, 0, 0, 8),     MkDesc(16, 16, 0, 0, 9),    MkDesc(16, 16, 16, 16, 10),
      MkDesc(8, 0, 0, 0, 11),     MkDesc(8, 8, 0, 0, 12),     MkDesc(8, 8, 8, 8, 13),
      MkDesc(16, 0, 0, 0, 14),    MkDesc(16, 16, 0, 0, 15),   MkDesc(16, 16, 16, 16, 16),
      MkDesc(8, 8, 8, 8, 17),     MkDesc(8, 8, 8, 8, 18),     MkDesc(8, 8, 8, 8, 19),
      MkDesc(8, 8, 8, 8, 20),     MkDesc(8, 8, 8, 8, 21),     MkDesc(8, 8, 8, 8, 22),
      MkDesc(8, 0, 0, 0, 23),     MkDesc(8, 0, 0, 0, 24),     MkDesc(8, 8, 0, 0, 25),
      MkDesc(8, 8, 0, 0, 26),     MkDesc(16, 16, 16, 0, 27),  MkDesc(16, 16, 16, 0, 28),
      MkDesc(8, 8, 8, 8, 29),     MkDesc(8, 8, 8, 8, 30),     MkDesc(10, 10, 10, 2, 31),
  };
  for (const cudaChannelFormatDesc& in : fixed) {
    ReadBack po = AllocAndRead(p, in, 64, 16, 0);
    EXPECT_EQ(po.alloc_rc, 0);
    EXPECT_EQ(po.info_rc, 0);
    EXPECT_EQ(po.desc_rc, 0);
    ExpectDescEq(po.info_desc, in, "info");
    ExpectDescEq(po.desc, in, "chdesc");
    ReadBack oo = AllocAndRead(o, in, 64, 16, 0);
    EXPECT_EQ(oo.alloc_rc, 0);
    EXPECT_TRUE(DescEquals(po.info_desc, oo.info_desc));
    EXPECT_TRUE(DescEquals(po.desc, oo.desc));
  }
}

TEST(ArrayObject, GeometryOneDTwoDThreeD) {
  if (!Ready()) SKIP_TEST("产物 / 改名副本 / 官方 runtime 未就绪");
  const Fns& p = Product();
  const Fns& o = Official();
  const cudaChannelFormatDesc d8 = MkDesc(8, 0, 0, 0, 0);

  struct GeoCase {
    bool use3d;
    size_t w, h, d;
    unsigned int flags;
    size_t ew, eh, ed;  // 期望读回的 extent
    unsigned int eflags;
  };
  const GeoCase cases[] = {
      /*1D*/ {false, 64, 0, 0, 0, 64, 0, 0, 0},
      /*2D*/ {false, 64, 16, 0, 0, 64, 16, 0, 0},
      /*3D depth 0*/ {true, 64, 16, 0, 0, 64, 16, 0, 0},
      /*3D depth 1*/ {true, 64, 16, 1, 0, 64, 16, 1, 0},
      /*3D depth 4, flags 0（官方不补 LAYERED）*/ {true, 64, 16, 4, 0, 64, 16, 4, 0},
      /*3D depth 4, flags 1*/ {true, 64, 16, 4, 1, 64, 16, 4, 1},
      /*cubemap depth 6 flags 4*/ {true, 64, 64, 6, 4, 64, 64, 6, 4},
  };
  for (const GeoCase& c : cases) {
    cudaArray_t pa = nullptr;
    cudaArray_t oa = nullptr;
    int pc = c.use3d ? static_cast<int>(p.malloc3d_array(&pa, &d8, cudaExtent{c.w, c.h, c.d},
                                                         c.flags))
                     : static_cast<int>(p.malloc_array(&pa, &d8, c.w, c.h, c.flags));
    int oc = c.use3d ? static_cast<int>(o.malloc3d_array(&oa, &d8, cudaExtent{c.w, c.h, c.d},
                                                         c.flags))
                     : static_cast<int>(o.malloc_array(&oa, &d8, c.w, c.h, c.flags));
    EXPECT_EQ(pc, oc);
    ASSERT_EQ(pc, 0);
    cudaChannelFormatDesc pd = {}, od = {};
    cudaExtent pe = {}, oe = {};
    unsigned int pf = 0xdeadbeef, of = 0xdeadbeef;
    EXPECT_EQ(static_cast<int>(p.array_get_info(&pd, &pe, &pf, pa)), 0);
    EXPECT_EQ(static_cast<int>(o.array_get_info(&od, &oe, &of, oa)), 0);
    // 产品读回 == 期望 == 官方读回。
    EXPECT_EQ(pe.width, c.ew);
    EXPECT_EQ(pe.height, c.eh);
    EXPECT_EQ(pe.depth, c.ed);
    EXPECT_EQ(pf, c.eflags);
    EXPECT_EQ(oe.width, c.ew);
    EXPECT_EQ(oe.height, c.eh);
    EXPECT_EQ(oe.depth, c.ed);
    EXPECT_EQ(pf, of);
    EXPECT_TRUE(DescEquals(pd, od));
    p.free_array(pa);
    o.free_array(oa);
  }
}

TEST(ArrayObject, FlagsGridMatchesOfficial) {
  if (!Ready()) SKIP_TEST("产物 / 改名副本 / 官方 runtime 未就绪");
  const Fns& p = Product();
  const Fns& o = Official();
  const cudaChannelFormatDesc d8 = MkDesc(8, 0, 0, 0, 0);

  // ── 几何 × flags 全网格 ────────────────────────────────────────────────────
  //
  // 判据：**产品 rc == 官方 rc**；成功时**读回的 flags == 输入 flags**（两侧
  // 各自读回且相等）。
  //
  // 依据（docs/reports/surface/SA-0041.md §flags）：实测 385 个 (几何, flags)
  // 组合上「官方 runtime 的裁决 == 驱动的裁决」（0 不一致）→ 官方是把 flags
  // 原样交给驱动、由驱动裁决的。我们的实现同样把 flags 原样透传（desc 非法
  // 且 flags≠0 时用驱动探针裁决）→ 应逐点一致。
  //
  // ⚠️ 这里**不写死**「哪些 flags 合法」—— 驱动的裁决不是简单位掩码
  //   （0x42 拒 / 0x48 收、0x1c0 拒 / 0x180 收、0x80000000 只收在部分几何），
  //   写死了反而会把「官方与驱动一致但掩码之外」的行为判错。
  struct Geo {
    const char* name;
    bool use3d;
    bool use_mip;
    size_t w, h, d;
  };
  const Geo geos[] = {
      {"2D", false, false, 64, 16, 0},
      {"1D", false, false, 64, 0, 0},
      {"3D-d1", true, false, 64, 16, 1},
      {"3D-d4", true, false, 64, 16, 4},
      {"3D-d6", true, false, 64, 64, 6},
      {"mip-d0", false, true, 64, 64, 0},
      {"mip-d1", false, true, 64, 64, 1},
      {"mip-d6", false, true, 64, 64, 6},
  };
  const unsigned flags_list[] = {
      0x0u,   0x1u,   0x2u,   0x4u,   0x8u,   0xau,  0x10u,  0x20u,  0x40u,
      0x80u,  0x100u, 0x200u, 0x1000u, 0x3u,  0x5u,  0x6u,   0x7u,   0x42u,
      0x48u,  0x88u,  0x180u, 0x1c0u, 0x80000000u, 0xffffffffu};
  for (const Geo& g : geos) {
    for (unsigned flags : flags_list) {
      cudaArray_t pa = nullptr;
      cudaArray_t oa = nullptr;
      cudaMipmappedArray_t pm = nullptr;
      cudaMipmappedArray_t om = nullptr;
      int pc, oc;
      if (g.use_mip) {
        pc = static_cast<int>(
            p.malloc_mip(&pm, &d8, cudaExtent{g.w, g.h, g.d}, 1, flags));
        oc = static_cast<int>(
            o.malloc_mip(&om, &d8, cudaExtent{g.w, g.h, g.d}, 1, flags));
      } else if (g.use3d) {
        pc = static_cast<int>(p.malloc3d_array(&pa, &d8, cudaExtent{g.w, g.h, g.d}, flags));
        oc = static_cast<int>(o.malloc3d_array(&oa, &d8, cudaExtent{g.w, g.h, g.d}, flags));
      } else {
        pc = static_cast<int>(p.malloc_array(&pa, &d8, g.w, g.h, flags));
        oc = static_cast<int>(o.malloc_array(&oa, &d8, g.w, g.h, flags));
      }
      EXPECT_EQ(pc, oc);
      if (pc == 0) {
        unsigned pf = 0xdeadbeef, of = 0xdeadbeef;
        if (g.use_mip) {
          cudaArray_t la = nullptr;
          EXPECT_EQ(static_cast<int>(p.get_mip_level(&la, pm, 0)), 0);
          EXPECT_EQ(static_cast<int>(p.array_get_info(nullptr, nullptr, &pf, la)), 0);
          EXPECT_EQ(static_cast<int>(o.get_mip_level(&la, om, 0)), 0);
          EXPECT_EQ(static_cast<int>(o.array_get_info(nullptr, nullptr, &of, la)), 0);
          p.free_mip(pm);
          o.free_mip(om);
        } else {
          EXPECT_EQ(static_cast<int>(p.array_get_info(nullptr, nullptr, &pf, pa)), 0);
          EXPECT_EQ(static_cast<int>(o.array_get_info(nullptr, nullptr, &of, oa)), 0);
          p.free_array(pa);
          o.free_array(oa);
        }
        EXPECT_EQ(pf, flags);  // flags 保留（读回 == 输入）
        EXPECT_EQ(pf, of);     // 产品读回 == 官方读回
      }
    }
  }

  // ── 锚点断言（文档化行为，防「两边一起错」）───────────────────────────────
  {
    cudaArray_t a = nullptr;
    // 2D + surface → 0 且保留
    EXPECT_EQ(static_cast<int>(p.malloc_array(&a, &d8, 64, 16, 0x2)), 0);
    unsigned f = 0;
    p.array_get_info(nullptr, nullptr, &f, a);
    EXPECT_EQ(f, 0x2u);
    p.free_array(a);
    // 2D + layered → 1
    EXPECT_EQ(static_cast<int>(p.malloc_array(&a, &d8, 64, 16, 0x1)), kInvalidValue);
    // 3D depth1 + cubemap → 1；depth6 + cubemap → 0
    EXPECT_EQ(static_cast<int>(p.malloc3d_array(&a, &d8, cudaExtent{64, 16, 1}, 0x4)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(p.malloc3d_array(&a, &d8, cudaExtent{64, 64, 6}, 0x4)), 0);
    p.free_array(a);
    // 3D depth1 + gather → 1
    EXPECT_EQ(static_cast<int>(p.malloc3d_array(&a, &d8, cudaExtent{64, 16, 1}, 0x8)),
              kInvalidValue);
  }
}

TEST(ArrayObject, InvalidDescRejected) {
  if (!Ready()) SKIP_TEST("产物 / 改名副本 / 官方 runtime 未就绪");
  const Fns& p = Product();
  const Fns& o = Official();
  const cudaChannelFormatDesc bad[] = {
      MkDesc(0, 0, 0, 0, 3),     // None
      MkDesc(8, 0, 0, 0, 4),     // NV12（本平台建不出）
      MkDesc(8, 0, 0, 0, 99),    // kind 越界
      MkDesc(8, 0, 0, 0, -1),    // kind 负
      MkDesc(8, 0, 0, 0, 32),    // kind 越界上
      MkDesc(4, 0, 0, 0, 1),     // 位数 4
      MkDesc(24, 0, 0, 0, 1),    // 位数 24
      MkDesc(64, 0, 0, 0, 1),    // 位数 64
      MkDesc(8, 16, 0, 0, 0),    // 位数不一致
      MkDesc(8, 8, 8, 0, 1),     // 3 通道
      MkDesc(8, 0, 0, 0, 2),     // 8 位 Float
      MkDesc(16, 0, 0, 0, 5),    // Normalized 位数不符
      MkDesc(8, 8, 0, 0, 5),     // Normalized 通道数不符
      MkDesc(8, 0, 0, 0, 17),    // BC 通道数不符
  };
  for (const cudaChannelFormatDesc& d : bad) {
    // 2D API
    cudaArray_t pa = nullptr, oa = nullptr;
    int pc = static_cast<int>(p.malloc_array(&pa, &d, 64, 16, 0));
    int oc = static_cast<int>(o.malloc_array(&oa, &d, 64, 16, 0));
    EXPECT_EQ(pc, oc);
    EXPECT_EQ(pc, kInvalidChannelDescriptor);
    // 3D API
    pc = static_cast<int>(p.malloc3d_array(&pa, &d, cudaExtent{64, 16, 1}, 0));
    oc = static_cast<int>(o.malloc3d_array(&oa, &d, cudaExtent{64, 16, 1}, 0));
    EXPECT_EQ(pc, oc);
    EXPECT_EQ(pc, kInvalidChannelDescriptor);
    // mip API
    cudaMipmappedArray_t pm = nullptr, om = nullptr;
    pc = static_cast<int>(p.malloc_mip(&pm, &d, cudaExtent{64, 64, 0}, 3, 0));
    oc = static_cast<int>(o.malloc_mip(&om, &d, cudaExtent{64, 64, 0}, 3, 0));
    EXPECT_EQ(pc, oc);
    EXPECT_EQ(pc, kInvalidChannelDescriptor);
  }
}

TEST(ArrayObject, NullAndOrderPaths) {
  if (!Ready()) SKIP_TEST("产物 / 改名副本 / 官方 runtime 未就绪");
  const Fns& p = Product();
  const Fns& o = Official();
  const cudaChannelFormatDesc d8 = MkDesc(8, 0, 0, 0, 0);
  const cudaChannelFormatDesc df99 = MkDesc(8, 0, 0, 0, 99);

  // 每个场景两边各调一次 → 比对返回码。
  auto check = [&](const char* name, int pc, int oc, int expected) {
    EXPECT_EQ(pc, oc);
    if (expected >= 0) {
      EXPECT_EQ(pc, expected);
    }
    (void)name;
  };

  // cudaMallocArray
  check("null-out", static_cast<int>(p.malloc_array(nullptr, &d8, 64, 0, 0)),
        static_cast<int>(o.malloc_array(nullptr, &d8, 64, 0, 0)), kInvalidValue);
  {
    cudaArray_t a = nullptr;
    int pc = static_cast<int>(p.malloc_array(&a, nullptr, 64, 0, 0));
    int oc = static_cast<int>(o.malloc_array(&a, nullptr, 64, 0, 0));
    check("mallocarray-null-desc", pc, oc, kInvalidValue);
    pc = static_cast<int>(p.malloc_array(&a, &d8, 0, 0, 0));
    oc = static_cast<int>(o.malloc_array(&a, &d8, 0, 0, 0));
    check("mallocarray-width0", pc, oc, kInvalidValue);
    pc = static_cast<int>(p.malloc_array(&a, &df99, 0, 0, 0));
    oc = static_cast<int>(o.malloc_array(&a, &df99, 0, 0, 0));
    check("mallocarray-f99-width0", pc, oc, kInvalidValue);  // width 先于 desc 格式
    pc = static_cast<int>(p.malloc_array(nullptr, &df99, 64, 0, 0));
    oc = static_cast<int>(o.malloc_array(nullptr, &df99, 64, 0, 0));
    check("mallocarray-null-f99", pc, oc, kInvalidValue);  // 出参先于 desc 格式
    pc = static_cast<int>(p.malloc_array(&a, &df99, 64, 16, 1));
    oc = static_cast<int>(o.malloc_array(&a, &df99, 64, 16, 1));
    check("mallocarray-f1-f99", pc, oc, kInvalidValue);  // 2D：flags 先于 desc 格式
  }
  // cudaMalloc3DArray
  {
    cudaArray_t a = nullptr;
    int pc = static_cast<int>(p.malloc3d_array(nullptr, &d8, cudaExtent{64, 16, 1}, 0));
    int oc = static_cast<int>(o.malloc3d_array(nullptr, &d8, cudaExtent{64, 16, 1}, 0));
    check("malloc3d-null-out", pc, oc, kInvalidValue);
    pc = static_cast<int>(p.malloc3d_array(&a, nullptr, cudaExtent{64, 16, 1}, 0));
    oc = static_cast<int>(o.malloc3d_array(&a, nullptr, cudaExtent{64, 16, 1}, 0));
    check("malloc3d-null-desc", pc, oc, kInvalidValue);
    pc = static_cast<int>(p.malloc3d_array(&a, &d8, cudaExtent{0, 16, 1}, 0));
    oc = static_cast<int>(o.malloc3d_array(&a, &d8, cudaExtent{0, 16, 1}, 0));
    check("malloc3d-width0", pc, oc, kInvalidValue);
    pc = static_cast<int>(p.malloc3d_array(&a, &d8, cudaExtent{64, 0, 1}, 0));
    oc = static_cast<int>(o.malloc3d_array(&a, &d8, cudaExtent{64, 0, 1}, 0));
    check("malloc3d-height0", pc, oc, kInvalidValue);
    pc = static_cast<int>(p.malloc3d_array(&a, &d8, cudaExtent{0, 0, 0}, 0));
    oc = static_cast<int>(o.malloc3d_array(&a, &d8, cudaExtent{0, 0, 0}, 0));
    check("malloc3d-all0", pc, oc, kInvalidValue);
    pc = static_cast<int>(p.malloc3d_array(&a, &df99, cudaExtent{0, 16, 1}, 0));
    oc = static_cast<int>(o.malloc3d_array(&a, &df99, cudaExtent{0, 16, 1}, 0));
    check("malloc3d-f99-width0", pc, oc, kInvalidValue);  // width 先于 desc 格式
    pc = static_cast<int>(p.malloc3d_array(&a, &df99, cudaExtent{64, 16, 1}, 8));
    oc = static_cast<int>(o.malloc3d_array(&a, &df99, cudaExtent{64, 16, 1}, 8));
    check("malloc3d-f8-f99", pc, oc, kInvalidChannelDescriptor);  // 3D：desc 先于 flags
  }
  // cudaMallocMipmappedArray
  {
    cudaMipmappedArray_t m = nullptr;
    int pc = static_cast<int>(p.malloc_mip(nullptr, &d8, cudaExtent{64, 64, 0}, 3, 0));
    int oc = static_cast<int>(o.malloc_mip(nullptr, &d8, cudaExtent{64, 64, 0}, 3, 0));
    check("mip-null-out", pc, oc, kInvalidValue);
    pc = static_cast<int>(p.malloc_mip(&m, nullptr, cudaExtent{64, 64, 0}, 3, 0));
    oc = static_cast<int>(o.malloc_mip(&m, nullptr, cudaExtent{64, 64, 0}, 3, 0));
    check("mip-null-desc", pc, oc, kInvalidValue);
    pc = static_cast<int>(p.malloc_mip(&m, &d8, cudaExtent{0, 64, 0}, 3, 0));
    oc = static_cast<int>(o.malloc_mip(&m, &d8, cudaExtent{0, 64, 0}, 3, 0));
    check("mip-width0", pc, oc, kInvalidValue);
    pc = static_cast<int>(p.malloc_mip(nullptr, &d8, cudaExtent{64, 64, 0}, 0, 0));
    oc = static_cast<int>(o.malloc_mip(nullptr, &d8, cudaExtent{64, 64, 0}, 0, 0));
    check("mip-null-levels0", pc, oc, kInvalidValue);
    pc = static_cast<int>(p.malloc_mip(&m, &df99, cudaExtent{0, 64, 0}, 3, 0));
    oc = static_cast<int>(o.malloc_mip(&m, &df99, cudaExtent{0, 64, 0}, 3, 0));
    check("mip-f99-width0", pc, oc, kInvalidValue);
    pc = static_cast<int>(p.malloc_mip(&m, &df99, cudaExtent{64, 64, 0}, 3, 1));
    oc = static_cast<int>(o.malloc_mip(&m, &df99, cudaExtent{64, 64, 0}, 3, 1));
    check("mip-f1-f99", pc, oc, kInvalidValue);  // mip：flags 先于 desc 格式
  }
  // cudaFreeArray / cudaFreeMipmappedArray：NULL → 0
  check("free-null", static_cast<int>(p.free_array(nullptr)),
        static_cast<int>(o.free_array(nullptr)), 0);
  check("freemip-null", static_cast<int>(p.free_mip(nullptr)),
        static_cast<int>(o.free_mip(nullptr)), 0);
  // cudaGetChannelDesc
  {
    cudaArray_t a = nullptr;
    o.malloc_array(&a, &d8, 64, 16, 0);
    cudaChannelFormatDesc out = {};
    int pc = static_cast<int>(p.get_channel_desc(nullptr, a));
    int oc = static_cast<int>(o.get_channel_desc(nullptr, a));
    check("chdesc-null-desc", pc, oc, kInvalidValue);
    pc = static_cast<int>(p.get_channel_desc(&out, nullptr));
    oc = static_cast<int>(o.get_channel_desc(&out, nullptr));
    check("chdesc-null-array", pc, oc, kInvalidResourceHandle);
    pc = static_cast<int>(p.get_channel_desc(nullptr, nullptr));
    oc = static_cast<int>(o.get_channel_desc(nullptr, nullptr));
    check("chdesc-both-null", pc, oc, kInvalidValue);  // desc 先查
    o.free_array(a);
  }
  // cudaArrayGetInfo
  {
    cudaArray_t a = nullptr;
    o.malloc_array(&a, &d8, 64, 16, 0);
    cudaChannelFormatDesc d = {};
    cudaExtent e = {};
    unsigned int f = 0;
    int pc = static_cast<int>(p.array_get_info(&d, &e, &f, nullptr));
    int oc = static_cast<int>(o.array_get_info(&d, &e, &f, nullptr));
    check("getinfo-null-array", pc, oc, kInvalidResourceHandle);
    // 出参写 0 的语义（官方实测：全写 0）
    cudaChannelFormatDesc zd = MkDesc(999, 999, 999, 999, 9);
    cudaExtent ze = {999, 999, 999};
    unsigned int zf = 999;
    p.array_get_info(&zd, &ze, &zf, nullptr);
    o.array_get_info(&d, &e, &f, nullptr);
    EXPECT_EQ(zd.x, d.x);
    EXPECT_EQ(zd.y, d.y);
    EXPECT_EQ(zd.z, d.z);
    EXPECT_EQ(zd.w, d.w);
    EXPECT_EQ(static_cast<int>(zd.f), static_cast<int>(d.f));
    EXPECT_EQ(ze.width, e.width);
    EXPECT_EQ(ze.height, e.height);
    EXPECT_EQ(ze.depth, e.depth);
    EXPECT_EQ(zf, f);
    // 成功路径：NULL 出参跳过不写
    pc = static_cast<int>(p.array_get_info(nullptr, &e, &f, a));
    oc = static_cast<int>(o.array_get_info(nullptr, &e, &f, a));
    check("getinfo-null-desc", pc, oc, 0);
    EXPECT_EQ(e.width, 64u);
    pc = static_cast<int>(p.array_get_info(&d, nullptr, &f, a));
    oc = static_cast<int>(o.array_get_info(&d, nullptr, &f, a));
    check("getinfo-null-extent", pc, oc, 0);
    EXPECT_EQ(static_cast<int>(d.x), 8);
    pc = static_cast<int>(p.array_get_info(&d, &e, nullptr, a));
    oc = static_cast<int>(o.array_get_info(&d, &e, nullptr, a));
    check("getinfo-null-flags", pc, oc, 0);
    o.free_array(a);
  }
  // cudaArrayGetPlane
  {
    cudaArray_t a = nullptr;
    o.malloc_array(&a, &d8, 64, 16, 0);
    cudaArray_t plane = nullptr;
    int pc = static_cast<int>(p.array_get_plane(&plane, nullptr, 0));
    int oc = static_cast<int>(o.array_get_plane(&plane, nullptr, 0));
    check("plane-null-array", pc, oc, kInvalidResourceHandle);
    pc = static_cast<int>(p.array_get_plane(nullptr, a, 0));
    oc = static_cast<int>(o.array_get_plane(nullptr, a, 0));
    check("plane-null-out", pc, oc, kInvalidValue);
    pc = static_cast<int>(p.array_get_plane(nullptr, nullptr, 0));
    oc = static_cast<int>(o.array_get_plane(nullptr, nullptr, 0));
    check("plane-both-null", pc, oc, kInvalidResourceHandle);  // array 先查
    // 非 multiplanar → 1（本平台建不出 multiplanar）
    pc = static_cast<int>(p.array_get_plane(&plane, a, 0));
    oc = static_cast<int>(o.array_get_plane(&plane, a, 0));
    check("plane-nonmultiplanar", pc, oc, kInvalidValue);
    pc = static_cast<int>(p.array_get_plane(&plane, a, 99));
    oc = static_cast<int>(o.array_get_plane(&plane, a, 99));
    check("plane-idx99", pc, oc, kInvalidValue);
    o.free_array(a);
  }
  // cudaArrayGetMemoryRequirements
  {
    cudaArray_t a = nullptr;
    o.malloc_array(&a, &d8, 64, 16, 0);
    cudaArrayMemoryRequirements req = {};
    int pc = static_cast<int>(p.array_mem_req(nullptr, a, 0));
    int oc = static_cast<int>(o.array_mem_req(nullptr, a, 0));
    check("memreq-null-out", pc, oc, kInvalidValue);
    pc = static_cast<int>(p.array_mem_req(&req, nullptr, 0));
    oc = static_cast<int>(o.array_mem_req(&req, nullptr, 0));
    check("memreq-null-array", pc, oc, kInvalidResourceHandle);
    pc = static_cast<int>(p.array_mem_req(nullptr, nullptr, 0));
    oc = static_cast<int>(o.array_mem_req(nullptr, nullptr, 0));
    check("memreq-both-null", pc, oc, kInvalidValue);  // 出参先查
    pc = static_cast<int>(p.array_mem_req(&req, a, -1));
    oc = static_cast<int>(o.array_mem_req(&req, a, -1));
    check("memreq-dev-m1", pc, oc, kInvalidValue);
    pc = static_cast<int>(p.array_mem_req(&req, a, 9999));
    oc = static_cast<int>(o.array_mem_req(&req, a, 9999));
    check("memreq-dev-9999", pc, oc, kInvalidValue);
    pc = static_cast<int>(p.array_mem_req(&req, a, 1));
    oc = static_cast<int>(o.array_mem_req(&req, a, 1));
    check("memreq-dev-1", pc, oc, kInvalidValue);
    // 本平台对合法 array 也回 1（不支持）→ 出参写 0 的语义两边一致
    cudaArrayMemoryRequirements zreq = {};
    zreq.size = 0x5a5a5a5a5a5a5a5aULL;
    zreq.alignment = 0x5a5a5a5a5a5a5a5aULL;
    cudaArrayMemoryRequirements oreq = {};
    oreq.size = 0x5a5a5a5a5a5a5a5aULL;
    oreq.alignment = 0x5a5a5a5a5a5a5a5aULL;
    pc = static_cast<int>(p.array_mem_req(&zreq, a, 0));
    oc = static_cast<int>(o.array_mem_req(&oreq, a, 0));
    check("memreq-normal", pc, oc, kInvalidValue);
    EXPECT_EQ(zreq.size, oreq.size);
    EXPECT_EQ(zreq.alignment, oreq.alignment);
    o.free_array(a);
  }
  // cudaArrayGetSparseProperties
  {
    cudaArray_t a = nullptr;
    o.malloc_array(&a, &d8, 64, 16, 0);
    cudaArraySparseProperties sp = {};
    int pc = static_cast<int>(p.array_sparse(nullptr, a));
    int oc = static_cast<int>(o.array_sparse(nullptr, a));
    check("sparse-null-out", pc, oc, kInvalidValue);
    pc = static_cast<int>(p.array_sparse(&sp, nullptr));
    oc = static_cast<int>(o.array_sparse(&sp, nullptr));
    check("sparse-null-array", pc, oc, kInvalidResourceHandle);
    pc = static_cast<int>(p.array_sparse(nullptr, nullptr));
    oc = static_cast<int>(o.array_sparse(nullptr, nullptr));
    check("sparse-both-null", pc, oc, kInvalidValue);  // 出参先查
    cudaArraySparseProperties zsp = {};
    zsp.tileExtent.width = 0x5a5a5a5a;
    zsp.miptailSize = 0x5a5a5a5a5a5a5a5aULL;
    zsp.flags = 0x5a5a5a5a;
    cudaArraySparseProperties osp = {};
    osp.tileExtent.width = 0x5a5a5a5a;
    osp.miptailSize = 0x5a5a5a5a5a5a5a5aULL;
    osp.flags = 0x5a5a5a5a;
    pc = static_cast<int>(p.array_sparse(&zsp, a));
    oc = static_cast<int>(o.array_sparse(&osp, a));
    check("sparse-normal", pc, oc, kInvalidValue);
    EXPECT_EQ(zsp.tileExtent.width, osp.tileExtent.width);
    EXPECT_EQ(zsp.miptailSize, osp.miptailSize);
    EXPECT_EQ(zsp.flags, osp.flags);
    o.free_array(a);
  }
  // cudaMipmappedArrayGetMemoryRequirements / GetSparseProperties
  {
    cudaMipmappedArray_t m = nullptr;
    o.malloc_mip(&m, &d8, cudaExtent{64, 64, 0}, 3, 0);
    cudaArrayMemoryRequirements req = {};
    int pc = static_cast<int>(p.mip_mem_req(nullptr, m, 0));
    int oc = static_cast<int>(o.mip_mem_req(nullptr, m, 0));
    check("mipmemreq-null-out", pc, oc, kInvalidValue);
    pc = static_cast<int>(p.mip_mem_req(&req, nullptr, 0));
    oc = static_cast<int>(o.mip_mem_req(&req, nullptr, 0));
    check("mipmemreq-null-mip", pc, oc, kInvalidResourceHandle);
    pc = static_cast<int>(p.mip_mem_req(nullptr, nullptr, 0));
    oc = static_cast<int>(o.mip_mem_req(nullptr, nullptr, 0));
    check("mipmemreq-both-null", pc, oc, kInvalidValue);
    pc = static_cast<int>(p.mip_mem_req(&req, m, 9999));
    oc = static_cast<int>(o.mip_mem_req(&req, m, 9999));
    check("mipmemreq-dev-9999", pc, oc, kInvalidValue);
    cudaArraySparseProperties sp = {};
    pc = static_cast<int>(p.mip_sparse(nullptr, m));
    oc = static_cast<int>(o.mip_sparse(nullptr, m));
    check("mipsparse-null-out", pc, oc, kInvalidValue);
    pc = static_cast<int>(p.mip_sparse(&sp, nullptr));
    oc = static_cast<int>(o.mip_sparse(&sp, nullptr));
    check("mipsparse-null-mip", pc, oc, kInvalidResourceHandle);
    pc = static_cast<int>(p.mip_sparse(nullptr, nullptr));
    oc = static_cast<int>(o.mip_sparse(nullptr, nullptr));
    check("mipsparse-both-null", pc, oc, kInvalidValue);
    o.free_mip(m);
  }
  // cudaGetMipmappedArrayLevel
  {
    cudaMipmappedArray_t m = nullptr;
    o.malloc_mip(&m, &d8, cudaExtent{64, 64, 0}, 3, 0);
    cudaArray_t la = nullptr;
    int pc = static_cast<int>(p.get_mip_level(nullptr, m, 0));
    int oc = static_cast<int>(o.get_mip_level(nullptr, m, 0));
    check("level-null-out", pc, oc, kInvalidValue);
    pc = static_cast<int>(p.get_mip_level(&la, nullptr, 0));
    oc = static_cast<int>(o.get_mip_level(&la, nullptr, 0));
    check("level-null-mip", pc, oc, kInvalidResourceHandle);
    pc = static_cast<int>(p.get_mip_level(nullptr, nullptr, 99));
    oc = static_cast<int>(o.get_mip_level(nullptr, nullptr, 99));
    check("level-both-null", pc, oc, kInvalidResourceHandle);  // mip 先查
    pc = static_cast<int>(p.get_mip_level(&la, m, 3));
    oc = static_cast<int>(o.get_mip_level(&la, m, 3));
    check("level-oob3", pc, oc, kInvalidValue);
    pc = static_cast<int>(p.get_mip_level(&la, m, 99));
    oc = static_cast<int>(o.get_mip_level(&la, m, 99));
    check("level-oob99", pc, oc, kInvalidValue);
    o.free_mip(m);
  }
}

TEST(ArrayObject, MipLevels) {
  if (!Ready()) SKIP_TEST("产物 / 改名副本 / 官方 runtime 未就绪");
  const Fns& p = Product();
  const Fns& o = Official();
  const cudaChannelFormatDesc d8 = MkDesc(8, 0, 0, 0, 0);

  // 3 层 mip：level 0/1/2 可用，3 越界；几何 64→32→16。
  cudaMipmappedArray_t pm = nullptr;
  cudaMipmappedArray_t om = nullptr;
  ASSERT_EQ(static_cast<int>(p.malloc_mip(&pm, &d8, cudaExtent{64, 64, 0}, 3, 0)), 0);
  ASSERT_EQ(static_cast<int>(o.malloc_mip(&om, &d8, cudaExtent{64, 64, 0}, 3, 0)), 0);
  const size_t expect_w[] = {64, 32, 16};
  for (unsigned lv = 0; lv < 3; ++lv) {
    cudaArray_t pla = nullptr;
    cudaArray_t ola = nullptr;
    ASSERT_EQ(static_cast<int>(p.get_mip_level(&pla, pm, lv)), 0);
    ASSERT_EQ(static_cast<int>(o.get_mip_level(&ola, om, lv)), 0);
    cudaChannelFormatDesc pd = {}, od = {};
    cudaExtent pe = {}, oe = {};
    unsigned int pf = 0, of = 0;
    EXPECT_EQ(static_cast<int>(p.array_get_info(&pd, &pe, &pf, pla)), 0);
    EXPECT_EQ(static_cast<int>(o.array_get_info(&od, &oe, &of, ola)), 0);
    EXPECT_EQ(pe.width, expect_w[lv]);
    EXPECT_EQ(pe.height, expect_w[lv]);
    EXPECT_EQ(pe.depth, 0u);
    EXPECT_EQ(oe.width, expect_w[lv]);
    EXPECT_TRUE(DescEquals(pd, od));
    EXPECT_EQ(pf, of);
    // 产品建的 level 用官方读、官方建的 level 用产品读，结果一致。
    cudaChannelFormatDesc xd = {};
    EXPECT_EQ(static_cast<int>(p.array_get_info(&xd, nullptr, nullptr, ola)), 0);
    EXPECT_TRUE(DescEquals(xd, pd));
  }
  EXPECT_EQ(static_cast<int>(p.get_mip_level(nullptr, pm, 3)), kInvalidValue);
  EXPECT_EQ(static_cast<int>(o.get_mip_level(nullptr, om, 3)), kInvalidValue);

  // 释放 level 0 不拆整个 mipmap（实测语义）。
  cudaArray_t l0 = nullptr;
  ASSERT_EQ(static_cast<int>(p.get_mip_level(&l0, pm, 0)), 0);
  EXPECT_EQ(static_cast<int>(p.free_array(l0)), 0);
  cudaArray_t l1 = nullptr;
  EXPECT_EQ(static_cast<int>(p.get_mip_level(&l1, pm, 1)), 0);
  EXPECT_EQ(static_cast<int>(p.free_mip(pm)), 0);
  EXPECT_EQ(static_cast<int>(o.free_mip(om)), 0);

  // numLevels=0：level 0 可用，level 1 越界（实测）。
  cudaMipmappedArray_t zpm = nullptr;
  ASSERT_EQ(static_cast<int>(p.malloc_mip(&zpm, &d8, cudaExtent{64, 64, 0}, 0, 0)), 0);
  cudaArray_t za = nullptr;
  EXPECT_EQ(static_cast<int>(p.get_mip_level(&za, zpm, 0)), 0);
  EXPECT_EQ(static_cast<int>(p.get_mip_level(&za, zpm, 1)), kInvalidValue);
  EXPECT_EQ(static_cast<int>(p.free_mip(zpm)), 0);

  // numLevels=8（超过 64px 的几何上限 7）：官方/产品都回 0，第 7 层越界。
  cudaMipmappedArray_t bpm = nullptr;
  ASSERT_EQ(static_cast<int>(p.malloc_mip(&bpm, &d8, cudaExtent{64, 64, 0}, 8, 0)), 0);
  for (unsigned lv = 0; lv < 7; ++lv) {
    EXPECT_EQ(static_cast<int>(p.get_mip_level(&za, bpm, lv)), 0);
  }
  EXPECT_EQ(static_cast<int>(p.get_mip_level(&za, bpm, 7)), kInvalidValue);
  EXPECT_EQ(static_cast<int>(p.free_mip(bpm)), 0);
}

TEST(ArrayObject, CrossValidationWithOfficial) {
  if (!Ready()) SKIP_TEST("产物 / 改名副本 / 官方 runtime 未就绪");
  const Fns& p = Product();
  const Fns& o = Official();

  // 官方建 → 产品读 == 官方读（任务书 §七.6）。
  {
    const cudaChannelFormatDesc d4f = MkDesc(32, 32, 32, 32, 2);  // float4
    cudaArray_t oa = nullptr;
    ASSERT_EQ(static_cast<int>(o.malloc3d_array(&oa, &d4f, cudaExtent{32, 8, 2}, 1)), 0);
    cudaChannelFormatDesc od = {}, pd = {};
    cudaExtent oe = {}, pe = {};
    unsigned int of = 0, pf = 0;
    ASSERT_EQ(static_cast<int>(o.array_get_info(&od, &oe, &of, oa)), 0);
    ASSERT_EQ(static_cast<int>(o.get_channel_desc(&od, oa)), 0);
    EXPECT_EQ(static_cast<int>(p.array_get_info(&pd, &pe, &pf, oa)), 0);
    EXPECT_EQ(static_cast<int>(p.get_channel_desc(&pd, oa)), 0);
    ExpectDescEq(pd, od, "cross-info");
    EXPECT_EQ(pe.width, oe.width);
    EXPECT_EQ(pe.height, oe.height);
    EXPECT_EQ(pe.depth, oe.depth);
    EXPECT_EQ(pf, of);
    // 产品的 memreq / sparse 在官方句柄上也必须给同样的码。
    cudaArrayMemoryRequirements oreq = {}, preq = {};
    EXPECT_EQ(static_cast<int>(p.array_mem_req(&preq, oa, 0)),
              static_cast<int>(o.array_mem_req(&oreq, oa, 0)));
    EXPECT_EQ(preq.size, oreq.size);
    o.free_array(oa);
  }
  // 产品建 → 官方读 == 产品读。
  {
    const cudaChannelFormatDesc d2 = MkDesc(16, 16, 0, 0, 1);  // ushort2
    cudaArray_t pa = nullptr;
    ASSERT_EQ(static_cast<int>(p.malloc_array(&pa, &d2, 48, 12, 2)), 0);
    cudaChannelFormatDesc pd = {}, od = {};
    cudaExtent pe = {}, oe = {};
    unsigned int pf = 0, of = 0;
    ASSERT_EQ(static_cast<int>(p.array_get_info(&pd, &pe, &pf, pa)), 0);
    ASSERT_EQ(static_cast<int>(p.get_channel_desc(&pd, pa)), 0);
    EXPECT_EQ(static_cast<int>(o.array_get_info(&od, &oe, &of, pa)), 0);
    EXPECT_EQ(static_cast<int>(o.get_channel_desc(&od, pa)), 0);
    ExpectDescEq(od, pd, "cross-back");
    EXPECT_EQ(oe.width, pe.width);
    EXPECT_EQ(oe.height, pe.height);
    EXPECT_EQ(oe.depth, pe.depth);
    EXPECT_EQ(of, pf);
    EXPECT_EQ(pf, 2u);  // flags 保留
    p.free_array(pa);
  }
  // 官方建 mip → 产品读 level == 官方读。
  {
    const cudaChannelFormatDesc d8 = MkDesc(8, 0, 0, 0, 0);
    cudaMipmappedArray_t om = nullptr;
    ASSERT_EQ(static_cast<int>(o.malloc_mip(&om, &d8, cudaExtent{32, 32, 0}, 2, 0)), 0);
    cudaArray_t ola = nullptr;
    ASSERT_EQ(static_cast<int>(o.get_mip_level(&ola, om, 1)), 0);
    cudaChannelFormatDesc od = {}, pd = {};
    cudaExtent oe = {}, pe = {};
    EXPECT_EQ(static_cast<int>(o.array_get_info(&od, &oe, nullptr, ola)), 0);
    EXPECT_EQ(static_cast<int>(p.array_get_info(&pd, &pe, nullptr, ola)), 0);
    ExpectDescEq(pd, od, "cross-mip");
    EXPECT_EQ(pe.width, oe.width);
    EXPECT_EQ(pe.height, oe.height);
    o.free_mip(om);
  }
}

TEST(ArrayObject, LocalPathTaken) {
  if (!Ready()) SKIP_TEST("产物 / 改名副本 / 官方 runtime 未就绪");
  const Fns& p = Product();
  LocalCountFn counter =
      ProductSymbol<LocalCountFn>("opencuda_cudart_array_object_local_count");
  if (counter == nullptr) {
    SKIP_TEST("观测钩子符号不存在");
  }
  const uint64_t before = counter();
  const cudaChannelFormatDesc d8 = MkDesc(8, 0, 0, 0, 0);
  cudaArray_t a = nullptr;
  EXPECT_EQ(static_cast<int>(p.malloc_array(&a, &d8, 64, 16, 0)), 0);
  cudaChannelFormatDesc d = {};
  EXPECT_EQ(static_cast<int>(p.get_channel_desc(&d, a)), 0);
  EXPECT_EQ(static_cast<int>(p.free_array(a)), 0);
  const uint64_t after = counter();
  EXPECT_EQ(after - before, 3u);  // 三次本地调用都计数
}

}  // namespace