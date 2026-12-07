// OpenCuda · 单元测试 · libcudart「纹理/表面对象 + user objects + profiler」
// （13 个符号）
//
// 任务：T-m7-texture-surface-userobj-profiler · SA-0060（阶段 2 批次 E7）
//
// ── 验证策略：「同一进程、官方那侧 / 我们那侧、并排比对」────────────────────
//
// 与 test_cudart_array_object.cc 同一套做法：
//   * 从**产物**（我们那份）dlsym 取 13 个符号；
//   * 从**改名副本**（官方那份）dlsym 取对照符号；
//   * 同一输入两边各做一次 → 比对返回值（必须完全相等）与出参（逐字段相等）。
//
// ── 这一批特有的验收点（docs/reports/surface/SA-0060.md 的实测表）──────────
//
// 1. **句柄互通**：产品建的纹理/表面句柄官方能读（同一张驱动句柄表），反之亦然；
// 2. **desc 转换往返**：linear/pitch2D 的通道描述符（结构表 + 27 规则）、
//    textureDesc 的 flags 折位/反折、view 的字段拷贝 + reserved 清零；
// 3. **校验顺序**：每个符号的「两个参数同时非法」组合，产品码 == 官方码
//    （texture 与 surface 的 out-NULL 位置**相反**，都实测过）；
// 4. **官方不可复现的读回不比字段只比 rc**：borderColor（官方读回时而是垃圾）、
//    无 view 对象的 get-view（官方读回是栈垃圾）—— 见 SA-0060.md §1.7；
// 5. **user objects 只断言 rc**：析构回调在 NO_DESTRUCTOR_SYNC 下异步执行
//    （实测 dtor 计数有竞态）→ 不断言析构时序。
//
// ── 不进单测的输入（AGENTS.md §9.2.1 第 3/4 条）──────────────────────────────
//
//   * 二次释放 / 伪造句柄（官方段错误的路径）；
//   * 纹理句柄喂给表面 API（或反之）—— UB 边缘，只记录不测。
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
using CreateTexFn = cudaError_t (*)(cudaTextureObject_t*, const cudaResourceDesc*,
                                    const cudaTextureDesc*, const cudaResourceViewDesc*);
using DestroyTexFn = cudaError_t (*)(cudaTextureObject_t);
using GetTexResFn = cudaError_t (*)(cudaResourceDesc*, cudaTextureObject_t);
using GetTexTexFn = cudaError_t (*)(cudaTextureDesc*, cudaTextureObject_t);
using GetTexViewFn = cudaError_t (*)(cudaResourceViewDesc*, cudaTextureObject_t);
using CreateSurfFn = cudaError_t (*)(cudaSurfaceObject_t*, const cudaResourceDesc*);
using DestroySurfFn = cudaError_t (*)(cudaSurfaceObject_t);
using GetSurfResFn = cudaError_t (*)(cudaResourceDesc*, cudaSurfaceObject_t);
using UoCreateFn = cudaError_t (*)(cudaUserObject_t*, void*, cudaHostFn_t, unsigned int,
                                   unsigned int);
using UoRetainFn = cudaError_t (*)(cudaUserObject_t, unsigned int);
using UoReleaseFn = cudaError_t (*)(cudaUserObject_t, unsigned int);
using ProfilerFn = cudaError_t (*)(void);
using LocalCountFn = unsigned long long (*)(void);

// 资源准备 / 清理用的辅助符号（两侧都用**官方**那份 —— 句柄是进程级共享的，
// 哪一侧建的都是同一张驱动表里的合法资源）。
using SetDeviceFn = cudaError_t (*)(int);
using MallocArrayFn = cudaError_t (*)(cudaArray_t*, const cudaChannelFormatDesc*, size_t, size_t,
                                      unsigned int);
using Malloc3DFn = cudaError_t (*)(cudaArray_t*, const cudaChannelFormatDesc*, cudaExtent,
                                   unsigned int);
using MallocMipFn = cudaError_t (*)(cudaMipmappedArray_t*, const cudaChannelFormatDesc*, cudaExtent,
                                    unsigned int, unsigned int);
using MallocPitchFn = cudaError_t (*)(void**, size_t*, size_t, size_t);
using MallocFn = cudaError_t (*)(void**, size_t);

// 这 13 个符号（产物级检查用）。
const char* const kThirteenSymbols[] = {
    "cudaCreateTextureObject",
    "cudaDestroyTextureObject",
    "cudaGetTextureObjectResourceDesc",
    "cudaGetTextureObjectTextureDesc",
    "cudaGetTextureObjectResourceViewDesc",
    "cudaCreateSurfaceObject",
    "cudaDestroySurfaceObject",
    "cudaGetSurfaceObjectResourceDesc",
    "cudaUserObjectCreate",
    "cudaUserObjectRelease",
    "cudaUserObjectRetain",
    "cudaProfilerStart",
    "cudaProfilerStop",
};

// 官方实测（2026-12-05，CUDA 13.0）的行为常量。
constexpr int kInvalidValue = 1;                // cudaErrorInvalidValue
constexpr int kInvalidNormSetting = 27;         // cudaErrorInvalidNormSetting
constexpr int kInvalidDevice = 101;             // cudaErrorInvalidDevice（GetSurfRes 出参 NULL）
constexpr int kInvalidResourceHandle = 400;     // cudaErrorInvalidResourceHandle

// ── 双侧函数表 ───────────────────────────────────────────────────────────────
struct Fns {
  CreateTexFn create_tex = nullptr;
  DestroyTexFn destroy_tex = nullptr;
  GetTexResFn get_tex_res = nullptr;
  GetTexTexFn get_tex_tex = nullptr;
  GetTexViewFn get_tex_view = nullptr;
  CreateSurfFn create_surf = nullptr;
  DestroySurfFn destroy_surf = nullptr;
  GetSurfResFn get_surf_res = nullptr;
  UoCreateFn uo_create = nullptr;
  UoRetainFn uo_retain = nullptr;
  UoReleaseFn uo_release = nullptr;
  ProfilerFn profiler_start = nullptr;
  ProfilerFn profiler_stop = nullptr;
  bool ok = false;
};

const Fns& Product() {
  static Fns fns;
  static bool tried = false;
  if (!tried) {
    tried = true;
    fns.create_tex = ProductSymbol<CreateTexFn>("cudaCreateTextureObject");
    fns.destroy_tex = ProductSymbol<DestroyTexFn>("cudaDestroyTextureObject");
    fns.get_tex_res = ProductSymbol<GetTexResFn>("cudaGetTextureObjectResourceDesc");
    fns.get_tex_tex = ProductSymbol<GetTexTexFn>("cudaGetTextureObjectTextureDesc");
    fns.get_tex_view = ProductSymbol<GetTexViewFn>("cudaGetTextureObjectResourceViewDesc");
    fns.create_surf = ProductSymbol<CreateSurfFn>("cudaCreateSurfaceObject");
    fns.destroy_surf = ProductSymbol<DestroySurfFn>("cudaDestroySurfaceObject");
    fns.get_surf_res = ProductSymbol<GetSurfResFn>("cudaGetSurfaceObjectResourceDesc");
    fns.uo_create = ProductSymbol<UoCreateFn>("cudaUserObjectCreate");
    fns.uo_retain = ProductSymbol<UoRetainFn>("cudaUserObjectRetain");
    fns.uo_release = ProductSymbol<UoReleaseFn>("cudaUserObjectRelease");
    fns.profiler_start = ProductSymbol<ProfilerFn>("cudaProfilerStart");
    fns.profiler_stop = ProductSymbol<ProfilerFn>("cudaProfilerStop");
    fns.ok = fns.create_tex != nullptr && fns.destroy_tex != nullptr &&
             fns.get_tex_res != nullptr && fns.get_tex_tex != nullptr &&
             fns.get_tex_view != nullptr && fns.create_surf != nullptr &&
             fns.destroy_surf != nullptr && fns.get_surf_res != nullptr &&
             fns.uo_create != nullptr && fns.uo_retain != nullptr &&
             fns.uo_release != nullptr && fns.profiler_start != nullptr &&
             fns.profiler_stop != nullptr;
  }
  return fns;
}

const Fns& Official() {
  static Fns fns;
  static bool tried = false;
  if (!tried) {
    tried = true;
    fns.create_tex = OfficialSymbol<CreateTexFn>("cudaCreateTextureObject");
    fns.destroy_tex = OfficialSymbol<DestroyTexFn>("cudaDestroyTextureObject");
    fns.get_tex_res = OfficialSymbol<GetTexResFn>("cudaGetTextureObjectResourceDesc");
    fns.get_tex_tex = OfficialSymbol<GetTexTexFn>("cudaGetTextureObjectTextureDesc");
    fns.get_tex_view = OfficialSymbol<GetTexViewFn>("cudaGetTextureObjectResourceViewDesc");
    fns.create_surf = OfficialSymbol<CreateSurfFn>("cudaCreateSurfaceObject");
    fns.destroy_surf = OfficialSymbol<DestroySurfFn>("cudaDestroySurfaceObject");
    fns.get_surf_res = OfficialSymbol<GetSurfResFn>("cudaGetSurfaceObjectResourceDesc");
    fns.uo_create = OfficialSymbol<UoCreateFn>("cudaUserObjectCreate");
    fns.uo_retain = OfficialSymbol<UoRetainFn>("cudaUserObjectRetain");
    fns.uo_release = OfficialSymbol<UoReleaseFn>("cudaUserObjectRelease");
    fns.profiler_start = OfficialSymbol<ProfilerFn>("cudaProfilerStart");
    fns.profiler_stop = OfficialSymbol<ProfilerFn>("cudaProfilerStop");
    fns.ok = fns.create_tex != nullptr && fns.destroy_tex != nullptr &&
             fns.get_tex_res != nullptr && fns.get_tex_tex != nullptr &&
             fns.get_tex_view != nullptr && fns.create_surf != nullptr &&
             fns.destroy_surf != nullptr && fns.get_surf_res != nullptr &&
             fns.uo_create != nullptr && fns.uo_retain != nullptr &&
             fns.uo_release != nullptr && fns.profiler_start != nullptr &&
             fns.profiler_stop != nullptr;
  }
  return fns;
}

using FreeFn = cudaError_t (*)(void*);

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
  auto set_device = OfficialSymbol<SetDeviceFn>("cudaSetDevice");
  if (set_device == nullptr || set_device(0) != cudaSuccess) {
    return false;
  }
  auto malloc_fn = OfficialSymbol<MallocFn>("cudaMalloc");
  void* probe = nullptr;
  if (malloc_fn == nullptr || malloc_fn(&probe, 16) != cudaSuccess) {
    return false;
  }
  auto free_fn = OfficialSymbol<FreeFn>("cudaFree");
  if (free_fn != nullptr) {
    free_fn(probe);
  }
  return true;
}

// ── 小工具 ───────────────────────────────────────────────────────────────────

cudaChannelFormatDesc MkDesc(int x, int y, int z, int w, int f) {
  cudaChannelFormatDesc d{};
  d.x = x;
  d.y = y;
  d.z = z;
  d.w = w;
  d.f = static_cast<cudaChannelFormatKind>(f);
  return d;
}

cudaTextureDesc MkTexDesc() {
  cudaTextureDesc t{};
  t.addressMode[0] = cudaAddressModeWrap;
  t.addressMode[1] = cudaAddressModeWrap;
  t.addressMode[2] = cudaAddressModeWrap;
  t.filterMode = cudaFilterModePoint;
  t.readMode = cudaReadModeElementType;
  t.maxAnisotropy = 1;
  t.mipmapFilterMode = cudaFilterModePoint;
  return t;
}

// 官方侧建资源（句柄进程级共享；哪侧建的都能喂给任一侧的 create）。
cudaArray_t OfficialArray2D(int w, int h, unsigned int flags) {
  auto fn = OfficialSymbol<MallocArrayFn>("cudaMallocArray");
  cudaArray_t a = nullptr;
  cudaChannelFormatDesc d = MkDesc(8, (h > 0 ? 8 : 0), 0, 0, 1);
  if (fn == nullptr || fn(&a, &d, (size_t)w, (size_t)h, flags) != cudaSuccess) {
    return nullptr;
  }
  return a;
}

cudaArray_t OfficialArray3D(size_t w, size_t h, size_t d, unsigned int flags) {
  auto fn = OfficialSymbol<Malloc3DFn>("cudaMalloc3DArray");
  cudaArray_t a = nullptr;
  cudaChannelFormatDesc fd = MkDesc(8, 8, 8, 8, 1);
  if (fn == nullptr || fn(&a, &fd, cudaExtent{w, h, d}, flags) != cudaSuccess) {
    return nullptr;
  }
  return a;
}

cudaMipmappedArray_t OfficialMip(size_t w, size_t h, unsigned int num_levels) {
  auto fn = OfficialSymbol<MallocMipFn>("cudaMallocMipmappedArray");
  cudaMipmappedArray_t mip = nullptr;
  cudaChannelFormatDesc fd = MkDesc(8, 8, 8, 8, 1);
  if (fn == nullptr || fn(&mip, &fd, cudaExtent{w, h, 0}, num_levels, 0) != cudaSuccess) {
    return nullptr;
  }
  return mip;
}

void* OfficialMalloc(size_t bytes) {
  auto fn = OfficialSymbol<MallocFn>("cudaMalloc");
  void* p = nullptr;
  if (fn == nullptr || fn(&p, bytes) != cudaSuccess) {
    return nullptr;
  }
  return p;
}

void* OfficialMallocPitch(size_t bytes, size_t* pitch) {
  auto fn = OfficialSymbol<MallocPitchFn>("cudaMallocPitch");
  void* p = nullptr;
  if (fn == nullptr || fn(&p, pitch, bytes, 64) != cudaSuccess) {
    return nullptr;
  }
  return p;
}

// 资源描述符（array / linear / pitch2D / mip）。
cudaResourceDesc MkArrayRes(cudaArray_t a) {
  cudaResourceDesc r{};
  r.resType = cudaResourceTypeArray;
  r.res.array.array = a;
  return r;
}

cudaResourceDesc MkLinearRes(void* p, const cudaChannelFormatDesc& d, size_t bytes) {
  cudaResourceDesc r{};
  r.resType = cudaResourceTypeLinear;
  r.res.linear.devPtr = p;
  r.res.linear.desc = d;
  r.res.linear.sizeInBytes = bytes;
  return r;
}

cudaResourceDesc MkPitchRes(void* p, size_t pitch, const cudaChannelFormatDesc& d) {
  cudaResourceDesc r{};
  r.resType = cudaResourceTypePitch2D;
  r.res.pitch2D.devPtr = p;
  r.res.pitch2D.desc = d;
  r.res.pitch2D.width = 16;
  r.res.pitch2D.height = 4;
  r.res.pitch2D.pitchInBytes = pitch;
  return r;
}

cudaResourceDesc MkMipRes(cudaMipmappedArray_t mip) {
  cudaResourceDesc r{};
  r.resType = cudaResourceTypeMipmappedArray;
  r.res.mipmap.mipmap = mip;
  return r;
}

// textureDesc 的「非 borderColor」逐字段比对（borderColor 官方读回不可复现，
// SA-0060.md §1.7 → 不比）。
bool TexDescEq(const cudaTextureDesc& a, const cudaTextureDesc& b) {
  return a.addressMode[0] == b.addressMode[0] && a.addressMode[1] == b.addressMode[1] &&
         a.addressMode[2] == b.addressMode[2] && a.filterMode == b.filterMode &&
         a.readMode == b.readMode && a.sRGB == b.sRGB &&
         a.normalizedCoords == b.normalizedCoords && a.maxAnisotropy == b.maxAnisotropy &&
         a.mipmapFilterMode == b.mipmapFilterMode && a.mipmapLevelBias == b.mipmapLevelBias &&
         a.minMipmapLevelClamp == b.minMipmapLevelClamp &&
         a.maxMipmapLevelClamp == b.maxMipmapLevelClamp &&
         a.disableTrilinearOptimization == b.disableTrilinearOptimization &&
         a.seamlessCubemap == b.seamlessCubemap;
}

// resourceDesc 的比对（句柄字段**各自与传入值比**，不跨侧比 —— 两侧建的是
// 不同的资源）。这里只比 resType / flags / 线性几何。
bool ResMetaEq(const cudaResourceDesc& a, const cudaResourceDesc& b) {
  if (a.resType != b.resType || a.flags != b.flags) {
    return false;
  }
  if (a.resType == cudaResourceTypeLinear) {
    return a.res.linear.desc.x == b.res.linear.desc.x &&
           a.res.linear.desc.y == b.res.linear.desc.y &&
           a.res.linear.desc.z == b.res.linear.desc.z &&
           a.res.linear.desc.w == b.res.linear.desc.w &&
           a.res.linear.desc.f == b.res.linear.desc.f &&
           a.res.linear.sizeInBytes == b.res.linear.sizeInBytes;
  }
  if (a.resType == cudaResourceTypePitch2D) {
    return a.res.pitch2D.desc.x == b.res.pitch2D.desc.x &&
           a.res.pitch2D.desc.y == b.res.pitch2D.desc.y &&
           a.res.pitch2D.desc.z == b.res.pitch2D.desc.z &&
           a.res.pitch2D.desc.w == b.res.pitch2D.desc.w &&
           a.res.pitch2D.desc.f == b.res.pitch2D.desc.f &&
           a.res.pitch2D.width == b.res.pitch2D.width &&
           a.res.pitch2D.height == b.res.pitch2D.height &&
           a.res.pitch2D.pitchInBytes == b.res.pitch2D.pitchInBytes;
  }
  return true;
}

// ════════════════════════════════════════════════════════════════════════════
// 用例：导出面
// ════════════════════════════════════════════════════════════════════════════

TEST(TextureSurface, ProductExportsAllThirteen) {
  if (opencuda::cudart_test::OpenProduct() == nullptr) {
    SKIP_TEST("产物不在可执行文件同目录");
  }
  for (const char* name : kThirteenSymbols) {
    EXPECT_TRUE(ProductSymbol<void*>(name) != nullptr);
  }
  EXPECT_TRUE(
      ProductSymbol<LocalCountFn>("opencuda_cudart_texture_surface_local_count") != nullptr);
}

TEST(TextureSurface, LocalCallCountIncreases) {
  if (!Ready()) SKIP_TEST("产物 / 改名副本 / 官方 runtime 未就绪");
  auto count_fn = ProductSymbol<LocalCountFn>("opencuda_cudart_texture_surface_local_count");
  ASSERT_TRUE(count_fn != nullptr);
  const unsigned long long before = count_fn();
  const Fns& p = Product();
  // profiler 一对 + destroy 句柄 0（实测 no-op 成功）—— 无副作用的本地路径调用。
  EXPECT_EQ(static_cast<int>(p.profiler_start()), 0);
  EXPECT_EQ(static_cast<int>(p.profiler_stop()), 0);
  EXPECT_EQ(static_cast<int>(p.destroy_tex(0)), 0);
  EXPECT_EQ(static_cast<int>(p.destroy_surf(0)), 0);
  const unsigned long long after = count_fn();
  EXPECT_EQ(after, before + 4);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例：纹理创建 + 读回（几何族）
// ════════════════════════════════════════════════════════════════════════════

TEST(TextureSurface, CreateReadbackArrayGeometries) {
  if (!Ready()) SKIP_TEST("产物 / 改名副本 / 官方 runtime 未就绪");
  const Fns& p = Product();
  const Fns& o = Official();

  struct GeoCase {
    const char* name;
    cudaArray_t (*mk)();
    cudaResourceType expect_type;
  };
  auto mk1d = []() { return OfficialArray2D(64, 0, 0); };
  auto mk2d = []() { return OfficialArray2D(64, 16, 0); };
  auto mk3d = []() { return OfficialArray3D(32, 16, 4, 0); };
  auto mkcube = []() { return OfficialArray3D(64, 64, 6, 0x4); };
  auto mklayered = []() { return OfficialArray3D(64, 16, 4, 0x1); };

  // 每个几何：两侧各建各的资源 → 各自 create → 各自读回 → 比 rc 与字段。
  const auto run_one = [&](const char* name, cudaArray_t a) {
    cudaResourceDesc res = MkArrayRes(a);
    cudaTextureDesc texd = MkTexDesc();
    cudaTextureObject_t pt = 0;
    cudaTextureObject_t ot = 0;
    int pc = static_cast<int>(p.create_tex(&pt, &res, &texd, nullptr));
    int oc = static_cast<int>(o.create_tex(&ot, &res, &texd, nullptr));
    EXPECT_EQ(pc, oc);
    if (pc != 0) return;
    // 读回：各自读各自的句柄。
    cudaResourceDesc pr{};
    cudaResourceDesc orr{};
    cudaTextureDesc ptex{};
    cudaTextureDesc otex{};
    EXPECT_EQ(static_cast<int>(p.get_tex_res(&pr, pt)), 0);
    EXPECT_EQ(static_cast<int>(o.get_tex_res(&orr, ot)), 0);
    EXPECT_EQ(static_cast<int>(pr.resType), static_cast<int>(cudaResourceTypeArray));
    EXPECT_EQ(static_cast<int>(orr.resType), static_cast<int>(cudaResourceTypeArray));
    EXPECT_TRUE(pr.res.array.array == a);  // 句柄字段 = 传入值
    EXPECT_TRUE(orr.res.array.array == a);
    EXPECT_EQ(static_cast<int>(p.get_tex_tex(&ptex, pt)), 0);
    EXPECT_EQ(static_cast<int>(o.get_tex_tex(&otex, ot)), 0);
    EXPECT_TRUE(TexDescEq(ptex, otex));  // 跨侧逐字段（除 borderColor）
    // 与左侧 static_cast<int> 同型比较（原 1u 触发 -Wsign-compare，SA-0091；
    // 等值语义不变：int==1u 与 int==1 同真同假）。
    EXPECT_EQ(static_cast<int>(ptex.maxAnisotropy), 1);
    p.destroy_tex(pt);
    o.destroy_tex(ot);
    (void)name;
  };
  run_one("1d", mk1d());
  run_one("2d", mk2d());
  run_one("3d", mk3d());
  run_one("cubemap", mkcube());
  run_one("layered", mklayered());
}

TEST(TextureSurface, CreateReadbackLinearAndPitch2D) {
  if (!Ready()) SKIP_TEST("产物 / 改名副本 / 官方 runtime 未就绪");
  const Fns& p = Product();
  const Fns& o = Official();

  // linear：uchar4（8,8,8,8,1）。
  {
    void* mem = OfficialMalloc(4096);
    ASSERT_TRUE(mem != nullptr);
    cudaResourceDesc res = MkLinearRes(mem, MkDesc(8, 8, 8, 8, 1), 4096);
    cudaTextureDesc texd = MkTexDesc();
    cudaTextureObject_t pt = 0;
    cudaTextureObject_t ot = 0;
    int pc = static_cast<int>(p.create_tex(&pt, &res, &texd, nullptr));
    int oc = static_cast<int>(o.create_tex(&ot, &res, &texd, nullptr));
    EXPECT_EQ(pc, oc);
    EXPECT_EQ(pc, 0);
    if (pc == 0 && oc == 0) {
      cudaResourceDesc pr{};
      cudaResourceDesc orr{};
      EXPECT_EQ(static_cast<int>(p.get_tex_res(&pr, pt)), 0);
      EXPECT_EQ(static_cast<int>(o.get_tex_res(&orr, ot)), 0);
      EXPECT_EQ(static_cast<int>(pr.resType), static_cast<int>(cudaResourceTypeLinear));
      // desc 往返：读回 == 输入（正向+反向表复合无损）。
      EXPECT_EQ(pr.res.linear.desc.x, 8);
      EXPECT_EQ(pr.res.linear.desc.y, 8);
      EXPECT_EQ(pr.res.linear.desc.z, 8);
      EXPECT_EQ(pr.res.linear.desc.w, 8);
      EXPECT_EQ(static_cast<int>(pr.res.linear.desc.f), 1);
      EXPECT_EQ(pr.res.linear.sizeInBytes, 4096u);
      EXPECT_TRUE(pr.res.linear.devPtr == mem);
      EXPECT_TRUE(ResMetaEq(pr, orr));
      // 1010102（kind31）也往返。
      cudaResourceDesc res31 = MkLinearRes(mem, MkDesc(10, 10, 10, 2, 31), 4096);
      cudaTextureObject_t pt31 = 0;
      EXPECT_EQ(static_cast<int>(p.create_tex(&pt31, &res31, &texd, nullptr)), 0);
      if (pt31 != 0) {
        cudaResourceDesc pr31{};
        EXPECT_EQ(static_cast<int>(p.get_tex_res(&pr31, pt31)), 0);
        EXPECT_EQ(pr31.res.linear.desc.x, 10);
        EXPECT_EQ(pr31.res.linear.desc.y, 10);
        EXPECT_EQ(pr31.res.linear.desc.z, 10);
        EXPECT_EQ(pr31.res.linear.desc.w, 2);
        EXPECT_EQ(static_cast<int>(pr31.res.linear.desc.f), 31);
        p.destroy_tex(pt31);
      }
      p.destroy_tex(pt);
      o.destroy_tex(ot);
    }
  }
  // pitch2D。
  {
    size_t pitch = 0;
    void* mem = OfficialMallocPitch(64 * 4, &pitch);
    ASSERT_TRUE(mem != nullptr);
    cudaResourceDesc res = MkPitchRes(mem, pitch, MkDesc(8, 8, 8, 8, 1));
    cudaTextureDesc texd = MkTexDesc();
    cudaTextureObject_t pt = 0;
    cudaTextureObject_t ot = 0;
    int pc = static_cast<int>(p.create_tex(&pt, &res, &texd, nullptr));
    int oc = static_cast<int>(o.create_tex(&ot, &res, &texd, nullptr));
    EXPECT_EQ(pc, oc);
    EXPECT_EQ(pc, 0);
    if (pc == 0 && oc == 0) {
      cudaResourceDesc pr{};
      cudaResourceDesc orr{};
      EXPECT_EQ(static_cast<int>(p.get_tex_res(&pr, pt)), 0);
      EXPECT_EQ(static_cast<int>(o.get_tex_res(&orr, ot)), 0);
      EXPECT_EQ(static_cast<int>(pr.resType), static_cast<int>(cudaResourceTypePitch2D));
      EXPECT_EQ(pr.res.pitch2D.width, 16u);
      EXPECT_EQ(pr.res.pitch2D.height, 4u);
      EXPECT_EQ(pr.res.pitch2D.pitchInBytes, pitch);
      EXPECT_EQ(pr.res.pitch2D.desc.x, 8);
      EXPECT_EQ(pr.res.pitch2D.desc.y, 8);
      EXPECT_TRUE(ResMetaEq(pr, orr));
      p.destroy_tex(pt);
      o.destroy_tex(ot);
    }
  }
}

TEST(TextureSurface, CreateReadbackMipmappedNoView) {
  if (!Ready()) SKIP_TEST("产物 / 改名副本 / 官方 runtime 未就绪");
  const Fns& p = Product();
  const Fns& o = Official();
  cudaMipmappedArray_t mip = OfficialMip(64, 64, 3);
  ASSERT_TRUE(mip != nullptr);
  cudaResourceDesc res = MkMipRes(mip);
  cudaTextureDesc texd = MkTexDesc();
  cudaTextureObject_t pt = 0;
  cudaTextureObject_t ot = 0;
  int pc = static_cast<int>(p.create_tex(&pt, &res, &texd, nullptr));
  int oc = static_cast<int>(o.create_tex(&ot, &res, &texd, nullptr));
  EXPECT_EQ(pc, oc);
  EXPECT_EQ(pc, 0);
  if (pc == 0 && oc == 0) {
    cudaResourceDesc pr{};
    cudaResourceDesc orr{};
    EXPECT_EQ(static_cast<int>(p.get_tex_res(&pr, pt)), 0);
    EXPECT_EQ(static_cast<int>(o.get_tex_res(&orr, ot)), 0);
    EXPECT_EQ(static_cast<int>(pr.resType), static_cast<int>(cudaResourceTypeMipmappedArray));
    EXPECT_TRUE(pr.res.mipmap.mipmap == mip);
    // 无 view 对象的 get-view：两侧都回 0（官方字段是栈垃圾 → 只比 rc，
    // SA-0060.md §1.7）。
    cudaResourceViewDesc pv{};
    cudaResourceViewDesc ov{};
    EXPECT_EQ(static_cast<int>(p.get_tex_view(&pv, pt)), 0);
    EXPECT_EQ(static_cast<int>(o.get_tex_view(&ov, ot)), 0);
    p.destroy_tex(pt);
    o.destroy_tex(ot);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 用例：textureDesc 的 flags 折位/反折（实测映射，SA-0060.md §1.3）
// ════════════════════════════════════════════════════════════════════════════

TEST(TextureSurface, TexDescFieldRoundTrip) {
  if (!Ready()) SKIP_TEST("产物 / 改名副本 / 官方 runtime 未就绪");
  const Fns& p = Product();
  const Fns& o = Official();
  cudaArray_t a = OfficialArray2D(64, 16, 0);
  ASSERT_TRUE(a != nullptr);
  cudaResourceDesc res = MkArrayRes(a);

  struct Toggle {
    const char* name;
    void (*apply)(cudaTextureDesc*);
  };
  const Toggle toggles[] = {
      {"readMode", [](cudaTextureDesc* t) { t->readMode = cudaReadModeNormalizedFloat; }},
      {"sRGB", [](cudaTextureDesc* t) { t->sRGB = 1; }},
      {"norm", [](cudaTextureDesc* t) { t->normalizedCoords = 1; }},
      {"disTrilinear", [](cudaTextureDesc* t) { t->disableTrilinearOptimization = 1; }},
      {"aniso8", [](cudaTextureDesc* t) { t->maxAnisotropy = 8; }},
      {"mipmapFilter", [](cudaTextureDesc* t) { t->mipmapFilterMode = cudaFilterModeLinear; }},
      {"bias", [](cudaTextureDesc* t) { t->mipmapLevelBias = 1.25f; }},
      {"clamp", [](cudaTextureDesc* t) {
         t->minMipmapLevelClamp = -0.5f;
         t->maxMipmapLevelClamp = 2.5f;
       }},
      {"addrBorder", [](cudaTextureDesc* t) { t->addressMode[0] = cudaAddressModeBorder; }},
      {"addrMirror", [](cudaTextureDesc* t) { t->addressMode[1] = cudaAddressModeMirror; }},
      {"filterLinear", [](cudaTextureDesc* t) { t->filterMode = cudaFilterModeLinear; }},
      // 非 1 值：非零 = true（实测 t7_norm2 / t7_srgb2 / t7_ditri2）。
      {"norm2", [](cudaTextureDesc* t) { t->normalizedCoords = 2; }},
      {"srgb2", [](cudaTextureDesc* t) { t->sRGB = 2; }},
  };

  for (const Toggle& tg : toggles) {
    cudaTextureDesc texd = MkTexDesc();
    tg.apply(&texd);
    cudaTextureObject_t pt = 0;
    cudaTextureObject_t ot = 0;
    int pc = static_cast<int>(p.create_tex(&pt, &res, &texd, nullptr));
    int oc = static_cast<int>(o.create_tex(&ot, &res, &texd, nullptr));
    EXPECT_EQ(pc, oc);
    if (pc != 0) continue;
    cudaTextureDesc ptex{};
    cudaTextureDesc otex{};
    EXPECT_EQ(static_cast<int>(p.get_tex_tex(&ptex, pt)), 0);
    EXPECT_EQ(static_cast<int>(o.get_tex_tex(&otex, ot)), 0);
    // 跨侧逐字段（除 borderColor）；读回把非零 int 归一为 1（实测）。
    EXPECT_TRUE(TexDescEq(ptex, otex));
    // 与输入的关系：除 borderColor / 归一化字段外逐字段等于输入。
    EXPECT_EQ(static_cast<int>(ptex.addressMode[0]), static_cast<int>(texd.addressMode[0]));
    EXPECT_EQ(static_cast<int>(ptex.addressMode[1]), static_cast<int>(texd.addressMode[1]));
    EXPECT_EQ(static_cast<int>(ptex.addressMode[2]), static_cast<int>(texd.addressMode[2]));
    EXPECT_EQ(static_cast<int>(ptex.filterMode), static_cast<int>(texd.filterMode));
    EXPECT_EQ(static_cast<int>(ptex.mipmapFilterMode), static_cast<int>(texd.mipmapFilterMode));
    EXPECT_EQ(ptex.maxAnisotropy, texd.maxAnisotropy);
    EXPECT_EQ(ptex.mipmapLevelBias, texd.mipmapLevelBias);
    EXPECT_EQ(ptex.minMipmapLevelClamp, texd.minMipmapLevelClamp);
    EXPECT_EQ(ptex.maxMipmapLevelClamp, texd.maxMipmapLevelClamp);
    EXPECT_EQ(ptex.readMode == cudaReadModeNormalizedFloat,
              texd.readMode == cudaReadModeNormalizedFloat);
    EXPECT_EQ(ptex.normalizedCoords, texd.normalizedCoords != 0 ? 1 : 0);
    EXPECT_EQ(ptex.sRGB, texd.sRGB != 0 ? 1 : 0);
    EXPECT_EQ(ptex.disableTrilinearOptimization, texd.disableTrilinearOptimization != 0 ? 1 : 0);
    p.destroy_tex(pt);
    o.destroy_tex(ot);
    (void)tg.name;
  }
}

// seamlessCubemap 只在 cubemap 上被收（实测：2D 上两侧都拒 1）。
TEST(TextureSurface, SeamlessCubemapOnlyOnCubemap) {
  if (!Ready()) SKIP_TEST("产物 / 改名副本 / 官方 runtime 未就绪");
  const Fns& p = Product();
  const Fns& o = Official();
  cudaArray_t flat = OfficialArray2D(64, 16, 0);
  cudaArray_t cube = OfficialArray3D(64, 64, 6, 0x4);
  ASSERT_TRUE(flat != nullptr && cube != nullptr);

  cudaTextureDesc texd = MkTexDesc();
  texd.seamlessCubemap = 1;

  // 2D：两侧都拒（实测 rc=1）。
  cudaResourceDesc res2d = MkArrayRes(flat);
  cudaTextureObject_t pt = 0;
  cudaTextureObject_t ot = 0;
  int pc = static_cast<int>(p.create_tex(&pt, &res2d, &texd, nullptr));
  int oc = static_cast<int>(o.create_tex(&ot, &res2d, &texd, nullptr));
  EXPECT_EQ(pc, oc);
  EXPECT_EQ(pc, kInvalidValue);

  // cubemap：两侧都收，且读回 seamless=1。
  cudaResourceDesc resc = MkArrayRes(cube);
  pt = 0;
  ot = 0;
  pc = static_cast<int>(p.create_tex(&pt, &resc, &texd, nullptr));
  oc = static_cast<int>(o.create_tex(&ot, &resc, &texd, nullptr));
  EXPECT_EQ(pc, oc);
  EXPECT_EQ(pc, 0);
  if (pc == 0 && oc == 0) {
    cudaTextureDesc ptex{};
    cudaTextureDesc otex{};
    EXPECT_EQ(static_cast<int>(p.get_tex_tex(&ptex, pt)), 0);
    EXPECT_EQ(static_cast<int>(o.get_tex_tex(&otex, ot)), 0);
    EXPECT_EQ(ptex.seamlessCubemap, 1);
    EXPECT_EQ(otex.seamlessCubemap, 1);
    EXPECT_TRUE(TexDescEq(ptex, otex));
    p.destroy_tex(pt);
    o.destroy_tex(ot);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 用例：view desc
// ════════════════════════════════════════════════════════════════════════════

TEST(TextureSurface, ViewDescRoundTrip) {
  if (!Ready()) SKIP_TEST("产物 / 改名副本 / 官方 runtime 未就绪");
  const Fns& p = Product();
  const Fns& o = Official();
  cudaArray_t a = OfficialArray2D(64, 16, 0);
  ASSERT_TRUE(a != nullptr);
  cudaResourceDesc res = MkArrayRes(a);

  cudaResourceViewDesc v{};
  v.format = cudaResViewFormatUnsignedChar2;
  v.width = 64;
  v.height = 16;
  // reserved 塞垃圾：官方清、驱动拒垃圾（实测 view_reserved）→ 两侧都应收。
  v.reserved[0] = 0xdeadbeefu;
  v.reserved[15] = 42u;

  cudaTextureDesc texd = MkTexDesc();
  cudaTextureObject_t pt = 0;
  cudaTextureObject_t ot = 0;
  int pc = static_cast<int>(p.create_tex(&pt, &res, &texd, &v));
  int oc = static_cast<int>(o.create_tex(&ot, &res, &texd, &v));
  EXPECT_EQ(pc, oc);
  EXPECT_EQ(pc, 0);
  if (pc == 0 && oc == 0) {
    cudaResourceViewDesc pv{};
    cudaResourceViewDesc ov{};
    EXPECT_EQ(static_cast<int>(p.get_tex_view(&pv, pt)), 0);
    EXPECT_EQ(static_cast<int>(o.get_tex_view(&ov, ot)), 0);
    // 8 个定义字段逐一相等（reserved 不比：官方未定义）。
    EXPECT_EQ(static_cast<int>(pv.format), static_cast<int>(cudaResViewFormatUnsignedChar2));
    EXPECT_EQ(pv.width, 64u);
    EXPECT_EQ(pv.height, 16u);
    EXPECT_EQ(pv.depth, 0u);
    EXPECT_EQ(pv.firstMipmapLevel, 0u);
    EXPECT_EQ(pv.lastMipmapLevel, 0u);
    EXPECT_EQ(pv.firstLayer, 0u);
    EXPECT_EQ(pv.lastLayer, 0u);
    EXPECT_EQ(static_cast<int>(pv.format), static_cast<int>(ov.format));
    EXPECT_EQ(pv.width, ov.width);
    EXPECT_EQ(pv.height, ov.height);
    EXPECT_EQ(pv.depth, ov.depth);
    EXPECT_EQ(pv.firstMipmapLevel, ov.firstMipmapLevel);
    EXPECT_EQ(pv.lastMipmapLevel, ov.lastMipmapLevel);
    EXPECT_EQ(pv.firstLayer, ov.firstLayer);
    EXPECT_EQ(pv.lastLayer, ov.lastLayer);
    p.destroy_tex(pt);
    o.destroy_tex(ot);
  }
}

// view 的取舍由驱动裁决（实测全部 case 两侧同码）。
TEST(TextureSurface, ViewDecisionsMatchDriverVerdict) {
  if (!Ready()) SKIP_TEST("产物 / 改名副本 / 官方 runtime 未就绪");
  const Fns& p = Product();
  const Fns& o = Official();
  cudaArray_t a = OfficialArray2D(64, 16, 0);
  ASSERT_TRUE(a != nullptr);
  cudaResourceDesc res = MkArrayRes(a);
  cudaTextureDesc texd = MkTexDesc();

  struct ViewCase {
    const char* name;
    cudaResourceViewDesc v;
    int expect;  // 实测的官方码（也是我们要与它对齐的码）
  };
  cudaResourceViewDesc none_fmt{};  // format=None + 全 0 → 实测 1
  cudaResourceViewDesc no_whd{};
  no_whd.format = cudaResViewFormatUnsignedChar2;  // w/h=0 → 实测 1
  cudaResourceViewDesc bad_fmt{};
  bad_fmt.format = static_cast<cudaResourceViewFormat>(0x23);  // 实测 1
  cudaResourceViewDesc bad_fmt2{};
  bad_fmt2.format = static_cast<cudaResourceViewFormat>(0x23);
  bad_fmt2.width = 64;
  bad_fmt2.height = 16;
  cudaResourceViewDesc mismatch{};
  mismatch.format = cudaResViewFormatUnsignedChar2;
  mismatch.width = 32;  // 与 array 的 64 不匹配 → 实测 1
  mismatch.height = 8;

  const ViewCase cases[] = {
      {"none_fmt", none_fmt, kInvalidValue},
      {"no_whd", no_whd, kInvalidValue},
      {"bad_fmt", bad_fmt, kInvalidValue},
      {"bad_fmt2", bad_fmt2, kInvalidValue},
      {"mismatch", mismatch, kInvalidValue},
  };
  for (const ViewCase& vc : cases) {
    cudaTextureObject_t pt = 0;
    cudaTextureObject_t ot = 0;
    int pc = static_cast<int>(p.create_tex(&pt, &res, &texd, &vc.v));
    int oc = static_cast<int>(o.create_tex(&ot, &res, &texd, &vc.v));
    EXPECT_EQ(pc, oc);
    EXPECT_EQ(pc, vc.expect);
    if (pt != 0) p.destroy_tex(pt);
    if (ot != 0) o.destroy_tex(ot);
    (void)vc.name;
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 用例：纹理错误路径（含「两个参数同时非法」）
// ════════════════════════════════════════════════════════════════════════════

TEST(TextureSurface, CreateErrorPaths) {
  if (!Ready()) SKIP_TEST("产物 / 改名副本 / 官方 runtime 未就绪");
  const Fns& p = Product();
  const Fns& o = Official();
  cudaArray_t a = OfficialArray2D(64, 16, 0);
  cudaMipmappedArray_t mip = OfficialMip(64, 64, 3);
  void* mem = OfficialMalloc(4096);
  ASSERT_TRUE(a != nullptr && mip != nullptr && mem != nullptr);

  cudaResourceDesc arr_res = MkArrayRes(a);
  cudaResourceDesc mip_res = MkMipRes(mip);
  cudaResourceDesc lin_res = MkLinearRes(mem, MkDesc(8, 8, 8, 8, 1), 4096);
  cudaTextureDesc texd = MkTexDesc();

  struct ErrCase {
    const char* name;
    bool null_out;
    const cudaResourceDesc* res;
    const cudaTextureDesc* texd;
    int expect;
    bool cleanup;  // 成功时要销毁句柄
  };

  // 工具：构造各种非法输入。
  cudaResourceDesc arr_null = arr_res;
  arr_null.res.array.array = nullptr;
  cudaResourceDesc mip_null = mip_res;
  mip_null.res.mipmap.mipmap = nullptr;
  cudaResourceDesc bad_type = arr_res;
  bad_type.resType = static_cast<cudaResourceType>(4);
  cudaResourceDesc neg_type = arr_res;
  neg_type.resType = static_cast<cudaResourceType>(-1);
  cudaResourceDesc flags1 = arr_res;
  flags1.flags = 1;  // 实测：官方收（丢弃）→ 0
  cudaResourceDesc lin_desc99 = lin_res;
  lin_desc99.res.linear.desc = MkDesc(8, 0, 0, 0, 99);  // 实测 20
  cudaResourceDesc lin_kind5 = lin_res;
  lin_kind5.res.linear.desc = MkDesc(8, 0, 0, 0, 5);  // 实测 27（纹理特有）
  cudaResourceDesc lin_3ch = lin_res;
  lin_3ch.res.linear.desc = MkDesc(8, 8, 8, 0, 1);  // 实测 20
  cudaResourceDesc lin_size0 = lin_res;
  lin_size0.res.linear.sizeInBytes = 0;  // 实测 0（收）
  cudaResourceDesc lin_ptrnull = lin_res;
  lin_ptrnull.res.linear.devPtr = nullptr;  // 实测 1
  // （SA-0091：此处原有 `bad_view` 声明 + format 赋值两行 —— 死代码：
  //  下方 viewfmt23 用例在循环内自建 `bv`（同值 0x23），从不读 bad_view
  //  → -Wunused-but-set-variable。删除零语义影响。）

  cudaTextureDesc texd_addr4 = texd;
  texd_addr4.addressMode[0] = static_cast<cudaTextureAddressMode>(4);  // 实测 1
  cudaTextureDesc texd_filter2 = texd;
  texd_filter2.filterMode = static_cast<cudaTextureFilterMode>(2);  // 实测 1
  cudaTextureDesc texd_rm2 = texd;
  texd_rm2.readMode = static_cast<cudaTextureReadMode>(2);  // 实测 0（不校验）
  cudaTextureDesc texd_aniso0 = texd;
  texd_aniso0.maxAnisotropy = 0;  // 实测 0（不校验）

  const ErrCase cases[] = {
      // ── 单参数非法 ──
      {"out_null", true, &arr_res, &texd, kInvalidValue, false},
      {"resdesc_null", false, nullptr, &texd, kInvalidValue, false},
      {"texdesc_null", false, &arr_res, nullptr, kInvalidResourceHandle, false},
      {"restype4", false, &bad_type, &texd, kInvalidValue, false},
      {"restype_neg", false, &neg_type, &texd, kInvalidValue, false},
      {"array_null", false, &arr_null, &texd, kInvalidResourceHandle, false},
      {"mip_null", false, &mip_null, &texd, kInvalidResourceHandle, false},
      {"linear_desc99", false, &lin_desc99, &texd, 20, false},
      {"linear_kind5", false, &lin_kind5, &texd, kInvalidNormSetting, false},
      {"linear_3ch", false, &lin_3ch, &texd, 20, false},
      {"linear_ptrnull", false, &lin_ptrnull, &texd, kInvalidValue, false},
      {"addrm4", false, &arr_res, &texd_addr4, kInvalidValue, false},
      {"filter2", false, &arr_res, &texd_filter2, kInvalidValue, false},
      {"viewfmt23", false, &arr_res, &texd, kInvalidValue, false},  // 见下（view 变体）
      // ── 成功路径（两侧都收，句柄要清理）──
      {"resflags1", false, &flags1, &texd, 0, true},
      {"linear_size0", false, &lin_size0, &texd, 0, true},
      {"readmode2", false, &arr_res, &texd_rm2, 0, true},
      {"aniso0", false, &arr_res, &texd_aniso0, 0, true},
      // ── 两个参数同时非法（校验顺序）──
      {"both_null", true, nullptr, nullptr, kInvalidValue, false},
      {"out_and_resdesc_null", true, nullptr, &texd, kInvalidValue, false},
      {"out_and_texdesc_null", true, &arr_res, nullptr, kInvalidResourceHandle, false},
      {"restype4_and_texdesc_null", false, &bad_type, nullptr, kInvalidResourceHandle, false},
      {"arraynull_and_outnull", true, &arr_null, &texd, kInvalidResourceHandle, false},
      {"linear99_and_outnull", true, &lin_desc99, &texd, 20, false},
      {"linear99_and_texdesc_null", false, &lin_desc99, nullptr, kInvalidResourceHandle, false},
  };

  for (const ErrCase& ec : cases) {
    // viewfmt23 特殊：要带 view。
    cudaResourceViewDesc bv{};
    const cudaResourceViewDesc* view = nullptr;
    if (!strcmp(ec.name, "viewfmt23")) {
      bv.format = static_cast<cudaResourceViewFormat>(0x23);
      view = &bv;
    }
    cudaTextureObject_t pt = 0;
    cudaTextureObject_t ot = 0;
    int pc = static_cast<int>(
        p.create_tex(ec.null_out ? nullptr : &pt, ec.res, ec.texd, view));
    int oc = static_cast<int>(
        o.create_tex(ec.null_out ? nullptr : &ot, ec.res, ec.texd, view));
    EXPECT_EQ(pc, oc);
    EXPECT_EQ(pc, ec.expect);
    if (ec.cleanup) {
      if (pt != 0) p.destroy_tex(pt);
      if (ot != 0) o.destroy_tex(ot);
    }
    (void)ec.name;
  }
}

// ── 「格式类 × readMode」规则全矩阵（实测 44 点，SA-0060.md §1.5b）──────────
//
// 每行 = (资源, 格式, readMode, filterMode) → 实测官方码；产品码必须等于它。
TEST(TextureSurface, FormatReadModeRuleMatrix) {
  if (!Ready()) SKIP_TEST("产物 / 改名副本 / 官方 runtime 未就绪");
  const Fns& p = Product();
  const Fns& o = Official();

  struct RuleCase {
    const char* name;
    cudaChannelFormatDesc fmt;   // array 资源的格式（linear 资源用作 desc）
    bool linear_res;             // true = linear 资源（fmt 进 desc）
    int read_mode;               // 0=Element 1=NormFloat 2=越界值
    int filter_mode;             // 0=Point 1=Linear
    int expect;
  };
  // 格式常量（与 MkDesc 字段一致）。
  const cudaChannelFormatDesc u8 = MkDesc(8, 8, 0, 0, 1);
  const cudaChannelFormatDesc u8_1ch = MkDesc(8, 0, 0, 0, 1);
  const cudaChannelFormatDesc i8 = MkDesc(8, 0, 0, 0, 0);
  const cudaChannelFormatDesc u16 = MkDesc(16, 16, 0, 0, 1);
  const cudaChannelFormatDesc u32 = MkDesc(32, 0, 0, 0, 1);
  const cudaChannelFormatDesc f32 = MkDesc(32, 0, 0, 0, 2);
  const cudaChannelFormatDesc half = MkDesc(16, 0, 0, 0, 2);
  const cudaChannelFormatDesc k31 = MkDesc(10, 10, 10, 2, 31);
  const cudaChannelFormatDesc norm8 = MkDesc(8, 0, 0, 0, 5);
  const cudaChannelFormatDesc norm16x1 = MkDesc(16, 0, 0, 0, 8);
  const cudaChannelFormatDesc norm16x4 = MkDesc(16, 16, 16, 16, 16);
  const cudaChannelFormatDesc bc1 = MkDesc(8, 8, 8, 8, 17);
  const cudaChannelFormatDesc uchar4 = MkDesc(8, 8, 8, 8, 1);

  constexpr int kPoint = 0;
  constexpr int kLinear = 1;
  constexpr int kElem = 0;
  constexpr int kNormFloat = 1;
  constexpr int kRm2 = 2;

  const RuleCase cases[] = {
      // ── array 资源 × INT 类 ──
      {"arr_u8_p_rm0", u8, false, kElem, kPoint, 0},
      {"arr_u8_l_rm0", u8, false, kElem, kLinear, 26},
      {"arr_u8_1ch_l_rm0", u8_1ch, false, kElem, kLinear, 26},
      {"arr_i8_l_rm0", i8, false, kElem, kLinear, 26},
      {"arr_u16_l_rm0", u16, false, kElem, kLinear, 26},
      {"arr_u32_l_rm0", u32, false, kElem, kLinear, 26},
      {"arr_u8_l_rm1", u8, false, kNormFloat, kLinear, 0},
      {"arr_u8_p_rm1", u8, false, kNormFloat, kPoint, 0},
      {"arr_u8_l_rm2", u8, false, kRm2, kLinear, 0},
      // ── array 资源 × FLOAT 类 ──
      {"arr_f32_p_rm0", f32, false, kElem, kPoint, 0},
      {"arr_f32_l_rm0", f32, false, kElem, kLinear, 0},
      {"arr_half_l_rm0", half, false, kElem, kLinear, 0},
      {"arr_k31_l_rm0", k31, false, kElem, kLinear, 0},
      {"arr_f32_l_rm1", f32, false, kNormFloat, kLinear, 27},
      {"arr_f32_p_rm1", f32, false, kNormFloat, kPoint, 27},
      {"arr_half_l_rm1", half, false, kNormFloat, kLinear, 27},
      {"arr_half_p_rm1", half, false, kNormFloat, kPoint, 27},
      {"arr_k31_l_rm1", k31, false, kNormFloat, kLinear, 27},
      {"arr_k31_p_rm1", k31, false, kNormFloat, kPoint, 27},
      {"arr_f32_l_rm2", f32, false, kRm2, kLinear, 0},
      // ── array 资源 × NORM 类 ──
      {"arr_norm8_p_rm0", norm8, false, kElem, kPoint, 27},
      {"arr_norm8_l_rm0", norm8, false, kElem, kLinear, 27},
      {"arr_norm8_p_rm1", norm8, false, kNormFloat, kPoint, 0},
      {"arr_norm8_l_rm1", norm8, false, kNormFloat, kLinear, 0},
      {"arr_norm8_l_rm2", norm8, false, kRm2, kLinear, 27},
      {"arr_norm16x1_l_rm0", norm16x1, false, kElem, kLinear, 27},
      {"arr_norm16x4_l_rm0", norm16x4, false, kElem, kLinear, 27},
      {"arr_bc1_l_rm0", bc1, false, kElem, kLinear, 27},
      {"arr_bc1_l_rm1", bc1, false, kNormFloat, kLinear, 0},
      // ── linear 资源 ──
      {"lin_u8_p_rm0", uchar4, true, kElem, kPoint, 0},
      {"lin_u8_l_rm0", uchar4, true, kElem, kLinear, 26},
      {"lin_u8_l_rm1", uchar4, true, kNormFloat, kLinear, 0},
      {"lin_f32_l_rm0", f32, true, kElem, kLinear, 0},
      {"lin_f32_l_rm1", f32, true, kNormFloat, kLinear, 27},
      {"lin_norm8_p_rm0", norm8, true, kElem, kPoint, 27},
      {"lin_norm8_l_rm0", norm8, true, kElem, kLinear, 27},
      {"lin_norm8_l_rm2", norm8, true, kRm2, kLinear, 27},
      // norm + rm1：CheckN 不触发 → 透传 → 驱动拒 linear 资源 → 1。
      {"lin_norm8_l_rm1_drv", norm8, true, kNormFloat, kLinear, 1},
      {"lin_norm8_p_rm1_drv", norm8, true, kNormFloat, kPoint, 1},
  };

  for (const RuleCase& rc : cases) {
    cudaResourceDesc res{};
    if (rc.linear_res) {
      void* mem = OfficialMalloc(4096);
      if (mem == nullptr) { EXPECT_TRUE(false); continue; }
      res = MkLinearRes(mem, rc.fmt, 4096);
    } else {
      // 格式由 desc 决定 → 用 rc.fmt 直接建 array。
      auto ma = OfficialSymbol<MallocArrayFn>("cudaMallocArray");
      cudaArray_t a = nullptr;
      if (ma == nullptr || ma(&a, &rc.fmt, 64, 16, 0) != cudaSuccess) {
        EXPECT_TRUE(false);  // 建不出资源 = 测试设施问题
        continue;
      }
      res = MkArrayRes(a);
    }
    cudaTextureDesc texd = MkTexDesc();
    texd.readMode = static_cast<cudaTextureReadMode>(rc.read_mode);
    texd.filterMode = static_cast<cudaTextureFilterMode>(rc.filter_mode);
    cudaTextureObject_t pt = 0;
    cudaTextureObject_t ot = 0;
    int pc = static_cast<int>(p.create_tex(&pt, &res, &texd, nullptr));
    int oc = static_cast<int>(o.create_tex(&ot, &res, &texd, nullptr));
    EXPECT_EQ(pc, oc);
    EXPECT_EQ(pc, rc.expect);
    if (pt != 0) p.destroy_tex(pt);
    if (ot != 0) o.destroy_tex(ot);
    (void)rc.name;
  }
}

// 26/27 规则与字段校验/出参 NULL 的先后（实测顺序点）。
TEST(TextureSurface, FormatRuleOrdering) {
  if (!Ready()) SKIP_TEST("产物 / 改名副本 / 官方 runtime 未就绪");
  const Fns& p = Product();
  const Fns& o = Official();
  cudaArray_t u8a = OfficialArray2D(64, 16, 0);
  void* mem = OfficialMalloc(4096);
  ASSERT_TRUE(u8a != nullptr && mem != nullptr);
  cudaResourceDesc u8res = MkArrayRes(u8a);
  cudaResourceDesc lin99 = MkLinearRes(mem, MkDesc(8, 0, 0, 0, 99), 4096);
  cudaTextureDesc texd = MkTexDesc();
  texd.filterMode = cudaFilterModeLinear;

  // linear desc99 + Linear 滤波 → 20（desc 映射先于 26/27 规则）。
  {
    cudaTextureObject_t pt = 0;
    cudaTextureObject_t ot = 0;
    int pc = static_cast<int>(p.create_tex(&pt, &lin99, &texd, nullptr));
    int oc = static_cast<int>(o.create_tex(&ot, &lin99, &texd, nullptr));
    EXPECT_EQ(pc, oc);
    EXPECT_EQ(pc, 20);
  }
  // addressMode=4 + u8 + Linear → 26（26/27 规则先于 addressMode 校验）。
  {
    cudaTextureDesc t2 = texd;
    t2.addressMode[0] = static_cast<cudaTextureAddressMode>(4);
    cudaTextureObject_t pt = 0;
    cudaTextureObject_t ot = 0;
    int pc = static_cast<int>(p.create_tex(&pt, &u8res, &t2, nullptr));
    int oc = static_cast<int>(o.create_tex(&ot, &u8res, &t2, nullptr));
    EXPECT_EQ(pc, oc);
    EXPECT_EQ(pc, 26);
  }
  // 出参 NULL + u8 + Linear → 26（26/27 规则先于出参 NULL 校验）。
  {
    int pc = static_cast<int>(p.create_tex(nullptr, &u8res, &texd, nullptr));
    int oc = static_cast<int>(o.create_tex(nullptr, &u8res, &texd, nullptr));
    EXPECT_EQ(pc, oc);
    EXPECT_EQ(pc, 26);
  }
  // filterMode=2 + u8（filter 不是 Linear → 26 规则不触发）→ 1（字段校验）。
  {
    cudaTextureDesc t2 = MkTexDesc();
    t2.filterMode = static_cast<cudaTextureFilterMode>(2);
    cudaTextureObject_t pt = 0;
    cudaTextureObject_t ot = 0;
    int pc = static_cast<int>(p.create_tex(&pt, &u8res, &t2, nullptr));
    int oc = static_cast<int>(o.create_tex(&ot, &u8res, &t2, nullptr));
    EXPECT_EQ(pc, oc);
    EXPECT_EQ(pc, kInvalidValue);
  }
}

// 26 规则在非 array 资源上也成立（mip / cubemap / pitch2D × u8 × Linear × rm0，
// 实测 fn_mip_u8 / fn_cube_u8 / fn_pitch_u8 → 26）。
TEST(TextureSurface, FormatRuleNonArrayResources) {
  if (!Ready()) SKIP_TEST("产物 / 改名副本 / 官方 runtime 未就绪");
  const Fns& p = Product();
  const Fns& o = Official();

  cudaTextureDesc texd = MkTexDesc();
  texd.filterMode = cudaFilterModeLinear;

  // mip 资源（u8）。
  {
    cudaMipmappedArray_t mip = OfficialMip(64, 64, 3);
    ASSERT_TRUE(mip != nullptr);
    cudaResourceDesc res = MkMipRes(mip);
    cudaTextureObject_t pt = 0;
    cudaTextureObject_t ot = 0;
    int pc = static_cast<int>(p.create_tex(&pt, &res, &texd, nullptr));
    int oc = static_cast<int>(o.create_tex(&ot, &res, &texd, nullptr));
    EXPECT_EQ(pc, oc);
    EXPECT_EQ(pc, 26);
  }
  // cubemap（u8）。
  {
    cudaArray_t cube = OfficialArray3D(64, 64, 6, 0x4);
    ASSERT_TRUE(cube != nullptr);
    cudaResourceDesc res = MkArrayRes(cube);
    cudaTextureObject_t pt = 0;
    cudaTextureObject_t ot = 0;
    int pc = static_cast<int>(p.create_tex(&pt, &res, &texd, nullptr));
    int oc = static_cast<int>(o.create_tex(&ot, &res, &texd, nullptr));
    EXPECT_EQ(pc, oc);
    EXPECT_EQ(pc, 26);
  }
  // pitch2D（u8）。
  {
    size_t pitch = 0;
    void* mem = OfficialMallocPitch(64 * 4, &pitch);
    ASSERT_TRUE(mem != nullptr);
    cudaResourceDesc res = MkPitchRes(mem, pitch, MkDesc(8, 8, 8, 8, 1));
    cudaTextureObject_t pt = 0;
    cudaTextureObject_t ot = 0;
    int pc = static_cast<int>(p.create_tex(&pt, &res, &texd, nullptr));
    int oc = static_cast<int>(o.create_tex(&ot, &res, &texd, nullptr));
    EXPECT_EQ(pc, oc);
    EXPECT_EQ(pc, 26);
  }
}

TEST(TextureSurface, GetterErrorPathsAndSentinel) {
  if (!Ready()) SKIP_TEST("产物 / 改名副本 / 官方 runtime 未就绪");
  const Fns& p = Product();
  const Fns& o = Official();
  cudaArray_t a = OfficialArray2D(64, 16, 0);
  ASSERT_TRUE(a != nullptr);
  cudaResourceDesc res = MkArrayRes(a);
  cudaTextureDesc texd = MkTexDesc();
  cudaTextureObject_t pt = 0;
  cudaTextureObject_t ot = 0;
  ASSERT_EQ(static_cast<int>(p.create_tex(&pt, &res, &texd, nullptr)), 0);
  ASSERT_EQ(static_cast<int>(o.create_tex(&ot, &res, &texd, nullptr)), 0);

  // get_res：出参 NULL(1) / 句柄 0(1) / 双 NULL(1)；失败不写出参。
  {
    cudaResourceDesc sent{};
    sent.flags = 0x5a5a5a5au;
    EXPECT_EQ(static_cast<int>(p.get_tex_res(nullptr, pt)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(o.get_tex_res(nullptr, ot)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(p.get_tex_res(&sent, 0)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(o.get_tex_res(&sent, 0)), kInvalidValue);
    EXPECT_EQ(sent.flags, 0x5a5a5a5au);  // 失败不写出参
    EXPECT_EQ(static_cast<int>(p.get_tex_res(nullptr, 0)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(o.get_tex_res(nullptr, 0)), kInvalidValue);
  }
  // get_tex：出参 NULL(400) / 句柄 0(1) / 双 NULL(400)。
  {
    cudaTextureDesc sent{};
    sent.maxAnisotropy = 0x5a5a5a5au;
    sent.sRGB = 77;
    EXPECT_EQ(static_cast<int>(p.get_tex_tex(nullptr, pt)), kInvalidResourceHandle);
    EXPECT_EQ(static_cast<int>(o.get_tex_tex(nullptr, ot)), kInvalidResourceHandle);
    EXPECT_EQ(static_cast<int>(p.get_tex_tex(&sent, 0)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(o.get_tex_tex(&sent, 0)), kInvalidValue);
    EXPECT_EQ(sent.maxAnisotropy, 0x5a5a5a5au);
    EXPECT_EQ(sent.sRGB, 77);
    EXPECT_EQ(static_cast<int>(p.get_tex_tex(nullptr, 0)), kInvalidResourceHandle);
    EXPECT_EQ(static_cast<int>(o.get_tex_tex(nullptr, 0)), kInvalidResourceHandle);
  }
  // get_view：句柄 0(1) / 出参 NULL(**0**，实测官方短接) / 双 NULL(1)。
  {
    cudaResourceViewDesc sent{};
    sent.format = static_cast<cudaResourceViewFormat>(0x5a);
    sent.width = 0x5a5a5a5au;
    EXPECT_EQ(static_cast<int>(p.get_tex_view(nullptr, pt)), 0);
    EXPECT_EQ(static_cast<int>(o.get_tex_view(nullptr, ot)), 0);
    EXPECT_EQ(static_cast<int>(p.get_tex_view(&sent, 0)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(o.get_tex_view(&sent, 0)), kInvalidValue);
    EXPECT_EQ(sent.format, static_cast<cudaResourceViewFormat>(0x5a));
    EXPECT_EQ(sent.width, 0x5a5a5a5au);
    EXPECT_EQ(static_cast<int>(p.get_tex_view(nullptr, 0)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(o.get_tex_view(nullptr, 0)), kInvalidValue);
  }
  // destroy 句柄 0：两侧都回 0（no-op）。
  EXPECT_EQ(static_cast<int>(p.destroy_tex(0)), 0);
  EXPECT_EQ(static_cast<int>(o.destroy_tex(0)), 0);

  p.destroy_tex(pt);
  o.destroy_tex(ot);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例：句柄互通（产品建的官方能读，反之亦然）
// ════════════════════════════════════════════════════════════════════════════

TEST(TextureSurface, HandleInteropWithOfficial) {
  if (!Ready()) SKIP_TEST("产物 / 改名副本 / 官方 runtime 未就绪");
  const Fns& p = Product();
  const Fns& o = Official();
  cudaArray_t a = OfficialArray2D(64, 16, 0);
  ASSERT_TRUE(a != nullptr);
  cudaResourceDesc res = MkArrayRes(a);
  cudaTextureDesc texd = MkTexDesc();

  // 产品建 → 官方读 → 产品毁。
  cudaTextureObject_t pt = 0;
  ASSERT_EQ(static_cast<int>(p.create_tex(&pt, &res, &texd, nullptr)), 0);
  ASSERT_TRUE(pt != 0);
  {
    cudaResourceDesc orr{};
    cudaTextureDesc otex{};
    EXPECT_EQ(static_cast<int>(o.get_tex_res(&orr, pt)), 0);
    EXPECT_EQ(static_cast<int>(orr.resType), static_cast<int>(cudaResourceTypeArray));
    EXPECT_TRUE(orr.res.array.array == a);
    EXPECT_EQ(static_cast<int>(o.get_tex_tex(&otex, pt)), 0);
    EXPECT_EQ(otex.maxAnisotropy, 1u);
  }
  EXPECT_EQ(static_cast<int>(p.destroy_tex(pt)), 0);

  // 官方建 → 产品读 → 产品毁。
  cudaTextureObject_t ot = 0;
  ASSERT_EQ(static_cast<int>(o.create_tex(&ot, &res, &texd, nullptr)), 0);
  ASSERT_TRUE(ot != 0);
  {
    cudaResourceDesc prr{};
    EXPECT_EQ(static_cast<int>(p.get_tex_res(&prr, ot)), 0);
    EXPECT_TRUE(prr.res.array.array == a);
  }
  EXPECT_EQ(static_cast<int>(p.destroy_tex(ot)), 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例：表面对象
// ════════════════════════════════════════════════════════════════════════════

TEST(SurfaceObject, CreateReadbackAndDestroy) {
  if (!Ready()) SKIP_TEST("产物 / 改名副本 / 官方 runtime 未就绪");
  const Fns& p = Product();
  const Fns& o = Official();

  // 带 SURFACE_LDST flag 的 2D array：两侧都收。
  cudaArray_t a = OfficialArray2D(64, 16, 0x2);
  ASSERT_TRUE(a != nullptr);
  cudaResourceDesc res = MkArrayRes(a);
  cudaSurfaceObject_t ps = 0;
  cudaSurfaceObject_t os = 0;
  int pc = static_cast<int>(p.create_surf(&ps, &res));
  int oc = static_cast<int>(o.create_surf(&os, &res));
  EXPECT_EQ(pc, oc);
  EXPECT_EQ(pc, 0);
  if (pc == 0 && oc == 0) {
    cudaResourceDesc pr{};
    cudaResourceDesc orr{};
    EXPECT_EQ(static_cast<int>(p.get_surf_res(&pr, ps)), 0);
    EXPECT_EQ(static_cast<int>(o.get_surf_res(&orr, os)), 0);
    EXPECT_EQ(static_cast<int>(pr.resType), static_cast<int>(cudaResourceTypeArray));
    EXPECT_TRUE(pr.res.array.array == a);
    EXPECT_EQ(pr.flags, orr.flags);
    EXPECT_EQ(static_cast<int>(p.destroy_surf(ps)), 0);
    EXPECT_EQ(static_cast<int>(o.destroy_surf(os)), 0);
  }

  // 无 flag 的 array：两侧都收（实测）。
  cudaArray_t b = OfficialArray2D(64, 16, 0);
  ASSERT_TRUE(b != nullptr);
  cudaResourceDesc res2 = MkArrayRes(b);
  ps = 0;
  os = 0;
  pc = static_cast<int>(p.create_surf(&ps, &res2));
  oc = static_cast<int>(o.create_surf(&os, &res2));
  EXPECT_EQ(pc, oc);
  EXPECT_EQ(pc, 0);
  if (ps != 0) p.destroy_surf(ps);
  if (os != 0) o.destroy_surf(os);

  // 3D array：两侧都收（实测）。
  cudaArray_t c = OfficialArray3D(32, 16, 4, 0x2);
  ASSERT_TRUE(c != nullptr);
  cudaResourceDesc res3 = MkArrayRes(c);
  ps = 0;
  os = 0;
  pc = static_cast<int>(p.create_surf(&ps, &res3));
  oc = static_cast<int>(o.create_surf(&os, &res3));
  EXPECT_EQ(pc, oc);
  EXPECT_EQ(pc, 0);
  if (ps != 0) p.destroy_surf(ps);
  if (os != 0) o.destroy_surf(os);
}

TEST(SurfaceObject, CreateErrorPaths) {
  if (!Ready()) SKIP_TEST("产物 / 改名副本 / 官方 runtime 未就绪");
  const Fns& p = Product();
  const Fns& o = Official();
  cudaArray_t a = OfficialArray2D(64, 16, 0x2);
  cudaMipmappedArray_t mip = OfficialMip(64, 64, 3);
  void* mem = OfficialMalloc(4096);
  ASSERT_TRUE(a != nullptr && mip != nullptr && mem != nullptr);

  cudaResourceDesc arr_res = MkArrayRes(a);
  cudaResourceDesc arr_null = arr_res;
  arr_null.res.array.array = nullptr;
  cudaResourceDesc mip_res = MkMipRes(mip);
  cudaResourceDesc mip_null = mip_res;
  mip_null.res.mipmap.mipmap = nullptr;
  cudaResourceDesc lin_res = MkLinearRes(mem, MkDesc(8, 8, 8, 8, 1), 4096);
  cudaResourceDesc lin_desc99 = lin_res;
  lin_desc99.res.linear.desc = MkDesc(8, 0, 0, 0, 99);
  cudaResourceDesc lin_kind5 = lin_res;
  lin_kind5.res.linear.desc = MkDesc(8, 0, 0, 0, 5);  // surface 无 27 规则 → 驱动裁决 1
  cudaResourceDesc bad_type = arr_res;
  bad_type.resType = static_cast<cudaResourceType>(4);
  cudaResourceDesc flags1 = arr_res;
  flags1.flags = 1;  // 实测：官方收（丢弃）→ 0
  size_t pitch = 0;
  void* pmem = OfficialMallocPitch(64 * 4, &pitch);
  cudaResourceDesc pitch_ptrnull = MkPitchRes(nullptr, 64, MkDesc(8, 8, 0, 0, 1));
  (void)pmem;

  struct SurfErrCase {
    const char* name;
    const cudaResourceDesc* res;
    bool null_out;
    int expect;
    bool cleanup;
  };
  const SurfErrCase cases[] = {
      {"out_null", &arr_res, true, kInvalidValue, false},
      {"resdesc_null", nullptr, false, kInvalidValue, false},
      {"both_null", nullptr, true, kInvalidValue, false},
      {"restype4", &bad_type, false, kInvalidValue, false},
      {"array_null", &arr_null, false, kInvalidResourceHandle, false},
      {"mip_null", &mip_null, false, kInvalidResourceHandle, false},
      {"arraynull_and_outnull", &arr_null, true, kInvalidValue, false},  // surface：out 先查
      {"linear", &lin_res, false, kInvalidValue, false},                 // 驱动拒 linear
      {"linear_desc99", &lin_desc99, false, 20, false},
      {"linear_kind5", &lin_kind5, false, kInvalidValue, false},  // 无 27 规则 → 驱动 1
      {"mip_resource", &mip_res, false, kInvalidValue, false},    // 驱动拒 mip
      {"pitch_ptrnull", &pitch_ptrnull, false, kInvalidValue, false},
      {"resflags1", &flags1, false, 0, true},
  };
  for (const SurfErrCase& sc : cases) {
    cudaSurfaceObject_t ps = 0;
    cudaSurfaceObject_t os = 0;
    int pc = static_cast<int>(p.create_surf(sc.null_out ? nullptr : &ps, sc.res));
    int oc = static_cast<int>(o.create_surf(sc.null_out ? nullptr : &os, sc.res));
    EXPECT_EQ(pc, oc);
    EXPECT_EQ(pc, sc.expect);
    if (sc.cleanup) {
      if (ps != 0) p.destroy_surf(ps);
      if (os != 0) o.destroy_surf(os);
    }
    (void)sc.name;
  }
}

TEST(SurfaceObject, GetterErrorPathsAndSentinel) {
  if (!Ready()) SKIP_TEST("产物 / 改名副本 / 官方 runtime 未就绪");
  const Fns& p = Product();
  const Fns& o = Official();
  cudaArray_t a = OfficialArray2D(64, 16, 0x2);
  ASSERT_TRUE(a != nullptr);
  cudaResourceDesc res = MkArrayRes(a);
  cudaSurfaceObject_t ps = 0;
  cudaSurfaceObject_t os = 0;
  ASSERT_EQ(static_cast<int>(p.create_surf(&ps, &res)), 0);
  ASSERT_EQ(static_cast<int>(o.create_surf(&os, &res)), 0);

  // 出参 NULL → **101**（实测官方自判；驱动是 1）。
  EXPECT_EQ(static_cast<int>(p.get_surf_res(nullptr, ps)), kInvalidDevice);
  EXPECT_EQ(static_cast<int>(o.get_surf_res(nullptr, os)), kInvalidDevice);
  // 句柄 0 → 1（驱动裁决）。
  {
    cudaResourceDesc sent{};
    sent.flags = 0x5a5a5a5au;
    EXPECT_EQ(static_cast<int>(p.get_surf_res(&sent, 0)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(o.get_surf_res(&sent, 0)), kInvalidValue);
    EXPECT_EQ(sent.flags, 0x5a5a5a5au);  // 失败不写出参
  }
  // 双 NULL → 101（out 先查）。
  EXPECT_EQ(static_cast<int>(p.get_surf_res(nullptr, 0)), kInvalidDevice);
  EXPECT_EQ(static_cast<int>(o.get_surf_res(nullptr, 0)), kInvalidDevice);
  // destroy 句柄 0：no-op 成功。
  EXPECT_EQ(static_cast<int>(p.destroy_surf(0)), 0);
  EXPECT_EQ(static_cast<int>(o.destroy_surf(0)), 0);

  EXPECT_EQ(static_cast<int>(p.destroy_surf(ps)), 0);
  EXPECT_EQ(static_cast<int>(o.destroy_surf(os)), 0);
}

TEST(SurfaceObject, HandleInteropWithOfficial) {
  if (!Ready()) SKIP_TEST("产物 / 改名副本 / 官方 runtime 未就绪");
  const Fns& p = Product();
  const Fns& o = Official();
  cudaArray_t a = OfficialArray2D(64, 16, 0x2);
  ASSERT_TRUE(a != nullptr);
  cudaResourceDesc res = MkArrayRes(a);

  cudaSurfaceObject_t ps = 0;
  ASSERT_EQ(static_cast<int>(p.create_surf(&ps, &res)), 0);
  ASSERT_TRUE(ps != 0);
  {
    cudaResourceDesc orr{};
    EXPECT_EQ(static_cast<int>(o.get_surf_res(&orr, ps)), 0);
    EXPECT_TRUE(orr.res.array.array == a);
  }
  EXPECT_EQ(static_cast<int>(p.destroy_surf(ps)), 0);

  cudaSurfaceObject_t os = 0;
  ASSERT_EQ(static_cast<int>(o.create_surf(&os, &res)), 0);
  ASSERT_TRUE(os != 0);
  {
    cudaResourceDesc prr{};
    EXPECT_EQ(static_cast<int>(p.get_surf_res(&prr, os)), 0);
    EXPECT_TRUE(prr.res.array.array == a);
  }
  EXPECT_EQ(static_cast<int>(p.destroy_surf(os)), 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例：user objects（只断言 rc —— 析构异步，时序不可断言）
// ════════════════════════════════════════════════════════════════════════════

static int g_uo_dtor_calls = 0;
static void UoDtorCb(void*) { g_uo_dtor_calls++; }

TEST(UserObject, LifecycleRefcount) {
  if (!Ready()) SKIP_TEST("产物 / 改名副本 / 官方 runtime 未就绪");
  const Fns& p = Product();
  const Fns& o = Official();

  // 产品侧：create(refcount=2, flags=1) → release 1 → release 1。
  cudaUserObject_t po = nullptr;
  int pc = static_cast<int>(p.uo_create(&po, reinterpret_cast<void*>(0x1234), UoDtorCb, 2, 1));
  EXPECT_EQ(pc, 0);
  if (pc == 0) {
    EXPECT_EQ(static_cast<int>(p.uo_release(po, 1)), 0);
    EXPECT_EQ(static_cast<int>(p.uo_release(po, 1)), 0);
  }
  // 官方侧同样。
  cudaUserObject_t oo = nullptr;
  int oc = static_cast<int>(o.uo_create(&oo, reinterpret_cast<void*>(0x5678), UoDtorCb, 2, 1));
  EXPECT_EQ(oc, 0);
  if (oc == 0) {
    EXPECT_EQ(static_cast<int>(o.uo_release(oo, 1)), 0);
    EXPECT_EQ(static_cast<int>(o.uo_release(oo, 1)), 0);
  }
  EXPECT_EQ(pc, oc);
}

TEST(UserObject, ErrorPathsMatchOfficial) {
  if (!Ready()) SKIP_TEST("产物 / 改名副本 / 官方 runtime 未就绪");
  const Fns& p = Product();
  const Fns& o = Official();

  struct UoErrCase {
    const char* name;
    int kind;  // 0=create 变体 1=retain 2=release
    unsigned int refcount;
    unsigned int flags;
    cudaUserObject_t obj;
    unsigned int count;
    int expect;
  };
  // create 变体：out/refcount/flags/dtor/ptr 的各种非法组合（实测全 1，除合法 → 0）。
  const UoErrCase cases[] = {
      {"flags0", 0, 1, 0, nullptr, 0, kInvalidValue},
      {"refcount0", 0, 0, 1, nullptr, 0, kInvalidValue},
      {"nulldtor", 0, 1, 1, nullptr, 0, kInvalidValue},
      {"flags2", 0, 1, 2, nullptr, 0, kInvalidValue},
      {"flags99", 0, 1, 99, nullptr, 0, kInvalidValue},
      {"out_null", 0, 1, 1, nullptr, 0, kInvalidValue},  // out=NULL 特殊处理见下
      {"both_invalid", 0, 0, 99, nullptr, 0, kInvalidValue},
      {"retain_null", 1, 0, 0, nullptr, 1, kInvalidValue},
      {"release_null", 2, 0, 0, nullptr, 1, kInvalidValue},
      // retain/release 的 count=0 / 溢出 / 超释放需要合法句柄 → 在下面的专门块里测。
  };
  for (const UoErrCase& ec : cases) {
    int pc = -12345;
    int oc = -12345;
    switch (ec.kind) {
      case 0: {
        // out_null：out 传 NULL；其它：out 有效但参数非法。
        cudaUserObject_t po = nullptr;
        cudaUserObject_t oo = nullptr;
        cudaHostFn_t dtor = (ec.name == std::string("nulldtor")) ? nullptr : UoDtorCb;
        pc = static_cast<int>(p.uo_create(ec.name == std::string("out_null") ? nullptr : &po,
                                          reinterpret_cast<void*>(0x1), dtor, ec.refcount,
                                          ec.flags));
        oc = static_cast<int>(o.uo_create(ec.name == std::string("out_null") ? nullptr : &oo,
                                          reinterpret_cast<void*>(0x1), dtor, ec.refcount,
                                          ec.flags));
        if (pc == 0 && po != nullptr) p.uo_release(po, ec.refcount);
        if (oc == 0 && oo != nullptr) o.uo_release(oo, ec.refcount);
        break;
      }
      case 1:
        pc = static_cast<int>(p.uo_retain(nullptr, ec.count));
        oc = static_cast<int>(o.uo_retain(nullptr, ec.count));
        break;
      case 2:
        pc = static_cast<int>(p.uo_release(nullptr, ec.count));
        oc = static_cast<int>(o.uo_release(nullptr, ec.count));
        break;
      default:
        break;
    }
    EXPECT_EQ(pc, oc);
    EXPECT_EQ(pc, ec.expect);
    (void)ec.name;
  }

  // retain/release 的 count=0 与超释放（需要合法句柄）。
  {
    cudaUserObject_t po = nullptr;
    cudaUserObject_t oo = nullptr;
    ASSERT_EQ(static_cast<int>(p.uo_create(&po, reinterpret_cast<void*>(0x1), UoDtorCb, 1, 1)), 0);
    ASSERT_EQ(static_cast<int>(o.uo_create(&oo, reinterpret_cast<void*>(0x2), UoDtorCb, 1, 1)), 0);
    EXPECT_EQ(static_cast<int>(p.uo_retain(po, 0)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(o.uo_retain(oo, 0)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(p.uo_release(po, 0)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(o.uo_release(oo, 0)), kInvalidValue);
    // 超释放：实测两侧都回 0 且不崩（refcount 饱和，驱动裁决）。
    EXPECT_EQ(static_cast<int>(p.uo_release(po, 2)), 0);
    EXPECT_EQ(static_cast<int>(o.uo_release(oo, 2)), 0);
    // retain 溢出：实测两侧都回 1。
    EXPECT_EQ(static_cast<int>(p.uo_retain(po, 0xFFFFFFFFu)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(o.uo_retain(oo, 0xFFFFFFFFu)), kInvalidValue);
  }
  // nullptr ptr：两侧都收（实测 flags=1 时）。
  {
    cudaUserObject_t po = nullptr;
    cudaUserObject_t oo = nullptr;
    int pc = static_cast<int>(
        p.uo_create(&po, nullptr, UoDtorCb, 1, 1));
    int oc = static_cast<int>(
        o.uo_create(&oo, nullptr, UoDtorCb, 1, 1));
    EXPECT_EQ(pc, oc);
    EXPECT_EQ(pc, 0);
    if (pc == 0) p.uo_release(po, 1);
    if (oc == 0) o.uo_release(oo, 1);
  }
}

TEST(UserObject, HandleInteropWithOfficial) {
  if (!Ready()) SKIP_TEST("产物 / 改名副本 / 官方 runtime 未就绪");
  const Fns& p = Product();
  const Fns& o = Official();

  // 产品建 → 官方 retain/release（句柄是同一指针类型，实测互通）。
  cudaUserObject_t po = nullptr;
  ASSERT_EQ(static_cast<int>(p.uo_create(&po, reinterpret_cast<void*>(0x1), UoDtorCb, 1, 1)), 0);
  EXPECT_EQ(static_cast<int>(o.uo_retain(po, 1)), 0);
  EXPECT_EQ(static_cast<int>(o.uo_release(po, 2)), 0);

  // 官方建 → 产品 retain/release。
  cudaUserObject_t oo = nullptr;
  ASSERT_EQ(static_cast<int>(o.uo_create(&oo, reinterpret_cast<void*>(0x2), UoDtorCb, 1, 1)), 0);
  EXPECT_EQ(static_cast<int>(p.uo_retain(oo, 1)), 0);
  EXPECT_EQ(static_cast<int>(p.uo_release(oo, 2)), 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例：profiler
// ════════════════════════════════════════════════════════════════════════════

TEST(Profiler, StartStopMatchOfficial) {
  if (!Ready()) SKIP_TEST("产物 / 改名副本 / 官方 runtime 未就绪");
  const Fns& p = Product();
  const Fns& o = Official();

  // 基本：两侧都回 0（实测）。
  EXPECT_EQ(static_cast<int>(p.profiler_start()), 0);
  EXPECT_EQ(static_cast<int>(o.profiler_start()), 0);
  EXPECT_EQ(static_cast<int>(p.profiler_stop()), 0);
  EXPECT_EQ(static_cast<int>(o.profiler_stop()), 0);

  // 重复 start/stop：两侧都回 0（实测 order case）。
  EXPECT_EQ(static_cast<int>(p.profiler_start()), 0);
  EXPECT_EQ(static_cast<int>(p.profiler_start()), 0);
  EXPECT_EQ(static_cast<int>(p.profiler_stop()), 0);
  EXPECT_EQ(static_cast<int>(p.profiler_stop()), 0);
  EXPECT_EQ(static_cast<int>(o.profiler_start()), 0);
  EXPECT_EQ(static_cast<int>(o.profiler_stop()), 0);
}

}  // namespace
