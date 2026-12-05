// OpenCuda · 单元测试 · libcudart「device 零散能力」这一批（SA-0047 · 阶段 2 批次 E3m）
//
// 任务：T-m7-device-props-misc-and-symbol-lookup · SA-0047
//
// ── 这一批在验证什么 ─────────────────────────────────────────────────────────
//
// 11 个符号从 W（自动弱桩）变成 T：**9 个自研（驱动直通）+ 2 个显式转发**。
// 核心验收是**与官方逐码 / 逐值一致**（任务书 §七.3 / §七.4 / §七.6），
// 外加「校验顺序」—— 本项目已因校验顺序错过 4 次，所以**每个符号都测了
// 「两个参数同时非法」**。
//
// ── 验证策略：「同一进程、两侧各调一次、逐码逐值比对」 ───────────────────────
//
//   * 从**产物**（我们那份）dlsym 取符号；
//   * 从**改名副本**（官方那份）dlsym 取同名符号；
//   * 在**同一个进程**里对**同一台设备（0）**各调一次 → 比返回码 + 比出参。
//
// ⚠ **不进本文件的路径**（AGENTS.md §9.2.1 第 3/4 条）：
//   * `cudaDeviceRegisterAsyncNotification(..., callback=NULL)` → **官方段错误**
//     （实测 EXIT=139；驱动同样段错误）→ 不测；
//   * 注销一个**已注销过**的句柄 → 官方段错误 → 不测；
//   * 伪造的 `cudaAsyncCallbackHandle_t` → 不测（只用「注册得到的真句柄」）。
//
// ⚠ **会改进程状态的用例必须自清理**（§9.2.1 第 2 条）：注册过的回调一律注销。
//
// ⚠ 前置不满足（改名副本 / 产物缺失）→ SKIP（不判 FAIL，AGENTS.md §1.9）。
// ⚠ GPU 单测串行：跑测试前 flock /tmp/opencuda-gpu.lock（任务书 §十）。
// ⚠ 注释风格：只用 // 行注释（与 tests/ 下其它文件一致）。
// ⚠ 测试框架的 EXPECT_*/ASSERT_* **不支持 `<<` 流式附加消息** → 本文件不写。

#include <cuda.h>
#include <cuda_runtime_api.h>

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
using opencuda::cudart_test::OpenOfficialCopy;
using opencuda::cudart_test::OpenProduct;
using opencuda::cudart_test::OwnerPathOf;
using opencuda::cudart_test::ProductPath;
using opencuda::cudart_test::ProductSymbol;

// 这 11 个符号的函数指针类型（**显式**写，不用 decltype）。
using GetTexFn = cudaError_t (*)(size_t*, const struct cudaChannelFormatDesc*, int);
using GetGraphMemFn = cudaError_t (*)(int, enum cudaGraphMemAttributeType, void*);
using SetGraphMemFn = cudaError_t (*)(int, enum cudaGraphMemAttributeType, void*);
using TrimFn = cudaError_t (*)(int);
using AtomicCapFn =
    cudaError_t (*)(unsigned int*, const enum cudaAtomicOperation*, unsigned int, int);
using NvSciFn = cudaError_t (*)(void*, int, int);
using FlushFn = cudaError_t (*)(enum cudaFlushGPUDirectRDMAWritesTarget,
                                enum cudaFlushGPUDirectRDMAWritesScope);
using RegAsyncFn = cudaError_t (*)(int, cudaAsyncCallback, void*, cudaAsyncCallbackHandle_t*);
using UnregAsyncFn = cudaError_t (*)(int, cudaAsyncCallbackHandle_t);
using GetSymAddrFn = cudaError_t (*)(void**, const void*);
using GetSymSizeFn = cudaError_t (*)(size_t*, const void*);

// 产物级绑定检查用的 11 个名字。
const char* const kElevenSymbols[] = {
    "cudaDeviceGetTexture1DLinearMaxWidth",
    "cudaDeviceGetGraphMemAttribute",
    "cudaDeviceSetGraphMemAttribute",
    "cudaDeviceGraphMemTrim",
    "cudaDeviceGetHostAtomicCapabilities",
    "cudaDeviceGetNvSciSyncAttributes",
    "cudaDeviceFlushGPUDirectRDMAWrites",
    "cudaDeviceRegisterAsyncNotification",
    "cudaDeviceUnregisterAsyncNotification",
    "cudaGetSymbolAddress",
    "cudaGetSymbolSize",
};

// 官方实测常量（2026-12-05 · CUDA 13.0 · RTX 4070 Laptop · 单卡 · WSL2）。
constexpr int kSuccess = 0;                 // cudaSuccess
constexpr int kInvalidValue = 1;            // cudaErrorInvalidValue
constexpr int kInvalidSymbol = 13;          // cudaErrorInvalidSymbol
constexpr int kInvalidChannelDescriptor = 20;  // cudaErrorInvalidChannelDescriptor
constexpr int kInvalidResourceHandle = 400;    // cudaErrorInvalidResourceHandle
constexpr int kInvalidDevice = 101;         // cudaErrorInvalidDevice
constexpr int kNotSupported = 801;          // cudaErrorNotSupported

// 观测钩子（extern "C"，被版本脚本导出 → dlsym 取得到）。
uint64_t LocalCount() {
  using Fn = uint64_t (*)();
  Fn fn = ProductSymbol<Fn>("opencuda_cudart_device_props_misc_local_count");
  return fn == nullptr ? 0 : fn();
}

// 前置检查：两侧都在。
bool Ready() {
  return OpenOfficialCopy() != nullptr && OpenProduct() != nullptr;
}

static void NoopCallback(cudaAsyncNotificationInfo_t*, void*, cudaAsyncCallbackHandle_t) {}

// ════════════════════════════════════════════════════════════════════════════
// 1. 符号面：11 个都是强定义（T），且**来自产物**（不是改名副本）
// ════════════════════════════════════════════════════════════════════════════
TEST(DevicePropsMisc, AllElevenAreStrongAndOwnedByProduct) {
  if (!Ready()) SKIP_TEST("改名副本或产物缺失");
  const std::string product = ProductPath();
  for (const char* name : kElevenSymbols) {
    void* ours = ProductSymbol<void*>(name);
    void* official = OfficialSymbol<void*>(name);
    ASSERT_TRUE(ours != nullptr);
    // 两侧都取得到，且**来自不同文件**（产物 vs 改名副本）→ 证明我们真的覆盖了
    // 那个弱桩，而不是又解析回官方。
    ASSERT_TRUE(official != nullptr);
    EXPECT_STR_NE(OwnerPathOf(ours), OwnerPathOf(official));
    // 绑定必须是**强定义**（kGlobal = T），不是弱桩（kWeak = W）。
    const opencuda::cublas_test::DynamicSymbolInfo info =
        opencuda::cublas_test::QueryDynamicSymbol(product, name);
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.binding == opencuda::cublas_test::SymbolBinding::kGlobal);
  }
}

// 驱动 API 必须全部 dlsym（ADR-002）：产物的 .dynsym 里不能出现 cu* 的 UND。
TEST(DevicePropsMisc, ProductHasNoLinkTimeDriverDependency) {
  const std::string product = ProductPath();
  if (product.empty()) SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  const char* const driver_symbols[] = {
      "cuDeviceGetTexture1DLinearMaxWidth", "cuDeviceGetGraphMemAttribute",
      "cuDeviceSetGraphMemAttribute", "cuDeviceGraphMemTrim",
      "cuDeviceGetHostAtomicCapabilities", "cuDeviceGetNvSciSyncAttributes",
      "cuFlushGPUDirectRDMAWrites", "cuDeviceRegisterAsyncNotification",
      "cuDeviceUnregisterAsyncNotification",
  };
  for (const char* symbol : driver_symbols) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        opencuda::cublas_test::QueryDynamicSymbol(product, symbol);
    EXPECT_FALSE(info.defined);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 2. cudaDeviceGetTexture1DLinearMaxWidth：数值一致 + 错误路径
// ════════════════════════════════════════════════════════════════════════════
TEST(DevicePropsMisc, Texture1DLinearMaxWidth_MatchesOfficialValues) {
  if (!Ready()) SKIP_TEST("改名副本或产物缺失");
  GetTexFn ours = ProductSymbol<GetTexFn>("cudaDeviceGetTexture1DLinearMaxWidth");
  GetTexFn off = OfficialSymbol<GetTexFn>("cudaDeviceGetTexture1DLinearMaxWidth");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(off != nullptr);

  // 官方实测**成功**的组合（kind ∈ {Signed,Unsigned,Float} × 位数 × 前缀通道）。
  // 注意 **3 通道不在其中**（官方回 20）—— 见下一个用例。
  struct Case {
    int x, y, z, w;
    int kind;
    const char* name;
  };
  const Case cs[] = {
      {8, 0, 0, 0, 0, "S8x1"},    {8, 8, 0, 0, 0, "S8x2"},    {8, 8, 8, 8, 0, "S8x4"},
      {16, 0, 0, 0, 0, "S16x1"},  {16, 16, 0, 0, 0, "S16x2"}, {16, 16, 16, 16, 0, "S16x4"},
      {32, 0, 0, 0, 0, "S32x1"},  {32, 32, 0, 0, 0, "S32x2"}, {32, 32, 32, 32, 0, "S32x4"},
      {8, 0, 0, 0, 1, "U8x1"},    {8, 8, 0, 0, 1, "U8x2"},    {8, 8, 8, 8, 1, "U8x4"},
      {16, 0, 0, 0, 1, "U16x1"},  {32, 0, 0, 0, 1, "U32x1"},  {16, 0, 0, 0, 2, "F16x1"},
      {16, 16, 0, 0, 2, "F16x2"}, {16, 16, 16, 16, 2, "F16x4"},
      {32, 0, 0, 0, 2, "F32x1"},  {32, 32, 0, 0, 2, "F32x2"}, {32, 32, 32, 32, 2, "F32x4"},
  };
  for (const Case& c : cs) {
    const struct cudaChannelFormatDesc d = {c.x, c.y, c.z, c.w,
                                            (enum cudaChannelFormatKind)c.kind};
    size_t w_ours = 0xAAAA, w_off = 0xAAAA;
    const int r_ours = (int)ours(&w_ours, &d, 0);
    const int r_off = (int)off(&w_off, &d, 0);
    EXPECT_EQ(r_ours, r_off);
    // 成功时**宽度也要相等**（任务书 §七.3「数值一致」）。
    if (r_ours == kSuccess) EXPECT_EQ(w_ours, w_off);
  }
}

TEST(DevicePropsMisc, Texture1DLinearMaxWidth_ErrorPathsMatchOfficial) {
  if (!Ready()) SKIP_TEST("改名副本或产物缺失");
  GetTexFn ours = ProductSymbol<GetTexFn>("cudaDeviceGetTexture1DLinearMaxWidth");
  GetTexFn off = OfficialSymbol<GetTexFn>("cudaDeviceGetTexture1DLinearMaxWidth");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(off != nullptr);

  const struct cudaChannelFormatDesc kGood = {8, 0, 0, 0, cudaChannelFormatKindSigned};
  const struct cudaChannelFormatDesc kZero = {0, 0, 0, 0, cudaChannelFormatKindUnsigned};
  const struct cudaChannelFormatDesc kBadKind = {8, 0, 0, 0, (enum cudaChannelFormatKind)99};
  const struct cudaChannelFormatDesc kNeg = {-8, 0, 0, 0, cudaChannelFormatKindSigned};
  const struct cudaChannelFormatDesc kThree = {8, 8, 8, 0, cudaChannelFormatKindUnsigned};
  const struct cudaChannelFormatDesc kGap = {8, 0, 0, 8, cudaChannelFormatKindUnsigned};
  const struct cudaChannelFormatDesc kMixed = {8, 16, 0, 0, cudaChannelFormatKindUnsigned};
  const struct cudaChannelFormatDesc kFloat8 = {8, 0, 0, 0, cudaChannelFormatKindFloat};
  const struct cudaChannelFormatDesc kYOnly = {0, 8, 0, 0, cudaChannelFormatKindUnsigned};

  struct Case {
    const char* name;
    const struct cudaChannelFormatDesc* d;
    int dev;
    int expect;
  };
  const Case cs[] = {
      // desc NULL（**先于** device）
      {"desc-null", nullptr, 0, kInvalidValue},
      {"desc-null+dev99", nullptr, 99, kInvalidValue},
      {"desc-null+dev-1", nullptr, -1, kInvalidValue},
      // desc 非法（**先于** device）→ 20
      {"zerodesc", &kZero, 0, kInvalidChannelDescriptor},
      {"badkind", &kBadKind, 0, kInvalidChannelDescriptor},
      {"negbits", &kNeg, 0, kInvalidChannelDescriptor},
      {"3channels", &kThree, 0, kInvalidChannelDescriptor},
      {"gap", &kGap, 0, kInvalidChannelDescriptor},
      {"mixedbits", &kMixed, 0, kInvalidChannelDescriptor},
      {"float8", &kFloat8, 0, kInvalidChannelDescriptor},
      {"yononly", &kYOnly, 0, kInvalidChannelDescriptor},
      // desc 非法 + device 非法 → 仍是 20（desc 先判）
      {"baddesc+dev99", &kThree, 99, kInvalidChannelDescriptor},
      // device 非法
      {"dev-1", &kGood, -1, kInvalidDevice},
      {"dev99", &kGood, 99, kInvalidDevice},
  };
  for (const Case& c : cs) {
    size_t scratch_ours = 0xAAAA, scratch_off = 0xAAAA;
    scratch_ours = 0xAAAA;
    scratch_off = 0xAAAA;
    const int r_ours = (int)ours(&scratch_ours, c.d, c.dev);
    const int r_off = (int)off(&scratch_off, c.d, c.dev);
    EXPECT_EQ(r_ours, r_off);
    EXPECT_EQ(r_ours, c.expect);
    // 失败时**不写**出参（官方实测：预填 0xAAAA 调用后仍是 0xAAAA）。
    if (r_ours != kSuccess) EXPECT_EQ(scratch_ours, size_t(0xAAAA));
  }
  // 出参 NULL（**先于** desc 与 device；失败时不写出参）。
  size_t keep = 0xAAAA;
  EXPECT_EQ((int)ours(nullptr, &kGood, 0), (int)off(nullptr, &kGood, 0));
  EXPECT_EQ((int)ours(nullptr, &kGood, 0), kInvalidValue);
  EXPECT_EQ(keep, size_t(0xAAAA));
  // 两个都 NULL。
  EXPECT_EQ((int)ours(nullptr, nullptr, 0), (int)off(nullptr, nullptr, 0));
  EXPECT_EQ((int)ours(nullptr, nullptr, 0), kInvalidValue);
}

// ════════════════════════════════════════════════════════════════════════════
// 2b. kind ≥ 4 的「规范化 / 块压缩」映射表 —— **PM 决策 (b)：按实测复制**
//
// 完整扫描（kind 0..40 × bits 0..64 × 16 种通道掩码）实测：kind 4..30 的每个
// kind **恰好只接受一格**，且与 kind 名字对得上；kind=3 与 kind≥31 一格都不接受。
// 这里逐格断言：
//   * 表里那一格 → 我们回 0，且**宽度与官方相同**；
//   * 同 kind 的**其它**格 → 我们回 20，且与官方相同。
// ⚠ kind=4 是 NV12（3 通道，YUV 平面）、kind 17..30 是块压缩（BC1..BC7SRGB）
//   —— 通道数由格式决定，不是「一律 1/2/4」。
// ════════════════════════════════════════════════════════════════════════════
TEST(DevicePropsMisc, NormalizedAndBlockCompressedKinds_MatchOfficial) {
  if (!Ready()) SKIP_TEST("改名副本或产物缺失");
  GetTexFn ours = ProductSymbol<GetTexFn>("cudaDeviceGetTexture1DLinearMaxWidth");
  GetTexFn off = OfficialSymbol<GetTexFn>("cudaDeviceGetTexture1DLinearMaxWidth");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(off != nullptr);

  // {kind, bits, 非零通道掩码(bit0=x..bit3=w)} —— 抄自 kNormalizedKindCells。
  const struct {
    int kind;
    int bits;
    unsigned mask;
  } kCells[] = {
      {4, 8, 0x07},   // NV12                      → 3 通道
      {5, 8, 0x01},   {6, 8, 0x03},  {7, 8, 0x0f},
      {8, 16, 0x01},  {9, 16, 0x03}, {10, 16, 0x0f},
      {11, 8, 0x01},  {12, 8, 0x03}, {13, 8, 0x0f},
      {14, 16, 0x01}, {15, 16, 0x03}, {16, 16, 0x0f},
      {17, 8, 0x0f},  {18, 8, 0x0f},  {19, 8, 0x0f},  {20, 8, 0x0f},
      {21, 8, 0x0f},  {22, 8, 0x0f},                // BC1..BC3SRGB → 4 通道
      {23, 8, 0x01},  {24, 8, 0x01},                // BC4/BC4SNORM  → 1 通道
      {25, 8, 0x03},  {26, 8, 0x03},                // BC5/BC5SNORM  → 2 通道
      {27, 16, 0x07}, {28, 16, 0x07},               // BC6H          → 3 通道
      {29, 8, 0x0f},  {30, 8, 0x0f},                // BC7/BC7SRGB   → 4 通道
  };
  const int kNumCells = static_cast<int>(sizeof(kCells) / sizeof(kCells[0]));
  EXPECT_EQ(kNumCells, 27);

  for (int i = 0; i < kNumCells; ++i) {
    const int bits = kCells[i].bits;
    const struct cudaChannelFormatDesc d = {
        (kCells[i].mask & 1u) ? bits : 0, (kCells[i].mask & 2u) ? bits : 0,
        (kCells[i].mask & 4u) ? bits : 0, (kCells[i].mask & 8u) ? bits : 0,
        (enum cudaChannelFormatKind)kCells[i].kind};
    size_t w_ours = 0xAAAA, w_off = 0xAAAA;
    const int r_ours = (int)ours(&w_ours, &d, 0);
    const int r_off = (int)off(&w_off, &d, 0);
    // ① 返回码一致，且**必须是成功**（这一格官方接受）。
    EXPECT_EQ(r_ours, r_off);
    EXPECT_EQ(r_ours, kSuccess);
    // ② 宽度也要一致（不只是「接受/拒绝」，宽度也得对）。
    EXPECT_EQ(w_ours, w_off);
  }

  // ③ 同一 kind 的**邻近**格必须被拒（20），且与官方一致 ——
  //    证明我们照抄的是「唯一一格」而不是「一类」。
  const struct {
    int kind;
    int bits;
    unsigned mask;
  } kNearMiss[] = {
      {4, 8, 0x01}, {4, 8, 0x03},  {4, 8, 0x0f},   // NV12 只接受 0x07
      {4, 16, 0x07}, {4, 32, 0x07},                // NV12 只接受 8 位
      {5, 8, 0x03}, {5, 8, 0x0f},                  // UNorm8X1 只接受 0x01
      {7, 8, 0x01}, {7, 8, 0x03},                  // UNorm8X4 只接受 0x0f
      {8, 8, 0x01}, {8, 32, 0x01},                 // UNorm16X1 只接受 16 位 0x01
      {17, 16, 0x0f}, {17, 8, 0x07},               // BC1 只接受 8 位 0x0f
      {23, 8, 0x0f}, {23, 16, 0x01},               // BC4 只接受 8 位 0x01
      {27, 8, 0x07}, {27, 16, 0x0f},               // BC6H 只接受 16 位 0x07
      {3, 8, 0x0f}, {3, 16, 0x01},                 // kind3（None）一格都不接受
      {31, 8, 0x0f}, {31, 16, 0x0f}, {31, 32, 0x0f},  // kind31 一格都不接受
      {32, 8, 0x0f}, {40, 8, 0x0f}, {99, 8, 0x0f},    // 越界 kind
  };
  for (const auto& c : kNearMiss) {
    const struct cudaChannelFormatDesc d = {
        (c.mask & 1u) ? c.bits : 0, (c.mask & 2u) ? c.bits : 0,
        (c.mask & 4u) ? c.bits : 0, (c.mask & 8u) ? c.bits : 0,
        (enum cudaChannelFormatKind)c.kind};
    size_t scratch_ours = 0xAAAA, scratch_off = 0xAAAA;
    const int r_ours = (int)ours(&scratch_ours, &d, 0);
    const int r_off = (int)off(&scratch_off, &d, 0);
    EXPECT_EQ(r_ours, r_off);
    EXPECT_EQ(r_ours, kInvalidChannelDescriptor);
  }

  // ④ 非均匀位数（各通道位数不等）对 kind ≥ 4 也必须是 20。
  const struct cudaChannelFormatDesc kMixed = {8, 16, 0, 0,
                                               (enum cudaChannelFormatKind)4};
  size_t m_ours = 0xAAAA, m_off = 0xAAAA;
  EXPECT_EQ((int)ours(&m_ours, &kMixed, 0), (int)off(&m_off, &kMixed, 0));
  EXPECT_EQ((int)ours(&m_ours, &kMixed, 0), kInvalidChannelDescriptor);
}

// ════════════════════════════════════════════════════════════════════════════
// 3. cudaDeviceGet / SetGraphMemAttribute + cudaDeviceGraphMemTrim
// ════════════════════════════════════════════════════════════════════════════
TEST(DevicePropsMisc, GraphMemAttribute_GetMatchesOfficial) {
  if (!Ready()) SKIP_TEST("改名副本或产物缺失");
  GetGraphMemFn ours = ProductSymbol<GetGraphMemFn>("cudaDeviceGetGraphMemAttribute");
  GetGraphMemFn off = OfficialSymbol<GetGraphMemFn>("cudaDeviceGetGraphMemAttribute");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(off != nullptr);

  // attr 0..3：读回值逐个相等（任务书 §七.3「图显存属性读回」）。
  for (int a = 0; a < 4; ++a) {
    unsigned long long v_ours = 0xAAAA, v_off = 0xAAAA;
    const int r_ours = (int)ours(0, (enum cudaGraphMemAttributeType)a, &v_ours);
    const int r_off = (int)off(0, (enum cudaGraphMemAttributeType)a, &v_off);
    EXPECT_EQ(r_ours, r_off);
    EXPECT_EQ(r_ours, kSuccess);
    EXPECT_EQ(v_ours, v_off);
  }
  // 错误路径。
  unsigned long long v = 0xAAAA;
  EXPECT_EQ((int)ours(0, cudaGraphMemAttrUsedMemCurrent, nullptr),
            (int)off(0, cudaGraphMemAttrUsedMemCurrent, nullptr));
  EXPECT_EQ((int)ours(0, cudaGraphMemAttrUsedMemCurrent, nullptr), kInvalidValue);
  EXPECT_EQ((int)ours(0, (enum cudaGraphMemAttributeType)4, &v),
            (int)off(0, (enum cudaGraphMemAttributeType)4, &v));
  EXPECT_EQ((int)ours(0, (enum cudaGraphMemAttributeType)99, &v),
            (int)off(0, (enum cudaGraphMemAttributeType)99, &v));
  EXPECT_EQ((int)ours(0, (enum cudaGraphMemAttributeType)99, &v), kInvalidValue);
  EXPECT_EQ((int)ours(99, cudaGraphMemAttrUsedMemCurrent, &v),
            (int)off(99, cudaGraphMemAttrUsedMemCurrent, &v));
  EXPECT_EQ((int)ours(99, cudaGraphMemAttrUsedMemCurrent, &v), kInvalidDevice);
  EXPECT_EQ((int)ours(-1, cudaGraphMemAttrUsedMemCurrent, &v),
            (int)off(-1, cudaGraphMemAttrUsedMemCurrent, &v));
  // **两个参数同时非法**：device 先判（实测 101，不是 1）。
  EXPECT_EQ((int)ours(99, (enum cudaGraphMemAttributeType)99, nullptr),
            (int)off(99, (enum cudaGraphMemAttributeType)99, nullptr));
  EXPECT_EQ((int)ours(99, (enum cudaGraphMemAttributeType)99, nullptr), kInvalidDevice);
}

TEST(DevicePropsMisc, GraphMemAttribute_SetWriteReadBackAndReset) {
  if (!Ready()) SKIP_TEST("改名副本或产物缺失");
  SetGraphMemFn s_ours = ProductSymbol<SetGraphMemFn>("cudaDeviceSetGraphMemAttribute");
  SetGraphMemFn s_off = OfficialSymbol<SetGraphMemFn>("cudaDeviceSetGraphMemAttribute");
  GetGraphMemFn g_ours = ProductSymbol<GetGraphMemFn>("cudaDeviceGetGraphMemAttribute");
  GetGraphMemFn g_off = OfficialSymbol<GetGraphMemFn>("cudaDeviceGetGraphMemAttribute");
  ASSERT_TRUE(s_ours != nullptr);
  ASSERT_TRUE(s_off != nullptr);
  ASSERT_TRUE(g_ours != nullptr);
  ASSERT_TRUE(g_off != nullptr);

  // 官方实测：设 4096 → 4 个 attr **全部 1**；设 0 → attr 0/2（CURRENT，只读）
  // 回 1、attr 1/3（HIGH 水位）回 **0**。这条规则由驱动执行 → 两侧必须一致。
  for (int a = 0; a < 4; ++a) {
    unsigned long long v = 4096;
    EXPECT_EQ((int)s_ours(0, (enum cudaGraphMemAttributeType)a, &v),
              (int)s_off(0, (enum cudaGraphMemAttributeType)a, &v));
  }
  for (int a = 0; a < 4; ++a) {
    unsigned long long v = 0;
    const int r_ours = (int)s_ours(0, (enum cudaGraphMemAttributeType)a, &v);
    const int r_off = (int)s_off(0, (enum cudaGraphMemAttributeType)a, &v);
    EXPECT_EQ(r_ours, r_off);
    // HIGH 水位（1/3）可以清零；CURRENT（0/2）只读。
    const int expect = (a == 1 || a == 3) ? kSuccess : kInvalidValue;
    EXPECT_EQ(r_ours, expect);
  }
  // 写-读回：设完之后 Get 读回，两侧必须相等（任务书 §七.4）。
  for (int a = 0; a < 4; ++a) {
    unsigned long long v_ours = 0xAAAA, v_off = 0xAAAA;
    (void)s_ours(0, (enum cudaGraphMemAttributeType)a, &v_ours);
    (void)s_off(0, (enum cudaGraphMemAttributeType)a, &v_off);
    EXPECT_EQ((int)g_ours(0, (enum cudaGraphMemAttributeType)a, &v_ours),
              (int)g_off(0, (enum cudaGraphMemAttributeType)a, &v_off));
    EXPECT_EQ(v_ours, v_off);
  }
  // **复位**：把能设的设回 0（自清理，§9.2.1 第 2 条）。
  for (int a = 0; a < 4; ++a) {
    unsigned long long v = 0;
    (void)s_ours(0, (enum cudaGraphMemAttributeType)a, &v);
  }
  // 错误路径。
  unsigned long long v = 1;
  EXPECT_EQ((int)s_ours(0, (enum cudaGraphMemAttributeType)99, &v),
            (int)s_off(0, (enum cudaGraphMemAttributeType)99, &v));
  EXPECT_EQ((int)s_ours(0, cudaGraphMemAttrUsedMemCurrent, nullptr),
            (int)s_off(0, cudaGraphMemAttrUsedMemCurrent, nullptr));
  EXPECT_EQ((int)s_ours(99, cudaGraphMemAttrUsedMemCurrent, &v),
            (int)s_off(99, cudaGraphMemAttrUsedMemCurrent, &v));
  EXPECT_EQ((int)s_ours(99, cudaGraphMemAttrUsedMemCurrent, &v), kInvalidDevice);
  // **两个参数同时非法**：device 先判。
  EXPECT_EQ((int)s_ours(99, (enum cudaGraphMemAttributeType)99, nullptr),
            (int)s_off(99, (enum cudaGraphMemAttributeType)99, nullptr));
  EXPECT_EQ((int)s_ours(99, (enum cudaGraphMemAttributeType)99, nullptr), kInvalidDevice);
}

TEST(DevicePropsMisc, GraphMemTrim_MatchesOfficial) {
  if (!Ready()) SKIP_TEST("改名副本或产物缺失");
  TrimFn t_ours = ProductSymbol<TrimFn>("cudaDeviceGraphMemTrim");
  TrimFn t_off = OfficialSymbol<TrimFn>("cudaDeviceGraphMemTrim");
  ASSERT_TRUE(t_ours != nullptr);
  ASSERT_TRUE(t_off != nullptr);

  EXPECT_EQ((int)t_ours(0), (int)t_off(0));
  EXPECT_EQ((int)t_ours(0), kSuccess);
  EXPECT_EQ((int)t_ours(99), (int)t_off(99));
  EXPECT_EQ((int)t_ours(99), kInvalidDevice);
  EXPECT_EQ((int)t_ours(-1), (int)t_off(-1));
  EXPECT_EQ((int)t_ours(-1), kInvalidDevice);
  EXPECT_EQ((int)t_ours(-2147483647 - 1), (int)t_off(-2147483647 - 1));
}

// ════════════════════════════════════════════════════════════════════════════
// 4. cudaDeviceGetHostAtomicCapabilities
// ════════════════════════════════════════════════════════════════════════════
TEST(DevicePropsMisc, HostAtomicCapabilities_BitmapAndErrorsMatchOfficial) {
  if (!Ready()) SKIP_TEST("改名副本或产物缺失");
  AtomicCapFn ours = ProductSymbol<AtomicCapFn>("cudaDeviceGetHostAtomicCapabilities");
  AtomicCapFn off = OfficialSymbol<AtomicCapFn>("cudaDeviceGetHostAtomicCapabilities");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(off != nullptr);

  // 13 个 op 的位图逐个相等（任务书 §七.3「原子能力位图」）。
  enum cudaAtomicOperation ops[13];
  for (int i = 0; i < 13; ++i) ops[i] = (enum cudaAtomicOperation)i;
  unsigned c_ours[13], c_off[13];
  for (int i = 0; i < 13; ++i) {
    c_ours[i] = 0xAAAA;
    c_off[i] = 0xAAAA;
  }
  const int r_ours = (int)ours(c_ours, ops, 13, 0);
  const int r_off = (int)off(c_off, ops, 13, 0);
  EXPECT_EQ(r_ours, r_off);
  EXPECT_EQ(r_ours, kSuccess);
  for (int i = 0; i < 13; ++i) EXPECT_EQ(c_ours[i], c_off[i]);

  // 逐个 op（count=1）也比一遍 —— 位图不是「全 0 碰巧相等」。
  for (int i = 0; i < 13; ++i) {
    unsigned a = 0xAAAA, b = 0xAAAA;
    EXPECT_EQ((int)ours(&a, &ops[i], 1, 0), (int)off(&b, &ops[i], 1, 0));
    EXPECT_EQ(a, b);
  }

  // 错误路径。
  EXPECT_EQ((int)ours(nullptr, nullptr, 0, 0), (int)off(nullptr, nullptr, 0, 0));
  EXPECT_EQ((int)ours(nullptr, nullptr, 0, 0), kInvalidValue);
  EXPECT_EQ((int)ours(nullptr, ops, 13, 0), (int)off(nullptr, ops, 13, 0));
  EXPECT_EQ((int)ours(c_ours, nullptr, 13, 0), (int)off(c_ours, nullptr, 13, 0));
  EXPECT_EQ((int)ours(c_ours, ops, 0, 0), (int)off(c_ours, ops, 0, 0));
  EXPECT_EQ((int)ours(c_ours, ops, 0, 0), kInvalidValue);
  // ⚠ count=14：官方回 1 而**驱动回 0** → 我们必须自己挡（实现里的 count 上限）。
  enum cudaAtomicOperation ops14[14];
  for (int i = 0; i < 14; ++i) ops14[i] = (enum cudaAtomicOperation)i;
  unsigned c14[14];
  EXPECT_EQ((int)ours(c14, ops14, 14, 0), (int)off(c14, ops14, 14, 0));
  EXPECT_EQ((int)ours(c14, ops14, 14, 0), kInvalidValue);
  // 非法 op 枚举。
  enum cudaAtomicOperation bad[1] = {(enum cudaAtomicOperation)99};
  unsigned bc = 0xAAAA;
  EXPECT_EQ((int)ours(&bc, bad, 1, 0), (int)off(&bc, bad, 1, 0));
  EXPECT_EQ((int)ours(&bc, bad, 1, 0), kInvalidValue);
  // device 非法。
  EXPECT_EQ((int)ours(c_ours, ops, 1, 99), (int)off(c_ours, ops, 1, 99));
  EXPECT_EQ((int)ours(c_ours, ops, 1, 99), kInvalidDevice);
  EXPECT_EQ((int)ours(c_ours, ops, 1, -1), (int)off(c_ours, ops, 1, -1));
  // **两个参数同时非法**：指针/count 先判（实测 1，不是 101）。
  EXPECT_EQ((int)ours(nullptr, nullptr, 13, 99), (int)off(nullptr, nullptr, 13, 99));
  EXPECT_EQ((int)ours(nullptr, nullptr, 13, 99), kInvalidValue);
  EXPECT_EQ((int)ours(c_ours, ops, 0, 99), (int)off(c_ours, ops, 0, 99));
  EXPECT_EQ((int)ours(c_ours, ops, 0, 99), kInvalidValue);
}

// ════════════════════════════════════════════════════════════════════════════
// 5. cudaDeviceGetNvSciSyncAttributes（本机无 NvSci 栈）
// ════════════════════════════════════════════════════════════════════════════
TEST(DevicePropsMisc, NvSciSyncAttributes_MatchesOfficial) {
  if (!Ready()) SKIP_TEST("改名副本或产物缺失");
  NvSciFn ours = ProductSymbol<NvSciFn>("cudaDeviceGetNvSciSyncAttributes");
  NvSciFn off = OfficialSymbol<NvSciFn>("cudaDeviceGetNvSciSyncAttributes");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(off != nullptr);

  static unsigned char buf_ours[8192];
  static unsigned char buf_off[8192];
  const int flags[] = {0, 1, 2, 3, 4, 6, 99, -1};
  for (int f : flags) {
    std::memset(buf_ours, 0xAA, sizeof(buf_ours));
    std::memset(buf_off, 0xAA, sizeof(buf_off));
    const int r_ours = (int)ours(buf_ours, 0, f);
    const int r_off = (int)off(buf_off, 0, f);
    EXPECT_EQ(r_ours, r_off);
    // 失败时**不写**缓冲区（官方实测：头部保持 0xAA）。
    if (r_ours != kSuccess) {
      EXPECT_EQ(buf_ours[0], 0xAA);
      EXPECT_EQ(buf_ours[1], 0xAA);
    }
  }
  // attrList NULL（**先于** device 与 flags）。
  EXPECT_EQ((int)ours(nullptr, 0, 0), (int)off(nullptr, 0, 0));
  EXPECT_EQ((int)ours(nullptr, 0, 0), kInvalidResourceHandle);
  EXPECT_EQ((int)ours(nullptr, 99, 99), (int)off(nullptr, 99, 99));
  EXPECT_EQ((int)ours(nullptr, 99, 99), kInvalidResourceHandle);
  // device 非法（**先于** flags）。
  std::memset(buf_ours, 0xAA, sizeof(buf_ours));
  std::memset(buf_off, 0xAA, sizeof(buf_off));
  EXPECT_EQ((int)ours(buf_ours, 99, 0), (int)off(buf_off, 99, 0));
  EXPECT_EQ((int)ours(buf_ours, 99, 0), kInvalidDevice);
  std::memset(buf_ours, 0xAA, sizeof(buf_ours));
  std::memset(buf_off, 0xAA, sizeof(buf_off));
  EXPECT_EQ((int)ours(buf_ours, 99, 99), (int)off(buf_off, 99, 99));
  EXPECT_EQ((int)ours(buf_ours, 99, 99), kInvalidDevice);
  // 本机无 NvSci → 合法 flags 一律 801（NotSupported）。
  std::memset(buf_ours, 0xAA, sizeof(buf_ours));
  std::memset(buf_off, 0xAA, sizeof(buf_off));
  EXPECT_EQ((int)ours(buf_ours, 0, 1), (int)off(buf_off, 0, 1));
  EXPECT_EQ((int)ours(buf_ours, 0, 1), kNotSupported);
}

// ════════════════════════════════════════════════════════════════════════════
// 6. cudaDeviceFlushGPUDirectRDMAWrites（**驱动导出的是 cuFlushGPUDirectRDMAWrites**）
// ════════════════════════════════════════════════════════════════════════════
TEST(DevicePropsMisc, FlushGPUDirectRDMAWrites_MatchesOfficial) {
  if (!Ready()) SKIP_TEST("改名副本或产物缺失");
  FlushFn ours = ProductSymbol<FlushFn>("cudaDeviceFlushGPUDirectRDMAWrites");
  FlushFn off = OfficialSymbol<FlushFn>("cudaDeviceFlushGPUDirectRDMAWrites");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(off != nullptr);

  struct Case {
    int target;
    int scope;
    int expect;
    const char* name;
  };
  const Case cs[] = {
      {0, 100, kNotSupported, "current+owner"},
      {0, 200, kNotSupported, "current+all"},
      {0, 0, kInvalidValue, "scope0"},
      {0, 1, kInvalidValue, "scope1"},
      {0, 99, kInvalidValue, "scope99"},
      {0, 300, kInvalidValue, "scope300"},
      {99, 100, kInvalidValue, "target99"},
      {1, 1, kInvalidValue, "target1+scope1"},
      {-1, 100, kInvalidValue, "target-1"},
      {-1, 0, kInvalidValue, "target-1+scope0"},
  };
  for (const Case& c : cs) {
    const int r_ours = (int)ours((enum cudaFlushGPUDirectRDMAWritesTarget)c.target,
                                 (enum cudaFlushGPUDirectRDMAWritesScope)c.scope);
    const int r_off = (int)off((enum cudaFlushGPUDirectRDMAWritesTarget)c.target,
                               (enum cudaFlushGPUDirectRDMAWritesScope)c.scope);
    EXPECT_EQ(r_ours, r_off);
    EXPECT_EQ(r_ours, c.expect);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 7. cudaDeviceRegister / UnregisterAsyncNotification
//    ⚠ 出参 NULL 与「重复注销」会让官方段错误 → **不测**（文件头已说明）。
// ════════════════════════════════════════════════════════════════════════════
TEST(DevicePropsMisc, AsyncNotification_RegisterUnregisterMatchesOfficial) {
  if (!Ready()) SKIP_TEST("改名副本或产物缺失");
  RegAsyncFn r_ours = ProductSymbol<RegAsyncFn>("cudaDeviceRegisterAsyncNotification");
  RegAsyncFn r_off = OfficialSymbol<RegAsyncFn>("cudaDeviceRegisterAsyncNotification");
  UnregAsyncFn u_ours = ProductSymbol<UnregAsyncFn>("cudaDeviceUnregisterAsyncNotification");
  UnregAsyncFn u_off = OfficialSymbol<UnregAsyncFn>("cudaDeviceUnregisterAsyncNotification");
  ASSERT_TRUE(r_ours != nullptr);
  ASSERT_TRUE(r_off != nullptr);
  ASSERT_TRUE(u_ours != nullptr);
  ASSERT_TRUE(u_off != nullptr);

  // 正常路径：注册 → 拿到句柄 → 注销。两侧各自成对（自清理）。
  cudaAsyncCallbackHandle_t h_ours = nullptr;
  cudaAsyncCallbackHandle_t h_off = nullptr;
  const int rr_ours = (int)r_ours(0, &NoopCallback, nullptr, &h_ours);
  const int rr_off = (int)r_off(0, &NoopCallback, nullptr, &h_off);
  EXPECT_EQ(rr_ours, rr_off);
  EXPECT_EQ(rr_ours, kSuccess);
  EXPECT_TRUE(h_ours != nullptr);
  EXPECT_TRUE(h_off != nullptr);
  if (rr_ours == kSuccess && h_ours != nullptr) {
    // ⚠ **只能注销一次**：对同一个句柄注销第二次 → 官方与驱动**都段错误**
    //   （实测 EXIT=139，见 docs/reports/surface/SA-0047.md §六）。
    //   所以下面**各调一次**、把结果存下来再比 —— 不能在两个 EXPECT 里各调一次。
    const int uu_ours = (int)u_ours(0, h_ours);
    const int uu_off = (int)u_off(0, h_off);
    EXPECT_EQ(uu_ours, uu_off);
    EXPECT_EQ(uu_ours, kSuccess);
  }

  // 错误路径。
  cudaAsyncCallbackHandle_t scratch = nullptr;
  EXPECT_EQ((int)r_ours(0, nullptr, nullptr, &scratch),
            (int)r_off(0, nullptr, nullptr, &scratch));
  EXPECT_EQ((int)r_ours(0, nullptr, nullptr, &scratch), kInvalidValue);
  EXPECT_EQ((int)r_ours(99, &NoopCallback, nullptr, &scratch),
            (int)r_off(99, &NoopCallback, nullptr, &scratch));
  EXPECT_EQ((int)r_ours(99, &NoopCallback, nullptr, &scratch), kInvalidDevice);
  // **两个参数同时非法**：callback 先判（实测 1，不是 101）。
  EXPECT_EQ((int)r_ours(99, nullptr, nullptr, &scratch),
            (int)r_off(99, nullptr, nullptr, &scratch));
  EXPECT_EQ((int)r_ours(99, nullptr, nullptr, &scratch), kInvalidValue);
  // 注销：NULL 句柄。
  EXPECT_EQ((int)u_ours(0, nullptr), (int)u_off(0, nullptr));
  EXPECT_EQ((int)u_ours(0, nullptr), kInvalidValue);
  EXPECT_EQ((int)u_ours(99, nullptr), (int)u_off(99, nullptr));
  EXPECT_EQ((int)u_ours(99, nullptr), kInvalidValue);
}

// ════════════════════════════════════════════════════════════════════════════
// 8. cudaGetSymbolAddress / cudaGetSymbolSize（**显式转发**）
// ════════════════════════════════════════════════════════════════════════════
TEST(DevicePropsMisc, GetSymbolAddressAndSize_MatchesOfficial) {
  if (!Ready()) SKIP_TEST("改名副本或产物缺失");
  GetSymAddrFn a_ours = ProductSymbol<GetSymAddrFn>("cudaGetSymbolAddress");
  GetSymAddrFn a_off = OfficialSymbol<GetSymAddrFn>("cudaGetSymbolAddress");
  GetSymSizeFn s_ours = ProductSymbol<GetSymSizeFn>("cudaGetSymbolSize");
  GetSymSizeFn s_off = OfficialSymbol<GetSymSizeFn>("cudaGetSymbolSize");
  ASSERT_TRUE(a_ours != nullptr);
  ASSERT_TRUE(a_off != nullptr);
  ASSERT_TRUE(s_ours != nullptr);
  ASSERT_TRUE(s_off != nullptr);

  static int host_var = 42;
  // 官方实测：一律 13（InvalidSymbol），出参**不写**，且**不段错误**
  // （symbol=NULL / 0x1234 / 普通主机变量地址都安全）。
  void* p_ours = reinterpret_cast<void*>(0x1234);
  void* p_off = reinterpret_cast<void*>(0x1234);
  EXPECT_EQ((int)a_ours(&p_ours, nullptr), (int)a_off(&p_off, nullptr));
  EXPECT_EQ((int)a_ours(&p_ours, nullptr), kInvalidSymbol);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(p_ours), static_cast<uintptr_t>(0x1234));
  EXPECT_EQ((int)a_ours(nullptr, &host_var), (int)a_off(nullptr, &host_var));
  EXPECT_EQ((int)a_ours(nullptr, &host_var), kInvalidSymbol);
  EXPECT_EQ((int)a_ours(&p_ours, reinterpret_cast<const void*>(0x1234)),
            (int)a_off(&p_off, reinterpret_cast<const void*>(0x1234)));
  EXPECT_EQ((int)a_ours(&p_ours, reinterpret_cast<const void*>(0x1234)), kInvalidSymbol);
  EXPECT_EQ((int)a_ours(&p_ours, &host_var), (int)a_off(&p_off, &host_var));
  EXPECT_EQ((int)a_ours(&p_ours, &host_var), kInvalidSymbol);
  EXPECT_EQ((int)a_ours(nullptr, nullptr), (int)a_off(nullptr, nullptr));

  size_t n_ours = 12345, n_off = 12345;
  EXPECT_EQ((int)s_ours(&n_ours, nullptr), (int)s_off(&n_off, nullptr));
  EXPECT_EQ((int)s_ours(&n_ours, nullptr), kInvalidSymbol);
  EXPECT_EQ(n_ours, size_t(12345));
  EXPECT_EQ((int)s_ours(nullptr, &host_var), (int)s_off(nullptr, &host_var));
  EXPECT_EQ((int)s_ours(nullptr, &host_var), kInvalidSymbol);
  EXPECT_EQ((int)s_ours(&n_ours, reinterpret_cast<const void*>(0x1234)),
            (int)s_off(&n_off, reinterpret_cast<const void*>(0x1234)));
  EXPECT_EQ((int)s_ours(&n_ours, &host_var), (int)s_off(&n_off, &host_var));
  EXPECT_EQ((int)s_ours(nullptr, nullptr), (int)s_off(nullptr, nullptr));
}

// ════════════════════════════════════════════════════════════════════════════
// 9. 观测钩子：证明 9 个自研符号走的是**本地路径**，2 个转发的**不计**
// ════════════════════════════════════════════════════════════════════════════
TEST(DevicePropsMisc, LocalCounterProvesSelfImplementedPath) {
  if (!Ready()) SKIP_TEST("改名副本或产物缺失");
  const uint64_t before = LocalCount();

  GetTexFn tex = ProductSymbol<GetTexFn>("cudaDeviceGetTexture1DLinearMaxWidth");
  GetGraphMemFn gm_get = ProductSymbol<GetGraphMemFn>("cudaDeviceGetGraphMemAttribute");
  SetGraphMemFn gm_set = ProductSymbol<SetGraphMemFn>("cudaDeviceSetGraphMemAttribute");
  TrimFn trim = ProductSymbol<TrimFn>("cudaDeviceGraphMemTrim");
  AtomicCapFn atom = ProductSymbol<AtomicCapFn>("cudaDeviceGetHostAtomicCapabilities");
  NvSciFn nv = ProductSymbol<NvSciFn>("cudaDeviceGetNvSciSyncAttributes");
  FlushFn flush = ProductSymbol<FlushFn>("cudaDeviceFlushGPUDirectRDMAWrites");
  RegAsyncFn reg = ProductSymbol<RegAsyncFn>("cudaDeviceRegisterAsyncNotification");
  UnregAsyncFn unreg = ProductSymbol<UnregAsyncFn>("cudaDeviceUnregisterAsyncNotification");
  ASSERT_TRUE(tex != nullptr);
  ASSERT_TRUE(gm_get != nullptr);

  unsigned long long v = 0;
  int n = 0;
  (void)tex(nullptr, nullptr, 0);
  ++n;  // 1
  (void)gm_get(0, cudaGraphMemAttrUsedMemCurrent, &v);
  ++n;
  (void)gm_set(0, cudaGraphMemAttrUsedMemCurrent, &v);
  ++n;
  (void)trim(0);
  ++n;
  unsigned caps[1];
  enum cudaAtomicOperation op = cudaAtomicOperationIntegerAdd;
  (void)atom(caps, &op, 1, 0);
  ++n;
  static unsigned char buf[64];
  (void)nv(buf, 0, 0);
  ++n;
  (void)flush((enum cudaFlushGPUDirectRDMAWritesTarget)0,
              (enum cudaFlushGPUDirectRDMAWritesScope)100);
  ++n;
  cudaAsyncCallbackHandle_t h = nullptr;
  const int rr = (int)reg(0, &NoopCallback, nullptr, &h);
  ++n;
  if (rr == kSuccess && h != nullptr) {
    (void)unreg(0, h);
    ++n;
  }

  const uint64_t after = LocalCount();
  EXPECT_EQ(after - before, static_cast<uint64_t>(n));

  // ⚠ 两个**转发**符号不计（转发层自己打 forwarded=true，混进来会让判据失真）。
  const uint64_t mid = LocalCount();
  GetSymAddrFn addr = ProductSymbol<GetSymAddrFn>("cudaGetSymbolAddress");
  GetSymSizeFn size = ProductSymbol<GetSymSizeFn>("cudaGetSymbolSize");
  void* p = nullptr;
  size_t sz = 0;
  (void)addr(&p, nullptr);
  (void)size(&sz, nullptr);
  EXPECT_EQ(LocalCount(), mid);
}

}  // namespace
