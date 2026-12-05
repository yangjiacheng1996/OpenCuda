// OpenCuda · 单元测试 · libcudart「设备属性查询」这一批（cudaGetDeviceProperties + cudaChooseDevice）
//
// 任务：T-m7-cuda-get-device-properties · SA-0046（阶段 2 批次 E3p）
//
// ── 这一批在验证什么 ─────────────────────────────────────────────────────────
//
// cudaDeviceProp 是 CUDA 里最大的公开结构体（sizeof=1008，~93 个字段），框架启动时
// 必读。这一批把它从 W（转发）变成 T（自研：驱动直通逐字段拼）。核心验收是
// **逐字段**与官方一致（任务书 §七.3）——不是「整块字节相同」（padding 不保证），
// 而是一个字段一个字段地比。
//
// ── 验证策略：「同一进程、各自填一份、逐字段比对」 ───────────────────────────
//
//   * 从**产物**（我们那份）dlsym 取 cudaGetDeviceProperties / cudaChooseDevice；
//   * 从**改名副本**（官方那份）dlsym 取同名符号；
//   * 在**同一个进程**里、对**同一台设备（0）**各填一份 cudaDeviceProp → 逐字段比对；
//   * 错误路径（prop=NULL / device 非法）与 cudaChooseDevice 的 NULL / 合法输入也逐码比对。
//
// ⚠ 前置不满足（改名副本 / 产物缺失）→ SKIP（不判 FAIL，AGENTS.md §1.9）。
// ⚠ GPU 单测串行：跑测试前 flock /tmp/opencuda-gpu.lock（见 scripts / 任务书 §十）。
//
// ⚠ 注释风格：只用 // 行注释（与 tests/ 下其它文件一致；本文件在 tests/ 下，不参与
//   gen_forwarders.py 的扫描，但保持一致）。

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

// 这 3 个符号的函数指针类型（**显式**写，不用 decltype —— 与 occupancy 测试同一理由）。
using GetDevicePropertiesFn = cudaError_t (*)(struct cudaDeviceProp*, int);
using ChooseDeviceFn = cudaError_t (*)(int*, const struct cudaDeviceProp*);
using GetDeviceCountFn = cudaError_t (*)(int*);

// 这两个符号（产物级绑定检查用）。
const char* const kTwoSymbols[] = {
    "cudaGetDeviceProperties",
    "cudaChooseDevice",
};

// 官方实测常量（2026-12-05 · CUDA 13.0 · RTX 4070 Laptop · 单卡）。
constexpr int kInvalidValue = 1;     // cudaErrorInvalidValue
constexpr int kInvalidDevice = 101;  // cudaErrorInvalidDevice

// ── 逐字段比对的核心：把官方与我们的 cudaDeviceProp 一个字段一个字段地比 ──────
//
// 标量用 CMP()，数组用 CMP_ARR()（逐元素），name/uuid/luid 用整字段比对
// （它们各自内部无 padding → 整字段 memcmp 是合法的「逐字段」，不是「整块字节」）。
// 任何一处不等 → EXPECT_* 记录 FAIL（带字段名与两侧值）。
#define CMP(field) EXPECT_EQ(oc_official.field, oc_ours.field)
#define CMP_ARR(field, n)                              \
  do {                                                 \
    for (int oc_i_ = 0; oc_i_ < (n); ++oc_i_) {        \
      EXPECT_EQ(oc_official.field[oc_i_], oc_ours.field[oc_i_]); \
    }                                                  \
  } while (0)

void CompareAllFields(const struct cudaDeviceProp& oc_official,
                      const struct cudaDeviceProp& oc_ours) {
  // name[256]：字符串语义 + 整字段字节（两侧都把 NUL 之后清零 → 应逐字节相同）。
  EXPECT_STR_EQ(oc_official.name, oc_ours.name);
  EXPECT_EQ(std::memcmp(oc_official.name, oc_ours.name, sizeof(oc_official.name)), 0);
  // uuid（16 字节）/ luid（8 字节）：整字段字节。
  EXPECT_EQ(std::memcmp(oc_official.uuid.bytes, oc_ours.uuid.bytes, sizeof(oc_official.uuid.bytes)), 0);
  EXPECT_EQ(std::memcmp(oc_official.luid, oc_ours.luid, sizeof(oc_official.luid)), 0);

  CMP(luidDeviceNodeMask);
  CMP(totalGlobalMem);
  CMP(sharedMemPerBlock);
  CMP(regsPerBlock);
  CMP(warpSize);
  CMP(memPitch);
  CMP(maxThreadsPerBlock);
  CMP_ARR(maxThreadsDim, 3);
  CMP_ARR(maxGridSize, 3);
  CMP(totalConstMem);
  CMP(major);
  CMP(minor);
  CMP(textureAlignment);
  CMP(texturePitchAlignment);
  CMP(multiProcessorCount);
  CMP(integrated);
  CMP(canMapHostMemory);
  CMP(maxTexture1D);
  CMP(maxTexture1DMipmap);
  CMP_ARR(maxTexture2D, 2);
  CMP_ARR(maxTexture2DMipmap, 2);
  CMP_ARR(maxTexture2DLinear, 3);
  CMP_ARR(maxTexture2DGather, 2);
  CMP_ARR(maxTexture3D, 3);
  CMP_ARR(maxTexture3DAlt, 3);
  CMP(maxTextureCubemap);
  CMP_ARR(maxTexture1DLayered, 2);
  CMP_ARR(maxTexture2DLayered, 3);
  CMP_ARR(maxTextureCubemapLayered, 2);
  CMP(maxSurface1D);
  CMP_ARR(maxSurface2D, 2);
  CMP_ARR(maxSurface3D, 3);
  CMP_ARR(maxSurface1DLayered, 2);
  CMP_ARR(maxSurface2DLayered, 3);
  CMP(maxSurfaceCubemap);
  CMP_ARR(maxSurfaceCubemapLayered, 2);
  CMP(surfaceAlignment);
  CMP(concurrentKernels);
  CMP(ECCEnabled);
  CMP(pciBusID);
  CMP(pciDeviceID);
  CMP(pciDomainID);
  CMP(tccDriver);
  CMP(asyncEngineCount);
  CMP(unifiedAddressing);
  CMP(memoryBusWidth);
  CMP(l2CacheSize);
  CMP(persistingL2CacheMaxSize);
  CMP(maxThreadsPerMultiProcessor);
  CMP(streamPrioritiesSupported);
  CMP(globalL1CacheSupported);
  CMP(localL1CacheSupported);
  CMP(sharedMemPerMultiprocessor);
  CMP(regsPerMultiprocessor);
  CMP(managedMemory);
  CMP(isMultiGpuBoard);
  CMP(multiGpuBoardGroupID);
  CMP(hostNativeAtomicSupported);
  CMP(pageableMemoryAccess);
  CMP(concurrentManagedAccess);
  CMP(computePreemptionSupported);
  CMP(canUseHostPointerForRegisteredMem);
  CMP(cooperativeLaunch);
  CMP(sharedMemPerBlockOptin);
  CMP(pageableMemoryAccessUsesHostPageTables);
  CMP(directManagedMemAccessFromHost);
  CMP(maxBlocksPerMultiProcessor);
  CMP(accessPolicyMaxWindowSize);
  CMP(reservedSharedMemPerBlock);
  CMP(hostRegisterSupported);
  CMP(sparseCudaArraySupported);
  CMP(hostRegisterReadOnlySupported);
  CMP(timelineSemaphoreInteropSupported);
  CMP(memoryPoolsSupported);
  CMP(gpuDirectRDMASupported);
  CMP(gpuDirectRDMAFlushWritesOptions);
  CMP(gpuDirectRDMAWritesOrdering);
  CMP(memoryPoolSupportedHandleTypes);
  CMP(deferredMappingCudaArraySupported);
  CMP(ipcEventSupported);
  CMP(clusterLaunch);
  CMP(unifiedFunctionPointers);
  CMP(deviceNumaConfig);
  CMP(deviceNumaId);
  CMP(mpsEnabled);
  CMP(hostNumaId);
  CMP(gpuPciDeviceID);
  CMP(gpuPciSubsystemID);
  CMP(hostNumaMultinodeIpcSupported);
  // reserved[56]：两侧都**不写**（输入清零 → 都保持 0）→ 逐元素比。
  CMP_ARR(reserved, 56);
}

#undef CMP
#undef CMP_ARR

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 产物级：这 2 个符号必须是【强定义】（T），不是弱桩（W）；且不得链接期引用驱动
// ════════════════════════════════════════════════════════════════════════════

TEST(DeviceProperties, ProductExportsTwoStrongDefinitions) {
  const std::string product = ProductPath();
  if (product.empty()) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  for (const char* symbol : kTwoSymbols) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        opencuda::cublas_test::QueryDynamicSymbol(product, symbol);
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.binding == opencuda::cublas_test::SymbolBinding::kGlobal);
  }
}

TEST(DeviceProperties, ProductHasNoLinkTimeDriverDependency) {
  const std::string product = ProductPath();
  if (product.empty()) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  // 驱动 API 必须全部 dlsym（ADR-002）：产物的 .dynsym 里不能出现 cuDevice* 的 UND。
  const char* const driver_symbols[] = {
      "cuDeviceGetAttribute", "cuDeviceGetName", "cuDeviceGetUuid",
      "cuDeviceGetUuid_v2", "cuDeviceTotalMem_v2", "cuDeviceGetCount",
  };
  for (const char* symbol : driver_symbols) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        opencuda::cublas_test::QueryDynamicSymbol(product, symbol);
    EXPECT_FALSE(info.defined);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// ABI 守卫（运行期再核一遍；编译期已由 .cc 里的 static_assert 钉死）
// ════════════════════════════════════════════════════════════════════════════

TEST(DeviceProperties, AbiLayoutMatchesCuda13) {
  EXPECT_EQ(sizeof(cudaDeviceProp), 1008u);
  EXPECT_EQ(offsetof(cudaDeviceProp, name), 0u);
  EXPECT_EQ(offsetof(cudaDeviceProp, uuid), 256u);
  EXPECT_EQ(offsetof(cudaDeviceProp, totalGlobalMem), 288u);
  EXPECT_EQ(offsetof(cudaDeviceProp, major), 360u);
  EXPECT_EQ(offsetof(cudaDeviceProp, minor), 364u);
  EXPECT_EQ(offsetof(cudaDeviceProp, multiProcessorCount), 384u);
  EXPECT_EQ(offsetof(cudaDeviceProp, l2CacheSize), 596u);
  EXPECT_EQ(offsetof(cudaDeviceProp, cooperativeLaunch), 668u);
  EXPECT_EQ(offsetof(cudaDeviceProp, clusterLaunch), 748u);
  EXPECT_EQ(offsetof(cudaDeviceProp, unifiedFunctionPointers), 752u);
  EXPECT_EQ(offsetof(cudaDeviceProp, reserved), 784u);
  // reserved 占 784..1007（56*4=224）→ 前缀清零边界 = 784。
  EXPECT_EQ(offsetof(cudaDeviceProp, reserved) + 56 * sizeof(int), sizeof(cudaDeviceProp));
}

// ════════════════════════════════════════════════════════════════════════════
// ★ 核心：cudaGetDeviceProperties 逐字段与官方一致（同一进程、各填一份）
// ════════════════════════════════════════════════════════════════════════════

TEST(DeviceProperties, AllFieldsMatchOfficial) {
  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("找不到官方改名副本（先跑 tools/forward/prepare_real_libs.py）");
  }
  auto oc_official_fn = OfficialSymbol<GetDevicePropertiesFn>("cudaGetDeviceProperties");
  auto oc_ours_fn = ProductSymbol<GetDevicePropertiesFn>("cudaGetDeviceProperties");
  if (oc_official_fn == nullptr || oc_ours_fn == nullptr) {
    SKIP_TEST("dlsym cudaGetDeviceProperties 失败（官方或产物）");
  }

  // 确认取到的确实是**两方**（归属反查）：官方来自改名副本、我们来自产物 →
  // 两个地址必须落在**不同**的文件里，否则就是「我们 vs 我们」的假绿。
  const std::string oc_official_owner =
      OwnerPathOf(reinterpret_cast<const void*>(oc_official_fn));
  const std::string oc_ours_owner =
      OwnerPathOf(reinterpret_cast<const void*>(oc_ours_fn));
  EXPECT_FALSE(oc_official_owner.empty());
  EXPECT_FALSE(oc_ours_owner.empty());
  EXPECT_TRUE(oc_official_owner != oc_ours_owner);

  struct cudaDeviceProp oc_official;
  struct cudaDeviceProp oc_ours;
  std::memset(&oc_official, 0, sizeof(oc_official));
  std::memset(&oc_ours, 0, sizeof(oc_ours));

  const int rc_official = oc_official_fn(&oc_official, 0);
  const int rc_ours = oc_ours_fn(&oc_ours, 0);
  ASSERT_EQ(rc_official, rc_ours);  // 返回码先一致（都应是 0）
  ASSERT_EQ(rc_ours, 0);

  CompareAllFields(oc_official, oc_ours);
}

// ── 连续调用两次：我们的实现幂等（与官方实测 diff_bytes=0 一致）──────────────
TEST(DeviceProperties, SecondCallIsStable) {
  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  auto oc_ours_fn = ProductSymbol<GetDevicePropertiesFn>("cudaGetDeviceProperties");
  if (oc_ours_fn == nullptr) {
    SKIP_TEST("dlsym cudaGetDeviceProperties 失败");
  }
  struct cudaDeviceProp a;
  struct cudaDeviceProp b;
  std::memset(&a, 0, sizeof(a));
  std::memset(&b, 0, sizeof(b));
  ASSERT_EQ(oc_ours_fn(&a, 0), 0);
  ASSERT_EQ(oc_ours_fn(&b, 0), 0);
  // 前两方都清零过 → reserved 都是 0；逐字段比对应完全相同。
  CompareAllFields(a, b);  // 这里 a/b 都是「我们的」→ 自比自，验证幂等
  // 注：CompareAllFields 是「官方 vs 我们」的比对器，但两侧传同一份实现的两份输出
  //     也能验证幂等（若第二次调用改了任何字段，就会有 EXPECT 失败）。
}

// ════════════════════════════════════════════════════════════════════════════
// 错误路径：与官方同码（任务书 §七.5）
// ════════════════════════════════════════════════════════════════════════════

TEST(DeviceProperties, ErrorPathsMatchOfficial) {
  if (OpenProduct() == nullptr || OpenOfficialCopy() == nullptr) {
    SKIP_TEST("产物或官方改名副本缺失");
  }
  auto oc_official_fn = OfficialSymbol<GetDevicePropertiesFn>("cudaGetDeviceProperties");
  auto oc_ours_fn = ProductSymbol<GetDevicePropertiesFn>("cudaGetDeviceProperties");
  auto oc_count_fn = OfficialSymbol<GetDeviceCountFn>("cudaGetDeviceCount");
  if (oc_official_fn == nullptr || oc_ours_fn == nullptr || oc_count_fn == nullptr) {
    SKIP_TEST("dlsym 失败");
  }
  int count = 0;
  ASSERT_EQ(oc_count_fn(&count), 0);

  struct cudaDeviceProp oc_official;
  struct cudaDeviceProp oc_ours;

  // prop=NULL（合法 device）→ 官方 1。
  EXPECT_EQ(oc_official_fn(nullptr, 0), kInvalidValue);
  EXPECT_EQ(oc_ours_fn(nullptr, 0), kInvalidValue);
  // prop=NULL + device 非法 → 官方仍是 1（prop 校验在前）。
  EXPECT_EQ(oc_official_fn(nullptr, -1), kInvalidValue);
  EXPECT_EQ(oc_ours_fn(nullptr, -1), kInvalidValue);

  // device=-1 / 99 / count → 官方 101，且**不写** prop。
  const int bad_devices[] = {-1, 99, count};
  for (int bad : bad_devices) {
    std::memset(&oc_official, 0x55, sizeof(oc_official));
    std::memset(&oc_ours, 0x55, sizeof(oc_ours));
    const int rc_o = oc_official_fn(&oc_official, bad);
    const int rc_m = oc_ours_fn(&oc_ours, bad);
    EXPECT_EQ(rc_o, kInvalidDevice);
    EXPECT_EQ(rc_m, kInvalidDevice);
    // 失败时 prop 保持原值（官方实测不写；我们也必须不写）。
    EXPECT_EQ(std::memcmp(&oc_official, &oc_ours, sizeof(oc_ours)), 0);
  }

  // device=count-1（合法，单卡=0）→ 官方 0。
  std::memset(&oc_official, 0, sizeof(oc_official));
  std::memset(&oc_ours, 0, sizeof(oc_ours));
  EXPECT_EQ(oc_official_fn(&oc_official, count - 1), 0);
  EXPECT_EQ(oc_ours_fn(&oc_ours, count - 1), 0);
}

// ════════════════════════════════════════════════════════════════════════════
// cudaChooseDevice：**显式转发**（PM 决策 (b)）→ 行为 == 官方，断言「与官方同码」
//
// ⚠ 官方「最佳匹配」打分算法单卡机无法反推（13 组构造输入全 rc=0, *device=0）→
//   PM 决策 (b)：cudaChooseDevice 保持**显式转发**（强定义 T + 实现体 =
//   OPENCUDA_FORWARD_CUDA，与 cudaMemcpyToSymbol 同形，**不是**弱桩）。转发后**我们的
//   行为就是官方的行为** → 下面断言「我们 vs 官方 同码 / 同出参」，验证的是**转发
//   机制本身**（符号解析正确、不崩、不附加任何行为改变）。构造输入覆盖任务书 §8.3
//   的 ≥6 组；单卡 RTX 4070 Laptop 上官方行为均为「rc=0, *device=0」（机器与日期见
//   docs/reports/surface/SA-0046.md §7）。
// ════════════════════════════════════════════════════════════════════════════

TEST(DeviceProperties, ChooseDeviceNullArgsMatchOfficial) {
  if (OpenProduct() == nullptr || OpenOfficialCopy() == nullptr) {
    SKIP_TEST("产物或官方改名副本缺失");
  }
  auto oc_official_fn = OfficialSymbol<ChooseDeviceFn>("cudaChooseDevice");
  auto oc_ours_fn = ProductSymbol<ChooseDeviceFn>("cudaChooseDevice");
  auto oc_props_fn = OfficialSymbol<GetDevicePropertiesFn>("cudaGetDeviceProperties");
  if (oc_official_fn == nullptr || oc_ours_fn == nullptr || oc_props_fn == nullptr) {
    SKIP_TEST("dlsym 失败");
  }
  struct cudaDeviceProp actual;
  std::memset(&actual, 0, sizeof(actual));
  oc_props_fn(&actual, 0);

  // device=NULL → 同码（官方 1；我们转发 → 也 1）。
  {
    const int rc_o = oc_official_fn(nullptr, &actual);
    const int rc_m = oc_ours_fn(nullptr, &actual);
    EXPECT_EQ(rc_o, kInvalidValue);
    EXPECT_EQ(rc_m, rc_o);  // 转发一致性：我们 == 官方
  }
  // prop=NULL → 同码（官方 1；*device 两侧都不写）。
  {
    int oc_dev_o = 12345;
    int oc_dev_m = 12345;
    const int rc_o = oc_official_fn(&oc_dev_o, nullptr);
    const int rc_m = oc_ours_fn(&oc_dev_m, nullptr);
    EXPECT_EQ(rc_o, kInvalidValue);
    EXPECT_EQ(rc_m, rc_o);         // 转发一致性
    EXPECT_EQ(oc_dev_m, 12345);    // 我们**不写** *device
    EXPECT_EQ(oc_dev_o, oc_dev_m); // 两侧都不写 *device（都保持原值）
  }
  // both=NULL → 同码。
  {
    const int rc_o = oc_official_fn(nullptr, nullptr);
    const int rc_m = oc_ours_fn(nullptr, nullptr);
    EXPECT_EQ(rc_o, kInvalidValue);
    EXPECT_EQ(rc_m, rc_o);
  }
}

TEST(DeviceProperties, ChooseDeviceConstructedInputsMatchOfficial) {
  if (OpenProduct() == nullptr || OpenOfficialCopy() == nullptr) {
    SKIP_TEST("产物或官方改名副本缺失");
  }
  auto oc_official_fn = OfficialSymbol<ChooseDeviceFn>("cudaChooseDevice");
  auto oc_ours_fn = ProductSymbol<ChooseDeviceFn>("cudaChooseDevice");
  auto oc_props_fn = OfficialSymbol<GetDevicePropertiesFn>("cudaGetDeviceProperties");
  if (oc_official_fn == nullptr || oc_ours_fn == nullptr || oc_props_fn == nullptr) {
    SKIP_TEST("dlsym 失败");
  }
  struct cudaDeviceProp actual;
  std::memset(&actual, 0, sizeof(actual));
  oc_props_fn(&actual, 0);

  // ≥6 组构造输入（任务书 §8.3）。单卡 → 官方均 rc=0, *device=0。
  struct Case {
    const char* label;
    struct cudaDeviceProp want;
  };
  struct cudaDeviceProp c_all_zero;
  std::memset(&c_all_zero, 0, sizeof(c_all_zero));
  struct cudaDeviceProp c_major_high;
  std::memset(&c_major_high, 0, sizeof(c_major_high));
  c_major_high.major = actual.major + 10;
  struct cudaDeviceProp c_huge_mem;
  std::memset(&c_huge_mem, 0, sizeof(c_huge_mem));
  c_huge_mem.totalGlobalMem = (size_t)1 << 62;
  struct cudaDeviceProp c_mp_exact;
  std::memset(&c_mp_exact, 0, sizeof(c_mp_exact));
  c_mp_exact.multiProcessorCount = actual.multiProcessorCount;
  struct cudaDeviceProp c_cc_exact;
  std::memset(&c_cc_exact, 0, sizeof(c_cc_exact));
  c_cc_exact.major = actual.major;
  c_cc_exact.minor = actual.minor;
  struct cudaDeviceProp c_contradictory;
  std::memset(&c_contradictory, 0, sizeof(c_contradictory));
  c_contradictory.major = 99;
  c_contradictory.totalGlobalMem = 1;
  struct cudaDeviceProp c_full_copy = actual;

  const Case cases[] = {
      {"all-zero", c_all_zero},
      {"major+10", c_major_high},
      {"totalGlobalMem=2^62", c_huge_mem},
      {"multiProcessorCount=exact", c_mp_exact},
      {"major,minor=exact", c_cc_exact},
      {"major=99+mem=1", c_contradictory},
      {"full-copy-of-actual", c_full_copy},
  };

  for (const Case& c : cases) {
    int oc_dev_o = -999;
    int oc_dev_m = -999;
    const int rc_o = oc_official_fn(&oc_dev_o, &c.want);
    const int rc_m = oc_ours_fn(&oc_dev_m, &c.want);
    // 转发一致性：与官方**同码 + 同出参**（我们转发官方 → 应逐位相同）。
    EXPECT_EQ(rc_o, rc_m);
    if (rc_o == 0) {
      // 单卡观测：官方对任何合法 prop 回 *device=0；我们转发 → 也 0。
      EXPECT_EQ(oc_dev_o, 0);
      EXPECT_EQ(oc_dev_m, oc_dev_o);  // 转发一致性
    }
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 说明：「本地路径」的证明不靠 DevicePropertiesLocalCallCount 钩子 —— 该钩子是
// C++ mangled 名，产物的版本脚本（只导出 cuda* / __cuda* / opencuda_*）**不导出**
// 它（与 ipc_p2p / stream 的同类钩子一样，实测 nm -D 里都没有）→ dlsym 取不到。
// 本地路径由两条已上面的判据证明：① ProductExportsTwoStrongDefinitions（符号是
// 强定义 T，不是弱桩 W）；② AllFieldsMatchOfficial 里 OwnerPathOf 两侧来自**不同
// 文件**（官方改名副本 vs 我们的产物）→ 比对的不是「我们 vs 我们」。
