// OpenCuda · 实现型 Agent 的单元测试模板
//
// ════════════════════════════════════════════════════════════════════════════
//  给后续 5 个 Agent 的说明
// ════════════════════════════════════════════════════════════════════════════
//
// ── 测试要测什么、不测什么 ───────────────────────────────────────────────────
//
// 【要测】**转发行为** —— 你的符号作为一个转发器的行为：
//   1. 官方那套语义被**原样透传**（返回值、错误码、输出缓冲）；
//   2. 转发失败时**不伪造成功**；
//   3. 调用被**计数**（转发层即探针，§6.2）。
//
// 【不测】CUDA 语义本身 —— 「cudaGetDevice 到底该返回什么」是**官方**的行为，
//   由差分测试框架（E4）负责比对（§9.2）。你在单元测试里写死「必须等于 101」
//   之类的断言，等于把官方的实现细节抄进我们的仓库 —— 那是**逆向**，
//   违反净室要求（§7.2）。
//
//   正确姿势：**同一进程里同时拿到「官方那份」和「我们这份」，比对两者的返回值**。
//   这样测试既不预设官方行为，又能证明转发是透明的。
//
// ── 骨架 ──────────────────────────────────────────────────────────────────────
//
//     // tests/unit/test_libcudart_device.cc
//     #include <dlfcn.h>
//     #include <cuda_runtime_api.h>
//     #include "forward/forward_dispatch.h"
//     #include "opencuda/opencuda_forward.h"
//     #include "test_framework.h"
//
//     namespace {
//
//     // 直接加载官方那份（改名副本），拿到「官方的行为」。
//     using RawFn = decltype(&::cudaGetDevice);
//     RawFn LoadOfficialGetDevice() {
//       const std::string path =
//           opencuda::forward::FindRealLibraryPath("libcudart.so.13");
//       if (path.empty()) return nullptr;
//       void* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
//       if (handle == nullptr) return nullptr;
//       return reinterpret_cast<RawFn>(dlsym(handle, "cudaGetDevice"));
//     }
//
//     }  // namespace
//
//     TEST(LibcudartDevice, ForwardsOfficialBehavior) {
//       RawFn official = LoadOfficialGetDevice();
//       if (official == nullptr) {
//         SKIP_TEST("改名副本未准备");
//       }
//
//       using Fn = decltype(&::cudaGetDevice);
//       int official_device = -1;
//       int our_device = -1;
//
//       const cudaError_t official_rc = official(&official_device);
//       const cudaError_t our_rc = opencuda::forward::ForwardCudart<Fn>(
//           "cudaGetDevice", &our_device);
//
//       // 透传：错误码完全一致，输出值完全一致。
//       EXPECT_EQ(our_rc, official_rc);
//       EXPECT_EQ(our_device, official_device);
//     }
//
// ── 三条硬性要求 ──────────────────────────────────────────────────────────────
//
// 1. **不预设官方行为**：不要写 `EXPECT_EQ(rc, cudaErrorInvalidDevice)`。
//    要写「我们的返回值 == 官方那套的返回值」。
// 2. **前置条件不满足就跳过**：改名副本没准备好时 SKIP，不是 FAIL
//    （「环境没准备好」是部署状态，不是代码缺陷 —— §1.9）。
// 3. **不碰官方库本体**：只**读**它的公开导出符号；不替换、不还原、
//    不写 venv —— 那是 E4 差分框架的白名单与职责（§1.9）。
//
// ── 文件与命名 ────────────────────────────────────────────────────────────────
//
//   * 文件名：tests/unit/test_libcudart_<子系统>.cc
//     （与你的实现文件 src/libcudart/<子系统>/ 对应）
//   * 用例名：TEST(<子系统>, <被测行为>)，如 TEST(LibcudartDevice, ForwardsOfficialBehavior)
//   * 你的白名单：只改 tests/unit/ 里**你自己那个文件**（不要动别人的用例文件，
//     也不要动 test_framework.h —— 它是共享基础设施）

#ifndef OPENCUDA_TESTS_UNIT_TEMPLATE_H_
#define OPENCUDA_TESTS_UNIT_TEMPLATE_H_

// 这个头文件**只有注释** —— 它是给 Agent 看的模板说明，不是可编译的代码。
// 真正的可复用断言宏在 test_framework.h 里。
//
// 之所以不把它做成一个 .h：模板里的示例代码引用了具体的 CUDA 符号，
// 放进头文件会让每个 TU 都带上这些依赖。

#endif  // OPENCUDA_TESTS_UNIT_TEMPLATE_H_
