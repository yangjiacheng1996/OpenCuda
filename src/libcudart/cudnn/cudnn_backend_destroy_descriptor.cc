// OpenCuda · cuDNN · cudnnBackendDestroyDescriptor 的「擦表 + 原样转发」
//
// 任务：T-m3-cudnn-pointer-capture · SA-0028
//
// ── 为什么要拦它 ────────────────────────────────────────────────────────────
//
// 旁路表（cudnn_pointer_table.h）用**描述符地址**当 key。官方销毁一个描述符后，
// 那块地址可能被下一个描述符复用 —— 若不擦掉旧行，新描述符会「捡到」上一个
// 变体包的指针表（S2 就会拿错地址去算卷积，且**没有任何报错**）。
//
// ── 硬约束 ──────────────────────────────────────────────────────────────────
//
//   1. **只有官方真的销毁成功才擦表**：失败时擦掉了一个还活着的描述符的记录，
//      S2 就拿不到指针了。
//   2. **`NULL` 必须保持官方语义**：实测 `cudnnBackendDestroyDescriptor(NULL)`
//      返回 SUCCESS（见 docs/cudnn-profile.md 的官方边界行为表）。我们只转发、
//      只返回官方状态码；擦表时跳过 NULL —— **绝不能**因为「NULL 没法查表」
//      就返回错误，也绝不能因此擦掉**别的**描述符。
//   3. **不自递归**：转发必须走 opencuda::forward（改名副本 + 归属自检 + 计数）。
//
// ── 签名写法（PM 实测过的坑，别改）──────────────────────────────────────────
//
// gen_forwarders.py 的 discover_implemented() 靠扫描识别强定义：真正的定义
// **必须写在【一行】里**，否则会被当成「没有实现」→ 又生成一份弱桩。
// 块注释里也不要写出完整形态的签名（会被误判）。本文件只用 // 行注释。

#include <cudnn.h>

#include "forward/forward_dispatch.h"
#include "libcudart/cudnn/cudnn_pointer_table.h"

namespace {

using DestroyDescriptorFn = decltype(&::cudnnBackendDestroyDescriptor);

cudnnStatus_t ForwardToOfficial(cudnnBackendDescriptor_t descriptor) {
  return opencuda::forward::ForwardCallInLibrary<DestroyDescriptorFn>(
      "cudnn", "cudnnBackendDestroyDescriptor", descriptor);
}

}  // namespace

// 销毁一个后端描述符，并把它的旁路记录擦掉。
//
// ⚠️ 签名写在**一行**里（见文件头的说明）。
extern "C" cudnnStatus_t cudnnBackendDestroyDescriptor(cudnnBackendDescriptor_t descriptor) {
  // ① 原样转发官方。
  const cudnnStatus_t status = ForwardToOfficial(descriptor);

  // ② 官方真的销毁成功、且不是 NULL 时，才擦掉这一行。
  //    （NULL 的官方语义是 SUCCESS —— 见文件头第 2 条；NULL 也永远不是表里的 key。）
  if (status == CUDNN_STATUS_SUCCESS && descriptor != nullptr) {
    try {
      opencuda::cudnn::GlobalPointerTableStore().Forget(reinterpret_cast<void*>(descriptor));
    } catch (...) {
      // 观测失败不影响返回值。
    }
  }

  // ③ 原样返回官方状态码。
  return status;
}
