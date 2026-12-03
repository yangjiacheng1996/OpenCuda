// OpenCuda · cuDNN · cudnnBackendSetAttribute 的「只读记录 + 原样转发」
//
// 任务：T-m3-cudnn-pointer-capture · SA-0028
//
// ── 为什么要拦它 ────────────────────────────────────────────────────────────
//
// 变体包的设备指针表（UNIQUE_IDS 1000 / DATA_POINTERS 1001）在 finalize 之后
// **读不回来**（NOT_SUPPORTED 3000，实测见 docs/cudnn-profile.md 附录 F.4.3）。
// 但框架建变体包时**必须**把地址交到我们手上 —— 它靠的就是这个函数。
// 于是「框架交出来的那一刻顺手抄一笔」成了唯一能拿到设备指针的路。
//
// ── 硬约束（本文件存在的全部意义就是「行为零改变」）────────────────────────
//
//   1. **先转发、成功后再抄**：
//        官方可能因为参数非法而拒绝这次 SetAttribute（BAD_PARAM 等）。
//        那时框架看到的是失败，我们**绝不能**把一份「官方根本没接受」的指针表
//        记成有效 → 判据是「官方返回 SUCCESS 才记录」。
//   2. **原样返回官方状态码**：不吞、不改、不伪造。
//   3. **抄表失败绝不影响转发**：类型不符 / 表满 / 内存不足只记一次 refused，
//        然后照常返回官方的状态码。
//   4. **不在锁内调官方函数**：RecordSetAttribute 自己加锁，转发在锁外。
//        （持锁调官方会与官方内部锁交叉死锁。）
//   5. **不自递归**：转发走 opencuda::forward（解析改名副本 + 归属自检 + 计数），
//        直接调 ::cudnnBackendSetAttribute 会落到**本文件自己的强符号**上。
//
// ── 注释与签名的写法（PM 实测过的坑，别改）─────────────────────────────────
//
// tools/forward/gen_forwarders.py 的 discover_implemented() 用正则扫
// src/libcudart/** 下的**强定义**，据此跳过为这些符号生成弱兜底桩。
//   * 真正的定义**必须写在【一行】里** —— 写成多行会被当成「没有实现」，
//     于是又生成一份弱桩（强定义仍会赢，但「谁负责这个符号」从此不可查）；
//   * **块注释里独占一行的签名会被误判**，所以本文件只用 // 行注释，
//     且不在注释里写出完整形态的签名。

#include <cudnn.h>

#include <cstdint>

#include "forward/forward_dispatch.h"
#include "libcudart/cudnn/cudnn_pointer_table.h"

namespace {

// 官方实现（经转发层解析到「改名副本」，不是我们自己）。
using SetAttributeFn = decltype(&::cudnnBackendSetAttribute);

// 转发一次。参数与返回类型全部用官方头文件里的声明（decltype），保证 ABI 逐字节一致。
cudnnStatus_t ForwardToOfficial(cudnnBackendDescriptor_t descriptor,
                                cudnnBackendAttributeName_t attribute_name,
                                cudnnBackendAttributeType_t attribute_type,
                                int64_t element_count, const void* array) {
  return opencuda::forward::ForwardCallInLibrary<SetAttributeFn>(
      "cudnn", "cudnnBackendSetAttribute", descriptor, attribute_name, attribute_type,
      element_count, array);
}

}  // namespace

// ── 对外观测钩子（opencuda_ 前缀 → 被版本脚本导出；不改变任何行为）─────────
//
// 用途：PM 做真实流量验收时核对「抄了多少笔、拒了多少笔」，以及单测/差分
// 每个用例开始前清零。契约：只读计数，**绝不**影响任何 cuDNN 调用的返回值。

extern "C" unsigned long long opencuda_cudnn_pointer_captured_count(void) {
  return opencuda::cudnn::GlobalPointerTableStore().captured();
}

extern "C" unsigned long long opencuda_cudnn_pointer_refused_count(void) {
  return opencuda::cudnn::GlobalPointerTableStore().refused();
}

extern "C" unsigned long long opencuda_cudnn_pointer_table_size(void) {
  return static_cast<unsigned long long>(opencuda::cudnn::GlobalPointerTableStore().Size());
}

// 把旁路表整个清空（计数**不**清零 —— 计数是累计观测值）。
extern "C" void opencuda_cudnn_pointer_table_clear(void) {
  opencuda::cudnn::GlobalPointerTableStore().Clear();
}

// 设置一个描述符的属性，并把变体包的指针抄进旁路表。
//
// ⚠️ 签名写在**一行**里（见文件头的说明）。
extern "C" cudnnStatus_t cudnnBackendSetAttribute(cudnnBackendDescriptor_t descriptor, cudnnBackendAttributeName_t attributeName, cudnnBackendAttributeType_t attributeType, int64_t elementCount, const void* arrayOfElements) {
  // ① 原样转发官方（唯一一个会改变外部状态的动作，且与官方逐字节等价）。
  const cudnnStatus_t status =
      ForwardToOfficial(descriptor, attributeName, attributeType, elementCount, arrayOfElements);

  // ② 官方接受之后才抄表。任何异常都不许影响 ③ 的返回值。
  try {
    opencuda::cudnn::PointerTableStore& store = opencuda::cudnn::GlobalPointerTableStore();
    if (status == CUDNN_STATUS_SUCCESS) {
      if (descriptor != nullptr) {
        store.RecordSetAttribute(reinterpret_cast<void*>(descriptor),
                                 static_cast<int64_t>(attributeName),
                                 static_cast<int64_t>(attributeType), elementCount,
                                 arrayOfElements);
      }
    } else if (opencuda::cudnn::IsCapturedVariantPackAttribute(
                   static_cast<int64_t>(attributeName))) {
      // 官方拒绝了这次设置 → 不记录，但要让观测看得到「这里少了一笔」。
      store.NoteRefused();
    }
  } catch (...) {
    // 观测失败（内存不足等）：丢弃本次记录，行为与官方一致。
  }

  // ③ 原样返回官方状态码。
  return status;
}
