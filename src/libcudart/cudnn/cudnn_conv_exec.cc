// OpenCuda · cuDNN · 「自己算卷积」的执行侧（im2col + Kahan GEMM）
//
// 任务：T-m3-cudnn-conv-own · SA-0029
//
// ── 算法（im2col + GEMM）────────────────────────────────────────────────────
//
//   Y[n,k,p,q] = alpha * Σ_{c,r,s} X[n, c, p*sh + r*dh - ph, q*sw + s*dw - pw]
//                            * W[k,c,r,s]
//              + beta * Y_old[n,k,p,q]
//
// 把它变成 GEMM（**每个 batch 一份**）：
//
//   col[J][P*Q]  （J = C*R*S，P*Q 行）—— im2col 内核产出
//   Y[batch]     = alpha * W[K][J] * col[J][P*Q] + beta * Y_old[batch]
//
//   m = K, n = P*Q, k = J
//   A = W      行主序 lda = J      （W 是 KCRS → W[k][j] = k*J + j）
//   B = col    行主序 ldb = P*Q    （col 是 [J][P*Q] → col[j][pq] = j*P*Q + pq）
//   C = D = Y + batch*K*P*Q，行主序 ldd = P*Q
//
// ⚠️ **为什么按 batch 拆**：Y 是 [N][K][P][Q]，同一个 k 在相邻 batch 之间的
//    p*q **不连续** → 一次 GEMM 覆盖不了多个 batch。按 batch 拆之后
//    N 最多几十次 GEMM，性能可以忽略（性能不是 M3 的验收项）。
//
// ⚠️ **alpha / beta 直接用官方的值**：官方卷积的语义就是
//    Y = alpha * conv(X,W) + beta * Y_old。C 与 D 同指针（in-place）时，
//    GEMM 内核「先读 C 再写 D」，与官方一致。
//
// ── 流（**最容易被忽略的一条**）─────────────────────────────────────────────
//
// 框架传进来的 handle 是官方 `cudnnHandle_t`，是**不透明**的 —— 我们**不能**
// 解引用它的内部（§7.2 红线）。所以流只能**问官方**：
//
//   A（优先）：`cudnnGetStream(handle, &stream)`（**公开 API**）→ 拿到
//     cudaStream_t → 传给 GEMM 的 `stream` 字段。
//     官方 Execute 也是异步的 → 我们**不需要**在返回前同步。
//   B（兜底）：拿不到（返回错误 / 符号解析不到 / 拿到 nullptr）→ 退回
//     **默认流**，并且**必须在返回前同步**（否则框架可能在别的流上读
//     还没算完的结果 —— 竞态）。
//
// ⚠️ 官方 `cudnnGetStream` 的实现走**转发层解析**（绝对路径 dlopen 改名副本），
//    而不是直接调我们自己的弱桩 —— 后者会多记一次调用计数，污染 coverage。

#include <cudnn.h>

#include <atomic>
#include <cstdint>
#include <string>

#include "forward/forward_dispatch.h"
#include "kernels/gemm_launcher.h"
#include "kernels/im2col_launcher.h"
#include "libcudart/cudnn/cudnn_conv_exec.h"
#include "libcudart/cudnn/cudnn_conv_stream.h"

namespace {

// 官方 getter（**只读**，不解引用官方不透明结构体 —— §7.2 红线）。
using GetStreamFn = decltype(&::cudnnGetStream);

GetStreamFn ResolveGetStream() {
  return opencuda::forward::ResolveAs<GetStreamFn>("cudnnGetStream", "cudnn");
}

// 走「默认流 + 返回前同步」**真兜底**路径的次数。
//
// ⚠️ **只数「真的拿不到流」**（符号解析不到 / getter 返回错误）。
//    「拿到的是 legacy 默认流」是**另一件事**，由 StreamDefaultCounter 数
//    —— 两者混在一起 PM 就没法判断我们的流处理对不对。
std::atomic<unsigned long long>& StreamFallbackCounter() {
  static std::atomic<unsigned long long>* counter =
      new std::atomic<unsigned long long>(0);
  return *counter;
}

// 拿到的是 **legacy 默认流**（cudnnGetStream 返回 nullptr）的次数。
std::atomic<unsigned long long>& StreamDefaultCounter() {
  static std::atomic<unsigned long long>* counter =
      new std::atomic<unsigned long long>(0);
  return *counter;
}

}  // namespace

namespace opencuda {
namespace cudnn {

bool ExecuteOwnConv(cudnnHandle_t handle, const ConvPlan& plan, std::string* why) {
  auto fail = [why](const std::string& reason) {
    if (why != nullptr) {
      *why = reason;
    }
    return false;
  };
  auto fail_code = [&fail](const char* prefix, int code) {
    return fail(std::string(prefix) + ":" + std::to_string(code));
  };

  if (handle == nullptr) {
    return fail("null_handle");
  }
  if (plan.x_ptr == nullptr || plan.w_ptr == nullptr || plan.y_ptr == nullptr) {
    return fail("null_pointer");
  }
  if (plan.batch <= 0 || plan.j() <= 0 || plan.pq() <= 0 || plan.k <= 0) {
    return fail("bad_shape");
  }
  // 内核参数是 int32 → 超过 INT32_MAX 就放弃（官方自己会报错）。
  constexpr int64_t kMaxDimension = 2147483647;
  if (plan.c > kMaxDimension || plan.h > kMaxDimension || plan.w > kMaxDimension ||
      plan.r > kMaxDimension || plan.s > kMaxDimension || plan.k > kMaxDimension ||
      plan.p > kMaxDimension || plan.q > kMaxDimension) {
    return fail("dimension_too_large");
  }

  // ── 流（三态判据；判据本身在 cudnn_conv_stream.h，纯函数、可单测）───────
  //
  //   * SUCCESS + 非空流 → 用该流，**不**同步（handle 绑定了具体流）
  //   * SUCCESS + nullptr → 用默认流，**不**同步（handle 绑的是 legacy 默认流）
  //   * 解析不到 / 出错   → 用默认流 + **返回前同步**（真兜底）
  //
  // ⚠️ 只有第三种才同步：那是我们**真的不知道**框架用哪条流 → 框架可能在
  //    别的流上读还没算完的结果（竞态）。
  void* stream = nullptr;
  bool need_sync = false;
  cudaStream_t official_stream = nullptr;
  GetStreamFn get_stream = ResolveGetStream();
  const bool getter_ok =
      (get_stream != nullptr) &&
      (get_stream(handle, &official_stream) == CUDNN_STATUS_SUCCESS);
  const opencuda::cudnn::StreamChoice choice =
      opencuda::cudnn::DecideStream(getter_ok, reinterpret_cast<void*>(official_stream));
  stream = choice.stream;
  need_sync = choice.need_sync;
  if (choice.decision == opencuda::cudnn::StreamDecision::kUseDefaultStream) {
    StreamDefaultCounter().fetch_add(1, std::memory_order_relaxed);
  } else if (choice.decision == opencuda::cudnn::StreamDecision::kFallbackAndSync) {
    StreamFallbackCounter().fetch_add(1, std::memory_order_relaxed);
  }

  // ── col 缓冲区（我们自己分配；**绝不**用框架的 workspace）───────────────
  const size_t col_bytes = static_cast<size_t>(plan.col_bytes());
  void* col = nullptr;
  int rc = opencuda::kernels::AcquireIm2ColBuffer(col_bytes, &col);
  if (rc != 0) {
    return fail_code("buffer_failed", rc);
  }

  bool ok = true;
  std::string failure;
  for (int64_t batch = 0; batch < plan.batch; ++batch) {
    // ── im2col ────────────────────────────────────────────────────────────
    opencuda::kernels::Im2ColProblem im2col;
    im2col.x = plan.x_ptr;
    im2col.col = static_cast<float*>(col);
    im2col.c_count = static_cast<int>(plan.c);
    im2col.h_size = static_cast<int>(plan.h);
    im2col.w_size = static_cast<int>(plan.w);
    im2col.r_size = static_cast<int>(plan.r);
    im2col.s_size = static_cast<int>(plan.s);
    im2col.p_size = static_cast<int>(plan.p);
    im2col.q_size = static_cast<int>(plan.q);
    im2col.stride_h = static_cast<int>(plan.stride_h);
    im2col.stride_w = static_cast<int>(plan.stride_w);
    im2col.pad_h = static_cast<int>(plan.pad_h);
    im2col.pad_w = static_cast<int>(plan.pad_w);
    im2col.dilation_h = static_cast<int>(plan.dilation_h);
    im2col.dilation_w = static_cast<int>(plan.dilation_w);
    im2col.batch_index = static_cast<int>(batch);

    rc = opencuda::kernels::LaunchIm2Col(im2col, stream);
    if (rc != 0) {
      ok = false;
      failure = "im2col_failed:" + std::to_string(rc);
      break;
    }

    // ── GEMM ──────────────────────────────────────────────────────────────
    opencuda::kernels::GemmProblem gemm;
    gemm.a = plan.w_ptr;
    gemm.b = col;
    gemm.c = plan.y_ptr + batch * plan.k * plan.pq();
    gemm.d = plan.y_ptr + batch * plan.k * plan.pq();
    gemm.m = static_cast<int>(plan.k);
    gemm.n = static_cast<int>(plan.pq());
    gemm.k = static_cast<int>(plan.j());
    gemm.lda = static_cast<int>(plan.j());
    gemm.ldb = static_cast<int>(plan.pq());
    gemm.ldc = static_cast<int>(plan.pq());
    gemm.ldd = static_cast<int>(plan.pq());
    gemm.trans_a = false;
    gemm.trans_b = false;
    gemm.row_major_a = true;
    gemm.row_major_b = true;
    gemm.row_major_c = true;
    gemm.row_major_d = true;
    gemm.alpha = plan.alpha;
    gemm.beta = plan.beta;
    gemm.stream = stream;

    rc = opencuda::kernels::LaunchGemmFp32(gemm);
    if (rc != 0) {
      ok = false;
      failure = "gemm_failed:" + std::to_string(rc);
      break;
    }
  }

  // 归还缓冲区（**内核已入队**即可归还 —— cuMemFree 自己会同步）。
  opencuda::kernels::ReleaseIm2ColBuffer(col);

  if (!ok) {
    return fail(failure);
  }

  // ── 兜底路径必须同步 ────────────────────────────────────────────────────
  //
  // ⚠️ 只有「拿不到官方流」那条路径才同步；正常路径**不**同步
  //    （官方 Execute 也是异步的 —— 同步会破坏流水线的并行度）。
  if (need_sync) {
    const int sync_rc = opencuda::kernels::SynchronizeStream(nullptr);
    if (sync_rc != 0) {
      return fail_code("sync_failed", sync_rc);
    }
  }
  return true;
}

unsigned long long ConvStreamFallbackCount() {
  return StreamFallbackCounter().load(std::memory_order_relaxed);
}

unsigned long long ConvStreamDefaultCount() {
  return StreamDefaultCounter().load(std::memory_order_relaxed);
}

}  // namespace cudnn
}  // namespace opencuda
