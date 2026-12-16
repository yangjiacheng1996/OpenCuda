// OpenCuda · cuDNN · 「自己算卷积」的执行侧（im2col + GEMM）
//
// 任务：T-m3-cudnn-conv-own · SA-0029
// SA-0138（T-cudnn-ownconv-expand）：准入面扩展 —— fp16/bf16（WMMA GEMM，
// fp32 累加）+ conv3d（N 维 im2col）。**fp32+2D 路径逐字不变**（零行为改变
// 红线）：旧内核 im2col_kernel + LaunchGemmFp32 的参数与调用顺序一字未动。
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
#include "kernels/gemm_half_launcher.h"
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
  // SA-0138：dtype / 空间维数的防御性复查（MakeConvPlan 已查过 —— 执行侧
  // 不信任上游不变量；不过 → 回退转发，绝不算）。
  const int64_t element_size = plan.element_size();
  if (element_size != 4 && element_size != 2) {
    return fail("unsupported_dtype");
  }
  if (plan.spatial_dims != 2 && plan.spatial_dims != 3) {
    return fail("unsupported_spatial_dims");
  }
  if (plan.batch <= 0 || plan.j() <= 0 || plan.pq() <= 0 || plan.k <= 0) {
    return fail("bad_shape");
  }
  if (plan.spatial_dims == 3 && (plan.d <= 0 || plan.t <= 0 || plan.pd <= 0)) {
    return fail("bad_shape_3d");
  }
  // 内核参数是 int32 → 超过 INT32_MAX 就放弃（官方自己会报错）。
  constexpr int64_t kMaxDimension = 2147483647;
  if (plan.c > kMaxDimension || plan.h > kMaxDimension || plan.w > kMaxDimension ||
      plan.r > kMaxDimension || plan.s > kMaxDimension || plan.k > kMaxDimension ||
      plan.p > kMaxDimension || plan.q > kMaxDimension) {
    return fail("dimension_too_large");
  }
  if (plan.spatial_dims == 3 &&
      (plan.d > kMaxDimension || plan.t > kMaxDimension || plan.pd > kMaxDimension)) {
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
  // 本 batch 的 Y 子矩阵字节偏移。⚠️ 与 SA-0029 的 `y_ptr + batch*k*pq`
  // （float* 算术）逐字节等价：batch*k*pq 个元素 × element_size 字节。
  const size_t y_batch_bytes =
      static_cast<size_t>(plan.k) * static_cast<size_t>(plan.pq()) *
      static_cast<size_t>(element_size);
  char* y_base = static_cast<char*>(plan.y_ptr);

  for (int64_t batch = 0; batch < plan.batch; ++batch) {
    // ── im2col ────────────────────────────────────────────────────────────
    //
    // 分派（SA-0138）：fp32+2D → **旧内核、旧参数，一字未动**（零行为改变）；
    // 其余新准入面（fp32+3D / fp16 / bf16 × 2D/3D）→ N 维内核（字节搬运）。
    if (plan.spatial_dims == 2 && element_size == 4) {
      opencuda::kernels::Im2ColProblem im2col;
      im2col.x = static_cast<const float*>(plan.x_ptr);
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
    } else {
      opencuda::kernels::Im2ColNdProblem nd;
      nd.x = plan.x_ptr;
      nd.col = col;
      nd.spatial_dims = static_cast<int>(plan.spatial_dims);
      nd.element_size = static_cast<int>(element_size);
      nd.c_count = static_cast<int>(plan.c);
      nd.d_size = plan.spatial_dims == 3 ? static_cast<int>(plan.d) : 1;
      nd.h_size = static_cast<int>(plan.h);
      nd.w_size = static_cast<int>(plan.w);
      nd.t_size = plan.spatial_dims == 3 ? static_cast<int>(plan.t) : 1;
      nd.r_size = static_cast<int>(plan.r);
      nd.s_size = static_cast<int>(plan.s);
      nd.pd_size = plan.spatial_dims == 3 ? static_cast<int>(plan.pd) : 1;
      nd.p_size = static_cast<int>(plan.p);
      nd.q_size = static_cast<int>(plan.q);
      nd.stride_d = plan.spatial_dims == 3 ? static_cast<int>(plan.stride_d) : 1;
      nd.stride_h = static_cast<int>(plan.stride_h);
      nd.stride_w = static_cast<int>(plan.stride_w);
      nd.pad_d = plan.spatial_dims == 3 ? static_cast<int>(plan.pad_d) : 0;
      nd.pad_h = static_cast<int>(plan.pad_h);
      nd.pad_w = static_cast<int>(plan.pad_w);
      nd.dilation_d = plan.spatial_dims == 3 ? static_cast<int>(plan.dilation_d) : 1;
      nd.dilation_h = static_cast<int>(plan.dilation_h);
      nd.dilation_w = static_cast<int>(plan.dilation_w);
      nd.batch_index = static_cast<int>(batch);

      rc = opencuda::kernels::LaunchIm2ColNd(nd, stream);
      if (rc != 0) {
        ok = false;
        failure = "im2col_nd_failed:" + std::to_string(rc);
        break;
      }
    }

    // ── GEMM ──────────────────────────────────────────────────────────────
    //
    // 几何与 SA-0029 完全相同（m=K, n=PQ, k=J；A/B/C/D 全行主序；C==D）——
    // GEMM 不知道也不关心空间维数（im2col 已经把卷积摊平成矩阵乘）。
    // dtype 分派（SA-0138）：fp32 → 旧内核一字未动；fp16/bf16 → WMMA 内核
    // （fp32 累加 + RN 舍出 —— 与官方 bf16/fp16 卷积同语义）。
    void* y_batch = y_base + static_cast<size_t>(batch) * y_batch_bytes;
    if (element_size == 4) {
      opencuda::kernels::GemmProblem gemm;
      gemm.a = plan.w_ptr;
      gemm.b = col;
      gemm.c = y_batch;
      gemm.d = y_batch;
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
    } else {
      opencuda::kernels::GemmHalfProblem gemm;
      gemm.a = plan.w_ptr;
      gemm.b = col;
      gemm.c = y_batch;
      gemm.d = y_batch;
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
      gemm.bias = nullptr;  // 卷积无 bias（官方 conv 算子也没有）
      gemm.stream = stream;

      rc = (plan.dtype == DataType::kHalf) ? opencuda::kernels::LaunchGemmHalf(gemm)
                                           : opencuda::kernels::LaunchGemmBf16(gemm);
      if (rc != 0) {
        ok = false;
        failure = "gemm_half_failed:" + std::to_string(rc);
        break;
      }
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
