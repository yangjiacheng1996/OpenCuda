// OpenCuda · cuDNN · 「卷积规划」：受支持子集的判据 + im2col 的下标公式
//
// 任务：T-m3-cudnn-conv-own · SA-0029
//
// ── 这个文件干什么 ──────────────────────────────────────────────────────────
//
// `cudnnBackendExecute` 已经能从官方 plan 的 JSON 表示（405）重建出卷积参数
// （SA-0027），也能从旁路表拿到 X/W/Y 的设备地址（SA-0028）。
//
// 本文件回答两个问题：
//
//   1. **这一次能不能自己算？**（受支持子集的判据，任务书 §三）
//      判据是**每一条都要显式检查**的 —— 任何一条不满足就**转发官方**。
//      「宁可转发，不要差不多对」：官方转发是**正确**的结果，
//      自己算错是**错误**的结果（AGENTS.md §5.3「不要伪造成功」）。
//
//   2. **自己算的话，下标怎么算？**（im2col 的下标公式，任务书 §二）
//      这一部分必须与 GPU 内核**逐字一致**，所以它被抽成**纯函数**：
//      内核（im2col_kernel.cu）照抄这里的公式，单测也照抄这里的公式
//      → 单测里「CPU 版 im2col + 朴素 GEMM」与「朴素直接卷积」逐元素相等
//      就证明了三者一致。
//
// ── 为什么放在**头文件**里（而不是 .cc）──────────────────────────────────────
//
// 单元测试目标 `opencuda_unit_tests` 的 include 路径**不含** cuDNN 头目录，
// 也不链 `src/libcudart/cudnn/*.cc` → 本文件必须**不依赖 <cudnn.h>**，
// 逻辑必须是 inline 的（与 cudnn_graph_rebuild.h 同一做法）。
//
// ── 一条硬约束：宁可转发，不要「差不多对」 ────────────────────────────────
//
// 本文件里的每个判据都对应任务书 §三的一条。**不要**为了让更多图走本地路径
// 而放松判据 —— 那会把「转发官方（正确）」变成「自己算（可能错）」。
// 新增判据时，请在交付说明里写清它挡住了什么。

#ifndef OPENCUDA_LIBCUDART_CUDNN_CUDNN_CONV_PLAN_H_
#define OPENCUDA_LIBCUDART_CUDNN_CUDNN_CONV_PLAN_H_

#include <cstdint>
#include <cstdio>
#include <string>

#include "libcudart/cudnn/cudnn_graph_rebuild.h"

namespace opencuda {
namespace cudnn {

// ════════════════════════════════════════════════════════════════════════════
// 一、卷积规划（我们自己的结构体，**不引用**任何官方不透明类型）
// ════════════════════════════════════════════════════════════════════════════

// 一次卷积的完整几何 + 设备地址。
//
// 布局约定（**全部是行主序 / 连续**——这是受支持子集的第 7 条）：
//   X: [batch][c][h][w]        （NCHW）
//   W: [k][c][r][s]            （KCRS）
//   Y: [batch][k][p][q]        （NKPQ）
//
// ⚠️ **设备指针的成员名带 `_ptr` 后缀**（x_ptr / w_ptr / y_ptr）：
//    任务书 §4.1 给的骨架里 `w` 同时是「输入宽度（int64）」与「权重指针
//    （const float*）」—— **C++ 里这是重定义，编译不过**。
//    这里只改**成员名**，数学定义（下标、尺寸公式、GEMM 的 m/n/k 与主序）
//    **一字未改**。
struct ConvPlan {
  int64_t batch = 0, c = 0, h = 0, w = 0;  // X: NCHW
  int64_t k = 0, r = 0, s = 0;            // W: KCRS
  int64_t p = 0, q = 0;                   // Y: NKPQ
  int64_t stride_h = 1, stride_w = 1;
  int64_t pad_h = 0, pad_w = 0;
  int64_t dilation_h = 1, dilation_w = 1;
  float alpha = 1.0f, beta = 0.0f;
  const float* x_ptr = nullptr;  // 设备地址（来自指针表）
  const float* w_ptr = nullptr;
  float* y_ptr = nullptr;

  // im2col 矩阵形状：J = C*R*S（列数），PQ = P*Q（行数）。**每个 batch 一份**。
  int64_t j() const { return c * r * s; }
  int64_t pq() const { return p * q; }

  int64_t x_elements() const { return batch * c * h * w; }
  int64_t w_elements() const { return k * c * r * s; }
  int64_t y_elements() const { return batch * k * p * q; }
  // col 缓冲区需要的字节数（每个 batch 一份）。
  int64_t col_bytes() const { return j() * pq() * static_cast<int64_t>(sizeof(float)); }
};

// ════════════════════════════════════════════════════════════════════════════
// 二、几何公式（纯函数）
// ════════════════════════════════════════════════════════════════════════════

// 输出尺寸。官方公式（任务书 §二）：
//
//   P = floor((H + 2*ph - dh*(R-1) - 1) / sh) + 1
//
// 越界（分子为负）返回 0 —— 调用方据此判「尺寸非法」。
//
// ⚠️ **整数除法必须先判负**：C++ 的整数除法向零取整，负数会给出错误的商。
inline int64_t ConvOutputSize(int64_t input, int64_t filter, int64_t stride,
                              int64_t pad, int64_t dilation) {
  if (input <= 0 || filter <= 0 || stride <= 0 || dilation <= 0 || pad < 0) {
    return 0;
  }
  const int64_t effective = dilation * (filter - 1) + 1;
  const int64_t numerator = input + 2 * pad - effective;
  if (numerator < 0) {
    return 0;
  }
  return numerator / stride + 1;
}

// im2col 的列下标 → (c, r, s)。
//
//   j = c*R*S + r*S + s
//
// ⚠️ 这个排布**不是随意的**：它让 GEMM 的 K 维累加顺序是
//    「c 外层、r 中层、s 内层」—— 与直接卷积的累加顺序逐字一致
//    → 浮点结果相同（单测里「容差 0」比对的前提）。
inline bool SplitIm2ColColumn(int64_t j, int64_t r_size, int64_t s_size, int64_t* c,
                              int64_t* r, int64_t* s) {
  if (c == nullptr || r == nullptr || s == nullptr) {
    return false;
  }
  if (r_size <= 0 || s_size <= 0 || j < 0) {
    return false;
  }
  const int64_t rs = r_size * s_size;
  *c = j / rs;
  const int64_t rest = j - (*c) * rs;
  *r = rest / s_size;
  *s = rest - (*r) * s_size;
  return true;
}

// im2col 的行下标 → (p, q)。
//
//   pq = p*Q + q
inline bool SplitIm2ColRow(int64_t pq_index, int64_t q_size, int64_t* p, int64_t* q) {
  if (p == nullptr || q == nullptr) {
    return false;
  }
  if (q_size <= 0 || pq_index < 0) {
    return false;
  }
  *p = pq_index / q_size;
  *q = pq_index - (*p) * q_size;
  return true;
}

// col 矩阵里的线性下标（行主序 [J][PQ]）。
inline int64_t Im2ColFlatIndex(int64_t j, int64_t pq_index, int64_t pq_count) {
  return j * pq_count + pq_index;
}

// X 里的线性下标（行主序 [N][C][H][W]）。
//
// ⚠️ 与 im2col_kernel.cu 里的算法逐字一致：
//    (((batch * C + c) * H + ih) * W + iw)
inline int64_t XFlatIndex(const ConvPlan& plan, int64_t batch, int64_t c, int64_t h,
                          int64_t w) {
  return ((batch * plan.c + c) * plan.h + h) * plan.w + w;
}

// im2col 的**源下标计算**（纯函数；内核与单测共用同一套公式）。
//
//   源坐标：ih = p*sh + r*dh - ph ；iw = q*sw + s*dw - pw
//   越界（ih/iw 落在 X 之外）→ 该元素为 0（这就是 padding 的实现）。
//
// 返回 true 表示**源在 X 之内**（col 的该元素 = X 的该元素）；
// 返回 false 表示**源越界**（col 的该元素 = 0）。
// out_h / out_w 无论成败都会被填上（越界时是「算出来的」坐标，不是有效坐标）。
inline bool Im2ColSourceIndex(const ConvPlan& plan, int64_t c, int64_t r, int64_t s,
                              int64_t p, int64_t q, int64_t* out_h, int64_t* out_w) {
  if (out_h == nullptr || out_w == nullptr) {
    return false;
  }
  const int64_t ih = p * plan.stride_h + r * plan.dilation_h - plan.pad_h;
  const int64_t iw = q * plan.stride_w + s * plan.dilation_w - plan.pad_w;
  *out_h = ih;
  *out_w = iw;
  return ih >= 0 && ih < plan.h && iw >= 0 && iw < plan.w;
}

// im2col 的 (j, pq) → (c, r, s, p, q) + 源坐标（一次算完）。
//
// 单测用它实现「CPU 版 im2col」，GPU 内核照抄同一套公式。
inline bool Im2ColSourceIndex(const ConvPlan& plan, int64_t j, int64_t pq_index,
                              int64_t* out_c, int64_t* out_r, int64_t* out_s,
                              int64_t* out_p, int64_t* out_q, int64_t* out_h,
                              int64_t* out_w) {
  int64_t c = 0;
  int64_t r = 0;
  int64_t s = 0;
  int64_t p = 0;
  int64_t q = 0;
  if (!SplitIm2ColColumn(j, plan.r, plan.s, &c, &r, &s)) {
    return false;
  }
  if (!SplitIm2ColRow(pq_index, plan.q, &p, &q)) {
    return false;
  }
  if (out_c != nullptr) *out_c = c;
  if (out_r != nullptr) *out_r = r;
  if (out_s != nullptr) *out_s = s;
  if (out_p != nullptr) *out_p = p;
  if (out_q != nullptr) *out_q = q;
  return Im2ColSourceIndex(plan, c, r, s, p, q, out_h, out_w);
}

// 便捷重载：只给 (j, pq) → 源坐标（不取 c/r/s/p/q）。
inline bool Im2ColSourceIndex(const ConvPlan& plan, int64_t j, int64_t pq_index,
                              int64_t* out_h, int64_t* out_w) {
  int64_t c = 0;
  int64_t r = 0;
  int64_t s = 0;
  int64_t p = 0;
  int64_t q = 0;
  return Im2ColSourceIndex(plan, j, pq_index, &c, &r, &s, &p, &q, out_h, out_w);
}

// ════════════════════════════════════════════════════════════════════════════
// 三、受支持子集的判据 + 规划生成
// ════════════════════════════════════════════════════════════════════════════

// 判据的结果分类（`why` 里写的字符串与之对应）。
//
// ⚠️ **每一个分支都必须给出可读的原因** —— 观测钩子
//    `opencuda_cudnn_conv_last_reason` 要能回答「为什么这次没自己算」。
namespace conv_reason {

inline std::string ConvOpsCount(size_t count) {
  return "conv_ops=" + std::to_string(count);
}
inline std::string OtherOpsCount(size_t count) {
  return "other_ops=" + std::to_string(count);
}
inline std::string Mode(int mode) {
  return "mode=" + std::to_string(mode);
}
inline std::string Group(int64_t group) {
  return "group=" + std::to_string(group);
}
inline std::string Dilation(int64_t h, int64_t w) {
  return "dilation=" + std::to_string(h) + "," + std::to_string(w);
}
inline std::string SpatialDims(int64_t dims) {
  return "spatial_dims=" + std::to_string(dims);
}
inline std::string ComputeType(int type) {
  return "compute_type=" + std::to_string(type);
}
inline std::string DataType(const char* role, int type) {
  return std::string("dtype_") + role + "=" + std::to_string(type);
}
inline std::string Rank(const char* role, size_t rank) {
  return std::string("ndim_") + role + "=" + std::to_string(rank);
}
inline const char* kNotContiguous = "stride_not_contiguous";
inline const char* kBatchMismatch = "batch_mismatch";
inline const char* kChannelMismatch = "channel_mismatch";
inline const char* kShapeMismatch = "shape_mismatch";
inline const char* kPointerUnavailable = "ptr_unavailable";
inline const char* kPointerMissing = "ptr_missing";
inline const char* kPointerNull = "ptr_null";
inline const char* kEmptyDims = "empty_dims";
// beta != 0 → 不自己算（官方转发；理由见 MakeConvPlan 里的「4b」）。
inline const char* kBetaUnsupported = "beta_unsupported";

}  // namespace conv_reason

// 一个张量的内存是否**连续**（行主序）：stride[i] == Π_{j>i} dim[j]。
//
// 任务书 §三第 7 条：**不连续就转发**（不自己写 stride 通用版 —— 先保证正确）。
inline bool TensorIsContiguous(const std::vector<int64_t>& dim,
                               const std::vector<int64_t>& stride) {
  if (dim.empty() || dim.size() != stride.size()) {
    return false;
  }
  for (size_t i = 0; i < dim.size(); ++i) {
    if (dim[i] <= 0 || stride[i] <= 0) {
      return false;
    }
    int64_t expected = 1;
    for (size_t j = i + 1; j < dim.size(); ++j) {
      expected *= dim[j];
    }
    if (stride[i] != expected) {
      return false;
    }
  }
  return true;
}

// 从「重建好的图 + 指针表」生成卷积规划。
//
// **返回 false = 这次不自己算**（调用方必须原样转发官方）。
// `why`（可为空）会被填成一句可读的原因，供观测钩子使用。
//
// 判据（任务书 §三，逐条）：
//   1. 图重建成功且恰好一个卷积算子；
//   2. 没有其它算子（pointwise 等）—— 融合留给 S3；
//   3. mode == CROSS_CORRELATION；
//   4. group == 1（**不用「C 与 K 的整除关系」去猜 group**）；
//   5. dilation == {1,1}；
//   6. 三个张量都是 fp32；
//   7. 三个张量都是 4 维；
//   8. 三个张量的内存都连续；
//   9. 输出尺寸与官方公式一致；
//  10. 指针表可用，且 X/W/Y 的 uid 都能查到。
inline bool MakeConvPlan(const RebuiltGraph& graph, ConvPlan* plan, std::string* why) {
  auto fail = [why](const std::string& reason) {
    if (why != nullptr) {
      *why = reason;
    }
    return false;
  };
  if (plan == nullptr) {
    return fail("null_plan");
  }
  *plan = ConvPlan();

  // ── 1. 恰好一个卷积算子 ──────────────────────────────────────────────────
  if (graph.conv_ops.size() != 1) {
    return fail(conv_reason::ConvOpsCount(graph.conv_ops.size()));
  }
  const ConvForwardOp& op = graph.conv_ops.front();

  // ── 2. 没有其它算子 ──────────────────────────────────────────────────────
  if (!graph.other_ops.empty()) {
    return fail(conv_reason::OtherOpsCount(graph.other_ops.size()));
  }

  // ── 3. 交叉相关（PyTorch 的 Conv2d 就是它）───────────────────────────────
  if (op.conv.mode != ConvMode::kCrossCorrelation) {
    return fail(conv_reason::Mode(static_cast<int>(op.conv.mode)));
  }

  // ── 4. group == 1 ────────────────────────────────────────────────────────
  //
  // ⚠️ cuDNN 的 backend API **没有** group 属性（实测：CUDNN_ATTR_CONVOLUTION_*
  //    只有 COMP_TYPE / CONV_MODE / DILATIONS / FILTER_STRIDES /
  //    POST_PADDINGS / PRE_PADDINGS / SPATIAL_DIMS），分组卷积在 backend API 里
  //    表达成「多个卷积算子」→ 已被判据 1 挡住。
  //    这里仍然显式检查 group_count：**万一将来 JSON 里出现了 group 字段**，
  //    我们按它判，而不是去猜。
  if (op.conv.group_count != 1) {
    return fail(conv_reason::Group(op.conv.group_count));
  }

  // ── 4b. beta 必须为 0 ────────────────────────────────────────────────────
  //
  // 官方卷积的语义是 `Y = alpha*conv(X,W) + beta*Y_old`（**in-place 累加**）。
  // 我们用 GEMM 的 `C == D` 来实现它（C 与 D 同指针 → 先读 C 再写 D）。
  //
  // ⚠️ **为什么 beta != 0 就不自己算**（PM 验收修正 2）：
  //    若我们算到**一半**失败（例如第 2 个 batch 的 cuLaunchKernel 报错）
  //    然后回退转发官方，官方会**再叠一次** `beta*Y_old` —— 而此时我们写进
  //    Y 的那部分**已经被当成了 Y_old** → Y 被污染，且**无法察觉**。
  //    → 与其「可能算错」，不如**一律转发**（官方转发是正确的结果）。
  //    实测三大框架的卷积 **beta 实测为 0** → 这条判据不影响它们的流量。
  //    （另一条路是把 beta 归一化成 0 —— 那会**改变语义**，不采纳。）
  if (op.beta != 0.0f) {
    return fail(conv_reason::kBetaUnsupported);
  }

  // ── 5. dilation == {1,1} ─────────────────────────────────────────────────
  if (op.conv.dilation.size() != 2 || op.conv.dilation[0] != 1 ||
      op.conv.dilation[1] != 1) {
    const int64_t dh = op.conv.dilation.size() > 0 ? op.conv.dilation[0] : -1;
    const int64_t dw = op.conv.dilation.size() > 1 ? op.conv.dilation[1] : -1;
    return fail(conv_reason::Dilation(dh, dw));
  }

  // ── 空间维必须是 2（2D 卷积）─────────────────────────────────────────────
  if (op.conv.spatial_dims != 2 || op.conv.pre_padding.size() != 2 ||
      op.conv.post_padding.size() != 2 || op.conv.filter_stride.size() != 2) {
    return fail(conv_reason::SpatialDims(op.conv.spatial_dims));
  }

  // ── 计算类型必须是 fp32 ──────────────────────────────────────────────────
  //
  // 官方可能用 TF32 的引擎（PyTorch 默认 allow_tf32=True）→ 官方结果与我们
  // 的精确 fp32 天然差 ~1e-3。这是**官方精度低于我们**导致的差异，不是缺陷；
  // 容差由 PM 按「官方 vs 官方」的抖动实测确定。
  if (op.conv.compute_type != DataType::kFloat) {
    return fail(conv_reason::ComputeType(static_cast<int>(op.conv.compute_type)));
  }

  // ── 6/7/8. 三个张量：fp32 · 4 维 · 连续 ─────────────────────────────────
  const TensorDesc* x_desc = graph.FindTensor(op.x);
  const TensorDesc* w_desc = graph.FindTensor(op.w);
  const TensorDesc* y_desc = graph.FindTensor(op.y);
  if (x_desc == nullptr || w_desc == nullptr || y_desc == nullptr) {
    return fail("tensor_missing");
  }
  struct Role {
    const char* name;
    const TensorDesc* desc;
  };
  const Role roles[3] = {{"x", x_desc}, {"w", w_desc}, {"y", y_desc}};
  for (const Role& role : roles) {
    if (role.desc->dtype != DataType::kFloat) {
      return fail(conv_reason::DataType(role.name, static_cast<int>(role.desc->dtype)));
    }
    if (role.desc->dim.size() != 4) {
      return fail(conv_reason::Rank(role.name, role.desc->dim.size()));
    }
    if (!TensorIsContiguous(role.desc->dim, role.desc->stride)) {
      return fail(conv_reason::kNotContiguous);
    }
    for (int64_t value : role.desc->dim) {
      if (value <= 0) {
        return fail(conv_reason::kEmptyDims);
      }
    }
  }

  // ── 几何 ─────────────────────────────────────────────────────────────────
  ConvPlan result;
  result.batch = x_desc->dim[0];
  result.c = x_desc->dim[1];
  result.h = x_desc->dim[2];
  result.w = x_desc->dim[3];
  result.k = w_desc->dim[0];
  result.r = w_desc->dim[2];   // W 是 KCRS：dim = [K][C][R][S]
  result.s = w_desc->dim[3];
  result.p = y_desc->dim[2];
  result.q = y_desc->dim[3];
  result.stride_h = op.conv.filter_stride[0];
  result.stride_w = op.conv.filter_stride[1];
  result.pad_h = op.conv.pre_padding[0];
  result.pad_w = op.conv.pre_padding[1];
  result.dilation_h = op.conv.dilation[0];
  result.dilation_w = op.conv.dilation[1];
  result.alpha = op.alpha;
  result.beta = op.beta;

  // W 的通道数必须与 X 一致；batch 也必须一致。
  if (w_desc->dim[1] != result.c) {
    return fail(conv_reason::kChannelMismatch);
  }
  if (y_desc->dim[0] != result.batch) {
    return fail(conv_reason::kBatchMismatch);
  }
  if (y_desc->dim[1] != result.k) {
    return fail(conv_reason::kShapeMismatch);
  }

  // ── 9. 输出尺寸必须与官方公式一致 ───────────────────────────────────────
  const int64_t expected_p =
      ConvOutputSize(result.h, result.r, result.stride_h, result.pad_h, result.dilation_h);
  const int64_t expected_q =
      ConvOutputSize(result.w, result.s, result.stride_w, result.pad_w, result.dilation_w);
  if (expected_p <= 0 || expected_q <= 0 || expected_p != result.p ||
      expected_q != result.q) {
    return fail(conv_reason::kShapeMismatch);
  }

  // ── 10. 指针表 ───────────────────────────────────────────────────────────
  if (!graph.pointers.available) {
    return fail(conv_reason::kPointerUnavailable);
  }
  void* x_ptr = nullptr;
  void* w_ptr = nullptr;
  void* y_ptr = nullptr;
  if (!detail::FindDataPointer(graph.pointers, x_desc, &x_ptr) ||
      !detail::FindDataPointer(graph.pointers, w_desc, &w_ptr) ||
      !detail::FindDataPointer(graph.pointers, y_desc, &y_ptr)) {
    return fail(conv_reason::kPointerMissing);
  }
  if (x_ptr == nullptr || w_ptr == nullptr || y_ptr == nullptr) {
    return fail(conv_reason::kPointerNull);
  }
  result.x_ptr = static_cast<const float*>(x_ptr);
  result.w_ptr = static_cast<const float*>(w_ptr);
  result.y_ptr = static_cast<float*>(y_ptr);

  *plan = result;
  if (why != nullptr) {
    why->clear();
  }
  return true;
}

// ════════════════════════════════════════════════════════════════════════════
// 四、摘要（观测用；稳定、单行、可逐字符断言）
// ════════════════════════════════════════════════════════════════════════════

// 形如：
//   N=1 C=3 H=224 W=224 K=64 R=7 S=7 P=112 Q=112 sh=2 sw=2 ph=3 pw=3
//   dil=1,1 J=147 PQ=12544 alpha=1 beta=0
inline std::string SummarizeConvPlan(const ConvPlan& plan) {
  std::string out;
  out += "N=" + std::to_string(plan.batch);
  out += " C=" + std::to_string(plan.c);
  out += " H=" + std::to_string(plan.h);
  out += " W=" + std::to_string(plan.w);
  out += " K=" + std::to_string(plan.k);
  out += " R=" + std::to_string(plan.r);
  out += " S=" + std::to_string(plan.s);
  out += " P=" + std::to_string(plan.p);
  out += " Q=" + std::to_string(plan.q);
  out += " sh=" + std::to_string(plan.stride_h);
  out += " sw=" + std::to_string(plan.stride_w);
  out += " ph=" + std::to_string(plan.pad_h);
  out += " pw=" + std::to_string(plan.pad_w);
  out += " dil=" + std::to_string(plan.dilation_h) + "," + std::to_string(plan.dilation_w);
  out += " J=" + std::to_string(plan.j());
  out += " PQ=" + std::to_string(plan.pq());
  // alpha / beta 用 %g（1.0 → "1"，不是 "1.000000"）—— 摘要要**短**且稳定。
  char tail[64];
  std::snprintf(tail, sizeof(tail), " alpha=%g beta=%g", static_cast<double>(plan.alpha),
                static_cast<double>(plan.beta));
  out += tail;
  return out;
}

}  // namespace cudnn
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUDNN_CUDNN_CONV_PLAN_H_
