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

// dtype → 元素字节数（0 = 不受支持；准入门在 MakeConvPlan，这里是纯查询）。
// ⚠️ 声明在 ConvPlan **之前**：element_size() 的成员体要用它（名字查找）。
inline int64_t ConvElementSize(DataType dtype) {
  switch (dtype) {
    case DataType::kFloat:
      return 4;
    case DataType::kHalf:
    case DataType::kBfloat16:
      return 2;
    default:
      return 0;
  }
}

// dtype → 摘要用的稳定名字（观测字符串；新增名字 = 新增观测面，不改旧名字）。
inline const char* ConvDataTypeName(DataType dtype) {
  switch (dtype) {
    case DataType::kFloat:
      return "fp32";
    case DataType::kHalf:
      return "fp16";
    case DataType::kBfloat16:
      return "bf16";
    default:
      return "unknown";
  }
}

// 一次卷积的完整几何 + 设备地址。
//
// 布局约定（**全部是行主序 / 连续**——这是受支持子集的第 7 条）：
//   2D：X: [batch][c][h][w]（NCHW）· W: [k][c][r][s]（KCRS）· Y: [batch][k][p][q]（NKPQ）
//   3D：X: [batch][c][d][h][w]（NCDHW）· W: [k][c][t][r][s]（KCDTTRS）
//       · Y: [batch][k][pd][p][q]（NKPDPQ）
//
// ⚠️ **设备指针的成员名带 `_ptr` 后缀**（x_ptr / w_ptr / y_ptr）：
//    任务书 §4.1 给的骨架里 `w` 同时是「输入宽度（int64）」与「权重指针
//    （const float*）」—— **C++ 里这是重定义，编译不过**。
//    这里只改**成员名**，数学定义（下标、尺寸公式、GEMM 的 m/n/k 与主序）
//    **一字未改**。
//
// ⚠️ **SA-0138（own-conv 准入面扩展）对本结构体的改动纪律**：
//    新增字段全部带「2D+fp32 中性缺省」→ 既有 fp32+2D 路径的每一个派生值
//    （j()/pq()/col_bytes()/摘要字符串）**逐字不变**；指针成员从 float*
//    放宽为 void*（元素类型由 dtype 决定），fp32 路径的指针算术按字节偏移
//    显式计算（与旧的 float* 算术逐字节等价）。
struct ConvPlan {
  int64_t batch = 0, c = 0, h = 0, w = 0;  // X: NCHW（3D 时 h/w = 高/宽）
  int64_t k = 0, r = 0, s = 0;            // W: KCRS（3D 时 r/s = 高/宽 kernel）
  int64_t p = 0, q = 0;                   // Y: NKPQ（3D 时 p/q = 高/宽输出）
  int64_t stride_h = 1, stride_w = 1;
  int64_t pad_h = 0, pad_w = 0;
  int64_t dilation_h = 1, dilation_w = 1;

  // ── SA-0138 新增：3D 几何 + dtype（2D+fp32 全部取中性缺省）───────────────
  //
  // spatial_dims：2 或 3（MakeConvPlan 的准入门；1D 仍拒绝——无真实负载）。
  // d/t/pd：X 深 / W kernel 深 / Y 输出深。**t 的缺省是 1 而不是 0**——
  //   这样 j() = c*t*r*s 在 2D 下退化为 c*1*r*s = c*r*s（与 SA-0029 逐字一致），
  //   2D/3D 共用同一个公式而不需要分支。
  // stride_d/pad_d/dilation_d：深度方向的步长/填充/膨胀（2D 下内核不读）。
  // dtype：X/W/Y 共同的元素类型（MakeConvPlan 判据要求三者一致）。
  int64_t spatial_dims = 2;
  int64_t d = 0;   // X: [batch][c][d][h][w] 的 d（仅 3D 有意义）
  int64_t t = 1;   // W: [k][c][t][r][s] 的 t（2D 中性值 1）
  int64_t pd = 0;  // Y: [batch][k][pd][p][q] 的 pd（仅 3D 有意义）
  int64_t stride_d = 1, pad_d = 0, dilation_d = 1;
  DataType dtype = DataType::kFloat;

  float alpha = 1.0f, beta = 0.0f;
  // 设备地址（来自指针表）。**元素类型由 dtype 决定**（fp32→4 字节 /
  // fp16·bf16→2 字节）；执行侧（cudnn_conv_exec.cc）按 dtype 转型后使用。
  const void* x_ptr = nullptr;
  const void* w_ptr = nullptr;
  void* y_ptr = nullptr;

  // 元素字节数（fp32→4；fp16/bf16→2；其它→0 = 不支持）。
  int64_t element_size() const { return ConvElementSize(dtype); }

  // im2col 矩阵形状：J = C*T*R*S（列数；2D 时 t=1 → C*R*S），
  // PQ = PD*P*Q（行数；2D 时 pd 不参与 → P*Q）。**每个 batch 一份**。
  int64_t j() const { return c * t * r * s; }
  int64_t pq() const { return spatial_dims == 3 ? pd * p * q : p * q; }

  int64_t x_elements() const {
    return spatial_dims == 3 ? batch * c * d * h * w : batch * c * h * w;
  }
  int64_t w_elements() const {
    return spatial_dims == 3 ? k * c * t * r * s : k * c * r * s;
  }
  int64_t y_elements() const {
    return spatial_dims == 3 ? batch * k * pd * p * q : batch * k * p * q;
  }
  // col 缓冲区需要的字节数（每个 batch 一份）。
  int64_t col_bytes() const { return j() * pq() * element_size(); }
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
// 二 b、3D 几何公式（SA-0138 · conv3d 准入；与 im2col_nd_kernel 逐字一致）
// ════════════════════════════════════════════════════════════════════════════
//
// 2D 的公式**一字未动**（上面那一节）；这一节只加 3D 的平行公式。
// 排布约定与 2D 同构（字典序 = GEMM 的 K 维累加顺序 = 直接卷积顺序）：
//   j  = (c*T + t)*R*S + r*S + s      （J = C*T*R*S 列；c 外层 → s 内层）
//   pq = (pd*PH + ph)*PW + pw         （PQ = PD*PH*PW 行）
// 源坐标：id = pd*stride_d + t*dilation_d - pad_d（h/w 同理）。

// 3D：im2col 的列下标 → (c, t, r, s)。
inline bool SplitIm2ColColumn3D(int64_t j, int64_t t_size, int64_t r_size, int64_t s_size,
                                 int64_t* c, int64_t* t, int64_t* r, int64_t* s) {
  if (c == nullptr || t == nullptr || r == nullptr || s == nullptr) {
    return false;
  }
  if (t_size <= 0 || r_size <= 0 || s_size <= 0 || j < 0) {
    return false;
  }
  const int64_t trs = t_size * r_size * s_size;
  *c = j / trs;
  const int64_t rest = j - (*c) * trs;
  const int64_t rs = r_size * s_size;
  *t = rest / rs;
  const int64_t rest2 = rest - (*t) * rs;
  *r = rest2 / s_size;
  *s = rest2 - (*r) * s_size;
  return true;
}

// 3D：im2col 的行下标 → (pd, ph, pw)。
inline bool SplitIm2ColRow3D(int64_t pq_index, int64_t pd_size, int64_t p_size,
                              int64_t q_size, int64_t* pd, int64_t* ph, int64_t* pw) {
  if (pd == nullptr || ph == nullptr || pw == nullptr) {
    return false;
  }
  if (pd_size <= 0 || p_size <= 0 || q_size <= 0 || pq_index < 0) {
    return false;
  }
  const int64_t hw = p_size * q_size;
  *pd = pq_index / hw;
  const int64_t rest = pq_index - (*pd) * hw;
  *ph = rest / q_size;
  *pw = rest - (*ph) * q_size;
  return true;
}

// 3D：X 里的线性下标（行主序 [N][C][D][H][W]）。
//
// ⚠️ 与 im2col_nd_kernel 里的算法逐字一致：(((batch*C + c)*D + d)*H + h)*W + w
inline int64_t XFlatIndex3D(const ConvPlan& plan, int64_t batch, int64_t c, int64_t d,
                             int64_t h, int64_t w) {
  return (((batch * plan.c + c) * plan.d + d) * plan.h + h) * plan.w + w;
}

// 3D：im2col 的**源下标计算**（纯函数；内核与单测共用同一套公式）。
//
//   源坐标：id = pd*stride_d + t*dilation_d - pad_d（h/w 与 2D 同构）
//   越界（任一维落在 X 之外）→ 该元素为 0（padding 的实现）。
//
// 返回 true 表示源在 X 之内；false 表示越界（col 的该元素 = 0）。
inline bool Im2ColSourceIndex3D(const ConvPlan& plan, int64_t c, int64_t t, int64_t r,
                                 int64_t s, int64_t pd, int64_t ph, int64_t pw,
                                 int64_t* out_d, int64_t* out_h, int64_t* out_w) {
  if (out_d == nullptr || out_h == nullptr || out_w == nullptr) {
    return false;
  }
  const int64_t id = pd * plan.stride_d + t * plan.dilation_d - plan.pad_d;
  const int64_t ih = ph * plan.stride_h + r * plan.dilation_h - plan.pad_h;
  const int64_t iw = pw * plan.stride_w + s * plan.dilation_w - plan.pad_w;
  *out_d = id;
  *out_h = ih;
  *out_w = iw;
  return id >= 0 && id < plan.d && ih >= 0 && ih < plan.h && iw >= 0 && iw < plan.w;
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
// SA-0138 新增（3D 准入门；2D 的 Dilation() 一字未动）：
// dilation 向量长度与 spatial_dims 不符 / 3D 下存在非 1 分量。
inline std::string DilationCount(int64_t count) {
  return "dilation_count=" + std::to_string(count);
}
inline std::string Dilation3(int64_t d, int64_t h, int64_t w) {
  return "dilation=" + std::to_string(d) + "," + std::to_string(h) + "," +
         std::to_string(w);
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
// SA-0138：X/W/Y 的 dtype 不一致（混合精度卷积不在受支持子集 → 转发）。
// ⚠️ 与 dtype_<role>=<n> 的分工：后者 = 「某个张量的 dtype 根本不支持」；
//    本理由 = 「三个 dtype 都各自支持，但彼此不一致」。
inline const char* kDtypeMixed = "dtype_mixed";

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
// 判据（任务书 §三，逐条；SA-0138 的扩展以 ★ 标注 —— **只增不减**）：
//   1. 图重建成功且恰好一个卷积算子；
//   2. 没有其它算子（pointwise 等）—— 融合留给 S3；
//   3. mode == CROSS_CORRELATION；
//   4. group == 1（**不用「C 与 K 的整除关系」去猜 group**）；
//   4b. beta == 0；
//   5. ★ spatial_dims ∈ {2,3}（原只收 2）且 dilation 全 1、个数与 spatial_dims 一致；
//   5c. ★ pad/post_padding/filter_stride 长度 == spatial_dims（原只收 2）；
//   6. compute_type == fp32（**SA-0138 未放宽**：bf16/fp16 张量的官方语义
//      就是 fp32 累加；mathPrec 非 fp32 的图宁可转发）；
//   7. ★ 三个张量 dtype ∈ {fp32, fp16, bf16} 且**三者一致**（原只收 fp32）；
//   8. ★ 三个张量维数 == 4（2D）或 5（3D）（原只收 4）；
//   9. 三个张量的内存都连续；
//  10. ★ 输出尺寸与官方公式一致（3D 加查深度维；原只查 H/W）；
//  11. 指针表可用，且 X/W/Y 的 uid 都能查到。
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

  // ── 5. spatial_dims ∈ {2,3} + dilation 全 1（个数与 spatial_dims 一致）──
  //
  // SA-0138（own-conv 准入面扩展）：**2D 分支与 SA-0029 逐字一致**（原因字符串
  // 也不变）；3D 是新增准入面 —— dilation 个数必须与 spatial_dims 一致且全 1
  // （与 2D 的「dilation == {1,1}」同一条款，只是维数不同）。
  // 1D 仍然拒绝：无真实负载（MinerU/Qwen 都是 2D/3D），宁可转发不猜。
  if (op.conv.spatial_dims != 2 && op.conv.spatial_dims != 3) {
    return fail(conv_reason::SpatialDims(op.conv.spatial_dims));
  }
  if (op.conv.spatial_dims == 2) {
    if (op.conv.dilation.size() != 2 || op.conv.dilation[0] != 1 ||
        op.conv.dilation[1] != 1) {
      const int64_t dh = op.conv.dilation.size() > 0 ? op.conv.dilation[0] : -1;
      const int64_t dw = op.conv.dilation.size() > 1 ? op.conv.dilation[1] : -1;
      return fail(conv_reason::Dilation(dh, dw));
    }
  } else {
    if (static_cast<int64_t>(op.conv.dilation.size()) != 3) {
      return fail(
          conv_reason::DilationCount(static_cast<int64_t>(op.conv.dilation.size())));
    }
    if (op.conv.dilation[0] != 1 || op.conv.dilation[1] != 1 ||
        op.conv.dilation[2] != 1) {
      return fail(conv_reason::Dilation3(op.conv.dilation[0], op.conv.dilation[1],
                                          op.conv.dilation[2]));
    }
  }

  // ── 空间维数与数组长度（SA-0138：2 或 3；原只收 2）───────────────────────
  //
  // 2D 分支的条件与 SA-0029 逐字等价（原因字符串也不变）；3D 要求三个数组
  // 长度都是 3。重建侧（cudnn_graph_rebuild.h）已保证 pad/stride/dilation
  // 三者等长（L821），这里再查一次是**防御**（MakeConvPlan 不依赖上游不变量）。
  if (op.conv.spatial_dims == 2) {
    if (op.conv.pre_padding.size() != 2 || op.conv.post_padding.size() != 2 ||
        op.conv.filter_stride.size() != 2) {
      return fail(conv_reason::SpatialDims(op.conv.spatial_dims));
    }
  } else {
    if (op.conv.pre_padding.size() != 3 || op.conv.post_padding.size() != 3 ||
        op.conv.filter_stride.size() != 3) {
      return fail(conv_reason::SpatialDims(op.conv.spatial_dims));
    }
  }

  // ── 计算类型必须是 fp32（SA-0138：**维持严格，一字未放宽**）──────────────
  //
  // 官方可能用 TF32 的引擎（PyTorch 默认 allow_tf32=True）→ 官方结果与我们
  // 的精确 fp32 天然差 ~1e-3。这是**官方精度低于我们**导致的差异，不是缺陷；
  // 容差由 PM 按「官方 vs 官方」的抖动实测确定。
  //
  // ⚠️ SA-0138 的 dtype 扩展（fp16/bf16 张量）**不动这道门**：
  //    bf16/fp16 卷积的官方语义 = 张量是 2 字节、**累加是 fp32**
  //    （mathPrec=CUDNN_DATA_FLOAT，PyTorch/MinerU 实测如此——见 SA-0138 报告
  //    的探针证据）。我们的 WMMA/GEMM 内核累加恰好就是 fp32 → 语义一致。
  //    若某图的 mathPrec 真是 HALF/BFLOAT16（低精度累加）→ 我们的 fp32 累加
  //    **无法忠实复现那个语义** → 宁可转发（「宁可转发，不要差不多对」）。
  if (op.conv.compute_type != DataType::kFloat) {
    return fail(conv_reason::ComputeType(static_cast<int>(op.conv.compute_type)));
  }

  // ── 6/7/8. 三个张量：dtype ∈ {fp32,fp16,bf16} 且一致 · 维数随空间维 · 连续 ──
  //
  // SA-0138 的两处扩展（都是**只增不减**）：
  //   * dtype 准入面：fp32 → {fp32, fp16, bf16}（compute_type 仍是 fp32 ——
  //     即「2 字节张量 + fp32 累加」，与官方 bf16/fp16 卷积同语义）；
  //   * 维数：2D → 4（NCHW）；3D → 5（NCDHW）。
  // ⚠️ **混合 dtype 不在受支持子集**（X/W/Y 必须同型）→ 转发：我们的
  //    im2col+GEMM 链按单一元素类型组织（col 缓冲、GEMM 的 A/B/C/D 同型），
  //    混合精度要逐张量分派 —— 无真实负载，宁可转发。
  const int expected_rank = op.conv.spatial_dims == 3 ? 5 : 4;
  DataType tensor_dtype = DataType::kUnknown;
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
    if (role.desc->dtype != DataType::kFloat &&
        role.desc->dtype != DataType::kHalf &&
        role.desc->dtype != DataType::kBfloat16) {
      return fail(conv_reason::DataType(role.name, static_cast<int>(role.desc->dtype)));
    }
    if (tensor_dtype == DataType::kUnknown) {
      tensor_dtype = role.desc->dtype;
    } else if (role.desc->dtype != tensor_dtype) {
      return fail(conv_reason::kDtypeMixed);
    }
    if (role.desc->dim.size() != static_cast<size_t>(expected_rank)) {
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
  //
  // 2D 分支与 SA-0029 **逐字一致**；3D 分支是平行扩展（SA-0138）。
  // 空间维的索引约定（cuDNN：spatial dims 按 (d, h, w) 排序）：
  //   filter_stride/pre_padding/dilation 的 [0]=深度 [1]=高 [2]=宽。
  ConvPlan result;
  result.spatial_dims = op.conv.spatial_dims;
  result.dtype = tensor_dtype;
  result.batch = x_desc->dim[0];
  result.c = x_desc->dim[1];
  if (op.conv.spatial_dims == 3) {
    // X: [N][C][D][H][W] · W: [K][C][T][R][S] · Y: [N][K][PD][PH][PW]
    result.d = x_desc->dim[2];
    result.h = x_desc->dim[3];
    result.w = x_desc->dim[4];
    result.k = w_desc->dim[0];
    result.t = w_desc->dim[2];
    result.r = w_desc->dim[3];
    result.s = w_desc->dim[4];
    result.pd = y_desc->dim[2];
    result.p = y_desc->dim[3];
    result.q = y_desc->dim[4];
    result.stride_d = op.conv.filter_stride[0];
    result.stride_h = op.conv.filter_stride[1];
    result.stride_w = op.conv.filter_stride[2];
    result.pad_d = op.conv.pre_padding[0];
    result.pad_h = op.conv.pre_padding[1];
    result.pad_w = op.conv.pre_padding[2];
    result.dilation_d = op.conv.dilation[0];
    result.dilation_h = op.conv.dilation[1];
    result.dilation_w = op.conv.dilation[2];
  } else {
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
  }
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
  // SA-0138：3D 加查深度维（同一官方公式，逐维独立）。
  if (op.conv.spatial_dims == 3) {
    const int64_t expected_pd = ConvOutputSize(result.d, result.t, result.stride_d,
                                                result.pad_d, result.dilation_d);
    if (expected_pd <= 0 || expected_pd != result.pd) {
      return fail(conv_reason::kShapeMismatch);
    }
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
  // SA-0138：指针成员是 void*（元素类型由 dtype 决定）—— 这里不再 cast 成
  // float*；执行侧（cudnn_conv_exec.cc）按 dtype 转型。fp32 路径的指针算术
  // 在执行侧按字节偏移显式计算（与旧的 float* 算术逐字节等价）。
  result.x_ptr = x_ptr;
  result.w_ptr = w_ptr;
  result.y_ptr = y_ptr;

  *plan = result;
  if (why != nullptr) {
    why->clear();
  }
  return true;
}

// ════════════════════════════════════════════════════════════════════════════
// 四、摘要（观测用；稳定、单行、可逐字符断言）
// ════════════════════════════════════════════════════════════════════════════

// 形如（2D + fp32 —— **与 SA-0029 逐字节一致**，既有断言不动）：
//   N=1 C=3 H=224 W=224 K=64 R=7 S=7 P=112 Q=112 sh=2 sw=2 ph=3 pw=3
//   dil=1,1 J=147 PQ=12544 alpha=1 beta=0
//
// SA-0138 的扩展字段**只在新增准入面上追加**（2D+fp32 的输出逐字节不变 ——
// 既有消费方/断言零影响）：
//   * 3D 追加：` sd=3 D=<d> T=<t> PD=<pd> stride_d=<n> pad_d=<n> dil_d=<n>`
//     （主段的 P=/Q= 是 PH/PW；深度维在追加段）；
//   * 非 fp32 追加：` dt=fp16` / ` dt=bf16`。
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
  // ── SA-0138 追加段（仅新准入面；2D+fp32 不进这里 → 逐字节不变）──────────
  if (plan.spatial_dims == 3) {
    out += " sd=3";
    out += " D=" + std::to_string(plan.d);
    out += " T=" + std::to_string(plan.t);
    out += " PD=" + std::to_string(plan.pd);
    out += " stride_d=" + std::to_string(plan.stride_d);
    out += " pad_d=" + std::to_string(plan.pad_d);
    out += " dil_d=" + std::to_string(plan.dilation_d);
  }
  if (plan.dtype != DataType::kFloat) {
    out += " dt=";
    out += ConvDataTypeName(plan.dtype);
  }
  return out;
}

}  // namespace cudnn
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUDNN_CUDNN_CONV_PLAN_H_
