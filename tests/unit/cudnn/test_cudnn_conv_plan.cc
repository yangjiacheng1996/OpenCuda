// OpenCuda · 单元测试 · cuDNN「自己算卷积」的纯逻辑
//
// 任务：T-m3-cudnn-conv-own · SA-0029
//
// ── 这个文件测什么 ──────────────────────────────────────────────────────────
//
// 被测对象是 src/libcudart/cudnn/cudnn_conv_plan.h（**纯逻辑，不依赖 cuDNN**）：
//
//   1. MakeConvPlan() 对**合法**图给出正确的几何（P/Q/J/PQ）与设备指针；
//   2. 输出尺寸公式与官方一致；**不一致就拒绝**（不自己算）；
//   3. **每一条拒绝理由各一例**（other_ops / mode / dilation / dtype /
//      ndim / 连续性 / 指针缺失 / group / conv_ops 个数 …）；
//   4. **im2col 下标正确性**（本任务最重要的一条）：把 im2col 的索引计算
//      抽成纯函数后，在单测里用它实现「CPU 版 im2col + 朴素 GEMM」，
//      与「朴素直接卷积」在随机小张量上**逐元素比对（容差 0）**；
//   5. alpha / beta 传递正确（beta=0 与 beta=1 两例）。
//
// CPU 参考实现在 cudnn_conv_reference.h（与真跑 GPU 的那个测试共用）。
//
// ── 为什么容差可以是 0 ──────────────────────────────────────────────────────
//
// 因为两条路径的**浮点运算顺序逐字相同**：
//   * 直接卷积按 (c, r, s) 字典序累加；
//   * im2col + GEMM 按 j = c*R*S + r*S + s 累加 —— j 的字典序就是 (c,r,s)
//     的字典序；
//   * 越界位置的贡献都是 `0.0f * w`（不是「跳过」）→ 运算次数与顺序一致。
// → 两条路径**逐位相同**，容差 0 是有意义的断言（不是「差不多」）。
//
// ⚠️ 本文件**不**测「真的在 GPU 上跑 im2col + GEMM」—— 那在
//    test_cudnn_conv_gpu.cc（同一个目录）。

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "cudnn_conv_reference.h"
#include "libcudart/cudnn/cudnn_conv_plan.h"
#include "libcudart/cudnn/cudnn_conv_stream.h"
#include "libcudart/cudnn/cudnn_graph_rebuild.h"
#include "test_framework.h"

namespace {

using opencuda::cudnn::ConvPlan;
using opencuda::cudnn::MakeConvPlan;
using opencuda::cudnn::RebuiltGraph;
using opencuda::cudnn::RebuildFromPlanJson;
using opencuda::cudnn::RebuildResult;
using opencuda::cudnn::TensorDesc;

using opencuda::cudnn_test::ConvRandomValues;
using opencuda::cudnn_test::ConvShape;
using opencuda::cudnn_test::OfficialOutputSize;
using opencuda::cudnn_test::ReferenceDirectConv;
using opencuda::cudnn_test::ReferenceIm2ColThenGemm;

// ── 造一份「像官方 plan JSON」的东西 ────────────────────────────────────────
//
// 字段名与 schemaVersion 4 的官方格式**逐字一致**（见 docs/cudnn-profile.md
// 附录 F.4.2 的实测形状）—— 不是我们自己发明的格式。
struct ConvSpec {
  int64_t n = 1, c = 3, h = 7, wid = 7;
  int64_t k = 2, r = 3, s = 3;
  int64_t pad_h = 0, pad_w = 0;
  int64_t stride_h = 1, stride_w = 1;
  int64_t dil_h = 1, dil_w = 1;
  float alpha = 1.0f;
  float beta = 0.0f;
  const char* mode = "CUDNN_CROSS_CORRELATION";
  const char* dtype = "CUDNN_DATA_FLOAT";
  int64_t group = 1;
  bool pointwise = false;      // 图里多一个 pointwise 算子
  int conv_nodes = 1;          // 卷积算子的个数
  bool break_x_stride = false; // X 的 stride 不连续
  bool break_x_rank = false;   // X 是 3 维
  bool break_w_dtype = false;  // W 是 fp16
  int64_t uid_x = 120, uid_w = 119, uid_y = 121;
};

std::string IntArray(const std::vector<int64_t>& values) {
  std::string out = "[";
  for (size_t i = 0; i < values.size(); ++i) {
    if (i != 0) {
      out.push_back(',');
    }
    out += std::to_string(values[i]);
  }
  out.push_back(']');
  return out;
}

std::string TensorJson(const std::string& name, const char* dtype,
                        const std::vector<int64_t>& dim,
                        const std::vector<int64_t>& stride) {
  std::string out = "{\"name\":\"" + name + "\"";
  out += ",\"dataType\":\"" + std::string(dtype) + "\"";
  out += ",\"dim\":" + IntArray(dim);
  out += ",\"stride\":" + IntArray(stride);
  out += ",\"isVirtual\":false,\"isByValue\":false,\"vectCount\":1,\"vectDim\":-1";
  out += ",\"ptrAlignment\":32,\"reordering\":\"CUDNN_TENSOR_REORDERING_NONE\"}";
  return out;
}

// 造 plan JSON。p/q 给定时**覆盖**官方的输出尺寸（用来测「尺寸对不上就拒绝」）。
std::string MakePlanJson(const ConvSpec& spec, int64_t p_override = -1,
                          int64_t q_override = -1) {
  const int64_t p = OfficialOutputSize(spec.h, spec.r, spec.stride_h, spec.pad_h, spec.dil_h);
  const int64_t q =
      OfficialOutputSize(spec.wid, spec.s, spec.stride_w, spec.pad_w, spec.dil_w);
  const int64_t out_p = p_override >= 0 ? p_override : p;
  const int64_t out_q = q_override >= 0 ? q_override : q;

  // X：[n][c][h][wid]，连续时 stride = [c*h*wid, h*wid, wid, 1]
  std::vector<int64_t> x_dim;
  std::vector<int64_t> x_stride;
  if (spec.break_x_rank) {
    x_dim = {spec.n, spec.c, spec.h};
    x_stride = {spec.c * spec.h, spec.h, 1};
  } else {
    x_dim = {spec.n, spec.c, spec.h, spec.wid};
    x_stride = {spec.c * spec.h * spec.wid, spec.h * spec.wid, spec.wid, 1};
    if (spec.break_x_stride) {
      // 让 stride[1] 大于「下一维的乘积」→ **不连续**。
      x_stride[1] = spec.h * spec.wid * 2;
    }
  }

  std::string out = "{\"cudnnVersion\":92400,\"schemaVersion\":4,\"operationGraph\":{";
  out += "\"finalizeMode\":\"CONV_FORWARD\",\"tensors\":[";
  out += TensorJson(std::to_string(spec.uid_w),
                    spec.break_w_dtype ? "CUDNN_DATA_HALF" : spec.dtype,
                    {spec.k, spec.c, spec.r, spec.s},
                    {spec.c * spec.r * spec.s, spec.r * spec.s, spec.s, 1});
  out += ",";
  out += TensorJson(std::to_string(spec.uid_x), spec.dtype, x_dim, x_stride);
  out += ",";
  out += TensorJson(std::to_string(spec.uid_y), spec.dtype,
                    {spec.n, spec.k, out_p, out_q},
                    {spec.k * out_p * out_q, out_p * out_q, out_q, 1});
  out += "],\"nodes\":[";
  for (int node = 0; node < spec.conv_nodes; ++node) {
    if (node != 0) {
      out += ",";
    }
    out += "{\"operation\":\"CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR\"";
    out += ",\"mode\":\"" + std::string(spec.mode) + "\"";
    out += ",\"mathPrec\":\"CUDNN_DATA_FLOAT\"";
    out += ",\"alpha\":" + std::to_string(static_cast<double>(spec.alpha));
    out += ",\"beta\":" + std::to_string(static_cast<double>(spec.beta));
    out += ",\"pad\":" + IntArray({spec.pad_h, spec.pad_w});
    out += ",\"stride\":" + IntArray({spec.stride_h, spec.stride_w});
    out += ",\"dilation\":" + IntArray({spec.dil_h, spec.dil_w});
    if (spec.group != 1) {
      out += ",\"group\":" + std::to_string(spec.group);
    }
    out += ",\"X\":\"" + std::to_string(spec.uid_x) + "\"";
    out += ",\"W\":\"" + std::to_string(spec.uid_w) + "\"";
    out += ",\"Y\":\"" + std::to_string(spec.uid_y) + "\"";
    out += "}";
  }
  if (spec.pointwise) {
    out += ",{\"operation\":\"CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR\"";
    out += ",\"mode\":\"CUDNN_POINTWISE_MUL\"}";
  }
  out += "]},\"engine\":{\"engineId\":28}}";
  return out;
}

// 造一份「指针表齐备」的图（uid → 设备地址）。
RebuiltGraph MakeGraph(const std::string& json, bool pointers_available = true,
                        bool omit_y = false) {
  RebuiltGraph graph;
  const RebuildResult result = RebuildFromPlanJson(json, &graph);
  (void)result;
  if (!pointers_available) {
    return graph;
  }
  static int x_storage = 0;
  static int w_storage = 0;
  static int y_storage = 0;
  graph.pointers.available = true;
  graph.pointers.unique_ids = {119, 120};
  graph.pointers.data_pointers = {&w_storage, &x_storage};
  if (!omit_y) {
    graph.pointers.unique_ids.push_back(121);
    graph.pointers.data_pointers.push_back(&y_storage);
  }
  graph.pointers.workspace = nullptr;
  return graph;
}

}  // namespace

// ── 1. 合法图：几何正确 ────────────────────────────────────────────────────

TEST(CudnnConvPlan, AcceptsPlainConvolution) {
  ConvSpec spec;
  spec.n = 1;
  spec.c = 3;
  spec.h = 7;
  spec.wid = 7;
  spec.k = 2;
  spec.r = 3;
  spec.s = 3;
  spec.pad_h = 1;
  spec.pad_w = 1;
  spec.stride_h = 1;
  spec.stride_w = 1;

  const RebuiltGraph graph = MakeGraph(MakePlanJson(spec));
  ConvPlan plan;
  std::string why;
  ASSERT_TRUE(MakeConvPlan(graph, &plan, &why));

  EXPECT_EQ(plan.batch, 1LL);
  EXPECT_EQ(plan.c, 3LL);
  EXPECT_EQ(plan.h, 7LL);
  EXPECT_EQ(plan.w, 7LL);
  EXPECT_EQ(plan.k, 2LL);
  EXPECT_EQ(plan.r, 3LL);
  EXPECT_EQ(plan.s, 3LL);
  EXPECT_EQ(plan.p, 7LL);   // (7 + 2 - 3) / 1 + 1
  EXPECT_EQ(plan.q, 7LL);
  EXPECT_EQ(plan.j(), 27LL);   // C*R*S
  EXPECT_EQ(plan.pq(), 49LL);  // P*Q
  EXPECT_EQ(plan.alpha, 1.0f);
  EXPECT_EQ(plan.beta, 0.0f);
  EXPECT_TRUE(plan.x_ptr != nullptr);
  EXPECT_TRUE(plan.w_ptr != nullptr);
  EXPECT_TRUE(plan.y_ptr != nullptr);
  EXPECT_TRUE(why.empty());
}

TEST(CudnnConvPlan, AcceptsStrideTwo) {
  // ResNet-50 的第一个卷积：(1,3,224,224) → Conv2d(3,64,7,stride=2,padding=3)
  ConvSpec spec;
  spec.n = 1;
  spec.c = 3;
  spec.h = 224;
  spec.wid = 224;
  spec.k = 64;
  spec.r = 7;
  spec.s = 7;
  spec.pad_h = 3;
  spec.pad_w = 3;
  spec.stride_h = 2;
  spec.stride_w = 2;

  const RebuiltGraph graph = MakeGraph(MakePlanJson(spec));
  ConvPlan plan;
  std::string why;
  ASSERT_TRUE(MakeConvPlan(graph, &plan, &why));
  EXPECT_EQ(plan.p, 112LL);
  EXPECT_EQ(plan.q, 112LL);
  EXPECT_EQ(plan.j(), 147LL);     // 3*7*7
  EXPECT_EQ(plan.pq(), 12544LL);  // 112*112
  EXPECT_EQ(plan.stride_h, 2LL);
  EXPECT_EQ(plan.pad_h, 3LL);
}

TEST(CudnnConvPlan, AcceptsStrideSixteen) {
  // ViT-B/16 的 patch embedding：Conv2d(3,768,16,stride=16,padding=0)
  ConvSpec spec;
  spec.n = 1;
  spec.c = 3;
  spec.h = 224;
  spec.wid = 224;
  spec.k = 768;
  spec.r = 16;
  spec.s = 16;
  spec.pad_h = 0;
  spec.pad_w = 0;
  spec.stride_h = 16;
  spec.stride_w = 16;

  const RebuiltGraph graph = MakeGraph(MakePlanJson(spec));
  ConvPlan plan;
  std::string why;
  ASSERT_TRUE(MakeConvPlan(graph, &plan, &why));
  EXPECT_EQ(plan.p, 14LL);  // (224 - 16) / 16 + 1
  EXPECT_EQ(plan.q, 14LL);
  EXPECT_EQ(plan.j(), 768LL);  // 3*16*16
  EXPECT_EQ(plan.pq(), 196LL);  // 14*14
  EXPECT_EQ(plan.stride_h, 16LL);
  EXPECT_EQ(plan.pad_h, 0LL);
}

TEST(CudnnConvPlan, AcceptsPaddingZeroAndThree) {
  // pad=0 与 pad=3 各一例（实测出现过的集合）。
  for (int64_t pad : {0, 3}) {
    ConvSpec spec;
    spec.c = 4;
    spec.h = 9;
    spec.wid = 9;
    spec.k = 5;
    spec.r = 3;
    spec.s = 3;
    spec.pad_h = pad;
    spec.pad_w = pad;
    spec.stride_h = 1;
    spec.stride_w = 1;

    const RebuiltGraph graph = MakeGraph(MakePlanJson(spec));
    ConvPlan plan;
    std::string why;
    ASSERT_TRUE(MakeConvPlan(graph, &plan, &why));
    EXPECT_EQ(plan.pad_h, pad);
    EXPECT_EQ(plan.pad_w, pad);
    EXPECT_EQ(plan.p, 9 + 2 * pad - 3 + 1);
    EXPECT_EQ(plan.q, 9 + 2 * pad - 3 + 1);
  }
}

TEST(CudnnConvPlan, AcceptsBatchGreaterThanOne) {
  ConvSpec spec;
  spec.n = 4;
  spec.c = 2;
  spec.h = 5;
  spec.wid = 6;
  spec.k = 3;
  spec.r = 2;
  spec.s = 2;
  spec.pad_h = 1;
  spec.pad_w = 1;

  const RebuiltGraph graph = MakeGraph(MakePlanJson(spec));
  ConvPlan plan;
  std::string why;
  ASSERT_TRUE(MakeConvPlan(graph, &plan, &why));
  EXPECT_EQ(plan.batch, 4LL);
  EXPECT_EQ(plan.p, 6LL);
  EXPECT_EQ(plan.q, 7LL);
}

// ── 2. 输出尺寸与官方不一致 → 拒绝 ─────────────────────────────────────────

TEST(CudnnConvPlan, RejectsOutputSizeMismatch) {
  ConvSpec spec;
  spec.c = 3;
  spec.h = 8;
  spec.wid = 8;
  spec.k = 2;
  spec.r = 3;
  spec.s = 3;
  spec.pad_h = 1;
  spec.pad_w = 1;
  spec.stride_h = 1;
  spec.stride_w = 1;

  // 官方的 P 应该是 8 + 2 - 3 + 1 = 8；这里故意写成 7。
  const RebuiltGraph graph = MakeGraph(MakePlanJson(spec, 7, 8));
  ConvPlan plan;
  std::string why;
  EXPECT_FALSE(MakeConvPlan(graph, &plan, &why));
  EXPECT_STR_EQ(why, "shape_mismatch");
}

TEST(CudnnConvPlan, OutputSizeFormulaMatchesOfficial) {
  // 公式本身与官方一致（多组形状）。
  struct Case {
    int64_t input, filter, stride, pad, dilation, expected;
  };
  const Case cases[] = {
      {224, 7, 2, 3, 1, 112},   // ResNet-50 stem
      {224, 16, 16, 0, 1, 14},  // ViT-B/16 patch embedding
      {56, 3, 1, 1, 1, 56},     // ResNet-50 3x3
      {56, 1, 1, 0, 1, 56},     // 1x1
      {7, 3, 2, 1, 1, 4},       // stride 2 + padding
      {8, 3, 1, 0, 1, 6},       // 无 padding
      {9, 3, 1, 3, 1, 13},      // pad 3
  };
  for (const Case& c : cases) {
    EXPECT_EQ(opencuda::cudnn::ConvOutputSize(c.input, c.filter, c.stride, c.pad,
                                               c.dilation),
              c.expected);
  }
  // 分子为负 → 0（非法），不能靠整数除法向零取整蒙混过去。
  EXPECT_EQ(opencuda::cudnn::ConvOutputSize(2, 5, 1, 0, 1), 0LL);
}

// ── 3. 每一条拒绝理由各一例 ────────────────────────────────────────────────

TEST(CudnnConvPlan, RejectsOtherOps) {
  ConvSpec spec;
  spec.pointwise = true;  // 图里有 pointwise → 融合留给 S3
  const RebuiltGraph graph = MakeGraph(MakePlanJson(spec));
  ConvPlan plan;
  std::string why;
  EXPECT_FALSE(MakeConvPlan(graph, &plan, &why));
  EXPECT_STR_EQ(why, "other_ops=1");
}

TEST(CudnnConvPlan, RejectsNonCrossCorrelation) {
  ConvSpec spec;
  spec.mode = "CUDNN_CONVOLUTION";
  const RebuiltGraph graph = MakeGraph(MakePlanJson(spec));
  ConvPlan plan;
  std::string why;
  EXPECT_FALSE(MakeConvPlan(graph, &plan, &why));
  EXPECT_STR_EQ(why, "mode=0");
}

TEST(CudnnConvPlan, RejectsDilationOtherThanOne) {
  ConvSpec spec;
  spec.dil_h = 2;
  spec.dil_w = 2;
  const RebuiltGraph graph = MakeGraph(MakePlanJson(spec));
  ConvPlan plan;
  std::string why;
  EXPECT_FALSE(MakeConvPlan(graph, &plan, &why));
  EXPECT_STR_EQ(why, "dilation=2,2");
}

TEST(CudnnConvPlan, RejectsMixedDtypeTensor) {
  // SA-0138：fp16 已在准入面内 —— 但 X/W/Y 必须**同型**。
  // W=fp16 而 X/Y=fp32 → 混合精度不在受支持子集 → 转发。
  // ⚠️ 原因字符串从 SA-0029 的 "dtype_w=2" 变为 "dtype_mixed"：fp16 本身
  //    不再「不受支持」，拒绝点移到一致性检查（转发结果不变，观测更精确）。
  ConvSpec spec;
  spec.break_w_dtype = true;  // W 是 fp16
  const RebuiltGraph graph = MakeGraph(MakePlanJson(spec));
  ConvPlan plan;
  std::string why;
  EXPECT_FALSE(MakeConvPlan(graph, &plan, &why));
  EXPECT_STR_EQ(why, "dtype_mixed");
}

TEST(CudnnConvPlan, RejectsUnsupportedDtypeEvenAlone) {
  // 准入面之外的 dtype（fp64）→ 与 SA-0029 同款原因格式（dtype_<role>=<n>）。
  // X/Y=fp64、W=fp64 → 三者同型但都不在 {fp32,fp16,bf16} → x 先拒。
  ConvSpec spec;
  spec.dtype = "CUDNN_DATA_DOUBLE";
  const RebuiltGraph graph = MakeGraph(MakePlanJson(spec));
  ConvPlan plan;
  std::string why;
  EXPECT_FALSE(MakeConvPlan(graph, &plan, &why));
  EXPECT_STR_EQ(why, "dtype_x=1");
}

TEST(CudnnConvPlan, RejectsNonFourDimensionalTensor) {
  ConvSpec spec;
  spec.break_x_rank = true;  // X 是 3 维
  const RebuiltGraph graph = MakeGraph(MakePlanJson(spec));
  ConvPlan plan;
  std::string why;
  EXPECT_FALSE(MakeConvPlan(graph, &plan, &why));
  EXPECT_STR_EQ(why, "ndim_x=3");
}

TEST(CudnnConvPlan, RejectsNonContiguousTensor) {
  ConvSpec spec;
  spec.break_x_stride = true;  // X 的 stride 不连续
  const RebuiltGraph graph = MakeGraph(MakePlanJson(spec));
  ConvPlan plan;
  std::string why;
  EXPECT_FALSE(MakeConvPlan(graph, &plan, &why));
  EXPECT_STR_EQ(why, "stride_not_contiguous");
}

TEST(CudnnConvPlan, RejectsMissingPointer) {
  ConvSpec spec;
  const RebuiltGraph graph = MakeGraph(MakePlanJson(spec), /*pointers_available=*/true,
                                       /*omit_y=*/true);
  ConvPlan plan;
  std::string why;
  EXPECT_FALSE(MakeConvPlan(graph, &plan, &why));
  EXPECT_STR_EQ(why, "ptr_missing");
}

TEST(CudnnConvPlan, RejectsUnavailablePointerTable) {
  ConvSpec spec;
  const RebuiltGraph graph = MakeGraph(MakePlanJson(spec), /*pointers_available=*/false);
  ConvPlan plan;
  std::string why;
  EXPECT_FALSE(MakeConvPlan(graph, &plan, &why));
  EXPECT_STR_EQ(why, "ptr_unavailable");
}

TEST(CudnnConvPlan, RejectsGroupCountOtherThanOne) {
  ConvSpec spec;
  spec.group = 2;
  const RebuiltGraph graph = MakeGraph(MakePlanJson(spec));
  ConvPlan plan;
  std::string why;
  EXPECT_FALSE(MakeConvPlan(graph, &plan, &why));
  EXPECT_STR_EQ(why, "group=2");
}

TEST(CudnnConvPlan, RejectsMultipleConvOps) {
  ConvSpec spec;
  spec.conv_nodes = 2;
  const RebuiltGraph graph = MakeGraph(MakePlanJson(spec));
  ConvPlan plan;
  std::string why;
  EXPECT_FALSE(MakeConvPlan(graph, &plan, &why));
  EXPECT_STR_EQ(why, "conv_ops=2");
}

TEST(CudnnConvPlan, RejectsEmptyGraph) {
  RebuiltGraph graph;
  ConvPlan plan;
  std::string why;
  EXPECT_FALSE(MakeConvPlan(graph, &plan, &why));
  EXPECT_STR_EQ(why, "conv_ops=0");
}

// ── 4. im2col 下标正确性（本任务最重要的一条）─────────────────────────────

TEST(CudnnConvPlan, Im2ColThenGemmMatchesDirectConvolution) {
  // 全组合扫描：N=1..2 · C=1..3 · H=W=3..7 · K=1..4 · R=S=1..3 ·
  //             stride∈{1,2} · pad∈{0,1}
  //
  // 容差 **0**（逐位相同）—— 两条路径的浮点运算顺序逐字一致（见文件头）。
  int cases = 0;
  for (int64_t n = 1; n <= 2; ++n) {
    for (int64_t c = 1; c <= 3; ++c) {
      for (int64_t hw = 3; hw <= 7; ++hw) {
        for (int64_t k = 1; k <= 4; ++k) {
          for (int64_t rs = 1; rs <= 3; ++rs) {
            for (int64_t stride = 1; stride <= 2; ++stride) {
              for (int64_t pad = 0; pad <= 1; ++pad) {
                ConvShape shape;
                shape.n = n;
                shape.c = c;
                shape.h = hw;
                shape.wid = hw;
                shape.k = k;
                shape.r = rs;
                shape.s = rs;
                shape.sh = stride;
                shape.sw = stride;
                shape.ph = pad;
                shape.pw = pad;
                shape.alpha = 1.0f;
                shape.beta = 0.0f;
                shape.p = OfficialOutputSize(hw, rs, stride, pad, 1);
                shape.q = shape.p;
                if (shape.p <= 0) {
                  continue;
                }

                const std::vector<float> x =
                    ConvRandomValues(static_cast<size_t>(n * c * hw * hw), 0x1234u + cases);
                const std::vector<float> w =
                    ConvRandomValues(static_cast<size_t>(k * c * rs * rs), 0x9876u + cases);
                const std::vector<float> y_old = ConvRandomValues(
                    static_cast<size_t>(n * k * shape.p * shape.q), 0x4242u + cases);

                const std::vector<float> direct = ReferenceDirectConv(x, w, y_old, shape);
                const std::vector<float> via_gemm =
                    ReferenceIm2ColThenGemm(x, w, y_old, shape);

                ASSERT_EQ(direct.size(), via_gemm.size());
                for (size_t i = 0; i < direct.size(); ++i) {
                  if (direct[i] != via_gemm[i]) {
                    std::fprintf(stderr,
                                 "    FAIL shape N=%lld C=%lld HW=%lld K=%lld RS=%lld "
                                 "stride=%lld pad=%lld index=%zu: direct=%.9g gemm=%.9g\n",
                                 static_cast<long long>(n), static_cast<long long>(c),
                                 static_cast<long long>(hw), static_cast<long long>(k),
                                 static_cast<long long>(rs), static_cast<long long>(stride),
                                 static_cast<long long>(pad), i,
                                 static_cast<double>(direct[i]),
                                 static_cast<double>(via_gemm[i]));
                    ++opencuda::test::CurrentFailures();
                    break;
                  }
                }
                ++cases;
              }
            }
          }
        }
      }
    }
  }
  // 组合数下限（防止「循环体被改空了」这种无声退化）。
  EXPECT_TRUE(cases > 1000);
}

TEST(CudnnConvPlan, Im2ColIndexMatchesSourceFormula) {
  // 单点核对：im2col 的源坐标必须逐字等于任务书 §二的公式。
  ConvShape shape;
  shape.n = 1;
  shape.c = 2;
  shape.h = 5;
  shape.wid = 5;
  shape.k = 1;
  shape.r = 3;
  shape.s = 3;
  shape.p = 5;
  shape.q = 5;
  shape.sh = 2;
  shape.sw = 2;
  shape.ph = 1;
  shape.pw = 1;

  const ConvPlan plan = opencuda::cudnn_test::MakePlanFromShape(shape);

  // j = c*R*S + r*S + s ；pq = p*Q + q
  for (int64_t j = 0; j < plan.j(); ++j) {
    for (int64_t index = 0; index < plan.pq(); ++index) {
      int64_t c = 0, r = 0, s = 0, p = 0, q = 0, ih = 0, iw = 0;
      // 返回值 = 「源是否在 X 之内」（越界即 padding 区）。
      const bool in_bounds = opencuda::cudnn::Im2ColSourceIndex(plan, j, index, &c, &r, &s,
                                                               &p, &q, &ih, &iw);
      EXPECT_EQ(c, j / (plan.r * plan.s));
      EXPECT_EQ(r, (j % (plan.r * plan.s)) / plan.s);
      EXPECT_EQ(s, j % plan.s);
      EXPECT_EQ(p, index / plan.q);
      EXPECT_EQ(q, index % plan.q);
      // 源坐标必须逐字等于任务书 §二的公式。
      EXPECT_EQ(ih, p * plan.stride_h + r - plan.pad_h);
      EXPECT_EQ(iw, q * plan.stride_w + s - plan.pad_w);
      const bool expected_in_bounds = ih >= 0 && ih < plan.h && iw >= 0 && iw < plan.w;
      EXPECT_EQ(in_bounds, expected_in_bounds);
    }
  }
}

TEST(CudnnConvPlan, Im2ColOutOfBoundsIsZero) {
  // 越界（padding 区）必须是 0，而不是「读到了别处的内存」。
  ConvShape shape;
  shape.n = 1;
  shape.c = 1;
  shape.h = 3;
  shape.wid = 3;
  shape.k = 1;
  shape.r = 3;
  shape.s = 3;
  shape.p = 3;
  shape.q = 3;
  shape.sh = 1;
  shape.sw = 1;
  shape.ph = 1;
  shape.pw = 1;

  const ConvPlan plan = opencuda::cudnn_test::MakePlanFromShape(shape);

  // 角上 (p=0,q=0) → 源 (-1,-1) → 越界 → 0
  int64_t ih = 0, iw = 0;
  EXPECT_FALSE(opencuda::cudnn::Im2ColSourceIndex(plan, 0, 0, &ih, &iw));
  EXPECT_EQ(ih, -1LL);
  EXPECT_EQ(iw, -1LL);
  // 中心 (p=1,q=1) → 源 (0,0) → 在界内
  EXPECT_TRUE(opencuda::cudnn::Im2ColSourceIndex(plan, 0, 1 * plan.q + 1, &ih, &iw));
  EXPECT_EQ(ih, 0LL);
  EXPECT_EQ(iw, 0LL);
}

// ── 5. alpha / beta ─────────────────────────────────────────────────────────

TEST(CudnnConvPlan, AlphaAndBetaArePropagated) {
  // 受支持子集要求 **beta == 0**（见 RejectsNonZeroBeta）→ 这里只验
  // beta == 0 时 alpha / beta 都**如实**传到规划里。
  ConvSpec spec;
  spec.alpha = 2.0f;
  spec.beta = 0.0f;
  const RebuiltGraph graph = MakeGraph(MakePlanJson(spec));
  ConvPlan plan;
  std::string why;
  ASSERT_TRUE(MakeConvPlan(graph, &plan, &why));
  EXPECT_EQ(plan.alpha, 2.0f);
  EXPECT_EQ(plan.beta, 0.0f);
}

TEST(CudnnConvPlan, RejectsNonZeroBeta) {
  // beta != 0 → **不自己算**，直接转发官方（PM 验收修正 2）。
  //
  // 理由：官方卷积的语义是 `Y = alpha*conv + beta*Y_old`（in-place 累加）。
  // 若我们算到一半失败再回退转发，官方会把 `beta*Y_old` **再叠一次**
  // —— 我们写进 Y 的那部分已经被当成了 Y_old → Y 被污染且无法察觉。
  // → 「可能算错」不如「转发官方（正确）」。
  //
  // 实测三大框架的卷积 beta = 0 → 这条判据不影响它们的流量。
  ConvSpec spec;
  spec.alpha = 1.0f;
  spec.beta = 1.0f;
  const RebuiltGraph graph = MakeGraph(MakePlanJson(spec));
  ConvPlan plan;
  std::string why;
  EXPECT_FALSE(MakeConvPlan(graph, &plan, &why));
  EXPECT_STR_EQ(why, "beta_unsupported");
}

TEST(CudnnConvPlan, BetaAccumulationMatchesDirectConvolution) {
  // beta=1（in-place 累加）时，im2col+GEMM 路径也要与直接卷积逐位相同。
  //
  // ⚠️ 这条测的是**内核链的能力**（GEMM 的 `C == D` in-place 语义），
  //    **不是**生产路径的可达性 —— 生产路径已把 `beta != 0` 判为不支持
  //    （见 RejectsNonZeroBeta）→ 那一律转发官方。
  for (float beta : {0.0f, 1.0f}) {
    for (float alpha : {1.0f, 0.5f}) {
      ConvShape shape;
      shape.n = 2;
      shape.c = 2;
      shape.h = 5;
      shape.wid = 6;
      shape.k = 3;
      shape.r = 3;
      shape.s = 2;
      shape.sh = 2;
      shape.sw = 1;
      shape.ph = 1;
      shape.pw = 0;
      shape.alpha = alpha;
      shape.beta = beta;
      shape.p = OfficialOutputSize(shape.h, shape.r, shape.sh, shape.ph, 1);
      shape.q = OfficialOutputSize(shape.wid, shape.s, shape.sw, shape.pw, 1);

      const std::vector<float> x =
          ConvRandomValues(static_cast<size_t>(shape.n * shape.c * shape.h * shape.wid), 7u);
      const std::vector<float> w =
          ConvRandomValues(static_cast<size_t>(shape.k * shape.c * shape.r * shape.s), 11u);
      const std::vector<float> y_old = ConvRandomValues(
          static_cast<size_t>(shape.n * shape.k * shape.p * shape.q), 13u);

      const std::vector<float> direct = ReferenceDirectConv(x, w, y_old, shape);
      const std::vector<float> via_gemm = ReferenceIm2ColThenGemm(x, w, y_old, shape);
      ASSERT_EQ(direct.size(), via_gemm.size());
      for (size_t i = 0; i < direct.size(); ++i) {
        EXPECT_TRUE(direct[i] == via_gemm[i]);
      }
    }
  }
}

// ── 7. 流的三态判据（PM 验收修正 1）─────────────────────────────────────────
//
// 判据在 src/libcudart/cudnn/cudnn_conv_stream.h（纯函数、header-only）。
//
// ⚠️ **三条必须分清**：
//   * getter 成功且返回**非空** → 用那条流，**不**同步；
//   * getter 成功且返回 **nullptr** → 那是 **legacy 默认流** → 用默认流，
//     **不**同步（官方在同一 handle 上也是异步的 → 不同步才与官方一致）；
//   * getter **失败**（符号解析不到 / 返回错误）→ **真兜底** → 默认流 +
//     **返回前同步**（否则框架可能在别的流上读还没算完的结果）。

TEST(CudnnConvStream, SpecificStreamIsUsedWithoutSync) {
  // getter 成功且返回**具体流** → 用它，不同步。
  int fake_stream = 0;
  const opencuda::cudnn::StreamChoice choice = opencuda::cudnn::DecideStream(
      /*getter_ok=*/true, reinterpret_cast<void*>(&fake_stream));
  EXPECT_TRUE(choice.decision == opencuda::cudnn::StreamDecision::kUseSpecificStream);
  EXPECT_TRUE(choice.stream == reinterpret_cast<void*>(&fake_stream));
  EXPECT_FALSE(choice.need_sync);
}

TEST(CudnnConvStream, NullStreamMeansLegacyDefaultAndDoesNotSync) {
  // getter 成功但返回 nullptr → **legacy 默认流** → 用默认流，**不**同步。
  //
  // ⚠️ 这条是 PM 验收修正 1 的核心：**nullptr 不是「拿不到流」**。
  //    同步会把官方的异步语义破坏掉（每次卷积都等一次），而且没必要 ——
  //    legacy 默认流与其它 blocking 流之间本来就有隐式同步语义，
  //    而框架在这个场景下用的就是默认流。
  const opencuda::cudnn::StreamChoice choice =
      opencuda::cudnn::DecideStream(/*getter_ok=*/true, /*handle_stream=*/nullptr);
  EXPECT_TRUE(choice.decision == opencuda::cudnn::StreamDecision::kUseDefaultStream);
  EXPECT_TRUE(choice.stream == nullptr);
  EXPECT_FALSE(choice.need_sync);
}

TEST(CudnnConvStream, UnavailableStreamFallsBackAndSyncs) {
  // getter **失败** → 真兜底 → 默认流 + 返回前同步。
  const opencuda::cudnn::StreamChoice choice =
      opencuda::cudnn::DecideStream(/*getter_ok=*/false, /*handle_stream=*/nullptr);
  EXPECT_TRUE(choice.decision == opencuda::cudnn::StreamDecision::kFallbackAndSync);
  EXPECT_TRUE(choice.stream == nullptr);
  EXPECT_TRUE(choice.need_sync);
}

TEST(CudnnConvStream, FailedGetterWithNonNullStreamStillFallsBack) {
  // getter 失败时**不**信任它返回的指针（哪怕非空）→ 仍然真兜底。
  int fake_stream = 0;
  const opencuda::cudnn::StreamChoice choice = opencuda::cudnn::DecideStream(
      /*getter_ok=*/false, reinterpret_cast<void*>(&fake_stream));
  EXPECT_TRUE(choice.decision == opencuda::cudnn::StreamDecision::kFallbackAndSync);
  EXPECT_TRUE(choice.stream == nullptr);
  EXPECT_TRUE(choice.need_sync);
}

// ── 6. 摘要 ─────────────────────────────────────────────────────────────────
TEST(CudnnConvPlan, SummaryIsStable) {
  ConvSpec spec;
  spec.n = 1;
  spec.c = 3;
  spec.h = 224;
  spec.wid = 224;
  spec.k = 64;
  spec.r = 7;
  spec.s = 7;
  spec.pad_h = 3;
  spec.pad_w = 3;
  spec.stride_h = 2;
  spec.stride_w = 2;

  const RebuiltGraph graph = MakeGraph(MakePlanJson(spec));
  ConvPlan plan;
  std::string why;
  ASSERT_TRUE(MakeConvPlan(graph, &plan, &why));
  const std::string summary = opencuda::cudnn::SummarizeConvPlan(plan);
  EXPECT_STR_EQ(summary,
                "N=1 C=3 H=224 W=224 K=64 R=7 S=7 P=112 Q=112 sh=2 sw=2 ph=3 pw=3 "
                "dil=1,1 J=147 PQ=12544 alpha=1 beta=0");
}

// ════════════════════════════════════════════════════════════════════════════
// SA-0138 · 准入面扩展：3D（conv3d）+ bf16/fp16 dtype
// ════════════════════════════════════════════════════════════════════════════
//
// 覆盖（任务书 §三第 3 项「准入路由」）：
//   * 新组合 admit：bf16/fp16 × 2D/3D（含 MinerU patch-embed 的真实形状类）；
//   * 旧组合行为不变：fp32+2D 的接受/拒绝与摘要逐字不变（上面的既有用例）；
//   * 拒绝原因：1D / 3D dilation≠1 / 3D 输出深度不符 / 混合 dtype /
//     mathPrec 非 fp32（计算门维持严格）。

namespace {

using opencuda::cudnn_test::ConvShape3D;
using opencuda::cudnn_test::MakePlan3DFromShape;
using opencuda::cudnn_test::ReferenceDirectConv3D;
using opencuda::cudnn_test::ReferenceIm2ColThenGemm3D;

// 3D 版 ConvSpec（字段名与官方 schemaVersion 4 的 JSON 格式逐字一致 ——
// 与 2D 的 ConvSpec 同一纪律：不是我们自己发明的格式）。
struct ConvSpec3D {
  int64_t n = 1, c = 2, d = 3, h = 5, wid = 5;  // X: [N][C][D][H][W]
  int64_t k = 3, t = 2, r = 3, s = 3;           // W: [K][C][T][R][S]
  int64_t sd = 1, sh = 1, sw = 1;               // 步长（深/高/宽）
  int64_t phd = 0, phh = 1, phw = 1;            // 前置填充（深/高/宽）
  float alpha = 1.0f;
  float beta = 0.0f;
  const char* mode = "CUDNN_CROSS_CORRELATION";
  const char* dtype = "CUDNN_DATA_FLOAT";       // 张量 dtype（X/W/Y 同型）
  const char* math_prec = "CUDNN_DATA_FLOAT";   // conv 的 mathPrec
  int64_t uid_x = 120, uid_w = 119, uid_y = 121;
  int64_t pd_override = -1;  // ≥0 时覆盖官方的输出深度（测「尺寸不符就拒绝」）
  bool break_x_rank = false;  // X 是 4 维（2D 张量混进 3D 图）
  const char* force_w_dtype = nullptr;  // 非空时 W 用这个 dtype（测混合）
};

// 造 3D plan JSON。p/q 由官方公式算（pd_override 只动深度维）。
std::string MakePlanJson3D(const ConvSpec3D& spec) {
  const int64_t pd = OfficialOutputSize(spec.d, spec.t, spec.sd, spec.phd, 1);
  const int64_t p = OfficialOutputSize(spec.h, spec.r, spec.sh, spec.phh, 1);
  const int64_t q = OfficialOutputSize(spec.wid, spec.s, spec.sw, spec.phw, 1);
  const int64_t out_pd = spec.pd_override >= 0 ? spec.pd_override : pd;

  // X：[n][c][d][h][wid]，连续 stride
  std::vector<int64_t> x_dim;
  std::vector<int64_t> x_stride;
  if (spec.break_x_rank) {
    x_dim = {spec.n, spec.c, spec.h, spec.wid};
    x_stride = {spec.c * spec.h * spec.wid, spec.h * spec.wid, spec.wid, 1};
  } else {
    x_dim = {spec.n, spec.c, spec.d, spec.h, spec.wid};
    x_stride = {spec.c * spec.d * spec.h * spec.wid, spec.d * spec.h * spec.wid,
                spec.h * spec.wid, spec.wid, 1};
  }

  std::string out = "{\"cudnnVersion\":92400,\"schemaVersion\":4,\"operationGraph\":{";
  out += "\"finalizeMode\":\"CONV_FORWARD\",\"tensors\":[";
  out += TensorJson(std::to_string(spec.uid_w),
                    spec.force_w_dtype ? spec.force_w_dtype : spec.dtype,
                    {spec.k, spec.c, spec.t, spec.r, spec.s},
                    {spec.c * spec.t * spec.r * spec.s, spec.t * spec.r * spec.s,
                     spec.r * spec.s, spec.s, 1});
  out += ",";
  out += TensorJson(std::to_string(spec.uid_x), spec.dtype, x_dim, x_stride);
  out += ",";
  out += TensorJson(std::to_string(spec.uid_y), spec.dtype,
                    {spec.n, spec.k, out_pd, p, q},
                    {spec.k * out_pd * p * q, out_pd * p * q, p * q, q, 1});
  out += "],\"nodes\":[";
  out += "{\"operation\":\"CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR\"";
  out += ",\"mode\":\"" + std::string(spec.mode) + "\"";
  out += ",\"mathPrec\":\"" + std::string(spec.math_prec) + "\"";
  out += ",\"alpha\":" + std::to_string(static_cast<double>(spec.alpha));
  out += ",\"beta\":" + std::to_string(static_cast<double>(spec.beta));
  out += ",\"pad\":" + IntArray({spec.phd, spec.phh, spec.phw});
  out += ",\"stride\":" + IntArray({spec.sd, spec.sh, spec.sw});
  out += ",\"dilation\":[1,1,1]";
  out += ",\"X\":\"" + std::to_string(spec.uid_x) + "\"";
  out += ",\"W\":\"" + std::to_string(spec.uid_w) + "\"";
  out += ",\"Y\":\"" + std::to_string(spec.uid_y) + "\"";
  out += "}";
  out += "]},\"engine\":{\"engineId\":28}}";
  return out;
}

}  // namespace

// ── 新组合 admit ────────────────────────────────────────────────────────────

TEST(CudnnConvPlan3D, AcceptsConv3DFp32) {
  ConvSpec3D spec;  // 默认：1×2×3×5×5 ← 3×2×2×3×3，stride=1，pad=(0,1,1)
  const RebuiltGraph graph = MakeGraph(MakePlanJson3D(spec));
  ConvPlan plan;
  std::string why;
  ASSERT_TRUE(MakeConvPlan(graph, &plan, &why));

  EXPECT_EQ(plan.spatial_dims, 3LL);
  EXPECT_EQ(static_cast<int>(plan.dtype), static_cast<int>(opencuda::cudnn::DataType::kFloat));
  EXPECT_EQ(plan.element_size(), 4LL);
  EXPECT_EQ(plan.batch, 1LL);
  EXPECT_EQ(plan.c, 2LL);
  EXPECT_EQ(plan.d, 3LL);
  EXPECT_EQ(plan.h, 5LL);
  EXPECT_EQ(plan.w, 5LL);
  EXPECT_EQ(plan.k, 3LL);
  EXPECT_EQ(plan.t, 2LL);
  EXPECT_EQ(plan.r, 3LL);
  EXPECT_EQ(plan.s, 3LL);
  // PD = (3 + 0 - 2)/1 + 1 = 2；PH = (5 + 2 - 3)/1 + 1 = 5；PW = 5
  EXPECT_EQ(plan.pd, 2LL);
  EXPECT_EQ(plan.p, 5LL);
  EXPECT_EQ(plan.q, 5LL);
  EXPECT_EQ(plan.stride_d, 1LL);
  EXPECT_EQ(plan.pad_d, 0LL);
  // J = C*T*R*S = 2*2*3*3 = 36；PQ = PD*PH*PW = 2*5*5 = 50
  EXPECT_EQ(plan.j(), 36LL);
  EXPECT_EQ(plan.pq(), 50LL);
  EXPECT_EQ(plan.col_bytes(), 36LL * 50LL * 4LL);
}

TEST(CudnnConvPlan3D, AcceptsConv3DBf16MinerUShape) {
  // MinerU（Qwen2VL patch-embed）的真实形状类：
  //   Conv3d(3, 1280, kernel=(2,14,14), stride=(2,14,14))，bf16。
  // 这里把 K 缩到 8（JSON 用例不必搬 1280 通道 —— 几何类相同）。
  ConvSpec3D spec;
  spec.n = 4;
  spec.c = 3;
  spec.d = 2;
  spec.h = 14;
  spec.wid = 14;
  spec.k = 8;
  spec.t = 2;
  spec.r = 14;
  spec.s = 14;
  spec.sd = 2;
  spec.sh = 14;
  spec.sw = 14;
  spec.phd = 0;
  spec.phh = 0;
  spec.phw = 0;
  spec.dtype = "CUDNN_DATA_BFLOAT16";
  const RebuiltGraph graph = MakeGraph(MakePlanJson3D(spec));
  ConvPlan plan;
  std::string why;
  ASSERT_TRUE(MakeConvPlan(graph, &plan, &why));

  EXPECT_EQ(plan.spatial_dims, 3LL);
  EXPECT_EQ(static_cast<int>(plan.dtype), static_cast<int>(opencuda::cudnn::DataType::kBfloat16));
  EXPECT_EQ(plan.element_size(), 2LL);
  // PD = (2 + 0 - 2)/2 + 1 = 1；PH = (14 + 0 - 14)/14 + 1 = 1；PW = 1
  EXPECT_EQ(plan.pd, 1LL);
  EXPECT_EQ(plan.p, 1LL);
  EXPECT_EQ(plan.q, 1LL);
  // J = C*T*R*S = 3*2*14*14 = 1176；PQ = 1 → GEMM 走 m=8, n=1, k=1176
  // （GEMV 路径）。
  EXPECT_EQ(plan.j(), 1176LL);
  EXPECT_EQ(plan.pq(), 1LL);
  EXPECT_EQ(plan.col_bytes(), 1176LL * 1LL * 2LL);
}

TEST(CudnnConvPlan3D, AcceptsConv2dBf16AndFp16) {
  // 2D + bf16/fp16（A1 准入面的 2D 半边）。
  for (const char* dtype : {"CUDNN_DATA_BFLOAT16", "CUDNN_DATA_HALF"}) {
    ConvSpec spec;
    spec.dtype = dtype;
    const RebuiltGraph graph = MakeGraph(MakePlanJson(spec));
    ConvPlan plan;
    std::string why;
    ASSERT_TRUE(MakeConvPlan(graph, &plan, &why));
    const bool is_bf16 = std::string(dtype) == "CUDNN_DATA_BFLOAT16";
    EXPECT_EQ(static_cast<int>(plan.dtype),
              is_bf16 ? static_cast<int>(opencuda::cudnn::DataType::kBfloat16)
                      : static_cast<int>(opencuda::cudnn::DataType::kHalf));
    EXPECT_EQ(plan.element_size(), 2LL);
    // 2D 几何与 SA-0029 完全一致（默认 spec：1×3×7×7 ← 2×3×3×3，pad=0
    // → P=Q=(7-3)/1+1=5 → PQ=25）
    EXPECT_EQ(plan.spatial_dims, 2LL);
    EXPECT_EQ(plan.j(), 27LL);
    EXPECT_EQ(plan.pq(), 25LL);
    EXPECT_EQ(plan.col_bytes(), 27LL * 25LL * 2LL);
  }
}

TEST(CudnnConvPlan3D, SummaryAppendsOnlyForNewSurface) {
  // 2D+fp32 的摘要逐字节不变（既有断言 SummaryIsStable 已钉死）；
  // 3D/bf16 才追加字段 —— 这里钉死追加段的精确格式。
  ConvSpec3D spec;  // 1×2×3×5×5 ← 3×2×2×3×3，pad=(0,1,1)
  spec.dtype = "CUDNN_DATA_BFLOAT16";
  const RebuiltGraph graph = MakeGraph(MakePlanJson3D(spec));
  ConvPlan plan;
  std::string why;
  ASSERT_TRUE(MakeConvPlan(graph, &plan, &why));
  const std::string summary = opencuda::cudnn::SummarizeConvPlan(plan);
  // 主段（与 2D 同构）+ 追加段（sd/D/T/PD/stride_d/pad_d/dil_d + dt）
  EXPECT_STR_EQ(summary,
                "N=1 C=2 H=5 W=5 K=3 R=3 S=3 P=5 Q=5 sh=1 sw=1 ph=1 pw=1 "
                "dil=1,1 J=36 PQ=50 alpha=1 beta=0 "
                "sd=3 D=3 T=2 PD=2 stride_d=1 pad_d=0 dil_d=1 dt=bf16");
}

// ── 拒绝面（只增不减：新组合之外的仍全部转发）──────────────────────────────

TEST(CudnnConvPlan3D, RejectsSpatialDims1) {
  // 1D 卷积不在准入面（无真实负载）→ 转发。
  // 造法：pad/stride/dilation 都是 1 个元素 → 重建侧 spatial_dims=1。
  ConvSpec3D spec;
  std::string json = MakePlanJson3D(spec);
  // 把三个数组裁成 1 个元素、张量裁成 4 维（1D 卷积的形态）——
  // 直接手改 JSON 不如用 2D builder 加 spatial_dims=1 来得干净：
  // 重建侧的 spatial_dims = pad.size()，所以 pad 长度 1 即可。
  (void)json;
  std::string json_1d =
      "{\"cudnnVersion\":92400,\"schemaVersion\":4,\"operationGraph\":{"
      "\"finalizeMode\":\"CONV_FORWARD\",\"tensors\":["
      // W: [K][C][R]（1D kernel）
      "{\"name\":\"119\",\"dataType\":\"CUDNN_DATA_FLOAT\",\"dim\":[2,2,3],"
      "\"stride\":[6,3,1],\"isVirtual\":false,\"isByValue\":false,\"vectCount\":1,"
      "\"vectDim\":-1,\"ptrAlignment\":32,\"reordering\":\"CUDNN_TENSOR_REORDERING_NONE\"},"
      // X: [N][C][W]
      "{\"name\":\"120\",\"dataType\":\"CUDNN_DATA_FLOAT\",\"dim\":[1,2,5],"
      "\"stride\":[10,5,1],\"isVirtual\":false,\"isByValue\":false,\"vectCount\":1,"
      "\"vectDim\":-1,\"ptrAlignment\":32,\"reordering\":\"CUDNN_TENSOR_REORDERING_NONE\"},"
      // Y: [N][K][Q]（Q = (5-3)/1+1 = 3）
      "{\"name\":\"121\",\"dataType\":\"CUDNN_DATA_FLOAT\",\"dim\":[1,2,3],"
      "\"stride\":[6,3,1],\"isVirtual\":false,\"isByValue\":false,\"vectCount\":1,"
      "\"vectDim\":-1,\"ptrAlignment\":32,\"reordering\":\"CUDNN_TENSOR_REORDERING_NONE\"}"
      "],\"nodes\":[{"
      "\"operation\":\"CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR\","
      "\"mode\":\"CUDNN_CROSS_CORRELATION\",\"mathPrec\":\"CUDNN_DATA_FLOAT\","
      "\"alpha\":1.0,\"beta\":0.0,\"pad\":[0],\"stride\":[1],\"dilation\":[1],"
      "\"X\":\"120\",\"W\":\"119\",\"Y\":\"121\"}"
      "]},\"engine\":{\"engineId\":28}}";
  const RebuiltGraph graph = MakeGraph(json_1d);
  ConvPlan plan;
  std::string why;
  EXPECT_FALSE(MakeConvPlan(graph, &plan, &why));
  EXPECT_STR_EQ(why, "spatial_dims=1");
}

TEST(CudnnConvPlan3D, Rejects3DDilationNotOne) {
  // 3D dilation 非全 1 → 转发（与 2D 的「dilation=={1,1}」同一条款）。
  ConvSpec3D spec;
  std::string json = MakePlanJson3D(spec);
  // 把 dilation 改成 [1,2,1]
  const std::string from = "\"dilation\":[1,1,1]";
  const std::string to = "\"dilation\":[1,2,1]";
  const size_t pos = json.find(from);
  ASSERT_TRUE(pos != std::string::npos);
  json.replace(pos, from.size(), to);
  const RebuiltGraph graph = MakeGraph(json);
  ConvPlan plan;
  std::string why;
  EXPECT_FALSE(MakeConvPlan(graph, &plan, &why));
  EXPECT_STR_EQ(why, "dilation=1,2,1");
}

TEST(CudnnConvPlan3D, Rejects3DOutputDepthMismatch) {
  // Y 的深度维与官方公式不符 → 转发（与 2D 的「输出尺寸不符」同一条款）。
  ConvSpec3D spec;
  spec.pd_override = 3;  // 官方公式给 2 → 不符
  const RebuiltGraph graph = MakeGraph(MakePlanJson3D(spec));
  ConvPlan plan;
  std::string why;
  EXPECT_FALSE(MakeConvPlan(graph, &plan, &why));
  EXPECT_STR_EQ(why, "shape_mismatch");
}

TEST(CudnnConvPlan3D, Rejects2DTensorIn3DGraph) {
  // 3D 图但 X 是 4 维（2D 张量）→ 维数不符 → 转发。
  ConvSpec3D spec;
  spec.break_x_rank = true;
  const RebuiltGraph graph = MakeGraph(MakePlanJson3D(spec));
  ConvPlan plan;
  std::string why;
  EXPECT_FALSE(MakeConvPlan(graph, &plan, &why));
  EXPECT_STR_EQ(why, "ndim_x=4");
}

TEST(CudnnConvPlan3D, RejectsComputeTypeHalfEvenWithHalfTensors) {
  // 计算门维持严格：张量是 bf16 但 mathPrec=BFLOAT16（低精度累加语义）→
  // 我们的 fp32 累加无法忠实复现 → 转发（「宁可转发，不要差不多对」）。
  ConvSpec3D spec;
  spec.dtype = "CUDNN_DATA_BFLOAT16";
  spec.math_prec = "CUDNN_DATA_BFLOAT16";
  const RebuiltGraph graph = MakeGraph(MakePlanJson3D(spec));
  ConvPlan plan;
  std::string why;
  EXPECT_FALSE(MakeConvPlan(graph, &plan, &why));
  EXPECT_STR_EQ(why, "compute_type=9");
}

// ── 3D im2col 纯函数：直接卷积 vs im2col+GEMM（容差 0，与 2D 同一纪律）────

TEST(CudnnConvPlan3D, Im2ColPureFunctionsMatchDirectConvolution) {
  // 随机小张量上，「CPU 版 im2col+GEMM」与「朴素直接卷积」必须逐位相同
  // （累加顺序 = (c,t,r,s) 字典序 = j 序）。这是 3D 下标正确性的核心断言
  // —— 与 2D 的对应测试（上面的 Im2ColMatchesDirectConvolution 一族）同纪律。
  struct Case {
    ConvShape3D shape;
  };
  std::vector<Case> cases;
  {  // 一组覆盖 stride/pad/非方形
    ConvShape3D s;
    s.n = 2; s.c = 3; s.d = 4; s.h = 5; s.wid = 6;
    s.k = 2; s.t = 2; s.r = 3; s.s = 3;
    s.sd = 2; s.sh = 1; s.sw = 2;
    s.phd = 0; s.phh = 1; s.phw = 0;
    s.pd = OfficialOutputSize(s.d, s.t, s.sd, s.phd, 1);
    s.p = OfficialOutputSize(s.h, s.r, s.sh, s.phh, 1);
    s.q = OfficialOutputSize(s.wid, s.s, s.sw, s.phw, 1);
    cases.push_back({s});
  }
  {  // 一组 kernel=输入尺寸（MinerU patch-embed 类：PD=PH=PW=1）
    ConvShape3D s;
    s.n = 1; s.c = 3; s.d = 2; s.h = 4; s.wid = 4;
    s.k = 2; s.t = 2; s.r = 2; s.s = 2;
    s.sd = 2; s.sh = 2; s.sw = 2;
    s.phd = 0; s.phh = 0; s.phw = 0;
    s.pd = OfficialOutputSize(s.d, s.t, s.sd, s.phd, 1);
    s.p = OfficialOutputSize(s.h, s.r, s.sh, s.phh, 1);
    s.q = OfficialOutputSize(s.wid, s.s, s.sw, s.phw, 1);
    cases.push_back({s});
  }
  {  // alpha/beta 传递（beta=1 需要 y_old）
    ConvShape3D s;
    s.n = 1; s.c = 2; s.d = 3; s.h = 3; s.wid = 3;
    s.k = 2; s.t = 1; s.r = 2; s.s = 2;
    s.sd = 1; s.sh = 1; s.sw = 1;
    s.phd = 1; s.phh = 0; s.phw = 1;
    s.alpha = 0.5f; s.beta = 1.0f;
    s.pd = OfficialOutputSize(s.d, s.t, s.sd, s.phd, 1);
    s.p = OfficialOutputSize(s.h, s.r, s.sh, s.phh, 1);
    s.q = OfficialOutputSize(s.wid, s.s, s.sw, s.phw, 1);
    cases.push_back({s});
  }

  for (size_t ci = 0; ci < cases.size(); ++ci) {
    const ConvShape3D& shape = cases[ci].shape;
    const std::vector<float> x =
        ConvRandomValues(static_cast<size_t>(shape.n * shape.c * shape.d * shape.h * shape.wid),
                         100u + ci);
    const std::vector<float> w =
        ConvRandomValues(static_cast<size_t>(shape.k * shape.c * shape.t * shape.r * shape.s),
                         200u + ci);
    const std::vector<float> y_old =
        ConvRandomValues(static_cast<size_t>(shape.n * shape.k * shape.pd * shape.p * shape.q),
                         300u + ci);

    const std::vector<float> direct = ReferenceDirectConv3D(x, w, y_old, shape);
    const std::vector<float> via_gemm = ReferenceIm2ColThenGemm3D(x, w, y_old, shape);
    ASSERT_EQ(direct.size(), via_gemm.size());
    for (size_t i = 0; i < direct.size(); ++i) {
      EXPECT_TRUE(direct[i] == via_gemm[i]);
    }
  }
}
