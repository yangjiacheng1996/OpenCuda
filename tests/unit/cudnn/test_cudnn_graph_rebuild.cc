// OpenCuda · 单元测试 · cuDNN「图重建器」的纯逻辑
//
// 任务：T-m3-cudnn-graph-rebuild · SA-0027
//
// ── 这个文件测什么 ──────────────────────────────────────────────────────────
//
// 被测对象是 src/libcudart/cudnn/cudnn_graph_rebuild.h ——
// **不依赖任何官方 cuDNN 头 / 库**的纯逻辑：
//
//   1. RebuildFromPlanJson()：把官方 plan 的 JSON 表示重建成我们自己的结构体；
//   2. SummarizeRebuild()：观测钩子用的一行摘要（字段顺序固定，逐字符可比）；
//   3. ExecuteWithRebuild()：Execute 处的分派链 —— 读 JSON → 重建 → **总是转发**。
//
// 为什么能在单测里跑：单测目标 opencuda_unit_tests 的 include 路径**不含**
// cuDNN 头目录（CMakeLists.txt 只给 libcudnn 产物加），所以重建逻辑被写成
// 自包含头文件（自有枚举 + 内置最小 JSON 解析器），单测直接 include 同一份。
//
// ── 输入从哪来 ──────────────────────────────────────────────────────────────
//
// 第一组用**真实捕获的 plan JSON**（PyTorch Conv2d(3,64,7,s=2,p=3,bias=False)，
// 在 RTX 4070 Laptop / cuDNN 9.24 上通过 LD_PRELOAD 拦 cudnnBackendExecute
// 后读 405 属性拿到，原文逐字粘贴）。这保证「我们的解析器认的是官方真实格式」，
// 不是我们想象出来的格式。
//
// 第二组（tests/unit/cudnn/test_cudnn_graph_rebuild_profile.cc）用
// docs/cudnn_profile/raw/*.json 里记录的 Set 值合成 plan JSON 再比对。
//
// ── 注意 ────────────────────────────────────────────────────────────────────
//
// 这里测的是「重建出来的参数对不对」，**不是**「卷积算得对不对」——
// 本阶段（S1）Execute 仍然原样转发官方，输出逐位一致，不涉及数值容差。

#include <string>

#include "libcudart/cudnn/cudnn_graph_rebuild.h"
#include "test_framework.h"

namespace {

// 真实捕获的 plan JSON（原文逐字粘贴，未做任何美化/重排）。
//
// 来源：PyTorch 2.x + cuDNN 9.24，模型
//   Sequential(Conv2d(3,64,7,stride=2,padding=3,bias=False), ReLU(),
//              Conv2d(64,64,3,stride=1,padding=1,bias=False))
// 输入 (1,3,224,224)；拦的是**第一个**卷积的 Execute。
constexpr const char* kRealPlanJson =
    R"JSON({"cudnnVersion":92400,"schemaVersion":4,"operationGraph":{"finalizeMode":"CONV_FORWARD","tensors":[{"name":"119","dataType":"CUDNN_DATA_FLOAT","dim":[64,3,7,7],"stride":[147,49,7,1],"isVirtual":false,"isByValue":false,"vectCount":1,"vectDim":-1,"ptrAlignment":32,"reordering":"CUDNN_TENSOR_REORDERING_NONE"},{"name":"120","dataType":"CUDNN_DATA_FLOAT","dim":[1,3,224,224],"stride":[150528,50176,224,1],"isVirtual":false,"isByValue":false,"vectCount":1,"vectDim":-1,"ptrAlignment":32,"reordering":"CUDNN_TENSOR_REORDERING_NONE"},{"name":"121","dataType":"CUDNN_DATA_FLOAT","dim":[1,64,112,112],"stride":[802816,12544,112,1],"isVirtual":false,"isByValue":false,"vectCount":1,"vectDim":-1,"ptrAlignment":32,"reordering":"CUDNN_TENSOR_REORDERING_NONE"}],"nodes":[{"operation":"CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR","mode":"CUDNN_CROSS_CORRELATION","mathPrec":"CUDNN_DATA_FLOAT","alpha":1.0,"beta":0.0,"pad":[3,3],"stride":[2,2],"dilation":[1,1],"X":"120","W":"119","Y":"121"}]},"GPUProfile":{"maxGridSize":[2147483647,65535,65535],"maxBlockSize":[1024,1024,64],"regsPerBlock":65536,"multiProcessorCount":36,"smCountOrigin":0,"warpSize":32,"maxSharedMemoryPerBlock":49152,"maxSharedMemoryPerBlockOptin":101376,"reservedSharedMemoryPerBlock":1024,"maxRegistersPerSM":65536,"maxCtasPerSM":24,"maxThreadsPerBlock":1024,"maxThreadsPerSM":1536,"pciDeviceId":0,"isTccDriver":0,"supportCoopLaunch":1,"totalGlobalMem":8585216000,"smClockRateKHz":1980000,"memClockRateKHz":8001000,"l2CacheSize":33554432,"cudaDeviceId":0,"deviceVer":890,"driverVer":13040,"deviceName":"NVIDIA GeForce RTX 4070 Laptop GPU"},"engine":{"engineId":28,"smVersion":890,"knobChoices":{"CUDNN_KNOB_TYPE_TILE_SIZE":3,"CUDNN_KNOB_TYPE_USE_TEX":0}}})JSON";

using opencuda::cudnn::ConvForwardOp;
using opencuda::cudnn::DataType;
using opencuda::cudnn::RebuildResult;
using opencuda::cudnn::RebuiltGraph;
using opencuda::cudnn::TensorDesc;

RebuildResult RebuildReal(RebuiltGraph* graph) {
  return opencuda::cudnn::RebuildFromPlanJson(kRealPlanJson, graph);
}

}  // namespace

// ── 1. 真实 plan JSON：逐字段断言 ───────────────────────────────────────────

TEST(CudnnGraphRebuild, ParsesRealCapturedPlanJson) {
  RebuiltGraph graph;
  const RebuildResult result = RebuildReal(&graph);
  ASSERT_TRUE(result.ok);

  EXPECT_EQ(graph.schema_version, 4);
  EXPECT_EQ(graph.cudnn_version, 92400);
  EXPECT_STR_EQ(graph.finalize_mode, "CONV_FORWARD");
  EXPECT_EQ(graph.json_bytes, std::string(kRealPlanJson).size());

  ASSERT_EQ(graph.tensors.size(), static_cast<size_t>(3));
  ASSERT_EQ(graph.conv_ops.size(), static_cast<size_t>(1));
  EXPECT_EQ(graph.other_ops.size(), static_cast<size_t>(0));

  // W：64×3×7×7，stride 147/49/7/1
  const TensorDesc* w = graph.FindTensor("119");
  ASSERT_TRUE(w != nullptr);
  EXPECT_EQ(w->uid, 119);
  EXPECT_EQ(static_cast<int>(w->dtype), static_cast<int>(DataType::kFloat));
  ASSERT_EQ(w->dim.size(), static_cast<size_t>(4));
  EXPECT_EQ(w->dim[0], 64);
  EXPECT_EQ(w->dim[1], 3);
  EXPECT_EQ(w->dim[2], 7);
  EXPECT_EQ(w->dim[3], 7);
  ASSERT_EQ(w->stride.size(), static_cast<size_t>(4));
  EXPECT_EQ(w->stride[0], 147);
  EXPECT_EQ(w->stride[1], 49);
  EXPECT_EQ(w->stride[2], 7);
  EXPECT_EQ(w->stride[3], 1);
  EXPECT_EQ(w->ptr_alignment, 32);
  EXPECT_FALSE(w->is_virtual);
  EXPECT_FALSE(w->is_by_value);
  EXPECT_EQ(w->vect_count, 1);
  EXPECT_EQ(w->vect_dim, -1);
  EXPECT_STR_EQ(w->reordering, "CUDNN_TENSOR_REORDERING_NONE");

  // X：1×3×224×224
  const TensorDesc* x = graph.FindTensor("120");
  ASSERT_TRUE(x != nullptr);
  EXPECT_EQ(x->uid, 120);
  ASSERT_EQ(x->dim.size(), static_cast<size_t>(4));
  EXPECT_EQ(x->dim[0], 1);
  EXPECT_EQ(x->dim[1], 3);
  EXPECT_EQ(x->dim[2], 224);
  EXPECT_EQ(x->dim[3], 224);
  ASSERT_EQ(x->stride.size(), static_cast<size_t>(4));
  EXPECT_EQ(x->stride[0], 150528);
  EXPECT_EQ(x->stride[1], 50176);
  EXPECT_EQ(x->stride[2], 224);
  EXPECT_EQ(x->stride[3], 1);

  // Y：1×64×112×112
  const TensorDesc* y = graph.FindTensor("121");
  ASSERT_TRUE(y != nullptr);
  EXPECT_EQ(y->uid, 121);
  ASSERT_EQ(y->dim.size(), static_cast<size_t>(4));
  EXPECT_EQ(y->dim[0], 1);
  EXPECT_EQ(y->dim[1], 64);
  EXPECT_EQ(y->dim[2], 112);
  EXPECT_EQ(y->dim[3], 112);

  // 卷积算子
  const ConvForwardOp& op = graph.conv_ops[0];
  EXPECT_STR_EQ(op.x, "120");
  EXPECT_STR_EQ(op.w, "119");
  EXPECT_STR_EQ(op.y, "121");
  EXPECT_EQ(static_cast<int>(op.conv.mode),
            static_cast<int>(opencuda::cudnn::ConvMode::kCrossCorrelation));
  EXPECT_EQ(static_cast<int>(op.conv.compute_type), static_cast<int>(DataType::kFloat));
  EXPECT_EQ(op.conv.spatial_dims, 2);
  ASSERT_EQ(op.conv.pre_padding.size(), static_cast<size_t>(2));
  EXPECT_EQ(op.conv.pre_padding[0], 3);
  EXPECT_EQ(op.conv.pre_padding[1], 3);
  EXPECT_TRUE(op.conv.post_padding == op.conv.pre_padding);
  ASSERT_EQ(op.conv.filter_stride.size(), static_cast<size_t>(2));
  EXPECT_EQ(op.conv.filter_stride[0], 2);
  EXPECT_EQ(op.conv.filter_stride[1], 2);
  ASSERT_EQ(op.conv.dilation.size(), static_cast<size_t>(2));
  EXPECT_EQ(op.conv.dilation[0], 1);
  EXPECT_EQ(op.conv.dilation[1], 1);
  EXPECT_EQ(op.alpha, 1.0f);
  EXPECT_EQ(op.beta, 0.0f);

  // 引擎信息
  EXPECT_EQ(graph.engine_id, 28);
  ASSERT_EQ(graph.knob_choices.size(), static_cast<size_t>(2));
  EXPECT_STR_EQ(graph.knob_choices[0].first, "CUDNN_KNOB_TYPE_TILE_SIZE");
  EXPECT_EQ(graph.knob_choices[0].second, 3);
  EXPECT_STR_EQ(graph.knob_choices[1].first, "CUDNN_KNOB_TYPE_USE_TEX");
  EXPECT_EQ(graph.knob_choices[1].second, 0);

  // 指针表：本阶段**拿不到**（1000/1001 读不回），必须是显式的 false。
  EXPECT_FALSE(graph.pointers.available);
  EXPECT_TRUE(graph.pointers.data_pointers.empty());
}

// ── 2. 摘要：字段顺序固定，逐字符可比 ───────────────────────────────────────

TEST(CudnnGraphRebuild, SummaryIsStableAndComplete) {
  RebuiltGraph graph;
  const RebuildResult result = RebuildReal(&graph);
  ASSERT_TRUE(result.ok);

  const std::string summary = opencuda::cudnn::SummarizeRebuild(result, graph);
  EXPECT_STR_EQ(summary,
                "ok=1 schema=4 cudnn=92400 tensors=3 conv_ops=1 other_ops=0 engine=28 "
                "knobs=CUDNN_KNOB_TYPE_TILE_SIZE:3,CUDNN_KNOB_TYPE_USE_TEX:0 "
                "x=uid120,dt0,dim1,3,224,224,stride150528,50176,224,1 "
                "w=uid119,dt0,dim64,3,7,7,stride147,49,7,1 "
                "y=uid121,dt0,dim1,64,112,112,stride802816,12544,112,1 "
                "alpha=1 beta=0 mode=1 pad=3,3 post=3,3 dil=1,1 stride=2,2 ptrs=0");
}

// ── 3. 失败路径：任何「认不出来」都必须 ok=false（→ 调用方转发）────────────

TEST(CudnnGraphRebuild, RejectsMalformedJson) {
  RebuiltGraph graph;
  const RebuildResult result = opencuda::cudnn::RebuildFromPlanJson("{", &graph);
  EXPECT_FALSE(result.ok);
  EXPECT_FALSE(result.reason.empty());
}

TEST(CudnnGraphRebuild, RejectsJsonWithoutOperationGraph) {
  RebuiltGraph graph;
  const RebuildResult result =
      opencuda::cudnn::RebuildFromPlanJson(R"({"schemaVersion":4})", &graph);
  EXPECT_FALSE(result.ok);
  EXPECT_STR_EQ(result.reason, "plan json without operationGraph");
}

TEST(CudnnGraphRebuild, RejectsUnknownOperation) {
  // 把 conv forward 换成「我们不认识的算子」→ 必须整张图判失败。
  std::string json(kRealPlanJson);
  const std::string from = "CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR";
  const std::string to = "CUDNN_BACKEND_OPERATION_GEN_STATS_DESCRIPTOR";
  const size_t pos = json.find(from);
  ASSERT_TRUE(pos != std::string::npos);
  json.replace(pos, from.size(), to);

  RebuiltGraph graph;
  const RebuildResult result = opencuda::cudnn::RebuildFromPlanJson(json, &graph);
  EXPECT_FALSE(result.ok);
  EXPECT_TRUE(result.reason.find("unsupported operation") != std::string::npos);
}

TEST(CudnnGraphRebuild, RejectsUnknownDataType) {
  std::string json(kRealPlanJson);
  const size_t pos = json.find("CUDNN_DATA_FLOAT");
  ASSERT_TRUE(pos != std::string::npos);
  json.replace(pos, std::string("CUDNN_DATA_FLOAT").size(), "CUDNN_DATA_MYSTERY");

  RebuiltGraph graph;
  const RebuildResult result = opencuda::cudnn::RebuildFromPlanJson(json, &graph);
  EXPECT_FALSE(result.ok);
  EXPECT_TRUE(result.reason.find("unknown dataType") != std::string::npos);
}

TEST(CudnnGraphRebuild, RejectsDanglingTensorReference) {
  // Y 指向一个不存在的张量 → 参数不完整，不能算「重建成功」。
  std::string json(kRealPlanJson);
  const std::string from = R"("Y":"121")";
  const size_t pos = json.find(from);
  ASSERT_TRUE(pos != std::string::npos);
  json.replace(pos, from.size(), R"("Y":"999")");

  RebuiltGraph graph;
  const RebuildResult result = opencuda::cudnn::RebuildFromPlanJson(json, &graph);
  EXPECT_FALSE(result.ok);
  EXPECT_TRUE(result.reason.find("unknown tensor") != std::string::npos);
}

TEST(CudnnGraphRebuild, RejectsGraphWithoutConvolution) {
  // 只有 pointwise 的图不属于 S1 的覆盖范围 → 转发。
  const char* json = R"({"schemaVersion":4,"operationGraph":{
      "tensors":[{"name":"1","dataType":"CUDNN_DATA_FLOAT","dim":[4],"stride":[1]}],
      "nodes":[{"operation":"CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR",
                "mode":"CUDNN_POINTWISE_RELU_FWD"}]}})";
  RebuiltGraph graph;
  const RebuildResult result = opencuda::cudnn::RebuildFromPlanJson(json, &graph);
  EXPECT_FALSE(result.ok);
  EXPECT_STR_EQ(result.reason, "no convolution forward op in graph");
  // 但 pointwise 节点本身要能被认出来（JAX 的融合图就是 conv + pointwise）。
  EXPECT_EQ(graph.other_ops.size(), static_cast<size_t>(1));
}

TEST(CudnnGraphRebuild, AcceptsPointwiseAlongsideConvolution) {
  // 在真实卷积图后面追加一个 pointwise 节点（JAX/XLA 融合图的形状）。
  std::string json(kRealPlanJson);
  const std::string needle = R"("Y":"121"}]},"GPUProfile")";
  const size_t pos = json.find(needle);
  ASSERT_TRUE(pos != std::string::npos);
  const std::string replacement =
      R"("Y":"121"},{"operation":"CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR","mode":"CUDNN_POINTWISE_RELU_FWD"}]},"GPUProfile")";
  json.replace(pos, needle.size(), replacement);

  RebuiltGraph graph;
  const RebuildResult result = opencuda::cudnn::RebuildFromPlanJson(json, &graph);
  ASSERT_TRUE(result.ok);
  EXPECT_EQ(graph.conv_ops.size(), static_cast<size_t>(1));
  ASSERT_EQ(graph.other_ops.size(), static_cast<size_t>(1));
  EXPECT_STR_EQ(graph.other_ops[0].operation,
                "CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR");
  EXPECT_STR_EQ(graph.other_ops[0].mode, "CUDNN_POINTWISE_RELU_FWD");
}

// ── 4. Execute 处的分派：**重建不出来 → 确实转发了** ───────────────────────

namespace {

// 假的数据源：返回预先准备好的 JSON（或失败）。
class FakePlanJsonSource : public opencuda::cudnn::PlanJsonSource {
 public:
  FakePlanJsonSource(bool ok, std::string json) : ok_(ok), json_(std::move(json)) {}

  bool ReadPlanJson(void* plan, std::string* out) override {
    ++calls;
    last_plan = plan;
    if (!ok_) {
      return false;
    }
    *out = json_;
    return true;
  }

  int calls = 0;
  void* last_plan = nullptr;

 private:
  bool ok_;
  std::string json_;
};

// 会抛异常的数据源：验证「观测代码抛异常也不能改变行为」。
class ThrowingPlanJsonSource : public opencuda::cudnn::PlanJsonSource {
 public:
  bool ReadPlanJson(void* plan, std::string* out) override {
    (void)plan;
    (void)out;
    throw 42;
  }
};

// 假的转发函数：记录调用次数，返回固定状态码。
struct FakeForward {
  int calls = 0;
  void* last_handle = nullptr;
  void* last_plan = nullptr;
  void* last_variant_pack = nullptr;
  int status = 0;
};

// 当前测试用的 FakeForward（单测串行执行，不需要加锁）。
FakeForward* g_fake_forward = nullptr;

int FakeForwardEntry(void* handle, void* plan, void* variant_pack) {
  // 通过全局指针找到当前测试的 FakeForward（单测是单线程串行执行）。
  FakeForward* fake = g_fake_forward;
  if (fake == nullptr) {
    return -1;
  }
  ++fake->calls;
  fake->last_handle = handle;
  fake->last_plan = plan;
  fake->last_variant_pack = variant_pack;
  return fake->status;
}

}  // namespace

TEST(CudnnBackendExecuteDispatch, ForwardsWhenRebuildFails) {
  FakePlanJsonSource source(/*ok=*/true, "not a json object");
  FakeForward fake;
  fake.status = 7;  // 故意用一个非 0 的状态码，验证**原样透传**
  g_fake_forward = &fake;

  int handle = 0;
  int plan = 0;
  int variant_pack = 0;
  const opencuda::cudnn::ExecuteOutcome outcome = opencuda::cudnn::ExecuteWithRebuild(
      &handle, &plan, &variant_pack, &source, &FakeForwardEntry);
  g_fake_forward = nullptr;

  EXPECT_FALSE(outcome.rebuild.ok);
  EXPECT_EQ(outcome.status, 7);
  EXPECT_EQ(fake.calls, 1);
  EXPECT_TRUE(fake.last_handle == &handle);
  EXPECT_TRUE(fake.last_plan == &plan);
  EXPECT_TRUE(fake.last_variant_pack == &variant_pack);
  // 数据源确实被问过（不是「跳过了重建」）。
  EXPECT_EQ(source.calls, 1);
  EXPECT_TRUE(source.last_plan == &plan);
}

TEST(CudnnBackendExecuteDispatch, ForwardsWhenJsonUnavailable) {
  FakePlanJsonSource source(/*ok=*/false, "");
  FakeForward fake;
  fake.status = 3;
  g_fake_forward = &fake;

  int handle = 0;
  int plan = 0;
  int variant_pack = 0;
  const opencuda::cudnn::ExecuteOutcome outcome = opencuda::cudnn::ExecuteWithRebuild(
      &handle, &plan, &variant_pack, &source, &FakeForwardEntry);
  g_fake_forward = nullptr;

  EXPECT_FALSE(outcome.rebuild.ok);
  EXPECT_STR_EQ(outcome.rebuild.reason, "plan json unavailable");
  EXPECT_EQ(outcome.status, 3);
  EXPECT_EQ(fake.calls, 1);
}

TEST(CudnnBackendExecuteDispatch, ForwardsWhenSourceThrows) {
  ThrowingPlanJsonSource source;
  FakeForward fake;
  fake.status = 0;
  g_fake_forward = &fake;

  int handle = 0;
  int plan = 0;
  int variant_pack = 0;
  const opencuda::cudnn::ExecuteOutcome outcome = opencuda::cudnn::ExecuteWithRebuild(
      &handle, &plan, &variant_pack, &source, &FakeForwardEntry);
  g_fake_forward = nullptr;

  EXPECT_FALSE(outcome.rebuild.ok);
  EXPECT_STR_EQ(outcome.rebuild.reason, "exception while rebuilding");
  EXPECT_EQ(outcome.status, 0);
  EXPECT_EQ(fake.calls, 1);
}

TEST(CudnnBackendExecuteDispatch, RecordsRebuildButStillForwards) {
  FakePlanJsonSource source(/*ok=*/true, kRealPlanJson);
  FakeForward fake;
  fake.status = 0;
  g_fake_forward = &fake;

  int handle = 0;
  int plan = 0;
  int variant_pack = 0;
  const opencuda::cudnn::ExecuteOutcome outcome = opencuda::cudnn::ExecuteWithRebuild(
      &handle, &plan, &variant_pack, &source, &FakeForwardEntry);
  g_fake_forward = nullptr;

  // 重建成功，但**照样转发**（S1 不自己算）。
  ASSERT_TRUE(outcome.rebuild.ok);
  EXPECT_EQ(outcome.graph.conv_ops.size(), static_cast<size_t>(1));
  EXPECT_EQ(outcome.status, 0);
  EXPECT_EQ(fake.calls, 1);

  // 摘要能反映重建结果（供差分/观测核对）。
  const std::string summary = opencuda::cudnn::SummarizeRebuild(outcome.rebuild, outcome.graph);
  EXPECT_TRUE(summary.find("ok=1 schema=4") != std::string::npos);
  EXPECT_TRUE(summary.find("conv_ops=1") != std::string::npos);
}

TEST(CudnnBackendExecuteDispatch, ForwardsWhenNoSourceOrForward) {
  // 极端兜底：两个回调都为空时不得崩，返回一个非 SUCCESS 的错误码。
  int handle = 0;
  int plan = 0;
  int variant_pack = 0;
  const opencuda::cudnn::ExecuteOutcome outcome =
      opencuda::cudnn::ExecuteWithRebuild(&handle, &plan, &variant_pack, nullptr, nullptr);
  EXPECT_FALSE(outcome.rebuild.ok);
  EXPECT_STR_EQ(outcome.rebuild.reason, "plan json unavailable");
  EXPECT_EQ(outcome.status, opencuda::cudnn::kStatusInternalError);
}
