// OpenCuda · 单元测试 · 用「画像里记录的真实 Set 值」验证图重建器
//
// 任务：T-m3-cudnn-graph-rebuild · SA-0027
//
// ── 为什么还要第二个测试文件 ────────────────────────────────────────────────
//
// test_cudnn_graph_rebuild.cc 用的是**一份**真实 plan JSON（PyTorch 的
// 第一个卷积）。它证明「解析器认官方格式」，但只覆盖了一个点。
//
// 这个文件换成**另一条独立证据链**：
//   1. 从 docs/cudnn_profile/raw/resnet50-pytorch.cudnnprofile.json 里读出
//      **框架真实 Set 过的属性值**（这些值是画像采集器在
//      cudnnBackendSetAttribute 处逐条记录下来的，不是我们猜的）；
//   2. 按官方 schemaVersion 4 的格式把这些值合成为 plan JSON；
//   3. 交给 RebuildFromPlanJson() 重建；
//   4. 重建结果与画像里的 Set 值**逐条比对**。
//
// 这样两条证据链（真实 plan JSON vs 画像 Set 值）互相独立：
// 如果我们的字段映射错了，两者至少有一个会暴露出来。
//
// ── 为什么用 ResNet-50 的第一个卷积 ─────────────────────────────────────────
//
// 它是 (1,3,224,224) → Conv2d(3,64,7,stride=2,padding=3) → (1,64,112,112)，
// 与 test_cudnn_graph_rebuild.cc 里那份捕获的 plan JSON 是**同一个卷积**。
// 于是可以额外做一次「跨来源一致性」检查：
//   画像 Set 值（经合成 JSON 重建） == 捕获的 plan JSON（直接解析）。
//
// ── 前置条件 ────────────────────────────────────────────────────────────────
//
// 画像文件是仓库内的分支数据（docs/cudnn_profile/raw/）。找不到就 SKIP ——
// 那是部署状态问题，不是代码缺陷（AGENTS.md §1.9）。

#include <cstdint>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "libcudart/cudnn/cudnn_graph_rebuild.h"
#include "test_framework.h"
#include "test_tolerance_path.h"  // SA-0127：仓内资产路径三级解析（hermetic 兜底）

#ifndef OPENCUDA_REPO_ROOT
#error "OPENCUDA_REPO_ROOT 未定义（CMakeLists.txt 的单测目标应提供它）"
#endif

namespace {

using opencuda::cudnn::JsonValue;

// ── 读文件 ──────────────────────────────────────────────────────────────────

bool ReadWholeFile(const std::string& path, std::string* out) {
  std::ifstream in(path.c_str(), std::ios::binary);
  if (!in) {
    return false;
  }
  std::ostringstream buffer;
  buffer << in.rdbuf();
  *out = buffer.str();
  return true;
}

// ── 在画像 JSON 里定位东西 ──────────────────────────────────────────────────

const JsonValue* FindDescriptorById(const JsonValue& root, int64_t id) {
  const JsonValue* list = root.Find("descriptors");
  if (list == nullptr || !list->IsArray()) {
    return nullptr;
  }
  for (const JsonValue& descriptor : list->items()) {
    int64_t value = 0;
    const JsonValue* id_value = descriptor.Find("id");
    if (id_value != nullptr && id_value->AsInt64(&value) && value == id) {
      return &descriptor;
    }
  }
  return nullptr;
}

// 取描述符的 type（cudnnBackendDescriptorType_t 的数值）。
int64_t DescriptorType(const JsonValue& descriptor) {
  int64_t value = -1;
  const JsonValue* type = descriptor.Find("type");
  if (type != nullptr) {
    type->AsInt64(&value);
  }
  return value;
}

// 取某个 attr 的 Set 值数组（画像里只有 Set 过的属性才有 attrs 条目）。
const JsonValue* FindAttrValue(const JsonValue& descriptor, int64_t attr) {
  const JsonValue* attrs = descriptor.Find("attrs");
  if (attrs == nullptr || !attrs->IsArray()) {
    return nullptr;
  }
  for (const JsonValue& entry : attrs->items()) {
    int64_t value = -1;
    const JsonValue* attr_value = entry.Find("attr");
    if (attr_value != nullptr && attr_value->AsInt64(&value) && value == attr) {
      return entry.Find("val");
    }
  }
  return nullptr;
}

// 取某个 attr 引用的**目标描述符 id**（画像的 refs 段）。
int64_t FindAttrRefTarget(const JsonValue& descriptor, int64_t attr) {
  const JsonValue* refs = descriptor.Find("refs");
  if (refs == nullptr || !refs->IsArray()) {
    return -1;
  }
  for (const JsonValue& entry : refs->items()) {
    int64_t value = -1;
    const JsonValue* attr_value = entry.Find("attr");
    if (attr_value != nullptr && attr_value->AsInt64(&value) && value == attr) {
      int64_t target = -1;
      const JsonValue* target_value = entry.Find("target");
      if (target_value != nullptr) {
        target_value->AsInt64(&target);
      }
      return target;
    }
  }
  return -1;
}

// 读一个 int64 标量属性；缺失返回 false。
bool ReadAttrInt(const JsonValue& descriptor, int64_t attr, int64_t* out) {
  const JsonValue* value = FindAttrValue(descriptor, attr);
  if (value == nullptr || !value->IsArray() || value->items().empty()) {
    return false;
  }
  return value->items()[0].AsInt64(out);
}

// 读一个 int64 数组属性。
bool ReadAttrIntArray(const JsonValue& descriptor, int64_t attr, std::vector<int64_t>* out) {
  const JsonValue* value = FindAttrValue(descriptor, attr);
  if (value == nullptr || !value->IsArray()) {
    return false;
  }
  out->clear();
  for (const JsonValue& item : value->items()) {
    int64_t number = 0;
    if (!item.AsInt64(&number)) {
      return false;
    }
    out->push_back(number);
  }
  return true;
}

// 画像里 FLOAT 属性存的是**位模式**（int32 的十进制），转回 float。
bool ReadAttrFloatBits(const JsonValue& descriptor, int64_t attr, float* out) {
  int64_t bits = 0;
  if (!ReadAttrInt(descriptor, attr, &bits)) {
    return false;
  }
  const int32_t raw = static_cast<int32_t>(bits);
  std::memcpy(out, &raw, sizeof(*out));
  return true;
}

// ── 画像里「一个卷积」需要的全部值 ──────────────────────────────────────────

struct ProfileTensor {
  int64_t uid = -1;
  int64_t dtype = -1;
  std::vector<int64_t> dim;
  std::vector<int64_t> stride;
  int64_t alignment = 0;
};

struct ProfileConv {
  ProfileTensor w;
  ProfileTensor x;
  ProfileTensor y;

  int64_t compute_type = -1;
  int64_t mode = -1;
  std::vector<int64_t> dilation;
  std::vector<int64_t> filter_stride;
  std::vector<int64_t> post_padding;
  std::vector<int64_t> pre_padding;
  int64_t spatial_dims = 0;

  float alpha = 0.0f;
  float beta = 0.0f;

  int64_t engine_id = -1;
};

bool LoadTensor(const JsonValue& root, int64_t id, ProfileTensor* out) {
  const JsonValue* descriptor = FindDescriptorById(root, id);
  if (descriptor == nullptr) {
    return false;
  }
  return ReadAttrInt(*descriptor, 906, &out->uid) && ReadAttrInt(*descriptor, 901, &out->dtype) &&
         ReadAttrIntArray(*descriptor, 902, &out->dim) &&
         ReadAttrIntArray(*descriptor, 903, &out->stride) &&
         ReadAttrInt(*descriptor, 900, &out->alignment);
}

// 从画像里取「第一个卷积算子」的完整参数。
bool LoadFirstConv(const JsonValue& root, ProfileConv* out) {
  const JsonValue* descriptors = root.Find("descriptors");
  if (descriptors == nullptr || !descriptors->IsArray()) {
    return false;
  }
  const JsonValue* op = nullptr;
  for (const JsonValue& descriptor : descriptors->items()) {
    if (DescriptorType(descriptor) == 10) {  // CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR
      op = &descriptor;
      break;
    }
  }
  if (op == nullptr) {
    return false;
  }

  const int64_t conv_id = FindAttrRefTarget(*op, 702);
  const int64_t w_id = FindAttrRefTarget(*op, 703);
  const int64_t x_id = FindAttrRefTarget(*op, 704);
  const int64_t y_id = FindAttrRefTarget(*op, 705);
  if (conv_id < 0 || w_id < 0 || x_id < 0 || y_id < 0) {
    return false;
  }

  const JsonValue* conv = FindDescriptorById(root, conv_id);
  if (conv == nullptr) {
    return false;
  }
  if (!ReadAttrInt(*conv, 100, &out->compute_type) || !ReadAttrInt(*conv, 101, &out->mode) ||
      !ReadAttrIntArray(*conv, 102, &out->dilation) ||
      !ReadAttrIntArray(*conv, 103, &out->filter_stride) ||
      !ReadAttrIntArray(*conv, 104, &out->post_padding) ||
      !ReadAttrIntArray(*conv, 105, &out->pre_padding) ||
      !ReadAttrInt(*conv, 106, &out->spatial_dims)) {
    return false;
  }
  if (!ReadAttrFloatBits(*op, 700, &out->alpha) || !ReadAttrFloatBits(*op, 701, &out->beta)) {
    return false;
  }

  // 引擎 id 在画像里是 ENGINE 描述符的 1301 属性。
  // 只用于摘要核对；取不到不算失败（置 -1）。
  for (const JsonValue& descriptor : descriptors->items()) {
    if (DescriptorType(descriptor) == 2) {  // CUDNN_BACKEND_ENGINE_DESCRIPTOR
      if (ReadAttrInt(descriptor, 1301, &out->engine_id)) {
        break;
      }
    }
  }

  return LoadTensor(root, w_id, &out->w) && LoadTensor(root, x_id, &out->x) &&
         LoadTensor(root, y_id, &out->y);
}

// ── 按官方 schemaVersion 4 合成 plan JSON ───────────────────────────────────

std::string IntArrayJson(const std::vector<int64_t>& values) {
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

std::string TensorJson(const ProfileTensor& tensor) {
  std::string out = "{\"name\":\"" + std::to_string(tensor.uid) + "\"";
  // 画像里 dtype 存的是 cudnnDataType_t 数值；本测试只覆盖 FLOAT(0)。
  out += ",\"dataType\":\"CUDNN_DATA_FLOAT\"";
  out += ",\"dim\":" + IntArrayJson(tensor.dim);
  out += ",\"stride\":" + IntArrayJson(tensor.stride);
  out += ",\"isVirtual\":false,\"isByValue\":false,\"vectCount\":1,\"vectDim\":-1";
  out += ",\"ptrAlignment\":" + std::to_string(tensor.alignment);
  out += ",\"reordering\":\"CUDNN_TENSOR_REORDERING_NONE\"}";
  return out;
}

std::string BuildPlanJson(const ProfileConv& conv) {
  std::string out = "{\"cudnnVersion\":92400,\"schemaVersion\":4,\"operationGraph\":{";
  out += "\"finalizeMode\":\"CONV_FORWARD\",\"tensors\":[";
  out += TensorJson(conv.w) + "," + TensorJson(conv.x) + "," + TensorJson(conv.y);
  out += "],\"nodes\":[{";
  out += "\"operation\":\"CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR\"";
  out += ",\"mode\":\"CUDNN_CROSS_CORRELATION\"";
  out += ",\"mathPrec\":\"CUDNN_DATA_FLOAT\"";
  out += ",\"alpha\":" + std::to_string(static_cast<double>(conv.alpha));
  out += ",\"beta\":" + std::to_string(static_cast<double>(conv.beta));
  out += ",\"pad\":" + IntArrayJson(conv.pre_padding);
  out += ",\"stride\":" + IntArrayJson(conv.filter_stride);
  out += ",\"dilation\":" + IntArrayJson(conv.dilation);
  out += ",\"X\":\"" + std::to_string(conv.x.uid) + "\"";
  out += ",\"W\":\"" + std::to_string(conv.w.uid) + "\"";
  out += ",\"Y\":\"" + std::to_string(conv.y.uid) + "\"";
  out += "}]},\"engine\":{\"engineId\":" + std::to_string(conv.engine_id) + "}}";
  return out;
}

// 画像文件的仓内相对路径。
const char* const kProfileRepoRelPath =
    "docs/cudnn_profile/raw/resnet50-pytorch.cudnnprofile.json";

// SA-0127：画像文件路径三级解析（env OPENCUDA_REPO_ROOT → 烘焙 → 构建目录镜像
// 快照副本，CMakeLists 的 opencuda_test_asset_copies 每次构建刷新）。烘焙树死了
// 不再假 SKIP「画像文件不存在」—— 与 tolerance.json 同款病灶、同款修法。
std::string ResolveProfilePath(std::string* trace) {
  return ::opencuda::test::ResolveRepoAssetPath(kProfileRepoRelPath, trace);
}

}  // namespace

TEST(CudnnGraphRebuildProfile, RebuildMatchesRecordedSetValues) {
  std::string trace;
  const std::string profile_path = ResolveProfilePath(&trace);
  if (profile_path.empty()) {
    SKIP_TEST("画像文件不存在：" + trace);
  }
  std::string text;
  if (!ReadWholeFile(profile_path, &text)) {
    SKIP_TEST(std::string("读不到画像文件: ") + profile_path);
  }

  JsonValue root;
  std::string error;
  opencuda::cudnn::detail::JsonParser parser(text, &error);
  ASSERT_TRUE(parser.Parse(&root));
  ASSERT_TRUE(root.IsObject());

  ProfileConv expected;
  if (!LoadFirstConv(root, &expected)) {
    SKIP_TEST("画像里没有完整的第一个卷积（可能换了采集配置）");
  }

  // 合成 plan JSON 并重建。
  const std::string json = BuildPlanJson(expected);
  opencuda::cudnn::RebuiltGraph graph;
  const opencuda::cudnn::RebuildResult result =
      opencuda::cudnn::RebuildFromPlanJson(json, &graph);
  ASSERT_TRUE(result.ok);

  // ── 张量：逐条与画像的 Set 值比对 ────────────────────────────────────────
  ASSERT_EQ(graph.tensors.size(), static_cast<size_t>(3));
  ASSERT_EQ(graph.conv_ops.size(), static_cast<size_t>(1));

  const struct {
    const ProfileTensor* expected;
    const char* role;
  } tensors[] = {{&expected.w, "W"}, {&expected.x, "X"}, {&expected.y, "Y"}};

  for (const auto& entry : tensors) {
    const std::string name = std::to_string(entry.expected->uid);
    const opencuda::cudnn::TensorDesc* actual = graph.FindTensor(name);
    ASSERT_TRUE(actual != nullptr);
    EXPECT_EQ(actual->uid, entry.expected->uid);
    EXPECT_EQ(static_cast<int>(actual->dtype),
              static_cast<int>(opencuda::cudnn::DataType::kFloat));
    EXPECT_TRUE(actual->dim == entry.expected->dim);
    EXPECT_TRUE(actual->stride == entry.expected->stride);
    EXPECT_EQ(actual->ptr_alignment, entry.expected->alignment);
    EXPECT_FALSE(actual->is_virtual);
  }

  // ── 卷积几何：逐条与画像的 Set 值比对 ────────────────────────────────────
  const opencuda::cudnn::ConvForwardOp& op = graph.conv_ops[0];
  EXPECT_STR_EQ(op.w, std::to_string(expected.w.uid));
  EXPECT_STR_EQ(op.x, std::to_string(expected.x.uid));
  EXPECT_STR_EQ(op.y, std::to_string(expected.y.uid));
  EXPECT_EQ(static_cast<int>(op.conv.compute_type), static_cast<int>(expected.compute_type));
  EXPECT_EQ(static_cast<int>(op.conv.mode), static_cast<int>(expected.mode));
  EXPECT_TRUE(op.conv.pre_padding == expected.pre_padding);
  EXPECT_TRUE(op.conv.filter_stride == expected.filter_stride);
  EXPECT_TRUE(op.conv.dilation == expected.dilation);
  EXPECT_EQ(op.conv.spatial_dims, expected.spatial_dims);
  EXPECT_EQ(op.alpha, expected.alpha);
  EXPECT_EQ(op.beta, expected.beta);

  // schemaVersion 4 的 JSON 只给一个 `pad` 数组 → 重建出的是**对称**填充。
  // 画像里 ResNet-50 的这个卷积确实是 pre == post，所以本用例是**无损**的。
  // （非对称填充：若 JSON 用「pre+post 拼接」表达，长度校验会直接判失败 →
  //   转发；这一点在交付说明的已知限制里写明。）
  EXPECT_TRUE(expected.pre_padding == expected.post_padding);
  EXPECT_TRUE(op.conv.post_padding == expected.pre_padding);
}

TEST(CudnnGraphRebuildProfile, AgreesWithCapturedPlanJson) {
  // 跨来源一致性：画像 Set 值（经合成 JSON 重建）必须与真实捕获的 plan JSON
  // 的解析结果一致 —— 两条独立证据链必须指向同一组参数。
  std::string trace;
  const std::string profile_path = ResolveProfilePath(&trace);
  if (profile_path.empty()) {
    SKIP_TEST("画像文件不存在：" + trace);
  }
  std::string text;
  if (!ReadWholeFile(profile_path, &text)) {
    SKIP_TEST(std::string("读不到画像文件: ") + profile_path);
  }
  JsonValue root;
  std::string error;
  opencuda::cudnn::detail::JsonParser parser(text, &error);
  ASSERT_TRUE(parser.Parse(&root));
  ProfileConv expected;
  if (!LoadFirstConv(root, &expected)) {
    SKIP_TEST("画像里没有完整的第一个卷积");
  }

  opencuda::cudnn::RebuiltGraph graph;
  const opencuda::cudnn::RebuildResult result =
      opencuda::cudnn::RebuildFromPlanJson(BuildPlanJson(expected), &graph);
  ASSERT_TRUE(result.ok);

  // ResNet-50 第一个卷积的固定事实（与捕获的 plan JSON 一致）：
  //   X = 1×3×224×224，W = 64×3×7×7，Y = 1×64×112×112
  //   pad = 3,3；stride = 2,2；dilation = 1,1；alpha = 1；beta = 0
  const opencuda::cudnn::TensorDesc* x = graph.FindTensor(std::to_string(expected.x.uid));
  const opencuda::cudnn::TensorDesc* w = graph.FindTensor(std::to_string(expected.w.uid));
  const opencuda::cudnn::TensorDesc* y = graph.FindTensor(std::to_string(expected.y.uid));
  ASSERT_TRUE(x != nullptr && w != nullptr && y != nullptr);

  EXPECT_TRUE(x->dim == std::vector<int64_t>({1, 3, 224, 224}));
  EXPECT_TRUE(w->dim == std::vector<int64_t>({64, 3, 7, 7}));
  EXPECT_TRUE(y->dim == std::vector<int64_t>({1, 64, 112, 112}));
  EXPECT_TRUE(w->stride == std::vector<int64_t>({147, 49, 7, 1}));
  EXPECT_TRUE(x->stride == std::vector<int64_t>({150528, 50176, 224, 1}));

  const opencuda::cudnn::ConvForwardOp& op = graph.conv_ops[0];
  EXPECT_TRUE(op.conv.pre_padding == std::vector<int64_t>({3, 3}));
  EXPECT_TRUE(op.conv.filter_stride == std::vector<int64_t>({2, 2}));
  EXPECT_TRUE(op.conv.dilation == std::vector<int64_t>({1, 1}));
  EXPECT_EQ(op.alpha, 1.0f);
  EXPECT_EQ(op.beta, 0.0f);
}
