// OpenCuda · cuDNN · 「图重建器」：把官方 plan 描述符里的卷积参数读回来
//
// 任务：T-m3-cudnn-graph-rebuild · SA-0027
//
// ── 这个文件干什么 ────────────────────────────────────────────────────────────
//
// `cudnnBackendExecute` 收到的 plan / variant pack 都是**官方的**不透明对象
// （描述符层全部转发官方，见 docs/adr/ADR-005）。要在 Execute 处「自己算卷积」
// （S2），第一步是把这些对象里的卷积参数**用公开 getter 读出来**，重建成一份
// 我们自己的普通结构体（不引用任何官方不透明类型）。
//
// 本文件就是那一步：**纯逻辑、零依赖、可单测**。
//   * 生产侧：`cudnn_backend_execute.cc` 用官方 getter 取到 plan 的 JSON 表示，
//     再调 `RebuildFromPlanJson()`；
//   * 单测侧：直接喂 JSON 文本，逐字段比对（`tests/unit/cudnn/`）。
//
// 为什么把逻辑放在**头文件**里（而不是 .cc）：
//   单元测试目标 `opencuda_unit_tests` 的 include 路径**不含** cuDNN 头目录
//   （CMakeLists.txt 只给 `libcudnn.so.9` 产物加 `OPENCUDA_CUDNN_INCLUDE_DIR`），
//   而本任务**不允许改 CMakeLists.txt**。所以：
//     * 本头文件**不包含 <cudnn.h>**（枚举值写死并注明出处）；
//     * 实现放进头文件（inline），`.cc` 与单测都能 include 同一份逻辑。
//
// ── 为什么读的是 plan 的 JSON 表示，而不是「顺着描述符链往下走」──────────────
//
// 任务书要求**先量**：36 个 core 属性能不能从已 finalize 的官方描述符里读回来。
// 实测（cuDNN 9.24 / RTX 4070 Laptop / 详见 docs/cudnn-profile.md §7）：
//
//   | 描述符        | 属性                              | 读回结果                |
//   | ------------- | --------------------------------- | ----------------------- |
//   | TENSOR        | DATA_TYPE/DIMENSIONS/STRIDES/UID  | ✅ 可读                 |
//   | TENSOR        | BYTE_ALIGNMENT                    | ❌ NOT_SUPPORTED(3000)  |
//   | CONVOLUTION   | COMP_TYPE/DILATIONS/STRIDES/PAD…  | ✅ 可读                 |
//   | CONVOLUTION   | CONV_MODE                         | ❌ BAD_PARAM_TYPE(2010) |
//   | OP_CONV_FWD   | ALPHA / BETA                      | ✅ 可读                 |
//   | OP_CONV_FWD   | CONV_DESC / X / W / Y             | ❌ NOT_INITIALIZED(1001)|
//   | OP_POINTWISE  | 全部（750-755）                   | ❌ NOT_SUPPORTED(3000)  |
//   | POINTWISE     | 全部（0-5）                       | ❌ NOT_SUPPORTED(3000)  |
//   | OPERATIONGRAPH| OPS (801) / HANDLE (800)          | ❌ NOT_SUPPORTED(3000)  |
//   | VARIANT_PACK  | UNIQUE_IDS / DATA_POINTERS        | ❌ NOT_SUPPORTED(3000)  |
//   | VARIANT_PACK  | WORKSPACE                         | ✅ 可读                 |
//
// **关键结论：所有「指向另一个描述符」的属性和所有「指针数组」都读不回来** →
// plan → engcfg → engine → graph → ops → op → tensor 这条链**走不通**。
//
// 但有一个**官方公开**的替代通道：
//   `CUDNN_ATTR_EXECUTION_PLAN_JSON_REPRESENTATION`（405，since 9.0.0）
//   —— 头文件原文：「The JSON representation of the serialized execution plan.
//   Serialization and deserialization can be done by getting and setting this
//   attribute」。实测在**框架真实创建的** plan 上可读，且携带**完整**的卷积图：
//   tensors（name/dtype/dim/stride/alignment/reordering）+ nodes（operation/
//   mode/mathPrec/alpha/beta/pad/stride/dilation/X/W/Y）+ engine（engineId/knobs）。
//
// 所以重建走 JSON。**唯一的缺口是 variant pack 的设备指针表**（1000/1001 读不到）
// —— 该缺口已由 SA-0028 用「**只读记录**」补上（人类 2026-12-03 确认，
// ADR-005 §3.0「修订 R1」）：框架调 `cudnnBackendSetAttribute` 设置变体包的
// 1000/1001/1003 时我们抄一份进旁路表（cudnn_pointer_table.h），Execute 时查表
// 填进 `RebuiltGraph::pointers`。**仍然不猜** —— 表里查不到就是
// `available == false`，S2 据此决定「这次不自己算」。
//
// ── 「识别不出就转发」的判据 ─────────────────────────────────────────────────
//
// 只有**整张图都被认出来**才算重建成功；否则返回 false（调用方直接转发官方）：
//   * JSON 解析失败 / 顶层字段缺失；
//   * 出现不认识的算子（既不是 conv forward，也不是 pointwise）；
//   * 任一 conv 算子的必需字段缺失或自相矛盾（pad/stride/dilation 长度不一致…）；
//   * 任一 tensor 的 dtype 名字不认识 / dim 与 stride 长度不一致。
//
// 这样「遇到新图就转发」是**结构性**保证，不是靠人记得加兜底。

#ifndef OPENCUDA_LIBCUDART_CUDNN_CUDNN_GRAPH_REBUILD_H_
#define OPENCUDA_LIBCUDART_CUDNN_CUDNN_GRAPH_REBUILD_H_

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "cudnn_pointer_table.h"

namespace opencuda {
namespace cudnn {

// ════════════════════════════════════════════════════════════════════════════
// 一、与官方数值对齐的枚举（**写死**，不 include <cudnn.h>）
// ════════════════════════════════════════════════════════════════════════════
//
// 数值取自官方公开头文件 `cudnn_graph.h`（cuDNN 9.24）。写死的原因见文件头：
// 单测的 include 路径里没有 cuDNN 头。**改动这些数值 = 改变 ABI**，不要动。

// cudnnDataType_t（cudnn_graph.h：CUDNN_DATA_FLOAT = 0 …）
enum class DataType : int32_t {
  kFloat = 0,
  kDouble = 1,
  kHalf = 2,
  kInt8 = 3,
  kInt32 = 4,
  kInt8x4 = 5,
  kUint8 = 6,
  kUint8x4 = 7,
  kBfloat16 = 9,
  kInt64 = 10,
  kBoolean = 11,
  kFp8E4m3 = 12,
  kFp8E5m2 = 13,
  kFastFloatForFp8 = 14,
  kFp8E8m0 = 15,
  kFp4E2m1 = 16,
  kInt4 = 17,
  kUint4 = 18,
  kUint32 = 19,
  kComplexFp32 = 20,
  kComplexFp64 = 21,
  kUnknown = -1,
};

// cudnnConvolutionMode_t（cudnn_graph.h：CUDNN_CONVOLUTION = 0，CUDNN_CROSS_CORRELATION = 1）
enum class ConvMode : int32_t {
  kConvolution = 0,
  kCrossCorrelation = 1,
  kUnknown = -1,
};

// 一个算子在 JSON 里的 `operation` 字段（= 官方描述符类型名）。
// 只有这两种进 S1；其余一律视为「不认识」→ 转发。
inline constexpr const char* kOpConvForward =
    "CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR";
inline constexpr const char* kOpPointwise = "CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR";

// ════════════════════════════════════════════════════════════════════════════
// 二、重建出来的结构体（我们自己的，**不引用**任何官方不透明类型）
// ════════════════════════════════════════════════════════════════════════════

// 一个张量的公开属性（对应 CUDNN_ATTR_TENSOR_*）。
struct TensorDesc {
  // JSON 里的 `name`。官方把「张量唯一 id」序列化成了字符串（实测 "119"/"120"/"121"），
  // 所以这里同时保留原始字符串（用于 X/W/Y 的交叉引用）与解析出的整数 uid。
  std::string name;
  int64_t uid = -1;
  DataType dtype = DataType::kUnknown;
  std::vector<int64_t> dim;     // CUDNN_ATTR_TENSOR_DIMENSIONS
  std::vector<int64_t> stride;  // CUDNN_ATTR_TENSOR_STRIDES
  bool is_virtual = false;      // CUDNN_ATTR_TENSOR_IS_VIRTUAL
  bool is_by_value = false;     // 值语义（不是设备内存指针）
  int64_t vect_count = 1;       // 向量化信息（引擎相关，S2 用得到就留着）
  int64_t vect_dim = -1;
  int64_t ptr_alignment = 0;    // 对应 CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT（该属性**读不回**，只能从 JSON 拿）
  std::string reordering;       // CUDNN_TENSOR_REORDERING_* 的原始名字
};

// 卷积算子的「几何」部分（对应 CUDNN_ATTR_CONVOLUTION_*）。
struct ConvDesc {
  DataType compute_type = DataType::kUnknown;  // CUDNN_ATTR_CONVOLUTION_COMP_TYPE
  ConvMode mode = ConvMode::kUnknown;          // CUDNN_ATTR_CONVOLUTION_CONV_MODE
  int64_t spatial_dims = 0;                    // = pad/stride/dilation 的长度（1..3）
  std::vector<int64_t> pre_padding;            // CUDNN_ATTR_CONVOLUTION_PRE_PADDINGS
  std::vector<int64_t> post_padding;           // CUDNN_ATTR_CONVOLUTION_POST_PADDINGS
  std::vector<int64_t> dilation;               // CUDNN_ATTR_CONVOLUTION_DILATIONS
  std::vector<int64_t> filter_stride;          // CUDNN_ATTR_CONVOLUTION_FILTER_STRIDES

  // 分组卷积的组数（**默认 1**）。
  //
  // ⚠️ **实测（cuDNN 9.24）**：backend API 的卷积描述符**没有** group 属性
  //    （CUDNN_ATTR_CONVOLUTION_* 只有 COMP_TYPE / CONV_MODE / DILATIONS /
  //    FILTER_STRIDES / POST_PADDINGS / PRE_PADDINGS / SPATIAL_DIMS），
  //    plan JSON 的字段表里也没有 group（实测 cuDNN 库里的 JSON 键集合）。
  //    分组卷积在 backend API 里表达成「多个卷积算子」。
  //    → 所以这个字段在当前版本**永远是 1**；它存在只是为了让
  //    「group != 1 就转发」这条判据**显式存在**，而不是靠「现在没有 group」
  //    这个事实来兜底。**不要**用「C 与 K 的整除关系」去猜 group。
  int64_t group_count = 1;
};

// 一个 conv forward 算子。
struct ConvForwardOp {
  ConvDesc conv;
  std::string x;  // 引用 TensorDesc::name
  std::string w;
  std::string y;
  float alpha = 1.0f;  // CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_ALPHA
  float beta = 0.0f;   // CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_BETA
};

// 非卷积算子：S1 只记录「它是什么」，不解析内部字段（S3 才做融合）。
// 之所以还要记录，是因为 JAX/XLA 的图是「卷积 + pointwise」，
// 只认卷积会把 JAX 全判成「不认识」→ 与 S1 的覆盖目标不符。
struct OtherOp {
  std::string operation;
  std::string mode;  // pointwise 的 mode（有就记，没有就空）
};

// 重建结果。
struct RebuiltGraph {
  int schema_version = 0;  // JSON 的 schemaVersion（实测 4）
  int cudnn_version = 0;   // JSON 的 cudnnVersion（实测 92400）
  std::string finalize_mode;

  std::vector<TensorDesc> tensors;
  std::vector<ConvForwardOp> conv_ops;
  std::vector<OtherOp> other_ops;

  int64_t engine_id = -1;  // JSON 的 engine.engineId
  std::vector<std::pair<std::string, int64_t>> knob_choices;

  // 变体包的指针表（结构体定义在 cudnn_pointer_table.h，与「抄表 / 查表」的
  // 纯逻辑放在一起，那边有完整的实测依据与边界说明）。
  //
  // SA-0028 起由 cudnnBackendExecute 从旁路表填入；填不进去就是
  // `available == false`（**显式状态**：S2 据此转发，而不是拿到一堆 nullptr），
  // 见 ADR-005 §3.0「修订 R1」。
  PointerTable pointers;

  size_t json_bytes = 0;  // 原始 JSON 的字节数（观测钩子用）

  // 按名字找张量；找不到返回 nullptr。
  const TensorDesc* FindTensor(const std::string& name) const {
    for (const TensorDesc& t : tensors) {
      if (t.name == name) {
        return &t;
      }
    }
    return nullptr;
  }
};

// 重建的成败 + 失败原因（失败原因会进日志/观测钩子，便于现场定位「为什么没重建」）。
struct RebuildResult {
  bool ok = false;
  std::string reason;
};

// ════════════════════════════════════════════════════════════════════════════
// 三、极简 JSON 解析器（只为本任务服务，不追求通用）
// ════════════════════════════════════════════════════════════════════════════
//
// 为什么不引第三方：AGENTS.md §0.3「引入重量级第三方依赖」要问人类；
// 而 plan JSON 的语法子集很小（对象/数组/字符串/数字/true/false/null）。
//
// 一个刻意的设计：数字**同时**保留原始文本 → 整数用 strtoll 精确取值
// （double 在 >2^53 时会丢精度，而 dim/stride 是 int64）。

class JsonValue {
 public:
  enum class Type { kNull, kBool, kNumber, kString, kArray, kObject };

  Type type() const { return type_; }
  bool IsNull() const { return type_ == Type::kNull; }
  bool IsBool() const { return type_ == Type::kBool; }
  bool IsNumber() const { return type_ == Type::kNumber; }
  bool IsString() const { return type_ == Type::kString; }
  bool IsArray() const { return type_ == Type::kArray; }
  bool IsObject() const { return type_ == Type::kObject; }

  bool AsBool() const { return bool_; }
  double AsDouble() const { return num_; }
  const std::string& AsString() const { return str_; }

  // 整数取值：数字用原始文本 strtoll（精确）；字符串尝试按十进制解析。
  // 解析不了返回 false（**不猜**）。
  bool AsInt64(int64_t* out) const {
    if (out == nullptr) {
      return false;
    }
    const char* text = nullptr;
    if (type_ == Type::kNumber) {
      text = num_raw_.c_str();
    } else if (type_ == Type::kString) {
      text = str_.c_str();
    } else {
      return false;
    }
    char* end = nullptr;
    const long long v = std::strtoll(text, &end, 10);
    if (end == text) {
      return false;
    }
    *out = static_cast<int64_t>(v);
    return true;
  }

  // 对象取成员；不是对象或没有该键 → nullptr。
  const JsonValue* Find(const char* key) const {
    if (type_ != Type::kObject || key == nullptr) {
      return nullptr;
    }
    for (const auto& kv : members_) {
      if (kv.first == key) {
        return &kv.second;
      }
    }
    return nullptr;
  }

  // 数组元素；不是数组 → 空。
  const std::vector<JsonValue>& items() const { return items_; }
  // 对象成员（保序）；不是对象 → 空。
  const std::vector<std::pair<std::string, JsonValue>>& members() const { return members_; }
  size_t size() const { return type_ == Type::kArray ? items_.size() : members_.size(); }

  // 供解析器写入。
  void SetNull() { type_ = Type::kNull; }
  void SetBool(bool v) {
    type_ = Type::kBool;
    bool_ = v;
  }
  void SetNumber(double v, std::string raw) {
    type_ = Type::kNumber;
    num_ = v;
    num_raw_ = std::move(raw);
  }
  void SetString(std::string v) {
    type_ = Type::kString;
    str_ = std::move(v);
  }
  void SetArray(std::vector<JsonValue> v) {
    type_ = Type::kArray;
    items_ = std::move(v);
  }
  void SetObject(std::vector<std::pair<std::string, JsonValue>> v) {
    type_ = Type::kObject;
    members_ = std::move(v);
  }

 private:
  Type type_ = Type::kNull;
  bool bool_ = false;
  double num_ = 0.0;
  std::string num_raw_;
  std::string str_;
  std::vector<JsonValue> items_;
  std::vector<std::pair<std::string, JsonValue>> members_;
};

namespace detail {

// 递归下降解析器。深度上限防止病态输入把栈打穿
// （JSON 来自官方库，但「永不崩」是 S1 的硬要求）。
class JsonParser {
 public:
  JsonParser(const std::string& text, std::string* error) : text_(text), error_(error) {}

  bool Parse(JsonValue* out) {
    SkipSpace();
    if (!ParseValue(out, 0)) {
      return false;
    }
    SkipSpace();
    if (pos_ != text_.size()) {
      return Fail("trailing characters");
    }
    return true;
  }

 private:
  static constexpr int kMaxDepth = 64;

  bool Fail(const char* why) {
    if (error_ != nullptr && error_->empty()) {
      *error_ = std::string(why) + " at offset " + std::to_string(pos_);
    }
    return false;
  }

  void SkipSpace() {
    while (pos_ < text_.size()) {
      const char c = text_[pos_];
      if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
        ++pos_;
      } else {
        break;
      }
    }
  }

  bool Consume(char c) {
    if (pos_ < text_.size() && text_[pos_] == c) {
      ++pos_;
      return true;
    }
    return false;
  }

  bool ParseLiteral(const char* lit) {
    const size_t n = std::strlen(lit);
    if (text_.compare(pos_, n, lit) != 0) {
      return false;
    }
    pos_ += n;
    return true;
  }

  bool ParseValue(JsonValue* out, int depth) {
    if (depth > kMaxDepth) {
      return Fail("nesting too deep");
    }
    if (pos_ >= text_.size()) {
      return Fail("unexpected end of input");
    }
    const char c = text_[pos_];
    if (c == '{') {
      return ParseObject(out, depth);
    }
    if (c == '[') {
      return ParseArray(out, depth);
    }
    if (c == '"') {
      std::string s;
      if (!ParseString(&s)) {
        return false;
      }
      out->SetString(std::move(s));
      return true;
    }
    if (c == 't') {
      if (!ParseLiteral("true")) {
        return Fail("bad literal");
      }
      out->SetBool(true);
      return true;
    }
    if (c == 'f') {
      if (!ParseLiteral("false")) {
        return Fail("bad literal");
      }
      out->SetBool(false);
      return true;
    }
    if (c == 'n') {
      if (!ParseLiteral("null")) {
        return Fail("bad literal");
      }
      out->SetNull();
      return true;
    }
    return ParseNumber(out);
  }

  bool ParseObject(JsonValue* out, int depth) {
    if (!Consume('{')) {
      return Fail("expected '{'");
    }
    std::vector<std::pair<std::string, JsonValue>> members;
    SkipSpace();
    if (Consume('}')) {
      out->SetObject(std::move(members));
      return true;
    }
    while (true) {
      SkipSpace();
      std::string key;
      if (!ParseString(&key)) {
        return false;
      }
      SkipSpace();
      if (!Consume(':')) {
        return Fail("expected ':'");
      }
      SkipSpace();
      JsonValue value;
      if (!ParseValue(&value, depth + 1)) {
        return false;
      }
      members.emplace_back(std::move(key), std::move(value));
      SkipSpace();
      if (Consume(',')) {
        continue;
      }
      if (Consume('}')) {
        break;
      }
      return Fail("expected ',' or '}'");
    }
    out->SetObject(std::move(members));
    return true;
  }

  bool ParseArray(JsonValue* out, int depth) {
    if (!Consume('[')) {
      return Fail("expected '['");
    }
    std::vector<JsonValue> items;
    SkipSpace();
    if (Consume(']')) {
      out->SetArray(std::move(items));
      return true;
    }
    while (true) {
      SkipSpace();
      JsonValue value;
      if (!ParseValue(&value, depth + 1)) {
        return false;
      }
      items.push_back(std::move(value));
      SkipSpace();
      if (Consume(',')) {
        continue;
      }
      if (Consume(']')) {
        break;
      }
      return Fail("expected ',' or ']'");
    }
    out->SetArray(std::move(items));
    return true;
  }

  bool ParseString(std::string* out) {
    if (!Consume('"')) {
      return Fail("expected '\"'");
    }
    out->clear();
    while (pos_ < text_.size()) {
      const char c = text_[pos_++];
      if (c == '"') {
        return true;
      }
      if (c != '\\') {
        out->push_back(c);
        continue;
      }
      if (pos_ >= text_.size()) {
        return Fail("unterminated escape");
      }
      const char e = text_[pos_++];
      switch (e) {
        case '"': out->push_back('"'); break;
        case '\\': out->push_back('\\'); break;
        case '/': out->push_back('/'); break;
        case 'b': out->push_back('\b'); break;
        case 'f': out->push_back('\f'); break;
        case 'n': out->push_back('\n'); break;
        case 'r': out->push_back('\r'); break;
        case 't': out->push_back('\t'); break;
        case 'u': {
          // \uXXXX：只处理 BMP，且编码成 UTF-8（本任务的 JSON 里没有非 ASCII，
          // 但「解析不了就报错」比「静默吞掉」安全）。
          if (pos_ + 4 > text_.size()) {
            return Fail("bad \\u escape");
          }
          unsigned code = 0;
          for (int i = 0; i < 4; ++i) {
            const char h = text_[pos_ + i];
            code <<= 4;
            if (h >= '0' && h <= '9') {
              code |= static_cast<unsigned>(h - '0');
            } else if (h >= 'a' && h <= 'f') {
              code |= static_cast<unsigned>(h - 'a' + 10);
            } else if (h >= 'A' && h <= 'F') {
              code |= static_cast<unsigned>(h - 'A' + 10);
            } else {
              return Fail("bad \\u escape");
            }
          }
          pos_ += 4;
          if (code < 0x80) {
            out->push_back(static_cast<char>(code));
          } else if (code < 0x800) {
            out->push_back(static_cast<char>(0xC0 | (code >> 6)));
            out->push_back(static_cast<char>(0x80 | (code & 0x3F)));
          } else {
            out->push_back(static_cast<char>(0xE0 | (code >> 12)));
            out->push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
            out->push_back(static_cast<char>(0x80 | (code & 0x3F)));
          }
          break;
        }
        default:
          return Fail("unknown escape");
      }
    }
    return Fail("unterminated string");
  }

  bool ParseNumber(JsonValue* out) {
    const size_t start = pos_;
    if (pos_ < text_.size() && (text_[pos_] == '-' || text_[pos_] == '+')) {
      ++pos_;
    }
    bool any_digit = false;
    while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9') {
      ++pos_;
      any_digit = true;
    }
    if (pos_ < text_.size() && text_[pos_] == '.') {
      ++pos_;
      while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9') {
        ++pos_;
        any_digit = true;
      }
    }
    if (!any_digit) {
      return Fail("bad number");
    }
    if (pos_ < text_.size() && (text_[pos_] == 'e' || text_[pos_] == 'E')) {
      ++pos_;
      if (pos_ < text_.size() && (text_[pos_] == '-' || text_[pos_] == '+')) {
        ++pos_;
      }
      bool exp_digit = false;
      while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9') {
        ++pos_;
        exp_digit = true;
      }
      if (!exp_digit) {
        return Fail("bad exponent");
      }
    }
    const std::string raw = text_.substr(start, pos_ - start);
    out->SetNumber(std::strtod(raw.c_str(), nullptr), raw);
    return true;
  }

  const std::string& text_;
  std::string* error_;
  size_t pos_ = 0;
};

// JSON 里的 dtype 名字 → 枚举。**只认白名单**：不认识就失败（→ 转发）。
inline bool ParseDataTypeName(const std::string& name, DataType* out) {
  struct Entry {
    const char* name;
    DataType value;
  };
  static constexpr Entry kTable[] = {
      {"CUDNN_DATA_FLOAT", DataType::kFloat},
      {"CUDNN_DATA_DOUBLE", DataType::kDouble},
      {"CUDNN_DATA_HALF", DataType::kHalf},
      {"CUDNN_DATA_INT8", DataType::kInt8},
      {"CUDNN_DATA_INT32", DataType::kInt32},
      {"CUDNN_DATA_INT8x4", DataType::kInt8x4},
      {"CUDNN_DATA_UINT8", DataType::kUint8},
      {"CUDNN_DATA_UINT8x4", DataType::kUint8x4},
      {"CUDNN_DATA_BFLOAT16", DataType::kBfloat16},
      {"CUDNN_DATA_INT64", DataType::kInt64},
      {"CUDNN_DATA_BOOLEAN", DataType::kBoolean},
      {"CUDNN_DATA_FP8_E4M3", DataType::kFp8E4m3},
      {"CUDNN_DATA_FP8_E5M2", DataType::kFp8E5m2},
      {"CUDNN_DATA_FAST_FLOAT_FOR_FP8", DataType::kFastFloatForFp8},
      {"CUDNN_DATA_FP8_E8M0", DataType::kFp8E8m0},
      {"CUDNN_DATA_FP4_E2M1", DataType::kFp4E2m1},
      {"CUDNN_DATA_INT4", DataType::kInt4},
      {"CUDNN_DATA_UINT4", DataType::kUint4},
      {"CUDNN_DATA_UINT32", DataType::kUint32},
      {"CUDNN_DATA_COMPLEX_FP32", DataType::kComplexFp32},
      {"CUDNN_DATA_COMPLEX_FP64", DataType::kComplexFp64},
  };
  for (const Entry& e : kTable) {
    if (name == e.name) {
      *out = e.value;
      return true;
    }
  }
  return false;
}

// JSON 里的 conv mode 名字 → 枚举。
inline bool ParseConvModeName(const std::string& name, ConvMode* out) {
  if (name == "CUDNN_CONVOLUTION") {
    *out = ConvMode::kConvolution;
    return true;
  }
  if (name == "CUDNN_CROSS_CORRELATION") {
    *out = ConvMode::kCrossCorrelation;
    return true;
  }
  return false;
}

// 读一个「int64 数组」字段（dim / stride / pad …）。
inline bool ReadIntArray(const JsonValue& parent, const char* key, std::vector<int64_t>* out) {
  const JsonValue* value = parent.Find(key);
  if (value == nullptr || !value->IsArray()) {
    return false;
  }
  out->clear();
  for (const JsonValue& item : value->items()) {
    int64_t v = 0;
    if (!item.AsInt64(&v)) {
      return false;
    }
    out->push_back(v);
  }
  return true;
}

// 读一个「数字」字段（alpha / beta / engineId …）。
inline bool ReadDouble(const JsonValue& parent, const char* key, double* out) {
  const JsonValue* value = parent.Find(key);
  if (value == nullptr || !value->IsNumber()) {
    return false;
  }
  *out = value->AsDouble();
  return true;
}

inline bool ReadInt(const JsonValue& parent, const char* key, int64_t* out) {
  const JsonValue* value = parent.Find(key);
  if (value == nullptr) {
    return false;
  }
  return value->AsInt64(out);
}

inline bool ReadString(const JsonValue& parent, const char* key, std::string* out) {
  const JsonValue* value = parent.Find(key);
  if (value == nullptr || !value->IsString()) {
    return false;
  }
  *out = value->AsString();
  return true;
}

// 解析一个 tensor 节点。
inline bool ParseTensor(const JsonValue& node, TensorDesc* out, std::string* why) {
  const JsonValue* name = node.Find("name");
  if (name == nullptr || !name->IsString() || name->AsString().empty()) {
    *why = "tensor without name";
    return false;
  }
  out->name = name->AsString();
  // name 是官方序列化出来的张量 uid；不是数字也不致命（保留 -1），
  // 但 S2 需要 uid 对指针表 —— 所以这里**不**因此判失败，只是留 -1。
  int64_t uid = -1;
  if (name->AsInt64(&uid)) {
    out->uid = uid;
  }

  std::string dtype_name;
  if (!ReadString(node, "dataType", &dtype_name)) {
    *why = "tensor " + out->name + " without dataType";
    return false;
  }
  if (!ParseDataTypeName(dtype_name, &out->dtype)) {
    *why = "tensor " + out->name + " has unknown dataType " + dtype_name;
    return false;
  }
  if (!ReadIntArray(node, "dim", &out->dim) || out->dim.empty()) {
    *why = "tensor " + out->name + " without dim";
    return false;
  }
  if (!ReadIntArray(node, "stride", &out->stride)) {
    *why = "tensor " + out->name + " without stride";
    return false;
  }
  if (out->stride.size() != out->dim.size()) {
    *why = "tensor " + out->name + " dim/stride length mismatch";
    return false;
  }
  if (const JsonValue* v = node.Find("isVirtual"); v != nullptr && v->IsBool()) {
    out->is_virtual = v->AsBool();
  }
  if (const JsonValue* v = node.Find("isByValue"); v != nullptr && v->IsBool()) {
    out->is_by_value = v->AsBool();
  }
  int64_t scalar = 0;
  if (ReadInt(node, "vectCount", &scalar)) {
    out->vect_count = scalar;
  }
  if (ReadInt(node, "vectDim", &scalar)) {
    out->vect_dim = scalar;
  }
  if (ReadInt(node, "ptrAlignment", &scalar)) {
    out->ptr_alignment = scalar;
  }
  std::string reordering;
  if (ReadString(node, "reordering", &reordering)) {
    out->reordering = reordering;
  }
  return true;
}

// 解析一个 conv forward 节点。
inline bool ParseConvForward(const JsonValue& node, ConvForwardOp* out, std::string* why) {
  if (!ReadString(node, "X", &out->x) || !ReadString(node, "W", &out->w) ||
      !ReadString(node, "Y", &out->y)) {
    *why = "conv op without X/W/Y";
    return false;
  }
  std::string mode_name;
  if (!ReadString(node, "mode", &mode_name)) {
    *why = "conv op without mode";
    return false;
  }
  if (!ParseConvModeName(mode_name, &out->conv.mode)) {
    *why = "conv op has unknown mode " + mode_name;
    return false;
  }
  std::string math_prec;
  if (!ReadString(node, "mathPrec", &math_prec)) {
    *why = "conv op without mathPrec";
    return false;
  }
  if (!ParseDataTypeName(math_prec, &out->conv.compute_type)) {
    *why = "conv op has unknown mathPrec " + math_prec;
    return false;
  }
  if (!ReadIntArray(node, "pad", &out->conv.pre_padding) ||
      !ReadIntArray(node, "stride", &out->conv.filter_stride) ||
      !ReadIntArray(node, "dilation", &out->conv.dilation)) {
    *why = "conv op without pad/stride/dilation";
    return false;
  }
  // 实测（schemaVersion 4）JSON 只给一个 `pad` 数组 → 前后填充相同。
  // backend API 其实允许 PRE/POST 不同（CUDNN_ATTR_CONVOLUTION_PRE/POST_PADDINGS），
  // 若将来 schema 用别的键表达非对称填充，**宁可转发也不要猜**：
  if (node.Find("prePad") != nullptr || node.Find("postPad") != nullptr ||
      node.Find("prePadding") != nullptr || node.Find("postPadding") != nullptr) {
    *why = "conv op uses asymmetric padding (unsupported by this schema reader)";
    return false;
  }
  out->conv.post_padding = out->conv.pre_padding;
  out->conv.spatial_dims = static_cast<int64_t>(out->conv.pre_padding.size());
  if (out->conv.spatial_dims < 1 || out->conv.spatial_dims > 3) {
    *why = "conv op has unsupported spatial dims";
    return false;
  }
  if (out->conv.filter_stride.size() != out->conv.pre_padding.size() ||
      out->conv.dilation.size() != out->conv.pre_padding.size()) {
    *why = "conv op pad/stride/dilation length mismatch";
    return false;
  }
  double alpha = 0.0;
  double beta = 0.0;
  if (!ReadDouble(node, "alpha", &alpha) || !ReadDouble(node, "beta", &beta)) {
    *why = "conv op without alpha/beta";
    return false;
  }
  out->alpha = static_cast<float>(alpha);
  out->beta = static_cast<float>(beta);

  // group（**可选**）：当前版本的 JSON 里**没有**这个字段（实测），
  // 所以缺省就是 1。若将来出现了，就按它读 —— **不猜**。
  int64_t group = 1;
  if (ReadInt(node, "group", &group) || ReadInt(node, "groupCount", &group)) {
    if (group < 1) {
      *why = "conv op has invalid group count";
      return false;
    }
    out->conv.group_count = group;
  }
  return true;
}

}  // namespace detail

// ════════════════════════════════════════════════════════════════════════════
// 四、对外入口：JSON → RebuiltGraph
// ════════════════════════════════════════════════════════════════════════════

// 把 plan 的 JSON 表示重建成我们自己的结构体。
//
// 返回 ok == false 时，`out` 的内容**不可用**（调用方必须直接转发官方）。
inline RebuildResult RebuildFromPlanJson(const std::string& json, RebuiltGraph* out) {
  RebuildResult result;
  if (out == nullptr) {
    result.reason = "null output";
    return result;
  }
  *out = RebuiltGraph();
  out->json_bytes = json.size();

  JsonValue root;
  std::string parse_error;
  detail::JsonParser parser(json, &parse_error);
  if (!parser.Parse(&root) || !root.IsObject()) {
    result.reason = "plan json is not a json object";
    if (!parse_error.empty()) {
      result.reason += " (" + parse_error + ")";
    }
    return result;
  }

  int64_t number = 0;
  if (detail::ReadInt(root, "schemaVersion", &number)) {
    out->schema_version = static_cast<int>(number);
  }
  if (detail::ReadInt(root, "cudnnVersion", &number)) {
    out->cudnn_version = static_cast<int>(number);
  }

  const JsonValue* graph = root.Find("operationGraph");
  if (graph == nullptr || !graph->IsObject()) {
    result.reason = "plan json without operationGraph";
    return result;
  }
  // 实测（schemaVersion 4）：finalizeMode 在 operationGraph 里，不在顶层。
  detail::ReadString(*graph, "finalizeMode", &out->finalize_mode);

  const JsonValue* tensors = graph->Find("tensors");
  if (tensors == nullptr || !tensors->IsArray() || tensors->items().empty()) {
    result.reason = "operationGraph without tensors";
    return result;
  }
  for (const JsonValue& node : tensors->items()) {
    TensorDesc tensor;
    if (!detail::ParseTensor(node, &tensor, &result.reason)) {
      return result;
    }
    out->tensors.push_back(std::move(tensor));
  }

  const JsonValue* nodes = graph->Find("nodes");
  if (nodes == nullptr || !nodes->IsArray() || nodes->items().empty()) {
    result.reason = "operationGraph without nodes";
    return result;
  }
  for (const JsonValue& node : nodes->items()) {
    std::string operation;
    if (!detail::ReadString(node, "operation", &operation)) {
      result.reason = "node without operation";
      return result;
    }
    if (operation == kOpConvForward) {
      ConvForwardOp op;
      if (!detail::ParseConvForward(node, &op, &result.reason)) {
        return result;
      }
      out->conv_ops.push_back(std::move(op));
    } else if (operation == kOpPointwise) {
      OtherOp other;
      other.operation = operation;
      detail::ReadString(node, "mode", &other.mode);
      out->other_ops.push_back(std::move(other));
    } else {
      result.reason = "unsupported operation " + operation;
      return result;
    }
  }
  if (out->conv_ops.empty()) {
    result.reason = "no convolution forward op in graph";
    return result;
  }

  // conv 引用的张量必须都在 tensors 里（否则参数不完整 → 不算重建成功）。
  for (const ConvForwardOp& op : out->conv_ops) {
    for (const std::string* name : {&op.x, &op.w, &op.y}) {
      if (out->FindTensor(*name) == nullptr) {
        result.reason = "conv op references unknown tensor " + *name;
        return result;
      }
    }
  }

  if (const JsonValue* engine = root.Find("engine"); engine != nullptr && engine->IsObject()) {
    detail::ReadInt(*engine, "engineId", &out->engine_id);
    if (const JsonValue* knobs = engine->Find("knobChoices");
        knobs != nullptr && knobs->IsObject()) {
      for (const auto& kv : knobs->members()) {
        int64_t value = 0;
        if (kv.second.AsInt64(&value)) {
          out->knob_choices.emplace_back(kv.first, value);
        }
      }
    }
  }

  result.ok = true;
  return result;
}

// ════════════════════════════════════════════════════════════════════════════
// 五、观测钩子用的摘要（稳定、单行、可逐字符断言）
// ════════════════════════════════════════════════════════════════════════════

namespace detail {

inline std::string JoinInts(const std::vector<int64_t>& values) {
  std::string out;
  for (size_t i = 0; i < values.size(); ++i) {
    if (i != 0) {
      out.push_back(',');
    }
    out += std::to_string(values[i]);
  }
  return out;
}

inline std::string DescribeTensor(const TensorDesc* tensor) {
  if (tensor == nullptr) {
    return "?";
  }
  char head[128];
  std::snprintf(head, sizeof(head), "uid%lld,dt%d,dim", static_cast<long long>(tensor->uid),
                static_cast<int>(tensor->dtype));
  return std::string(head) + JoinInts(tensor->dim) + ",stride" + JoinInts(tensor->stride);
}

// 在指针表里按张量 uid 找设备地址。
//
// 返回 false 表示「表里没有这个 uid」—— 与「找到了但值是 NULL」要区分开：
// 前者打印 `?`，后者打印 `(nil)`（glibc 的 %p 对 NULL 的输出）。
inline bool FindDataPointer(const PointerTable& table, const TensorDesc* tensor, void** out) {
  if (!table.available || tensor == nullptr || tensor->uid < 0 || out == nullptr) {
    return false;
  }
  const size_t count = table.unique_ids.size();
  const size_t limit = table.data_pointers.size() < count ? table.data_pointers.size() : count;
  for (size_t i = 0; i < limit; ++i) {
    if (table.unique_ids[i] == tensor->uid) {
      *out = table.data_pointers[i];
      return true;
    }
  }
  return false;
}

// 摘要里的一个地址字段。找不到 → `?`（绝不打印「看起来像指针」的东西）。
inline std::string DescribePointer(const PointerTable& table, const TensorDesc* tensor) {
  void* pointer = nullptr;
  if (!FindDataPointer(table, tensor, &pointer)) {
    return "?";
  }
  char buffer[32];
  std::snprintf(buffer, sizeof(buffer), "%p", pointer);
  return std::string(buffer);
}

}  // namespace detail

// 一行摘要。字段顺序固定（单测逐字符比对；差分侧用 grep 即可）。
//
// 形如：
//   ok=1 schema=4 cudnn=92400 tensors=3 conv_ops=1 other_ops=0 engine=28
//   knobs=CUDNN_KNOB_TYPE_TILE_SIZE:3,CUDNN_KNOB_TYPE_USE_TEX:0
//   x=uid120,dt0,dim1,3,224,224,stride150528,50176,224,1
//   w=... y=... alpha=1 beta=0 mode=1 pad=3,3 post=3,3 dil=1,1 stride=2,2 ptrs=0
//
// 指针表可查到时（SA-0028 起）末尾变成：
//   … stride=2,2 ptrs=1 x=0x7f... w=0x7f... y=0x7f... ws=(nil)
// `available == false` 时**保持** `ptrs=0`，不打印任何野指针。
inline std::string SummarizeRebuild(const RebuildResult& result, const RebuiltGraph& graph) {
  std::string out = "ok=";
  out += result.ok ? "1" : "0";
  if (!result.ok) {
    out += " reason=";
    out += result.reason;
    return out;
  }
  out += " schema=" + std::to_string(graph.schema_version);
  out += " cudnn=" + std::to_string(graph.cudnn_version);
  out += " tensors=" + std::to_string(graph.tensors.size());
  out += " conv_ops=" + std::to_string(graph.conv_ops.size());
  out += " other_ops=" + std::to_string(graph.other_ops.size());
  out += " engine=" + std::to_string(graph.engine_id);
  out += " knobs=";
  for (size_t i = 0; i < graph.knob_choices.size(); ++i) {
    if (i != 0) {
      out.push_back(',');
    }
    out += graph.knob_choices[i].first + ":" + std::to_string(graph.knob_choices[i].second);
  }

  // 摘要只描述**第一个**卷积算子（PyTorch/TF 的图就是单个卷积；
  // JAX 的融合图也是单个卷积 + 若干 pointwise）。多卷积图请用 conv_ops 计数判断。
  const ConvForwardOp& op = graph.conv_ops.front();
  out += " x=" + detail::DescribeTensor(graph.FindTensor(op.x));
  out += " w=" + detail::DescribeTensor(graph.FindTensor(op.w));
  out += " y=" + detail::DescribeTensor(graph.FindTensor(op.y));
  char tail[256];
  std::snprintf(tail, sizeof(tail),
                " alpha=%g beta=%g mode=%d pad=%s post=%s dil=%s stride=%s",
                static_cast<double>(op.alpha), static_cast<double>(op.beta),
                static_cast<int>(op.conv.mode), detail::JoinInts(op.conv.pre_padding).c_str(),
                detail::JoinInts(op.conv.post_padding).c_str(),
                detail::JoinInts(op.conv.dilation).c_str(),
                detail::JoinInts(op.conv.filter_stride).c_str());
  out += tail;

  // 指针表（S2 的输入）。不可用时保持历史的 `ptrs=0`（单测逐字符比对依赖它，
  // 也避免打印野指针）。
  if (!graph.pointers.available) {
    out += " ptrs=0";
    return out;
  }
  out += " ptrs=1";
  out += " x=" + detail::DescribePointer(graph.pointers, graph.FindTensor(op.x));
  out += " w=" + detail::DescribePointer(graph.pointers, graph.FindTensor(op.w));
  out += " y=" + detail::DescribePointer(graph.pointers, graph.FindTensor(op.y));
  char workspace[32];
  std::snprintf(workspace, sizeof(workspace), " ws=%p", graph.pointers.workspace);
  out += workspace;
  return out;
}

// ════════════════════════════════════════════════════════════════════════════
// 六、Execute 处的分派（S1：无论重建成功与否，**都转发官方**）
// ════════════════════════════════════════════════════════════════════════════
//
// 把「读 JSON → 重建 → 转发」这条决策链放在头文件里，是为了让单测能
// 用**假的数据源 + 假的转发函数**验证「重建不出来 → 确实转发了」，
// 而不必真的去替换/加载官方 cuDNN（任务书禁止在单测里替换官方库）。

// plan → JSON 的数据源。生产实现见 cudnn_backend_execute.cc（读 405 属性）；
// 单测实现返回固定字符串或失败。
class PlanJsonSource {
 public:
  virtual ~PlanJsonSource() = default;

  // 成功返回 true 并填 out；失败返回 false（调用方必须转发）。
  virtual bool ReadPlanJson(void* plan, std::string* out) = 0;
};

// 转发回调：返回官方 cudnnStatus_t 的数值。
// 用 int 承载是为了让本头文件不依赖 cuDNN 头（见文件头）。
using ForwardExecute = int (*)(void* handle, void* plan, void* variant_pack);

// cudnnStatus_t 的两个取值（写死，理由同 DataType）。
inline constexpr int kStatusSuccess = 0;
inline constexpr int kStatusInternalError = 4000;

struct ExecuteOutcome {
  int status = kStatusInternalError;  // 官方 Execute 的返回值（原样透传）
  RebuildResult rebuild;
  RebuiltGraph graph;
};

// 「读 plan JSON → 重建」这一段（**不转发**）。
//
// 生产路径（S2 起）需要「能自己算就不转发」，所以把这段单独拆出来；
// ExecuteWithRebuild（下面是它）保持 S1 的语义（**总是**转发），
// 现有单元测试覆盖的行为**一个比特都不变**。
//
// 注意：本函数**不做任何加锁**、也**不写任何全局状态** —— 它是纯函数式的。
inline RebuildResult RebuildGraphFromPlan(void* plan, PlanJsonSource* source,
                                          RebuiltGraph* out) {
  RebuildResult result;
  if (out == nullptr) {
    result.reason = "null output";
    return result;
  }
  *out = RebuiltGraph();

  // ⚠️ 重建段包在 try 里：它只是**观测**，任何异常（含 bad_alloc）都不许
  //    拦住后面的转发 —— 否则「重建失败」会变成「框架行为改变」。
  try {
    std::string json;
    if (source != nullptr && source->ReadPlanJson(plan, &json)) {
      out->json_bytes = json.size();
      result = RebuildFromPlanJson(json, out);
    } else {
      result.ok = false;
      result.reason = "plan json unavailable";
    }
  } catch (...) {
    *out = RebuiltGraph();
    result.ok = false;
    result.reason = "exception while rebuilding";
  }
  return result;
}

// 决策链：读 plan JSON → 重建 → **总是**转发官方。
//
// 注意：本函数**不做任何加锁**（生产侧自己在观测钩子的回调里加锁），
// 也**不写任何全局状态** —— 它是纯函数式的，因此可以放心在单测里直接调。
inline ExecuteOutcome ExecuteWithRebuild(void* handle, void* plan, void* variant_pack,
                                         PlanJsonSource* source, ForwardExecute forward) {
  ExecuteOutcome outcome;
  outcome.rebuild = RebuildGraphFromPlan(plan, source, &outcome.graph);
  outcome.status = (forward != nullptr) ? forward(handle, plan, variant_pack)
                                        : kStatusInternalError;
  return outcome;
}

}  // namespace cudnn
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUDNN_CUDNN_GRAPH_REBUILD_H_
