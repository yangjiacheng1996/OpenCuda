// OpenCuda · 转发层公共接口
//
// 这是**后续 5 个实现型 Agent 的唯一入口契约**（device / memory / stream+event /
// launch / module）。他们各自实现一个 CUDA API 符号时，只需要三步：
//
//   1. 用 `ForwardCall()` 把**未覆盖的分支**转发给官方实现；
//   2. 需要时用 `RecordCall()` 给本项目自己实现的路径打点；
//   3. 转发失败时**透传官方错误码**（ForwardCall 已代劳），绝不伪造成功。
//
// ── 为什么接口长这样 ─────────────────────────────────────────────────────────
//
// AGENTS.md §5.3 要求转发层满足六条机制：改名隔离、绝对路径加载、懒加载 + 缓存、
// 错误语义透传、调用计数、ABI 零变更。其中**四条住在实现里**
// （forward_library.cc / forward_symbol.cc / forward_counter.cc），
// 本文件只暴露「薄」的一层：
//
//   * `ForwardLibrary` —— 一个官方库的句柄（按**绝对路径** dlopen，懒加载）；
//   * `ForwardCall()` —— 按符号名转发一次调用（**原样透传返回值与错误码**）；
//   * `RecordCall()` —— 显式打点（本项目自己实现的符号用它计数）。
//
// 刻意**不**提供的东西：
//   * 不提供任何 RTLD_NEXT 相关的接口 —— 那个语义在局部依赖下会找不到符号
//     （cuDNN/cuBLAS 是 libtorch_cuda.so 的局部依赖），AGENTS.md §5.3 明令禁止；
//   * 不提供「按裸名 dlopen」的接口 —— 裸名会命中 soname 去重，官方那份可能被
//     静默复用（§5.3 的「假绿」陷阱）。
//
// 命名约定（AGENTS.md §8.2）：函数与类型 PascalCase；宏 `OPENCUDA_` 前缀；
// 内部实现 snake_case。

#ifndef OPENCUDA_FORWARD_H_
#define OPENCUDA_FORWARD_H_

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "opencuda/opencuda_abi.h"

namespace opencuda {
namespace forward {

// ── 转发层的错误码（不是 CUDA 错误码，是「转发层自己的」故障）───────────────
//
// 区分两者的理由：CUDA 错误码的语义由官方定义（框架按它分支），
// 转发层的故障是**我们自己的部署问题**，不该冒充 CUDA 错误码。
enum class ForwardStatus : int {
  kOk = 0,
  kLibraryNotFound = 1,   // 找不到官方库（改名区没准备 / 路径不对）
  kLibraryLoadFailed = 2, // dlopen 失败（依赖缺失 / ABI 不匹配）
  kSymbolNotFound = 3,    // 库里没有这个符号
  kInvalidArgument = 4,   // 调用方给了空指针等
};

// 转成一个可读的短串（用于日志与单元测试断言）。
const char* ForwardStatusString(ForwardStatus status);

// ── 官方库句柄 ───────────────────────────────────────────────────────────────

// 一个「官方库的改名副本」的句柄。
//
// 生命周期：进程级单例（由 `GetLibrary` 管理），构造后**不立即** dlopen ——
// 懒加载的意义是：产物被加载时，官方库可能还没准备好（准备阶段是独立步骤），
// 此时不能让整个库直接起不来。第一次真正要用符号时才 dlopen。
//
// 线程安全：所有公开方法都在 mutex_ 保护下。
class ForwardLibrary {
 public:
  // soname 是官方 soname（如 "libcudart.so.13"）。
  // 实际加载的是**改名副本**（DT_SONAME 已被改成唯一名），路径由清单决定。
  explicit ForwardLibrary(const std::string& soname);
  ~ForwardLibrary();

  ForwardLibrary(const ForwardLibrary&) = delete;
  ForwardLibrary& operator=(const ForwardLibrary&) = delete;

  // 懒加载：第一次调用时 dlopen。返回 false 表示失败，原因见 LastError()。
  // 重复调用是安全的（已加载则直接返回 true）。
  bool EnsureLoaded();

  // 查一个符号。**带缓存**（同一符号只 dlsym 一次）。
  // 找不到返回 nullptr，原因见 LastError()。
  //
  // 注意：这里刻意**不**返回「随便一个同名符号」—— 转发层必须确认拿到的
  // 符号确实来自官方那份库（用 dladdr 反查），否则会静默转发到自己身上
  // （自己转自己 = 无限递归）。
  void* Resolve(const char* symbol_name);

  // 反查某地址归属的共享对象文件路径。查不到返回 false。
  //
  // 单元测试用它验证「加载的确实是官方那份、不是我们自己的」。
  bool OwnerPathOf(const void* address, std::string* out_path) const;

  const std::string& Soname() const { return soname_; }
  const std::string& LoadedPath() const { return loaded_path_; }
  const std::string& LastError() const { return last_error_; }
  ForwardStatus LastStatus() const { return last_status_; }
  bool IsLoaded() const { return handle_ != nullptr; }

  // 已缓存的符号数量（单元测试用它验证「缓存确实命中」而不是每次都 dlsym）。
  size_t CachedSymbolCount() const;

  // 某个符号当前是否已在缓存里。
  //
  // 为什么需要它：缓存是**进程级共享状态** —— 别的用例可能已经解析过同一符号。
  // 单看「缓存总数 +1」这种相对量，无法区分「本次新增了一条」与
  // 「本次命中了别人解析过的条目」→ 断言会依赖测试执行顺序。
  // 有了这个查询，测试可以**显式声明前置条件**（该符号尚未被缓存），
  // 从而让「首次解析必然 +1」成为确定性事实，而不是巧合。
  bool IsCached(const char* symbol_name) const;

 private:
  // EnsureLoaded 的内部版本（调用方已持有 mutex_）。
  bool EnsureLoadedLocked();

  mutable std::mutex mutex_;
  std::string soname_;
  std::string loaded_path_;
  std::string last_error_;
  ForwardStatus last_status_ = ForwardStatus::kOk;
  void* handle_ = nullptr;
  std::unordered_map<std::string, void*> symbols_;
};

// 取（或创建）某个官方 soname 的句柄。进程内唯一。
ForwardLibrary* GetLibrary(const std::string& soname);

// ── 库标识 ↔ 官方 soname ────────────────────────────────────────────────────
//
// coverage.csv 的 library 列用的是**库标识**（libcudart / cublas / cudnn …），
// 而 dlopen 用的是**官方 soname**（libcudart.so.13 / libcublas.so.13 …）。
// 两者在这里统一。映射表与 docs/versions/manifest.lock 的
// replaceable_lib_sonames 一一对应。
const char* OfficialSonameForLibrary(const char* library);

// 由官方 soname 推出库标识。未知时原样返回（返回 std::string 而非 const char*：
// 入参可能是临时对象，返回指针会悬垂）。
std::string LibraryForOfficialSoname(const std::string& soname);

// 映射表自检：无空项、无重复、反向映射可逆。
bool VerifyLibraryMappings();

// ── 符号解析（带缓存）───────────────────────────────────────────────────────

// 在库里解析符号（带缓存）。找不到返回 nullptr。
// library 参数是**库标识**（"libcudart"），不是 soname。
void* ResolveSymbolInLibrary(const char* library, const char* symbol_name);

// ── 调用计数（转发层即覆盖率探针；AGENTS.md §5.3 / §6.2）─────────────────────

// 记录一次调用。
//
//   library   —— 归属库（用于 coverage.csv 的 library 列）
//   symbol    —— 符号名（coverage.csv 的 symbol 列）
//   forwarded —— 本次调用是转发出去的，还是本项目自己实现的
//
// 这是「转发层同时就是覆盖率探针」的实现：每一次经过转发层的调用都被计数，
// coverage.csv 的 calls 列因此有真实来源，而不是手填。
void RecordCall(const std::string& library, const std::string& symbol, bool forwarded);

// ── 快路径重载（SA-0099 · O2 RecordCall 快路径）─────────────────────────────
//
// 为什么需要两个重载：热路径上的调用方（生成的弱桩、转发模板、本地实现的
// 打点宏）手里拿到的都是**字符串字面量**。旧签名收 `const std::string&` →
// 每个调用点都要构造 2 个临时 string（符号名超过 SSO 的 15 字符就走堆分配）
// → SA-0098 §4.4 实测 RecordCall 合计 0.22–0.36µs/次 × ~386k 次/prompt。
// 新签名直接收 `const char*`：字面量调用点**零 string 构造**（重载决议：
// 字面量 → `const char*` 是精确匹配，压过用户定义的 `const std::string&`
// 转换），计数表按符号名 intern（见 forward_counter.cc）→ 热路径只剩
// 「hash + 开放寻址探测 + 原子加」。
//
// 语义与旧重载**逐位一致**（红线 A）：
//   * 两个重载进**同一张** interned 表（旧重载 = 新重载的 .c_str() 适配）——
//     同一符号无论走哪个重载都累进同一个计数器，不会出现双条目；
//   * key 仍然只是符号名（library 首建时记录，与旧表 CounterFor 同语义）；
//   * symbol 为空串或 nullptr → no-op（旧语义：空串直接返回）。
//
// ⚠️ 旧签名**保留不删**：它是对外 ABI 的一部分（既有 .so 消费者 / 单测按
// std::string 调用），且 std::string 实参的调用点只有它能接。
void RecordCall(const char* library, const char* symbol, bool forwarded);

// 读某个符号的计数。符号不存在时返回 0。
uint64_t CallCount(const std::string& symbol);

// 计数快照（结构化形式，便于单元测试直接断言，不必解析 JSON）。
struct SymbolCount {
  std::string library;
  std::string symbol;
  uint64_t calls = 0;
  uint64_t forwarded = 0;
};

// 取当前全部计数快照。
std::vector<SymbolCount> SnapshotCounts();

// 把全部计数导出成 **coverage.csv 可直接消费** 的 JSON。
//
// 格式与 E3 的采集器产物同构（schema "opencuda.forward.counts/1"），
// 这样 PM 可以把它喂进同一套报告工具（tools/coverage/gen_coverage.py），
// 而不必写第二套解析。详见 docs/adr/ADR-001-转发层机制.md §6。
std::string ExportCountsJson();

// 清零计数（用于「加载阶段 vs 稳态推理阶段」的口径切分，
// 与 E3 的 calls_after_load 口径一致）。
void ResetCounts();

// ── 转发层自身的标识与自检 ────────────────────────────────────────────────────

// 转发层机制的版本标识（如 "opencuda-forward/1"）。
//
// 与 `opencuda_version.h` 的 OPENCUDA_VERSION_STRING 是两回事：那个是**本项目**的
// 版本，这个是**转发层机制**的版本 —— 机制变了但项目版本号未必变。
// 现场排查「这个 .so 里带的是哪套转发层」时 `nm -D` 一眼能看出来。
const char* ForwardLayerVersion();

// 转发层自检：检查内部一致性（当前：库标识 ↔ 官方 soname 的映射表必须自洽）。
// 返回 false 表示有配置/实现问题，且已打过错误日志。
bool SelfCheck();

}  // namespace forward
}  // namespace opencuda

#endif  // OPENCUDA_FORWARD_H_
