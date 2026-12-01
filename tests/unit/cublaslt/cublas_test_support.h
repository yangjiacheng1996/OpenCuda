// OpenCuda · 单元测试 · cuBLAS / cuBLASLt 的公共测试设施
//
// 任务：T-cublas-forward · SA-0014
//
// ⚠️ **这个头文件被两组共用**（tests/unit/cublas/ 与 tests/unit/cublaslt/）。
// 它放在 cublaslt/ 下只是因为「文件较少的那组」先建立；
// 两组的测试都 `#include "cublaslt/cublas_test_support.h"` 引用它
// （单元测试目标的 include 路径里有 tests/unit）。
//
// ── 本文件提供什么 ──────────────────────────────────────────────────────────
//
// 1. **定位官方的「改名副本」**（renamed copy）—— 转发层的转发目标。
// 2. **直接 dlopen 那份副本并 dlsym 取符号** —— 拿到「官方那份」的行为，
//    用来和「我们这份」（走转发层）做**同进程**比对。
// 3. **dladdr 反查归属** —— 证明解析到的确实落在官方副本上，不是我们自己。
// 4. **产物侧的 ELF 动态符号表解析** —— 判断某个符号在产物里是
//    **强定义**（STB_GLOBAL）还是**弱兜底桩**（STB_WEAK）。
//
// ── 为什么必须用「改名副本」而不是官方原件 ───────────────────────────────────
//
// AGENTS.md §5.3：转发层按**绝对路径** dlopen 改名副本（DT_SONAME 已改成唯一名）。
// 直接 dlopen 官方原件会有两个问题：
//
//   * **soname 去重**：glibc 的 dlopen 按 DT_SONAME 去重。进程里若已有同名 soname
//     的对象，再 dlopen 另一个路径下的同 soname 文件 → 返回**第一个**对象
//     → 「被测」其实又跑了一遍官方 → 差分永远全绿（假绿，见 registry SA-0005）。
//   * **两份实现同进程**：官方原件的 soname 是 libcublasLt.so.13，改名副本是
//     libcuBLt.so.13 —— 前者与框架真正加载的那份同名，是「替换面」本体。
//
// 所以测试也必须走改名副本，与转发层保持一致。
//
// ── 前置条件不满足就「跳过」而不是「失败」────────────────────────────────────
//
// 改名副本没准备好是**部署状态**，不是代码缺陷（AGENTS.md §1.9）：
// 跑 tools/forward/prepare_real_libs.py 之前，cuBLAS 的改名副本不存在。
// 此时 SKIP（跳过）并打印原因，不判 FAIL。
//
// ── 注释风格的一条硬约束（PM 已实测的坑）────────────────────────────────────
//
// tools/forward/gen_forwarders.py 用正则扫 src/libcudart/** 下的强定义。
// 本文件在 tests/ 下，不参与那个扫描；但仍只用 // 行注释，保持一致。

#ifndef OPENCUDA_TESTS_UNIT_CUBLAS_TEST_SUPPORT_H_
#define OPENCUDA_TESTS_UNIT_CUBLAS_TEST_SUPPORT_H_

#include <dlfcn.h>
#include <link.h>
#include <sys/stat.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "common/common_path.h"
#include "forward/forward_manifest.h"
#include "opencuda/opencuda_forward.h"

namespace opencuda {
namespace cublas_test {

// 本组涉及的两个官方库（转发层的库标识 → 官方 soname）。
constexpr char kCublasLibrary[] = "cublas";
constexpr char kCublasSoname[] = "libcublas.so.13";
constexpr char kCublasLtLibrary[] = "cublasLt";
constexpr char kCublasLtSoname[] = "libcublasLt.so.13";

// ── 定位改名副本 ────────────────────────────────────────────────────────────
//
// 走转发层自己的查找路径（读改名区清单 + 约定回退），
// 不自己猜文件名（AGENTS.md §5.3：运行期不猜文件名）。
inline std::string RenamedCopyPath(const char* soname) {
  const std::string path = opencuda::forward::FindRealLibraryPath(soname);
  if (path.empty() || !opencuda::common::FileExists(path)) {
    return std::string();
  }
  return path;
}

// 两个改名副本是否都就绪（cuBLAS 与 cuBLASLt 各一份）。
inline bool RenamedCopiesReady() {
  return !RenamedCopyPath(kCublasSoname).empty() &&
         !RenamedCopyPath(kCublasLtSoname).empty();
}

// ── 直接加载改名副本（进程内只载一次）───────────────────────────────────────
//
// 绝对路径 + RTLD_LOCAL（与转发层同一套加载方式：forward_library.cc）。
inline void* OpenRenamedCopy(const char* soname) {
  static void* cublas_handle = nullptr;
  static void* cublas_lt_handle = nullptr;
  static bool tried = false;

  if (!tried) {
    tried = true;
    const std::string cublas_path = RenamedCopyPath(kCublasSoname);
    const std::string cublas_lt_path = RenamedCopyPath(kCublasLtSoname);
    if (!cublas_path.empty()) {
      cublas_handle = dlopen(cublas_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    }
    if (!cublas_lt_path.empty()) {
      cublas_lt_handle = dlopen(cublas_lt_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    }
  }

  const std::string name(soname);
  if (name == kCublasSoname) {
    return cublas_handle;
  }
  if (name == kCublasLtSoname) {
    return cublas_lt_handle;
  }
  return nullptr;
}

// 从改名副本里取一个符号（官方那份的**裸函数指针**）。
template <typename Fn>
Fn OfficialSymbol(const char* soname, const char* symbol) {
  void* handle = OpenRenamedCopy(soname);
  if (handle == nullptr) {
    return nullptr;
  }
  dlerror();
  void* address = dlsym(handle, symbol);
  if (address == nullptr) {
    return nullptr;
  }
  return reinterpret_cast<Fn>(address);
}

// ── 归属反查 ────────────────────────────────────────────────────────────────
inline std::string OwnerPathOf(const void* address) {
  Dl_info info;
  std::memset(&info, 0, sizeof(info));
  if (dladdr(address, &info) == 0 || info.dli_fname == nullptr) {
    return std::string();
  }
  return std::string(info.dli_fname);
}

// 两个路径是否指向同一个文件（按 dev/inode 比，避免软链接导致字符串不等）。
inline bool SameFile(const std::string& a, const std::string& b) {
  struct stat st_a;
  struct stat st_b;
  if (::stat(a.c_str(), &st_a) != 0 || ::stat(b.c_str(), &st_b) != 0) {
    return false;
  }
  return st_a.st_dev == st_b.st_dev && st_a.st_ino == st_b.st_ino;
}

// ════════════════════════════════════════════════════════════════════════════
// 产物侧的 ELF 动态符号表解析
// ════════════════════════════════════════════════════════════════════════════
//
// 为什么需要它：验收要求「产物里我们的符号是**强实现**（T），不是**弱兜底桩**（W）」。
// dlsym 拿到的是地址，它**不区分**强定义与弱定义 —— 两者都在 .dynsym 里。
// 只能直接读 .dynsym 的 st_info 字段（高 4 位是绑定类型）来判定。
//
// 只解析**公开的 ELF 结构**（.dynsym / .dynstr / section header）——
// 这是标准 ELF 格式，不是逆向（AGENTS.md §7.2 允许：只读公开导出符号表）。

// 符号在产物动态符号表里的绑定类型。
enum class SymbolBinding {
  kNotFound,   // .dynsym 里没有这个符号（产物没导出它）
  kGlobal,     // STB_GLOBAL —— 强定义（本项目的实现）
  kWeak,       // STB_WEAK  —— 弱兜底桩（自动生成的转发桩）
  kLocal,      // STB_LOCAL —— 局部符号（被版本脚本 local:* 局部化）
};

// 一个产物里某个符号的动态符号表记录。
struct DynamicSymbolInfo {
  SymbolBinding binding = SymbolBinding::kNotFound;
  bool defined = false;   // 是否是「定义」（st_shndx != SHN_UNDEF）
  bool is_function = false;
};

// ELF64 常量。
constexpr uint16_t kSectionTypeDynSym = 11;  // SHT_DYNSYM
constexpr uint8_t kBindGlobal = 1;           // STB_GLOBAL
constexpr uint8_t kBindWeak = 2;             // STB_WEAK
constexpr uint8_t kBindLocal = 0;            // STB_LOCAL
constexpr uint8_t kTypeFunction = 2;         // STT_FUNC
constexpr uint16_t kSectionUndef = 0;        // SHN_UNDEF

inline uint16_t ReadU16(const unsigned char* p) {
  uint16_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

inline uint32_t ReadU32(const unsigned char* p) {
  uint32_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

inline uint64_t ReadU64(const unsigned char* p) {
  uint64_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

// 读一个 ELF64 文件的全部字节。
inline bool ReadWholeFile(const std::string& path, std::vector<unsigned char>* out) {
  std::FILE* file = std::fopen(path.c_str(), "rb");
  if (file == nullptr) {
    return false;
  }
  std::fseek(file, 0, SEEK_END);
  const long size = std::ftell(file);
  std::fseek(file, 0, SEEK_SET);
  if (size <= 0) {
    std::fclose(file);
    return false;
  }
  out->resize(static_cast<size_t>(size));
  const size_t got = std::fread(out->data(), 1, out->size(), file);
  std::fclose(file);
  return got == out->size();
}

// 在产物的 .dynsym 里查一个符号。
//
// 只读公开 ELF 结构：ELF header → section headers → .dynsym / .dynstr。
// 不反编译、不看实现细节（AGENTS.md §7.2 净室）。
inline DynamicSymbolInfo QueryDynamicSymbol(const std::string& elf_path,
                                             const std::string& symbol) {
  DynamicSymbolInfo info;

  std::vector<unsigned char> image;
  if (!ReadWholeFile(elf_path, &image)) {
    return info;
  }
  // ELF64 最小尺寸校验（header 64 字节 + 一个 section header 64 字节）。
  if (image.size() < 128 || image[0] != 0x7f || image[1] != 'E' ||
      image[2] != 'L' || image[3] != 'F') {
    return info;
  }
  // 只支持 ELFCLASS64（image[4] == 2）且小端（image[5] == 1）。
  if (image[4] != 2 || image[5] != 1) {
    return info;
  }

  const uint64_t shoff = ReadU64(&image[0x28]);
  const uint16_t shentsize = ReadU16(&image[0x3a]);
  const uint16_t shnum = ReadU16(&image[0x3c]);
  if (shoff == 0 || shnum == 0 || shentsize < 64) {
    return info;
  }
  if (shoff + static_cast<uint64_t>(shnum) * shentsize > image.size()) {
    return info;
  }

  // 先找到 .dynsym 及其配套的 .dynstr（通过 sh_link）。
  for (uint16_t i = 0; i < shnum; ++i) {
    const unsigned char* sh = &image[shoff + static_cast<uint64_t>(i) * shentsize];
    const uint32_t sh_type = ReadU32(&sh[0x04]);
    if (sh_type != kSectionTypeDynSym) {
      continue;
    }
    const uint64_t sh_offset = ReadU64(&sh[0x18]);
    const uint64_t sh_size = ReadU64(&sh[0x20]);
    const uint32_t sh_link = ReadU32(&sh[0x28]);
    const uint64_t sh_entsize = ReadU64(&sh[0x38]);
    if (sh_entsize < 24 || sh_link >= shnum) {
      return info;
    }

    // .dynstr（sh_link 指向的 section）。
    const unsigned char* str_sh = &image[shoff + static_cast<uint64_t>(sh_link) * shentsize];
    const uint64_t str_offset = ReadU64(&str_sh[0x18]);
    const uint64_t str_size = ReadU64(&str_sh[0x20]);
    if (sh_offset + sh_size > image.size() || str_offset + str_size > image.size()) {
      return info;
    }

    const uint64_t count = sh_size / sh_entsize;
    for (uint64_t s = 0; s < count; ++s) {
      const unsigned char* sym = &image[sh_offset + s * sh_entsize];
      const uint32_t st_name = ReadU32(&sym[0x00]);
      const uint8_t st_info = sym[0x04];
      const uint16_t st_shndx = ReadU16(&sym[0x06]);
      if (st_name >= str_size) {
        continue;
      }
      const char* name = reinterpret_cast<const char*>(&image[str_offset + st_name]);
      if (symbol != name) {
        continue;
      }
      const uint8_t binding = static_cast<uint8_t>(st_info >> 4);
      const uint8_t type = static_cast<uint8_t>(st_info & 0x0f);
      if (binding == kBindGlobal) {
        info.binding = SymbolBinding::kGlobal;
      } else if (binding == kBindWeak) {
        info.binding = SymbolBinding::kWeak;
      } else if (binding == kBindLocal) {
        info.binding = SymbolBinding::kLocal;
      }
      info.defined = st_shndx != kSectionUndef;
      info.is_function = type == kTypeFunction;
      return info;
    }
    return info;
  }
  return info;
}

// ════════════════════════════════════════════════════════════════════════════
// 产物定位：多产物优先，单产物兜底
// ════════════════════════════════════════════════════════════════════════════
//
// ⚠️ **为什么是「两个路径」而不是一个** —— 这是 PM 实测出来的架构事实：
//
// 框架 libtorch_cuda.so 的动态段（实测）：
//   NEEDED:  libcudart.so.13 · libcublas.so.13 · libcublasLt.so.13
//   VERNEED: libcudart.so.13(v15) · libcublasLt.so.13(v14) · libcublas.so.13(v3)
//
// 框架对 cuBLASLt 符号的引用是**版本化**的：cublasLtMatmul@libcublasLt.so.13。
// 而版本化引用要求提供方的**版本节点名**与引用方的**完全一致**
// （实测：verdef 节点名叫 libcudart.so.13 时，框架的
//  cublasLtMatmul@libcublasLt.so.13 直接 "symbol lookup error"）。
//
// → 所以 cuBLAS / cuBLASLt 的符号最终必须放进**两个独立产物**：
//     libcublas.so.13   ← cublasCreate_v2
//     libcublasLt.so.13 ← 其余 7 个 cublasLt* 符号
//   各带同名版本节点。
//
// PM 正在并行搭这个多产物构建。在那之前，本组符号被编进
// libcudart.so.13（版本脚本的 global 列表只有 cuda* / __cuda* / opencuda_*，
// 所以它们目前是**局部符号**，nm 里是小写 t，nm -D 看不到）。
//
// 因此 product 测试**按顺序尝试多个候选产物名**：
//   1. 独立产物（PM 的多产物构建就绪后命中）；
//   2. 回退到单产物 libcudart.so.13（当前状态）。
//
// 这样 PM 的构建落地后**不需要再改测试**。

// cuBLAS 侧（cublasCreate_v2）的候选产物文件名，按优先级排列。
inline const char* const* CublasProductCandidates() {
  static const char* const kCandidates[] = {"libcublas.so.13", "libcudart.so.13"};
  return kCandidates;
}

// cuBLASLt 侧（7 个 cublasLt* 符号）的候选产物文件名，按优先级排列。
inline const char* const* CublasLtProductCandidates() {
  static const char* const kCandidates[] = {"libcublasLt.so.13", "libcudart.so.13"};
  return kCandidates;
}

}  // namespace cublas_test
}  // namespace opencuda

#endif  // OPENCUDA_TESTS_UNIT_CUBLAS_TEST_SUPPORT_H_
