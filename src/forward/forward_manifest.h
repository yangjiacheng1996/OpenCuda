// OpenCuda · 转发层 · 改名区清单
//
// 问题：转发层需要按**绝对路径** dlopen 官方库的「改名副本」
// （AGENTS.md §5.3）。但「副本叫什么名字」取决于官方那份文件在本机的原名：
//   * pip 落位：libcudart.so.13
//   * apt 落位：libcudart.so.13.0.96
// 而 AGENTS.md §5.3 与 docker/README.md 里写的示例名（libcudart.so.13.0.real
// 与 libcudart.so.13.0.96.real）也互不相同。
//
// 结论：**不要在运行期猜文件名**。改由「准备阶段」写一份清单，
// 运行期只读清单。这样：
//   * 名字约定改了，运行期代码不用动；
//   * 清单里可以顺带记下副本的**新 soname**，便于现场核对「确实改了 DT_SONAME」；
//   * 准备阶段（tools/forward/prepare_real_libs.py）已经做过长度校验，
//     清单只是把结果固化下来。
//
// 清单格式（纯文本，一行一条，# 开头为注释）：
//
//     <官方 soname> <改名副本的绝对路径> <副本的新 soname>
//
// 例：
//
//     libcudart.so.13 /opt/opencuda/cuda-real/libcudart.so.13.0.real libcuRT.so.13

#ifndef OPENCUDA_FORWARD_MANIFEST_H_
#define OPENCUDA_FORWARD_MANIFEST_H_

#include <map>
#include <string>

namespace opencuda {
namespace forward {

// 清单里的一条记录。
struct RealLibraryEntry {
  std::string soname;        // 官方 soname（如 libcudart.so.13）
  std::string real_path;     // 改名副本的绝对路径
  std::string patched_soname; // 副本的**新** soname（改过 DT_SONAME 的那个）
};

// 改名区清单的读取结果。
struct Manifest {
  // soname → 条目
  std::map<std::string, RealLibraryEntry> entries;
  // 清单文件本身读到了没有（false = 清单不存在，走约定回退）
  bool loaded = false;
  // 清单文件路径
  std::string path;
  // 读取失败的原因（loaded==false 时可能有值）
  std::string error;
};

// 清单文件名（放在改名区目录下）。
extern const char* const kManifestFileName;

// 读改名区清单。
//
// 清单路径 = OPENCUDA_REAL_LIB_MANIFEST 环境变量（若设置），
// 否则 = <改名区目录>/<清单文件名>。
//
// 清单不存在时**不报错**：返回 loaded=false，由调用方走「按 soname 直接拼路径」
// 的回退（见 forward_library.cc）。这样「改名区还没准备」的部署状态
// 表现为「库找不到」，而不是「清单格式错」—— 前者更接近真相。
Manifest LoadManifest();

// 按 soname 找改名副本的绝对路径。
//
// 优先查清单；清单里没有则回退到 <改名区>/<soname>.real。
// 找不到返回空串。
std::string FindRealLibraryPath(const std::string& soname);

}  // namespace forward
}  // namespace opencuda

#endif  // OPENCUDA_FORWARD_MANIFEST_H_
