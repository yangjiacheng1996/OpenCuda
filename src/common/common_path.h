// OpenCuda · 公共设施 · 路径解析
//
// 为什么需要它：转发层必须按**绝对路径** dlopen 官方库的改名副本
// （AGENTS.md §5.3）。「改名区」的位置有两个来源：
//   * 环境变量 OPENCUDA_REAL_LIB_DIR（运行期覆盖，测试与差分实验用）；
//   * 编译期默认值 OPENCUDA_DEFAULT_REAL_LIB_DIR（CMake 传入，默认 /opt/opencuda/cuda-real）。
//
// AGENTS.md §8.2 禁止在 src/ 里出现硬编码的绝对路径与机器特定假设 ——
// 所以默认值走编译期宏，路径拼装走这里。

#ifndef OPENCUDA_COMMON_PATH_H_
#define OPENCUDA_COMMON_PATH_H_

#include <string>

namespace opencuda {
namespace common {

// 「改名区」目录：环境变量 OPENCUDA_REAL_LIB_DIR 优先，否则用编译期默认值。
std::string RealLibDir();

// 拼接目录与文件名（自动处理分隔符，不做规范化 —— 规范化要读文件系统，
// 而这里只是拼一个还没验证存在的路径）。
std::string JoinPath(const std::string& dir, const std::string& name);

// 取目录部分（去掉最后一个 '/' 之后的内容）。
std::string DirName(const std::string& path);

// 取文件名部分。
std::string BaseName(const std::string& path);

// 文件是否存在且可读。
bool FileExists(const std::string& path);

// 读整个文件到字符串；读不到返回 false。
bool ReadFile(const std::string& path, std::string* out);

}  // namespace common
}  // namespace opencuda

#endif  // OPENCUDA_COMMON_PATH_H_
