// OpenCuda · 单元测试 · host↔device 拷贝助手家族 16 符号的路由矩阵 + 逐位差分（SA-0110）
//
// 任务：T-cublas-hostcopy-family · SA-0110（验证矩阵 #1 路由 + #2 语义差分 + #3 binding）
//
// ── 这个文件测什么 ──────────────────────────────────────────────────────────
//
// SA-0110 给 16 个 legacy host↔device 拷贝助手加强定义（cublas_host_copy.cc）：
// 本地路径 = 单次 cudaMemcpy2D(Async)（经转发层解析到官方改名副本）组合出
// inc/ld 步进语义；准入不通过或本地拷贝失败 → 转发官方 + 原因计数。
//
//   → 逐位差分（红线 A：copy 语义要求 bitwise 一致）：
//     1. 向量族 4 形态（sync/Async × 32/64）× {Set,Get} × 5 形状
//        {n=1,e=4 · n=5,e=1 · n=7,e=8,inc=(2,3) · n=5,e=4,inc=(1,2) · n=0 空操作}
//        —— 每形状：官方与产物各跑一遍（Set 写两块独立设备缓冲 / Get 写两块
//        独立主机缓冲，同预填），**全缓冲 memcmp 必须为 0**（含 padding 区 ——
//        同时证明「不该写的字节没写」），rc 双方一致（合法 → SUCCESS）。
//     2. 矩阵族 4 形态 × {Set,Get} × 5 形状
//        {3×2,e=4,ld=(3,3) 紧排 · 5×3,e=8,ld=(5,7) 松排 · 1×1,e=1 ·
//         rows=0 空操作 · cols=0 空操作}。
//     3. 钩子 Δ：每个合法调用（含空操作）→ local +1、reject 全 0。
//   → 路由矩阵（非法 → 转发 + 原因计数 + rc 与官方一致）：
//     null_src / null_dst（向量+矩阵）→ null_pointer
//     n<0 / rows<0                     → negative_shape
//     elemSize=0                       → elem_size
//     inc=0 / inc<0（向量）            → inc
//     lda<rows / lda<0（矩阵）         → leading_dim
//     ⚠ 期望 rc 一律以**官方同进程实测**为准（§9.2.1 第 1 条），不写死数值。
//     （独立进程探针已证这些输入官方全部安全报错、零段错误 —— 见 SA-0110 报告。）
//   → 产物 binding（验证矩阵 #3）：16 符号在产物 .dynsym 里必须是
//     STB_GLOBAL 强定义（W→T 的在库证据；弱桩 = FAIL）。
//   → 计数设施：reset 归零 + 摘要 + 枚举契约（名字数 = 枚举数、无重复）。
//
// ⚠ **不进本文件的错误路径**（§9.2.1 第 3 条；改由 ~/sa0110/probe 独立进程探针
//   验证，SA-0110 报告记录）：
//   * _64 超大维度（n=2^40 级）与溢出级维度（n=e=2^62）：探针实测官方对前者
//     rc=11、对后者回绕成 rc=0（span 按 2^64 取模 = 0 → 推断没搬）——「没搬」
//     是推断而非实证（未核对设备缓冲未动），保守不进共享测试；产物的行为 =
//     overflow 拒绝 → 转发 → 官方行为原样（rc 必然一致），由代码评审覆盖。
//
// ── 硬规矩对照（§9.2.1）──────────────────────────────────────────────────────
//   * 第 1 条：期望值以官方实测为准（非法路径 rc 与官方同进程比对；合法路径
//     逐位对照官方输出）；
//   * 第 2 条：设备缓冲/流用完即释放（Fixture 析构）；每对用例前重新预填；
//   * 第 3 条：见上「不进本文件」清单；
//   * 第 5 条：本文件无多出参 API；
//   * 计数断言一律用**reset 后取绝对值**（= 差值）。
//
// ── 为什么测的是「产物」而不是源文件 ────────────────────────────────────────
// 与 test_cublas_gemm_batched_family.cc 同一套路：dlopen 产物 libcublas.so.13 →
// dlsym 家族符号 + opencuda_cublas_hostcopy_* 钩子；官方对象走改名副本。

#include <cublas_api.h>
#include <cuda_runtime_api.h>

#include <dlfcn.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "common/common_path.h"
#include "cublaslt/cublas_test_support.h"
#include "kernels/cuda_driver_test_support.h"
#include "libcudart/cublas/cublas_host_copy_stats.h"
#include "test_framework.h"

namespace {

using opencuda::cublas_test::kCublasSoname;
using opencuda::cublas_test::OfficialSymbol;
using opencuda::kernel_test::DriverApi;
using opencuda::kernel_test::EnsureCurrentContext;
using opencuda::kernel_test::GetDriver;

constexpr int kReasonCount = opencuda::cublas::kHostCopyRejectReasonCount;

// 拒绝原因的短名（枚举本体在 cublas_host_copy_stats.h）。
constexpr int kRNullPointer = opencuda::cublas::kHostCopyRejectNullPointer;
constexpr int kRNegativeShape = opencuda::cublas::kHostCopyRejectNegativeShape;
constexpr int kRElemSize = opencuda::cublas::kHostCopyRejectElemSize;
constexpr int kRInc = opencuda::cublas::kHostCopyRejectInc;
constexpr int kRLeadingDim = opencuda::cublas::kHostCopyRejectLeadingDim;
constexpr int kROverflow = opencuda::cublas::kHostCopyRejectOverflow;
constexpr int kRCopyFailed = opencuda::cublas::kHostCopyRejectCopyFailed;

// ── 产物定位（libcublas.so.13 与本测试可执行文件同目录）───────────────────────
std::string ExecutableDir() {
  char buffer[4096];
  const ssize_t n = ::readlink("/proc/self/exe", buffer, sizeof(buffer) - 1);
  if (n <= 0) return std::string();
  buffer[n] = '\0';
  const std::string path(buffer);
  const size_t slash = path.find_last_of('/');
  if (slash == std::string::npos) return std::string();
  return path.substr(0, slash);
}

std::string ProductPath() {
  const std::string dir = ExecutableDir();
  if (dir.empty()) return std::string();
  const std::string path = dir + "/libcublas.so.13";
  return opencuda::common::FileExists(path) ? path : std::string();
}

void* ProductHandle() {
  static void* handle = nullptr;
  static bool tried = false;
  if (!tried) {
    tried = true;
    const std::string path = ProductPath();
    if (!path.empty()) handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  }
  return handle;
}

// ── 16 个官方签名的显式 typedef（与 cublas_host_copy.cc 同款）────────────────

using SetVectorFn = cublasStatus_t (*)(int, int, const void*, int, void*, int);
using SetVector64Fn =
    cublasStatus_t (*)(int64_t, int64_t, const void*, int64_t, void*, int64_t);
using GetVectorFn = cublasStatus_t (*)(int, int, const void*, int, void*, int);
using GetVector64Fn =
    cublasStatus_t (*)(int64_t, int64_t, const void*, int64_t, void*, int64_t);
using SetVectorAsyncFn =
    cublasStatus_t (*)(int, int, const void*, int, void*, int, cudaStream_t);
using SetVectorAsync64Fn = cublasStatus_t (*)(int64_t, int64_t, const void*,
                                              int64_t, void*, int64_t,
                                              cudaStream_t);
using GetVectorAsyncFn =
    cublasStatus_t (*)(int, int, const void*, int, void*, int, cudaStream_t);
using GetVectorAsync64Fn = cublasStatus_t (*)(int64_t, int64_t, const void*,
                                              int64_t, void*, int64_t,
                                              cudaStream_t);
using SetMatrixFn =
    cublasStatus_t (*)(int, int, int, const void*, int, void*, int);
using SetMatrix64Fn = cublasStatus_t (*)(int64_t, int64_t, int64_t, const void*,
                                         int64_t, void*, int64_t);
using GetMatrixFn =
    cublasStatus_t (*)(int, int, int, const void*, int, void*, int);
using GetMatrix64Fn = cublasStatus_t (*)(int64_t, int64_t, int64_t, const void*,
                                         int64_t, void*, int64_t);
using SetMatrixAsyncFn =
    cublasStatus_t (*)(int, int, int, const void*, int, void*, int, cudaStream_t);
using SetMatrixAsync64Fn = cublasStatus_t (*)(int64_t, int64_t, int64_t,
                                              const void*, int64_t, void*,
                                              int64_t, cudaStream_t);
using GetMatrixAsyncFn =
    cublasStatus_t (*)(int, int, int, const void*, int, void*, int, cudaStream_t);
using GetMatrixAsync64Fn = cublasStatus_t (*)(int64_t, int64_t, int64_t,
                                              const void*, int64_t, void*,
                                              int64_t, cudaStream_t);

using RejectCountFn = unsigned long long (*)(int);
using LocalCountFn = unsigned long long (*)(void);
using ResetStatsFn = void (*)(void);
using SummaryFn = const char* (*)(void);

template <typename Fn>
Fn ProductSym(const char* name) {
  void* h = ProductHandle();
  return h == nullptr ? nullptr : reinterpret_cast<Fn>(dlsym(h, name));
}

// ── 形状描述 ─────────────────────────────────────────────────────────────────

struct VecShape {
  int64_t n, e, inc0, inc1;
};
struct MatShape {
  int64_t rows, cols, e, ld0, ld1;
};

// ── 计数快照与钩子 ───────────────────────────────────────────────────────────
struct Snapshot {
  unsigned long long reject[kReasonCount] = {};
  unsigned long long local = 0;
};

struct Hooks {
  RejectCountFn reject_count = nullptr;
  LocalCountFn local_count = nullptr;
  ResetStatsFn reset = nullptr;
  SummaryFn summary = nullptr;
};

bool ResolveHooks(Hooks* h, std::string* err) {
  h->reject_count =
      ProductSym<RejectCountFn>("opencuda_cublas_hostcopy_reject_count");
  h->local_count = ProductSym<LocalCountFn>("opencuda_cublas_hostcopy_local_count");
  h->reset = ProductSym<ResetStatsFn>("opencuda_cublas_hostcopy_reset_stats");
  h->summary = ProductSym<SummaryFn>("opencuda_cublas_hostcopy_reject_summary");
  if (!h->reject_count || !h->local_count || !h->reset || !h->summary) {
    *err = "产物里缺少 opencuda_cublas_hostcopy_* 钩子 —— 产物未包含 SA-0110 实现？";
    return false;
  }
  return true;
}

Snapshot TakeSnapshot(const Hooks& h) {
  Snapshot s;
  for (int r = 0; r < kReasonCount; ++r) s.reject[r] = h.reject_count(r);
  s.local = h.local_count();
  return s;
}

// ── 测试夹具：设备缓冲 ×2 + 主机缓冲 ×4 + 流 + 钩子 ──────────────────────────
//
// 设备缓冲 4096 B 足够所有形状（最大 span ~200 B）；全缓冲比较同时验证
// 「不该写的字节没写」（两侧同预填 → 只有写入差异才会被 memcmp 抓到）。

constexpr size_t kBuf = 4096;
constexpr unsigned char kDevFill = 0xAA;  // 设备侧预填（Set 的目标初值）
constexpr unsigned char kHostFill = 0x55; // 主机侧预填（Get 的目标初值）

void FillPattern(unsigned char* buf, size_t n, int seed) {
  for (size_t j = 0; j < n; ++j) {
    buf[j] = static_cast<unsigned char>((j * 31 + seed) & 0xFF);
  }
}

struct Fixture {
  CUdeviceptr dev_a = 0;
  CUdeviceptr dev_b = 0;
  bool dev_ok = false;
  std::vector<unsigned char> host_a;  // 源图案（Set）
  std::vector<unsigned char> host_b;  // 官方目标（Get）
  std::vector<unsigned char> host_c;  // DtoH 暂存（Set 的官方结果）
  std::vector<unsigned char> host_d;  // DtoH 暂存（Set 的产物结果）/ 产物目标（Get）
  CUstream stream = nullptr;
  bool stream_ok = false;
  CUresult (*stream_create)(CUstream*, unsigned int) = nullptr;
  CUresult (*stream_destroy)(CUstream) = nullptr;
  Hooks hooks;
  std::string err;

  ~Fixture() { Teardown(); }

  bool Setup() {
    host_a.assign(kBuf, 0);
    host_b.assign(kBuf, 0);
    host_c.assign(kBuf, 0);
    host_d.assign(kBuf, 0);
    if (ProductHandle() == nullptr) {
      err = "找不到（或 dlopen 失败）本项目的产物 libcublas.so.13";
      return false;
    }
    if (OfficialSymbol<void (*)(void)>(kCublasSoname,
                                       "cublasGetStatusString") == nullptr) {
      err = "cuBLAS 的改名副本未准备（先跑 tools/forward/prepare_real_libs.py）";
      return false;
    }
    if (!EnsureCurrentContext()) {
      err = "建不出 CUDA 上下文（当前环境没有可用 GPU？）";
      return false;
    }
    const DriverApi& api = GetDriver();
    if (api.mem_alloc_v2(&dev_a, kBuf) != CUDA_SUCCESS ||
        api.mem_alloc_v2(&dev_b, kBuf) != CUDA_SUCCESS) {
      err = "cuMemAlloc 失败";
      return false;
    }
    dev_ok = true;
    // 流（Async 形态用；flags=0 普通流）。
    void* drv = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (drv != nullptr) {
      stream_create = reinterpret_cast<decltype(stream_create)>(
          dlsym(drv, "cuStreamCreate"));
      stream_destroy = reinterpret_cast<decltype(stream_destroy)>(
          dlsym(drv, "cuStreamDestroy_v2"));
      if (stream_create != nullptr && stream_destroy != nullptr &&
          stream_create(&stream, 0) == CUDA_SUCCESS) {
        stream_ok = true;
      }
    }
    if (!ResolveHooks(&hooks, &err)) {
      return false;
    }
    return true;
  }

  void Teardown() {
    const DriverApi& api = GetDriver();
    if (stream_ok && stream_destroy != nullptr) {
      stream_destroy(stream);
    }
    stream = nullptr;
    stream_ok = false;
    if (dev_ok && api.mem_free_v2 != nullptr) {
      if (dev_a != 0) api.mem_free_v2(dev_a);
      if (dev_b != 0) api.mem_free_v2(dev_b);
    }
    dev_a = 0;
    dev_b = 0;
    dev_ok = false;
  }

  void SyncStream() {
    const DriverApi& api = GetDriver();
    if (stream_ok && api.stream_synchronize != nullptr) {
      api.stream_synchronize(stream);
    }
  }

  void HtoD(CUdeviceptr dst, const unsigned char* src, size_t n) {
    const DriverApi& api = GetDriver();
    api.memcpy_htod_v2(dst, src, n);
  }

  void DtoH(unsigned char* dst, CUdeviceptr src, size_t n) {
    const DriverApi& api = GetDriver();
    api.memcpy_dtoh_v2(dst, src, n);
  }

  // 设备缓冲预填 0xAA（Set 用例的目标初值）。
  void PrefillDev() {
    std::vector<unsigned char> fill(kBuf, kDevFill);
    HtoD(dev_a, fill.data(), kBuf);
    HtoD(dev_b, fill.data(), kBuf);
  }

  cudaStream_t ActiveStream() { return stream_ok ? stream : nullptr; }
};

// 失败消息汇总打印 + 单条 EXPECT（测试框架无流式消息）。
void ReportFailures(const std::vector<std::string>& failures) {
  for (const auto& m : failures) {
    std::fprintf(stderr, "    [host-copy] %s\n", m.c_str());
  }
  EXPECT_TRUE(failures.empty());
}

// 除 allowed 外哪些 reason 变了（失败消息用）。
std::string DiffRejectsExcept(const Snapshot& after, int allowed) {
  std::string out;
  for (int r = 0; r < kReasonCount; ++r) {
    if (r == allowed) continue;
    if (after.reject[r] != 0) {
      out += opencuda::cublas::HostCopyRejectReasonName(r);
      out += "=";
      out += std::to_string(after.reject[r]);
      out += "; ";
    }
  }
  return out;
}

// ── 调用形态适配（if constexpr 选 32/64 × sync/Async）────────────────────────

template <typename Fn, bool kAsync, bool k64>
cublasStatus_t InvokeVecCall(Fn fn, const void* src, int64_t n, int64_t e,
                             int64_t inc0, void* dst, int64_t inc1,
                             cudaStream_t stream) {
  if constexpr (k64) {
    if constexpr (kAsync) {
      return fn(n, e, src, inc0, dst, inc1, stream);
    } else {
      return fn(n, e, src, inc0, dst, inc1);
    }
  } else {
    if constexpr (kAsync) {
      return fn((int)n, (int)e, src, (int)inc0, dst, (int)inc1, stream);
    } else {
      return fn((int)n, (int)e, src, (int)inc0, dst, (int)inc1);
    }
  }
}

template <typename Fn, bool kAsync, bool k64>
cublasStatus_t InvokeMatCall(Fn fn, const void* src, int64_t rows, int64_t cols,
                             int64_t e, int64_t ld0, void* dst, int64_t ld1,
                             cudaStream_t stream) {
  if constexpr (k64) {
    if constexpr (kAsync) {
      return fn(rows, cols, e, src, ld0, dst, ld1, stream);
    } else {
      return fn(rows, cols, e, src, ld0, dst, ld1);
    }
  } else {
    if constexpr (kAsync) {
      return fn((int)rows, (int)cols, (int)e, src, (int)ld0, dst, (int)ld1,
                stream);
    } else {
      return fn((int)rows, (int)cols, (int)e, src, (int)ld0, dst, (int)ld1);
    }
  }
}

// ── 合法对的逐位差分（向量 / 矩阵 共用流程）──────────────────────────────────
//
// Set 流程：host_a=图案（源）；dev_a/dev_b 预填 0xAA；官方写 dev_a、产物写
//   dev_b；DtoH 两块 → host_c/host_d；memcmp 全缓冲。
// Get 流程：dev_a=图案（源，HtoD 写入）；host_b/host_d 预填 0x55；官方写
//   host_b、产物写 host_d；memcmp 全缓冲。
// rc：双方一致且 == SUCCESS。钩子：reset 后产物调用 → local=1、reject 全 0。

template <typename Fn, bool kAsync, bool k64>
void RunVecPair(const char* name, bool is_get, const VecShape& s, Fixture* f,
                std::vector<std::string>* failures) {
  Fn off = OfficialSymbol<Fn>(kCublasSoname, name);
  Fn pro = ProductSym<Fn>(name);
  if (off == nullptr || pro == nullptr) {
    failures->push_back(std::string(name) + ": 符号解析失败（产物或改名副本缺符号）");
    return;
  }
  const cudaStream_t st = f->ActiveStream();
  const int seed = 100 + (int)(s.n * 3 + s.e * 5 + s.inc0 * 7 + s.inc1);

  cublasStatus_t rc_off = CUBLAS_STATUS_SUCCESS;
  cublasStatus_t rc_pro = CUBLAS_STATUS_SUCCESS;
  if (!is_get) {
    // Set（H2D）：源 = host 图案；目标 = 两块设备缓冲。
    FillPattern(f->host_a.data(), kBuf, seed);
    f->PrefillDev();
    rc_off = InvokeVecCall<Fn, kAsync, k64>(off, f->host_a.data(), s.n, s.e,
                                            s.inc0, reinterpret_cast<void*>(f->dev_a),
                                            s.inc1, st);
    if (kAsync) f->SyncStream();
    f->hooks.reset();
    rc_pro = InvokeVecCall<Fn, kAsync, k64>(pro, f->host_a.data(), s.n, s.e,
                                            s.inc0, reinterpret_cast<void*>(f->dev_b),
                                            s.inc1, st);
    if (kAsync) f->SyncStream();
    f->DtoH(f->host_c.data(), f->dev_a, kBuf);
    f->DtoH(f->host_d.data(), f->dev_b, kBuf);
  } else {
    // Get（D2H）：源 = device 图案；目标 = 两块主机缓冲。
    FillPattern(f->host_a.data(), kBuf, seed + 1000);
    f->HtoD(f->dev_a, f->host_a.data(), kBuf);
    std::fill(f->host_b.begin(), f->host_b.end(), kHostFill);
    std::fill(f->host_d.begin(), f->host_d.end(), kHostFill);
    rc_off = InvokeVecCall<Fn, kAsync, k64>(off, reinterpret_cast<const void*>(f->dev_a),
                                            s.n, s.e, s.inc0, f->host_b.data(),
                                            s.inc1, st);
    if (kAsync) f->SyncStream();
    f->hooks.reset();
    rc_pro = InvokeVecCall<Fn, kAsync, k64>(pro, reinterpret_cast<const void*>(f->dev_a),
                                            s.n, s.e, s.inc0, f->host_d.data(),
                                            s.inc1, st);
    if (kAsync) f->SyncStream();
  }

  // 逐位比较（Set：host_c vs host_d；Get：host_b vs host_d）。
  const unsigned char* got_off = is_get ? f->host_b.data() : f->host_c.data();
  const unsigned char* got_pro = f->host_d.data();
  const bool data_ok = std::memcmp(got_off, got_pro, kBuf) == 0;
  const bool rc_ok = (rc_off == rc_pro) && (rc_off == CUBLAS_STATUS_SUCCESS);
  const Snapshot snap = TakeSnapshot(f->hooks);
  bool hooks_ok = snap.local == 1;
  for (int r = 0; r < kReasonCount && hooks_ok; ++r) {
    hooks_ok = snap.reject[r] == 0;
  }
  if (!data_ok || !rc_ok || !hooks_ok) {
    std::string msg = std::string(name) + " n=" + std::to_string(s.n) +
                      " e=" + std::to_string(s.e) + " inc=(" +
                      std::to_string(s.inc0) + "," + std::to_string(s.inc1) +
                      ")" + (is_get ? " Get" : " Set");
    if (!rc_ok) msg += " | rc 官方=" + std::to_string((int)rc_off) + " 产物=" +
                       std::to_string((int)rc_pro) + "（要求一致且 SUCCESS）";
    if (!data_ok) msg += " | 结果缓冲逐位不一致（含 padding）";
    if (!hooks_ok) {
      msg += " | 钩子 local=" + std::to_string(snap.local) + "（要求 1）" +
             DiffRejectsExcept(snap, kRCopyFailed);
    }
    failures->push_back(msg);
  }
}

template <typename Fn, bool kAsync, bool k64>
void RunMatPair(const char* name, bool is_get, const MatShape& m, Fixture* f,
                std::vector<std::string>* failures) {
  Fn off = OfficialSymbol<Fn>(kCublasSoname, name);
  Fn pro = ProductSym<Fn>(name);
  if (off == nullptr || pro == nullptr) {
    failures->push_back(std::string(name) + ": 符号解析失败（产物或改名副本缺符号）");
    return;
  }
  const cudaStream_t st = f->ActiveStream();
  const int seed = 200 + (int)(m.rows * 3 + m.cols * 5 + m.e * 7 + m.ld0 + m.ld1);

  cublasStatus_t rc_off = CUBLAS_STATUS_SUCCESS;
  cublasStatus_t rc_pro = CUBLAS_STATUS_SUCCESS;
  if (!is_get) {
    FillPattern(f->host_a.data(), kBuf, seed);
    f->PrefillDev();
    rc_off = InvokeMatCall<Fn, kAsync, k64>(off, f->host_a.data(), m.rows,
                                            m.cols, m.e, m.ld0,
                                            reinterpret_cast<void*>(f->dev_a),
                                            m.ld1, st);
    if (kAsync) f->SyncStream();
    f->hooks.reset();
    rc_pro = InvokeMatCall<Fn, kAsync, k64>(pro, f->host_a.data(), m.rows,
                                            m.cols, m.e, m.ld0,
                                            reinterpret_cast<void*>(f->dev_b),
                                            m.ld1, st);
    if (kAsync) f->SyncStream();
    f->DtoH(f->host_c.data(), f->dev_a, kBuf);
    f->DtoH(f->host_d.data(), f->dev_b, kBuf);
  } else {
    FillPattern(f->host_a.data(), kBuf, seed + 1000);
    f->HtoD(f->dev_a, f->host_a.data(), kBuf);
    std::fill(f->host_b.begin(), f->host_b.end(), kHostFill);
    std::fill(f->host_d.begin(), f->host_d.end(), kHostFill);
    rc_off = InvokeMatCall<Fn, kAsync, k64>(off, reinterpret_cast<const void*>(f->dev_a),
                                            m.rows, m.cols, m.e, m.ld0,
                                            f->host_b.data(), m.ld1, st);
    if (kAsync) f->SyncStream();
    f->hooks.reset();
    rc_pro = InvokeMatCall<Fn, kAsync, k64>(pro, reinterpret_cast<const void*>(f->dev_a),
                                            m.rows, m.cols, m.e, m.ld0,
                                            f->host_d.data(), m.ld1, st);
    if (kAsync) f->SyncStream();
  }

  const unsigned char* got_off = is_get ? f->host_b.data() : f->host_c.data();
  const unsigned char* got_pro = f->host_d.data();
  const bool data_ok = std::memcmp(got_off, got_pro, kBuf) == 0;
  const bool rc_ok = (rc_off == rc_pro) && (rc_off == CUBLAS_STATUS_SUCCESS);
  const Snapshot snap = TakeSnapshot(f->hooks);
  bool hooks_ok = snap.local == 1;
  for (int r = 0; r < kReasonCount && hooks_ok; ++r) {
    hooks_ok = snap.reject[r] == 0;
  }
  if (!data_ok || !rc_ok || !hooks_ok) {
    std::string msg = std::string(name) + " rows=" + std::to_string(m.rows) +
                      " cols=" + std::to_string(m.cols) + " e=" +
                      std::to_string(m.e) + " ld=(" + std::to_string(m.ld0) +
                      "," + std::to_string(m.ld1) + ")" + (is_get ? " Get" : " Set");
    if (!rc_ok) msg += " | rc 官方=" + std::to_string((int)rc_off) + " 产物=" +
                       std::to_string((int)rc_pro) + "（要求一致且 SUCCESS）";
    if (!data_ok) msg += " | 结果缓冲逐位不一致（含 padding）";
    if (!hooks_ok) {
      msg += " | 钩子 local=" + std::to_string(snap.local) + "（要求 1）" +
             DiffRejectsExcept(snap, kRCopyFailed);
    }
    failures->push_back(msg);
  }
}

// ── 非法对的路由（向量 / 矩阵）：转发 + 原因计数 + rc 与官方一致 ─────────────
//
// 官方先跑（探针已证这些输入官方安全报错）拿参照 rc；产物跑前 reset；
// 断言：对应 reason=1、local=0、其余 reason=0、rc == 官方 rc。

template <typename Fn, bool kAsync, bool k64>
void RunIllegalVec(const char* name, int expected_reason, const void* src,
                   int64_t n, int64_t e, int64_t inc0, void* dst, int64_t inc1,
                   Fixture* f, std::vector<std::string>* failures) {
  Fn off = OfficialSymbol<Fn>(kCublasSoname, name);
  Fn pro = ProductSym<Fn>(name);
  if (off == nullptr || pro == nullptr) {
    failures->push_back(std::string(name) + ": 符号解析失败");
    return;
  }
  const cudaStream_t st = f->ActiveStream();
  cublasStatus_t rc_off =
      InvokeVecCall<Fn, kAsync, k64>(off, src, n, e, inc0, dst, inc1, st);
  if (kAsync) f->SyncStream();
  f->hooks.reset();
  cublasStatus_t rc_pro =
      InvokeVecCall<Fn, kAsync, k64>(pro, src, n, e, inc0, dst, inc1, st);
  if (kAsync) f->SyncStream();
  const Snapshot snap = TakeSnapshot(f->hooks);
  bool ok = snap.reject[expected_reason] == 1 && snap.local == 0;
  for (int r = 0; r < kReasonCount && ok; ++r) {
    ok = (r == expected_reason) ? snap.reject[r] == 1 : snap.reject[r] == 0;
  }
  ok = ok && rc_pro == rc_off;
  if (!ok) {
    std::string msg = std::string(name) + " 非法路由 n=" + std::to_string(n) +
                      " e=" + std::to_string(e) + " inc=(" +
                      std::to_string(inc0) + "," + std::to_string(inc1) +
                      ") 期望 reason=" +
                      opencuda::cublas::HostCopyRejectReasonName(expected_reason);
    msg += " | 实际 local=" + std::to_string(snap.local) + " " +
           DiffRejectsExcept(snap, expected_reason);
    if (rc_pro != rc_off) {
      msg += "| rc 官方=" + std::to_string((int)rc_off) + " 产物=" +
             std::to_string((int)rc_pro);
    }
    failures->push_back(msg);
  }
}

template <typename Fn, bool kAsync, bool k64>
void RunIllegalMat(const char* name, int expected_reason, const void* src,
                   int64_t rows, int64_t cols, int64_t e, int64_t ld0, void* dst,
                   int64_t ld1, Fixture* f, std::vector<std::string>* failures) {
  Fn off = OfficialSymbol<Fn>(kCublasSoname, name);
  Fn pro = ProductSym<Fn>(name);
  if (off == nullptr || pro == nullptr) {
    failures->push_back(std::string(name) + ": 符号解析失败");
    return;
  }
  const cudaStream_t st = f->ActiveStream();
  cublasStatus_t rc_off =
      InvokeMatCall<Fn, kAsync, k64>(off, src, rows, cols, e, ld0, dst, ld1, st);
  if (kAsync) f->SyncStream();
  f->hooks.reset();
  cublasStatus_t rc_pro =
      InvokeMatCall<Fn, kAsync, k64>(pro, src, rows, cols, e, ld0, dst, ld1, st);
  if (kAsync) f->SyncStream();
  const Snapshot snap = TakeSnapshot(f->hooks);
  bool ok = snap.reject[expected_reason] == 1 && snap.local == 0;
  for (int r = 0; r < kReasonCount && ok; ++r) {
    ok = (r == expected_reason) ? snap.reject[r] == 1 : snap.reject[r] == 0;
  }
  ok = ok && rc_pro == rc_off;
  if (!ok) {
    std::string msg = std::string(name) + " 非法路由 rows=" +
                      std::to_string(rows) + " cols=" + std::to_string(cols) +
                      " e=" + std::to_string(e) + " ld=(" +
                      std::to_string(ld0) + "," + std::to_string(ld1) +
                      ") 期望 reason=" +
                      opencuda::cublas::HostCopyRejectReasonName(expected_reason);
    msg += " | 实际 local=" + std::to_string(snap.local) + " " +
           DiffRejectsExcept(snap, expected_reason);
    if (rc_pro != rc_off) {
      msg += "| rc 官方=" + std::to_string((int)rc_off) + " 产物=" +
             std::to_string((int)rc_pro);
    }
    failures->push_back(msg);
  }
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 验证矩阵 #2：逐位差分（16 符号 × 形状族）
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasHostCopy, VecSync32SetGetBitwise) {
  Fixture f;
  std::vector<std::string> failures;
  if (!f.Setup()) SKIP_TEST(f.err);
  const VecShape shapes[] = {
      {1, 4, 1, 1}, {5, 1, 1, 1}, {7, 8, 2, 3}, {5, 4, 1, 2}, {0, 4, 1, 1},
  };
  for (const auto& s : shapes) {
    RunVecPair<SetVectorFn, false, false>("cublasSetVector", false, s, &f, &failures);
    RunVecPair<GetVectorFn, false, false>("cublasGetVector", true, s, &f, &failures);
  }
  ReportFailures(failures);
}

TEST(CublasHostCopy, VecSync64SetGetBitwise) {
  Fixture f;
  std::vector<std::string> failures;
  if (!f.Setup()) SKIP_TEST(f.err);
  const VecShape shapes[] = {
      {1, 4, 1, 1}, {5, 1, 1, 1}, {7, 8, 2, 3}, {5, 4, 1, 2}, {0, 4, 1, 1},
  };
  for (const auto& s : shapes) {
    RunVecPair<SetVector64Fn, false, true>("cublasSetVector_64", false, s, &f, &failures);
    RunVecPair<GetVector64Fn, false, true>("cublasGetVector_64", true, s, &f, &failures);
  }
  ReportFailures(failures);
}

TEST(CublasHostCopy, VecAsync32SetGetBitwise) {
  Fixture f;
  std::vector<std::string> failures;
  if (!f.Setup()) SKIP_TEST(f.err);
  const VecShape shapes[] = {
      {1, 4, 1, 1}, {5, 1, 1, 1}, {7, 8, 2, 3}, {5, 4, 1, 2}, {0, 4, 1, 1},
  };
  for (const auto& s : shapes) {
    RunVecPair<SetVectorAsyncFn, true, false>("cublasSetVectorAsync", false, s, &f, &failures);
    RunVecPair<GetVectorAsyncFn, true, false>("cublasGetVectorAsync", true, s, &f, &failures);
  }
  ReportFailures(failures);
}

TEST(CublasHostCopy, VecAsync64SetGetBitwise) {
  Fixture f;
  std::vector<std::string> failures;
  if (!f.Setup()) SKIP_TEST(f.err);
  const VecShape shapes[] = {
      {1, 4, 1, 1}, {5, 1, 1, 1}, {7, 8, 2, 3}, {5, 4, 1, 2}, {0, 4, 1, 1},
  };
  for (const auto& s : shapes) {
    RunVecPair<SetVectorAsync64Fn, true, true>("cublasSetVectorAsync_64", false, s, &f, &failures);
    RunVecPair<GetVectorAsync64Fn, true, true>("cublasGetVectorAsync_64", true, s, &f, &failures);
  }
  ReportFailures(failures);
}

TEST(CublasHostCopy, MatSync32SetGetBitwise) {
  Fixture f;
  std::vector<std::string> failures;
  if (!f.Setup()) SKIP_TEST(f.err);
  const MatShape shapes[] = {
      {3, 2, 4, 3, 3},   // 紧排 lda=rows
      {5, 3, 8, 5, 7},   // 松排（两侧 ld 不同）
      {1, 1, 1, 1, 1},   // 最小
      {0, 4, 4, 1, 4},   // rows=0 空操作
      {4, 0, 4, 4, 4},   // cols=0 空操作
  };
  for (const auto& m : shapes) {
    RunMatPair<SetMatrixFn, false, false>("cublasSetMatrix", false, m, &f, &failures);
    RunMatPair<GetMatrixFn, false, false>("cublasGetMatrix", true, m, &f, &failures);
  }
  ReportFailures(failures);
}

TEST(CublasHostCopy, MatSync64SetGetBitwise) {
  Fixture f;
  std::vector<std::string> failures;
  if (!f.Setup()) SKIP_TEST(f.err);
  const MatShape shapes[] = {
      {3, 2, 4, 3, 3}, {5, 3, 8, 5, 7}, {1, 1, 1, 1, 1}, {0, 4, 4, 1, 4},
      {4, 0, 4, 4, 4},
  };
  for (const auto& m : shapes) {
    RunMatPair<SetMatrix64Fn, false, true>("cublasSetMatrix_64", false, m, &f, &failures);
    RunMatPair<GetMatrix64Fn, false, true>("cublasGetMatrix_64", true, m, &f, &failures);
  }
  ReportFailures(failures);
}

TEST(CublasHostCopy, MatAsync32SetGetBitwise) {
  Fixture f;
  std::vector<std::string> failures;
  if (!f.Setup()) SKIP_TEST(f.err);
  const MatShape shapes[] = {
      {3, 2, 4, 3, 3}, {5, 3, 8, 5, 7}, {1, 1, 1, 1, 1}, {0, 4, 4, 1, 4},
      {4, 0, 4, 4, 4},
  };
  for (const auto& m : shapes) {
    RunMatPair<SetMatrixAsyncFn, true, false>("cublasSetMatrixAsync", false, m, &f, &failures);
    RunMatPair<GetMatrixAsyncFn, true, false>("cublasGetMatrixAsync", true, m, &f, &failures);
  }
  ReportFailures(failures);
}

TEST(CublasHostCopy, MatAsync64SetGetBitwise) {
  Fixture f;
  std::vector<std::string> failures;
  if (!f.Setup()) SKIP_TEST(f.err);
  const MatShape shapes[] = {
      {3, 2, 4, 3, 3}, {5, 3, 8, 5, 7}, {1, 1, 1, 1, 1}, {0, 4, 4, 1, 4},
      {4, 0, 4, 4, 4},
  };
  for (const auto& m : shapes) {
    RunMatPair<SetMatrixAsync64Fn, true, true>("cublasSetMatrixAsync_64", false, m, &f, &failures);
    RunMatPair<GetMatrixAsync64Fn, true, true>("cublasGetMatrixAsync_64", true, m, &f, &failures);
  }
  ReportFailures(failures);
}

// ════════════════════════════════════════════════════════════════════════════
// 验证矩阵 #1：路由矩阵（非法 → 转发 + 原因计数 + rc 与官方一致）
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasHostCopy, IllegalVecRouting) {
  Fixture f;
  std::vector<std::string> failures;
  if (!f.Setup()) SKIP_TEST(f.err);
  // 合法缓冲（非法用例的「另一侧」必须有效，且官方对这类输入安全报错 —— 探针实证）。
  FillPattern(f.host_a.data(), kBuf, 42);
  f.PrefillDev();

  // null_pointer：源 NULL / 目标 NULL（向量 Set/Get 两侧）。
  RunIllegalVec<SetVectorFn, false, false>(
      "cublasSetVector", kRNullPointer, nullptr, 4, 4, 1,
      reinterpret_cast<void*>(f.dev_a), 1, &f, &failures);
  RunIllegalVec<SetVectorFn, false, false>(
      "cublasSetVector", kRNullPointer, f.host_a.data(), 4, 4, 1, nullptr, 1,
      &f, &failures);
  RunIllegalVec<GetVectorFn, false, false>(
      "cublasGetVector", kRNullPointer, nullptr, 4, 4, 1, f.host_b.data(), 1,
      &f, &failures);
  // negative_shape：n<0（_64 形态）。
  RunIllegalVec<GetVector64Fn, false, true>(
      "cublasGetVector_64", kRNegativeShape, reinterpret_cast<const void*>(f.dev_a),
      -1, 4, 1, f.host_b.data(), 1, &f, &failures);
  // elem_size：elemSize=0（Async 形态）。
  RunIllegalVec<SetVectorAsyncFn, true, false>(
      "cublasSetVectorAsync", kRElemSize, f.host_a.data(), 4, 0, 1,
      reinterpret_cast<void*>(f.dev_a), 1, &f, &failures);
  // inc：inc=0 与 inc<0（同步形态；inc<0 用大缓冲技巧 —— host_a 整块有效）。
  RunIllegalVec<SetVectorFn, false, false>(
      "cublasSetVector", kRInc, f.host_a.data(), 4, 4, 0,
      reinterpret_cast<void*>(f.dev_a), 1, &f, &failures);
  RunIllegalVec<SetVectorFn, false, false>(
      "cublasSetVector", kRInc, f.host_a.data() + 64, 4, 4, -1,
      reinterpret_cast<void*>(f.dev_a), 1, &f, &failures);
  ReportFailures(failures);
}

TEST(CublasHostCopy, IllegalMatRouting) {
  Fixture f;
  std::vector<std::string> failures;
  if (!f.Setup()) SKIP_TEST(f.err);
  FillPattern(f.host_a.data(), kBuf, 43);
  f.PrefillDev();

  // null_pointer：矩阵源 NULL（Get 形态，A=device 源）。
  RunIllegalMat<GetMatrixFn, false, false>(
      "cublasGetMatrix", kRNullPointer, nullptr, 4, 3, 4, 4, f.host_b.data(), 4,
      &f, &failures);
  // negative_shape：rows<0（_64 形态）。
  RunIllegalMat<SetMatrix64Fn, false, true>(
      "cublasSetMatrix_64", kRNegativeShape, f.host_a.data(), -1, 3, 4, 1,
      reinterpret_cast<void*>(f.dev_a), 3, &f, &failures);
  // leading_dim：lda < rows（大缓冲技巧：host 读 i+j*2 最大下标 7 → 界内）。
  RunIllegalMat<SetMatrixFn, false, false>(
      "cublasSetMatrix", kRLeadingDim, f.host_a.data(), 4, 3, 4, 2,
      reinterpret_cast<void*>(f.dev_a), 4, &f, &failures);
  // leading_dim：lda < 0（Async_64 形态）。
  RunIllegalMat<GetMatrixAsync64Fn, true, true>(
      "cublasGetMatrixAsync_64", kRLeadingDim,
      reinterpret_cast<const void*>(f.dev_a), 4, 3, 4, -1, f.host_b.data(), 4,
      &f, &failures);
  ReportFailures(failures);
}

// ════════════════════════════════════════════════════════════════════════════
// 验证矩阵 #3：产物 binding（16 符号必须是 STB_GLOBAL 强定义 —— W→T 在库证据）
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasHostCopy, BindingStrong16) {
  const std::string path = ProductPath();
  if (path.empty()) SKIP_TEST("找不到产物 libcublas.so.13");
  static const char* const kSyms[] = {
      "cublasSetVector",       "cublasSetVector_64",
      "cublasGetVector",       "cublasGetVector_64",
      "cublasSetVectorAsync",  "cublasSetVectorAsync_64",
      "cublasGetVectorAsync",  "cublasGetVectorAsync_64",
      "cublasSetMatrix",       "cublasSetMatrix_64",
      "cublasGetMatrix",       "cublasGetMatrix_64",
      "cublasSetMatrixAsync",  "cublasSetMatrixAsync_64",
      "cublasGetMatrixAsync",  "cublasGetMatrixAsync_64",
  };
  for (const char* name : kSyms) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        opencuda::cublas_test::QueryDynamicSymbol(path, name);
    const bool strong =
        info.binding == opencuda::cublas_test::SymbolBinding::kGlobal &&
        info.defined && info.is_function;
    if (!strong) {
      std::fprintf(stderr,
                   "    [binding] %s: binding=%d defined=%d func=%d（要求 "
                   "STB_GLOBAL 强定义）\n",
                   name, (int)info.binding, (int)info.defined, (int)info.is_function);
    }
    EXPECT_TRUE(strong);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 计数设施：reset / 摘要 / 枚举契约
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasHostCopy, StatsResetAndSummary) {
  Fixture f;
  std::vector<std::string> failures;
  if (!f.Setup()) SKIP_TEST(f.err);
  f.hooks.reset();
  const Snapshot s0 = TakeSnapshot(f.hooks);
  bool zeroed = s0.local == 0;
  for (int r = 0; r < kReasonCount && zeroed; ++r) zeroed = s0.reject[r] == 0;
  if (!zeroed) failures.push_back("reset 后计数非全零");

  // 一个合法调用（local=1）+ 一个非法调用（inc=1）。
  FillPattern(f.host_a.data(), kBuf, 44);
  f.PrefillDev();
  SetVectorFn set_vec = ProductSym<SetVectorFn>("cublasSetVector");
  if (set_vec == nullptr) {
    failures.push_back("cublasSetVector 解析失败");
  } else {
    set_vec(2, 4, f.host_a.data(), 1, reinterpret_cast<void*>(f.dev_a), 1);
    set_vec(4, 4, f.host_a.data(), 0, reinterpret_cast<void*>(f.dev_a), 1);
  }
  const Snapshot s1 = TakeSnapshot(f.hooks);
  if (s1.local != 1) failures.push_back("合法调用后 local != 1");
  if (s1.reject[kRInc] != 1) failures.push_back("inc=0 调用后 inc 计数 != 1");
  const char* sum = f.hooks.summary();
  if (sum == nullptr || std::strstr(sum, "inc=1") == nullptr ||
      std::strstr(sum, "local=1") == nullptr) {
    failures.push_back(std::string("摘要不符: ") + (sum ? sum : "(null)"));
  }
  ReportFailures(failures);
}

TEST(CublasHostCopy, EnumContract) {
  // 枚举总数（只追加契约：当前 7 个；新增原因时同步改这里）。
  EXPECT_EQ(kReasonCount, 7);
  // 名字：范围内非 "unknown"、互不重复；越界 → "unknown"。
  std::vector<std::string> seen;
  for (int r = 0; r < kReasonCount; ++r) {
    const char* n = opencuda::cublas::HostCopyRejectReasonName(r);
    EXPECT_TRUE(std::string(n) != "unknown");
    seen.emplace_back(n);
  }
  std::sort(seen.begin(), seen.end());
  const size_t unique =
      std::unique(seen.begin(), seen.end()) - seen.begin();
  EXPECT_EQ(unique, (size_t)kReasonCount);
  EXPECT_STR_EQ(opencuda::cublas::HostCopyRejectReasonName(-1), "unknown");
  EXPECT_STR_EQ(opencuda::cublas::HostCopyRejectReasonName(kReasonCount), "unknown");
  EXPECT_STR_EQ(opencuda::cublas::HostCopyRejectReasonName(kRNullPointer), "null_pointer");
  EXPECT_STR_EQ(opencuda::cublas::HostCopyRejectReasonName(kRNegativeShape), "negative_shape");
  EXPECT_STR_EQ(opencuda::cublas::HostCopyRejectReasonName(kRElemSize), "elem_size");
  EXPECT_STR_EQ(opencuda::cublas::HostCopyRejectReasonName(kRInc), "inc");
  EXPECT_STR_EQ(opencuda::cublas::HostCopyRejectReasonName(kRLeadingDim), "leading_dim");
  EXPECT_STR_EQ(opencuda::cublas::HostCopyRejectReasonName(kROverflow), "overflow");
  EXPECT_STR_EQ(opencuda::cublas::HostCopyRejectReasonName(kRCopyFailed), "copy_failed");
}
