// OpenCuda · rotg 实数标量公式（主机与设备共享 —— SA-0113）
//
// ── 为什么共享 ─────────────────────────────────────────────────────────────────
//   rotg 的 HOST 模式走主机计算（cublas_rot.cc），DEVICE 模式走单线程设备内核
//   （rot_kernel.cu 的 op_rotg_f32/f64）。两条路径必须**逐位一致**（否则同一输入
//   换个指针模式结果不同 = 行为不可预期）→ 公式只写一份，两边 include。
//   纯模板 + <cmath>（无 CUDA 属性）：nvcc 编设备版、g++ 编主机版；sqrt/div/mul/add
//   两侧都是 IEEE 单舍入 → 逐位相同。
//
// ── 公式来源（三重锚定，2026-12-09 探针实证 ~/sa0113/probe/）──────────────────
//
//   官方文档（cuBLAS §2.5.9）：构造 G = [c s; -s c] 把 (a,b)^T 映到 (r,0)^T，
//   c²+s²=1，r = ±√(a²+b²)；a := r、b := z 覆写；z 编码 (c,s) 可恢复规则。
//   官方实现（值级探针钉死 —— 与 netlib 3.8.0 / Anderson 3.10 都**不同**，是混合体）：
//
//     anorm=|a|; bnorm=|b|; m=max(anorm,bnorm)
//     双零特例：(c,s,r,z) = (1, +0, a, z0)   // z0: S=+0；D=a（保 -0）——探针实证
//     sigma = (anorm > bnorm) ? sign(a) : sign(b)     // sign(±0)=+
//     阈值分支（探针 rotgB 钉死：2^127 / 2^1023 为界）：
//       m >= THRESH → r = sigma·√(a²+b²)          // 直接式：平方可溢出 → ±inf
//       m <  THRESH → scl = max(safmin, m)         // safmin: S=2^-126, D=2^-1022
//                     r = sigma·(scl·√((a/scl)²+(b/scl)²))   // 比值式：无溢出
//     链式 c/s（探针 rotfma/rotg 钉死 —— 解释 (3,4)→c=0.6+1ulp 的舍入链）：
//       anorm >  bnorm → c = a/r;   s = (b/a)·c
//       anorm <= bnorm → s = b/r;   c = (a/b)·s
//     min-subnormal flush（探针 rotgB 扫描钉死：仅 mantissa=1 的最小次正规数被
//     flush；c/s == ±minsub → ±0（保号）；**z 用 flush 后的 c/s**）：
//       c/s ≠ 0 且 |c/s| < 2·minsub → ±0          // minsub: S=2^-149, D=2^-1074
//     z 规则（探针钉死：branch2 的 c==0 → z=1 **字面量**，非 z=s —— (1,DBL_MAX)
//     实证 z=1 而 s=0）：
//       anorm >  bnorm → z = s
//       anorm <= bnorm → z = (c ≠ 0) ? 1/c : 1
//
//   准入（cublas_rot.cc）：a/b 非空 + **双有限**（inf/nan → 转发：官方产 NaN/Inf
//   图谱，探针已记录）；次正规输入本地做（flush 规则覆盖）。
//
// ── 已知限制（交付报告同步）────────────────────────────────────────────────────
//   * 复数 rotg（C/Z）本批**转发**（FP 结构未钉死：数学结构已知 c=|a|/||·||、
//     s=c·conj(b/a)、r=(a/|a|)·||·||、仅 a 覆写，但舍入链候选未收敛）。
//   * 阈值 2^127/2^1023 由 (2^126+1ulp→有限, 2^127→inf) 双侧夹逼钉死；两者之间
//     无可表示值（S）/ 阈值下方 1 ulp 邻域未单独探针（D）——风险极低，记录在案。

#ifndef OPENCUDA_KERNELS_ROT_SCALAR_FORMULA_H_
#define OPENCUDA_KERNELS_ROT_SCALAR_FORMULA_H_

#include <cmath>

// ── 双编译（host g++ / device nvcc）────────────────────────────────────────────
//   rotg 有两条路径：HOST 指针模式 = 主机公式（cublas_rot.cc，g++ 编）；
//   DEVICE 指针模式 = 单线程设备内核（rot_kernel.cu，nvcc 编）。两路必须**逐位
//   一致** → 公式只写这一份，两边 include。nvcc 下标 __host__ __device__；g++ 下
//   宏为空（__CUDACC__ 仅 nvcc 定义）。
#if defined(__CUDACC__)
#define OPENCUDA_ROT_FORMULA_HD __host__ __device__
#else
#define OPENCUDA_ROT_FORMULA_HD
#endif

namespace opencuda {
namespace kernels {
namespace rot_scalar {

template <typename T>
struct RotgOut {
  T c, s, r, z;
};

// ── 阻断 FMA 收缩：单舍入平方 ─────────────────────────────────────────────────
//   **官方 rotg 的 x*x+y*y 不收缩 FMA**（2026-12-09 判别实验钉死：对全部 788 个
//   探针点，分离舍入 788/788 全中；FMA 形态在 7 个判别点差 1 ulp —— rotg3_S×2、
//   rotg3_D×5，例 a=0x4096e994 b=0xc0d3d327 官方 …ae7 / fma …ae8）。
//   而构建默认 g++ -ffp-contract=fast 与 nvcc -fmad=true **都允许收缩** → 必须
//   显式阻断。volatile 屏障强制平方先落盘舍入、再相加，切断 mul→add 收缩路径
//   （host/device 同源同效；标量公式，性能无关紧要）。
template <typename T>
OPENCUDA_ROT_FORMULA_HD inline T RnSq(T x) {
  volatile T v = x * x;
  return v;
}

// sign(1, x)：x < 0 → -1；否则 +1。
//   ⚠ 不用 std::signbit（device 代码不支持）——**等价性已证**：RotgSigma 的入参
//   恒非零（sigma 仅在「非双零」分支计算；anorm>bnorm ⇒ |a|>0 ⇒ a≠0；
//   anorm<=bnorm 且非双零 ⇒ bnorm>0 ⇒ b≠0）→ 对非零入参 `x<0` 即精确符号，
//   -0 的 Sig(-0)=-1 分支不可达（Fortran SIGN 口径对可达输入无差异）。
template <typename T>
OPENCUDA_ROT_FORMULA_HD inline T RotgSigma(T x) {
  return (x < (T)0) ? (T)-1 : (T)1;
}

// rotg 实数公式（探针钉死模型 —— 见文件头）。纯 IEEE 单舍入运算 + RnSq 阻断收缩。
template <typename T>
OPENCUDA_ROT_FORMULA_HD inline RotgOut<T> RotgReal(T a, T b) {
  RotgOut<T> o{};
  const T anorm = std::fabs(a);
  const T bnorm = std::fabs(b);
  if (anorm == (T)0 && bnorm == (T)0) {
    // 双零特例：r = a、z = a（**均保 ±0，S/D 一致**）。探针 rotg3 case=29 实证：
    // S(-0,-0)→z=-0、S(0,0)→z=+0、D(-0,-0)→z=-0 —— 即 z=a（不是 S 特判 +0；
    // 早期误读已纠正，2026-12-09 单测逐位对照官方钉死）。
    o.c = (T)1;
    o.s = (T)0;
    o.r = a;
    o.z = a;
    return o;
  }
  const T m = (anorm > bnorm) ? anorm : bnorm;
  // 阈值 / safmin / minsub（S: 2^127 / 2^-126 / 2^-149；D: 2^1023 / 2^-1022 / 2^-1074）。
  const T thresh = (sizeof(T) == 4) ? (T)0x1p127 : (T)0x1p1023;
  const T safmin = (sizeof(T) == 4) ? (T)0x1p-126 : (T)0x1p-1022;
  const T minsub = (sizeof(T) == 4) ? (T)0x1p-149 : (T)0x1p-1074;
  const T sigma = (anorm > bnorm) ? RotgSigma(a) : RotgSigma(b);
  T r;
  if (m >= thresh) {
    // 直接式：a²/b² 可溢出 → ±inf（探针：(2^127,1)→inf、(maxfloat,1)→inf）。
    // RnSq 阻断收缩（官方不收缩 —— 判别实验）。
    r = sigma * std::sqrt(RnSq(a) + RnSq(b));
  } else {
    // 比值式：scl = max(safmin, m)（次正规 m 被抬到 safmin —— (1e-40,1e-40) 实证）。
    const T scl = (m > safmin) ? m : safmin;
    const T u = std::sqrt(RnSq(a / scl) + RnSq(b / scl));
    r = sigma * (scl * u);
  }
  T c, s;
  if (anorm > bnorm) {
    c = a / r;
    s = (b / a) * c;
  } else {
    s = b / r;
    c = (a / b) * s;
  }
  // min-subnormal flush：仅 |c/s| == minsub（< 2·minsub 且 ≠ 0）→ ±0（保号）。
  // z 必须用 flush 后的值（(2^-1074,1) 实证：c flush→0 → z=1 而非 1/2^-1074=inf）。
  // 保号用 `c < 0`（外层已保证 c ≠ 0 → 无 ±0 歧义；device -safe，不用 signbit）。
  const T zero = (T)0;
  if (c != zero && std::fabs(c) < (T)2 * minsub) {
    c = (c < zero) ? -zero : zero;
  }
  if (s != zero && std::fabs(s) < (T)2 * minsub) {
    s = (s < zero) ? -zero : zero;
  }
  T z;
  if (anorm > bnorm) {
    z = s;
  } else {
    z = (c != zero) ? (T)1 / c : (T)1;
  }
  o.c = c;
  o.s = s;
  o.r = r;
  o.z = z;
  return o;
}

}  // namespace rot_scalar
}  // namespace kernels
}  // namespace opencuda

#endif  // OPENCUDA_KERNELS_ROT_SCALAR_FORMULA_H_
