// OpenCuda · 自写内核 · Nd pooling（max / avg，fp32）前向
//
// 任务：T-cudnn-observed-ops · SA-0102（cudnn 观测面算子批 W→T 第一批）
//
// ── 这个文件里有什么 / 没有什么 ──────────────────────────────────────────────
//
// 有：**只有** `__global__` 内核。
// 没有：任何 host 代码 —— host 代码在 pooling_nd_launcher.cc（CUDA 驱动 API）。
//
// ── ⚠️ 参数形态：结构体按值（不是指针）────────────────────────────────────────
//
//   窗口/填充/步长/维度是**数组** —— 若以 `const int*` 传参，内核拿到的是
//   **主机指针**，设备侧不可解引用（im2col_kernel.cu 全标量所以没遇到这问题）。
//   → 整个 `PoolingNdProblem`（定长数组 POD，约 130 字节）**按值**传入：
//   cuLaunchKernel 在调用时把参数值同步拷进内核参数缓冲（.param 空间），
//   设备侧读的是拷贝，不是主机内存。结构体定义在 pooling_nd_launcher.h
//   （gemm_half_kernel.cu include 它的启动器头 —— 同一先例）。
//
// ── 语义（官方公开头 cudnn_ops_v9.h 文档 + SA-0102 差分探针实测）──────────────
//
//   官方文档："All of the form output = alpha * Op(inputs) + beta * output"；
//   alpha/beta 是 **const float***，准入面已钉死 alpha=1/beta=0 →
//   本内核就是纯 Op(x)（blend 是准入面的事）。
//
//   * CUDNN_POOLING_MAX(0) 与 CUDNN_POOLING_MAX_DETERMINISTIC(3)：
//     窗口内最大值（**精确**，探针 cmp=0.0 逐位一致）；两者数值语义相同
//     （探针实测输出逐值一致）→ 本内核同等对待。
//     padding 位置不参与 max（等价 -inf）。
//   * CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING(1)：
//     y = Σ(窗口内**在界内**的元素) / Π(window)      —— 除数含 padding。
//   * CUDNN_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING(2)：
//     y = Σ(在界内元素) / count(在界内元素)          —— 除数只数在界内。
//     （两者探针实测 vs 主机参考 ≤ 9e-8。）
//   * NaN（仅 max 有意义，cudnnNanPropagation_t）：
//     NOT_PROPAGATE(0)：NaN 元素被忽略（不参与 max 比较）；
//     PROPAGATE(1)    ：窗口内出现 NaN → 输出 NaN（探针实测）。
//     avg 模式下 NaN 自然进 sum（NaN+x=NaN），无需特殊处理。
//
// ── 维度（任务书 §二：目标通用 Nd；观测维 2D 优先）────────────────────────────
//
//   空间维数 nd 支持 **1..5**（kPoolMaxSpatialDims）：
//   * 观测形状 = 2D（ResNet 系 max/avg pool）；3D 探针实测官方支持且本内核
//     的参考实现逐位一致（pool_3d cmp=0.0）；
//   * nd > 5 的调用由准入面转发（kPoolFwdRejectShape）—— 报告写明该限制。
//
//   布局：x/y 均 **NCH...D 连续**（准入面核对 stride）；窗口循环是
//   「运行时 nd + 编译期定长数组」的 odometer（窗口元素数 = Πwindow，
//   典型 3×3=9 / 2×2×2=8，开销可忽略 —— 本批不做性能优化，§7.1）。
//
// ── 边界（官方未实测的边角，如实记录）────────────────────────────────────────
//
//   * 窗口**全部**落在 padding（零重叠）的 max：官方行为未实测 →
//     本内核输出 0.0f（中性值）；正常框架（PyTorch/TF）不会产生这种窗口。
//   * avg 且窗口内零个在界内元素：同上 → 0.0f（除数取 1，sum=0）。
//
// ── 并行化 ────────────────────────────────────────────────────────────────────
//
//   一维网格 + grid-stride loop（im2col_kernel.cu 同款）：每线程一个输出元素。
//   **不用 __restrict__**（y 可与 x 别名；同下标先读后写安全）。
//   索引用 64 位。

#include "kernels/pooling_nd_launcher.h"

// 模式与官方 cudnnPoolingMode_t 枚举值逐字一致（cudnn_ops_v9.h:1145-1150；
// 数值在 launcher 头的 PoolingNdMode 里已转录，这里逐个引入枚举量避免双份字面量）。
using opencuda::kernels::kPoolMaxSpatialDims;
using opencuda::kernels::kPoolNdMax;
using opencuda::kernels::kPoolNdAvgCountIncludePadding;
using opencuda::kernels::kPoolNdAvgCountExcludePadding;
using opencuda::kernels::kPoolNdMaxDeterministic;

extern "C" __global__ void pooling_nd_kernel(
    opencuda::kernels::PoolingNdProblem problem,  // ⚠️ 按值（见文件头）
    long long total) {                            // 输出元素总数 = N*C*Π(oy)

  const long long grid_stride = static_cast<long long>(blockDim.x) * gridDim.x;
  const long long start = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;

  const int nd = problem.nd;
  const int c_count = problem.c_count;

  // ── 连续布局的步长表 ──────────────────────────────────────────────────────
  // x 的空间步长：x_sp_step[d] = Π_{e>d} x_dims[2+e]；
  // 循环结束后 acc = Π(全部空间维) = 每通道元素数。
  long long x_sp_step[kPoolMaxSpatialDims];
  long long acc = 1;
  for (int d = nd - 1; d >= 0; --d) {
    x_sp_step[d] = acc;
    acc *= static_cast<long long>(problem.x_dims[2 + d]);
  }
  const long long x_c_step = acc;                    // c 的步长 = Π(空间维)
  const long long x_n_step = x_c_step * c_count;     // n 的步长 = C*Π(空间维)

  // 窗口元素总数（Π window）。
  long long window_count = 1;
  for (int d = 0; d < nd; ++d) {
    window_count *= static_cast<long long>(problem.window[d]);
  }

  // y 的空间维大小（池化输出公式）与步长；acc_y = Π(oy)。
  long long y_sp_step[kPoolMaxSpatialDims];
  long long acc_y = 1;
  for (int d = nd - 1; d >= 0; --d) {
    y_sp_step[d] = acc_y;
    const long long size =
        (static_cast<long long>(problem.x_dims[2 + d]) +
         2 * problem.padding[d] - problem.window[d]) /
            problem.stride[d] +
        1;
    acc_y *= size;
  }

  for (long long index = start; index < total; index += grid_stride) {
    // ── 输出线性下标 → (n, c, oy[]) ────────────────────────────────────────
    const long long nc = index / acc_y;        // n*C + c
    long long rest = index - nc * acc_y;       // C 块内的偏移（Πoy 坐标系）
    const long long n = nc / c_count;
    const long long c = nc - n * c_count;
    long long oy[kPoolMaxSpatialDims];
    for (int d = 0; d < nd; ++d) {
      oy[d] = rest / y_sp_step[d];
      rest -= oy[d] * y_sp_step[d];
    }

    // 输入基址（n, c 定位；空间偏移在窗口循环里累加）。
    const long long x_base = n * x_n_step + c * x_c_step;

    // ── 窗口 odometer ──────────────────────────────────────────────────────
    float best = 0.0f;
    bool has_value = false;
    bool result_is_nan = false;
    float sum = 0.0f;
    long long in_count = 0;

    for (long long w = 0; w < window_count; ++w) {
      long long t = w;
      long long sp_offset = 0;
      bool in_range = true;
      for (int d = 0; d < nd; ++d) {
        const long long pos = t % problem.window[d];
        t /= problem.window[d];
        const long long coord = oy[d] * problem.stride[d] - problem.padding[d] + pos;
        if (coord < 0 || coord >= problem.x_dims[2 + d]) {
          in_range = false;
        }
        sp_offset += coord * x_sp_step[d];
      }
      if (!in_range) {
        continue;  // padding 位置：max 不参与；avg 不计入 sum/count
      }
      const float v = problem.x[x_base + sp_offset];
      if (problem.mode == kPoolNdAvgCountIncludePadding ||
          problem.mode == kPoolNdAvgCountExcludePadding) {
        sum += v;
        ++in_count;
      } else {
        // max / max_deterministic（数值语义相同，探针实测逐值一致）
        if (isnan(v)) {
          if (problem.nan_opt == 1) {
            result_is_nan = true;
            break;  // 传播：窗口里已有 NaN → 结果必 NaN
          }
          continue;  // 忽略 NaN
        }
        if (!has_value || v > best) {
          best = v;
          has_value = true;
        }
      }
    }

    float out;
    if (problem.mode == kPoolNdAvgCountIncludePadding ||
        problem.mode == kPoolNdAvgCountExcludePadding) {
      const long long divisor =
          (problem.mode == kPoolNdAvgCountIncludePadding)
              ? window_count
              : (in_count > 0 ? in_count : 1);
      out = sum / static_cast<float>(divisor);
    } else {
      out = result_is_nan ? NAN : (has_value ? best : 0.0f);
    }
    problem.y[index] = out;
  }
}