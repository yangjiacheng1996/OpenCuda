// OpenCuda · 单元测试 · 卷积的 **CPU 参考实现**（纯逻辑，零依赖）
//
// 任务：T-m3-cudnn-conv-own · SA-0029
//
// ── 这个文件干什么 ──────────────────────────────────────────────────────────
//
// 提供两条**互相独立**的 CPU 路径，用来互相印证：
//
//   1. ReferenceDirectConv()    —— 朴素**直接卷积**（完全按任务书 §二的下标
//                                  公式写，不经任何中间表示）；
//   2. ReferenceIm2ColThenGemm()—— 「CPU 版 im2col + 朴素 GEMM」
//                                  （im2col 的下标用 cudnn_conv_plan.h 的
//                                  **纯函数**算；GEMM 的 m/n/k 与主序与 GPU 上
//                                  那次**逐字一致**）。
//
// 两条路径的浮点运算顺序逐字相同（j = c*R*S + r*S + s 的字典序就是
// (c,r,s) 的字典序）→ 结果**逐位相同** → 可以用「容差 0」断言。
//
// 为什么放在头文件里：两个测试文件（纯逻辑的那个 + 真跑 GPU 的那个）都要用。

#ifndef OPENCUDA_TESTS_UNIT_CUDNN_CUDNN_CONV_REFERENCE_H_
#define OPENCUDA_TESTS_UNIT_CUDNN_CUDNN_CONV_REFERENCE_H_

#include <cstdint>
#include <vector>

#include "libcudart/cudnn/cudnn_conv_plan.h"

namespace opencuda {
namespace cudnn_test {

// 卷积的几何（不依赖 ConvPlan 的指针字段）。
struct ConvShape {
  int64_t n = 1, c = 3, h = 7, wid = 7;
  int64_t k = 2, r = 3, s = 3;
  int64_t p = 0, q = 0;
  int64_t sh = 1, sw = 1, ph = 0, pw = 0;
  float alpha = 1.0f, beta = 0.0f;
};

// 官方公式：P = floor((H + 2*ph - dh*(R-1) - 1)/sh) + 1
inline int64_t OfficialOutputSize(int64_t input, int64_t filter, int64_t stride,
                                  int64_t pad, int64_t dilation) {
  const int64_t effective = dilation * (filter - 1) + 1;
  return (input + 2 * pad - effective) / stride + 1;
}

// 确定性伪随机（不用 <random>：要**逐位可复现**）。
class ConvRng {
 public:
  explicit ConvRng(uint64_t seed) : state_(seed == 0 ? 0x9E3779B97F4A7C15ULL : seed) {}
  float Next() {
    // xorshift64*
    state_ ^= state_ >> 12;
    state_ ^= state_ << 25;
    state_ ^= state_ >> 27;
    const uint64_t value = state_ * 0x2545F4914F6CDD1DULL;
    const int32_t bits = static_cast<int32_t>(static_cast<uint32_t>(value >> 32));
    return static_cast<float>(bits) / 2147483648.0f;
  }

 private:
  uint64_t state_;
};

inline std::vector<float> ConvRandomValues(size_t count, uint64_t seed) {
  ConvRng rng(seed);
  std::vector<float> values(count);
  for (size_t i = 0; i < count; ++i) {
    values[i] = rng.Next();
  }
  return values;
}

// 由几何造一份 ConvPlan（只用几何字段；指针字段留空）。
inline cudnn::ConvPlan MakePlanFromShape(const ConvShape& shape) {
  cudnn::ConvPlan plan;
  plan.batch = shape.n;
  plan.c = shape.c;
  plan.h = shape.h;
  plan.w = shape.wid;
  plan.k = shape.k;
  plan.r = shape.r;
  plan.s = shape.s;
  plan.p = shape.p;
  plan.q = shape.q;
  plan.stride_h = shape.sh;
  plan.stride_w = shape.sw;
  plan.pad_h = shape.ph;
  plan.pad_w = shape.pw;
  plan.alpha = shape.alpha;
  plan.beta = shape.beta;
  return plan;
}

// 朴素**直接卷积**（参考实现；完全按任务书 §二的公式写）。
//
// ⚠️ 越界位置的贡献写成 `0.0f * w`（**不是**「跳过」）—— 这样它与
//    im2col 路径的运算次数、运算顺序**逐字相同** → 结果逐位相同。
inline std::vector<float> ReferenceDirectConv(const std::vector<float>& x,
                                               const std::vector<float>& w,
                                               const std::vector<float>& y_old,
                                               const ConvShape& shape) {
  const int64_t pq = shape.p * shape.q;
  std::vector<float> y(static_cast<size_t>(shape.n * shape.k * pq), 0.0f);
  for (int64_t batch = 0; batch < shape.n; ++batch) {
    for (int64_t kk = 0; kk < shape.k; ++kk) {
      for (int64_t pp = 0; pp < shape.p; ++pp) {
        for (int64_t qq = 0; qq < shape.q; ++qq) {
          float acc = 0.0f;
          for (int64_t cc = 0; cc < shape.c; ++cc) {
            for (int64_t rr = 0; rr < shape.r; ++rr) {
              for (int64_t ss = 0; ss < shape.s; ++ss) {
                const int64_t ih = pp * shape.sh + rr - shape.ph;
                const int64_t iw = qq * shape.sw + ss - shape.pw;
                float value = 0.0f;
                if (ih >= 0 && ih < shape.h && iw >= 0 && iw < shape.wid) {
                  value = x[((batch * shape.c + cc) * shape.h + ih) * shape.wid + iw];
                }
                acc += value * w[((kk * shape.c + cc) * shape.r + rr) * shape.s + ss];
              }
            }
          }
          const size_t index = static_cast<size_t>(batch * shape.k * pq + kk * pq + pp * shape.q + qq);
          y[index] = shape.alpha * acc + shape.beta * y_old[index];
        }
      }
    }
  }
  return y;
}

// CPU 版 im2col（**只**产出 col 矩阵）—— 用来**单独**比对 GPU 上的 im2col 内核
// （把内核的下标错误与 GEMM 的错误分开）。
inline std::vector<float> ReferenceIm2Col(const std::vector<float>& x,
                                          const ConvShape& shape, int64_t batch) {
  const cudnn::ConvPlan plan = MakePlanFromShape(shape);
  const int64_t j_count = plan.j();
  const int64_t pq_count = plan.pq();
  std::vector<float> col(static_cast<size_t>(j_count * pq_count), 0.0f);
  for (int64_t j = 0; j < j_count; ++j) {
    for (int64_t index = 0; index < pq_count; ++index) {
      int64_t cc = 0, rr = 0, ss = 0, pp = 0, qq = 0, ih = 0, iw = 0;
      const bool valid =
          cudnn::Im2ColSourceIndex(plan, j, index, &cc, &rr, &ss, &pp, &qq, &ih, &iw);
      float value = 0.0f;
      if (valid) {
        value = x[static_cast<size_t>(cudnn::XFlatIndex(plan, batch, cc, ih, iw))];
      }
      col[static_cast<size_t>(cudnn::Im2ColFlatIndex(j, index, pq_count))] = value;
    }
  }
  return col;
}

// CPU 版「im2col + 朴素 GEMM」—— **用 cudnn_conv_plan.h 的纯函数**算下标，
// GEMM 的主序与 m/n/k 与 GPU 上那次**逐字一致**（行主序 A/B/C/D）。
inline std::vector<float> ReferenceIm2ColThenGemm(const std::vector<float>& x,
                                                   const std::vector<float>& w,
                                                   const std::vector<float>& y_old,
                                                   const ConvShape& shape) {
  const cudnn::ConvPlan plan = MakePlanFromShape(shape);
  const int64_t j_count = plan.j();
  const int64_t pq_count = plan.pq();
  const int64_t pq = shape.p * shape.q;

  std::vector<float> y(static_cast<size_t>(shape.n * shape.k * pq), 0.0f);
  for (int64_t batch = 0; batch < shape.n; ++batch) {
    // ── im2col ────────────────────────────────────────────────────────────
    std::vector<float> col(static_cast<size_t>(j_count * pq_count), 0.0f);
    for (int64_t j = 0; j < j_count; ++j) {
      for (int64_t index = 0; index < pq_count; ++index) {
        int64_t cc = 0, rr = 0, ss = 0, pp = 0, qq = 0, ih = 0, iw = 0;
        const bool valid = cudnn::Im2ColSourceIndex(plan, j, index, &cc, &rr, &ss, &pp, &qq,
                                                    &ih, &iw);
        float value = 0.0f;
        if (valid) {
          value = x[static_cast<size_t>(cudnn::XFlatIndex(plan, batch, cc, ih, iw))];
        }
        col[static_cast<size_t>(cudnn::Im2ColFlatIndex(j, index, pq_count))] = value;
      }
    }

    // ── 朴素 GEMM：m=K, n=P*Q, k=J；A/B/C/D 全部行主序 ───────────────────
    for (int64_t kk = 0; kk < shape.k; ++kk) {
      for (int64_t column = 0; column < pq_count; ++column) {
        float acc = 0.0f;
        for (int64_t p = 0; p < j_count; ++p) {
          acc += w[static_cast<size_t>(kk * j_count + p)] *
                 col[static_cast<size_t>(p * pq_count + column)];
        }
        const size_t index = static_cast<size_t>(batch * shape.k * pq + kk * pq + column);
        y[index] = shape.alpha * acc + shape.beta * y_old[index];
      }
    }
  }
  return y;
}

// ════════════════════════════════════════════════════════════════════════════
// SA-0138 · 3D 参考实现（conv3d 准入面；与 2D 参考同构、同纪律）
// ════════════════════════════════════════════════════════════════════════════
//
// 纪律与 2D 完全一致：
//   * 累加顺序 = (c, t, r, s) 字典序 = im2col 的 j 序 → 两条 CPU 路径
//     「直接卷积」与「im2col+GEMM」**逐位相同**（容差 0 可断言）；
//   * 越界贡献写成 `0.0f * w`（不是跳过）→ 运算次数与顺序一致；
//   * dilation 恒 1（准入门只收 dilation==1 —— 参考实现只覆盖受支持子集）。

// 3D 卷积的几何（不依赖 ConvPlan 的指针字段）。
struct ConvShape3D {
  int64_t n = 1, c = 2, d = 4, h = 5, wid = 5;  // X: [N][C][D][H][W]
  int64_t k = 3, t = 2, r = 3, s = 3;           // W: [K][C][T][R][S]
  int64_t pd = 0, p = 0, q = 0;                 // Y: [N][K][PD][PH][PW]
  int64_t sd = 1, sh = 1, sw = 1;               // 步长（深/高/宽）
  int64_t phd = 0, phh = 0, phw = 0;            // 前置填充（深/高/宽）
  float alpha = 1.0f, beta = 0.0f;
};

// 由 3D 几何造一份 ConvPlan（spatial_dims=3；只用几何字段）。
inline cudnn::ConvPlan MakePlan3DFromShape(const ConvShape3D& shape) {
  cudnn::ConvPlan plan;
  plan.spatial_dims = 3;
  plan.batch = shape.n;
  plan.c = shape.c;
  plan.d = shape.d;
  plan.h = shape.h;
  plan.w = shape.wid;
  plan.k = shape.k;
  plan.t = shape.t;
  plan.r = shape.r;
  plan.s = shape.s;
  plan.pd = shape.pd;
  plan.p = shape.p;
  plan.q = shape.q;
  plan.stride_d = shape.sd;
  plan.stride_h = shape.sh;
  plan.stride_w = shape.sw;
  plan.pad_d = shape.phd;
  plan.pad_h = shape.phh;
  plan.pad_w = shape.phw;
  plan.dilation_d = 1;
  plan.dilation_h = 1;
  plan.dilation_w = 1;
  plan.alpha = shape.alpha;
  plan.beta = shape.beta;
  return plan;
}

// 朴素**直接卷积 3D**（参考实现；完全按任务书 §二公式的 3D 推广写）。
//
// ⚠️ 越界位置的贡献写成 `0.0f * w`（与 2D 参考同一纪律）。
inline std::vector<float> ReferenceDirectConv3D(const std::vector<float>& x,
                                                  const std::vector<float>& w,
                                                  const std::vector<float>& y_old,
                                                  const ConvShape3D& shape) {
  const int64_t pq = shape.pd * shape.p * shape.q;
  std::vector<float> y(static_cast<size_t>(shape.n * shape.k * pq), 0.0f);
  for (int64_t batch = 0; batch < shape.n; ++batch) {
    for (int64_t kk = 0; kk < shape.k; ++kk) {
      for (int64_t pdd = 0; pdd < shape.pd; ++pdd) {
        for (int64_t pp = 0; pp < shape.p; ++pp) {
          for (int64_t qq = 0; qq < shape.q; ++qq) {
            float acc = 0.0f;
            for (int64_t cc = 0; cc < shape.c; ++cc) {
              for (int64_t tt = 0; tt < shape.t; ++tt) {
                for (int64_t rr = 0; rr < shape.r; ++rr) {
                  for (int64_t ss = 0; ss < shape.s; ++ss) {
                    const int64_t id = pdd * shape.sd + tt - shape.phd;
                    const int64_t ih = pp * shape.sh + rr - shape.phh;
                    const int64_t iw = qq * shape.sw + ss - shape.phw;
                    float value = 0.0f;
                    if (id >= 0 && id < shape.d && ih >= 0 && ih < shape.h &&
                        iw >= 0 && iw < shape.wid) {
                      value =
                          x[(((static_cast<size_t>(batch) * shape.c + cc) * shape.d + id) *
                                 shape.h +
                             ih) *
                                shape.wid +
                            iw];
                    }
                    acc += value *
                           w[((((static_cast<size_t>(kk) * shape.c + cc) * shape.t + tt) *
                                   shape.r +
                               rr) *
                                  shape.s +
                              ss)];
                  }
                }
              }
            }
            const size_t index = static_cast<size_t>(
                ((batch * shape.k + kk) * shape.pd + pdd) * shape.p * shape.q +
                pp * shape.q + qq);
            y[index] = shape.alpha * acc + shape.beta * y_old[index];
          }
        }
      }
    }
  }
  return y;
}

// CPU 版 3D im2col（**只**产出 col 矩阵）—— 用来单独比对 im2col_nd_kernel。
inline std::vector<float> ReferenceIm2Col3D(const std::vector<float>& x,
                                              const ConvShape3D& shape, int64_t batch) {
  const cudnn::ConvPlan plan = MakePlan3DFromShape(shape);
  const int64_t j_count = plan.j();
  const int64_t pq_count = plan.pq();
  std::vector<float> col(static_cast<size_t>(j_count * pq_count), 0.0f);
  for (int64_t j = 0; j < j_count; ++j) {
    for (int64_t index = 0; index < pq_count; ++index) {
      int64_t cc = 0, tt = 0, rr = 0, ss = 0, pdd = 0, pp = 0, qq = 0;
      int64_t id = 0, ih = 0, iw = 0;
      // 先拆 (c,t,r,s) 与 (pd,ph,pw)，再算源坐标（与内核同一套纯函数）。
      if (!cudnn::SplitIm2ColColumn3D(j, shape.t, shape.r, shape.s, &cc, &tt, &rr, &ss)) {
        continue;
      }
      if (!cudnn::SplitIm2ColRow3D(index, shape.pd, shape.p, shape.q, &pdd, &pp, &qq)) {
        continue;
      }
      const bool valid =
          cudnn::Im2ColSourceIndex3D(plan, cc, tt, rr, ss, pdd, pp, qq, &id, &ih, &iw);
      float value = 0.0f;
      if (valid) {
        value = x[static_cast<size_t>(cudnn::XFlatIndex3D(plan, batch, cc, id, ih, iw))];
      }
      col[static_cast<size_t>(cudnn::Im2ColFlatIndex(j, index, pq_count))] = value;
    }
  }
  return col;
}

// CPU 版「im2col + 朴素 GEMM」3D —— 用 cudnn_conv_plan.h 的 3D 纯函数算下标，
// GEMM 的主序与 m/n/k 与 GPU 上那次逐字一致（m=K, n=PD*PH*PW, k=J）。
inline std::vector<float> ReferenceIm2ColThenGemm3D(const std::vector<float>& x,
                                                      const std::vector<float>& w,
                                                      const std::vector<float>& y_old,
                                                      const ConvShape3D& shape) {
  const cudnn::ConvPlan plan = MakePlan3DFromShape(shape);
  const int64_t j_count = plan.j();
  const int64_t pq_count = plan.pq();
  const int64_t pq = shape.pd * shape.p * shape.q;

  std::vector<float> y(static_cast<size_t>(shape.n * shape.k * pq), 0.0f);
  for (int64_t batch = 0; batch < shape.n; ++batch) {
    const std::vector<float> col = ReferenceIm2Col3D(x, shape, batch);

    for (int64_t kk = 0; kk < shape.k; ++kk) {
      for (int64_t column = 0; column < pq_count; ++column) {
        float acc = 0.0f;
        for (int64_t p = 0; p < j_count; ++p) {
          acc += w[static_cast<size_t>(kk * j_count + p)] *
                 col[static_cast<size_t>(p * pq_count + column)];
        }
        const size_t index =
            static_cast<size_t>(batch * shape.k * pq + kk * pq + column);
        y[index] = shape.alpha * acc + shape.beta * y_old[index];
      }
    }
  }
  return y;
}

}  // namespace cudnn_test
}  // namespace opencuda

#endif  // OPENCUDA_TESTS_UNIT_CUDNN_CUDNN_CONV_REFERENCE_H_
