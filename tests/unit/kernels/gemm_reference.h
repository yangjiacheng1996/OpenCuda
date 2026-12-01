// OpenCuda · 单元测试 · GEMM 的**参考实现**（主机侧）
//
// 任务：T-m2-gemm-fp32 · SA-0019
//
// ── 为什么这份参考实现是「抄」来的 ─────────────────────────────────────────
//
// 本文件里的 resolve_layout / stored_index / build_inputs / element
// **逐字对应** tests/differential/lib/probe_cublas.py 里的同名函数 ——
// 那就是**验收判据**（PM 明确要求：「我们的下标」与「验收用例的下标」
// 必须是同一套）。
//
// 抄的是**公开的测试代码**（不是官方实现），放进 tests/ 合规（§7.2）。
//
// ⚠️ 抄的时候**不要**「顺手优化」成看起来更自然的形式 ——
//    probe_cublas.py 里 row-major 是 `r * ld + c`、col-major 是 `c * ld + r`，
//    这跟很多人对「行主序」的直觉相反，写反了单元测试也会跟着错，
//    差分测试才会暴露出来 —— 那就晚了。

#ifndef OPENCUDA_TESTS_UNIT_KERNELS_GEMM_REFERENCE_H_
#define OPENCUDA_TESTS_UNIT_KERNELS_GEMM_REFERENCE_H_

#include <cublasLt.h>

#include <cmath>
#include <cstddef>
#include <vector>

namespace opencuda {
namespace kernel_test {

// ── 与 probe_cublas.py 的 resolve_layout() 对应 ────────────────────────────
struct ProbeLayout {
  int order = CUBLASLT_ORDER_ROW;
  int a_rows = 0;
  int a_cols = 0;
  int a_ld = 0;
  int b_rows = 0;
  int b_cols = 0;
  int b_ld = 0;
  int c_rows = 0;
  int c_cols = 0;
  int c_ld = 0;
  int d_rows = 0;
  int d_cols = 0;
  int d_ld = 0;
  bool ta = false;
  bool tb = false;
};

// 把逻辑 GEMM (m,n,k) + 主序 + 转置翻译成四张矩阵的**物理布局**。
//
// ⚠️ **layout 描述的是「存储矩阵」**，不是结果矩阵：
//   trans_a == N → A 存成 m×k；trans_a == T → A 存成 k×m；
//   trans_b == N → B 存成 k×n；trans_b == T → B 存成 n×k；
//   C / D 永远是 m×n。
inline ProbeLayout ResolveLayout(int m, int n, int k, bool row_major, bool ta,
                                 bool tb) {
  ProbeLayout lay;
  lay.order = row_major ? CUBLASLT_ORDER_ROW : CUBLASLT_ORDER_COL;
  lay.ta = ta;
  lay.tb = tb;

  const int a_rows = ta ? k : m;
  const int a_cols = ta ? m : k;
  const int b_rows = tb ? n : k;
  const int b_cols = tb ? k : n;

  // ROW major：ld = 列数；COL major：ld = 行数（都是**存储矩阵**的）。
  const auto ld_of = [lay](int rows, int cols) {
    return lay.order == CUBLASLT_ORDER_ROW ? cols : rows;
  };

  lay.a_rows = a_rows;
  lay.a_cols = a_cols;
  lay.a_ld = ld_of(a_rows, a_cols);
  lay.b_rows = b_rows;
  lay.b_cols = b_cols;
  lay.b_ld = ld_of(b_rows, b_cols);
  lay.c_rows = m;
  lay.c_cols = n;
  lay.c_ld = ld_of(m, n);
  lay.d_rows = m;
  lay.d_cols = n;
  lay.d_ld = ld_of(m, n);
  return lay;
}

// ── 与 probe_cublas.py 的 _stored_index() 对应 ─────────────────────────────
//
// (行, 列) → 线性下标。ROW → r * ld + c；COL → c * ld + r。
inline int StoredIndex(int order, int ld, int r, int c) {
  return order == CUBLASLT_ORDER_ROW ? r * ld + c : c * ld + r;
}

// ── 与 probe_cublas.py 的 _element() 对应 ───────────────────────────────────
//
// 确定性输入元素：取值是 k/8（|k| ≤ 125）→ 在 fp16/bf16 里也精确可表示。
inline float Element(int i) {
  return static_cast<float>(((i * 37) % 251 - 125)) / 8.0f;
}

// ── 与 probe_cublas.py 的 build_inputs() 对应 ──────────────────────────────
//
// 产出：A / B 的**存储矩阵**原始数据，以及逻辑 A(m×k) / B(k×n) 的视图。
inline void BuildInputs(const ProbeLayout& lay, int m, int n, int k,
                         std::vector<float>* a_raw, std::vector<float>* b_raw,
                         std::vector<float>* log_a, std::vector<float>* log_b) {
  log_a->resize(static_cast<size_t>(m) * k);
  log_b->resize(static_cast<size_t>(k) * n);
  for (size_t i = 0; i < log_a->size(); ++i) {
    (*log_a)[i] = Element(static_cast<int>(i));
  }
  for (size_t i = 0; i < log_b->size(); ++i) {
    (*log_b)[i] = Element(static_cast<int>(i));
  }

  a_raw->assign(static_cast<size_t>(lay.a_rows) * lay.a_cols, 0.0f);
  for (int r = 0; r < lay.a_rows; ++r) {
    for (int c = 0; c < lay.a_cols; ++c) {
      float value = 0.0f;
      if (lay.ta) {
        value = (*log_a)[static_cast<size_t>(c) * k + r];  // A_stored[p][i] = A[i][p]
      } else {
        value = (*log_a)[static_cast<size_t>(r) * k + c];  // A_stored[i][p] = A[i][p]
      }
      (*a_raw)[static_cast<size_t>(StoredIndex(lay.order, lay.a_ld, r, c))] = value;
    }
  }

  b_raw->assign(static_cast<size_t>(lay.b_rows) * lay.b_cols, 0.0f);
  for (int r = 0; r < lay.b_rows; ++r) {
    for (int c = 0; c < lay.b_cols; ++c) {
      float value = 0.0f;
      if (lay.tb) {
        value = (*log_b)[static_cast<size_t>(c) * n + r];  // B_stored[j][p] = B[p][j]
      } else {
        value = (*log_b)[static_cast<size_t>(r) * n + c];  // B_stored[p][j] = B[p][j]
      }
      (*b_raw)[static_cast<size_t>(StoredIndex(lay.order, lay.b_ld, r, c))] = value;
    }
  }
}

// ── 主机 CPU 参考 GEMM ────────────────────────────────────────────────────
//
// D = alpha * op(A) * op(B) + beta * C
//
// log_a / log_b 是**逻辑**矩阵（A 是 m×k、B 是 k×n，视图，与存储主序无关）。
// c_raw 是 C 的**存储矩阵**（nullptr 表示「不读 C」，对应 beta == 0）。
// out 是 D 的**存储矩阵**（按 lay.d_* 排布）。
inline void ReferenceGemm(const ProbeLayout& lay, int m, int n, int k,
                          const std::vector<float>& log_a,
                          const std::vector<float>& log_b, float alpha, float beta,
                          const std::vector<float>* c_raw,
                          std::vector<float>* out) {
  out->assign(static_cast<size_t>(lay.d_rows) * lay.d_cols, 0.0f);
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) {
      float sum = 0.0f;
      for (int p = 0; p < k; ++p) {
        sum += log_a[static_cast<size_t>(i) * k + p] *
               log_b[static_cast<size_t>(p) * n + j];
      }
      float value = alpha * sum;
      if (beta != 0.0f && c_raw != nullptr) {
        value += beta * (*c_raw)[static_cast<size_t>(StoredIndex(lay.order, lay.c_ld, i, j))];
      }
      (*out)[static_cast<size_t>(StoredIndex(lay.order, lay.d_ld, i, j))] = value;
    }
  }
}

}  // namespace kernel_test
}  // namespace opencuda

#endif  // OPENCUDA_TESTS_UNIT_KERNELS_GEMM_REFERENCE_H_
