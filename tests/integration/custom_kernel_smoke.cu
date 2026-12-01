// OpenCuda · M1 验收：自定义 kernel + 最小 Tensor 程序冒烟测试
//
// 为什么需要这个文件（AGENTS.md §4.1 M1 验收标准：「自定义 kernel 与最小 Tensor 程序跑通」）：
//
//   PyTorch 端到端（ResNet-50 逐位一致）证明的是「**框架的**自定义 kernel 跑通」。
//   但框架只用了 cudart 的一部分 API。要证明「我们的 libcudart.so.13 是一个
//   **真的能被 CUDA 程序使用**的运行时」，必须**自己写一个 kernel**、自己编译、
//   自己链接我们的产物、跑出正确结果。
//
//   这一点还有个历史原因：实测发现 **CUDA 13.0 的 nvcc 默认静态链接 cudart**
//   （§11.4）→ 那种二进制既不会被替换的 .so 影响，也拦不住 LD_PRELOAD。
//   所以本测试**必须用 `-cudart shared` 编译** —— 否则测的是一个根本没走我们
//   产物的二进制，结论会是假的。
//
// 覆盖的 cudart API（刻意挑「最小但完整」的一条链）：
//   cudaMalloc / cudaFree / cudaMemcpy / cudaMemset / cudaDeviceSynchronize
//   cudaGetDeviceCount / cudaGetDevice / cudaGetLastError
//   __cudaLaunchKernel（**由 <<<>>> 隐式展开** → 验证内核入口被转发）
//
// 输出格式固定（便于与官方侧逐位比对）：
//   每一行 "sum=<值> expect=<值>"，最后一行 "RESULT=<sha256 或 OK/FAIL>"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_runtime_api.h>

// ── 自定义 kernel ────────────────────────────────────────────────────────────
// 故意用**非平凡**的计算（浮点乘 + 归约），这样结果不只是「拷贝对了」，
// 而是「算对了」—— 若转发层把参数传错，这里会立刻暴露。
__global__ void ScaleKernel(const float* in, float* out, int n, float k) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    out[i] = in[i] * k;
  }
}

__global__ void SumKernel(const float* in, float* out, int n) {
  extern __shared__ float sdata[];
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float v = (i < n) ? in[i] : 0.0f;
  sdata[threadIdx.x] = v;
  __syncthreads();
  for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) sdata[threadIdx.x] += sdata[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) out[blockIdx.x] = sdata[0];
}

#define CHECK(expr)                                                            \
  do {                                                                         \
    cudaError_t _rc = (expr);                                                  \
    if (_rc != cudaSuccess) {                                                  \
      fprintf(stderr, "FAIL %s:%d %s -> %s\n", __FILE__, __LINE__, #expr,      \
              cudaGetErrorString(_rc));                                         \
      return 2;                                                                \
    }                                                                          \
  } while (0)

int main() {
  const int kN = 4096;
  const int kBlock = 256;
  const int kBlocks = kN / kBlock;
  const float kScale = 3.5f;

  // ── 1. 设备信息 ───────────────────────────────────────────────────────────
  int count = 0;
  CHECK(cudaGetDeviceCount(&count));
  printf("device_count=%d\n", count);
  if (count <= 0) {
    fprintf(stderr, "FAIL 没有可见设备\n");
    return 2;
  }
  int dev = -1;
  CHECK(cudaGetDevice(&dev));
  printf("device=%d\n", dev);

  // ── 2. 分配 + 填充 ────────────────────────────────────────────────────────
  float* d_in = nullptr;
  float* d_out = nullptr;
  float* d_part = nullptr;
  CHECK(cudaMalloc(reinterpret_cast<void**>(&d_in), kN * sizeof(float)));
  CHECK(cudaMalloc(reinterpret_cast<void**>(&d_out), kN * sizeof(float)));
  CHECK(cudaMalloc(reinterpret_cast<void**>(&d_part), kBlocks * sizeof(float)));

  std::vector<float> h_in(kN);
  for (int i = 0; i < kN; ++i) {
    // 不用 rand()（跨版本不稳定）→ 用确定性算式
    h_in[i] = static_cast<float>((i * 37) % 101) * 0.25f;
  }
  CHECK(cudaMemcpy(d_in, h_in.data(), kN * sizeof(float), cudaMemcpyHostToDevice));
  CHECK(cudaMemset(d_out, 0, kN * sizeof(float)));

  // ── 3. 启动自定义 kernel（<<<>>> → 隐式展开成 __cudaLaunchKernel）────────
  ScaleKernel<<<kBlocks, kBlock>>>(d_in, d_out, kN, kScale);
  cudaError_t launch_rc = cudaGetLastError();
  if (launch_rc != cudaSuccess) {
    fprintf(stderr, "FAIL kernel 启动失败: %s\n", cudaGetErrorString(launch_rc));
    return 2;
  }
  CHECK(cudaDeviceSynchronize());

  std::vector<float> h_out(kN);
  CHECK(cudaMemcpy(h_out.data(), d_out, kN * sizeof(float), cudaMemcpyDeviceToHost));

  // 逐位校验 scale 的结果
  int mismatch = 0;
  for (int i = 0; i < kN; ++i) {
    float expect = h_in[i] * kScale;
    if (h_out[i] != expect) {
      if (mismatch < 3) {
        fprintf(stderr, "FAIL i=%d got=%.9g expect=%.9g\n", i, h_out[i], expect);
      }
      ++mismatch;
    }
  }
  if (mismatch != 0) {
    fprintf(stderr, "FAIL scale 有 %d 个元素不符\n", mismatch);
    return 2;
  }
  printf("scale_ok=1\n");

  // ── 4. 第二个 kernel：共享内存归约 ────────────────────────────────────────
  SumKernel<<<kBlocks, kBlock, kBlock * sizeof(float)>>>(d_in, d_part, kN);
  launch_rc = cudaGetLastError();
  if (launch_rc != cudaSuccess) {
    fprintf(stderr, "FAIL 归约 kernel 启动失败: %s\n", cudaGetErrorString(launch_rc));
    return 2;
  }
  CHECK(cudaDeviceSynchronize());

  std::vector<float> h_part(kBlocks);
  CHECK(cudaMemcpy(h_part.data(), d_part, kBlocks * sizeof(float), cudaMemcpyDeviceToHost));

  double total = 0.0;
  for (int i = 0; i < kBlocks; ++i) total += h_part[i];
  double expect_total = 0.0;
  for (int i = 0; i < kN; ++i) expect_total += h_in[i];
  printf("sum=%.6f expect=%.6f\n", total, expect_total);
  // 浮点归约的累加顺序可能不同 → 用相对容差
  if (expect_total != 0.0) {
    double rel = (total - expect_total) / expect_total;
    if (rel > 1e-6 || rel < -1e-6) {
      fprintf(stderr, "FAIL 归约结果相对误差 %g 超容差\n", rel);
      return 2;
    }
  }

  // ── 5. 释放 ──────────────────────────────────────────────────────────────
  CHECK(cudaFree(d_in));
  CHECK(cudaFree(d_out));
  CHECK(cudaFree(d_part));

  printf("RESULT=OK\n");
  return 0;
}
