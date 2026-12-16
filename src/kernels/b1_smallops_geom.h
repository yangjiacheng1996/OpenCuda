// OpenCuda · 自写内核 · cuDNN 批 B1 小算子 —— 几何参数 POD（SA-0139）
//
// 为什么需要这个头：reducetensor / addtensor 的内核需要张量维度/步长数组
// （rank ≤ 5）。cuLaunchKernel 的 kernelParams 按「参数值」拷贝 —— 指针参数
// 会指向 host 栈（设备不可达）。解法：**POD 结构体按值传参**（驱动把
// sizeof(struct) 字节拷进内核参数空间）。本头被内核 .cu（nvcc）与启动器
// .cc（g++）共同 include —— POD 布局在两侧必须一致（同系统头 → 一致）。
//
// ⚠️ 改这里 = 改内核 ABI：两侧必须同步重编（CMake GLOB 自动做）。

#ifndef OPENCUDA_KERNELS_B1_SMALLOPS_GEOM_H_
#define OPENCUDA_KERNELS_B1_SMALLOPS_GEOM_H_

namespace opencuda {
namespace kernels {
namespace b1 {

// reducetensor 几何：aDesc/cDesc 维度与步长 + 归约维清单。
// 轴规则（准入面已核对）：同 rank；逐维 c==1→归约、c==a→保留；至少一维归约。
struct B1ReduceGeom {
  int rank;              // 1..5（准入面钉死 3..5）
  int a_dims[5];         // 输入维（连续）
  int a_strides[5];      // 输入步长（连续布局乘积）
  int c_dims[5];         // 输出维（== a_dims 或 1）
  int num_reduced;       // 归约维个数（≥1）
  int reduced_dims[5];   // 归约维下标（升序）
  long long recount;     // 归约维元素总数 = Π a_dims[reduced]
};

// addtensor 几何：A 广播到 C（同 rank；逐维 a==1 或 a==c）。
struct B1AddGeom {
  int rank;              // 准入面钉死 4..5
  int a_dims[5];
  int a_strides[5];      // A 连续步长
  int c_dims[5];         // C 连续步长 = 乘积后缀（内核内算，这里只传维）
};

}  // namespace b1
}  // namespace kernels
}  // namespace opencuda

#endif  // OPENCUDA_KERNELS_B1_SMALLOPS_GEOM_H_
