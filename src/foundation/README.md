# src/foundation — OpenCuda 独立基座（绿地）

> **SA-0154 / T-foundation-rt-mem spike**：独立基座第一单。验证核心前提——
> 能否纯靠 NVIDIA **驱动 API**（`libcuda.so.1`，公开接口，dlopen/dlsym 接入）
> 独立提供 runtime 内存服务，不碰官方用户态库、不转发。
> **SA-0155 / T-foundation-rt-stream**：第二单 streams/events（WORKS）。
> **SA-0156 / T-foundation-rt-launch**：第三单 module/launch（WORKS）——
> 自有最小 kernel（nvcc 编译 CUBIN/PTX）经 ocrtModule*/ocrtLaunchKernel 在
> ocrt 流上跑通 + 官方双通道差分 0 mismatch（跨 API launch 逐位相等）。

## 红线遵守（AGENTS.md §2 / §9 决议 3）

- ❌ 不引用/不复用 `src/forward/`，无 `OPENCUDA_FORWARD_*`；
- ❌ 不链接官方用户态库（libcudart/cublas/cudnn）——`ocrt/` 目录零引用
  （`build_and_run.sh` 内置 grep 红线自检）；
- ❌ 不反编译/不提取官方二进制；只用公开驱动 API 规格（公开 `cuda.h` 文档语义）；
- ✅ 唯一 NVIDIA 依赖 = 驱动 `libcuda.so.1`（运行时 dlopen，公开正道）；
- ✅ 不进主构建（独立编译，产物在 WSL `$HOME/ocrt-spike-build`）。

## 目录

```
ocrt/
  ocrt_driver.h/.c   驱动 API 最小函数表 + dlopen/dlsym 加载器（唯一碰 dl 的层）
  ocrt.h/.c          ocrt 服务（自有 API 名）：内存（SA-0154）+ streams/events/
                     流序异步内存（SA-0155）+ module/launch/streamWaitEvent
                     （SA-0156：ocrtModule*/ocrtGetFunction/ocrtLaunchKernel）
tests/
  kernels/
    ocrt_ml_kernels.cu  SA-0156 自有最小 kernel 源（净室；nvcc 现场编译成
                        CUBIN/PTX，镜像出仓库到 $HOME/ocrt-spike-build）
  ocrt_selftest.c    GPU 真跑证明：分配→H2D 图案→D2H→校验→释放（+边界/生命周期）
  ocrt_se_selftest.c SA-0155：流序 async 往返 + 流内序 + event record/sync/elapsed
  ocrt_ml_selftest.c SA-0156：module 三形态加载 + launch→D2H 校验 +
                     streamWaitEvent 跨流序 + 生命周期（argv: cubin [ptx]）
  ocrt_diff_probe.c  差分探针（⚠ 测试专用观察器，唯一允许链 cudart 处）
  ocrt_se_diff_probe.c SA-0155 差分探针（同上，streams/events 轴）
  ocrt_ml_diff_probe.cu SA-0156 差分探针（nvcc 编译：官方 cudaLaunchKernel
                        参考 kernel + dlopen libcuda 观察官方 driver 直连）
  build_and_run.sh   独立构建（+可选 --run），产物出仓库
```

## 构建与运行（WSL Ubuntu）

```bash
bash src/foundation/tests/build_and_run.sh          # 只构建
bash src/foundation/tests/build_and_run.sh --run    # 构建 + GPU 跑（先 nvidia-smi 确认空闲）
```

## 核心设计一句话

官方 runtime API 行为上 = 「当前上下文内的设备内存管理器」；驱动 API 暴露的
正是这些机制（`cuMemAlloc_v2` 等）但上下文管理是显式的。独立实现 =
dlopen 驱动 → `cuInit` + retain **primary context**（官方 runtime 用的同一个
上下文对象，差分探针 §6 验证了跨 API 指针互通）→ 在其上暴露 ocrt* 名字。

详细黑盒模型 / 差分记录 / 设计草图 / 可行性判定：
**`docs/understanding/runtime/foundation.md`**。
