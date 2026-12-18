# src/foundation/compat/ — CUDA 兼容层（官方符号名 on ocrt）

> **族**：独立基座兼容层。**状态**：SA-0157 spike 首稿（内存面）。
> 理解文档：`docs/understanding/compat/mem.md`（设计/黑盒模型/差分记录/
> 开放问题/坑/来源 + 附录 A = SA-0158 建议）。

## 这是什么

兼容层 = 「对外 CUDA 兼容」的唯一所在（AGENTS.md v2 §1）：导出**官方
runtime 符号名**（`cudaMalloc` & co.），实现经 ocrt 服务层
（`src/foundation/ocrt/`）→ 驱动 `libcuda.so.1`。框架按官方名链接，
底下完全独立——不转发、不链官方用户态库。

```
框架 ──官方符号名──▶ compat/（本目录：语义特判 + 错误映射 + sticky + 句柄桥）
                        │  ocrt* 自有名
                        ▼
                     ocrt 服务层 ──dlopen──▶ libcuda.so.1 → GPU
```

## 文件

| 文件 | 内容 |
|------|------|
| `ocrt_compat.h` | 公开头：官方名/签名/枚举**转录**（逐条注明公开头行号；净室：不 include 官方头，构建也不给 CUDA include 路径） |
| `compat_mem.c` | 内存面实现：9 个官方符号（cudaMalloc/Free/Memcpy/MemcpyAsync/Memset/MemsetAsync/MemGetInfo/GetLastError/PeekAtLastError）on ocrt + 自动 init + 0 尺寸特判 + 按值错误映射表（名称分歧入表）+ per-thread sticky |
| `build_compat.sh` | 独立构建（产物出仓库 `$HOME/ocrt-compat-build/`）+ 红线五重自检 + `--run`（OQ 探针 + 对照探针，日志仓库外） |

## 构建 / 复跑（WSL Ubuntu-24.04）

```bash
# 构建 + 红线自检（产物出仓库）
bash src/foundation/compat/build_compat.sh

# 构建 + GPU 跑测（先 nvidia-smi 确认空闲；日志落 $HOME/ocrt-compat-build/logs/）
bash src/foundation/compat/build_compat.sh --run
```

环境变量：`OCRT_REPO`（仓库 WSL 路径，默认 `/mnt/d/workspace/github/OpenCuda`）、
`OCRT_COMPAT_BUILD`（产物目录）、`CUDA_HOME`（仅测试探针链官方 cudart 用，
TEST-ONLY 观察器；compat .so 本身构建零 CUDA 依赖）。

## 红线（任务书 §二，build_compat.sh 内置自检）

1. 净室 §2：官方名/签名/枚举 = 公开头转录 + 黑盒对照；不反编译/不提取官方二进制；
2. 绿地：零 `src/forward/`、零 `OPENCUDA_FORWARD_*` 引用；
3. compat 源码零 `dlopen/dlsym`（驱动接入唯一经 ocrt）；
4. .so 零 CUDA NEEDED（ldd + readelf 双核）；
5. 导出面 = 恰好官方内存面 9 符号（`-fvisibility=hidden` + 显式导出，ocrt 内部全隐藏）；
6. **不碰 PyTorch venv / 不替换官方库**（SA-0158 的事；本目录产物独立出仓库）。

## 已知边界（v1，详见 mem.md §4）

- 单线程契约（sticky 已 per-thread；ctx 绑定只在 init 线程——多线程落地
  = SA-0158，OQ-20）；
- 仅内存族 9 符号（流/事件/launch/设备/错误字符串/pinned 未导出）；
- Default 方向推断不覆盖 array/managed 指针（compat 无产出入口）；
- 无 soname/版本节点（dlopen 场景够用；drop-in 替换 = SA-0158 OQ-19）。
