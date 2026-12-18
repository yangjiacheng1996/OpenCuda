# docs/understanding/compat/func-attr-promote.md

> **族**：独立基座兼容层（compat）· func/attribute 门晋升 + OQ-33 哈希集。**状态**：SA-0162 首稿（2026-12-18）。
> 前置 = `llm-feasibility-probe.md`（SA-0161：缺口图谱 + flash 门取证 + 附录 A scope）+
> `compat-launch.md`（SA-0160：真启动引擎 + 物化句柄 token→注册节点→函数节点 + OQ-33）。
> 六段式（目标边界 / 黑盒模型 / 差分验证记录 / 开放问题 / 坑 / 来源），每条结论标来源。
> PM 策展；SA 经 PM 提交发现。**附录 = SA-0163（cublas phase）确认输入**。

---

## 1. 目标边界

**本单（SA-0162 / T-foundation-func-attr-promote）= 前置机械单（bounded）**，两部分
（SA-0161 附录 A「前置（机械）」）：

- **部分 1：func/attribute 门晋升（解 flash，OQ-A）**——SA-0159/0160 门控的
  func/attribute 族从能力门（801）晋升为真实现：
  `cudaFuncSetAttribute` / `cudaFuncGetAttributes` /
  `cudaOccupancyMaxActiveBlocksPerMultiprocessor{,WithFlags}`（4 符号）。
  方法 = 公开头转录（cuda_runtime_api.h / driver_types.h / cuda.h 行号注源）+
  ocrt 纯追加（驱动 cuFuncGetAttribute / cuFuncSetAttribute / cuOccupancy* 表项
  nm + cuda.h 双核）+ SA-0160 物化句柄复用（token→注册节点→函数节点）+
  对照探针（compat vs 官方逐轴，数据验证型）。
  `cudaKernelSetAttributeForDevice` **留门**（消费 cudaLibraryGetKernel 产的
  cudaKernel_t——library 族仍门控，torch flash 路径零触达；SA-0163+ 边界）。
- **部分 2：OQ-33 哈希集（launch 性能，SA-0163 前置）**——注册表每次 launch 的
  O(n) 线性扫描（torch n=23718，位置相关 +0~25.5µs）→ O(1) 哈希索引
  （compat_reg.c：token/hostFun 双链哈希，行为不变 first-match 平价论证在案）。

**验证靶**（任务书 §五）：① SA-0161 Stage 3 flash 路由 DIVERGENCE→IDENTICAL
（OQ-A 解）+ 六路由全过；② SA-0160 回归全绿（mem/ext/mt/x159/robust——行为不变）；
③ SA-0161 Stage 1/1b/2/4 仍 IDENTICAL；④ 计时复跑 fill/softmax launch 开销下降；
⑤ 门晋升各符号对照探针真跑通。

**不做**（bounded）：全 func/attribute 面（cudaKernelSetAttributeForDevice /
kernel 级属性 = library 族边界）；cublas/cudnn（SA-0163+）；ExC/Coop launch
（OQ-35）；graph/capture/mempool/IPC/peer 门（SA-0161+ 各单）；module/function
卸载生命周期（OQ-34）；v2 包装（OQ-31）。

**红线遵守**（任务书 §二）：净室 §2（官方符号名/签名/错误码语义 = 公开
cuda_runtime_api.h + driver_types.h + cuda.h + 黑盒对照——sa0162_funcattr_probe
官方侧实测矩阵；❌ 反编译/提取官方二进制/SASS 逆向）；绿地（零 forward/
OPENCUDA_FORWARD/官方用户态库实现；对照探针 = TEST-ONLY 例外）；不碰系统官方库
（/usr/local/cuda-13.0/lib64 仅 TEST-ONLY 探针只读链接——沿 SA-0157~0161 纪律；
官方对照实体 = venv wheel cudart，SA-0161 §5 坑 9）；不做 venv 文件级替换
（LD_PRELOAD 沿前单，venv 只读）；不实现 cublas/cudnn；不改现有核心（扩
compat/ = 门晋升点 + 哈希化；ocrt 仅纯追加；SA-0154~0161 既有逻辑未动——
x159 探针门表 4 条目移除 = SA-0159 iter-2 晋升先例的测试面镜像）；dlsym 只绑
显式版本化符号名（本单 4 个新驱动绑定全 nm + cuda.h 双核，全 base name——
无 _v2 导出，实核在案）；GPU 跑前 nvidia-smi 确认空闲；不自行 commit/push。

---

## 2. 黑盒模型

### 2.1 func/attribute 族官方行为矩阵（sa0162_funcattr_probe 官方侧实测，2026-12-18）

> 观测方法 = TEST-ONLY 探针跑官方（无 preload）：runtime API 轴（P0~P7）+
> 驱动级逐属性 dump（D 段，dlopen libcuda 直连——SA-0160 E2 先例）。
> 兼容侧实现 = 该矩阵的转录（观察行为，非复制实现——净室 §2）。

**结构体**：`sizeof(cudaFuncAttributes) = 144`（driver_types.h:1663-1780 转录，
16 字段 + reserved[16]）。

**cudaFuncGetAttributes 装配规则**（P0/P0b vs D 段交叉实证）：
- 每字段 == 驱动 cuFuncGetAttribute 对应属性查询值，映射：
  sharedSizeBytes←attr1 / constSizeBytes←attr2 / localSizeBytes←attr3 /
  maxThreadsPerBlock←attr0 / numRegs←attr4 / ptxVersion←attr5 /
  binaryVersion←attr6 / cacheModeCA←attr7 / maxDynamicSharedSizeBytes←attr8 /
  preferredShmemCarveout←attr9 / clusterDimMustBeSet←attr10 /
  requiredClusterWidth/Height/Depth←attr11/12/13 /
  nonPortableClusterSizeAllowed←attr14 /
  clusterSchedulingPolicyPreference←attr15
  （⚠ 结构体字段序与属性编号在 14/15 处**不对称**——结构体先列
  clusterSchedulingPolicyPreference 后列 nonPortableClusterSizeAllowed，
  枚举值相反；按值映射，不按位置）。
- **reserved[16]：官方不动调用方字节**（预填 0xAA 全存活——与
  cudaPointerAttributes.reserved 的 ASLR 覆写行为**不同**，不同字段不同行为，
  分别实测）。
- 注册 kernel 的全部 16 个驱动属性查询均 ret=0（D 段双 kernel 实核）；
  失败路径 = 未探边（官方内部失败行为不可观测——实现按「首个失败查询 →
  映射错误 + sticky + 部分填充」记录在案，不猜）。
- 实测值样例（fa_fill/fa_smem64，sm_89 fatbin）：maxThreadsPerBlock=1024 /
  numRegs=8|10 / ptxVersion=binaryVersion=89 / maxDynamicSharedSizeBytes=49152
  （48KB 默认）/ preferredShmemCarveout=-1 / 其余 0。

**cudaFuncSetAttribute**（P1/P2 实测）：
- attr 值**直通**：runtime cudaFuncAttribute 可设值 8..15 == 驱动
  CU_FUNC_ATTRIBUTE_* 8..15（driver_types.h:1787+ vs cuda.h 枚举双核）；
  驱动owns验证。
- flash 形状（P1，数据验证型）：SetAttribute(fa_smem64, 8, 65536) → ret 0
  （幂等：重复设同值仍 0）；GetAttributes 反射 65536；**per-function 隔离**
  （fa_fill 保持 49152）；<<<128,128,65536>>> launch → sync=0 lastError=0
  **data bad=0/16384**（>48KB 动态 smem 真跑真数据——属性真生效的证明）。
- 边矩阵（P2，ret + sticky 逐轴）：只读属性 attr0 → **1**+sticky1 /
  负值 (8,-1) → **1**+sticky1 / 超 opt-in (8,999999999) → **1**+sticky1 /
  carveout (9,100) → **0**+sticky0（且 GetAttributes 反射 100——hint 可见）/
  未知 attr999 → **1**+sticky1 / cluster (10,1) → **1**+sticky1。
- func 解析边（P3，官方不崩——marker 保护下实测）：func=NULL → **98**
  cudaErrorInvalidDeviceFunction+sticky / func=存在但未注册地址 → **400**
  cudaErrorInvalidResourceHandle+sticky（公开文档「does not exist → assumed
  cudaKernel_t used as is」的落地 = 驱动句柄拒绝）。

**occupancy ×2**（P5 + D 段交叉）：
- 值 == 驱动 cuOccupancy* 直答（fa_fill bs128 smem0 → 12 双侧同）；
- WithFlags flags 参数**两侧同宽**（unsigned int，cuda.h:21673）→ 直通；
- fa_smem64 抬升后 (bs128, smem65536) → **1**（64KB/块 → 1 块/SM——占用率
  随属性变化，属性→launch 语义链闭合）；
- blockSize=0 → **1**+sticky1 / 垃圾 flags 0xdeadbeef → **1** + nb 被写 1
  （驱动「先写后拒」行为——直通复现）。

**sticky 模型**：全部失败轴记录 per-thread sticky（官方标准失败模型）；成功
留净。实现 = SA-0158 模式（compat_ensure 先行 + compat_record）。

### 2.2 实现链（SA-0160 引擎复用——物化句柄）

```
func（host stub 地址 = 注册键，__cudaGetKernel/cudaLaunchKernel 同键）
  → compat160_reg_lookup_stub（注册表：record fatbin + device name + 节点键；
     SA-0162 哈希加速——§2.3）
  → compat160_materialize（SA-0160 引擎纯追加访问器：wrapper → 容器 →
     ocrtModuleLoadData → ocrtGetFunction；两级缓存不变；物化句柄 = 函数节点）
  → ocrt 直通（SA-0162 纯追加 4 服务）：
     cuFuncGetAttribute / cuFuncSetAttribute /
     cuOccupancyMaxActiveBlocksPerMultiprocessor{,WithFlags}
     （全 base name 绑定——nm -D + cuda.h 17190/17257/21626/21673 双核）
```

失败分类学（SA-0160 先例）：本族 = **受检入口**（torch C10_CUDA_CHECK 消费
返回值——flash 缺口正是受检 801 浮出为 AcceleratorError）→ 解析/物化失败 =
映射错误返回 + sticky，**非响墙**（墙专属于丢返回值的 stub 路径）。

### 2.3 OQ-33 哈希集（compat_reg.c）

- **现状（SA-0161 实证）**：每次 launch 走 compat160_reg_lookup_token/stub 的
  O(n) 链表扫描（n=23718，g_reg_mtx，无缓存）；位置相关（fill +25.5µs 尾部 /
  softmax +8.4µs 中部 / add ≈0 头部）。
- **修法**：两条**链式哈希索引**（token→节点 / hostFun→节点）叠在同一批节点上；
  记录链表仍是真相源（注册插入 / 注销摘除双向同步）；65536 桶/键（静态 BSS
  2×512KB；torch n=23718 → 平均链长 <0.4）；指针低位恒定（≥16B 对齐）→
  murmur2 风格乘法终算子打散。
- **行为平价论证**（first-match 不变）：记录与函数均**头插** → 旧扫描访问序 =
  全局插入序的精确逆序；桶链同带头插 → 同逆序。任意键的首个链命中 == 首个
  列表扫描命中（重复键假想情形下亦成立；注册键实践中唯一静态存储）。
- **线程模型不变**：全部哈希操作在同一 g_reg_mtx 下（SA-0160 模型：per-thread
  ctx + sticky TLS 共存——mt 探针 4/0 为回归证据）。
- **边界选择**：`__cudaGetKernel` **保留列表扫描**——每 launch 点仅一次（stub
  静态缓存 token），非 OQ-33 热路径；保持逐字节不变 = SA-0159 X4 轴零扰动。
  物化两级缓存（模块按 wrapper / 函数按节点）原样保持。
- **生命周期契约不变**（OQ-34）：注销 = 链表摘除 + 双链摘除 + free（节点地址
  可被后续 malloc 复用——摘除在前，复用安全）。

### 2.4 flash 缺口闭合模型（OQ-A）

SA-0161 §2.3 缺口链：flash-attn kernel 需 >48KB 动态 smem → torch launch 前
`cudaFuncSetAttribute(flash_kernel, MaxDynamicSharedMemorySize, N)` → compat
T3 门 801 → C10 检查返回值 → AcceleratorError（响亮非静默）。

晋升后：attr 8 直通 → 物化句柄（注册节点→驱动函数）→ cuFuncSetAttribute →
驱动验证/记录；随后 flash kernel launch 走 SA-0160 stub 链（__cudaLaunchKernel
→ token → 注册节点 → 物化 → ocrtLaunchKernel——**OQ-A 的另一半：flash launch
本身是否成功，Stage 3 复跑实证，不猜**）。结果见 §3。

---

## 3. 差分验证记录

**环境**（2026-12-18，与前八单同机）：WSL2 Ubuntu-24.04.5 · RTX 4070 Laptop
（sm_89，8188 MiB）· 驱动 617.14 · gcc 13.3.0 · nvcc 13.0.88 · PyTorch
2.14.1+cu130（venv 只读）。compat .so = `$HOME/ocrt-compat-build/libocrt_compat.so`
（build_compat162.sh 构建，md5 `01d2ccba931d60481b2357c9bc5df0f0`——
**两遍构建同 md5（确定性重建）**；TEST-ONLY C 探针 md5 与 SA-0160 记录恒
（mem `cc0bcbc…` / ext `38a9cf4…` / mt `a078ed5…`——源未动）；x159 探针
`67130b3…`（门表更新，设计性变化）；sa0162 nvcc 探针 md5 跨构建漂移
（nvcc 临时名入 .strtab——§5 坑 9，产物指纹以 .so 为准）。
**复跑**：`bash src/foundation/compat/build_compat162.sh --run`（全电池单命令；
日志 `$HOME/ocrt-compat-build/logs/<ts>/`）+ 快迭代
`bash src/foundation/tests/sa0162_fa_quickdiff.sh` + 计时统计
`bash src/foundation/tests/sa0162_timing_stats.sh` + 取证
`bash src/foundation/tests/sa0162_forensic_funcattr.sh`。
**电池日志**：`logs/20261218-171843/`（v1，exit 1 = 判绿检查脚本 bug，
§5 坑 8——产品全绿）+ `logs/20261218-172331/`（**v2 终态，exit 0 全绿**）。

| 套件 | 结果 | 覆盖 |
|------|------|------|
| 红线自检 | **PASS** | ①-③ 源级（无 forward/官方头/dl*，含新 compat_funcattr.c）④ 零 CUDA NEEDED ⑤ **导出面 = 恰好 106**（map 未动——晋升符号留在面内）+ soname + 版本节点 ⑥ ocrt 零 cudart 引用；0 warning |
| SA-0157/0158 回归三连 | **86 / 224 / 4 PASS，0 FAIL** | 内存/扩展/线程模型无破坏（哈希化 + 晋升零回归） |
| x159 探针（legacy801） | **140 PASS / 0 FAIL**（45 门） | SA-0159 门契约保留；**144→140 = 设计性变化**（4 晋升符号离开零参门表——SA-0159 iter-2 先例，§5 坑 6）；其余 45 门全 801 + sticky 净 |
| x159 探针（默认模式） | **LOUD-WALL 确认** | X7 首 launch 门响亮 abort（SA-0160 契约不变） |
| **sa0162 funcattr 差分**（本单主探针） | **IDENTICAL（官方 == compat，逐字节）** | D 驱动级 16 属性 dump ×2 kernel + P0/P0b 结构体全字段（reserved 0xAA 存活）+ P1 flash 形状（set 0/0 幂等 → get 65536 反射 → per-function 隔离 49152 → **<<<128,128,65536>>> launch sync=0 lastError=0 data bad=0/16384**）+ P2 边矩阵（只读属性/负值/超 opt-in/未知 attr/cluster attr → 1+sticky；carveout → 0+反射 100）+ P5 occupancy（12/12/12/1；bs0 → 1；垃圾 flags → 1+nb 写 1）+ P7 launch sanity + P3 垃圾 func → 400 / NULL → 98（sticky 逐轴） |
| SA-0159 E2E（内存路径） | **A2 ≡ B 逐字节一致** + A1 零官方 cudart 加载 | stage 1-9 无回归 |
| SA-0160 响墙数据验证 | **KERNELS-RUN 双侧** | x0=7.0/sum=28.0/arange_sum=36.0（OQ-28 契约不变） |
| SA-0160 stage-3 自有 kernel 差分 | **IDENTICAL** | extern "C" fill / C++ mangled scale / 动态 smem 全注册→stub→launch 链 |
| SA-0160 健壮性 | **ROBUST-OK 双侧，日志逐字节一致** | R1 50 轮缓存命中（alloc delta=0 无泄漏）/ R2 混合 kernel / R3 非默认流——**哈希化不破坏行为** |
| SA-0161 Stage 1 GEMM | **IDENTICAL** | mm/matmul/bmm/linear/addmm fp32/fp16/bf16 |
| SA-0161 Stage 1b LLM 形状 | **IDENTICAL** | matvec/FFN/prefill 全形状 |
| SA-0161 Stage 2 后端分流 | **IDENTICAL** | 逐元素/reduce/softmax/LN/激活/index/embedding |
| SA-0161 Stage 3 attention 六路由 | **6/6 IDENTICAL**（含 **flash**） | manual/default/math/flash/mem_efficient/cudnn 全过；**flash：SA-0161 DIVERGENCE（801 门）→ 本单 IDENTICAL，rc=0 双侧，`VERDICT: ATTENTION-flash OK max_err=9.77e-04` == SA-0161 官方记录值（OQ-A 解）** |
| flash gate trace | **ZERO gate hits** | OCRT_COMPAT_GATE_TRACE=1 下 flash 路径零门命中（SA-0161 的唯一门命中消失——晋升在真实路径确认；日志仅 init 期 ENTRYPOINT 查询 + VERDICT） |
| SA-0161 Stage 4 端到端 | **IDENTICAL**（E5 溯源行设计性差异外） | transformer 块 / prefill / 贪心解码 / 库溯源 |
| **计时（OQ-33）** | **fill +25.5µs → 噪声级；softmax +8.4µs → 噪声级** | 详见下表 |

**OQ-33 计时前后对比**（sa0161_timing2.py N=3000，compat−official µs/iter；
「前」= SA-0161 单遍记录，「后」= 本单 5 对：电池 2 遍 + 统计脚本 3 遍，
`sa0162_timing_stats.sh`）：

| 段 | 前（SA-0161） | 后（本单 5 对范围） | 判读 |
|----|---------------|---------------------|------|
| P1 fill（节点在链表尾部） | **+25.5** | **-1.9 ~ +2.8** | 位置相关扫描开销消失（塌进噪声；均值 ≈ -0.8） |
| P4 softmax（中部） | **+8.4** | **-1.7 ~ +1.9** | 同上（均值 ≈ +0.3） |
| P2/P3 add（头部） | ≈0 | -0.9 ~ +3.7 | 不变（头部本就 ≈0） |
| P0 empty（无 kernel） | ≈0 | -0.3 ~ 0.0 | 分配器不变 |
| P5 mm（cublas 绕过 compat） | ≈0 | -0.5 ~ +4.1（n=300 噪声） | 不变（结构事实：不在 compat 路径） |

注：计时为信息轴（非 diff 门）；「前」为单遍记录、5 对后值范围 ±2-3µs
噪声——**+25.5/+8.4 → ≤±2 的塌缩远超噪声量级**，OQ-33「显著下降」成立。

**迭代史**（爱迪生记录，失败也是数据）：
- 探针 v1 编译两错（C++ 函数指针 typedef 多 `*` / int→enum 隐式转换不存）——
  官方侧先冒烟纪律（坑 4）当场暴露，修复后官方矩阵一次采全（P0~P7 + D 段）。
- **电池 v1 唯一红线 = 检查脚本自身 bug（非产品）**：gate-trace 判绿逻辑
  `grep -cE 'GATE' | grep -q '^0$'` 在 `set -euo pipefail` 下被 pipefail ×
  grep -c 的 exit-1-on-no-match 反转 → 零命中日志被误报「gate hit(s)
  remain」（电池 exit 1）。实测日志零 GATE 行（ENTRYPOINT 查询 + flash
  VERDICT OK——坑 3 的 gate trace 取证反转为晋升证明）。修复 = `grep -q`
  直判（无管道）+ 电池 v2 复跑全绿。**教训：检查脚本也是被测物——判绿
  逻辑的失败模式（假红/假绿）要与产品失败模式分开归因；假红同样要修到
  根，不能手拍变绿。**
- **探针二进制 md5 跨构建漂移（非产品）**：产品 .so 确定性重建 md5 恒
  （01d2ccba… ×2）；sa0162 探针二进制 md5 每次构建不同——定位 = nvcc 临时
  文件名 `tmpxft_<pid-hex>_*.cudafe1.cpp` 入 .strtab（pid 衍生，
  sa0162_probe_determinism.sh + sa0162_strtab_diff.sh 实证；fatbin blob
  本身确定性）。TEST-ONLY 产物属性，记录在案；产物指纹以 .so md5 为准。

---

## 4. 开放问题

- **OQ-A（已解，本单）**：flash 属性门晋升后 launch 是否成功？→ **是**：
  Stage 3 flash 路由 compat ≡ 官方逐字节一致（rc=0 双侧 +
  `VERDICT: ATTENTION-flash OK max_err=9.77e-04` == SA-0161 官方记录值；
  §3 表）。flash kernel 走 stub 路径（__cudaLaunchKernel——SA-0160 引擎已
  覆盖），未触 ExC（OQ-35 边界未进）。六路由全 IDENTICAL——SA-0161 的
  「唯一功能缺口」闭合。
- **OQ-33（已解，本单）**：注册表 O(n)→O(1) 哈希集落地，行为不变（回归全绿
  为证）；计时前后对比 §3。余面：物化两级缓存仍为链表（函数节点数 = 实际
  launch 的 kernel 数，远小于注册总数——非热路径，未哈希化，记录在案）。
- **OQ-36（新）**：cudaFuncGetAttributes 的 16 属性装配在「注册 kernel 但某
  属性查询失败」情形的官方行为不可观测（本 host 全部成功）——实现按首失败
  映射返回；若未来 host/驱动出现失败属性，须补黑盒观测。
- **OQ-37（新）**：cudaKernelSetAttributeForDevice 留门（library 族边界）——
  torch 路径零触达（SA-0161 gate trace 实证）；SA-0163+ 若晋升 library 族
  （cudaLibraryGetKernel），此符号随之评估（驱动 cuKernelSetAttribute 存在性
  需 nm 实核——本单未核，bounded 未追）。
- **OQ-31/32/34/35（沿 SA-0160/0161，不变）**：v2 包装 / symbol-global 族 /
  module 生命周期 / ExC-Coop——本单未触（Stage 4 零门命中沿 SA-0161）。
- **OQ-17/15/16/23/1/6/25/26/27/29/30（沿前单，不变）**。

---

## 5. 坑（最贵的知识）

1. **官方对「不存在」与「NULL」的 func 参数给不同错误码**（400 vs 98——P3
   实测）：公开文档只列 InvalidDeviceFunction/InvalidValue，未提 400；
   **边矩阵必须实测，文档不是行为的充分来源**（「does not exist → assumed
   cudaKernel_t」的落点是驱动句柄拒绝 = 400）。兼容实现逐码镜像。
2. **结构体字段序 ≠ 枚举值序**（cudaFuncAttributes 的 14/15 两字段与
   cudaFuncAttribute 枚举值 14/15 交叉不对称）：按**值**映射装配，按位置
   写会静默错位（本单探针 P0 全字段 dump 抓到映射正确性）。
3. **reserved 字段行为逐字段实测，不推广**：cudaPointerAttributes.reserved
   = 官方 ASLR 覆写（SA-0159），cudaFuncAttributes.reserved = 官方不动
   （SA-0162，0xAA 存活）——同族名字段、不同行为；「前单结论」不能跨字段
   搬运。
4. **属性生效的证明必须是数据型**（坑 7 沿用）：SetAttribute 返回 0 不等于
   生效——P1 用 >48KB launch + 全量数据断言（bad=0/16384）闭合「属性→
   launch→数据」链。只查返回码的探针会给「门开了但路断了」留盲区
   （OQ-A 的正确打开方式）。
5. **哈希化平价要论证，不要只测**：first-match 语义不变 = 插入序论证（头插
   链表扫描序 == 头插桶链序）+ 回归全绿双证；只测不论证 = 重复键/注销复用
   等边情形无保障（论证在 compat_reg.c 头部，可复核）。
6. **晋升改变门契约 → 测试面必须同步**（SA-0159 iter-2 先例）：x159 探针
   X7 门表移除 4 条目（零参调用无法安全触达受检实现）；PASS 计数 144→140
   是**设计性变化**（非回归）——申报时显式标注，防 PM 复跑误读。
7. **PowerShell 吃 `$`/管道（坑④家族 ×2 复发）**：Select-String 的 `$_` 被
   吃、wsl bash -lc 内联 grep 的 `|` 被吃 → 一律脚本文件化（sa0162_inspect_logs.sh）。
8. **判绿逻辑也是被测物——假红要与产品失败分开归因**：电池 v1 的 gate-trace
   检查 `grep -c | grep -q` 在 pipefail 下把「零命中」反转成「有命中」
   （grep -c 无匹配 exit 1 × pipefail → if 条件假）——产品全绿但电池 exit 1。
   实测日志零 GATE 行才还原真相。**修复判绿逻辑到根 + 复跑，不能手拍变绿；
   申报时区分「产品失败」与「检查失败」。**
9. **nvcc 产物 md5 跨构建漂移（产品指纹以 .so 为准）**：sa0162 探针二进制
   每次构建 md5 不同——nvcc 临时文件名 `tmpxft_<pid-hex>_*.cudafe1.cpp` 入
   .strtab（pid 衍生；fatbin blob / gcc .so 均确定性，实证在案）。记录 md5
   时注明产物类型，防「重建不同 = 篡改」误读。

---

## 6. 来源

| 结论 | 来源 |
|------|------|
| 官方行为矩阵（§2.1 全轴） | `sa0162_funcattr_probe.cu` 官方侧实测（`sa0162_probe_official.sh` / build_compat162.sh --run funcattr 段；日志 `$HOME/sa0162-work/funcattr_official.log` + 电池 `funcattr_official.log`） |
| 驱动导出实核（cuFuncGetAttribute/cuFuncSetAttribute/cuOccupancy*×2 全 base name，无 _v2） | `sa0162_forensic_funcattr.sh` F1（nm -D /usr/lib/wsl/lib/libcuda.so.1 只读）+ F3/F4（cuda.h:17190/17257/21626/21673 声明） |
| runtime 声明/枚举/结构体 | 公开头 cuda_runtime_api.h:3971/4030/4276/4352 + driver_types.h:1663-1800（cudaFuncAttributes + cudaFuncAttribute 8..15）+ cuda.h CUfunction_attribute 枚举 |
| 属性→launch→数据链闭合（OQ-A） | sa0162 探针 P1（>48KB launch + data bad=0/16384，双侧）+ SA-0161 Stage 3 flash 复跑（IDENTICAL，max_err=9.77e-04 ≡ 官方；电池 v2 日志 `s3_attn_flash_*.log` + `s3_flash_gatetrace.log` 零门命中） |
| OQ-33 前后计时 | SA-0161 记录（llm-feasibility-probe.md §2.4：fill +25.5µs / softmax +8.4µs）+ 本单 `sa0161_timing2.py` 复跑（§3 表） |
| 回归全绿（行为不变） | build_compat162.sh --run 电池（§3 表；mem/ext/mt/x159/robust/E2E/stage3 全段） |
| 哈希平价论证 | compat_reg.c 头部注释（插入序论证）+ mt 探针 4/0 + robust R1-R3 |

> 净室声明：以上全部来自**公开头文件声明与文档注释**（cuda_runtime_api.h /
> driver_types.h / cuda.h）、**黑盒实测**（官方 runtime 公开 API 行为矩阵 +
> 驱动公开 API 直连观测 TEST-ONLY + 数据验证）、**nm/readelf 只读观测**
> （WSL 驱动 + 本基座产物）。未反编译、未提取官方二进制、未读官方实现、
> 未读转发层代码。compat 构建不给 CUDA include 路径；PyTorch venv 仅只读；
> 系统官方库目录未触碰（TEST-ONLY 探针只读链接沿前单纪律）；LD_PRELOAD 零
> venv 替换；ocrt 仅纯追加（4 驱动绑定 nm+cuda.h 双核）。

---

## 附录：SA-0163（cublas Phase 1）确认输入

> 任务书 §一交付要求：物化句柄 + O(1) launch 已就绪的实证确认。逐条：

1. **物化句柄链已就绪且已被第二个消费方验证**：SA-0160 引擎
   （wrapper→容器→ocrtModuleLoadData→ocrtGetFunction→ocrtLaunchKernel）
   本单经 `compat160_materialize` 访问器服务 func/attr 族（4 符号真跑，
   探针 P1/P5 实证）——cublas kernel 资产（climb T：src/kernels/gemm_*.cu
   132 文件，SA-0161 §2.5 结构事实）的重编 sm_89 → 注册/加载 → 物化 →
   launch 链**无新机制需求**（同一访问器可直接复用）。
2. **O(1) launch 已就绪（OQ-33 解）**：注册表哈希集落地（token/hostFun
   双链，行为不变论证 + 回归全绿 + 计时 5 对证据：fill +25.5µs→噪声）——
   cublas 大量 launch（Phase 1 目标面）无注册表扫描开销顾虑。
3. **>48KB smem kernel 的属性门已开**：cudaFuncSetAttribute 晋升（驱动
   直通 + 物化句柄），flash 形状数据型实证（attr 8 → 64KB launch → 数据
   正确）——GEMM/attention kernel 若需大动态 smem，属性路径就绪。
4. **occupancy 已就绪**：cudaOccupancyMaxActiveBlocksPerMultiprocessor
   {,WithFlags} 晋升（值 == 驱动直答，P5/D 交叉实证）——launch config
   选择可用；⚠ 协作启动本身仍 OQ-35（ExC/Coop 响亮拒绝边界，未晋升）。
5. **驱动面事实（复确认）**：cuFuncGetAttribute/cuFuncSetAttribute/
   cuOccupancy*×2 全 base name 导出（nm + cuda.h 双核，F1/F3/F4）；
   驱动无 GEMM 原语（0/728，SA-0161 F4）→ 独立 GEMM = 自有 kernel +
   cuLaunchKernel（无捷径，SA-0161 A.2 结论不变）。
6. **差分范式模板已固化**：build_compat162.sh --run = 单命令全电池
   （红线自检 + C 探针差分 + torch 回归三连 + E2E + 响墙 + stage3 +
   robust + SA-0161 五 stage + gate trace + 计时统计）——SA-0163 的
   cublas 差分电池可直接扩展此模板（同输入/shape/dtype 双侧对比范式，
   SA-0161 A.2.5）。
7. **边界（SA-0163 须面对，本单未解）**：
   - cudaKernelSetAttributeForDevice / library 族（cudaLibraryLoadData/
     GetKernel/Unload）仍门控——若 cublasLt 路径触达（wheel 直连驱动则
     不触，SA-0161 §2.1 结构事实），须先晋升 library 族（OQ-37）；
   - ExC/Coop launch 仍响亮拒绝（OQ-35）——协作 GEMM kernel 不可 launch；
   - v2 包装仍拒（OQ-31，torch 仅 nvshmem 1 个）；
   - climb host 包装（src/libcudart/cublas/ 72 文件）= 重接线而非直接
     复用（旧架构假设 → ocrt；OQ-B 准入面待 PM 核实——SA-0161 遗留）。
8. **本单留给 SA-0163 的可复用资产**：compat160_materialize 访问器 /
   sa0162 探针范式（数据型属性验证）/ sa0162_timing_stats.sh（性能回归
   门候选）/ build_compat162.sh 电池模板。
