# 报告 · SA-0162 · `T-foundation-func-attr-promote`（独立基座第九单 · func/attribute 门晋升 + OQ-33 哈希集）

> **日期**：2026-12-18 · **分支**：`13_0`（开工 `git branch --show-current` 实证）
> **执行**：SA-0162（实现 Sub Agent）· **治理**：不自行 commit/push——工作树 + 实验 +
> 报告，PM 独立复跑核验后落盘。
> **理解文档**：`docs/understanding/compat/func-attr-promote.md`（六段式 + SA-0163
> 确认输入附录）——本报告 = 验证矩阵 + md5 + 复跑命令 + 坑索引 + PM 注记。

---

## 0. 结论速览（验收对照）

| 验收项（任务书 §五） | 结果 |
|----------------------|------|
| **flash 解（OQ-A）**：Stage 3 flash DIVERGENCE→IDENTICAL ≡ 官方，六路由全过 | ✅ **6/6 IDENTICAL**；flash `VERDICT: ATTENTION-flash OK max_err=9.77e-04` == SA-0161 官方记录值；flash gate trace **零门命中** |
| **OQ-33 哈希化**：fill/softmax launch 开销显著下降 | ✅ fill **+25.5µs → [-1.9,+2.8]µs（噪声级）**；softmax **+8.4µs → [-1.7,+1.9]µs**（5 对计时，远超噪声量级的塌缩） |
| SA-0160 回归全绿 | ✅ mem **86/0** + ext **224/0** + mt **4/0** + robust **ROBUST-OK**（双侧日志逐字节一致）+ E2E **IDENTICAL** + stage3 **IDENTICAL** + x159 legacy801 **140/0**（⚠ 144→140 = 设计性变化，见 §5 注记 1）+ x159 默认模式 LOUD-WALL 确认 |
| SA-0161 Stage 1/1b/2/4 仍 IDENTICAL | ✅ 全 IDENTICAL（s4 含 E5 溯源行设计性过滤） |
| 门晋升各符号对照探针真跑通 | ✅ sa0162_funcattr_probe 官方 vs compat **逐字节 IDENTICAL**（D/P0/P0b/P1/P2/P3/P5/P7 全轴；P1 = 数据型：attr 8 → 64KB launch → bad=0/16384） |
| 理解文档 + 报告 + SA-0163 确认输入齐 | ✅ 本文档 + `func-attr-promote.md`（含附录 8 条确认输入） |
| 净室 + 绿地 + 不碰系统库 + 不 venv 替换 + 不实现 cublas/cudnn | ✅ 红线自检 PASS（§4）；净室声明在理解文档 §6 |
| 不伪造（PM 独立复跑）+ 不自行 push + 交付说明全文发回 | ✅ 单命令复跑（§3）；未 commit/push；交付说明 = 本会话全文 |

**电池终态**：`build_compat162.sh --run` **exit 0 全绿**（日志
`$HOME/ocrt-compat-build/logs/20261218-172331/`；v1 run `20261218-171843/`
exit 1 = 判绿检查脚本自身 bug，产品全绿——修复后 v2 复跑，§5 注记 2）。

---

## 1. 交付物清单（工作树，未 commit）

### 产品代码（扩 src/foundation/compat/ + ocrt 纯追加）

| 文件 | 性质 | 内容 |
|------|------|------|
| `src/foundation/compat/compat_funcattr.c` | **新增** | 4 晋升符号真实现：cudaFuncSetAttribute / cudaFuncGetAttributes（16 属性驱动装配，reserved 不动）/ cudaOccupancyMaxActiveBlocksPerMultiprocessor{,WithFlags}（驱动直通）。链 = compat_ensure → compat160_reg_lookup_stub（哈希加速）→ compat160_materialize（SA-0160 引擎）→ ocrt 直通 → compat_map_error + sticky。失败分类学：受检入口 → 映射错误返回（非响墙） |
| `src/foundation/compat/compat_gate.c` | 修改（晋升点） | 4 门体移除（留晋升注释）；cudaKernelSetAttributeForDevice 留门（library 族边界，OQ-37） |
| `src/foundation/compat/compat_reg.c` | 修改（OQ-33 授权点） | 注册表哈希集：reg_func +2 链指针；65536 桶/键 ×2（hostFun/node）；murmur2 风格终算子；insert/remove/find_locked（同一 g_reg_mtx）；lookup_stub/lookup_token 改 O(1) 桶遍历（first-match 平价论证在文件头）；__cudaGetKernel 保留列表扫描（冷路径，X4 轴零扰动）；注销 = 双链摘除后 free |
| `src/foundation/compat/compat_launch.c` | 修改（纯追加） | `compat160_materialize` 访问器（包装 static mat_resolve_function——launch 路径零改动） |
| `src/foundation/compat/compat_gate_internal.h` | 修改（纯追加） | compat160_materialize 声明 + ocrt.h include（自足性） |
| `src/foundation/compat/ocrt_compat.h` | 修改（晋升落点） | struct cudaFuncAttributes 逐字段转录（driver_types.h:1663-1780）+ cudaFuncGetAttributes 声明改真结构体类型（ABI 同）+ 晋升注释；cudaFuncSetAttribute attr 直通注记（枚举值 8..15 双侧同值） |
| `src/foundation/ocrt/ocrt_driver.h` | 修改（纯追加） | 4 typedef + 4 表项（cuFuncGetAttribute/cuFuncSetAttribute/cuOccupancy*×2——全 base name，nm + cuda.h:17190/17257/21626/21673 双核） |
| `src/foundation/ocrt/ocrt_driver.c` | 修改（纯追加） | 4 resolve_one 绑定 |
| `src/foundation/ocrt/ocrt.h` / `ocrt.c` | 修改（纯追加） | 4 ocrt 服务（require_init + NULL 直通先例；驱动 owns 语义） |
| `src/foundation/compat/build_compat162.sh` | **新增** | 构建 + 红线自检 + 全电池（单命令复跑入口；build_compat160.sh 未动——两脚本同写 $BUILD/libocrt_compat.so，最后构建者胜，沿 160 脚本注记） |
| `src/foundation/compat/libcudart159.map` | **未动** | 106 符号面不变（晋升符号留在面内——导出面自检 = 恰好 106） |

### 测试/取证（TEST-ONLY）

| 文件 | 内容 |
|------|------|
| `src/foundation/tests/sa0162_funcattr_kernels.cu` | 探针 kernel（fa_fill 平名 + fa_smem64 动态 smem——flash 形状；数据验证型） |
| `src/foundation/tests/sa0162_funcattr_probe.cu` | 主探针（D 驱动级 16 属性 dump / P0-P0b 结构体全字段+reserved / P1 flash 形状+64KB launch+数据断言 / P2 边矩阵+sticky / P5 occupancy / P7 launch sanity / P3 垃圾+NULL func——marker 保护） |
| `src/foundation/tests/sa0162_probe_official.sh` | 官方侧先冒烟（坑 4 纪律） |
| `src/foundation/tests/sa0162_fa_quickdiff.sh` | 快迭代差分（官方 vs compat） |
| `src/foundation/tests/sa0162_forensic_funcattr.sh` | 取证（驱动 nm + cuda.h + runtime 头行号） |
| `src/foundation/tests/sa0162_timing_stats.sh` | OQ-33 计时统计（3 遍/侧 + delta 汇总） |
| `src/foundation/tests/sa0162_inspect_logs.sh` / `sa0162_inspect_gatetrace.sh` | 电池日志检查（脚本文件化——坑 7/8） |
| `src/foundation/tests/sa0162_probe_determinism.sh` / `sa0162_strtab_diff.sh` | 探针 md5 漂移定位（nvcc tmpxft 临时名入 .strtab） |
| `src/foundation/tests/ocrt_compat_x159_probe.c` | 修改（门表 4 条目移除——SA-0159 iter-2 先例；X7 = 45 门） |

### 文档

- `docs/understanding/compat/func-attr-promote.md`（六段式 + SA-0163 确认输入附录）
- 本报告 `docs/reports/2026-12-18-sa-0162-func-attr-promote.md`

---

## 2. 设计要点（细节在理解文档 §2）

### 2.1 门晋升（部分 1）

- **官方行为矩阵先采后写**（净室：黑盒观察 → 转录，非复制实现）：
  - cudaFuncGetAttributes = 16 属性驱动查询逐字段装配（字段↔attr 映射实测；
    **结构体字段序与枚举值序在 14/15 处不对称**——按值映射）；reserved[16]
    官方不动（0xAA 存活——与 cudaPointerAttributes.reserved 的 ASLR 覆写
    行为不同，逐字段实测不推广）；
  - cudaFuncSetAttribute：attr 直通（runtime 8..15 == 驱动 8..15 双核头文件）；
    边矩阵实测：只读属性/负值/超 opt-in/未知 attr/cluster(10,1) → 1+sticky；
    carveout(9,100) → 0 且 GetAttributes 反射；
  - func 解析边：NULL → **98**；存在但未注册地址 → **400**（文档未载 400——
    「assumed cudaKernel_t」落点 = 驱动句柄拒绝；逐码镜像）；
  - occupancy：直通（值 == 驱动直答；垃圾 flags → 驱动「先写 nb 后拒」行为
    复现）。
- **实现链**：func（host stub 地址 = 注册键）→ compat160_reg_lookup_stub →
  compat160_materialize（SA-0160 引擎，两级缓存）→ ocrt 4 服务 → 驱动。
  受检入口失败模型：映射错误 + sticky（**非响墙**——墙专属丢返回值路径）。
- **ocrt 纯追加**：4 驱动绑定全 base name（nm -D 实核无 _v2 + cuda.h 声明
  行号双核——坑⑥纪律）；服务层 NULL function 直通先例（ocrtLaunchKernel
  同款）。

### 2.2 OQ-33 哈希集（部分 2）

- 两条链式哈希（hostFun→节点 / token(节点地址)→节点），65536 桶/键，
  叠在同一批注册节点上；记录链表仍为真相源；注册插入 / 注销摘除（free 前）
  双向同步；同一 g_reg_mtx（线程模型不变——mt 4/0 为证）。
- **first-match 平价论证**（不只测）：记录+函数均头插 → 旧扫描序 = 全局插入
  序精确逆序 = 桶链序 → 任意键首命中相同（重复键假想情形亦成立）。
- 边界：__cudaGetKernel 保留列表扫描（每 launch 点一次，stub 静态缓存——
  非热路径；X4 轴零扰动）；物化两级缓存原样（节点数 = 实 launch kernel 数，
  远小于注册总数）。
- 指针低位恒定（≥16B 对齐）→ murmur2 风格乘法终算子打散。

---

## 3. 复跑命令（PM 核验入口；WSL Ubuntu-24.04 内）

```bash
# 0) 分支实证
cd /mnt/d/workspace/github/OpenCuda && git branch --show-current   # → 13_0

# 1) 构建 + 红线自检（无 GPU）
bash src/foundation/compat/build_compat162.sh
#    期望：built OK + red-line checks: PASS + exports exactly 106
#    .so md5 = 01d2ccba931d60481b2357c9bc5df0f0（确定性重建）

# 2) 全电池（GPU 跑前脚本内自动 nvidia-smi）——单命令 ≈ 15 分钟
bash src/foundation/compat/build_compat162.sh --run
#    期望：exit 0；mem 86/0 + ext 224/0 + mt 4/0 + x159 140/0 +
#    funcattr IDENTICAL + E2E IDENTICAL + wall KERNELS-RUN +
#    stage3 IDENTICAL + robust ROBUST-OK + s1/s1b/s2/s4 IDENTICAL +
#    s3 六路由 IDENTICAL（含 flash）+ flash gate trace ZERO + timing2 双侧

# 3) 快迭代（仅 funcattr 差分，~1 分钟）
bash src/foundation/tests/sa0162_fa_quickdiff.sh        # → IDENTICAL

# 4) OQ-33 计时统计（3 遍/侧，~3 分钟）
bash src/foundation/tests/sa0162_timing_stats.sh
#    期望：P1 fill / P4 softmax delta ∈ ±~2µs（前值 +25.5/+8.4）

# 5) 取证（只读：驱动 nm + 公开头）
bash src/foundation/tests/sa0162_forensic_funcattr.sh   # F1-F8

# 6) 日志检查辅助
bash src/foundation/tests/sa0162_inspect_logs.sh
bash src/foundation/tests/sa0162_inspect_gatetrace.sh
```

产物：`$HOME/ocrt-compat-build/`（.so + 探针 + artifacts162.md5 + logs/）；
计时日志 `$HOME/sa0162-work/`。均在仓库外（沿前单纪律）。

---

## 4. 产物 md5 + 红线自检

**artifacts162.md5**（电池 v2，`$HOME/ocrt-compat-build/`）：

| 产物 | md5 | 注 |
|------|-----|----|
| libocrt_compat.so | `01d2ccba931d60481b2357c9bc5df0f0` | **产品指纹**；两遍构建同 md5（确定性） |
| ocrt_compat_mem_probe | `cc0bcbcf25721084977e2f75ae2a2f5e` | == SA-0160 记录（源未动） |
| ocrt_compat_ext_probe | `38a9cf4fa0d24ad022663bc6a862e78e` | == SA-0160 记录 |
| ocrt_compat_mt_probe | `a078ed5b44e8b036486ab4e9d8bb7f8a` | == SA-0160 记录 |
| ocrt_compat_x159_probe | `67130b394134c4ef4ea7c42ee822cdd7` | 变化 = 门表 4 条目移除（设计性） |
| sa0162_funcattr_probe | `552aeedf46f465e58c952b79e2f9e737` | ⚠ nvcc 产物跨构建漂移（tmpxft 临时名入 .strtab——坑 9；blob/源码确定性，二进制非） |

**红线自检**（build_compat162.sh 内建，每跑必检）：
① compat 源零官方头 include；② 零 OPENCUDA_FORWARD/src/forward/dl*（预处理
后全量 grep）；③ .so 零 CUDA 库链接（ldd + DT_NEEDED）；④ 导出面 == 恰好
106（libcudart159.map 逐符号比对）+ soname libcudart.so.13 + 版本节点；
⑤ ocrt 零 cudart/forward 引用；0 warning（-Wall -Wextra）。
**全 PASS**。另：venv 只读（零改动）；系统官方库目录未触碰（TEST-ONLY 探针
只读链接沿 SA-0157~0161 纪律）；无 venv 文件级替换（LD_PRELOAD 路线）；
未实现 cublas/cudnn；未 commit/push；GPU 跑前 nvidia-smi（电池/快迭代/计时
均记录：3.1-3.2 GB 桌面常驻，无计算任务）。

---

## 5. PM 注记（复跑前必读）

1. **x159 计数 144 → 140 是设计性变化，非回归**：4 个晋升符号离开 X7 零参
   门表（零参调用无法安全触达受检实现——SA-0159 iter-2 对 cap_info/
   entry_point 的同款先例）。剩余 **45 门全 801 + sticky 净**（X7 bad=0）。
   理解文档 §5 坑 6 在案。
2. **电池 v1 exit 1 = 判绿检查脚本 bug（非产品）**：gate-trace 检查
   `grep -c | grep -q` 在 pipefail 下被 grep -c 的 exit-1-on-no-match 反转
   → 零命中日志误报「gate hit(s) remain」。实测日志零 GATE 行（ENTRYPOINT
   查询 + flash VERDICT OK）。修复 = grep -q 直判；v2 复跑 exit 0。
   **假红修到根 + 复跑，不手拍变绿**（坑 8）。v1 日志保留（`20261218-171843/`）
   供对照。
3. **sa0162 探针二进制 md5 跨构建漂移**：nvcc 临时文件名（pid 衍生）入
   .strtab（determinism 脚本 + strtab diff 实证；fatbin blob 与 gcc .so 均
   确定性）。产物指纹以 .so md5 为准（坑 9）。
4. **改动面纪律**：SA-0154~0161 既有逻辑零改动——compat_gate.c 仅移除 4 门体
   （任务书自声明晋升点）；compat_reg.c 仅哈希化（OQ-33 授权优化，行为不变
   双证：平价论证 + 回归全绿）；compat_launch.c / ocrt.* / ocrt_compat.h 仅
   纯追加；x159 探针门表 = 测试面镜像晋升（先例在案）。build_compat160.sh
   未动（独立电池仍可用；两脚本同写 .so，最后构建者胜）。
5. **OQ-A 完整答案**：flash launch 走 stub 路径（__cudaLaunchKernel——SA-0160
   引擎覆盖），未触 ExC（OQ-35 边界未进）；属性门晋升即全通（数据型双证：
   探针 P1 + Stage 3 复跑）。
6. **未做（bounded，边界在案）**：cudaKernelSetAttributeForDevice 留门
   （OQ-37）；物化缓存未哈希化（非热路径）；GetKernel 保留扫描（冷路径）；
   cudaFuncGetAttributes 属性查询失败路径 = 未探边（本 host 全成功，OQ-36）。

---

## 6. 坑索引（全文见理解文档 §5）

1. 官方对「不存在」vs「NULL」func 给不同码（400 vs 98）——文档不是行为充分
   来源，边矩阵必须实测。
2. 结构体字段序 ≠ 枚举值序（14/15 交叉不对称）——按值映射装配。
3. reserved 字段行为逐字段实测不推广（cudaFuncAttributes 不动 vs
   cudaPointerAttributes ASLR 覆写）。
4. 属性生效的证明必须数据型（>48KB launch + 全量断言——返回码 0 ≠ 生效）。
5. 哈希化平价要论证不要只测（插入序论证 + 回归双证）。
6. 晋升改变门契约 → 测试面同步（iter-2 先例；计数变化显式标注防误读）。
7. PowerShell 吃 `$`/管道（坑④家族 ×2 复发）——一律脚本文件化。
8. 判绿逻辑也是被测物——假红与产品失败分开归因，修到根不手拍。
9. nvcc 产物 md5 跨构建漂移（tmpxft 临时名入 .strtab）——产品指纹以 .so 为准。

---

## 7. SA-0163 确认输入（摘要；全文见理解文档附录）

1. 物化句柄链就绪且已被第二消费方验证（compat160_materialize 服务 func/attr
   族真跑）——cublas kernel 资产重接线无新机制需求；
2. O(1) launch 就绪（OQ-33 解，计时证据）——大量 launch 无扫描开销顾虑；
3. >48KB smem 属性门已开（flash 形状数据型实证）；
4. occupancy 就绪（驱动直通实证；协作启动仍 OQ-35 边界）；
5. 驱动无 GEMM 原语（0/728）→ 独立 GEMM = 自有 kernel + cuLaunchKernel；
6. 差分范式模板固化（build_compat162.sh 单命令全电池可扩展）；
7. 边界：library 族留门（OQ-37）/ ExC-Coop 留墙（OQ-35）/ v2 包装留拒
   （OQ-31）/ climb host 包装 = 重接线（OQ-B 待 PM 核实）。

---

*净室声明：本报告全部数字来自可复跑脚本输出（§3 命令）；官方行为 = 黑盒
实测（公开 API + TEST-ONLY 探针）；公开头转录带行号；未反编译、未提取官方
二进制、未读官方实现/转发层代码。*
