// OpenCuda · libcudart · memory · UVM / 批量内存操作族（13 个符号）
//
// 任务：T-m7-uvm-batch-memory-ops · SA-0042（阶段 2 · E2c）
//
// 负责符号（与 uvm_batch.h 的文件头一致）：
//   cudaMemAdvise  cudaMemRangeGetAttribute  cudaMemRangeGetAttributes
//   cudaMemPrefetchAsync  cudaMemPrefetchBatchAsync
//   cudaMemDiscardBatchAsync  cudaMemDiscardAndPrefetchBatchAsync
//   cudaMemcpyBatchAsync
//   + 上述 5 个带 stream 参数者的 `_ptsz` 变体
//
// ════════════════════════════════════════════════════════════════════════════
// 一、为什么这 13 个能「自研」而不用转发
// ════════════════════════════════════════════════════════════════════════════
//
// 官方这一族是**驱动 API 的薄封装**：位置 / 属性 / 枚举翻译成驱动的同款参数，
// 指针数组换成设备地址，然后交给驱动做（与 mempool.cc / runtime_memcpy_2d3d.cc
// 是同一套做法）。→ 我们走**同一条路**（同一个驱动函数、同样的参数）。
//
// ⚠️ **本批实测（2026-12-05 · CUDA 13.0 nvcc V13.0.88 · RTX 4070 Laptop sm_89 ·
//    单卡 · WSL2 · 驱动 617.14）**：把 13 个符号的**全部入参组合**（约 290 个场景）
//    在「官方 runtime（改名副本 `libcuRT.so.13`）」与「裸驱动 `libcuda.so.1`」
//    两侧各跑一遍：
//      * 场景返回值**只有 2 个不同**，其余全同（差异见 §二）
//      * 出参（`cudaMemRangeGetAttribute(s)` 的 `data`）在两侧**都不被改写**
//      * 没有任何场景**段错误**（与 mempool 族不同，本族不需要额外守卫）
//
// ⚠️ **SA-0049 复核（2026-12-05 同日）**：上面的「官方 vs 裸驱动」对比没有留下
//    可复查的记录（它引用的 docs/reports/surface/SA-0042.md 当时不存在）。
//    SA-0049 用单元测试（tests/unit/cudart/test_cudart_uvm_batch.cc）把
//    **284 个场景**在「官方 runtime vs 我们的产物」两侧**并排重测**：
//      * 返回码**逐场景一致**（0 失败）；出参哨兵未被改写；无段错误；
//      * 实测表落盘 docs/reports/surface/SA-0042.md（含全部 DUMP 行）；
//      * **原 SA-0042 注释里的 3 处数值错误已按实测更正**（§6.1 的 advice=5,6 /
//        非法 advice 两行的 HostNuma 列、§6.1/§6.2 的「id 被忽略」「全部 1」）——
//        代码本身不受影响（直通实现不依赖这些注释），但**读注释的后续 Agent
//        会以更正后的为准**。
//
// ⚠️ **本机的硬前提：WSL2 没有 UVM（统一内存内核模块）**
//
//   `cudaMallocManaged(&p, n, 0)`      → **1**，且 `*p` 保持调用方原值（实测）
//   `cudaDevAttrConcurrentManagedAccess`                  → 0
//   `cudaDevAttrPageableMemoryAccess`                     → 0
//   `cudaDevAttrPageableMemoryAccessUsesHostPageTables`   → 0
//   `cudaDevAttrUnifiedAddressing`                        → 1
//   → 「托管内存」相关的**成功路径**（预取真的搬页、建议真的生效、丢弃）在本机
//     **无法实测**。但这**不影响**本文件的正确性：我们只把参数交给驱动，
//     驱动在有 UVM 的机器上做什么，官方就做什么，我们也做什么。
//     ⚠ 代价：交付说明里的「行为验证」有 3 条只能标**待验证**（见 §七）。
//
// ════════════════════════════════════════════════════════════════════════════
// 二、官方 runtime 与驱动**仅有的 2 处不同**（实测）
// ════════════════════════════════════════════════════════════════════════════
//
// ── 不同 1：批量拷贝的默认流 ────────────────────────────────────────────────
//
//   `cudaMemcpyBatchAsync(..., stream = 0)`              → **1**（官方）
//   `cuMemcpyBatchAsync_v2(..., hStream = CU_STREAM_DEFAULT(0))` → **1**（驱动）
//   `cuMemcpyBatchAsync_v2(..., hStream = CU_STREAM_LEGACY(0x1))` → **1**（驱动）
//   → 官方**没有**把 runtime 的 0 映射成 `CU_STREAM_LEGACY` 再交给驱动（与
//     mempool 族的做法**不同**）。头文件也这么写：`cuda.h:11165`
//     「hStream -  Stream to enqueue the copy operations. Must not be legacy NULL stream.」
//   → 本文件对 `cudaMemcpyBatchAsync` 用**原样透传**（0 → 0、0x1 → 0x1、
//     0x2 → 0x2、其它 → 原句柄），**不做** `TranslateStream` 的 0→LEGACY 映射。
//     实测四种流的返回码与官方逐个相同（见 §六）。
//
// ── 不同 2：`cudaMemcpyBatchAsync_ptsz` 的默认流（⚠ 与 `_ptsz` 的常规语义相反）─
//
//   `cudaMemcpyBatchAsync_ptsz(..., stream = 0)`              官方 → **1**
//   `cudaMemcpyBatchAsync(..., stream = cudaStreamPerThread)` 官方 → **0**
//   `cuMemcpyBatchAsync_v2_ptsz(..., hStream = CU_STREAM_PER_THREAD)` 驱动 → **0**
//   → 官方 `_ptsz` **没有**把 0 解释成 per-thread 流，而是**照旧报 1**。
//     这与 SA-0034 在 `cudaMemcpy3DBatchAsync_ptsz` 上发现的例外**同一类**
//     （见 src/libcudart/runtime/runtime_default_stream_variants.cc 的文件头）。
//   → 所以本文件的 `cudaMemcpyBatchAsync_ptsz` **不调** `TranslateDefaultStream`，
//     与基名走**完全相同**的路径（实测两者在 3 种流上返回码逐个相同）。
//   → ⚠ 另外 4 个 `_ptsz`（预取 / 丢弃族）本机**测不出来**（任何流都返回 1），
//     只能按 SA-0034 的通用结论处理：`_ptsz` 把 0 翻译成 per-thread（见 §六.4）。
//
// ════════════════════════════════════════════════════════════════════════════
// 三、⚠️ 三个 ABI 陷阱（写错就是「假绿」或崩）
// ════════════════════════════════════════════════════════════════════════════
//
// ── 陷阱 1：`cuMemcpyBatchAsync` 的 **v1 比 v2 多一个参数** ──────────────────
//
//   cuda.h:25716（v1）：cuMemcpyBatchAsync(dsts, srcs, sizes, count, attrs,
//                                          attrsIdxs, numAttrs, **size_t *failIdx**, hStream)
//   cuda.h:25724（v2）：cuMemcpyBatchAsync_v2(dsts, srcs, sizes, count, attrs,
//                                             attrsIdxs, numAttrs, hStream)
//   `cuda.h:122` 的宏把源码里的 `cuMemcpyBatchAsync` 改名成
//   `__CUDA_API_PTSZ(cuMemcpyBatchAsync_v2)` → 公开签名是 v2。
//   ⚠ 实测：`dlsym("cuMemcpyBatchAsync")` 拿到的是 **v1**（8+1 个参数）→
//     按 v2 的 8 个参数调用它，`hStream` 会被塞进 `failIdx` → **段错误**
//     （实测那个场景真的把探针进程打崩了，见 docs/reports/surface/SA-0042.md）。
//   → 本文件 dlsym 的字符串是 **"cuMemcpyBatchAsync_v2"**。
//   ⚠ runtime 侧**没有** `failIdx` 出参（官方声明 `cuda_runtime_api.h:6435`
//     里没有它）→ 官方也是走 v2。
//
// ── 陷阱 2：`cuMemAdvise` / `cuMemPrefetchAsync` 的 v1 用 `CUdevice`，不是 `CUmemLocation` ─
//
//   cuda.h:25772（v1）：cuMemAdvise(devPtr, count, advice, **CUdevice device**)
//   cuda.h:14555（公开/v2）：cuMemAdvise(devPtr, count, advice, **CUmemLocation location**)
//   cuda.h:25769（v1）：cuMemPrefetchAsync(devPtr, count, **CUdevice**, hStream)
//   cuda.h:14434（公开/v2）：cuMemPrefetchAsync(devPtr, count, **CUmemLocation, flags**, hStream)
//   `cuda.h:99` / `100` 的宏把源码里的名字改到 `_v2`。
//   ⚠ 实测：`dlsym("cuMemAdvise")` 拿到的是 **v1**（4 字节 CUdevice），
//     按 v2 传 8 字节的 `CUmemLocation` 会把 `location.id` 当成多出来的参数
//     → 返回码与官方不同（实测 v1 + 伪造 CUdevice 全返回 1，掩盖了 location 非法）。
//   → 本文件 dlsym 的是 **"cuMemAdvise_v2"** 与 **"cuMemPrefetchAsync_v2"**。
//
// ── 陷阱 3：批量预取 / 丢弃族**没有** `_v2` ─────────────────────────────────
//
//   `cuda.h:101-103` 的宏**只改名不加版本后缀** → 驱动里只有基名
//   （实测导出表：`cuMemPrefetchBatchAsync` / `cuMemDiscardBatchAsync` /
//    `cuMemDiscardAndPrefetchBatchAsync` 各只有 1 个定义 + 一个 `_ptsz` 变体）。
//
// ── 顺带：驱动侧的 `_ptsz` 变体本文件**不用** ───────────────────────────────
//
//   实测 `libcuda.so.1` 还导出 `cuMemPrefetchAsync_v2_ptsz` /
//   `cuMemcpyBatchAsync_v2_ptsz`（但 `cuda.h` 里**没有**这两个原型 →
//   不是公开 API）→ 我们不碰，per-thread 语义由我们自己在 runtime 侧翻译。
//   `cuMemRangeGetAttribute_ptsz` / `cuMemRangeGetAttributes_ptsz` **不存在**
//   （实测 dlsym 返回 NULL），runtime 侧也没有这两个变体。
//
// ════════════════════════════════════════════════════════════════════════════
// 四、驱动符号映射（本文件实际 dlsym 的名字）
// ════════════════════════════════════════════════════════════════════════════
//
//   cudaMemAdvise                        → cuMemAdvise_v2                       （§三.2）
//   cudaMemPrefetchAsync(_ptsz)          → cuMemPrefetchAsync_v2                （§三.2）
//   cudaMemPrefetchBatchAsync(_ptsz)     → cuMemPrefetchBatchAsync              （§三.3）
//   cudaMemDiscardBatchAsync(_ptsz)      → cuMemDiscardBatchAsync               （§三.3）
//   cudaMemDiscardAndPrefetchBatchAsync(_ptsz)
//                                        → cuMemDiscardAndPrefetchBatchAsync    （§三.3）
//   cudaMemcpyBatchAsync(_ptsz)          → cuMemcpyBatchAsync_v2                （§三.1）
//   cudaMemRangeGetAttribute             → cuMemRangeGetAttribute               （无后缀）
//   cudaMemRangeGetAttributes            → cuMemRangeGetAttributes              （无后缀）
//
// ⚠ 不是「cu + 去掉 cuda 的前缀」这么简单：`cudaMemcpyBatchAsync` → `cuMemcpyBatchAsync`
//   （**M**emcpy，不是 Memcpy 之外的名字），且必须带 `_v2`。
//
// ════════════════════════════════════════════════════════════════════════════
// 五、映射表（runtime → driver；数值逐个相同 → 可直传，下面 static_assert 钉死）
// ════════════════════════════════════════════════════════════════════════════
//
// 5.1 `enum cudaMemoryAdvise`（driver_types.h:1857）↔ `CUmem_advise`（cuda.h:1129）
//
//   cudaMemAdviseSetReadMostly          = 1  ↔ CU_MEM_ADVISE_SET_READ_MOSTLY          = 1
//   cudaMemAdviseUnsetReadMostly        = 2  ↔ CU_MEM_ADVISE_UNSET_READ_MOSTLY        = 2
//   cudaMemAdviseSetPreferredLocation   = 3  ↔ CU_MEM_ADVISE_SET_PREFERRED_LOCATION   = 3
//   cudaMemAdviseUnsetPreferredLocation = 4  ↔ CU_MEM_ADVISE_UNSET_PREFERRED_LOCATION = 4
//   cudaMemAdviseSetAccessedBy          = 5  ↔ CU_MEM_ADVISE_SET_ACCESSED_BY          = 5
//   cudaMemAdviseUnsetAccessedBy        = 6  ↔ CU_MEM_ADVISE_UNSET_ACCESSED_BY        = 6
//   （0 与 ≥7 两侧都是非法值 → 由驱动判定，实测两侧同为 1；见 §六.1 的 101 例外）
//
// 5.2 `enum cudaMemRangeAttribute`（driver_types.h:1870）↔ `CUmem_range_attribute`（cuda.h:1138）
//
//   cudaMemRangeAttributeReadMostly               = 1 ↔ CU_MEM_RANGE_ATTRIBUTE_READ_MOSTLY                 = 1
//   cudaMemRangeAttributePreferredLocation        = 2 ↔ CU_MEM_RANGE_ATTRIBUTE_PREFERRED_LOCATION          = 2
//   cudaMemRangeAttributeAccessedBy               = 3 ↔ CU_MEM_RANGE_ATTRIBUTE_ACCESSED_BY                 = 3
//   cudaMemRangeAttributeLastPrefetchLocation     = 4 ↔ CU_MEM_RANGE_ATTRIBUTE_LAST_PREFETCH_LOCATION      = 4
//   cudaMemRangeAttributePreferredLocationType    = 5 ↔ CU_MEM_RANGE_ATTRIBUTE_PREFERRED_LOCATION_TYPE     = 5
//   cudaMemRangeAttributePreferredLocationId      = 6 ↔ CU_MEM_RANGE_ATTRIBUTE_PREFERRED_LOCATION_ID       = 6
//   cudaMemRangeAttributeLastPrefetchLocationType = 7 ↔ CU_MEM_RANGE_ATTRIBUTE_LAST_PREFETCH_LOCATION_TYPE = 7
//   cudaMemRangeAttributeLastPrefetchLocationId   = 8 ↔ CU_MEM_RANGE_ATTRIBUTE_LAST_PREFETCH_LOCATION_ID   = 8
//
//   出参宽度（公开文档 cuda.h:14690-14712，`dataSize` 的要求）：
//     属性 1/2/4     → 必须是 **4**（32 位整数）
//     属性 3         → 必须是 **4 的非零倍数**（32 位整数数组）
//     属性 5/7       → 需要一个 `CUmemLocationType`（实测 runtime 侧接受 4 字节）
//     属性 6/8       → 必须是 **4**
//   ⚠ 本机全部返回 1（没有托管内存可查）→ 宽度规则**无法**本机验证，
//     但因为 `data` 与 `dataSize` **原样透传**，官方怎么判我们就怎么判。
//
// 5.3 `struct cudaMemLocation`（driver_types.h:2147）↔ `CUmemLocation`（cuda.h:4278）
//
//   字段顺序与类型**逐个相同**：`{ enum cudaMemLocationType type; int id; }`
//   实测 sizeof=8、align=4、type@0、id@4（两侧一致）
//   `cudaMemLocationType`（driver_types.h:2132）↔ `CUmemLocationType`（cuda.h:4157）
//     Invalid=None=0、Device=1、Host=2、HostNuma=3、HostNumaCurrent=4
//
// 5.4 `struct cudaMemcpyAttributes`（driver_types.h:2345）↔ `CUmemcpyAttributes`（cuda.h:4574）
//
//   字段顺序与类型**逐个相同**：
//     `srcAccessOrder`（@0）、`srcLocHint`（@4）、`dstLocHint`（@12）、`flags`（@20）
//   实测 sizeof=24（两侧一致）
//   `enum cudaMemcpySrcAccessOrder`（driver_types.h:2308）↔ `CUmemcpySrcAccessOrder`（cuda.h:4537）
//     Invalid=0、Stream=1、DuringApiCall=2、Any=3、Max=0x7FFFFFFF
//   `enum cudaMemcpyFlags`（driver_types.h:2299）↔ `CUmemcpyFlags`（cuda.h:4524）
//     Default=0、PreferOverlapWithCompute=1
//
// ════════════════════════════════════════════════════════════════════════════
// 六、官方实测行为速查（2026-12-05 · 同 §一 的机器；都是**非托管**指针）
// ════════════════════════════════════════════════════════════════════════════
//
// 6.1 `cudaMemAdvise(dev, 4096, advice, location)` —— 全矩阵（10 advice × 6 位置类型）
//
//   ⚠ 本表为 **SA-0049 于 2026-12-05 重测**（284 场景，见
//     docs/reports/surface/SA-0042.md）；原 SA-0042 的表有 **3 处错误**，已按
//     实测更正（advice=5,6 与非法 advice 两行的 HostNuma 列；「id 被忽略」）。
//
//   location.type      Device(1)  Host(2)  HostNuma(3)  HostNumaCurrent(4)  Invalid(0)  99
//   advice=1,2             1         1         **0**          **0**            1         1
//   advice=3               **101**†  1         **0**          **0**            1         1
//   advice=4               1         1         **0**          **0**            1         1
//   advice=5,6             **101**   1         **1**†         **1**            1         1
//   advice=0,7,99,-1       1         1         **1**†         **1**            1         1
//
//   † id 的影响（**更正原表「id 被忽略」的说法** —— id 并非总是被忽略）：
//     * advice=3 + {Device,**0**} → **101**；{Device,1/99/-1} → **1**
//       （device 0 存在但无 UVM → INVALID_VALUE；device 99 不存在 → 另一校验先触发）；
//     * advice=3 + {HostNuma,**0**} → **0**；{HostNuma,1/99/-1} → **1**
//       （NUMA id 被校验：本机存在节点 0）；
//     * advice=1/2/4 + {HostNuma, id 任意（含 99/-1）} → **0**（这条路径 id 才真被忽略）。
//
//   * 驱动与 runtime 的返回码**逐个相同**（101 = CUDA_ERROR_INVALID_DEVICE =
//     cudaErrorInvalidDevice，两侧同值；0 / 1 亦同值）。
//   * ⚠ **location.type 是 HostNuma / HostNumaCurrent 且 advice=1/2/3/4 时一律返回
//     cudaSuccess** —— 驱动在无 UVM 时这条路径**早退**，官方 runtime 也照原样
//     返回 0 → 我们**直通**，天然一致。
//     ⚠ 这**不是**「建议生效了」：随后查 `READ_MOSTLY` 仍是 1（见 §七.2）。
//   * 校验顺序：`devPtr` / `count` / `advice` **都不单独报错**
//     （NULL + 0 + 非法 advice + 非法 location 的组合仍是 1）
//     → 「两个参数同时非法」在这台机器上**看不出先后**（都归 1 或都归 0）。
//
// 6.2 `cudaMemPrefetchAsync(dev, count, location, flags, stream)`
//
//   SA-0049 重测（2026-12-05）：任何 location.type（Device/Host/HostNuma/
//   HostNumaCurrent/Invalid/99，id=0）、任何 flags（0/1/0x80000000）、任何流
//   （0/legacy/per-thread/自定义）、`devPtr=NULL`、`count=0/1MB`、
//   `cudaMallocHost`/`malloc` 的指针 → **全部 1**。
//   ⚠ 唯一例外（**更正原表「任何 location 全部 1」**）：**{Device,99}**
//     （type=Device 且 **id=99**，设备不存在）→ **101**（INVALID_DEVICE）。
//   → 本机拿不到校验顺序（没有托管内存，驱动在入口就返回 INVALID_VALUE）。
//
// 6.3 `cudaMemRangeGetAttribute(s)` —— `data` / `dataSizes` 全部**不被改写**
//
//   任何属性（0..9）、任何宽度（0/1/4/8/12/1024）、`data=NULL`、`devPtr=NULL`、
//   `count=0/8/1MB`、`numAttributes=0/1/3/4`、三个数组任意一个为 NULL
//   → runtime 与驱动**都返回 1**，且出参保持调用方原值（实测哨兵 0x5a5a5a5a 未被改）。
//   → 本文件把 `data` / `dataSizes` / `attributes` **原样透传**，不复制不中转
//     → 「官方不写的出参我们也不写」自动成立。
//
// 6.4 `cudaMemcpyBatchAsync(dsts, srcs, sizes, count, attrs, attrsIdxs, numAttrs, stream)`
//
//   这是本批**唯一能真正成功**的符号（非托管设备指针就行）→ 校验顺序全部可测：
//
//   合法基线（3 段设备到设备、自定义流、`attrsIdxs={0}`、`numAttrs=1`）→ **0**，
//   且**真的搬了数据**（见 §七.3）
//   stream：自定义 → 0；`cudaStreamPerThread`(0x2) → 0；`0` → **1**；
//           `cudaStreamLegacy`(0x1) → **1**   （= 驱动对 CU_STREAM_DEFAULT /
//                                              CU_STREAM_LEGACY 的行为）
//   `_ptsz`：自定义 → 0；per-thread → 0；`0` → **1**；legacy → **1**（与基名相同）
//   `attrs == NULL`（含 `numAttrs == 0`）→ **1**；`attrs != NULL && numAttrs == 0` → **1**
//   `attrsIdxs == NULL && numAttrs == 1` → **1**
//   `attrsIdxs[0] != 0`（如 {1}、{1,2}）→ **1**（文档 cuda.h:11123-11127：必须从 0 开始、
//                                          严格递增、最后一个 < count）
//   `attrsIdxs = {3}`（count=3，最后一个 == count）→ **1**；`{5}` → **1**；
//   `numAttrs(3) > count(2)` → **1**；`{0,0}`（不递增）→ **1**
//   `{0,1}` + 2 个 attrs + count=3 → **0**；count=0 → **1**；
//   count=3 但某个 size 为 0 → **1**；size 超出分配（4096 > 64）→ **1**
//   `dsts/srcs/sizes` 任一为 NULL → **1**（含 `count == 0` 时也是 1）
//   `srcAccessOrder`：0(Invalid) → **1**；1/2/3 → 0；4 与 99 → **1**
//   （文档 cuda.h:11141：每段拷贝都必须有带合法 srcAccessOrder 的属性，否则
//    `CUDA_ERROR_INVALID_VALUE`）
//   `flags`：0 → 0；1(PreferOverlapWithCompute) → 0；99 → **1**
//   `srcLocHint`/`dstLocHint`：{Device,0} → 0；{Host,0} → 0；{99,99} → **1**
//   主机指针（`cudaMallocHost` 的、`malloc` 的）与设备指针混用 → **0**
//   ⚠ `sizes` 数组**不会被改写**（实测调用后仍是原值）→ 我们可以直接透传
//     （去掉 const，与官方一样）。
//
// 6.5 批量预取 / 丢弃（`cudaMemPrefetchBatchAsync` / `cudaMemDiscardBatchAsync` /
//     `cudaMemDiscardAndPrefetchBatchAsync`）
//
//   本机**全部返回 1**：非托管指针、NULL 指针、NULL 数组、count=0、
//   `numPrefetchLocs=0/1/2`、`prefetchLocIdxs={0}/{1}/{5}`、`flags=0/1/MAX`、
//   四种流、`_ptsz` 三种流 —— 全是 1（驱动与 runtime 逐个相同）。
//   → 流语义与数组校验顺序**本机测不出来**；因为参数**原样透传**，
//     在有 UVM 的机器上会与官方一致（唯一例外是我们自己加的 `_ptsz` 流翻译，
//     见 §八）。
//   ⚠ 没有一条用例段错误 → 不需要 mempool 族那种额外守卫。
//
// ════════════════════════════════════════════════════════════════════════════
// 七、四条「行为真的发生」的验证（任务书 §九.3）
// ════════════════════════════════════════════════════════════════════════════
//
//   1) 预取真的发生（预取后 `LAST_PREFETCH_LOCATION` 变化） → ⚠ **本机测不了**
//      （`cudaMallocManaged` → 1；预取任何指针 → 1）。
//   2) 建议真的生效（`SET_READ_MOSTLY` 后 `READ_MOSTLY` 从 0 变 1） → ⚠ **本机测不了**
//      （实测：`cudaMemAdvise(..., HostNuma, ...)` 返回 0，但随后
//       `cudaMemRangeGetAttribute(READ_MOSTLY)` 仍返回 1，出参不变）。
//   3) 批量拷贝真的搬数据 → ✅ **已验证**：三段 64/32/16 字节，
//      源填 0x10/0x11/0x12，目标先清零；调用 + 同步后逐字节回读：
//      d[0] 首字节 0x10、第 64 字节仍是源值、第 65 字节保持 0；
//      d[1] 前 32 字节被搬、第 33 字节保持 0；d[2] 前 16 字节被搬、第 17 字节保持 0。
//      → 单元测试里把这三段**逐字节**比对官方与我们两条路径的产物。
//   4) 丢弃真的生效（只测返回码） → ⚠ 返回码本机永远是 1（见 §六.5）→ 只能
//      断言「与官方一致」，无法断言「页真的被丢弃」。
//
// ════════════════════════════════════════════════════════════════════════════
// 八、默认流语义（`_ptsz`）
// ════════════════════════════════════════════════════════════════════════════
//
// * `cudaMemcpyBatchAsync_ptsz`：实测**与基名完全相同**（0 → 1、legacy → 1、
//   per-thread → 0）→ **不做** 0 → per-thread 翻译（§二.2）。
// * 另外 4 个 `_ptsz`（预取 / 丢弃族）：本机任何流都是 1 → **测不出翻译差异**。
//   按 SA-0034 的通用实测结论处理：`_ptsz` 把 `cudaStreamDefault(0)` 翻译成
//   `cudaStreamPerThread(0x2)`，legacy(0x1) 原样透传
//   （`opencuda::cudart::TranslateDefaultStream`，已实测于 26 个 `_ptsz`/`_ptds`）。
//   ⚠ 这是**类比**不是实测 → 已写进交付说明的「待 PM 验证」与表面报告。
// * 基名（无后缀）用的是 **legacy** 默认流（SA-0031）。预取 / 丢弃族按
//   `TranslateStream`（0 → `CU_STREAM_LEGACY`）；批量拷贝按 §二.1 **原样透传**。
//
// ════════════════════════════════════════════════════════════════════════════
// 九、驱动 API 全部 dlsym（硬约束）
// ════════════════════════════════════════════════════════════════════════════
//
// 构建期**绝不**引用 cuMem* —— 那会给产物新增 `NEEDED libcuda.so.1` → 违反 ADR-002。
// → 运行时 `dlopen("libcuda.so.1")`（**库名**，不是绝对路径）+ `dlsym`，
//   进程内只解析一次（与 mempool.cc / graph_capture_chain.cc 同一套）。
//
// ════════════════════════════════════════════════════════════════════════════
// 十、注释风格的一条硬约束（PM 已实测的坑）
// ════════════════════════════════════════════════════════════════════════════
//
// tools/forward/gen_forwarders.py 按「行首的完整定义形态」正则扫描强定义，
// 它**不区分注释与代码** → 注释里独占一行的完整签名会被误判成已实现。
// 所以本文件只用 `//` 行注释，且注释里不写完整形态的签名。

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <dlfcn.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <type_traits>

#include "common/driver_init.h"
#include "common/last_error.h"
#include "libcudart/memory/uvm_batch.h"
#include "libcudart/runtime/runtime_default_stream_variants.h"
#include "opencuda/opencuda_forward_template.h"

namespace {

// ── 驱动 API 的函数指针类型（自己写，不依赖 cuda.h 的改名宏）────────────────
//
// ⚠ 类型必须与 **v2** 的公开签名一致（文件头 §三 的三个 ABI 陷阱）：
//   `cuMemAdvise_v2` 的第 4 参是 `CUmemLocation`（**不是** v1 的 `CUdevice`）；
//   `cuMemPrefetchAsync_v2` 是 (location, flags, stream)（**不是** v1 的 (device, stream)）；
//   `cuMemcpyBatchAsync_v2` **没有** v1 的 `size_t *failIdx`。
// 我们手写类型 + 用字符串 dlsym → 完全不受 `cuda.h:99-103/122` 的宏影响。
using DrvMemAdviseFn = CUresult (*)(CUdeviceptr, size_t, CUmem_advise, CUmemLocation);
using DrvMemPrefetchAsyncFn = CUresult (*)(CUdeviceptr, size_t, CUmemLocation, unsigned int, CUstream);
using DrvMemPrefetchBatchAsyncFn = CUresult (*)(CUdeviceptr*, size_t*, size_t, CUmemLocation*, size_t*, size_t,
                                               unsigned long long, CUstream);
using DrvMemDiscardBatchAsyncFn = CUresult (*)(CUdeviceptr*, size_t*, size_t, unsigned long long, CUstream);
using DrvMemDiscardAndPrefetchBatchAsyncFn = CUresult (*)(CUdeviceptr*, size_t*, size_t, CUmemLocation*, size_t*,
                                                          size_t, unsigned long long, CUstream);
using DrvMemcpyBatchAsyncFn = CUresult (*)(CUdeviceptr*, CUdeviceptr*, size_t*, size_t, CUmemcpyAttributes*,
                                           size_t*, size_t, CUstream);
using DrvMemRangeGetAttributeFn = CUresult (*)(void*, size_t, CUmem_range_attribute, CUdeviceptr, size_t);
using DrvMemRangeGetAttributesFn = CUresult (*)(void**, size_t*, CUmem_range_attribute*, size_t, CUdeviceptr, size_t);

// 驱动 API 的入口集合（全部 dlsym，构建期不链接）。
struct DriverUvmBatchApi {
  DrvMemAdviseFn mem_advise = nullptr;
  DrvMemPrefetchAsyncFn mem_prefetch_async = nullptr;
  DrvMemPrefetchBatchAsyncFn mem_prefetch_batch_async = nullptr;
  DrvMemDiscardBatchAsyncFn mem_discard_batch_async = nullptr;
  DrvMemDiscardAndPrefetchBatchAsyncFn mem_discard_and_prefetch_batch_async = nullptr;
  DrvMemcpyBatchAsyncFn memcpy_batch_async = nullptr;
  DrvMemRangeGetAttributeFn mem_range_get_attribute = nullptr;
  DrvMemRangeGetAttributesFn mem_range_get_attributes = nullptr;
  bool ok = false;
};

// dlopen libcuda.so.1（进程内只做一次）。
//
// ⚠ RTLD_LOCAL：这一族不需要进全局作用域。
// ⚠ **不写绝对路径**：官方 Driver 由系统装在标准位置，按 ld.so.cache 解析
//   （实测本机 `ldconfig -p` 里 libcuda.so.1 → /usr/lib/wsl/lib/libcuda.so.1）。
//   AGENTS.md §8.2 禁止 src/ 里出现硬编码绝对路径 → 用**库名**。
void* DriverHandle() {
  static void* handle = nullptr;
  static bool tried = false;
  if (!tried) {
    tried = true;
    handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
  }
  return handle;
}

// 取驱动 API（进程内只解析一次）。
//
// ⚠ 名字**必须**带 `_v2` 的三处见文件头 §三：`cuMemAdvise_v2` /
//   `cuMemPrefetchAsync_v2` / `cuMemcpyBatchAsync_v2`。
//   写成基名会拿到 v1（参数表不同）→ 返回码不一致，甚至段错误。
const DriverUvmBatchApi& GetDriverApi() {
  static DriverUvmBatchApi api;
  static std::once_flag once;
  std::call_once(once, []() {
    void* handle = DriverHandle();
    if (handle == nullptr) {
      return;
    }
    api.mem_advise = reinterpret_cast<DrvMemAdviseFn>(dlsym(handle, "cuMemAdvise_v2"));
    api.mem_prefetch_async =
        reinterpret_cast<DrvMemPrefetchAsyncFn>(dlsym(handle, "cuMemPrefetchAsync_v2"));
    api.mem_prefetch_batch_async = reinterpret_cast<DrvMemPrefetchBatchAsyncFn>(
        dlsym(handle, "cuMemPrefetchBatchAsync"));
    api.mem_discard_batch_async = reinterpret_cast<DrvMemDiscardBatchAsyncFn>(
        dlsym(handle, "cuMemDiscardBatchAsync"));
    api.mem_discard_and_prefetch_batch_async = reinterpret_cast<DrvMemDiscardAndPrefetchBatchAsyncFn>(
        dlsym(handle, "cuMemDiscardAndPrefetchBatchAsync"));
    api.memcpy_batch_async =
        reinterpret_cast<DrvMemcpyBatchAsyncFn>(dlsym(handle, "cuMemcpyBatchAsync_v2"));
    api.mem_range_get_attribute =
        reinterpret_cast<DrvMemRangeGetAttributeFn>(dlsym(handle, "cuMemRangeGetAttribute"));
    api.mem_range_get_attributes =
        reinterpret_cast<DrvMemRangeGetAttributesFn>(dlsym(handle, "cuMemRangeGetAttributes"));
    api.ok = api.mem_advise != nullptr && api.mem_prefetch_async != nullptr &&
             api.mem_prefetch_batch_async != nullptr && api.mem_discard_batch_async != nullptr &&
             api.mem_discard_and_prefetch_batch_async != nullptr &&
             api.memcpy_batch_async != nullptr && api.mem_range_get_attribute != nullptr &&
             api.mem_range_get_attributes != nullptr;
  });
  return api;
}

// ── CUresult → cudaError_t ──────────────────────────────────────────────────
//
// 两套错误码是**刻意对齐**的：本族可能返回的每一个码，数值逐个相同
// （实测 0 / 1 / 2 / 101 / 400 / 801 两侧完全一致）。→ 用 static_assert 把这件事
// 变成**编译期事实**，换 CUDA 版本时数值漂了会编译报错，而不是静默返回错码。
static_assert(static_cast<int>(CUDA_SUCCESS) == static_cast<int>(cudaSuccess),
              "CUDA_SUCCESS 必须与 cudaSuccess 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_VALUE) == static_cast<int>(cudaErrorInvalidValue),
              "CUDA_ERROR_INVALID_VALUE 必须与 cudaErrorInvalidValue 同值");
static_assert(static_cast<int>(CUDA_ERROR_OUT_OF_MEMORY) == static_cast<int>(cudaErrorMemoryAllocation),
              "CUDA_ERROR_OUT_OF_MEMORY 必须与 cudaErrorMemoryAllocation 同值");
static_assert(static_cast<int>(CUDA_ERROR_NOT_INITIALIZED) == static_cast<int>(cudaErrorInitializationError),
              "CUDA_ERROR_NOT_INITIALIZED 必须与 cudaErrorInitializationError 同值");
static_assert(static_cast<int>(CUDA_ERROR_NO_DEVICE) == static_cast<int>(cudaErrorNoDevice),
              "CUDA_ERROR_NO_DEVICE 必须与 cudaErrorNoDevice 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_DEVICE) == static_cast<int>(cudaErrorInvalidDevice),
              "CUDA_ERROR_INVALID_DEVICE 必须与 cudaErrorInvalidDevice 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_CONTEXT) == static_cast<int>(cudaErrorDeviceUninitialized),
              "CUDA_ERROR_INVALID_CONTEXT 必须与 cudaErrorDeviceUninitialized 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_HANDLE) == static_cast<int>(cudaErrorInvalidResourceHandle),
              "CUDA_ERROR_INVALID_HANDLE 必须与 cudaErrorInvalidResourceHandle 同值");
static_assert(static_cast<int>(CUDA_ERROR_ILLEGAL_STATE) == static_cast<int>(cudaErrorIllegalState),
              "CUDA_ERROR_ILLEGAL_STATE 必须与 cudaErrorIllegalState 同值");
static_assert(static_cast<int>(CUDA_ERROR_NOT_PERMITTED) == static_cast<int>(cudaErrorNotPermitted),
              "CUDA_ERROR_NOT_PERMITTED 必须与 cudaErrorNotPermitted 同值");
static_assert(static_cast<int>(CUDA_ERROR_NOT_SUPPORTED) == static_cast<int>(cudaErrorNotSupported),
              "CUDA_ERROR_NOT_SUPPORTED 必须与 cudaErrorNotSupported 同值");
static_assert(static_cast<int>(CUDA_ERROR_UNKNOWN) == static_cast<int>(cudaErrorUnknown),
              "CUDA_ERROR_UNKNOWN 必须与 cudaErrorUnknown 同值");

cudaError_t ToCudaError(CUresult result) {
  // [SA-0055/0054b] last-error 写点（S2：一切同步失败都写；S3：成功 no-op）。
  // 映射逻辑本身一字未动（IIFE 原样保留各 case 的 return）；映射结果
  // 统一过 SetThreadLastError 再返回。
  const cudaError_t oc_mapped_ = [result] {
    switch (result) {
      case CUDA_SUCCESS:
        return cudaSuccess;
      case CUDA_ERROR_INVALID_VALUE:
        return cudaErrorInvalidValue;
      case CUDA_ERROR_OUT_OF_MEMORY:
        return cudaErrorMemoryAllocation;
      case CUDA_ERROR_NOT_INITIALIZED:
        return cudaErrorInitializationError;
      case CUDA_ERROR_NO_DEVICE:
        return cudaErrorNoDevice;
      case CUDA_ERROR_INVALID_DEVICE:
        return cudaErrorInvalidDevice;
      case CUDA_ERROR_INVALID_CONTEXT:
        return cudaErrorDeviceUninitialized;
      case CUDA_ERROR_INVALID_HANDLE:
        return cudaErrorInvalidResourceHandle;
      case CUDA_ERROR_ILLEGAL_STATE:
        return cudaErrorIllegalState;
      case CUDA_ERROR_NOT_PERMITTED:
        return cudaErrorNotPermitted;
      case CUDA_ERROR_NOT_SUPPORTED:
        return cudaErrorNotSupported;
      case CUDA_ERROR_UNKNOWN:
        return cudaErrorUnknown;
      default:
        // 其余码：数值逐个相同（本批实测含 101 / 400 / 801）→ 直转。
        return static_cast<cudaError_t>(static_cast<int>(result));
    }
  }();
  ::opencuda::error::SetThreadLastError(oc_mapped_);
  return oc_mapped_;
}

// ════════════════════════════════════════════════════════════════════════════
// 布局与枚举钉死（换 CUDA 版本时若漂了，编译期就报错）
// ════════════════════════════════════════════════════════════════════════════

static_assert(std::is_same<cudaStream_t, CUstream>::value,
              "cudaStream_t 必须就是 CUstream（同一个不透明指针类型）");
static_assert(sizeof(CUdeviceptr) == sizeof(void*),
              "CUdeviceptr 与 void* 必须同宽（否则指针数组转换会丢字节）");
static_assert(std::is_same<CUdevice, int>::value, "CUdevice 必须就是 int");
static_assert(sizeof(enum cudaMemoryAdvise) == sizeof(CUmem_advise),
              "建议枚举必须同宽（非法值才能原样透传给驱动判定）");
static_assert(sizeof(enum cudaMemRangeAttribute) == sizeof(CUmem_range_attribute),
              "范围属性枚举必须同宽");
static_assert(sizeof(enum cudaMemcpySrcAccessOrder) == sizeof(CUmemcpySrcAccessOrder),
              "源访问顺序枚举必须同宽");

// ── `cudaMemLocation` ↔ `CUmemLocation`（实测 sizeof=8、type@0、id@4）───────
static_assert(sizeof(cudaMemLocation) == sizeof(CUmemLocation),
              "cudaMemLocation 与 CUmemLocation 必须同尺寸");
static_assert(alignof(cudaMemLocation) == alignof(CUmemLocation),
              "cudaMemLocation 与 CUmemLocation 必须同对齐");
static_assert(offsetof(cudaMemLocation, type) == offsetof(CUmemLocation, type),
              "cudaMemLocation.type 偏移必须一致");
static_assert(offsetof(cudaMemLocation, id) == offsetof(CUmemLocation, id),
              "cudaMemLocation.id 偏移必须一致");

static_assert(static_cast<int>(cudaMemLocationTypeInvalid) == static_cast<int>(CU_MEM_LOCATION_TYPE_INVALID),
              "位置类型 Invalid 的枚举值必须一致");
static_assert(static_cast<int>(cudaMemLocationTypeNone) == static_cast<int>(CU_MEM_LOCATION_TYPE_NONE),
              "位置类型 None 的枚举值必须一致");
static_assert(static_cast<int>(cudaMemLocationTypeDevice) == static_cast<int>(CU_MEM_LOCATION_TYPE_DEVICE),
              "位置类型 Device 的枚举值必须一致");
static_assert(static_cast<int>(cudaMemLocationTypeHost) == static_cast<int>(CU_MEM_LOCATION_TYPE_HOST),
              "位置类型 Host 的枚举值必须一致");
static_assert(static_cast<int>(cudaMemLocationTypeHostNuma) == static_cast<int>(CU_MEM_LOCATION_TYPE_HOST_NUMA),
              "位置类型 HostNuma 的枚举值必须一致");
static_assert(static_cast<int>(cudaMemLocationTypeHostNumaCurrent) ==
                  static_cast<int>(CU_MEM_LOCATION_TYPE_HOST_NUMA_CURRENT),
              "位置类型 HostNumaCurrent 的枚举值必须一致");

// ── `cudaMemoryAdvise` ↔ `CUmem_advise`（1..6，文件头 §五.1）────────────────
static_assert(static_cast<int>(cudaMemAdviseSetReadMostly) == static_cast<int>(CU_MEM_ADVISE_SET_READ_MOSTLY),
              "建议 SetReadMostly 的枚举值必须一致");
static_assert(static_cast<int>(cudaMemAdviseUnsetReadMostly) == static_cast<int>(CU_MEM_ADVISE_UNSET_READ_MOSTLY),
              "建议 UnsetReadMostly 的枚举值必须一致");
static_assert(static_cast<int>(cudaMemAdviseSetPreferredLocation) ==
                  static_cast<int>(CU_MEM_ADVISE_SET_PREFERRED_LOCATION),
              "建议 SetPreferredLocation 的枚举值必须一致");
static_assert(static_cast<int>(cudaMemAdviseUnsetPreferredLocation) ==
                  static_cast<int>(CU_MEM_ADVISE_UNSET_PREFERRED_LOCATION),
              "建议 UnsetPreferredLocation 的枚举值必须一致");
static_assert(static_cast<int>(cudaMemAdviseSetAccessedBy) == static_cast<int>(CU_MEM_ADVISE_SET_ACCESSED_BY),
              "建议 SetAccessedBy 的枚举值必须一致");
static_assert(static_cast<int>(cudaMemAdviseUnsetAccessedBy) == static_cast<int>(CU_MEM_ADVISE_UNSET_ACCESSED_BY),
              "建议 UnsetAccessedBy 的枚举值必须一致");

// ── `cudaMemRangeAttribute` ↔ `CUmem_range_attribute`（1..8，文件头 §五.2）──
static_assert(static_cast<int>(cudaMemRangeAttributeReadMostly) ==
                  static_cast<int>(CU_MEM_RANGE_ATTRIBUTE_READ_MOSTLY),
              "范围属性 ReadMostly 的枚举值必须一致");
static_assert(static_cast<int>(cudaMemRangeAttributePreferredLocation) ==
                  static_cast<int>(CU_MEM_RANGE_ATTRIBUTE_PREFERRED_LOCATION),
              "范围属性 PreferredLocation 的枚举值必须一致");
static_assert(static_cast<int>(cudaMemRangeAttributeAccessedBy) ==
                  static_cast<int>(CU_MEM_RANGE_ATTRIBUTE_ACCESSED_BY),
              "范围属性 AccessedBy 的枚举值必须一致");
static_assert(static_cast<int>(cudaMemRangeAttributeLastPrefetchLocation) ==
                  static_cast<int>(CU_MEM_RANGE_ATTRIBUTE_LAST_PREFETCH_LOCATION),
              "范围属性 LastPrefetchLocation 的枚举值必须一致");
static_assert(static_cast<int>(cudaMemRangeAttributePreferredLocationType) ==
                  static_cast<int>(CU_MEM_RANGE_ATTRIBUTE_PREFERRED_LOCATION_TYPE),
              "范围属性 PreferredLocationType 的枚举值必须一致");
static_assert(static_cast<int>(cudaMemRangeAttributePreferredLocationId) ==
                  static_cast<int>(CU_MEM_RANGE_ATTRIBUTE_PREFERRED_LOCATION_ID),
              "范围属性 PreferredLocationId 的枚举值必须一致");
static_assert(static_cast<int>(cudaMemRangeAttributeLastPrefetchLocationType) ==
                  static_cast<int>(CU_MEM_RANGE_ATTRIBUTE_LAST_PREFETCH_LOCATION_TYPE),
              "范围属性 LastPrefetchLocationType 的枚举值必须一致");
static_assert(static_cast<int>(cudaMemRangeAttributeLastPrefetchLocationId) ==
                  static_cast<int>(CU_MEM_RANGE_ATTRIBUTE_LAST_PREFETCH_LOCATION_ID),
              "范围属性 LastPrefetchLocationId 的枚举值必须一致");

// ── `cudaMemcpyAttributes` ↔ `CUmemcpyAttributes`（实测 sizeof=24、0/4/12/20）─
static_assert(sizeof(cudaMemcpyAttributes) == sizeof(CUmemcpyAttributes),
              "cudaMemcpyAttributes 与 CUmemcpyAttributes 必须同尺寸");
static_assert(alignof(cudaMemcpyAttributes) == alignof(CUmemcpyAttributes),
              "cudaMemcpyAttributes 与 CUmemcpyAttributes 必须同对齐");
static_assert(offsetof(cudaMemcpyAttributes, srcAccessOrder) == offsetof(CUmemcpyAttributes, srcAccessOrder),
              "srcAccessOrder 偏移必须一致");
static_assert(offsetof(cudaMemcpyAttributes, srcLocHint) == offsetof(CUmemcpyAttributes, srcLocHint),
              "srcLocHint 偏移必须一致");
static_assert(offsetof(cudaMemcpyAttributes, dstLocHint) == offsetof(CUmemcpyAttributes, dstLocHint),
              "dstLocHint 偏移必须一致");
static_assert(offsetof(cudaMemcpyAttributes, flags) == offsetof(CUmemcpyAttributes, flags),
              "flags 偏移必须一致");
static_assert(sizeof(cudaMemcpyAttributes::flags) == sizeof(unsigned int),
              "cudaMemcpyAttributes.flags 必须是 4 字节（驱动也是 unsigned int）");

static_assert(static_cast<int>(cudaMemcpySrcAccessOrderInvalid) ==
                  static_cast<int>(CU_MEMCPY_SRC_ACCESS_ORDER_INVALID),
              "源访问顺序 Invalid 的枚举值必须一致");
static_assert(static_cast<int>(cudaMemcpySrcAccessOrderStream) ==
                  static_cast<int>(CU_MEMCPY_SRC_ACCESS_ORDER_STREAM),
              "源访问顺序 Stream 的枚举值必须一致");
static_assert(static_cast<int>(cudaMemcpySrcAccessOrderDuringApiCall) ==
                  static_cast<int>(CU_MEMCPY_SRC_ACCESS_ORDER_DURING_API_CALL),
              "源访问顺序 DuringApiCall 的枚举值必须一致");
static_assert(static_cast<int>(cudaMemcpySrcAccessOrderAny) ==
                  static_cast<int>(CU_MEMCPY_SRC_ACCESS_ORDER_ANY),
              "源访问顺序 Any 的枚举值必须一致");
static_assert(static_cast<int>(cudaMemcpySrcAccessOrderMax) ==
                  static_cast<int>(CU_MEMCPY_SRC_ACCESS_ORDER_MAX),
              "源访问顺序 Max 的枚举值必须一致");
static_assert(static_cast<int>(cudaMemcpyFlagDefault) == static_cast<int>(CU_MEMCPY_FLAG_DEFAULT),
              "拷贝标志 Default 的枚举值必须一致");
static_assert(static_cast<int>(cudaMemcpyFlagPreferOverlapWithCompute) ==
                  static_cast<int>(CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE),
              "拷贝标志 PreferOverlapWithCompute 的枚举值必须一致");

// ── ABI 守卫：我们 13 个入口的**参数类型**必须与官方声明逐字一致 ────────────
//
// 「我们的参数类型 == 官方声明的参数类型」→ 抄错字段就是**编译错误**，
// 不会变成静默的 ABI 漂移（AGENTS.md §7.3「ABI 稳定优先于功能丰富」）。
static_assert(std::is_same<decltype(&::cudaMemcpyBatchAsync),
                           cudaError_t (*)(void* const*, const void* const*, const size_t*, size_t,
                                           struct cudaMemcpyAttributes*, size_t*, size_t, cudaStream_t)>::value,
              "cudaMemcpyBatchAsync 的参数类型必须与官方声明（cuda_runtime_api.h:6435）逐字一致");
static_assert(std::is_same<decltype(&::cudaMemPrefetchAsync),
                           cudaError_t (*)(const void*, size_t, struct cudaMemLocation, unsigned int,
                                           cudaStream_t)>::value,
              "cudaMemPrefetchAsync 的参数类型必须与官方声明（cuda_runtime_api.h:7152）逐字一致");
static_assert(std::is_same<decltype(&::cudaMemPrefetchBatchAsync),
                           cudaError_t (*)(void**, size_t*, size_t, struct cudaMemLocation*, size_t*, size_t,
                                           unsigned long long, cudaStream_t)>::value,
              "cudaMemPrefetchBatchAsync 的参数类型必须与官方声明（cuda_runtime_api.h:7193）逐字一致");
static_assert(std::is_same<decltype(&::cudaMemDiscardBatchAsync),
                           cudaError_t (*)(void**, size_t*, size_t, unsigned long long, cudaStream_t)>::value,
              "cudaMemDiscardBatchAsync 的参数类型必须与官方声明（cuda_runtime_api.h:7226）逐字一致");
static_assert(std::is_same<decltype(&::cudaMemDiscardAndPrefetchBatchAsync),
                           cudaError_t (*)(void**, size_t*, size_t, struct cudaMemLocation*, size_t*, size_t,
                                           unsigned long long, cudaStream_t)>::value,
              "cudaMemDiscardAndPrefetchBatchAsync 的参数类型必须与官方声明（cuda_runtime_api.h:7274）逐字一致");
static_assert(std::is_same<decltype(&::cudaMemAdvise),
                           cudaError_t (*)(const void*, size_t, enum cudaMemoryAdvise,
                                           struct cudaMemLocation)>::value,
              "cudaMemAdvise 的参数类型必须与官方声明（cuda_runtime_api.h:7399）逐字一致");
static_assert(std::is_same<decltype(&::cudaMemRangeGetAttribute),
                           cudaError_t (*)(void*, size_t, enum cudaMemRangeAttribute, const void*,
                                           size_t)>::value,
              "cudaMemRangeGetAttribute 的参数类型必须与官方声明（cuda_runtime_api.h:7481）逐字一致");
static_assert(std::is_same<decltype(&::cudaMemRangeGetAttributes),
                           cudaError_t (*)(void**, size_t*, enum cudaMemRangeAttribute*, size_t, const void*,
                                           size_t)>::value,
              "cudaMemRangeGetAttributes 的参数类型必须与官方声明（cuda_runtime_api.h:7524）逐字一致");

// 5 个变体的类型必须与对应基名**完全相同**（官方只是 `#define` 改名）。
static_assert(std::is_same<decltype(&::cudaMemcpyBatchAsync_ptsz), decltype(&::cudaMemcpyBatchAsync)>::value,
              "cudaMemcpyBatchAsync_ptsz 的参数类型必须与基名逐字相同");
static_assert(std::is_same<decltype(&::cudaMemPrefetchAsync_ptsz), decltype(&::cudaMemPrefetchAsync)>::value,
              "cudaMemPrefetchAsync_ptsz 的参数类型必须与基名逐字相同");
static_assert(std::is_same<decltype(&::cudaMemPrefetchBatchAsync_ptsz), decltype(&::cudaMemPrefetchBatchAsync)>::value,
              "cudaMemPrefetchBatchAsync_ptsz 的参数类型必须与基名逐字相同");
static_assert(std::is_same<decltype(&::cudaMemDiscardBatchAsync_ptsz), decltype(&::cudaMemDiscardBatchAsync)>::value,
              "cudaMemDiscardBatchAsync_ptsz 的参数类型必须与基名逐字相同");
static_assert(std::is_same<decltype(&::cudaMemDiscardAndPrefetchBatchAsync_ptsz),
                           decltype(&::cudaMemDiscardAndPrefetchBatchAsync)>::value,
              "cudaMemDiscardAndPrefetchBatchAsync_ptsz 的参数类型必须与基名逐字相同");

// ── 参数翻译 ────────────────────────────────────────────────────────────────

// runtime 的流句柄 → 驱动的流句柄（**基名**用：默认流 = legacy 默认流，SA-0031）。
//
// ⚠ 只用于**预取 / 丢弃**族。`cudaMemcpyBatchAsync` **不用**这个函数：
//   实测官方对它的 stream == 0 返回 1，与驱动对 CU_STREAM_DEFAULT 的行为一致
//   → 原样透传（文件头 §二.1）。
CUstream ToDriverStream(cudaStream_t stream) {
  if (stream == nullptr) {
    return CU_STREAM_LEGACY;
  }
  if (stream == reinterpret_cast<cudaStream_t>(CU_STREAM_LEGACY)) {
    return CU_STREAM_LEGACY;
  }
  if (stream == reinterpret_cast<cudaStream_t>(CU_STREAM_PER_THREAD)) {
    return CU_STREAM_PER_THREAD;
  }
  return reinterpret_cast<CUstream>(stream);
}

// runtime 的位置 → 驱动的位置（**逐字段搬**，不 reinterpret：换版本时布局会漂，
// 逐字段 + 上面的 static_assert 才既安全又能编译期发现漂移）。
CUmemLocation ToDriverLocation(const struct cudaMemLocation& in) {
  CUmemLocation out;
  std::memset(&out, 0, sizeof(out));
  out.type = static_cast<CUmemLocationType>(static_cast<int>(in.type));
  out.id = in.id;
  return out;
}

// 指针数组换类型：`void*` 数组 ↔ `CUdeviceptr` 数组。
//
// ⚠ 两侧**同宽**（上面 static_assert：sizeof(CUdeviceptr) == sizeof(void*)），
//   官方 runtime 也是把调用方的数组直接交给驱动（实测驱动**不改写**这些数组）。
//   我们**不复制**：`count` 是调用方给的，可能荒谬（SIZE_MAX）→ 自己按长度复制
//   会在「数组为 NULL 但 count 很大」的组合上崩，而官方不崩。
CUdeviceptr* ToDriverPtrArray(void* const* arr) {
  return reinterpret_cast<CUdeviceptr*>(const_cast<void**>(arr));  // NOLINT
}

// 源指针数组（`const void* const*`）同上：先去掉「元素是 const 指针」这一层，
// 再去掉「数组本身是 const 指针」这一层。驱动侧的原型不带 const（v1 还有个
// `failIdx` 出参，见文件头 §三.1），官方 runtime 也是把调用方的数组直接交给它。
CUdeviceptr* ToDriverSrcPtrArray(const void* const* arr) {
  return reinterpret_cast<CUdeviceptr*>(
      const_cast<void**>(const_cast<void* const*>(arr)));  // NOLINT
}

// 属性数组换类型：`cudaMemcpyAttributes[]` ↔ `CUmemcpyAttributes[]`。
//
// ⚠ 上面用 sizeof / alignof / offsetof 把两侧布局**逐个钉死**，换 CUDA 版本时
//   布局漂了会编译报错 → 这里换指针类型是安全的，且同样**不复制**
//   （`numAttrs` 可能是荒谬值，复制会越界；`attrs == NULL && numAttrs == 0`
//    这类组合也必须原样交给驱动判定，实测官方返回 1）。
CUmemcpyAttributes* ToDriverAttributesArray(struct cudaMemcpyAttributes* attrs) {
  return reinterpret_cast<CUmemcpyAttributes*>(attrs);  // NOLINT
}

// 位置数组换类型（同上，`cudaMemLocation` ↔ `CUmemLocation` 布局已钉死）。
CUmemLocation* ToDriverLocationArray(struct cudaMemLocation* locations) {
  return reinterpret_cast<CUmemLocation*>(locations);  // NOLINT
}

// ── 观测钩子的计数 ──────────────────────────────────────────────────────────
std::atomic<uint64_t>& LocalCallCounter() {
  static std::atomic<uint64_t>* counter = new std::atomic<uint64_t>(0);
  return *counter;
}

}  // namespace

namespace opencuda {
namespace cudart {

uint64_t UvmBatchLocalCallCount() {
  return LocalCallCounter().load(std::memory_order_relaxed);
}

}  // namespace cudart
}  // namespace opencuda

// ── C 链接的观测钩子（版本脚本只导出 `cuda*` / `__cuda*` / `opencuda_*`）────
//
// ⚠ 这个名字不以 `cuda` / `__cuda` / `cublas` / `cublasLt` / `cudnn` 开头
//   → tools/forward/gen_forwarders.py 的 library_of_symbol() 认不出它
//   → 不会被误当成「已实现的 CUDA 符号」。
extern "C" unsigned long long opencuda_cudart_uvm_batch_local_count(void) {
  return static_cast<unsigned long long>(LocalCallCounter().load(std::memory_order_relaxed));
}

// ════════════════════════════════════════════════════════════════════════════
// 13 个公开入口
//
// ⚠️ **每个入口都先调 `::opencuda::common::EnsureDriverInitialized()`**
//    （SA-0039 立的规矩，修 ISSUE-0001）：官方 runtime 会**惰性**初始化驱动；
//    我们直连驱动 → 若某符号是进程的第一个 CUDA 调用，驱动还没初始化 →
//    会返回 3（CUDA_ERROR_NOT_INITIALIZED），而官方返回业务错误码。
//
// ⚠️ 签名**写在一行**（gen_forwarders.py 的自动扫描要认出它是「已实现的强定义」）。
// ════════════════════════════════════════════════════════════════════════════

// ── cudaMemAdvise ───────────────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:7399）：给一段托管内存设置建议（advice）。
// 实测（§六.1）：非托管指针 + Device/Host/Invalid → 1；
// advice ∈ {3,5,6} 且 location={Device,..} → **101**；
// location.type ∈ {HostNuma, HostNumaCurrent} → **0**（连 NULL 指针也是）；
// `location` 是**按值**传的（与驱动的 `CUmemLocation` 同布局）。
extern "C" cudaError_t cudaMemAdvise(const void* devPtr, size_t count, enum cudaMemoryAdvise advice, struct cudaMemLocation location) {
  OPENCUDA_RECORD_LOCAL(cudaMemAdvise);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverUvmBatchApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.mem_advise(reinterpret_cast<CUdeviceptr>(devPtr), count,
                                    static_cast<CUmem_advise>(static_cast<int>(advice)),
                                    ToDriverLocation(location)));
}

// ── cudaMemRangeGetAttribute ────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:7481）：查询一段托管内存范围的单个属性。
// 实测（§六.3）：本机全部返回 1，且 `data` **不被改写** → 出参**原样透传**，
// 不复制、不中转（「官方不写出的出参我们也不写」自动成立）。
extern "C" cudaError_t cudaMemRangeGetAttribute(void* data, size_t dataSize, enum cudaMemRangeAttribute attribute, const void* devPtr, size_t count) {
  OPENCUDA_RECORD_LOCAL(cudaMemRangeGetAttribute);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverUvmBatchApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.mem_range_get_attribute(data, dataSize,
                                                 static_cast<CUmem_range_attribute>(static_cast<int>(attribute)),
                                                 reinterpret_cast<CUdeviceptr>(devPtr), count));
}

// ── cudaMemRangeGetAttributes ───────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:7524）：一次查询多个属性。
// ⚠ 三个数组（`data` / `dataSizes` / `attributes`）全部**原样透传**：
//   实测官方对 `numAttributes == 0`、任一数组为 NULL 都只返回 1 且不改写任何东西。
extern "C" cudaError_t cudaMemRangeGetAttributes(void** data, size_t* dataSizes, enum cudaMemRangeAttribute* attributes, size_t numAttributes, const void* devPtr, size_t count) {
  OPENCUDA_RECORD_LOCAL(cudaMemRangeGetAttributes);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverUvmBatchApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // `attributes` 是指针 → 枚举逐个相同（上面 static_assert）→ 指针可以直接换类型。
  return ToCudaError(api.mem_range_get_attributes(
      data, dataSizes, reinterpret_cast<CUmem_range_attribute*>(attributes), numAttributes,
      reinterpret_cast<CUdeviceptr>(devPtr), count));
}

// ── cudaMemPrefetchAsync ────────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:7152，`stream __dv(0)`）：把托管内存搬到 location。
// 实测（§六.2）：本机（无 UVM）任何入参组合都是 1 → 校验顺序测不出来；
// 参数**原样透传**（含 `flags`：官方不校验「保留字段必须为 0」，实测 flags=1 与
// 0x80000000 也是 1，与驱动一致）→ 有 UVM 的机器上行为与官方一致。
extern "C" cudaError_t cudaMemPrefetchAsync(const void* devPtr, size_t count, struct cudaMemLocation location, unsigned int flags, cudaStream_t stream) {
  OPENCUDA_RECORD_LOCAL(cudaMemPrefetchAsync);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverUvmBatchApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.mem_prefetch_async(reinterpret_cast<CUdeviceptr>(devPtr), count,
                                            ToDriverLocation(location), flags, ToDriverStream(stream)));
}

// ── cudaMemPrefetchAsync_ptsz ───────────────────────────────────────────────
//
// 与基名的唯一差别：stream == cudaStreamDefault(0) 解释为 **per-thread** 默认流
// （SA-0034 的实测规则；本符号本机测不出差异，见文件头 §八）。
extern "C" cudaError_t cudaMemPrefetchAsync_ptsz(const void* devPtr, size_t count, struct cudaMemLocation location, unsigned int flags, cudaStream_t stream) {
  OPENCUDA_RECORD_LOCAL(cudaMemPrefetchAsync_ptsz);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverUvmBatchApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.mem_prefetch_async(reinterpret_cast<CUdeviceptr>(devPtr), count,
                                            ToDriverLocation(location), flags,
                                            ToDriverStream(::opencuda::cudart::TranslateDefaultStream(stream))));
}

// ── cudaMemPrefetchBatchAsync ───────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:7193）：一批预取 + 若干「位置分组」下标。
// 实测（§六.5）：本机**全部**返回 1（无 UVM），两侧逐个相同；不段错误。
// ⚠ 三个数组（`dptrs` / `sizes` / `prefetchLocs` / `prefetchLocIdxs`）**原样透传**
//   —— 不复制、不算长度：`count == 0` 与「数组为 NULL」的判定是驱动的事，
//   我们自己数长度就会在 `numPrefetchLocs` 与数组不一致时与官方分叉。
extern "C" cudaError_t cudaMemPrefetchBatchAsync(void** dptrs, size_t* sizes, size_t count, struct cudaMemLocation* prefetchLocs, size_t* prefetchLocIdxs, size_t numPrefetchLocs, unsigned long long flags, cudaStream_t stream) {
  OPENCUDA_RECORD_LOCAL(cudaMemPrefetchBatchAsync);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverUvmBatchApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.mem_prefetch_batch_async(
      ToDriverPtrArray(dptrs), sizes, count,
      ToDriverLocationArray(prefetchLocs), prefetchLocIdxs, numPrefetchLocs, flags,
      ToDriverStream(stream)));
}

// ── cudaMemPrefetchBatchAsync_ptsz ──────────────────────────────────────────
extern "C" cudaError_t cudaMemPrefetchBatchAsync_ptsz(void** dptrs, size_t* sizes, size_t count, struct cudaMemLocation* prefetchLocs, size_t* prefetchLocIdxs, size_t numPrefetchLocs, unsigned long long flags, cudaStream_t stream) {
  OPENCUDA_RECORD_LOCAL(cudaMemPrefetchBatchAsync_ptsz);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverUvmBatchApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.mem_prefetch_batch_async(
      ToDriverPtrArray(dptrs), sizes, count,
      ToDriverLocationArray(prefetchLocs), prefetchLocIdxs, numPrefetchLocs, flags,
      ToDriverStream(::opencuda::cudart::TranslateDefaultStream(stream))));
}

// ── cudaMemDiscardBatchAsync ────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:7226）：丢弃托管范围的物理副本（只保留虚拟映射）。
// 实测（§六.5）：本机**全部**返回 1 → 「页真的被丢弃」无法验证（§七.4）。
extern "C" cudaError_t cudaMemDiscardBatchAsync(void** dptrs, size_t* sizes, size_t count, unsigned long long flags, cudaStream_t stream) {
  OPENCUDA_RECORD_LOCAL(cudaMemDiscardBatchAsync);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverUvmBatchApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.mem_discard_batch_async(ToDriverPtrArray(dptrs), sizes, count,
                                                 flags, ToDriverStream(stream)));
}

// ── cudaMemDiscardBatchAsync_ptsz ───────────────────────────────────────────
extern "C" cudaError_t cudaMemDiscardBatchAsync_ptsz(void** dptrs, size_t* sizes, size_t count, unsigned long long flags, cudaStream_t stream) {
  OPENCUDA_RECORD_LOCAL(cudaMemDiscardBatchAsync_ptsz);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverUvmBatchApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.mem_discard_batch_async(ToDriverPtrArray(dptrs), sizes, count, flags,
                                                 ToDriverStream(::opencuda::cudart::TranslateDefaultStream(stream))));
}

// ── cudaMemDiscardAndPrefetchBatchAsync ─────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:7274）：丢弃 + 预取，语义等价于「先 Discard 再 Prefetch」
// 但更省（cuda_runtime_api.h:7236-7239）。
extern "C" cudaError_t cudaMemDiscardAndPrefetchBatchAsync(void** dptrs, size_t* sizes, size_t count, struct cudaMemLocation* prefetchLocs, size_t* prefetchLocIdxs, size_t numPrefetchLocs, unsigned long long flags, cudaStream_t stream) {
  OPENCUDA_RECORD_LOCAL(cudaMemDiscardAndPrefetchBatchAsync);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverUvmBatchApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.mem_discard_and_prefetch_batch_async(
      ToDriverPtrArray(dptrs), sizes, count,
      ToDriverLocationArray(prefetchLocs), prefetchLocIdxs, numPrefetchLocs, flags,
      ToDriverStream(stream)));
}

// ── cudaMemDiscardAndPrefetchBatchAsync_ptsz ────────────────────────────────
extern "C" cudaError_t cudaMemDiscardAndPrefetchBatchAsync_ptsz(void** dptrs, size_t* sizes, size_t count, struct cudaMemLocation* prefetchLocs, size_t* prefetchLocIdxs, size_t numPrefetchLocs, unsigned long long flags, cudaStream_t stream) {
  OPENCUDA_RECORD_LOCAL(cudaMemDiscardAndPrefetchBatchAsync_ptsz);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverUvmBatchApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.mem_discard_and_prefetch_batch_async(
      ToDriverPtrArray(dptrs), sizes, count,
      ToDriverLocationArray(prefetchLocs), prefetchLocIdxs, numPrefetchLocs, flags,
      ToDriverStream(::opencuda::cudart::TranslateDefaultStream(stream))));
}

// ── cudaMemcpyBatchAsync ────────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:6435）：一批 D2D / H2D / D2H 拷贝。
// ⚠ 驱动侧必须用 **`cuMemcpyBatchAsync_v2`**（v1 多一个 `size_t *failIdx`，
//   runtime 侧没有这个出参 → 官方也是走 v2，见文件头 §三.1）。
// ⚠ `stream` **原样透传**（不做 0 → CU_STREAM_LEGACY 的映射）：实测官方
//   对 stream=0 与 legacy 都返回 1，与驱动对 CU_STREAM_DEFAULT / CU_STREAM_LEGACY
//   的行为逐个相同（文件头 §二.1）。
// ⚠ `sizes` 去掉 const 透传：实测驱动**不改写**它（调用后仍是原值）。
extern "C" cudaError_t cudaMemcpyBatchAsync(void* const* dsts, const void* const* srcs, const size_t* sizes, size_t count, struct cudaMemcpyAttributes* attrs, size_t* attrsIdxs, size_t numAttrs, cudaStream_t stream) {
  OPENCUDA_RECORD_LOCAL(cudaMemcpyBatchAsync);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverUvmBatchApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.memcpy_batch_async(
      ToDriverPtrArray(dsts), ToDriverSrcPtrArray(srcs),
      const_cast<size_t*>(sizes), count,
      ToDriverAttributesArray(attrs), attrsIdxs, numAttrs,
      reinterpret_cast<CUstream>(stream)));
}

// ── cudaMemcpyBatchAsync_ptsz ──────────────────────────────────────────────
//
// ⚠ 实测：`_ptsz` 与基名在 stream = 0 / legacy / per-thread 三种取值上**返回码
//   逐个相同**（1 / 1 / 0）→ 官方**没有**把 0 翻译成 per-thread（文件头 §二.2）。
//   所以这里**不调** `TranslateDefaultStream`，走与基名完全相同的路径。
extern "C" cudaError_t cudaMemcpyBatchAsync_ptsz(void* const* dsts, const void* const* srcs, const size_t* sizes, size_t count, struct cudaMemcpyAttributes* attrs, size_t* attrsIdxs, size_t numAttrs, cudaStream_t stream) {
  OPENCUDA_RECORD_LOCAL(cudaMemcpyBatchAsync_ptsz);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverUvmBatchApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.memcpy_batch_async(
      ToDriverPtrArray(dsts), ToDriverSrcPtrArray(srcs),
      const_cast<size_t*>(sizes), count,
      ToDriverAttributesArray(attrs), attrsIdxs, numAttrs,
      reinterpret_cast<CUstream>(stream)));
}
