// OpenCuda · libcudart · runtime · 2D/3D memset + array 1D 拷贝这一族（9 个符号）
//
// 任务：T-m7-runtime-memset-array-copy · SA-0040
//
// 官方声明见 CUDA 13.0 的 `cuda_runtime_api.h`（只抄声明，不抄实现）。
// 本文件**不复写**那 9 条原型（理由见 runtime_memset_array.h）。
//
// ════════════════════════════════════════════════════════════════════════════
// 一、9 个符号各走哪条路（+ 为什么）
// ════════════════════════════════════════════════════════════════════════════
//
// | 符号 | 路线 | 驱动入口 |
// | --- | --- | --- |
// | cudaMemset2D            | 自研（驱动直通） | cuMemsetD2D8_v2 |
// | cudaMemset2DAsync       | 自研（驱动直通） | cuMemsetD2D8Async |
// | cudaMemset3D            | **自己拼** | 逐层 cuMemsetD2D8_v2 |
// | cudaMemset3DAsync       | **自己拼** | 逐层 cuMemsetD2D8Async |
// | cudaMemcpyToArray       | **自己拼** | 逐段 cuMemcpy2D_v2 |
// | cudaMemcpyFromArray     | **自己拼** | 逐段 cuMemcpy2D_v2 |
// | cudaMemcpyToArrayAsync  | **自己拼** | 逐段 cuMemcpy2DAsync_v2 |
// | cudaMemcpyFromArrayAsync| **自己拼** | 逐段 cuMemcpy2DAsync_v2 |
// | cudaMemcpyArrayToArray  | **自己拼** | 逐段 cuMemcpy2D_v2 |
//
// **9 个全部自研，0 个转发。**
//
// ── 1.1 为什么 2D memset 是「裸转发给驱动」而 3D memset 必须自己拼 ───────────
//
// 驱动**没有** 3D memset —— `libcuda.so.1` 的 memset 导出只有
// `cuMemsetD{8,16,32}` 与 `cuMemsetD2D{8,16,32}`（各带 `_v2` / `_v2_ptds` /
// `Async` / `Async_ptsz`），**没有任何 `cuMemsetD3D*`**（实测 `nm -D`）。
//
// 2D memset 则是**驱动单独就能复现官方的全部行为**（实测逐条对照，见 §二.1），
// 包括「width 或 height 为 0 → 直接返回 0（连 devPtr == NULL 都不查）」这条
// 短路 —— 所以我们**不加任何自己的校验**，把参数原样交给驱动。
//
// ── 1.2 ⚠️ 2D memset 的版本后缀**不对称**（任务书 §8.3，实测复核通过）
//
//   * `cuMemsetD2D8_v2`     —— 基名 `cuMemsetD2D8` 是 **v1**（`unsigned int`
//     字段）→ **必须** dlsym `_v2`（`size_t` 字段）。
//   * `cuMemsetD2D8Async`   —— **没有 `_v2`**（只有基名 + `_ptsz`）。
//   实测 `nm -D --defined-only libcuda.so.1 | grep cuMemsetD2D8`：
//     cuMemsetD2D8 / cuMemsetD2D8_v2 / cuMemsetD2D8_v2_ptds
//     cuMemsetD2D8Async / cuMemsetD2D8Async_ptsz
//
// ── 1.3 为什么 5 个 array 拷贝必须「自己拼」而不是用驱动的专用 1D 函数 ──────
//
// 驱动的专用函数是 `cuMemcpyHtoA_v2` / `cuMemcpyAtoH_v2` / `cuMemcpyAtoA_v2` /
// `cuMemcpyDtoA_v2` / `cuMemcpyAtoD_v2`（+ `cuMemcpyHtoAAsync_v2` /
// `cuMemcpyAtoHAsync_v2`，**没有** `cuMemcpyDtoAAsync` / `cuMemcpyAtoDAsync` /
// `cuMemcpyAtoAAsync`）。
//
// ⚠️ **它们在 2D array 上只认第一行**（实测，64×16 的 int8 array，rowBytes=64）：
//
//   | 驱动调用 | CUresult |
//   | --- | --- |
//   | `cuMemcpyHtoA_v2(arr, 0,   src, 16)` | 0 |
//   | `cuMemcpyHtoA_v2(arr, 1,   src, 16)` | 0 |
//   | `cuMemcpyHtoA_v2(arr, 4,   src, 16)` | 0 |
//   | `cuMemcpyHtoA_v2(arr, 63,  src, 16)` | **1**（63+16 > 64） |
//   | `cuMemcpyHtoA_v2(arr, 64,  src, 16)` | **1** |
//   | `cuMemcpyHtoA_v2(arr, 124, src, 16)` | **1** |
//   | `cuMemcpyHtoA_v2(arr, 0,   src, 64)` | 0 |
//   | `cuMemcpyHtoA_v2(arr, 0,   src, 1024)` | **1**（> rowBytes） |
//   | `cuMemcpyHtoA_v2(arr, 0,   src, 2000)` | **1** |
//
//   （`cuMemcpyAtoH_v2` / `cuMemcpyAtoA_v2` / `cuMemcpyDtoA_v2` /
//     `cuMemcpyAtoD_v2` 完全同规律；1D array（Height=0）则是正常的线性偏移。）
//
// 而**官方 runtime 的语义是「跨行线性」**（实测）：
//   `cudaMemcpyToArray(arr, wOffset=60, hOffset=1, src, count=16, H2D)`
//   → 写了**线性 124..139**（= 1×64 + 60 起，16 字节，**跨到下一行**），
//     字节值 = `src[0..15]`。
//
// → 专用 1D 函数表达不了这个语义 → **必须按行分段**。分段用
//   `cuMemcpy2D_v2`（`memorytype = ARRAY`）表达，实测**逐字节与官方一致**
//   （见 §四）。
//
// ⚠️ **`cuMemcpy2D_v2` 本身不会跨行**（实测：`dstX=60, dstY=1, Width=16,
//   Height=1` → **1**；`dstX=0, dstY=0, Width=65, Height=1` → **1**），
//   所以「分段」是我们自己做的，不是驱动做的。
//
// ════════════════════════════════════════════════════════════════════════════
// 二、官方行为实测（2026-12-04 · CUDA 13.0 · RTX 4070 Laptop sm_89 · 单卡）
// ════════════════════════════════════════════════════════════════════════════
//
// 每个场景都在**独立进程**里跑（一个段错误会带走同进程后面全部结果）。
//
// ── 2.1 cudaMemset2D / cudaMemset2DAsync ───────────────────────────────────
//
// 布局：pitch=96 / width=64 / height=4 / value=0xAB（先整块填 0xCD）。
//
// | 场景 | 官方 RC | 数据 | 驱动单独 RC |
// | --- | --- | --- | --- |
// | 正常（pitch=96, w=64, h=4） | 0 | 行内 256 字节置位；**padding 128 字节未动** | 0（同） |
// | `value = 0x1234` | 0 | 置的是 **0x34**（**截断到低 8 位**） | —— |
// | `value = -1` | 0 | 置的是 **0xFF** | —— |
// | `value = 256` | 0 | 置的是 **0x00** | —— |
// | `devPtr == NULL` | **1** | —— | 1 |
// | `pitch(8) < width(64)` | **1** | —— | 1 |
// | `pitch == width`（64） | 0 | 4×64 = 256 字节全置位 | —— |
// | `width == 0` | **0** | 什么都没写 | 0 |
// | `height == 0` | **0** | 什么都没写 | 0 |
// | `width == 0 && height == 0` | **0** | 什么都没写 | 0 |
// | `pitch == 0`（w=64,h=4） | **1** | —— | 1 |
// | `devPtr` 是宿主指针 | **1** | —— | 1 |
// | **`height == 1` 且 `pitch(8) < width(64)`** | **0** | 64 字节置位 | 0 |
// | **`height == 1` 且 `pitch == 0`** | **0** | 64 字节置位 | 0 |
//
// **校验顺序（每个符号都测了「两个参数同时非法」）**：
//
// | 两个同时非法 | 官方 RC | 结论 |
// | --- | --- | --- |
// | `devPtr == NULL` + `pitch < width` | 1 | 无法区分（都是 1） |
// | `devPtr == NULL` + `width == 0` | **0** | **width == 0 短路在 devPtr 检查之前** |
// | `devPtr == NULL` + `height == 0` | **0** | **height == 0 短路在 devPtr 检查之前** |
// | `pitch < width` + `width == 0` | **0** | **width == 0 短路在 pitch 检查之前** |
// | `devPtr == NULL` + `pitch == 0` | 1 | 都是 1 |
// | `devPtr == NULL` + `pitch < width` + `height == 1` | 1 | height==1 时不查 pitch，但 devPtr 仍查 |
//
// → **`width == 0 || height == 0` → 立刻返回 0**（连 devPtr / pitch 都不看）；
//   这一条**驱动自己就会做**（`cuMemsetD2D8_v2(NULL, 96, 0xAB, 0, 4)` → 0），
//   所以我们**不需要**自己实现这个短路 —— 直接把参数交给驱动即可。
//   （官方文档也写明 "pitch … (Unused if height is 1)"。）
//
// Async 与同步**逐条一致**；流取 legacy(0) / per-thread / 显式 legacy / 普通流
// 四种都返回 0 且数据相同。
//
// ── 2.2 cudaMemset3D / cudaMemset3DAsync ───────────────────────────────────
//
// 布局：`cudaMalloc3D(extent{64,4,2})` → pitch=512 / ysize=4 / xsize=64。
//
// | 场景 | 官方 RC | 数据 / 结论 |
// | --- | --- | --- |
// | `extent{64,4,2}` | 0 | 覆盖 64×4×2 = **512** 字节；**padding 与层间空隙未动** |
// | `extent{64,4,1}` | 0 | 256 字节 |
// | `value = 0x1234` / `-1` | 0 | **0x34** / **0xFF**（截断到低 8 位） |
// | `pitchedDevPtr.ptr == NULL` | **1** | —— |
// | `pitchedDevPtr.ptr` 是宿主指针 | **1** | —— |
// | `extent{0,0,0}` / `{0,4,2}` / `{64,0,2}` / `{64,4,0}` | **0** | 什么都没写 |
// | **`width == 0` + `ysize == 0`** | **0** | **width == 0 短路在 ysize 检查之前** |
// | `ysize == 0`（w=64,h=4,d=2） | **1** | —— |
// | `ysize == 0`（w=64,h=4,**d=1**） | **1** | 与 cudaMemcpy3D 不同（那里 d==1 时 ysize==0 合法） |
// | `ysize == 0`（w=64,**h=1**,**d=1**） | **1** | 即使 h==1&&d==1 也要查 ysize |
// | `ysize(2) < height(4)` | **1** | —— |
// | `ysize(8) > height(4)` | 0 | 层步进 = `pitch × ysize` = 4096（**不是** pitch × height） |
// | `ysize == 0 && height == 0` | **0** | `ysize >= height` 成立（0 >= 0）→ 循环里驱动回 0 |
// | `pitch(8) < width(64)` | **1** | —— |
// | `pitch == 0`（h=4,d=2） | **1** | —— |
// | `pitch == 0`（**h=1,d=2**） | **1** | **depth>1 时 pitch 一定要查** |
// | **`pitch == 0`（h=1,d=1）** | **0** | **h==1 && d==1 时 pitch 被忽略**（官方文档亦然） |
// | **`pitch(8) < width(64)`（h=1,d=1）** | **0** | 同上 |
// | `pitch(64) == width(64)` | 0 | —— |
// | `pitch(64) < xsize(128)` | 0 | **xsize 完全不参与校验** |
// | `pitch(32) >= width(16)`，xsize=128 | 0 | 判据是 `pitch >= extent.width` |
// | `xsize == 0` | 0 | **xsize 被完全忽略** |
// | `width(128) > xsize(64)` | 0 | **不校验 width ≤ xsize** |
// | `depth == 3`（层 2 落在分配之外） | **1** | 驱动对越界设备指针回 1（**不崩**） |
//
// **校验顺序**：
//
// | 两个同时非法 | 官方 RC | 结论 |
// | --- | --- | --- |
// | `ptr == NULL` + `extent{0,0,0}` | **0** | **width == 0 短路在 ptr 检查之前** |
// | `ptr == NULL` + `pitch < width` | 1 | 无法区分 |
// | `ptr == NULL` + `ysize == 0` | 1 | 无法区分 |
// | `pitch < width` + `extent{0,0,0}` | **0** | **width == 0 短路在 pitch 检查之前** |
//
// → **实现**：`width == 0` → 立刻 0；`ysize < height` → 1；
//   `!(height == 1 && depth == 1) && pitch < width` → 1；然后逐层调驱动。
//
// ── 2.3 5 个 array 拷贝的公共语义 ──────────────────────────────────────────
//
// **（a）偏移换算（§九.4 的结论）** —— 官方是**跨行线性**：
//
//   `linear = hOffset × rowBytes + wOffset`，其中
//   `rowBytes = arrayWidthInElements × elementSize`（**wOffset 的单位是字节**，
//   hOffset 的单位是行）。
//
//   实测（64×16 int8 array，rowBytes=64，src[i] = i+1）：
//     * `(w=60, h=1, count=16)` → 线性 **124..139**，字节 = `src[0..15]` ✅
//     * `(w=8,  h=3, count=16)` → 线性 **200..215** ✅
//     * `(w=60, h=0, count=68)` → 线性 **60..127**（跨两行）✅
//   实测（64×16 **float** array，rowBytes=**256**）：
//     * `(w=4,   h=1, count=8)` → 线性 **260..267** ✅
//     * `(w=252, h=1, count=8)` → 线性 **508..515**（跨行）✅
//   实测（64×16 **双通道 int8** array，rowBytes=**128**）：
//     * `(w=4, h=1, count=8)` → 线性 **132..139** ✅
//   → `rowBytes = Width × (desc.x+desc.y+desc.z+desc.w 位数 / 8)`，
//     位数为 0 的通道按 1 算（与 `cudaArrayGetInfo` 给的 `cudaChannelFormatDesc` 一致）。
//
//   **1D array（Height == 0）**：`rowBytes = Width × elemSize`，`rows = 1`。
//   **3D array（Depth > 1）**：**depth 被完全忽略** —— 只有第 0 层可寻址
//   （实测 64×16×2 的 array，`count = 2048`（整块）→ **1**；`count = 1024` → 0）。
//
// **（b）边界（实测，1 字节元素 rowBytes=64 / float rowBytes=256）**：
//
//   | 条件 | 官方 RC |
//   | --- | --- |
//   | `wOffset == rowBytes`（64 / 256） | **0**（等价于下一行第 0 列） |
//   | `wOffset == rowBytes + 1`（65 / 257） | **1** |
//   | `wOffset = 70 / 79 / 80 / 96 / 100 / 128 / 200`（> rowBytes） | **1** |
//   | `hOffset == height`（16） | **1** |
//   | `hOffset == height - 1`（15） | **0** |
//   | `hOffset = 100` | **1** |
//   | `linear + count == totalBytes`（刚好到末尾） | **0** |
//   | `linear + count == totalBytes + 1` | **1** |
//   | `(w=63, h=15, count=1)`（最后一个字节） | **0** |
//   | `(w=63, h=15, count=2)` | **1** |
//
//   → **`wOffset > rowBytes` → 1**（注意是 `>`，`==` 允许）；
//     **`hOffset >= rows` → 1**；**`linear + count > totalBytes` → 1**。
//
// **（c）校验顺序（每个符号都测了「两个参数同时非法」）**：
//
//   | 符号 | 两个同时非法 | 官方 RC | 结论 |
//   | --- | --- | --- | --- |
//   | ToArray | `count == 0` + `kind = H2H` | **0** | **count == 0 最先** |
//   | ToArray | `count == 0` + `dst == NULL` | **0** | 同上 |
//   | ToArray | `dst == NULL` + `kind = H2H` | **21** | **kind 在 dst 之前** |
//   | ToArray | `dst == NULL` + `kind = D2D` | **400** | dst 在 kind 之后 |
//   | ToArray | `dst == NULL` + `kind = 99` | **0** | **未知 kind 直接 0（不查 dst）** |
//   | ToArray | `dst == NULL` + `src == NULL` | **400** | **dst 在 src 之前** |
//   | ToArray | `dst == NULL` + `wOffset` 越界 | **400** | dst 在边界之前 |
//   | ToArray | `src == NULL` + `wOffset` 越界 | **1** | src 在边界之前 |
//   | ToArray | `src == NULL` + `kind = D2D` | **1** | src → 1 |
//   | FromArray | `count == 0` + `kind = H2H` | **0** | **count == 0 最先** |
//   | FromArray | `src == NULL` + `kind = H2H` | **21** | **kind 在 src 之前** |
//   | FromArray | `src == NULL` + `kind = D2H` | **400** | src 在 kind 之后 |
//   | FromArray | `src == NULL` + `count == 0` | **0** | count == 0 最先 |
//   | FromArray | `src == NULL` + `dst == NULL` | **400** | **src 在 dst 之前** |
//   | FromArray | `src == NULL` + `wOffset` 越界 | **400** | src 在边界之前 |
//   | FromArray | `dst == NULL` + `wOffset` 越界 | **1** | dst → 1 |
//   | ArrayToArray | `count == 0` + `kind = H2H` / `kind = 99` | **0** | **count == 0 最先** |
//   | ArrayToArray | `dst == NULL` + `kind = 99` | **21** | **kind 在 dst 之前** |
//   | ArrayToArray | `dst == NULL` + `kind = D2D` | **400** | dst 在 kind 之后 |
//   | ArrayToArray | `src == NULL` + `kind = 99` | **21** | kind 在 src 之前 |
//   | ArrayToArray | `dst == NULL` + `count == 0` | **0** | count == 0 最先 |
//   | ArrayToArray | `dst == NULL` + `src == NULL` | **400** | 都是 400 |
//   | ArrayToArray | `src == NULL` + `wOffset` 越界 | **400** | src 在边界之前 |
//
//   → **统一顺序**：`count == 0` → `kind` → **array 句柄 NULL(400)** →
//     **指针 NULL(1)** → 边界(1)。
//
// **（d）⚠️ kind 的三条「不对称」规则（实测，非常容易写错）**：
//
//   | 符号 | H2H(0) | H2D(1) | D2H(2) | D2D(3) | Default(4) | **未知（5/6/7/99/-1）** |
//   | --- | --- | --- | --- | --- | --- | --- |
//   | `cudaMemcpyToArray` | **21** | 继续 | **21** | 继续 | 继续 | **0（什么都不做！）** |
//   | `cudaMemcpyFromArray` | **21** | **21** | 继续 | 继续 | 继续 | **0（什么都不做！）** |
//   | `cudaMemcpyArrayToArray` | **21** | **21** | **21** | 继续 | 继续 | **21** |
//
//   ⚠️ **未知 kind 在 ToArray / FromArray 上返回 0 且什么都不做**
//   （实测：`n_nonzero == 0` / `n_changed == 0`），在 ArrayToArray 上返回 21。
//   这不是「报错」，是**静默 no-op** —— 照抄 SA-0032 的「kind 越界 → 21」会错。
//
//   规则：**array 所在的那一侧必须是 device**
//   （ToArray 要求目的侧是 device → H2D / D2D / Default；
//     FromArray 要求源侧是 device → D2H / D2D / Default；
//     ArrayToArray 两侧都是 device → 只接受 D2D / Default）。
//
// **（e）kind 决定用哪个驱动函数（**不能**按指针推断，除非 kind == Default）**：
//
//   | 符号 | kind | 驱动侧 | 实测（指针与 kind 不符时） |
//   | --- | --- | --- | --- |
//   | ToArray | H2D | 源 = **HOST**（`srcHost = src`） | 源是设备指针 → **0**（驱动接受 UVA 指针） |
//   | ToArray | D2D | 源 = **DEVICE**（`srcDevice = src`） | 源是宿主指针 → **1** |
//   | ToArray | Default | 按 `cuPointerGetAttribute` 推断 | 宿主 / 设备都 → 0 |
//   | FromArray | D2H | 目的 = **HOST**（`dstHost = dst`） | 目的是设备指针 → **0** |
//   | FromArray | D2D | 目的 = **DEVICE**（`dstDevice = dst`） | 目的是宿主指针 → **1** |
//   | FromArray | Default | 按指针推断 | 宿主 / 设备都 → 0 |
//   | ArrayToArray | D2D / Default | 两侧 ARRAY | —— |
//
//   ⚠️ **「kind 说是 DEVICE 但指针其实是宿主内存」→ 1**（不是 21）；
//     反过来「kind 说是 HOST 但指针其实是设备内存」→ **0**（驱动接受）。
//     → **必须信任 kind**，只有 Default 才推断。
//
// **（f）`count == 0` 永远返回 0**（连 kind 与 NULL 都不查）。
//
// **（g）ArrayToArray 的两侧偏移是各自独立的线性偏移**（实测）：
//   `(dst=(0,0), src=(60,1), count=64)` → dst 线性 0..63 = src 线性 124..187 ✅
//   `(dst=(60,1), src=(0,0), count=64)` → dst 线性 124..187 ✅
//   `(dst=(60,1), src=(30,2), count=64)` → dst 线性 124..187 ✅
//   `(dst=(0,0), src=(32,0), count=64)` → dst[0] = src[32] ✅
//   **两侧各自的 `wOffset <= rowBytes` / `hOffset < rows` / `linear+count <= total`
//   都要校验**（实测 `srcW=100` → 1；`srcH=16` → 1；`dstW=100` → 1；`dstH=16` → 1）。
//   **两个 array 的宽度 / 高度可以不同**（实测 dst 64 宽 / src 128 宽 → 0，
//   两侧各用自己的 rowBytes）。
//   **dst == src（同一个 array）** → 0，且重叠拷贝的结果与线性语义一致。
//
// **（h）Async 与同步逐条一致**；流取 legacy(0) / per-thread / 普通流都返回 0。
//   驱动侧**没有** `cuMemcpyDtoAAsync` / `cuMemcpyAtoDAsync` /
//   `cuMemcpyAtoAAsync` → device↔array 的 async 只能走 `cuMemcpy2DAsync_v2`
//   （实测官方在这种组合下返回 **0**，不是错误码）。
//
// ════════════════════════════════════════════════════════════════════════════
// 三、错误码映射
// ════════════════════════════════════════════════════════════════════════════
//
// 驱动的 CUresult 与 runtime 的 cudaError_t 在这一族可能返回的那些上**数值逐个
// 相同**（实测：驱动 1 → 官方 1；驱动 400 → 官方 400）。下面用 static_assert
// 把这件事变成**编译期事实**。
//
// ⚠️ **两个 runtime 专属的错误码由我们自己产生**（驱动里没有对应物）：
//   21 = cudaErrorInvalidMemcpyDirection ← array 变体的 kind 不合法
//   400 = cudaErrorInvalidResourceHandle ← array 句柄为 NULL

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <dlfcn.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>

#include "common/driver_init.h"
#include "common/last_error.h"
#include "libcudart/runtime/runtime_memset_array.h"
#include "opencuda/opencuda_forward_template.h"

namespace {

// ── 驱动 API 的函数指针类型（自己写，不依赖 cuda.h 的宏）──────────────────
//
// ⚠️ cuda.h 里 cuMemset* / cuMemcpy* 一批入口会被 __CUDA_API_PTSZ /
//    __CUDA_API_PTDS 改名（per-thread default stream 编译开关）。我们**自己写
//    类型 + 用字符串 dlsym**，就完全不受那些宏影响。
using DriverMemsetD2D8Fn = CUresult (*)(CUdeviceptr, size_t, unsigned char, size_t, size_t);
using DriverMemsetD2D8AsyncFn = CUresult (*)(CUdeviceptr, size_t, unsigned char, size_t, size_t,
                                             CUstream);
using DriverMemcpy2DFn = CUresult (*)(const CUDA_MEMCPY2D*);
using DriverMemcpy2DAsyncFn = CUresult (*)(const CUDA_MEMCPY2D*, CUstream);
using DriverPointerAttrFn = CUresult (*)(void*, CUpointer_attribute, CUdeviceptr);

struct DriverApi {
  DriverMemsetD2D8Fn memset_d2d8 = nullptr;
  DriverMemsetD2D8AsyncFn memset_d2d8_async = nullptr;
  DriverMemcpy2DFn memcpy2d = nullptr;
  DriverMemcpy2DAsyncFn memcpy2d_async = nullptr;
  DriverPointerAttrFn pointer_get_attribute = nullptr;
  bool ok = false;
};

// dlopen libcuda.so.1（进程内只做一次）。
//
// ⚠️ 用**库名**不是绝对路径（AGENTS.md §8.2 禁止在 src/ 里硬编码绝对路径）。
// ⚠️ RTLD_LOCAL：这一族不需要进全局作用域。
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
const DriverApi& GetDriverApi() {
  static DriverApi api;
  static std::once_flag once;
  std::call_once(once, []() {
    void* handle = DriverHandle();
    if (handle == nullptr) {
      return;
    }
    // ⚠️ 2D memset 的版本后缀**不对称**（见文件头 §1.2）：
    //   同步必须 `_v2`（基名是 v1，字段是 unsigned int）；
    //   Async **没有** `_v2`（只有基名 + `_ptsz`）。
    api.memset_d2d8 = reinterpret_cast<DriverMemsetD2D8Fn>(dlsym(handle, "cuMemsetD2D8_v2"));
    api.memset_d2d8_async =
        reinterpret_cast<DriverMemsetD2D8AsyncFn>(dlsym(handle, "cuMemsetD2D8Async"));
    // ⚠️ 一律用 `_v2`：驱动同时导出 v1（unsigned int 字段）与 v2（size_t 字段），
    //   用错会静默读到错位的字段。
    api.memcpy2d = reinterpret_cast<DriverMemcpy2DFn>(dlsym(handle, "cuMemcpy2D_v2"));
    api.memcpy2d_async =
        reinterpret_cast<DriverMemcpy2DAsyncFn>(dlsym(handle, "cuMemcpy2DAsync_v2"));
    api.pointer_get_attribute =
        reinterpret_cast<DriverPointerAttrFn>(dlsym(handle, "cuPointerGetAttribute"));
    api.ok = api.memset_d2d8 != nullptr && api.memset_d2d8_async != nullptr &&
             api.memcpy2d != nullptr && api.memcpy2d_async != nullptr &&
             api.pointer_get_attribute != nullptr;
  });
  return api;
}

// ── CUresult → cudaError_t ──────────────────────────────────────────────────
static_assert(static_cast<int>(CUDA_SUCCESS) == static_cast<int>(cudaSuccess),
              "CUDA_SUCCESS 必须与 cudaSuccess 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_VALUE) ==
                  static_cast<int>(cudaErrorInvalidValue),
              "CUDA_ERROR_INVALID_VALUE 必须与 cudaErrorInvalidValue 同值");
static_assert(static_cast<int>(CUDA_ERROR_OUT_OF_MEMORY) ==
                  static_cast<int>(cudaErrorMemoryAllocation),
              "CUDA_ERROR_OUT_OF_MEMORY 必须与 cudaErrorMemoryAllocation 同值");
static_assert(static_cast<int>(CUDA_ERROR_NOT_INITIALIZED) ==
                  static_cast<int>(cudaErrorInitializationError),
              "CUDA_ERROR_NOT_INITIALIZED 必须与 cudaErrorInitializationError 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_CONTEXT) ==
                  static_cast<int>(cudaErrorDeviceUninitialized),
              "CUDA_ERROR_INVALID_CONTEXT 必须与 cudaErrorDeviceUninitialized 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_HANDLE) ==
                  static_cast<int>(cudaErrorInvalidResourceHandle),
              "CUDA_ERROR_INVALID_HANDLE 必须与 cudaErrorInvalidResourceHandle 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_DEVICE) ==
                  static_cast<int>(cudaErrorInvalidDevice),
              "CUDA_ERROR_INVALID_DEVICE 必须与 cudaErrorInvalidDevice 同值");
static_assert(static_cast<int>(CUDA_ERROR_NOT_SUPPORTED) ==
                  static_cast<int>(cudaErrorNotSupported),
              "CUDA_ERROR_NOT_SUPPORTED 必须与 cudaErrorNotSupported 同值");
static_assert(static_cast<int>(CUDA_ERROR_UNKNOWN) == static_cast<int>(cudaErrorUnknown),
              "CUDA_ERROR_UNKNOWN 必须与 cudaErrorUnknown 同值");

// 我们自己产生的两个 runtime 专属错误码（实测值，钉死以免漂移）。
static_assert(static_cast<int>(cudaErrorInvalidMemcpyDirection) == 21,
              "cudaErrorInvalidMemcpyDirection 必须是 21（实测）");
static_assert(static_cast<int>(cudaErrorInvalidResourceHandle) == 400,
              "cudaErrorInvalidResourceHandle 必须是 400（实测）");
static_assert(static_cast<int>(cudaErrorInvalidValue) == 1, "cudaErrorInvalidValue 必须是 1");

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
      case CUDA_ERROR_INVALID_CONTEXT:
        return cudaErrorDeviceUninitialized;
      case CUDA_ERROR_INVALID_HANDLE:
        return cudaErrorInvalidResourceHandle;
      case CUDA_ERROR_INVALID_DEVICE:
        return cudaErrorInvalidDevice;
      case CUDA_ERROR_NOT_SUPPORTED:
        return cudaErrorNotSupported;
      default:
        // 其余的码：驱动的 CUresult 与 runtime 的 cudaError_t 数值逐个相同
        // （两套枚举是刻意对齐的）。
        return static_cast<cudaError_t>(static_cast<int>(result));
    }
  }();
  ::opencuda::error::SetThreadLastError(oc_mapped_);
  return oc_mapped_;
}

// ════════════════════════════════════════════════════════════════════════════
// 布局与枚举钉死（换 CUDA 版本时若漂了，编译期就报错）
// ════════════════════════════════════════════════════════════════════════════

static_assert(static_cast<int>(cudaMemcpyHostToHost) == 0, "cudaMemcpyHostToHost 必须是 0");
static_assert(static_cast<int>(cudaMemcpyHostToDevice) == 1, "cudaMemcpyHostToDevice 必须是 1");
static_assert(static_cast<int>(cudaMemcpyDeviceToHost) == 2, "cudaMemcpyDeviceToHost 必须是 2");
static_assert(static_cast<int>(cudaMemcpyDeviceToDevice) == 3,
              "cudaMemcpyDeviceToDevice 必须是 3");
static_assert(static_cast<int>(cudaMemcpyDefault) == 4, "cudaMemcpyDefault 必须是 4");

static_assert(static_cast<int>(CU_MEMORYTYPE_HOST) == 1, "CU_MEMORYTYPE_HOST 必须是 1");
static_assert(static_cast<int>(CU_MEMORYTYPE_DEVICE) == 2, "CU_MEMORYTYPE_DEVICE 必须是 2");
static_assert(static_cast<int>(CU_MEMORYTYPE_ARRAY) == 3, "CU_MEMORYTYPE_ARRAY 必须是 3");
static_assert(static_cast<int>(CU_MEMORYTYPE_UNIFIED) == 4, "CU_MEMORYTYPE_UNIFIED 必须是 4");

// CUDA_MEMCPY2D 的关键字段（我们逐字段搬；这里钉死偏移，ABI 漂了就在编译期报）。
static_assert(offsetof(CUDA_MEMCPY2D, srcXInBytes) < sizeof(CUDA_MEMCPY2D),
              "CUDA_MEMCPY2D 必须有 srcXInBytes");
static_assert(offsetof(CUDA_MEMCPY2D, srcY) < sizeof(CUDA_MEMCPY2D),
              "CUDA_MEMCPY2D 必须有 srcY");
static_assert(offsetof(CUDA_MEMCPY2D, srcMemoryType) < sizeof(CUDA_MEMCPY2D),
              "CUDA_MEMCPY2D 必须有 srcMemoryType");
static_assert(offsetof(CUDA_MEMCPY2D, srcHost) < sizeof(CUDA_MEMCPY2D),
              "CUDA_MEMCPY2D 必须有 srcHost");
static_assert(offsetof(CUDA_MEMCPY2D, srcDevice) < sizeof(CUDA_MEMCPY2D),
              "CUDA_MEMCPY2D 必须有 srcDevice");
static_assert(offsetof(CUDA_MEMCPY2D, srcArray) < sizeof(CUDA_MEMCPY2D),
              "CUDA_MEMCPY2D 必须有 srcArray");
static_assert(offsetof(CUDA_MEMCPY2D, srcPitch) < sizeof(CUDA_MEMCPY2D),
              "CUDA_MEMCPY2D 必须有 srcPitch");
static_assert(offsetof(CUDA_MEMCPY2D, dstXInBytes) < sizeof(CUDA_MEMCPY2D),
              "CUDA_MEMCPY2D 必须有 dstXInBytes");
static_assert(offsetof(CUDA_MEMCPY2D, dstY) < sizeof(CUDA_MEMCPY2D),
              "CUDA_MEMCPY2D 必须有 dstY");
static_assert(offsetof(CUDA_MEMCPY2D, dstMemoryType) < sizeof(CUDA_MEMCPY2D),
              "CUDA_MEMCPY2D 必须有 dstMemoryType");
static_assert(offsetof(CUDA_MEMCPY2D, dstHost) < sizeof(CUDA_MEMCPY2D),
              "CUDA_MEMCPY2D 必须有 dstHost");
static_assert(offsetof(CUDA_MEMCPY2D, dstDevice) < sizeof(CUDA_MEMCPY2D),
              "CUDA_MEMCPY2D 必须有 dstDevice");
static_assert(offsetof(CUDA_MEMCPY2D, dstArray) < sizeof(CUDA_MEMCPY2D),
              "CUDA_MEMCPY2D 必须有 dstArray");
static_assert(offsetof(CUDA_MEMCPY2D, dstPitch) < sizeof(CUDA_MEMCPY2D),
              "CUDA_MEMCPY2D 必须有 dstPitch");
static_assert(offsetof(CUDA_MEMCPY2D, WidthInBytes) < sizeof(CUDA_MEMCPY2D),
              "CUDA_MEMCPY2D 必须有 WidthInBytes");
static_assert(offsetof(CUDA_MEMCPY2D, Height) < sizeof(CUDA_MEMCPY2D),
              "CUDA_MEMCPY2D 必须有 Height");

// cudaArray_t 与 CUarray 是同一个句柄类型（只换名字）。
static_assert(sizeof(cudaArray_t) == sizeof(CUarray), "cudaArray_t 与 CUarray 必须同尺寸");

// ════════════════════════════════════════════════════════════════════════════
// 通用小工具
// ════════════════════════════════════════════════════════════════════════════

// runtime 的流句柄 → 驱动的流句柄。
//
// ⚠️ **默认流的映射是实测出来的**（SA-0032 已验证，本批复核一致）：
//   runtime 的 stream == 0（cudaStreamDefault）在**非 _ptsz 入口**里指的是
//   **legacy 默认流** → 必须映射成 CU_STREAM_LEGACY(0x1)，不能直接传 0。
CUstream TranslateStream(cudaStream_t stream) {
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

// 指针是不是「设备指针」？
//
// 驱动的 cuPointerGetAttribute(CU_POINTER_ATTRIBUTE_MEMORY_TYPE)：
//   设备指针 → 0 且 memoryType = 2（DEVICE）
//   宿主指针 → 1（INVALID_VALUE），出参**不被写**
//   NULL     → 1
//
// ⚠️ **只在 kind == cudaMemcpyDefault 时用**（实测：非 Default 的 kind 必须
//   信任 kind，见文件头 §二.3(e)）。
bool IsDevicePointer(const void* pointer) {
  const DriverApi& api = GetDriverApi();
  if (!api.ok || pointer == nullptr) {
    return false;
  }
  int memory_type = 0;
  const CUresult result = api.pointer_get_attribute(
      &memory_type, CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
      reinterpret_cast<CUdeviceptr>(const_cast<void*>(pointer)));
  if (result != CUDA_SUCCESS) {
    return false;
  }
  return memory_type == static_cast<int>(CU_MEMORYTYPE_DEVICE) ||
         memory_type == static_cast<int>(CU_MEMORYTYPE_UNIFIED);
}

// ── array 的几何信息 ────────────────────────────────────────────────────────
struct ArrayGeometry {
  size_t row_bytes = 0;    // Width × 元素大小（字节）
  size_t rows = 0;         // Height（1D array 的 Height==0 → 记 1）
  size_t total_bytes = 0;  // row_bytes × rows（**depth 被忽略**）
};

// 取 array 的几何信息。
//
// ⚠️ **怎么拿元素大小**：驱动只给 `CUarray_format` + NumChannels（要一张
//   格式 → 字节数的表）；runtime 的 `cudaArrayGetInfo` 直接给
//   `cudaChannelFormatDesc{x,y,z,w,f}` → 元素位数 = x*y*z*w → 更直接。
//   → 用**转发层**问官方那一份（ResolveAs，**不计入**转发层的调用计数），
//     与 src/libcudart/runtime/runtime_memcpy_2d3d.cc 同一套做法。
//
//   ⚠️ `cudaArrayGetInfo` 成功查询后不产生 sticky error（SA-0032 实测）。
//
// ⚠️ **depth 被完全忽略**（实测：64×16×2 的 3D array，`count = 2048` → 1，
//   `count = 1024` → 0）→ 只有第 0 层可寻址。
bool GetArrayGeometry(cudaArray_t array, ArrayGeometry* out) {
  using OfficialArrayGetInfoFn = cudaError_t (*)(cudaChannelFormatDesc*, cudaExtent*,
                                                 unsigned int*, cudaArray_t);
  static OfficialArrayGetInfoFn fn =
      ::opencuda::forward::ResolveAs<OfficialArrayGetInfoFn>("cudaArrayGetInfo", "libcudart");
  if (fn == nullptr) {
    return false;
  }
  cudaChannelFormatDesc desc = {};
  cudaExtent extent = {};
  unsigned int flags = 0;
  if (fn(&desc, &extent, &flags, array) != cudaSuccess) {
    return false;
  }
  // 位数为 0 的通道按 1 算（cudaChannelFormatDesc 里 0 表示「该通道不存在」）。
  const unsigned long long bits = static_cast<unsigned long long>(desc.x == 0 ? 1 : desc.x) *
                                  static_cast<unsigned long long>(desc.y == 0 ? 1 : desc.y) *
                                  static_cast<unsigned long long>(desc.z == 0 ? 1 : desc.z) *
                                  static_cast<unsigned long long>(desc.w == 0 ? 1 : desc.w);
  if (bits == 0 || (bits % 8) != 0) {
    return false;
  }
  const size_t element = static_cast<size_t>(bits / 8);
  if (extent.width == 0 || element > (static_cast<size_t>(-1) / extent.width)) {
    return false;
  }
  out->row_bytes = extent.width * element;
  out->rows = (extent.height == 0) ? 1 : extent.height;
  if (out->rows > (static_cast<size_t>(-1) / out->row_bytes)) {
    return false;
  }
  out->total_bytes = out->row_bytes * out->rows;
  return out->row_bytes != 0;
}

// 校验一侧的 (wOffset, hOffset, count)。返回 false → cudaErrorInvalidValue(1)。
//
// 实测（文件头 §二.3(b)）：
//   * `wOffset > rowBytes` → 1（**`==` 允许**，等价于下一行第 0 列）
//   * `hOffset >= rows`   → 1
//   * `linear + count > totalBytes` → 1
//
// ⚠️ 前两条合起来已经保证 `linear <= totalBytes`，所以第三条用减法不会下溢。
bool OffsetIsValid(const ArrayGeometry& geometry, size_t w_offset, size_t h_offset, size_t count) {
  if (w_offset > geometry.row_bytes) {
    return false;
  }
  if (h_offset >= geometry.rows) {
    return false;
  }
  const size_t linear = h_offset * geometry.row_bytes + w_offset;
  if (linear > geometry.total_bytes) {
    return false;
  }
  return count <= (geometry.total_bytes - linear);
}

// ── 分段拷贝 ────────────────────────────────────────────────────────────────
enum class SideKind { kHost, kDevice, kArray };

struct Side {
  SideKind kind = SideKind::kHost;
  const void* host = nullptr;      // kHost
  CUdeviceptr device = 0;          // kDevice
  CUarray array = nullptr;         // kArray
  size_t array_row_bytes = 0;      // kArray：那一侧**自己**的 row_bytes
  size_t linear = 0;               // kArray：起始线性偏移
};

// 按行分段拷贝（array 侧用 dstX/srcX + dstY/srcY 定位；指针侧推进指针）。
//
// ⚠️ **分段长度取两侧行内剩余的较小值** —— ArrayToArray 的两侧偏移是各自
//   独立的线性偏移（实测），且两个 array 的 rowBytes 可以不同（实测）。
//
// ⚠️ 指针侧用「推进指针 + srcXInBytes/dstXInBytes = 0」而不是
//   「srcXInBytes = 已推进字节」—— 实测两种都对，但前者更简单且不需要给
//   srcPitch 找一个「≥ srcX + Width」的值（Height == 1 时 srcPitch 不参与
//   寻址，填 seg 即可满足驱动的 `pitch >= width` 校验）。
cudaError_t RunSegmentedCopy(const Side& src, const Side& dst, size_t count, cudaStream_t stream,
                             bool async) {
  const DriverApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  size_t src_pos = src.linear;
  size_t dst_pos = dst.linear;
  size_t remaining = count;
  size_t ptr_off = 0;  // 指针侧已经推进的字节数（两侧至多一个是指针）
  while (remaining > 0) {
    size_t seg = remaining;
    size_t src_row = 0;
    size_t src_col = 0;
    size_t dst_row = 0;
    size_t dst_col = 0;
    if (src.kind == SideKind::kArray) {
      src_row = src_pos / src.array_row_bytes;
      src_col = src_pos % src.array_row_bytes;
      const size_t room = src.array_row_bytes - src_col;
      if (room < seg) {
        seg = room;
      }
    }
    if (dst.kind == SideKind::kArray) {
      dst_row = dst_pos / dst.array_row_bytes;
      dst_col = dst_pos % dst.array_row_bytes;
      const size_t room = dst.array_row_bytes - dst_col;
      if (room < seg) {
        seg = room;
      }
    }

    CUDA_MEMCPY2D copy = {};
    if (src.kind == SideKind::kArray) {
      copy.srcXInBytes = src_col;
      copy.srcY = src_row;
      copy.srcMemoryType = CU_MEMORYTYPE_ARRAY;
      copy.srcArray = src.array;
    } else if (src.kind == SideKind::kDevice) {
      copy.srcMemoryType = CU_MEMORYTYPE_DEVICE;
      copy.srcDevice = src.device + ptr_off;
      copy.srcPitch = seg;
    } else {
      copy.srcMemoryType = CU_MEMORYTYPE_HOST;
      copy.srcHost = static_cast<const unsigned char*>(src.host) + ptr_off;
      copy.srcPitch = seg;
    }
    if (dst.kind == SideKind::kArray) {
      copy.dstXInBytes = dst_col;
      copy.dstY = dst_row;
      copy.dstMemoryType = CU_MEMORYTYPE_ARRAY;
      copy.dstArray = dst.array;
    } else if (dst.kind == SideKind::kDevice) {
      copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
      copy.dstDevice = dst.device + ptr_off;
      copy.dstPitch = seg;
    } else {
      copy.dstMemoryType = CU_MEMORYTYPE_HOST;
      copy.dstHost = static_cast<unsigned char*>(const_cast<void*>(dst.host)) + ptr_off;
      copy.dstPitch = seg;
    }
    copy.WidthInBytes = seg;
    copy.Height = 1;

    const CUresult result = async ? api.memcpy2d_async(&copy, TranslateStream(stream))
                                  : api.memcpy2d(&copy);
    if (result != CUDA_SUCCESS) {
      return ToCudaError(result);
    }
    src_pos += seg;
    dst_pos += seg;
    ptr_off += seg;
    remaining -= seg;
  }
  return cudaSuccess;
}

// ── kind → 指针侧的内存类型 ────────────────────────────────────────────────
enum class MemSide { kHost, kDevice };

// **源**指针那一侧的内存类型。
//
// ⚠️ **必须信任 kind**（实测，见文件头 §二.3(e)）：
//   * kind 说是 DEVICE 但指针其实是宿主内存 → 驱动回 **1**（不是 21）
//   * kind 说是 HOST   但指针其实是设备内存 → 驱动回 **0**（UVA）
//   → 只有 kind == cudaMemcpyDefault 才按指针推断。
MemSide SourcePointerSide(cudaMemcpyKind kind, const void* pointer) {
  switch (kind) {
    case cudaMemcpyHostToHost:
    case cudaMemcpyHostToDevice:
      return MemSide::kHost;
    case cudaMemcpyDeviceToHost:
    case cudaMemcpyDeviceToDevice:
      return MemSide::kDevice;
    default:
      return IsDevicePointer(pointer) ? MemSide::kDevice : MemSide::kHost;
  }
}

// **目的**指针那一侧的内存类型（与源侧**不对称**：H2D 的目的是 device）。
MemSide DestPointerSide(cudaMemcpyKind kind, const void* pointer) {
  switch (kind) {
    case cudaMemcpyHostToHost:
    case cudaMemcpyDeviceToHost:
      return MemSide::kHost;
    case cudaMemcpyHostToDevice:
    case cudaMemcpyDeviceToDevice:
      return MemSide::kDevice;
    default:
      return IsDevicePointer(pointer) ? MemSide::kDevice : MemSide::kHost;
  }
}

// ── 观测钩子的计数 ──────────────────────────────────────────────────────────
std::atomic<uint64_t>& LocalCallCounter() {
  static std::atomic<uint64_t>* counter = new std::atomic<uint64_t>(0);
  return *counter;
}

// ── 3D memset 的实现（自己拼：逐层 2D memset）──────────────────────────────
cudaError_t RunMemset3D(cudaPitchedPtr pitched, int value, cudaExtent extent, cudaStream_t stream,
                        bool async) {
  const DriverApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const size_t width = extent.width;
  const size_t height = extent.height;
  const size_t depth = extent.depth;

  // ⚠️ **width == 0 最先短路**（实测：width == 0 + ysize == 0 → 0，
  //   而 ysize == 0 单独出现是 1）。
  if (width == 0) {
    return cudaSuccess;
  }
  // ⚠️ ysize 必须 >= height（实测 ysize == 0 → 1，即使 height == 1 && depth == 1；
  //   但 ysize == 0 && height == 0 → 0，因为 `0 >= 0` 成立）。
  if (pitched.ysize < height) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  // ⚠️ pitch 必须 >= width，**除非** height == 1 && depth == 1
  //   （官方文档："The pitch field of pitchedDevPtr is ignored when height and
  //    depth are both equal to 1."；实测 pitch == 0 && h == 1 && d == 2 → 1）。
  if (!(height == 1 && depth == 1) && pitched.pitch < width) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }

  // ⚠️ **value 截断到低 8 位**（实测：0x1234 → 0x34；-1 → 0xFF；256 → 0x00）。
  const unsigned char byte = static_cast<unsigned char>(value & 0xFF);
  const CUdeviceptr base = reinterpret_cast<CUdeviceptr>(pitched.ptr);
  // ⚠️ **层步进 = pitch × ysize**（实测 ysize=8 > height=4 时第 1 层在
  //   pitch×ysize = 4096，而不是 pitch×height = 2048）。
  //   越界的层指针由驱动回 1（实测不崩）。
  for (size_t z = 0; z < depth; ++z) {
    const CUdeviceptr layer = base + z * pitched.pitch * pitched.ysize;
    const CUresult result =
        async ? api.memset_d2d8_async(layer, pitched.pitch, byte, width, height,
                                      TranslateStream(stream))
              : api.memset_d2d8(layer, pitched.pitch, byte, width, height);
    if (result != CUDA_SUCCESS) {
      return ToCudaError(result);
    }
  }
  return cudaSuccess;
}

}  // namespace

namespace opencuda {
namespace cudart {

uint64_t MemsetArrayLocalCallCount() {
  return LocalCallCounter().load(std::memory_order_relaxed);
}

}  // namespace cudart
}  // namespace opencuda

// ════════════════════════════════════════════════════════════════════════════
// 9 个公开入口
// ════════════════════════════════════════════════════════════════════════════
//
// ⚠️ **签名必须写在一行里**（gen_forwarders.py 的自动扫描要认出它是「已实现的
//   强定义」；块注释里也不要出现完整签名形态）。

// ── cudaMemset2D ────────────────────────────────────────────────────────────
//
// **裸转发给驱动**：实测驱动单独就能复现官方的全部行为（含
// 「width/height 为 0 → 直接返回 0」这条短路），所以**不加任何自己的校验**。
//
// ⚠️ `value` 截断到低 8 位（实测 0x1234 → 0x34）。
extern "C" cudaError_t cudaMemset2D(void* devPtr, size_t pitch, int value, size_t width, size_t height) {
  OPENCUDA_RECORD_LOCAL(cudaMemset2D);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.memset_d2d8(reinterpret_cast<CUdeviceptr>(devPtr), pitch,
                                     static_cast<unsigned char>(value & 0xFF), width, height));
}

// ── cudaMemset2DAsync ───────────────────────────────────────────────────────
//
// ⚠️ 驱动侧**没有** `cuMemsetD2D8Async_v2`（只有基名 + `_ptsz`）。
extern "C" cudaError_t cudaMemset2DAsync(void* devPtr, size_t pitch, int value, size_t width, size_t height, cudaStream_t stream) {
  OPENCUDA_RECORD_LOCAL(cudaMemset2DAsync);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.memset_d2d8_async(reinterpret_cast<CUdeviceptr>(devPtr), pitch,
                                           static_cast<unsigned char>(value & 0xFF), width, height,
                                           TranslateStream(stream)));
}

// ── cudaMemset3D ────────────────────────────────────────────────────────────
//
// **自己拼**（驱动没有 3D memset）：逐层调 2D memset，见 RunMemset3D。
extern "C" cudaError_t cudaMemset3D(struct cudaPitchedPtr pitchedDevPtr, int value, struct cudaExtent extent) {
  OPENCUDA_RECORD_LOCAL(cudaMemset3D);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return RunMemset3D(pitchedDevPtr, value, extent, nullptr, /*async=*/false);
}

// ── cudaMemset3DAsync ───────────────────────────────────────────────────────
extern "C" cudaError_t cudaMemset3DAsync(struct cudaPitchedPtr pitchedDevPtr, int value, struct cudaExtent extent, cudaStream_t stream) {
  OPENCUDA_RECORD_LOCAL(cudaMemset3DAsync);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return RunMemset3D(pitchedDevPtr, value, extent, stream, /*async=*/true);
}

// ── cudaMemcpyToArray ───────────────────────────────────────────────────────
//
// 顺序（实测）：`count == 0` → kind → dst(NULL=400) → src(NULL=1) → 边界(1)。
//
// ⚠️ **未知 kind 返回 0 且什么都不做**（实测，不是 21）。
extern "C" cudaError_t cudaMemcpyToArray(cudaArray_t dst, size_t wOffset, size_t hOffset, const void* src, size_t count, enum cudaMemcpyKind kind) {
  OPENCUDA_RECORD_LOCAL(cudaMemcpyToArray);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // ① count == 0 最先（实测：count == 0 + kind = H2H → 0，不是 21）
  if (count == 0) {
    return cudaSuccess;
  }
  // ② kind：array 在**目的**侧 → 目的必须是 device
  if (kind == cudaMemcpyHostToHost || kind == cudaMemcpyDeviceToHost) {
    OC_RETURN_ERR(cudaErrorInvalidMemcpyDirection);
  }
  if (kind != cudaMemcpyHostToDevice && kind != cudaMemcpyDeviceToDevice &&
      kind != cudaMemcpyDefault) {
    // ⚠️ 实测：未知 kind → **0 且什么都不做**（不是 21）
    return cudaSuccess;
  }
  // ③ array 句柄（400）→ ④ 指针（1）→ ⑤ 边界（1）
  if (dst == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidResourceHandle);
  }
  if (src == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  ArrayGeometry geometry;
  if (!GetArrayGeometry(dst, &geometry)) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  if (!OffsetIsValid(geometry, wOffset, hOffset, count)) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  Side source;
  const MemSide src_side = SourcePointerSide(kind, src);
  if (src_side == MemSide::kDevice) {
    source.kind = SideKind::kDevice;
    source.device = reinterpret_cast<CUdeviceptr>(const_cast<void*>(src));
  } else {
    source.kind = SideKind::kHost;
    source.host = src;
  }
  Side target;
  target.kind = SideKind::kArray;
  target.array = reinterpret_cast<CUarray>(dst);
  target.array_row_bytes = geometry.row_bytes;
  target.linear = hOffset * geometry.row_bytes + wOffset;
  return RunSegmentedCopy(source, target, count, nullptr, /*async=*/false);
}

// ── cudaMemcpyFromArray ─────────────────────────────────────────────────────
//
// 顺序（实测）：`count == 0` → kind → src(NULL=400) → dst(NULL=1) → 边界(1)。
extern "C" cudaError_t cudaMemcpyFromArray(void* dst, cudaArray_const_t src, size_t wOffset, size_t hOffset, size_t count, enum cudaMemcpyKind kind) {
  OPENCUDA_RECORD_LOCAL(cudaMemcpyFromArray);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (count == 0) {
    return cudaSuccess;
  }
  // array 在**源**侧 → 源必须是 device
  if (kind == cudaMemcpyHostToHost || kind == cudaMemcpyHostToDevice) {
    OC_RETURN_ERR(cudaErrorInvalidMemcpyDirection);
  }
  if (kind != cudaMemcpyDeviceToHost && kind != cudaMemcpyDeviceToDevice &&
      kind != cudaMemcpyDefault) {
    // ⚠️ 实测：未知 kind → **0 且什么都不做**（不是 21）
    return cudaSuccess;
  }
  if (src == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidResourceHandle);
  }
  if (dst == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  ArrayGeometry geometry;
  if (!GetArrayGeometry(const_cast<cudaArray_t>(src), &geometry)) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  if (!OffsetIsValid(geometry, wOffset, hOffset, count)) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  Side source;
  source.kind = SideKind::kArray;
  source.array = reinterpret_cast<CUarray>(const_cast<cudaArray_t>(src));
  source.array_row_bytes = geometry.row_bytes;
  source.linear = hOffset * geometry.row_bytes + wOffset;
  Side target;
  const MemSide dst_side = DestPointerSide(kind, dst);
  if (dst_side == MemSide::kDevice) {
    target.kind = SideKind::kDevice;
    target.device = reinterpret_cast<CUdeviceptr>(dst);
  } else {
    target.kind = SideKind::kHost;
    target.host = dst;
  }
  return RunSegmentedCopy(source, target, count, nullptr, /*async=*/false);
}

// ── cudaMemcpyToArrayAsync ──────────────────────────────────────────────────
//
// ⚠️ 驱动侧**没有** `cuMemcpyDtoAAsync` → device→array 的 async 只能走
//   `cuMemcpy2DAsync_v2`（实测官方在这种组合下返回 0，不是错误码）。
extern "C" cudaError_t cudaMemcpyToArrayAsync(cudaArray_t dst, size_t wOffset, size_t hOffset, const void* src, size_t count, enum cudaMemcpyKind kind, cudaStream_t stream) {
  OPENCUDA_RECORD_LOCAL(cudaMemcpyToArrayAsync);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (count == 0) {
    return cudaSuccess;
  }
  if (kind == cudaMemcpyHostToHost || kind == cudaMemcpyDeviceToHost) {
    OC_RETURN_ERR(cudaErrorInvalidMemcpyDirection);
  }
  if (kind != cudaMemcpyHostToDevice && kind != cudaMemcpyDeviceToDevice &&
      kind != cudaMemcpyDefault) {
    return cudaSuccess;
  }
  if (dst == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidResourceHandle);
  }
  if (src == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  ArrayGeometry geometry;
  if (!GetArrayGeometry(dst, &geometry)) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  if (!OffsetIsValid(geometry, wOffset, hOffset, count)) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  Side source;
  const MemSide src_side = SourcePointerSide(kind, src);
  if (src_side == MemSide::kDevice) {
    source.kind = SideKind::kDevice;
    source.device = reinterpret_cast<CUdeviceptr>(const_cast<void*>(src));
  } else {
    source.kind = SideKind::kHost;
    source.host = src;
  }
  Side target;
  target.kind = SideKind::kArray;
  target.array = reinterpret_cast<CUarray>(dst);
  target.array_row_bytes = geometry.row_bytes;
  target.linear = hOffset * geometry.row_bytes + wOffset;
  return RunSegmentedCopy(source, target, count, stream, /*async=*/true);
}

// ── cudaMemcpyFromArrayAsync ────────────────────────────────────────────────
//
// ⚠️ 驱动侧**没有** `cuMemcpyAtoDAsync` → array→device 的 async 只能走
//   `cuMemcpy2DAsync_v2`。
extern "C" cudaError_t cudaMemcpyFromArrayAsync(void* dst, cudaArray_const_t src, size_t wOffset, size_t hOffset, size_t count, enum cudaMemcpyKind kind, cudaStream_t stream) {
  OPENCUDA_RECORD_LOCAL(cudaMemcpyFromArrayAsync);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (count == 0) {
    return cudaSuccess;
  }
  if (kind == cudaMemcpyHostToHost || kind == cudaMemcpyHostToDevice) {
    OC_RETURN_ERR(cudaErrorInvalidMemcpyDirection);
  }
  if (kind != cudaMemcpyDeviceToHost && kind != cudaMemcpyDeviceToDevice &&
      kind != cudaMemcpyDefault) {
    return cudaSuccess;
  }
  if (src == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidResourceHandle);
  }
  if (dst == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  ArrayGeometry geometry;
  if (!GetArrayGeometry(const_cast<cudaArray_t>(src), &geometry)) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  if (!OffsetIsValid(geometry, wOffset, hOffset, count)) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  Side source;
  source.kind = SideKind::kArray;
  source.array = reinterpret_cast<CUarray>(const_cast<cudaArray_t>(src));
  source.array_row_bytes = geometry.row_bytes;
  source.linear = hOffset * geometry.row_bytes + wOffset;
  Side target;
  const MemSide dst_side = DestPointerSide(kind, dst);
  if (dst_side == MemSide::kDevice) {
    target.kind = SideKind::kDevice;
    target.device = reinterpret_cast<CUdeviceptr>(dst);
  } else {
    target.kind = SideKind::kHost;
    target.host = dst;
  }
  return RunSegmentedCopy(source, target, count, stream, /*async=*/true);
}

// ── cudaMemcpyArrayToArray ──────────────────────────────────────────────────
//
// 顺序（实测）：`count == 0` → kind（**只有 D2D / Default 合法，其余含未知
// 一律 21**）→ dst(NULL=400) → src(NULL=400) → 两侧各自的边界(1)。
//
// ⚠️ **两侧偏移是各自独立的线性偏移**（实测），且两个 array 的 rowBytes / rows
//   可以不同（实测）→ 两侧各取自己的几何信息、各自校验。
extern "C" cudaError_t cudaMemcpyArrayToArray(cudaArray_t dst, size_t wOffsetDst, size_t hOffsetDst, cudaArray_const_t src, size_t wOffsetSrc, size_t hOffsetSrc, size_t count, enum cudaMemcpyKind kind) {
  OPENCUDA_RECORD_LOCAL(cudaMemcpyArrayToArray);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (count == 0) {
    return cudaSuccess;
  }
  // ⚠️ 与 ToArray / FromArray 不同：**未知 kind 也是 21**（实测）。
  if (kind != cudaMemcpyDeviceToDevice && kind != cudaMemcpyDefault) {
    OC_RETURN_ERR(cudaErrorInvalidMemcpyDirection);
  }
  if (dst == nullptr || src == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidResourceHandle);
  }
  ArrayGeometry dst_geometry;
  ArrayGeometry src_geometry;
  if (!GetArrayGeometry(dst, &dst_geometry) ||
      !GetArrayGeometry(const_cast<cudaArray_t>(src), &src_geometry)) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  if (!OffsetIsValid(dst_geometry, wOffsetDst, hOffsetDst, count) ||
      !OffsetIsValid(src_geometry, wOffsetSrc, hOffsetSrc, count)) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  Side source;
  source.kind = SideKind::kArray;
  source.array = reinterpret_cast<CUarray>(const_cast<cudaArray_t>(src));
  source.array_row_bytes = src_geometry.row_bytes;
  source.linear = hOffsetSrc * src_geometry.row_bytes + wOffsetSrc;
  Side target;
  target.kind = SideKind::kArray;
  target.array = reinterpret_cast<CUarray>(dst);
  target.array_row_bytes = dst_geometry.row_bytes;
  target.linear = hOffsetDst * dst_geometry.row_bytes + wOffsetDst;
  return RunSegmentedCopy(source, target, count, nullptr, /*async=*/false);
}

// ── 观测钩子（只读计数，不改行为）──────────────────────────────────────────
//
// 单元测试用它证明「走的是本地路径（驱动 API）」而不是「转发给官方」——
// 这两条路径的返回值与字节结果完全一样，光看结果无法区分。
extern "C" unsigned long long opencuda_cudart_memset_array_local_count(void) {
  return ::opencuda::cudart::MemsetArrayLocalCallCount();
}
