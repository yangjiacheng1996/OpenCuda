// OpenCuda · cuBLAS · **her 族 Hermitian rank-update**（(C|Z)her{,_v2,_v2_64} 6 +
// (C|Z)her2{,_v2,_v2_64} 6 + (C|Z)her2k{,_v2,_v2_64} 6 + (C|Z)herk{,_v2,_v2_64} 6 +
// (C|Z)herkx{,_64} 4 + CherkEx{,_64}/Cherk3mEx{,_64} 4 —— 32 个强定义）
//
// 任务：T-cublas-v1-l3-her · SA-0132（阶段 3 批 8：her 族 32 符号 W→T）
//
// ── 本文件负责的符号（full_surface W 行实核 32 个 + nm 官方实核 32）──────────────
//
//   her 6：(C|Z)her（v1 base，2 —— cublas.h：char uplo、alpha **real 传值**、
//   无 handle、void 返回）+ _v2（2）+ _v2_64（2）。
//   her2 6：(C|Z)her2（v1 base，2 —— alpha **complex 传值**）+ _v2（2）+ _v2_64（2）。
//   her2k 6：(C|Z)her2k（v1 base，2 —— alpha complex 传值、**beta real 传值**）
//   + _v2（2）+ _v2_64（2）。
//   herk 6：(C|Z)herk（v1 base，2 —— alpha/beta **real 传值**）+ _v2（2）+ _v2_64（2）。
//   herkx 4：(C|Z)herkx{,_64} —— **无 v1 base / 无 cublas_v2.h 宏**（cublas_api.h
//   实核 —— 纯 v2 形态 API，handle 恒在；alpha complex、beta real）。
//   Ex/3mEx 4：CherkEx{,_64} / Cherk3mEx{,_64} —— **仅 C 型**（cublas_api.h 实核
//   无 Zsyrk 系对应物 —— 变体异象定性沿 SA-0129：混合精度扩展只为 cuComplex I/O
//   实现，Z 等价物从未添加 = 设计如此非遗漏；hex 探针快速核对命中）。
//   **cublasXt{Ch,Z}her{,2k,k,kx} 6 个不在本批** —— SA-0103 §3.4-a 范围尾政策
//   （多 GPU 编排超出单卡目标平台；trsm/symm-hemm/syrk/trmm 先例）；维持现状 =
//   政策执行。**零 Batched 变体**（fact-base 实核 —— 干净族，同 dgmm/geam 先例）。
//   签名：her v2 = (handle, uplo, n, alpha*(**real**), x, incx, A, lda)；
//   her2 v2 = (…, alpha*(**complex**), x, incx, y, incy, A, lda)；
//   her2k/herkx v2 = (…, trans, n, k, alpha*, A, lda, B, ldb, beta*, C, ldc)；
//   herk v2 = (…, trans, n, k, alpha*(**real**), A, lda, beta*(**real**), C, ldc)；
//   Ex = (…, alpha(real float*), A(void*), Atype, lda, beta(real float*), C(void*),
//   Ctype, ldc)。op(A)：trans=N → n×k@lda（lda≥n）；trans=C/T → k×n@lda（lda≥k）。
//   全部 observed=0 → 无框架调用（full_surface 实核）。
//
// ── 语义与实现方式（全部 SA-0132 探针钉死，2026-12-15，~/sa0132/probe/ + out/）──
//
//   **本地路径 = 新内核 her_kernel.cu**（10 入口 = 5 op × {c32,z64}；一输出元素
//   一线程 grid-stride；只写 uplo 三角，另一三角不读不写不动；对角 im 强制 +0
//   （α≠0 路径）；α==0 短路；固定序 → 跨运行逐位自洽）。
//
//   **公式（假设网格钉死 —— Z 逐位 / C fp 噪声双路互证）**：
//   her：A(uplo) += α·x_i·conj(x_j)（α **real** —— 头文件 float*/double* 实核 +
//   hsem 探针 Z 6.1e-17 命中；conj 在 j 因子；h1/h2/h3 全不中）。**无 β；原地**。
//   her2：A(uplo) += α·x_i·conj(y_j) + conj(α)·y_i·conj(x_j)（α complex；two=0
//   标准双项 e=0.0 **逐位** ×2T；单项/无 conj(α)/互换变体全不中）。**无 β；原地**。
//   her2k：C(uplo) = α·op(A)op(B)ᴴ + conj(α)·op(B)op(A)ᴴ + β·C（α complex、
//   **β real**；Z 逐位 1.0e-16）。
//   herk：C(uplo) = α·op(A)op(A)ᴴ + β·C（α/β **real**；Z 逐位 3.2e-17）。
//   herkx：C(uplo) = α·op(A)op(B)ᴴ + β·C（α complex、β real；**单项** —— two-term
//   变体不中 6.2e-2；Z 逐位 4.6e-17/5.6e-17）。结果一般非 Hermitian（同 syrkx
//   「对称性由调用方保证」）。
//
//   **trans=C ≡ T = 共轭 camp（本族核心实证 —— ≠ syrk 族！）**：hkt 探针 T 接受
//   且 T≡C **逐位** ×3 op ×2T；hksem/h2ksem/hkxsem 假设网格：CN 布局（conj 取出）
//   命中（Z 逐位），TN 不共轭全不中（8.6e-6..6e-2）。**cuBLAS her 族与 BLAS
//   教科书一致（共轭），与 cuBLAS syrk 族（无共轭）相反** —— geru/gerc 教训
//   重演，逐族探针勿外推。归一：trans → {0=N, 1=共轭}（T/C 都归 1）。
//
//   **对角虚部模型（本批核心新面 —— hsem/hdiag/htol 三重钉死）**：
//   - α≠0：out(tri) = α·acc [+ β·C 若 β≠0]，**对角 (i==j) 虚部强制 := +0.0**
//     （bitwise 正零）。**即使数学对角非实也强制**（hdiag_C_hkx_nonreal：herkx
//     数学 (2,-2) → 官方 (2,0)）；**β·C 的对角 im 也清零**（hksem：β=0.7、C 对角
//     im=777 → 输出 im=0；htol 全矩阵确认对角 re 含 β·Re(C)）。
//   - α==0（精确零；复数 = 两分量皆零；-0.0 == 0；NaN != 0 → 计算路径）：
//     her/her2（无 β）→ **A 完全不动**（x/y 不读 —— a0xnan：x=NaN 输出仍不变）；
//     矩阵 op → β==0 **写零**（C 不读 —— a0b0cnan）/ β≠0 **out(tri) = β·C 原样
//     （对角 im 保留！）**（hab a0_b1 unchanged=10 ×3 op；hdiag breal
//     (5,777)→(5,777)）。
//
//   **β 状态机（hab ×3 op ×2T 钉死）**：β 项存在 ⟺ β ≠ 精确零；**β=NaN → 朴素
//   NaN 传播**（⚠ β 实标量但矩阵复数 → 分支跟**矩阵元素类型**，不跟 β 存储类型
//   —— SA-0129 实数/复数分叉先例在本族的正确读法）；β=inf → 存在（inf·C）；
//   β==0 → C 不读（b0cnan：C=NaN → 有限）。α=NaN → 朴素 NaN。
//
//   **lda/ldb/ldc/incx**：trans=N lda≥max(1,n) / trans=C/T lda≥max(1,k)；ldb 同 A；
//   ldc≥max(1,n)；incx/incy≥1 标准 stride（hinc e=0.0 逐位）。违规官方 rc=7
//   XERBLA（param 号 deg 探针逐族实证：uplo=1/trans=2/n=2|3/k=4/lda=7/ldb=9/
//   ldc=10(herk)|12(h2k,hkx)/incx=5 —— handle 不计）。**incx=0 官方 rc=7 param 5；
//   incx<0 官方接受但读取模式非朴素（hinc0/hnegincx）→ 都转发**。padding
//   （lda/ldb/ldc > 最小）官方不读不写（hpad 哨兵 ×10 字节级钉死）。
//
//   **n/k 边界**：n=0 → 官方 rc=0 no-op；k=0 → 官方计算 β 项（空和）；n/k<0 →
//   rc=7 → **全部准入转发**（忠实官方含其 no-op/βC 语义，零本地风险；observed=0）。
//
//   **NULL 形态（null 探针逐参数实证）**：NULL handle → rc=1 不崩；NULL alpha/
//   beta/C → rc=7（同步拒）；**NULL x/y → rc=0 + 异步 fault(700)**（毒化！隔离
//   探针覆盖，不进共享套件）；NULL A/B（矩阵 op）→ rc=0 + 异步 fault(700)；
//   **NULL A（her/her2 原地）→ rc=0 干净**（例外形态 —— 逐参数实证；转发忠实）。
//
//   **混叠/原地（halias 探针钉死）**：矩阵 op C==A/C==B → 官方 rc=0 **静默损坏**
//   （e=1.0）→ **混叠转发**（getri/trsm/symm-hemm/syrk 先例：忠实官方含其 bug；
//   指针比较）。her/her2 x⊂A 重叠 → 官方计算正确（e=0.0）但本内核「一线程一输出
//   元素」在重叠下读写竞态 → **范围重叠检测转发**（诚实标注：转发 = 官方结果，
//   语义无损；与 syrk 无向量输入的差异面）。x==y（同只读源）安全不拒。部分重叠/
//   偏移混叠不检测矩阵 op（沿先例同款限制，诚实标注）。
//
//   **v1 legacy（仅 her/her2/herk/her2k 8 个）**：char 参数（cublas.h 实证）：
//   uplo 'l'/'L'/'u'/'U'；trans 'n'/'N'/'t'/'T'/'c'/'C'（herk/her2k；**t/c 都归
//   共轭 —— hkt v2 实证 T≡C；v1 v1tc 探针复核**）。alpha/beta **传值** → 栈局部
//   地址（恒 HOST 语义）。无 handle/默认流/void 返回。官方 v1 **不毒化**（v1pois
//   探针 sanity = fp 噪声 ×2T）。非法 char → 官方 XERBLA no-op C 不变（v1deg
//   探针 ×2）→ 转发。v1 ≡ v2 逐位（v1sem 探针 ×4 op ×2T）。
//
//   **_v2_64 ≡ v2 逐位**（hvar64 探针 ×5 op ×2T 全命中）；**Ex_64 ≡ Ex 逐位**
//   （hex_ex64）。
//
//   **Ex 准入（SA-0116/0129 先例）**：Atype==CUDA_C_32F ∧ Ctype==CUDA_C_32F →
//   本地（≡ Cherk_v2 **逐位** —— hex_c32f 探针钉死）；其它组合（含 (C_8I,C_32F)
//   —— hex_c8i：官方 rc=0 支持但布局假设未命中（e=238）、observed=0 不值得本地化
//   转换机制）→ 转发 + ex_type 计数（**hybrid 正常面，非 EP**）；不支持组合官方
//   rc=15 NOT_SUPPORTED（hex_r32f/c32fr32f/badtype 钉死；转发忠实）。**3mEx 本地
//   = 标准复数 herk**（Karatsuba 数值差 vs 官方 3m：hex_3m maxdist 4.8e-8 →
//   fp32 容差 rtol=1e-5 覆盖 ≥200×；算法变体非语义变体 —— 报告如实申报）。
//
//   **指针模式（hptr 探针 ×10）**：DEVICE 与 HOST **逐位一致** → DEVICE 转发 =
//   hybrid 正常面（转发语义安全）；v1 传值 → 指针模式无关。
//
//   **容差口径**（沿 SA-0124~0131）：探针实测裕量（良态 n∈{3,5,8} k∈{2,4} 固定
//   种子，~/sa0132/out/htol_*）：C ≤1.3e-7 / Z ≤3.7e-16 → 单测容差 fp32（C）
//   rtol=1e-5（≥77×）/ fp64（Z）rtol=1e-10（»1e5×）；复数对照必须容差（SA-0118
//   坑#2）；跨运行自洽 = 本地固定序逐位一致。
//
// ── syrk_kernel 复用复核（任务书 §首 ⚠ 第 11 次纠正记录）────────────────────────
//
//   PM 预判「syrk_kernel 扩展候选（共轭语义 + Hermitian 对角虚部归零）」。
//   **复核结论 = 独立实现**（her_kernel.cu 文件头 §复用复核五条理由：向量输入 +
//   原地 A / 标量类型异构 real α / 共轭 camp / 对角强制 + α0 短路 / her2k
//   conj(α) 双项）。既有内核/启动器/实现文件零改动。
//
// ── 准入（拒绝即计数 + 转发；原因枚举见 cublas_her_stats.h）────────────────────
//
//   ① handle 非空（仅 v2/_v2_64/Ex；官方 NULL handle rc=1 不崩 —— 逐族探针）
//   ② 指针非空（alpha/beta/A/B/C/x/y 按 op；官方形态见上「NULL 形态」）
//   ③ uplo ∈ {L, U}（官方 rc=7 XERBLA「param 1」；FULL=2/非法同拒）
//   ④ trans ∈ {N, T, C}（**T/C 都归 1 = 共轭** —— hkt 钉死；官方 rc=7「param 2」）
//   ⑤ 维度为正（n=0 官方 no-op、k=0 官方 β 项、<0 rc=7 → 全转发）
//   ⑥ incx/incy ≥ 1（=0 官方 rc=7 param 5；<0 官方接受非朴素 → 转发）
//   ⑦ 前导维够（trans=N lda≥n / T/C lda≥k；ldb 同；ldc≥n；her/her2 lda≥n；
//      官方 rc=7「param 7/9/10/12」）
//   ⑧ 维度 ≤ INT32_MAX 且 A/B/C/x/y 跨度 ≤ INT32_MAX（内核 int 形参 UB 防线；
//      _64 超位转发；C 跨度 + ldc≥n ⟹ n·n ≤ INT32_MAX —— 内核 total 安全）
//   ⑨ pointer mode == HOST（仅 v2/_v2_64/Ex；DEVICE → 转发 = hybrid 正常面，非 EP）
//   ⑩ stream 可解析（v2/_v2_64/Ex 公开 getter；v1 = 默认流）
//   ⑪ 混叠：矩阵 op C==A/C==B → 转发（官方静默损坏）；her/her2 x/y 与 A 范围
//      重叠 → 转发（官方正确但本内核竞态）
//   ⑫ Ex 类型组合 == (C_32F, C_32F)（否则 → 转发 = hybrid；官方不支持组合 rc=15）
//   **无 in-place 拒绝**（矩阵 op 的 C 既读（β 项存在时）既写是固有模式；内核
//   逐元素先读后写天然安全。her/her2 原地 A 是操作语义本身 —— x/y 重叠挡在 ⑪）。
//   无当前上下文（启动器 kGemmNoContext）→ 转发放行、**不计原因**（沿 SA-0117~0131
//   先例）；**启动中途失败 → 绝不转发**（driver_launch 计数）。
//
// ── 归属哪个库 ──────────────────────────────────────────────────────────────
//
// 官方实测（nm -D ~/sa0132/out_nm_her.txt）：32 个符号全部由 libcublas.so.13
// 导出（full_surface 实核；cublasXt* 6 个同库但排除 = 政策）；libcublasLt 不导出
// → 库标识 = "cublas"。钩子 opencuda_cublas_her_* 只出现在本产物（carriers
// hook_patterns ["opencuda_cublas_*"] 覆盖）。
//
// ── 签名陷阱与注释风格（SA-0097/0105/0111~0131 同款纪律）──────────────────────
//
//   * 兜底转发一律**显式 typedef**（32 个 Fn 手写，逐字对齐 cublas_api.h /
//     cublas.h）；
//   * gen_forwarders.py 按「行首完整定义形态」扫强定义 → 强定义**写在一行里**，
//     且本文件只用 // 行注释、注释里不写任何符号的完整定义形态；
//   * v1 base 名在 cublas_v2.h 有 #define → _v2 兼容宏，但本文件**不含**
//     cublas_v2.h / cublas.h（只含 cublas_api.h —— 不声明 base 名、无宏，实核
//     cublas_api.h 无 `#define cublas*`）→ 定义不被改写、无声明冲突；
//   * **herkx 无 _v2 后缀**（cublasCherkx 即 v2 形态；cublas_v2.h 无其宏 ——
//     实核）；**Ex/3mEx 仅 C 型**（无 Z 变体 —— 头文件实核）。

#include <cublas_api.h>
#include <cuda.h>  // CUresult / CUstream / CUdeviceptr（不调用任何驱动的头文件函数）

#include <cstdint>

#include "forward/forward_dispatch.h"
#include "kernels/gemm_launcher.h"      // kGemmNoContext
#include "kernels/her_launcher.h"
#include "libcudart/cublas/cublas_her_stats.h"
#include "libcudart/cublas/cublas_typed_gemm_common.h"  // ResolveStream / ResolveGetPointerMode / MapDriverErrorToCublasStatus（只 include 不改）

namespace {

using opencuda::cublas::NoteHerLocal;
using opencuda::cublas::NoteHerReject;
using opencuda::kernels::HerType;

// 拒绝原因短名（枚举在 cublas_her_stats.h；顺序 = 检查顺序）。
constexpr int kRNullHandle = opencuda::cublas::kHerRejectNullHandle;
constexpr int kRNullPointer = opencuda::cublas::kHerRejectNullPointer;
constexpr int kRUploInvalid = opencuda::cublas::kHerRejectUploInvalid;
constexpr int kRTransInvalid = opencuda::cublas::kHerRejectTransInvalid;
constexpr int kRShapeNonPositive = opencuda::cublas::kHerRejectShapeNonPositive;
constexpr int kRIncxInvalid = opencuda::cublas::kHerRejectIncxInvalid;
constexpr int kRLeadingDim = opencuda::cublas::kHerRejectLeadingDim;
constexpr int kRDimTooLarge = opencuda::cublas::kHerRejectDimTooLarge;
constexpr int kRPointerMode = opencuda::cublas::kHerRejectPointerMode;
constexpr int kRStream = opencuda::cublas::kHerRejectStream;
constexpr int kRAliasing = opencuda::cublas::kHerRejectAliasing;
constexpr int kRExType = opencuda::cublas::kHerRejectExType;
constexpr int kRDriverLaunch = opencuda::cublas::kHerRejectDriverLaunch;

using opencuda::cublas::typedgemm::MapDriverErrorToCublasStatus;
using opencuda::cublas::typedgemm::ResolveGetPointerMode;
using opencuda::cublas::typedgemm::ResolveStream;

// ── 32 个官方签名的显式 typedef（逐字对齐 cublas_api.h / cublas.h）──────────────
// her v2（C/Z；int 维度；alpha **real** 指针；无 beta；原地 A）。
using CherV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const float*, const cuComplex*, int, cuComplex*, int);
using ZherV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const double*, const cuDoubleComplex*, int, cuDoubleComplex*, int);
// her _v2_64（C/Z；int64 维度）。
using Cher64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int64_t, const float*, const cuComplex*, int64_t, cuComplex*, int64_t);
using Zher64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int64_t, const double*, const cuDoubleComplex*, int64_t, cuDoubleComplex*, int64_t);
// her v1 base（C/Z；char uplo、alpha real 传值、无 handle、void 返回）。
using CherV1Fn = void (*)(char, int, float, const cuComplex*, int, cuComplex*, int);
using ZherV1Fn = void (*)(char, int, double, const cuDoubleComplex*, int, cuDoubleComplex*, int);
// her2 v2（alpha **complex** 指针）。
using Cher2V2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const cuComplex*, const cuComplex*, int, const cuComplex*, int, cuComplex*, int);
using Zher2V2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const cuDoubleComplex*, const cuDoubleComplex*, int, const cuDoubleComplex*, int, cuDoubleComplex*, int);
// her2 _v2_64。
using Cher264Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int64_t, const cuComplex*, const cuComplex*, int64_t, const cuComplex*, int64_t, cuComplex*, int64_t);
using Zher264Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int64_t, const cuDoubleComplex*, const cuDoubleComplex*, int64_t, const cuDoubleComplex*, int64_t, cuDoubleComplex*, int64_t);
// her2 v1 base（alpha complex 传值）。
using Cher2V1Fn = void (*)(char, int, cuComplex, const cuComplex*, int, const cuComplex*, int, cuComplex*, int);
using Zher2V1Fn = void (*)(char, int, cuDoubleComplex, const cuDoubleComplex*, int, const cuDoubleComplex*, int, cuDoubleComplex*, int);
// her2k v2（alpha complex、**beta real**）。
using Cher2kV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int, int, const cuComplex*, const cuComplex*, int, const cuComplex*, int, const float*, cuComplex*, int);
using Zher2kV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int, int, const cuDoubleComplex*, const cuDoubleComplex*, int, const cuDoubleComplex*, int, const double*, cuDoubleComplex*, int);
// her2k _v2_64。
using Cher2k64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int64_t, int64_t, const cuComplex*, const cuComplex*, int64_t, const cuComplex*, int64_t, const float*, cuComplex*, int64_t);
using Zher2k64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int64_t, int64_t, const cuDoubleComplex*, const cuDoubleComplex*, int64_t, const cuDoubleComplex*, int64_t, const double*, cuDoubleComplex*, int64_t);
// her2k v1 base（alpha complex 传值、beta real 传值）。
using Cher2kV1Fn = void (*)(char, char, int, int, cuComplex, const cuComplex*, int, const cuComplex*, int, float, cuComplex*, int);
using Zher2kV1Fn = void (*)(char, char, int, int, cuDoubleComplex, const cuDoubleComplex*, int, const cuDoubleComplex*, int, double, cuDoubleComplex*, int);
// herk v2（alpha/beta **real**）。
using CherkV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int, int, const float*, const cuComplex*, int, const float*, cuComplex*, int);
using ZherkV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int, int, const double*, const cuDoubleComplex*, int, const double*, cuDoubleComplex*, int);
// herk _v2_64。
using Cherk64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int64_t, int64_t, const float*, const cuComplex*, int64_t, const float*, cuComplex*, int64_t);
using Zherk64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int64_t, int64_t, const double*, const cuDoubleComplex*, int64_t, const double*, cuDoubleComplex*, int64_t);
// herk v1 base（alpha/beta real 传值）。
using CherkV1Fn = void (*)(char, char, int, int, float, const cuComplex*, int, float, cuComplex*, int);
using ZherkV1Fn = void (*)(char, char, int, int, double, const cuDoubleComplex*, int, double, cuDoubleComplex*, int);
// herkx（**无 v1 / 无宏** —— v2 形态；alpha complex、beta real）。
using CherkxV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int, int, const cuComplex*, const cuComplex*, int, const cuComplex*, int, const float*, cuComplex*, int);
using Cherkx64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int64_t, int64_t, const cuComplex*, const cuComplex*, int64_t, const cuComplex*, int64_t, const float*, cuComplex*, int64_t);
using ZherkxV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int, int, const cuDoubleComplex*, const cuDoubleComplex*, int, const cuDoubleComplex*, int, const double*, cuDoubleComplex*, int);
using Zherkx64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int64_t, int64_t, const cuDoubleComplex*, const cuDoubleComplex*, int64_t, const cuDoubleComplex*, int64_t, const double*, cuDoubleComplex*, int64_t);
// Ex / 3mEx（**仅 C 型**；A/C void* + cudaDataType；alpha/beta **real float***）。
using CherkExFn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int, int, const float*, const void*, cudaDataType, int, const float*, void*, cudaDataType, int);
using CherkEx64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int64_t, int64_t, const float*, const void*, cudaDataType, int64_t, const float*, void*, cudaDataType, int64_t);
using Cherk3mExFn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int, int, const float*, const void*, cudaDataType, int, const float*, void*, cudaDataType, int);
using Cherk3mEx64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int64_t, int64_t, const float*, const void*, cudaDataType, int64_t, const float*, void*, cudaDataType, int64_t);

// ── 归一化（枚举/char → 内核整数；-1 = 转发）──────────────────────────────────
inline int NormalizeUplo(cublasFillMode_t uplo) {
  if (uplo == CUBLAS_FILL_MODE_LOWER) return 0;
  if (uplo == CUBLAS_FILL_MODE_UPPER) return 1;
  return -1;  // FULL=2 / 非法 → 官方 rc=7 XERBLA「param 1」（deg uplofull/uplo7）
}
// **T 与 C 都归 1 = 共轭转置**（hkt 探针：T 接受且 T≡C 逐位 ×3 op ×2T ——
// 与 syrk 族「C≡T 无共轭」相反，本族是共轭 camp）。
inline int NormalizeTransHerm(cublasOperation_t trans) {
  if (trans == CUBLAS_OP_N) return 0;
  if (trans == CUBLAS_OP_T || trans == CUBLAS_OP_C) return 1;
  return -1;  // OP_CONJG=3 / 7 / 非法 → 官方 rc=7「param 2」（deg trans7）
}
inline int NormalizeUploChar(char uplo) {
  if (uplo == 'l' || uplo == 'L') return 0;
  if (uplo == 'u' || uplo == 'U') return 1;
  return -1;  // 其余 → 官方 XERBLA no-op C 不变（v1deg uploX）→ 转发
}
inline int NormalizeTransChar(char trans) {
  if (trans == 'n' || trans == 'N') return 0;
  if (trans == 't' || trans == 'T' || trans == 'c' || trans == 'C') return 1;  // 共轭
  return -1;  // 其余 → 官方 XERBLA no-op（v1deg transX）→ 转发
}

// 维度上限：每参数 ≤ INT32_MAX 且 A/B/C/x/y 跨度 ≤ INT32_MAX（内核 int 形参；
// 跨度检查让「每参数都合法但乘积超 int32」的组合也转发 —— 内核 int 索引 UB 防线）。
// C 跨度 (n-1)*ldc + n ≤ INT32_MAX 且 ldc ≥ n ⟹ n·n ≤ INT32_MAX（内核 total 安全）。
constexpr int64_t kMaxDimension = 2147483647LL;

// 元素字节数（C 型 cuComplex=8 / Z 型 cuDoubleComplex=16）。
inline int64_t ElemBytes(HerType type) { return type == HerType::kC32 ? 8 : 16; }

// 指针范围重叠（her/her2 的 x/y 与原地 A 的竞态防线；halias 探针：官方 x⊂A
// 正确但本内核一线程一输出元素在重叠下读写竞态 → 转发）。
inline bool RangesOverlap(const void* p1, int64_t bytes1, const void* p2, int64_t bytes2) {
  if (p1 == nullptr || p2 == nullptr || bytes1 <= 0 || bytes2 <= 0) return false;
  const uintptr_t a1 = reinterpret_cast<uintptr_t>(p1);
  const uintptr_t a2 = reinterpret_cast<uintptr_t>(p2);
  const uintptr_t b1 = a1 + static_cast<uintptr_t>(bytes1);
  const uintptr_t b2 = a2 + static_cast<uintptr_t>(bytes2);
  return a1 < b2 && a2 < b1;
}

// pointer mode 检查（必须 HOST —— DEVICE → 转发 = hybrid 正常面，非 EP）。
// ⚠ 不复用 typedgemm::CheckPointerModeHost（它计 typedgemm 的计数器 —— 会污染
// 别族观测）；用同一公开 getter + 本族计数器（syrk/trmm 同款）。
bool CheckPointerModeHostHer(cublasHandle_t handle) {
  opencuda::cublas::typedgemm::GetPointerModeFn get = ResolveGetPointerMode();
  if (get == nullptr) {
    NoteHerReject(kRPointerMode);
    return false;
  }
  cublasPointerMode_t mode = CUBLAS_POINTER_MODE_DEVICE;
  if (get(handle, &mode) != CUBLAS_STATUS_SUCCESS) {
    NoteHerReject(kRPointerMode);
    return false;
  }
  if (mode != CUBLAS_POINTER_MODE_HOST) {
    NoteHerReject(kRPointerMode);
    return false;
  }
  return true;
}

// 本地启动收尾：
//   kGemmNoContext → false（一批都没启动 → 上层转发放行，不计原因）；
//   0 / 其他       → true（计数 local；成功 SUCCESS / 失败映射、绝不转发）。
bool FinishHerLocal(int lrc, int type_fam, int op_fam, const char* symbol,
                    cublasStatus_t* status) {
  if (lrc == opencuda::kernels::kGemmNoContext) {
    return false;
  }
  NoteHerLocal(type_fam, op_fam);
  opencuda::forward::RecordCall("cublas", symbol, /*forwarded=*/false);
  if (lrc == 0) {
    *status = CUBLAS_STATUS_SUCCESS;
    return true;
  }
  NoteHerReject(kRDriverLaunch);
  *status = MapDriverErrorToCublasStatus(lrc);
  return true;
}

// ── her 族本地核心（v2 / _v2_64 / Ex / v1 共用）────────────────────────────────
// is_v2=false（v1）：跳过 ①（无 handle）与 ⑨⑩（alpha/beta 传值 → 指针模式无关；
// 默认流）。ex_atype/ex_ctype < 0 = 非 Ex 符号（跳过 ⑫）。
// op（统计族）：0=her；1=her2；2=her2k；3=herk；4=herkx；5=Ex（=herk 内核语义）。
// 内核 op：her→0；her2→1；her2k→2；herk/Ex→3；herkx→4。
// her/her2：C 参数 = A（原地）；x/y/incx/incy 有效；beta=nullptr；k=0。
// 矩阵 op：x/y=nullptr；incx/incy 忽略。
bool TryLocalHer(cublasHandle_t handle, bool is_v2, int op, int uplo, int trans, int64_t n,
                 int64_t k, const void* alpha, const void* A, int64_t lda, const void* B,
                 int64_t ldb, const void* beta, void* C, int64_t ldc, const void* x, int64_t incx,
                 const void* y, int64_t incy, HerType type, int type_fam, int op_fam,
                 const char* symbol, int ex_atype, int ex_ctype, cublasStatus_t* status) {
  const bool vecOp = (op == 0 || op == 1);        // her / her2（向量 + 原地 A）
  const int kernelOp = (op == 5) ? 3 : (op <= 4 ? op : 0);  // Ex → herk 内核
  // ① handle 非空（仅 v2/_64/Ex；官方 NULL handle rc=1 不崩 → 交给官方）。
  if (is_v2 && handle == nullptr) {
    NoteHerReject(kRNullHandle);
    return false;
  }
  // ② 指针非空（官方：alpha/beta/C NULL rc=7 同步拒；x/y/A/B NULL rc=0 + 异步
  //    fault 700（毒化）；her 的 NULL A 例外 rc=0 干净 —— null 探针逐参数实证；
  //    全部转发忠实）。
  if (alpha == nullptr) {
    NoteHerReject(kRNullPointer);
    return false;
  }
  if (vecOp) {
    if (A == nullptr || x == nullptr || (op == 1 && y == nullptr)) {
      NoteHerReject(kRNullPointer);
      return false;
    }
  } else {
    if (A == nullptr || C == nullptr || beta == nullptr) {
      NoteHerReject(kRNullPointer);
      return false;
    }
    // ⚠ 「有 B」= her2k(2) / herkx(4) —— **Ex(5) 是 herk 语义无 B**（首跑教训：
    // op != 3 判据把 Ex 当有 B → null_pointer 误拒 → ex_local=0）。
    if ((op == 2 || op == 4) && B == nullptr) {
      NoteHerReject(kRNullPointer);
      return false;
    }
  }
  // ③ uplo ∈ {L, U}（FULL/非法 → 官方 rc=7 XERBLA）。
  if (uplo < 0) {
    NoteHerReject(kRUploInvalid);
    return false;
  }
  // ④ trans ∈ {N, T, C}（T/C 已归一 1 = 共轭 —— hkt 钉死；非法 → 官方 rc=7）。
  //    her/her2 无 trans（调用方传 0）。
  if (!vecOp && trans < 0) {
    NoteHerReject(kRTransInvalid);
    return false;
  }
  // ⑤ 维度为正（n=0 官方 no-op；k=0 官方 β 项；<0 官方 rc=7 → 全转发）。
  if (n <= 0 || (!vecOp && k <= 0)) {
    NoteHerReject(kRShapeNonPositive);
    return false;
  }
  // ⑥ incx/incy ≥ 1（=0 官方 rc=7 param 5；<0 官方接受非朴素 —— 都转发）。
  if (vecOp) {
    if (incx < 1 || (op == 1 && incy < 1)) {
      NoteHerReject(kRIncxInvalid);
      return false;
    }
  }
  // ⑦ 前导维够（trans=N lda≥n / T/C lda≥k；ldb 同；ldc≥n；her/her2 lda≥n；
  //    官方 rc=7「param 7/9/10/12」—— deg 探针逐族实证）。
  if (vecOp) {
    if (lda < n) {
      NoteHerReject(kRLeadingDim);
      return false;
    }
  } else {
    const int64_t lda_min = (trans == 0) ? n : k;
    if (lda < lda_min || ldc < n) {
      NoteHerReject(kRLeadingDim);
      return false;
    }
    if (op == 2 || op == 4) {  // her2k / herkx 才有 B（herk/Ex 单操作数）
      const int64_t ldb_min = (trans == 0) ? n : k;
      if (ldb < ldb_min) {
        NoteHerReject(kRLeadingDim);
        return false;
      }
    }
  }
  // ⑧ 维度上限 + A/B/C/x/y 跨度 ≤ INT32_MAX。
  if (n > kMaxDimension || lda > kMaxDimension || ldc > kMaxDimension ||
      (!vecOp && (k > kMaxDimension || ldb > kMaxDimension)) ||
      (vecOp && (incx > kMaxDimension || (op == 1 && incy > kMaxDimension)))) {
    NoteHerReject(kRDimTooLarge);
    return false;
  }
  // A 跨度：her/her2 原地 n×n@lda → (n-1)*lda + n；矩阵 trans=N 存 lda×k →
  // (k-1)*lda + n；trans=1 存 lda×n → (n-1)*lda + k。
  const int64_t a_span = vecOp ? ((n - 1) * lda + n)
                               : ((trans == 0) ? ((k - 1) * lda + n) : ((n - 1) * lda + k));
  if (a_span > kMaxDimension) {
    NoteHerReject(kRDimTooLarge);
    return false;
  }
  if (!vecOp && (op == 2 || op == 4)) {
    const int64_t b_span =
        (trans == 0) ? ((k - 1) * ldb + n) : ((n - 1) * ldb + k);
    if (b_span > kMaxDimension) {
      NoteHerReject(kRDimTooLarge);
      return false;
    }
  }
  if ((n - 1) * ldc + n > kMaxDimension) {
    NoteHerReject(kRDimTooLarge);
    return false;
  }
  if (vecOp) {
    const int64_t x_span = (n - 1) * incx + 1;
    if (x_span > kMaxDimension || (op == 1 && (n - 1) * incy + 1 > kMaxDimension)) {
      NoteHerReject(kRDimTooLarge);
      return false;
    }
  }
  // ⑨ pointer mode == HOST（仅 v2/_64/Ex；DEVICE → 转发 = hybrid 正常面）。
  //    v1 alpha/beta 传值 → 指针模式无关（沿 trsm/symm-hemm/syrk 先例）。
  if (is_v2 && !CheckPointerModeHostHer(handle)) {
    return false;
  }
  // ⑩ stream（仅 v2/_64/Ex）。⚠ **无 in-place 拒绝**（矩阵 op 的 C 既读（β 项
  //    存在时）既写是固有模式；内核逐元素先读后写天然安全 —— 单线程无竞态）。
  CUstream stream = nullptr;
  if (is_v2) {
    if (!ResolveStream(handle, &stream)) {
      NoteHerReject(kRStream);
      return false;
    }
  }
  // ⑪ 混叠：矩阵 op C==A / C==B（官方静默损坏 → 转发忠实，halias 探针 e=1.0）；
  //    her/her2 x/y 与 A 范围重叠（官方正确但本内核竞态 —— RangesOverlap）。
  //    部分重叠/偏移混叠矩阵 op 不检测（沿先例同款限制，诚实标注）。
  if (vecOp) {
    const int64_t elem = ElemBytes(type);
    const int64_t a_bytes = a_span * elem;
    const int64_t x_bytes = ((n - 1) * incx + 1) * elem;
    const int64_t y_bytes = ((n - 1) * incy + 1) * elem;
    if (RangesOverlap(x, x_bytes, C, a_bytes) ||
        (op == 1 && RangesOverlap(y, y_bytes, C, a_bytes))) {
      NoteHerReject(kRAliasing);
      return false;
    }
  } else if (C == A || ((op == 2 || op == 4) && C == B)) {
    NoteHerReject(kRAliasing);
    return false;
  }
  // ⑫ Ex 类型组合（仅 Ex/3mEx 符号；非 (C_32F, C_32F) → 转发 = hybrid 正常面
  //    —— SA-0116/0129 准入先例；官方不支持组合 rc=15 NOT_SUPPORTED）。
  if (ex_atype >= 0 && (ex_atype != (int)CUDA_C_32F || ex_ctype != (int)CUDA_C_32F)) {
    NoteHerReject(kRExType);
    return false;
  }

  opencuda::kernels::HerProblem p;
  const bool hasB = (!vecOp && (op == 2 || op == 4));  // her2k / herkx（Ex=herk 语义无 B）
  p.a = A;
  p.b = hasB ? B : nullptr;
  p.c = vecOp ? const_cast<void*>(A) : C;  // her/her2 原地：c == a
  p.x = vecOp ? x : nullptr;
  p.y = (op == 1) ? y : nullptr;
  p.alpha = alpha;  // host 指针（启动器按 (op,type) 解引用；pointer mode HOST 已
                    // 确认 / v1 传值栈地址 / Ex real float*）
  p.beta = vecOp ? nullptr : beta;  // 同上（real）
  p.n = static_cast<int>(n);
  p.k = vecOp ? 0 : static_cast<int>(k);
  p.lda = static_cast<int>(lda);
  p.ldb = hasB ? static_cast<int>(ldb) : 0;
  p.ldc = vecOp ? static_cast<int>(lda) : static_cast<int>(ldc);  // her/her2 无独立 C
  p.incx = vecOp ? static_cast<int>(incx) : 1;
  p.incy = (op == 1) ? static_cast<int>(incy) : 1;
  p.trans = vecOp ? 0 : trans;
  p.uplo = uplo;
  p.op = kernelOp;
  p.stream = stream;
  const int lrc = opencuda::kernels::LaunchHer(type, p);
  return FinishHerLocal(lrc, type_fam, op_fam, symbol, status);
}

// ── v1 本地核心（char 已归一化、无 handle、alpha/beta 传值栈地址、默认流）──────────
// 返回 true → 本地路径完结（v1 无返回值；成功或启动失败都不再转发）；
// false → 转发官方 v1（官方自己面对；v1 不毒化已探针实证，但单测仍用 CPU 参照）。
bool TryLocalHerV1(int op, int uplo, int trans, int64_t n, int64_t k, const void* alpha,
                   const void* A, int64_t lda, const void* B, int64_t ldb, const void* beta,
                   void* C, int64_t ldc, const void* x, int64_t incx, const void* y, int64_t incy,
                   HerType type, int type_fam, int op_fam, const char* symbol) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  return TryLocalHer(nullptr, false, op, uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
                     x, incx, y, incy, type, type_fam, op_fam, symbol, -1, -1, &status);
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// her _v2（2 个）—— 强定义写在一行（gen_forwarders 自动剔除弱桩）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasCher_v2(cublasHandle_t handle, cublasFillMode_t uplo, int n, const float* alpha, const cuComplex* x, int incx, cuComplex* A, int lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalHer(handle, true, 0, NormalizeUplo(uplo), 0, n, 0, alpha, A, lda, nullptr, 0, nullptr, A, lda, x, incx, nullptr, 1, HerType::kC32, opencuda::cublas::kHerTC, opencuda::cublas::kHerOpHer, "cublasCher_v2", -1, -1, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CherV2Fn>("cublas", "cublasCher_v2", handle, uplo, n, alpha, x, incx, A, lda);
}

extern "C" cublasStatus_t cublasZher_v2(cublasHandle_t handle, cublasFillMode_t uplo, int n, const double* alpha, const cuDoubleComplex* x, int incx, cuDoubleComplex* A, int lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalHer(handle, true, 0, NormalizeUplo(uplo), 0, n, 0, alpha, A, lda, nullptr, 0, nullptr, A, lda, x, incx, nullptr, 1, HerType::kZ64, opencuda::cublas::kHerTZ, opencuda::cublas::kHerOpHer, "cublasZher_v2", -1, -1, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZherV2Fn>("cublas", "cublasZher_v2", handle, uplo, n, alpha, x, incx, A, lda);
}

// ════════════════════════════════════════════════════════════════════════════
// her _v2_64（2 个；int64 维度 → ⑧ 范围检查）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasCher_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, int64_t n, const float* alpha, const cuComplex* x, int64_t incx, cuComplex* A, int64_t lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalHer(handle, true, 0, NormalizeUplo(uplo), 0, n, 0, alpha, A, lda, nullptr, 0, nullptr, A, lda, x, incx, nullptr, 1, HerType::kC32, opencuda::cublas::kHerTC, opencuda::cublas::kHerOpHer, "cublasCher_v2_64", -1, -1, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Cher64Fn>("cublas", "cublasCher_v2_64", handle, uplo, n, alpha, x, incx, A, lda);
}

extern "C" cublasStatus_t cublasZher_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, int64_t n, const double* alpha, const cuDoubleComplex* x, int64_t incx, cuDoubleComplex* A, int64_t lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalHer(handle, true, 0, NormalizeUplo(uplo), 0, n, 0, alpha, A, lda, nullptr, 0, nullptr, A, lda, x, incx, nullptr, 1, HerType::kZ64, opencuda::cublas::kHerTZ, opencuda::cublas::kHerOpHer, "cublasZher_v2_64", -1, -1, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Zher64Fn>("cublas", "cublasZher_v2_64", handle, uplo, n, alpha, x, incx, A, lda);
}

// ════════════════════════════════════════════════════════════════════════════
// her v1 base（2 个）—— 无 handle、char uplo、alpha real 传值、默认流、void 返回。
// ════════════════════════════════════════════════════════════════════════════

extern "C" void cublasCher(char uplo, int n, float alpha, const cuComplex* x, int incx, cuComplex* A, int lda) {
  if (TryLocalHerV1(0, NormalizeUploChar(uplo), 0, n, 0, &alpha, A, lda, nullptr, 0, nullptr, A, lda, x, incx, nullptr, 1, HerType::kC32, opencuda::cublas::kHerTC, opencuda::cublas::kHerOpHer, "cublasCher")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<CherV1Fn>("cublas", "cublasCher", uplo, n, alpha, x, incx, A, lda);
}

extern "C" void cublasZher(char uplo, int n, double alpha, const cuDoubleComplex* x, int incx, cuDoubleComplex* A, int lda) {
  if (TryLocalHerV1(0, NormalizeUploChar(uplo), 0, n, 0, &alpha, A, lda, nullptr, 0, nullptr, A, lda, x, incx, nullptr, 1, HerType::kZ64, opencuda::cublas::kHerTZ, opencuda::cublas::kHerOpHer, "cublasZher")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<ZherV1Fn>("cublas", "cublasZher", uplo, n, alpha, x, incx, A, lda);
}

// ════════════════════════════════════════════════════════════════════════════
// her2 _v2（2 个）—— 双项 α·x·yᴴ + conj(α)·y·xᴴ；原地 A；α complex。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasCher2_v2(cublasHandle_t handle, cublasFillMode_t uplo, int n, const cuComplex* alpha, const cuComplex* x, int incx, const cuComplex* y, int incy, cuComplex* A, int lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalHer(handle, true, 1, NormalizeUplo(uplo), 0, n, 0, alpha, A, lda, nullptr, 0, nullptr, A, lda, x, incx, y, incy, HerType::kC32, opencuda::cublas::kHerTC, opencuda::cublas::kHerOpHer2, "cublasCher2_v2", -1, -1, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Cher2V2Fn>("cublas", "cublasCher2_v2", handle, uplo, n, alpha, x, incx, y, incy, A, lda);
}

extern "C" cublasStatus_t cublasZher2_v2(cublasHandle_t handle, cublasFillMode_t uplo, int n, const cuDoubleComplex* alpha, const cuDoubleComplex* x, int incx, const cuDoubleComplex* y, int incy, cuDoubleComplex* A, int lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalHer(handle, true, 1, NormalizeUplo(uplo), 0, n, 0, alpha, A, lda, nullptr, 0, nullptr, A, lda, x, incx, y, incy, HerType::kZ64, opencuda::cublas::kHerTZ, opencuda::cublas::kHerOpHer2, "cublasZher2_v2", -1, -1, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Zher2V2Fn>("cublas", "cublasZher2_v2", handle, uplo, n, alpha, x, incx, y, incy, A, lda);
}

// ════════════════════════════════════════════════════════════════════════════
// her2 _v2_64（2 个；int64 维度）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasCher2_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, int64_t n, const cuComplex* alpha, const cuComplex* x, int64_t incx, const cuComplex* y, int64_t incy, cuComplex* A, int64_t lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalHer(handle, true, 1, NormalizeUplo(uplo), 0, n, 0, alpha, A, lda, nullptr, 0, nullptr, A, lda, x, incx, y, incy, HerType::kC32, opencuda::cublas::kHerTC, opencuda::cublas::kHerOpHer2, "cublasCher2_v2_64", -1, -1, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Cher264Fn>("cublas", "cublasCher2_v2_64", handle, uplo, n, alpha, x, incx, y, incy, A, lda);
}

extern "C" cublasStatus_t cublasZher2_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, int64_t n, const cuDoubleComplex* alpha, const cuDoubleComplex* x, int64_t incx, const cuDoubleComplex* y, int64_t incy, cuDoubleComplex* A, int64_t lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalHer(handle, true, 1, NormalizeUplo(uplo), 0, n, 0, alpha, A, lda, nullptr, 0, nullptr, A, lda, x, incx, y, incy, HerType::kZ64, opencuda::cublas::kHerTZ, opencuda::cublas::kHerOpHer2, "cublasZher2_v2_64", -1, -1, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Zher264Fn>("cublas", "cublasZher2_v2_64", handle, uplo, n, alpha, x, incx, y, incy, A, lda);
}

// ════════════════════════════════════════════════════════════════════════════
// her2 v1 base（2 个）—— alpha complex 传值。
// ════════════════════════════════════════════════════════════════════════════

extern "C" void cublasCher2(char uplo, int n, cuComplex alpha, const cuComplex* x, int incx, const cuComplex* y, int incy, cuComplex* A, int lda) {
  if (TryLocalHerV1(1, NormalizeUploChar(uplo), 0, n, 0, &alpha, A, lda, nullptr, 0, nullptr, A, lda, x, incx, y, incy, HerType::kC32, opencuda::cublas::kHerTC, opencuda::cublas::kHerOpHer2, "cublasCher2")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<Cher2V1Fn>("cublas", "cublasCher2", uplo, n, alpha, x, incx, y, incy, A, lda);
}

extern "C" void cublasZher2(char uplo, int n, cuDoubleComplex alpha, const cuDoubleComplex* x, int incx, const cuDoubleComplex* y, int incy, cuDoubleComplex* A, int lda) {
  if (TryLocalHerV1(1, NormalizeUploChar(uplo), 0, n, 0, &alpha, A, lda, nullptr, 0, nullptr, A, lda, x, incx, y, incy, HerType::kZ64, opencuda::cublas::kHerTZ, opencuda::cublas::kHerOpHer2, "cublasZher2")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<Zher2V1Fn>("cublas", "cublasZher2", uplo, n, alpha, x, incx, y, incy, A, lda);
}

// ════════════════════════════════════════════════════════════════════════════
// her2k _v2（2 个）—— 双项 α·op(A)op(B)ᴴ + conj(α)·op(B)op(A)ᴴ + βC；β real。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasCher2k_v2(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int n, int k, const cuComplex* alpha, const cuComplex* A, int lda, const cuComplex* B, int ldb, const float* beta, cuComplex* C, int ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalHer(handle, true, 2, NormalizeUplo(uplo), NormalizeTransHerm(trans), n, k, alpha, A, lda, B, ldb, beta, C, ldc, nullptr, 1, nullptr, 1, HerType::kC32, opencuda::cublas::kHerTC, opencuda::cublas::kHerOpHer2k, "cublasCher2k_v2", -1, -1, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Cher2kV2Fn>("cublas", "cublasCher2k_v2", handle, uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

extern "C" cublasStatus_t cublasZher2k_v2(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int n, int k, const cuDoubleComplex* alpha, const cuDoubleComplex* A, int lda, const cuDoubleComplex* B, int ldb, const double* beta, cuDoubleComplex* C, int ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalHer(handle, true, 2, NormalizeUplo(uplo), NormalizeTransHerm(trans), n, k, alpha, A, lda, B, ldb, beta, C, ldc, nullptr, 1, nullptr, 1, HerType::kZ64, opencuda::cublas::kHerTZ, opencuda::cublas::kHerOpHer2k, "cublasZher2k_v2", -1, -1, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Zher2kV2Fn>("cublas", "cublasZher2k_v2", handle, uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

// ════════════════════════════════════════════════════════════════════════════
// her2k _v2_64（2 个；int64 维度）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasCher2k_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int64_t n, int64_t k, const cuComplex* alpha, const cuComplex* A, int64_t lda, const cuComplex* B, int64_t ldb, const float* beta, cuComplex* C, int64_t ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalHer(handle, true, 2, NormalizeUplo(uplo), NormalizeTransHerm(trans), n, k, alpha, A, lda, B, ldb, beta, C, ldc, nullptr, 1, nullptr, 1, HerType::kC32, opencuda::cublas::kHerTC, opencuda::cublas::kHerOpHer2k, "cublasCher2k_v2_64", -1, -1, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Cher2k64Fn>("cublas", "cublasCher2k_v2_64", handle, uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

extern "C" cublasStatus_t cublasZher2k_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int64_t n, int64_t k, const cuDoubleComplex* alpha, const cuDoubleComplex* A, int64_t lda, const cuDoubleComplex* B, int64_t ldb, const double* beta, cuDoubleComplex* C, int64_t ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalHer(handle, true, 2, NormalizeUplo(uplo), NormalizeTransHerm(trans), n, k, alpha, A, lda, B, ldb, beta, C, ldc, nullptr, 1, nullptr, 1, HerType::kZ64, opencuda::cublas::kHerTZ, opencuda::cublas::kHerOpHer2k, "cublasZher2k_v2_64", -1, -1, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Zher2k64Fn>("cublas", "cublasZher2k_v2_64", handle, uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

// ════════════════════════════════════════════════════════════════════════════
// her2k v1 base（2 个）—— alpha complex 传值、beta real 传值。
// ════════════════════════════════════════════════════════════════════════════

extern "C" void cublasCher2k(char uplo, char trans, int n, int k, cuComplex alpha, const cuComplex* A, int lda, const cuComplex* B, int ldb, float beta, cuComplex* C, int ldc) {
  if (TryLocalHerV1(2, NormalizeUploChar(uplo), NormalizeTransChar(trans), n, k, &alpha, A, lda, B, ldb, &beta, C, ldc, nullptr, 1, nullptr, 1, HerType::kC32, opencuda::cublas::kHerTC, opencuda::cublas::kHerOpHer2k, "cublasCher2k")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<Cher2kV1Fn>("cublas", "cublasCher2k", uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

extern "C" void cublasZher2k(char uplo, char trans, int n, int k, cuDoubleComplex alpha, const cuDoubleComplex* A, int lda, const cuDoubleComplex* B, int ldb, double beta, cuDoubleComplex* C, int ldc) {
  if (TryLocalHerV1(2, NormalizeUploChar(uplo), NormalizeTransChar(trans), n, k, &alpha, A, lda, B, ldb, &beta, C, ldc, nullptr, 1, nullptr, 1, HerType::kZ64, opencuda::cublas::kHerTZ, opencuda::cublas::kHerOpHer2k, "cublasZher2k")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<Zher2kV1Fn>("cublas", "cublasZher2k", uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

// ════════════════════════════════════════════════════════════════════════════
// herk _v2（2 个）—— α·op(A)op(A)ᴴ + βC；α/β real；trans 共轭 camp。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasCherk_v2(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int n, int k, const float* alpha, const cuComplex* A, int lda, const float* beta, cuComplex* C, int ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalHer(handle, true, 3, NormalizeUplo(uplo), NormalizeTransHerm(trans), n, k, alpha, A, lda, nullptr, 0, beta, C, ldc, nullptr, 1, nullptr, 1, HerType::kC32, opencuda::cublas::kHerTC, opencuda::cublas::kHerOpHerk, "cublasCherk_v2", -1, -1, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CherkV2Fn>("cublas", "cublasCherk_v2", handle, uplo, trans, n, k, alpha, A, lda, beta, C, ldc);
}

extern "C" cublasStatus_t cublasZherk_v2(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int n, int k, const double* alpha, const cuDoubleComplex* A, int lda, const double* beta, cuDoubleComplex* C, int ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalHer(handle, true, 3, NormalizeUplo(uplo), NormalizeTransHerm(trans), n, k, alpha, A, lda, nullptr, 0, beta, C, ldc, nullptr, 1, nullptr, 1, HerType::kZ64, opencuda::cublas::kHerTZ, opencuda::cublas::kHerOpHerk, "cublasZherk_v2", -1, -1, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZherkV2Fn>("cublas", "cublasZherk_v2", handle, uplo, trans, n, k, alpha, A, lda, beta, C, ldc);
}

// ════════════════════════════════════════════════════════════════════════════
// herk _v2_64（2 个；int64 维度）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasCherk_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int64_t n, int64_t k, const float* alpha, const cuComplex* A, int64_t lda, const float* beta, cuComplex* C, int64_t ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalHer(handle, true, 3, NormalizeUplo(uplo), NormalizeTransHerm(trans), n, k, alpha, A, lda, nullptr, 0, beta, C, ldc, nullptr, 1, nullptr, 1, HerType::kC32, opencuda::cublas::kHerTC, opencuda::cublas::kHerOpHerk, "cublasCherk_v2_64", -1, -1, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Cherk64Fn>("cublas", "cublasCherk_v2_64", handle, uplo, trans, n, k, alpha, A, lda, beta, C, ldc);
}

extern "C" cublasStatus_t cublasZherk_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int64_t n, int64_t k, const double* alpha, const cuDoubleComplex* A, int64_t lda, const double* beta, cuDoubleComplex* C, int64_t ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalHer(handle, true, 3, NormalizeUplo(uplo), NormalizeTransHerm(trans), n, k, alpha, A, lda, nullptr, 0, beta, C, ldc, nullptr, 1, nullptr, 1, HerType::kZ64, opencuda::cublas::kHerTZ, opencuda::cublas::kHerOpHerk, "cublasZherk_v2_64", -1, -1, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Zherk64Fn>("cublas", "cublasZherk_v2_64", handle, uplo, trans, n, k, alpha, A, lda, beta, C, ldc);
}

// ════════════════════════════════════════════════════════════════════════════
// herk v1 base（2 个）—— alpha/beta real 传值。
// ════════════════════════════════════════════════════════════════════════════

extern "C" void cublasCherk(char uplo, char trans, int n, int k, float alpha, const cuComplex* A, int lda, float beta, cuComplex* C, int ldc) {
  if (TryLocalHerV1(3, NormalizeUploChar(uplo), NormalizeTransChar(trans), n, k, &alpha, A, lda, nullptr, 0, &beta, C, ldc, nullptr, 1, nullptr, 1, HerType::kC32, opencuda::cublas::kHerTC, opencuda::cublas::kHerOpHerk, "cublasCherk")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<CherkV1Fn>("cublas", "cublasCherk", uplo, trans, n, k, alpha, A, lda, beta, C, ldc);
}

extern "C" void cublasZherk(char uplo, char trans, int n, int k, double alpha, const cuDoubleComplex* A, int lda, double beta, cuDoubleComplex* C, int ldc) {
  if (TryLocalHerV1(3, NormalizeUploChar(uplo), NormalizeTransChar(trans), n, k, &alpha, A, lda, nullptr, 0, &beta, C, ldc, nullptr, 1, nullptr, 1, HerType::kZ64, opencuda::cublas::kHerTZ, opencuda::cublas::kHerOpHerk, "cublasZherk")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<ZherkV1Fn>("cublas", "cublasZherk", uplo, trans, n, k, alpha, A, lda, beta, C, ldc);
}

// ════════════════════════════════════════════════════════════════════════════
// herkx（2 个）—— 单项 α·op(A)op(B)ᴴ + βC；α complex、β real；**无 v1 / 无宏**
// （cublasCherkx 即 v2 形态；cublas_v2.h 无其宏 —— 实核）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasCherkx(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int n, int k, const cuComplex* alpha, const cuComplex* A, int lda, const cuComplex* B, int ldb, const float* beta, cuComplex* C, int ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalHer(handle, true, 4, NormalizeUplo(uplo), NormalizeTransHerm(trans), n, k, alpha, A, lda, B, ldb, beta, C, ldc, nullptr, 1, nullptr, 1, HerType::kC32, opencuda::cublas::kHerTC, opencuda::cublas::kHerOpHerkx, "cublasCherkx", -1, -1, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CherkxV2Fn>("cublas", "cublasCherkx", handle, uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

extern "C" cublasStatus_t cublasZherkx(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int n, int k, const cuDoubleComplex* alpha, const cuDoubleComplex* A, int lda, const cuDoubleComplex* B, int ldb, const double* beta, cuDoubleComplex* C, int ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalHer(handle, true, 4, NormalizeUplo(uplo), NormalizeTransHerm(trans), n, k, alpha, A, lda, B, ldb, beta, C, ldc, nullptr, 1, nullptr, 1, HerType::kZ64, opencuda::cublas::kHerTZ, opencuda::cublas::kHerOpHerkx, "cublasZherkx", -1, -1, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZherkxV2Fn>("cublas", "cublasZherkx", handle, uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

// ════════════════════════════════════════════════════════════════════════════
// herkx _64（2 个；int64 维度）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasCherkx_64(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int64_t n, int64_t k, const cuComplex* alpha, const cuComplex* A, int64_t lda, const cuComplex* B, int64_t ldb, const float* beta, cuComplex* C, int64_t ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalHer(handle, true, 4, NormalizeUplo(uplo), NormalizeTransHerm(trans), n, k, alpha, A, lda, B, ldb, beta, C, ldc, nullptr, 1, nullptr, 1, HerType::kC32, opencuda::cublas::kHerTC, opencuda::cublas::kHerOpHerkx, "cublasCherkx_64", -1, -1, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Cherkx64Fn>("cublas", "cublasCherkx_64", handle, uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

extern "C" cublasStatus_t cublasZherkx_64(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int64_t n, int64_t k, const cuDoubleComplex* alpha, const cuDoubleComplex* A, int64_t lda, const cuDoubleComplex* B, int64_t ldb, const double* beta, cuDoubleComplex* C, int64_t ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalHer(handle, true, 4, NormalizeUplo(uplo), NormalizeTransHerm(trans), n, k, alpha, A, lda, B, ldb, beta, C, ldc, nullptr, 1, nullptr, 1, HerType::kZ64, opencuda::cublas::kHerTZ, opencuda::cublas::kHerOpHerkx, "cublasZherkx_64", -1, -1, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Zherkx64Fn>("cublas", "cublasZherkx_64", handle, uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

// ════════════════════════════════════════════════════════════════════════════
// Ex / 3mEx（4 个；**仅 C 型**）—— 准入 ⑫：(C_32F, C_32F) → 本地（≡ Cherk_v2
// 逐位 —— hex_c32f 探针钉死；herk 内核语义，α/β real float*）；其它组合 → 转发
// + ex_type 计数（hybrid 正常面 —— SA-0116/0129 先例；官方不支持组合 rc=15）。
// 3mEx 本地 = 标准复数 herk（Karatsuba 数值差 ~4.8e-8 —— hex_3m 探针；容差覆盖
// 申报）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasCherkEx(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int n, int k, const float* alpha, const void* A, cudaDataType Atype, int lda, const float* beta, void* C, cudaDataType Ctype, int ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalHer(handle, true, 5, NormalizeUplo(uplo), NormalizeTransHerm(trans), n, k, alpha, A, lda, nullptr, 0, beta, C, ldc, nullptr, 1, nullptr, 1, HerType::kC32, opencuda::cublas::kHerTC, opencuda::cublas::kHerOpEx, "cublasCherkEx", (int)Atype, (int)Ctype, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CherkExFn>("cublas", "cublasCherkEx", handle, uplo, trans, n, k, alpha, A, Atype, lda, beta, C, Ctype, ldc);
}

extern "C" cublasStatus_t cublasCherkEx_64(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int64_t n, int64_t k, const float* alpha, const void* A, cudaDataType Atype, int64_t lda, const float* beta, void* C, cudaDataType Ctype, int64_t ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalHer(handle, true, 5, NormalizeUplo(uplo), NormalizeTransHerm(trans), n, k, alpha, A, lda, nullptr, 0, beta, C, ldc, nullptr, 1, nullptr, 1, HerType::kC32, opencuda::cublas::kHerTC, opencuda::cublas::kHerOpEx, "cublasCherkEx_64", (int)Atype, (int)Ctype, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CherkEx64Fn>("cublas", "cublasCherkEx_64", handle, uplo, trans, n, k, alpha, A, Atype, lda, beta, C, Ctype, ldc);
}

extern "C" cublasStatus_t cublasCherk3mEx(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int n, int k, const float* alpha, const void* A, cudaDataType Atype, int lda, const float* beta, void* C, cudaDataType Ctype, int ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalHer(handle, true, 5, NormalizeUplo(uplo), NormalizeTransHerm(trans), n, k, alpha, A, lda, nullptr, 0, beta, C, ldc, nullptr, 1, nullptr, 1, HerType::kC32, opencuda::cublas::kHerTC, opencuda::cublas::kHerOpEx, "cublasCherk3mEx", (int)Atype, (int)Ctype, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Cherk3mExFn>("cublas", "cublasCherk3mEx", handle, uplo, trans, n, k, alpha, A, Atype, lda, beta, C, Ctype, ldc);
}

extern "C" cublasStatus_t cublasCherk3mEx_64(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int64_t n, int64_t k, const float* alpha, const void* A, cudaDataType Atype, int64_t lda, const float* beta, void* C, cudaDataType Ctype, int64_t ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalHer(handle, true, 5, NormalizeUplo(uplo), NormalizeTransHerm(trans), n, k, alpha, A, lda, nullptr, 0, beta, C, ldc, nullptr, 1, nullptr, 1, HerType::kC32, opencuda::cublas::kHerTC, opencuda::cublas::kHerOpEx, "cublasCherk3mEx_64", (int)Atype, (int)Ctype, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Cherk3mEx64Fn>("cublas", "cublasCherk3mEx_64", handle, uplo, trans, n, k, alpha, A, Atype, lda, beta, C, Ctype, ldc);
}

// ── 对外观测钩子（opencuda_cublas_her_* → 被 cublas 产物 hook_patterns
//    导出；零行为变化）──────────────────────────────────────────────────────────

// her 族本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_her_local_count(void) {
  opencuda::cublas::HerStats& stats = opencuda::cublas::HerStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.local;
}
// C 类型本地路径累计次数（含 Ex/3mEx）。
extern "C" unsigned long long opencuda_cublas_her_c_local_count(void) {
  opencuda::cublas::HerStats& stats = opencuda::cublas::HerStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.c_local;
}
// Z 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_her_z_local_count(void) {
  opencuda::cublas::HerStats& stats = opencuda::cublas::HerStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.z_local;
}
// her 操作本地路径累计次数（v1/v2/_v2_64）。
extern "C" unsigned long long opencuda_cublas_her_her_local_count(void) {
  opencuda::cublas::HerStats& stats = opencuda::cublas::HerStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.her_local;
}
// her2 操作本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_her_her2_local_count(void) {
  opencuda::cublas::HerStats& stats = opencuda::cublas::HerStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.her2_local;
}
// her2k 操作本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_her_her2k_local_count(void) {
  opencuda::cublas::HerStats& stats = opencuda::cublas::HerStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.her2k_local;
}
// herk 操作本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_her_herk_local_count(void) {
  opencuda::cublas::HerStats& stats = opencuda::cublas::HerStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.herk_local;
}
// herkx 操作本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_her_herkx_local_count(void) {
  opencuda::cublas::HerStats& stats = opencuda::cublas::HerStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.herkx_local;
}
// Ex 操作本地路径累计次数（CherkEx{,_64} + Cherk3mEx{,_64}）。
extern "C" unsigned long long opencuda_cublas_her_ex_local_count(void) {
  opencuda::cublas::HerStats& stats = opencuda::cublas::HerStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.ex_local;
}
// 某个准入拒绝原因的累计次数。reason 越界返回 0。
extern "C" unsigned long long opencuda_cublas_her_reject_count(int reason) {
  if (reason < 0 || reason >= opencuda::cublas::kHerRejectReasonCount) {
    return 0;
  }
  opencuda::cublas::HerStats& stats = opencuda::cublas::HerStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.reject[reason];
}
// 一行摘要（「name=count;...;local=N」）。返回内部缓冲指针（调用方不得保存/跨线程）。
extern "C" const char* opencuda_cublas_her_reject_summary(void) {
  opencuda::cublas::HerStats& stats = opencuda::cublas::HerStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.summary.c_str();
}
// 清空全部准入计数与摘要（单测/差分每个用例开始前调用）。
extern "C" void opencuda_cublas_her_admit_reset_stats(void) {
  opencuda::cublas::HerStats& stats = opencuda::cublas::HerStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  for (int reason = 0; reason < opencuda::cublas::kHerRejectReasonCount; ++reason) {
    stats.reject[static_cast<size_t>(reason)] = 0;
  }
  stats.local = 0;
  stats.c_local = 0;
  stats.z_local = 0;
  stats.her_local = 0;
  stats.her2_local = 0;
  stats.her2k_local = 0;
  stats.herk_local = 0;
  stats.herkx_local = 0;
  stats.ex_local = 0;
  stats.summary.clear();
}