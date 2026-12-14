// OpenCuda · cuBLAS · **syrk/syr2k/syrkx/Ex 对称 rank-k/rank-2k update 族**
// （(S|D|C|Z)syrk{,_v2,_v2_64} 12 + (S|D|C|Z)syrkx{,_64} 8 + CsyrkEx{,_64}/
// Csyrk3mEx{,_64} 4 + (S|D|C|Z)syr2k{,_v2,_v2_64} 12 —— 36 个强定义）
//
// 任务：T-cublas-v1-l3-syrksyr2k · SA-0129（阶段 3 批 5：syrk/syr2k 36 符号 W→T）
//
// ── 本文件负责的符号（full_surface W 行实核 36 个）──────────────────────────────
//
//   syrk 12：(S|D|C|Z)syrk（v1 base，4 —— cublas.h：char uplo/trans、alpha/beta
//   传值、无 handle、void 返回）+ _v2（4）+ _v2_64（4）。
//   syr2k 12：(S|D|C|Z)syr2k（v1 base，4）+ _v2（4）+ _v2_64（4）。
//   syrkx 8：(S|D|C|Z)syrkx{,_64} —— **无 v1 base / 无 cublas_v2.h 宏**（cublas.h
//   与 cublas_v2.h 实核均无 syrkx —— 纯 v2 形态 API，handle 恒在；cublas_api.h
//   L3876-3986）。
//   Ex/3mEx 4：CsyrkEx{,_64} / Csyrk3mEx{,_64} —— **仅 C 型**（cublas_api.h 实核
//   无 ZsyrkEx/Zsyrk3mEx —— 变体异象定性：文档 §2.8.16/17 混合精度扩展「输入输出
//   可低精度、计算仍 cuComplex」，支持 (C_8I→C_32F)/(C_32F→C_32F)；3m = Gauss
//   降维算法（Karatsuba —— gemm3m 先例 SA-0116/0119 同款）；Z 等价物从未添加
//   （C-only = 设计如此，非遗漏）。
//   **cublasXt{syrk,syrkx,syr2k} 12 个不在本批** —— SA-0103 §3.4-a 范围尾政策
//   （多 GPU 编排超出单卡目标平台；trsm/symm-hemm 先例）；维持现状 = 政策执行。
//   签名：syrk v2 = (handle, uplo, trans, n, k, alpha*, A, lda, beta*, C, ldc)；
//   syr2k/syrkx v2 = (…, A, lda, B, ldb, …)；Ex = (…, alpha(cuComplex*), A(void*),
//   Atype, lda, beta(cuComplex*), C(void*), Ctype, ldc)。op(A)/op(B) n×k：
//   trans=N → A（lda×k，lda≥n）；trans=T/C → Aᵀ（lda×n，lda≥k）；C n×n（ldc≥n）。
//   全部 observed=0 → 无框架调用（full_surface 实核）。
//
// ── 语义与实现方式（全部 SA-0129 探针钉死，2026-12-14，~/sa0129/probe/ + out/）──
//
//   **本地路径 = 新内核 syrk_kernel.cu**（4 入口 syrkupd_{f32,f64,c32,z64}；
//   syrk/syr2k/syrkx 共用 —— op 运行时分派；Ex/3mEx (C_32F,C_32F) 走 c32；
//   一输出元素一线程 grid-stride；**只写 uplo 三角，另一三角不读不写不动**；
//   固定序 → 跨运行逐位自洽）。
//
//   **公式（sem 假设网格 72 case 钉死 —— conjT=0 fconj=0 two=1 全命中）**：
//   syrk：C = α·op(A)op(A)ᵀ + βC；syr2k：C = α(op(A)op(B)ᵀ + op(B)op(A)ᵀ) + βC
//   （双项 two=1 命中，two=0/-1 不中）；syrkx：C = α·op(A)op(B)ᵀ + βC（**单项 AB**
//   —— 文档 §2.7.9「symmetric rank-k update 变体」，two=1 命中 / two=-1(BA) 不中；
//   结果一般不对称 —— 对称性由调用方保证，uplo 仍只写单三角）。
//
//   **trans=C ≡ trans=T（无共轭！本族核心实证）**：tc 探针 bitwise_same=1 ×12
//   （S/D/C/Z × syrk/syr2k/syrkx）+ sem 假设网格 conjT=0 fconj=0 全命中（conjT=1
//   全不中）+ Ex transC 同。**cuBLAS ≠ BLAS 教科书**（netlib csyrk trans=C =
//   Hermitian A^H A；cuBLAS 实为 AᵀA 无共轭 —— geru/gerc 教训重演）。归一：
//   C → T（内核只见 {N, T}）。
//
//   **三角写入（sem/tri/v1 探针 unchanged=100% 钉死）**：只写 uplo 三角（L：i≥j；
//   U：i≤j）；**另一三角不读不写不动**（无镜像 —— 与 symm/hemm 的镜像读取不同；
//   BLAS 单三角语义）。C 既读（β 项存在时的 uplo 三角）既写 in/out。
//
//   **alpha/beta 状态机（ab 探针 17 子案例 ×4 类型钉死 —— ⚠ 实数/复数不同！）**：
//   β 项存在 ⟺ β 非精确零 **且**（实数：β 非 NaN）。实数（S/D）：β=NaN → β 项=0
//   不读 C（a1_bnan_csent → α·prod；a0_bnan_csent → 0）；β=inf → 读；β=0 → 不读。
//   复数（C/Z）：β=NaN → 朴素 NaN 传播（C 读）；β=(0,0) → 不读。α==0∧β==0 →
//   更新三角 := 0（写零不读 C —— 沿 symm/hemm 先例写零分支）。其余朴素 IEEE。
//   **DEVICE 指针模式 → 转发 = hybrid 正常面（非 EP）**（ptrmode 探针官方 DEVICE
//   与 HOST **逐位一致** ×12 —— 转发语义安全；沿 trsm/symm-hemm 先例）。
//   v1 base alpha/beta **传值** → 指针模式无关（沿 trsm/trsv/symm-hemm 先例）。
//
//   **lda/ldb/ldc**：trans=N lda≥max(1,n) / trans=T/C lda≥max(1,k)；ldb 同 A；
//   ldc≥max(1,n)（违规官方 rc=7 XERBLA param 7/9/10/12 —— deg 探针逐族实证：
//   syrk ldc=10 / syr2k·syrkx ldc=12，**勿跨族外推**）；padding（lda/ldb/ldc >
//   最小）官方不读不写（pad 探针 12/12 字节级）。
//
//   **n/k 边界**：n=0 → 官方 rc=0 no-op；k=0 → 官方计算 C := β 项（空和 = 0，
//   k0 探针 sub1 β=0∧C=7 → 0 钉死）；n/k<0 → rc=7（param 3/4）→ **全部准入转发**
//   （忠实官方含其 no-op/βC 语义，零本地风险；observed=0）。
//
//   **NULL 形态（deg 探针逐参数实证）**：NULL handle → rc=1 不崩（沿 trsm/trsv/
//   symm-hemm）；NULL alpha/beta → rc=7（同步拒）；**NULL C → rc=7（β=0 也拒 ——
//   文档「beta==0 时 C 不必有效」≠ 行为：官方仍同步拒 nullCb0 rc=7 钉死）**；
//   **NULL A/B → rc=0 + 异步 fault(700)**（sync=700 钉死 —— LU/QR 坑#4 同款；
//   准入 null_pointer → 转发忠实；**不进共享套件** —— 污染上下文）。
//
//   **C==A / C==B 混叠 → 官方静默损坏**（alias 探针 20/20 relscale 0.24~2.1 rc=0）
//   → **混叠转发**（getri/trsm/symm-hemm 先例：忠实官方含其 bug；指针比较；窄准入
//   非 EP）。部分重叠/偏移混叠不检测（沿 trsm/symm-hemm 同款限制，诚实标注）。
//
//   **v1 legacy（仅 syrk/syr2k 8 个）**：char 参数（cublas.h 实证）：uplo
//   'l'/'L'/'u'/'U'；trans 'n'/'N'/'t'/'T'/'c'/'C'（**大小写全接受** —— v1U 探针
//   ×8 命中；非法 char → 官方 XERBLA no-op C 不变 —— v1deg 探针 ×16 钉死 → 转发）。
//   alpha/beta **传值** → 栈局部地址（恒 HOST 语义）。无 handle/默认流/void 返回。
//   官方 v1 **不毒化**（v1 探针 poison_clean=1 ×24 —— 沿 trsm/symm-hemm；异于
//   v1 hemv 先例！但单测仍沿 SA-0120 纪律用 CPU 参照，不调官方 v1）。
//   v1 本地路径 = 内核异步（默认流；v1sync2 先例）。v1 实数 trans='C' 接受
//   （v1deg trans_C_real c_changed=1 → 归一 T）。
//
//   **_v2_64 ≡ v2 逐位**（var264 探针 12/12 bitwise_same=1）；**Ex_64 ≡ Ex 逐位**
//   （ex_64 探针）。
//
//   **Ex 准入（SA-0116 Cgemm3mEx 先例）**：Atype==CUDA_C_32F ∧ Ctype==CUDA_C_32F
//   → 本地（≡ Csyrk_v2 逐位 —— ex_c32f 探针钉死）；其它组合（含 (C_8I,C_32F)
//   —— 布局已钉死 interleaved (re,im) int8 对 ×10/10 命中，但 observed=0 不值得
//   本地化转换机制）→ 转发 + ex_type 计数（**hybrid 正常面，非 EP**）；不支持的
//   类型组合官方 rc=15 NOT_SUPPORTED（**≠ 文档的 INVALID_VALUE** —— ex_r16f/
//   badtype_r32f/unsup_c32f_r32f 探针钉死；转发忠实）。
//   **3mEx 本地 = 标准复数 syrk**（Karatsuba 数值差 vs 官方 3m：ex_3m_c32f 探针
//   vs Ex 非 3m maxdist 2.5e-07 / relscale 9.7e-08（n=4,k=3）→ fp32 容差 rtol=1e-5
//   覆盖 ≥30×；算法变体非语义变体 —— 报告如实申报）。
//
//   **容差口径**（沿 SA-0124~0128）：探针实测裕量（良态 n∈{3,5,8} 固定种子，
//   ~/sa0129/out/tol_*）：S ≤9.0e-8 / C ≤1.15e-7 / D ≤3.0e-16 / Z ≤3.4e-16 →
//   单测容差 fp32 族（S/C）rtol=1e-5（≥87×）/ fp64 族（D/Z）rtol=1e-10（»1e5×）；
//   复数对照必须容差（SA-0118 坑#2）；跨运行自洽 = 本地固定序逐位一致。
//
// ── gemm 内核复用复核（任务书 §首 ⚠ 第 8 次纠正记录）────────────────────────────
//
//   PM 预判「gemm 内核族 = syrk/syr2k 复用候选」。**复核结论 = 独立实现**（三选一
//   授权中的「独立」），理由见 syrk_kernel.cu 文件头 §复用复核（单三角写入/uplo/
//   op 分派在 gemm flag 面不可表达；复用需 op(A) 临时阵 + 每次分配；symmhemm/
//   trsm 先例；性能非目标 observed=0）。既有内核/启动器/实现文件零改动。
//
// ── 准入（拒绝即计数 + 转发；原因枚举见 cublas_syrk_stats.h）────────────────
//
//   ① handle 非空（仅 v2/_v2_64/Ex；官方 NULL handle rc=1 不崩 —— 逐族探针）
//   ② 指针非空（alpha/beta/A/C；syr2k/syrkx 另查 B。官方 alpha/beta/C NULL rc=7
//      同步拒（**C NULL β=0 也拒**）；A/B NULL rc=0 + 异步 fault 700）
//   ③ uplo ∈ {L, U}（官方 rc=7 XERBLA「param 1」；FULL=2/非法同拒）
//   ④ trans ∈ {N, T, C}（**C 归一 T** —— 无共轭钉死；官方 rc=7「param 2」）
//   ⑤ 维度为正（n/k=0 官方 no-op/βC、<0 官方 rc=7 → 全转发）
//   ⑥ 前导维够（trans=N lda≥n / T/C lda≥k；ldb 同；ldc≥n；官方 rc=7
//      「param 7/9/10/12」）
//   ⑦ 维度 ≤ INT32_MAX 且 A/B/C 跨度 ≤ INT32_MAX（内核 int 形参 UB 防线；_64
//      超位转发；C 跨度 + ldc≥n ⟹ n·n ≤ INT32_MAX —— 内核 total 安全）
//   ⑧ pointer mode == HOST（仅 v2/_v2_64/Ex；DEVICE → 转发 = hybrid 正常面，非 EP）
//   ⑨ stream 可解析（v2/_v2_64/Ex 公开 getter；v1 = 默认流）
//   ⑩ C==A / C==B 混叠检测（→ 转发；官方混叠静默损坏）
//   ⑪ Ex 类型组合 == (C_32F, C_32F)（否则 → 转发 = hybrid；官方不支持组合 rc=15）
//   **无 in-place 拒绝**（C 既读既写是固有模式；内核逐元素先读后写天然安全）。
//   无当前上下文（启动器 kGemmNoContext）→ 转发放行、**不计原因**（沿 SA-0117~0128
//   先例）；**启动中途失败 → 绝不转发**（driver_launch 计数）。
//
// ── 归属哪个库 ──────────────────────────────────────────────────────────────
//
// 官方实测（nm -D）：36 个符号全部由 libcublas.so.13 导出（full_surface 实核；
// cublasXt* 12 个同库但排除 = 政策）；libcublasLt 不导出 → 库标识 = "cublas"。
// 钩子 opencuda_cublas_syrk_* 只出现在本产物（carriers hook_patterns
// ["opencuda_cublas_*"] 覆盖）。
//
// ── 签名陷阱与注释风格（SA-0097/0105/0111~0128 同款纪律）──────────────────────
//
//   * 兜底转发一律**显式 typedef**（36 个 Fn 手写，逐字对齐 cublas_api.h /
//     cublas.h）；
//   * gen_forwarders.py 按「行首完整定义形态」扫强定义 → 强定义**写在一行里**，
//     且本文件只用 // 行注释、注释里不写任何符号的完整定义形态；
//   * v1 base 名在 cublas_v2.h 有 #define → _v2 兼容宏，但本文件**不含**
//     cublas_v2.h / cublas.h（只含 cublas_api.h —— 不声明 base 名、无宏，实核
//     cublas_api.h 无 `#define cublas*`）→ 定义不被改写、无声明冲突；
//   * **syrkx 无 _v2 后缀**（cublasSsyrkx 即 v2 形态；cublas_v2.h 无其宏 ——
//     实核）；**Ex/3mEx 仅 C 型**（无 Z 变体 —— 头文件实核）。

#include <cublas_api.h>
#include <cuda.h>  // CUresult / CUstream / CUdeviceptr（不调用任何驱动的头文件函数）

#include <cstdint>

#include "forward/forward_dispatch.h"
#include "kernels/gemm_launcher.h"      // kGemmNoContext
#include "kernels/syrk_launcher.h"
#include "libcudart/cublas/cublas_syrk_stats.h"
#include "libcudart/cublas/cublas_typed_gemm_common.h"  // ResolveStream / ResolveGetPointerMode / MapDriverErrorToCublasStatus（只 include 不改）

namespace {

using opencuda::cublas::NoteSyrkLocal;
using opencuda::cublas::NoteSyrkReject;
using opencuda::kernels::SyrkType;

// 拒绝原因短名（枚举在 cublas_syrk_stats.h；顺序 = 检查顺序）。
constexpr int kRNullHandle = opencuda::cublas::kSyrkRejectNullHandle;
constexpr int kRNullPointer = opencuda::cublas::kSyrkRejectNullPointer;
constexpr int kRUploInvalid = opencuda::cublas::kSyrkRejectUploInvalid;
constexpr int kRTransInvalid = opencuda::cublas::kSyrkRejectTransInvalid;
constexpr int kRShapeNonPositive = opencuda::cublas::kSyrkRejectShapeNonPositive;
constexpr int kRLeadingDim = opencuda::cublas::kSyrkRejectLeadingDim;
constexpr int kRDimTooLarge = opencuda::cublas::kSyrkRejectDimTooLarge;
constexpr int kRPointerMode = opencuda::cublas::kSyrkRejectPointerMode;
constexpr int kRStream = opencuda::cublas::kSyrkRejectStream;
constexpr int kRAliasing = opencuda::cublas::kSyrkRejectAliasing;
constexpr int kRExType = opencuda::cublas::kSyrkRejectExType;
constexpr int kRDriverLaunch = opencuda::cublas::kSyrkRejectDriverLaunch;

using opencuda::cublas::typedgemm::MapDriverErrorToCublasStatus;
using opencuda::cublas::typedgemm::ResolveGetPointerMode;
using opencuda::cublas::typedgemm::ResolveStream;

// ── 36 个官方签名的显式 typedef（逐字对齐 cublas_api.h / cublas.h）──────────────
// syrk v2（S/D/C/Z；int 维度；alpha/beta 指针）。
using SsyrkV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int, int, const float*, const float*, int, const float*, float*, int);
using DsyrkV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int, int, const double*, const double*, int, const double*, double*, int);
using CsyrkV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int, int, const cuComplex*, const cuComplex*, int, const cuComplex*, cuComplex*, int);
using ZsyrkV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int, int, const cuDoubleComplex*, const cuDoubleComplex*, int, const cuDoubleComplex*, cuDoubleComplex*, int);
// syrk _v2_64（S/D/C/Z；int64 维度）。
using Ssyrk64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int64_t, int64_t, const float*, const float*, int64_t, const float*, float*, int64_t);
using Dsyrk64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int64_t, int64_t, const double*, const double*, int64_t, const double*, double*, int64_t);
using Csyrk64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int64_t, int64_t, const cuComplex*, const cuComplex*, int64_t, const cuComplex*, cuComplex*, int64_t);
using Zsyrk64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int64_t, int64_t, const cuDoubleComplex*, const cuDoubleComplex*, int64_t, const cuDoubleComplex*, cuDoubleComplex*, int64_t);
// syrk v1 base（S/D/C/Z；cublas.h：char uplo/trans、无 handle、alpha/beta 传值、void 返回）。
using SsyrkV1Fn = void (*)(char, char, int, int, float, const float*, int, float, float*, int);
using DsyrkV1Fn = void (*)(char, char, int, int, double, const double*, int, double, double*, int);
using CsyrkV1Fn = void (*)(char, char, int, int, cuComplex, const cuComplex*, int, cuComplex, cuComplex*, int);
using ZsyrkV1Fn = void (*)(char, char, int, int, cuDoubleComplex, const cuDoubleComplex*, int, cuDoubleComplex, cuDoubleComplex*, int);
// syr2k v2（S/D/C/Z）。
using Ssyr2kV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int, int, const float*, const float*, int, const float*, int, const float*, float*, int);
using Dsyr2kV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int, int, const double*, const double*, int, const double*, int, const double*, double*, int);
using Csyr2kV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int, int, const cuComplex*, const cuComplex*, int, const cuComplex*, int, const cuComplex*, cuComplex*, int);
using Zsyr2kV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int, int, const cuDoubleComplex*, const cuDoubleComplex*, int, const cuDoubleComplex*, int, const cuDoubleComplex*, cuDoubleComplex*, int);
// syr2k _v2_64（S/D/C/Z；int64 维度）。
using Ssyr2k64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int64_t, int64_t, const float*, const float*, int64_t, const float*, int64_t, const float*, float*, int64_t);
using Dsyr2k64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int64_t, int64_t, const double*, const double*, int64_t, const double*, int64_t, const double*, double*, int64_t);
using Csyr2k64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int64_t, int64_t, const cuComplex*, const cuComplex*, int64_t, const cuComplex*, int64_t, const cuComplex*, cuComplex*, int64_t);
using Zsyr2k64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int64_t, int64_t, const cuDoubleComplex*, const cuDoubleComplex*, int64_t, const cuDoubleComplex*, int64_t, const cuDoubleComplex*, cuDoubleComplex*, int64_t);
// syr2k v1 base（S/D/C/Z）。
using Ssyr2kV1Fn = void (*)(char, char, int, int, float, const float*, int, const float*, int, float, float*, int);
using Dsyr2kV1Fn = void (*)(char, char, int, int, double, const double*, int, const double*, int, double, double*, int);
using Csyr2kV1Fn = void (*)(char, char, int, int, cuComplex, const cuComplex*, int, const cuComplex*, int, cuComplex, cuComplex*, int);
using Zsyr2kV1Fn = void (*)(char, char, int, int, cuDoubleComplex, const cuDoubleComplex*, int, const cuDoubleComplex*, int, cuDoubleComplex, cuDoubleComplex*, int);
// syrkx（S/D/C/Z；**无 v1 / 无宏** —— v2 形态；签名同 syr2k v2）。
using SsyrkxV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int, int, const float*, const float*, int, const float*, int, const float*, float*, int);
using DsyrkxV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int, int, const double*, const double*, int, const double*, int, const double*, double*, int);
using CsyrkxV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int, int, const cuComplex*, const cuComplex*, int, const cuComplex*, int, const cuComplex*, cuComplex*, int);
using ZsyrkxV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int, int, const cuDoubleComplex*, const cuDoubleComplex*, int, const cuDoubleComplex*, int, const cuDoubleComplex*, cuDoubleComplex*, int);
// syrkx _64（S/D/C/Z；int64 维度）。
using Ssyrkx64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int64_t, int64_t, const float*, const float*, int64_t, const float*, int64_t, const float*, float*, int64_t);
using Dsyrkx64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int64_t, int64_t, const double*, const double*, int64_t, const double*, int64_t, const double*, double*, int64_t);
using Csyrkx64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int64_t, int64_t, const cuComplex*, const cuComplex*, int64_t, const cuComplex*, int64_t, const cuComplex*, cuComplex*, int64_t);
using Zsyrkx64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int64_t, int64_t, const cuDoubleComplex*, const cuDoubleComplex*, int64_t, const cuDoubleComplex*, int64_t, const cuDoubleComplex*, cuDoubleComplex*, int64_t);
// Ex / 3mEx（**仅 C 型**；A/C void* + cudaDataType；alpha/beta cuComplex*）。
using CsyrkExFn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int, int, const cuComplex*, const void*, cudaDataType, int, const cuComplex*, void*, cudaDataType, int);
using CsyrkEx64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int64_t, int64_t, const cuComplex*, const void*, cudaDataType, int64_t, const cuComplex*, void*, cudaDataType, int64_t);
using Csyrk3mExFn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int, int, const cuComplex*, const void*, cudaDataType, int, const cuComplex*, void*, cudaDataType, int);
using Csyrk3mEx64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int64_t, int64_t, const cuComplex*, const void*, cudaDataType, int64_t, const cuComplex*, void*, cudaDataType, int64_t);

// ── 归一化（枚举/char → 内核整数；-1 = 转发）──────────────────────────────────
inline int NormalizeUplo(cublasFillMode_t uplo) {
  if (uplo == CUBLAS_FILL_MODE_LOWER) return 0;
  if (uplo == CUBLAS_FILL_MODE_UPPER) return 1;
  return -1;  // FULL=2 / 非法 → 官方 rc=7 XERBLA「param 1」（deg uplofull/uplo7）
}
inline int NormalizeTrans(cublasOperation_t trans) {
  if (trans == CUBLAS_OP_N) return 0;
  if (trans == CUBLAS_OP_T || trans == CUBLAS_OP_C) return 1;  // C ≡ T 无共轭（tc 探针）
  return -1;  // 非法 → 官方 rc=7「param 2」（deg trans7）
}
inline int NormalizeUploChar(char uplo) {
  if (uplo == 'l' || uplo == 'L') return 0;
  if (uplo == 'u' || uplo == 'U') return 1;
  return -1;  // 其余 → 官方 XERBLA no-op C 不变（v1deg uplo_x ×8）→ 转发
}
inline int NormalizeTransChar(char trans) {
  if (trans == 'n' || trans == 'N') return 0;
  if (trans == 't' || trans == 'T' || trans == 'c' || trans == 'C') return 1;  // C ≡ T
  return -1;  // 其余 → 官方 XERBLA no-op（v1deg trans_x ×8）→ 转发
}

// 维度上限：每参数 ≤ INT32_MAX 且 A/B/C 跨度 ≤ INT32_MAX（内核 int 形参；跨度检查
// 让「每参数都合法但乘积超 int32」的组合也转发 —— 内核 int 索引 UB 防线）。
// C 跨度 (n-1)*ldc + n ≤ INT32_MAX 且 ldc ≥ n ⟹ n·n ≤ INT32_MAX（内核 total 安全）。
constexpr int64_t kMaxDimension = 2147483647LL;

// pointer mode 检查（必须 HOST —— DEVICE → 转发 = hybrid 正常面，非 EP）。
// ⚠ 不复用 typedgemm::CheckPointerModeHost（它计 typedgemm 的计数器 —— 会污染
// 别族观测）；用同一公开 getter + 本族计数器（symmhemm 同款）。
bool CheckPointerModeHostSyrk(cublasHandle_t handle) {
  opencuda::cublas::typedgemm::GetPointerModeFn get = ResolveGetPointerMode();
  if (get == nullptr) {
    NoteSyrkReject(kRPointerMode);
    return false;
  }
  cublasPointerMode_t mode = CUBLAS_POINTER_MODE_DEVICE;
  if (get(handle, &mode) != CUBLAS_STATUS_SUCCESS) {
    NoteSyrkReject(kRPointerMode);
    return false;
  }
  if (mode != CUBLAS_POINTER_MODE_HOST) {
    NoteSyrkReject(kRPointerMode);
    return false;
  }
  return true;
}

// 本地启动收尾：
//   kGemmNoContext → false（一批都没启动 → 上层转发放行，不计原因）；
//   0 / 其他       → true（计数 local；成功 SUCCESS / 失败映射、绝不转发）。
bool FinishSyrkLocal(int lrc, int type_fam, int op_fam, const char* symbol,
                     cublasStatus_t* status) {
  if (lrc == opencuda::kernels::kGemmNoContext) {
    return false;
  }
  NoteSyrkLocal(type_fam, op_fam);
  opencuda::forward::RecordCall("cublas", symbol, /*forwarded=*/false);
  if (lrc == 0) {
    *status = CUBLAS_STATUS_SUCCESS;
    return true;
  }
  NoteSyrkReject(kRDriverLaunch);
  *status = MapDriverErrorToCublasStatus(lrc);
  return true;
}

// ── syrk/syr2k/syrkx/Ex 本地核心（v2 / _v2_64 / Ex / v1 共用）────────────────────
// is_v2=false（v1）：跳过 ①（无 handle）与 ⑧⑨（alpha/beta 传值 → 指针模式无关；
// 默认流）。ex_atype/ex_ctype < 0 = 非 Ex 符号（跳过 ⑪）。
// op：0 = syrk；1 = syr2k（双项）；2 = syrkx（单项 AB）。
bool TryLocalSyrk(cublasHandle_t handle, bool is_v2, int op, int uplo, int trans, int64_t n,
                  int64_t k, const void* alpha, const void* A, int64_t lda, const void* B,
                  int64_t ldb, const void* beta, void* C, int64_t ldc, SyrkType type,
                  int type_fam, int op_fam, const char* symbol, int ex_atype, int ex_ctype,
                  cublasStatus_t* status) {
  // ① handle 非空（仅 v2/_64/Ex；官方 NULL handle rc=1 不崩 → 交给官方）。
  if (is_v2 && handle == nullptr) {
    NoteSyrkReject(kRNullHandle);
    return false;
  }
  // ② 指针非空（官方：alpha/beta/C NULL rc=7 同步拒 —— **C NULL β=0 也拒**
  //    （nullCb0 探针）；A/B NULL rc=0 + 异步 fault 700 → 转发忠实）。
  if (alpha == nullptr || beta == nullptr || A == nullptr || C == nullptr) {
    NoteSyrkReject(kRNullPointer);
    return false;
  }
  if (op != 0 && B == nullptr) {  // syr2k/syrkx 才有 B
    NoteSyrkReject(kRNullPointer);
    return false;
  }
  // ③ uplo ∈ {L, U}（FULL/非法 → 官方 rc=7 XERBLA）。
  if (uplo < 0) {
    NoteSyrkReject(kRUploInvalid);
    return false;
  }
  // ④ trans ∈ {N, T}（C 已归一 T —— 无共轭钉死；非法 → 官方 rc=7）。
  if (trans < 0) {
    NoteSyrkReject(kRTransInvalid);
    return false;
  }
  // ⑤ 维度为正（n=0 官方 rc=0 no-op；k=0 官方计算 β 项；<0 官方 rc=7 → 全转发）。
  if (n <= 0 || k <= 0) {
    NoteSyrkReject(kRShapeNonPositive);
    return false;
  }
  // ⑥ 前导维够（trans=N lda≥n / T/C lda≥k；ldb 同；ldc≥n；官方 rc=7
  //    「param 7/9/10/12」—— deg 探针逐族实证）。
  const int64_t lda_min = (trans == 0) ? n : k;
  if (lda < lda_min || ldc < n) {
    NoteSyrkReject(kRLeadingDim);
    return false;
  }
  if (op != 0) {
    const int64_t ldb_min = (trans == 0) ? n : k;
    if (ldb < ldb_min) {
      NoteSyrkReject(kRLeadingDim);
      return false;
    }
  }
  // ⑦ 维度上限 + A/B/C 跨度 ≤ INT32_MAX。
  if (n > kMaxDimension || k > kMaxDimension || lda > kMaxDimension ||
      ldb > kMaxDimension || ldc > kMaxDimension) {
    NoteSyrkReject(kRDimTooLarge);
    return false;
  }
  // A 跨度：trans=N 存 lda×k → (k-1)*lda + n；trans=T 存 lda×n → (n-1)*lda + k。
  const int64_t a_span =
      (trans == 0) ? ((k - 1) * lda + n) : ((n - 1) * lda + k);
  if (a_span > kMaxDimension) {
    NoteSyrkReject(kRDimTooLarge);
    return false;
  }
  if (op != 0) {
    const int64_t b_span =
        (trans == 0) ? ((k - 1) * ldb + n) : ((n - 1) * ldb + k);
    if (b_span > kMaxDimension) {
      NoteSyrkReject(kRDimTooLarge);
      return false;
    }
  }
  if ((n - 1) * ldc + n > kMaxDimension) {
    NoteSyrkReject(kRDimTooLarge);
    return false;
  }
  // ⑧ pointer mode == HOST（仅 v2/_64/Ex；DEVICE → 转发 = hybrid 正常面）。
  //    v1 alpha/beta 传值 → 指针模式无关（沿 trsm/trsv/symm-hemm 先例）。
  if (is_v2 && !CheckPointerModeHostSyrk(handle)) {
    return false;
  }
  // ⑨ stream（仅 v2/_64/Ex）。⚠ **无 in-place 拒绝**（C 既读既写是固有模式；
  //    内核逐元素先读后写天然安全 —— 单线程无竞态）。
  CUstream stream = nullptr;
  if (is_v2) {
    if (!ResolveStream(handle, &stream)) {
      NoteSyrkReject(kRStream);
      return false;
    }
  }
  // ⑩ C==A / C==B 混叠（官方静默损坏 —— alias 探针 20/20 relscale 0.24~2.1 →
  //    转发忠实，getri/trsm/symm-hemm 先例）。部分重叠/偏移混叠不检测（同款限制）。
  if (C == A || (op != 0 && C == B)) {
    NoteSyrkReject(kRAliasing);
    return false;
  }
  // ⑪ Ex 类型组合（仅 Ex/3mEx 符号；非 (C_32F, C_32F) → 转发 = hybrid 正常面 ——
  //    SA-0116 Cgemm3mEx 准入先例；官方不支持组合 rc=15 NOT_SUPPORTED）。
  if (ex_atype >= 0 && (ex_atype != (int)CUDA_C_32F || ex_ctype != (int)CUDA_C_32F)) {
    NoteSyrkReject(kRExType);
    return false;
  }

  opencuda::kernels::SyrkProblem p;
  p.a = A;
  p.b = (op != 0) ? B : nullptr;
  p.c = C;  // 既读（β 项存在时 uplo 三角）既写（仅 uplo 三角）—— 内核逐元素先读后写
  p.alpha = alpha;  // host 指针（启动器按类型解引用；pointer mode HOST 已确认 /
                    // v1 传值栈地址 / Ex cuComplex*）
  p.beta = beta;    // 同上
  p.n = static_cast<int>(n);
  p.k = static_cast<int>(k);
  p.lda = static_cast<int>(lda);
  p.ldb = (op != 0) ? static_cast<int>(ldb) : 0;
  p.ldc = static_cast<int>(ldc);
  p.trans = trans;
  p.uplo = uplo;
  p.op = op;
  p.stream = stream;
  const int lrc = opencuda::kernels::LaunchSyrk(type, p);
  return FinishSyrkLocal(lrc, type_fam, op_fam, symbol, status);
}

// ── v1 本地核心（char 已归一化、无 handle、alpha/beta 传值栈地址、默认流）──────────
// 返回 true → 本地路径完结（v1 无返回值；成功或启动失败都不再转发）；
// false → 转发官方 v1（官方自己面对；v1 不毒化已探针实证，但单测仍用 CPU 参照）。
bool TryLocalSyrkV1(int op, int uplo, int trans, int n, int k, const void* alpha, const void* A,
                    int64_t lda, const void* B, int64_t ldb, const void* beta, void* C,
                    int64_t ldc, SyrkType type, int type_fam, int op_fam, const char* symbol) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  return TryLocalSyrk(nullptr, false, op, uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
                      type, type_fam, op_fam, symbol, -1, -1, &status);
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// syrk _v2（4 个）—— 强定义写在一行（gen_forwarders 自动剔除弱桩）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSsyrk_v2(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int n, int k, const float* alpha, const float* A, int lda, const float* beta, float* C, int ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSyrk(handle, true, 0, NormalizeUplo(uplo), NormalizeTrans(trans), n, k, alpha, A, lda, nullptr, 0, beta, C, ldc, SyrkType::kF32, opencuda::cublas::kSyrkTS, opencuda::cublas::kSyrkOpSyrk, "cublasSsyrk_v2", -1, -1, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<SsyrkV2Fn>("cublas", "cublasSsyrk_v2", handle, uplo, trans, n, k, alpha, A, lda, beta, C, ldc);
}

extern "C" cublasStatus_t cublasDsyrk_v2(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int n, int k, const double* alpha, const double* A, int lda, const double* beta, double* C, int ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSyrk(handle, true, 0, NormalizeUplo(uplo), NormalizeTrans(trans), n, k, alpha, A, lda, nullptr, 0, beta, C, ldc, SyrkType::kF64, opencuda::cublas::kSyrkTD, opencuda::cublas::kSyrkOpSyrk, "cublasDsyrk_v2", -1, -1, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<DsyrkV2Fn>("cublas", "cublasDsyrk_v2", handle, uplo, trans, n, k, alpha, A, lda, beta, C, ldc);
}

extern "C" cublasStatus_t cublasCsyrk_v2(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int n, int k, const cuComplex* alpha, const cuComplex* A, int lda, const cuComplex* beta, cuComplex* C, int ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSyrk(handle, true, 0, NormalizeUplo(uplo), NormalizeTrans(trans), n, k, alpha, A, lda, nullptr, 0, beta, C, ldc, SyrkType::kC32, opencuda::cublas::kSyrkTC, opencuda::cublas::kSyrkOpSyrk, "cublasCsyrk_v2", -1, -1, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CsyrkV2Fn>("cublas", "cublasCsyrk_v2", handle, uplo, trans, n, k, alpha, A, lda, beta, C, ldc);
}

extern "C" cublasStatus_t cublasZsyrk_v2(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int n, int k, const cuDoubleComplex* alpha, const cuDoubleComplex* A, int lda, const cuDoubleComplex* beta, cuDoubleComplex* C, int ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSyrk(handle, true, 0, NormalizeUplo(uplo), NormalizeTrans(trans), n, k, alpha, A, lda, nullptr, 0, beta, C, ldc, SyrkType::kZ64, opencuda::cublas::kSyrkTZ, opencuda::cublas::kSyrkOpSyrk, "cublasZsyrk_v2", -1, -1, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZsyrkV2Fn>("cublas", "cublasZsyrk_v2", handle, uplo, trans, n, k, alpha, A, lda, beta, C, ldc);
}

// ════════════════════════════════════════════════════════════════════════════
// syrk _v2_64（4 个；int64 维度 → ⑦ 范围检查）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSsyrk_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int64_t n, int64_t k, const float* alpha, const float* A, int64_t lda, const float* beta, float* C, int64_t ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSyrk(handle, true, 0, NormalizeUplo(uplo), NormalizeTrans(trans), n, k, alpha, A, lda, nullptr, 0, beta, C, ldc, SyrkType::kF32, opencuda::cublas::kSyrkTS, opencuda::cublas::kSyrkOpSyrk, "cublasSsyrk_v2_64", -1, -1, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Ssyrk64Fn>("cublas", "cublasSsyrk_v2_64", handle, uplo, trans, n, k, alpha, A, lda, beta, C, ldc);
}

extern "C" cublasStatus_t cublasDsyrk_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int64_t n, int64_t k, const double* alpha, const double* A, int64_t lda, const double* beta, double* C, int64_t ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSyrk(handle, true, 0, NormalizeUplo(uplo), NormalizeTrans(trans), n, k, alpha, A, lda, nullptr, 0, beta, C, ldc, SyrkType::kF64, opencuda::cublas::kSyrkTD, opencuda::cublas::kSyrkOpSyrk, "cublasDsyrk_v2_64", -1, -1, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Dsyrk64Fn>("cublas", "cublasDsyrk_v2_64", handle, uplo, trans, n, k, alpha, A, lda, beta, C, ldc);
}

extern "C" cublasStatus_t cublasCsyrk_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int64_t n, int64_t k, const cuComplex* alpha, const cuComplex* A, int64_t lda, const cuComplex* beta, cuComplex* C, int64_t ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSyrk(handle, true, 0, NormalizeUplo(uplo), NormalizeTrans(trans), n, k, alpha, A, lda, nullptr, 0, beta, C, ldc, SyrkType::kC32, opencuda::cublas::kSyrkTC, opencuda::cublas::kSyrkOpSyrk, "cublasCsyrk_v2_64", -1, -1, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Csyrk64Fn>("cublas", "cublasCsyrk_v2_64", handle, uplo, trans, n, k, alpha, A, lda, beta, C, ldc);
}

extern "C" cublasStatus_t cublasZsyrk_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int64_t n, int64_t k, const cuDoubleComplex* alpha, const cuDoubleComplex* A, int64_t lda, const cuDoubleComplex* beta, cuDoubleComplex* C, int64_t ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSyrk(handle, true, 0, NormalizeUplo(uplo), NormalizeTrans(trans), n, k, alpha, A, lda, nullptr, 0, beta, C, ldc, SyrkType::kZ64, opencuda::cublas::kSyrkTZ, opencuda::cublas::kSyrkOpSyrk, "cublasZsyrk_v2_64", -1, -1, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Zsyrk64Fn>("cublas", "cublasZsyrk_v2_64", handle, uplo, trans, n, k, alpha, A, lda, beta, C, ldc);
}

// ════════════════════════════════════════════════════════════════════════════
// syrk v1 base（4 个）—— 无 handle、char uplo/trans、alpha/beta 传值、默认流、
// void 返回。准入失败 → 转发官方 v1（官方自己面对；v1 不毒化已探针实证）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" void cublasSsyrk(char uplo, char trans, int n, int k, float alpha, const float* A, int lda, float beta, float* C, int ldc) {
  if (TryLocalSyrkV1(0, NormalizeUploChar(uplo), NormalizeTransChar(trans), n, k, &alpha, A, lda, nullptr, 0, &beta, C, ldc, SyrkType::kF32, opencuda::cublas::kSyrkTS, opencuda::cublas::kSyrkOpSyrk, "cublasSsyrk")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<SsyrkV1Fn>("cublas", "cublasSsyrk", uplo, trans, n, k, alpha, A, lda, beta, C, ldc);
}

extern "C" void cublasDsyrk(char uplo, char trans, int n, int k, double alpha, const double* A, int lda, double beta, double* C, int ldc) {
  if (TryLocalSyrkV1(0, NormalizeUploChar(uplo), NormalizeTransChar(trans), n, k, &alpha, A, lda, nullptr, 0, &beta, C, ldc, SyrkType::kF64, opencuda::cublas::kSyrkTD, opencuda::cublas::kSyrkOpSyrk, "cublasDsyrk")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<DsyrkV1Fn>("cublas", "cublasDsyrk", uplo, trans, n, k, alpha, A, lda, beta, C, ldc);
}

extern "C" void cublasCsyrk(char uplo, char trans, int n, int k, cuComplex alpha, const cuComplex* A, int lda, cuComplex beta, cuComplex* C, int ldc) {
  if (TryLocalSyrkV1(0, NormalizeUploChar(uplo), NormalizeTransChar(trans), n, k, &alpha, A, lda, nullptr, 0, &beta, C, ldc, SyrkType::kC32, opencuda::cublas::kSyrkTC, opencuda::cublas::kSyrkOpSyrk, "cublasCsyrk")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<CsyrkV1Fn>("cublas", "cublasCsyrk", uplo, trans, n, k, alpha, A, lda, beta, C, ldc);
}

extern "C" void cublasZsyrk(char uplo, char trans, int n, int k, cuDoubleComplex alpha, const cuDoubleComplex* A, int lda, cuDoubleComplex beta, cuDoubleComplex* C, int ldc) {
  if (TryLocalSyrkV1(0, NormalizeUploChar(uplo), NormalizeTransChar(trans), n, k, &alpha, A, lda, nullptr, 0, &beta, C, ldc, SyrkType::kZ64, opencuda::cublas::kSyrkTZ, opencuda::cublas::kSyrkOpSyrk, "cublasZsyrk")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<ZsyrkV1Fn>("cublas", "cublasZsyrk", uplo, trans, n, k, alpha, A, lda, beta, C, ldc);
}

// ════════════════════════════════════════════════════════════════════════════
// syr2k _v2（4 个）—— 双项 α(op(A)op(B)ᵀ + op(B)op(A)ᵀ) + βC。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSsyr2k_v2(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int n, int k, const float* alpha, const float* A, int lda, const float* B, int ldb, const float* beta, float* C, int ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSyrk(handle, true, 1, NormalizeUplo(uplo), NormalizeTrans(trans), n, k, alpha, A, lda, B, ldb, beta, C, ldc, SyrkType::kF32, opencuda::cublas::kSyrkTS, opencuda::cublas::kSyrkOpSyr2k, "cublasSsyr2k_v2", -1, -1, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Ssyr2kV2Fn>("cublas", "cublasSsyr2k_v2", handle, uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

extern "C" cublasStatus_t cublasDsyr2k_v2(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int n, int k, const double* alpha, const double* A, int lda, const double* B, int ldb, const double* beta, double* C, int ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSyrk(handle, true, 1, NormalizeUplo(uplo), NormalizeTrans(trans), n, k, alpha, A, lda, B, ldb, beta, C, ldc, SyrkType::kF64, opencuda::cublas::kSyrkTD, opencuda::cublas::kSyrkOpSyr2k, "cublasDsyr2k_v2", -1, -1, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Dsyr2kV2Fn>("cublas", "cublasDsyr2k_v2", handle, uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

extern "C" cublasStatus_t cublasCsyr2k_v2(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int n, int k, const cuComplex* alpha, const cuComplex* A, int lda, const cuComplex* B, int ldb, const cuComplex* beta, cuComplex* C, int ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSyrk(handle, true, 1, NormalizeUplo(uplo), NormalizeTrans(trans), n, k, alpha, A, lda, B, ldb, beta, C, ldc, SyrkType::kC32, opencuda::cublas::kSyrkTC, opencuda::cublas::kSyrkOpSyr2k, "cublasCsyr2k_v2", -1, -1, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Csyr2kV2Fn>("cublas", "cublasCsyr2k_v2", handle, uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

extern "C" cublasStatus_t cublasZsyr2k_v2(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int n, int k, const cuDoubleComplex* alpha, const cuDoubleComplex* A, int lda, const cuDoubleComplex* B, int ldb, const cuDoubleComplex* beta, cuDoubleComplex* C, int ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSyrk(handle, true, 1, NormalizeUplo(uplo), NormalizeTrans(trans), n, k, alpha, A, lda, B, ldb, beta, C, ldc, SyrkType::kZ64, opencuda::cublas::kSyrkTZ, opencuda::cublas::kSyrkOpSyr2k, "cublasZsyr2k_v2", -1, -1, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Zsyr2kV2Fn>("cublas", "cublasZsyr2k_v2", handle, uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

// ════════════════════════════════════════════════════════════════════════════
// syr2k _v2_64（4 个；int64 维度）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSsyr2k_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int64_t n, int64_t k, const float* alpha, const float* A, int64_t lda, const float* B, int64_t ldb, const float* beta, float* C, int64_t ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSyrk(handle, true, 1, NormalizeUplo(uplo), NormalizeTrans(trans), n, k, alpha, A, lda, B, ldb, beta, C, ldc, SyrkType::kF32, opencuda::cublas::kSyrkTS, opencuda::cublas::kSyrkOpSyr2k, "cublasSsyr2k_v2_64", -1, -1, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Ssyr2k64Fn>("cublas", "cublasSsyr2k_v2_64", handle, uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

extern "C" cublasStatus_t cublasDsyr2k_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int64_t n, int64_t k, const double* alpha, const double* A, int64_t lda, const double* B, int64_t ldb, const double* beta, double* C, int64_t ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSyrk(handle, true, 1, NormalizeUplo(uplo), NormalizeTrans(trans), n, k, alpha, A, lda, B, ldb, beta, C, ldc, SyrkType::kF64, opencuda::cublas::kSyrkTD, opencuda::cublas::kSyrkOpSyr2k, "cublasDsyr2k_v2_64", -1, -1, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Dsyr2k64Fn>("cublas", "cublasDsyr2k_v2_64", handle, uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

extern "C" cublasStatus_t cublasCsyr2k_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int64_t n, int64_t k, const cuComplex* alpha, const cuComplex* A, int64_t lda, const cuComplex* B, int64_t ldb, const cuComplex* beta, cuComplex* C, int64_t ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSyrk(handle, true, 1, NormalizeUplo(uplo), NormalizeTrans(trans), n, k, alpha, A, lda, B, ldb, beta, C, ldc, SyrkType::kC32, opencuda::cublas::kSyrkTC, opencuda::cublas::kSyrkOpSyr2k, "cublasCsyr2k_v2_64", -1, -1, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Csyr2k64Fn>("cublas", "cublasCsyr2k_v2_64", handle, uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

extern "C" cublasStatus_t cublasZsyr2k_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int64_t n, int64_t k, const cuDoubleComplex* alpha, const cuDoubleComplex* A, int64_t lda, const cuDoubleComplex* B, int64_t ldb, const cuDoubleComplex* beta, cuDoubleComplex* C, int64_t ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSyrk(handle, true, 1, NormalizeUplo(uplo), NormalizeTrans(trans), n, k, alpha, A, lda, B, ldb, beta, C, ldc, SyrkType::kZ64, opencuda::cublas::kSyrkTZ, opencuda::cublas::kSyrkOpSyr2k, "cublasZsyr2k_v2_64", -1, -1, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Zsyr2k64Fn>("cublas", "cublasZsyr2k_v2_64", handle, uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

// ════════════════════════════════════════════════════════════════════════════
// syr2k v1 base（4 个）—— char uplo/trans、alpha/beta 传值、无 handle、void 返回。
// ════════════════════════════════════════════════════════════════════════════

extern "C" void cublasSsyr2k(char uplo, char trans, int n, int k, float alpha, const float* A, int lda, const float* B, int ldb, float beta, float* C, int ldc) {
  if (TryLocalSyrkV1(1, NormalizeUploChar(uplo), NormalizeTransChar(trans), n, k, &alpha, A, lda, B, ldb, &beta, C, ldc, SyrkType::kF32, opencuda::cublas::kSyrkTS, opencuda::cublas::kSyrkOpSyr2k, "cublasSsyr2k")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<Ssyr2kV1Fn>("cublas", "cublasSsyr2k", uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

extern "C" void cublasDsyr2k(char uplo, char trans, int n, int k, double alpha, const double* A, int lda, const double* B, int ldb, double beta, double* C, int ldc) {
  if (TryLocalSyrkV1(1, NormalizeUploChar(uplo), NormalizeTransChar(trans), n, k, &alpha, A, lda, B, ldb, &beta, C, ldc, SyrkType::kF64, opencuda::cublas::kSyrkTD, opencuda::cublas::kSyrkOpSyr2k, "cublasDsyr2k")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<Dsyr2kV1Fn>("cublas", "cublasDsyr2k", uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

extern "C" void cublasCsyr2k(char uplo, char trans, int n, int k, cuComplex alpha, const cuComplex* A, int lda, const cuComplex* B, int ldb, cuComplex beta, cuComplex* C, int ldc) {
  if (TryLocalSyrkV1(1, NormalizeUploChar(uplo), NormalizeTransChar(trans), n, k, &alpha, A, lda, B, ldb, &beta, C, ldc, SyrkType::kC32, opencuda::cublas::kSyrkTC, opencuda::cublas::kSyrkOpSyr2k, "cublasCsyr2k")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<Csyr2kV1Fn>("cublas", "cublasCsyr2k", uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

extern "C" void cublasZsyr2k(char uplo, char trans, int n, int k, cuDoubleComplex alpha, const cuDoubleComplex* A, int lda, const cuDoubleComplex* B, int ldb, cuDoubleComplex beta, cuDoubleComplex* C, int ldc) {
  if (TryLocalSyrkV1(1, NormalizeUploChar(uplo), NormalizeTransChar(trans), n, k, &alpha, A, lda, B, ldb, &beta, C, ldc, SyrkType::kZ64, opencuda::cublas::kSyrkTZ, opencuda::cublas::kSyrkOpSyr2k, "cublasZsyr2k")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<Zsyr2kV1Fn>("cublas", "cublasZsyr2k", uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

// ════════════════════════════════════════════════════════════════════════════
// syrkx（4 个）—— 单项 α·op(A)op(B)ᵀ + βC（文档 §2.7.9）；**无 v1 / 无宏**
// （cublasSsyrkx 即 v2 形态；cublas_v2.h 无其宏 —— 实核）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSsyrkx(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int n, int k, const float* alpha, const float* A, int lda, const float* B, int ldb, const float* beta, float* C, int ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSyrk(handle, true, 2, NormalizeUplo(uplo), NormalizeTrans(trans), n, k, alpha, A, lda, B, ldb, beta, C, ldc, SyrkType::kF32, opencuda::cublas::kSyrkTS, opencuda::cublas::kSyrkOpSyrkx, "cublasSsyrkx", -1, -1, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<SsyrkxV2Fn>("cublas", "cublasSsyrkx", handle, uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

extern "C" cublasStatus_t cublasDsyrkx(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int n, int k, const double* alpha, const double* A, int lda, const double* B, int ldb, const double* beta, double* C, int ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSyrk(handle, true, 2, NormalizeUplo(uplo), NormalizeTrans(trans), n, k, alpha, A, lda, B, ldb, beta, C, ldc, SyrkType::kF64, opencuda::cublas::kSyrkTD, opencuda::cublas::kSyrkOpSyrkx, "cublasDsyrkx", -1, -1, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<DsyrkxV2Fn>("cublas", "cublasDsyrkx", handle, uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

extern "C" cublasStatus_t cublasCsyrkx(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int n, int k, const cuComplex* alpha, const cuComplex* A, int lda, const cuComplex* B, int ldb, const cuComplex* beta, cuComplex* C, int ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSyrk(handle, true, 2, NormalizeUplo(uplo), NormalizeTrans(trans), n, k, alpha, A, lda, B, ldb, beta, C, ldc, SyrkType::kC32, opencuda::cublas::kSyrkTC, opencuda::cublas::kSyrkOpSyrkx, "cublasCsyrkx", -1, -1, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CsyrkxV2Fn>("cublas", "cublasCsyrkx", handle, uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

extern "C" cublasStatus_t cublasZsyrkx(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int n, int k, const cuDoubleComplex* alpha, const cuDoubleComplex* A, int lda, const cuDoubleComplex* B, int ldb, const cuDoubleComplex* beta, cuDoubleComplex* C, int ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSyrk(handle, true, 2, NormalizeUplo(uplo), NormalizeTrans(trans), n, k, alpha, A, lda, B, ldb, beta, C, ldc, SyrkType::kZ64, opencuda::cublas::kSyrkTZ, opencuda::cublas::kSyrkOpSyrkx, "cublasZsyrkx", -1, -1, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZsyrkxV2Fn>("cublas", "cublasZsyrkx", handle, uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

// ════════════════════════════════════════════════════════════════════════════
// syrkx _64（4 个；int64 维度）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSsyrkx_64(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int64_t n, int64_t k, const float* alpha, const float* A, int64_t lda, const float* B, int64_t ldb, const float* beta, float* C, int64_t ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSyrk(handle, true, 2, NormalizeUplo(uplo), NormalizeTrans(trans), n, k, alpha, A, lda, B, ldb, beta, C, ldc, SyrkType::kF32, opencuda::cublas::kSyrkTS, opencuda::cublas::kSyrkOpSyrkx, "cublasSsyrkx_64", -1, -1, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Ssyrkx64Fn>("cublas", "cublasSsyrkx_64", handle, uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

extern "C" cublasStatus_t cublasDsyrkx_64(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int64_t n, int64_t k, const double* alpha, const double* A, int64_t lda, const double* B, int64_t ldb, const double* beta, double* C, int64_t ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSyrk(handle, true, 2, NormalizeUplo(uplo), NormalizeTrans(trans), n, k, alpha, A, lda, B, ldb, beta, C, ldc, SyrkType::kF64, opencuda::cublas::kSyrkTD, opencuda::cublas::kSyrkOpSyrkx, "cublasDsyrkx_64", -1, -1, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Dsyrkx64Fn>("cublas", "cublasDsyrkx_64", handle, uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

extern "C" cublasStatus_t cublasCsyrkx_64(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int64_t n, int64_t k, const cuComplex* alpha, const cuComplex* A, int64_t lda, const cuComplex* B, int64_t ldb, const cuComplex* beta, cuComplex* C, int64_t ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSyrk(handle, true, 2, NormalizeUplo(uplo), NormalizeTrans(trans), n, k, alpha, A, lda, B, ldb, beta, C, ldc, SyrkType::kC32, opencuda::cublas::kSyrkTC, opencuda::cublas::kSyrkOpSyrkx, "cublasCsyrkx_64", -1, -1, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Csyrkx64Fn>("cublas", "cublasCsyrkx_64", handle, uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

extern "C" cublasStatus_t cublasZsyrkx_64(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int64_t n, int64_t k, const cuDoubleComplex* alpha, const cuDoubleComplex* A, int64_t lda, const cuDoubleComplex* B, int64_t ldb, const cuDoubleComplex* beta, cuDoubleComplex* C, int64_t ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSyrk(handle, true, 2, NormalizeUplo(uplo), NormalizeTrans(trans), n, k, alpha, A, lda, B, ldb, beta, C, ldc, SyrkType::kZ64, opencuda::cublas::kSyrkTZ, opencuda::cublas::kSyrkOpSyrkx, "cublasZsyrkx_64", -1, -1, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Zsyrkx64Fn>("cublas", "cublasZsyrkx_64", handle, uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

// ════════════════════════════════════════════════════════════════════════════
// Ex / 3mEx（4 个；**仅 C 型**）—— 准入 ⑪：(C_32F, C_32F) → 本地（≡ Csyrk_v2
// 逐位 —— ex_c32f 探针钉死）；其它组合 → 转发 + ex_type 计数（hybrid 正常面 ——
// SA-0116 先例；官方不支持组合 rc=15 NOT_SUPPORTED）。3mEx 本地 = 标准复数 syrk
// （Karatsuba 数值差 ~1e-7 —— ex_3m_c32f 探针钉死，容差覆盖申报）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasCsyrkEx(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int n, int k, const cuComplex* alpha, const void* A, cudaDataType Atype, int lda, const cuComplex* beta, void* C, cudaDataType Ctype, int ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSyrk(handle, true, 0, NormalizeUplo(uplo), NormalizeTrans(trans), n, k, alpha, A, lda, nullptr, 0, beta, C, ldc, SyrkType::kC32, opencuda::cublas::kSyrkTC, opencuda::cublas::kSyrkOpEx, "cublasCsyrkEx", (int)Atype, (int)Ctype, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CsyrkExFn>("cublas", "cublasCsyrkEx", handle, uplo, trans, n, k, alpha, A, Atype, lda, beta, C, Ctype, ldc);
}

extern "C" cublasStatus_t cublasCsyrkEx_64(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int64_t n, int64_t k, const cuComplex* alpha, const void* A, cudaDataType Atype, int64_t lda, const cuComplex* beta, void* C, cudaDataType Ctype, int64_t ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSyrk(handle, true, 0, NormalizeUplo(uplo), NormalizeTrans(trans), n, k, alpha, A, lda, nullptr, 0, beta, C, ldc, SyrkType::kC32, opencuda::cublas::kSyrkTC, opencuda::cublas::kSyrkOpEx, "cublasCsyrkEx_64", (int)Atype, (int)Ctype, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CsyrkEx64Fn>("cublas", "cublasCsyrkEx_64", handle, uplo, trans, n, k, alpha, A, Atype, lda, beta, C, Ctype, ldc);
}

extern "C" cublasStatus_t cublasCsyrk3mEx(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int n, int k, const cuComplex* alpha, const void* A, cudaDataType Atype, int lda, const cuComplex* beta, void* C, cudaDataType Ctype, int ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSyrk(handle, true, 0, NormalizeUplo(uplo), NormalizeTrans(trans), n, k, alpha, A, lda, nullptr, 0, beta, C, ldc, SyrkType::kC32, opencuda::cublas::kSyrkTC, opencuda::cublas::kSyrkOpEx, "cublasCsyrk3mEx", (int)Atype, (int)Ctype, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Csyrk3mExFn>("cublas", "cublasCsyrk3mEx", handle, uplo, trans, n, k, alpha, A, Atype, lda, beta, C, Ctype, ldc);
}

extern "C" cublasStatus_t cublasCsyrk3mEx_64(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int64_t n, int64_t k, const cuComplex* alpha, const void* A, cudaDataType Atype, int64_t lda, const cuComplex* beta, void* C, cudaDataType Ctype, int64_t ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSyrk(handle, true, 0, NormalizeUplo(uplo), NormalizeTrans(trans), n, k, alpha, A, lda, nullptr, 0, beta, C, ldc, SyrkType::kC32, opencuda::cublas::kSyrkTC, opencuda::cublas::kSyrkOpEx, "cublasCsyrk3mEx_64", (int)Atype, (int)Ctype, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Csyrk3mEx64Fn>("cublas", "cublasCsyrk3mEx_64", handle, uplo, trans, n, k, alpha, A, Atype, lda, beta, C, Ctype, ldc);
}

// ── 对外观测钩子（opencuda_cublas_syrk_* → 被 cublas 产物 hook_patterns
//    导出；零行为变化）──────────────────────────────────────────────────────────

// syrk 族本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_syrk_local_count(void) {
  opencuda::cublas::SyrkStats& stats = opencuda::cublas::SyrkStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.local;
}
// S 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_syrk_s_local_count(void) {
  opencuda::cublas::SyrkStats& stats = opencuda::cublas::SyrkStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.s_local;
}
// D 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_syrk_d_local_count(void) {
  opencuda::cublas::SyrkStats& stats = opencuda::cublas::SyrkStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.d_local;
}
// C 类型本地路径累计次数（含 Ex/3mEx）。
extern "C" unsigned long long opencuda_cublas_syrk_c_local_count(void) {
  opencuda::cublas::SyrkStats& stats = opencuda::cublas::SyrkStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.c_local;
}
// Z 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_syrk_z_local_count(void) {
  opencuda::cublas::SyrkStats& stats = opencuda::cublas::SyrkStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.z_local;
}
// syrk 操作本地路径累计次数（v1/v2/_v2_64/Ex/3mEx 都计）。
extern "C" unsigned long long opencuda_cublas_syrk_syrk_local_count(void) {
  opencuda::cublas::SyrkStats& stats = opencuda::cublas::SyrkStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.syrk_local;
}
// syr2k 操作本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_syrk_syr2k_local_count(void) {
  opencuda::cublas::SyrkStats& stats = opencuda::cublas::SyrkStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.syr2k_local;
}
// syrkx 操作本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_syrk_syrkx_local_count(void) {
  opencuda::cublas::SyrkStats& stats = opencuda::cublas::SyrkStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.syrkx_local;
}
// Ex 操作本地路径累计次数（CsyrkEx{,_64} + Csyrk3mEx{,_64}）。
extern "C" unsigned long long opencuda_cublas_syrk_ex_local_count(void) {
  opencuda::cublas::SyrkStats& stats = opencuda::cublas::SyrkStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.ex_local;
}
// 某个准入拒绝原因的累计次数。reason 越界返回 0。
extern "C" unsigned long long opencuda_cublas_syrk_reject_count(int reason) {
  if (reason < 0 || reason >= opencuda::cublas::kSyrkRejectReasonCount) {
    return 0;
  }
  opencuda::cublas::SyrkStats& stats = opencuda::cublas::SyrkStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.reject[reason];
}
// 一行摘要（「name=count;...;local=N」）。返回内部缓冲指针（调用方不得保存/跨线程）。
extern "C" const char* opencuda_cublas_syrk_reject_summary(void) {
  opencuda::cublas::SyrkStats& stats = opencuda::cublas::SyrkStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.summary.c_str();
}
// 清空全部准入计数与摘要（单测/差分每个用例开始前调用）。
extern "C" void opencuda_cublas_syrk_admit_reset_stats(void) {
  opencuda::cublas::SyrkStats& stats = opencuda::cublas::SyrkStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  for (int reason = 0; reason < opencuda::cublas::kSyrkRejectReasonCount; ++reason) {
    stats.reject[static_cast<size_t>(reason)] = 0;
  }
  stats.local = 0;
  stats.s_local = 0;
  stats.d_local = 0;
  stats.c_local = 0;
  stats.z_local = 0;
  stats.syrk_local = 0;
  stats.syr2k_local = 0;
  stats.syrkx_local = 0;
  stats.ex_local = 0;
  stats.summary.clear();
}

