#!/usr/bin/env bash
#
# OpenCuda · 推送前自检
#
# 为什么需要它
# ────────────
# 「推得频繁」和「推得安全」是一对矛盾：
#   · 推得少 → 磁盘坏了就全没了（88 个提交只存在一块盘上，没有任何备份）
#   · 推得多 → 万一推上去的是个**构建不过 / 测试红**的状态，remote 就脏了
#
# 本脚本把「自洽」这件事**变成可执行的检查**，让人可以放心地频繁推：
#   跑一遍全绿 → 推；有一项红 → 先修再推。
#
# 检查项：① 敏感信息 ② 工作区 ③ 两分支共享规范逐字节一致 ④ 提交信息规范
#   ⑤ 产物体检（soname / 导出符号）⑥ 待推提交 ⑦ **目录树体检**（周报 §79 的事故：
#   提交里的文件数骤降 = 事故；⑦ 由 tools/repo/tree_gate.py 实现，
#   纯 Python + 只读 git，Windows PowerShell 里 `python tools/repo/tree_gate.py` 单跑也行）
#
# 用法
# ─────
#   bash scripts/prepush_check.sh              # 全量检查（工作区 + 两分支）
#   bash scripts/prepush_check.sh --branches   # 只查两分支一致性（快）
#   bash scripts/prepush_check.sh --push       # 检查通过后执行 push（需显式指定）
#
# ⚠️ **默认不 push** —— §7.4：智能体不得擅自 push；人来决定。
#    `--push` 只是把「检查」与「推送」串起来，推的动作仍然由人发起。
#
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CHECK_ONLY_BRANCHES=0
DO_PUSH=0
for a in "$@"; do
  case "$a" in
    --branches) CHECK_ONLY_BRANCHES=1 ;;
    --push)     DO_PUSH=1 ;;
    -h|--help)  awk 'NR>=2 && /^set -uo/{exit} NR>=2' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "未知参数: $a" >&2; exit 2 ;;
  esac
done

FAIL=0
pass() { printf '[ OK ] %s\n' "$*"; }
fail() { printf '[FAIL] %s\n' "$*" >&2; FAIL=$((FAIL+1)); }
info() { printf '[INFO] %s\n' "$*"; }
step() { printf '\n==> %s\n' "$*"; }

CURRENT_BRANCH=$(git branch --show-current)

# ════════════════════════════════════════════════════════════════════════════
# ① 敏感信息（这是 push 到公开仓库前**最不能出错**的一项）
# ════════════════════════════════════════════════════════════════════════════
step "① 敏感信息"
if git ls-files | grep -qi 'password\.md$'; then
  fail "password.md 出现在入库文件里！"
else
  pass "password.md 未入库"
fi

# 凭据**不硬编码在本脚本里** —— 本脚本是要入库的，硬编码等于把密钥再抄一份。
# 改成运行时从 .harness/prompt/password.md（被 .gitignore 挡住，永不入库）读出来。
#
# ⚠️ 早期版本把账号/密码的字面量直接写进本脚本 → 检查器**命中了自己**
#    （`git grep` 把脚本里那几行也搜出来了）→ 假阳性。
#    这也说明：**检查器的判据不能来自被检查的仓库本身**。
#
# ⚠️ 第二版把整个凭据文件里的 token 都当凭据 → 把「OpenCuda」「Ubuntu-24.04」
#    这类正常词也当成了密钥 → 假阳性。
#    → 只取**特定字段**（密码 / 用户名 / key / token）的值。
CRED_FILE="$ROOT/.harness/prompt/password.md"
CRED_PATTERNS=""
CRED_MINLEN=4
if [ -f "$CRED_FILE" ]; then
  # 分两类取：
  #   ① 秘密类（密码/密钥/token）→ **必查**
  #   ② 标识类（用户名）→ 只在够长时才查
  #      理由：Linux 用户名（如 lucy）会合法地出现在路径示例里
  #      （文档里写 /home/lucy/... 是正常的），查它只会产生假阳性；
  #      但手机号这种 11 位的账号标识属于敏感信息 → 必须查。
  #      判据：长度 >= 6 才算敏感标识。
  SECRET_FIELDS='密码|口令|password|passwd|secret|token|api[_-]?key|apikey|access[_-]?key'
  ID_FIELDS='用户名|username|user'

  CRED_PATTERNS=$(sed -nE \
    "s/^[[:space:]]*[-*]?[[:space:]]*($SECRET_FIELDS)[[:space:]]*[:：][[:space:]]*(.+)\$/\2/ip" \
    "$CRED_FILE" 2>/dev/null | tr -d '\r' | sed 's/[[:space:]]*$//' | grep -v '^$' | sort -u)

  # 标识类：够长的才算敏感
  ID_PATTERNS=$(sed -nE \
    "s/^[[:space:]]*[-*]?[[:space:]]*($ID_FIELDS)[[:space:]]*[:：][[:space:]]*(.+)\$/\2/ip" \
    "$CRED_FILE" 2>/dev/null | tr -d '\r' | sed 's/[[:space:]]*$//' | grep -v '^$' | sort -u)
  for p in $ID_PATTERNS; do
    [ ${#p} -ge 6 ] && CRED_PATTERNS="$CRED_PATTERNS
$p"
  done

  # ⚠️ **解析失败不能静默跳过** —— 早期版本 sed 的组引用写错（\3 而不是 \2）
  #    → sed 报错 → 输出为空 → 这一项被「跳过」→ 看起来像通过，实际没查。
  if ! sed -nE \
      "s/^[[:space:]]*[-*]?[[:space:]]*($SECRET_FIELDS|$ID_FIELDS)[[:space:]]*[:：][[:space:]]*(.+)\$/\2/ip" \
      "$CRED_FILE" >/dev/null 2>&1; then
    fail "凭据解析失败 —— 本项检查【没有真正执行】，不能当作通过"
  fi

  CRED_COUNT=$(printf '%s\n' "$CRED_PATTERNS" | grep -c . || true)
  if [ "$CRED_COUNT" -gt 0 ]; then
    info "从 $CRED_FILE 的凭据字段读到 $CRED_COUNT 个需检查的值（秘密类 + 够长的标识类）"
    FOUND=""
    for p in $CRED_PATTERNS; do
      [ ${#p} -lt "$CRED_MINLEN" ] && continue
      if git grep -q -I -F "$p" -- . ':!scripts/prepush_check.sh' 2>/dev/null; then
        FOUND="$FOUND $p"
      fi
    done
    if [ -n "$FOUND" ]; then
      fail "入库文件里出现凭据字面量:$FOUND"
      for p in $FOUND; do
        git grep -n -I -F "$p" -- . ':!scripts/prepush_check.sh' 2>/dev/null | head -3 | sed 's/^/       /'
      done
    else
      pass "入库文件里无凭据字面量（$CRED_COUNT 个值逐个查过）"
    fi
  else
    info "凭据文件里没有可解析的凭据字段 —— 本项无可检查内容（不算失败）"
  fi
else
  info "找不到 $CRED_FILE —— 跳过凭据字面量检查（不影响其余检查）"
fi

# 真实 API Key（排除文档里的占位符与前缀说明）
if git grep -q -I -E 'sk-[a-z]{2}-[A-Za-z0-9]{20,}' -- . 2>/dev/null; then
  fail "入库文件里出现疑似真实 API Key"
  git grep -n -I -E 'sk-[a-z]{2}-[A-Za-z0-9]{20,}' -- . 2>/dev/null | head -5 | sed 's/^/       /'
else
  pass "无疑似真实 API Key"
fi

# ════════════════════════════════════════════════════════════════════════════
# ② 工作区状态
# ════════════════════════════════════════════════════════════════════════════
step "② 工作区"
DIRTY=$(git status --porcelain)
if [ -z "$DIRTY" ]; then
  pass "干净"
else
  info "有未提交改动："
  printf '%s\n' "$DIRTY" | head -12 | sed 's/^/       /'
  info "（未提交的改动【不会】被 push —— push 只推已提交的历史）"
fi

# ════════════════════════════════════════════════════════════════════════════
# ③ 两分支的共享规范一致性（AGENTS.md §10.1）
# ════════════════════════════════════════════════════════════════════════════
step "③ 共享规范文件的两分支一致性（§10.1）"
SHARED="AGENTS.md README.md VERSIONS.md .gitignore .gitattributes \
docs/adr/ADR-001-转发层机制.md docs/adr/ADR-002-自写内核的承载方式.md \
docs/adr/ADR-003-本地GEMM的语义边界.md \
docs/adr/ADR-004-经典cuBLAS_API的语义细节.md \
docs/adr/ADR-005-cuDNN的本地化边界.md \
docs/adr/ADR-006-全量实现的三阶段路线与矩阵口径.md \
docs/adr/ADR-007-承载清单数据化.md \
docs/versions/manifest.lock docs/versions/carriers.toml \
tools/forward/carriers.py \
tools/coverage/full_surface.py \
scripts/setup_env.sh scripts/run_all.sh scripts/run_container.sh \
scripts/new_version_branch.sh scripts/build.sh scripts/integration.sh \
scripts/prepush_check.sh scripts/accept_m2_gemm.sh \
tools/quota/minimax_quota.py tools/quota/test_minimax_quota.py \
tools/repo/tree_gate.py \
tools/kernels/test_ptx_to_header.py \
docker/Dockerfile.cuda13.0 docker/opencuda-check-driver \
.harness/README.md .harness/prompt/my_readme.md .harness/prompt/init_project_manager.md"

if git cat-file -e main:AGENTS.md 2>/dev/null && git cat-file -e 13_0:AGENTS.md 2>/dev/null; then
  n=0; bad=0
  for f in $SHARED; do
    git cat-file -e "main:$f" 2>/dev/null || continue
    git cat-file -e "13_0:$f" 2>/dev/null || continue
    n=$((n+1))
    ma=$(git ls-tree main "$f" | awk '{print $1}')
    mb=$(git ls-tree 13_0 "$f" | awk '{print $1}')
    ha=$(git rev-parse "main:$f")
    hb=$(git rev-parse "13_0:$f")
    if [ "$ma" != "$mb" ] || [ "$ha" != "$hb" ]; then
      fail "分叉: $f （main=$ma 13_0=$mb，内容 $([ "$ha" = "$hb" ] && echo 同 || echo 不同)）"
      bad=$((bad+1))
    fi
  done
  [ "$bad" -eq 0 ] && pass "$n 个共享文件全部一致（内容 + 权限位）"
else
  info "只有一个分支存在（或分支名不同）—— 跳过"
fi

# ════════════════════════════════════════════════════════════════════════════
# ④ 提交信息规范（§10.3 Conventional Commits）
# ════════════════════════════════════════════════════════════════════════════
step "④ 提交信息规范（§10.3）"
if git rev-parse --verify origin/main >/dev/null 2>&1; then
  RANGE="origin/main..main"
elif git rev-parse --verify origin/HEAD >/dev/null 2>&1; then
  RANGE="origin/HEAD..HEAD"
else
  RANGE=""
fi
if [ -n "$RANGE" ]; then
  BADFMT=$(git log --format='%s' $RANGE | grep -vcE '^(feat|fix|docs|test|refactor|build|ci|chore|perf)(\([a-z0-9_-]+\))?: .+' || true)
  if [ "$BADFMT" -eq 0 ]; then
    pass "提交信息格式全部合规（$(git log --oneline $RANGE | wc -l) 个待推提交）"
  else
    info "有 $BADFMT 条提交信息不符合 Conventional Commits（不阻塞 push）："
    git log --format='%s' $RANGE | grep -vE '^(feat|fix|docs|test|refactor|build|ci|chore|perf)(\([a-z0-9_-]+\))?: .+' | head -5 | sed 's/^/       /'
  fi
else
  info "找不到远端基线 —— 跳过"
fi

# ════════════════════════════════════════════════════════════════════════════
# ⑤ 产物体检（如果构建过）
# ════════════════════════════════════════════════════════════════════════════
step "⑤ 产物体检"
ART_FOUND=0
# 优先用【最新】的构建目录（按 mtime 倒序）—— 否则会命中早期那版纯转发层产物
for d in $(ls -dt "$HOME"/opencuda-build* 2>/dev/null); do
  [ -f "$d/libcudart.so.13" ] || continue
  ART="$d/libcudart.so.13"
  ART_FOUND=1
  SON=$(readelf -d "$ART" 2>/dev/null | grep -oP 'SONAME.*\[\K[^\]]+')
  T=$(nm -D --defined-only "$ART" 2>/dev/null | grep -c ' T ' || true)
  W=$(nm -D --defined-only "$ART" 2>/dev/null | grep -c ' W ' || true)
  TOT=$(nm -D --defined-only "$ART" 2>/dev/null | wc -l)
  info "$ART"
  info "  SONAME=$SON  导出=$TOT (T=$T / W=$W)  $(stat -c %s "$ART") 字节"
  if [ "$SON" = "libcudart.so.13" ]; then pass "产物 soname 正确"
  else fail "产物 soname 不对：$SON"; fi
  # 强实现数量：M1 收口时应为 52（5 个符号组）
  if [ "$T" -ge 52 ]; then
    pass "强实现 $T 个（≥52，M1 的 5 个符号组齐全）"
  else
    info "强实现 $T 个（<52 —— 可能是较早的构建目录，或某组还没落地）"
  fi
  # SA-0091：零 warning 门禁 —— 产物同目录的 build.log（若存在；build.sh 自己会写）。
  # 背景：SA-0091 查明「CMake 变量名漂移 → 压制死代码」，warning 会**静默**漏进；
  # 门禁把「构建 0 warning」变成推送前提（14 条既有 warning 已清零，此后不许回潮）。
  # 陈旧守卫：build.log 早于「最近一次触碰构建相关路径的提交」（CMakeLists/src/include/
  # scripts/build.sh/tools/forward）时**不评估** —— 在途/并行 Agent 的构建通常来自更早的
  # HEAD（例如从修复前的 CMake 构建），评估它们 = 误伤；旧日志跳过并说明（不静默）。
  if [ -f "$d/build.log" ]; then
    RELEVANT=$(git log -1 --format=%ct -- CMakeLists.txt src include scripts/build.sh tools/forward 2>/dev/null || true)
    [ -n "$RELEVANT" ] || RELEVANT=0
    LOGMT=$(stat -c %Y "$d/build.log" 2>/dev/null || echo 0)
    if [ "$LOGMT" -lt "$RELEVANT" ]; then
      info "build.log（$d）早于当前构建相关状态 → 不评估（陈旧/并行构建）"
    else
      NW=$(grep -cE ': warning:' "$d/build.log" || true)
      if [ "${NW:-0}" -gt 0 ]; then
        fail "构建含 $NW 条 warning（零 warning 门禁）：$d/build.log"
        grep -aE ': warning:' "$d/build.log" | head -3 | sed 's/^/       /'
      else
        pass "构建 0 warning（零 warning 门禁）"
      fi
    fi
  else
    info "产物目录无 build.log（跳过零 warning 门禁）"
  fi
  break
done
[ "$ART_FOUND" -eq 0 ] && info "没找到构建产物（跳过 —— 首次构建前没有产物是正常的）"

# ════════════════════════════════════════════════════════════════════════════
# ⑥ 待推提交统计
# ════════════════════════════════════════════════════════════════════════════
step "⑥ 待推提交"
for b in main 13_0; do
  if git rev-parse --verify "origin/$b" >/dev/null 2>&1; then
    c=$(git log --oneline "origin/$b..$b" | wc -l)
    printf '  %-6s %3d 个待推\n' "$b" "$c"
  else
    printf '  %-6s （远端无此分支）\n' "$b"
  fi
done

# ════════════════════════════════════════════════════════════════════════════
# ⑦ 目录树体检（周报 §79 的事故）
# ════════════════════════════════════════════════════════════════════════════
# 一次提交的「完整目录树」= 你恰好往索引里放了什么。
# 实测事故：脚本里 plumbing 用的 GIT_INDEX_FILE 泄漏到后半段的常规提交
# → 提交里只剩 1 个文件，等于删掉 320 个文件，而 `git status` 完全看不出问题。
# 判据：提交相对父提交删除过多文件 = 事故。
# 工具是纯 Python + 只读 git，**Windows PowerShell（python）与 WSL（python3）都能跑**。
step "⑦ 目录树体检（文件数骤降 = 事故）"
PYBIN=""
for cand in python3 python; do
  command -v "$cand" >/dev/null 2>&1 && { PYBIN="$cand"; break; }
done
if [ -n "$PYBIN" ]; then
  "$PYBIN" tools/repo/tree_gate.py
  if [ $? -ne 0 ]; then
    fail "目录树体检不通过（提交里有异常删除 —— 先看是不是索引被动过）"
  else
    pass "目录树体检通过"
  fi
else
  # 判据不能静默跳过（同 ① 的教训：跳过看起来像通过）
  fail "找不到 python3/python —— 本项【没有真正执行】，不能当作通过"
fi

# ════════════════════════════════════════════════════════════════════════════
# ⑧ 名称级桩 roster 完整性（P1 教训 2026-12-16：重写 notes 丢标记 → 静默丢桩）
# ════════════════════════════════════════════════════════════════════════════
# 背景：gen_forwarders 名称级桩名单 = full_surface.csv 的 binding=W 且 notes
# 含「名称级转发桩」标记的行（名单持久化）。PM 三次重写 W 符号 notes 丢弃该
# 标记 → 干净构建 roster 静默缩小 13 个 → Qwen3.5 的 cusolver 需要
# cublasSetEnvironmentMode → dlopen 失败（P1）。生成器 docstring 警告过漂移。
# 守卫比对当前 roster vs 基线快照。宽容：main 分支无 callgraph 数据/守卫文件
# → 跳过（info，不阻塞 main 推送）。
step "⑧ 名称级桩 roster 完整性"
if [ -n "$PYBIN" ] && [ -f "$ROOT/tools/forward/check_namestub_roster.py" ] && [ -f "$ROOT/docs/callgraph/namestub_roster.baseline" ]; then
  if "$PYBIN" "$ROOT/tools/forward/check_namestub_roster.py"; then
    pass "名称级桩 roster 与基线一致"
  else
    fail "名称级桩 roster 变化（疑似重写 notes 丢「名称级转发桩」标记 —— 见守卫输出；合法变更则 python3 tools/forward/check_namestub_roster.py --update 重建基线）"
  fi
else
  info "守卫文件不存在（main 分支无 callgraph 数据）或无 python —— 跳过本项"
fi

# ════════════════════════════════════════════════════════════════════════════
echo
echo "================================================================"
if [ "$FAIL" -eq 0 ]; then
  echo " 预检通过 —— 可以推"
else
  echo " 有 $FAIL 项不通过 —— 先修再推"
fi
echo "================================================================"

if [ "$DO_PUSH" -eq 1 ] && [ "$FAIL" -eq 0 ]; then
  echo
  # ⚠️ **SSH key 可能只在 Windows 侧** —— 本项目的仓库在 /mnt/d 上，
  #    但 git 认证用的密钥在 Windows 的 ssh-agent 里（实测：WSL 侧
  #    `ssh -T git@github.com` → Permission denied (publickey)，
  #    Windows 侧 → 认证成功）。
  #    → **在 WSL 里跑 --push 会失败**。正确做法：
  #       ① 在 WSL 跑本脚本（不带 --push）做预检
  #       ② 在 Windows 的 PowerShell 里跑 `git push origin main` / `git push origin 13_0`
  #    或把密钥装到 WSL（ssh-agent forwarding / 复制私钥）。
  #
  # 先探测一下，探测不到就明确提示，而不是让 push 失败后一头雾水。
  if ! ssh -o BatchMode=yes -o ConnectTimeout=10 -T git@github.com >/dev/null 2>&1; then
    echo "  ⚠️  本环境的 SSH 认证不可用（多半是密钥只在 Windows 侧）"
    echo "     → 请在 Windows 的 PowerShell 里执行："
    echo "         git push origin main"
    echo "         git push origin 13_0"
    exit 3
  fi
  echo "==> 执行 push（main 与 13_0）"
  git push origin main
  rc1=$?
  git push origin 13_0
  rc2=$?
  [ $rc1 -eq 0 ] && [ $rc2 -eq 0 ] && echo " push 完成" || { echo " push 失败（main=$rc1 13_0=$rc2）"; exit 1; }
elif [ "$DO_PUSH" -eq 1 ]; then
  echo "预检未通过 —— 不 push"
  exit 1
fi

exit "$FAIL"
