#!/usr/bin/env bash
# isolate the mm1024_fp32 first-call failure: first-vs-retry vs 1024-vs-64
set -uo pipefail
W="$HOME/sa0163-work"
B="$HOME/ocrt-cublas163-build"
VENV_PY="$HOME/opencuda-venv-manual/bin/python"
PAIR="$B/libcublas.so.13 $B/libcublasLt.so.13"

cat > "$W/probe_first_call.py" <<'EOF'
import sys, torch
mode = sys.argv[1]
torch.cuda.init()
if mode == "retry":
    a = torch.randn(1024, 1024, device="cuda")
    b = torch.randn(1024, 1024, device="cuda")
    try:
        c = a @ b
        print("first OK")
    except Exception as e:
        print("first FAIL:", repr(e))
        try:
            c = a @ b
            print("retry OK")
        except Exception as e2:
            print("retry FAIL:", repr(e2))
elif mode == "warm64_then_1024":
    x = torch.randn(64, 64, device="cuda")
    try:
        _ = x @ x
        print("warm64 OK")
    except Exception as e:
        print("warm64 FAIL:", repr(e))
    a = torch.randn(1024, 1024, device="cuda")
    b = torch.randn(1024, 1024, device="cuda")
    try:
        _ = a @ b
        print("then1024 OK")
    except Exception as e:
        print("then1024 FAIL:", repr(e))
elif mode == "only1024":
    a = torch.randn(1024, 1024, device="cuda")
    b = torch.randn(1024, 1024, device="cuda")
    try:
        _ = a @ b
        torch.cuda.synchronize()
        print("only1024 OK")
    except Exception as e:
        print("only1024 FAIL:", repr(e))
EOF

echo "== P1: retry (first fail → retry?) =="
( LD_PRELOAD="$PAIR" "$VENV_PY" "$W/probe_first_call.py" retry ) 2>&1 | tail -4
echo
echo "== P2: warm 64 then 1024 =="
( LD_PRELOAD="$PAIR" "$VENV_PY" "$W/probe_first_call.py" warm64_then_1024 ) 2>&1 | tail -4
echo
echo "== P3: only 1024 (fresh process) =="
( LD_PRELOAD="$PAIR" "$VENV_PY" "$W/probe_first_call.py" only1024 ) 2>&1 | tail -3
echo
echo "== P4: only 1024 under OFFICIAL (control) =="
( "$VENV_PY" "$W/probe_first_call.py" only1024 ) 2>&1 | tail -3
