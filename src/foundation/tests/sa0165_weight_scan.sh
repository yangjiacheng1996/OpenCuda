#!/usr/bin/env bash
# SA-0165 Stage 4 — real-weight supply scan (READ-ONLY, bounded).
#
# Question: does ANY real model weight exist on this machine (HF cache /
# venv / climb-era assets / common dirs / Windows side)?  If yes → real
# inference is possible (bounded follow-up); if no → boundary recorded
# (supply = SA-0166 / user decision).  NO downloads (no network mandate).
#
# Usage (inside WSL Ubuntu-24.04):
#   bash src/foundation/tests/sa0165_weight_scan.sh
set -uo pipefail

REPO="${OCRT_REPO:-/mnt/d/workspace/github/OpenCuda}"
say() { echo "$@"; }

say "== 1. HF cache (standard locations + env overrides) =="
found_hf=0
for d in "$HOME/.cache/huggingface" "$HOME/.cache/huggingface_hub" \
         "${HF_HOME:-/nonexistent}" "${HUGGINGFACE_HUB_CACHE:-/nonexistent}"; do
    if [[ -d "$d" ]]; then
        say "-- $d (EXISTS)"
        find "$d" -maxdepth 4 2>/dev/null | head -20
        found_hf=1
    else
        say "-- $d (absent)"
    fi
done
[[ $found_hf -eq 0 ]] && say "RESULT: no HF cache anywhere"
echo

say "== 2. model-file patterns under \$HOME (bounded depth 5, venv excluded) =="
hits_home="$(find "$HOME" -maxdepth 5 \
    \( -name '*.safetensors' -o -name 'pytorch_model*.bin' \
       -o -name '*.gguf' -o -name '*.onnx' -o -name '*.pth' \) \
    -not -path "*/opencuda-venv-manual/*" 2>/dev/null | head -20)"
if [[ -n "$hits_home" ]]; then say "$hits_home"; else say "RESULT: none"; fi
echo

say "== 3. venv inventory (read-only — does the venv hold model files?) =="
hits_venv="$(find "$HOME/opencuda-venv-manual" -maxdepth 7 \
    \( -name '*.safetensors' -o -name 'pytorch_model*.bin' \
       -o -name '*.gguf' \) 2>/dev/null | head -10)"
if [[ -n "$hits_venv" ]]; then say "$hits_venv"; else say "RESULT: none"; fi
echo

say "== 4. common weight dirs =="
for d in "$HOME/models" "$HOME/weights" "$HOME/data" "$HOME/checkpoints" \
         /opt/models /opt /srv /data /mnt/c/models /mnt/d/models \
         /mnt/d/workspace/models; do
    if [[ -d "$d" ]]; then
        say "-- $d (EXISTS):"
        ls "$d" 2>/dev/null | head -10
    fi
done
echo

say "== 5. repo side (climb-era assets, bounded depth 4) =="
hits_repo="$(find "$REPO" -maxdepth 4 \
    \( -name '*.safetensors' -o -name 'pytorch_model*.bin' -o -name '*.gguf' \
       -o -iname '*qwen*' \) 2>/dev/null | head -20)"
if [[ -n "$hits_repo" ]]; then say "$hits_repo"; else say "RESULT: none"; fi
echo

say "== 6. qwen-named anything (taskbook mention), bounded, timeout-guarded =="
hits_qwen="$(timeout 60 find "$HOME" /opt /srv /data -maxdepth 4 \
    -iname '*qwen*' 2>/dev/null | head -10)"
if [[ -n "$hits_qwen" ]]; then say "$hits_qwen"; else say "RESULT: none (or timeout)"; fi
echo

say "== 7. Windows side (bounded: /mnt/d/workspace depth 3, timeout 90) =="
hits_win="$(timeout 90 find /mnt/d/workspace -maxdepth 3 \
    \( -name '*.safetensors' -o -name 'pytorch_model*.bin' -o -name '*.gguf' \
       -o -iname '*qwen*' \) 2>/dev/null | head -10)"
rc_win=$?
if [[ -n "$hits_win" ]]; then say "$hits_win";
elif [[ $rc_win -eq 124 ]]; then say "RESULT: scan TIMED OUT (90s) — /mnt/d 9P too large for bounded scan (recorded)";
else say "RESULT: none"; fi
echo

say "SCAN-DONE — interpret: any hit = candidate real weight (verify + bounded"
say "inference test); all-none = boundary: real-weight supply = SA-0166/user."
