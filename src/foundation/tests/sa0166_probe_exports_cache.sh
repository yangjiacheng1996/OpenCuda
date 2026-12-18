#!/usr/bin/env bash
# SA-0166 — (1) corrected compat-export vs cusolver-ref diff (strip @@version);
# (2) locate the hybrid cache API for Qwen3.5 (conv/recurrent state) in the
# installed transformers (read-only).
set -uo pipefail
PY="$HOME/opencuda-venv-manual/bin/python"
TFM="$HOME/opencuda-venv-manual/lib/python3.12/site-packages/transformers"
OUR_CB="$HOME/ocrt-cublas163-build/libcublas.so.13"
OUR_CLT="$HOME/ocrt-cublas163-build/libcublasLt.so.13"

echo "== our compat exports (version-stripped) =="
{ nm -D --defined-only "$OUR_CB"; nm -D --defined-only "$OUR_CLT"; } \
  | awk '{print $NF}' | sed 's/@.*//' | sort -u > /tmp/sa0166_our_exports.txt
wc -l < /tmp/sa0166_our_exports.txt
echo

echo "== cusolver refs we ALREADY satisfy =="
comm -12 /tmp/sa0166_cusolver_refs.txt /tmp/sa0166_our_exports.txt | sed 's/^/   HAVE: /'
echo "== cusolver refs MISSING from our surface =="
comm -23 /tmp/sa0166_cusolver_refs.txt /tmp/sa0166_our_exports.txt | sed 's/^/   MISS: /'
comm -23 /tmp/sa0166_cusolver_refs.txt /tmp/sa0166_our_exports.txt | wc -l \
  | sed 's/^/   missing count: /'
echo

echo "== cache API: get_recurrent_state / get_conv_state owners =="
grep -rln "def get_recurrent_state\|def get_conv_state" "$TFM/cache_utils" 2>/dev/null | head -3
grep -rn "class HybridCache\|class MambaCache\|class RecurrentCache" "$TFM/cache_utils/"*.py 2>/dev/null | head -8
echo

echo "== how does qwen3_5 text model create/update cache? =="
grep -n "cache_kwargs\|HybridCache\|create_cache\|layer_types" "$TFM/models/qwen3_5/modeling_qwen3_5.py" | head -12
sed -n '1284,1374p' "$TFM/models/qwen3_5/modeling_qwen3_5.py" | grep -n "cache" | head -20
echo CACHE-PROBE-DONE
