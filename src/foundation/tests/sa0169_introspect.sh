#!/usr/bin/env bash
# SA-0169 prep introspection (read-only framework source + model dirs).
set -uo pipefail
SP="$(ls -d "$HOME"/opencuda-venv-manual/lib/python3*/site-packages | head -1)"
Q2VL="$SP/transformers/models/qwen2_vl/modeling_qwen2_vl.py"
Q35D="$SP/transformers/models/qwen3_5"

echo "== qwen2_vl PatchEmbed class =="
grep -n "class PatchEmbed" -A 45 "$Q2VL" | head -60

echo
echo "== qwen2_vl Qwen2VLVisionModel.forward signature region =="
grep -n "class Qwen2VLVisionModel" "$Q2VL"
awk '/class Qwen2VLVisionModel/,/^class /' "$Q2VL" | grep -n "def forward" -A 30 | head -50

echo
echo "== qwen3_5 model dir =="
ls "$Q35D" 2>/dev/null || echo "NO qwen3_5 package"
echo "== qwen3_5 files =="
ls "$Q35D"/*.py 2>/dev/null | head

echo
echo "== Qwen3.5-2B config.json (vision-related keys) =="
python3 - <<'EOF'
import json
cfg = json.load(open("/home/lucy/phase23/models/Qwen3.5-2B/config.json"))
def walk(d, pre=""):
    if isinstance(d, dict):
        for k, v in d.items():
            if isinstance(v, (dict, list)) and k not in ("rope_parameters",):
                walk(v, pre + k + ".")
            else:
                if any(s in (pre + k).lower() for s in
                       ("vision", "visual", "image", "patch", "video",
                        "merge", "pixel", "architectures", "model_type")):
                    print(pre + k, "=", str(v)[:120])
walk(cfg)
print("top keys:", sorted(cfg.keys()))
EOF

echo
echo "== Qwen3.5-2B preprocessor_config.json =="
head -c 1500 /home/lucy/phase23/models/Qwen3.5-2B/preprocessor_config.json
echo
echo "== MinerU preprocessor_config.json =="
head -c 800 /home/lucy/phase23/models/MinerU2.5-Pro-2605-1.2B/preprocessor_config.json
echo