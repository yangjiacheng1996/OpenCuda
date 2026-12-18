#!/usr/bin/env python3
"""SA-0168 probe — rope config survival check (transformers 5.27 vs
model saved with 4.57.2).  The load warning said mrope_section was
'unrecognized' — check whether it SURVIVES in config.rope_parameters
(modeling reads config.rope_parameters.get('mrope_section', [16,24,24])
with a WRONG-for-this-model default if dropped)."""
import json
import os
import sys

MODEL_DIR = os.environ.get(
    "SA0168_MODEL", "/home/lucy/phase23/models/MinerU2.5-Pro-2605-1.2B")


def main():
    from transformers import Qwen2VLConfig
    cfg = Qwen2VLConfig.from_pretrained(MODEL_DIR, local_files_only=True)
    print(f"rope_parameters(top) = {cfg.rope_parameters}", flush=True)
    print(f"text.rope_parameters = {cfg.text_config.rope_parameters}",
          flush=True)
    print(f"vision.rope_parameters = {cfg.vision_config.rope_parameters}",
          flush=True)
    # raw config.json for comparison
    with open(os.path.join(MODEL_DIR, "config.json")) as f:
        raw = json.load(f)
    print(f"raw rope_scaling(top) = {raw.get('rope_scaling')}", flush=True)
    print(f"raw rope_scaling(text) = {raw['text_config'].get('rope_scaling')}",
          flush=True)
    print(f"raw rope_scaling(vision) = {raw['vision_config'].get('rope_scaling')}",
          flush=True)
    ms = cfg.rope_parameters.get("mrope_section")
    print(f"MROPE-SECTION-SURVIVES: {ms is not None} value={ms}", flush=True)
    if ms is None:
        print("GAP: mrope_section DROPPED by 5.27 normalization -> "
              "modeling would use default [16,24,24] (WRONG for head_dim 64; "
              "config.json declares [8,12,12])", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
