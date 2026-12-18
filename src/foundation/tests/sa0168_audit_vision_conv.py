#!/usr/bin/env python3
"""SA-0168 probe — vision-tower conv executor identification (model level).

The r8 generate-audit catalog showed `vol2col_kernel<c10::BFloat16>` x256
(torch-native im2col) while flash_fwd <96,128,64> x32 (= 32 vision blocks
x ONE vision pass) — the x256 multiplicity is unexplained.  Discipline
(SA-0166 pitfall 5: the audit output shape is itself measured; SA-0165
pitfall 1: confirm WHO computed the result): isolate and count.

Profile two windows under the active stack (LD_PRELOAD = FULL compat when
run via runner):
  W1  model.get_image_features(pixel_values, grid_thw)   — vision tower
      alone, ONE call: exact device-kernel catalog + counts for the conv;
  W2  full prefill forward (use_cache=False)             — vision + text.
All events printed (aten ops filtered to conv-ish + ALL device kernels with
counts, no truncation).  Zero-cudnn check on both windows.
"""
import argparse
import os
import sys

import torch

MODEL_DIR = os.environ.get(
    "SA0168_MODEL", "/home/lucy/phase23/models/MinerU2.5-Pro-2605-1.2B")


def log(*a):
    print(*a, flush=True)


def catalog(prof, tag):
    aten, devk = {}, {}
    for ev in prof.events():
        nm = ev.name if hasattr(ev, "name") else str(ev)
        if not nm:
            continue
        if nm.startswith(("aten::", "prims::")):
            aten[nm] = aten.get(nm, 0) + 1
        elif nm.startswith(("cuda", "Activity", "USDT", "Memcpy", "Memset",
                            "[", "geko", "Buffer", "Lazy", "detach")):
            continue
        else:
            devk[nm] = devk.get(nm, 0) + 1
    log(f"CATALOG[{tag}] aten_ops={len(aten)} device_kernels={len(devk)}")
    conv_aten = {k: v for k, v in aten.items()
                 if "conv" in k.lower() or "col" in k.lower()}
    log(f"CATALOG[{tag}] conv-ish aten ops: {conv_aten}")
    for nm in sorted(devk):
        log(f"   DEVK[{tag}] {nm[:150]} x{devk[nm]}")
    cudnnish = [k for k in devk
                if "cudnn" in k.lower() or "xmma" in k.lower()]
    log(f"CATALOG[{tag}] cudnn-kernel-signatures: {cudnnish or 'NONE'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cudnn", choices=["on", "off"], default="off")
    args = ap.parse_args()
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cudnn.enabled = (args.cudnn == "on")
    torch.cuda.init()

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from sa0168_vision_scaleup import (assemble, load_model_bf16_cuda,
                                       make_image)
    from transformers import AutoImageProcessor, AutoTokenizer

    iproc = AutoImageProcessor.from_pretrained(MODEL_DIR,
                                               local_files_only=True)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    model = load_model_bf16_cuda()
    if isinstance(model, str):
        log(f"SKIP: load returned {model}")
        return 0
    inputs = assemble(iproc, tok, make_image("digit7"),
                      "What is the digit in this image?")
    dev = {k: v.cuda() for k, v in inputs.items()}

    from torch.profiler import ProfilerActivity, profile

    # warmup (one vision pass, unprofiled)
    with torch.no_grad():
        model.get_image_features(dev["pixel_values"], dev["image_grid_thw"],
                                 return_dict=True)
        torch.cuda.synchronize()
    torch.cuda.synchronize()

    # W1 — vision tower alone
    with torch.no_grad():
        with profile(activities=[ProfilerActivity.CPU,
                                 ProfilerActivity.CUDA]) as prof:
            model.get_image_features(dev["pixel_values"],
                                     dev["image_grid_thw"], return_dict=True)
            torch.cuda.synchronize()
    catalog(prof, "W1-vision-only")

    # W2 — full prefill
    with torch.no_grad():
        with profile(activities=[ProfilerActivity.CPU,
                                 ProfilerActivity.CUDA]) as prof:
            model(**dev, use_cache=False)
            torch.cuda.synchronize()
    catalog(prof, "W2-full-prefill")

    log("VERDICT: SA0168-CONV-AUDIT DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
