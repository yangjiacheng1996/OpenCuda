#!/usr/bin/env python3
"""SA-0168 probe-first — Qwen2VL (MinerU2.5-Pro-1.2B) API surface check.

Transformers 5.x API-drift discipline (SA-0165 pitfall 7): probe the
installed version's API BEFORE writing the E2E battery.  Read-only,
no downloads (local_files_only), CPU-only here (API shape, not compute).

Checks:
  A1  AutoProcessor load + synthetic image -> processor output keys/shapes
  A2  AutoModelForImageTextToText load (config only? NO — full load is
      2.3GB; here: build the model on META device to inspect the object
      graph: module tree, param count, dtypes) — no GPU, no RAM blowup
  A3  forward signature: what kwargs does the model accept (pixel_values,
      pixel_values_videos, image_grid_thw, position_ids, input_ids)?
  A4  chat template presence (tokenizer.apply_chat_template)
  A5  attn_implementation default + available (sdpa/flash/eager)
  A6  PIL + font availability for synthetic test images (no download)
"""
import json
import os
import sys

MODEL_DIR = os.environ.get(
    "SA0168_MODEL", "/home/lucy/phase23/models/MinerU2.5-Pro-2605-1.2B")


def log(*a):
    print(*a, flush=True)


def main():
    import torch
    import transformers
    log(f"A0 torch={torch.__version__} transformers={transformers.__version__}")

    # GAP-V1 (recorded): AutoProcessor.from_pretrained FAILS (video
    # resolution needs torchvision, absent; no-download red line) AND
    # direct Qwen2VLProcessor(iproc, tok) construction FAILS too
    # (ProcessorMixin class-check touches VIDEO_PROCESSOR_MAPPING lazy
    # attr -> AttributeError).  Workaround = MANUAL INPUT ASSEMBLY with
    # public components only:
    #   AutoImageProcessor + AutoTokenizer + the processor's own documented
    #   expansion rule (processing_qwen2_vl.py replace_image_token:
    #   num_image_tokens = prod(image_grid_thw[i]) // merge_size**2).
    # Wrong expansion -> loud shape error at the model's merge step
    # (self-verifying).
    from transformers import AutoImageProcessor, AutoTokenizer
    iproc = AutoImageProcessor.from_pretrained(MODEL_DIR,
                                               local_files_only=True)
    tok0 = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    log(f"A1 image_processor={type(iproc).__name__} "
        f"tokenizer={type(tok0).__name__} merge_size={iproc.merge_size}")

    # synthetic image: white digit "7" on black (PIL default font)
    from PIL import Image, ImageDraw
    import numpy as np
    img = Image.new("RGB", (224, 224), (0, 0, 0))
    d = ImageDraw.Draw(img)
    try:
        from PIL import ImageFont
        f = ImageFont.load_default(size=120)
        d.text((70, 40), "7", fill=(255, 255, 255), font=f)
        font_ok = "load_default(size=120)"
    except TypeError:
        f = ImageFont.load_default()
        d.text((80, 60), "7", fill=(255, 255, 255), font=f)
        font_ok = "load_default()"
    import PIL
    log(f"A6 PIL={PIL.__version__} numpy={np.__version__} font={font_ok} "
        f"img_mode={img.mode} img_size={img.size}")
    img.save("/tmp/sa0168_probe_digit.png")

    msgs = [{"role": "user", "content": [
        {"type": "image"},
        {"type": "text", "text": "What is the digit in this image?"},
    ]}]
    text = tok0.apply_chat_template(msgs, add_generation_prompt=True,
                                    tokenize=False)
    log(f"A4 chat_template OK (tokenizer-alone), prompt[:120]={text[:120]!r}")
    vis = iproc(images=[img], return_tensors="pt")
    for k, v in vis.items():
        if hasattr(v, "shape"):
            log(f"A1 vis[{k}] shape={tuple(v.shape)} dtype={v.dtype}")
        else:
            log(f"A1 vis[{k}] = {v}")
    enc = tok0(text=[text], return_tensors="pt")
    for k, v in enc.items():
        log(f"A1 enc[{k}] shape={tuple(v.shape)} dtype={v.dtype}")
    # manual expansion (processor's documented rule)
    img_tok_id = tok0.convert_tokens_to_ids("<|image_pad|>")
    n_img_tokens = int(vis["image_grid_thw"][0].prod()) // (iproc.merge_size ** 2)
    ids = enc["input_ids"]
    n_pad = int((ids == img_tok_id).sum())
    assert n_pad == 1, f"expected exactly 1 image pad token, got {n_pad}"
    idx = int((ids[0] == img_tok_id).nonzero()[0])
    ids2 = torch.cat([
        ids[:, :idx],
        torch.full((1, n_img_tokens), img_tok_id, dtype=ids.dtype),
        ids[:, idx + 1:],
    ], dim=1)
    log(f"A1 expansion: image_token_id={img_tok_id} n_img_tokens="
        f"{n_img_tokens} (grid_thw={vis['image_grid_thw'][0].tolist()})")
    log(f"A1 expanded input_ids shape={tuple(ids2.shape)} (was "
        f"{tuple(ids.shape)}; +{n_img_tokens - 1} pad tokens)")

    # ---- A2: meta-build model object graph (config only — NO weight read;
    # the E2E battery does the real from_pretrained) ----
    from transformers import Qwen2VLConfig, Qwen2VLForConditionalGeneration
    cfg = Qwen2VLConfig.from_pretrained(MODEL_DIR, local_files_only=True)
    log(f"A2 config: model_type={cfg.model_type} "
        f"architectures={cfg.architectures}")
    with torch.device("meta"):
        model = Qwen2VLForConditionalGeneration(cfg)
    log(f"A2 model class: {type(model).__name__}")
    n_params = sum(p.numel() for p in model.parameters())
    log(f"A2 params={n_params/1e9:.3f}B")
    # module tree top level
    tops = {}
    for n, p in model.named_parameters():
        top = n.split(".")[0] + "." + (n.split(".")[1] if "." in n else "")
        tops[top] = tops.get(top, 0) + p.numel()
    for t, c in sorted(tops.items()):
        log(f"A2 tree {t}: {c/1e6:.1f}M")
    # conv presence
    convs = [(n, tuple(m.kernel_size), m.in_channels, m.out_channels,
              tuple(m.stride))
             for n, m in model.named_modules()
             if isinstance(m, torch.nn.Conv3d) or isinstance(m, torch.nn.Conv2d)]
    log(f"A2 conv modules: {convs}")

    # ---- A3: forward signature ----
    import inspect
    sig = inspect.signature(model.forward)
    log(f"A3 forward params: {list(sig.parameters)}")

    # ---- A5: attention implementations ----
    log(f"A5 attn_implementation default={model.config._attn_implementation}")
    try:
        from transformers.integrations import sdpa as _sdpa
        log("A5 sdpa integration module present")
    except Exception as e:  # noqa: BLE001
        log(f"A5 sdpa import: {type(e).__name__}")

    log("VERDICT: SA0168-PROBE-API OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
