#!/usr/bin/env python3
"""SA-0168 — Vision-language scale-up: MinerU2.5-Pro-2605-1.2B (qwen2_vl)
on the own full stack.

Model facts (probe-first, SA-0168 probes — all read-only / black-box):
  - Qwen2VLForConditionalGeneration, 1.156B = language 494M + visual 662M;
  - vision tower: 32 blocks, embed 1280, heads 16 (head_dim 80), axial RoPE,
    quick_gelu MLP, PatchMerger (LayerNorm + Linear/GELU/Linear -> 896);
  - the ONLY conv in the model = PatchEmbed Conv3d(3, 1280, k=(2,14,14),
    s=(2,14,14), bias=False);
  - GAP-V1 (probe-recorded): AutoProcessor AND direct Qwen2VLProcessor
    construction both fail without torchvision (video-processor resolution /
    lazy mapping attribute).  Workaround = manual input assembly with public
    components: AutoImageProcessor (PIL backend) + AutoTokenizer + the
    processor's own documented expansion rule
    (processing_qwen2_vl.py replace_image_token:
     n_image_tokens = prod(image_grid_thw) // merge_size**2).
    Wrong expansion -> loud shape error at the model merge step.
  - mrope_section [8,12,12] SURVIVES 5.27 rope normalization (load warning
    is validation noise — verified via sa0168_probe_rope_config.py);
  - conv3d routing (sa0168_probe_conv3d.py): cudnn ON -> cudnn xmma kernels
    (venv cudnn mapped; executor when on); cudnn OFF -> aten
    slow_conv_dilated3d NATIVE, zero cudnn signatures, fp32 data err ~3e-6
    vs CPU; under FULL compat the fallback's GEMM part lands on OUR
    gemm_sgemm_fp32 (soname dedup works).  Patch-embed geometry (the only
    conv the model has) runs pure native with cudnn OFF.

Modes (one per process; runner picks; GPU runs serial, idle-checked):
  stats : weight budget (visual vs language) from shard header — CPU
  load  : full model bf16 -> .cuda(): FITS/OOM verdict + MEM + A1 maps
  infer : synthetic image + prompt -> manual assembly -> prefill forward
          (shape + finite + DIGEST + NEAR-TIE) -> generate() greedy;
          --cudnn on|off (off = ZERO-cudnn target: cudnn.enabled=False +
          cudnn SDPA off); --audit = profiler kernel catalog over generate;
          A1 maps (R4 pattern + cudnn mapped report);
          --image digit|shape|text (text = Stage-2 OCR probe)
  cpu   : CPU fp32 oracle (same image + prompt, canonical generate)

NO downloads (local_files_only; weights on disk read-only; test images
synthesized with PIL — deterministic).  venv read-only.  NO cudnn
implementation added (red line) — cudnn OFF routes conv to aten native.
"""
import argparse
import hashlib
import os
import sys

import torch
import transformers

MODEL_DIR = os.environ.get(
    "SA0168_MODEL", "/home/lucy/phase23/models/MinerU2.5-Pro-2605-1.2B")
STACK = os.environ.get("SA0168_STACK", "official")
GEN_N = 16          # generated tokens per probe
SHARD = os.path.join(MODEL_DIR, "model.safetensors")

# probes (deterministic; PIL-only synthesis — no download)
PROBES = {
    "digit": ("What is the digit in this image?", "digit7"),
    "shape": ("What shape is in this image?", "bluesquare"),
    "text":  ("Read the text in the image.", "wordhello"),
}


def log(*a):
    print(*a, flush=True)


def digest(t):
    c = t.detach().contiguous()
    if c.dtype == torch.float32:
        b = c.view(torch.int32)
    else:
        b = c.view(torch.int16)
    return hashlib.md5(b.cpu().numpy().tobytes()).hexdigest()


def mem_report(tag):
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        free, total = torch.cuda.mem_get_info()
        log(f"MEM[{tag}] reserved={torch.cuda.memory_reserved()/2**20:.1f}MiB "
            f"allocated={torch.cuda.memory_allocated()/2**20:.1f}MiB "
            f"max_allocated={torch.cuda.max_memory_allocated()/2**20:.1f}MiB "
            f"device_free={free/2**20:.1f}MiB "
            f"device_total={total/2**20:.1f}MiB")


# ------------------------------------------------------- synthetic images --
def make_image(kind):
    """Deterministic synthetic test image (PIL only; no download)."""
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("RGB", (224, 224), (0, 0, 0))
    d = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=120)
    if kind == "digit7":                       # white "7" on black
        d.text((75, 40), "7", fill=(255, 255, 255), font=font)
    elif kind == "bluesquare":                 # blue square on white
        img = Image.new("RGB", (224, 224), (255, 255, 255))
        d = ImageDraw.Draw(img)
        d.rectangle([62, 62, 162, 162], fill=(0, 0, 255))
    elif kind == "wordhello":                  # black "HELLO" on white
        img = Image.new("RGB", (224, 224), (255, 255, 255))
        d = ImageDraw.Draw(img)
        font = ImageFont.load_default(size=56)
        d.text((16, 88), "HELLO", fill=(0, 0, 0), font=font)
    else:
        raise ValueError(kind)
    return img


# ------------------------------------------------------- input assembly ----
def assemble(iproc, tok, img, prompt_text):
    """Manual multimodal input assembly (GAP-V1 workaround; the processor's
    own documented expansion rule).  Returns dict of model inputs (CPU)."""
    msgs = [{"role": "user", "content": [
        {"type": "image"},
        {"type": "text", "text": prompt_text},
    ]}]
    text = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                   tokenize=False)
    vis = iproc(images=[img], return_tensors="pt")
    enc = tok(text=[text], return_tensors="pt")
    img_tok_id = tok.convert_tokens_to_ids("<|image_pad|>")
    n_img_tokens = int(vis["image_grid_thw"][0].prod()) // (
        iproc.merge_size ** 2)
    ids = enc["input_ids"]
    n_pad = int((ids == img_tok_id).sum())
    if n_pad != 1:
        raise RuntimeError(f"expected exactly 1 image pad token, got {n_pad}")
    idx = int((ids[0] == img_tok_id).nonzero()[0])
    ids2 = torch.cat([
        ids[:, :idx],
        torch.full((1, n_img_tokens), img_tok_id, dtype=ids.dtype),
        ids[:, idx + 1:],
    ], dim=1)
    am = torch.ones_like(ids2)
    # mm_token_type_ids (GAP-V2, probe-recorded): 5.27 REQUIRES it for
    # M-RoPE when multimodal data is passed (compute_3d_position_ids raises
    # ValueError without it).  Built with the processor's OWN documented
    # rule (processing_utils.py create_mm_token_type_ids: 0=text,
    # 1=member of image_token_ids, 2=video, 3=audio) — image-only case:
    # zeros with the expanded pad-token run set to 1.
    mm = torch.zeros_like(ids2, dtype=torch.int32)
    mm[ids2 == img_tok_id] = 1
    out = {
        "input_ids": ids2,
        "attention_mask": am,
        "pixel_values": vis["pixel_values"],
        "image_grid_thw": vis["image_grid_thw"],
        "mm_token_type_ids": mm,
    }
    log(f"ASSEMBLE grid_thw={vis['image_grid_thw'][0].tolist()} "
        f"n_img_tokens={n_img_tokens} pixel_values="
        f"{tuple(vis['pixel_values'].shape)} seq_len={ids2.shape[1]} "
        f"mm_token_type_ids: image_pos={int((mm == 1).sum())}")
    return out


# ---------------------------------------------------------------- stats ----
def mode_stats():
    import json
    import struct
    with open(SHARD, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    es = {"F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "U8": 1,
          "BOOL": 1}

    def nbytes(v):
        nel = 1
        for s in v["shape"]:
            nel *= s
        return nel * es[v["dtype"]]

    # shard key structure (sa0168_probe_shard_keys.py): model.* = language
    # (290 keys), visual.* = vision tower (391 keys: blocks x32 + merger +
    # patch_embed)
    groups = {"visual": 0, "language": 0, "other": 0}
    for k, v in header.items():
        if k.startswith("visual."):
            groups["visual"] += nbytes(v)
        elif k.startswith("model."):
            groups["language"] += nbytes(v)
        else:
            groups["other"] += nbytes(v)
    tot = sum(groups.values())
    log("WEIGHT-BUDGET (from shard header):")
    for g, b in groups.items():
        log(f"  {g}: {b/2**30:.3f} GiB ({100*b/tot:.1f}%)")
    log(f"  TOTAL: {tot/2**30:.3f} GiB")
    log("STATS-DONE")
    return 0


# ---------------------------------------------------------------- load -----
def load_model_bf16_cuda():
    """Qwen2VLForConditionalGeneration exactly as the checkpoint declares
    it.  Records FITS or OOM honestly (SA-0166 verdict-typing discipline)."""
    from transformers import AutoModelForImageTextToText
    mem_report("pre-load")
    try:
        model = AutoModelForImageTextToText.from_pretrained(
            MODEL_DIR, dtype=torch.bfloat16, local_files_only=True)
    except (RuntimeError, ValueError, OSError, ImportError) as e:
        log(f"LOAD-VERDICT LOAD-FAIL: {type(e).__name__}: "
            f"{str(e)[:500]}".replace("\n", " "))
        return "FAIL"
    mem_report("post-cpu-load")
    try:
        model = model.cuda().eval()
    except (RuntimeError, torch.cuda.OutOfMemoryError) as e:
        msg = str(e).replace("\n", " ")[:600]
        if "out of memory" in msg.lower():
            log(f"LOAD-VERDICT OOM: {msg}")
            mem_report("oom")
            return "OOM"
        log(f"LOAD-VERDICT LOAD-FAIL: {msg}")   # honest: NOT an OOM
        return "FAIL"
    mem_report("post-cuda")
    n_gpu = sum(p.numel() for p in model.parameters())
    log(f"LOAD-VERDICT FITS params_on_gpu={n_gpu/1e9:.3f}B "
        f"dtype={next(model.parameters()).dtype}")
    return model


# --------------------------------------------------------------- infer -----
def e_maps():
    """A1 provenance (SA-0165 R4 / SA-0166 pattern) + cudnn report."""
    keys = ("libcublas", "libcudnn", "libcudart", "libcuda.so",
            "libocrt_compat", "libcusolver", "libcusparse")
    seen = set()
    with open("/proc/self/maps") as fh:
        for line in fh:
            path = line.rsplit(" ", 1)[-1].strip()
            if path.startswith("/"):
                for key in keys:
                    if key in path:
                        seen.add(path)
    allp = sorted(seen)
    for p in allp:
        log(f"  R4-mapped {p}")
    off_cublas = any("nvidia/cu13" in p and "libcublas.so" in p for p in allp)
    off_cublasLt = any("nvidia/cu13" in p and "libcublasLt.so" in p
                       for p in allp)
    off_cudart = any("libcudart" in p and "libocrt_compat" not in p
                     for p in allp)
    own_cudart = any("libocrt_compat" in p for p in allp)
    own_cublas = any(("libcublas.so" in p or "libcublasLt.so" in p)
                     and "nvidia/cu13" not in p for p in allp)
    driver = any("/usr/lib/wsl/lib/libcuda.so" in p for p in allp)
    cudnn = any("libcudnn" in p for p in allp)
    log(f"R4-OFFICIAL-CUBLAS-LOADED: {off_cublas}")
    log(f"R4-OFFICIAL-CUBLASLT-LOADED: {off_cublasLt}")
    log(f"R4-OFFICIAL-CUDART-LOADED: {off_cudart}")
    log(f"R4-OWN-CUDART-LOADED: {own_cudart}")
    log(f"R4-OWN-CUBLAS-LOADED: {own_cublas}")
    log(f"R4-DRIVER-LOADED: {driver}")
    log(f"R4-CUDNN-MAPPED: {cudnn} (L3 structural; executor status = "
        f"cudnn.enabled={torch.backends.cudnn.enabled})")
    if STACK == "official":
        assert off_cublas, "control blind: official cublas not mapped"
    elif STACK == "full":
        assert not off_cublas and not off_cublasLt and not off_cudart, \
            "official cublas family/cudart loaded under FULL compat"
        assert own_cudart and own_cublas and driver, \
            "own stack/driver not fully mapped under FULL compat"
    return "maps ok"


def run_infer(model, iproc, tok, kind, audit=False, dev="cuda"):
    """Prefill forward (R1 shape/finite/DIGEST/NEAR-TIE) + canonical
    generate() greedy (tokens + text).  Returns token list."""
    prompt_text, img_kind = PROBES[kind]
    img = make_image(img_kind)
    inputs = assemble(iproc, tok, img, prompt_text)
    dev_inputs = {k: v.to(dev) for k, v in inputs.items()}
    ids = dev_inputs["input_ids"]

    # R1 — prefill forward
    with torch.no_grad():
        out = model(**dev_inputs, use_cache=False)
        if dev == "cuda":
            torch.cuda.synchronize()
        lg = out.logits
        assert lg.dim() == 3 and lg.shape[0] == 1, \
            f"R1 bad shape {tuple(lg.shape)}"
        assert bool(torch.isfinite(lg).all()), "R1 non-finite logits"
        log(f"R1-{kind} prefill shape={tuple(lg.shape)} finite=True "
            f"DIGEST R1{kind} {digest(lg[:, -1, :])}")
        last = lg[:, -1, :]
        top2 = torch.topk(last, 2)
        gap0 = float(top2.values[0, 0] - top2.values[0, 1])
        if gap0 < 1e-2:
            log(f"NEAR-TIE {kind} prefill gap={gap0:.2e}")
        first_tok = int(last.argmax(-1))

    # R2 — canonical generate() (greedy; explicit do_sample=False
    # regardless of generation_config defaults)
    if audit:
        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CPU,
                                 ProfilerActivity.CUDA]) as prof:
            g = model.generate(**dev_inputs, max_new_tokens=GEN_N,
                               do_sample=False,
                               pad_token_id=tok.pad_token_id)
            if dev == "cuda":
                torch.cuda.synchronize()
        aten, devk = {}, {}
        for ev in prof.events():
            nm = ev.name if hasattr(ev, "name") else str(ev)
            if not nm:
                continue
            if nm.startswith(("aten::", "prims::")):
                aten[nm] = aten.get(nm, 0) + 1
            elif nm.startswith(("cuda", "Activity", "USDT", "Memcpy",
                                "Memset", "[", "geko")):
                continue
            else:
                devk[nm] = devk.get(nm, 0) + 1
        log(f"AUDIT-{kind} aten_ops={len(aten)} "
            f"device_kernels={len(devk)} (FULL catalog, no truncation)")
        for nm in sorted(devk):
            log(f"   DEVK {nm[:160]} x{devk[nm]}")
        cudnnish = [k for k in devk
                    if "cudnn" in k.lower() or "xmma" in k.lower()
                    or "nchw" in k.lower() or "nhwc" in k.lower()]
        log(f"AUDIT-{kind} cudnn-kernel-signatures: "
            f"{cudnnish or 'NONE'}")
    else:
        g = model.generate(**dev_inputs, max_new_tokens=GEN_N,
                           do_sample=False, pad_token_id=tok.pad_token_id)
    toks = [int(t) for t in g[0, ids.shape[1]:]]
    text = tok.decode(toks)
    log(f"R2-{kind}-TOKENS {toks}")
    log(f"R2-{kind}-TEXT {text!r}")
    if toks and toks[0] != first_tok:
        log(f"AUDIT-NOTE {kind}: manual-first-token {first_tok} != "
            f"generate-first {toks[0]} (probe-level observation)")
    return toks


# ---------------------------------------------------------------- main -----
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode",
                    choices=["stats", "load", "infer", "cpu"], required=True)
    ap.add_argument("--image", choices=sorted(PROBES), default="digit")
    ap.add_argument("--cudnn", choices=["on", "off"], default="on",
                    help="torch.backends.cudnn.enabled; off = ZERO-cudnn "
                         "target (conv -> aten native; SDPA cudnn off too)")
    ap.add_argument("--audit", action="store_true")
    args = ap.parse_args()

    gpu = args.mode in ("load", "infer")
    if gpu:
        torch.backends.cuda.enable_cudnn_sdp(False)   # PM iron rule (SDPA)
        torch.cuda.init()
    if args.mode == "infer":
        torch.backends.cudnn.enabled = (args.cudnn == "on")
    log(f"S168-VISION torch={torch.__version__} "
        f"transformers={transformers.__version__} mode={args.mode} "
        f"image={args.image} cudnn={args.cudnn if args.mode == 'infer' else 'n/a'} "
        f"stack={STACK} model={MODEL_DIR}")

    if args.mode == "stats":
        return mode_stats()

    if args.mode == "load":
        r = load_model_bf16_cuda()
        verdict = r if isinstance(r, str) else "OK"
        if not isinstance(r, str):
            e_maps()
        log(f"VERDICT: SA0168-LOAD {verdict}")
        return 0

    from transformers import AutoImageProcessor, AutoTokenizer
    iproc = AutoImageProcessor.from_pretrained(MODEL_DIR,
                                               local_files_only=True)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)

    if args.mode == "cpu":
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(
            MODEL_DIR, dtype=torch.float32, local_files_only=True).eval()
        log(f"loaded CPU fp32 params="
            f"{sum(p.numel() for p in model.parameters())/1e9:.3f}B")
        toks = run_infer(model, iproc, tok, args.image, audit=False,
                         dev="cpu")
        log(f"REAL-TOKENS {toks}")
        log("VERDICT: SA0168-CPU-ORACLE OK")
        return 0

    # infer (GPU)
    model = load_model_bf16_cuda()
    if isinstance(model, str):
        log(f"INFER-SKIP: model load returned {model}")
        log(f"VERDICT: SA0168-INFER SKIP-{model}")
        return 0
    toks = run_infer(model, iproc, tok, args.image, audit=args.audit)
    e_maps()
    log(f"REAL-TOKENS {toks}")
    log("VERDICT: SA0168-INFER OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
