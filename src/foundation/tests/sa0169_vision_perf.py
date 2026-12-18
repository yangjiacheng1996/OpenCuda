#!/usr/bin/env python3
"""SA-0169 Stage 1 — VISION performance axis first-hand data (OQ-57).

MinerU2.5-Pro-2605-1.2B (qwen2_vl) on the own full stack (LD_PRELOAD dual
compat) vs official cudart (TEST-ONLY control).  SA-0168 proved vision
CORRECTNESS (token agreement); this probe measures the performance axes
SA-0168 left open (OQ-57):

  S1  patch-embed conv micro (the ONLY conv; exact geometry from the
      model's own weights + real pixel_values):
        - HOST enqueue cost (perf_counter, sync BEFORE the closure —
          SA-0167 pitfall 2 timing-closure discipline)
        - DEVICE cost (cuda events)
        - profiler kernel census (vol2col x256 + gemv x256 expected;
          executor names per stack — black-box observation)
      -> attribution: 512 launches/call; per-launch cost.
  S2  vision tower (model.visual(pixel_values, grid_thw)): wall + device.
      blocks+merger = S2 - S1.
  S3  full prefill wall (model(**inputs, use_cache=True)): wall + device +
      DIGEST + first token = first-token latency (GPU-resident inputs;
      CPU preprocessing measured separately as S3b).
  S4  generate() end-to-end (framework path, 16 greedy tokens, single
      image): wall + tok/s + tokens (correctness anchor vs SA-0168).
  S5  decode throughput: manual greedy loop + DynamicCache (SA-0166 P3
      pattern, multimodal-aware: mm inputs on the first forward only);
      per-step synced timing; prefix-consistency check vs S4.
  S6a multi-image single-call (4 synthetic pages, one request): prefill
      wall + generate 32 tokens -> tok/s.
  S6b sequential pages (production document-OCR pattern: 4 x single-image
      generate 16 tokens): total wall -> pages/s + tok/s.

Stack: SA0169_STACK=official|full (runner sets; full = LD_PRELOAD dual
compat).  cudnn OFF on both (zero-cudnn target config, SA-0168 main
caliber).  Manual multimodal assembly = SA-0168 GAP-V1/V2 workaround
(the processor's own documented expansion rule), extended to N images.

NO downloads (local_files_only; images PIL-synthesized deterministic).
venv + model read-only.  NO cudnn implementation.  Black-box timing only.
"""
import hashlib
import os
import statistics
import sys
import time

import torch
import torch.nn.functional as F
import transformers

MODEL_DIR = os.environ.get(
    "SA0169_MODEL", "/home/lucy/phase23/models/MinerU2.5-Pro-2605-1.2B")
STACK = os.environ.get("SA0169_STACK", "official")

GEN_N = 16           # S4 greedy tokens
DECODE_STEPS = 31    # S5 timed decode forwards (32 tokens total)
N_PAGES = 4          # S6 multi-image pages
GEN_MULTI = 32       # S6a greedy tokens (single call, 4 images)
GEN_PAGE = 16        # S6b greedy tokens per page
REPS_WALL = 5        # median-of-N for wall/device suites
REPS_MICRO = 20      # conv micro reps
REPS_GEN = 3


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
            f"device_free={free/2**20:.1f}MiB")


def med(ts):
    ts = sorted(ts)
    return ts[len(ts) // 2]


def p90(ts):
    ts = sorted(ts)
    return ts[int(0.9 * (len(ts) - 1))]


# ------------------------------------------------------- synthetic images --
def make_image(kind):
    """Deterministic synthetic page (PIL only; no download)."""
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("RGB", (224, 224), (0, 0, 0))
    d = ImageDraw.Draw(img)
    if kind == "wordhello":
        img = Image.new("RGB", (224, 224), (255, 255, 255))
        d = ImageDraw.Draw(img)
        font = ImageFont.load_default(size=56)
        d.text((16, 88), "HELLO", fill=(0, 0, 0), font=font)
    elif kind == "digit7":
        font = ImageFont.load_default(size=120)
        d.text((75, 40), "7", fill=(255, 255, 255), font=font)
    elif kind == "bluesquare":
        img = Image.new("RGB", (224, 224), (255, 255, 255))
        d = ImageDraw.Draw(img)
        d.rectangle([62, 62, 162, 162], fill=(0, 0, 255))
    elif kind == "lines":
        img = Image.new("RGB", (224, 224), (255, 255, 255))
        d = ImageDraw.Draw(img)
        font = ImageFont.load_default(size=24)
        for i, txt in enumerate(["The quick brown fox", "jumps over the lazy",
                                 "dog. Page four."]):
            d.text((12, 40 + i * 48), txt, fill=(0, 0, 0), font=font)
    else:
        raise ValueError(kind)
    return img


PAGES = ["wordhello", "digit7", "bluesquare", "lines"]


# ------------------------------------------------------- input assembly ----
def assemble(iproc, tok, imgs, prompt_text):
    """Manual multimodal assembly (SA-0168 GAP-V1/V2 workaround) extended
    to N images: the processor's OWN documented expansion rule
    (n_image_tokens = prod(grid_thw_i) // merge_size**2 per image), image
    pads expanded in order of appearance; mm_token_type_ids = zeros with
    expanded image runs set to 1 (create_mm_token_type_ids rule)."""
    if not isinstance(imgs, (list, tuple)):
        imgs = [imgs]
    msgs = [{"role": "user", "content":
             [{"type": "image"} for _ in imgs] +
             [{"type": "text", "text": prompt_text}]}]
    text = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                   tokenize=False)
    vis = iproc(images=list(imgs), return_tensors="pt")
    enc = tok(text=[text], return_tensors="pt")
    img_tok_id = tok.convert_tokens_to_ids("<|image_pad|>")
    grid = vis["image_grid_thw"]
    n_per_img = (grid.prod(-1) // (iproc.merge_size ** 2)).tolist()
    ids = enc["input_ids"]
    n_pad = int((ids == img_tok_id).sum())
    if n_pad != len(imgs):
        raise RuntimeError(
            f"expected {len(imgs)} image pad tokens, got {n_pad}")
    pieces = []
    last = 0
    seen = 0
    for pos in (ids[0] == img_tok_id).nonzero().flatten().tolist():
        pieces.append(ids[:, last:pos])
        pieces.append(torch.full(
            (1, n_per_img[seen]), img_tok_id, dtype=ids.dtype))
        last = pos + 1
        seen += 1
    pieces.append(ids[:, last:])
    ids2 = torch.cat(pieces, dim=1)
    mm = torch.zeros_like(ids2, dtype=torch.int32)
    mm[ids2 == img_tok_id] = 1
    out = {
        "input_ids": ids2,
        "attention_mask": torch.ones_like(ids2),
        "pixel_values": vis["pixel_values"],
        "image_grid_thw": grid,
        "mm_token_type_ids": mm,
    }
    log(f"ASSEMBLE n_img={len(imgs)} grid_thw={grid.tolist()} "
        f"n_per_img={n_per_img} pixel_values={tuple(vis['pixel_values'].shape)} "
        f"seq_len={ids2.shape[1]}")
    return out


# ---------------------------------------------------------------- load -----
def load_model_bf16_cuda():
    from transformers import AutoModelForImageTextToText
    mem_report("pre-load")
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_DIR, dtype=torch.bfloat16, local_files_only=True)
    model = model.cuda().eval()
    mem_report("post-cuda")
    n_gpu = sum(p.numel() for p in model.parameters())
    log(f"LOAD-VERDICT FITS params_on_gpu={n_gpu/1e9:.3f}B")
    return model


def e_maps():
    """A1 provenance (SA-0165 R4 / SA-0168 pattern) + stack assertions."""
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
    log(f"R4-OFFICIAL-CUBLAS-LOADED: {off_cublas}")
    log(f"R4-OFFICIAL-CUDART-LOADED: {off_cudart}")
    log(f"R4-OWN-CUDART-LOADED: {own_cudart}")
    log(f"R4-OWN-CUBLAS-LOADED: {own_cublas}")
    log(f"R4-DRIVER-LOADED: {driver}")
    if STACK == "official":
        assert off_cublas, "control blind: official cublas not mapped"
    elif STACK == "full":
        assert not off_cublas and not off_cublasLt and not off_cudart, \
            "official cublas family/cudart loaded under FULL compat"
        assert own_cudart and own_cublas and driver, \
            "own stack/driver not fully mapped under FULL compat"
    return "maps ok"


# ------------------------------------------------------------ timing ------
def wall_ms(fn, reps, warmup=1):
    """Sync-before/close-after wall timing (SA-0166 P3 pattern)."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    return ts


def dev_ms(fn, reps, warmup=1):
    """cuda-event device timing."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return ts


def host_enqueue_us(fn, reps, warmup=2):
    """HOST-side async enqueue latency (perf_counter; NO sync inside the
    closure; sync BEFORE each rep so the queue never back-pressures)."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        t1 = time.perf_counter()
        torch.cuda.synchronize()
        ts.append((t1 - t0) * 1e6)
    return ts


# ---------------------------------------------------------------- main -----
def main():
    torch.backends.cuda.enable_cudnn_sdp(False)   # PM iron rule (SDPA)
    torch.backends.cudnn.enabled = False          # zero-cudnn target (SA-0168)
    torch.cuda.init()
    log(f"S169-VISION-PERF torch={torch.__version__} "
        f"transformers={transformers.__version__} stack={STACK} "
        f"cudnn.enabled={torch.backends.cudnn.enabled} model={MODEL_DIR}")

    from transformers import AutoImageProcessor, AutoTokenizer
    iproc = AutoImageProcessor.from_pretrained(MODEL_DIR,
                                               local_files_only=True)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    model = load_model_bf16_cuda()

    # ---- inputs pre-built OUTSIDE all timed closures (pitfall 2) ----
    t0 = time.perf_counter()
    img1 = make_image("wordhello")
    inputs1_cpu = assemble(iproc, tok, img1, "Read the text in the image.")
    pages = [make_image(k) for k in PAGES]
    inputs4_cpu = assemble(iproc, tok, pages,
                           "Read the text in the images.")
    inputs1 = {k: v.cuda() for k, v in inputs1_cpu.items()}
    inputs4 = {k: v.cuda() for k, v in inputs4_cpu.items()}
    log(f"PREP done (assembly+H2D excluded from suites)")

    # warmup (JIT/caches/cudart paths cold-start excluded from all suites)
    with torch.no_grad():
        model.generate(**inputs1, max_new_tokens=4, do_sample=False,
                       pad_token_id=tok.pad_token_id)
    torch.cuda.synchronize()
    log("WARMUP done")

    # vision tower attribute: 5.27 hangs it on Qwen2VLModel (model.model.
    # visual) — A1 smoke caught AttributeError on model.visual (Edison log).
    visual = model.visual if hasattr(model, "visual") else model.model.visual
    pv = inputs1["pixel_values"]
    grid = inputs1["image_grid_thw"]

    # ---- S1: patch-embed conv micro (model weights + real pixel_values) --
    pe = visual.patch_embed
    x_flat = pv  # (n_patches, in_ch*temporal*p*p) exactly what visual() feeds
    with torch.no_grad():
        host = host_enqueue_us(lambda: pe(x_flat), REPS_MICRO)
        devt = dev_ms(lambda: pe(x_flat), REPS_WALL, warmup=0)
        wall = wall_ms(lambda: pe(x_flat), REPS_WALL, warmup=0)
    n_launch = 512   # SA-0168 audit: vol2col x256 + gemv x256 (256 patches)
    log(f"S1-CONV-MICRO host_med={med(host):.1f}us host_p90={p90(host):.1f}us "
        f"dev_med={med(devt):.3f}ms wall_med={med(wall):.3f}ms "
        f"launches={n_launch} per_launch_dev={med(devt)*1e3/n_launch:.2f}us "
        f"per_launch_host={med(host)/n_launch:.3f}us")

    # S1b: profiler kernel census (1 call; NOT timed — separate closure;
    # aten op-wrappers vs device-kernel split — SA-0168 audit pattern /
    # smoke-caught pitfall: mixed catalogs hide executor identities)
    from torch.profiler import ProfilerActivity, profile
    with torch.no_grad():
        with profile(activities=[ProfilerActivity.CPU,
                                 ProfilerActivity.CUDA]) as prof:
            pe(x_flat)
            torch.cuda.synchronize()
    aten, devk = {}, {}
    for ev in prof.events():
        nm = ev.name if hasattr(ev, "name") else str(ev)
        if not nm:
            continue
        if nm.startswith(("aten::", "prims::")):
            aten[nm[:110]] = aten.get(nm[:110], 0) + 1
        elif nm.startswith(("cuda", "Activity", "USDT", "Memcpy",
                            "Memset", "[", "geko")):
            continue
        else:
            devk[nm[:110]] = devk.get(nm[:110], 0) + 1
    log(f"S1b-CONV-CENSUS aten_ops={len(aten)} device_kernels={len(devk)}")
    for nm in sorted(aten):
        log(f"   S1b-ATEN {nm} x{aten[nm]}")
    for nm in sorted(devk):
        log(f"   S1b-KERNEL {nm} x{devk[nm]}")
    cudnnish = [k for k in devk
                if "cudnn" in k.lower() or "xmma" in k.lower()]
    log(f"S1b cudnn-kernel-signatures: {cudnnish or 'NONE'}")

    # ---- S2: vision tower (conv + 32 blocks + merger) ----
    with torch.no_grad():
        wall = wall_ms(lambda: visual(pv, grid_thw=grid), REPS_WALL)
        devt = dev_ms(lambda: visual(pv, grid_thw=grid), REPS_WALL, warmup=0)
    log(f"S2-VISION-TOWER wall_med={med(wall):.3f}ms "
        f"wall_all={['%.3f' % t for t in sorted(wall)]} "
        f"dev_med={med(devt):.3f}ms")

    # ---- S3: full prefill wall (first-token latency, GPU-resident) ----
    dg = None
    with torch.no_grad():
        wall = wall_ms(
            lambda: model(**inputs1, use_cache=True), REPS_WALL)
        devt = dev_ms(
            lambda: model(**inputs1, use_cache=True), REPS_WALL, warmup=0)
        out = model(**inputs1, use_cache=True)
        dg = digest(out.logits[:, -1, :])
        first_tok = int(out.logits[:, -1, :].argmax(-1))
    log(f"S3-PREFILL wall_med={med(wall):.3f}ms "
        f"wall_all={['%.3f' % t for t in sorted(wall)]} "
        f"dev_med={med(devt):.3f}ms first_tok={first_tok} DIGEST R1 {dg}")

    # S3b: CPU preprocessing wall (image -> model inputs; both stacks same)
    ts = []
    for _ in range(REPS_WALL):
        t0 = time.perf_counter()
        assemble(iproc, tok, img1, "Read the text in the image.")
        ts.append((time.perf_counter() - t0) * 1e3)
    log(f"S3b-CPU-PREPROC wall_med={med(ts):.3f}ms (CPU only; stack-independent)")

    # ---- S4: generate() end-to-end (framework path) ----
    gen_tok = None
    with torch.no_grad():
        for r in range(REPS_GEN):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            g = model.generate(**inputs1, max_new_tokens=GEN_N,
                               do_sample=False, pad_token_id=tok.pad_token_id)
            torch.cuda.synchronize()
            wall = (time.perf_counter() - t0) * 1e3
            toks = [int(t) for t in g[0, inputs1["input_ids"].shape[1]:]]
            log(f"S4-GENERATE rep={r} wall_ms={wall:.1f} "
                f"tok/s={len(toks)/(wall/1e3):.2f} tokens={toks}")
            if gen_tok is None:
                gen_tok = toks
    log(f"REAL-TOKENS {gen_tok}")
    log(f"S4-TEXT {tok.decode(gen_tok)!r}")

    # ---- S5: decode throughput (manual loop + DynamicCache) ----
    from transformers.cache_utils import DynamicCache
    with torch.no_grad():
        cache = DynamicCache()
        out0 = model(**inputs1, cache=cache, use_cache=True)
        first = int(out0.logits[:, -1, :].argmax(-1))
        cur = torch.tensor([[first]], dtype=torch.long, device="cuda")
        toks = [first]
        t_dec = []
        for _ in range(DECODE_STEPS):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model(cur, cache=cache, use_cache=True)
            torch.cuda.synchronize()
            t_dec.append((time.perf_counter() - t0) * 1e3)
            nxt = int(out.logits[:, -1, :].argmax(-1))
            toks.append(nxt)
            cur = torch.tensor([[nxt]], dtype=torch.long, device="cuda")
    total_s = sum(t_dec) / 1e3
    # consistency = PREFIX check: generate() stops early at EOS while the
    # manual loop runs to DECODE_STEPS — comparing full lists would report
    # a false mismatch (battery v2 lesson; S5-CONSISTENT v1 = False was
    # exactly this EOS artifact: prefixes [50712,1593,151645] agreed).
    consistent = (toks[:len(gen_tok)] == gen_tok)
    log(f"S5-DECODE ms/tok_med={med(t_dec):.3f} "
        f"throughput={len(t_dec)/total_s:.2f} tok/s "
        f"({DECODE_STEPS} forwards, {total_s*1e3:.1f}ms) "
        f"tokens={toks}")
    log(f"S5-CONSISTENT manual-loop vs generate prefix: {consistent} "
        f"(generate stopped at {len(gen_tok)} tok EOS; manual loop "
        f"{len(toks)} tok)")

    # ---- S6a: multi-image single call (4 pages, one request) ----
    with torch.no_grad():
        wall = wall_ms(lambda: model(**inputs4, use_cache=True),
                       REPS_WALL - 2)
        devt = dev_ms(lambda: model(**inputs4, use_cache=True),
                      REPS_WALL - 2, warmup=0)
        g4 = None
        for r in range(2):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            g = model.generate(**inputs4, max_new_tokens=GEN_MULTI,
                               do_sample=False,
                               pad_token_id=tok.pad_token_id)
            torch.cuda.synchronize()
            wall_g = (time.perf_counter() - t0) * 1e3
            toks4 = [int(t) for t in
                     g[0, inputs4["input_ids"].shape[1]:]]
            log(f"S6a-GENERATE rep={r} wall_ms={wall_g:.1f} "
                f"tok/s={len(toks4)/(wall_g/1e3):.2f} n_tok={len(toks4)}")
            if g4 is None:
                g4 = toks4
    log(f"S6a-PREFILL4 wall_med={med(wall):.3f}ms dev_med={med(devt):.3f}ms")
    log(f"S6a-TOKENS {g4}")

    # ---- S6b: sequential pages (production document-OCR pattern) ----
    # Page inputs pre-built OUTSIDE the timed region (assembly is CPU and
    # stack-independent; S3b measures it).  The seq total therefore covers
    # per-page generate() only — clean GPU-stack comparison; production
    # end-to-end would add S3b per page on top.
    page_inputs = [inputs1] + [
        {k: v.cuda() for k, v in assemble(
            iproc, tok, pg, "Read the text in the image.").items()}
        for pg in pages[1:]]
    seq_totals = []
    page_walls = []
    seq_tok_n = 0
    with torch.no_grad():
        for seq in range(2):
            torch.cuda.synchronize()
            t_seq0 = time.perf_counter()
            page_toks = []
            for inp in page_inputs:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                g = model.generate(**inp, max_new_tokens=GEN_PAGE,
                                   do_sample=False,
                                   pad_token_id=tok.pad_token_id)
                torch.cuda.synchronize()
                page_walls.append((time.perf_counter() - t0) * 1e3)
                page_toks += [int(t) for t in
                              g[0, inp["input_ids"].shape[1]:]]
            tot = (time.perf_counter() - t_seq0) * 1e3
            seq_totals.append(tot)
            seq_tok_n += len(page_toks)
            log(f"S6b-SEQ rep={seq} total_ms={tot:.1f} "
                f"pages/s={N_PAGES/(tot/1e3):.2f} "
                f"tok/s={len(page_toks)/(tot/1e3):.2f}")
    log(f"S6b-SUMMARY total_ms_med={med(seq_totals):.1f} "
        f"pages/s={N_PAGES/(med(seq_totals)/1e3):.2f} "
        f"page_wall_med={med(page_walls):.1f}ms "
        f"tok/s={seq_tok_n/(2*med(seq_totals)/1e3):.2f}")

    mem_report("end")
    e_maps()
    log("VERDICT: SA0169-VISION-PERF OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())