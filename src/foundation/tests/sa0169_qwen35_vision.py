#!/usr/bin/env python3
"""SA-0169 Stage 3 — qwen3_5 vision-tower exploration (OQ-55, bounded).

FACTS established read-only BEFORE this probe (introspection #1-#3):
  - /home/lucy/phase23/models/Qwen3.5-2B IS a vision variant:
      config.json has vision_config {depth 24, hidden 1024, heads 16,
      patch_size 16, temporal_patch_size 2, spatial_merge_size 2,
      out_hidden_size 2048, in_channels 3, num_position_embeddings 2304}
      + image_token_id/video_token_id/vision_start/end_token_id;
      preprocessor_config.json: processor_class=Qwen3VLProcessor,
      image_processor_type=Qwen2VLImageProcessorFast;
      shard carries model.visual.* = 297 tensors / 0.617 GiB (SA-0166 r1);
  - transformers 5.27 has Qwen3_5VisionModel (modeling_qwen3_5.py):
      forward(hidden_states, grid_thw) -> BaseModelOutputWithPooling,
      PatchEmbed = Conv3d(3, 1024, k=s=(2,16,16), bias=True) + learned
      pos-embed with bilinear interpolation (vs qwen2_vl axial-RoPE-only);
  - FULL-compat boundary (SA-0166, OQ-51): qwen3_5 TEXT chunked prefill
    needs libcusolver (dlopen) -> EXC under FULL compat.  The vision tower
    itself has NO linear-attention/cusolver surface — this probe isolates
    it: does the qwen3_5 vision-tower compute path run on the own full
    stack with zero new gaps?  (Full multimodal fusion on FULL compat is
    text-side-blocked = recorded boundary, not re-litigated here.)

Modes (one per process; runner picks; GPU runs serial, idle-checked):
  stats : visual-tensor count + GiB from shard header (CPU, read-only)
  tower : build Qwen3_5VisionModel(vision_config) on CPU -> load
          model.visual.* weights (bit-equality spot checks pre/post .cuda())
          -> FITS verdict -> deterministic synthetic pixel_values (256
          patches, patch-16 geometry) + grid_thw=[[1,16,16]] -> forward:
          digests + informational timing + kernel census (conv3d executor
          names — black-box) + IN-PROCESS CPU fp32 oracle (same inputs,
          relative-error data gate — bf16 tolerance band, SA-0168 pattern)

NO downloads.  venv + model read-only.  NO cudnn implementation.
Black-box: framework public classes + synthetic inputs only.
"""
import hashlib
import json
import os
import statistics
import struct
import sys
import time

import torch
import transformers

MODEL_DIR = os.environ.get(
    "SA0169_Q35_MODEL", "/home/lucy/phase23/models/Qwen3.5-2B")
STACK = os.environ.get("SA0169_STACK", "official")
SHARD = os.path.join(MODEL_DIR,
                     "model.safetensors-00001-of-00001.safetensors")
VIS_PREFIX = "model.visual."


def log(*a):
    print(*a, flush=True)


def digest(t):
    c = t.detach().contiguous().cpu()
    if c.dtype == torch.float32:
        b = c.view(torch.int32)
    else:
        b = c.view(torch.int16)
    return hashlib.md5(b.numpy().tobytes()).hexdigest()


def mem_report(tag):
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        free, _ = torch.cuda.mem_get_info()
        log(f"MEM[{tag}] allocated={torch.cuda.memory_allocated()/2**20:.1f}MiB "
            f"device_free={free/2**20:.1f}MiB")


def load_vis_state(dtype=torch.bfloat16):
    from safetensors import safe_open
    sd = {}
    with safe_open(SHARD, framework="pt") as f:
        for k in f.keys():
            if k.startswith(VIS_PREFIX):
                sd[k[len(VIS_PREFIX):]] = f.get_tensor(k).to(dtype)
    return sd


def build_vision_model(dtype=torch.bfloat16, device="cuda"):
    """Qwen3_5VisionModel exactly as vision_config declares + shard weights
    (CPU build -> cast dtype -> load -> spot checks -> .cuda(); SA-0165/0166
    pattern).  SMOKE-CAUGHT BUG (Edison log): the class initializes fp32 and
    load_state_dict CASTS bf16 shard weights to fp32 silently — the tower
    would run fp32 (census: ampere_sgemm + native gemvx<float> instead of
    the bf16 cublas path).  Explicit .to(dtype) + MODEL-DTYPE log guard."""
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel
    cfg = Qwen3_5Config.from_pretrained(MODEL_DIR, local_files_only=True)
    vcfg = cfg.vision_config
    log(f"VISION-CONFIG depth={vcfg.depth} hidden={vcfg.hidden_size} "
        f"heads={vcfg.num_heads} patch={vcfg.patch_size} "
        f"temporal={vcfg.temporal_patch_size} "
        f"merge={vcfg.spatial_merge_size} out={vcfg.out_hidden_size} "
        f"n_pos={vcfg.num_position_embeddings}")
    model = Qwen3_5VisionModel(vcfg).to(dtype)
    sd = load_vis_state(dtype)
    n_params = sum(v.numel() for v in sd.values())
    log(f"VIS-WEIGHTS tensors={len(sd)} params={n_params/1e6:.1f}M "
        f"dtype={dtype}")
    res = model.load_state_dict(sd, strict=False)
    missing = list(res.missing_keys)
    unexpected = list(res.unexpected_keys)
    log(f"LOAD-STATE missing={len(missing)} unexpected={len(unexpected)}")
    if missing:
        log(f"   missing sample: {missing[:6]}")
    if unexpected:
        log(f"   unexpected sample: {unexpected[:6]}")
    mdtype = next(model.parameters()).dtype
    log(f"MODEL-DTYPE {mdtype} (assert == {dtype})")
    assert mdtype == dtype, f"model dtype {mdtype} != {dtype}"
    # bit-equality spot checks (pre-transfer + post-transfer; same dtype =
    # true bitwise comparison — the fp32-cast smoke bug hid behind upcast
    # equality)
    keys = sorted(sd.keys())
    spot = [keys[0], keys[len(keys) // 2], keys[-1]]
    for k in spot:
        same = bool((model.state_dict()[k] == sd[k]).all())
        log(f"SPOT-CPU {k} shape={tuple(sd[k].shape)} bit-equal={same}")
        assert same, f"spot-check failed for {k}"
    if device == "cuda":
        model = model.cuda().eval()
        for k in spot:
            cd = dict(model.state_dict())[k]
            same_cuda = bool((cd.cpu() == sd[k]).all())
            log(f"SPOT-CUDA {k} bit-equal={same_cuda}")
            assert same_cuda, f"cuda spot-check failed for {k}"
        mem_report("post-cuda")
    else:
        model = model.eval()
    return model, vcfg


def synth_inputs(vcfg, device="cuda", dtype=torch.bfloat16):
    """Deterministic synthetic pixel_values: 256x256 image, patch 16 ->
    grid 16x16 = 256 patches; patch dim = in_ch*temporal*p*p.  No processor
    dependency (tower-compute-path probe; processor realism already proven
    for the qwen2_vl family in SA-0168).

    SMOKE-CAUGHT BUG (Edison log): a module-level seeded Generator is
    STATEFUL — the first call consumed the stream, so the CPU-oracle call
    drew DIFFERENT random values (94% 'rel err' = different inputs, not a
    compute divergence).  Fresh generator per call = identical base data."""
    g = torch.Generator().manual_seed(5169)
    p = vcfg.patch_size
    t = vcfg.temporal_patch_size
    c = vcfg.in_channels
    x = torch.randn(256, c * t * p * p, generator=g,
                    dtype=torch.float32).to(dtype)
    grid = torch.tensor([[1, 16, 16]], dtype=torch.long)
    return x.to(device), grid.to(device)


def census(model, x, grid, tag):
    """Kernel census (SA-0168 audit pattern: aten op-wrappers catalog vs
    device-kernel catalog, runtime/driver noise excluded — SMOKE-CAUGHT:
    the first mixed catalog hid the executor identities)."""
    from torch.profiler import ProfilerActivity, profile
    with torch.no_grad():
        with profile(activities=[ProfilerActivity.CPU,
                                 ProfilerActivity.CUDA]) as prof:
            model(x, grid)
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
    log(f"{tag} CENSUS aten_ops={len(aten)} device_kernels={len(devk)}")
    for nm in sorted(aten):
        log(f"   {tag}-ATEN {nm} x{aten[nm]}")
    for nm in sorted(devk):
        log(f"   {tag}-DEVK {nm} x{devk[nm]}")
    cudnnish = [k for k in devk
                if "cudnn" in k.lower() or "xmma" in k.lower()]
    log(f"{tag} cudnn-kernel-signatures: {cudnnish or 'NONE'}")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "stats"
    log(f"S169-Q35-VISION torch={torch.__version__} "
        f"transformers={transformers.__version__} mode={mode} "
        f"stack={STACK} model={MODEL_DIR}")

    if mode == "stats":
        with open(SHARD, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(n))
        header.pop("__metadata__", None)
        es = {"F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "U8": 1,
              "BOOL": 1}
        nv = nb = 0
        for k, v in header.items():
            if k.startswith(VIS_PREFIX):
                nv += 1
                nel = 1
                for s in v["shape"]:
                    nel *= s
                nb += nel * es[v["dtype"]]
        log(f"VIS-TENSOR-STATS count={nv} bytes={nb/2**30:.3f}GiB "
            f"(prefix {VIS_PREFIX})")
        log("VERDICT: SA0169-Q35-STATS OK")
        return 0

    # ---- tower2: structural-vs-dtype isolation (official stack only) ----
    # Battery B showed GPU-bf16 vs CPU-fp32 rel ~40-52% on BOTH stacks
    # (common-cause signal).  Isolate:
    #   A: GPU-bf16 vs GPU-fp32  (dtype sensitivity, same device)
    #   B: GPU-fp32  vs CPU-fp32 (STRUCTURAL GPU-vs-CPU gate, same dtype)
    #   C: GPU-bf16  vs CPU-fp32 (composite = the battery's number)
    # If B is tight -> structure agrees; the C gap = bf16 chaotic
    # amplification on random synthetic inputs (data property, not a
    # stack bug).  If B is loose -> structural GPU-vs-CPU divergence
    # (investigate: flash-varlen max_seqlen=None path etc.).
    if mode == "tower2":
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cudnn.enabled = False   # zero-cudnn target config
        torch.cuda.init()
        model_bf, vcfg = build_vision_model(torch.bfloat16, "cuda")
        model_f32g, _ = build_vision_model(torch.float32, "cuda")
        model_f32c, _ = build_vision_model(torch.float32, "cpu")
        g = torch.Generator().manual_seed(5169)
        p, t, c = (vcfg.patch_size, vcfg.temporal_patch_size,
                   vcfg.in_channels)
        base = torch.randn(256, c * t * p * p, generator=g,
                           dtype=torch.float32)
        # grid MUST be on the target device per call (interp helpers use
        # grid_thw.device — B4 v1 smoke caught the CPU-grid x CUDA-pos_embed
        # mismatch; tower mode's synth_inputs does this via .to(device)).
        grid = torch.tensor([[1, 16, 16]], dtype=torch.long).cuda()
        x_bf = base.to(torch.bfloat16).cuda()
        x_f32g = base.clone().cuda()
        x_f32c = base.clone()
        grid_c = grid.clone().cpu()
        outs = {}
        for tag, m, x, gr in (("gpu-bf16", model_bf, x_bf, grid),
                              ("gpu-fp32", model_f32g, x_f32g, grid),
                              ("cpu-fp32", model_f32c, x_f32c, grid_c)):
            with torch.no_grad():
                o = m(x, gr)
            outs[tag] = (o.last_hidden_state.float().cpu(),
                         o.pooler_output.float().cpu())
            log(f"T2[{tag}] DIGEST hs={digest(o.last_hidden_state)} "
                f"pooled={digest(o.pooler_output)}")
        for a, b in (("gpu-bf16", "gpu-fp32"), ("gpu-fp32", "cpu-fp32"),
                     ("gpu-bf16", "cpu-fp32")):
            for i, nm in enumerate(("hs", "pooled")):
                got, ref = outs[a][i], outs[b][i]
                err = (got - ref).abs().max().item()
                rel = err / ref.abs().max().item()
                log(f"T2-DATA {a} vs {b} {nm}: max_abs_err={err:.3e} "
                    f"rel={rel:.3e}")
        log("VERDICT: SA0169-Q35-TOWER2 OK")
        return 0

    # ---- tower (GPU) + in-process CPU fp32 oracle ----
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cudnn.enabled = False   # zero-cudnn target config
    torch.cuda.init()
    model, vcfg = build_vision_model()
    x, grid = synth_inputs(vcfg)
    with torch.no_grad():
        t0 = time.perf_counter()
        out = model(x, grid)
        torch.cuda.synchronize()
        wall = (time.perf_counter() - t0) * 1e3
        ts = []
        for _ in range(5):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(x, grid)
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1e3)
    hs = out.last_hidden_state
    pooled = out.pooler_output
    log(f"TOWER-{STACK} first_call_ms={wall:.1f} "
        f"wall_med={statistics.median(ts):.3f}ms (informational)")
    log(f"TOWER-{STACK} shape last_hidden={tuple(hs.shape)} "
        f"pooled={tuple(pooled.shape)} "
        f"finite={bool(torch.isfinite(hs).all()) and bool(torch.isfinite(pooled).all())}")
    log(f"TOWER-{STACK} DIGEST hs={digest(hs)} pooled={digest(pooled)}")
    census(model, x, grid, f"TOWER-{STACK}")

    # CPU fp32 oracle (same deterministic inputs; data gate = relative err)
    model_cpu, _ = build_vision_model(dtype=torch.float32, device="cpu")
    x_cpu, grid_cpu = synth_inputs(vcfg, device="cpu", dtype=torch.float32)
    with torch.no_grad():
        out_cpu = model_cpu(x_cpu, grid_cpu)
    ref_hs = out_cpu.last_hidden_state
    ref_pl = out_cpu.pooler_output
    log(f"CPU-ORACLE DIGEST hs={digest(ref_hs)} pooled={digest(ref_pl)}")
    for name, got, ref in (("hs", hs.float().cpu(), ref_hs),
                           ("pooled", pooled.float().cpu(), ref_pl)):
        err = (got - ref).abs().max().item()
        rel = err / ref.abs().max().item()
        log(f"DATA {STACK} vs CPU-fp32 {name}: max_abs_err={err:.3e} "
            f"rel={rel:.3e}")
    # cross-stack digest comparison happens in the runner (official vs FULL)

    # A1 quick provenance
    lines = open("/proc/self/maps").read()
    off = any("nvidia/cu13" in l and "libcublas" in l for l in
              lines.splitlines())
    own = any(("libcublas" in l and "nvidia/cu13" not in l)
              or "libocrt_compat" in l for l in lines.splitlines())
    log(f"A1 official-cublas={off} own-cublas={own}")
    if STACK == "full":
        assert not off and own, "FULL compat stack assertion failed"
    else:
        assert off, "official control blind"
    log("VERDICT: SA0169-Q35-TOWER OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())