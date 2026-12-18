#!/usr/bin/env python3
"""SA-0169 debug — qwen3_5 vision tower phase timing (why ~2s/forward?).

Census fingerprint: fill_ x262146 (=256*1024) + copy_ x262332 +
as_strided x525607 per forward — a per-element storm somewhere.  All
framework helpers read so far are vectorized.  This probe times each
phase of Qwen3_5VisionModel.forward manually (wall, synced) to locate
the hot phase empirically.  Black-box; official stack (no preload).
"""
import os
import sys
import time

import torch

MODEL_DIR = "/home/lucy/phase23/models/Qwen3.5-2B"


def log(*a):
    print(*a, flush=True)


def main():
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cudnn.enabled = False
    torch.cuda.init()
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel
    from transformers.vision_utils import (
        get_vision_interpolation_indices_and_weights,
        get_vision_position_ids, get_vision_attention_seqlens)
    cfg = Qwen3_5Config.from_pretrained(MODEL_DIR, local_files_only=True)
    vcfg = cfg.vision_config
    model = Qwen3_5VisionModel(vcfg).to(torch.bfloat16)
    from safetensors import safe_open
    sd = {}
    with safe_open(os.path.join(
            MODEL_DIR,
            "model.safetensors-00001-of-00001.safetensors"),
            framework="pt") as f:
        for k in f.keys():
            if k.startswith("model.visual."):
                sd[k[len("model.visual."):]] = f.get_tensor(k).to(torch.bfloat16)
    model.load_state_dict(sd, strict=False)
    model = model.cuda().eval()

    g = torch.Generator().manual_seed(5169)
    p, t, c = vcfg.patch_size, vcfg.temporal_patch_size, vcfg.in_channels
    x = torch.randn(256, c * t * p * p, generator=g,
                    dtype=torch.float32).to(torch.bfloat16).cuda()
    grid = torch.tensor([[1, 16, 16]], dtype=torch.long).cuda()

    def phase(name, fn, reps=3):
        with torch.no_grad():
            fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(reps):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1e3)
        log(f"PHASE {name}: med={sorted(ts)[len(ts)//2]:.2f}ms")

    vis = model
    phase("interp-indices", lambda: get_vision_interpolation_indices_and_weights(
        grid, vis.num_grid_per_side, "bilinear", True,
        vcfg.spatial_merge_size))
    phase("position-ids", lambda: get_vision_position_ids(
        grid, vis.spatial_merge_size))
    phase("cu-seqlens", lambda: get_vision_attention_seqlens(
        grid, vis.config))

    indices, weights = get_vision_interpolation_indices_and_weights(
        grid, vis.num_grid_per_side, "bilinear", True,
        vcfg.spatial_merge_size)
    position_ids = get_vision_position_ids(grid, vis.spatial_merge_size)
    cu_seqlens, max_seqlen = get_vision_attention_seqlens(grid, vis.config)
    log(f"indices={tuple(indices.shape)} weights={tuple(weights.shape)} "
        f"pos={tuple(position_ids.shape)} cu={cu_seqlens.tolist()} "
        f"max_seqlen={max_seqlen}")

    hs0 = x
    phase("patch-embed", lambda: vis.patch_embed(hs0))
    hs1 = vis.patch_embed(hs0)
    phase("pos-embed-gather", lambda: (vis.pos_embed(indices)
                                       * weights[:, :, None]).sum(1))
    pos = (vis.pos_embed(indices) * weights[:, :, None]).sum(1)
    phase("hs+pos", lambda: hs1 + pos.to(hs1.dtype))
    hs2 = hs1 + pos.to(hs1.dtype)
    phase("rotary", lambda: vis.rotary_emb(hs2, position_ids))
    cos, sin = vis.rotary_emb(hs2, position_ids)
    log(f"cos={tuple(cos.shape)} sin={tuple(sin.shape)}")

    blk = vis.blocks[0]
    phase("block-0 alone", lambda: blk(hs2, cu_seqlens=cu_seqlens,
                                       max_seqlen=max_seqlen,
                                       position_embeddings=(cos, sin)))
    phase("all-24-blocks", lambda: [
        (lambda h: blk(h, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen,
                       position_embeddings=(cos, sin)))(hs2)
        for _ in range(24)])
    phase("full-forward", lambda: vis(x, grid))
    log("PHASE-DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())