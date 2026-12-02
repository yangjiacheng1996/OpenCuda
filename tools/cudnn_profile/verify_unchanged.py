#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OpenCuda · E3 · 探针「不改行为」的验证脚本（SA-0026）

干什么
------
用**与采集时完全相同的模型与随机种子**跑一次推理，输出结果的 sha256；
分别在「挂探针」与「不挂探针」两种情况下跑，比对哈希是否**逐位一致**。

这是探针可信的前提（AGENTS.md §6.1「差分测试作为唯一的行为真相」）：
探针如果改变了哪怕一个 bit，后面所有画像数据都不可信。

用法
----
    # 不挂探针
    python3 tools/cudnn_profile/verify_unchanged.py --framework pytorch --model resnet50
    # 挂探针
    LD_PRELOAD=/tmp/.../libopencuda_cudnn_probe.so \
        python3 tools/cudnn_profile/verify_unchanged.py --framework pytorch --model resnet50

脚本会打印一行 `OUTPUT_SHA256 <hash>`，比对两行即可。
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CALLGRAPH = os.path.normpath(os.path.join(HERE, "..", "callgraph"))
if CALLGRAPH not in sys.path:
    sys.path.insert(0, CALLGRAPH)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def run_pytorch(model_name: str, batch: int, seed: int, dump: str = "") -> str:
    import numpy as np
    import torch
    from model_runner import build_model, input_size_of

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model, _ = build_model(model_name)
    model = model.cuda()
    size = input_size_of(model_name)
    x_cpu = torch.randn(batch, 3, size, size)
    with torch.inference_mode():
        y = model(x_cpu.cuda())
    torch.cuda.synchronize()
    arr = y.detach().cpu().numpy()
    if dump:
        np.save(dump, arr)
    return sha256_bytes(arr.tobytes())


def run_tensorflow(model_name: str, batch: int, seed: int, dump: str = "") -> str:
    import os as _os
    import numpy as np
    _os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    _os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
    import tensorflow as tf
    from model_runner_tf import build_model

    try:
        tf.config.experimental.enable_tensor_float_32_execution(False)
    except Exception:                                     # noqa: BLE001
        pass
    model, spec = build_model(model_name, seed)
    shape = list(spec["input_shape"])
    shape[0] = batch
    x = tf.zeros(shape, dtype=tf.float32)
    with tf.device("/GPU:0"):
        @tf.function(reduce_retracing=True)
        def infer(inp):
            return model(inp, training=False)

        y = infer(x)
        arr = np.asarray(y)
    if dump:
        np.save(dump, arr)
    return sha256_bytes(arr.tobytes())


def run_jax(model_name: str, batch: int, seed: int, dump: str = "") -> str:
    import os as _os
    import numpy as np
    _os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
    import jax
    from model_runner_jax import build_model

    fn, x, spec = build_model(model_name, seed)
    device = jax.devices("gpu")[0]
    jitted = jax.jit(fn, device=device)
    y = jitted(x)
    y.block_until_ready()
    arr = np.asarray(y)
    if dump:
        np.save(dump, arr)
    return sha256_bytes(arr.tobytes())


RUNNERS = {
    "pytorch": run_pytorch,
    "tensorflow": run_tensorflow,
    "jax": run_jax,
}


def main() -> int:
    ap = argparse.ArgumentParser(description="探针不改行为的验证")
    ap.add_argument("--framework", required=True, choices=sorted(RUNNERS))
    ap.add_argument("--model", required=True)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--dump", default="",
                    help="把输出数组存成 .npy（用于量化「多次运行之间的差异」）")
    args = ap.parse_args()

    h = RUNNERS[args.framework](args.model, args.batch, args.seed, args.dump)
    preloaded = os.environ.get("LD_PRELOAD", "")
    print("FRAMEWORK %s" % args.framework)
    print("MODEL %s" % args.model)
    print("LD_PRELOAD %s" % (preloaded or "<none>"))
    print("OUTPUT_SHA256 %s" % h)
    return 0


if __name__ == "__main__":
    sys.exit(main())
