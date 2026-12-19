#!/usr/bin/env bash
# SA-0173 — environment check (GPU idle + toolchain + build dirs + venv).
set -uo pipefail
echo "== nvidia-smi =="
nvidia-smi --query-gpu=name,compute_cap,memory.used,memory.free,utilization.gpu,temperature.gpu,clocks.sm --format=csv
echo "-- compute apps (must be empty for idle) --"
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
echo "== toolchain =="
which nvcc gcc objcopy 2>/dev/null
/usr/local/cuda-13.0/bin/nvcc --version | tail -1
echo "== venv =="
ls "$HOME/opencuda-venv-manual/bin/python" && "$HOME/opencuda-venv-manual/bin/python" -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).multi_processor_count)"
echo "== build dirs =="
ls -la "$HOME/ocrt-compat-build/" 2>/dev/null | head -8
ls -la "$HOME/ocrt-cublas163-build/" 2>/dev/null | head -12
echo "== models (read-only) =="
ls -d /home/lucy/sa0093/models/Qwen2.5-1.5B-Instruct /home/lucy/phase23/models/MinerU2.5-Pro-2605-1.2B 2>/dev/null
echo "== repo =="
git -C /mnt/d/workspace/github/OpenCuda branch --show-current
echo "SA0173-ENV-CHECK-DONE"
