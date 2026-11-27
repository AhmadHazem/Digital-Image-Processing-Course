"""Environment + MaIR build check (experiments.md X0). Run inside the training conda env, from the project root:
    python scripts/checks/check_env.py

Steps:
  1. Print Python / torch / CUDA / GPU and the GPU architectures this torch build has kernels for.
  2. Import every package the training code needs and print its version.
  3. Run the two compiled CUDA kernels once (an import alone does not prove they match the GPU).
  4. Build MaIR-S light x4 from the official yml and run one forward + backward pass on the GPU.

Reference values from the first machine (RTX 3060 Laptop 6 GB, torch 1.13.1+cu117):
  MaIR params 1,374,156 ; output (2, 3, 256, 256) ; peak memory about 2.0 GB at batch 2.
"""
import importlib
import os
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "2025-CVPR-MaIR"))   # MaIR's bundled basicsr

import torch  # noqa: E402

# Step 1: platform.
print("python", sys.version.split()[0])
print("torch", torch.__version__, "| cuda build", torch.version.cuda, "| gpu available", torch.cuda.is_available())
if not torch.cuda.is_available():
    sys.exit("FAIL: torch does not see a GPU")
cap = torch.cuda.get_device_capability(0)               # e.g. (8, 6) for RTX 30xx, (8, 9) RTX 40xx, (12, 0) RTX 50xx
print("gpu", torch.cuda.get_device_name(0), "| compute capability", cap,
      "| memory %.1f GB" % (torch.cuda.get_device_properties(0).total_memory / 2**30))
arch_list = torch.cuda.get_arch_list()                  # GPU architectures compiled into this torch build
print("torch kernels for", arch_list)
if f"sm_{cap[0]}{cap[1]}" not in arch_list and not any(a.startswith(f"sm_{cap[0]}") for a in arch_list):
    print("WARNING: this torch build has no kernels for this GPU's architecture; use a newer torch (instruction.md, Path B)")

# Step 2: packages.
for name in ["mamba_ssm", "timm", "einops", "cv2", "numpy", "scipy", "yaml", "tqdm",
             "tensorboard", "mlflow", "basicsr"]:
    try:
        mod = importlib.import_module(name)
        print(f"  {name:12s} {getattr(mod, '__version__', 'ok')}")
    except Exception as err:
        print(f"  {name:12s} FAIL: {err}")

# Step 3: the selective-scan CUDA kernel MaIR uses (causal_conv1d is NOT needed by MaIR).
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn  # noqa: E402
d = "cuda"
y = selective_scan_fn(torch.randn(1, 16, 64, device=d), torch.rand(1, 16, 64, device=d), -torch.rand(16, 8, device=d),
                      torch.randn(1, 8, 64, device=d), torch.randn(1, 8, 64, device=d))
torch.cuda.synchronize()
print("selective_scan kernel OK", tuple(y.shape))

# Step 4: MaIR from the official yml, one train step.
import yaml  # noqa: E402
from basicsr.archs.mair_arch import MaIR  # noqa: E402
yml = os.path.join(PROJECT_ROOT, "2025-CVPR-MaIR", "options", "train", "train_MaIR_S_lightSR_x4.yml")
net_opt = yaml.safe_load(open(yml))["network_g"]
net_opt.pop("type")
net = MaIR(**net_opt).cuda()
n_params = sum(p.numel() for p in net.parameters())
x = torch.rand(2, 3, 64, 64, device=d)
torch.cuda.reset_peak_memory_stats()
t = time.time()
out = net(x)
out.mean().backward()
torch.cuda.synchronize()
print(f"MaIR-S light x4: {n_params:,} params | out {tuple(out.shape)} | fwd+bwd {time.time() - t:.2f}s (first call) "
      f"| peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
print("ALL CHECKS PASSED" if n_params == 1374156 and tuple(out.shape) == (2, 3, 256, 256) else "MISMATCH: compare with reference")
