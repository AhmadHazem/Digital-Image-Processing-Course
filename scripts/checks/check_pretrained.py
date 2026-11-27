"""Check that a downloaded checkpoint fits the network of a training yml, before any GPU time is spent (E4).

It builds the network from the yml's network_g on the CPU (no forward pass, so no CUDA kernel is needed), opens the
checkpoint named in the yml's path:pretrain_network_g (or --ckpt), and compares the two weight lists name by name:
missing keys (in the network, not in the file), unexpected keys (in the file, not in the network) and shape
mismatches. With strict_load_g: true, BasicSR refuses to start if any of the three lists is non-empty.

Run (WSL, env smw, project root):
    python scripts/checks/check_pretrained.py --opt configs/train_MaIR_S_x4_AID_100ep_pre.yml
"""
import argparse
import hashlib
import os
import sys

import torch
import yaml         # reads the training yml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "2025-CVPR-MaIR"))   # MaIR's bundled basicsr (not pip-installed)
sys.path.append(PROJECT_ROOT)                                      # our own models in smw/
from basicsr.archs.mair_arch import MaIR                           # noqa: E402
from smw.mairwin_arch import MaIRWin                               # noqa: E402

NETWORKS = {"MaIR": MaIR, "MaIRWin": MaIRWin}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--opt", required=True, help="training yml")
    p.add_argument("--ckpt", default=None, help="checkpoint; default: path:pretrain_network_g in the yml")
    args = p.parse_args()

    # 1. Read the yml: network settings and the checkpoint path.
    opt = yaml.safe_load(open(args.opt))                 # yaml.safe_load: text file -> nested dicts
    ckpt_path = args.ckpt or opt["path"]["pretrain_network_g"]
    if not ckpt_path or not os.path.isfile(ckpt_path):
        sys.exit(f"FAIL: checkpoint not found: {ckpt_path}")
    sha = hashlib.sha256(open(ckpt_path, "rb").read()).hexdigest()   # hashlib.sha256: fingerprint of the file bytes
    print(f"checkpoint {ckpt_path}  {os.path.getsize(ckpt_path) / 1e6:.2f} MB  sha256 {sha[:16]}...")

    # 2. Build the network exactly as training will (same class, same arguments), on the CPU.
    net_opt = dict(opt["network_g"])
    net = NETWORKS[net_opt.pop("type")](**net_opt)
    net_sd = net.state_dict()                            # name -> tensor, for every weight and buffer
    print(f"network {type(net).__name__}: {sum(p.numel() for p in net.parameters()):,} parameters, {len(net_sd)} tensors")

    # 3. Open the checkpoint the way BasicSR does: a dict {"params": state_dict} (maybe also "params_ema").
    ck = torch.load(ckpt_path, map_location="cpu")       # map_location="cpu": load without a GPU
    print("top-level keys in file:", list(ck.keys())[:5] if isinstance(ck, dict) else type(ck))
    key = opt["path"].get("param_key_g", "params")       # what BasicSR's SRModel asks for
    if key not in ck and "params" in ck:
        key = "params"                                   # BasicSR falls back to "params" in the same way
    file_sd = ck[key] if key in ck else ck
    print(f"using param key: {key if key in ck else '(root)'}")
    # BasicSR strips a "module." prefix (left by multi-GPU training) before loading; do the same.
    file_sd = {(k[7:] if k.startswith("module.") else k): v for k, v in file_sd.items()}

    # 4. Compare name by name.
    missing = [k for k in net_sd if k not in file_sd]
    unexpected = [k for k in file_sd if k not in net_sd]
    shape_bad = [(k, tuple(file_sd[k].shape), tuple(net_sd[k].shape))
                 for k in net_sd if k in file_sd and file_sd[k].shape != net_sd[k].shape]
    print(f"missing {len(missing)}, unexpected {len(unexpected)}, shape mismatch {len(shape_bad)}")
    for name, lst in (("missing", missing), ("unexpected", unexpected), ("shape mismatch", shape_bad)):
        for item in lst[:10]:                            # show at most 10 of each
            print(f"  {name}: {item}")

    # 5. Load for real with strict=True, as training does with strict_load_g: true.
    strict = opt["path"].get("strict_load_g", True)
    if strict and (missing or unexpected or shape_bad):
        sys.exit("FAIL: strict loading would stop training")
    net.load_state_dict(file_sd, strict=strict)
    print("PRETRAINED CHECK PASSED")


if __name__ == "__main__":
    main()
