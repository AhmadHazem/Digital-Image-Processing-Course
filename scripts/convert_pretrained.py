"""Turn a trained MaIR checkpoint into a start checkpoint for a MaIRWin model (E5: pretrained window model).

MaIRWin keeps MaIR's weight names for everything it shares with MaIR (embedding, MLPs, norms, in_proj, conv,
out_proj, upsampler) and adds window weights named `...self_attention.win_*`. This script:
  1. builds the MaIRWin network from a training yml (CPU);
  2. copies every weight that exists in the MaIR file under the same name and with the same shape;
  3. fills the window SSM weights (`win_x_proj_weight`, `win_dt_projs_*`, `win_A_logs`, `win_Ds`, `win_gating.*`):
     --window-init copy  from the SAME block's stripe SSM weights (`x_proj_weight`, ...), when the shapes match.
                         In the alternating layout a window block has 4 directions like a stripe block, so every
                         shape matches: the window block starts as the pretrained stripe block, reading the pixels
                         in spiral order instead of stripe order.
     --window-init fresh keep MaIRWin's own random start for them (like a from-scratch run);
  4. saves {"params": state_dict} and prints what came from where. Every weight that is in neither group stays at
     its random start and is listed, so nothing is silently left out.
The saved file has exactly the MaIRWin weight names, so training loads it with strict_load_g: true.

Run (WSL, env smw, project root; CPU, a few seconds):
    python scripts/convert_pretrained.py --opt configs/train_MaIRWinAlt_S_x4_AID_100ep_pre.yml \
        --src pretrained/MaIR_S_lightSR_x4.pth --out pretrained/MaIRWinAlt_co4_from_MaIR_S_lightSR_x4.pth
"""
import argparse
import os
import sys

import torch
import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "2025-CVPR-MaIR"))   # MaIR's bundled basicsr
sys.path.append(PROJECT_ROOT)
from smw.mairwin_arch import MaIRWin                               # noqa: E402

WIN_SSM = ("win_x_proj_weight", "win_dt_projs_weight", "win_dt_projs_bias", "win_A_logs", "win_Ds", "win_gating.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--opt", required=True, help="training yml of the MaIRWin model (network_g is read)")
    p.add_argument("--src", required=True, help="trained MaIR checkpoint, e.g. pretrained/MaIR_S_lightSR_x4.pth")
    p.add_argument("--out", required=True, help="where to save the MaIRWin start checkpoint")
    p.add_argument("--window-init", choices=("copy", "fresh"), default="copy")
    args = p.parse_args()

    # 1. Build the target network exactly as training will (seeded, so "fresh" weights are reproducible).
    torch.manual_seed(0)                                     # torch.manual_seed: fixes the random start values
    net_opt = dict(yaml.safe_load(open(args.opt))["network_g"])
    assert net_opt.pop("type") == "MaIRWin", "this script is for MaIRWin ymls"
    net = MaIRWin(**net_opt)
    dst = net.state_dict()                                   # name -> tensor (random start)

    # 2. The MaIR weights. weights_only=True: only tensors and plain containers may be unpickled.
    ck = torch.load(args.src, map_location="cpu", weights_only=True)
    src = ck["params"] if "params" in ck else ck
    src = {(k[7:] if k.startswith("module.") else k): v for k, v in src.items()}   # drop a multi-GPU "module." prefix

    same, copied_win, fresh_win, left_random, shape_bad = [], [], [], [], []
    for name, t in dst.items():
        if name in src and src[name].shape == t.shape:
            dst[name] = src[name].clone()                    # step 2: same name, same shape
            same.append(name)
        elif name in src:
            shape_bad.append((name, tuple(src[name].shape), tuple(t.shape)))
        elif any(f".self_attention.{w}" in name for w in WIN_SSM):
            # step 3: window SSM weight. Its stripe twin has the same name without "win_".
            twin = name.replace(".self_attention.win_", ".self_attention.")
            if args.window_init == "copy" and twin in src and src[twin].shape == t.shape:
                dst[name] = src[twin].clone()
                copied_win.append(name)
            else:
                fresh_win.append(name)
        else:
            left_random.append(name)
    unused = [k for k in src if k not in same and k.replace(".self_attention.", ".self_attention.win_") not in copied_win]

    n = lambda names: sum(dst[k].numel() for k in names)     # number of values in a list of weights
    total = n(dst.keys())
    print(f"target {type(net).__name__} ({net.window_cfg.get('block_layout')}): {len(dst)} tensors, {total:,} values")
    print(f"  same name in MaIR file:          {len(same):4d} tensors {n(same):>10,} values")
    print(f"  window SSM copied from stripe:   {len(copied_win):4d} tensors {n(copied_win):>10,} values")
    print(f"  window SSM fresh (random):       {len(fresh_win):4d} tensors {n(fresh_win):>10,} values")
    print(f"  other, left random:              {len(left_random):4d} tensors {n(left_random):>10,} values")
    print(f"  shape mismatch (left random):    {len(shape_bad):4d}")
    print(f"  MaIR weights not used:           {len(unused):4d} tensors {sum(src[k].numel() for k in unused):>10,} values")
    for name, lst in (("left random", left_random), ("shape mismatch", shape_bad), ("not used", unused)):
        for item in lst[:12]:
            print(f"    {name}: {item}")

    net.load_state_dict(dst, strict=True)                    # proves the names / shapes are exactly MaIRWin's
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save({"params": net.state_dict()}, args.out)       # same layout as BasicSR's own checkpoints
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
