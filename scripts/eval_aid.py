"""Evaluate bicubic upsampling and a trained MaIR checkpoint on our AID split (PSNR / SSIM, Y channel, crop border 4).

Why: the bicubic score is the floor every SR model must beat; without it a PSNR like 30.3 dB cannot be judged.
The test split (900 images) gives the headline number; the val split (60) is re-scored as a sanity check, because it
must reproduce the PSNR that training logged for the same checkpoint.

Run from the project root (WSL, env smw):
    python scripts/eval_aid.py --ckpt experiments/MaIR_S_x4_AID_100ep_seed10_smw/models/net_g_best.pth \
        --opt configs/train_MaIR_S_x4_AID_100ep.yml --out results/eval_E0

Writes, for each split:  <out>/<split>_per_image.csv (one row per image), <out>/<split>_per_class.csv,
and <out>/summary.json (means for bicubic and MaIR).

Metrics and resizing come from MaIR's bundled BasicSR, so they are exactly what training validation uses:
- basicsr.utils.matlab_functions.imresize: MATLAB-style bicubic resize (the same function made our LR images)
- basicsr.metrics.psnr_ssim.calculate_psnr / calculate_ssim: convert BGR uint8 to the Y (brightness) channel,
  cut `crop_border` pixels from every side, then compute PSNR / SSIM
- basicsr.utils.img_util.tensor2img: model output tensor (1x3xHxW, RGB, float in [0,1]) -> HxWx3 BGR uint8, rounded
"""
import argparse
import csv
import json
import os
import sys
import time

import cv2          # OpenCV: cv2.imread reads an image file into a numpy array H x W x 3, BGR order, uint8
import numpy as np
import torch
import yaml         # reads the training yml to get the exact network settings

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "2025-CVPR-MaIR"))   # MaIR's bundled basicsr (not pip-installed)

from basicsr.archs.mair_arch import MaIR                                     # noqa: E402
from basicsr.metrics.psnr_ssim import calculate_psnr, calculate_ssim         # noqa: E402
from basicsr.utils.img_util import tensor2img                                # noqa: E402
from basicsr.utils.matlab_functions import imresize                          # noqa: E402

sys.path.append(PROJECT_ROOT)                                                # our own models in smw/
from smw.mairwin_arch import MaIRWin                                         # noqa: E402

NETWORKS = {"MaIR": MaIR, "MaIRWin": MaIRWin}                                # yml network_g.type -> class

SCALE = 4
CROP_BORDER = 4


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True, help="BasicSR checkpoint, e.g. .../models/net_g_best.pth")
    p.add_argument("--opt", required=True, help="training yml; only its network_g section is used")
    p.add_argument("--data", default="dataset/AID_SR")
    p.add_argument("--splits", default="val,test")
    p.add_argument("--out", default="results/eval")
    return p.parse_args()


def build_net(opt_path, ckpt_path):
    """Build the network named in the yml's network_g (MaIR or MaIRWin) and load the trained weights."""
    net_opt = yaml.safe_load(open(opt_path))["network_g"]
    net_type = net_opt.pop("type")                           # the class name, not a constructor argument
    net = NETWORKS[net_type](**net_opt)
    ckpt = torch.load(ckpt_path, map_location="cpu")         # BasicSR saves {"params": state_dict}
    net.load_state_dict(ckpt["params"] if "params" in ckpt else ckpt, strict=True)
    return net.cuda().eval()                                 # eval(): inference mode for layers like dropout


def bicubic_up(lr_bgr_uint8):
    """LR 150x150x3 uint8 -> 600x600x3 uint8 with the MATLAB-style bicubic kernel (the classic SR baseline)."""
    img = lr_bgr_uint8.astype(np.float32) / 255.0            # imresize works on floats in [0, 1]
    up = imresize(img, SCALE)                                # 150x150x3 -> 600x600x3
    return np.clip(np.round(up * 255.0), 0, 255).astype(np.uint8)


def mair_up(net, lr_bgr_uint8):
    """LR 150x150x3 uint8 -> 600x600x3 uint8 with MaIR.

    For a 150x150 input MaIR's own test() uses 1 piece and no padding (150 // 200 + 1 = 1), so one forward pass on the
    whole image is exactly what validation does.
    """
    rgb = lr_bgr_uint8[:, :, ::-1].astype(np.float32) / 255.0                # BGR -> RGB, [0, 1]; 150x150x3
    x = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)          # HxWxC -> CxHxW: 3x150x150
    x = x.unsqueeze(0).cuda()                                                 # add batch dim: 1x3x150x150
    with torch.no_grad():                                                     # no gradients needed for testing
        y = net(x)                                                            # 1x3x600x600
    return tensor2img([y.cpu()])                                              # -> 600x600x3 BGR uint8 (rounded)


def score(sr, hr):
    """PSNR (dB) and SSIM on the Y channel, 4-pixel border removed, as in training validation."""
    p = calculate_psnr(sr, hr, crop_border=CROP_BORDER, input_order="HWC", test_y_channel=True)
    s = calculate_ssim(sr, hr, crop_border=CROP_BORDER, input_order="HWC", test_y_channel=True)
    return p, s


def class_of(name):
    """'dense_residential_12.png' -> 'dense_residential' (AID file names are <class>_<number>)."""
    return name.rsplit("_", 1)[0]


def evaluate_split(net, data_root, split, out_dir):
    hr_dir = os.path.join(data_root, split, "HR")
    lr_dir = os.path.join(data_root, split, "LR_bicubic", f"X{SCALE}")
    names = sorted(os.listdir(hr_dir))
    rows = []
    t_model = 0.0
    for i, name in enumerate(names):
        hr = cv2.imread(os.path.join(hr_dir, name), cv2.IMREAD_COLOR)        # 600x600x3 BGR uint8
        lr = cv2.imread(os.path.join(lr_dir, name), cv2.IMREAD_COLOR)        # 150x150x3 BGR uint8
        bic = bicubic_up(lr)
        torch.cuda.synchronize(); t0 = time.time()                           # synchronize: wait for GPU to be idle
        sr = mair_up(net, lr)
        torch.cuda.synchronize(); t_model += time.time() - t0
        p_b, s_b = score(bic, hr)
        p_m, s_m = score(sr, hr)
        rows.append({"image": name, "class": class_of(name), "psnr_bicubic": p_b, "ssim_bicubic": s_b,
                     "psnr_mair": p_m, "ssim_mair": s_m, "psnr_gain": p_m - p_b})
        if (i + 1) % 100 == 0:
            print(f"  {split}: {i + 1}/{len(names)}", flush=True)

    # Per-image CSV.
    with open(os.path.join(out_dir, f"{split}_per_image.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)

    # Per-class means (plain loop: group rows by class, then average each column).
    groups = {}
    for r in rows:
        groups.setdefault(r["class"], []).append(r)
    cols = ["psnr_bicubic", "ssim_bicubic", "psnr_mair", "ssim_mair", "psnr_gain"]
    per_class = []
    for cls in sorted(groups):
        g = groups[cls]
        per_class.append({"class": cls, "n": len(g), **{c: sum(r[c] for r in g) / len(g) for c in cols}})
    with open(os.path.join(out_dir, f"{split}_per_class.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["class", "n"] + cols)
        w.writeheader()
        for r in per_class:
            w.writerow(r)

    means = {c: sum(r[c] for r in rows) / len(rows) for c in cols}
    means["n_images"] = len(rows)
    means["mair_ms_per_image"] = 1000 * t_model / len(rows)
    return means


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    net = build_net(args.opt, args.ckpt)
    print("params", sum(p.numel() for p in net.parameters()))
    # Keep splits scored in an earlier call (e.g. val) when this call scores only some splits (e.g. --splits test).
    summary_path = os.path.join(args.out, "summary.json")
    summary = json.load(open(summary_path)) if os.path.exists(summary_path) else {}
    if summary.get("ckpt") not in (None, args.ckpt):          # a different checkpoint: start a fresh summary
        summary = {}
    summary.update({"ckpt": args.ckpt, "opt": args.opt, "scale": SCALE, "crop_border": CROP_BORDER,
                    "metric": "Y channel (BasicSR calculate_psnr/ssim)", "torch": torch.__version__,
                    "gpu": torch.cuda.get_device_name(0)})
    for split in args.splits.split(","):
        m = evaluate_split(net, args.data, split, args.out)
        summary[split] = m
        print(f"{split} ({m['n_images']} images): bicubic {m['psnr_bicubic']:.4f} dB / {m['ssim_bicubic']:.4f} | "
              f"MaIR {m['psnr_mair']:.4f} dB / {m['ssim_mair']:.4f} | gain {m['psnr_gain']:+.4f} dB | "
              f"{m['mair_ms_per_image']:.1f} ms/img", flush=True)
    with open(summary_path, "w") as fh:
        json.dump(summary, fh, indent=2)


if __name__ == "__main__":
    main()
