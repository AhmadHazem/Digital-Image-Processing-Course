"""Router weights per land type on the LoveDA test tiles: does the router give different weights to different ground?

For a model trained with `fusion: router` (E2), every block mixes its two branches per 8x8 window,
y = w_s * y_S + w_w * y_W with w_s + w_w = 1 (smw/mairwin_arch.py). This script runs the model over the LoveDA tiles
(dataset/LoveDA_SR, made by scripts/make_loveda_split.py), reads w_s of every window in every block, and averages it per
LoveDA land-cover label (building, road, water, forest, ...) and per domain (urban, rural). A router that sends dense
structure (buildings, roads) and smooth ground (water, farmland) to different branches shows up as different w_s
per label. Nothing is trained here and no metric is computed.

Steps for one tile (LR 128x128, HR 512x512):
  1. Run the model; a wrapper around every block's forward_router keeps its pixel map of w_s      24 x (128 x 128)
     (each window's weight copied to its 64 pixels, on that block's own window grid, shift included).
  2. Land label per LR pixel: the HR mask label at the centre of its 4x4 HR block, mask[2::4, 2::4]   128 x 128
     (one LR pixel covers 4x4 HR pixels; the centre pixel is a simple, explainable choice).
  3. For every block and label: add up w_s over the LR pixels with that label and count them.
     Label 0 (no-data) is skipped.
Pixels are counted, not windows: a window that holds both a road and a building gives its one w_s to both.

Writes <out>/router_per_block_label.csv (block, label, pixels, mean w_s), <out>/router_per_block_domain.csv,
<out>/router_summary.json, and prints a table (mean over the 24 blocks of each block's mean w_s).

Run from the project root (WSL, env smw):
  python scripts/router_landcover.py \
      --ckpt experiments/MaIRWin_cobi_w8_roll_shared_router_S_x4_AID_100ep_seed10/models/net_g_best.pth \
      --opt configs/train_MaIRWinRouter_S_x4_AID_100ep.yml --out results/loveda/router_E2
"""
import argparse
import csv
import json
import os

import cv2          # OpenCV: cv2.imread reads an image file into a numpy array (H x W x 3 BGR, or H x W for masks)
import numpy as np
import torch

# eval_aid.py (same folder) builds MaIR / MaIRWin from the yml and loads the checkpoint; reuse it so both scripts
# build the network the same way.
from eval_aid import build_net

LABELS = ["no-data", "background", "building", "road", "water", "barren", "forest", "agriculture"]
SCALE = 4


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True, help="checkpoint of a model trained with network_g: fusion: router")
    p.add_argument("--opt", required=True, help="its training yml (only network_g is used)")
    p.add_argument("--data", default="dataset/LoveDA_SR")
    p.add_argument("--split", default="test")
    p.add_argument("--out", default="results/loveda/router")
    return p.parse_args()


def attach_recorders(net):
    """Step 1 helper: wrap forward_router of every router block so its output is kept in `store`.

    forward_router returns B x 2 x H x W (w_s, w_w for every pixel of the block's feature map). We keep channel 0
    (w_s) of the single image, as a numpy array H x W. Setting m.forward_router on the instance overrides the class
    method for that one module; WindowVMM.forward calls self.forward_router, so it now calls the wrapper.
    """
    store = {}
    names = []
    for m in net.modules():                                # every sub-module of the network
        if getattr(m, "fusion", None) == "router":
            original = m.forward_router

            def wrapped(x, _orig=original, _name=m.block_name):   # default args freeze the values per block
                r = _orig(x)
                store[_name] = r[0, 0].detach().float().cpu().numpy()
                return r

            m.forward_router = wrapped
            names.append(m.block_name)
    if not names:
        raise SystemExit("this model has no router (network_g: fusion is not 'router')")
    return store, names


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    net = build_net(args.opt, args.ckpt)
    store, blocks = attach_recorders(net)
    lr_dir = os.path.join(args.data, args.split, "LR_bicubic", f"X{SCALE}")
    mask_dir = os.path.join(args.data, args.split, "mask")
    names = sorted(os.listdir(lr_dir))

    # Running sums: [block][label] and [block][domain] -> (sum of w_s, number of pixels)
    sums = {b: [0.0] * len(LABELS) for b in blocks}
    counts = {b: [0] * len(LABELS) for b in blocks}
    dom_sums = {b: {} for b in blocks}
    dom_counts = {b: {} for b in blocks}
    for i, name in enumerate(names):
        domain = name.rsplit("_", 1)[0]                    # 'urban_3514-0.png' -> 'urban'
        lr = cv2.imread(os.path.join(lr_dir, name), cv2.IMREAD_COLOR)                  # 128x128x3 BGR uint8
        mask = cv2.imread(os.path.join(mask_dir, name), cv2.IMREAD_UNCHANGED)          # 512x512 labels 0..7
        rgb = lr[:, :, ::-1].astype(np.float32) / 255.0                                # BGR -> RGB, [0, 1]
        x = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).unsqueeze(0).cuda()   # 1x3x128x128
        with torch.no_grad():
            net(x)                                         # we only need the recorded router maps, not the output
        # Step 2: one label per LR pixel = the HR label at the centre of its 4x4 block (rows/cols 2, 6, 10, ...)
        lab = mask[SCALE // 2::SCALE, SCALE // 2::SCALE]                               # 128x128
        h, w = lab.shape
        # Step 3: accumulate per block and label (plain loop over the 8 labels; boolean mask selects the pixels)
        for b in blocks:
            ws = store[b][:h, :w]                          # crop in case the model padded the map at bottom/right
            for k in range(1, len(LABELS)):                # skip label 0 (no-data)
                sel = lab == k
                n = int(sel.sum())
                if n:
                    sums[b][k] += float(ws[sel].sum())
                    counts[b][k] += n
            valid = lab != 0
            dom_sums[b][domain] = dom_sums[b].get(domain, 0.0) + float(ws[valid].sum())
            dom_counts[b][domain] = dom_counts[b].get(domain, 0) + int(valid.sum())
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(names)} tiles", flush=True)

    # Per-block tables.
    with open(os.path.join(args.out, "router_per_block_label.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["block", "label", "pixels", "mean_ws"])
        for b in blocks:
            for k in range(1, len(LABELS)):
                if counts[b][k]:
                    wr.writerow([b, LABELS[k], counts[b][k], sums[b][k] / counts[b][k]])
    domains = sorted(dom_counts[blocks[0]])
    with open(os.path.join(args.out, "router_per_block_domain.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["block", "domain", "pixels", "mean_ws"])
        for b in blocks:
            for d in domains:
                wr.writerow([b, d, dom_counts[b][d], dom_sums[b][d] / dom_counts[b][d]])

    # Summary: for every label (and domain), the mean over blocks of the block's mean w_s, plus the lowest and
    # highest block, so one block with an extreme preference stays visible.
    summary = {"ckpt": args.ckpt, "tiles": len(names), "labels": {}, "domains": {}}
    print(f"\nw_s (stripe weight; window weight = 1 - w_s), {len(names)} LoveDA tiles, {len(blocks)} blocks")
    print(f"  {'group':<14}{'pixels':>10}{'mean w_s':>10}{'min block':>11}{'max block':>11}")
    for k in range(1, len(LABELS)):
        per_block = [sums[b][k] / counts[b][k] for b in blocks if counts[b][k]]
        if not per_block:
            continue
        px = counts[blocks[0]][k]                          # same pixels in every block
        s = {"pixels": px, "mean_ws": sum(per_block) / len(per_block), "min": min(per_block), "max": max(per_block)}
        summary["labels"][LABELS[k]] = s
        print(f"  {LABELS[k]:<14}{px:>10}{s['mean_ws']:>10.4f}{s['min']:>11.4f}{s['max']:>11.4f}")
    for d in domains:
        per_block = [dom_sums[b][d] / dom_counts[b][d] for b in blocks]
        s = {"pixels": dom_counts[blocks[0]][d], "mean_ws": sum(per_block) / len(per_block),
             "min": min(per_block), "max": max(per_block)}
        summary["domains"][d] = s
        print(f"  {d:<14}{s['pixels']:>10}{s['mean_ws']:>10.4f}{s['min']:>11.4f}{s['max']:>11.4f}")
    with open(os.path.join(args.out, "router_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"saved {args.out}/router_per_block_label.csv, router_per_block_domain.csv, router_summary.json")


if __name__ == "__main__":
    main()
