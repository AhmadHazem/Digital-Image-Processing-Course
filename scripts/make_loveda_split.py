"""Make the fixed LoveDA x4 TEST set: a cross-dataset test for models trained on AID (LoveDA is never trained on).

LoveDA (Wang et al., NeurIPS 2021 datasets track): 1024x1024 RGB satellite images (0.3 m/pixel, cities and countryside
in China), each with a land-cover mask. Labels in masks_png: 0 no-data, 1 background, 2 building, 3 road, 4 water,
5 barren, 6 forest, 7 agriculture. We use LoveDA **Val** (1,669 images = 677 urban + 992 rural) because LoveDA Test
has no public masks, and we need the masks for the router analysis (scripts/router_landcover.py).

What it does, in order:
  1. List the Val images of each domain (Urban, Rural), sorted, PNG files only. The folders also hold Windows
     "<name>.png:Zone.Identifier" side files (download tags, no image data); they are skipped.
  2. Cut every image into four 512x512 tiles (0 top-left, 1 top-right, 2 bottom-left, 3 bottom-right).
     Why tiles: the LR tile is 128x128, close to AID's 150x150 LR, so the window models fit the 6 GB GPU at test time.
  3. Drop tiles whose mask is more than --max-nodata (default 10%) no-data (label 0): those areas are black outside
     the satellite footprint, and a black area gives a very high (or infinite) PSNR that would distort the mean.
  4. Per domain, shuffle the kept tiles with a fixed seed and take --n-per-domain (default 400): 400 urban + 400 rural,
     balanced so urban and rural means are comparable.
  5. For every chosen tile: save the HR tile (PNG), the LR tile made with the SAME operator as AID
     (MATLAB-style bicubic x4 with anti-aliasing, scripts/make_aid_split.py: make_lr), and the mask tile.
  6. Save the tile list, a per-tile CSV (domain, source image, tile index, no-data share, pixels per label) and
     manifest.json (seed, counts, operator).

Output layout (same as dataset/AID_SR, so scripts/eval_aid.py works unchanged with --data dataset/LoveDA_SR --splits test):
  <out>/test/HR/urban_3514-0.png      <out>/test/LR_bicubic/X4/urban_3514-0.png      <out>/test/mask/urban_3514-0.png
  <out>/splits/test.txt   <out>/splits/test_tiles.csv   <out>/manifest.json
Tile names are <domain>_<source image>-<tile>.png, so eval_aid.py's class_of() (text before the last "_") gives the
domain: its per-class table becomes an urban / rural table.

Run from the project root (inside WSL, env smw):
  python scripts/make_loveda_split.py --loveda-root dataset/raw --out dataset/LoveDA_SR
"""
import argparse
import csv
import json
import os
import random

import cv2          # OpenCV: reads and writes image files as numpy arrays (H x W x 3, BGR channel order, uint8)
import numpy as np

# make_lr is the AID degradation (BasicSR's MATLAB-style bicubic). Importing it from make_aid_split.py (same folder,
# which Python puts on the import path when this script runs) guarantees the identical operator.
from make_aid_split import make_lr

DOMAINS = ("Urban", "Rural")
LABELS = ["no-data", "background", "building", "road", "water", "barren", "forest", "agriculture"]   # mask value -> name
TILE = 512


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--loveda-root", default="dataset/raw", help="folder with LoveDA's Train/Val/Test folders")
    p.add_argument("--split", default="Val", help="LoveDA split to draw from (Val: has masks; Test: no masks)")
    p.add_argument("--out", default="dataset/LoveDA_SR", help="output folder")
    p.add_argument("--seed", type=int, default=0, help="seed of the per-domain shuffle")
    p.add_argument("--n-per-domain", type=int, default=400, help="tiles per domain (urban, rural)")
    p.add_argument("--max-nodata", type=float, default=0.10, help="drop tiles with more no-data (label 0) than this")
    p.add_argument("--scale", type=int, default=4, help="downsampling factor")
    return p.parse_args()


def domain_dirs(root, split, domain):
    """LoveDA's own layout: <root>/<Split>/<Split>/<Domain>/images_png and .../masks_png."""
    base = os.path.join(root, split, split, domain)
    return os.path.join(base, "images_png"), os.path.join(base, "masks_png")


def list_images(img_dir):
    """Step 1: sorted PNG names (os.listdir order is arbitrary). endswith('.png') skips the ':Zone.Identifier' files."""
    names = []
    for f in sorted(os.listdir(img_dir)):
        if f.lower().endswith(".png"):
            names.append(f)
    return names


def tile_boxes(h, w):
    """Step 2: (row, col) of the top-left corner of the four 512x512 tiles, in the order 0 TL, 1 TR, 2 BL, 3 BR."""
    boxes = []
    for r in range(0, h, TILE):          # rows 0, 512
        for c in range(0, w, TILE):      # cols 0, 512
            boxes.append((r, c))
    return boxes


def label_counts(mask_tile):
    """Pixels per label 0..7 in one mask tile (plain loop over the 8 labels; (mask == k).sum() counts the True cells)."""
    counts = []
    for k in range(len(LABELS)):
        counts.append(int((mask_tile == k).sum()))
    return counts


def main():
    args = parse_args()
    out_hr = os.path.join(args.out, "test", "HR")
    out_lr = os.path.join(args.out, "test", "LR_bicubic", f"X{args.scale}")
    out_mask = os.path.join(args.out, "test", "mask")
    for d in (out_hr, out_lr, out_mask):
        os.makedirs(d, exist_ok=True)                      # exist_ok: no error if the folder already exists

    chosen = []                                            # rows for the CSV, one per chosen tile
    stats = {}
    for d_index, domain in enumerate(DOMAINS):
        img_dir, mask_dir = domain_dirs(args.loveda_root, args.split, domain)
        names = list_images(img_dir)

        # Steps 2-3: candidate tiles from the masks only (cheap: no RGB decoding yet).
        candidates = []                                    # (source name, tile index, no-data share, label counts)
        n_tiles = 0
        for name in names:
            # IMREAD_UNCHANGED keeps the mask as one channel of label values 0..7 (no colour conversion).
            mask = cv2.imread(os.path.join(mask_dir, name), cv2.IMREAD_UNCHANGED)
            if mask is None:
                raise RuntimeError(f"cannot read mask {domain}/{name}")
            if mask.ndim == 3:                             # some copies store the mask as 3 equal channels
                mask = mask[:, :, 0]
            for t, (r, c) in enumerate(tile_boxes(*mask.shape)):
                n_tiles += 1
                counts = label_counts(mask[r:r + TILE, c:c + TILE])
                nodata = counts[0] / (TILE * TILE)
                if nodata <= args.max_nodata:
                    candidates.append((name, t, nodata, counts))

        # Step 4: fixed shuffle per domain (own Random object, so nothing else changes the order), take the first n.
        rng = random.Random(args.seed * 1000 + d_index)
        rng.shuffle(candidates)
        if len(candidates) < args.n_per_domain:
            raise RuntimeError(f"{domain}: only {len(candidates)} usable tiles, need {args.n_per_domain}")
        picked = sorted(candidates[:args.n_per_domain])    # sorted: stable order in the files
        stats[domain.lower()] = {"images": len(names), "tiles": n_tiles, "usable_tiles": len(candidates),
                                 "chosen": len(picked)}
        print(f"{domain}: {len(names)} images -> {n_tiles} tiles, {len(candidates)} with <= "
              f"{100 * args.max_nodata:.0f}% no-data, {len(picked)} chosen")

        # Step 5: write HR, LR and mask tiles. Each source image is read once for all its chosen tiles.
        by_image = {}
        for name, t, nodata, counts in picked:
            by_image.setdefault(name, []).append((t, nodata, counts))   # setdefault: make the list the first time
        for i, (name, tiles) in enumerate(sorted(by_image.items())):
            img = cv2.imread(os.path.join(img_dir, name), cv2.IMREAD_COLOR)            # 1024x1024x3 BGR uint8
            mask = cv2.imread(os.path.join(mask_dir, name), cv2.IMREAD_UNCHANGED)
            if mask.ndim == 3:
                mask = mask[:, :, 0]
            if img is None or img.shape[:2] != mask.shape:
                raise RuntimeError(f"{domain}/{name}: image unreadable or size differs from its mask")
            boxes = tile_boxes(*img.shape[:2])
            for t, nodata, counts in tiles:
                r, c = boxes[t]
                hr = np.ascontiguousarray(img[r:r + TILE, c:c + TILE])           # 512x512x3
                lr = make_lr(hr, args.scale)                                       # 128x128x3, same operator as AID
                tile_name = f"{domain.lower()}_{os.path.splitext(name)[0]}-{t}.png"
                # PNG is lossless, so the HR tile keeps LoveDA's exact pixels.
                cv2.imwrite(os.path.join(out_hr, tile_name), hr)
                cv2.imwrite(os.path.join(out_lr, tile_name), lr)
                cv2.imwrite(os.path.join(out_mask, tile_name), mask[r:r + TILE, c:c + TILE])
                chosen.append([tile_name, domain.lower(), name, t, round(nodata, 4)] + counts)
            if (i + 1) % 100 == 0:
                print(f"  {domain}: {i + 1}/{len(by_image)} source images written")

    # Step 6: file list, per-tile CSV and manifest.
    split_dir = os.path.join(args.out, "splits")
    os.makedirs(split_dir, exist_ok=True)
    chosen.sort()
    with open(os.path.join(split_dir, "test.txt"), "w") as fh:
        for row in chosen:
            fh.write(row[0] + "\n")
    with open(os.path.join(split_dir, "test_tiles.csv"), "w", newline="") as fh:
        writer = csv.writer(fh)                            # csv.writer handles quoting/commas for us
        writer.writerow(["png_name", "domain", "source_file", "tile", "nodata_share"] + [f"px_{n}" for n in LABELS])
        for row in chosen:
            writer.writerow(row)
    totals = [0] * len(LABELS)                             # pixels per label over all chosen tiles
    for row in chosen:
        for k in range(len(LABELS)):
            totals[k] += row[5 + k]
    manifest = {
        "dataset": f"LoveDA (Wang et al., NeurIPS 2021), {args.split} split, 1024x1024 RGB + land-cover masks",
        "role": "cross-dataset TEST only; models are trained on AID and never on LoveDA",
        "loveda_root": args.loveda_root,
        "seed": args.seed,
        "tiles": f"four non-overlapping {TILE}x{TILE} tiles per image (0 TL, 1 TR, 2 BL, 3 BR)",
        "max_nodata": args.max_nodata,
        "n_per_domain": args.n_per_domain,
        "counts": stats,
        "scale": args.scale,
        "degradation": "same as AID: basicsr.utils.matlab_functions.imresize(img/255, 1/scale, antialiasing=True), "
                       "round, clip to [0,255], uint8, PNG",
        "labels": {k: n for k, n in enumerate(LABELS)},
        "label_share": {n: round(totals[k] / max(sum(totals), 1), 4) for k, n in enumerate(LABELS)},
    }
    with open(os.path.join(args.out, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"{len(chosen)} tiles -> {args.out}/test | label share: {manifest['label_share']}")


if __name__ == "__main__":
    main()
