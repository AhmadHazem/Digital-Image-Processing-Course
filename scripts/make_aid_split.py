"""Make the fixed AID train / val / test split for x4 super-resolution, in the folder layout MaIR reads.

What it does, in order:
  1. List the 30 AID class folders and the images inside each one (sorted, so the order never depends on the disk).
  2. Per class, shuffle the file names with a fixed seed and take 100 train, 2 val and 30 test images.
     30 classes x (100 / 2 / 30) = 3,000 train / 60 val / 900 test. Every class is equally represented,
     which we need later for per-class PSNR.
  3. For every chosen image: read the 600x600 HR image, save it as PNG (lossless), and make the
     150x150 LR image with MATLAB-style bicubic downsampling (with anti-aliasing), also saved as PNG.
  4. Save the file lists (one name per line) and a manifest.json with the seed and the exact operator.

Output layout (MaIR's PairedImageDataset pairs HR and LR files by identical file name):
  <out>/train/HR/airport_1.png        <out>/train/LR_bicubic/X4/airport_1.png
  <out>/val/HR/...                    <out>/val/LR_bicubic/X4/...
  <out>/test/HR/...                   <out>/test/LR_bicubic/X4/...
  <out>/splits/{train,val,test}.txt   <out>/splits/{train,val,test}_by_class.csv   <out>/manifest.json

Run from the project root (inside WSL, env eamamba):
  python scripts/make_aid_split.py --aid-root dataset/AID/data --out dataset/AID_SR
"""
import argparse
import csv
import json
import os
import random
import sys

import cv2          # OpenCV: reads and writes image files as numpy arrays (H x W x 3, BGR channel order, uint8)
import numpy as np

# MaIR ships BasicSR inside its repo. We import BasicSR's MATLAB-compatible bicubic resize from there,
# so the LR images are made with the same operator the SR community uses for DIV2K / Set5 LR images.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "2025-CVPR-MaIR"))
from basicsr.utils.matlab_functions import imresize  # noqa: E402  (import after the path is set)

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--aid-root", default="dataset/AID/data", help="folder with the 30 AID class folders")
    p.add_argument("--out", default="dataset/AID_SR", help="output folder")
    p.add_argument("--seed", type=int, default=0, help="seed of the per-class shuffle")
    p.add_argument("--n-train", type=int, default=100, help="train images per class (30 classes -> 3,000)")
    p.add_argument("--n-val", type=int, default=2, help="val images per class (30 classes -> 60)")
    p.add_argument("--n-test", type=int, default=30, help="test images per class (30 classes -> 900)")
    p.add_argument("--scale", type=int, default=4, help="downsampling factor")
    p.add_argument("--limit-per-class", type=int, default=0,
                   help="debug only: process just this many images per split and class (0 = all)")
    return p.parse_args()


def list_classes(aid_root):
    """Step 1: return {class_name: [sorted image file names]}."""
    classes = {}
    for name in sorted(os.listdir(aid_root)):           # os.listdir order is arbitrary, so sort it
        folder = os.path.join(aid_root, name)
        if not os.path.isdir(folder):
            continue
        files = []
        for f in sorted(os.listdir(folder)):
            if f.lower().endswith(IMAGE_EXTS):
                files.append(f)
        classes[name] = files
    return classes


def split_one_class(files, seed, class_index, n_train, n_val, n_test):
    """Step 2: shuffle one class with its own fixed seed and cut it into train / val / test.

    random.Random(s) makes a private random generator, so the result does not depend on any
    other code that uses the global `random`. Seed = seed * 1000 + class_index gives each class
    a different but fixed shuffle.
    """
    need = n_train + n_val + n_test
    if len(files) < need:
        raise ValueError(f"class has {len(files)} images, need {need}")
    order = list(files)
    rng = random.Random(seed * 1000 + class_index)
    rng.shuffle(order)                                   # shuffles the list in place
    train = sorted(order[:n_train])
    val = sorted(order[n_train:n_train + n_val])
    test = sorted(order[n_train + n_val:need])
    return train, val, test


def make_lr(img_hr_uint8, scale):
    """Step 3b: HR uint8 (H x W x 3) -> LR uint8 (H/scale x W/scale x 3), MATLAB-style bicubic.

    imresize expects floats in [0, 1]; it resizes rows and columns with the bicubic kernel and,
    because antialiasing=True, widens the kernel when shrinking (this blurs before sampling,
    which is what MATLAB's imresize does and what removes aliasing).
    The result is scaled back to [0, 255], rounded and clipped to valid pixel values.
    """
    img = img_hr_uint8.astype(np.float32) / 255.0
    lr = imresize(img, 1.0 / scale, antialiasing=True)
    lr = np.clip(np.round(lr * 255.0), 0, 255).astype(np.uint8)
    return lr


def main():
    args = parse_args()
    classes = list_classes(args.aid_root)
    print(f"found {len(classes)} classes, {sum(len(v) for v in classes.values())} images in {args.aid_root}")

    # Step 2: build the split for every class.
    splits = {"train": [], "val": [], "test": []}       # list of (class_name, file_name)
    for class_index, (cname, files) in enumerate(classes.items()):
        train, val, test = split_one_class(files, args.seed, class_index, args.n_train, args.n_val, args.n_test)
        for f in train:
            splits["train"].append((cname, f))
        for f in val:
            splits["val"].append((cname, f))
        for f in test:
            splits["test"].append((cname, f))

    # Safety checks: MaIR flattens each split into one folder, so stems must be unique,
    # and no image may appear in two splits.
    seen = {}
    for split_name, items in splits.items():
        for cname, f in items:
            stem = os.path.splitext(f)[0]
            if stem in seen:
                raise RuntimeError(f"{stem} appears twice ({seen[stem]} and {split_name})")
            seen[stem] = split_name

    # Step 3: write HR and LR PNGs.
    for split_name, items in splits.items():
        hr_dir = os.path.join(args.out, split_name, "HR")
        lr_dir = os.path.join(args.out, split_name, "LR_bicubic", f"X{args.scale}")
        os.makedirs(hr_dir, exist_ok=True)               # exist_ok: no error if the folder already exists
        os.makedirs(lr_dir, exist_ok=True)
        done_per_class = {}
        for i, (cname, f) in enumerate(items):
            if args.limit_per_class:
                done_per_class[cname] = done_per_class.get(cname, 0) + 1
                if done_per_class[cname] > args.limit_per_class:
                    continue
            stem = os.path.splitext(f)[0]
            # cv2.IMREAD_COLOR always returns 3 channels (BGR), even for a grayscale file.
            hr = cv2.imread(os.path.join(args.aid_root, cname, f), cv2.IMREAD_COLOR)
            if hr is None:
                raise RuntimeError(f"cannot read {cname}/{f}")
            h, w = hr.shape[:2]
            if h % args.scale or w % args.scale:
                raise RuntimeError(f"{f} is {h}x{w}, not divisible by {args.scale}")
            lr = make_lr(hr, args.scale)
            # PNG is lossless, so HR pixels are exactly the decoded JPEG pixels.
            cv2.imwrite(os.path.join(hr_dir, stem + ".png"), hr)
            cv2.imwrite(os.path.join(lr_dir, stem + ".png"), lr)
            if (i + 1) % 200 == 0:
                print(f"  {split_name}: {i + 1}/{len(items)}")
        print(f"{split_name}: {len(items)} images in split -> {hr_dir}")

    # Step 4: save the file lists and the manifest.
    split_dir = os.path.join(args.out, "splits")
    os.makedirs(split_dir, exist_ok=True)
    for split_name, items in splits.items():
        with open(os.path.join(split_dir, f"{split_name}.txt"), "w") as fh:
            for cname, f in items:
                fh.write(os.path.splitext(f)[0] + ".png\n")
        with open(os.path.join(split_dir, f"{split_name}_by_class.csv"), "w", newline="") as fh:
            writer = csv.writer(fh)                      # csv.writer handles quoting/commas for us
            writer.writerow(["class", "source_file", "png_name"])
            for cname, f in items:
                writer.writerow([cname, f, os.path.splitext(f)[0] + ".png"])
    manifest = {
        "dataset": "AID (Xia et al., TGRS 2017), Hugging Face copy, 10,000 images, 600x600, 30 classes",
        "aid_root": args.aid_root,
        "seed": args.seed,
        "per_class": {"train": args.n_train, "val": args.n_val, "test": args.n_test},
        "counts": {k: len(v) for k, v in splits.items()},
        "scale": args.scale,
        "hr": "original JPEG decoded with OpenCV, saved as PNG, no crop (600x600)",
        "degradation": "basicsr.utils.matlab_functions.imresize(img/255, 1/scale, antialiasing=True), "
                       "round, clip to [0,255], uint8, PNG",
        "limit_per_class": args.limit_per_class,
    }
    with open(os.path.join(args.out, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    print("counts:", manifest["counts"], "| manifest:", os.path.join(args.out, "manifest.json"))


if __name__ == "__main__":
    main()
