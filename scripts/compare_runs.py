"""Paired comparison of two evaluated models on the same images: is B really better than A?

Why paired: both models are scored on the same 900 test images. Some images are easy for every model (desert, ~39 dB)
and some are hard (church, ~26 dB). Subtracting image by image (B - A on the same image) removes that shared
difficulty, so the remaining spread is only "how differently do A and B do", which is much smaller. That gives a much
tighter uncertainty than comparing the two plain means.

Input: the <split>_per_image.csv files written by scripts/eval_aid.py (one row per image). No GPU, no model.

Run from the project root (any env with Python 3; only the standard library is used):
    python scripts/compare_runs.py --a results/eval_E0 --b results/eval_E1 --split test
    python scripts/compare_runs.py --a bicubic --b results/eval_E0 --split test     # sanity check: E0 vs bicubic

Prints the overall difference and a per-class table; writes <b>/compare_<A>_vs_<B>_<split>.json and _per_class.csv.

What the numbers mean (per metric, for d_i = B_i - A_i over n images):
- mean      : average of d_i, i.e. how much B beats A on average (dB for PSNR)
- SE        : standard error of that mean = std(d) / sqrt(n); how much the mean would move if we had drawn a
              different set of images of the same kind
- 95% CI    : mean +- 1.96 * SE (normal approximation; fine for n = 900, rough for n = 30 per class)
- B wins    : share of images where d_i > 0
This uncertainty covers only the choice of images. It does NOT cover training noise (another seed can move a model
by a few hundredths of a dB), so a difference under about 0.05 dB on one seed is not evidence even if its CI excludes 0.
"""
import argparse
import csv
import json
import math
import os

METRICS = ["psnr", "ssim"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--a", required=True, help="reference: an eval_aid.py output folder, or 'bicubic'")
    p.add_argument("--b", required=True, help="the model being tested: an eval_aid.py output folder")
    p.add_argument("--split", default="test", help="val or test")
    return p.parse_args()


def read_scores(folder, split, use_bicubic=False):
    """Return {image name: {"class": ..., "psnr": ..., "ssim": ...}} from <folder>/<split>_per_image.csv.

    use_bicubic=True reads the bicubic columns instead of the model columns (every eval CSV contains both).
    """
    path = os.path.join(folder, f"{split}_per_image.csv")
    col = "bicubic" if use_bicubic else "mair"          # eval_aid.py names the model columns psnr_mair / ssim_mair
    scores = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):                  # DictReader: each row becomes {column name: text value}
            scores[row["image"]] = {"class": row["class"],
                                    "psnr": float(row[f"psnr_{col}"]),
                                    "ssim": float(row[f"ssim_{col}"])}
    return scores


def stats(diffs):
    """Mean, SE, 95% CI and win share of a list of per-image differences (plain loops, no numpy)."""
    n = len(diffs)
    mean = sum(diffs) / n
    if n > 1:
        var = sum((d - mean) ** 2 for d in diffs) / (n - 1)   # sample variance (n - 1: unbiased)
    else:
        var = 0.0
    se = math.sqrt(var) / math.sqrt(n)
    wins = sum(1 for d in diffs if d > 0) / n
    return {"n": n, "mean": mean, "std": math.sqrt(var), "se": se,
            "ci95_low": mean - 1.96 * se, "ci95_high": mean + 1.96 * se, "b_wins": wins}


def main():
    args = parse_args()

    # 1. Load both sides. If A is "bicubic", take the bicubic columns from B's own CSV (same images by construction).
    if args.a == "bicubic":
        a_scores, a_name = read_scores(args.b, args.split, use_bicubic=True), "bicubic"
    else:
        a_scores, a_name = read_scores(args.a, args.split), os.path.basename(os.path.normpath(args.a))
    b_scores, b_name = read_scores(args.b, args.split), os.path.basename(os.path.normpath(args.b))

    # 2. Both must have scored exactly the same images, or the pairing is meaningless.
    if set(a_scores) != set(b_scores):
        only_a = len(set(a_scores) - set(b_scores))
        only_b = len(set(b_scores) - set(a_scores))
        raise SystemExit(f"image lists differ ({only_a} only in A, {only_b} only in B); evaluate both on the same split")
    names = sorted(a_scores)

    # 3. Per-image differences d_i = B_i - A_i, overall and grouped by AID class.
    overall = {m: [] for m in METRICS}
    by_class = {}
    for name in names:
        cls = a_scores[name]["class"]
        by_class.setdefault(cls, {m: [] for m in METRICS})   # setdefault: create the class entry the first time
        for m in METRICS:
            d = b_scores[name][m] - a_scores[name][m]
            overall[m].append(d)
            by_class[cls][m].append(d)

    result = {"a": args.a, "b": args.b, "split": args.split, "n_images": len(names),
              "a_mean": {m: sum(a_scores[x][m] for x in names) / len(names) for m in METRICS},
              "b_mean": {m: sum(b_scores[x][m] for x in names) / len(names) for m in METRICS},
              "diff": {m: stats(overall[m]) for m in METRICS}}

    # 4. Print the overall result.
    print(f"{b_name} vs {a_name} on {args.split} ({len(names)} images, paired by image)")
    for m in METRICS:
        s = result["diff"][m]
        unit = " dB" if m == "psnr" else ""
        print(f"  {m.upper():4s}: A {result['a_mean'][m]:.4f}  B {result['b_mean'][m]:.4f}  "
              f"B-A {s['mean']:+.4f}{unit}  SE {s['se']:.4f}  95% CI [{s['ci95_low']:+.4f}, {s['ci95_high']:+.4f}]  "
              f"B wins {100 * s['b_wins']:.1f}% of images")

    # 5. Per-class table, sorted from the class B helps most to the one it helps least (by PSNR).
    rows = []
    for cls in by_class:
        sp, ss = stats(by_class[cls]["psnr"]), stats(by_class[cls]["ssim"])
        rows.append({"class": cls, "n": sp["n"], "psnr_diff": sp["mean"], "psnr_se": sp["se"],
                     "ssim_diff": ss["mean"], "b_wins_psnr": sp["b_wins"]})
    rows.sort(key=lambda r: r["psnr_diff"], reverse=True)
    print(f"\n  {'class':20s} {'n':>3s}  {'dPSNR':>7s}  {'SE':>6s}  {'dSSIM':>7s}  B wins")
    for r in rows:
        print(f"  {r['class']:20s} {r['n']:3d}  {r['psnr_diff']:+7.3f}  {r['psnr_se']:6.3f}  "
              f"{r['ssim_diff']:+7.4f}  {100 * r['b_wins_psnr']:5.1f}%")
    print("\n  Note: CI covers image sampling only, not seed noise; < ~0.05 dB on one seed is not evidence.")

    # 6. Save next to B's results.
    stem = f"compare_{a_name}_vs_{b_name}_{args.split}"
    with open(os.path.join(args.b, stem + ".json"), "w") as fh:
        json.dump(result, fh, indent=2)
    with open(os.path.join(args.b, stem + "_per_class.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"  saved {os.path.join(args.b, stem)}.json / _per_class.csv")


if __name__ == "__main__":
    main()
