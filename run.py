"""Entry point. Run milestone checks individually, or the full pipeline."""
import argparse
import os
import sys

import numpy as np
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import io_utils
import features

DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "templeSparseRing")
OUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")


def milestone0():
    names, gray, color, cams = io_utils.load_dataset(DATA_DIR)
    print(f"Loaded {len(names)} images")
    print(f"Image shape: {gray[0].shape}")
    print(f"K[{names[0]}] =\n{cams[names[0]]['K']}")
    print(f"Filenames: {names}")

    os.makedirs(OUT_DIR, exist_ok=True)
    side_by_side = np.hstack([color[0], color[7]])
    out_path = os.path.join(OUT_DIR, "milestone0_side_by_side.png")
    cv2.imwrite(out_path, side_by_side)
    print(f"Saved side-by-side comparison to {out_path}")


def milestone1():
    import time
    names, gray, color, cams = io_utils.load_dataset(DATA_DIR)
    os.makedirs(OUT_DIR, exist_ok=True)

    kp, desc = features.detect_all(gray)
    print(f"SIFT keypoints per image: {[len(k) for k in kp]}")

    t0 = time.time()
    matches = features.pairwise_matches(desc, ratio=0.7)
    print(f"Exhaustive pairwise matching over {len(matches)} pairs took {time.time()-t0:.1f}s")

    ranked = sorted(matches.items(), key=lambda kv: -len(kv[1]))
    print("Top 10 pairs by good-match count:")
    for (i, j), m in ranked[:10]:
        print(f"  {names[i]} <-> {names[j]}: {len(m)} matches")

    print("Bottom 5 pairs by good-match count:")
    for (i, j), m in ranked[-5:]:
        print(f"  {names[i]} <-> {names[j]}: {len(m)} matches")

    for (i, j), m in ranked[:3]:
        out_path = os.path.join(OUT_DIR, f"milestone1_matches_{i:02d}_{j:02d}.png")
        features.draw_and_save_matches(color[i], kp[i], color[j], kp[j], m, out_path)
        print(f"Saved match visualization to {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("milestone", choices=["0", "1"], help="which milestone check to run")
    args = parser.parse_args()

    if args.milestone == "0":
        milestone0()
    elif args.milestone == "1":
        milestone1()


if __name__ == "__main__":
    main()
