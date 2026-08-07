"""Entry point. Run milestone checks individually, or the full pipeline."""
import argparse
import os
import sys

import numpy as np
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import io_utils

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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("milestone", choices=["0"], help="which milestone check to run")
    args = parser.parse_args()

    if args.milestone == "0":
        milestone0()


if __name__ == "__main__":
    main()
