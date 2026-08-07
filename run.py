"""Entry point. Run milestone checks individually, or the full pipeline."""
import argparse
import os
import sys

import numpy as np
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import io_utils
import features
import two_view
import triangulate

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


def milestone2():
    names, gray, color, cams = io_utils.load_dataset(DATA_DIR)
    kp, desc = features.detect_all(gray)

    # Skip the (1,11) near-duplicate-viewpoint pair found in milestone 1 --
    # huge match count but ~zero baseline, not representative of a normal pair.
    test_pairs = [(11, 12), (6, 7), (0, 1)]

    for i, j in test_pairs:
        matches = features.match_ratio_test(desc[i], desc[j], ratio=0.7)
        pts1, pts2 = features.matched_points(kp[i], kp[j], matches)

        K = cams[names[i]]["K"]
        R_est, t_est, E, inlier_mask, inlier_ratio = two_view.estimate_pose(pts1, pts2, K)

        R1, t1 = cams[names[i]]["R"], cams[names[i]]["t"]
        R2, t2 = cams[names[j]]["R"], cams[names[j]]["t"]
        R_true, t_true = two_view.relative_pose(R1, t1, R2, t2)

        rot_err = two_view.rotation_error_deg(R_est, R_true)
        t_err = two_view.translation_angle_error_deg(t_est, t_true)

        print(f"{names[i]} <-> {names[j]}: {len(matches)} matches, "
              f"inlier ratio {inlier_ratio:.2f}, "
              f"rotation error {rot_err:.2f} deg, translation direction error {t_err:.2f} deg")


def milestone3():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names, gray, color, cams = io_utils.load_dataset(DATA_DIR)
    kp, desc = features.detect_all(gray)
    os.makedirs(OUT_DIR, exist_ok=True)

    i, j = 11, 12  # templeSR0012 <-> templeSR0013, best pair from milestone 2
    matches = features.match_ratio_test(desc[i], desc[j], ratio=0.7)
    pts1, pts2 = features.matched_points(kp[i], kp[j], matches)

    K = cams[names[i]]["K"]
    R_est, t_est, E, inlier_mask, inlier_ratio = two_view.estimate_pose(pts1, pts2, K)
    pts1_in, pts2_in = pts1[inlier_mask], pts2[inlier_mask]
    print(f"{names[i]} <-> {names[j]}: {len(matches)} matches, {inlier_mask.sum()} pose inliers")

    points_3d = triangulate.triangulate_points(pts1_in, pts2_in, K, R_est, t_est)

    cheirality = triangulate.cheirality_check(points_3d, R_est, t_est)
    print(f"Cheirality: {cheirality.sum()}/{len(cheirality)} "
          f"({100 * cheirality.mean():.1f}%) points in front of both cameras")

    points_3d = points_3d[cheirality]
    pts1_in, pts2_in = pts1_in[cheirality], pts2_in[cheirality]

    err1 = triangulate.reprojection_error(points_3d, pts1_in, K, np.eye(3), np.zeros(3))
    err2 = triangulate.reprojection_error(points_3d, pts2_in, K, R_est, t_est)
    mean_err = np.mean(np.concatenate([err1, err2]))
    print(f"Mean reprojection error: {mean_err:.3f} px")

    colors = np.array([color[i][int(round(y)), int(round(x))][::-1]  # BGR -> RGB
                        for x, y in pts1_in])
    ply_path = os.path.join(OUT_DIR, "milestone3_two_view_cloud.ply")
    triangulate.write_ply(ply_path, points_3d, colors)
    print(f"Saved point cloud to {ply_path} ({len(points_3d)} points)")

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(points_3d[:, 0], points_3d[:, 1], points_3d[:, 2],
               c=colors / 255.0, s=6)
    ax.set_box_aspect(np.ptp(points_3d, axis=0))
    ax.view_init(elev=-70, azim=-90)
    ax.set_title(f"Two-view cloud ({names[i]} <-> {names[j]}), mean err {mean_err:.2f}px")
    fig_path = os.path.join(OUT_DIR, "milestone3_scatter.png")
    fig.savefig(fig_path, dpi=150)
    print(f"Saved scatter plot to {fig_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("milestone", choices=["0", "1", "2", "3"], help="which milestone check to run")
    args = parser.parse_args()

    if args.milestone == "0":
        milestone0()
    elif args.milestone == "1":
        milestone1()
    elif args.milestone == "2":
        milestone2()
    elif args.milestone == "3":
        milestone3()


if __name__ == "__main__":
    main()
