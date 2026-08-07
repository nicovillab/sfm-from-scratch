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
import incremental
import evaluate
import viz
import bundle

DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "templeSparseRing")
# Milestones 0-3 only ever look at 1-3 image pairs, so TempleSparseRing (fast,
# 16 images) was fine for them. Milestone 4 needs the whole match graph to
# stay connected as cameras are added one at a time -- and TempleSparseRing's
# 16 views turned out to be a genuinely sparse, non-uniform sampling (see
# templeSR_ang.txt: gaps up to ~120 degrees between "adjacent" filenames)
# where several honestly-posed cameras only ever have 10-20 total
# correspondences against the rest of the reconstruction, well short of a
# trustworthy PnP inlier count. TempleRing (47 views, ~7-8 degree spacing)
# gives the incremental loop enough overlap to grow reliably, and the spec
# itself suggests moving to it once the two-view pipeline works.
RING_DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "templeRing")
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


def build_matches_and_kp(gray):
    kp, desc = features.detect_all(gray)
    matches = features.pairwise_matches(desc, ratio=0.7)
    ranked_pairs = [pair for pair, m in sorted(matches.items(), key=lambda kv: -len(kv[1]))]
    return kp, matches, ranked_pairs


def milestone4():
    names, gray, color, cams = io_utils.load_dataset(RING_DATA_DIR)
    os.makedirs(OUT_DIR, exist_ok=True)
    K = cams[names[0]]["K"]

    kp, matches, ranked_pairs = build_matches_and_kp(gray)

    recon, log = incremental.run_incremental(names, kp, matches, K, ranked_pairs)

    print(f"\nRegistered {len(recon.cameras)}/{len(names)} cameras, "
          f"{recon.n_points()} 3D points, "
          f"final mean reprojection error {recon.mean_reprojection_error():.3f}px")

    ref_name = names[log[0][0]]
    rot_errors = evaluate.rotation_errors_deg(recon, cams, names, ref_name)
    print("Per-camera rotation error vs ground truth:")
    for img_idx in sorted(rot_errors):
        print(f"  {names[img_idx]}: {rot_errors[img_idx]:.2f} deg")
    print(f"Mean rotation error: {np.mean(list(rot_errors.values())):.2f} deg")

    true_poses = evaluate.true_poses_in_ref_frame(cams, names, ref_name)
    est_centers = recon.camera_centers()
    true_centers = {i: true_poses[names[i]]["C"] for i in recon.cameras}
    scale = evaluate.fit_scale(list(est_centers.values()), list(true_centers.values()))
    print(f"Fitted scale (estimated world units per true world unit): {scale:.4f}")

    ring_path = os.path.join(OUT_DIR, "milestone4_camera_ring.png")
    viz.plot_camera_rings(est_centers, true_centers, scale, ring_path,
                           title=f"Camera centers: estimated vs ground truth ({len(recon.cameras)} cameras)")
    print(f"Saved camera ring plot to {ring_path}")

    err_path = os.path.join(OUT_DIR, "milestone4_reprojection_error.png")
    viz.plot_reprojection_log(log, names, err_path)
    print(f"Saved reprojection error curve to {err_path}")

    points_3d = np.array(recon.points_3d)
    ply_path = os.path.join(OUT_DIR, "milestone4_full_cloud.ply")
    triangulate.write_ply(ply_path, points_3d)
    print(f"Saved full point cloud to {ply_path} ({len(points_3d)} points)")


def milestone5():
    import time

    names, gray, color, cams = io_utils.load_dataset(RING_DATA_DIR)
    os.makedirs(OUT_DIR, exist_ok=True)
    K = cams[names[0]]["K"]

    kp, matches, ranked_pairs = build_matches_and_kp(gray)
    recon, log = incremental.run_incremental(names, kp, matches, K, ranked_pairs, verbose=False)
    ref_name = names[log[0][0]]

    err_pre = recon.mean_reprojection_error()
    print(f"Pre-BA: {len(recon.cameras)} cameras, {recon.n_points()} points, "
          f"mean reprojection error {err_pre:.4f}px")

    rot_pre = evaluate.rotation_errors_deg(recon, cams, names, ref_name)
    print(f"Pre-BA mean rotation error vs ground truth: {np.mean(list(rot_pre.values())):.2f} deg")

    t0 = time.time()
    cameras_ba, points_ba, err_before, err_after = bundle.run_bundle_adjustment(
        recon, log[0][0], max_nfev=60)
    print(f"Bundle adjustment took {time.time() - t0:.1f}s")

    recon.cameras = cameras_ba
    recon.points_3d = points_ba

    print(f"Post-BA mean reprojection error: {err_after:.4f}px "
          f"(least_squares-reported: before {err_before:.4f}px, after {err_after:.4f}px)")

    rot_post = evaluate.rotation_errors_deg(recon, cams, names, ref_name)
    print(f"Post-BA mean rotation error vs ground truth: {np.mean(list(rot_post.values())):.2f} deg")

    err_plot_path = os.path.join(OUT_DIR, "milestone5_error_before_after.png")
    viz.plot_error_before_after(err_before, err_after, err_plot_path)
    print(f"Saved before/after error plot to {err_plot_path}")

    true_poses = evaluate.true_poses_in_ref_frame(cams, names, ref_name)
    est_centers = recon.camera_centers()
    true_centers = {i: true_poses[names[i]]["C"] for i in recon.cameras}
    scale = evaluate.fit_scale(list(est_centers.values()), list(true_centers.values()))
    ring_path = os.path.join(OUT_DIR, "milestone5_camera_ring.png")
    viz.plot_camera_rings(est_centers, true_centers, scale, ring_path,
                           title=f"Camera centers after BA ({len(recon.cameras)} cameras)")
    print(f"Saved post-BA camera ring plot to {ring_path}")

    ply_path = os.path.join(OUT_DIR, "milestone5_full_cloud.ply")
    triangulate.write_ply(ply_path, np.asarray(recon.points_3d))
    print(f"Saved post-BA point cloud to {ply_path}")


def full_pipeline(verbose=False):
    """The complete pipeline: match, register incrementally, bundle-adjust.
    Returns everything milestone 6's outputs are built from."""
    names, gray, color, cams = io_utils.load_dataset(RING_DATA_DIR)
    K = cams[names[0]]["K"]

    kp, matches, ranked_pairs = build_matches_and_kp(gray)
    recon, log = incremental.run_incremental(names, kp, matches, K, ranked_pairs, verbose=verbose)
    ref_name = names[log[0][0]]

    err_pre = recon.mean_reprojection_error()
    rot_pre = evaluate.rotation_errors_deg(recon, cams, names, ref_name)

    cameras_ba, points_ba, err_before, err_after = bundle.run_bundle_adjustment(
        recon, log[0][0], max_nfev=60, verbose=verbose)
    recon.cameras = cameras_ba
    recon.points_3d = points_ba
    rot_post = evaluate.rotation_errors_deg(recon, cams, names, ref_name)

    stats = {
        "n_images": len(names), "n_registered": len(recon.cameras),
        "n_points": recon.n_points(),
        "err_pre_ba": err_pre, "err_post_ba": err_after,
        "rot_err_pre_ba": float(np.mean(list(rot_pre.values()))),
        "rot_err_post_ba": float(np.mean(list(rot_post.values()))),
    }
    return names, color, cams, recon, log, stats


def milestone6():
    os.makedirs(OUT_DIR, exist_ok=True)
    names, color, cams, recon, log, stats = full_pipeline()
    ref_name = names[log[0][0]]

    print("Final pipeline results:")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    colors = recon.sample_colors(color)
    points_3d = np.asarray(recon.points_3d)
    points_3d, colors = triangulate.remove_statistical_outliers(points_3d, colors)
    print(f"Kept {len(points_3d)}/{stats['n_points']} points after outlier removal")

    ply_path = os.path.join(OUT_DIR, "final_cloud.ply")
    triangulate.write_ply(ply_path, points_3d, colors)
    print(f"Saved final colored point cloud to {ply_path}")

    gif_path = os.path.join(OUT_DIR, "turntable.gif")
    viz.save_turntable_gif(points_3d, colors, gif_path)
    print(f"Saved turntable GIF to {gif_path}")

    true_poses = evaluate.true_poses_in_ref_frame(cams, names, ref_name)
    est_centers = recon.camera_centers()
    true_centers = {i: true_poses[names[i]]["C"] for i in recon.cameras}
    scale = evaluate.fit_scale(list(est_centers.values()), list(true_centers.values()))
    ring_path = os.path.join(OUT_DIR, "final_camera_ring.png")
    viz.plot_camera_rings(est_centers, true_centers, scale, ring_path,
                           title=f"Estimated vs ground truth camera centers ({stats['n_registered']} cameras)")
    print(f"Saved final camera ring plot to {ring_path}")

    err_plot_path = os.path.join(OUT_DIR, "final_error_before_after.png")
    viz.plot_error_before_after(stats["err_pre_ba"], stats["err_post_ba"], err_plot_path)
    print(f"Saved final before/after error plot to {err_plot_path}")

    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("milestone", choices=["0", "1", "2", "3", "4", "5", "6"],
                         help="which milestone check to run")
    args = parser.parse_args()

    if args.milestone == "0":
        milestone0()
    elif args.milestone == "1":
        milestone1()
    elif args.milestone == "2":
        milestone2()
    elif args.milestone == "3":
        milestone3()
    elif args.milestone == "4":
        milestone4()
    elif args.milestone == "5":
        milestone5()
    elif args.milestone == "6":
        milestone6()


if __name__ == "__main__":
    main()
