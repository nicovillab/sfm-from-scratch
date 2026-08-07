"""Comparing an estimated reconstruction against the dataset's ground-truth poses.

Our reconstruction's world frame is defined by the first camera of the initial
pair (R=I, t=0 there), which is an arbitrary similarity transform (rotation,
translation, and -- because monocular two-view triangulation can't recover
absolute scale -- an unknown scale factor) away from the dataset's world
frame. To compare cameras we express ground truth in our reference camera's
frame, and fit that one free scale factor; no additional rotation search is
needed because our world frame IS the reference camera's true frame by
construction.
"""
import numpy as np

import two_view


def true_poses_in_ref_frame(cams, names, ref_name):
    """Ground-truth camera rotations and centers, expressed in the frame of
    ref_name (so ref_name itself maps to R=I, C=0, matching our reconstruction's
    world frame). Returns dict name -> {"R": 3x3, "C": (3,)}."""
    R_ref, t_ref = cams[ref_name]["R"], cams[ref_name]["t"]
    out = {}
    for name in names:
        Rk, tk = cams[name]["R"], cams[name]["t"]
        R_rel = Rk @ R_ref.T
        C_world = -Rk.T @ tk
        C_ref = R_ref @ C_world + t_ref
        out[name] = {"R": R_rel, "C": C_ref}
    return out


def fit_scale(est_centers, true_centers_ref):
    """Least-squares scale s minimizing sum |est - s * true|^2."""
    est = np.array(est_centers)
    true = np.array(true_centers_ref)
    denom = np.sum(true * true)
    if denom < 1e-12:
        return 1.0
    return float(np.sum(est * true) / denom)


def rotation_errors_deg(recon, cams, names, ref_name):
    """Per-camera rotation error (degrees) between recon.cameras and ground
    truth, keyed by image index."""
    true_poses = true_poses_in_ref_frame(cams, names, ref_name)
    errors = {}
    for img_idx, cam in recon.cameras.items():
        true_R = true_poses[names[img_idx]]["R"]
        errors[img_idx] = two_view.rotation_error_deg(cam["R"], true_R)
    return errors
