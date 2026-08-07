"""Essential matrix estimation and pose recovery between two views."""
import numpy as np
import cv2


def estimate_pose(pts1, pts2, K, threshold=1.0):
    """Recover relative pose (cam1 -> cam2) from matched pixel coordinates.

    Returns R, t (t is a unit-norm direction, scale is unrecoverable from two
    views alone), the essential matrix, and a boolean inlier mask aligned with
    pts1/pts2 (True where the point was used by both RANSAC and cheirality
    inside recoverPose).
    """
    E, mask_e = cv2.findEssentialMat(pts1, pts2, K, method=cv2.RANSAC,
                                      prob=0.999, threshold=threshold)
    inlier_ratio = mask_e.sum() / len(mask_e)

    _, R, t, mask_pose = cv2.recoverPose(E, pts1, pts2, K, mask=mask_e.copy())
    inlier_mask = mask_pose.ravel().astype(bool)

    return R, t.ravel(), E, inlier_mask, inlier_ratio


def relative_pose(R1, t1, R2, t2):
    """Ground-truth relative pose from world-to-camera (R1,t1), (R2,t2),
    expressed as the transform camera1 -> camera2."""
    R_rel = R2 @ R1.T
    t_rel = t2 - R_rel @ t1
    return R_rel, t_rel


def rotation_error_deg(R_est, R_true):
    """Angular difference (degrees) between two rotation matrices."""
    R_err = R_est.T @ R_true
    cos_angle = np.clip((np.trace(R_err) - 1) / 2, -1.0, 1.0)
    return np.degrees(np.arccos(cos_angle))


def translation_angle_error_deg(t_est, t_true):
    """Angular difference (degrees) between two translation directions."""
    t_est_n = t_est / np.linalg.norm(t_est)
    t_true_n = t_true / np.linalg.norm(t_true)
    cos_angle = np.clip(np.dot(t_est_n, t_true_n), -1.0, 1.0)
    return np.degrees(np.arccos(cos_angle))
