"""Turning 2D correspondences into 3D points, and checking whether we can trust them."""
import numpy as np
import cv2
from scipy.spatial import cKDTree


def triangulate_pair(pts1, pts2, K, R1, t1, R2, t2):
    """Triangulate matched pixel coordinates given the absolute pose of both
    cameras in a shared world frame. Returns an (N,3) array of 3D points."""
    P1 = K @ np.hstack([R1, t1.reshape(3, 1)])
    P2 = K @ np.hstack([R2, t2.reshape(3, 1)])

    pts1_h = pts1.T.astype(np.float64)
    pts2_h = pts2.T.astype(np.float64)

    points_4d = cv2.triangulatePoints(P1, P2, pts1_h, pts2_h)
    points_3d = (points_4d[:3] / points_4d[3]).T
    return points_3d


def triangulate_points(pts1, pts2, K, R, t):
    """Triangulate matched pixel coordinates given the pose of camera 2 relative
    to camera 1 (camera 1 is assumed to sit at the origin with identity
    rotation). Returns an (N,3) array of 3D points in camera 1's frame.
    """
    return triangulate_pair(pts1, pts2, K, np.eye(3), np.zeros(3), R, t)


def reprojection_error(points_3d, points_2d, K, R, t):
    """Per-point pixel distance between observed points_2d and points_3d
    projected through camera (K, R, t)."""
    rvec, _ = cv2.Rodrigues(R)
    projected, _ = cv2.projectPoints(points_3d, rvec, t, K, distCoeffs=None)
    projected = projected.reshape(-1, 2)
    return np.linalg.norm(projected - points_2d, axis=1)


def positive_depth(points_3d, R, t):
    """Boolean mask: True where a point has positive depth in camera (R, t)."""
    depth = (points_3d @ R.T + t)[:, 2]
    return depth > 0


def cheirality_check(points_3d, R, t):
    """Boolean mask: True where a point has positive depth in both the
    reference camera (identity pose) and camera (R, t)."""
    return positive_depth(points_3d, np.eye(3), np.zeros(3)) & positive_depth(points_3d, R, t)


def remove_statistical_outliers(points_3d, colors=None, k=8, std_ratio=2.0):
    """Drop points whose mean distance to their k nearest neighbors is far
    above the cloud's typical value (standard point-cloud hygiene, same idea
    as Open3D's statistical outlier removal). Complements, rather than
    replaces, the parallax filter applied during triangulation: that catches
    degenerate rays at the source, this catches whatever still slips through
    (e.g. a point with fine parallax from its own pair but that lands far
    from the rest of the surface due to a subtly wrong correspondence)."""
    tree = cKDTree(points_3d)
    dists, _ = tree.query(points_3d, k=k + 1)
    mean_dists = dists[:, 1:].mean(axis=1)
    threshold = mean_dists.mean() + std_ratio * mean_dists.std()
    keep = mean_dists < threshold
    return points_3d[keep], (colors[keep] if colors is not None else None)


def write_ply(path, points_3d, colors=None):
    """Write an ASCII PLY point cloud. colors, if given, is (N,3) uint8 RGB."""
    n = len(points_3d)
    with open(path, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {n}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        if colors is not None:
            f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for i in range(n):
            x, y, z = points_3d[i]
            if colors is not None:
                r, g, b = colors[i]
                f.write(f"{x} {y} {z} {int(r)} {int(g)} {int(b)}\n")
            else:
                f.write(f"{x} {y} {z}\n")
