"""Bundle adjustment: jointly refine every camera and every point to minimize
total reprojection error.

Parameters are camera rotations (Rodrigues vectors) and translations, plus
every 3D point, all flattened into one vector for scipy.optimize.least_squares.
The residual function returns per-observation (x, y) reprojection error, and
is fully vectorized over all observations at once -- a Python loop per
observation would be too slow, since least_squares calls the residual
function repeatedly (once per finite-difference Jacobian group, plus once per
iteration).

The Jacobian sparsity matters as much as the residual function: each
observation's residual only depends on its own camera's 6 parameters and its
own point's 3, out of parameters for every camera and every point combined.
Without telling least_squares that, it computes a dense Jacobian and hangs.

Camera 0 (the seed of the initial pair) is fixed at R=I, t=0 -- it is not part
of the parameter vector at all -- otherwise the whole solution can drift
freely, since reprojection error is invariant to a rigid transform of the
entire scene.
"""
import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix


def rvecs_to_R(rvecs):
    """Vectorized Rodrigues formula: (N,3) axis-angle vectors -> (N,3,3) rotations."""
    theta = np.linalg.norm(rvecs, axis=1)
    small = theta < 1e-12
    theta_safe = np.where(small, 1.0, theta)
    k = rvecs / theta_safe[:, None]
    kx, ky, kz = k[:, 0], k[:, 1], k[:, 2]
    zeros = np.zeros_like(kx)
    K = np.stack([
        np.stack([zeros, -kz, ky], axis=1),
        np.stack([kz, zeros, -kx], axis=1),
        np.stack([-ky, kx, zeros], axis=1),
    ], axis=1)
    I = np.eye(3)[None, :, :]
    sin_t = np.sin(theta)[:, None, None]
    cos_t = np.cos(theta)[:, None, None]
    R = I + sin_t * K + (1 - cos_t) * np.einsum('nij,njk->nik', K, K)
    R[small] = np.eye(3)
    return R


def build_observations(recon, camera_order):
    """Flatten every (camera, point) track into parallel arrays: which
    position in camera_order observed which point index, and where in pixels."""
    cam_pos = {img_idx: pos for pos, img_idx in enumerate(camera_order)}
    obs_cam, obs_point, obs_px = [], [], []
    for point_id, obs in enumerate(recon.point_obs):
        for img_idx, feat_idx in obs:
            obs_cam.append(cam_pos[img_idx])
            obs_point.append(point_id)
            obs_px.append(recon.kp[img_idx][feat_idx].pt)
    return np.array(obs_cam), np.array(obs_point), np.float32(obs_px)


def pack_initial(recon, camera_order):
    cam_params = []
    for img_idx in camera_order[1:]:
        R, t = recon.cameras[img_idx]["R"], recon.cameras[img_idx]["t"]
        rvec = cv2.Rodrigues(R)[0].ravel()
        cam_params.append(np.concatenate([rvec, t]))
    cam_params = np.concatenate(cam_params) if cam_params else np.zeros(0)
    points = np.asarray(recon.points_3d, dtype=np.float64).ravel()
    return np.concatenate([cam_params, points])


def residuals(x, n_cams, n_points, K, obs_cam, obs_point, obs_px):
    cam_param_count = (n_cams - 1) * 6
    cam_params = x[:cam_param_count].reshape(n_cams - 1, 6)
    points = x[cam_param_count:].reshape(n_points, 3)

    R_free = rvecs_to_R(cam_params[:, :3])
    t_free = cam_params[:, 3:]
    R_all = np.concatenate([np.eye(3)[None], R_free], axis=0)
    t_all = np.concatenate([np.zeros((1, 3)), t_free], axis=0)

    X_cam = np.einsum('nij,nj->ni', R_all[obs_cam], points[obs_point]) + t_all[obs_cam]

    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    u = fx * X_cam[:, 0] / X_cam[:, 2] + cx
    v = fy * X_cam[:, 1] / X_cam[:, 2] + cy

    res = np.empty(2 * len(obs_cam))
    res[0::2] = u - obs_px[:, 0]
    res[1::2] = v - obs_px[:, 1]
    return res


def build_sparsity(n_cams, n_points, obs_cam, obs_point):
    cam_param_count = (n_cams - 1) * 6
    n_obs = len(obs_cam)
    J = lil_matrix((2 * n_obs, cam_param_count + n_points * 3), dtype=np.int8)

    rows = np.arange(n_obs)
    for c in range(6):
        has_cam = obs_cam > 0
        cols = (obs_cam[has_cam] - 1) * 6 + c
        J[2 * rows[has_cam], cols] = 1
        J[2 * rows[has_cam] + 1, cols] = 1
    for c in range(3):
        cols = cam_param_count + obs_point * 3 + c
        J[2 * rows, cols] = 1
        J[2 * rows + 1, cols] = 1
    return J


def unpack(x, n_cams, n_points, camera_order):
    cam_param_count = (n_cams - 1) * 6
    cam_params = x[:cam_param_count].reshape(n_cams - 1, 6)
    points = x[cam_param_count:].reshape(n_points, 3)

    cameras = {camera_order[0]: {"R": np.eye(3), "t": np.zeros(3)}}
    for pos, img_idx in enumerate(camera_order[1:], start=1):
        rvec, t = cam_params[pos - 1, :3], cam_params[pos - 1, 3:]
        cameras[img_idx] = {"R": cv2.Rodrigues(rvec)[0], "t": t}
    return cameras, points


def mean_pixel_error(residual_vec):
    return float(np.mean(np.linalg.norm(residual_vec.reshape(-1, 2), axis=1)))


def run_bundle_adjustment(recon, ref_cam_idx, max_nfev=60, verbose=True):
    """ref_cam_idx must be the camera fixed at R=I, t=0 -- the first camera of
    the initial pair (incremental.run_incremental's log[0][0]), which defines
    the whole reconstruction's world frame. It is NOT necessarily the
    numerically-smallest registered image index, so it has to be passed in
    explicitly rather than inferred by sorting."""
    camera_order = [ref_cam_idx] + sorted(k for k in recon.cameras if k != ref_cam_idx)
    n_cams = len(camera_order)
    n_points = recon.n_points()

    obs_cam, obs_point, obs_px = build_observations(recon, camera_order)
    x0 = pack_initial(recon, camera_order)
    sparsity = build_sparsity(n_cams, n_points, obs_cam, obs_point)
    args = (n_cams, n_points, recon.K, obs_cam, obs_point, obs_px)

    err_before = mean_pixel_error(residuals(x0, *args))

    # The spec suggests loss='huber'. Empirically, on this problem huber's
    # kink (discontinuous second derivative at the threshold) makes trf's
    # sparse trust-region solver stop after ~3 evaluations via a premature
    # xtol trigger, with the step size collapsing to ~0 while first-order
    # optimality is still large (~1e4) -- true even after pruning every
    # observation with >10px starting error, so it isn't an outlier-scale
    # artifact. soft_l1 is the same family of robust loss (down-weights large
    # residuals smoothly instead of least-squares' quadratic blow-up) but is
    # smooth everywhere, and converges normally on this problem.
    result = least_squares(
        residuals, x0, jac_sparsity=sparsity, method="trf", loss="soft_l1",
        args=args, max_nfev=max_nfev, verbose=2 if verbose else 0,
    )

    err_after = mean_pixel_error(residuals(result.x, *args))
    cameras, points = unpack(result.x, n_cams, n_points, camera_order)
    return cameras, points, err_before, err_after
