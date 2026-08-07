"""Plotting: camera rings, error curves, point cloud scatter."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_camera_rings(est_centers, true_centers, scale, out_path, title=""):
    """est_centers, true_centers: dict img_idx -> (3,) array. true_centers is
    in the estimate's reference frame already; `scale` maps true -> estimated
    scale for overlay."""
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection="3d")

    idxs = sorted(est_centers)
    est = np.array([est_centers[i] for i in idxs])
    true = np.array([true_centers[i] for i in idxs]) * scale

    ax.scatter(est[:, 0], est[:, 1], est[:, 2], c="tab:blue", label="estimated", s=40)
    ax.scatter(true[:, 0], true[:, 1], true[:, 2], c="tab:orange", label="ground truth",
               marker="^", s=40)
    for e, t in zip(est, true):
        ax.plot([e[0], t[0]], [e[1], t[1]], [e[2], t[2]], c="gray", alpha=0.4, linewidth=0.7)

    all_pts = np.vstack([est, true])
    ax.set_box_aspect(np.ptp(all_pts, axis=0) + 1e-6)
    ax.set_title(title)
    ax.legend()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_reprojection_log(log, names, out_path, title="Mean reprojection error as cameras are added"):
    fig, ax = plt.subplots(figsize=(9, 5))
    xs = list(range(len(log)))
    ys = [err for _, _, err in log]
    labels = [names[idx] for idx, _, _ in log]
    ax.plot(xs, ys, marker="o")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_ylabel("mean reprojection error (px)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_point_cloud(points_3d, colors, out_path, title="", elev=-70, azim=-90):
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection="3d")
    c = colors / 255.0 if colors is not None else None
    ax.scatter(points_3d[:, 0], points_3d[:, 1], points_3d[:, 2], c=c, s=2)
    ax.set_box_aspect(np.ptp(points_3d, axis=0) + 1e-6)
    ax.view_init(elev=elev, azim=azim)
    ax.set_title(title)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_error_before_after(err_before, err_after, out_path,
                             title="Reprojection error: before vs after bundle adjustment"):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.bar(["pre-BA", "post-BA"], [err_before, err_after], color=["tab:orange", "tab:blue"])
    for i, v in enumerate([err_before, err_after]):
        ax.text(i, v, f"{v:.3f}px", ha="center", va="bottom")
    ax.set_ylabel("mean reprojection error (px)")
    ax.set_title(title)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
