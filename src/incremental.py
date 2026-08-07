"""Growing a reconstruction from an initial pair to every registered camera.

The world frame is defined by the first camera of the initial pair: it sits
at R=I, t=0, and every other camera's pose is estimated relative to that.

A track answers "which 3D point does this feature in this image correspond
to." It is a dict keyed by (image_index, feature_index) mapping to an index
into the running list of 3D points -- deliberately just a dict, no custom
class, because every operation on it (look up a point, add a point, check if
a feature is already triangulated) is a single dict operation.
"""
import numpy as np
import cv2

import two_view
import triangulate as tri

MIN_PNP_INLIERS = 30
MIN_PNP_CORRESPONDENCES = 6
MIN_TRIANGULATION_PARALLAX_DEG = 0.5


def parallax_angles_general(points_3d, R1, t1, R2, t2):
    """Angle (degrees) between the two viewing rays to each point, for two
    cameras at arbitrary poses. Small-baseline triangulation is degenerate:
    near-parallel rays can both still land within a few pixels of the
    observed points (passing a reprojection-error check easily) while the 3D
    position along the rays is barely constrained, producing wild outliers
    hundreds of units from everything else. Filtering on parallax catches
    this directly, where a pixel-error threshold alone cannot."""
    C1 = -R1.T @ t1
    C2 = -R2.T @ t2
    v1 = points_3d - C1
    v2 = points_3d - C2
    v1n = v1 / np.linalg.norm(v1, axis=1, keepdims=True)
    v2n = v2 / np.linalg.norm(v2, axis=1, keepdims=True)
    cos_ang = np.clip(np.sum(v1n * v2n, axis=1), -1.0, 1.0)
    return np.degrees(np.arccos(cos_ang))


def parallax_angles(points_3d, R2, t2):
    """Special case of parallax_angles_general with camera 1 at the origin."""
    return parallax_angles_general(points_3d, np.eye(3), np.zeros(3), R2, t2)


def match_graph_degree(desc_matches, n_images, min_matches=30):
    """Number of other images each image has a usable number of matches with.
    A pair that triangulates beautifully but sits in a poorly-connected
    corner of this graph is a bad place to start growing from -- registration
    can only walk to images with direct correspondences to what's already
    reconstructed, so an isolated seed stalls the incremental loop early."""
    degree = {i: 0 for i in range(n_images)}
    for (i, j), m in desc_matches.items():
        if len(m) >= min_matches:
            degree[i] += 1
            degree[j] += 1
    return degree


def select_initial_pair(candidate_pairs, kp, desc_matches, K, n_images,
                         min_parallax_deg=2.0, top_k=15, min_degree=3):
    """Try candidate (i, j) pairs and return the first one that gives a
    well-conditioned two-view reconstruction: a good RANSAC inlier ratio and
    enough parallax to triangulate reliably (guards against the
    near-duplicate-viewpoint trap found in milestone 1), AND whose images are
    themselves well connected to the rest of the match graph (guards against
    seeding the reconstruction in an isolated corner it can't grow out of).
    Falls back to ignoring the degree requirement if nothing satisfies it.
    """
    degree = match_graph_degree(desc_matches, n_images)
    well_connected = [(i, j) for i, j in candidate_pairs
                       if degree[i] >= min_degree and degree[j] >= min_degree]
    ordered = well_connected + [p for p in candidate_pairs if p not in set(well_connected)]

    for i, j in ordered[:top_k]:
        matches = desc_matches[(i, j)]
        if len(matches) < 50:
            continue
        pts1, pts2 = _matched_points(kp[i], kp[j], matches)
        R, t, E, inlier_mask, inlier_ratio = two_view.estimate_pose(pts1, pts2, K)
        if inlier_ratio < 0.6 or inlier_mask.sum() < 50:
            continue

        points_3d = tri.triangulate_points(pts1[inlier_mask], pts2[inlier_mask], K, R, t)
        cheirality = tri.cheirality_check(points_3d, R, t)
        if cheirality.mean() < 0.9:
            continue

        angles = parallax_angles(points_3d[cheirality], R, t)
        if np.median(angles) < min_parallax_deg:
            continue

        return i, j, R, t, matches, inlier_mask, cheirality
    raise RuntimeError("No candidate pair produced a well-conditioned initialization")


def _matched_points(kp1, kp2, matches):
    pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])
    return pts1, pts2


def _pair_matches(all_matches, a, b):
    """Look up matches for (a, b) regardless of storage order, returning them
    as (matches, feat_idx_of_a, feat_idx_of_b) with consistent a/b roles."""
    if a < b:
        matches = all_matches[(a, b)]
        return [(m.queryIdx, m.trainIdx) for m in matches]
    else:
        matches = all_matches[(b, a)]
        return [(m.trainIdx, m.queryIdx) for m in matches]


class Reconstruction:
    def __init__(self, names, kp, K):
        self.names = names
        self.kp = kp
        self.K = K
        self.cameras = {}       # img_idx -> {"R":.., "t":..}
        self.points_3d = []     # list of (3,) arrays
        self.tracks = {}        # (img_idx, feat_idx) -> point_id
        self.point_obs = []     # list of [(img_idx, feat_idx), ...] per point_id

    def n_points(self):
        return len(self.points_3d)

    def _add_point(self, xyz):
        point_id = len(self.points_3d)
        self.points_3d.append(xyz)
        self.point_obs.append([])
        return point_id

    def _link(self, img_idx, feat_idx, point_id):
        self.tracks[(img_idx, feat_idx)] = point_id
        self.point_obs[point_id].append((img_idx, feat_idx))

    def initialize(self, i, j, R, t, matches, inlier_mask, cheirality):
        self.cameras[i] = {"R": np.eye(3), "t": np.zeros(3)}
        self.cameras[j] = {"R": R, "t": t}

        pairs = [(m.queryIdx, m.trainIdx) for m in matches]
        inlier_pairs = [p for p, keep in zip(pairs, inlier_mask) if keep]
        pts1 = np.float32([self.kp[i][fi].pt for fi, fj in inlier_pairs])
        pts2 = np.float32([self.kp[j][fj].pt for fi, fj in inlier_pairs])
        points_3d = tri.triangulate_points(pts1, pts2, self.K, R, t)

        for (fi, fj), xyz, keep in zip(inlier_pairs, points_3d, cheirality):
            if not keep:
                continue
            point_id = self._add_point(xyz)
            self._link(i, fi, point_id)
            self._link(j, fj, point_id)

    def correspondences_for(self, all_matches, k):
        """2D-3D correspondences available for unregistered image k against
        every currently registered image."""
        object_points, image_points, seen = [], [], set()
        for r in self.cameras:
            for fr, fk in _pair_matches(all_matches, r, k):
                point_id = self.tracks.get((r, fr))
                if point_id is None or fk in seen:
                    continue
                seen.add(fk)
                object_points.append(self.points_3d[point_id])
                image_points.append(self.kp[k][fk].pt)
        return np.float32(object_points), np.float32(image_points)

    def register(self, k, object_points, image_points):
        """Attempt to place camera k with solvePnPRansac. Returns True if it
        met the minimum-inlier bar and was added; False (and no state change)
        otherwise."""
        if len(object_points) < MIN_PNP_CORRESPONDENCES:
            return False

        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            object_points, image_points, self.K, distCoeffs=None,
            reprojectionError=4.0, confidence=0.999, iterationsCount=500,
        )
        if not ok or inliers is None or len(inliers) < MIN_PNP_INLIERS:
            return False

        R, _ = cv2.Rodrigues(rvec)
        self.cameras[k] = {"R": R, "t": tvec.ravel()}
        return True

    def triangulate_new_points(self, all_matches, k):
        """After registering k, add new 3D points for matches between k and
        each other registered camera where neither feature is tracked yet."""
        Rk, tk = self.cameras[k]["R"], self.cameras[k]["t"]
        used_k_feats = set()
        n_new = 0

        for r in list(self.cameras):
            if r == k:
                continue
            Rr, tr = self.cameras[r]["R"], self.cameras[r]["t"]

            fresh = []
            for fr, fk in _pair_matches(all_matches, r, k):
                if fk in used_k_feats:
                    continue
                if (r, fr) in self.tracks or (k, fk) in self.tracks:
                    continue
                fresh.append((fr, fk))
            if not fresh:
                continue

            pts_r = np.float32([self.kp[r][fr].pt for fr, fk in fresh])
            pts_k = np.float32([self.kp[k][fk].pt for fr, fk in fresh])
            points_3d = tri.triangulate_pair(pts_r, pts_k, self.K, Rr, tr, Rk, tk)
            good = tri.positive_depth(points_3d, Rr, tr) & tri.positive_depth(points_3d, Rk, tk)

            errs_r = tri.reprojection_error(points_3d, pts_r, self.K, Rr, tr)
            errs_k = tri.reprojection_error(points_3d, pts_k, self.K, Rk, tk)
            good = good & (errs_r < 4.0) & (errs_k < 4.0)

            angles = parallax_angles_general(points_3d, Rr, tr, Rk, tk)
            good = good & (angles > MIN_TRIANGULATION_PARALLAX_DEG)

            for (fr, fk), xyz, keep in zip(fresh, points_3d, good):
                if not keep:
                    continue
                point_id = self._add_point(xyz)
                self._link(r, fr, point_id)
                self._link(k, fk, point_id)
                used_k_feats.add(fk)
                n_new += 1

        return n_new

    def mean_reprojection_error(self):
        errors = []
        for point_id, obs in enumerate(self.point_obs):
            xyz = self.points_3d[point_id][None, :]
            for img_idx, feat_idx in obs:
                R, t = self.cameras[img_idx]["R"], self.cameras[img_idx]["t"]
                pt2d = np.float32([self.kp[img_idx][feat_idx].pt])
                errors.append(tri.reprojection_error(xyz, pt2d, self.K, R, t)[0])
        return float(np.mean(errors)) if errors else float("nan")

    def camera_centers(self):
        centers = {}
        for img_idx, cam in self.cameras.items():
            centers[img_idx] = -cam["R"].T @ cam["t"]
        return centers

    def sample_colors(self, color_images):
        """RGB color for each point, sampled from the pixel of its first
        observation (color_images are BGR, as loaded by cv2.imread)."""
        colors = np.empty((self.n_points(), 3), dtype=np.uint8)
        for point_id, obs in enumerate(self.point_obs):
            img_idx, feat_idx = obs[0]
            x, y = self.kp[img_idx][feat_idx].pt
            h, w = color_images[img_idx].shape[:2]
            px = min(max(int(round(x)), 0), w - 1)
            py = min(max(int(round(y)), 0), h - 1)
            colors[point_id] = color_images[img_idx][py, px][::-1]
        return colors


def run_incremental(names, kp, all_matches, K, match_ranked_pairs, verbose=True):
    """Full milestone-4 loop: initialize from the best pair, then repeatedly
    register whichever unregistered image has the most 2D-3D correspondences
    against what's already reconstructed, refusing any camera with fewer than
    MIN_PNP_INLIERS inliers."""
    n = len(names)
    i0, j0, R0, t0, matches0, inlier_mask0, cheirality0 = select_initial_pair(
        match_ranked_pairs, kp, all_matches, K, n)

    recon = Reconstruction(names, kp, K)
    recon.initialize(i0, j0, R0, t0, matches0, inlier_mask0, cheirality0)
    if verbose:
        print(f"Initialized from {names[i0]} <-> {names[j0]}: "
              f"{recon.n_points()} points, mean reproj error "
              f"{recon.mean_reprojection_error():.3f}px")

    unregistered = set(range(n)) - {i0, j0}
    log = [(i0, recon.n_points(), recon.mean_reprojection_error())]

    while unregistered:
        # Rank every remaining image by how much of the reconstruction it can
        # currently see. Try candidates best-first within this round: a
        # refused camera stays in the pool (rather than being discarded for
        # good) since triangulating more points from OTHER cameras later may
        # give it enough correspondences to pass on a future round.
        candidates = []
        for k in unregistered:
            obj, img = recon.correspondences_for(all_matches, k)
            candidates.append((k, obj, img))
        candidates.sort(key=lambda c: -len(c[1]))

        registered_someone = False
        for k, obj, img in candidates:
            if len(obj) < MIN_PNP_CORRESPONDENCES:
                break  # sorted descending, so nothing further this round qualifies

            ok = recon.register(k, obj, img)
            if not ok:
                if verbose:
                    print(f"Refused {names[k]}: fewer than {MIN_PNP_INLIERS} PnP inliers "
                          f"({len(obj)} correspondences offered)")
                continue

            unregistered.discard(k)
            n_new = recon.triangulate_new_points(all_matches, k)
            err = recon.mean_reprojection_error()
            log.append((k, recon.n_points(), err))
            if verbose:
                print(f"Registered {names[k]} ({len(obj)} correspondences offered) "
                      f"+{n_new} new points, total {recon.n_points()} points, "
                      f"mean reproj error {err:.3f}px")
            registered_someone = True
            break  # re-rank from scratch: new points may change who's best next

        if not registered_someone:
            if verbose:
                print(f"Stopping: no remaining image can be registered "
                      f"({sorted(names[k] for k in unregistered)} left unregistered)")
            break

    return recon, log
