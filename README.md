# Structure from Motion from scratch

![turntable](outputs/turntable.gif)

Reconstructs a 3D point cloud from 47 photographs with no reconstruction
libraries (no `pycolmap`, `OpenSfM`, `Meshroom`, `pySLAM`). Feature matching,
essential matrix estimation, incremental registration, and bundle adjustment
are implemented directly on top of OpenCV primitives (SIFT, `findEssentialMat`,
`recoverPose`, `solvePnPRansac`, `triangulatePoints`) and SciPy's sparse
least-squares solver.

## Results

| Metric | Value |
|---|---|
| Images registered | 47 / 47 |
| 3D points (after outlier removal) | 21,020 |
| Mean reprojection error, pre-BA | 0.191 px |
| Mean reprojection error, post-BA | 0.165 px |
| Mean camera rotation error vs ground truth | 6.71 deg |

Dataset: [Middlebury TempleRing](https://vision.middlebury.edu/mview/data/)
(47 views around a plaster temple model, calibrated intrinsics and ground-truth
poses provided for evaluation only).


<img width="2578" height="1200" alt="Graphs" src="https://github.com/user-attachments/assets/18f0f781-d33d-47e2-a388-028dfce9cbc3" />



## How it works

Adjacent-looking image pairs are found by exhaustive SIFT matching with Lowe's
ratio test over every pair, not by filename order — the companion
[TempleSparseRing](https://vision.middlebury.edu/mview/data/) set turned out to
be a sparse, non-uniform sampling where "adjacent" filenames can be ~120
degrees apart, and file order silently produces spiderweb mismatches. A
well-conditioned two-view pair (good RANSAC inlier ratio, real parallax, and
well-connected to the rest of the match graph) seeds the reconstruction via
`findEssentialMat` + `recoverPose` and `triangulatePoints`. From there, cameras
are added one at a time with `solvePnPRansac` against whatever 3D points are
already visible, each new camera unlocking new triangulated points for its
neighbors, refusing any camera that can't clear a minimum PnP-inlier bar
rather than forcing in a bad pose. Bundle adjustment then jointly refines every
camera and every point with `scipy.optimize.least_squares`, using an explicit
sparse Jacobian structure (each residual only touches its own camera's 6
parameters and its own point's 3) since a dense Jacobian over 47 cameras and
21k points would never finish.

## Running it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install opencv-contrib-python numpy scipy matplotlib imageio
python run.py 6
```

Milestones can also be run individually (`python run.py 0` through `6`) to
reproduce each stage's own check in isolation — see the commit history for
what each one verifies. `data/templeRing/` and `data/templeSparseRing/` are
gitignored; re-download them from the Middlebury link above (`templeRing.zip`,
`templeSparseRing.zip`) and unzip into `data/`.

## What I would do next

Rotation error against ground truth (6.79 -> 6.71 deg) barely moves even
though bundle adjustment visibly lowers reprojection error, because BA only
enforces local photometric/geometric consistency — it has no signal that tells
it the whole solution has slowly rotated away from the true frame over 47
incremental registrations. Loop-closure constraints (matching the last few
cameras back against the first few, since this is a ring) or a global rotation
averaging pass before bundle adjustment would directly attack that drift.
I'd also replace `cv2.findEssentialMat` with an explicit 8-point algorithm plus
RANSAC to make the "from scratch" claim stronger, and try a real phone capture
with checkerboard-calibrated intrinsics as a less clean, more honest stress
test than a lab turntable dataset.
