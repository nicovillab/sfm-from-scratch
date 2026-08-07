"""SIFT feature detection and ratio-test matching."""
import cv2
import numpy as np


def detect_sift(image, contrast_threshold=0.02):
    """Run SIFT on a grayscale image. Returns (keypoints, descriptors).

    The default OpenCV contrastThreshold (0.04) leaves the sparsely-textured
    temple surface with too few keypoints for later images to find enough
    tracked correspondences during incremental registration (milestone 4);
    0.02 roughly doubles keypoint count and noticeably improves match
    coverage between non-adjacent pairs without degrading match quality.
    """
    sift = cv2.SIFT_create(contrastThreshold=contrast_threshold)
    keypoints, descriptors = sift.detectAndCompute(image, None)
    return keypoints, descriptors


def match_ratio_test(desc1, desc2, ratio=0.75):
    """FLANN k=2 matching with Lowe's ratio test. Returns a list of cv2.DMatch."""
    index_params = dict(algorithm=1, trees=5)  # FLANN_INDEX_KDTREE
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)

    knn_matches = flann.knnMatch(desc1, desc2, k=2)

    good = []
    for pair in knn_matches:
        if len(pair) != 2:
            continue
        m, n = pair
        if m.distance < ratio * n.distance:
            good.append(m)
    return good


def draw_and_save_matches(img1, kp1, img2, kp2, matches, out_path):
    vis = cv2.drawMatches(
        img1, kp1, img2, kp2, matches, None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    cv2.imwrite(out_path, vis)
    return vis


def detect_all(gray_images):
    """SIFT on every image. Returns parallel lists (keypoints[i], descriptors[i])."""
    keypoints, descriptors = [], []
    for img in gray_images:
        kp, desc = detect_sift(img)
        keypoints.append(kp)
        descriptors.append(desc)
    return keypoints, descriptors


def matched_points(kp1, kp2, matches):
    """Pixel coordinates of matched keypoints, as parallel (N,2) float32 arrays."""
    pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])
    return pts1, pts2


def pairwise_matches(descriptors, ratio=0.7):
    """Exhaustive ratio-test matching over every image pair.

    Real photo collections don't come with known adjacency, so instead of
    assuming file order means physically neighboring viewpoints, match every
    pair and let the surviving match count reveal which views actually
    overlap. Returns dict {(i, j): [DMatch, ...]} for i < j, good matches only.
    """
    n = len(descriptors)
    matches = {}
    for i in range(n):
        for j in range(i + 1, n):
            good = match_ratio_test(descriptors[i], descriptors[j], ratio=ratio)
            matches[(i, j)] = good
    return matches
