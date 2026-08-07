"""Loading images and camera parameters for the TempleSparseRing dataset."""
import os
import numpy as np
import cv2


def load_dataset(data_dir):
    """Load grayscale images, color images, and camera params from a Middlebury
    mview-format dataset directory (expects a "*_par.txt" file inside).

    Returns:
        names: list of filenames, in par-file order
        gray_images: list of grayscale np.ndarray images
        color_images: list of BGR np.ndarray images
        cameras: dict mapping filename -> {"K": 3x3, "R": 3x3, "t": 3,}
    """
    par_path = _find_par_file(data_dir)
    cameras = _parse_par_file(par_path)

    names = []
    gray_images = []
    color_images = []
    for name in cameras:
        path = os.path.join(data_dir, name)
        color = cv2.imread(path, cv2.IMREAD_COLOR)
        if color is None:
            raise FileNotFoundError(f"Could not read image referenced in par file: {path}")
        gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
        names.append(name)
        gray_images.append(gray)
        color_images.append(color)

    return names, gray_images, color_images, cameras


def _find_par_file(data_dir):
    for f in os.listdir(data_dir):
        if f.endswith("_par.txt"):
            return os.path.join(data_dir, f)
    raise FileNotFoundError(f"No *_par.txt file found in {data_dir}")


def _parse_par_file(par_path):
    """Parse a Middlebury mview parameter file.

    Format: first line is the image count. Each following line is
    "name K00 K01 K02 K10 K11 K12 K20 K21 K22 R00..R22 t0 t1 t2" (whitespace
    separated, 21 numbers after the filename).
    """
    cameras = {}
    with open(par_path, "r") as f:
        lines = [line.strip() for line in f if line.strip()]

    count = int(lines[0])
    data_lines = lines[1:1 + count]
    if len(data_lines) != count:
        raise ValueError(f"Expected {count} camera lines in {par_path}, found {len(data_lines)}")

    for line in data_lines:
        tokens = line.split()
        name = tokens[0]
        values = list(map(float, tokens[1:]))
        if len(values) != 21:
            raise ValueError(f"Expected 21 numeric values for {name}, got {len(values)}")
        K = np.array(values[0:9]).reshape(3, 3)
        R = np.array(values[9:18]).reshape(3, 3)
        t = np.array(values[18:21])
        cameras[name] = {"K": K, "R": R, "t": t}

    return cameras
