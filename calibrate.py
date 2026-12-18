"""Chessboard calibration: focal length, centre, lens distortion, and an error you can trust."""
from pathlib import Path

import cv2
import numpy as np


def detect(folder, size=(9, 6)):
    obj = np.zeros((size[0] * size[1], 3), np.float32)
    obj[:, :2] = np.mgrid[0:size[0], 0:size[1]].T.reshape(-1, 2)
    O, I, names, shape = [], [], [], None
    for p in sorted(Path(folder).iterdir()):
        g = cv2.imread(str(p), 0)
        if g is None:
            continue
        ok, c = cv2.findChessboardCorners(g, size)
        if ok:
            O.append(obj); names.append(p)
            I.append(cv2.cornerSubPix(g, c, (11, 11), (-1, -1), (3, 30, 0.001)).reshape(-1, 1, 2))
            shape = g.shape[::-1]
    if len(O) < 5:
        raise SystemExit(f"Only {len(O)} chessboard photos usable; take at least 10 from different angles")
    return O, I, names, shape


def calibrate(O, I, shape):
    rms, K, d, *_ = cv2.calibrateCamera(O, I, shape, None, None, flags=cv2.CALIB_FIX_K3)
    return rms, K, d


def held_out(O, I, shape):
    """Leave-one-photo-out error: calibrate without a photo, then test on it."""
    e = []
    for k in range(len(O)):
        _, K, d = calibrate(O[:k] + O[k + 1:], I[:k] + I[k + 1:], shape)
        _, r, t = cv2.solvePnP(O[k], I[k], K, d)
        q = cv2.projectPoints(O[k], r, t, K, d)[0].reshape(-1, 1, 2)
        e.append(np.sqrt(((q - I[k]) ** 2).sum(-1).mean()))
    return float(np.mean(e))


def straightness(pts, size=(9, 6)):
    """Mean bend of chessboard rows in pixels: 0 for a perfect lens."""
    g = pts.reshape(size[1], size[0], 2)
    out = []
    for r in g:
        c = r - r.mean(0)
        out.append(np.abs(c @ np.linalg.svd(c, full_matrices=False)[2][1]).max())
    return float(np.mean(out))
