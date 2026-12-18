"""A camera pipeline in five visible stages. Input: one Bayer mosaic. Output: a photo."""
import cv2
import numpy as np

STAGES = ["1 Raw mosaic", "2 Black level", "3 Demosaic", "4 White balance", "5 Colour matrix", "6 Gamma + tone"]
XYZ_FROM_SRGB = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])


def masks(shape):
    """RGGB colour filter array: which pixel saw which colour."""
    r, g, b = (np.zeros(shape, np.float32) for _ in range(3))
    r[0::2, 0::2] = g[0::2, 1::2] = g[1::2, 0::2] = b[1::2, 1::2] = 1
    return r, g, b


def mosaic(rgb):
    """Simulate a sensor: keep one colour per pixel."""
    return sum(rgb[..., i] * m for i, m in enumerate(masks(rgb.shape[:2])))


def black_level(raw, black, white):
    return np.clip((raw.astype(np.float32) - black) / (white - black), 0, 1)


K_RB = np.float32([[1, 2, 1], [2, 4, 2], [1, 2, 1]]) / 4
K_G = np.float32([[0, 1, 0], [1, 4, 1], [0, 1, 0]]) / 4


def _f(x, k):
    return cv2.filter2D(x, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT_101)


def demosaic_bilinear(m):
    r, g, b = masks(m.shape)
    return np.dstack([_f(m * r, K_RB), _f(m * g, K_G), _f(m * b, K_RB)])


def demosaic_edge(m):
    """Hamilton-Adams: fill green along the edge, not across it, then interpolate colour differences."""
    r, g, b = masks(m.shape)
    gh = _f(m, np.float32([[0.5, 0, 0.5]])) + _f(m, np.float32([[-1, 0, 2, 0, -1]])) / 4
    gv = _f(m, np.float32([[0.5], [0], [0.5]])) + _f(m, np.float32([[-1], [0], [2], [0], [-1]])) / 4
    dh = np.abs(_f(m, np.float32([[-1, 0, 1]]))) + np.abs(_f(m, np.float32([[-1, 0, 2, 0, -1]])))
    dv = np.abs(_f(m, np.float32([[-1], [0], [1]]))) + np.abs(_f(m, np.float32([[-1], [0], [2], [0], [-1]])))
    G = np.where(g > 0, m, np.where(dh < dv, gh, np.where(dv < dh, gv, (gh + gv) / 2)))
    return np.clip(np.dstack([G + _f((m - G) * r, K_RB), G, G + _f((m - G) * b, K_RB)]), 0, 1)


def grey_world(rgb):
    """White balance without metadata: assume the scene averages to grey."""
    ok = (rgb.max(2) < 0.95) & (rgb.mean(2) > 0.02)
    m = rgb[ok].mean(0) if ok.sum() > 100 else rgb.reshape(-1, 3).mean(0)
    return m[1] / np.maximum(m, 1e-6)


def white_balance(rgb, gains):
    return np.minimum(rgb * np.float32(gains), 1.0)


def colour_matrix(cam_from_xyz):
    """Camera RGB to linear sRGB, normalised so that white stays white."""
    m = np.asarray(cam_from_xyz) @ XYZ_FROM_SRGB
    return np.linalg.inv(m / m.sum(1, keepdims=True))


def gamma(rgb, g=2.2, exposure=1.0, s_curve=0.25):
    y = np.clip(rgb * exposure, 0, 1) ** (1 / g)
    return (1 - s_curve) * y + s_curve * y * y * (3 - 2 * y)


def run(raw, black=0, white=4095, gains=None, matrix=None, g=2.2, exposure=1.0, edge=True):
    """Every stage as a display-ready RGB uint8 image, in order."""
    show = lambda x: np.uint8(255 * np.clip(x, 0, 1) ** (1 / 2.2))
    out = []
    m0 = raw.astype(np.float32) / white
    out.append(show(np.dstack([m0 * k for k in masks(raw.shape)])))
    m = black_level(raw, black, white)
    out.append(show(np.dstack([m] * 3)))
    rgb = (demosaic_edge if edge else demosaic_bilinear)(m)
    out.append(show(rgb))
    rgb = white_balance(rgb, grey_world(rgb) if gains is None else gains)
    out.append(show(rgb))
    if matrix is not None:
        rgb = np.clip(rgb @ np.float32(matrix).T, 0, 1)
    out.append(show(rgb))
    out.append(np.uint8(255 * gamma(rgb, g, exposure)))
    return out


def psnr(a, b):
    return float(10 * np.log10(1 / np.mean((a - b) ** 2)))
