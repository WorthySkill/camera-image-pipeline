"""How a camera really works: geometry (calibration), many views (panorama), light (RAW to photo).

Usage:
  python main.py eval
  python main.py demo
  python main.py calibrate my_boards/     your own chessboard photos (9x6 inner corners)
  python main.py stitch my_photos/
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

import calibrate as C
import isp
import stitcher
from utils import caption, fit, read, row, save_gif, save_results


def panorama(folder, blend="multiband"):
    ph = [fit(i, width=1100) if i.shape[1] > 1100 else i for i in (read(p) for p in sorted(Path(folder).iterdir()))]
    return stitcher.stitch(ph, "auto" if len(ph) > 3 else None, blend)


def develop(exposure=2.8):
    d = np.load("samples/raw/station_raw.npz")
    return isp.run(d["raw"], float(d["black"]), float(d["white"]), d["wb"], isp.colour_matrix(d["cam2xyz"]), exposure=exposure)


def evaluate():
    O, I, _, shape = C.detect("samples/chessboard")
    rms, K, d = C.calibrate(O, I, shape)
    und = [cv2.undistortPoints(i, K, d, P=K) for i in I]
    pano, order, st = panorama("samples/panorama")
    inl, tot = map(sum, zip(*st.values()))
    from skimage import data
    im = cv2.resize(data.astronaut(), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    m, c = isp.mosaic(im), slice(4, -4)
    save_results({"calibration": {"photos": len(O), "rms_reprojection_error_px": round(rms, 3), "held_out_error_px": round(C.held_out(O, I, shape), 3), "focal_px": round(float(K[0, 0]), 1),
                                  "row_bend_before_px": round(np.mean([C.straightness(i) for i in I]), 2), "row_bend_after_px": round(np.mean([C.straightness(i) for i in und]), 2)},
                  "panorama": {"photos": len(order), "ransac_inliers": f"{inl}/{tot}", "size_px": f"{pano.shape[1]}x{pano.shape[0]}"},
                  "isp": {"demosaic_bilinear_psnr_db": round(isp.psnr(isp.demosaic_bilinear(m)[c, c], im[c, c]), 2), "demosaic_edge_aware_psnr_db": round(isp.psnr(isp.demosaic_edge(m)[c, c], im[c, c]), 2)}})


def demo():
    O, I, names, shape = C.detect("samples/chessboard")
    _, K, d = C.calibrate(O, I, shape)
    fr = []
    for k in (0, 5, 11):
        g = read(names[k])
        a = g.copy()
        cv2.drawChessboardCorners(a, (9, 6), I[k], True)
        fr.append(row([caption(a, "1 Geometry: chessboard corners"), caption(cv2.undistort(g, K, d), "Lens distortion removed")], 400))
    for b, t in (("none", "2 Many views: aligned, seams visible"), ("multiband", "2 Many views: multi-band blend")):
        fr.append(caption(fit(panorama("samples/panorama", b)[0], width=900), t))
    st = develop()
    for n, s in zip(isp.STAGES, st):
        fr.append(row([caption(fit(s[:, :, ::-1], height=366), "3 Light: " + n[2:]), caption(cv2.resize(s[392:512, 620:780, ::-1], (488, 366), interpolation=cv2.INTER_NEAREST), "Zoom")], 400))
    save_gif(fr, ms=1400, width=900)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["eval", "demo", "calibrate", "stitch"])
    ap.add_argument("folder", nargs="?")
    a = ap.parse_args()
    if a.cmd in ("calibrate", "stitch") and not a.folder:
        ap.error("give a folder")
    if a.cmd == "calibrate":
        O, I, _, shape = C.detect(a.folder)
        rms, K, d = C.calibrate(O, I, shape)
        np.savez("camera.npz", K=K, dist=d)
        print(f"{len(O)} photos, RMS {rms:.3f} px\n{K.round(1)}\nwrote camera.npz")
    elif a.cmd == "stitch":
        cv2.imwrite("panorama.jpg", panorama(a.folder)[0])
        print("wrote panorama.jpg")
    else:
        evaluate() if a.cmd == "eval" else demo()
