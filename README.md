# Camera and Image Pipeline

How a camera really works, in three parts: geometry (chessboard calibration and lens correction), many views (an N-image panorama with RANSAC from scratch), and light (RAW sensor data to a finished photo). (CSE381 labs 5 to 9.)

![demo](demo.gif)

## Result

RMS reprojection error 0.409 px, 0.311 px on photos left out of the calibration · panorama RANSAC inliers 2662/3058 · demosaic 33.44 dB against 27.66 dB for bilinear

## How to run

Needs Python 3.12 or newer.

```bash
git clone https://github.com/WorthySkill/camera-image-pipeline
cd camera-image-pipeline
pip install -r requirements.txt
python main.py eval
python main.py calibrate my_boards/
python main.py stitch my_photos/
```

## Files

| File | Purpose |
|---|---|
| `calibrate.py` | corners, calibration, held-out error |
| `stitcher.py` | matching, RANSAC, ordering, blending |
| `isp.py` | RAW to photo, one function per stage |
| `main.py` | evaluation and demo |
| `utils.py` | image, GIF and results helpers |
| `results.json` | every number quoted above, written by the code |

## Data

Chessboard and river photos from OpenCV's test data; a RAW crop shot by NASA from the space station. Each dataset belongs to its authors; check their terms before reusing it.

## Limits

- The samples are not from a phone. Run `calibrate` on your own chessboard photos for a personal result.

<!-- reflection -->

## What I learned

I used to think of a photo as one step, but geometry, matching and colour processing each leave their own errors. Testing the calibration on photos it had not seen made me trust the number more than the RMS alone.
<!-- /reflection -->

## Built with

Python · OpenCV · NumPy. CSE381 Computer Vision, MSA University.
