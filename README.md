# Chinese-chess-CV — Xiangqi Board Recognition, Piece Counting & Live AR Move Assistant

A Computer Vision course project (HCMUT — Advanced Image/Video Processing, HK261) that converts a handheld photo or live webcam stream of a physical **Chinese Chess (Cờ Tướng / Xiangqi)** board into per-class piece counts, a digital **Xiangqi FEN**, and a glowing **augmented-reality (AR) best-move arrow**.

![Six-stage Xiangqi CV pipeline](docs/pipeline_stages.png)

---

## Verified Real-Board Results (14 Midgame Photos, 345 Real Pieces)

- **Automatic Board Rectification (`lab_board_hull` + auto-portrait + auto-180° flip):** **14 / 14 (`100.0%`)**

### Experiment 1 — Piece Localization & Red/Black Color Classification

| Detector (Course Chapter) | Precision | Recall | F1 | Color Acc | Count MAE | Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Grid-Occupancy (Ch. 6/10) | 57.2% | 95.7% | 71.6% | 96.7% | 16.57 | 124.2 ms |
| Circle Hough Transform (Ch. 9) | 87.3% | 93.6% | 90.3% | **100.0%** | 2.64 | **103.3 ms** |
| **CIELAB + Watershed Peaks (Ch. 6–11)** | **96.8%** | **95.4%** | **96.1%** | 99.7% | **0.36** | 152.8 ms |

### Experiment 2 — 14-Class Piece Recognition & Exact Full-Board FEN Accuracy

| Method (Course Chapter) | Easy (6) | Medium 360° (5) | Hard Tilt (3) | **Overall** | **Exact FEN** | Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| NCC Upright (Ch. 3) | 90.1% | 46.7% | 45.2% | 66.3% | 0 / 14 | 411 ms |
| NCC 36-Angle (Ch. 3) | 99.3% | **100.0%** | 94.5% | 98.5% | **10 / 14** | 4,762 ms |
| NCC 36-Angle + Rules | **100.0%** | **100.0%** | 93.2% | 98.5% | **10 / 14** | 4,933 ms |
| **SIFT + RatioTest (Ch. 8)** | **100.0%** | **100.0%** | **95.9%** | **99.1%** *(326/329)* | **10 / 14** *(5/5 Med)* | 405 ms |
| CNN No-Rot Aug (Ch. 12) | **100.0%** | 52.4% | 52.1% | 74.2% | 5 / 14 | 370 ms |
| CNN 360-Rot Aug (Ch. 12) | 94.7% | 93.3% | 84.9% | 92.1% | 1 / 14 | 305 ms |
| **CNN 360-Rot + Xiangqi Rules** | **100.0%** | 95.2% | 94.5% | **97.3%** *(+5.2%)* | **6 / 14** *(6×)* | **261 ms** |

<p align="center">
  <img src="docs/method_comparison.png" width="56%" alt="Real-board method comparison" />
  <img src="docs/confusion_matrix.png" width="40%" alt="SIFT confusion matrix (99.1%)" />
</p>

<p align="center">
  <img src="docs/ar_live_preview.png" width="42%" alt="AR inverse-homography move overlay on tilted board" />
</p>

---

## Quick Start (Runs Immediately After `git clone`)

### 1. Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Test on Included Real Midgame Sample Photos (Zero Training Needed!)
Three clean board-cropped real sample photos (`data/samples/`) and all 63 extracted 64×64 piece templates (`data/raw/reference_pieces/`) are committed in the repo:
```powershell
python scripts/infer_board.py --image data/samples/medium_sample.jpg --side red --recognizer sift
```
Prints piece counts, Xiangqi FEN, recommended next move (using `engines/pikafish.exe` if present, or the built-in pure-Python Xiangqi Alpha-Beta engine), and saves an annotated board overlay to `outputs/infer_result.png`.

### 3. Launch the Hands-Free Live Camera Web App (AR Move Arrow)
```powershell
python app/live_web_app.py --port 8000
```
Open **`http://127.0.0.1:8000`** in Chrome/Edge, select **Red** or **Black**, and point your webcam (or phone camera via Iriun/DroidCam) at the match. It skips blurry frames via Laplacian variance, auto-scans every ~1.1 s, and projects the glowing green best-move arrow onto the 30 FPS live feed via inverse homography $H^{-1}$.

*(Or run the native OpenCV desktop webcam app: `python scripts/live_camera.py --camera 0 --side red`.)*

### 4. Reproduce Benchmarks & Report
- **Out-of-the-box synthetic benchmark:** `python scripts/run_experiments.py`
- **Real 14-board benchmark** *(requires full test set in `data/raw/test_boards/`)*: `python scripts/eval_real_benchmark.py`
- **Calibrate on a new physical board** *(zero manual labeling — shoot 2 starting-position photos)*:
  ```powershell
  python scripts/extract_reference_pieces.py --auto --detected-only --images start1.jpg start2.jpg
  python scripts/train_real_model.py --samples-per-class 180 --epochs 20
  ```
- **Final HCMUT Course Report (PDF & LaTeX source):** [`report/Chinese_Chess_CV_Report.pdf`](report/Chinese_Chess_CV_Report.pdf) / [`report/report.tex`](report/report.tex)

---

## Project Structure

```text
Chinese-chess-CV/
├── src/
│   ├── xiangqi_constants.py   # 14 piece codes, FEN helpers, Palace/River legal zones
│   ├── board_rectifier.py     # CIELAB 4-side hull + Canny/Hough + Homography warping
│   ├── piece_detector.py      # Lab+Watershed, Circle Hough, Grid occupancy, ink (R-G)/a*
│   ├── piece_recognizers.py   # NCC (1 & 36 angles), SIFT + RatioTest, lighting-invariant CNN
│   ├── rule_postprocessor.py  # Globally optimal Hungarian assignment for Xiangqi rules
│   ├── move_advisor.py        # Pikafish UCI + built-in pure-Python Alpha-Beta Xiangqi engine
│   ├── synthetic_generator.py # 360-deg augmentation & synthetic tilted/glare board renderer
│   └── pipeline.py            # End-to-end photo -> FEN + top-down & AR overlays
├── app/
│   └── live_web_app.py        # Hands-free 30 FPS live webcam AR assistant (browser UI)
├── scripts/
│   ├── extract_reference_pieces.py
│   ├── train_real_model.py
│   ├── eval_real_benchmark.py
│   ├── run_experiments.py
│   ├── infer_board.py
│   └── live_camera.py
├── data/
│   ├── samples/               # 3 clean real midgame samples (easy / medium / hard)
│   ├── raw/reference_pieces/  # 63 extracted 64x64 real templates across all 14 classes
│   └── annotations/           # Verified 14-board ground-truth FENs (real_test_gt.csv)
├── docs/                      # README preview images
└── report/
    ├── Chinese_Chess_CV_Report.pdf
    ├── report.tex             # HCMUT CSE LaTeX source
    ├── hcmut-report.cls
    ├── references.bib
    └── graphics/
```
