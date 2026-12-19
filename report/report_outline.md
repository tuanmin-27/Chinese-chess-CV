# Project Report Outline & Verified Real-Board Results

This blueprint maps directly to all **5 required sections** of the course rubric, populated with our verified experimental results on **14 real handheld midgame photos (345 pieces)** of a physical Vietnamese Cờ Tướng set.

---

## 1. Survey of Techniques Used for Board-Game / Object Recognition & Counting
- **Problem Formulation:** Recognizing *what* objects sit on a table and *how many* cannot be solved by single-label image classification (Chap 12). It requires (a) geometric rectification, (b) multi-object localization/counting, and (c) 14-class rotation-invariant character recognition.
- **Board Rectification:** Canny edge contours, Hough Line Transform (Chap 09), CIELAB color segmentation + Morphological Convex Hull 4-side intersection (Chap 06–07, 10–11), and Projective Homography inverse warping (Chap 04).
- **Piece Localization & Counting:** Grid-intersection occupancy, Circle Hough Transform (Chap 09 — flat circular discs), CIELAB chroma segmentation + Distance-Transform Watershed peak separation (Chap 06–07, 10–11), vs. end-to-end deep detectors (Faster R-CNN / SSD / YOLO, Chap 13).
- **Piece Recognition under 0°–360° Rotation:**
  - Normalized Cross-Correlation / Template Matching (Chap 03) — upright vs. 36-angle sweep
  - SIFT + Lowe's Ratio Test (Chap 08) — rotation- and scale-invariant local keypoint descriptors
  - Convolutional Neural Networks (Chap 12) — with vs. without 360° rotation augmentation + lighting-invariant input (`[CLAHE Gray, R-G Contrast, Sobel Magnitude]`)

---

## 2. Reason for Picking Our Approach
- **Why Two-Stage Calibration + Zero-Label Template Extraction instead of End-to-End YOLO?**
  - **Physical set diversity:** Our real Vietnamese board uses `卒` for Red Pawns and `兵` / `包` (Dark-Green ink) for Black pieces — opposite of standard synthetic fonts! Public datasets fail due to font & color shift.
  - **Zero manual bounding-box labeling:** Taking just **2 starting-position photos** automatically yields **63 clean, centered real templates** across all 14 classes (since all 32 starting coordinates are known from `INITIAL_FEN`), enabling both zero-training classical matching (SIFT/NCC) and augmented CNN training in minutes on CPU.
  - **Exploiting Xiangqi structure:** Flat circular discs on a 9×10 grid avoid tall 3D occlusion (unlike Western Chess) and obey strict game rules (Palace/River zones, max piece counts, Red vs. Black ink).

---

## 3. Experiments on Our Approach (Real Home-Board Benchmark)

**Dataset:** 14 handheld phone midgame photos (`data/annotations/real_test_gt.csv`, 345 pieces total) across 3 splits:
- **Easy (6 boards):** Near top-down, upright pieces, even room light
- **Medium (5 boards):** Pieces randomly rotated `0°–360°` and slightly off-intersection
- **Hard (3 boards):** Perspective tilt (`~20°–30°`), upside-down camera orientation, cast shadows, edge clipping

**Board Auto-Rectification (`lab_board_hull` + auto-portrait + auto-180° flip):** **14 / 14 (`100.0%`)** succeeded automatically.

### Experiment 1 — Piece Localization & Color Classification (All 14 Real Boards)

| Detector (Course Chapter) | Precision | Recall | F1 | Red/Black Color Acc | Count MAE | Latency / Board |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Grid-Occupancy (Chap 06/10) | 57.2% | 95.7% | 71.6% | 96.7% | 16.57 | 124.2 ms |
| Circle Hough Transform (Chap 09) | 87.3% | 93.6% | 90.3% | 100.0% | 2.64 | **103.3 ms** |
| **CIELAB + Watershed Peaks (Chap 06/10)** | **96.8%** | **95.4%** | **96.1%** | **99.7%** | **0.36** | 152.8 ms |

### Experiment 2 — Piece Recognition & Full-Board FEN Accuracy (All 14 Real Boards)

| Method (Course Chapter) | Easy (6) | Medium 360° (5) | Hard Tilt (3) | **Overall Piece Acc** | **Exact FEN** | Latency / Board |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| NCC Upright (Chap 03) | 90.1% | 46.7% | 45.2% | 66.3% | 0 / 14 | 411 ms |
| NCC 36-Angle (Chap 03) | 99.3% | **100.0%** | 94.5% | 98.5% | **10 / 14** | 4,762 ms |
| **SIFT + RatioTest (Chap 08)** | **100.0%** | **100.0%** | **95.9%** | **99.1%** | **10 / 14** | 405 ms |
| CNN No-Rot Aug (Chap 12) | **100.0%** | 52.4% | 52.1% | 74.2% | 5 / 14 | 370 ms |
| CNN 360-Rot Aug (Chap 12) | 94.7% | 93.3% | 84.9% | 92.1% | 1 / 14 | 305 ms |
| **CNN 360-Rot + Xiangqi Rules** | **100.0%** | 95.2% | 94.5% | **97.3%** *(+5.2%)* | **6 / 14** *(6×)* | **261 ms** |

**Report Figures (in `outputs/`):**
- `outputs/real_piece_templates_sheet.png` — All 14 auto-extracted real piece classes
- `outputs/real_method_comparison.png` — Bar chart of all 7 pipelines across Easy / Medium / Hard / Overall
- `outputs/real_confusion_matrix.png` — 14×14 confusion matrix of SIFT (`99.1%`, only 3 errors in 329 pieces!)
- `outputs/real_showcase_midgame.png` — Side-by-side Easy / Medium / Hard overlays with best-move green arrows

---

## 4. Your Opinion on the Study (Key Insights, Improvements & Unsolved Challenges)
1. **Classical vs. Deep Learning in Low-Data Regimes (Surprising Empirical Finding!):**
   - With only 2 reference photos per board, **SIFT + Lowe's Ratio Test (Chap 08)** outperformed our lightweight CNN (`99.1%` vs. `92.1%` raw / `97.3%` with rules) with **zero training time**, achieving **5/5 (`100%`) Exact FENs on rotated Medium boards** and **5/6 on Easy** (the only Easy miss was a corner Rook physically cropped at the frame edge in `easy_04.jpg`).
   - Meanwhile, **CNN 360-Rot + Xiangqi Rules** was the **fastest** (`261 ms/board`, **18× faster** than 36-angle NCC!) and proved the huge value of both **360° augmentation** (`+40.9%` on Medium) and **Hungarian Xiangqi-rule decoding** (`+5.2%` overall, `+9.6%` on Hard, **6× Exact FEN gain** from 1/14 → 6/14).
2. **"All-or-Nothing" Full-Board Sensitivity:** Even 1 missed edge piece or 1 misclassified glyph out of 32 invalidates Exact FEN and can alter the chess engine's best move (`hard_01..03`: `95.9%` piece accuracy but `0/3` Exact FEN due to 1–2 clipped/shadowed edge discs).
3. **Remaining Challenges & Future Improvements:**
   - **3D cylinder parallax under steep camera tilt** (`~35°–45°`): thick physical discs lean sideways, shifting their top face by up to 1 intersection. Fix: estimate piece base coordinates or restrict tilt < 25°.
   - **Temporal video tracking:** Track one legal move per turn (`|frame_t - frame_{t-1}|`) rather than re-recognizing all 32 pieces independently from scratch.
   - **Learned board-corner detector:** Replace CIELAB color hull with a small 4-corner keypoint CNN so the pipeline also works on non-yellow (dark wood / green / paper) boards.

---

## 5. Your Code
- GitHub Repository: `https://github.com/tuanmin-27/Chinese-chess-CV`
- Reproducible commands:
  - Extract templates: `python scripts/extract_reference_pieces.py --auto --detected-only --images <start1.jpg> <start2.jpg>`
  - Run full real-board benchmark: `python scripts/eval_real_benchmark.py`
  - Midgame photo → FEN + Best-Move Arrow: `python scripts/infer_board.py --image <midgame.jpg> --side red --recognizer sift`
