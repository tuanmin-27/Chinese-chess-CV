# Project Report Outline — Chinese Chess (Xiangqi) Recognition & Counting

This outline maps directly to the 5 sections required by the course rubric.

---

## 1. Survey of Techniques Used for Board-Game / Object Recognition & Counting
- **Problem Formulation:** Why single-image classification (Chap 12) is insufficient when a photo contains up to 32 pieces — we must combine **geometric rectification**, **localization/counting**, and **multi-class recognition**.
- **Board Calibration & Rectification:** Canny edges + Contour approximation, Hough Line Transform (Chap 09), Harris corners (Chap 08), Projective Homography & Inverse Warping (Chap 04).
- **Piece Localization & Counting:** Circle Hough Transform (Chap 09 — flat circular discs), Morphological cleaning (Chap 06–07), Color Segmentation in HSV (Chap 10–11), vs. end-to-end deep detectors (Faster R-CNN / SSD / YOLO, Chap 13).
- **Piece Character Recognition under 0°–360° Rotation:**
  - Normalized Cross-Correlation / Template Matching (Chap 03) — upright vs. multi-angle sweep
  - SIFT + Lowe's Ratio Test (Chap 08) — theoretically rotation-invariant, keypoint-limited on small discs
  - Convolutional Neural Networks (Chap 12) — with vs. without 360° rotation augmentation
- *Include a summary comparison table: Method | Slide Chapter | Rotation Invariance | Data Needed | Speed | Weaknesses.*

## 2. Reason for Picking Our Approach
- **Why Two-Stage (Homography + Hough/Grid Localization → Lightweight 360° CNN + Rule Decoding) instead of pure end-to-end YOLO?**
  - Tight data budget on a physical home board: collecting 3–5 starting-position photos yields zero-error labeled templates for all 14 classes, augmented synthetically to thousands of 360°-rotated samples without manual bounding-box annotation.
  - Exploits strong geometric priors of Chinese Chess: flat circular pieces on a 9×10 grid (no tall 3D piece occlusion like Western Chess) and distinct Red vs. Black ink.
  - Lightweight CPU-friendly inference (~15–30 ms per board).

## 3. Experiments on Our Approach
- **Experimental Setup:** Hardware specs, dataset description (3 difficulty splits: Easy Upright, Medium 360°-Rotated, Hard Tilted+Glare+Jitter; plus real photos of your physical home board), metrics (**Localization F1 & Count MAE**, **Per-Piece Accuracy**, **Exact Full-Board FEN Accuracy**, **Latency ms/board**).
- **Experiment 1 — Piece Localization:** Circle Hough Transform (Chap 09) vs. Grid-Intersection Occupancy.
- **Experiment 2 — Recognition & Rotation Ablation:**
  - NCC Upright vs. NCC 36-Angle vs. SIFT+RatioTest vs. CNN (No-Rot Aug) vs. CNN (360-Rot Aug).
  - Include `outputs/method_comparison.png` and `outputs/experiment_results.csv`.
- **Experiment 3 — Ablation of Proposed Rule-Constrained Decoding:**
  - Greedy argmax vs. Hungarian Assignment enforcing HSV Color + Palace/River Legal Zones + Max Piece Counts.
  - Include `outputs/confusion_matrix.png` and `outputs/sample_annotated_board.png`.
- **Failure-Case Analysis:** Show 2–3 real error examples (e.g., strong specular glare hiding strokes, pieces placed far off intersection, confusing similar characters like `兵/卒` or `炮/砲`, or board auto-detection on cluttered tables).

## 4. Your Opinion on the Study (Improvements & Unsolved Challenges)
- **Key Insight ("All-or-Nothing Board Accuracy"):** Because a board has up to 32 pieces, even 95% per-piece accuracy yields $0.95^{32} \approx 19\%$ error-free FENs—showing why **domain-rule post-processing** has an outsized impact on full-board accuracy.
- **Concrete Improvement Ideas:**
  1. Temporal consistency across video frames (tracking one legal move at a time via `frame_t - frame_{t-1}` instead of re-recognizing 32 pieces independently!).
  2. Dedicated lightweight board-corner keypoint detector to replace contour/Hough auto-detection on cluttered café tables.
  3. Cross-set generalization via multi-font synthetic pretraining + few-shot adaptation.
- **Remaining Unsolved Challenges:** Specular glare washing out white/glossy acrylic pieces, worn-out carvings on old wooden sets, hand occlusion during live play.

## 5. Your Code
- Link to your GitHub repository (`Chinese-chess-CV`), folder structure summary, and exact commands to reproduce every table and figure in the report.
