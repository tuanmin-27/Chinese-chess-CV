# Chinese-chess-CV — Xiangqi Board Recognition, Piece Counting & Live AR Move Assistant

A Computer Vision course project (HCMUT — Advanced Image/Video Processing, HK261) that converts a handheld photo or live webcam stream of a physical **Chinese Chess (Cờ Tướng / Xiangqi)** board into per-class piece counts, a digital **Xiangqi FEN**, and a glowing **augmented-reality (AR) best-move arrow**.

![Six-stage Xiangqi CV pipeline](docs/pipeline_stages.png)

---

## Verified Real-Board Results (14 Midgame Photos, 345 Ground-Truth Pieces)

### Four-Level System Summary (`CIELAB + Distance-Transform Peaks` + `SIFT + Rules`)

| Evaluation Stage | Primary Metric | Result |
| :--- | :--- | :---: |
| **Level 1 — Board Detection** | Board Detection Success Rate (`lab_board_hull`) | **14 / 14 (`100.0%`)** |
| **Level 2 — Piece Localization** | Localization F1 (`329 TP, 11 FP, 16 FN`) | **96.06%** *(0.36 MAE)* |
| **Level 3 — Matched Classification** | Classification Accuracy on Matched Intersections | **99.09%** *(326 / 329)* |
| **Level 4 — End-to-End Recognition** | End-to-End Piece F1 (`P = 95.88%, R = 94.49%`) | **95.18%** |
| **Level 4 — Board Reconstruction** | Exact Full-Board FEN Match | **10 / 14 (`71.43%`)** |

### Experiment 1 — Piece Localization & Red/Black Ink Classification (`results/real/detector_results.csv`)

| Detector (Course Chapter) | TP | FP | FN | Precision | Recall | F1 | Color Acc | Count MAE | Stage Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Grid-Occupancy (Ch. 6/10) | 330 | 247 | 15 | 57.2% | 95.7% | 71.6% | 96.7% | 16.57 | 191.2 ± 13.9 ms |
| Circle Hough Transform (Ch. 9) | 323 | 47 | 22 | 87.3% | 93.6% | 90.3% | **100.0%** | 2.64 | **111.6 ± 15.3 ms** |
| **CIELAB + Dist-Transform Peaks (Ch. 6–11)** | **329** | **11** | **16** | **96.8%** | **95.4%** | **96.1%** | 99.7% | **0.36** | 219.5 ± 22.4 ms |

### Experiment 2 — Piece Recognition Across 9 Configurations (`results/real/recognizer_results.csv`)

| Method (Course Chapter) | Easy (6) | Medium 360° (5) | Hard Tilt (3) | **$\text{Acc}_{\text{matched}}$** | **$\text{F1}_{\text{E2E}}$** | **Exact FEN** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| NCC Upright (Ch. 3) | 90.1% | 46.7% | 45.2% | 66.3% | 63.65% | 0 / 14 |
| NCC 36-Angle (Ch. 3) | 99.3% | **100.0%** | 94.5% | 98.5% | 94.60% | **10 / 14** |
| NCC 36-Angle + Rules | **100.0%** | **100.0%** | 93.2% | 98.5% | 94.60% | **10 / 14** |
| **SIFT + RatioTest (Ch. 8)** | **100.0%** | **100.0%** | **95.9%** | **99.1%** *(326/329)* | **95.18%** | **10 / 14** |
| **SIFT + Rules** *(deployed default)* | **100.0%** | **100.0%** | **95.9%** | **99.1%** *(326/329)* | **95.18%** | **10 / 14** |
| CNN No-Rot Control (Ch. 12) | 96.0% | 53.3% | 43.8% | 70.8% *(233/329)* | 68.03% | 1 / 14 |
| CNN 360-Rot (Ch. 12) | 94.7% | 93.3% | 84.9% | 92.1% *(303/329)* | 88.47% | 1 / 14 |
| CNN 360-Rot + Color | 95.4% | 95.2% | 86.3% | 93.3% *(307/329)* | 89.64% | 1 / 14 |
| **CNN 360-Rot + Rules** | **100.0%** | 95.2% | 94.5% | **97.3%** *(+5.2 pp)* | **93.43%** | **6 / 14** *(6×)* |

### Runtime on 14 boards

Times are means ± standard deviations across boards. The complete CV measurement ends at the decoded grid and excludes move search, FEN serialization and rendering.

| Stage | Time per board |
|---|---:|
| NCC upright classification | 157.6 ± 28.8 ms |
| NCC 36-angle classification | 4,901.6 ± 895.8 ms |
| SIFT classification | 140.1 ± 27.7 ms |
| CNN 360-Rot classification | 94.7 ± 17.3 ms |
| Greedy decoding | 0.08 ± 0.01 ms |
| Full rule decoding | 0.49 ± 0.05 ms |
| Complete CV with SIFT + Rules | 427.7 ± 94.9 ms |
| Complete CV with CNN 360-Rot + Rules | 399.2 ± 92.9 ms |

> **Error Analysis Highlight:** Visual inspection of all three matched-intersection SIFT discrepancies (`hard_01 (6,8)`, `hard_02 (0,6)`, `hard_02 (0,7)`) confirmed that SIFT accurately recognized the visible character in every crop (`包`, `士`, `象`); all three stemmed from 1-column spatial grid shifts rather than visual misrecognition.

### Experiment 3 — Full $2^3$ Xiangqi Rule Ablation (`results/real/ablation_results.csv`)

Evaluated on identical cached `CNN 360-Rot` probabilities (full rule decoder runtime **`0.49 ± 0.05 ms`**):

| Color | Position | Count (Hungarian) | Easy | Medium | Hard | **$\text{Acc}_{\text{matched}}$** | **$\text{F1}_{\text{E2E}}$** | **Exact FEN** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| — | — | — | 94.7% | 93.3% | 84.9% | 92.10% | 88.47% | 1 / 14 |
| ✓ | — | — | 95.4% | 95.2% | 86.3% | 93.31% | 89.64% | 1 / 14 |
| — | ✓ | — | 96.7% | 93.3% | 87.7% | 93.62% | 89.93% | 3 / 14 |
| — | — | ✓ | 96.7% | 93.3% | 93.2% | 94.83% | 91.09% | 2 / 14 |
| ✓ | ✓ | — | 98.0% | 95.2% | 89.0% | 95.14% | 91.39% | 5 / 14 |
| ✓ | — | ✓ | 97.4% | 95.2% | 93.2% | 95.74% | 91.97% | 2 / 14 |
| — | ✓ | ✓ | 99.3% | 93.3% | 94.5% | 96.35% | 92.55% | 5 / 14 |
| **✓** | **✓** | **✓** | **100.0%** | **95.2%** | **94.5%** | **97.26%** | **93.43%** | **6 / 14** |

<p align="center">
  <img src="docs/method_comparison.png" width="58%" alt="Real-board 9-configuration comparison" />
  <img src="docs/confusion_matrix.png" width="38%" alt="SIFT confusion matrix (326/329 = 99.1%)" />
</p>

<p align="center">
  <img src="docs/ablation_results.png" width="66%" alt="Full 2^3 Xiangqi rule ablation results" />
  <img src="docs/ar_live_preview.png" width="28%" alt="AR inverse-homography move overlay on tilted board" />
</p>

---

## Quick Start

### 1. Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
*(For synthetic board rendering on Linux, ensure a Traditional Chinese CJK font is installed, e.g., `sudo apt install fonts-noto-cjk`; the generator verifies all 14 glyphs automatically.)*

### 2. Run Unit & Regression Tests
```powershell
python -m unittest discover -s tests -v
```
Core unit tests run immediately without private test photos; real 14-board regression tests automatically execute when `data/raw/test_boards/` is present and skip cleanly otherwise.

### 3. Single-Photo Inference (SIFT or Included CNN — Zero Training Needed!)
Three board-cropped real samples (`data/samples/`), all 63 extracted 64×64 piece templates (`data/raw/reference_pieces/` with pixel-exact provenance in `data/annotations/template_manifest.csv`), and both locked real-board CNN checkpoints (`checkpoints/xiangqi_cnn_real_rot360.pt`, `checkpoints/xiangqi_cnn_real_norot.pt`) are included in the submission.
```powershell
# SIFT + Rules (default, 99.1% matched accuracy)
python scripts/infer_board.py --image data/samples/medium_sample.jpg --side red --recognizer sift

# Illumination-Robust CNN + Rules (uses included checkpoint)
python scripts/infer_board.py --image data/samples/medium_sample.jpg --side red --recognizer cnn
```
Outputs per-class counts, Xiangqi FEN, recommended next move (Pikafish UCI if `engines/pikafish.exe` is present, otherwise built-in depth-3 Xiangqi Alpha-Beta), and saves an overlay to `outputs/inference/infer_result.png`.

### 4. Launch the Hands-Free Live Camera Web App (AR Move Arrow)
```powershell
python app/live_web_app.py --port 8000
```
Open **`http://127.0.0.1:8000`** in Chrome/Edge, select **Red** or **Black**, and point your webcam at the board (or upload a photo). It skips blurry frames via Laplacian variance, auto-scans every ~1.1 s, and projects the glowing green best-move arrow via $\mathbf{H}^{-1}$. *(Native OpenCV desktop mode: `python scripts/live_camera.py --camera 0 --side red`.)*

### 5. Reproduce Benchmarks & Report

For the private evaluation, extract the separate test archive into the project root so that the images appear under `data/raw/test_boards/`. Both real CNN checkpoints are included. If the no-rotation control is missing, the benchmark trains it once. A replacement may give different scores. Run tests before benchmarking to verify the original hashes.
- **Out-of-the-box synthetic benchmark** *(isolated synthetic templates; writes `results/synthetic/experiment_results.csv` and `checkpoints/xiangqi_cnn_synthetic.pt`, never touching real checkpoints)*:
  ```powershell
  python scripts/run_experiments.py
  # Optional cross-domain evaluation (real templates tested on synthetic boards):
  python scripts/run_experiments.py --use-real-templates
  ```
- **Real 14-board benchmark** *(requires the 14 private raw photos in `data/raw/test_boards/`, provided in the separate private archive. The reference CSVs are in `results/real/`)*:
  ```powershell
  # Full 4-level benchmark + 2^3 ablation + stage-wise latency using locked checkpoints:
  python scripts/eval_real_benchmark.py
  # Fast accuracy & ablation check (preserves existing latency_results.csv):
  python scripts/eval_real_benchmark.py --skip-latency
  # Retrain fresh CNN checkpoints into checkpoints/retrained/ without overwriting official baselines:
  python scripts/eval_real_benchmark.py --retrain --skip-latency
  ```
- **Regenerate benchmark figures with the private photos and saved results** `python scripts/generate_report_figures.py`
- **Calibrate on a new physical board** *(shoot 2 starting-position photos; use `--out` to avoid overwriting locked weights)*:
  ```powershell
  python scripts/extract_reference_pieces.py --auto --detected-only --out-dir outputs/custom_templates --images start1.jpg start2.jpg
  python scripts/train_real_model.py --ref-dir outputs/custom_templates --samples-per-class 180 --epochs 20 --out checkpoints/custom_board_cnn.pt
  ```
- **Final HCMUT Course Report (PDF & LaTeX source):** [`report/Chinese_Chess_CV_Report.pdf`](report/Chinese_Chess_CV_Report.pdf) / [`report/report.tex`](report/report.tex)

---

## Project Structure

```text
Chinese-chess-CV/
├── src/
│   ├── config.py              # Immutable REAL_BOARD_CFG & SYNTH_BOARD_CFG + canonical paths
│   ├── xiangqi_constants.py   # 14 piece codes, FEN helpers, Palace/River legal zones
│   ├── board_rectifier.py     # CIELAB 4-side hull, Homography warping, involutive R180 helper
│   ├── piece_detector.py      # CIELAB + Dist-Transform Peaks, Circle Hough, Grid, RGB/Lab ink
│   ├── piece_recognizers.py   # NCC (1 & 36 angles), SIFT + RatioTest, Illumination-Robust CNN
│   ├── rule_postprocessor.py  # Globally optimal Hungarian assignment for Xiangqi rules
│   ├── evaluation_metrics.py  # Four-level piece/board evaluation metrics (Levels 1–4)
│   ├── move_advisor.py        # Pikafish UCI + built-in pure-Python Alpha-Beta Xiangqi engine
│   ├── synthetic_generator.py # CJK-verified synthetic renderer & 360-deg crop augmentation
│   └── pipeline.py            # End-to-end photo -> FEN + top-down & AR overlays
├── app/
│   └── live_web_app.py        # Hands-free 30 FPS live webcam AR assistant (explicit CNN check)
├── scripts/
│   ├── eval_real_benchmark.py     # Official 4-level real benchmark, 2^3 ablation & stage latency
│   ├── run_experiments.py         # Isolated synthetic benchmark & optional cross-domain test
│   ├── generate_report_figures.py # Generates all report & README figures strictly from CSVs
│   ├── extract_reference_pieces.py
│   ├── train_real_model.py
│   ├── infer_board.py
│   └── live_camera.py
├── tests/
│   ├── test_m1_baseline.py        # Checkpoint preservation & interactive padding tests
│   ├── test_unit_core.py          # Configs, R180 round-trip, CJK font, aliases, web CNN guard
│   ├── test_evaluation_metrics.py # Level 1–4 metric edge cases (empty, FP-only, failed detect)
│   └── test_regression_real.py    # Locks verified 14-board real benchmark numbers
├── checkpoints/
│   ├── xiangqi_cnn_real_rot360.pt # Included official 360-deg CNN checkpoint
│   └── xiangqi_cnn_real_norot.pt  # Included official no-rotation CNN control checkpoint
├── results/
│   ├── real/                      # Included official CSVs (7 files + benchmark_metadata.json)
│   └── synthetic/                 # Included synthetic experiment_results.csv
├── data/
│   ├── samples/                   # 3 clean board-cropped real midgame samples
│   ├── raw/reference_pieces/      # 63 extracted 64x64 real templates across all 14 classes
│   └── annotations/               # real_test_gt.csv & pixel-verified template_manifest.csv
├── docs/                          # Synchronized README preview figures
└── report/
    ├── Chinese_Chess_CV_Report.pdf
    ├── report.tex
    ├── hcmut-report.cls
    ├── references.bib
    └── graphics/
```
