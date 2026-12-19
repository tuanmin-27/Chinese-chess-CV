# Chinese-chess-CV (Xiangqi Board Recognition, Piece Counting & FEN Extraction)

A Computer Vision course project that recognizes a **Chinese Chess (Cờ Tướng / Xiangqi)** board from a camera photo, counts and classifies all 14 piece types (even under arbitrary **0°–360° piece rotation**), and outputs the digital **Xiangqi FEN** board state (ready for a chess engine such as Pikafish / Fairy-Stockfish).

---

## Course Techniques Applied

| Pipeline Stage | Course Slide Topic | Implementation |
| :--- | :--- | :--- |
| **1. Board Rectification** | Chap 04 (Projective Homography & Inverse Warping), Chap 09 (Hough Line Transform) | `src/board_rectifier.py` |
| **2. Piece Localization & Color** | Chap 06–07 (Morphology), Chap 09 (Circle Hough Transform), Chap 10–11 (HSV Segmentation) | `src/piece_detector.py` |
| **3. Piece Recognition (Survey Comparison)** | Chap 03 (NCC Template Matching), Chap 08 (SIFT + Lowe's Ratio Test), Chap 12 (Lightweight CNN + 360° Rotation Augmentation) | `src/piece_recognizers.py` |
| **4. Proposed Improvement** | Global **Xiangqi Rule-Constrained Decoding** (Hungarian Linear Sum Assignment enforcing max piece counts, Palace/River legal zones, and HSV color consistency) | `src/rule_postprocessor.py` |

---

## Quick Start

### 1. Activate Virtual Environment
```powershell
cd D:\261\CV\Chinese-chess-CV
.\.venv\Scripts\Activate.ps1
```

### 2. Run the Full Comparative Benchmark (Synthetic Demo or Your Real Board Templates)
```powershell
python scripts/run_experiments.py --boards-per-split 8 --samples-per-class 140 --epochs 15
```
This trains the CNNs, evaluates all 6 methods across **Easy (Upright)**, **Medium (360° Rotated)**, and **Hard (Perspective Tilt + Glare + Rotation)** splits, and writes:
- `outputs/experiment_results.csv`
- `outputs/method_comparison.png`
- `outputs/confusion_matrix.png`
- `outputs/sample_annotated_board.png`
- `checkpoints/xiangqi_cnn_rot360.pt`

---

## Using Your Physical Home Cờ Tướng Board (Zero Manual Character Labeling!)

### Step A — Shoot 3–5 Starting-Position Photos (for Training Templates)
1. Place all 32 pieces in the **standard starting position** (Red at the bottom, Black at the top).
2. Take **3–5 photos** from near top-down under slightly different room lighting (normal, brighter, slight shadow).
3. Save them into `data/raw/reference_pieces/` and run:
   ```powershell
   python scripts/extract_reference_pieces.py --auto --detected-only --images data/raw/reference_pieces/start1.jpg data/raw/reference_pieces/start2.jpg
   python scripts/train_real_model.py --samples-per-class 160 --epochs 18
   ```
   This automatically detects the board via CIELAB + Convex Hull, crops all 14 real piece classes into Windows-safe folders (`red_K`..`black_p`), and trains the 360°-rotation-invariant CNN on your exact physical set.

### Step B — Shoot 15–25 Real Midgame Test Board Photos
Put your real midgame/endgame photos into `data/raw/test_boards/` across 3 difficulty levels:
- **Easy:** Top-down, upright pieces, even lighting
- **Medium:** Pieces randomly rotated (0°–360°) & slightly off-intersection
- **Hard:** Tilted camera angle (~25°–35°), shadows, or glossy glare

### Step C — Hands-Free Live Camera Assistant (Web App or Native Webcam)
**Option 1 — Live Browser Web App (Recommended — AR arrow over 30 FPS live video!):**
```powershell
python app/live_web_app.py --port 8000
```
Open **`http://127.0.0.1:8000`** in Chrome/Edge, point your webcam (or phone via DroidCam/Iriun) at the match, pick **Red / Black**, and it automatically scans every ~1 second and projects the glowing green best-move arrow onto the live feed (no clicking required!).

**Option 2 — Native OpenCV Desktop Webcam Window:**
```powershell
python scripts/live_camera.py --camera 0 --side red
```

**Option 3 — Single Photo CLI:**
```powershell
python scripts/infer_board.py --image data/raw/test_boards/medium_01.jpg --side red --recognizer sift
```
- Prints **piece counts**, **Xiangqi FEN**, and the **recommended best move** (uses `engines/pikafish.exe` if present, or the built-in pure-Python Xiangqi Alpha-Beta engine automatically).
- Saves an annotated board overlay with a **green best-move arrow** to `outputs/infer_result.png`.
- If lamp glare causes 1 misread square, pass a quick override: `--fix 7,1=C 2,3=.`

---

## Project Structure

```text
Chinese-chess-CV/
├── src/
│   ├── xiangqi_constants.py   # 14 piece codes, Chinese chars, FEN helpers, Palace/River rules
│   ├── board_rectifier.py     # Contour/Hough board corner detection + Homography warping
│   ├── piece_detector.py      # Circle Hough Transform vs. Grid Occupancy + HSV Red/Black
│   ├── piece_recognizers.py   # NCC (1 & 36 angles), SIFT + Ratio Test, Lightweight CNN
│   ├── rule_postprocessor.py  # Optimal Hungarian assignment enforcing Xiangqi game rules
│   ├── synthetic_generator.py # 360-deg augmentation & synthetic tilted/glare board renderer
│   └── pipeline.py            # End-to-end photo -> FEN + overlay visualization
├── scripts/
│   ├── extract_reference_pieces.py
│   ├── run_experiments.py
│   └── infer_board.py
├── report/
│   └── report_outline.md      # Report blueprint aligned with all 5 course rubric items
├── data/                      # Raw real board photos, reference crops & annotations
└── outputs/                   # Experiment CSVs, charts & annotated visualizations
```
