"""Comparative experiments across slide techniques (NCC vs. SIFT vs. CNN vs. +Xiangqi Rules).

Generates:
  - outputs/experiment_results.csv       (quantitative benchmark table)
  - outputs/method_comparison.png        (bar chart across Easy / Rotated / Hard splits)
  - outputs/confusion_matrix.png         (14x14 confusion matrix of the best method)
  - outputs/sample_annotated_board.png   (side-by-side raw photo -> rectified -> predictions)
  - checkpoints/xiangqi_cnn_rot360.pt    (trained rotation-invariant CNN weights)
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.board_rectifier import BoardGeometry, detect_board_corners_auto, warp_board
from src.piece_detector import detect_pieces_grid_occupancy, detect_pieces_hough
from src.piece_recognizers import (
    BasePieceRecognizer,
    CNNPieceRecognizer,
    NCCTemplateRecognizer,
    SIFTPieceRecognizer,
)
from src.pipeline import visualize_predictions
from src.rule_postprocessor import decode_greedy, decode_with_xiangqi_rules
from src.synthetic_generator import (
    augment_piece_samples,
    random_legal_board,
    render_piece_disc,
    render_synthetic_board_photo,
)
from src.xiangqi_constants import (
    BOARD_COLS,
    BOARD_ROWS,
    PIECE_CLASSES,
    board_to_fen,
    fen_to_board,
    piece_folder_name,
)


def load_reference_templates(ref_dir: Path) -> Dict[str, List[np.ndarray]]:
    """Load real cropped piece templates from data/raw/reference_pieces/<color>_<CODE>/*.png if present,
    otherwise fall back to synthetic reference templates."""
    templates: Dict[str, List[np.ndarray]] = {}
    found_real = False
    if ref_dir.exists():
        for code in PIECE_CLASSES:
            folder = ref_dir / piece_folder_name(code)
            if folder.exists():
                imgs = []
                for p in sorted(folder.glob("*.png")) + sorted(folder.glob("*.jpg")):
                    im = cv2.imread(str(p))
                    if im is not None:
                        imgs.append(im)
                if imgs:
                    templates[code] = imgs
                    found_real = True

    if found_real and len(templates) == len(PIECE_CLASSES):
        print(f"[INFO] Loaded real reference templates from {ref_dir}")
        return templates

    print("[INFO] Using synthetic Xiangqi piece templates (add real photos via extract_reference_pieces.py).")
    return {code: [render_piece_disc(code, diameter=64, angle_deg=0.0)] for code in PIECE_CLASSES}


def build_synthetic_benchmark(
    geom: BoardGeometry, boards_per_split: int = 8, seed: int = 123
) -> Dict[str, List[Tuple[np.ndarray, np.ndarray, str]]]:
    """Create 3 structured evaluation splits mirroring real-world conditions."""
    splits: Dict[str, List[Tuple[np.ndarray, np.ndarray, str]]] = {
        "Easy (Upright)": [],
        "Medium (360-Rot)": [],
        "Hard (Tilt+Glare+Rot)": [],
    }
    configs = [
        ("Easy (Upright)", False, 2.0, 0.0, False),
        ("Medium (360-Rot)", True, 4.0, 0.0, False),
        ("Hard (Tilt+Glare+Rot)", True, 5.5, 0.85, True),
    ]
    idx = 0
    for name, rot, jitter, tilt, glare in configs:
        for b in range(boards_per_split):
            board = random_legal_board(num_pieces=20 + (b % 10), seed=seed + idx)
            photo, grid_corners, fen = render_synthetic_board_photo(
                board,
                geom=geom,
                rotate_pieces=rot,
                placement_jitter_px=jitter,
                perspective_tilt=tilt,
                add_glare_shadow=glare,
                seed=seed + 1000 + idx,
            )
            splits[name].append((photo, grid_corners, fen))
            idx += 1
    return splits


def evaluate_detector(
    splits: Dict[str, List[Tuple[np.ndarray, np.ndarray, str]]], geom: BoardGeometry
) -> Dict[str, Dict[str, float]]:
    """Compare Circle Hough Transform (Chap 09) vs. Grid Occupancy detector on localization & counting."""
    results: Dict[str, Dict[str, float]] = {}
    for det_name, det_fn in (
        ("HoughCircles (Chap 09)", lambda w: detect_pieces_hough(w, geom=geom)),
        ("Grid-Occupancy (Chap 06/10)", lambda w: detect_pieces_grid_occupancy(w, geom=geom)),
    ):
        tp = fp = fn = 0
        count_errs = []
        times_ms = []
        for items in splits.values():
            for photo, gt_corners, gt_fen in items:
                gt_board = fen_to_board(gt_fen)
                gt_pos = {(r, c) for r in range(BOARD_ROWS) for c in range(BOARD_COLS) if gt_board[r][c] is not None}
                warped, _, _ = warp_board(photo, gt_corners, geom=geom)
                t0 = time.perf_counter()
                dets = det_fn(warped)
                times_ms.append((time.perf_counter() - t0) * 1000.0)
                pred_pos = {(d.row, d.col) for d in dets}
                tp += len(gt_pos & pred_pos)
                fp += len(pred_pos - gt_pos)
                fn += len(gt_pos - pred_pos)
                count_errs.append(abs(len(pred_pos) - len(gt_pos)))
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-8)
        results[det_name] = {
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "count_mae": float(np.mean(count_errs)),
            "latency_ms": float(np.mean(times_ms)),
        }
    return results


def evaluate_recognizer_on_split(
    recognizer: BasePieceRecognizer,
    items: List[Tuple[np.ndarray, np.ndarray, str]],
    geom: BoardGeometry,
    use_rules: bool = False,
) -> Tuple[Dict[str, float], List[str], List[str]]:
    """Run end-to-end detection + recognition on a split and collect metrics & confusion pairs."""
    y_true: List[str] = []
    y_pred: List[str] = []
    exact_boards = 0
    count_errs = []
    latencies = []

    for photo, gt_corners, gt_fen in items:
        gt_board = fen_to_board(gt_fen)
        gt_total = sum(1 for r in range(BOARD_ROWS) for c in range(BOARD_COLS) if gt_board[r][c] is not None)

        t0 = time.perf_counter()
        warped, _, _ = warp_board(photo, gt_corners, geom=geom)
        dets = detect_pieces_hough(warped, geom=geom)
        probs = (
            np.vstack([recognizer.predict_proba(d.crop_bgr, color_hint=d.color_hint) for d in dets])
            if dets
            else np.zeros((0, len(PIECE_CLASSES)))
        )
        if use_rules:
            pred_board, _ = decode_with_xiangqi_rules(dets, probs)
        else:
            pred_board, _ = decode_greedy(dets, probs)
        latencies.append((time.perf_counter() - t0) * 1000.0)

        # Evaluate classification accuracy on all matched piece coordinates
        for d in dets:
            gt_code = gt_board[d.row][d.col]
            pr_code = pred_board[d.row][d.col]
            if gt_code is not None and pr_code is not None:
                y_true.append(gt_code)
                y_pred.append(pr_code)

        pred_fen = board_to_fen(pred_board)
        if pred_fen.split()[0] == gt_fen.split()[0]:
            exact_boards += 1
        count_errs.append(abs(len(dets) - gt_total))

    piece_acc = float(np.mean([a == b for a, b in zip(y_true, y_pred)])) if y_true else 0.0
    metrics = {
        "piece_acc": piece_acc,
        "exact_board_acc": exact_boards / max(len(items), 1),
        "count_mae": float(np.mean(count_errs)),
        "latency_ms": float(np.mean(latencies)),
    }
    return metrics, y_true, y_pred


def plot_comparison(rows: List[Dict[str, object]], out_path: Path) -> None:
    splits = list(dict.fromkeys(r["split"] for r in rows))
    methods = list(dict.fromkeys(r["method"] for r in rows))
    x = np.arange(len(splits))
    width = 0.8 / max(len(methods), 1)

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    for i, m in enumerate(methods):
        vals = [
            next(r["piece_acc"] for r in rows if r["method"] == m and r["split"] == sp) * 100.0
            for sp in splits
        ]
        bars = ax.bar(x + (i - (len(methods) - 1) / 2.0) * width, vals, width, label=m)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5)

    ax.set_ylabel("Piece Classification Accuracy (%)")
    ax.set_title("Xiangqi Piece Recognition Across Methods & Difficulty Splits")
    ax.set_xticks(x)
    ax.set_xticklabels(splits)
    ax.set_ylim(0, 112)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower left", fontsize=8.5, ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_confusion(y_true: List[str], y_pred: List[str], title: str, out_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=PIECE_CLASSES)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(np.arange(len(PIECE_CLASSES)))
    ax.set_yticks(np.arange(len(PIECE_CLASSES)))
    ax.set_xticklabels(PIECE_CLASSES)
    ax.set_yticklabels(PIECE_CLASSES)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title(title)
    for i in range(len(PIECE_CLASSES)):
        for j in range(len(PIECE_CLASSES)):
            if cm[i, j] > 0:
                color = "white" if cm[i, j] > cm.max() * 0.5 else "black"
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Xiangqi CV comparative experiments.")
    parser.add_argument("--boards-per-split", type=int, default=6, help="Number of test boards per difficulty split.")
    parser.add_argument("--samples-per-class", type=int, default=120, help="Augmented training samples per piece class.")
    parser.add_argument("--epochs", type=int, default=14, help="CNN training epochs.")
    args = parser.parse_args()

    out_dir = ROOT / "outputs"
    ckpt_dir = ROOT / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    geom = BoardGeometry(cell_size=80, margin=60)
    templates = load_reference_templates(ROOT / "data" / "raw" / "reference_pieces")
    splits = build_synthetic_benchmark(geom, boards_per_split=args.boards_per_split)

    # 1) Compare board auto-detection rate on Hard tilted split
    auto_ok = 0
    for photo, _, _ in splits["Hard (Tilt+Glare+Rot)"]:
        quad, _ = detect_board_corners_auto(photo)
        if quad is not None:
            auto_ok += 1
    print(f"[Board Auto-Detection] Hard tilted split success: {auto_ok}/{len(splits['Hard (Tilt+Glare+Rot)'])}")

    # 2) Compare Piece Detectors (Hough Circles vs. Grid Occupancy)
    print("\n=== Experiment 1: Piece Localization & Counting ===")
    det_stats = evaluate_detector(splits, geom)
    for name, st in det_stats.items():
        print(
            f"  {name:28s} | Prec={st['precision']*100:5.1f}% | Rec={st['recall']*100:5.1f}% "
            f"| F1={st['f1']*100:5.1f}% | Count MAE={st['count_mae']:.2f} | {st['latency_ms']:.1f} ms"
        )

    # 3) Build classical & CNN recognizers
    print("\n=== Training Lightweight CNN Models (Chap 12) ===")
    X_norot, y_norot = augment_piece_samples(templates, samples_per_class=args.samples_per_class, rotate_360=False, seed=42)
    cnn_norot = CNNPieceRecognizer(name="CNN (no-rot aug)")
    t0 = time.perf_counter()
    cnn_norot.fit(X_norot, y_norot, epochs=args.epochs)
    print(f"  Trained CNN (no-rot aug)  in {time.perf_counter()-t0:.1f}s | final train acc={cnn_norot.history['acc'][-1]*100:.1f}%")

    X_rot, y_rot = augment_piece_samples(templates, samples_per_class=args.samples_per_class, rotate_360=True, seed=43)
    cnn_rot = CNNPieceRecognizer(name="CNN (360-rot aug)")
    t0 = time.perf_counter()
    cnn_rot.fit(X_rot, y_rot, epochs=args.epochs)
    print(f"  Trained CNN (360-rot aug) in {time.perf_counter()-t0:.1f}s | final train acc={cnn_rot.history['acc'][-1]*100:.1f}%")
    cnn_rot.save(ckpt_dir / "xiangqi_cnn_rot360.pt")

    ncc_1 = NCCTemplateRecognizer(templates, num_angles=1)
    ncc_36 = NCCTemplateRecognizer(templates, num_angles=36)
    sift_rec = SIFTPieceRecognizer(templates)

    configs: List[Tuple[str, BasePieceRecognizer, bool]] = [
        ("NCC Upright (Chap 03)", ncc_1, False),
        ("NCC 36-Angle (Chap 03)", ncc_36, False),
        ("SIFT RatioTest (Chap 08)", sift_rec, False),
        ("CNN No-Rot (Chap 12)", cnn_norot, False),
        ("CNN 360-Rot (Chap 12)", cnn_rot, False),
        ("CNN 360-Rot + Rules", cnn_rot, True),
    ]

    print("\n=== Experiment 2: Piece Recognition & Full-Board FEN Accuracy ===")
    all_rows: List[Dict[str, object]] = []
    best_true: List[str] = []
    best_pred: List[str] = []

    for method_name, rec, use_rules in configs:
        for split_name, items in splits.items():
            m, yt, yp = evaluate_recognizer_on_split(rec, items, geom, use_rules=use_rules)
            all_rows.append({"method": method_name, "split": split_name, **m})
            print(
                f"  {method_name:25s} | {split_name:22s} | PieceAcc={m['piece_acc']*100:5.1f}% "
                f"| ExactFEN={m['exact_board_acc']*100:5.1f}% | MAE={m['count_mae']:.2f} | {m['latency_ms']:.0f}ms"
            )
            if method_name == "CNN 360-Rot + Rules":
                best_true.extend(yt)
                best_pred.extend(yp)

    # Save CSV summary
    csv_path = out_dir / "experiment_results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "split", "piece_acc", "exact_board_acc", "count_mae", "latency_ms"])
        writer.writeheader()
        writer.writerows(all_rows)

    # Save charts & sample visual
    plot_comparison(all_rows, out_dir / "method_comparison.png")
    if best_true:
        plot_confusion(best_true, best_pred, "Confusion Matrix: CNN (360-Rot) + Xiangqi Rules", out_dir / "confusion_matrix.png")

    sample_photo, sample_corners, _ = splits["Hard (Tilt+Glare+Rot)"][0]
    warped, _, _ = warp_board(sample_photo, sample_corners, geom=geom)
    dets = detect_pieces_hough(warped, geom=geom)
    probs = np.vstack([cnn_rot.predict_proba(d.crop_bgr, color_hint=d.color_hint) for d in dets])
    pred_board, _ = decode_with_xiangqi_rules(dets, probs)
    annotated = visualize_predictions(warped, dets, pred_board, geom=geom)

    # Create side-by-side figure: Input Tilted Photo | Rectified + Predictions
    h_target = annotated.shape[0]
    scale = h_target / sample_photo.shape[0]
    left = cv2.resize(sample_photo, (int(sample_photo.shape[1] * scale), h_target))
    combined = np.hstack([left, annotated])
    cv2.imwrite(str(out_dir / "sample_annotated_board.png"), combined)

    print(f"\n[DONE] Saved results to {out_dir}")


if __name__ == "__main__":
    main()
