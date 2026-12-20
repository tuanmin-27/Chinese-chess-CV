"""Real-Board Comparative Benchmark on your 14 physical midgame photos (data/annotations/real_test_gt.csv).

Evaluates:
  1) 3 Piece Localization Detectors:
       - Circle Hough Transform (Chap 09)
       - Grid-Intersection Occupancy (Chap 06/10)
       - CIELAB + Distance-Transform Watershed (Chap 06-07 + 10-11)
  2) 6 Piece Recognition Pipelines across Easy / Medium / Hard real midgame photos:
       - NCC Upright (Chap 03)
       - NCC 36-Angle (Chap 03)
       - SIFT + Lowe's Ratio Test (Chap 08)
       - CNN No-Rot Aug (Chap 12)
       - CNN 360-Rot Aug (Chap 12, lighting-invariant CLAHE + R-G + Sobel input)
       - CNN 360-Rot + Xiangqi Rules (Hungarian optimal decoding)
       - Bonus: NCC 36-Angle + Xiangqi Rules

Generates report-ready artifacts in outputs/:
  - real_detector_results.csv
  - real_recognizer_results.csv
  - real_method_comparison.png
  - real_confusion_matrix.png
  - real_showcase_midgame.png  (side-by-side Easy / Medium / Hard best-move demo)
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
from src.move_advisor import suggest_best_move
from src.piece_detector import (
    DetectedPiece,
    detect_pieces_grid_occupancy,
    detect_pieces_hough,
    detect_pieces_lab_watershed,
)
from src.piece_recognizers import (
    BasePieceRecognizer,
    CNNPieceRecognizer,
    NCCTemplateRecognizer,
    SIFTPieceRecognizer,
)
from src.pipeline import visualize_predictions
from src.rule_postprocessor import decode_greedy, decode_with_xiangqi_rules
from src.synthetic_generator import augment_piece_samples
from src.xiangqi_constants import (
    BOARD_COLS,
    BOARD_ROWS,
    PIECE_CLASSES,
    board_to_fen,
    fen_to_board,
    piece_folder_name,
)


def load_real_templates(ref_dir: Path) -> Dict[str, List[np.ndarray]]:
    templates: Dict[str, List[np.ndarray]] = {}
    for code in PIECE_CLASSES:
        folder = ref_dir / piece_folder_name(code)
        imgs = [cv2.imread(str(p)) for p in sorted(folder.glob("*.png")) + sorted(folder.glob("*.jpg"))]
        imgs = [im for im in imgs if im is not None]
        if not imgs:
            raise FileNotFoundError(f"Missing real piece crops in {folder}")
        templates[code] = imgs
    return templates


def load_real_test_set(
    gt_csv: Path, img_dir: Path, geom: BoardGeometry
) -> Dict[str, List[Tuple[str, np.ndarray, np.ndarray, str, str]]]:
    """Load & auto-rectify all annotated real midgame boards, auto-orienting Red to bottom."""
    splits: Dict[str, List[Tuple[str, np.ndarray, np.ndarray, str, str]]] = {}
    with open(gt_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            fname = row["filename"].strip()
            split = row["split"].strip()
            gt_fen = row["fen"].strip()
            # Validate FEN immediately
            fen_to_board(gt_fen)

            raw_bgr = cv2.imread(str(img_dir / fname))
            if raw_bgr is None:
                raise FileNotFoundError(f"Missing test photo: {img_dir / fname}")

            quad, method = detect_board_corners_auto(raw_bgr)
            if quad is None:
                raise RuntimeError(f"Auto corner detection failed for {fname}")
            warped, _, _ = warp_board(
                raw_bgr,
                quad,
                geom=geom,
                board_padding_ratio=0.54,
                board_padding_y=0.40,
                auto_portrait=True,
            )
            dets = detect_pieces_lab_watershed(warped, geom=geom)
            red_rows = [d.row for d in dets if d.color_hint == "red"]
            blk_rows = [d.row for d in dets if d.color_hint == "black"]
            if red_rows and blk_rows and (sum(red_rows) / len(red_rows)) < (sum(blk_rows) / len(blk_rows)):
                warped = cv2.rotate(warped, cv2.ROTATE_180)

            splits.setdefault(split, []).append((fname, raw_bgr, warped, gt_fen, method))
    return splits


def evaluate_detectors_real(
    splits: Dict[str, List[Tuple[str, np.ndarray, np.ndarray, str, str]]],
    geom: BoardGeometry,
) -> List[Dict[str, object]]:
    detectors = [
        ("HoughCircles (Chap 09)", lambda w: detect_pieces_hough(w, geom=geom)),
        ("Grid-Occupancy (Chap 06/10)", lambda w: detect_pieces_grid_occupancy(w, geom=geom)),
        ("Lab + Watershed (Chap 06/10)", lambda w: detect_pieces_lab_watershed(w, geom=geom)),
    ]
    rows: List[Dict[str, object]] = []
    for det_name, det_fn in detectors:
        tp = fp = fn = color_ok = color_n = 0
        count_errs, times_ms = [], []
        for items in splits.values():
            for _, _, warped, gt_fen, _ in items:
                gt_board = fen_to_board(gt_fen)
                gt_pos = {(r, c) for r in range(BOARD_ROWS) for c in range(BOARD_COLS) if gt_board[r][c] is not None}
                t0 = time.perf_counter()
                dets = det_fn(warped)
                times_ms.append((time.perf_counter() - t0) * 1000.0)
                pred_pos = {(d.row, d.col) for d in dets}
                tp += len(gt_pos & pred_pos)
                fp += len(pred_pos - gt_pos)
                fn += len(gt_pos - pred_pos)
                count_errs.append(abs(len(pred_pos) - len(gt_pos)))
                for d in dets:
                    gt_code = gt_board[d.row][d.col]
                    if gt_code is not None:
                        color_n += 1
                        if (gt_code.isupper() and d.color_hint == "red") or (gt_code.islower() and d.color_hint == "black"):
                            color_ok += 1
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-8)
        rows.append({
            "detector": det_name,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "color_acc": color_ok / max(color_n, 1),
            "count_mae": float(np.mean(count_errs)),
            "latency_ms": float(np.mean(times_ms)),
        })
    return rows


def evaluate_recognizer_real(
    recognizer: BasePieceRecognizer,
    items: List[Tuple[str, np.ndarray, np.ndarray, str, str]],
    geom: BoardGeometry,
    use_rules: bool = False,
) -> Tuple[Dict[str, float], List[str], List[str]]:
    y_true, y_pred = [], []
    exact_boards = 0
    count_errs, latencies = [], []

    for _, _, warped, gt_fen, _ in items:
        gt_board = fen_to_board(gt_fen)
        gt_total = sum(1 for r in range(BOARD_ROWS) for c in range(BOARD_COLS) if gt_board[r][c] is not None)

        t0 = time.perf_counter()
        dets = detect_pieces_lab_watershed(warped, geom=geom)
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

        for d in dets:
            gt_code = gt_board[d.row][d.col]
            pr_code = pred_board[d.row][d.col]
            if gt_code is not None and pr_code is not None:
                y_true.append(gt_code)
                y_pred.append(pr_code)

        if board_to_fen(pred_board).split()[0] == gt_fen.split()[0]:
            exact_boards += 1
        count_errs.append(abs(len(dets) - gt_total))

    return (
        {
            "piece_acc": float(np.mean([a == b for a, b in zip(y_true, y_pred)])) if y_true else 0.0,
            "exact_board_acc": exact_boards / max(len(items), 1),
            "count_mae": float(np.mean(count_errs)),
            "latency_ms": float(np.mean(latencies)),
            "n_pieces": len(y_true),
        },
        y_true,
        y_pred,
    )


def plot_comparison(rows: List[Dict[str, object]], out_path: Path) -> None:
    splits = list(dict.fromkeys(r["split"] for r in rows))
    methods = list(dict.fromkeys(r["method"] for r in rows))
    x = np.arange(len(splits))
    width = 0.84 / max(len(methods), 1)

    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    for i, m in enumerate(methods):
        vals = [
            next(r["piece_acc"] for r in rows if r["method"] == m and r["split"] == sp) * 100.0
            for sp in splits
        ]
        bars = ax.bar(x + (i - (len(methods) - 1) / 2.0) * width, vals, width, label=m)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5)

    ax.set_ylabel("Piece Classification Accuracy (%)")
    ax.set_title("Real Home-Board Xiangqi Benchmark (14 Midgame Photos, 345 GT Pieces)")
    ax.set_xticks(x)
    ax.set_xticklabels(splits)
    ax.set_ylim(0, 114)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower left", fontsize=8.0, ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=170)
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
                col = "white" if cm[i, j] > cm.max() * 0.5 else "black"
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=col, fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real-board Xiangqi CV benchmark on 14 midgame photos.")
    parser.add_argument("--samples-per-class", type=int, default=180)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()

    out_dir = ROOT / "outputs"
    ckpt_dir = ROOT / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    geom = BoardGeometry(cell_size=80, margin=70)
    templates = load_real_templates(ROOT / "data" / "raw" / "reference_pieces")
    splits = load_real_test_set(
        ROOT / "data" / "annotations" / "real_test_gt.csv",
        ROOT / "data" / "raw" / "test_boards",
        geom,
    )
    total_boards = sum(len(v) for v in splits.values())
    print(f"[INFO] Loaded & auto-rectified {total_boards}/{total_boards} real midgame test boards!")

    print("\n=== Real-Board Experiment 1: Piece Localization & Color Classification ===")
    det_rows = evaluate_detectors_real(splits, geom)
    for r in det_rows:
        print(
            f"  {r['detector']:28s} | Prec={r['precision']*100:5.1f}% | Rec={r['recall']*100:5.1f}% "
            f"| F1={r['f1']*100:5.1f}% | Color={r['color_acc']*100:5.1f}% | MAE={r['count_mae']:.2f} | {r['latency_ms']:.1f}ms"
        )
    with open(out_dir / "real_detector_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(det_rows[0].keys()))
        w.writeheader()
        w.writerows(det_rows)

    print("\n=== Training Lighting-Invariant CNNs on Real Board Templates (Chap 12) ===")
    X_no, y_no = augment_piece_samples(templates, samples_per_class=args.samples_per_class, rotate_360=False, seed=42)
    cnn_norot = CNNPieceRecognizer(name="CNN No-Rot")
    t0 = time.perf_counter()
    cnn_norot.fit(X_no, y_no, epochs=args.epochs, batch_size=64, lr=2.5e-3)
    print(f"  CNN No-Rot  trained in {time.perf_counter()-t0:.1f}s | train acc={cnn_norot.history['acc'][-1]*100:.1f}%")

    X_rot, y_rot = augment_piece_samples(templates, samples_per_class=args.samples_per_class, rotate_360=True, seed=43)
    cnn_rot = CNNPieceRecognizer(name="CNN 360-Rot")
    t0 = time.perf_counter()
    cnn_rot.fit(X_rot, y_rot, epochs=args.epochs, batch_size=64, lr=2.5e-3)
    print(f"  CNN 360-Rot trained in {time.perf_counter()-t0:.1f}s | train acc={cnn_rot.history['acc'][-1]*100:.1f}%")
    cnn_rot.save(ckpt_dir / "xiangqi_cnn_rot360.pt")

    ncc_1 = NCCTemplateRecognizer(templates, num_angles=1)
    ncc_36 = NCCTemplateRecognizer(templates, num_angles=36)
    sift_rec = SIFTPieceRecognizer(templates)

    configs: List[Tuple[str, BasePieceRecognizer, bool]] = [
        ("NCC Upright (Chap 03)", ncc_1, False),
        ("NCC 36-Angle (Chap 03)", ncc_36, False),
        ("NCC 36-Angle + Rules", ncc_36, True),
        ("SIFT RatioTest (Chap 08)", sift_rec, False),
        ("CNN No-Rot (Chap 12)", cnn_norot, False),
        ("CNN 360-Rot (Chap 12)", cnn_rot, False),
        ("CNN 360-Rot + Rules", cnn_rot, True),
    ]

    print("\n=== Real-Board Experiment 2: Piece Recognition & Full-Board FEN Accuracy ===")
    rec_rows: List[Dict[str, object]] = []
    best_method_name = ""
    best_overall_acc = -1.0
    preds_by_method: Dict[str, Tuple[List[str], List[str]]] = {}

    for method_name, rec, use_rules in configs:
        all_yt, all_yp = [], []
        all_exact, all_boards = 0, 0
        for split_name in ("Easy", "Medium", "Hard"):
            items = splits.get(split_name, [])
            m, yt, yp = evaluate_recognizer_real(rec, items, geom, use_rules=use_rules)
            rec_rows.append({"method": method_name, "split": split_name, **m})
            all_yt.extend(yt)
            all_yp.extend(yp)
            all_exact += int(round(m["exact_board_acc"] * len(items)))
            all_boards += len(items)
            print(
                f"  {method_name:25s} | {split_name:6s} | PieceAcc={m['piece_acc']*100:5.1f}% "
                f"| ExactFEN={m['exact_board_acc']*100:5.1f}% | MAE={m['count_mae']:.2f} | {m['latency_ms']:.0f}ms"
            )
        overall_acc = float(np.mean([a == b for a, b in zip(all_yt, all_yp)])) if all_yt else 0.0
        rec_rows.append({
            "method": method_name,
            "split": "Overall",
            "piece_acc": overall_acc,
            "exact_board_acc": all_exact / max(all_boards, 1),
            "count_mae": float(np.mean([r["count_mae"] for r in rec_rows if r["method"] == method_name])),
            "latency_ms": float(np.mean([r["latency_ms"] for r in rec_rows if r["method"] == method_name])),
            "n_pieces": len(all_yt),
        })
        print(f"  >>> {method_name:21s} | OVERALL: PieceAcc={overall_acc*100:5.1f}% | ExactFEN={all_exact}/{all_boards}\n")
        preds_by_method[method_name] = (all_yt, all_yp)
        if overall_acc > best_overall_acc:
            best_overall_acc = overall_acc
            best_method_name = method_name

    with open(out_dir / "real_recognizer_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["method", "split", "piece_acc", "exact_board_acc", "count_mae", "latency_ms", "n_pieces"])
        w.writeheader()
        w.writerows(rec_rows)

    plot_comparison(rec_rows, out_dir / "real_method_comparison.png")
    bt, bp = preds_by_method[best_method_name]
    plot_confusion(bt, bp, f"Real-Board Confusion Matrix: {best_method_name} ({best_overall_acc*100:.1f}%)", out_dir / "real_confusion_matrix.png")

    # Build a 3-panel midgame showcase figure (Easy / Medium / Hard) using CNN 360-Rot + Rules + Best Move Arrow
    showcase_tiles = []
    for split_name in ("Easy", "Medium", "Hard"):
        fname, _, warped, _, _ = splits[split_name][0]
        dets = detect_pieces_lab_watershed(warped, geom=geom)
        probs = np.vstack([cnn_rot.predict_proba(d.crop_bgr, color_hint=d.color_hint) for d in dets])
        pred_board, _ = decode_with_xiangqi_rules(dets, probs)
        advice = suggest_best_move(pred_board, side="red", depth=3)
        vis = visualize_predictions(warped, dets, pred_board, geom=geom, move_advice=advice)
        cv2.putText(vis, f"{split_name}: {fname}", (10, vis.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        showcase_tiles.append(cv2.resize(vis, (420, 470)))
    cv2.imwrite(str(out_dir / "real_showcase_midgame.png"), np.hstack(showcase_tiles))
    print(f"[DONE] Best method: {best_method_name} ({best_overall_acc*100:.1f}%). Saved all figures to {out_dir}")


if __name__ == "__main__":
    main()
