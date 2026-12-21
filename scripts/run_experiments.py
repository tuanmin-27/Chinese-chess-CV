"""Synthetic Xiangqi comparative benchmark (NCC vs. SIFT vs. CNN vs. +Xiangqi Rules).

Uses synthetic piece templates by default so results are completely isolated from
data/raw/reference_pieces/ and never overwrite real-board checkpoints or results.
Pass `--use-real-templates` to run cross-domain evaluation (real templates tested on
synthetic boards with different calligraphy and appearance).

Generates:
  - results/synthetic/experiment_results.csv (or cross_domain_results.csv)
  - outputs/synthetic/method_comparison.png
  - outputs/synthetic/confusion_matrix.png
  - outputs/synthetic/sample_annotated_board.png
  - checkpoints/xiangqi_cnn_synthetic.pt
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
import torch
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.board_rectifier import BoardGeometry, detect_board_corners_auto, warp_board
from src.config import (
    RANDOM_SEED,
    REAL_REF_DIR,
    SYNTH_BOARD_CFG,
    SYNTH_CNN_CKPT,
    SYNTH_OUTPUTS_DIR,
    SYNTH_RESULTS_DIR,
)
from src.evaluation_metrics import aggregate_eval_records, evaluate_single_board
from src.piece_detector import detect_pieces_grid_occupancy, detect_pieces_hough
from src.piece_recognizers import (
    BasePieceRecognizer,
    CNNPieceRecognizer,
    NCCTemplateRecognizer,
    SIFTPieceRecognizer,
    load_piece_templates,
)
from src.pipeline import visualize_predictions
from src.rule_postprocessor import decode_greedy, decode_with_xiangqi_rules
from src.synthetic_generator import (
    augment_piece_samples,
    random_legal_board,
    render_piece_disc,
    render_synthetic_board_photo,
)
from src.xiangqi_constants import PIECE_CLASSES, empty_board, fen_to_board


def load_benchmark_templates(
    use_real_templates: bool = False, ref_dir: Path = REAL_REF_DIR
) -> Dict[str, List[np.ndarray]]:
    """Return synthetic piece templates by default; load real templates only for cross-domain tests."""
    if use_real_templates:
        print(f"[INFO] Cross-domain mode: loading REAL piece templates from {ref_dir}")
        return load_piece_templates(ref_dir)

    print("[INFO] Using synthetic Xiangqi piece templates (isolated from data/raw/reference_pieces).")
    return {code: [render_piece_disc(code, diameter=64, angle_deg=0.0)] for code in PIECE_CLASSES}


def build_synthetic_benchmark(
    geom: BoardGeometry, boards_per_split: int = 6, seed: int = 123
) -> Dict[str, List[Tuple[str, np.ndarray, np.ndarray, str]]]:
    """Create 3 structured synthetic evaluation splits mirroring real-world conditions."""
    splits: Dict[str, List[Tuple[str, np.ndarray, np.ndarray, str]]] = {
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
            splits[name].append((f"{name.split()[0].lower()}_{b + 1:02d}", photo, grid_corners, fen))
            idx += 1
    return splits


def evaluate_detector(
    splits: Dict[str, List[Tuple[str, np.ndarray, np.ndarray, str]]], geom: BoardGeometry
) -> Dict[str, Dict[str, float]]:
    """Compare Circle Hough Transform (Chap 09) vs. Grid Occupancy detector on localization & counting."""
    results: Dict[str, Dict[str, float]] = {}
    for det_name, det_fn in (
        ("HoughCircles (Chap 09)", lambda w: detect_pieces_hough(w, geom=geom)),
        ("Grid-Occupancy (Chap 06/10)", lambda w: detect_pieces_grid_occupancy(w, geom=geom)),
    ):
        records = []
        times_ms = []
        for split_name, items in splits.items():
            for fname, photo, gt_corners, gt_fen in items:
                gt_board = fen_to_board(gt_fen)
                warped, _, _ = warp_board(
                    photo,
                    gt_corners,
                    geom=geom,
                    board_padding_ratio=SYNTH_BOARD_CFG.padding_x,
                    board_padding_y=SYNTH_BOARD_CFG.padding_y,
                    auto_portrait=SYNTH_BOARD_CFG.auto_portrait,
                )
                t0 = time.perf_counter()
                dets = det_fn(warped)
                times_ms.append((time.perf_counter() - t0) * 1000.0)
                rec, _ = evaluate_single_board(
                    gt_board, empty_board(), dets, board_detected=True, filename=fname, split=split_name
                )
                records.append(rec)
        agg = aggregate_eval_records(records)
        agg["latency_ms"] = float(np.mean(times_ms)) if times_ms else 0.0
        results[det_name] = agg
    return results


def evaluate_recognizer_on_split(
    recognizer: BasePieceRecognizer,
    split_name: str,
    items: List[Tuple[str, np.ndarray, np.ndarray, str]],
    geom: BoardGeometry,
    use_rules: bool = False,
) -> Tuple[Dict[str, float], List[str], List[str], List[object], List[float]]:
    """Run end-to-end detection + recognition on a synthetic split and collect 4-level metrics."""
    y_true: List[str] = []
    y_pred: List[str] = []
    records = []
    latencies: List[float] = []

    for fname, photo, gt_corners, gt_fen in items:
        gt_board = fen_to_board(gt_fen)

        t0 = time.perf_counter()
        warped, _, _ = warp_board(
            photo,
            gt_corners,
            geom=geom,
            board_padding_ratio=SYNTH_BOARD_CFG.padding_x,
            board_padding_y=SYNTH_BOARD_CFG.padding_y,
            auto_portrait=SYNTH_BOARD_CFG.auto_portrait,
        )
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

        rec, piece_rows = evaluate_single_board(
            gt_board, pred_board, dets, board_detected=True, filename=fname, split=split_name
        )
        records.append(rec)
        for pr in piece_rows:
            if pr["matched"] and pr["gt_code"] and pr["predicted_code"]:
                y_true.append(pr["gt_code"])
                y_pred.append(pr["predicted_code"])

    agg = aggregate_eval_records(records)
    metrics = {
        "piece_acc": agg["matched_acc"],
        "e2e_f1": agg["e2e_f1"],
        "exact_board_acc": agg["exact_board_rate"],
        "count_mae": agg["count_mae"],
        "latency_ms": float(np.mean(latencies)) if latencies else 0.0,
        "n_pieces": agg["cls_total"],
    }
    return metrics, y_true, y_pred, records, latencies


def plot_comparison(rows: List[Dict[str, object]], out_path: Path, title_suffix: str = "") -> None:
    splits = list(dict.fromkeys(r["split"] for r in rows))
    methods = list(dict.fromkeys(r["method"] for r in rows))
    x = np.arange(len(splits))
    width = 0.8 / max(len(methods), 1)

    fig, ax = plt.subplots(figsize=(11.0, 5.6))
    for i, m in enumerate(methods):
        vals = [
            next(r["piece_acc"] for r in rows if r["method"] == m and r["split"] == sp) * 100.0
            for sp in splits
        ]
        bars = ax.bar(x + (i - (len(methods) - 1) / 2.0) * width, vals, width, label=m)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5)

    ax.set_ylabel("Matched Piece Classification Accuracy (%)")
    ax.set_title(f"Synthetic Xiangqi Benchmark{title_suffix}")
    ax.set_xticks(x)
    ax.set_xticklabels(splits)
    ax.set_ylim(0, 114)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), fontsize=8.5, ncol=3, frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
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
    parser = argparse.ArgumentParser(description="Run synthetic Xiangqi CV comparative experiments.")
    parser.add_argument("--boards-per-split", type=int, default=6, help="Number of test boards per difficulty split.")
    parser.add_argument("--samples-per-class", type=int, default=120, help="Augmented training samples per piece class.")
    parser.add_argument("--epochs", type=int, default=14, help="CNN training epochs.")
    parser.add_argument(
        "--use-real-templates",
        action="store_true",
        help="Cross-domain evaluation: use real board templates against synthetic boards.",
    )
    parser.add_argument("--ref-dir", type=Path, default=REAL_REF_DIR)
    args = parser.parse_args()

    out_dir = SYNTH_OUTPUTS_DIR / ("cross_domain" if args.use_real_templates else "")
    res_dir = SYNTH_RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    SYNTH_CNN_CKPT.parent.mkdir(parents=True, exist_ok=True)

    geom = BoardGeometry(cell_size=SYNTH_BOARD_CFG.cell_size, margin=SYNTH_BOARD_CFG.margin)
    templates = load_benchmark_templates(use_real_templates=args.use_real_templates, ref_dir=args.ref_dir)
    splits = build_synthetic_benchmark(geom, boards_per_split=args.boards_per_split)

    # 1) Board auto-detection rate on Hard tilted split
    auto_ok = 0
    for _, photo, _, _ in splits["Hard (Tilt+Glare+Rot)"]:
        quad, _ = detect_board_corners_auto(photo)
        if quad is not None:
            auto_ok += 1
    print(f"[Board Auto-Detection] Hard tilted split success: {auto_ok}/{len(splits['Hard (Tilt+Glare+Rot)'])}")

    # 2) Piece Detectors (Hough Circles vs. Grid Occupancy)
    print("\n=== Synthetic Experiment 1: Piece Localization & Counting ===")
    det_stats = evaluate_detector(splits, geom)
    for name, st in det_stats.items():
        print(
            f"  {name:28s} | Prec={st['precision']*100:5.1f}% | Rec={st['recall']*100:5.1f}% "
            f"| F1={st['f1']*100:5.1f}% | Count MAE={st['count_mae']:.2f} | {st['latency_ms']:.1f} ms"
        )

    # 3) Train classical & CNN recognizers with deterministic seeds
    print("\n=== Training Lightweight CNN Models (Chap 12, Synthetic) ===")
    X_norot, y_norot = augment_piece_samples(
        templates, samples_per_class=args.samples_per_class, rotate_360=False, seed=RANDOM_SEED
    )
    torch.manual_seed(RANDOM_SEED)
    cnn_norot = CNNPieceRecognizer(name="CNN (no-rot aug)")
    t0 = time.perf_counter()
    cnn_norot.fit(X_norot, y_norot, epochs=args.epochs, seed=RANDOM_SEED)
    print(f"  Trained CNN (no-rot aug)  in {time.perf_counter()-t0:.1f}s | final train acc={cnn_norot.history['acc'][-1]*100:.1f}%")

    X_rot, y_rot = augment_piece_samples(
        templates, samples_per_class=args.samples_per_class, rotate_360=True, seed=RANDOM_SEED + 1
    )
    torch.manual_seed(RANDOM_SEED + 1)
    cnn_rot = CNNPieceRecognizer(name="CNN (360-rot aug)")
    t0 = time.perf_counter()
    cnn_rot.fit(X_rot, y_rot, epochs=args.epochs, seed=RANDOM_SEED + 1)
    print(f"  Trained CNN (360-rot aug) in {time.perf_counter()-t0:.1f}s | final train acc={cnn_rot.history['acc'][-1]*100:.1f}%")
    if not args.use_real_templates:
        cnn_rot.save(SYNTH_CNN_CKPT)

    ncc_1 = NCCTemplateRecognizer(templates, num_angles=1)
    ncc_36 = NCCTemplateRecognizer(templates, num_angles=36)
    sift_rec = SIFTPieceRecognizer(templates)

    configs: List[Tuple[str, BasePieceRecognizer, bool]] = [
        ("NCC Upright (Chap 03)", ncc_1, False),
        ("NCC 36-Angle (Chap 03)", ncc_36, False),
        ("SIFT RatioTest (Chap 08)", sift_rec, False),
        ("SIFT + Rules", sift_rec, True),
        ("CNN No-Rot (Chap 12)", cnn_norot, False),
        ("CNN 360-Rot (Chap 12)", cnn_rot, False),
        ("CNN 360-Rot + Rules", cnn_rot, True),
    ]

    print("\n=== Synthetic Experiment 2: Piece Recognition & Full-Board FEN Accuracy ===")
    all_rows: List[Dict[str, object]] = []
    best_true: List[str] = []
    best_pred: List[str] = []

    for method_name, rec, use_rules in configs:
        all_records = []
        all_latencies: List[float] = []
        for split_name, items in splits.items():
            m, yt, yp, recs, lats = evaluate_recognizer_on_split(rec, split_name, items, geom, use_rules=use_rules)
            all_rows.append({"method": method_name, "split": split_name, **m})
            all_records.extend(recs)
            all_latencies.extend(lats)
            print(
                f"  {method_name:25s} | {split_name:22s} | Acc={m['piece_acc']*100:5.1f}% "
                f"| E2E-F1={m['e2e_f1']*100:5.1f}% | ExactFEN={m['exact_board_acc']*100:5.1f}% "
                f"| MAE={m['count_mae']:.2f} | {m['latency_ms']:.0f}ms"
            )
            if method_name == "CNN 360-Rot + Rules":
                best_true.extend(yt)
                best_pred.extend(yp)
        agg = aggregate_eval_records(all_records)
        all_rows.append({
            "method": method_name,
            "split": "Overall",
            "piece_acc": agg["matched_acc"],
            "e2e_f1": agg["e2e_f1"],
            "exact_board_acc": agg["exact_board_rate"],
            "count_mae": agg["count_mae"],
            "latency_ms": float(np.mean(all_latencies)) if all_latencies else 0.0,
            "n_pieces": agg["cls_total"],
        })
        print(
            f"  >>> {method_name:21s} | OVERALL: Acc={agg['matched_acc']*100:5.1f}% "
            f"| E2E-F1={agg['e2e_f1']*100:5.1f}% | ExactFEN={agg['exact_boards']}/{agg['n_boards']}\n"
        )

    csv_name = "cross_domain_results.csv" if args.use_real_templates else "experiment_results.csv"
    csv_path = res_dir / csv_name
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["method", "split", "piece_acc", "e2e_f1", "exact_board_acc", "count_mae", "latency_ms", "n_pieces"],
        )
        writer.writeheader()
        writer.writerows(all_rows)

    suffix = " (Cross-Domain: Real Templates)" if args.use_real_templates else " (Synthetic Templates)"
    plot_comparison(all_rows, out_dir / "method_comparison.png", title_suffix=suffix)
    if best_true:
        plot_confusion(best_true, best_pred, f"Confusion Matrix: CNN (360-Rot) + Rules{suffix}", out_dir / "confusion_matrix.png")

    _, sample_photo, sample_corners, _ = splits["Hard (Tilt+Glare+Rot)"][0]
    warped, _, _ = warp_board(
        sample_photo,
        sample_corners,
        geom=geom,
        board_padding_ratio=SYNTH_BOARD_CFG.padding_x,
        board_padding_y=SYNTH_BOARD_CFG.padding_y,
        auto_portrait=SYNTH_BOARD_CFG.auto_portrait,
    )
    dets = detect_pieces_hough(warped, geom=geom)
    probs = np.vstack([cnn_rot.predict_proba(d.crop_bgr, color_hint=d.color_hint) for d in dets])
    pred_board, _ = decode_with_xiangqi_rules(dets, probs)
    annotated = visualize_predictions(warped, dets, pred_board, geom=geom)

    h_target = annotated.shape[0]
    scale = h_target / sample_photo.shape[0]
    left = cv2.resize(sample_photo, (int(sample_photo.shape[1] * scale), h_target))
    combined = np.hstack([left, annotated])
    cv2.imwrite(str(out_dir / "sample_annotated_board.png"), combined)

    print(f"\n[DONE] Saved CSV to {csv_path} and figures to {out_dir}")


if __name__ == "__main__":
    main()
