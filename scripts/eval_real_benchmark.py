"""Official Real-Board Xiangqi CV Benchmark (14 physical midgame photos, 345 GT pieces).

Evaluates all four levels cleanly using cached model predictions:
  - Level 1: Board Detection Success Rate (gracefully handles detection failures)
  - Level 2: Piece Localization & Ink Color (3 detectors x Easy/Medium/Hard/Overall)
  - Level 3: Piece Classification on Matched Intersections (9 recognizer configs)
  - Level 4: End-to-End Piece Recognition (Precision/Recall/F1) & Full-Board Exact FEN
  - Full 2^3 (8-configuration) Xiangqi Rule Ablation on identical cached CNN probabilities
  - Stage-wise Warmed-Up Latency Benchmark (mean +- std across 14 boards)

Outputs official CSVs into results/real/ (or outputs/real/retrained/ when --retrain is used):
  - detector_results.csv
  - recognizer_results.csv
  - ablation_results.csv
  - latency_results.csv          (preserved untouched when --skip-latency is passed)
  - per_board_results.csv
  - piece_predictions.csv
  - error_analysis.csv
  - benchmark_metadata.json
And saves verified SIFT mismatch crops into outputs/real/error_crops/.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import scipy
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.board_rectifier import (
    BoardGeometry,
    auto_orient_warped_board,
    detect_board_corners_auto,
    warp_board,
)
from src.config import (
    CHECKPOINTS_DIR,
    RANDOM_SEED,
    REAL_BOARD_CFG,
    REAL_GT_CSV,
    REAL_OUTPUTS_DIR,
    REAL_REF_DIR,
    REAL_RESULTS_DIR,
    REAL_TEST_DIR,
    RETRAINED_CKPT_DIR,
)
from src.evaluation_metrics import BoardEvalRecord, aggregate_eval_records, evaluate_single_board
from src.move_advisor import suggest_best_move
from src.piece_detector import (
    DetectedPiece,
    detect_pieces_grid_occupancy,
    detect_pieces_hough,
    detect_pieces_lab_peaks,
)
from src.piece_recognizers import (
    BasePieceRecognizer,
    CNNPieceRecognizer,
    NCCTemplateRecognizer,
    SIFTPieceRecognizer,
    load_piece_templates,
)
from src.rule_postprocessor import decode_greedy, decode_with_xiangqi_rules
from src.synthetic_generator import augment_piece_samples
from src.xiangqi_constants import (
    BOARD_COLS,
    BOARD_ROWS,
    CLASS_TO_IDX,
    PIECE_CLASSES,
    empty_board,
    fen_to_board,
    piece_color,
)

SPLITS_ORDER = ("Easy", "Medium", "Hard")


@dataclass
class PreparedBoard:
    """Loaded test photo plus Level 1 detection/rectification outputs."""

    filename: str
    split: str
    gt_fen: str
    gt_board: List[List[Optional[str]]]
    raw_bgr: np.ndarray
    board_detected: bool
    corner_method: str
    quad: Optional[np.ndarray]
    warped_bgr: Optional[np.ndarray]
    H: Optional[np.ndarray]
    H_inv: Optional[np.ndarray]
    flipped_180: bool
    detections_lab: List[DetectedPiece]


def load_real_templates(ref_dir: Path = REAL_REF_DIR) -> Dict[str, List[np.ndarray]]:
    return load_piece_templates(ref_dir)


def load_real_test_set(
    gt_csv: Path, img_dir: Path, geom: BoardGeometry
) -> List[PreparedBoard]:
    """Load all annotated real boards and run Level 1 detection + rectification gracefully."""
    if not gt_csv.is_file():
        raise FileNotFoundError(f"Ground-truth annotation file not found: {gt_csv}")

    with open(gt_csv, newline="", encoding="utf-8") as f:
        gt_rows = list(csv.DictReader(f))

    missing = [r["filename"].strip() for r in gt_rows if not (img_dir / r["filename"].strip()).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)}/{len(gt_rows)} real test board image(s) in {img_dir} "
            f"(e.g. {missing[0]}). The 14 full-room photos are private and excluded from the public "
            f"Git repository. Place them in {img_dir} to reproduce the full 14-board real benchmark, "
            f"or run `python scripts/infer_board.py --image data/samples/medium_sample.jpg` or "
            f"`python scripts/run_experiments.py` out of the box."
        )

    boards: List[PreparedBoard] = []
    for row in gt_rows:
        fname = row["filename"].strip()
        split = row["split"].strip()
        gt_fen = row["fen"].strip()
        gt_board = fen_to_board(gt_fen)

        raw_bgr = cv2.imread(str(img_dir / fname))
        if raw_bgr is None:
            raise FileNotFoundError(f"Could not decode test photo: {img_dir / fname}")

        quad, corner_method = detect_board_corners_auto(raw_bgr)
        if quad is None:
            boards.append(
                PreparedBoard(
                    filename=fname,
                    split=split,
                    gt_fen=gt_fen,
                    gt_board=gt_board,
                    raw_bgr=raw_bgr,
                    board_detected=False,
                    corner_method="failed",
                    quad=None,
                    warped_bgr=None,
                    H=None,
                    H_inv=None,
                    flipped_180=False,
                    detections_lab=[],
                )
            )
            continue

        warped, H, H_inv = warp_board(
            raw_bgr,
            quad,
            geom=geom,
            board_padding_ratio=REAL_BOARD_CFG.padding_x,
            board_padding_y=REAL_BOARD_CFG.padding_y,
            auto_portrait=REAL_BOARD_CFG.auto_portrait,
        )
        warped, H, H_inv, dets, flipped = auto_orient_warped_board(
            warped, H, H_inv, geom, lambda img: detect_pieces_lab_peaks(img, geom=geom)
        )
        boards.append(
            PreparedBoard(
                filename=fname,
                split=split,
                gt_fen=gt_fen,
                gt_board=gt_board,
                raw_bgr=raw_bgr,
                board_detected=True,
                corner_method=corner_method,
                quad=quad,
                warped_bgr=warped,
                H=H,
                H_inv=H_inv,
                flipped_180=flipped,
                detections_lab=dets,
            )
        )
    return boards


def load_benchmark_cnns(
    ckpt_dir: Path,
    templates: Dict[str, List[np.ndarray]],
    samples_per_class: int,
    epochs: int,
    *,
    retrain: bool = False,
    seed: int = RANDOM_SEED,
) -> Tuple[CNNPieceRecognizer, CNNPieceRecognizer]:
    """Reuse the locked real 360-deg baseline & control, or retrain into checkpoints/retrained/."""
    if retrain:
        target_dir = ckpt_dir / "retrained"
        target_dir.mkdir(parents=True, exist_ok=True)
        no_path = target_dir / "xiangqi_cnn_real_norot.pt"
        rot_path = target_dir / "xiangqi_cnn_real_rot360.pt"

        print(f"[RETRAIN] Training fresh CNN No-Rot into {no_path} (preserving official baseline)")
        X_no, y_no = augment_piece_samples(templates, samples_per_class=samples_per_class, rotate_360=False, seed=seed)
        torch.manual_seed(seed)
        cnn_norot = CNNPieceRecognizer(name="CNN No-Rot")
        cnn_norot.fit(X_no, y_no, epochs=epochs, batch_size=64, lr=2.5e-3, seed=seed)
        cnn_norot.save(no_path)

        print(f"[RETRAIN] Training fresh CNN 360-Rot into {rot_path} (preserving official baseline)")
        X_rot, y_rot = augment_piece_samples(
            templates, samples_per_class=samples_per_class, rotate_360=True, seed=seed + 1
        )
        torch.manual_seed(seed + 1)
        cnn_rot = CNNPieceRecognizer(name="CNN 360-Rot")
        cnn_rot.fit(X_rot, y_rot, epochs=epochs, batch_size=64, lr=2.5e-3, seed=seed + 1)
        cnn_rot.save(rot_path)
        return cnn_norot, cnn_rot

    rot_path = ckpt_dir / "xiangqi_cnn_real_rot360.pt"
    no_path = ckpt_dir / "xiangqi_cnn_real_norot.pt"
    if not rot_path.is_file():
        raise FileNotFoundError(
            f"Missing {rot_path}. Restore the baseline or run python scripts/train_real_model.py."
        )
    cnn_rot = CNNPieceRecognizer.load(rot_path)
    if no_path.is_file():
        return CNNPieceRecognizer.load(no_path), cnn_rot

    print(f"[INFO] Training missing control model: {no_path}")
    X, y = augment_piece_samples(templates, samples_per_class=samples_per_class, rotate_360=False, seed=seed)
    torch.manual_seed(seed)
    cnn_norot = CNNPieceRecognizer(name="CNN No-Rot")
    cnn_norot.fit(X, y, epochs=epochs, batch_size=64, lr=2.5e-3, seed=seed)
    cnn_norot.save(no_path)
    return cnn_norot, cnn_rot


def evaluate_detectors_real(
    boards: Sequence[PreparedBoard], geom: BoardGeometry
) -> List[Dict[str, Any]]:
    """Level 2 benchmark: 3 classical detectors across Easy, Medium, Hard, and Overall."""
    detectors = [
        ("Grid-Occupancy (Chap 06/10)", lambda w: detect_pieces_grid_occupancy(w, geom=geom)),
        ("Circle Hough (Chap 09)", lambda w: detect_pieces_hough(w, geom=geom)),
        ("CIELAB + Dist-Transform Peaks (Chap 06-11)", lambda w: detect_pieces_lab_peaks(w, geom=geom)),
    ]
    rows: List[Dict[str, Any]] = []
    for det_name, det_fn in detectors:
        records_by_split: Dict[str, List[BoardEvalRecord]] = {s: [] for s in SPLITS_ORDER}
        all_records: List[BoardEvalRecord] = []
        for b in boards:
            if not b.board_detected or b.warped_bgr is None:
                rec, _ = evaluate_single_board(
                    b.gt_board, None, None, board_detected=False, filename=b.filename, split=b.split
                )
            else:
                dets = b.detections_lab if "CIELAB" in det_name else det_fn(b.warped_bgr)
                rec, _ = evaluate_single_board(
                    b.gt_board, empty_board(), dets, board_detected=True, filename=b.filename, split=b.split
                )
            records_by_split.setdefault(b.split, []).append(rec)
            all_records.append(rec)

        for sp_name, sp_recs in [(s, records_by_split[s]) for s in SPLITS_ORDER] + [("Overall", all_records)]:
            agg = aggregate_eval_records(sp_recs)
            rows.append(
                {
                    "detector": det_name,
                    "split": sp_name,
                    "n_boards": agg["n_boards"],
                    "boards_detected": agg["boards_detected"],
                    "board_detection_rate": agg["board_detection_rate"],
                    "gt_total": agg["gt_total"],
                    "pred_total": agg["pred_total"],
                    "tp": agg["tp"],
                    "fp": agg["fp"],
                    "fn": agg["fn"],
                    "precision": agg["precision"],
                    "recall": agg["recall"],
                    "f1": agg["f1"],
                    "color_correct": agg["color_correct"],
                    "color_total": agg["color_total"],
                    "color_acc": agg["color_acc"],
                    "count_mae": agg["count_mae"],
                }
            )
    return rows


def _cache_recognizer_probs(
    recognizer: BasePieceRecognizer, boards: Sequence[PreparedBoard]
) -> Dict[str, np.ndarray]:
    """Run recognizer.predict_proba() once per board and cache probability matrices."""
    cached: Dict[str, np.ndarray] = {}
    for b in boards:
        if not b.board_detected or not b.detections_lab:
            cached[b.filename] = np.zeros((0, len(PIECE_CLASSES)), dtype=np.float64)
        else:
            cached[b.filename] = np.vstack(
                [recognizer.predict_proba(d.crop_bgr, color_hint=d.color_hint) for d in b.detections_lab]
            )
    return cached


def _evaluate_decoded_config(
    method_name: str,
    boards: Sequence[PreparedBoard],
    cached_probs: Dict[str, np.ndarray],
    decode_fn: Callable[[List[DetectedPiece], np.ndarray], Tuple[List[List[Optional[str]]], List[str]]],
    *,
    collect_piece_rows: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, BoardEvalRecord], List[Dict[str, Any]]]:
    """Evaluate one (recognizer, decoder) configuration using cached probability matrices."""
    records_by_split: Dict[str, List[BoardEvalRecord]] = {s: [] for s in SPLITS_ORDER}
    all_records: List[BoardEvalRecord] = []
    rec_by_file: Dict[str, BoardEvalRecord] = {}
    piece_rows_all: List[Dict[str, Any]] = []

    for b in boards:
        if not b.board_detected:
            rec, p_rows = evaluate_single_board(
                b.gt_board, None, None, board_detected=False, filename=b.filename, split=b.split, method=method_name
            )
        else:
            probs = cached_probs[b.filename]
            pred_board, preds = decode_fn(b.detections_lab, probs)
            confs = {
                (d.row, d.col): float(probs[i, CLASS_TO_IDX[code]])
                for i, (d, code) in enumerate(zip(b.detections_lab, preds))
                if code in CLASS_TO_IDX
            }
            rec, p_rows = evaluate_single_board(
                b.gt_board,
                pred_board,
                b.detections_lab,
                board_detected=True,
                filename=b.filename,
                split=b.split,
                method=method_name,
                confidences=confs,
            )
        records_by_split.setdefault(b.split, []).append(rec)
        all_records.append(rec)
        rec_by_file[b.filename] = rec
        if collect_piece_rows:
            piece_rows_all.extend(p_rows)

    summary_rows: List[Dict[str, Any]] = []
    for sp_name, sp_recs in [(s, records_by_split[s]) for s in SPLITS_ORDER] + [("Overall", all_records)]:
        agg = aggregate_eval_records(sp_recs)
        summary_rows.append(
            {
                "method": method_name,
                "split": sp_name,
                "n_boards": agg["n_boards"],
                "boards_detected": agg["boards_detected"],
                "gt_total": agg["gt_total"],
                "pred_total": agg["pred_total"],
                "tp": agg["tp"],
                "fp": agg["fp"],
                "fn": agg["fn"],
                "cls_correct": agg["cls_correct"],
                "cls_total": agg["cls_total"],
                "matched_acc": agg["matched_acc"],
                "e2e_precision": agg["e2e_precision"],
                "e2e_recall": agg["e2e_recall"],
                "e2e_f1": agg["e2e_f1"],
                "exact_boards": agg["exact_boards"],
                "exact_board_rate": agg["exact_board_rate"],
                "count_mae": agg["count_mae"],
            }
        )
    return summary_rows, rec_by_file, piece_rows_all


def evaluate_rule_ablation(
    boards: Sequence[PreparedBoard],
    cnn_probs: Dict[str, np.ndarray],
) -> List[Dict[str, Any]]:
    """Full 2^3 (8-combination) rule ablation on identical cached CNN 360-Rot probabilities."""
    combos = [
        ("Raw CNN (no rules)", False, False, False),
        ("+ Color prior only", True, False, False),
        ("+ Position rules only", False, True, False),
        ("+ Count limits (Hungarian) only", False, False, True),
        ("+ Color + Position", True, True, False),
        ("+ Color + Count (Hungarian)", True, False, True),
        ("+ Position + Count (Hungarian)", False, True, True),
        ("+ All 3 (Full Xiangqi Rules)", True, True, True),
    ]
    rows: List[Dict[str, Any]] = []
    for label, use_col, use_pos, use_cnt in combos:
        if not (use_col or use_pos or use_cnt):
            dec_fn = decode_greedy
        else:
            def _make_dec(uc: bool, up: bool, un: bool):
                return lambda dets, probs: decode_with_xiangqi_rules(
                    dets, probs, use_color_prior=uc, use_position_rules=up, use_count_limits=un
                )
            dec_fn = _make_dec(use_col, use_pos, use_cnt)

        summary, _, _ = _evaluate_decoded_config(label, boards, cnn_probs, dec_fn)
        by_sp = {r["split"]: r for r in summary}
        ov = by_sp["Overall"]
        rows.append(
            {
                "config_label": label,
                "use_color_prior": use_col,
                "use_position_rules": use_pos,
                "use_count_limits": use_cnt,
                "easy_acc": by_sp["Easy"]["matched_acc"],
                "medium_acc": by_sp["Medium"]["matched_acc"],
                "hard_acc": by_sp["Hard"]["matched_acc"],
                "overall_acc": ov["matched_acc"],
                "e2e_precision": ov["e2e_precision"],
                "e2e_recall": ov["e2e_recall"],
                "e2e_f1": ov["e2e_f1"],
                "exact_boards": ov["exact_boards"],
                "exact_board_rate": ov["exact_board_rate"],
                "cls_correct": ov["cls_correct"],
                "cls_total": ov["cls_total"],
            }
        )
    return rows


def build_error_analysis(
    boards: Sequence[PreparedBoard],
    sift_probs: Dict[str, np.ndarray],
    crop_out_dir: Path,
) -> List[Dict[str, Any]]:
    """Audit every localization / classification error of SIFT + Rules and save mismatch crops."""
    crop_out_dir.mkdir(parents=True, exist_ok=True)
    # Manually inspected & visually verified notes for the 4 imperfect boards
    verified_notes = {
        ("easy_04.jpg", 0, 8): ("Rectification / Framing", "Top-right Chariot clipped by camera frame edge."),
        ("easy_04.jpg", 2, 6): ("Grid misalignment", "Frame-edge hull distortion shifted (2,6) n upward to (1,6)."),
        ("easy_04.jpg", 2, 7): ("Grid misalignment", "Frame-edge hull distortion shifted (2,7) c upward to (1,7)."),
        ("easy_04.jpg", 3, 8): ("Grid misalignment", "Frame-edge hull distortion shifted (3,8) p upward to (2,8)."),
        ("easy_04.jpg", 1, 6): ("Grid misalignment", "Shifted detection from (2,6) n landing on empty (1,6)."),
        ("easy_04.jpg", 1, 7): ("Grid misalignment", "Shifted detection from (2,7) c landing on empty (1,7)."),
        ("easy_04.jpg", 2, 8): ("Grid misalignment", "Shifted detection from (3,8) p landing on empty (2,8)."),
        ("hard_01.jpg", 2, 1): ("Missed detection", "Heavy cast shadow darkened Black Cannon below CIELAB L* floor."),
        ("hard_01.jpg", 6, 8): ("Grid misalignment", "Black Cannon (6,7) shifted right onto GT Red Soldier (6,8); SIFT read visible glyph 'c' accurately."),
        ("hard_01.jpg", 6, 7): ("Grid misalignment", "Black Cannon (6,7) shifted right onto (6,8)."),
        ("hard_01.jpg", 3, 8): ("Grid misalignment", "Black Soldier (3,8) shifted upward onto empty (2,8)."),
        ("hard_01.jpg", 2, 8): ("Grid misalignment", "Shifted detection from (3,8) p landing on empty (2,8)."),
        ("hard_01.jpg", 7, 6): ("Grid misalignment", "Red Horse (7,6) shifted right onto empty (7,7)."),
        ("hard_01.jpg", 7, 7): ("Grid misalignment", "Shifted detection from (7,6) N landing on empty (7,7)."),
        ("hard_01.jpg", 9, 4): ("Grid misalignment", "Red General (9,4) shifted right onto empty (9,5)."),
        ("hard_01.jpg", 9, 5): ("Grid misalignment", "Shifted detection from (9,4) K landing on empty (9,5)."),
        ("hard_02.jpg", 0, 5): ("Grid misalignment", "Row-0 right shift: (0,5) a shifted onto (0,6)."),
        ("hard_02.jpg", 0, 6): ("Grid misalignment", "Row-0 right shift: visible crop at (0,6) is Black Advisor (0,5); SIFT read 'a', Hungarian reassigned 'n' due to slot pressure."),
        ("hard_02.jpg", 0, 7): ("Grid misalignment", "Row-0 right shift: visible crop at (0,7) is Black Elephant (0,6); SIFT read visible glyph 'b' accurately."),
        ("hard_02.jpg", 0, 8): ("Grid misalignment", "Row-0 right shift: Black Chariot (0,7) shifted onto empty (0,8)."),
        ("hard_02.jpg", 2, 6): ("Grid misalignment", "Red Cannon (2,6) shifted right onto empty (2,7)."),
        ("hard_02.jpg", 2, 7): ("Grid misalignment", "Shifted detection from (2,6) C landing on empty (2,7)."),
        ("hard_02.jpg", 4, 4): ("Missed detection", "Shadowed central Black Cannon missed by chroma/luminance floor."),
        ("hard_02.jpg", 4, 6): ("Grid misalignment", "Black Soldier (4,6) shifted right onto empty (4,7)."),
        ("hard_02.jpg", 4, 7): ("Grid misalignment", "Shifted detection from (4,6) p landing on empty (4,7)."),
        ("hard_03.jpg", 6, 0): ("Missed detection", "Left border Red Soldier clipped / shifted outside snap radius."),
        ("hard_03.jpg", 6, 2): ("Grid misalignment", "Black Cannon (6,2) shifted left onto empty (6,1)."),
        ("hard_03.jpg", 6, 1): ("Grid misalignment", "Shifted detection from (6,2) c landing on empty (6,1)."),
        ("hard_03.jpg", 7, 1): ("Grid misalignment", "Red Horse (7,1) shifted left onto empty (7,0)."),
        ("hard_03.jpg", 7, 0): ("Grid misalignment", "Shifted detection from (7,1) N landing on empty (7,0)."),
    }

    error_rows: List[Dict[str, Any]] = []
    for b in boards:
        if not b.board_detected:
            for r in range(BOARD_ROWS):
                for c in range(BOARD_COLS):
                    if b.gt_board[r][c] is not None:
                        error_rows.append(
                            {
                                "filename": b.filename,
                                "split": b.split,
                                "row": r,
                                "col": c,
                                "ground_truth": b.gt_board[r][c],
                                "prediction": "",
                                "sift_raw_prediction": "",
                                "color_hint": "",
                                "error_type": "Rectification error",
                                "notes": "Automatic board corner detection failed.",
                            }
                        )
            continue

        probs = sift_probs[b.filename]
        pred_raw, _ = decode_greedy(b.detections_lab, probs)
        pred_rules, _ = decode_with_xiangqi_rules(b.detections_lab, probs)
        det_by_rc = {(d.row, d.col): d for d in b.detections_lab}

        for r in range(BOARD_ROWS):
            for c in range(BOARD_COLS):
                gt = b.gt_board[r][c]
                pr = pred_rules[r][c]
                pr_raw = pred_raw[r][c]
                if gt == pr:
                    continue
                det = det_by_rc.get((r, c))
                chint = det.color_hint if det is not None else ""
                if (b.filename, r, c) in verified_notes:
                    err_type, note = verified_notes[(b.filename, r, c)]
                elif gt is not None and pr is None:
                    err_type, note = "Missed detection", "Ground-truth piece not detected at this intersection."
                elif gt is None and pr is not None:
                    err_type, note = "False detection", "Predicted piece at an empty ground-truth intersection."
                elif gt is not None and pr is not None and piece_color(gt) != piece_color(pr):
                    err_type, note = "Color / Classification mismatch", "Predicted color differs from ground truth."
                else:
                    err_type, note = "Classification error", "Predicted class differs from ground truth."

                # Save matched-intersection mismatch crops for visual audit
                if gt is not None and pr is not None and det is not None:
                    crop_file = crop_out_dir / f"{Path(b.filename).stem}_r{r}_c{c}_gt-{gt}_raw-{pr_raw}_rules-{pr}.png"
                    cv2.imwrite(str(crop_file), det.crop_bgr)

                error_rows.append(
                    {
                        "filename": b.filename,
                        "split": b.split,
                        "row": r,
                        "col": c,
                        "ground_truth": gt or "",
                        "prediction": pr or "",
                        "sift_raw_prediction": pr_raw or "",
                        "color_hint": chint,
                        "error_type": err_type,
                        "notes": note,
                    }
                )
    return error_rows


def _time_stage(
    stage_name: str,
    boards: Sequence[PreparedBoard],
    fn: Callable[[PreparedBoard], Any],
    *,
    warmup_runs: int,
    timed_runs: int,
    warmup_single_board: bool = False,
) -> Dict[str, Any]:
    """Measure per-board runtime across multiple runs with warm-up and report mean +- std."""
    if warmup_single_board and boards:
        for _ in range(warmup_runs):
            fn(boards[0])
    else:
        for _ in range(warmup_runs):
            for b in boards:
                fn(b)

    per_run_board_ms: List[List[float]] = []
    for _ in range(timed_runs):
        run_ms: List[float] = []
        for b in boards:
            t0 = time.perf_counter()
            fn(b)
            run_ms.append((time.perf_counter() - t0) * 1000.0)
        per_run_board_ms.append(run_ms)

    arr = np.array(per_run_board_ms, dtype=np.float64)  # shape: (timed_runs, n_boards)
    board_means = np.mean(arr, axis=0)                  # mean latency for each of the 14 boards
    run_means = np.mean(arr, axis=1)                    # 14-board mean for each timed pass
    return {
        "stage": stage_name,
        "mean_ms": float(np.mean(board_means)),
        "std_across_boards_ms": float(np.std(board_means, ddof=1)) if len(board_means) > 1 else 0.0,
        "std_across_runs_ms": float(np.std(run_means, ddof=1)) if len(run_means) > 1 else 0.0,
        "min_board_ms": float(np.min(board_means)) if len(board_means) else 0.0,
        "max_board_ms": float(np.max(board_means)) if len(board_means) else 0.0,
        "warmup_runs": warmup_runs,
        "timed_runs": timed_runs,
        "n_boards": len(boards),
    }


def benchmark_latency_stages(
    boards: Sequence[PreparedBoard],
    geom: BoardGeometry,
    ncc_1: NCCTemplateRecognizer,
    ncc_36: NCCTemplateRecognizer,
    sift_rec: SIFTPieceRecognizer,
    cnn_rot: CNNPieceRecognizer,
    sift_probs: Dict[str, np.ndarray],
    cnn_probs: Dict[str, np.ndarray],
) -> List[Dict[str, Any]]:
    """Run warmed-up stage-wise + direct end-to-end latency protocol."""
    valid_boards = [b for b in boards if b.board_detected and b.warped_bgr is not None]

    # Pre-decoded boards for move recommendation benchmark
    sift_decoded = {
        b.filename: decode_with_xiangqi_rules(b.detections_lab, sift_probs[b.filename])[0]
        for b in valid_boards
    }

    def _run_complete_cv(b: PreparedBoard, rec: BasePieceRecognizer):
        quad, _ = detect_board_corners_auto(b.raw_bgr)
        if quad is None:
            return None
        warped, H, H_inv = warp_board(
            b.raw_bgr,
            quad,
            geom=geom,
            board_padding_ratio=REAL_BOARD_CFG.padding_x,
            board_padding_y=REAL_BOARD_CFG.padding_y,
            auto_portrait=REAL_BOARD_CFG.auto_portrait,
        )
        warped, H, H_inv, dets, _ = auto_orient_warped_board(
            warped, H, H_inv, geom, lambda img: detect_pieces_lab_peaks(img, geom=geom)
        )
        if not dets:
            return None
        probs = np.vstack([rec.predict_proba(d.crop_bgr, color_hint=d.color_hint) for d in dets])
        return decode_with_xiangqi_rules(dets, probs)

    specs = [
        ("Board detection (CIELAB hull)", boards, lambda b: detect_board_corners_auto(b.raw_bgr), 2, 5, False),
        (
            "Homography rectification",
            valid_boards,
            lambda b: warp_board(
                b.raw_bgr,
                b.quad,
                geom=geom,
                board_padding_ratio=REAL_BOARD_CFG.padding_x,
                board_padding_y=REAL_BOARD_CFG.padding_y,
                auto_portrait=REAL_BOARD_CFG.auto_portrait,
            ),
            2,
            5,
            False,
        ),
        (
            "Piece localization: Grid-Occupancy",
            valid_boards,
            lambda b: detect_pieces_grid_occupancy(b.warped_bgr, geom=geom),
            2,
            5,
            False,
        ),
        (
            "Piece localization: Circle Hough",
            valid_boards,
            lambda b: detect_pieces_hough(b.warped_bgr, geom=geom),
            2,
            5,
            False,
        ),
        (
            "Piece localization: CIELAB + Dist-Transform Peaks",
            valid_boards,
            lambda b: detect_pieces_lab_peaks(b.warped_bgr, geom=geom),
            2,
            5,
            False,
        ),
        (
            "Classifier: NCC Upright",
            valid_boards,
            lambda b: [ncc_1.predict_proba(d.crop_bgr, color_hint=d.color_hint) for d in b.detections_lab],
            2,
            5,
            False,
        ),
        (
            "Classifier: NCC 36-Angle",
            valid_boards,
            lambda b: [ncc_36.predict_proba(d.crop_bgr, color_hint=d.color_hint) for d in b.detections_lab],
            1,
            3,
            True,
        ),
        (
            "Classifier: SIFT + RatioTest",
            valid_boards,
            lambda b: [sift_rec.predict_proba(d.crop_bgr, color_hint=d.color_hint) for d in b.detections_lab],
            2,
            5,
            False,
        ),
        (
            "Classifier: CNN (360-Rot)",
            valid_boards,
            lambda b: [cnn_rot.predict_proba(d.crop_bgr, color_hint=d.color_hint) for d in b.detections_lab],
            2,
            5,
            False,
        ),
        (
            "Decoder: Greedy argmax",
            valid_boards,
            lambda b: decode_greedy(b.detections_lab, cnn_probs[b.filename]),
            5,
            50,
            False,
        ),
        (
            "Decoder: Hungarian Xiangqi rules",
            valid_boards,
            lambda b: decode_with_xiangqi_rules(b.detections_lab, cnn_probs[b.filename]),
            5,
            50,
            False,
        ),
        (
            "Complete CV pipeline (SIFT + Rules, direct E2E)",
            boards,
            lambda b: _run_complete_cv(b, sift_rec),
            2,
            5,
            False,
        ),
        (
            "Complete CV pipeline (CNN 360-Rot + Rules, direct E2E)",
            boards,
            lambda b: _run_complete_cv(b, cnn_rot),
            2,
            5,
            False,
        ),
        (
            "Move recommendation (Built-in AlphaBeta d=3)",
            valid_boards,
            lambda b: suggest_best_move(sift_decoded[b.filename], side="red", depth=3),
            1,
            3,
            True,
        ),
    ]

    rows: List[Dict[str, Any]] = []
    for stage_name, b_list, fn, wu, tr, wu_single in specs:
        res = _time_stage(stage_name, b_list, fn, warmup_runs=wu, timed_runs=tr, warmup_single_board=wu_single)
        print(
            f"  {stage_name:54s} | {res['mean_ms']:7.2f} +- {res['std_across_boards_ms']:6.2f} ms "
            f"(run std={res['std_across_runs_ms']:.2f} ms, {tr} runs)"
        )
        rows.append(res)
    return rows


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else ""


def main() -> None:
    parser = argparse.ArgumentParser(description="Run official 4-level real-board Xiangqi CV benchmark.")
    parser.add_argument("--samples-per-class", type=int, default=180)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Retrain CNN models into checkpoints/retrained/ and write CSVs into outputs/real/retrained/.",
    )
    parser.add_argument(
        "--skip-latency",
        action="store_true",
        help="Skip stage-wise latency benchmark (preserves existing latency_results.csv untouched).",
    )
    args = parser.parse_args()

    res_dir = (REAL_OUTPUTS_DIR / "retrained") if args.retrain else REAL_RESULTS_DIR
    crop_dir = REAL_OUTPUTS_DIR / ("retrained_error_crops" if args.retrain else "error_crops")
    res_dir.mkdir(parents=True, exist_ok=True)
    crop_dir.mkdir(parents=True, exist_ok=True)

    geom = BoardGeometry(cell_size=REAL_BOARD_CFG.cell_size, margin=REAL_BOARD_CFG.margin)
    templates = load_real_templates(REAL_REF_DIR)
    boards = load_real_test_set(REAL_GT_CSV, REAL_TEST_DIR, geom)

    detected_n = sum(1 for b in boards if b.board_detected)
    print(f"[LEVEL 1] Board Detection Success Rate: {detected_n}/{len(boards)} ({detected_n / len(boards) * 100:.1f}%)")

    # Level 2: Detectors
    print("\n=== Experiment 1 (Level 2): Piece Localization & Color Classification ===")
    det_rows = evaluate_detectors_real(boards, geom)
    for r in det_rows:
        if r["split"] == "Overall":
            print(
                f"  {r['detector']:42s} | TP={r['tp']:3d} FP={r['fp']:3d} FN={r['fn']:3d} "
                f"| P={r['precision']*100:5.1f}% R={r['recall']*100:5.1f}% F1={r['f1']*100:5.1f}% "
                f"| Color={r['color_acc']*100:5.1f}% | MAE={r['count_mae']:.2f}"
            )
    _write_csv(res_dir / "detector_results.csv", det_rows)

    # Load (or retrain) CNN models + initialize classical template recognizers
    cnn_norot, cnn_rot = load_benchmark_cnns(
        CHECKPOINTS_DIR,
        templates,
        args.samples_per_class,
        args.epochs,
        retrain=args.retrain,
        seed=args.seed,
    )
    ncc_1 = NCCTemplateRecognizer(templates, num_angles=1)
    ncc_36 = NCCTemplateRecognizer(templates, num_angles=36)
    sift_rec = SIFTPieceRecognizer(templates)

    # Cache predict_proba() once per recognizer across all 14 boards
    print("\n[INFO] Caching per-board recognizer probability matrices (1 pass per model)...")
    probs_ncc1 = _cache_recognizer_probs(ncc_1, boards)
    probs_ncc36 = _cache_recognizer_probs(ncc_36, boards)
    probs_sift = _cache_recognizer_probs(sift_rec, boards)
    probs_cnn_no = _cache_recognizer_probs(cnn_norot, boards)
    probs_cnn_rot = _cache_recognizer_probs(cnn_rot, boards)

    # Level 3 & 4: 9 Recognizer Configurations
    configs = [
        ("NCC Upright (Chap 03)", probs_ncc1, decode_greedy),
        ("NCC 36-Angle (Chap 03)", probs_ncc36, decode_greedy),
        ("NCC 36-Angle + Rules", probs_ncc36, decode_with_xiangqi_rules),
        ("SIFT + RatioTest (Chap 08)", probs_sift, decode_greedy),
        ("SIFT + Rules", probs_sift, decode_with_xiangqi_rules),
        ("CNN No-Rot (Chap 12)", probs_cnn_no, decode_greedy),
        ("CNN 360-Rot (Chap 12)", probs_cnn_rot, decode_greedy),
        (
            "CNN 360-Rot + Color",
            probs_cnn_rot,
            lambda d, p: decode_with_xiangqi_rules(d, p, use_color_prior=True, use_position_rules=False, use_count_limits=False),
        ),
        ("CNN 360-Rot + Rules", probs_cnn_rot, decode_with_xiangqi_rules),
    ]

    print("\n=== Experiment 2 (Levels 3 & 4): Piece Recognition & End-to-End Board Accuracy ===")
    rec_rows: List[Dict[str, Any]] = []
    piece_rows_all: List[Dict[str, Any]] = []
    per_board_by_method: Dict[str, Dict[str, BoardEvalRecord]] = {}

    for method_name, p_cache, dec_fn in configs:
        summary, by_file, p_rows = _evaluate_decoded_config(
            method_name, boards, p_cache, dec_fn, collect_piece_rows=True
        )
        rec_rows.extend(summary)
        per_board_by_method[method_name] = by_file
        piece_rows_all.extend(p_rows)
        ov = next(r for r in summary if r["split"] == "Overall")
        by_sp = {r["split"]: r for r in summary}
        print(
            f"  {method_name:28s} | Easy={by_sp['Easy']['matched_acc']*100:5.1f}% "
            f"Med={by_sp['Medium']['matched_acc']*100:5.1f}% Hard={by_sp['Hard']['matched_acc']*100:5.1f}% "
            f"| Matched={ov['matched_acc']*100:5.1f}% ({ov['cls_correct']}/{ov['cls_total']}) "
            f"| E2E-F1={ov['e2e_f1']*100:5.2f}% | Exact={ov['exact_boards']:2d}/{ov['n_boards']}"
        )

    _write_csv(res_dir / "recognizer_results.csv", rec_rows)
    _write_csv(res_dir / "piece_predictions.csv", piece_rows_all)

    # Experiment 3: Full 2^3 Ablation Study
    print("\n=== Experiment 3: Full 2^3 Xiangqi Rule Ablation (Cached CNN 360-Rot Probs) ===")
    ablation_rows = evaluate_rule_ablation(boards, probs_cnn_rot)
    for r in ablation_rows:
        flags = (
            ("Y" if r["use_color_prior"] else "-"),
            ("Y" if r["use_position_rules"] else "-"),
            ("Y" if r["use_count_limits"] else "-"),
        )
        print(
            f"  [{flags[0]} {flags[1]} {flags[2]}] {r['config_label']:32s} "
            f"| Matched={r['overall_acc']*100:5.2f}% ({r['cls_correct']}/{r['cls_total']}) "
            f"| E2E-F1={r['e2e_f1']*100:5.2f}% | Exact={r['exact_boards']}/14"
        )
    _write_csv(res_dir / "ablation_results.csv", ablation_rows)

    # Per-board summary CSV
    per_board_rows: List[Dict[str, Any]] = []
    for b in boards:
        r_sift = per_board_by_method["SIFT + Rules"][b.filename]
        r_cnn_no = per_board_by_method["CNN No-Rot (Chap 12)"][b.filename]
        r_cnn_raw = per_board_by_method["CNN 360-Rot (Chap 12)"][b.filename]
        r_cnn_rul = per_board_by_method["CNN 360-Rot + Rules"][b.filename]
        per_board_rows.append(
            {
                "filename": b.filename,
                "split": b.split,
                "board_detected": b.board_detected,
                "corner_method": b.corner_method,
                "flipped_180": b.flipped_180,
                "gt_count": r_sift.gt_count,
                "pred_count": r_sift.pred_count,
                "tp": r_sift.tp,
                "fp": r_sift.fp,
                "fn": r_sift.fn,
                "count_abs_err": r_sift.count_abs_err,
                "color_correct": r_sift.color_correct,
                "sift_rules_correct": r_sift.cls_correct,
                "sift_rules_exact": r_sift.exact_board,
                "cnn_norot_correct": r_cnn_no.cls_correct,
                "cnn_raw_correct": r_cnn_raw.cls_correct,
                "cnn_rules_correct": r_cnn_rul.cls_correct,
                "cnn_rules_exact": r_cnn_rul.exact_board,
            }
        )
    _write_csv(res_dir / "per_board_results.csv", per_board_rows)

    # Experiment 4: Error Analysis + 3 verified SIFT crop exports
    error_rows = build_error_analysis(boards, probs_sift, crop_dir)
    _write_csv(res_dir / "error_analysis.csv", error_rows)
    print(f"\n[INFO] Wrote {len(error_rows)} error records to {res_dir / 'error_analysis.csv'} and crops to {crop_dir}")

    # Stage-wise Latency Benchmark (optional skip preserves existing latency_results.csv)
    if args.skip_latency:
        print("\n[INFO] --skip-latency enabled: preserving existing latency_results.csv untouched.")
    else:
        print("\n=== Runtime Benchmark: Stage-Wise & Direct End-to-End Latency ===")
        latency_rows = benchmark_latency_stages(
            boards, geom, ncc_1, ncc_36, sift_rec, cnn_rot, probs_sift, probs_cnn_rot
        )
        _write_csv(res_dir / "latency_results.csv", latency_rows)

    # Save reproducible environment & hyperparameter metadata
    ckpt_base = RETRAINED_CKPT_DIR if args.retrain else CHECKPOINTS_DIR
    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "retrained_mode": args.retrain,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "torch_threads": int(torch.get_num_threads()),
        "opencv_version": cv2.__version__,
        "pytorch_version": torch.__version__,
        "scipy_version": scipy.__version__,
        "numpy_version": np.__version__,
        "real_board_cfg": {
            "cell_size": REAL_BOARD_CFG.cell_size,
            "margin": REAL_BOARD_CFG.margin,
            "padding_x": REAL_BOARD_CFG.padding_x,
            "padding_y": REAL_BOARD_CFG.padding_y,
            "auto_portrait": REAL_BOARD_CFG.auto_portrait,
        },
        "latency_measured_this_run": not args.skip_latency,
        "training_hyperparams" if args.retrain else "training_defaults_for_missing_control": {
            "samples_per_class": args.samples_per_class,
            "total_augmented_samples": args.samples_per_class * len(PIECE_CLASSES),
            "epochs": args.epochs,
            "batch_size": 64,
            "learning_rate": 2.5e-3,
            "seed": args.seed,
            "n_reference_templates": sum(len(v) for v in templates.values()),
            "n_reference_photos": 2,
        },
        "checkpoints": {
            "xiangqi_cnn_real_rot360.pt": _sha256_file(ckpt_base / "xiangqi_cnn_real_rot360.pt"),
            "xiangqi_cnn_real_norot.pt": _sha256_file(ckpt_base / "xiangqi_cnn_real_norot.pt"),
        },
    }
    with open(res_dir / "benchmark_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"\n[DONE] Official real benchmark complete. CSVs saved in {res_dir}")


if __name__ == "__main__":
    main()
