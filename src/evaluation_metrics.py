"""Four-level evaluation metrics for Xiangqi board recognition benchmarks.

Level 1: Board Detection Success Rate (board-level)
Level 2: Piece Localization & Ink Color (micro-averaged TP/FP/FN, Precision, Recall, F1, Color Acc; board-level Count MAE)
Level 3: Piece Classification on Matched Intersections (micro-averaged Acc_matched)
Level 4: End-to-End Piece Recognition & Full-Board Reconstruction (micro-averaged E2E P/R/F1; board-level Exact Board)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .xiangqi_constants import BOARD_COLS, BOARD_ROWS, board_to_fen, piece_color


def _safe_div(num: float, den: float) -> float:
    return float(num) / float(den) if den > 0 else 0.0


@dataclass(frozen=True)
class BoardEvalRecord:
    """Per-board evaluation counts across all four benchmark levels."""

    filename: str
    split: str
    board_detected: bool
    gt_count: int
    pred_count: int
    tp: int
    fp: int
    fn: int
    count_abs_err: int
    color_correct: int
    color_total: int
    cls_correct: int
    cls_total: int
    exact_board: bool


def evaluate_single_board(
    gt_board: Sequence[Sequence[Optional[str]]],
    pred_board: Optional[Sequence[Sequence[Optional[str]]]],
    detections: Optional[Sequence[Any]] = None,
    *,
    board_detected: bool = True,
    filename: str = "",
    split: str = "",
    method: str = "",
    confidences: Optional[Dict[Tuple[int, int], float]] = None,
) -> Tuple[BoardEvalRecord, List[Dict[str, Any]]]:
    """Evaluate one board across Levels 1-4 and return per-piece audit rows.

    Handles failed board detection (board_detected=False), empty boards, zero detections,
    and false-positive-only outputs safely without division by zero.
    """
    gt_pos = {
        (r, c)
        for r in range(BOARD_ROWS)
        for c in range(BOARD_COLS)
        if gt_board[r][c] is not None
    }
    gt_count = len(gt_pos)

    if not board_detected or pred_board is None:
        piece_rows = [
            {
                "filename": filename,
                "split": split,
                "method": method,
                "row": r,
                "col": c,
                "gt_code": gt_board[r][c],
                "predicted_code": "",
                "color_hint": "",
                "confidence": "",
                "matched": False,
                "correct": False,
            }
            for (r, c) in sorted(gt_pos)
        ]
        rec = BoardEvalRecord(
            filename=filename,
            split=split,
            board_detected=False,
            gt_count=gt_count,
            pred_count=0,
            tp=0,
            fp=0,
            fn=gt_count,
            count_abs_err=gt_count,
            color_correct=0,
            color_total=0,
            cls_correct=0,
            cls_total=0,
            exact_board=False,
        )
        return rec, piece_rows

    det_by_rc: Dict[Tuple[int, int], Any] = {}
    if detections is not None:
        for d in detections:
            det_by_rc[(int(d.row), int(d.col))] = d

    pred_pos = {
        (r, c)
        for r in range(BOARD_ROWS)
        for c in range(BOARD_COLS)
        if pred_board[r][c] is not None
    }
    # If detections were provided without a classified board (detector-only eval), use detections
    if not pred_pos and det_by_rc and all(
        pred_board[r][c] is None for r in range(BOARD_ROWS) for c in range(BOARD_COLS)
    ):
        pred_pos = set(det_by_rc.keys())

    matched_pos = gt_pos & pred_pos
    fp_pos = pred_pos - gt_pos
    fn_pos = gt_pos - pred_pos

    tp = len(matched_pos)
    fp = len(fp_pos)
    fn = len(fn_pos)
    pred_count = len(pred_pos)

    color_correct = 0
    color_total = 0
    cls_correct = 0
    cls_total = 0

    piece_rows: List[Dict[str, Any]] = []
    all_positions = sorted(gt_pos | pred_pos)
    for r, c in all_positions:
        gt_code = gt_board[r][c]
        pr_code = pred_board[r][c]
        det = det_by_rc.get((r, c))
        color_hint = det.color_hint if det is not None else (piece_color(pr_code) if pr_code else "")
        conf_val = confidences.get((r, c), "") if confidences is not None else ""

        is_matched = (r, c) in matched_pos
        is_correct = False
        if is_matched and gt_code is not None:
            color_total += 1
            if color_hint == piece_color(gt_code):
                color_correct += 1
            if pr_code is not None:
                cls_total += 1
                if pr_code == gt_code:
                    cls_correct += 1
                    is_correct = True

        piece_rows.append(
            {
                "filename": filename,
                "split": split,
                "method": method,
                "row": r,
                "col": c,
                "gt_code": gt_code or "",
                "predicted_code": pr_code or "",
                "color_hint": color_hint,
                "confidence": f"{conf_val:.6f}" if isinstance(conf_val, (int, float)) else "",
                "matched": is_matched,
                "correct": is_correct,
            }
        )

    exact_board = board_to_fen(pred_board).split()[0] == board_to_fen(gt_board).split()[0]
    rec = BoardEvalRecord(
        filename=filename,
        split=split,
        board_detected=True,
        gt_count=gt_count,
        pred_count=pred_count,
        tp=tp,
        fp=fp,
        fn=fn,
        count_abs_err=abs(pred_count - gt_count),
        color_correct=color_correct,
        color_total=color_total,
        cls_correct=cls_correct,
        cls_total=cls_total,
        exact_board=exact_board,
    )
    return rec, piece_rows


def aggregate_eval_records(records: Sequence[BoardEvalRecord]) -> Dict[str, Any]:
    """Aggregate per-board records strictly by unit (piece-level vs. board-level).

    Piece-level metrics (Precision, Recall, F1, Color Acc, Matched Acc, E2E P/R/F1)
    aggregate raw counts across all pieces. Board-level metrics (Board Detection Rate,
    Count MAE, Exact Board Rate) average directly over all boards.
    """
    n_boards = len(records)
    boards_detected = sum(1 for r in records if r.board_detected)
    gt_total = sum(r.gt_count for r in records)
    pred_total = sum(r.pred_count for r in records)
    tp = sum(r.tp for r in records)
    fp = sum(r.fp for r in records)
    fn = sum(r.fn for r in records)
    color_correct = sum(r.color_correct for r in records)
    color_total = sum(r.color_total for r in records)
    cls_correct = sum(r.cls_correct for r in records)
    cls_total = sum(r.cls_total for r in records)
    exact_boards = sum(1 for r in records if r.exact_board)
    total_abs_err = sum(r.count_abs_err for r in records)

    loc_prec = _safe_div(tp, pred_total)
    loc_rec = _safe_div(tp, gt_total)
    loc_f1 = _safe_div(2 * tp, pred_total + gt_total)

    e2e_tp = cls_correct
    e2e_prec = _safe_div(e2e_tp, pred_total)
    e2e_rec = _safe_div(e2e_tp, gt_total)
    e2e_f1 = _safe_div(2 * e2e_tp, pred_total + gt_total)

    return {
        "n_boards": n_boards,
        "boards_detected": boards_detected,
        "board_detection_rate": _safe_div(boards_detected, n_boards),
        "gt_total": gt_total,
        "pred_total": pred_total,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": loc_prec,
        "recall": loc_rec,
        "f1": loc_f1,
        "color_correct": color_correct,
        "color_total": color_total,
        "color_acc": _safe_div(color_correct, color_total),
        "count_mae": _safe_div(total_abs_err, n_boards),
        "cls_correct": cls_correct,
        "cls_total": cls_total,
        "matched_acc": _safe_div(cls_correct, cls_total),
        "e2e_tp": e2e_tp,
        "e2e_precision": e2e_prec,
        "e2e_recall": e2e_rec,
        "e2e_f1": e2e_f1,
        "exact_boards": exact_boards,
        "exact_board_rate": _safe_div(exact_boards, n_boards),
    }
