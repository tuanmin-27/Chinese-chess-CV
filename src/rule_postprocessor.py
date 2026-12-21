"""Xiangqi rule-constrained global decoding via Linear Sum Assignment (improvement study)."""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from .piece_detector import DetectedPiece
from .xiangqi_constants import (
    CLASS_TO_IDX,
    MAX_PIECE_COUNTS,
    PIECE_CLASSES,
    empty_board,
    is_legal_position,
    piece_color,
)


def decode_greedy(
    detections: List[DetectedPiece],
    prob_matrix: np.ndarray,
) -> Tuple[List[List[Optional[str]]], List[str]]:
    """Baseline decoding: independently take argmax class per detected piece."""
    board = empty_board()
    preds: List[str] = []
    for det, probs in zip(detections, prob_matrix):
        code = PIECE_CLASSES[int(np.argmax(probs))]
        board[det.row][det.col] = code
        preds.append(code)
    return board, preds


def _is_board_flipped(detections: List[DetectedPiece]) -> bool:
    """Estimate if Red is at the top (rows 0..4) instead of the standard bottom (rows 5..9)."""
    red_rows = [d.row for d in detections if d.color_hint == "red"]
    black_rows = [d.row for d in detections if d.color_hint == "black"]
    if not red_rows or not black_rows:
        return False
    return float(np.mean(red_rows)) < float(np.mean(black_rows))


def decode_with_xiangqi_rules(
    detections: List[DetectedPiece],
    prob_matrix: np.ndarray,
    use_color_prior: bool = True,
    use_position_rules: bool = True,
    use_count_limits: bool = True,
    illegal_penalty: float = 12.0,
    color_mismatch_penalty: float = 4.0,
) -> Tuple[List[List[Optional[str]]], List[str]]:
    """Globally optimal maximum-likelihood decoding enforcing Xiangqi domain constraints.

    Formulates board decoding as a minimum-cost bipartite matching problem (Hungarian algorithm):
      - Rows: N detected pieces on the board (N <= 32).
      - Columns: 32 physical Xiangqi piece slots (1x K, 2x A/B/R/N/C, 5x P per color).
      - Cost(i, slot_c) = -log P(class=c | crop_i)
                          + color_mismatch_penalty (if RGB/Lab color disagrees)
                          + illegal_penalty (if position violates Palace / River rules)
    """
    n = len(detections)
    board = empty_board()
    if n == 0:
        return board, []

    eps = 1e-6
    adjusted_log_probs = np.log(np.clip(prob_matrix, eps, 1.0))

    # Automatically handle upside-down photos where Red sits at rows 0..4
    flipped = _is_board_flipped(detections)

    for i, det in enumerate(detections):
        r_check = (9 - det.row) if flipped else det.row
        c_check = (8 - det.col) if flipped else det.col
        for j, code in enumerate(PIECE_CLASSES):
            if use_color_prior:
                want_red = piece_color(code) == "red"
                # Confidence-weighted color mismatch penalty from Chap 10-11 RGB/Lab classifier
                if want_red and det.color_hint == "black":
                    adjusted_log_probs[i, j] -= color_mismatch_penalty * (1.0 - det.red_score)
                elif (not want_red) and det.color_hint == "red":
                    adjusted_log_probs[i, j] -= color_mismatch_penalty * det.red_score
            if use_position_rules:
                if not is_legal_position(code, r_check, c_check, strict_pawn=True):
                    adjusted_log_probs[i, j] -= illegal_penalty

    if not use_count_limits or n > 32:
        preds: List[str] = []
        for i, det in enumerate(detections):
            code = PIECE_CLASSES[int(np.argmax(adjusted_log_probs[i]))]
            board[det.row][det.col] = code
            preds.append(code)
        return board, preds

    # Build the 32 legal piece slots for global Hungarian assignment
    slot_classes: List[str] = []
    for code in PIECE_CLASSES:
        slot_classes.extend([code] * MAX_PIECE_COUNTS[code])

    cost_matrix = np.zeros((n, len(slot_classes)), dtype=np.float64)
    for col_idx, code in enumerate(slot_classes):
        class_idx = CLASS_TO_IDX[code]
        cost_matrix[:, col_idx] = -adjusted_log_probs[:, class_idx]

    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    preds = [""] * n
    for r_i, c_j in zip(row_ind, col_ind):
        code = slot_classes[c_j]
        preds[r_i] = code
        det = detections[r_i]
        board[det.row][det.col] = code

    return board, preds
