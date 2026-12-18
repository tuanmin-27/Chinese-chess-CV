"""End-to-end Xiangqi Board Recognition, Counting & Visualization Pipeline."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .board_rectifier import (
    BoardGeometry,
    detect_board_corners_auto,
    select_corners_interactive,
    warp_board,
)
from .piece_detector import (
    DetectedPiece,
    detect_pieces_grid_occupancy,
    detect_pieces_hough,
)
from .piece_recognizers import BasePieceRecognizer
from .rule_postprocessor import decode_greedy, decode_with_xiangqi_rules
from .xiangqi_constants import (
    BOARD_COLS,
    BOARD_ROWS,
    PIECE_CLASSES,
    board_to_fen,
    count_pieces,
    piece_color,
)


@dataclass
class PipelineResult:
    """Outputs of running the full board-to-FEN pipeline on a single photo."""

    warped_bgr: np.ndarray
    annotated_bgr: np.ndarray
    corners: np.ndarray
    corner_method: str
    detections: List[DetectedPiece]
    prob_matrix: np.ndarray
    board: List[List[Optional[str]]]
    fen: str
    piece_counts: Dict[str, int]
    latency_ms: float


def visualize_predictions(
    warped_bgr: np.ndarray,
    detections: List[DetectedPiece],
    board: List[List[Optional[str]]],
    geom: Optional[BoardGeometry] = None,
    move_arrow: Optional[Tuple[Tuple[int, int], Tuple[int, int]]] = None,
) -> np.ndarray:
    """Draw detected discs, predicted piece codes, counts banner, and optional best-move arrow."""
    geom = geom or BoardGeometry()
    vis = warped_bgr.copy()

    # Lightly mark 9x10 grid intersections
    for r in range(BOARD_ROWS):
        for c in range(BOARD_COLS):
            gx, gy = geom.intersection_xy(r, c)
            cv2.circle(vis, (int(gx), int(gy)), 2, (0, 210, 0), -1)

    for det in detections:
        code = board[det.row][det.col]
        if code is None:
            continue
        is_red = piece_color(code) == "red"
        ring_color = (40, 40, 235) if is_red else (220, 140, 20)
        cx, cy, r = int(round(det.cx)), int(round(det.cy)), int(round(det.radius))
        cv2.circle(vis, (cx, cy), r, ring_color, 2)
        # Draw compact badge on upper-right rim so the Chinese glyph remains clearly legible
        bx, by = cx + int(r * 0.62), cy - int(r * 0.62)
        cv2.circle(vis, (bx, by), 12, ring_color, -1)
        cv2.putText(
            vis,
            code,
            (bx - 7, by + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    if move_arrow is not None:
        (r0, c0), (r1, c1) = move_arrow
        p0 = tuple(int(v) for v in geom.intersection_xy(r0, c0))
        p1 = tuple(int(v) for v in geom.intersection_xy(r1, c1))
        cv2.arrowedLine(vis, p0, p1, (0, 220, 0), 4, tipLength=0.18)

    counts = count_pieces(board)
    red_total = sum(v for k, v in counts.items() if k.isupper())
    black_total = sum(v for k, v in counts.items() if k.islower())
    banner = f"Total: {red_total + black_total} (Red: {red_total}, Black: {black_total})"
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 32), (25, 25, 25), -1)
    cv2.putText(vis, banner, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (240, 240, 240), 2, cv2.LINE_AA)
    return vis


def run_board_pipeline(
    image_bgr: np.ndarray,
    recognizer: BasePieceRecognizer,
    geom: Optional[BoardGeometry] = None,
    corners: Optional[np.ndarray] = None,
    board_padding_ratio: float = 0.0,
    interactive_fallback: bool = False,
    detector_mode: str = "hough",
    use_xiangqi_rules: bool = True,
) -> PipelineResult:
    """Run full Photo -> Rectify -> Detect -> Recognize -> Decode -> FEN pipeline."""
    t0 = time.perf_counter()
    geom = geom or BoardGeometry()

    if corners is not None:
        used_corners = corners
        corner_method = "provided"
    else:
        used_corners, corner_method = detect_board_corners_auto(image_bgr)
        if used_corners is None:
            if interactive_fallback:
                used_corners = select_corners_interactive(image_bgr)
                corner_method = "interactive"
            else:
                raise RuntimeError("Automatic board corner detection failed; pass corners or enable interactive_fallback.")

    warped, _, _ = warp_board(image_bgr, used_corners, geom=geom, board_padding_ratio=board_padding_ratio)

    if detector_mode == "hough":
        detections = detect_pieces_hough(warped, geom=geom)
    elif detector_mode == "grid":
        detections = detect_pieces_grid_occupancy(warped, geom=geom)
    else:
        raise ValueError(f"Unknown detector_mode '{detector_mode}'. Use 'hough' or 'grid'.")

    if detections:
        probs = np.vstack(
            [recognizer.predict_proba(det.crop_bgr, color_hint=det.color_hint) for det in detections]
        )
    else:
        probs = np.zeros((0, len(PIECE_CLASSES)), dtype=np.float64)

    if use_xiangqi_rules:
        board, _ = decode_with_xiangqi_rules(detections, probs)
    else:
        board, _ = decode_greedy(detections, probs)

    fen = board_to_fen(board)
    counts = count_pieces(board)
    annotated = visualize_predictions(warped, detections, board, geom=geom)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    return PipelineResult(
        warped_bgr=warped,
        annotated_bgr=annotated,
        corners=used_corners,
        corner_method=corner_method,
        detections=detections,
        prob_matrix=probs,
        board=board,
        fen=fen,
        piece_counts=counts,
        latency_ms=latency_ms,
    )
