"""End-to-end Xiangqi Board Recognition, Counting, Move Advice & Visualization Pipeline."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .board_rectifier import (
    BoardGeometry,
    detect_board_corners_auto,
    select_corners_interactive,
    warp_board,
)
from .move_advisor import MoveAdvice, suggest_best_move
from .piece_detector import (
    DetectedPiece,
    detect_pieces_grid_occupancy,
    detect_pieces_hough,
    detect_pieces_lab_watershed,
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
    """Outputs of running the full board-to-FEN (+ optional best-move) pipeline on a photo."""

    warped_bgr: np.ndarray
    annotated_bgr: np.ndarray
    ar_bgr: np.ndarray
    corners: np.ndarray
    corner_method: str
    detections: List[DetectedPiece]
    prob_matrix: np.ndarray
    board: List[List[Optional[str]]]
    fen: str
    piece_counts: Dict[str, int]
    latency_ms: float
    move_advice: Optional[MoveAdvice] = None


def draw_ar_overlay(
    raw_bgr: np.ndarray,
    H_inv: np.ndarray,
    geom: BoardGeometry,
    board: List[List[Optional[str]]],
    move_advice: Optional[MoveAdvice] = None,
) -> np.ndarray:
    """Project board grid outline & best-move arrow back onto the original camera frame via H_inv (Chap 04)."""
    ar = raw_bgr.copy()

    # Project the 4 outer grid corners back onto the raw camera image
    grid_quad = geom.outer_grid_corners().reshape(-1, 1, 2).astype(np.float32)
    cam_quad = cv2.perspectiveTransform(grid_quad, H_inv).reshape(4, 2).astype(np.int32)
    cv2.polylines(ar, [cam_quad], isClosed=True, color=(0, 230, 110), thickness=3, lineType=cv2.LINE_AA)

    # Project detected piece badges lightly onto the camera view
    pts_rc = [(r, c, board[r][c]) for r in range(BOARD_ROWS) for c in range(BOARD_COLS) if board[r][c] is not None]
    if pts_rc:
        warped_pts = np.array([geom.intersection_xy(r, c) for r, c, _ in pts_rc], dtype=np.float32).reshape(-1, 1, 2)
        cam_pts = cv2.perspectiveTransform(warped_pts, H_inv).reshape(-1, 2)
        for (_, _, code), (x, y) in zip(pts_rc, cam_pts):
            col = (40, 40, 235) if piece_color(code) == "red" else (220, 140, 20)
            cv2.circle(ar, (int(round(x)), int(round(y))), 11, col, -1)
            cv2.putText(ar, code, (int(round(x)) - 6, int(round(y)) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)

    if move_advice is not None:
        w_pts = np.array(
            [geom.intersection_xy(*move_advice.from_rc), geom.intersection_xy(*move_advice.to_rc)],
            dtype=np.float32,
        ).reshape(-1, 1, 2)
        c_pts = cv2.perspectiveTransform(w_pts, H_inv).reshape(2, 2)
        p0 = (int(round(c_pts[0, 0])), int(round(c_pts[0, 1])))
        p1 = (int(round(c_pts[1, 0])), int(round(c_pts[1, 1])))
        cv2.arrowedLine(ar, p0, p1, (0, 0, 0), 12, tipLength=0.18, line_type=cv2.LINE_AA)
        cv2.arrowedLine(ar, p0, p1, (0, 255, 90), 6, tipLength=0.18, line_type=cv2.LINE_AA)
        cv2.circle(ar, p0, 12, (0, 255, 90), 3, lineType=cv2.LINE_AA)

    return ar


def visualize_predictions(
    warped_bgr: np.ndarray,
    detections: List[DetectedPiece],
    board: List[List[Optional[str]]],
    geom: Optional[BoardGeometry] = None,
    move_advice: Optional[MoveAdvice] = None,
) -> np.ndarray:
    """Draw detected discs, predicted piece badges, counts banner, and optional best-move arrow."""
    geom = geom or BoardGeometry()
    vis = warped_bgr.copy()

    # Mark 9x10 grid intersections lightly
    for r in range(BOARD_ROWS):
        for c in range(BOARD_COLS):
            gx, gy = geom.intersection_xy(r, c)
            cv2.circle(vis, (int(gx), int(gy)), 2, (0, 210, 0), -1)

    det_by_rc = {(d.row, d.col): d for d in detections}
    for r in range(BOARD_ROWS):
        for c in range(BOARD_COLS):
            code = board[r][c]
            if code is None:
                continue
            is_red = piece_color(code) == "red"
            ring_color = (40, 40, 235) if is_red else (220, 140, 20)
            if (r, c) in det_by_rc:
                det = det_by_rc[(r, c)]
                cx, cy, rad = int(round(det.cx)), int(round(det.cy)), int(round(det.radius))
            else:
                gx, gy = geom.intersection_xy(r, c)
                cx, cy, rad = int(round(gx)), int(round(gy)), int(round(geom.cell_size * 0.38))

            cv2.circle(vis, (cx, cy), rad, ring_color, 2)
            bx, by = cx + int(rad * 0.62), cy - int(rad * 0.62)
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

    if move_advice is not None:
        p0 = tuple(int(v) for v in geom.intersection_xy(*move_advice.from_rc))
        p1 = tuple(int(v) for v in geom.intersection_xy(*move_advice.to_rc))
        cv2.arrowedLine(vis, p0, p1, (0, 0, 0), 8, tipLength=0.16)
        cv2.arrowedLine(vis, p0, p1, (0, 245, 80), 4, tipLength=0.16)

    counts = count_pieces(board)
    red_total = sum(v for k, v in counts.items() if k.isupper())
    black_total = sum(v for k, v in counts.items() if k.islower())
    banner = f"Pieces: {red_total + black_total} (Red: {red_total}, Black: {black_total})"
    if move_advice is not None:
        banner += f"  |  Best: {move_advice.piece_code} {move_advice.uci} ({move_advice.score_cp:+d}cp)"
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 34), (20, 20, 20), -1)
    cv2.putText(vis, banner, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 240, 240), 2, cv2.LINE_AA)
    return vis


def run_board_pipeline(
    image_bgr: np.ndarray,
    recognizer: BasePieceRecognizer,
    geom: Optional[BoardGeometry] = None,
    corners: Optional[np.ndarray] = None,
    board_padding_ratio: float = 0.54,
    board_padding_y: Optional[float] = 0.40,
    auto_portrait: bool = True,
    interactive_fallback: bool = False,
    detector_mode: str = "lab_watershed",
    use_xiangqi_rules: bool = True,
    manual_fixes: Optional[Dict[Tuple[int, int], Optional[str]]] = None,
    suggest_move_side: Optional[str] = None,
    engine_path: Optional[Path] = None,
) -> PipelineResult:
    """Run full Photo -> Rectify -> Detect -> Recognize -> Decode -> FEN (+ Optional Move Advice)."""
    t0 = time.perf_counter()
    geom = geom or BoardGeometry(cell_size=80, margin=70)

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

    warped, H, H_inv = warp_board(
        image_bgr,
        used_corners,
        geom=geom,
        board_padding_ratio=board_padding_ratio,
        board_padding_y=board_padding_y,
        auto_portrait=auto_portrait,
    )

    def _run_detector(img: np.ndarray) -> List[DetectedPiece]:
        if detector_mode == "lab_watershed":
            return detect_pieces_lab_watershed(img, geom=geom)
        if detector_mode == "hough":
            return detect_pieces_hough(img, geom=geom)
        if detector_mode == "grid":
            return detect_pieces_grid_occupancy(img, geom=geom)
        raise ValueError(f"Unknown detector_mode '{detector_mode}'.")

    detections = _run_detector(warped)

    # Auto-orient 180 deg if Red pieces are at the top (rows 0..4) so FEN always puts Red on rows 5..9
    red_rows = [d.row for d in detections if d.color_hint == "red"]
    blk_rows = [d.row for d in detections if d.color_hint == "black"]
    if red_rows and blk_rows and (sum(red_rows) / len(red_rows)) < (sum(blk_rows) / len(blk_rows)):
        warped = cv2.rotate(warped, cv2.ROTATE_180)
        # Update H_inv so AR points map from the 180-rotated warped frame back to raw camera coordinates!
        w_img, h_img = float(geom.image_width), float(geom.image_height)
        R180 = np.array([[-1.0, 0.0, w_img - 1.0], [0.0, -1.0, h_img - 1.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        H_inv = H_inv @ R180
        detections = _run_detector(warped)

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

    # Apply any optional quick user corrections (e.g., --fix 7,1=C or --fix 2,3=.)
    if manual_fixes:
        for (r, c), code in manual_fixes.items():
            if 0 <= r < BOARD_ROWS and 0 <= c < BOARD_COLS:
                board[r][c] = code

    side_char = "b" if (suggest_move_side and suggest_move_side.lower() == "black") else "w"
    fen = board_to_fen(board, side_to_move=side_char)
    counts = count_pieces(board)

    advice = None
    if suggest_move_side:
        advice = suggest_best_move(board, side=suggest_move_side, engine_path=engine_path)

    annotated = visualize_predictions(warped, detections, board, geom=geom, move_advice=advice)
    ar_overlay = draw_ar_overlay(image_bgr, H_inv, geom, board, move_advice=advice)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    return PipelineResult(
        warped_bgr=warped,
        annotated_bgr=annotated,
        ar_bgr=ar_overlay,
        corners=used_corners,
        corner_method=corner_method,
        detections=detections,
        prob_matrix=probs,
        board=board,
        fen=fen,
        piece_counts=counts,
        latency_ms=latency_ms,
        move_advice=advice,
    )
