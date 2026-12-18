"""Piece localization & Red/Black color classification (Chap 06-07 Morphology, Chap 09 Hough Circles, Chap 10-11 HSV)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .board_rectifier import BoardGeometry
from .xiangqi_constants import BOARD_COLS, BOARD_ROWS


@dataclass
class DetectedPiece:
    """A localized circular Xiangqi piece on the rectified board."""

    row: int
    col: int
    cx: float
    cy: float
    radius: float
    color_hint: str         # 'red' or 'black' from HSV segmentation
    red_score: float        # probability-like score in [0, 1] for red color
    crop_bgr: np.ndarray    # 64x64 circular-masked BGR patch
    detector_score: float = 1.0


def crop_piece_disc(
    warped_bgr: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    out_size: int = 64,
    inner_mask_ratio: float = 0.94,
) -> np.ndarray:
    """Extract a centered square crop around a detected circular piece and mask outside the disc."""
    h, w = warped_bgr.shape[:2]
    r_pad = int(round(radius * 1.08))
    x0, y0 = int(round(cx)) - r_pad, int(round(cy)) - r_pad
    x1, y1 = int(round(cx)) + r_pad, int(round(cy)) + r_pad

    # Pad safely if the crop crosses the image border
    pad_l = max(0, -x0)
    pad_t = max(0, -y0)
    pad_r = max(0, x1 - w)
    pad_b = max(0, y1 - h)
    if any((pad_l, pad_t, pad_r, pad_b)):
        padded = cv2.copyMakeBorder(
            warped_bgr, pad_t, pad_b, pad_l, pad_r, borderType=cv2.BORDER_REPLICATE
        )
        patch = padded[y0 + pad_t : y1 + pad_t, x0 + pad_l : x1 + pad_l]
    else:
        patch = warped_bgr[y0:y1, x0:x1]

    if patch.size == 0:
        return np.full((out_size, out_size, 3), 220, dtype=np.uint8)

    patch = cv2.resize(patch, (out_size, out_size), interpolation=cv2.INTER_AREA)

    # Circular mask to suppress table/grid background outside the disc
    yy, xx = np.ogrid[:out_size, :out_size]
    center = (out_size - 1) / 2.0
    mask = ((xx - center) ** 2 + (yy - center) ** 2) <= (center * inner_mask_ratio) ** 2
    bg_color = np.median(patch[mask], axis=0).astype(np.uint8) if np.any(mask) else np.array([220, 220, 220], dtype=np.uint8)
    masked = patch.copy()
    masked[~mask] = bg_color
    return masked


def classify_piece_color_hsv(crop_bgr: np.ndarray) -> Tuple[str, float]:
    """Classify a piece crop as Red or Black using HSV thresholding + morphological opening (Chap 06-07, 10-11)."""
    size = crop_bgr.shape[0]
    yy, xx = np.ogrid[:size, :size]
    c = (size - 1) / 2.0
    # Focus on the inner 70% disc where the painted Chinese character & inner ring live
    inner_mask = (((xx - c) ** 2 + (yy - c) ** 2) <= (c * 0.72) ** 2).astype(np.uint8)

    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    # Red wraps around H=0 and H=180 in OpenCV HSV
    red_lo = cv2.inRange(hsv, np.array([0, 65, 45]), np.array([14, 255, 255]))
    red_hi = cv2.inRange(hsv, np.array([162, 65, 45]), np.array([180, 255, 255]))
    red_mask = cv2.bitwise_or(red_lo, red_hi)
    red_mask = cv2.bitwise_and(red_mask, red_mask, mask=inner_mask)

    # Dark/black ink pixels (low value, moderate-to-low saturation)
    dark_mask = cv2.inRange(hsv, np.array([0, 0, 0]), np.array([180, 140, 115]))
    dark_mask = cv2.bitwise_and(dark_mask, dark_mask, mask=inner_mask)

    # Morphological opening removes isolated noisy speckles (Chap 06-07)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    red_clean = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, se)
    dark_clean = cv2.morphologyEx(dark_mask, cv2.MORPH_OPEN, se)

    red_px = float(np.count_nonzero(red_clean))
    dark_px = float(np.count_nonzero(dark_clean))

    # Also check mean (R - B) channel excess inside the strokes for robustness against warm wood
    b_ch, g_ch, r_ch = cv2.split(crop_bgr.astype(np.float32))
    ink_region = (red_mask > 0) | (dark_mask > 0)
    if np.count_nonzero(ink_region) >= 8:
        rb_diff = float(np.mean(r_ch[ink_region] - b_ch[ink_region]))
    else:
        rb_diff = 0.0

    # Combine pixel ratio and red-blue contrast into a smooth score in [0, 1]
    denom = red_px + dark_px + 1.0
    ratio_score = red_px / denom
    # Boost decision clearly when red strokes dominate
    if red_px >= 12 and (ratio_score > 0.25 or rb_diff > 35.0):
        red_score = min(1.0, 0.55 + 0.45 * max(ratio_score, min(1.0, rb_diff / 90.0)))
    else:
        red_score = max(0.0, min(0.45, ratio_score * 0.9))

    return ("red" if red_score >= 0.5 else "black"), float(red_score)


def _snap_to_intersection(
    cx: float, cy: float, geom: BoardGeometry, max_dist_ratio: float = 0.45
) -> Optional[Tuple[int, int, float]]:
    """Snap pixel coordinate (cx, cy) to nearest 9x10 grid intersection."""
    col_f = (cx - geom.margin) / geom.cell_size
    row_f = (cy - geom.margin) / geom.cell_size
    col = int(round(col_f))
    row = int(round(row_f))
    if not (0 <= row < BOARD_ROWS and 0 <= col < BOARD_COLS):
        return None
    gx, gy = geom.intersection_xy(row, col)
    dist = float(np.hypot(cx - gx, cy - gy))
    if dist > max_dist_ratio * geom.cell_size:
        return None
    return row, col, dist


def _verify_disc_patch(warped_bgr: np.ndarray, cx: float, cy: float, radius: float) -> Tuple[bool, float]:
    """Reject empty grid intersections mistakenly picked up by HoughCircles.

    A real Xiangqi piece has:
      1) Significant stroke/texture energy inside the disc interior (character + circular ring), AND
      2) Stronger radial/rim contrast than an empty board cross-hair.
    """
    crop = crop_piece_disc(warped_bgr, cx, cy, radius, out_size=64, inner_mask_ratio=0.95)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    yy, xx = np.ogrid[:64, :64]
    c = 31.5
    dist2 = (xx - c) ** 2 + (yy - c) ** 2
    inner = dist2 <= (22.0 ** 2)
    rim = (dist2 >= (22.0 ** 2)) & (dist2 <= (30.0 ** 2))

    # Edge density inside the inner character circle
    edges = cv2.Canny(gray, 55, 145)
    inner_edge_density = float(np.mean(edges[inner] > 0))
    rim_edge_density = float(np.mean(edges[rim] > 0))

    # Ink pixel count (either red or dark strokes) inside inner disc
    red_lo = cv2.inRange(hsv, np.array([0, 60, 40]), np.array([15, 255, 255]))
    red_hi = cv2.inRange(hsv, np.array([162, 60, 40]), np.array([180, 255, 255]))
    dark = cv2.inRange(hsv, np.array([0, 0, 0]), np.array([180, 140, 105]))
    ink = (cv2.bitwise_or(cv2.bitwise_or(red_lo, red_hi), dark) > 0) & inner
    ink_ratio = float(np.mean(ink))

    # Real piece discs have both strong circular rim contrast AND inner character strokes,
    # whereas empty grid intersections have lower inner edge density and mostly straight lines.
    # Also compare patch mean brightness against the board median (empty wood/line cross vs. piece disc).
    inner_std = float(np.std(gray[inner]))
    score = (
        0.40 * min(1.0, inner_edge_density / 0.16)
        + 0.35 * min(1.0, rim_edge_density / 0.18)
        + 0.15 * min(1.0, ink_ratio / 0.18)
        + 0.10 * min(1.0, inner_std / 42.0)
    )
    is_piece = (rim_edge_density >= 0.10) and (inner_edge_density >= 0.085) and (score >= 0.56)
    return is_piece, float(score)


def detect_pieces_hough(
    warped_bgr: np.ndarray,
    geom: Optional[BoardGeometry] = None,
    param1: float = 100.0,
    param2: float = 22.0,
    min_radius_ratio: float = 0.31,
    max_radius_ratio: float = 0.48,
    verify_patches: bool = True,
) -> List[DetectedPiece]:
    """Detect Xiangqi circular discs via Circle Hough Transform (Chap 09) and snap to 9x10 grid."""
    geom = geom or BoardGeometry()
    gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 1.1)

    min_r = max(8, int(round(geom.cell_size * min_radius_ratio)))
    max_r = int(round(geom.cell_size * max_radius_ratio))
    min_dist = int(round(geom.cell_size * 0.72))

    circles = cv2.HoughCircles(
        blur,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=min_dist,
        param1=param1,
        param2=param2,
        minRadius=min_r,
        maxRadius=max_r,
    )
    if circles is None:
        return []

    best_per_cell: Dict[Tuple[int, int], DetectedPiece] = {}
    for cx, cy, r in circles[0]:
        snapped = _snap_to_intersection(float(cx), float(cy), geom)
        if snapped is None:
            continue
        row, col, dist = snapped
        ok, score = _verify_disc_patch(warped_bgr, float(cx), float(cy), float(r)) if verify_patches else (True, 1.0)
        if not ok:
            continue

        crop = crop_piece_disc(warped_bgr, float(cx), float(cy), float(r), out_size=64)
        color_hint, red_score = classify_piece_color_hsv(crop)
        candidate = DetectedPiece(
            row=row,
            col=col,
            cx=float(cx),
            cy=float(cy),
            radius=float(r),
            color_hint=color_hint,
            red_score=red_score,
            crop_bgr=crop,
            detector_score=score - 0.1 * (dist / geom.cell_size),
        )
        key = (row, col)
        if key not in best_per_cell or candidate.detector_score > best_per_cell[key].detector_score:
            best_per_cell[key] = candidate

    return sorted(best_per_cell.values(), key=lambda p: (p.row, p.col))


def detect_pieces_grid_occupancy(
    warped_bgr: np.ndarray,
    geom: Optional[BoardGeometry] = None,
    piece_radius_ratio: float = 0.41,
    score_threshold: float = 0.50,
) -> List[DetectedPiece]:
    """Alternative classical detector: probe all 90 grid intersections for circular disc occupancy."""
    geom = geom or BoardGeometry()
    radius = geom.cell_size * piece_radius_ratio
    detected: List[DetectedPiece] = []

    for r in range(BOARD_ROWS):
        for c in range(BOARD_COLS):
            gx, gy = geom.intersection_xy(r, c)
            ok, score = _verify_disc_patch(warped_bgr, gx, gy, radius)
            if ok and score >= score_threshold:
                crop = crop_piece_disc(warped_bgr, gx, gy, radius, out_size=64)
                color_hint, red_score = classify_piece_color_hsv(crop)
                detected.append(
                    DetectedPiece(
                        row=r,
                        col=c,
                        cx=gx,
                        cy=gy,
                        radius=radius,
                        color_hint=color_hint,
                        red_score=red_score,
                        crop_bgr=crop,
                        detector_score=score,
                    )
                )
    return detected
