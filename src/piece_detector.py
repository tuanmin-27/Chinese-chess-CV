"""Piece localization & Red/Black ink color classification (Chap 06-07 Morphology, Chap 09 Hough, Chap 10-11 CIELAB)."""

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
    color_hint: str         # 'red' or 'black' (covers dark-green/black ink)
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

    yy, xx = np.ogrid[:out_size, :out_size]
    center = (out_size - 1) / 2.0
    mask = ((xx - center) ** 2 + (yy - center) ** 2) <= (center * inner_mask_ratio) ** 2
    bg_color = (
        np.median(patch[mask], axis=0).astype(np.uint8)
        if np.any(mask)
        else np.array([220, 220, 220], dtype=np.uint8)
    )
    masked = patch.copy()
    masked[~mask] = bg_color
    return masked


def classify_piece_color_rgb_lab(crop_bgr: np.ndarray) -> Tuple[str, float]:
    """Illumination-robust Red vs. Black/Dark-Green ink classifier (Chap 10-11).

    Extracts the darkest 18% stroke pixels inside the inner 68% disc (where the engraved
    Chinese character sits) and compares their RGB Red-vs-Green excess (R - G) and CIELAB a*.
    Works reliably across both bright and dim room lighting and on dark-green sets.
    """
    size = crop_bgr.shape[0]
    yy, xx = np.ogrid[:size, :size]
    c = (size - 1) / 2.0
    inner = ((xx - c) ** 2 + (yy - c) ** 2) <= (c * 0.68) ** 2

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    thr = float(np.percentile(gray[inner], 18))
    ink = inner & (gray <= thr)

    if np.count_nonzero(ink) < 8:
        return "black", 0.2

    r_ch = crop_bgr[:, :, 2].astype(np.float32)
    g_ch = crop_bgr[:, :, 1].astype(np.float32)
    rg_med = float(np.median(r_ch[ink] - g_ch[ink]))

    lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB)
    a_med = float(np.median(lab[:, :, 1][ink].astype(np.float32)))  # >128 = red, <128 = green

    # Combine (R - G) and (a* - 128) into a smooth confidence in [0, 1]
    # Red ink: rg_med in [+11..+80], a_med in [136..165]
    # Black / dark-green ink: rg_med in [-12..+5], a_med in [118..131]
    combined = 0.6 * (rg_med - 7.5) + 0.4 * ((a_med - 133.5) * 2.0)
    red_score = float(1.0 / (1.0 + np.exp(-combined / 5.0)))
    return ("red" if red_score >= 0.5 else "black"), red_score


# Backward-compatible alias
classify_piece_color_hsv = classify_piece_color_rgb_lab


def _snap_to_intersection(
    cx: float, cy: float, geom: BoardGeometry, max_dist_ratio: float = 0.52
) -> Optional[Tuple[int, int, float]]:
    """Snap pixel coordinate (cx, cy) to nearest 9x10 grid intersection."""
    col = int(round((cx - geom.margin) / geom.cell_size))
    row = int(round((cy - geom.margin) / geom.cell_size))
    if not (0 <= row < BOARD_ROWS and 0 <= col < BOARD_COLS):
        return None
    gx, gy = geom.intersection_xy(row, col)
    dist = float(np.hypot(cx - gx, cy - gy))
    if dist > max_dist_ratio * geom.cell_size:
        return None
    return row, col, dist


def _verify_disc_patch(warped_bgr: np.ndarray, cx: float, cy: float, radius: float) -> Tuple[bool, float]:
    """Reject empty grid intersections mistakenly picked up by HoughCircles."""
    crop = crop_piece_disc(warped_bgr, cx, cy, radius, out_size=64, inner_mask_ratio=0.95)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    yy, xx = np.ogrid[:64, :64]
    c = 31.5
    dist2 = (xx - c) ** 2 + (yy - c) ** 2
    inner = dist2 <= (22.0 ** 2)
    rim = (dist2 >= (22.0 ** 2)) & (dist2 <= (30.0 ** 2))

    edges = cv2.Canny(gray, 55, 145)
    inner_edge_density = float(np.mean(edges[inner] > 0))
    rim_edge_density = float(np.mean(edges[rim] > 0))

    red_lo = cv2.inRange(hsv, np.array([0, 50, 35]), np.array([15, 255, 255]))
    red_hi = cv2.inRange(hsv, np.array([162, 50, 35]), np.array([180, 255, 255]))
    dark = cv2.inRange(hsv, np.array([0, 0, 0]), np.array([180, 140, 105]))
    ink = (cv2.bitwise_or(cv2.bitwise_or(red_lo, red_hi), dark) > 0) & inner
    ink_ratio = float(np.mean(ink))

    inner_std = float(np.std(gray[inner]))
    score = (
        0.40 * min(1.0, inner_edge_density / 0.16)
        + 0.35 * min(1.0, rim_edge_density / 0.18)
        + 0.15 * min(1.0, ink_ratio / 0.18)
        + 0.10 * min(1.0, inner_std / 42.0)
    )
    is_piece = (rim_edge_density >= 0.10) and (inner_edge_density >= 0.085) and (score >= 0.56)
    return is_piece, float(score)


def detect_pieces_lab_peaks(
    warped_bgr: np.ndarray,
    geom: Optional[BoardGeometry] = None,
) -> List[DetectedPiece]:
    """Chap 06-07 Morphology + Chap 10-11 CIELAB Segmentation + Distance-Transform Peak Separation.

    Detects light/white circular or elliptical piece discs on warm wooden/yellow boards and
    separates touching back-row pieces via Euclidean distance-transform local maxima (watershed marker stage).
    """
    geom = geom or BoardGeometry()
    lab = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2LAB)
    L, _, B = cv2.split(lab)
    h, w = warped_bgr.shape[:2]

    # Estimate bare-board luminance & yellow chroma from interior region
    roi_L = L[int(h * 0.12) : int(h * 0.88), int(w * 0.12) : int(w * 0.88)]
    roi_B = B[int(h * 0.12) : int(h * 0.88), int(w * 0.12) : int(w * 0.88)]
    L_bg = float(np.median(roi_L))
    B_bg = float(np.median(roi_B))

    b_drop = max(8.0, (B_bg - 128.0) * 0.40)
    # Require L >= max(42, L_bg - 30) so shadowed white discs pass while dark table corners are rejected
    mask = ((B.astype(np.float32) <= B_bg - b_drop) & (L.astype(np.float32) >= max(42.0, L_bg - 30.0))).astype(np.uint8) * 255

    # Restrict to board region (including outer edge pieces)
    pad = int(geom.cell_size * 0.80)
    valid = np.zeros_like(mask)
    valid[
        max(0, geom.margin - pad) : min(h, geom.margin + geom.grid_height + pad),
        max(0, geom.margin - pad) : min(w, geom.margin + geom.grid_width + pad),
    ] = 255
    mask = cv2.bitwise_and(mask, valid)

    # Close fills character strokes inside discs; Open removes thin specular noise
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

    # Distance transform puts a clean peak at the center of every disc (even touching back-row pieces!)
    dist_map = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    dist_smooth = cv2.GaussianBlur(dist_map, (7, 7), 1.5)

    k = int(round(geom.cell_size * 0.52)) | 1
    local_max = dist_smooth == cv2.dilate(dist_smooth, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    peaks = local_max & (dist_smooth >= geom.cell_size * 0.20)

    ys, xs = np.where(peaks)
    order = np.argsort(dist_smooth[ys, xs])[::-1]

    best_per_cell: Dict[Tuple[int, int], DetectedPiece] = {}
    for idx in order:
        cx, cy = float(xs[idx]), float(ys[idx])
        snapped = _snap_to_intersection(cx, cy, geom, max_dist_ratio=0.55)
        if snapped is None:
            continue
        row, col, snap_dist = snapped
        # Every physical Xiangqi disc has the same diameter; use a consistent canonical crop radius
        r_est = float(geom.cell_size * 0.42)
        crop = crop_piece_disc(warped_bgr, cx, cy, r_est, out_size=64)
        color_hint, red_score = classify_piece_color_rgb_lab(crop)
        score = float(dist_smooth[int(cy), int(cx)] / geom.cell_size) - 0.25 * (snap_dist / geom.cell_size)

        cand = DetectedPiece(
            row=row,
            col=col,
            cx=cx,
            cy=cy,
            radius=r_est,
            color_hint=color_hint,
            red_score=red_score,
            crop_bgr=crop,
            detector_score=score,
        )
        key = (row, col)
        if key not in best_per_cell or cand.detector_score > best_per_cell[key].detector_score:
            best_per_cell[key] = cand

    return sorted(best_per_cell.values(), key=lambda p: (p.row, p.col))


# Backward-compatible alias
detect_pieces_lab_watershed = detect_pieces_lab_peaks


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
        ok, score = (
            _verify_disc_patch(warped_bgr, float(cx), float(cy), float(r))
            if verify_patches
            else (True, 1.0)
        )
        if not ok:
            continue

        crop = crop_piece_disc(warped_bgr, float(cx), float(cy), float(r), out_size=64)
        color_hint, red_score = classify_piece_color_rgb_lab(crop)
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
                color_hint, red_score = classify_piece_color_rgb_lab(crop)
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
