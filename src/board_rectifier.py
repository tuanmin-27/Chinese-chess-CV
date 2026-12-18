"""Board detection and projective rectification (Chap 04 Homography + Chap 09 Hough Lines)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from .xiangqi_constants import BOARD_COLS, BOARD_ROWS


@dataclass
class BoardGeometry:
    """Canonical top-down rectified board coordinates."""

    cell_size: int = 80
    margin: int = 60

    @property
    def grid_width(self) -> int:
        return (BOARD_COLS - 1) * self.cell_size

    @property
    def grid_height(self) -> int:
        return (BOARD_ROWS - 1) * self.cell_size

    @property
    def image_width(self) -> int:
        return self.grid_width + 2 * self.margin

    @property
    def image_height(self) -> int:
        return self.grid_height + 2 * self.margin

    def intersection_xy(self, row: int, col: int) -> Tuple[float, float]:
        """Return pixel (x, y) of grid intersection (row, col) in rectified coordinates."""
        return (self.margin + col * self.cell_size, self.margin + row * self.cell_size)

    def outer_grid_corners(self) -> np.ndarray:
        """Canonical 4 corners of the 9x10 outer grid lines: [TL, TR, BR, BL]."""
        x0, y0 = float(self.margin), float(self.margin)
        x1 = float(self.margin + self.grid_width)
        y1 = float(self.margin + self.grid_height)
        return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)

    def outer_board_corners(self, board_padding_ratio: float = 0.0) -> np.ndarray:
        """Canonical 4 corners when detected quad includes outer wooden border padding."""
        pad = board_padding_ratio * self.cell_size
        x0 = float(self.margin - pad)
        y0 = float(self.margin - pad)
        x1 = float(self.margin + self.grid_width + pad)
        y1 = float(self.margin + self.grid_height + pad)
        return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)


def order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 2D points consistently as [top-left, top-right, bottom-right, bottom-left]."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = pts[np.argmin(s)]      # top-left
    ordered[2] = pts[np.argmax(s)]      # bottom-right
    ordered[1] = pts[np.argmin(diff)]   # top-right
    ordered[3] = pts[np.argmax(diff)]   # bottom-left
    return ordered


def _detect_quad_by_contours(image_bgr: np.ndarray) -> Optional[np.ndarray]:
    """Find the largest board-like quadrilateral via Canny edges + morphological closing."""
    h, w = image_bgr.shape[:2]
    img_area = float(h * w)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 1.2)

    edges = cv2.Canny(blur, 40, 140)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    for cnt in contours[:10]:
        area = cv2.contourArea(cnt)
        if area < 0.12 * img_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            quad = order_quad_points(approx.reshape(4, 2))
            # Basic aspect-ratio sanity check (board should not be a thin sliver)
            top_w = np.linalg.norm(quad[1] - quad[0])
            left_h = np.linalg.norm(quad[3] - quad[0])
            if min(top_w, left_h) > 0 and 0.55 <= (top_w / left_h) <= 1.55:
                return quad
    return None


def _line_intersection(line1: Tuple[float, float], line2: Tuple[float, float]) -> Optional[Tuple[float, float]]:
    """Intersect two lines in normal form (rho, theta): x*cos(t) + y*sin(t) = rho."""
    rho1, t1 = line1
    rho2, t2 = line2
    A = np.array([[np.cos(t1), np.sin(t1)], [np.cos(t2), np.sin(t2)]], dtype=np.float64)
    if abs(np.linalg.det(A)) < 1e-5:
        return None
    b = np.array([rho1, rho2], dtype=np.float64)
    x, y = np.linalg.solve(A, b)
    return float(x), float(y)


def _detect_quad_by_hough(image_bgr: np.ndarray) -> Optional[np.ndarray]:
    """Chap 09 Hough Line Transform fallback: find outermost horizontal & vertical board lines."""
    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 1.0)
    edges = cv2.Canny(blur, 50, 150)

    lines = cv2.HoughLines(edges, 1, np.pi / 180.0, threshold=int(min(h, w) * 0.25))
    if lines is None or len(lines) < 4:
        return None

    horiz = []
    vert = []
    for entry in lines[:, 0]:
        rho, theta = float(entry[0]), float(entry[1])
        # Normalize rho >= 0 representation or keep signed with angle in [0, pi)
        deg = np.degrees(theta)
        if 65.0 <= deg <= 115.0:
            # Near-horizontal: evaluate y at image center x = w/2
            y_mid = (rho - (w * 0.5) * np.cos(theta)) / (np.sin(theta) + 1e-8)
            if 0 <= y_mid <= h:
                horiz.append((y_mid, rho, theta))
        elif deg <= 25.0 or deg >= 155.0:
            # Near-vertical: evaluate x at image center y = h/2
            x_mid = (rho - (h * 0.5) * np.sin(theta)) / (np.cos(theta) + 1e-8)
            if 0 <= x_mid <= w:
                vert.append((x_mid, rho, theta))

    if len(horiz) < 2 or len(vert) < 2:
        return None

    horiz.sort(key=lambda t: t[0])
    vert.sort(key=lambda t: t[0])

    top_line = (horiz[0][1], horiz[0][2])
    bot_line = (horiz[-1][1], horiz[-1][2])
    left_line = (vert[0][1], vert[0][2])
    right_line = (vert[-1][1], vert[-1][2])

    tl = _line_intersection(top_line, left_line)
    tr = _line_intersection(top_line, right_line)
    br = _line_intersection(bot_line, right_line)
    bl = _line_intersection(bot_line, left_line)
    if any(p is None for p in (tl, tr, br, bl)):
        return None

    quad = order_quad_points(np.array([tl, tr, br, bl], dtype=np.float32))
    area = cv2.contourArea(quad)
    if area < 0.12 * h * w:
        return None
    return quad


def detect_board_corners_auto(image_bgr: np.ndarray) -> Tuple[Optional[np.ndarray], str]:
    """Attempt automatic chessboard corner detection (Contour quad -> Hough lines fallback)."""
    quad = _detect_quad_by_contours(image_bgr)
    if quad is not None:
        return quad, "contour_quad"
    quad = _detect_quad_by_hough(image_bgr)
    if quad is not None:
        return quad, "hough_lines"
    return None, "failed"


def warp_board(
    image_bgr: np.ndarray,
    src_corners: np.ndarray,
    geom: Optional[BoardGeometry] = None,
    board_padding_ratio: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Warp an angled chessboard image into a top-down canonical 9x10 grid via Homography (Chap 04).

    Args:
        image_bgr: Input BGR image.
        src_corners: 4 corners [TL, TR, BR, BL] in source image coordinates.
        geom: Canonical board geometry.
        board_padding_ratio: If src_corners are the outer wooden board edge instead of the inner
            9x10 grid corners, specify padding as a fraction of cell_size (e.g., 0.55).

    Returns:
        (warped_bgr, H, H_inv)
    """
    geom = geom or BoardGeometry()
    src = order_quad_points(src_corners)
    dst = (
        geom.outer_board_corners(board_padding_ratio)
        if board_padding_ratio > 0
        else geom.outer_grid_corners()
    )
    H = cv2.getPerspectiveTransform(src, dst)
    H_inv = np.linalg.inv(H)
    warped = cv2.warpPerspective(
        image_bgr,
        H,
        (geom.image_width, geom.image_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return warped, H, H_inv


def select_corners_interactive(image_bgr: np.ndarray, window_name: str = "Click 4 Board Corners (TL, TR, BR, BL)") -> np.ndarray:
    """Interactive OpenCV fallback allowing the user to click 4 board corners."""
    display = image_bgr.copy()
    scale = min(1.0, 900.0 / max(display.shape[:2]))
    if scale < 1.0:
        display = cv2.resize(display, (int(display.shape[1] * scale), int(display.shape[0] * scale)))

    points = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x / scale, y / scale))
            cv2.circle(display, (x, y), 6, (0, 255, 0), -1)
            cv2.putText(display, str(len(points)), (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow(window_name, display)

    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, on_mouse)
    cv2.imshow(window_name, display)
    while len(points) < 4:
        key = cv2.waitKey(30) & 0xFF
        if key == 27:  # ESC
            cv2.destroyWindow(window_name)
            raise RuntimeError("Corner selection cancelled by user.")
    cv2.waitKey(250)
    cv2.destroyWindow(window_name)
    return order_quad_points(np.array(points, dtype=np.float32))
