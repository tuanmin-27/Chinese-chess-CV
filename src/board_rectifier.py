"""Board detection and projective rectification (Chap 04 Homography, Chap 06-07 Hull, Chap 09 Hough, Chap 10-11 Lab)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Tuple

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

    def outer_board_corners(
        self, board_padding_x: float = 0.0, board_padding_y: Optional[float] = None
    ) -> np.ndarray:
        """Canonical 4 corners when detected quad includes outer wooden/plastic board border."""
        py = board_padding_x if board_padding_y is None else board_padding_y
        px_px = board_padding_x * self.cell_size
        py_px = py * self.cell_size
        x0 = float(self.margin - px_px)
        y0 = float(self.margin - py_px)
        x1 = float(self.margin + self.grid_width + px_px)
        y1 = float(self.margin + self.grid_height + py_px)
        return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)


def order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 distinct 2D points consistently as [TL, TR, BR, BL] without ever duplicating vertices."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    cx, cy = np.mean(pts, axis=0)
    angles = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
    ordered = pts[np.argsort(angles)]
    tl_idx = int(np.argmin(ordered[:, 0] + ordered[:, 1]))
    return np.roll(ordered, -tl_idx, axis=0)


def _intersect_lines(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray) -> Optional[np.ndarray]:
    x1, y1 = float(p1[0]), float(p1[1])
    x2, y2 = float(p2[0]), float(p2[1])
    x3, y3 = float(p3[0]), float(p3[1])
    x4, y4 = float(p4[0]), float(p4[1])
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-6:
        return None
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denom
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denom
    return np.array([px, py], dtype=np.float32)


def _fit_quad_from_hull(hull: np.ndarray, img_shape: Tuple[int, ...]) -> np.ndarray:
    """Fit a clean 4-corner quadrilateral to a convex hull (resists corner pieces chamfering the hull)."""
    h, w = img_shape[:2]
    peri = cv2.arcLength(hull, True)
    hull_area = cv2.contourArea(hull)

    best_quad = None
    best_ratio = -1.0
    for eps in np.linspace(0.015, 0.09, 40):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            q = order_quad_points(approx.reshape(4, 2))
            ratio = cv2.contourArea(q) / max(hull_area, 1.0)
            if 0.85 <= ratio <= 1.05 and ratio > best_ratio:
                best_ratio = ratio
                best_quad = q

    if best_quad is not None:
        return best_quad

    # Fallback: intersect the 4 longest edges with distinct orientations
    poly = cv2.approxPolyDP(hull, 0.008 * peri, True).reshape(-1, 2)
    edges = []
    for i in range(len(poly)):
        p1 = poly[i].astype(np.float64)
        p2 = poly[(i + 1) % len(poly)].astype(np.float64)
        vec = p2 - p1
        edges.append((float(np.linalg.norm(vec)), i, p1, p2, float(np.arctan2(vec[1], vec[0]))))
    edges.sort(key=lambda e: e[0], reverse=True)

    chosen = []
    for e in edges:
        if all(abs((e[4] - c[4] + np.pi) % (2 * np.pi) - np.pi) >= np.radians(35) for c in chosen):
            chosen.append(e)
            if len(chosen) == 4:
                break

    if len(chosen) == 4:
        chosen.sort(key=lambda e: e[1])
        pts = [
            _intersect_lines(chosen[k][2], chosen[k][3], chosen[(k + 1) % 4][2], chosen[(k + 1) % 4][3])
            for k in range(4)
        ]
        if all(
            p is not None and -0.25 * w <= p[0] <= 1.25 * w and -0.25 * h <= p[1] <= 1.25 * h
            for p in pts
        ):
            return order_quad_points(np.array(pts, dtype=np.float32))

    return order_quad_points(cv2.boxPoints(cv2.minAreaRect(hull)))


def _detect_quad_by_lab_board(image_bgr: np.ndarray) -> Optional[np.ndarray]:
    """Chap 10-11 CIELAB color segmentation + Chap 06-07 morphology/convex hull for wooden/yellow boards."""
    h, w = image_bgr.shape[:2]
    img_area = float(h * w)
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    L, A, B = cv2.split(lab)

    # Warm tan/yellow boards stay above neutral chroma (128, 128) even under room shadows
    mask = ((A >= 129) & (B >= 133) & (L >= 15)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 0.15 * img_area:
        return None

    hull = cv2.convexHull(largest)
    quad = _fit_quad_from_hull(hull, image_bgr.shape)
    top_w = np.linalg.norm(quad[1] - quad[0])
    left_h = np.linalg.norm(quad[3] - quad[0])
    if min(top_w, left_h) <= 0 or not (0.50 <= (top_w / left_h) <= 2.0):
        return None
    return quad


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
            top_w = np.linalg.norm(quad[1] - quad[0])
            left_h = np.linalg.norm(quad[3] - quad[0])
            if min(top_w, left_h) > 0 and 0.55 <= (top_w / left_h) <= 1.85:
                return quad
    return None


def _line_intersection_rho(line1: Tuple[float, float], line2: Tuple[float, float]) -> Optional[Tuple[float, float]]:
    rho1, t1 = line1
    rho2, t2 = line2
    A = np.array([[np.cos(t1), np.sin(t1)], [np.cos(t2), np.sin(t2)]], dtype=np.float64)
    if abs(np.linalg.det(A)) < 1e-5:
        return None
    x, y = np.linalg.solve(A, np.array([rho1, rho2], dtype=np.float64))
    return float(x), float(y)


def _detect_quad_by_hough(image_bgr: np.ndarray) -> Optional[np.ndarray]:
    """Chap 09 Hough Line Transform fallback: intersect outermost horizontal & vertical board lines."""
    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 1.0)
    edges = cv2.Canny(blur, 50, 150)

    lines = cv2.HoughLines(edges, 1, np.pi / 180.0, threshold=int(min(h, w) * 0.25))
    if lines is None or len(lines) < 4:
        return None

    horiz, vert = [], []
    for entry in lines[:, 0]:
        rho, theta = float(entry[0]), float(entry[1])
        deg = np.degrees(theta)
        if 65.0 <= deg <= 115.0:
            y_mid = (rho - (w * 0.5) * np.cos(theta)) / (np.sin(theta) + 1e-8)
            if 0 <= y_mid <= h:
                horiz.append((y_mid, rho, theta))
        elif deg <= 25.0 or deg >= 155.0:
            x_mid = (rho - (h * 0.5) * np.sin(theta)) / (np.cos(theta) + 1e-8)
            if 0 <= x_mid <= w:
                vert.append((x_mid, rho, theta))

    if len(horiz) < 2 or len(vert) < 2:
        return None

    horiz.sort(key=lambda t: t[0])
    vert.sort(key=lambda t: t[0])

    tl = _line_intersection_rho((horiz[0][1], horiz[0][2]), (vert[0][1], vert[0][2]))
    tr = _line_intersection_rho((horiz[0][1], horiz[0][2]), (vert[-1][1], vert[-1][2]))
    br = _line_intersection_rho((horiz[-1][1], horiz[-1][2]), (vert[-1][1], vert[-1][2]))
    bl = _line_intersection_rho((horiz[-1][1], horiz[-1][2]), (vert[0][1], vert[0][2]))
    if any(p is None for p in (tl, tr, br, bl)):
        return None

    quad = order_quad_points(np.array([tl, tr, br, bl], dtype=np.float32))
    if cv2.contourArea(quad) < 0.12 * h * w:
        return None
    return quad


def detect_board_corners_auto(image_bgr: np.ndarray) -> Tuple[Optional[np.ndarray], str]:
    """Automatic chessboard corner detection: CIELAB board hull -> Canny quad -> Hough lines."""
    quad = _detect_quad_by_lab_board(image_bgr)
    if quad is not None:
        return quad, "lab_board_hull"
    quad = _detect_quad_by_contours(image_bgr)
    if quad is not None:
        return quad, "contour_quad"
    quad = _detect_quad_by_hough(image_bgr)
    if quad is not None:
        return quad, "hough_lines"
    return None, "failed"


def _orient_quad_portrait(image_bgr: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Ensure the board's 10-row axis maps vertically (detects sideways landscape shots)."""
    q = order_quad_points(quad)
    h, w = image_bgr.shape[:2]
    w_span = 0.5 * (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3]))
    h_span = 0.5 * (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1]))
    # Only auto-rotate 90 deg when the image itself is landscape AND the quad is clearly wider than tall
    if (w > h and w_span > h_span * 1.03) or (w_span > h_span * 1.18):
        q = np.array([q[3], q[0], q[1], q[2]], dtype=np.float32)
    return q


def warp_board(
    image_bgr: np.ndarray,
    src_corners: np.ndarray,
    geom: Optional[BoardGeometry] = None,
    board_padding_ratio: float = 0.0,
    board_padding_y: Optional[float] = None,
    auto_portrait: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Warp an angled chessboard image into a top-down canonical 9x10 grid via Homography (Chap 04)."""
    geom = geom or BoardGeometry()
    src = _orient_quad_portrait(image_bgr, src_corners) if auto_portrait else order_quad_points(src_corners)
    dst = (
        geom.outer_board_corners(board_padding_ratio, board_padding_y)
        if (board_padding_ratio > 0 or (board_padding_y is not None and board_padding_y > 0))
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


def make_r180_matrix(image_width: int, image_height: int) -> np.ndarray:
    """Return the exact involutive 3x3 homogeneous matrix for cv2.ROTATE_180 on (width x height)."""
    return np.array(
        [
            [-1.0, 0.0, float(image_width) - 1.0],
            [0.0, -1.0, float(image_height) - 1.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def auto_orient_warped_board(
    warped_bgr: np.ndarray,
    H: np.ndarray,
    H_inv: np.ndarray,
    geom: BoardGeometry,
    detector_fn: Callable[[np.ndarray], List[Any]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Any], bool]:
    """Rotate warped board 180 deg if Red pieces appear on rows 0..4, updating H and H_inv consistently."""
    detections = detector_fn(warped_bgr)
    red_rows = [d.row for d in detections if d.color_hint == "red"]
    blk_rows = [d.row for d in detections if d.color_hint == "black"]
    if red_rows and blk_rows and (sum(red_rows) / len(red_rows)) < (sum(blk_rows) / len(blk_rows)):
        warped_rot = cv2.rotate(warped_bgr, cv2.ROTATE_180)
        R180 = make_r180_matrix(geom.image_width, geom.image_height)
        H_new = R180 @ H
        H_inv_new = H_inv @ R180
        detections = detector_fn(warped_rot)
        return warped_rot, H_new, H_inv_new, detections, True
    return warped_bgr, H, H_inv, detections, False


def select_corners_interactive(
    image_bgr: np.ndarray, window_name: str = "Click 4 Outer Grid Intersections (TL, TR, BR, BL)"
) -> np.ndarray:
    """Interactive OpenCV fallback allowing the user to click the four outer grid intersections."""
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
        if key == 27:
            cv2.destroyWindow(window_name)
            raise RuntimeError("Corner selection cancelled by user.")
    cv2.waitKey(250)
    cv2.destroyWindow(window_name)
    return order_quad_points(np.array(points, dtype=np.float32))
