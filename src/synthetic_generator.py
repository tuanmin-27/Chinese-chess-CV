"""Synthetic Xiangqi board & 360-degree augmented piece generator.

Serves two roles:
  1) Augments a few reference piece crops from your physical home board into 5,000+
     rotated/jittered training samples (eliminating manual bounding-box labeling).
  2) Generates realistic synthetic Xiangqi boards (clean, rotated, tilted, glare/shadow)
     so the full pipeline and comparative experiments can be verified immediately.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .board_rectifier import BoardGeometry
from .xiangqi_constants import (
    BOARD_COLS,
    BOARD_ROWS,
    INITIAL_FEN,
    MAX_PIECE_COUNTS,
    PIECE_CHARS,
    PIECE_CLASSES,
    board_to_fen,
    empty_board,
    fen_to_board,
    is_legal_position,
    piece_color,
)


_VERIFIED_CJK_FONT_PATH: Optional[str] = None


def verify_cjk_font_support(font: ImageFont.FreeTypeFont | ImageFont.ImageFont) -> bool:
    """Verify that a font renders all 14 Xiangqi Chinese glyphs as non-empty, distinct bitmaps."""
    rendered: List[bytes] = []
    for code in PIECE_CLASSES:
        ch = PIECE_CHARS[code]
        canvas = Image.new("L", (48, 48), 0)
        draw = ImageDraw.Draw(canvas)
        bbox = draw.textbbox((0, 0), ch, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        if tw <= 2 or th <= 2:
            return False
        tx = 24.0 - tw / 2.0 - bbox[0]
        ty = 24.0 - th / 2.0 - bbox[1]
        draw.text((tx, ty), ch, fill=255, font=font)
        arr = np.array(canvas)
        if int(np.count_nonzero(arr > 40)) < 12:
            return False
        rendered.append(arr.tobytes())
    return len(set(rendered)) == len(PIECE_CLASSES)


def _find_cjk_font(size: int, strict: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Locate and validate an installed Windows/Linux/macOS CJK font for authentic Xiangqi glyphs."""
    global _VERIFIED_CJK_FONT_PATH
    if _VERIFIED_CJK_FONT_PATH is not None:
        return ImageFont.truetype(_VERIFIED_CJK_FONT_PATH, size=size)

    candidates = [
        r"C:\Windows\Fonts\kaiu.ttf",       # DFKai-SB (Traditional Chinese Kai - authentic Cờ Tướng font!)
        r"C:\Windows\Fonts\simkai.ttf",     # KaiTi
        r"C:\Windows\Fonts\simsun.ttc",     # SimSun
        r"C:\Windows\Fonts\msjhbd.ttc",     # Microsoft JhengHei Bold
        r"C:\Windows\Fonts\msjh.ttc",       # Microsoft JhengHei
        r"C:\Windows\Fonts\msyhbd.ttc",     # Microsoft YaHei Bold
        r"C:\Windows\Fonts\mingliub.ttc",   # MingLiU
        "/usr/share/fonts/truetype/noto/NotoSerifCJK-Bold.ttc",
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/PingFang.ttc",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                font = ImageFont.truetype(path, size=size)
                if verify_cjk_font_support(font):
                    _VERIFIED_CJK_FONT_PATH = path
                    return font
            except OSError:
                continue

    if strict:
        raise RuntimeError(
            "No installed CJK font capable of rendering all 14 Xiangqi characters was found. "
            "Install a Traditional Chinese font (e.g. Windows Chinese language pack / DFKai-SB or "
            "`sudo apt install fonts-noto-cjk` on Linux) before running synthetic rendering."
        )
    return ImageFont.load_default()


def render_piece_disc(
    code: str,
    diameter: int = 64,
    angle_deg: float = 0.0,
    wood_tone: Tuple[int, int, int] = (232, 206, 162),
) -> np.ndarray:
    """Render a realistic wooden/ivory circular Xiangqi piece crop (BGR) rotated by angle_deg."""
    pad = 8
    canvas_size = diameter + 2 * pad
    # Render on transparent RGBA via PIL for crisp CJK calligraphy
    img = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    cx = cy = canvas_size / 2.0
    r = diameter / 2.0

    is_red = piece_color(code) == "red"
    ink_rgb = (188, 28, 28, 255) if is_red else (26, 30, 34, 255)
    rim_rgb = (145, 110, 68, 255)
    fill_rgb = (wood_tone[0], wood_tone[1], wood_tone[2], 255)

    # Outer disc + engraved inner ring
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fill_rgb, outline=rim_rgb, width=2)
    r_in = r * 0.80
    draw.ellipse([cx - r_in, cy - r_in, cx + r_in, cy + r_in], outline=ink_rgb, width=2)

    ch = PIECE_CHARS[code]
    font = _find_cjk_font(size=int(diameter * 0.56))
    bbox = draw.textbbox((0, 0), ch, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    tx = cx - tw / 2.0 - bbox[0]
    ty = cy - th / 2.0 - bbox[1]
    draw.text((tx, ty), ch, fill=ink_rgb, font=font)

    if angle_deg != 0.0:
        img = img.rotate(angle_deg, resample=Image.Resampling.BICUBIC, expand=False)

    # Composite onto uniform neutral background for standalone crop
    bg = Image.new("RGBA", (canvas_size, canvas_size), (wood_tone[0], wood_tone[1], wood_tone[2], 255))
    comp = Image.alpha_composite(bg, img).convert("RGB")
    arr_rgb = np.array(comp)[pad : pad + diameter, pad : pad + diameter]
    return cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2BGR)


def augment_piece_samples(
    templates: Dict[str, List[np.ndarray]],
    samples_per_class: int = 160,
    rotate_360: bool = True,
    out_size: int = 64,
    seed: int = 42,
) -> Tuple[List[np.ndarray], List[str]]:
    """Augment reference piece crops into a balanced training dataset.

    Works identically on synthetic reference discs OR real crops extracted from your home board!
    """
    rng = np.random.default_rng(seed)
    images: List[np.ndarray] = []
    labels: List[str] = []

    yy, xx = np.ogrid[:out_size, :out_size]
    c = (out_size - 1) / 2.0
    circ_mask = ((xx - c) ** 2 + (yy - c) ** 2) <= (c * 0.94) ** 2

    for code in PIECE_CLASSES:
        base_list = templates.get(code, [])
        if not base_list:
            raise ValueError(f"Missing reference template for piece '{code}'")
        for _ in range(samples_per_class):
            src = base_list[int(rng.integers(0, len(base_list)))].copy()
            src = cv2.resize(src, (out_size, out_size), interpolation=cv2.INTER_AREA)

            # Random rotation: full 0-360 for rotation-invariant CNN vs. +-10 deg for upright ablation
            angle = float(rng.uniform(0.0, 360.0)) if rotate_360 else float(rng.uniform(-10.0, 10.0))
            scale = float(rng.uniform(0.84, 1.15))
            tx = float(rng.uniform(-3.5, 3.5))
            ty = float(rng.uniform(-3.5, 3.5))

            M = cv2.getRotationMatrix2D((out_size / 2.0, out_size / 2.0), angle, scale)
            M[0, 2] += tx
            M[1, 2] += ty
            aug = cv2.warpAffine(src, M, (out_size, out_size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

            # Directional shadow/illumination gradient + brightness/contrast jitter (matches real indoor photos!)
            alpha = float(rng.uniform(0.68, 1.25))
            beta = float(rng.uniform(-28.0, 24.0))
            aug_f = aug.astype(np.float32) * alpha + beta
            if rng.random() < 0.50:
                ang_rad = float(rng.uniform(0.0, 2.0 * np.pi))
                ramp = ((xx - c) * np.cos(ang_rad) + (yy - c) * np.sin(ang_rad)) / (out_size * 0.5)
                strength = float(rng.uniform(0.10, 0.28))
                aug_f *= (1.0 + strength * ramp)[:, :, None]
            aug = np.clip(aug_f, 0, 255).astype(np.uint8)

            if rng.random() < 0.35:
                k = int(rng.choice([3, 5]))
                aug = cv2.GaussianBlur(aug, (k, k), float(rng.uniform(0.4, 1.1)))

            if rng.random() < 0.25:
                # Simulate small specular highlight/glare on glossy plastic pieces
                gx = float(rng.uniform(12, out_size - 12))
                gy = float(rng.uniform(12, out_size - 12))
                sigma = float(rng.uniform(6.0, 14.0))
                glare = np.exp(-(((xx - gx) ** 2 + (yy - gy) ** 2) / (2.0 * sigma ** 2)))
                glare_strength = float(rng.uniform(35.0, 85.0))
                aug = np.clip(aug.astype(np.float32) + glare[:, :, None] * glare_strength, 0, 255).astype(np.uint8)

            if rng.random() < 0.30:
                noise = rng.normal(0.0, float(rng.uniform(2.0, 7.0)), aug.shape)
                aug = np.clip(aug.astype(np.float32) + noise, 0, 255).astype(np.uint8)

            bg = np.median(aug[circ_mask], axis=0).astype(np.uint8)
            aug[~circ_mask] = bg

            images.append(aug)
            labels.append(code)

    return images, labels


def random_legal_board(num_pieces: int = 22, seed: Optional[int] = None) -> List[List[Optional[str]]]:
    """Sample a random legal midgame Xiangqi board state."""
    rng = np.random.default_rng(seed)
    board = empty_board()
    occupied = set()

    # Always place both Generals legally inside their Palaces
    for g_code, rows in (("k", range(0, 3)), ("K", range(7, 10))):
        r = int(rng.choice(list(rows)))
        c = int(rng.choice([3, 4, 5]))
        board[r][c] = g_code
        occupied.add((r, c))

    # Build pool of remaining legal piece inventory
    pool: List[str] = []
    for code, mx in MAX_PIECE_COUNTS.items():
        if code in ("K", "k"):
            continue
        pool.extend([code] * mx)
    rng.shuffle(pool)

    target = min(max(2, num_pieces), 32)
    for code in pool:
        if len(occupied) >= target:
            break
        candidates = [
            (r, c)
            for r in range(BOARD_ROWS)
            for c in range(BOARD_COLS)
            if (r, c) not in occupied and is_legal_position(code, r, c, strict_pawn=True)
        ]
        if not candidates:
            continue
        r, c = candidates[int(rng.integers(0, len(candidates)))]
        board[r][c] = code
        occupied.add((r, c))

    return board


def render_synthetic_board_photo(
    board: Sequence[Sequence[Optional[str]]],
    geom: Optional[BoardGeometry] = None,
    rotate_pieces: bool = True,
    placement_jitter_px: float = 4.0,
    perspective_tilt: float = 0.0,
    add_glare_shadow: bool = False,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """Render a realistic Xiangqi board image (optionally tilted on a dark table) + ground-truth grid corners & FEN."""
    rng = np.random.default_rng(seed)
    geom = geom or BoardGeometry(cell_size=80, margin=60)
    w, h = geom.image_width, geom.image_height

    # Wooden board base with subtle grain
    board_img = np.full((h, w, 3), (128, 176, 214), dtype=np.uint8)  # warm wood in BGR
    grain = rng.normal(0, 4.5, (h, w, 1))
    board_img = np.clip(board_img.astype(np.float32) + grain, 0, 255).astype(np.uint8)

    line_col = (42, 42, 48)
    m = geom.margin
    cs = geom.cell_size

    # Outer double border + 10 horizontal lines
    cv2.rectangle(board_img, (m - 8, m - 8), (m + 8 * cs + 8, m + 9 * cs + 8), line_col, 3)
    for r in range(BOARD_ROWS):
        y = m + r * cs
        cv2.line(board_img, (m, y), (m + 8 * cs, y), line_col, 2)

    # 9 vertical lines (broken across the River between row 4 and row 5, except outer cols 0 & 8)
    for c in range(BOARD_COLS):
        x = m + c * cs
        if c in (0, 8):
            cv2.line(board_img, (x, m), (x, m + 9 * cs), line_col, 2)
        else:
            cv2.line(board_img, (x, m), (x, m + 4 * cs), line_col, 2)
            cv2.line(board_img, (x, m + 5 * cs), (x, m + 9 * cs), line_col, 2)

    # Palace diagonals
    for r0 in (0, 7):
        cv2.line(board_img, (m + 3 * cs, m + r0 * cs), (m + 5 * cs, m + (r0 + 2) * cs), line_col, 2)
        cv2.line(board_img, (m + 5 * cs, m + r0 * cs), (m + 3 * cs, m + (r0 + 2) * cs), line_col, 2)

    # Place circular Xiangqi pieces on intersections
    piece_d = int(round(cs * 0.80))
    piece_r = piece_d // 2
    yy, xx = np.ogrid[:piece_d, :piece_d]
    cc = (piece_d - 1) / 2.0
    disc_mask = ((xx - cc) ** 2 + (yy - cc) ** 2) <= (cc * 0.98) ** 2

    for r in range(BOARD_ROWS):
        for c in range(BOARD_COLS):
            code = board[r][c]
            if code is None:
                continue
            gx, gy = geom.intersection_xy(r, c)
            jx = float(rng.uniform(-placement_jitter_px, placement_jitter_px))
            jy = float(rng.uniform(-placement_jitter_px, placement_jitter_px))
            cx, cy = int(round(gx + jx)), int(round(gy + jy))
            ang = float(rng.uniform(0.0, 360.0)) if rotate_pieces else float(rng.uniform(-6.0, 6.0))
            disc = render_piece_disc(code, diameter=piece_d, angle_deg=ang)

            # Soft drop shadow under piece
            cv2.circle(board_img, (cx + 3, cy + 4), piece_r, (70, 95, 120), -1)

            x0, y0 = cx - piece_r, cy - piece_r
            x1, y1 = x0 + piece_d, y0 + piece_d
            roi = board_img[y0:y1, x0:x1]
            roi[disc_mask] = disc[disc_mask]

    if add_glare_shadow:
        # Smooth lighting gradient (uneven room light + slight specular hotspot)
        Y, X = np.mgrid[0:h, 0:w].astype(np.float32)
        grad = 0.82 + 0.34 * (X / w) * 0.6 + 0.25 * (1.0 - Y / h) * 0.4
        gx = float(rng.uniform(w * 0.2, w * 0.8))
        gy = float(rng.uniform(h * 0.2, h * 0.8))
        glare = 42.0 * np.exp(-(((X - gx) ** 2 + (Y - gy) ** 2) / (2.0 * 110.0 ** 2)))
        board_img = np.clip(board_img.astype(np.float32) * grad[:, :, None] + glare[:, :, None], 0, 255).astype(np.uint8)
        board_img = cv2.GaussianBlur(board_img, (3, 3), 0.5)

    # Embed board onto a darker table canvas + optional projective tilt (Chap 04!)
    table_pad = 120
    tw, th = w + 2 * table_pad, h + 2 * table_pad
    table = np.full((th, tw, 3), (45, 50, 56), dtype=np.uint8)
    table = np.clip(table.astype(np.float32) + rng.normal(0, 3.0, table.shape), 0, 255).astype(np.uint8)

    src_board_quad = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    dst_board_quad = src_board_quad + np.array([table_pad, table_pad], dtype=np.float32)

    if perspective_tilt > 0:
        t = perspective_tilt
        # Simulate holding a phone at an angle: top edge narrows & shifts slightly
        dst_board_quad[0] += np.array([w * 0.08 * t, h * 0.05 * t], dtype=np.float32)
        dst_board_quad[1] += np.array([-w * 0.08 * t, h * 0.04 * t], dtype=np.float32)
        dst_board_quad[2] += np.array([w * 0.03 * t, -h * 0.03 * t], dtype=np.float32)
        dst_board_quad[3] += np.array([-w * 0.03 * t, -h * 0.02 * t], dtype=np.float32)

    H = cv2.getPerspectiveTransform(src_board_quad, dst_board_quad)
    warped_board = cv2.warpPerspective(board_img, H, (tw, th))
    mask_board = cv2.warpPerspective(np.full((h, w), 255, dtype=np.uint8), H, (tw, th))
    photo = table.copy()
    photo[mask_board > 128] = warped_board[mask_board > 128]

    # Map the 4 canonical inner grid corners into the photo for ground-truth evaluation
    grid_corners_h = cv2.perspectiveTransform(geom.outer_grid_corners().reshape(-1, 1, 2), H).reshape(4, 2)
    return photo, grid_corners_h, board_to_fen(board)
