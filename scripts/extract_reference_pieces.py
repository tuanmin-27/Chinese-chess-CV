"""Zero-manual-labeling helper: extract all 14 real piece templates from starting-position board photos!

Supports both automatic corner detection (--auto) and interactive 4-corner clicking.
When --auto is enabled, it rectifies each starting-position photo via CIELAB board hull,
snaps every piece to its exact white-disc centroid via Lab+Watershed, and saves crisp
centered 64x64 labeled templates into data/raw/reference_pieces/<CODE>/.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.board_rectifier import (
    BoardGeometry,
    auto_orient_warped_board,
    detect_board_corners_auto,
    select_corners_interactive,
    warp_board,
)
from src.config import MANUAL_GRID_PADDING, REAL_BOARD_CFG, REAL_REF_DIR
from src.piece_detector import crop_piece_disc, detect_pieces_lab_peaks
from src.xiangqi_constants import BOARD_COLS, BOARD_ROWS, INITIAL_FEN, fen_to_board, piece_color, piece_folder_name


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Auto-extract labeled piece templates from starting-position board photos."
    )
    parser.add_argument("--images", nargs="+", required=True, help="Starting-position photos of your real board.")
    parser.add_argument("--out-dir", type=Path, default=REAL_REF_DIR)
    parser.add_argument("--auto", action="store_true", help="Use automatic CIELAB board corner detection.")
    parser.add_argument("--pad-x", type=float, default=REAL_BOARD_CFG.padding_x, help="Outer horizontal border padding ratio (auto mode).")
    parser.add_argument("--pad-y", type=float, default=REAL_BOARD_CFG.padding_y, help="Outer vertical border padding ratio (auto mode).")
    parser.add_argument("--detected-only", action="store_true", help="Save only cleanly centered detected piece discs.")
    parser.add_argument("--flipped", action="store_true", help="Set if Red is at the TOP instead of the bottom.")
    args = parser.parse_args()

    geom = BoardGeometry(cell_size=REAL_BOARD_CFG.cell_size, margin=REAL_BOARD_CFG.margin)
    init_board = fen_to_board(INITIAL_FEN)
    if args.flipped:
        init_board = [row[::-1] for row in init_board[::-1]]

    saved_count = 0
    for img_idx, img_path in enumerate(args.images):
        bgr = cv2.imread(img_path)
        if bgr is None:
            print(f"[WARN] Could not read {img_path}, skipping.")
            continue

        if args.auto:
            corners, method = detect_board_corners_auto(bgr)
            if corners is None:
                print(f"[WARN] Auto corner detection failed for {img_path}; falling back to interactive click.")
                corners = select_corners_interactive(bgr)
                warped, H, H_inv = warp_board(
                    bgr, corners, geom=geom, board_padding_ratio=MANUAL_GRID_PADDING[0], board_padding_y=MANUAL_GRID_PADDING[1]
                )
            else:
                print(f"[INFO] {Path(img_path).name}: auto corners via {method}")
                warped, H, H_inv = warp_board(
                    bgr,
                    corners,
                    geom=geom,
                    board_padding_ratio=args.pad_x,
                    board_padding_y=args.pad_y,
                    auto_portrait=REAL_BOARD_CFG.auto_portrait,
                )
        else:
            print(f"[INFO] Click the 4 outer GRID corners (TL, TR, BR, BL) for: {img_path}")
            corners = select_corners_interactive(bgr)
            warped, H, H_inv = warp_board(
                bgr, corners, geom=geom, board_padding_ratio=MANUAL_GRID_PADDING[0], board_padding_y=MANUAL_GRID_PADDING[1]
            )

        # Refine crop centers using CIELAB + Distance-Transform Peaks so every piece is centered!
        warped, H, H_inv, det_list, flipped = auto_orient_warped_board(
            warped, H, H_inv, geom, lambda img: detect_pieces_lab_peaks(img, geom=geom)
        )
        detected = {(d.row, d.col): d for d in det_list}
        if flipped:
            print(f"[INFO] {Path(img_path).name}: auto-rotated 180 deg so Red is at the bottom.")

        piece_r = geom.cell_size * 0.40
        for r in range(BOARD_ROWS):
            for c in range(BOARD_COLS):
                code = init_board[r][c]
                if code is None:
                    continue
                if (r, c) in detected:
                    det = detected[(r, c)]
                    # Sanity check: skip crop if its detected color disagrees with expected piece color
                    if det.color_hint != piece_color(code):
                        continue
                    crop = det.crop_bgr
                else:
                    # Only fall back to grid crop when allowed and high confidence (>=28 pieces aligned)
                    if args.detected_only or len(detected) < 28:
                        continue
                    gx, gy = geom.intersection_xy(r, c)
                    crop = crop_piece_disc(warped, gx, gy, piece_r, out_size=64)
                cls_dir = args.out_dir / piece_folder_name(code)
                cls_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(cls_dir / f"img{img_idx}_r{r}_c{c}.png"), crop)
                saved_count += 1

    print(f"[DONE] Saved {saved_count} centered real piece crops across 14 classes into {args.out_dir}")


if __name__ == "__main__":
    main()
