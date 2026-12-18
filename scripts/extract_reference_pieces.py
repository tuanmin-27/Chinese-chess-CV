"""Zero-manual-labeling helper: extract all 14 real piece templates from starting-position board photos!

How to use with your physical home Cờ Tướng board:
  1) Set up your board in the standard starting position (all 32 pieces on their home intersections).
  2) Take 3-5 photos under slightly different lighting/angles (pieces upright or rotated).
  3) Run:
       python scripts/extract_reference_pieces.py --images photo1.jpg photo2.jpg
  4) Click the 4 outer grid corners (Top-Left -> Top-Right -> Bottom-Right -> Bottom-Left).
  5) All 32 pieces are automatically cropped and saved into data/raw/reference_pieces/<CODE>/!
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.board_rectifier import BoardGeometry, select_corners_interactive, warp_board
from src.piece_detector import crop_piece_disc
from src.xiangqi_constants import BOARD_COLS, BOARD_ROWS, INITIAL_FEN, fen_to_board


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-extract labeled piece templates from starting-position board photos.")
    parser.add_argument("--images", nargs="+", required=True, help="Paths to starting-position photos of your real board.")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "raw" / "reference_pieces")
    parser.add_argument("--flipped", action="store_true", help="Set if Red is at the TOP of your photos instead of the bottom.")
    args = parser.parse_args()

    geom = BoardGeometry(cell_size=80, margin=60)
    init_board = fen_to_board(INITIAL_FEN)
    if args.flipped:
        init_board = [row[::-1] for row in init_board[::-1]]

    saved_count = 0
    for img_idx, img_path in enumerate(args.images):
        bgr = cv2.imread(img_path)
        if bgr is None:
            print(f"[WARN] Could not read {img_path}, skipping.")
            continue

        print(f"[INFO] Click the 4 outer GRID corners (TL, TR, BR, BL) for: {img_path}")
        corners = select_corners_interactive(bgr)
        warped, _, _ = warp_board(bgr, corners, geom=geom)

        piece_r = geom.cell_size * 0.41
        for r in range(BOARD_ROWS):
            for c in range(BOARD_COLS):
                code = init_board[r][c]
                if code is None:
                    continue
                gx, gy = geom.intersection_xy(r, c)
                crop = crop_piece_disc(warped, gx, gy, piece_r, out_size=64)
                cls_dir = args.out_dir / code
                cls_dir.mkdir(parents=True, exist_ok=True)
                out_file = cls_dir / f"img{img_idx}_r{r}_c{c}.png"
                cv2.imwrite(str(out_file), crop)
                saved_count += 1

    print(f"[DONE] Saved {saved_count} labeled piece crops into {args.out_dir}")


if __name__ == "__main__":
    main()
