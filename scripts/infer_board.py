"""Single-image inference CLI: Midgame Photo -> Piece Counts + Xiangqi FEN + Best-Move Arrow."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.piece_recognizers import CNNPieceRecognizer
from src.pipeline import run_board_pipeline
from src.xiangqi_constants import CLASS_TO_IDX, PIECE_NAMES_EN


def _parse_fixes(fix_args: list[str]) -> Dict[Tuple[int, int], Optional[str]]:
    """Parse overrides like '7,1=C' or '2,3=.' (clear square)."""
    fixes: Dict[Tuple[int, int], Optional[str]] = {}
    for item in fix_args:
        rc_str, code = item.split("=", 1)
        r_str, c_str = rc_str.split(",", 1)
        r, c = int(r_str.strip()), int(c_str.strip())
        code = code.strip()
        if code in ("", ".", "none", "None"):
            fixes[(r, c)] = None
        elif code in CLASS_TO_IDX:
            fixes[(r, c)] = code
        else:
            raise ValueError(f"Invalid piece code '{code}' in --fix {item}")
    return fixes


def main() -> None:
    parser = argparse.ArgumentParser(description="Recognize Chinese Chess board & suggest best next move.")
    parser.add_argument("--image", required=True, help="Path to input board photo.")
    parser.add_argument("--weights", type=Path, default=ROOT / "checkpoints" / "xiangqi_cnn_rot360.pt")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "infer_result.png")
    parser.add_argument("--interactive", action="store_true", help="Click 4 board corners manually if auto fails.")
    parser.add_argument("--detector", choices=["lab_watershed", "hough", "grid"], default="lab_watershed")
    parser.add_argument("--no-rules", action="store_true", help="Disable Xiangqi rule-constrained decoding.")
    parser.add_argument("--pad-x", type=float, default=0.54, help="Horizontal outer board border ratio.")
    parser.add_argument("--pad-y", type=float, default=0.40, help="Vertical outer board border ratio.")
    parser.add_argument("--side", choices=["red", "black"], default="red", help="Side to suggest a move for.")
    parser.add_argument("--no-move", action="store_true", help="Skip best-move engine suggestion.")
    parser.add_argument("--engine", type=Path, default=None, help="Optional path to Pikafish / Fairy-Stockfish UCI binary.")
    parser.add_argument("--fix", nargs="*", default=[], help="Quick square fixes like --fix 7,1=C 2,3=.")
    args = parser.parse_args()

    bgr = cv2.imread(args.image)
    if bgr is None:
        raise FileNotFoundError(f"Could not load image: {args.image}")
    if not args.weights.exists():
        raise FileNotFoundError(
            f"Weights not found at {args.weights}. Run `python scripts/run_experiments.py` first to train them."
        )

    rec = CNNPieceRecognizer.load(args.weights)
    fixes = _parse_fixes(args.fix)
    result = run_board_pipeline(
        bgr,
        recognizer=rec,
        board_padding_ratio=args.pad_x,
        board_padding_y=args.pad_y,
        interactive_fallback=args.interactive,
        detector_mode=args.detector,
        use_xiangqi_rules=not args.no_rules,
        manual_fixes=fixes,
        suggest_move_side=None if args.no_move else args.side,
        engine_path=args.engine,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), result.annotated_bgr)

    print(f"Corner method : {result.corner_method}")
    print(f"Latency       : {result.latency_ms:.1f} ms")
    print(f"Detected      : {len(result.detections)} pieces")
    print(f"Xiangqi FEN   : {result.fen}")
    print("Piece Counts  :")
    for code, cnt in sorted(result.piece_counts.items()):
        print(f"  {code} ({PIECE_NAMES_EN[code]:15s}): {cnt}")
    if result.move_advice is not None:
        print(f"Best Move     : {result.move_advice.describe()}")
    print(f"Saved overlay : {args.out}")


if __name__ == "__main__":
    main()
