"""Single-image inference CLI: Photo -> Piece Counts + Xiangqi FEN + Annotated Image."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.piece_recognizers import CNNPieceRecognizer
from src.pipeline import run_board_pipeline
from src.xiangqi_constants import PIECE_NAMES_EN


def main() -> None:
    parser = argparse.ArgumentParser(description="Recognize and count Chinese Chess pieces from a board photo.")
    parser.add_argument("--image", required=True, help="Path to input board photo.")
    parser.add_argument("--weights", type=Path, default=ROOT / "checkpoints" / "xiangqi_cnn_rot360.pt")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "infer_result.png")
    parser.add_argument("--interactive", action="store_true", help="Click 4 board corners manually if auto-detection fails.")
    parser.add_argument("--detector", choices=["hough", "grid"], default="hough")
    parser.add_argument("--no-rules", action="store_true", help="Disable Xiangqi rule-constrained decoding.")
    parser.add_argument("--padding-ratio", type=float, default=0.0, help="Outer wooden board margin ratio if corners are outer board edges.")
    args = parser.parse_args()

    bgr = cv2.imread(args.image)
    if bgr is None:
        raise FileNotFoundError(f"Could not load image: {args.image}")
    if not args.weights.exists():
        raise FileNotFoundError(
            f"Weights not found at {args.weights}. Run `python scripts/run_experiments.py` first to train them."
        )

    rec = CNNPieceRecognizer.load(args.weights)
    result = run_board_pipeline(
        bgr,
        recognizer=rec,
        board_padding_ratio=args.padding_ratio,
        interactive_fallback=args.interactive,
        detector_mode=args.detector,
        use_xiangqi_rules=not args.no_rules,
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
    print(f"Saved overlay : {args.out}")


if __name__ == "__main__":
    main()
