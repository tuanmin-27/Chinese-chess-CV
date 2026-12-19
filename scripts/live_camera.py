"""Native OpenCV Live Webcam Xiangqi AR Move Assistant (zero browser needed).

Controls while running:
  r / b  -> Switch side to move (Red / Black)
  s / c  -> Switch recognizer (SIFT 99.1% / CNN fastest)
  space  -> Pause / Resume auto-scanning
  q / ESC -> Quit
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.piece_recognizers import CNNPieceRecognizer, SIFTPieceRecognizer
from src.pipeline import run_board_pipeline
from src.xiangqi_constants import PIECE_CLASSES, piece_folder_name


def main() -> None:
    parser = argparse.ArgumentParser(description="Live OpenCV webcam Xiangqi best-move overlay.")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (0=default laptop cam, 1=USB/DroidCam).")
    parser.add_argument("--side", choices=["red", "black"], default="red")
    parser.add_argument("--recognizer", choices=["sift", "cnn"], default="sift")
    parser.add_argument("--interval", type=float, default=1.0, help="Seconds between automatic board scans.")
    parser.add_argument("--ref-dir", type=Path, default=ROOT / "data" / "raw" / "reference_pieces")
    parser.add_argument("--weights", type=Path, default=ROOT / "checkpoints" / "xiangqi_cnn_rot360.pt")
    args = parser.parse_args()

    templates = {}
    for code in PIECE_CLASSES:
        folder = args.ref_dir / piece_folder_name(code)
        templates[code] = [cv2.imread(str(p)) for p in sorted(folder.glob("*.png")) if cv2.imread(str(p)) is not None]

    recs = {"sift": SIFTPieceRecognizer(templates)}
    if args.weights.exists():
        recs["cnn"] = CNNPieceRecognizer.load(args.weights)

    rec_key = args.recognizer if args.recognizer in recs else "sift"
    side = args.side
    paused = False

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {args.camera}.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    last_scan = 0.0
    last_result = None
    print("[LIVE] Point camera at board. Keys: [r/b] side, [s/c] SIFT/CNN, [space] pause, [q] quit.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            now = time.perf_counter()
            if (not paused) and (now - last_scan >= args.interval):
                last_scan = now
                sharp = float(cv2.Laplacian(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
                if sharp >= 28.0:
                    try:
                        last_result = run_board_pipeline(
                            frame,
                            recognizer=recs[rec_key],
                            detector_mode="lab_watershed",
                            use_xiangqi_rules=True,
                            suggest_move_side=side,
                        )
                    except Exception:
                        pass

            disp = last_result.ar_bgr.copy() if last_result is not None else frame.copy()
            hud = f"Side: {side.upper()} | {rec_key.upper()} | {'PAUSED' if paused else 'AUTO-SCAN'}"
            if last_result is not None and last_result.move_advice is not None:
                hud += f" | BEST: {last_result.move_advice.piece_code} {last_result.move_advice.uci} ({last_result.move_advice.score_cp:+d}cp)"
            cv2.rectangle(disp, (0, 0), (disp.shape[1], 36), (20, 20, 20), -1)
            cv2.putText(disp, hud, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 110), 2, cv2.LINE_AA)
            cv2.imshow("Xiangqi Live AR Assistant", disp)

            if last_result is not None:
                cv2.imshow("Rectified Board", cv2.resize(last_result.annotated_bgr, (520, 580)))

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("r"):
                side = "red"
            elif key == ord("b"):
                side = "black"
            elif key == ord("s"):
                rec_key = "sift"
            elif key == ord("c") and "cnn" in recs:
                rec_key = "cnn"
            elif key == ord(" "):
                paused = not paused
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
