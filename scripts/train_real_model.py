"""Train the 360-degree rotation-invariant CNN directly on real extracted piece templates."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.piece_recognizers import CNNPieceRecognizer
from src.synthetic_generator import augment_piece_samples
from src.xiangqi_constants import PIECE_CLASSES, piece_folder_name


def load_real_templates(ref_dir: Path) -> Dict[str, List[np.ndarray]]:
    templates: Dict[str, List[np.ndarray]] = {}
    for code in PIECE_CLASSES:
        folder = ref_dir / piece_folder_name(code)
        imgs = [cv2.imread(str(p)) for p in sorted(folder.glob("*.png")) + sorted(folder.glob("*.jpg"))]
        imgs = [im for im in imgs if im is not None]
        if not imgs:
            raise FileNotFoundError(f"No reference crops found in {folder}. Run extract_reference_pieces.py first.")
        templates[code] = imgs
    return templates


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 360-deg Xiangqi CNN on real board piece templates.")
    parser.add_argument("--ref-dir", type=Path, default=ROOT / "data" / "raw" / "reference_pieces")
    parser.add_argument("--out", type=Path, default=ROOT / "checkpoints" / "xiangqi_cnn_rot360.pt")
    parser.add_argument("--samples-per-class", type=int, default=160)
    parser.add_argument("--epochs", type=int, default=18)
    args = parser.parse_args()

    templates = load_real_templates(args.ref_dir)
    total_raw = sum(len(v) for v in templates.values())
    print(f"[INFO] Loaded {total_raw} real piece crops across 14 classes from {args.ref_dir}")

    X, y = augment_piece_samples(templates, samples_per_class=args.samples_per_class, rotate_360=True, seed=42)
    print(f"[INFO] Generated {len(X)} augmented 360-deg training samples ({args.samples_per_class}/class)")

    rec = CNNPieceRecognizer(name="CNN (360-rot, real board)")
    t0 = time.perf_counter()
    hist = rec.fit(X, y, epochs=args.epochs, batch_size=64, lr=2.5e-3)
    rec.save(args.out)
    print(
        f"[DONE] Trained in {time.perf_counter() - t0:.1f}s | "
        f"final loss={hist['loss'][-1]:.4f}, acc={hist['acc'][-1]*100:.1f}% | saved -> {args.out}"
    )


if __name__ == "__main__":
    main()
