"""Train the 360-degree rotation-invariant CNN directly on real extracted piece templates."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import RANDOM_SEED, REAL_CNN_ROT360_CKPT, REAL_REF_DIR
from src.piece_recognizers import CNNPieceRecognizer, load_piece_templates
from src.synthetic_generator import augment_piece_samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 360-deg Xiangqi CNN on real board piece templates.")
    parser.add_argument("--ref-dir", type=Path, default=REAL_REF_DIR)
    parser.add_argument("--out", type=Path, default=REAL_CNN_ROT360_CKPT)
    parser.add_argument("--samples-per-class", type=int, default=160)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    if args.out.exists():
        parser.error(f"Checkpoint already exists: {args.out}. Choose a new --out path to preserve it.")

    templates = load_piece_templates(args.ref_dir)
    total_raw = sum(len(v) for v in templates.values())
    print(f"[INFO] Loaded {total_raw} real piece crops across 14 classes from {args.ref_dir}")

    X, y = augment_piece_samples(templates, samples_per_class=args.samples_per_class, rotate_360=True, seed=args.seed)
    print(f"[INFO] Generated {len(X)} augmented 360-deg training samples ({args.samples_per_class}/class)")

    torch.manual_seed(args.seed)
    rec = CNNPieceRecognizer(name="CNN (360-rot, real board)")
    t0 = time.perf_counter()
    hist = rec.fit(X, y, epochs=args.epochs, batch_size=64, lr=2.5e-3, seed=args.seed)
    rec.save(args.out)
    print(
        f"[DONE] Trained in {time.perf_counter() - t0:.1f}s | "
        f"final loss={hist['loss'][-1]:.4f}, acc={hist['acc'][-1]*100:.1f}% | saved -> {args.out}"
    )


if __name__ == "__main__":
    main()
