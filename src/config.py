"""Shared immutable configurations and canonical paths for Chinese-chess-CV."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Data directories
DATA_DIR = PROJECT_ROOT / "data"
ANNOTATIONS_DIR = DATA_DIR / "annotations"
REAL_GT_CSV = ANNOTATIONS_DIR / "real_test_gt.csv"
TEMPLATE_MANIFEST_CSV = ANNOTATIONS_DIR / "template_manifest.csv"
REAL_REF_DIR = DATA_DIR / "raw" / "reference_pieces"
REAL_TEST_DIR = DATA_DIR / "raw" / "test_boards"
SAMPLES_DIR = DATA_DIR / "samples"

# Checkpoints
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
REAL_CNN_ROT360_CKPT = CHECKPOINTS_DIR / "xiangqi_cnn_real_rot360.pt"
REAL_CNN_NOROT_CKPT = CHECKPOINTS_DIR / "xiangqi_cnn_real_norot.pt"
SYNTH_CNN_CKPT = CHECKPOINTS_DIR / "xiangqi_cnn_synthetic.pt"
RETRAINED_CKPT_DIR = CHECKPOINTS_DIR / "retrained"

# Official committed results vs. untracked intermediate outputs
RESULTS_DIR = PROJECT_ROOT / "results"
REAL_RESULTS_DIR = RESULTS_DIR / "real"
SYNTH_RESULTS_DIR = RESULTS_DIR / "synthetic"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
REAL_OUTPUTS_DIR = OUTPUTS_DIR / "real"
SYNTH_OUTPUTS_DIR = OUTPUTS_DIR / "synthetic"
INFERENCE_OUTPUTS_DIR = OUTPUTS_DIR / "inference"

# Report & documentation visuals
REPORT_GRAPHICS_DIR = PROJECT_ROOT / "report" / "graphics"
DOCS_DIR = PROJECT_ROOT / "docs"

# Reproducibility & pipeline defaults
RANDOM_SEED = 42
MANUAL_GRID_PADDING: Tuple[float, float] = (0.0, 0.0)
LAP_BLUR_THRESHOLD = 28.0


@dataclass(frozen=True)
class BoardConfig:
    """Immutable geometric configuration for top-down board rectification."""

    cell_size: int
    margin: int
    padding_x: float
    padding_y: float
    auto_portrait: bool = True


# Real physical boards: auto detector locates outer wooden border -> pad inward to 9x10 grid.
REAL_BOARD_CFG = BoardConfig(
    cell_size=80,
    margin=70,
    padding_x=0.54,
    padding_y=0.40,
    auto_portrait=True,
)

# Synthetic boards: renderer supplies exact 4 outer grid intersections -> zero border padding.
SYNTH_BOARD_CFG = BoardConfig(
    cell_size=80,
    margin=60,
    padding_x=0.0,
    padding_y=0.0,
    auto_portrait=False,
)
