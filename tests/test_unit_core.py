"""Core unit tests for configs, homography round-trip, aliases, CJK font, synthetic isolation, and web CNN fallback."""

from __future__ import annotations

import dataclasses
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from app.live_web_app import LiveAssistantState
from scripts.run_experiments import load_benchmark_templates
from src.board_rectifier import BoardGeometry, auto_orient_warped_board, make_r180_matrix, warp_board
from src.config import REAL_BOARD_CFG, SYNTH_BOARD_CFG
from src.piece_detector import (
    DetectedPiece,
    classify_piece_color_hsv,
    classify_piece_color_rgb_lab,
    detect_pieces_lab_peaks,
    detect_pieces_lab_watershed,
)
from src.rule_postprocessor import decode_with_xiangqi_rules
from src.synthetic_generator import _find_cjk_font, render_piece_disc, verify_cjk_font_support
from src.xiangqi_constants import INITIAL_FEN, PIECE_CLASSES, board_to_fen, fen_to_board


class CoreUnitTests(unittest.TestCase):
    def test_configs_are_immutable_and_distinct(self):
        self.assertEqual((REAL_BOARD_CFG.cell_size, REAL_BOARD_CFG.margin), (80, 70))
        self.assertEqual((REAL_BOARD_CFG.padding_x, REAL_BOARD_CFG.padding_y), (0.54, 0.40))
        self.assertEqual((SYNTH_BOARD_CFG.cell_size, SYNTH_BOARD_CFG.margin), (80, 60))
        self.assertEqual((SYNTH_BOARD_CFG.padding_x, SYNTH_BOARD_CFG.padding_y), (0.0, 0.0))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            REAL_BOARD_CFG.margin = 60  # type: ignore[misc]

    def test_fen_round_trip(self):
        board = fen_to_board(INITIAL_FEN)
        self.assertEqual(board_to_fen(board).split()[0], INITIAL_FEN)

    def test_backward_compatible_aliases(self):
        self.assertIs(detect_pieces_lab_watershed, detect_pieces_lab_peaks)
        self.assertIs(classify_piece_color_hsv, classify_piece_color_rgb_lab)

    def test_r180_homography_round_trip(self):
        geom = BoardGeometry(cell_size=80, margin=70)
        img = np.zeros((1000, 900, 3), dtype=np.uint8)
        src = np.float32([[80, 60], [820, 90], [850, 940], [50, 920]])
        warped, H, H_inv = warp_board(img, src, geom=geom, board_padding_ratio=0.54, board_padding_y=0.40)

        def fake_detector(im):
            # Red at top before flip -> triggers flip; Red at bottom after flip
            if np.mean(im[:10]) == 0 and fake_detector.calls == 0:
                fake_detector.calls += 1
                return [
                    DetectedPiece(1, 4, 0, 0, 20, "red", 0.9, np.zeros((64, 64, 3), np.uint8)),
                    DetectedPiece(8, 4, 0, 0, 20, "black", 0.1, np.zeros((64, 64, 3), np.uint8)),
                ]
            return [
                DetectedPiece(8, 4, 0, 0, 20, "red", 0.9, np.zeros((64, 64, 3), np.uint8)),
                DetectedPiece(1, 4, 0, 0, 20, "black", 0.1, np.zeros((64, 64, 3), np.uint8)),
            ]

        fake_detector.calls = 0
        _, H_new, H_inv_new, _, flipped = auto_orient_warped_board(warped, H, H_inv, geom, fake_detector)
        self.assertTrue(flipped)
        self.assertTrue(np.allclose(H_new @ H_inv_new, np.eye(3), atol=1e-6))
        R180 = make_r180_matrix(geom.image_width, geom.image_height)
        self.assertTrue(np.allclose(R180 @ R180, np.eye(3), atol=1e-9))

    def test_cjk_font_renders_14_distinct_glyphs(self):
        font = _find_cjk_font(size=36, strict=True)
        self.assertTrue(verify_cjk_font_support(font))

    def test_synthetic_template_isolation(self):
        # Even if ref_dir points to real templates (or a non-existent dir), default mode uses synthetic discs
        tpl_default = load_benchmark_templates(use_real_templates=False, ref_dir=Path("/nonexistent_dir_12345"))
        self.assertEqual(set(tpl_default.keys()), set(PIECE_CLASSES))
        for code in PIECE_CLASSES:
            self.assertEqual(len(tpl_default[code]), 1)
            expected = render_piece_disc(code, diameter=64, angle_deg=0.0)
            self.assertTrue(np.array_equal(tpl_default[code][0], expected))

    def test_hungarian_enforces_max_one_general(self):
        dets = [
            DetectedPiece(9, 4, 0, 0, 20, "red", 0.95, np.zeros((64, 64, 3), np.uint8)),
            DetectedPiece(8, 4, 0, 0, 20, "red", 0.95, np.zeros((64, 64, 3), np.uint8)),
        ]
        # Both strongly prefer K (idx 0), with second choice A (idx 1)
        probs = np.full((2, len(PIECE_CLASSES)), 1e-4, dtype=np.float64)
        probs[0, 0] = 0.90
        probs[0, 1] = 0.08
        probs[1, 0] = 0.70
        probs[1, 1] = 0.25
        _, preds = decode_with_xiangqi_rules(dets, probs)
        self.assertEqual(preds.count("K"), 1)
        self.assertEqual(set(preds), {"K", "A"})

    def test_live_web_app_missing_cnn_does_not_silently_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref_dir = Path(tmp) / "refs"
            for code in PIECE_CLASSES:
                folder = ref_dir / (f"{'red' if code.isupper() else 'black'}_{code}")
                folder.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(folder / "tpl.png"), render_piece_disc(code, diameter=64))
            missing_ckpt = Path(tmp) / "does_not_exist.pt"
            state = LiveAssistantState(ref_dir=ref_dir, cnn_weights=missing_ckpt)
            self.assertFalse(state.cnn_available)
            res = state.analyze_frame(np.zeros((200, 200, 3), dtype=np.uint8), side="red", recognizer_key="cnn")
            self.assertFalse(res["ok"])
            self.assertEqual(res.get("error_code"), "cnn_unavailable")
            self.assertIsNone(res.get("recognizer"))


if __name__ == "__main__":
    unittest.main()
