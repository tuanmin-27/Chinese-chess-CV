"""Regression tests locking the verified 14-board real benchmark numbers.

Automatically skips when the private 14-board test images in data/raw/test_boards/
are absent. Checkpoint hashes are always checked.
"""

from __future__ import annotations

import csv
import hashlib
import unittest

import cv2
import numpy as np

from src.board_rectifier import BoardGeometry, auto_orient_warped_board, detect_board_corners_auto, warp_board
from src.config import (
    REAL_BOARD_CFG,
    REAL_CNN_NOROT_CKPT,
    REAL_CNN_ROT360_CKPT,
    REAL_GT_CSV,
    REAL_REF_DIR,
    REAL_TEST_DIR,
)
from src.evaluation_metrics import aggregate_eval_records, evaluate_single_board
from src.piece_detector import detect_pieces_lab_peaks
from src.piece_recognizers import CNNPieceRecognizer, SIFTPieceRecognizer, load_piece_templates
from src.rule_postprocessor import decode_greedy, decode_with_xiangqi_rules
from src.xiangqi_constants import PIECE_CLASSES, fen_to_board


def _has_real_test_dataset() -> bool:
    if not REAL_GT_CSV.is_file() or not REAL_TEST_DIR.is_dir():
        return False
    with open(REAL_GT_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return len(rows) == 14 and all((REAL_TEST_DIR / r["filename"].strip()).is_file() for r in rows)


class RealBaselineRegressionTests(unittest.TestCase):
    def test_official_checkpoint_hashes(self):
        for path, expected in (
            (REAL_CNN_ROT360_CKPT, "b962aab2493cf489bd0e007aaa20f92450b48784aebbcafbea6e24248a93d810"),
            (REAL_CNN_NOROT_CKPT, "1deeceaa832779bb1fd580a86c3e020fb67e0ec46cefdbb6e8d3deb8eaab810a"),
        ):
            with self.subTest(checkpoint=path.name):
                self.assertTrue(path.is_file())
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected)

    def test_committed_templates_count_and_classes(self):
        templates = load_piece_templates(REAL_REF_DIR)
        self.assertEqual(len(templates), 14)
        self.assertEqual(set(templates.keys()), set(PIECE_CLASSES))
        self.assertEqual(sum(len(v) for v in templates.values()), 63)

    @unittest.skipUnless(_has_real_test_dataset(), "Private 14-board real test photos not present.")
    def test_real_14_board_baseline_metrics(self):
        geom = BoardGeometry(cell_size=REAL_BOARD_CFG.cell_size, margin=REAL_BOARD_CFG.margin)
        templates = load_piece_templates(REAL_REF_DIR)
        sift = SIFTPieceRecognizer(templates)

        loaded_boards = []
        with open(REAL_GT_CSV, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                fname = r["filename"].strip()
                split = r["split"].strip()
                gt_board = fen_to_board(r["fen"].strip())
                raw = cv2.imread(str(REAL_TEST_DIR / fname))
                quad, _ = detect_board_corners_auto(raw)
                self.assertIsNotNone(quad, f"Board detection failed on {fname}")
                warped, H, H_inv = warp_board(
                    raw,
                    quad,
                    geom=geom,
                    board_padding_ratio=REAL_BOARD_CFG.padding_x,
                    board_padding_y=REAL_BOARD_CFG.padding_y,
                    auto_portrait=REAL_BOARD_CFG.auto_portrait,
                )
                warped, H, H_inv, dets, _ = auto_orient_warped_board(
                    warped, H, H_inv, geom, lambda img: detect_pieces_lab_peaks(img, geom=geom)
                )
                loaded_boards.append((fname, split, gt_board, dets))

        self.assertEqual(len(loaded_boards), 14)

        # SIFT + Greedy and SIFT + Rules must preserve exact verified baseline
        sift_records = []
        for fname, split, gt_board, dets in loaded_boards:
            probs = np.vstack([sift.predict_proba(d.crop_bgr, color_hint=d.color_hint) for d in dets])
            pred_board, _ = decode_greedy(dets, probs)
            rec, _ = evaluate_single_board(gt_board, pred_board, dets, board_detected=True, filename=fname, split=split)
            sift_records.append(rec)
        agg_sift = aggregate_eval_records(sift_records)
        self.assertEqual(agg_sift["gt_total"], 345)
        self.assertEqual(agg_sift["pred_total"], 340)
        self.assertEqual((agg_sift["tp"], agg_sift["fp"], agg_sift["fn"]), (329, 11, 16))
        self.assertEqual(agg_sift["cls_correct"], 326)
        self.assertEqual(agg_sift["exact_boards"], 10)

        # Locked CNN checkpoints
        if REAL_CNN_ROT360_CKPT.is_file():
            cnn_rot = CNNPieceRecognizer.load(REAL_CNN_ROT360_CKPT)
            raw_recs, full_recs = [], []
            for fname, split, gt_board, dets in loaded_boards:
                probs = np.vstack([cnn_rot.predict_proba(d.crop_bgr, color_hint=d.color_hint) for d in dets])
                pb_raw, _ = decode_greedy(dets, probs)
                pb_full, _ = decode_with_xiangqi_rules(dets, probs)
                raw_recs.append(evaluate_single_board(gt_board, pb_raw, dets, filename=fname, split=split)[0])
                full_recs.append(evaluate_single_board(gt_board, pb_full, dets, filename=fname, split=split)[0])
            self.assertEqual(aggregate_eval_records(raw_recs)["cls_correct"], 303)
            self.assertEqual(aggregate_eval_records(raw_recs)["exact_boards"], 1)
            self.assertEqual(aggregate_eval_records(full_recs)["cls_correct"], 320)
            self.assertEqual(aggregate_eval_records(full_recs)["exact_boards"], 6)

        if REAL_CNN_NOROT_CKPT.is_file():
            cnn_no = CNNPieceRecognizer.load(REAL_CNN_NOROT_CKPT)
            no_recs = []
            for fname, split, gt_board, dets in loaded_boards:
                probs = np.vstack([cnn_no.predict_proba(d.crop_bgr, color_hint=d.color_hint) for d in dets])
                pb_no, _ = decode_greedy(dets, probs)
                no_recs.append(evaluate_single_board(gt_board, pb_no, dets, filename=fname, split=split)[0])
            self.assertEqual(aggregate_eval_records(no_recs)["cls_correct"], 233)
            self.assertEqual(aggregate_eval_records(no_recs)["exact_boards"], 1)


if __name__ == "__main__":
    unittest.main()
