"""Unit tests for the four-level evaluation metrics module (runs without real photos)."""

from __future__ import annotations

import unittest
from dataclasses import dataclass

from src.evaluation_metrics import aggregate_eval_records, evaluate_single_board
from src.xiangqi_constants import empty_board, fen_to_board


@dataclass
class _DummyDet:
    row: int
    col: int
    color_hint: str


class EvaluationMetricsTests(unittest.TestCase):
    def test_empty_board_no_division_by_zero(self):
        gt = empty_board()
        pred = empty_board()
        rec, rows = evaluate_single_board(gt, pred, [], board_detected=True, filename="empty.jpg", split="Easy")
        self.assertTrue(rec.exact_board)
        self.assertEqual((rec.tp, rec.fp, rec.fn, rec.count_abs_err), (0, 0, 0, 0))
        self.assertEqual(rows, [])
        agg = aggregate_eval_records([rec])
        self.assertEqual(agg["precision"], 0.0)
        self.assertEqual(agg["recall"], 0.0)
        self.assertEqual(agg["f1"], 0.0)
        self.assertEqual(agg["e2e_f1"], 0.0)
        self.assertEqual(agg["exact_board_rate"], 1.0)

    def test_no_detections_all_fn(self):
        gt = fen_to_board("4k4/9/9/9/9/9/9/9/9/4K4")
        pred = empty_board()
        rec, rows = evaluate_single_board(gt, pred, [], board_detected=True, filename="miss.jpg", split="Hard")
        self.assertFalse(rec.exact_board)
        self.assertEqual((rec.gt_count, rec.pred_count, rec.tp, rec.fp, rec.fn), (2, 0, 0, 0, 2))
        self.assertEqual(len(rows), 2)
        agg = aggregate_eval_records([rec])
        self.assertEqual(agg["recall"], 0.0)
        self.assertEqual(agg["precision"], 0.0)
        self.assertEqual(agg["count_mae"], 2.0)

    def test_false_positive_only(self):
        gt = empty_board()
        pred = empty_board()
        pred[0][0] = "r"
        dets = [_DummyDet(0, 0, "black")]
        rec, _ = evaluate_single_board(gt, pred, dets, board_detected=True)
        self.assertEqual((rec.tp, rec.fp, rec.fn), (0, 1, 0))
        agg = aggregate_eval_records([rec])
        self.assertEqual(agg["precision"], 0.0)
        self.assertEqual(agg["e2e_precision"], 0.0)

    def test_correct_count_wrong_positions_separates_mae_and_f1(self):
        gt = empty_board()
        gt[0][5] = "a"
        gt[0][6] = "b"
        pred = empty_board()
        pred[0][6] = "a"
        pred[0][7] = "b"
        dets = [_DummyDet(0, 6, "black"), _DummyDet(0, 7, "black")]
        rec, _ = evaluate_single_board(gt, pred, dets, board_detected=True)
        self.assertEqual(rec.count_abs_err, 0)
        self.assertEqual((rec.tp, rec.fp, rec.fn), (1, 1, 1))
        self.assertEqual(rec.cls_correct, 0)  # (0,6) gt='b' vs pred='a'
        agg = aggregate_eval_records([rec])
        self.assertEqual(agg["count_mae"], 0.0)
        self.assertAlmostEqual(agg["f1"], 0.5)
        self.assertEqual(agg["matched_acc"], 0.0)
        self.assertEqual(agg["e2e_f1"], 0.0)

    def test_correct_position_wrong_class_e2e_metrics(self):
        gt = empty_board()
        gt[9][4] = "K"
        gt[0][4] = "k"
        pred = empty_board()
        pred[9][4] = "K"
        pred[0][4] = "a"  # wrong class at correct intersection
        dets = [_DummyDet(9, 4, "red"), _DummyDet(0, 4, "black")]
        rec, _ = evaluate_single_board(gt, pred, dets, board_detected=True)
        agg = aggregate_eval_records([rec])
        self.assertEqual(agg["f1"], 1.0)
        self.assertEqual(agg["color_acc"], 1.0)
        self.assertEqual(agg["matched_acc"], 0.5)
        self.assertEqual(agg["e2e_precision"], 0.5)
        self.assertEqual(agg["e2e_recall"], 0.5)
        self.assertEqual(agg["e2e_f1"], 0.5)
        self.assertEqual(agg["exact_board_rate"], 0.0)

    def test_failed_board_detection_counts_against_level1_and_level4(self):
        gt1 = fen_to_board("4k4/9/9/9/9/9/9/9/9/4K4")
        pred1 = fen_to_board("4k4/9/9/9/9/9/9/9/9/4K4")
        dets1 = [_DummyDet(0, 4, "black"), _DummyDet(9, 4, "red")]
        rec1, _ = evaluate_single_board(gt1, pred1, dets1, board_detected=True)
        rec2, rows2 = evaluate_single_board(gt1, None, None, board_detected=False)
        self.assertEqual(len(rows2), 2)
        agg = aggregate_eval_records([rec1, rec2])
        self.assertEqual(agg["board_detection_rate"], 0.5)
        self.assertEqual((agg["gt_total"], agg["pred_total"], agg["tp"], agg["fn"]), (4, 2, 2, 2))
        self.assertAlmostEqual(agg["e2e_precision"], 1.0)
        self.assertAlmostEqual(agg["e2e_recall"], 0.5)
        self.assertAlmostEqual(agg["e2e_f1"], 2.0 / 3.0)
        self.assertEqual(agg["exact_board_rate"], 0.5)


if __name__ == "__main__":
    unittest.main()
