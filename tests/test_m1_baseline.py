import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from scripts import eval_real_benchmark as benchmark
from src import pipeline


class BaselineTests(unittest.TestCase):
    def test_train_control_once(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            benchmark, "CNNPieceRecognizer"
        ) as cnn, patch.object(benchmark, "augment_piece_samples", return_value=([], [])):
            root = Path(tmp)
            rot = root / "xiangqi_cnn_real_rot360.pt"
            control = root / "xiangqi_cnn_real_norot.pt"
            rot.write_bytes(b"baseline")
            cnn.return_value.save.side_effect = lambda p: p.write_bytes(b"control")
            benchmark.load_benchmark_cnns(root, {}, 180, 20)
            benchmark.load_benchmark_cnns(root, {}, 180, 20)
            cnn.return_value.fit.assert_called_once()
            cnn.return_value.save.assert_called_once_with(control)
            self.assertEqual(rot.read_bytes(), b"baseline")
            self.assertEqual([c.args[0] for c in cnn.load.call_args_list], [rot, rot, control])

    def test_padding_depends_on_actual_corner_source(self):
        image = np.zeros((900, 800, 3), dtype=np.uint8)
        corners = np.float32([[60, 60], [740, 60], [740, 840], [60, 840]])
        for auto, expected in [(None, (0.0, 0.0)), (corners, (0.54, 0.40))]:
            with self.subTest(expected=expected), patch.object(
                pipeline, "detect_board_corners_auto", return_value=(auto, "lab_board_hull")
            ), patch.object(
                pipeline, "select_corners_interactive", return_value=corners
            ) as click, patch.object(
                pipeline, "warp_board", wraps=pipeline.warp_board
            ) as warp, patch.object(pipeline, "detect_pieces_lab_peaks", return_value=[]):
                pipeline.run_board_pipeline(image, Mock(), interactive_fallback=True)
                self.assertEqual(click.call_count, int(auto is None))
                args = warp.call_args.kwargs
                self.assertEqual((args["board_padding_ratio"], args["board_padding_y"]), expected)
