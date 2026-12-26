import io
import json
import unittest
from dataclasses import dataclass
from types import SimpleNamespace

from export_clashvision import export_records


@dataclass
class FrameState:
    frame_idx: int


class ExportTests(unittest.TestCase):
    def test_numeric_detector_coordinates_are_json_numbers(self):
        import numpy as np

        @dataclass
        class Detection:
            xyxy: tuple
            tile: tuple

        @dataclass
        class DetectionState(FrameState):
            units: list

        box = Detection((np.float32(1), np.float32(2), np.float32(3), np.float32(4)),
                        (np.float32(4.5), np.float32(18.5)))
        perceiver = SimpleNamespace(
            reset=lambda: None, step=lambda _: (DetectionState(0, [box]), [], 0.0),
            actions=SimpleNamespace(pending=[]),
        )
        output = io.StringIO()
        export_records([None], perceiver, output, match_id="example",
                       balance_version="test", fps=30, stride=1)
        frame = json.loads(output.getvalue().splitlines()[1])
        self.assertEqual(frame["state"]["units"], [
            {"xyxy": [1, 2, 3, 4], "tile": [4.5, 18.5]},
        ])

    def test_delayed_actions_reference_previous_frame_and_keep_unresolved_tail(self):
        located = SimpleNamespace(frame_idx=1, card="hog-rider", slot=0, tile=(4, 18))
        pending = SimpleNamespace(frame_idx=2, card="fireball", slot=1, tile=None)
        perceiver = SimpleNamespace(
            reset=lambda: None,
            step=lambda i: (FrameState(i), [located] if i == 2 else [], 0.0),
            actions=SimpleNamespace(pending=[(pending, set())]),
        )
        output = io.StringIO()
        counts = export_records(range(3), perceiver, output, match_id="example",
                                balance_version="test", fps=30, stride=2)
        records = [json.loads(line) for line in output.getvalue().splitlines()]
        frames = [record for record in records if record["kind"] == "frame"]
        actions = [record for record in records if record["kind"] == "action"]
        self.assertEqual([frame["video_frame"] for frame in frames], [0, 2, 4])
        self.assertAlmostEqual(frames[2]["video_seconds"], 4 / 30)
        self.assertEqual(actions[0]["previous_frame"], 0)
        self.assertEqual(actions[0]["detected_frame"], 1)
        self.assertEqual(actions[0]["resolved_frame"], 2)
        self.assertEqual(actions[0]["arena_xy"], [4.5, 13.5])
        self.assertIsNone(actions[1]["arena_xy"])
        self.assertIsNone(actions[1]["resolved_frame"])
        self.assertTrue(actions[1]["end_of_video"])
        self.assertEqual(counts, {"frames": 3, "located_actions": 1, "unresolved_actions": 1})


if __name__ == "__main__":
    unittest.main()
