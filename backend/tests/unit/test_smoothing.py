import unittest

from app.vision.contracts import PoseFrame
from app.vision.smoothing import LandmarkSmoother
from tests.unit.test_contracts import valid_payload


class LandmarkSmootherTests(unittest.TestCase):
    def test_ema_reduces_single_frame_jitter(self):
        smoother = LandmarkSmoother(alpha=0.5)
        first = valid_payload()
        first["landmarks"][11]["x"] = 0.4
        second = valid_payload()
        second["landmarks"][11]["x"] = 0.6
        smoother.update(PoseFrame.model_validate(first))
        output = smoother.update(PoseFrame.model_validate(second))
        self.assertAlmostEqual(output.landmarks[11].x, 0.5)

    def test_missing_joint_clears_its_previous_value(self):
        smoother = LandmarkSmoother()
        first = valid_payload()
        smoother.update(PoseFrame.model_validate(first))
        second = valid_payload()
        second["landmarks"][25] = None
        out_missing = smoother.update(PoseFrame.model_validate(second))
        self.assertIsNone(out_missing.landmarks[25])
        third = valid_payload()
        third["landmarks"][25]["x"] = 0.9
        out_visible = smoother.update(PoseFrame.model_validate(third))
        self.assertAlmostEqual(out_visible.landmarks[25].x, 0.9)


if __name__ == "__main__":
    unittest.main()

