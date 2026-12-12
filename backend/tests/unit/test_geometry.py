import unittest

import numpy as np

from app.vision.contracts import PoseFrame
from app.vision.geometry import angle_at, compute_joint_angles, extract_joint_positions
from tests.unit.test_contracts import valid_payload


class GeometryTests(unittest.TestCase):
    def test_angle_at_known_right_angle(self):
        self.assertAlmostEqual(
            angle_at(np.array([0.0, 1.0]), np.array([0.0, 0.0]), np.array([1.0, 0.0])),
            90.0,
        )

    def test_degenerate_points_return_none(self):
        self.assertIsNone(angle_at(np.array([0.0, 0.0]), np.array([0.0, 0.0]), np.array([1.0, 0.0])))

    def test_image_angle_corrects_for_aspect_ratio(self):
        payload = valid_payload()
        # left hip -> knee is vertical; knee -> ankle is horizontal in pixels.
        payload["landmarks"][23] = {"x": 0.5, "y": 0.3, "z": 0.0, "visibility": 1.0}
        payload["landmarks"][25] = {"x": 0.5, "y": 0.6, "z": 0.0, "visibility": 1.0}
        payload["landmarks"][27] = {"x": 0.66875, "y": 0.6, "z": 0.0, "visibility": 1.0}
        angles = compute_joint_angles(PoseFrame.model_validate(payload))
        self.assertAlmostEqual(angles["left_knee"].degrees, 90.0, places=5)
        self.assertEqual(angles["left_knee"].source, "image_2d")

    def test_world_geometry_is_preferred(self):
        payload = valid_payload()
        payload["world_landmarks"] = [
            {"x": 0.0, "y": 0.0, "z": 0.0, "visibility": 1.0} for _ in range(33)
        ]
        payload["world_landmarks"][23] = {"x": 0.0, "y": 1.0, "z": 0.0, "visibility": 1.0}
        payload["world_landmarks"][25] = {"x": 0.0, "y": 0.0, "z": 0.0, "visibility": 1.0}
        payload["world_landmarks"][27] = {"x": 1.0, "y": 0.0, "z": 0.0, "visibility": 1.0}
        angle = compute_joint_angles(PoseFrame.model_validate(payload))["left_knee"]
        self.assertAlmostEqual(angle.degrees, 90.0)
        self.assertEqual(angle.source, "world_3d")

    def test_trajectory_position_uses_world_coordinates_when_present(self):
        payload = valid_payload()
        payload["world_landmarks"] = [
            {"x": 0.0, "y": 0.0, "z": 0.0, "visibility": 1.0} for _ in range(33)
        ]
        payload["world_landmarks"][15] = {"x": 1.0, "y": 2.0, "z": 3.0, "visibility": 0.95}
        frame = PoseFrame.model_validate(payload)
        self.assertEqual(extract_joint_positions(frame, ("left_wrist",))["left_wrist"], (1.0, 2.0, 3.0))

    def test_trajectory_falls_back_to_one_consistent_image_space_when_world_confidence_drops(self):
        payload = valid_payload()
        payload["landmarks"][23] = {"x": 0.25, "y": 0.5, "z": 0.0, "visibility": 0.95}
        payload["landmarks"][24] = {"x": 0.75, "y": 0.5, "z": 0.0, "visibility": 0.95}
        payload["world_landmarks"] = [
            {"x": 10.0, "y": 20.0, "z": 30.0, "visibility": 0.95} for _ in range(33)
        ]
        payload["world_landmarks"][24]["visibility"] = 0.2
        frame = PoseFrame.model_validate(payload)
        positions = extract_joint_positions(frame, ("left_hip", "right_hip"))
        self.assertEqual(positions["left_hip"], (0.25 * 1280 / 720, 0.5))
        self.assertEqual(positions["right_hip"], (0.75 * 1280 / 720, 0.5))

    def test_trajectory_position_uses_aspect_corrected_image_and_preserves_missing_points(self):
        payload = valid_payload()
        payload["landmarks"][15] = {"x": 0.25, "y": 0.5, "z": 0.0, "visibility": 0.95}
        payload["landmarks"][16] = None
        frame = PoseFrame.model_validate(payload)
        positions = extract_joint_positions(frame, ("left_wrist", "right_wrist"))
        self.assertAlmostEqual(positions["left_wrist"][0], 0.25 * 1280 / 720)
        self.assertEqual(positions["left_wrist"][1], 0.5)
        self.assertIsNone(positions["right_wrist"])

    def test_low_visibility_makes_angle_unavailable(self):
        payload = valid_payload()
        payload["landmarks"][27]["visibility"] = 0.1
        angle = compute_joint_angles(PoseFrame.model_validate(payload))["left_knee"]
        self.assertIsNone(angle.degrees)

    def test_null_joint_makes_angle_unavailable(self):
        payload = valid_payload()
        payload["landmarks"][27] = None
        angle = compute_joint_angles(PoseFrame.model_validate(payload))["left_knee"]
        self.assertIsNone(angle.degrees)


if __name__ == "__main__":
    unittest.main()

