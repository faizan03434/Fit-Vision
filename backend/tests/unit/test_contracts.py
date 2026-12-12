import unittest

from pydantic import ValidationError

from app.vision.contracts import ImageInfo, ImageLandmark, PoseFrame, WorldLandmark


def valid_payload():
    return {
        "type": "pose_frame",
        "version": 1,
        "session_id": "test-session",
        "frame_id": 0,
        "captured_at_ms": 1000,
        "camera_view": "side",
        "image": {"width": 1280, "height": 720, "mirrored": True},
        "landmarks": [{"x": 0.5, "y": 0.5, "z": 0.0, "visibility": 1.0} for _ in range(33)],
    }


class PoseFrameContractTests(unittest.TestCase):
    def test_valid_33_landmark_frame(self):
        frame = PoseFrame.model_validate(valid_payload())
        self.assertEqual(len(frame.landmarks), 33)
        self.assertEqual(frame.session_id, "test-session")

    def test_rejects_wrong_landmark_count(self):
        payload = valid_payload()
        payload["landmarks"] = payload["landmarks"][:-1]
        with self.assertRaises(ValidationError):
            PoseFrame.model_validate(payload)

    def test_rejects_coordinates_outside_normalized_image(self):
        payload = valid_payload()
        payload["landmarks"][3]["x"] = 1.1
        with self.assertRaises(ValidationError):
            PoseFrame.model_validate(payload)

    def test_rejects_unknown_fields_and_protocol_version(self):
        payload = valid_payload()
        payload["unexpected"] = True
        with self.assertRaises(ValidationError):
            PoseFrame.model_validate(payload)
        payload = valid_payload()
        payload["version"] = 2
        with self.assertRaises(ValidationError):
            PoseFrame.model_validate(payload)

    def test_accepts_optional_world_landmarks(self):
        payload = valid_payload()
        payload["world_landmarks"] = [
            {"x": 0.0, "y": 0.0, "z": 0.0, "visibility": 1.0} for _ in range(33)
        ]
        frame = PoseFrame.model_validate(payload)
        self.assertEqual(len(frame.world_landmarks), 33)

    def test_accepts_explicit_missing_landmarks(self):
        payload = valid_payload()
        payload["landmarks"] = [None] * 33
        frame = PoseFrame.model_validate(payload)
        self.assertEqual(frame.landmarks, [None] * 33)


if __name__ == "__main__":
    unittest.main()

