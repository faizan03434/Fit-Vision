import unittest
from math import cos, pi, sin

from fastapi.testclient import TestClient

from app.exercises.profiles import EXERCISE_PROFILES
from app.main import app


def frame_payload(session_id: str, frame_id: int, timestamp_ms: int, knee_angle: float = 165.0):
    landmarks = [{"x": 0.5, "y": 0.5, "z": 0.0, "visibility": 0.99} for _ in range(33)]
    for hip_index, knee_index, ankle_index, center_x, side in (
        (23, 25, 27, 0.40, 1.0),
        (24, 26, 28, 0.60, -1.0),
    ):
        knee_x, knee_y = center_x, 0.55
        landmarks[hip_index] = {"x": center_x, "y": 0.30, "z": 0.0, "visibility": 0.99}
        landmarks[knee_index] = {"x": knee_x, "y": knee_y, "z": 0.0, "visibility": 0.99}
        alpha = (180.0 - knee_angle) * pi / 180.0
        pixel_length_norm = 0.25
        dx_norm = pixel_length_norm * sin(alpha) * 720 / 1280
        dy_norm = pixel_length_norm * cos(alpha)
        landmarks[ankle_index] = {
            "x": knee_x + side * dx_norm,
            "y": knee_y + dy_norm,
            "z": 0.0,
            "visibility": 0.99,
        }
    delta = (165.0 - knee_angle) * 0.001
    for index in (23, 24, 25, 26, 27, 28):
        landmarks[index]["y"] += delta
    return {
        "type": "pose_frame",
        "version": 1,
        "session_id": session_id,
        "frame_id": frame_id,
        "captured_at_ms": timestamp_ms,
        "camera_view": "side",
        "image": {"width": 1280, "height": 720, "mirrored": False},
        "landmarks": landmarks,
    }


def exercise_frame_payload(session_id: str, frame_id: int, timestamp_ms: int, exercise_id: str, angle: float):
    profile = EXERCISE_PROFILES[exercise_id]
    payload = frame_payload(session_id, frame_id, timestamp_ms, knee_angle=angle)
    payload["camera_view"] = profile.camera_views[0]
    landmarks = payload["landmarks"]
    alpha = (180.0 - angle) * pi / 180.0

    def translate(indices, delta):
        for index in indices:
            landmarks[index]["y"] += delta

    if profile.left_signal.endswith("knee"):
        # frame_payload already provides bilateral hip-knee-ankle geometry.
        delta = (165.0 - angle) * 0.001
        translate((23, 25, 27, 24, 26, 28), delta)
        return payload

    for side, shoulder_i, elbow_i, wrist_i, hip_i, knee_i, sign in (
        ("left", 11, 13, 15, 23, 25, 1.0),
        ("right", 12, 14, 16, 24, 26, -1.0),
    ):
        center = 0.40 if side == "left" else 0.60
        if profile.left_signal.endswith("elbow"):
            length = 0.18
            landmarks[shoulder_i] = {"x": center, "y": 0.30, "z": 0.0, "visibility": 0.99}
            landmarks[hip_i] = {"x": center, "y": 0.55, "z": 0.0, "visibility": 0.99}
            landmarks[elbow_i] = {"x": center, "y": 0.48, "z": 0.0, "visibility": 0.99}
            landmarks[wrist_i] = {
                "x": center + sign * length * sin(alpha) * 720 / 1280,
                "y": 0.48 + length * cos(alpha),
                "z": 0.0,
                "visibility": 0.99,
            }
        elif profile.left_signal.endswith("hip"):
            length = 0.25
            landmarks[shoulder_i] = {"x": center, "y": 0.30, "z": 0.0, "visibility": 0.99}
            landmarks[hip_i] = {"x": center, "y": 0.55, "z": 0.0, "visibility": 0.99}
            landmarks[knee_i] = {
                "x": center + sign * length * sin(alpha) * 720 / 1280,
                "y": 0.55 + length * cos(alpha),
                "z": 0.0,
                "visibility": 0.99,
            }
    delta = ((angle - 90.0) if profile.direction == "higher" else (165.0 - angle)) * 0.001
    if profile.left_signal.endswith("hip"):
        translate((15, 16), delta)
    else:
        translate((11, 13, 15, 12, 14, 16), delta)
    if exercise_id in ("pushup", "shoulder_press"):
        for shoulder_i, hip_i, ankle_i, center in ((11, 23, 27, 0.40), (12, 24, 28, 0.60)):
            landmarks[shoulder_i] = {"x": center, "y": 0.30 + delta, "z": 0.0, "visibility": 0.99}
            landmarks[hip_i] = {"x": center, "y": 0.55, "z": 0.0, "visibility": 0.99}
            landmarks[ankle_i] = {"x": center, "y": 0.80, "z": 0.0, "visibility": 0.99}
    return payload


class ApiIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.client.__enter__()
        response = self.client.post("/api/sessions", json={"exercise_id": "squat"})
        self.assertEqual(response.status_code, 201)
        self.session_id = response.json()["session_id"]

    def tearDown(self):
        self.client.post(f"/api/sessions/{self.session_id}/finish")
        self.client.__exit__(None, None, None)

    def test_health_and_exercise_catalog_are_explicit_about_scope(self):
        health = self.client.get("/api/health").json()
        self.assertEqual(len(health["enabled_exercises"]), 6)
        self.assertEqual(health["persistence"], "sqlite")
        exercises = self.client.get("/api/exercises").json()["exercises"]
        exercise = exercises[0]
        self.assertFalse(exercise["equipment_trajectory"])
        self.assertEqual(exercise["status"], "experimental")
        pushup = next(item for item in exercises if item["id"] == "pushup")
        self.assertIn("body_alignment", pushup["capabilities"])
        self.assertEqual(pushup["alignment_angles"], ["left_body_line", "right_body_line"])
        shoulder_press = next(item for item in exercises if item["id"] == "shoulder_press")
        self.assertIn("body_alignment", shoulder_press["capabilities"])
        bicep_curl = next(item for item in exercises if item["id"] == "bicep_curl")
        self.assertIn("side", bicep_curl["camera_views"])
        self.assertIn("joint_stability", bicep_curl["capabilities"])

    def test_rejects_exercise_not_yet_implemented(self):
        response = self.client.post("/api/sessions", json={"exercise_id": "yoga"})
        self.assertEqual(response.status_code, 422)

    def test_each_profile_can_create_a_session(self):
        for exercise_id in ("squat", "bicep_curl", "pushup", "bench_press", "shoulder_press", "deadlift"):
            response = self.client.post("/api/sessions", json={"exercise_id": exercise_id})
            self.assertEqual(response.status_code, 201)
            created = response.json()
            self.assertEqual(created["exercise_id"], exercise_id)
            self.client.post(f"/api/sessions/{created['session_id']}/finish")

    def test_websocket_rejects_stale_frames_and_emits_live_measurements(self):
        with self.client.websocket_connect(f"/api/ws/pose/{self.session_id}") as socket:
            first = frame_payload(self.session_id, 0, 1000)
            socket.send_json(first)
            response = socket.receive_json()
            self.assertEqual(response["type"], "pose_result")
            self.assertEqual(response["frame_id"], 0)
            self.assertIsNone(response["exercise"]["confidence"])
            self.assertIn("left_knee", response["measurements"]["angles_deg"])

            socket.send_json(first)
            error = socket.receive_json()
            self.assertEqual(error["code"], "stale_frame")

            socket.send_json(frame_payload(self.session_id, 1, 900))
            error = socket.receive_json()
            self.assertEqual(error["code"], "stale_timestamp")

    def test_side_view_still_emits_live_angle_when_far_side_is_occluded(self):
        with self.client.websocket_connect(f"/api/ws/pose/{self.session_id}") as socket:
            payload = frame_payload(self.session_id, 0, 1000)
            for index in (24, 26, 28):
                payload["landmarks"][index] = None
            socket.send_json(payload)
            response = socket.receive_json()
        self.assertEqual(response["type"], "pose_result")
        self.assertIsNotNone(response["measurements"]["angles_deg"]["left_knee"]["value"])
        self.assertIsNotNone(response["measurements"]["primary_signal"]["value"])

    def test_pushup_live_feedback_reports_a_non_straight_body_line(self):
        created = self.client.post("/api/sessions", json={"exercise_id": "pushup"}).json()
        session_id = created["session_id"]
        with self.client.websocket_connect(f"/api/ws/pose/{session_id}") as socket:
            payload = exercise_frame_payload(session_id, 0, 1000, "pushup", 165)
            for ankle_i, center in ((27, 0.40), (28, 0.60)):
                payload["landmarks"][ankle_i]["x"] = center + 0.0904
                payload["landmarks"][ankle_i]["y"] = 0.7415
            socket.send_json(payload)
            response = socket.receive_json()
        self.assertLess(response["measurements"]["angles_deg"]["left_body_line"]["value"], 165)
        self.assertTrue(any("straight line" in message for message in response["feedback"]))
        self.client.post(f"/api/sessions/{session_id}/finish")

    def test_shoulder_press_reports_live_body_alignment_status(self):
        created = self.client.post("/api/sessions", json={"exercise_id": "shoulder_press"}).json()
        session_id = created["session_id"]
        with self.client.websocket_connect(f"/api/ws/pose/{session_id}") as socket:
            payload = exercise_frame_payload(session_id, 0, 1000, "shoulder_press", 90)
            socket.send_json(payload)
            response = socket.receive_json()
        self.assertEqual(response["measurements"]["form_check"]["status"], "correct")
        self.assertTrue(response["measurements"]["form_check"]["value_deg"] >= 165)
        self.client.post(f"/api/sessions/{session_id}/finish")

    def test_bicep_side_view_reports_elbow_position_adjustment(self):
        created = self.client.post("/api/sessions", json={"exercise_id": "bicep_curl"}).json()
        session_id = created["session_id"]
        with self.client.websocket_connect(f"/api/ws/pose/{session_id}") as socket:
            for frame_id in range(12):
                socket.send_json(exercise_frame_payload(session_id, frame_id, 1000 + frame_id * 100, "bicep_curl", 165))
                response = socket.receive_json()
            self.assertEqual(response["measurements"]["form_check"]["status"], "correct")
            payload = exercise_frame_payload(session_id, 12, 2200, "bicep_curl", 165)
            payload["landmarks"][13]["x"] += 0.10
            socket.send_json(payload)
            response = socket.receive_json()
        self.assertEqual(response["measurements"]["form_check"]["status"], "adjust")
        self.assertTrue(any("upper arm steady" in message for message in response["feedback"]))
        self.client.post(f"/api/sessions/{session_id}/finish")

    def test_session_rejects_a_camera_view_not_supported_by_its_profile(self):
        response = self.client.post("/api/sessions", json={"exercise_id": "squat"})
        session_id = response.json()["session_id"]
        with self.client.websocket_connect(f"/api/ws/pose/{session_id}") as socket:
            payload = frame_payload(session_id, 0, 1000)
            payload["camera_view"] = "front"
            socket.send_json(payload)
            error = socket.receive_json()
            self.assertEqual(error["code"], "unsupported_camera_view")
        self.client.post(f"/api/sessions/{session_id}/finish")

    def test_websocket_emits_a_trace_scored_completed_rep(self):
        with self.client.websocket_connect(f"/api/ws/pose/{self.session_id}") as socket:
            sequence = [165.0] * 12 + [150, 135, 120, 105, 92, 88, 94, 105, 118, 132, 150, 162]
            rep_events = []
            for frame_id, knee in enumerate(sequence):
                socket.send_json(frame_payload(self.session_id, frame_id, 1000 + frame_id * 100, knee))
                response = socket.receive_json()
                self.assertEqual(response["type"], "pose_result")
                if response["rep_event"]:
                    rep_events.append(response["rep_event"])

        self.assertEqual(len(rep_events), 1)
        event = rep_events[0]
        self.assertTrue(event["completed"])
        self.assertTrue(event["scorable"])
        self.assertGreaterEqual(event["score"], 0)
        self.assertLessEqual(event["score"], 100)
        self.assertEqual(len(event["criteria"]), 4)
        self.assertEqual(event["criteria"][2]["name"], "movement_path_control")
        saved = self.client.get(f"/api/sessions/{self.session_id}").json()
        self.assertEqual(saved["rep_events"][0]["score"], event["score"])

    def test_websocket_scores_full_cycles_for_all_six_profiles(self):
        low_sequence = [150, 135, 120, 105, 92, 88, 94, 105, 118, 132, 150, 162]
        high_sequence = [105, 120, 140, 155, 170, 175, 168, 155, 140, 120, 105, 92]
        for exercise_id, profile in EXERCISE_PROFILES.items():
            with self.subTest(exercise=exercise_id):
                created = self.client.post("/api/sessions", json={"exercise_id": exercise_id}).json()
                session_id = created["session_id"]
                baseline = 90 if profile.direction == "higher" else 165
                values = [baseline] * 12 + (high_sequence if profile.direction == "higher" else low_sequence)
                if exercise_id == "bicep_curl":
                    values = [baseline] * 12 + [150, 135, 120, 105, 90, 75, 60, 50, 50, 50, 60, 75, 90, 105, 120, 135, 150, 160, 165]
                events = []
                phases = []
                signals = []
                with self.client.websocket_connect(f"/api/ws/pose/{session_id}") as socket:
                    for frame_id, value in enumerate(values):
                        socket.send_json(exercise_frame_payload(session_id, frame_id, 1000 + frame_id * 100,
                                                                exercise_id, float(value)))
                        response = socket.receive_json()
                        self.assertEqual(response["type"], "pose_result")
                        phases.append(response["phase"])
                        signals.append(response["measurements"]["primary_signal"]["value"])
                        if response["rep_event"]:
                            events.append(response["rep_event"])
                self.assertEqual(len(events), 1, (phases, signals))
                self.assertTrue(events[0]["scorable"])
                self.assertIn("movement_path_control", [criterion["name"] for criterion in events[0]["criteria"]])
                self.assertGreaterEqual(events[0]["score"], 0)
                self.assertLessEqual(events[0]["score"], 100)
                self.client.post(f"/api/sessions/{session_id}/finish")

    def test_session_history_list_includes_created_session(self):
        response = self.client.get("/api/sessions")
        self.assertEqual(response.status_code, 200)
        self.assertIn(self.session_id, [row["session_id"] for row in response.json()["sessions"]])

    def test_no_pose_frame_does_not_reuse_the_last_observed_skeleton(self):
        with self.client.websocket_connect(f"/api/ws/pose/{self.session_id}") as socket:
            socket.send_json(frame_payload(self.session_id, 0, 1000))
            socket.receive_json()
            missing = frame_payload(self.session_id, 1, 1100)
            missing["landmarks"] = [None] * 33
            socket.send_json(missing)
            response = socket.receive_json()
            self.assertEqual(response["phase"], "tracking_lost")
            self.assertEqual(response["rep_count"], 0)
            self.assertIsNone(response["measurements"]["primary_signal"]["value"])


if __name__ == "__main__":
    unittest.main()

