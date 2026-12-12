import unittest

from app.exercises.angle_rep import AngleRepAnalyzer
from app.exercises.profiles import EXERCISE_PROFILES
from app.vision.geometry import AngleMeasurement


def bilateral(left_name, right_name, angle):
    return {
        left_name: AngleMeasurement(left_name, angle, "world_3d", 0.98),
        right_name: AngleMeasurement(right_name, angle, "world_3d", 0.98),
    }


def positions(profile, angle):
    point = (0.2 + angle / 360.0, 0.3 + angle / 360.0)
    return {
        profile.left_trajectory_landmark: point,
        profile.right_trajectory_landmark: point,
    }


class AngleRepAnalyzerTests(unittest.TestCase):
    def test_each_exercise_profile_counts_and_scores_a_measured_cycle(self):
        down = (150, 135, 120, 105, 92, 88, 94, 105, 118, 132, 150, 162)
        up = (105, 120, 140, 155, 170, 175, 168, 155, 140, 120, 105, 92)
        for exercise_id, profile in EXERCISE_PROFILES.items():
            with self.subTest(exercise=exercise_id):
                analyzer = AngleRepAnalyzer.for_exercise(exercise_id)
                base = 90.0 if profile.direction == "higher" else 165.0
                for frame in range(analyzer.calibration_frames):
                    update = analyzer.update(bilateral(profile.left_signal, profile.right_signal, base), frame * 0.1, positions(profile, base))
                self.assertEqual(update.phase, "ready")
                trace = up if profile.direction == "higher" else down
                result = None
                t = analyzer.calibration_frames * 0.1
                for value in trace:
                    current = analyzer.update(bilateral(profile.left_signal, profile.right_signal, float(value)), t, positions(profile, float(value)))
                    t += 0.1
                    if current.rep_result:
                        result = current.rep_result
                self.assertIsNotNone(result)
                self.assertTrue(result.completed)
                self.assertTrue(result.valid)
                self.assertTrue(result.scorable)
                self.assertGreaterEqual(result.score, 0)
                self.assertLessEqual(result.score, 100)
                self.assertEqual(result.exercise_id, exercise_id)
                self.assertEqual(len(result.criteria), 4)

    def test_missing_required_side_rejects_an_active_rep(self):
        analyzer = AngleRepAnalyzer.for_exercise("squat")
        for frame in range(analyzer.calibration_frames):
            analyzer.update(bilateral("left_knee", "right_knee", 165), frame * 0.1, positions(analyzer.profile, 165))
        analyzer.update(bilateral("left_knee", "right_knee", 120), 1.2, positions(analyzer.profile, 120))
        missing = {"left_knee": AngleMeasurement("left_knee", 120, "world_3d", 0.99)}
        result = analyzer.update(missing, 1.3, positions(analyzer.profile, 120))
        self.assertEqual(result.partial_reps, 1)
        self.assertIsNotNone(result.rep_result)
        self.assertIsNone(result.rep_result.score)

    def test_missing_required_spatial_path_rejects_active_rep(self):
        analyzer = AngleRepAnalyzer.for_exercise("squat")
        for frame in range(analyzer.calibration_frames):
            analyzer.update(bilateral("left_knee", "right_knee", 165), frame * 0.1, positions(analyzer.profile, 165))
        analyzer.update(bilateral("left_knee", "right_knee", 120), 1.2, positions(analyzer.profile, 120))
        update = analyzer.update(bilateral("left_knee", "right_knee", 115), 1.3, {"left_hip": None, "right_hip": (0.4, 0.5)})
        self.assertEqual(update.phase, "ready")
        self.assertEqual(update.partial_reps, 1)
        self.assertIsNone(update.rep_result.score)

    def test_unmoving_body_landmarks_complete_but_do_not_receive_a_fabricated_score(self):
        analyzer = AngleRepAnalyzer.for_exercise("squat")
        points = {"left_hip": (0.4, 0.4), "right_hip": (0.6, 0.4)}
        sequence = [165] * 12 + [150, 135, 120, 105, 92, 88, 94, 105, 118, 132, 150, 162]
        result = None
        for frame, value in enumerate(sequence):
            update = analyzer.update(
                bilateral("left_knee", "right_knee", value), frame * 0.1, points
            )
            if update.rep_result:
                result = update.rep_result
        self.assertIsNotNone(result)
        self.assertTrue(result.completed)
        self.assertTrue(result.valid)
        self.assertFalse(result.scorable)
        self.assertIsNone(result.score)


if __name__ == "__main__":
    unittest.main()

