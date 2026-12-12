import unittest

from app.exercises.angle_rep import AngleRepAnalyzer
from app.exercises.profiles import EXERCISE_PROFILES
from app.vision.geometry import AngleMeasurement


def bilateral(left_name, right_name, angle, alignment=180.0):
    measurements = {
        left_name: AngleMeasurement(left_name, angle, "world_3d", 0.98),
        right_name: AngleMeasurement(right_name, angle, "world_3d", 0.98),
    }
    if left_name.endswith("elbow") and alignment is not None:
        measurements["left_body_line"] = AngleMeasurement("left_body_line", alignment, "image_2d", 0.98)
        measurements["right_body_line"] = AngleMeasurement("right_body_line", alignment, "image_2d", 0.98)
        measurements["left_shoulder"] = AngleMeasurement("left_shoulder", alignment, "image_2d", 0.98)
        measurements["right_shoulder"] = AngleMeasurement("right_shoulder", alignment, "image_2d", 0.98)
    return measurements


def unilateral(signal_name, angle):
    return {signal_name: AngleMeasurement(signal_name, angle, "world_3d", 0.98)}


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
                if exercise_id == "bicep_curl":
                    trace = (150, 135, 118, 100, 82, 70, 62, 55, 62, 75, 95, 118, 140, 155, 165)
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
                self.assertEqual(len(result.criteria), 5 if profile.alignment_signals else 4)

    def test_one_visible_side_provides_live_metrics_and_a_rep_score(self):
        analyzer = AngleRepAnalyzer.for_exercise("squat")
        profile = analyzer.profile
        def left_positions(angle):
            return {profile.left_trajectory_landmark: positions(profile, angle)[profile.left_trajectory_landmark]}

        for frame in range(analyzer.calibration_frames):
            update = analyzer.update(unilateral(profile.left_signal, 165), frame * 0.1, left_positions(165))
        self.assertEqual(update.phase, "ready")
        self.assertEqual(update.primary_signal_deg, 165)

        sequence = [150, 135, 120, 105, 92, 88, 94, 105, 118, 132, 150, 162]
        result = None
        t = analyzer.calibration_frames * 0.1
        for value in sequence:
            positions_for_frame = {} if value in (105, 92, 88) else left_positions(value)
            update = analyzer.update(unilateral(profile.left_signal, value), t, positions_for_frame)
            t += 0.1
            if update.rep_result:
                result = update.rep_result
        self.assertIsNotNone(result)
        self.assertTrue(result.scorable)
        self.assertIsNotNone(result.score)
        self.assertNotIn("left_right_symmetry", [criterion.name for criterion in result.criteria])

    def test_missing_spatial_sample_does_not_abort_angle_based_rep_tracking(self):
        analyzer = AngleRepAnalyzer.for_exercise("squat")
        for frame in range(analyzer.calibration_frames):
            analyzer.update(bilateral("left_knee", "right_knee", 165), frame * 0.1, positions(analyzer.profile, 165))
        analyzer.update(bilateral("left_knee", "right_knee", 120), 1.2, positions(analyzer.profile, 120))
        update = analyzer.update(bilateral("left_knee", "right_knee", 115), 1.3, {"left_hip": None, "right_hip": None})
        self.assertEqual(update.phase, "eccentric")
        self.assertEqual(update.partial_reps, 0)
        self.assertEqual(update.primary_signal_deg, 115)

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

    def test_shallow_squat_dip_is_not_counted_as_a_completed_rep(self):
        analyzer = AngleRepAnalyzer.for_exercise("squat")
        profile = analyzer.profile
        for frame in range(analyzer.calibration_frames):
            analyzer.update(bilateral(profile.left_signal, profile.right_signal, 165), frame * 0.1, positions(profile, 165))
        sequence = [150, 130, 120, 110, 120, 130, 140, 150]
        result = None
        t = analyzer.calibration_frames * 0.1
        for value in sequence:
            update = analyzer.update(bilateral(profile.left_signal, profile.right_signal, value), t, positions(profile, value))
            t += 0.1
            if update.rep_result:
                result = update.rep_result
        self.assertIsNotNone(result)
        self.assertTrue(result.completed)
        self.assertFalse(result.valid)
        self.assertFalse(result.scorable)
        self.assertEqual(analyzer.completed_reps, 0)

    def test_pushup_score_includes_body_line_and_penalizes_sag_or_pike(self):
        def run(alignment):
            analyzer = AngleRepAnalyzer.for_exercise("pushup")
            profile = analyzer.profile
            for frame in range(analyzer.calibration_frames):
                analyzer.update(bilateral(profile.left_signal, profile.right_signal, 165), frame * 0.1, positions(profile, 165))
            sequence = [150, 135, 120, 105, 92, 88, 94, 105, 118, 132, 150, 162]
            result = None
            t = analyzer.calibration_frames * 0.1
            for value in sequence:
                update = analyzer.update(
                    bilateral(profile.left_signal, profile.right_signal, value, alignment),
                    t,
                    positions(profile, value),
                )
                t += 0.1
                if update.rep_result:
                    result = update.rep_result
            return result

        straight_rep = run(180.0)
        bent_rep = run(160.0)
        self.assertTrue(straight_rep.scorable)
        self.assertTrue(bent_rep.scorable)
        straight = next(item for item in straight_rep.criteria if item.name == "body_line_alignment")
        bent = next(item for item in bent_rep.criteria if item.name == "body_line_alignment")
        self.assertEqual(straight.score, 100)
        self.assertLess(bent.score, straight.score)

        bad_rep = run(145.0)
        self.assertFalse(bad_rep.completed)
        self.assertFalse(bad_rep.valid)

    def test_pushup_without_visible_body_line_is_not_counted(self):
        analyzer = AngleRepAnalyzer.for_exercise("pushup")
        profile = analyzer.profile
        for frame in range(analyzer.calibration_frames):
            analyzer.update(bilateral(profile.left_signal, profile.right_signal, 165, alignment=None), frame * 0.1, positions(profile, 165))
        sequence = [150, 135, 120, 105, 92, 88, 94, 105, 118, 132, 150, 162]
        result = None
        t = analyzer.calibration_frames * 0.1
        for value in sequence:
            update = analyzer.update(
                bilateral(profile.left_signal, profile.right_signal, value, alignment=None),
                t,
                positions(profile, value),
            )
            t += 0.1
            if update.rep_result:
                result = update.rep_result
        self.assertFalse(result.completed)
        self.assertFalse(result.valid)
        self.assertFalse(result.scorable)
        self.assertIn("alignment", result.reason)

    def test_squat_with_lower_calibrated_baseline_and_full_depth_counts(self):
        analyzer = AngleRepAnalyzer.for_exercise("squat")
        profile = analyzer.profile
        for frame in range(analyzer.calibration_frames):
            analyzer.update(bilateral(profile.left_signal, profile.right_signal, 150), frame * 0.1, positions(profile, 150))
        result = None
        t = analyzer.calibration_frames * 0.1
        for value in [140, 125, 110, 100, 95, 100, 110, 125, 140, 150]:
            update = analyzer.update(bilateral(profile.left_signal, profile.right_signal, value), t, positions(profile, value))
            t += 0.1
            if update.rep_result:
                result = update.rep_result
        self.assertIsNotNone(result)
        self.assertTrue(result.valid)
        self.assertEqual(analyzer.completed_reps, 1)

    def test_bicep_curl_requires_full_extension_and_full_curl_range(self):
        analyzer = AngleRepAnalyzer.for_exercise("bicep_curl")
        profile = analyzer.profile
        for frame in range(analyzer.calibration_frames):
            analyzer.update(bilateral(profile.left_signal, profile.right_signal, 165), frame * 0.1, positions(profile, 165))
        shallow = [140, 120, 100, 120, 140, 155, 165]
        partial = None
        t = analyzer.calibration_frames * 0.1
        for value in shallow:
            update = analyzer.update(bilateral(profile.left_signal, profile.right_signal, value), t, positions(profile, value))
            t += 0.1
            if update.rep_result:
                partial = update.rep_result
        self.assertIsNotNone(partial)
        self.assertFalse(partial.valid)
        self.assertEqual(analyzer.completed_reps, 0)

        full = [145, 125, 105, 85, 70, 60, 55, 62, 75, 95, 120, 145, 157, 165]
        complete = None
        for value in full:
            update = analyzer.update(bilateral(profile.left_signal, profile.right_signal, value), t, positions(profile, value))
            t += 0.1
            if update.rep_result:
                complete = update.rep_result
        self.assertIsNotNone(complete)
        self.assertTrue(complete.valid)
        self.assertTrue(complete.scorable)
        self.assertIn("elbow_position", [criterion.name for criterion in complete.criteria])

    def test_bicep_full_rep_accepts_camera_angle_variance_with_arm_extended(self):
        analyzer = AngleRepAnalyzer.for_exercise("bicep_curl")
        profile = analyzer.profile
        for frame in range(analyzer.calibration_frames):
            analyzer.update(
                bilateral(profile.left_signal, profile.right_signal, 150, alignment=175),
                frame * 0.1,
                positions(profile, 150),
            )
        result = None
        t = analyzer.calibration_frames * 0.1
        # A camera-measured 150-degree rest angle is still a fully extended arm.
        # The shoulder angle shifts slightly during the curl while the elbow stays controlled.
        for value in [135, 120, 105, 95, 90, 85, 90, 105, 120, 135, 150]:
            update = analyzer.update(
                bilateral(profile.left_signal, profile.right_signal, value, alignment=163),
                t,
                positions(profile, value),
            )
            t += 0.1
            if update.rep_result:
                result = update.rep_result
        self.assertIsNotNone(result)
        self.assertTrue(result.valid)
        self.assertTrue(result.scorable)
        self.assertEqual(analyzer.completed_reps, 1)

    def test_bicep_elbow_position_check_uses_calibrated_upper_arm_angle(self):
        analyzer = AngleRepAnalyzer.for_exercise("bicep_curl")
        profile = analyzer.profile
        for frame in range(analyzer.calibration_frames):
            analyzer.update(
                bilateral(profile.left_signal, profile.right_signal, 165, alignment=175),
                frame * 0.1,
                positions(profile, 165),
            )
        correct = analyzer.current_alignment_check(
            bilateral(profile.left_signal, profile.right_signal, 165, alignment=174)
        )
        adjust = analyzer.current_alignment_check(
            bilateral(profile.left_signal, profile.right_signal, 165, alignment=145)
        )
        self.assertEqual(correct["status"], "correct")
        self.assertEqual(adjust["status"], "adjust")


if __name__ == "__main__":
    unittest.main()

