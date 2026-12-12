import unittest

from app.exercises.squat import SquatAnalyzer, SquatConfig, SquatPhase
from app.vision.geometry import AngleMeasurement


def pose(knee: float, visibility: float = 0.99):
    values = {
        "left_knee": knee,
        "right_knee": knee,
        "left_hip": 150.0,
        "right_hip": 150.0,
        "left_shoulder": 155.0,
        "right_shoulder": 155.0,
    }
    return {
        name: AngleMeasurement(name, value, "world_3d", visibility)
        for name, value in values.items()
    }


def calibrated_analyzer():
    analyzer = SquatAnalyzer()
    for frame_id in range(analyzer.config.calibration_frames):
        update = analyzer.update(pose(165.0), frame_id * 0.1)
    return analyzer, update


class SquatAnalyzerTests(unittest.TestCase):
    def test_calibrates_from_standing_frames(self):
        analyzer, update = calibrated_analyzer()
        self.assertEqual(update.phase, SquatPhase.READY)
        self.assertAlmostEqual(update.baseline_knee_angle_deg, 165.0)

    def test_completed_rep_uses_whole_trace_and_returns_breakdown(self):
        analyzer, _ = calibrated_analyzer()
        measurements = []
        time_s = 1.2
        for knee in (150, 135, 120, 105, 92, 88, 94, 105, 118, 132, 150, 162):
            measurements.append(analyzer.update(pose(float(knee)), time_s))
            time_s += 0.1
        result = next(item.rep_result for item in measurements if item.rep_result is not None)
        self.assertTrue(result.completed)
        self.assertTrue(result.valid)
        self.assertTrue(result.scorable)
        self.assertGreaterEqual(result.score, 0)
        self.assertLessEqual(result.score, 100)
        self.assertEqual({criterion.name for criterion in result.criteria}, {
            "depth", "knee_symmetry", "trajectory_control", "tempo"
        })
        self.assertEqual(analyzer.phase, SquatPhase.READY)
        self.assertEqual(analyzer._completed, 1)

    def test_asymmetry_changes_score_component(self):
        analyzer, _ = calibrated_analyzer()
        time_s = 1.2
        result = None
        for knee in (150, 135, 120, 105, 92, 88, 94, 105, 118, 132, 150, 162):
            result_update = analyzer.update(pose(float(knee)), time_s)
            time_s += 0.1
            if result_update.rep_result:
                result = result_update.rep_result

        # A separately scored trace should penalize actual left/right disagreement.
        analyzer2, _ = calibrated_analyzer()
        result2 = None
        time_s = 1.2
        for knee in (150, 135, 120, 105, 92, 88, 94, 105, 118, 132, 150, 162):
            frame = pose(float(knee))
            frame["right_knee"] = AngleMeasurement("right_knee", float(knee + 25), "world_3d", 0.99)
            frame["left_knee"] = AngleMeasurement("left_knee", float(knee), "world_3d", 0.99)
            result_update = analyzer2.update(frame, time_s)
            time_s += 0.1
            if result_update.rep_result:
                result2 = result_update.rep_result
        self.assertIsNotNone(result)
        self.assertIsNotNone(result2)
        good_symmetry = next(c.score for c in result.criteria if c.name == "knee_symmetry")
        bad_symmetry = next(c.score for c in result2.criteria if c.name == "knee_symmetry")
        self.assertLess(bad_symmetry, good_symmetry)

    def test_shallower_measured_range_lowers_depth_component(self):
        def run_rep(sequence):
            analyzer, _ = calibrated_analyzer()
            result = None
            time_s = 1.2
            for knee in sequence:
                update = analyzer.update(pose(float(knee)), time_s)
                time_s += 0.1
                if update.rep_result:
                    result = update.rep_result
            return result

        deep = run_rep((150, 135, 120, 105, 92, 88, 94, 105, 118, 132, 150, 162))
        shallower = run_rep((150, 140, 130, 120, 115, 120, 130, 140, 150, 162))
        self.assertTrue(deep.scorable)
        self.assertTrue(shallower.scorable)
        deep_depth = next(c.score for c in deep.criteria if c.name == "depth")
        shallow_depth = next(c.score for c in shallower.criteria if c.name == "depth")
        self.assertLess(shallow_depth, deep_depth)

    def test_lost_tracking_during_rep_rejects_partial_and_recovers(self):
        analyzer, _ = calibrated_analyzer()
        analyzer.update(pose(120.0), 1.2)
        lost = analyzer.update(pose(120.0, visibility=0.1), 1.3)
        self.assertEqual(lost.partial_reps, 1)
        self.assertEqual(lost.phase, SquatPhase.READY)
        self.assertIsNotNone(lost.rep_result)
        self.assertFalse(lost.rep_result.completed)
        self.assertIsNone(lost.rep_result.score)
        recovered = analyzer.update(pose(165.0), 1.4)
        self.assertEqual(recovered.phase, SquatPhase.READY)

    def test_rep_that_never_returns_to_standing_times_out_as_partial(self):
        analyzer = SquatAnalyzer(config=SquatConfig(maximum_rep_seconds=1.0))
        for frame_id in range(analyzer.config.calibration_frames):
            analyzer.update(pose(165.0), frame_id * 0.1)
        result = None
        timestamp = 1.2
        for knee in (125.0, 115.0, 110.0, 108.0, 107.0, 106.0, 105.0, 104.0):
            update = analyzer.update(pose(knee), timestamp)
            timestamp += 0.2
            if update.rep_result:
                result = update.rep_result
                break
        self.assertIsNotNone(result)
        self.assertFalse(result.completed)
        self.assertEqual(analyzer.partial_reps, 1)
        self.assertEqual(analyzer.phase, SquatPhase.READY)

    def test_rejects_non_increasing_timestamps(self):
        analyzer, _ = calibrated_analyzer()
        with self.assertRaises(ValueError):
            analyzer.update(pose(165.0), 1.1)

    def test_score_is_deterministic_and_bounded(self):
        scores = []
        for _ in range(2):
            analyzer, _ = calibrated_analyzer()
            time_s = 1.2
            result = None
            for knee in (150, 135, 120, 105, 92, 88, 94, 105, 118, 132, 150, 162):
                update = analyzer.update(pose(float(knee)), time_s)
                time_s += 0.1
                if update.rep_result:
                    result = update.rep_result
            scores.append(result.score)
        self.assertEqual(scores[0], scores[1])
        self.assertGreaterEqual(scores[0], 0)
        self.assertLessEqual(scores[0], 100)


if __name__ == "__main__":
    unittest.main()

