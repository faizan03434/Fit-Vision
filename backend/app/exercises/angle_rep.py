"""Profile-driven bilateral angle cycle detection and trace-based rep scoring."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil, dist
from statistics import median

from app.exercises.profiles import ExerciseProfile, get_profile
from app.vision.geometry import AngleMeasurement


@dataclass(frozen=True)
class AngleRepCriterion:
    name: str
    measured: float
    unit: str
    score: float
    weight: float
    note: str


@dataclass(frozen=True)
class AngleRepResult:
    ordinal: int
    exercise_id: str
    signal_name: str
    completed: bool
    valid: bool
    scorable: bool
    score: int | None
    reason: str | None
    start_time_s: float
    end_time_s: float
    extreme_angle_deg: float | None
    range_of_motion_deg: float | None
    criteria: tuple[AngleRepCriterion, ...] = ()
    evidence_confidence: float = 0.0


@dataclass(frozen=True)
class AngleRepUpdate:
    phase: str
    completed_reps: int
    partial_reps: int
    baseline_angle_deg: float | None
    primary_signal_deg: float | None
    rep_result: AngleRepResult | None = None
    feedback: tuple[str, ...] = ()


@dataclass(frozen=True)
class _BilateralSample:
    time_s: float
    left: float | None
    right: float | None
    visibility: float
    left_point: tuple[float, ...] | None
    right_point: tuple[float, ...] | None
    left_alignment_deg: float | None
    right_alignment_deg: float | None

    @property
    def signal(self) -> float:
        observed = [value for value in (self.left, self.right) if value is not None]
        return sum(observed) / len(observed)


@dataclass
class AngleRepAnalyzer:
    profile: ExerciseProfile
    calibration_frames: int = 12
    minimum_visibility: float = 0.6
    minimum_rep_seconds: float = 0.5
    maximum_rep_seconds: float = 15.0
    maximum_tracking_gap_seconds: float = 0.75
    phase: str = "calibrating"
    _calibration: list[float] = field(default_factory=list)
    _alignment_calibration: dict[str, list[float]] = field(default_factory=dict)
    _alignment_baselines: dict[str, float] = field(default_factory=dict)
    _baseline: float | None = None
    _trace: list[_BilateralSample] = field(default_factory=list)
    _last_time: float | None = None
    _completed: int = 0
    _partial: int = 0

    @classmethod
    def for_exercise(cls, exercise_id: str) -> "AngleRepAnalyzer":
        profile = get_profile(exercise_id)
        if profile is None:
            raise ValueError(f"unsupported exercise: {exercise_id}")
        return cls(profile=profile)

    def update(
        self,
        angles: dict[str, AngleMeasurement],
        timestamp_s: float,
        positions: dict[str, tuple[float, ...] | None],
    ) -> AngleRepUpdate:
        if timestamp_s < 0 or (self._last_time is not None and timestamp_s <= self._last_time):
            raise ValueError("timestamps must increase strictly within a session")
        if self._last_time is not None and timestamp_s - self._last_time > self.maximum_tracking_gap_seconds:
            return self._lose_tracking(timestamp_s)
        self._last_time = timestamp_s

        sample = self._sample(angles, positions, timestamp_s)
        if sample is None:
            return self._lose_tracking(timestamp_s)
        if self.phase == "tracking_lost":
            self.phase = "ready" if self._baseline is not None else "calibrating"

        if self.phase == "calibrating":
            self._calibration.append(sample.signal)
            self._collect_alignment_calibration(angles)
            if len(self._calibration) >= self.calibration_frames:
                self._baseline = median(self._calibration)
                self._alignment_baselines = {
                    name: median(values)
                    for name, values in self._alignment_calibration.items()
                    if values
                }
                self.phase = "ready"
            return self._snapshot(sample.signal)

        assert self._baseline is not None
        if self.phase == "ready":
            # Adapt only farther into the calibrated rest/ready side. Adapting toward
            # a user's shallow bend drags the baseline along with the rep and makes
            # full repetitions start late or fall below the duration threshold.
            if self.profile.direction == "lower":
                if sample.signal > self._baseline:
                    self._baseline = self._baseline * 0.98 + sample.signal * 0.02
                excursion = self._baseline - sample.signal
            else:
                if sample.signal < self._baseline:
                    self._baseline = self._baseline * 0.98 + sample.signal * 0.02
                excursion = sample.signal - self._baseline
            if excursion >= self.profile.entry_excursion_deg:
                self._trace = [sample]
                self.phase = "eccentric"
            return self._snapshot(sample.signal)

        self._trace.append(sample)
        extreme = self._extreme([row.signal for row in self._trace])
        elapsed = timestamp_s - self._trace[0].time_s
        if elapsed > self.maximum_rep_seconds:
            result = self._partial_result(timestamp_s, extreme, "rep exceeded the maximum movement time")
            return self._snapshot(sample.signal, result, ("Reset and complete the full range at a controlled pace.",))

        if self.profile.direction == "lower":
            return_from_extreme = sample.signal - extreme
            tolerance = self.profile.return_tolerance_deg or self.profile.entry_excursion_deg * 0.45
            restored = sample.signal >= self._baseline - tolerance
        else:
            return_from_extreme = extreme - sample.signal
            tolerance = self.profile.return_tolerance_deg or self.profile.entry_excursion_deg * 0.45
            restored = sample.signal <= self._baseline + tolerance
        if self.phase == "eccentric" and return_from_extreme >= 8.0:
            self.phase = "concentric"

        if self.phase == "concentric" and return_from_extreme >= self.profile.return_excursion_deg and restored:
            result = self._finish_rep(timestamp_s, extreme)
            feedback = tuple(c.note for c in result.criteria if c.score < 65) if result.scorable else (result.reason or "Rep was not scorable.",)
            if not feedback and result.scorable:
                feedback = ("Good completed repetition.",)
            return self._snapshot(sample.signal, result, feedback)
        return self._snapshot(sample.signal)

    @property
    def completed_reps(self) -> int:
        return self._completed

    @property
    def partial_reps(self) -> int:
        return self._partial

    def current_alignment_check(self, angles: dict[str, AngleMeasurement]) -> dict | None:
        if not self.profile.alignment_signals:
            return None
        observed = {
            name: measurement.degrees
            for name in self.profile.alignment_signals
            if (measurement := angles.get(name)) is not None
            and measurement.degrees is not None
            and measurement.visibility >= 0.5
        }
        if self.profile.alignment_mode == "stable_angle":
            deviations = [
                abs(value - self._alignment_baselines[name])
                for name, value in observed.items()
                if name in self._alignment_baselines
            ]
            value = max(deviations) if deviations else None
            correct = value is not None and value <= self.profile.alignment_target_min_deg
        else:
            value = min(observed.values()) if observed else None
            correct = value is not None and value >= self.profile.alignment_target_min_deg
        return {
            "name": self.profile.alignment_label,
            "mode": self.profile.alignment_mode,
            "status": "unavailable" if value is None else "correct" if correct else "adjust",
            "value_deg": value,
            "target_deg": self.profile.alignment_target_min_deg,
        }

    def _collect_alignment_calibration(self, angles: dict[str, AngleMeasurement]) -> None:
        if not self.profile.alignment_signals:
            return
        for name in self.profile.alignment_signals:
            measurement = angles.get(name)
            if (
                measurement is not None
                and measurement.degrees is not None
                and measurement.visibility >= self.minimum_visibility
            ):
                self._alignment_calibration.setdefault(name, []).append(measurement.degrees)

    def _sample(
        self,
        angles: dict[str, AngleMeasurement],
        positions: dict[str, tuple[float, ...] | None],
        timestamp_s: float,
    ) -> _BilateralSample | None:
        left_point = positions.get(self.profile.left_trajectory_landmark)
        right_point = positions.get(self.profile.right_trajectory_landmark)
        left = angles.get(self.profile.left_signal)
        right = angles.get(self.profile.right_signal)
        left_valid = (
            left is not None and left.degrees is not None and left.visibility >= self.minimum_visibility
        )
        right_valid = (
            right is not None and right.degrees is not None and right.visibility >= self.minimum_visibility
        )
        if not left_valid and not right_valid:
            return None
        if left_point is not None and right_point is not None and len(left_point) != len(right_point):
            return None
        left_degrees = left.degrees if left_valid and left is not None else None
        right_degrees = right.degrees if right_valid and right is not None else None
        left_visibility = left.visibility if left_valid and left is not None else None
        right_visibility = right.visibility if right_valid and right is not None else None
        left_alignment = None
        right_alignment = None
        if self.profile.alignment_signals:
            left_alignment_measurement = angles.get(self.profile.alignment_signals[0])
            right_alignment_measurement = angles.get(self.profile.alignment_signals[1])
            if (
                left_alignment_measurement is not None
                and left_alignment_measurement.degrees is not None
                and left_alignment_measurement.visibility >= self.minimum_visibility
            ):
                left_alignment = left_alignment_measurement.degrees
            if (
                right_alignment_measurement is not None
                and right_alignment_measurement.degrees is not None
                and right_alignment_measurement.visibility >= self.minimum_visibility
            ):
                right_alignment = right_alignment_measurement.degrees
        return _BilateralSample(
            timestamp_s, left_degrees, right_degrees,
            max(value for value in (left_visibility, right_visibility) if value is not None),
            left_point if left_valid else None,
            right_point if right_valid else None,
            left_alignment,
            right_alignment,
        )

    def _extreme(self, values: list[float]) -> float:
        return min(values) if self.profile.direction == "lower" else max(values)

    def _lose_tracking(self, timestamp_s: float) -> AngleRepUpdate:
        result = None
        if self.phase in ("eccentric", "concentric"):
            result = self._partial_result(timestamp_s, self._extreme([row.signal for row in self._trace]) if self._trace else None, "tracking was lost before the rep completed")
            self.phase = "ready" if self._baseline is not None else "calibrating"
        else:
            self.phase = "tracking_lost"
        if self._baseline is None:
            self._calibration.clear()
            self._alignment_calibration.clear()
        self._last_time = timestamp_s
        return self._snapshot(None, result, ("Keep the required joints visible in the selected camera view.",))

    def _partial_result(self, timestamp_s: float, extreme: float | None, reason: str) -> AngleRepResult:
        self._partial += 1
        start = self._trace[0].time_s if self._trace else timestamp_s
        excursion = abs(self._baseline - extreme) if self._baseline is not None and extreme is not None else None
        result = AngleRepResult(self._completed + self._partial, self.profile.exercise_id, self.profile.signal_label,
                                False, False, False, None, reason, start, timestamp_s, extreme, excursion)
        self._trace.clear()
        self.phase = "ready" if self._baseline is not None else "calibrating"
        return result

    def _finish_rep(self, end_time_s: float, extreme: float) -> AngleRepResult:
        trace = tuple(self._trace)
        start = trace[0].time_s
        duration = end_time_s - start
        rom = abs(self._baseline - extreme) if self._baseline is not None else 0.0
        valid = self.minimum_rep_seconds <= duration <= self.maximum_rep_seconds and rom >= self.profile.minimum_rom_deg
        if self.profile.rest_min_angle_deg is not None:
            valid = valid and self._baseline is not None and self._baseline >= self.profile.rest_min_angle_deg
        if self.profile.completion_extreme_max_deg is not None:
            valid = valid and extreme <= self.profile.completion_extreme_max_deg
        if not valid:
            self._partial += 1
            result = AngleRepResult(self._completed + self._partial, self.profile.exercise_id, self.profile.signal_label,
                                    True, False, False, None, "rep range or duration did not meet the completion threshold",
                                    start, end_time_s, extreme, rom)
        else:
            alignment_angle = _form_measure(trace, self.profile, self._alignment_baselines)
            alignment_required = self.profile.completion_alignment_min_deg
            if alignment_required is not None and (
                alignment_angle is None or alignment_angle < alignment_required
            ):
                self._partial += 1
                reason = (
                    f"{self.profile.alignment_label.replace('_', ' ')} was not visible for enough of the rep"
                    if alignment_angle is None
                    else "Keep shoulders, hips, and ankles aligned to count this push-up."
                )
                result = AngleRepResult(
                    self._completed + self._partial, self.profile.exercise_id, self.profile.signal_label,
                    False, False, False, None, reason, start, end_time_s, extreme, rom,
                )
                self._trace.clear()
                self.phase = "ready"
                return result
            if self.profile.alignment_signals and alignment_angle is None:
                self._completed += 1
                result = AngleRepResult(
                    self._completed + self._partial, self.profile.exercise_id, self.profile.signal_label,
                    True, True, False, None,
                    f"{self.profile.alignment_label.replace('_', ' ')} was not visible for enough of the rep",
                    start, end_time_s, extreme, rom,
                )
                self._trace.clear()
                self.phase = "ready"
                return result
            movement_path_excess = _movement_path_excess(trace)
            if movement_path_excess is None:
                self._completed += 1
                result = AngleRepResult(
                    self._completed + self._partial, self.profile.exercise_id, self.profile.signal_label,
                    True, True, False, None,
                    "required body-joint movement path was too small to score reliably",
                    start, end_time_s, extreme, rom,
                )
                self._trace.clear()
                self.phase = "ready"
                return result
            criteria = self._score(trace, extreme, duration, movement_path_excess, alignment_angle)
            weight = sum(item.weight for item in criteria)
            score = round(sum(item.score * item.weight for item in criteria) / weight)
            confidence = sum(item.visibility for item in trace) / len(trace)
            self._completed += 1
            result = AngleRepResult(self._completed + self._partial, self.profile.exercise_id, self.profile.signal_label,
                                    True, True, True, score, None, start, end_time_s, extreme, rom, criteria, confidence)
        self._trace.clear()
        self.phase = "ready"
        return result

    def _score(
        self,
        trace: tuple[_BilateralSample, ...],
        extreme: float,
        duration: float,
        movement_path_excess: float,
        alignment_angle: float | None,
    ) -> tuple[AngleRepCriterion, ...]:
        range_score = _range_score(extreme, self.profile.target_extreme_min_deg, self.profile.target_extreme_max_deg,
                                   self.profile.hard_extreme_min_deg, self.profile.hard_extreme_max_deg)
        control = max(0.0, min(100.0, 100.0 * (1.0 - movement_path_excess / 1.5)))
        tempo = _duration_score(duration, 2.0, 5.0, self.minimum_rep_seconds, 12.0)
        criterion = "depth" if self.profile.exercise_id == "squat" else "range_of_motion"
        has_alignment = self.profile.alignment_signals is not None
        range_weight, path_weight, tempo_weight = (0.35, 0.15, 0.10) if has_alignment else (0.45, 0.20, 0.10)
        criteria = [
            AngleRepCriterion(criterion, extreme, "degrees", range_score, range_weight, "Use a controlled, complete movement range."),
            AngleRepCriterion("movement_path_control", movement_path_excess, "excess body-joint path ratio", control, path_weight, "Keep the tracked joint path smooth and controlled."),
            AngleRepCriterion("tempo", duration, "seconds", tempo, tempo_weight, "Use a steady, controlled tempo."),
        ]
        bilateral_rows = [row for row in trace if row.left is not None and row.right is not None]
        if len(bilateral_rows) >= max(3, int(len(trace) * 0.7)):
            side_gap = sum(abs(row.left - row.right) for row in bilateral_rows) / len(bilateral_rows)
            symmetry = max(0.0, min(100.0, 100.0 * (1.0 - side_gap / 35.0)))
            symmetry_weight = 0.20 if has_alignment else 0.25
            criteria.insert(
                1,
                AngleRepCriterion("left_right_symmetry", side_gap, "degrees mean difference", symmetry, symmetry_weight, "Keep both sides moving evenly."),
            )
        if alignment_angle is not None:
            measured_angle = alignment_angle
            alignment_value = _alignment_score(measured_angle, self.profile)
            alignment_note = (
                "Keep your upper arm steady and elbow close to your side."
                if self.profile.alignment_mode == "stable_angle"
                else "Keep your shoulders, hips, and ankles in one straight line."
            )
            criteria.append(
                AngleRepCriterion(
                    self.profile.alignment_label, measured_angle, "degrees", alignment_value, 0.20,
                    alignment_note,
                )
            )
        return tuple(criteria)

    def _snapshot(self, signal: float | None, rep_result: AngleRepResult | None = None, feedback: tuple[str, ...] = ()) -> AngleRepUpdate:
        return AngleRepUpdate(self.phase, self._completed, self._partial, self._baseline, signal, rep_result, feedback)


def _range_score(value: float, ideal_min: float, ideal_max: float, hard_min: float, hard_max: float) -> float:
    if value < hard_min or value > hard_max:
        return 0.0
    if ideal_min <= value <= ideal_max:
        return 100.0
    if value < ideal_min:
        return 100.0 * (value - hard_min) / (ideal_min - hard_min)
    return 100.0 * (hard_max - value) / (hard_max - ideal_max)


def _duration_score(duration: float, ideal_min: float, ideal_max: float, hard_min: float, hard_max: float) -> float:
    if duration < hard_min or duration > hard_max:
        return 0.0
    if ideal_min <= duration <= ideal_max:
        return 100.0
    if duration < ideal_min:
        return 100.0 * (duration - hard_min) / (ideal_min - hard_min)
    return 100.0 * (hard_max - duration) / (hard_max - ideal_max)


def _movement_path_excess(trace: tuple[_BilateralSample, ...]) -> float | None:
    """Average excess spatial path over bilateral body-joint tracks in the rep trace."""
    excesses: list[float] = []
    for attribute in ("left_point", "right_point"):
        points = [point for sample in trace if (point := getattr(sample, attribute)) is not None]
        if len(points) < 3:
            continue
        if any(len(point) != len(points[0]) for point in points):
            continue
        path_length = sum(dist(a, b) for a, b in zip(points, points[1:]))
        dimensions = zip(*points)
        diagonal = sum((max(axis) - min(axis)) ** 2 for axis in dimensions) ** 0.5
        if diagonal < 1e-3:
            continue
        excesses.append(max(0.0, path_length / (2.0 * diagonal) - 1.0))
    return sum(excesses) / len(excesses) if excesses else None


def _form_measure(
    trace: tuple[_BilateralSample, ...],
    profile: ExerciseProfile,
    baselines: dict[str, float],
) -> float | None:
    """Median worst-side form measure, requiring visible evidence through most of a rep."""
    if profile.alignment_signals is None:
        return None
    measures: list[float] = []
    for sample in trace:
        sides = dict(zip(profile.alignment_signals, (sample.left_alignment_deg, sample.right_alignment_deg)))
        if profile.alignment_mode == "stable_angle":
            values = [abs(value - baselines[name]) for name, value in sides.items() if value is not None and name in baselines]
            if values:
                measures.append(max(values))
        else:
            values = [value for value in sides.values() if value is not None]
            if values:
                measures.append(min(values))
    required = max(3, ceil(len(trace) * 0.7))
    return median(measures) if len(measures) >= required else None


def _alignment_score(angle: float, profile: ExerciseProfile) -> float:
    if profile.alignment_mode == "stable_angle":
        if angle <= profile.alignment_target_min_deg:
            return 100.0
        if angle >= profile.alignment_hard_min_deg:
            return 0.0
        return 100.0 * (profile.alignment_hard_min_deg - angle) / (
            profile.alignment_hard_min_deg - profile.alignment_target_min_deg
        )
    if angle >= profile.alignment_target_min_deg:
        return 100.0
    if angle <= profile.alignment_hard_min_deg:
        return 0.0
    return 100.0 * (angle - profile.alignment_hard_min_deg) / (
        profile.alignment_target_min_deg - profile.alignment_hard_min_deg
    )

