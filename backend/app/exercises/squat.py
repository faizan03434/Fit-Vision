"""Initial squat phase detector and trace-based quality scorer."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from statistics import median

from app.vision.geometry import AngleMeasurement


class SquatPhase(StrEnum):
    CALIBRATING = "calibrating"
    READY = "ready"
    ECCENTRIC = "eccentric"
    CONCENTRIC = "concentric"
    TRACKING_LOST = "tracking_lost"


@dataclass(frozen=True)
class SquatConfig:
    calibration_frames: int = 12
    minimum_visibility: float = 0.6
    enter_excursion_deg: float = 35.0
    return_from_bottom_deg: float = 25.0
    minimum_rom_deg: float = 45.0
    minimum_rep_seconds: float = 0.5
    maximum_rep_seconds: float = 15.0
    max_tracking_gap_seconds: float = 0.75


@dataclass(frozen=True)
class RepCriterion:
    name: str
    measured: float
    unit: str
    score: float
    weight: float
    note: str


@dataclass(frozen=True)
class RepResult:
    ordinal: int
    completed: bool
    valid: bool
    scorable: bool
    score: int | None
    reason: str | None
    start_time_s: float
    end_time_s: float
    minimum_knee_angle_deg: float | None
    range_of_motion_deg: float | None
    criteria: tuple[RepCriterion, ...] = ()
    evidence_confidence: float = 0.0


@dataclass(frozen=True)
class SquatUpdate:
    phase: SquatPhase
    completed_reps: int
    partial_reps: int
    baseline_knee_angle_deg: float | None
    primary_signal_deg: float | None
    rep_result: RepResult | None = None
    feedback: tuple[str, ...] = ()


@dataclass(frozen=True)
class _Sample:
    time_s: float
    left_knee: float
    right_knee: float
    left_hip: float | None
    right_hip: float | None
    left_shoulder: float | None
    right_shoulder: float | None
    visibility: float

    @property
    def signal(self) -> float:
        return (self.left_knee + self.right_knee) / 2.0


@dataclass
class SquatAnalyzer:
    """Session-scoped squat recognizer; feed already-computed angle measurements."""

    config: SquatConfig = field(default_factory=SquatConfig)
    phase: SquatPhase = SquatPhase.CALIBRATING
    _calibration: list[float] = field(default_factory=list)
    _baseline: float | None = None
    _trace: list[_Sample] = field(default_factory=list)
    _last_time_s: float | None = None
    _completed: int = 0
    _partial: int = 0
    _last_feedback: tuple[str, ...] = ()

    def update(self, angles: dict[str, AngleMeasurement], timestamp_s: float) -> SquatUpdate:
        if timestamp_s < 0:
            raise ValueError("timestamp_s must be non-negative")
        if self._last_time_s is not None and timestamp_s <= self._last_time_s:
            raise ValueError("timestamps must increase strictly within a session")
        if self._last_time_s is not None and timestamp_s - self._last_time_s > self.config.max_tracking_gap_seconds:
            return self._lose_tracking(timestamp_s)
        self._last_time_s = timestamp_s

        sample = self._make_sample(angles, timestamp_s)
        if sample is None:
            return self._lose_tracking(timestamp_s)

        if self.phase == SquatPhase.TRACKING_LOST:
            self.phase = SquatPhase.READY if self._baseline is not None else SquatPhase.CALIBRATING

        if self.phase == SquatPhase.CALIBRATING:
            self._calibration.append(sample.signal)
            if len(self._calibration) >= self.config.calibration_frames:
                self._baseline = median(self._calibration)
                self.phase = SquatPhase.READY
            return self._snapshot(sample.signal)

        assert self._baseline is not None
        if self.phase == SquatPhase.READY:
            # Gently follow slow stance drift while idle, never during a rep.
            self._baseline = 0.98 * self._baseline + 0.02 * sample.signal
            if self._baseline - sample.signal >= self.config.enter_excursion_deg:
                self.phase = SquatPhase.ECCENTRIC
                self._trace = [sample]
                self._last_feedback = ()
            return self._snapshot(sample.signal)

        self._trace.append(sample)
        minimum_signal = min(item.signal for item in self._trace)
        if timestamp_s - self._trace[0].time_s > self.config.maximum_rep_seconds:
            result = self._reject_partial(timestamp_s, "rep exceeded the maximum movement time")
            return self._snapshot(sample.signal, result, self._last_feedback)
        if self.phase == SquatPhase.ECCENTRIC and sample.signal - minimum_signal >= 8.0:
            self.phase = SquatPhase.CONCENTRIC

        if (
            self.phase in (SquatPhase.ECCENTRIC, SquatPhase.CONCENTRIC)
            and sample.signal - minimum_signal >= self.config.return_from_bottom_deg
            and self._baseline - sample.signal <= self.config.enter_excursion_deg * 0.45
        ):
            result = self._finish_rep(timestamp_s)
            return self._snapshot(sample.signal, result, self._last_feedback)

        return self._snapshot(sample.signal)

    def reset(self) -> None:
        self.phase = SquatPhase.CALIBRATING
        self._calibration.clear()
        self._baseline = None
        self._trace.clear()
        self._last_time_s = None
        self._completed = 0
        self._partial = 0
        self._last_feedback = ()

    @property
    def completed_reps(self) -> int:
        return self._completed

    @property
    def partial_reps(self) -> int:
        return self._partial

    def _make_sample(self, angles: dict[str, AngleMeasurement], timestamp_s: float) -> _Sample | None:
        required = ("left_knee", "right_knee")
        measurements = [angles.get(name) for name in required]
        if any(m is None or m.degrees is None or m.visibility < self.config.minimum_visibility for m in measurements):
            return None

        def value(name: str) -> float | None:
            item = angles.get(name)
            return item.degrees if item and item.degrees is not None and item.visibility >= self.config.minimum_visibility else None

        left, right = measurements
        assert left is not None and right is not None
        assert left.degrees is not None and right.degrees is not None
        return _Sample(
            time_s=timestamp_s,
            left_knee=left.degrees,
            right_knee=right.degrees,
            left_hip=value("left_hip"),
            right_hip=value("right_hip"),
            left_shoulder=value("left_shoulder"),
            right_shoulder=value("right_shoulder"),
            visibility=min(m.visibility for m in measurements if m is not None),
        )

    def _lose_tracking(self, timestamp_s: float) -> SquatUpdate:
        rep_result = None
        if self.phase in (SquatPhase.ECCENTRIC, SquatPhase.CONCENTRIC):
            start_time = self._trace[0].time_s if self._trace else timestamp_s
            minimum = min((item.signal for item in self._trace), default=None)
            self._partial += 1
            rep_result = RepResult(
                ordinal=self._completed + self._partial,
                completed=False,
                valid=False,
                scorable=False,
                score=None,
                reason="tracking was lost before the rep completed",
                start_time_s=start_time,
                end_time_s=timestamp_s,
                minimum_knee_angle_deg=minimum,
                range_of_motion_deg=(self._baseline - minimum) if self._baseline is not None and minimum is not None else None,
            )
            self._trace.clear()
            self.phase = SquatPhase.READY if self._baseline is not None else SquatPhase.CALIBRATING
        else:
            self.phase = SquatPhase.TRACKING_LOST
            if self._baseline is None:
                self._calibration.clear()
        self._last_time_s = timestamp_s
        self._last_feedback = ("Keep both hips, knees, and ankles in view.",)
        return self._snapshot(None, result=rep_result, feedback=self._last_feedback)

    def _reject_partial(self, timestamp_s: float, reason: str) -> RepResult:
        start_time = self._trace[0].time_s if self._trace else timestamp_s
        signals = [sample.signal for sample in self._trace]
        minimum = min(signals) if signals else None
        self._partial += 1
        result = RepResult(
            ordinal=self._completed + self._partial,
            completed=False,
            valid=False,
            scorable=False,
            score=None,
            reason=reason,
            start_time_s=start_time,
            end_time_s=timestamp_s,
            minimum_knee_angle_deg=minimum,
            range_of_motion_deg=(self._baseline - minimum) if self._baseline is not None and minimum is not None else None,
        )
        self._trace.clear()
        self.phase = SquatPhase.READY
        self._last_feedback = ("Reset and complete the full squat range at a controlled pace.",)
        return result

    def _finish_rep(self, end_time_s: float) -> RepResult:
        trace = tuple(self._trace)
        start_time = trace[0].time_s
        duration = end_time_s - start_time
        signals = [sample.signal for sample in trace]
        minimum = min(signals)
        rom = self._baseline - minimum if self._baseline is not None else 0.0
        valid = self.config.minimum_rep_seconds <= duration <= self.config.maximum_rep_seconds and rom >= self.config.minimum_rom_deg
        ordinal = self._completed + self._partial + 1
        if not valid:
            self._partial += 1
            reason = "rep duration or knee range did not meet the completion threshold"
            result = RepResult(ordinal, True, False, False, None, reason, start_time, end_time_s, minimum, rom)
            self._last_feedback = ("Use a controlled, fuller squat repetition.",)
        else:
            criteria = self._score_trace(trace, minimum, rom, duration)
            total_weight = sum(item.weight for item in criteria)
            score = round(sum(item.score * item.weight for item in criteria) / total_weight)
            confidence = min(1.0, sum(item.visibility for item in trace) / len(trace))
            self._completed += 1
            result = RepResult(ordinal, True, True, True, score, None, start_time, end_time_s, minimum, rom, criteria, confidence)
            self._last_feedback = tuple(item.note for item in criteria if item.score < 65.0)
            if not self._last_feedback:
                self._last_feedback = ("Good completed repetition.",)

        self._trace.clear()
        self.phase = SquatPhase.READY
        return result

    @staticmethod
    def _score_trace(trace: tuple[_Sample, ...], minimum: float, rom: float, duration: float) -> tuple[RepCriterion, ...]:
        # These v0 thresholds are explicit engineering defaults, not validated
        # coaching standards. They need recorded-video review before release.
        depth = _range_score(minimum, ideal_min=70.0, ideal_max=105.0, hard_min=55.0, hard_max=145.0)
        asymmetry = sum(abs(item.left_knee - item.right_knee) for item in trace) / len(trace)
        symmetry = _linear_score(asymmetry, 0.0, 35.0, lower_is_better=True)

        signals = [item.signal for item in trace]
        path = sum(abs(b - a) for a, b in zip(signals, signals[1:]))
        excess = max(0.0, path / max(rom, 1e-6) - 1.0)
        control = max(0.0, min(100.0, 100.0 * (1.0 - excess / 1.5)))
        tempo = _duration_score(duration, ideal_min=2.0, ideal_max=5.0, hard_min=0.5, hard_max=12.0)

        return (
            RepCriterion("depth", minimum, "degrees knee angle", depth, 0.45, "Aim for a fuller, controlled range."),
            RepCriterion("knee_symmetry", asymmetry, "degrees mean left/right difference", symmetry, 0.25, "Keep both knees moving evenly."),
            RepCriterion("trajectory_control", excess, "excess path ratio", control, 0.20, "Reduce pauses or reversals and control the movement."),
            RepCriterion("tempo", duration, "seconds", tempo, 0.10, "Use a steady, controlled tempo."),
        )

    def _snapshot(self, signal: float | None, result: RepResult | None = None, feedback: tuple[str, ...] = ()) -> SquatUpdate:
        return SquatUpdate(self.phase, self._completed, self._partial, self._baseline, signal, result, feedback)


def _linear_score(value: float, best: float, worst: float, lower_is_better: bool) -> float:
    if lower_is_better:
        if value <= best:
            return 100.0
        if value >= worst:
            return 0.0
        return 100.0 * (worst - value) / (worst - best)
    if value >= best:
        return 100.0
    if value <= worst:
        return 0.0
    return 100.0 * (value - worst) / (best - worst)


def _range_score(value: float, ideal_min: float, ideal_max: float, hard_min: float, hard_max: float) -> float:
    """Score an angle within a target band, tapering to zero outside hard bounds."""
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

