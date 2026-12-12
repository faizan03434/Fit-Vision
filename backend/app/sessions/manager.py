"""In-memory session registry for the single-process MVP."""

from __future__ import annotations

from dataclasses import dataclass, field
from secrets import token_urlsafe

from app.exercises.angle_rep import AngleRepAnalyzer
from app.exercises.profiles import get_profile
from app.vision.smoothing import LandmarkSmoother


@dataclass
class AnalysisSession:
    session_id: str
    exercise_id: str
    analyzer: AngleRepAnalyzer
    smoother: LandmarkSmoother = field(default_factory=LandmarkSmoother)
    last_frame_id: int = -1
    last_timestamp_ms: int = 0
    last_signal_deg: float | None = None
    last_signal_time_s: float | None = None


class SessionRegistry:
    """Volatile registry; a PostgreSQL-backed repository will replace persistence."""

    def __init__(self) -> None:
        self._sessions: dict[str, AnalysisSession] = {}

    def create(self, exercise_id: str = "squat") -> AnalysisSession:
        if get_profile(exercise_id) is None:
            raise ValueError(f"exercise is not enabled yet: {exercise_id}")
        session_id = token_urlsafe(18)
        session = AnalysisSession(
            session_id=session_id,
            exercise_id=exercise_id,
            analyzer=AngleRepAnalyzer.for_exercise(exercise_id),
        )
        self._sessions[session_id] = session
        return session

    def get(self, session_id: str) -> AnalysisSession | None:
        return self._sessions.get(session_id)

    def finish(self, session_id: str) -> AnalysisSession | None:
        return self._sessions.pop(session_id, None)


sessions = SessionRegistry()

