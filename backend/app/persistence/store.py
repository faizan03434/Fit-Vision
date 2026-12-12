"""Synchronous SQLAlchemy repository for saved session and rep summaries."""

from __future__ import annotations

import os
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import DateTime, ForeignKey, Integer, JSON, String, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class WorkoutSessionRow(Base):
    __tablename__ = "workout_sessions"

    id: Mapped[str] = mapped_column(String(80), primary_key=True)
    exercise_id: Mapped[str] = mapped_column(String(40), index=True)
    status: Mapped[str] = mapped_column(String(16), default="active")
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_reps: Mapped[int] = mapped_column(Integer, default=0)
    partial_reps: Mapped[int] = mapped_column(Integer, default=0)
    reps: Mapped[list["RepEventRow"]] = relationship(back_populates="session", cascade="all, delete-orphan", order_by="RepEventRow.ordinal")


class RepEventRow(Base):
    __tablename__ = "rep_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(ForeignKey("workout_sessions.id", ondelete="CASCADE"), index=True)
    ordinal: Mapped[int] = mapped_column(Integer)
    exercise_id: Mapped[str] = mapped_column(String(40))
    completed: Mapped[bool]
    valid: Mapped[bool]
    scorable: Mapped[bool]
    score: Mapped[int | None] = mapped_column(Integer, nullable=True)
    reason: Mapped[str | None] = mapped_column(String(300), nullable=True)
    start_time_s: Mapped[float]
    end_time_s: Mapped[float]
    extreme_angle_deg: Mapped[float | None] = mapped_column(nullable=True)
    range_of_motion_deg: Mapped[float | None] = mapped_column(nullable=True)
    evidence_confidence: Mapped[float]
    criteria: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    session: Mapped[WorkoutSessionRow] = relationship(back_populates="reps")


class WorkoutStore:
    """Database repository. Set DATABASE_URL to a PostgreSQL SQLAlchemy URL for deployment."""

    def __init__(self, database_url: str | None = None) -> None:
        url = database_url or os.getenv("DATABASE_URL", "sqlite:///./fitvision.db")
        options = {"check_same_thread": False} if url.startswith("sqlite") else {}
        self.engine = create_engine(url, connect_args=options, pool_pre_ping=True)

    @property
    def dialect(self) -> str:
        return self.engine.dialect.name

    def initialize(self) -> None:
        Base.metadata.create_all(self.engine)

    def create_session(self, session_id: str, exercise_id: str) -> None:
        with Session(self.engine) as db:
            db.add(WorkoutSessionRow(id=session_id, exercise_id=exercise_id))
            db.commit()

    def record_rep(self, session_id: str, event: dict[str, Any]) -> None:
        criteria = event.get("criteria", [])
        with Session(self.engine) as db:
            db.add(RepEventRow(
                session_id=session_id,
                ordinal=event["ordinal"],
                exercise_id=event["exercise_id"],
                completed=event["completed"],
                valid=event["valid"],
                scorable=event["scorable"],
                score=event["score"],
                reason=event["reason"],
                start_time_s=event["start_time_s"],
                end_time_s=event["end_time_s"],
                extreme_angle_deg=event["extreme_angle_deg"],
                range_of_motion_deg=event["range_of_motion_deg"],
                evidence_confidence=event["evidence_confidence"],
                criteria=criteria,
            ))
            db.commit()

    def finish_session(self, session_id: str, completed_reps: int, partial_reps: int) -> bool:
        with Session(self.engine) as db:
            row = db.get(WorkoutSessionRow, session_id)
            if row is None:
                return False
            row.status = "finished"
            row.finished_at = datetime.now(UTC)
            row.completed_reps = completed_reps
            row.partial_reps = partial_reps
            db.commit()
            return True

    def list_sessions(self, limit: int = 50) -> list[dict[str, Any]]:
        with Session(self.engine) as db:
            rows = db.scalars(select(WorkoutSessionRow).order_by(WorkoutSessionRow.started_at.desc()).limit(limit)).all()
            return [self._session_summary(row) for row in rows]

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with Session(self.engine) as db:
            row = db.get(WorkoutSessionRow, session_id)
            if row is None:
                return None
            summary = self._session_summary(row)
            summary["rep_events"] = [self._rep_summary(rep) for rep in row.reps]
            return summary

    @staticmethod
    def _session_summary(row: WorkoutSessionRow) -> dict[str, Any]:
        rep_scores = [rep.score for rep in row.reps if rep.scorable and rep.score is not None]
        return {
            "session_id": row.id,
            "exercise_id": row.exercise_id,
            "status": row.status,
            "started_at": row.started_at.isoformat() if row.started_at else None,
            "finished_at": row.finished_at.isoformat() if row.finished_at else None,
            "rep_count": row.completed_reps,
            "partial_rep_count": row.partial_reps,
            "average_score": round(sum(rep_scores) / len(rep_scores), 1) if rep_scores else None,
        }

    @staticmethod
    def _rep_summary(row: RepEventRow) -> dict[str, Any]:
        return {
            "ordinal": row.ordinal,
            "exercise_id": row.exercise_id,
            "completed": row.completed,
            "valid": row.valid,
            "scorable": row.scorable,
            "score": row.score,
            "reason": row.reason,
            "start_time_s": row.start_time_s,
            "end_time_s": row.end_time_s,
            "extreme_angle_deg": row.extreme_angle_deg,
            "range_of_motion_deg": row.range_of_motion_deg,
            "evidence_confidence": row.evidence_confidence,
            "criteria": row.criteria,
        }


workout_store = WorkoutStore()

