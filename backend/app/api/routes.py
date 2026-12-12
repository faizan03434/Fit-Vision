"""Session REST endpoints and versioned pose WebSocket."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.exercises.profiles import get_profile, list_profiles
from app.persistence.store import workout_store
from app.sessions.manager import sessions
from app.vision.contracts import PoseFrame
from app.vision.geometry import compute_joint_angles, extract_joint_positions


router = APIRouter(prefix="/api")


class CreateSessionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    exercise_id: Literal["squat", "bicep_curl", "pushup", "bench_press", "shoulder_press", "deadlift"] = "squat"


class PoseResult(BaseModel):
    type: Literal["pose_result"] = "pose_result"
    version: Literal[1] = 1
    session_id: str
    frame_id: int
    state: Literal["scanning", "active", "tracking_lost"]
    exercise: dict
    phase: str
    rep_count: int
    partial_rep_count: int
    measurements: dict
    feedback: list[str] = Field(default_factory=list)
    rep_event: dict | None = None


@router.get("/health")
def health() -> dict:
    return {"status": "ok", "enabled_exercises": [item["id"] for item in list_profiles()], "persistence": workout_store.dialect}


@router.get("/exercises")
def get_exercises() -> dict:
    return {"exercises": list_profiles()}


@router.post("/sessions", status_code=201)
def create_session(request: CreateSessionRequest) -> dict:
    session = sessions.create(request.exercise_id)
    try:
        workout_store.create_session(session.session_id, session.exercise_id)
    except Exception:
        sessions.finish(session.session_id)
        raise
    return {"session_id": session.session_id, "exercise_id": session.exercise_id, "status": "created"}


@router.post("/sessions/{session_id}/finish")
def finish_session(session_id: str) -> dict:
    session = sessions.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Unknown session")
    if not workout_store.finish_session(
        session_id,
        session.analyzer.completed_reps,
        session.analyzer.partial_reps,
    ):
        raise HTTPException(status_code=404, detail="Unknown session")
    sessions.finish(session_id)
    return {
        "status": "finished",
        "session_id": session_id,
        "exercise_id": session.exercise_id,
        "rep_count": session.analyzer.completed_reps,
        "partial_rep_count": session.analyzer.partial_reps,
    }


@router.get("/sessions")
def list_sessions(limit: int = 50) -> dict:
    if limit < 1 or limit > 100:
        raise HTTPException(status_code=422, detail="limit must be between 1 and 100")
    return {"sessions": workout_store.list_sessions(limit)}


@router.get("/sessions/{session_id}")
def get_session_history(session_id: str) -> dict:
    session = workout_store.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Unknown session")
    return session


@router.websocket("/ws/pose/{session_id}")
async def pose_stream(websocket: WebSocket, session_id: str) -> None:
    session = sessions.get(session_id)
    await websocket.accept()
    if session is None:
        await websocket.send_json({"type": "error", "code": "unknown_session", "message": "Start a session before streaming."})
        await websocket.close(code=1008)
        return

    try:
        while True:
            payload = await websocket.receive_json()
            try:
                frame = PoseFrame.model_validate(payload)
            except ValidationError as exc:
                await websocket.send_json({
                    "type": "error",
                    "code": "invalid_pose_frame",
                    "message": "Frame did not match the pose_frame v1 contract.",
                    "details": [
                        {"loc": list(error["loc"]), "msg": error["msg"], "type": error["type"]}
                        for error in exc.errors(include_url=False)
                    ],
                })
                continue

            if frame.session_id != session_id:
                await websocket.send_json({"type": "error", "code": "session_mismatch", "message": "Frame session_id does not match the stream."})
                continue
            profile = get_profile(session.exercise_id)
            if profile and frame.camera_view != "auto" and frame.camera_view not in profile.camera_views:
                await websocket.send_json({"type": "error", "code": "unsupported_camera_view", "message": f"{session.exercise_id} requires one of these declared views: {', '.join(profile.camera_views)}."})
                continue
            if frame.frame_id <= session.last_frame_id:
                await websocket.send_json({"type": "error", "code": "stale_frame", "message": "frame_id must increase strictly."})
                continue
            if frame.captured_at_ms <= session.last_timestamp_ms:
                await websocket.send_json({"type": "error", "code": "stale_timestamp", "message": "captured_at_ms must increase strictly."})
                continue

            session.last_frame_id = frame.frame_id
            session.last_timestamp_ms = frame.captured_at_ms
            smoothed_frame = session.smoother.update(frame)
            angles = compute_joint_angles(smoothed_frame)
            trajectory_landmarks = (
                profile.left_trajectory_landmark,
                profile.right_trajectory_landmark,
            )
            positions = extract_joint_positions(smoothed_frame, trajectory_landmarks)
            update = session.analyzer.update(angles, frame.captured_at_ms / 1000.0, positions)
            angle_payload = {
                name: {"value": measurement.degrees, "unit": "degrees", "source": measurement.source,
                       "visibility": measurement.visibility}
                for name, measurement in angles.items()
            }

            velocity = None
            if update.primary_signal_deg is not None and session.last_signal_deg is not None and session.last_signal_time_s is not None:
                dt = frame.captured_at_ms / 1000.0 - session.last_signal_time_s
                if dt > 0:
                    velocity = (update.primary_signal_deg - session.last_signal_deg) / dt
            if update.primary_signal_deg is not None:
                session.last_signal_deg = update.primary_signal_deg
                session.last_signal_time_s = frame.captured_at_ms / 1000.0

            rep_event = _serialize_rep_event(update.rep_result) if update.rep_result else None
            if rep_event is not None:
                workout_store.record_rep(session_id, rep_event)
            state = "scanning" if update.phase == "calibrating" else (
                "tracking_lost" if update.phase == "tracking_lost" else "active"
            )
            exercise_profile = session.analyzer.profile
            form_check = session.analyzer.current_alignment_check(angles)
            feedback = list(update.feedback)
            if form_check and form_check["status"] == "adjust":
                message = (
                    "Keep your upper arm steady and elbow close to your side."
                    if exercise_profile.alignment_mode == "stable_angle"
                    else "Keep your shoulders, hips, and ankles in one straight line."
                )
                feedback.insert(0, message)
            elif form_check and form_check["status"] == "unavailable":
                message = (
                    "Keep your shoulder, elbow, and hip visible in the side view."
                    if exercise_profile.alignment_mode == "stable_angle"
                    else "Keep your shoulders, hips, and ankles visible in the selected view."
                )
                feedback.insert(0, message)
            result = PoseResult(
                session_id=session_id,
                frame_id=frame.frame_id,
                state=state,
                exercise={"id": session.exercise_id, "confidence": None, "source": "selected"},
                phase=update.phase,
                rep_count=update.completed_reps,
                partial_rep_count=update.partial_reps,
                measurements={
                    "angles_deg": angle_payload,
                    "primary_signal": {"name": exercise_profile.signal_label, "value": update.primary_signal_deg},
                    "velocity_per_second": velocity,
                    "trajectory": None,
                    "form_check": form_check,
                },
                feedback=feedback,
                rep_event=rep_event,
            )
            await websocket.send_json(result.model_dump())
    except WebSocketDisconnect:
        return


def _serialize_rep_event(rep) -> dict:
    return {
        "ordinal": rep.ordinal,
        "exercise_id": rep.exercise_id,
        "signal_name": rep.signal_name,
        "completed": rep.completed,
        "valid": rep.valid,
        "scorable": rep.scorable,
        "score": rep.score,
        "reason": rep.reason,
        "start_time_s": rep.start_time_s,
        "end_time_s": rep.end_time_s,
        "extreme_angle_deg": rep.extreme_angle_deg,
        "range_of_motion_deg": rep.range_of_motion_deg,
        "evidence_confidence": rep.evidence_confidence,
        "criteria": [criterion.__dict__ for criterion in rep.criteria],
    }

