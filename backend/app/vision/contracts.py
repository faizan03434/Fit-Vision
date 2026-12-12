"""Versioned pose-frame wire contract and MediaPipe landmark naming."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


POSE_LANDMARK_NAMES: tuple[str, ...] = (
    "nose",
    "left_eye_inner", "left_eye", "left_eye_outer",
    "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear", "mouth_left", "mouth_right",
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_pinky", "right_pinky", "left_index", "right_index",
    "left_thumb", "right_thumb", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
    "left_heel", "right_heel", "left_foot_index", "right_foot_index",
)


class ImageLandmark(BaseModel):
    """Image-normalized MediaPipe landmark. Relative z is not metric depth."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)
    z: float
    visibility: float = Field(ge=0.0, le=1.0)


class WorldLandmark(BaseModel):
    """Pose model world coordinate in meters, when provided by the detector."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    x: float
    y: float
    z: float
    visibility: float = Field(ge=0.0, le=1.0)


class ImageInfo(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    width: int = Field(gt=0, le=16384)
    height: int = Field(gt=0, le=16384)
    mirrored: bool = False


class PoseFrame(BaseModel):
    """One ordered pose sample sent by a client to the analysis pipeline."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal["pose_frame"]
    version: Literal[1]
    session_id: str = Field(min_length=1, max_length=80)
    frame_id: int = Field(ge=0)
    captured_at_ms: int = Field(gt=0)
    camera_view: Literal["auto", "front", "side", "three_quarter"] = "auto"
    image: ImageInfo
    # `null` represents a joint the detector could not observe in this frame.
    # An all-null list is the explicit no-person/tracking-lost frame.
    landmarks: list[ImageLandmark | None] = Field(min_length=33, max_length=33)
    world_landmarks: list[WorldLandmark | None] | None = Field(default=None, min_length=33, max_length=33)

    @field_validator("landmarks", "world_landmarks")
    @classmethod
    def reject_non_finite_coordinates(cls, landmarks):
        if landmarks is None:
            return None
        for point in landmarks:
            if point is None:
                continue
            if not all(map(_is_finite, (point.x, point.y, point.z, point.visibility))):
                raise ValueError("landmark coordinates and visibility must be finite")
        return landmarks


def _is_finite(value: float) -> bool:
    # `math.isfinite` without accepting bool as a valid numeric measurement.
    import math

    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)

