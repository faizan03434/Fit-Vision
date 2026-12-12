"""Exercise-specific, inspectable angle and range profiles."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


Direction = Literal["lower", "higher"]
AlignmentMode = Literal["straight_line", "stable_angle"]


@dataclass(frozen=True)
class ExerciseProfile:
    exercise_id: str
    display_name: str
    left_signal: str
    right_signal: str
    direction: Direction
    entry_excursion_deg: float
    return_excursion_deg: float
    minimum_rom_deg: float
    target_extreme_min_deg: float
    target_extreme_max_deg: float
    hard_extreme_min_deg: float
    hard_extreme_max_deg: float
    camera_views: tuple[str, ...]
    signal_label: str
    left_trajectory_landmark: str
    right_trajectory_landmark: str
    equipment_trajectory: bool = False
    alignment_signals: tuple[str, str] | None = None
    alignment_target_min_deg: float = 165.0
    alignment_hard_min_deg: float = 135.0
    alignment_mode: AlignmentMode = "straight_line"
    alignment_label: str = "body_line_alignment"
    return_tolerance_deg: float | None = None
    rest_min_angle_deg: float | None = None
    completion_extreme_max_deg: float | None = None
    completion_alignment_min_deg: float | None = None


EXERCISE_PROFILES: dict[str, ExerciseProfile] = {
    "squat": ExerciseProfile("squat", "Squat", "left_knee", "right_knee", "lower", 35, 25, 50, 70, 105, 55, 145, ("side", "three_quarter"), "knee_angle", "left_hip", "right_hip", completion_extreme_max_deg=100),
    "bicep_curl": ExerciseProfile(
        "bicep_curl", "Bicep Curl", "left_elbow", "right_elbow", "lower",
        35, 25, 65, 40, 65, 20, 115, ("side", "front", "three_quarter"),
        "elbow_angle", "left_wrist", "right_wrist",
        alignment_signals=("left_shoulder", "right_shoulder"),
        alignment_target_min_deg=14, alignment_hard_min_deg=32,
        alignment_mode="stable_angle", alignment_label="elbow_position",
        return_tolerance_deg=12, rest_min_angle_deg=145, completion_extreme_max_deg=85,
    ),
    "pushup": ExerciseProfile("pushup", "Push-up", "left_elbow", "right_elbow", "lower", 35, 25, 65, 70, 100, 45, 150, ("side", "three_quarter"), "elbow_angle", "left_shoulder", "right_shoulder", alignment_signals=("left_body_line", "right_body_line"), alignment_label="body_line_alignment", completion_extreme_max_deg=100, completion_alignment_min_deg=155),
    "bench_press": ExerciseProfile("bench_press", "Bench Press", "left_elbow", "right_elbow", "lower", 35, 25, 45, 70, 110, 45, 155, ("side", "three_quarter"), "elbow_angle", "left_wrist", "right_wrist"),
    "shoulder_press": ExerciseProfile("shoulder_press", "Shoulder Press", "left_elbow", "right_elbow", "higher", 30, 25, 45, 155, 180, 100, 180, ("front", "three_quarter"), "elbow_extension_angle", "left_wrist", "right_wrist", alignment_signals=("left_body_line", "right_body_line"), alignment_label="body_line_alignment"),
    "deadlift": ExerciseProfile("deadlift", "Deadlift", "left_hip", "right_hip", "lower", 30, 25, 40, 70, 110, 35, 150, ("side", "three_quarter"), "hip_angle", "left_wrist", "right_wrist"),
}


def get_profile(exercise_id: str) -> ExerciseProfile | None:
    return EXERCISE_PROFILES.get(exercise_id)


def list_profiles() -> list[dict]:
    return [
        {
            "id": profile.exercise_id,
            "display_name": profile.display_name,
            "status": "experimental",
            "required_angles": [profile.left_signal, profile.right_signal],
            "camera_views": list(profile.camera_views),
            "capabilities": ["rep_counting", "angle_waveform", "body_joint_path_score", "rep_score", "feedback"]
            + (["body_alignment"] if profile.alignment_signals and profile.alignment_mode == "straight_line" else [])
            + (["joint_stability"] if profile.alignment_signals and profile.alignment_mode == "stable_angle" else []),
            "trajectory_landmarks": [profile.left_trajectory_landmark, profile.right_trajectory_landmark],
            "alignment_angles": list(profile.alignment_signals) if profile.alignment_signals else [],
            "alignment_label": profile.alignment_label if profile.alignment_signals else None,
            "alignment_mode": profile.alignment_mode if profile.alignment_signals else None,
            "equipment_trajectory": profile.equipment_trajectory,
        }
        for profile in EXERCISE_PROFILES.values()
    ]

