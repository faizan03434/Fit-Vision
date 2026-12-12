"""Low-lag EMA smoothing for visible pose landmarks."""

from __future__ import annotations

from dataclasses import dataclass, field

from .contracts import ImageLandmark, PoseFrame, WorldLandmark


@dataclass
class LandmarkSmoother:
    """Session-scoped EMA; missing landmarks clear history instead of being imputed."""

    alpha: float = 0.65
    _image_previous: list[ImageLandmark | None] = field(default_factory=lambda: [None] * 33)
    _world_previous: list[WorldLandmark | None] | None = None

    def __post_init__(self) -> None:
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")

    def update(self, frame: PoseFrame) -> PoseFrame:
        image = [self._smooth_image(index, point) for index, point in enumerate(frame.landmarks)]
        world = None
        if frame.world_landmarks is not None:
            previous = self._world_previous or [None] * 33
            world = [self._smooth_world(previous[index], point) for index, point in enumerate(frame.world_landmarks)]
            self._world_previous = world
        else:
            self._world_previous = None
        return frame.model_copy(update={"landmarks": image, "world_landmarks": world})

    def reset(self) -> None:
        self._image_previous = [None] * 33
        self._world_previous = None

    def _smooth_image(self, index: int, current: ImageLandmark | None) -> ImageLandmark | None:
        previous = self._image_previous[index]
        if current is None:
            self._image_previous[index] = None
            return None
        if previous is None:
            smoothed = current
        else:
            a = self.alpha
            smoothed = current.model_copy(update={
                "x": a * current.x + (1 - a) * previous.x,
                "y": a * current.y + (1 - a) * previous.y,
                "z": a * current.z + (1 - a) * previous.z,
                "visibility": current.visibility,
            })
        self._image_previous[index] = smoothed
        return smoothed

    def _smooth_world(self, previous: WorldLandmark | None, current: WorldLandmark | None) -> WorldLandmark | None:
        if current is None:
            return None
        if previous is None:
            return current
        a = self.alpha
        return current.model_copy(update={
            "x": a * current.x + (1 - a) * previous.x,
            "y": a * current.y + (1 - a) * previous.y,
            "z": a * current.z + (1 - a) * previous.z,
            "visibility": current.visibility,
        })

