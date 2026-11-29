from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

LOGGER = logging.getLogger(__name__)

FloatArray = NDArray[np.float64]
Image = NDArray[np.uint8]


@dataclass(frozen=True)
class MatcherConfig:
    """ORB + brute-force matcher + RANSAC settings"""

    n_features: int = 1000
    min_matches: int = 15
    min_inliers: int = 10
    ransac_reproj_px: float = 5.0
    cross_check: bool = True


@dataclass(frozen=True)
class KalmanConfig:
    """Constant-velocity Kalman settings"""

    q: float = 0.3
    r: float = 0.6
    initial_velocity_var: float = 1000.0


@dataclass(frozen=True)
class RenderConfig:
    """Model placement, painter colour and outline settings"""

    scale: float = 3.0
    default_color: tuple[int, int, int] = (137, 27, 211)
    outline_color: tuple[int, int, int] = (0, 255, 0)
    outline_thickness: int = 2
    draw_outline: bool = True
    model_to_plane: tuple[tuple[float, float, float], ...] = (
        (1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
        (0.0, -1.0, 0.0),
    )

    @property
    def model_to_plane_array(self) -> FloatArray:
        """Return the model-to-plane matrix as a float array."""
        return np.asarray(self.model_to_plane, dtype=np.float64)


@dataclass(frozen=True)
class TrackingConfig:
    """Quad validation and loss-of-track policy."""

    min_area_frac: float = 0.005
    max_area_frac: float = 0.9
    max_coast_frames: int = 5


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole camera matrix parameters."""

    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def default_for(
        cls, width: int, height: int, focal: float = 800.0
    ) -> CameraIntrinsics:
        """Guess intrinsics from the frame size"""
        return cls(fx=focal, fy=focal, cx=width / 2.0, cy=height / 2.0)

    @property
    def matrix(self) -> FloatArray:
        """Return the 3x3 camera matrix A."""
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )


@dataclass(frozen=True)
class AppConfig:
    """Immutable application configuration; all article numbers live here."""

    width: int = 640
    height: int = 480
    focal: float = 800.0
    seed: int = 0
    matcher: MatcherConfig = field(default_factory=MatcherConfig)
    kalman: KalmanConfig = field(default_factory=KalmanConfig)
    render: RenderConfig = field(default_factory=RenderConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)

    @property
    def intrinsics(self) -> CameraIntrinsics:
        """Return intrinsics derived from the configured frame size."""
        return CameraIntrinsics.default_for(self.width, self.height, self.focal)


@dataclass(frozen=True)
class Quad:
    """Four image corners in TL, TR, BR, BL order."""

    points: FloatArray

    def __post_init__(self) -> None:
        points = np.asarray(self.points, dtype=np.float64)
        if points.shape != (4, 2):
            raise ValueError(f"quad must have shape (4, 2), got {points.shape}")
        object.__setattr__(self, "points", np.ascontiguousarray(points))

    @property
    def center(self) -> FloatArray:
        """Return the mean corner position."""
        return self.points.mean(axis=0)

    def as_int(self) -> NDArray[np.int32]:
        """Return rounded integer corners for OpenCV drawing."""
        return np.round(self.points).astype(np.int32)


@dataclass(frozen=True)
class Detection:
    """A successful target detection in one frame."""

    quad: Quad
    homography: FloatArray
    n_matches: int
    n_inliers: int


@dataclass(frozen=True)
class Mesh:
    """Triangulated Wavefront model in OBJ coordinates."""

    vertices: FloatArray
    faces: tuple[tuple[int, int, int], ...]
    colors: tuple[tuple[int, int, int], ...] | None = None

    def __post_init__(self) -> None:
        vertices = np.asarray(self.vertices, dtype=np.float64)
        if vertices.ndim != 2 or vertices.shape[1] != 3:
            raise ValueError(f"vertices must have shape (N, 3), got {vertices.shape}")
        faces = tuple(tuple(int(index) for index in face) for face in self.faces)
        for face in faces:
            if len(face) != 3:
                raise ValueError("faces must be triangles after loading")
            if any(index < 0 or index >= len(vertices) for index in face):
                raise ValueError(f"face index out of range: {face}")
        if self.colors is not None:
            colors = tuple(tuple(int(c) for c in color) for color in self.colors)
            if len(colors) != len(faces):
                raise ValueError("one colour per face is required")
        else:
            colors = None
        object.__setattr__(self, "vertices", np.ascontiguousarray(vertices))
        object.__setattr__(self, "faces", faces)
        object.__setattr__(self, "colors", colors)


@dataclass(frozen=True)
class Pose:
    """Recovered rotation, translation and 3x4 projection matrix."""

    rotation: FloatArray
    translation: FloatArray
    projection: FloatArray

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "rotation", np.asarray(self.rotation, dtype=np.float64)
        )
        object.__setattr__(
            self, "translation", np.asarray(self.translation, dtype=np.float64)
        )
        object.__setattr__(
            self, "projection", np.asarray(self.projection, dtype=np.float64)
        )


@dataclass(frozen=True)
class GroundTruth:
    """Synthetic frame ground truth."""

    rotation: FloatArray
    translation: FloatArray
    homography: FloatArray
    corners: Quad


@dataclass(frozen=True)
class HomographyResult:
    """RANSAC homography and its inlier count."""

    homography: FloatArray
    n_inliers: int
    mask: NDArray[np.uint8]


class TrackState(Enum):
    """Lifecycle of the tracker."""

    SEARCHING = "searching"
    TRACKING = "tracking"
    COASTING = "coasting"


@dataclass(frozen=True)
class FrameResult:
    """Per-frame diagnostics returned by the facade."""

    state: TrackState
    n_matches: int
    n_inliers: int
    corners_raw: Quad | None
    corners_filtered: Quad | None
    detection_ms: float
    tracking_ms: float
    pose_ms: float
    render_ms: float

    @property
    def total_ms(self) -> float:
        """Return the sum of the stage timings."""
        return self.detection_ms + self.tracking_ms + self.pose_ms + self.render_ms


class FrameSource(Protocol):
    """Adapter over a stream of BGR frames."""

    def read(self) -> Image | None:
        """Return the next frame, or None at end of stream."""
        ...

    def release(self) -> None:
        """Release the underlying resource."""
        ...


class TargetDetector(Protocol):
    """Strategy that finds the reference card in a grayscale frame."""

    def detect(self, gray: Image) -> Detection | None:
        """Return a detection, or None when the target is absent or rejected."""
        ...


class CornerFilter(Protocol):
    """Strategy that smooths the four corners over time."""

    @property
    def initialised(self) -> bool:
        """Whether the filter has a state."""
        ...

    def predict_then_correct(self, measurement: Quad) -> Quad:
        """Advance the model and fold in a measured quad."""
        ...

    def predict(self) -> Quad | None:
        """Advance the model without a measurement."""
        ...

    def reset(self) -> None:
        """Forget the current state."""
        ...


class PoseEstimator(Protocol):
    """Strategy that turns a plane homography into a camera pose."""

    def estimate(self, homography: FloatArray, intrinsics: CameraIntrinsics) -> Pose:
        """Return the pose encoded by a reference-plane homography."""
        ...


class Renderer(Protocol):
    """Strategy that draws overlays onto a frame."""

    def draw(self, frame: Image, corners: Quad, pose: Pose) -> Image:
        """Return an annotated copy of the frame."""
        ...


class FrameSink(Protocol):
    """Strategy that consumes annotated frames."""

    def write(self, frame: Image, index: int) -> None:
        """Persist or display one frame."""
        ...

    def close(self) -> None:
        """Release the sink."""
        ...
