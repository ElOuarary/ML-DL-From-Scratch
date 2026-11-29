from __future__ import annotations

import logging
import math
from typing import cast

import cv2
import numpy as np

LOGGER = logging.getLogger(__name__)

from .detection import reference_corners, transform_points
from .types import CameraIntrinsics, FloatArray, GroundTruth, Image, Quad


def rotation_matrix(yaw_deg: float, pitch_deg: float, roll_deg: float) -> FloatArray:
    """Return Rz(roll) @ Ry(yaw) @ Rx(pitch)."""
    yaw, pitch, roll = map(math.radians, (yaw_deg, pitch_deg, roll_deg))
    about_y = np.array(
        [
            [math.cos(yaw), 0.0, math.sin(yaw)],
            [0.0, 1.0, 0.0],
            [-math.sin(yaw), 0.0, math.cos(yaw)],
        ]
    )
    about_x = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(pitch), -math.sin(pitch)],
            [0.0, math.sin(pitch), math.cos(pitch)],
        ]
    )
    about_z = np.array(
        [
            [math.cos(roll), -math.sin(roll), 0.0],
            [math.sin(roll), math.cos(roll), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    return cast(FloatArray, about_z @ about_y @ about_x)


def make_reference_image(seed: int = 0, width: int = 400, height: int = 300) -> Image:
    """Generate a seeded, high-texture reference card."""
    rng = np.random.default_rng(seed)
    base = rng.normal(128.0, 35.0, (height, width)).astype(np.float32)
    base = np.asarray(cv2.GaussianBlur(base, (0, 0), 2.5), dtype=np.float32)
    image = cv2.cvtColor(np.clip(base, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    for _ in range(30):
        colour = tuple(int(value) for value in rng.integers(30, 225, 3))
        centre = (int(rng.integers(0, width)), int(rng.integers(0, height)))
        cv2.circle(image, centre, int(rng.integers(6, 26)), colour, -1)
    for _ in range(25):
        first = (int(rng.integers(0, width)), int(rng.integers(0, height)))
        second = (int(rng.integers(0, width)), int(rng.integers(0, height)))
        colour = tuple(int(value) for value in rng.integers(30, 225, 3))
        cv2.line(image, first, second, colour, int(rng.integers(1, 5)))
    for _ in range(20):
        x = int(rng.integers(0, width - 40))
        y = int(rng.integers(0, height - 40))
        colour = tuple(int(value) for value in rng.integers(30, 225, 3))
        cv2.rectangle(image, (x, y), (x + 30, y + 30), colour, -1)
    for index in range(6):
        cv2.putText(
            image,
            f"AR {index} {seed}",
            (15, 35 + index * 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return cast(Image, image)


class Trajectory:
    """Deterministic smooth pose trajectory for synthetic frames."""

    def __init__(self, reference_width: int, reference_height: int) -> None:
        self._centre = np.array(
            [reference_width / 2.0, reference_height / 2.0, 0.0], dtype=np.float64
        )

    def pose_at(self, index: int) -> tuple[FloatArray, FloatArray]:
        """Return (R, t) for a frame index."""
        rotation = rotation_matrix(
            25.0 * math.sin(0.11 * index),
            18.0 * math.sin(0.07 * index + 0.4),
            4.0 * math.sin(0.05 * index),
        )
        desired_centre = np.array(
            [
                55.0 * math.sin(0.08 * index),
                35.0 * math.cos(0.06 * index),
                1100.0 + 150.0 * math.sin(0.045 * index),
            ],
            dtype=np.float64,
        )
        translation = desired_centre - rotation @ self._centre
        return rotation, translation


class SyntheticScene:
    """Adapter that renders the reference card onto seeded background frames."""

    def __init__(
        self,
        reference: Image,
        intrinsics: CameraIntrinsics,
        width: int = 640,
        height: int = 480,
        seed: int = 0,
        noise_sigma: float = 0.0,
        blur_ksize: int = 0,
        frames: int | None = None,
    ) -> None:
        self._reference = reference
        self._intrinsics = intrinsics
        self._width = width
        self._height = height
        self._seed = seed
        self._noise_sigma = noise_sigma
        self._blur_ksize = (
            0
            if blur_ksize <= 0
            else (blur_ksize if blur_ksize % 2 == 1 else blur_ksize + 1)
        )
        self._frames = frames
        self._index = 0
        self._ground_truth: GroundTruth | None = None
        self._trajectory = Trajectory(reference.shape[1], reference.shape[0])
        self._reference_corners = Quad(
            reference_corners(reference.shape[1], reference.shape[0])
        )

    @property
    def reference(self) -> Image:
        """Return the reference image."""
        return self._reference

    @property
    def ground_truth(self) -> GroundTruth | None:
        """Return ground truth for the last frame read."""
        return self._ground_truth

    def reset(self) -> None:
        """Rewind the scene."""
        self._index = 0
        self._ground_truth = None

    def read(self) -> Image | None:
        """Return the next synthetic frame."""
        if self._frames is not None and self._index >= self._frames:
            return None
        frame, ground_truth = self.generate(self._index)
        self._index += 1
        self._ground_truth = ground_truth
        return frame

    def release(self) -> None:
        """Nothing to release."""

    def generate(self, index: int) -> tuple[Image, GroundTruth]:
        """Render one frame and its ground truth."""
        rotation, translation = self._trajectory.pose_at(index)
        intrinsics = self._intrinsics.matrix
        homography = intrinsics @ np.column_stack(
            (rotation[:, 0], rotation[:, 1], translation)
        )
        corners = Quad(transform_points(homography, self._reference_corners.points))
        background = self._background(index)
        warped = cv2.warpPerspective(
            self._reference, homography, (self._width, self._height)
        )
        mask = cv2.warpPerspective(
            np.full(self._reference.shape[:2], 255, dtype=np.uint8),
            homography,
            (self._width, self._height),
        )
        frame = background.copy()
        frame[mask > 0] = warped[mask > 0]
        if self._blur_ksize > 0:
            frame = np.asarray(
                cv2.GaussianBlur(frame, (self._blur_ksize, self._blur_ksize), 0),
                dtype=np.uint8,
            )
        if self._noise_sigma > 0.0:
            rng = np.random.default_rng([self._seed, index, 1])
            noise = rng.normal(0.0, self._noise_sigma, frame.shape)
            frame = np.clip(frame.astype(np.float64) + noise, 0, 255).astype(np.uint8)
        ground_truth = GroundTruth(rotation, translation, homography, corners)
        return frame, ground_truth

    def _background(self, index: int) -> Image:
        """Return a low-contrast seeded background."""
        rng = np.random.default_rng([self._seed, index, 2])
        base = rng.normal(110.0, 8.0, (self._height, self._width)).astype(np.float32)
        gradient = np.linspace(-10.0, 10.0, self._width, dtype=np.float32)
        base += gradient[None, :]
        base = np.asarray(cv2.GaussianBlur(base, (0, 0), 2.0), dtype=np.float32)
        gray = np.clip(base, 0, 255).astype(np.uint8)
        return cast(Image, cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
