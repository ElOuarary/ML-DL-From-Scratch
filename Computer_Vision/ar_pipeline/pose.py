from __future__ import annotations

import logging
import math
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

LOGGER = logging.getLogger(__name__)

Image = NDArray[np.uint8]

from .types import CameraIntrinsics, FloatArray, Pose


class Orthonormalizer(Protocol):
    """Strategy that repairs a noisy rotation basis."""

    def orthonormalize(
        self, first: FloatArray, second: FloatArray
    ) -> tuple[FloatArray, FloatArray]:
        """Return an orthonormal pair derived from two near-orthogonal vectors."""
        ...


class ArticleOrthonormalizer:
    """Strategy: Part 2's 45-degree construction for the nearest rotation."""

    def orthonormalize(
        self, first: FloatArray, second: FloatArray
    ) -> tuple[FloatArray, FloatArray]:
        """Apply c = g1+g2, p = g1xg2, d = cxp and the 45-degree split."""
        sum_vector = first + second
        normal = np.cross(first, second)
        diagonal = np.cross(sum_vector, normal)
        sum_norm = float(np.linalg.norm(sum_vector))
        diagonal_norm = float(np.linalg.norm(diagonal))
        if sum_norm < 1e-12 or diagonal_norm < 1e-12:
            raise ValueError("cannot orthonormalize a degenerate basis")
        sum_unit = sum_vector / sum_norm
        diagonal_unit = diagonal / diagonal_norm
        root_two = math.sqrt(2.0)
        first_orthonormal = (sum_unit + diagonal_unit) / root_two
        second_orthonormal = (sum_unit - diagonal_unit) / root_two
        return first_orthonormal, second_orthonormal


class HomographyPoseEstimator:
    """Strategy: recover a camera pose from a plane homography (Part 2)."""

    def __init__(self, orthonormalizer: Orthonormalizer | None = None) -> None:
        self._orthonormalizer = orthonormalizer or ArticleOrthonormalizer()

    def estimate(self, homography: FloatArray, intrinsics: CameraIntrinsics) -> Pose:
        """Return the pose whose plane is in front of the camera."""
        inverse_intrinsics = np.linalg.inv(intrinsics.matrix)
        basis = inverse_intrinsics @ np.asarray(homography, dtype=np.float64)
        if basis[2, 2] < 0.0:
            basis = -basis
        first = basis[:, 0]
        second = basis[:, 1]
        translation_raw = basis[:, 2]
        scale = math.sqrt(float(np.linalg.norm(first) * np.linalg.norm(second)))
        if scale < 1e-12:
            raise ValueError("degenerate homography scale")
        first_unit = first / scale
        second_unit = second / scale
        translation = translation_raw / scale
        if translation[2] <= 0.0:
            raise ValueError("homography places the plane behind the camera")
        first_orthonormal, second_orthonormal = self._orthonormalizer.orthonormalize(
            first_unit, second_unit
        )
        third_orthonormal = np.cross(first_orthonormal, second_orthonormal)
        rotation = np.column_stack(
            (first_orthonormal, second_orthonormal, third_orthonormal)
        )
        projection = intrinsics.matrix @ np.column_stack((rotation, translation))
        return Pose(rotation, translation, projection)
