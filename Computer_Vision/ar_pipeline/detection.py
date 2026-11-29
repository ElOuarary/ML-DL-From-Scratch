from __future__ import annotations

import logging
from typing import Any, cast

import cv2
import numpy as np
from numpy.typing import NDArray

LOGGER = logging.getLogger(__name__)

from .types import (
    Detection,
    FloatArray,
    HomographyResult,
    Image,
    MatcherConfig,
    Quad,
    TrackingConfig,
)


def to_gray(frame: Image) -> Image:
    """Convert a BGR/BGRA frame to single-channel grayscale."""
    if frame.ndim == 2:
        return frame
    if frame.shape[2] == 4:
        return cast(Image, np.asarray(cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)))
    return cast(Image, np.asarray(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)))


def reference_corners(width: int, height: int) -> FloatArray:
    """Return reference-image corners in TL, TR, BR, BL order."""
    return np.array(
        [
            [0.0, 0.0],
            [width - 1.0, 0.0],
            [width - 1.0, height - 1.0],
            [0.0, height - 1.0],
        ],
        dtype=np.float64,
    )


def transform_points(homography: FloatArray, points: FloatArray) -> FloatArray:
    """Apply a 3x3 homography to 2D points and divide by w."""
    points = np.asarray(points, dtype=np.float64)
    homogeneous = points @ homography[:, :2].T + homography[:, 2]
    w = homogeneous[:, 2]
    if np.any(np.abs(w) < 1e-12):
        raise ValueError("homography maps a point to infinity")
    return homogeneous[:, :2] / w[:, None]


def homography_from_corners(source: Quad, destination: Quad) -> FloatArray:
    """Solve the exact 4-point homography and reject degenerate inputs."""
    try:
        matrix = cv2.getPerspectiveTransform(
            source.points.astype(np.float32), destination.points.astype(np.float32)
        )
    except cv2.error as exc:
        raise ValueError("degenerate corner configuration") from exc
    homography = np.asarray(matrix, dtype=np.float64)
    if not np.all(np.isfinite(homography)) or abs(np.linalg.det(homography)) < 1e-12:
        raise ValueError("degenerate corner configuration")
    return homography


def is_valid_quad(quad: Quad, width: int, height: int, config: TrackingConfig) -> bool:
    """Reject non-convex, degenerate, tiny or oversized projected quads."""
    points = quad.points
    if not np.all(np.isfinite(points)):
        return False
    area = abs(float(cv2.contourArea(points.astype(np.float32))))
    fraction = area / float(width * height)
    if fraction < config.min_area_frac or fraction > config.max_area_frac:
        return False
    signs = []
    for index in range(4):
        first = points[index]
        second = points[(index + 1) % 4]
        third = points[(index + 2) % 4]
        edge_a = second - first
        edge_b = third - second
        signs.append(float(edge_a[0] * edge_b[1] - edge_a[1] * edge_b[0]))
    return all(value > 0.0 for value in signs) or all(value < 0.0 for value in signs)


class OrbBruteForceMatcher:
    """Strategy adapter over cv2.BFMatcher with Hamming distance."""

    def __init__(self, config: MatcherConfig) -> None:
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=config.cross_check)

    def match(self, query: Any, train: Any) -> list[Any]:
        """Return descriptor matches, or an empty list when descriptors are absent."""
        if query is None or train is None or len(query) == 0 or len(train) == 0:
            return []
        return list(self._matcher.match(query, train))


class RansacHomographyEstimator:
    """Estimate a homography with RANSAC from point correspondences."""

    def estimate(
        self, source: FloatArray, destination: FloatArray, reproj_px: float = 5.0
    ) -> HomographyResult | None:
        """Return a homography and inlier count, or None for < 4 pairs."""
        source_array = np.asarray(source, dtype=np.float64)
        destination_array = np.asarray(destination, dtype=np.float64)
        if source_array.shape[0] < 4 or destination_array.shape[0] < 4:
            return None
        matrix, mask = cv2.findHomography(
            source_array.astype(np.float32),
            destination_array.astype(np.float32),
            cv2.RANSAC,
            reproj_px,
        )
        if matrix is None or mask is None:
            return None
        homography = np.asarray(matrix, dtype=np.float64)
        inlier_mask = np.asarray(mask, dtype=np.uint8).reshape(-1)
        n_inliers = int(inlier_mask.sum())
        if n_inliers < 4 or not np.all(np.isfinite(homography)):
            return None
        return HomographyResult(homography, n_inliers, inlier_mask)


class OrbTargetDetector:
    """Strategy: ORB target detector composed of a matcher and an estimator."""

    def __init__(
        self,
        reference: Image,
        config: MatcherConfig | None = None,
        tracking: TrackingConfig | None = None,
        matcher: OrbBruteForceMatcher | None = None,
        estimator: RansacHomographyEstimator | None = None,
    ) -> None:
        self._config = config or MatcherConfig()
        self._tracking = tracking or TrackingConfig()
        self._orb = cv2.ORB.create(nfeatures=self._config.n_features)
        self._reference_keypoints, self._reference_descriptors = (
            self._orb.detectAndCompute(to_gray(reference), None)
        )
        if self._reference_descriptors is None or len(self._reference_keypoints) == 0:
            raise ValueError("reference image has no ORB features")
        self._reference_corners = Quad(
            reference_corners(reference.shape[1], reference.shape[0])
        )
        self._matcher = matcher or OrbBruteForceMatcher(self._config)
        self._estimator = estimator or RansacHomographyEstimator()

    def detect(self, gray: Image) -> Detection | None:
        """Match the reference into a frame and validate the projected quad."""
        keypoints, descriptors = self._orb.detectAndCompute(gray, None)
        if descriptors is None or len(keypoints) == 0:
            return None
        matches = self._matcher.match(self._reference_descriptors, descriptors)
        if len(matches) <= self._config.min_matches:
            return None
        source = np.array(
            [self._reference_keypoints[match.queryIdx].pt for match in matches],
            dtype=np.float64,
        )
        destination = np.array(
            [keypoints[match.trainIdx].pt for match in matches], dtype=np.float64
        )
        result = self._estimator.estimate(
            source, destination, self._config.ransac_reproj_px
        )
        if result is None or result.n_inliers < self._config.min_inliers:
            return None
        projected = transform_points(result.homography, self._reference_corners.points)
        quad = Quad(projected)
        if not is_valid_quad(quad, gray.shape[1], gray.shape[0], self._tracking):
            return None
        return Detection(quad, result.homography, len(matches), result.n_inliers)
