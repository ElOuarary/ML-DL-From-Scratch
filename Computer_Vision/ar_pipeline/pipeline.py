from __future__ import annotations

import logging
import time

LOGGER = logging.getLogger(__name__)

from .detection import (
    OrbTargetDetector,
    homography_from_corners,
    reference_corners,
    to_gray,
)
from .pose import HomographyPoseEstimator
from .render import CompositeRenderer, MeshRenderer, OutlineRenderer
from .tracking import KalmanCornerFilter, NullCornerFilter
from .types import (
    AppConfig,
    CameraIntrinsics,
    CornerFilter,
    Detection,
    FrameResult,
    Image,
    Mesh,
    PoseEstimator,
    Quad,
    Renderer,
    TargetDetector,
    TrackingConfig,
    TrackState,
)


class ARPipeline:
    """Facade: detect, filter, estimate pose, render, and report."""

    def __init__(
        self,
        detector: TargetDetector,
        corner_filter: CornerFilter,
        pose_estimator: PoseEstimator,
        renderer: Renderer,
        reference_corners_quad: Quad,
        intrinsics: CameraIntrinsics | None,
        tracking: TrackingConfig,
        focal: float = 800.0,
        compare: bool = False,
    ) -> None:
        self._detector = detector
        self._filter = corner_filter
        self._pose_estimator = pose_estimator
        self._renderer = renderer
        self._reference_corners = reference_corners_quad
        self._intrinsics = intrinsics
        self._tracking = tracking
        self._focal = focal
        self._compare = compare
        self._misses = 0

    def process(self, frame: Image) -> tuple[Image, FrameResult]:
        """Run the full pipeline on one BGR frame."""
        if self._intrinsics is None:
            self._intrinsics = CameraIntrinsics.default_for(
                frame.shape[1], frame.shape[0], self._focal
            )
        start = time.perf_counter()
        detection = self._detector.detect(to_gray(frame))
        detection_ms = (time.perf_counter() - start) * 1000.0
        tracking_start = time.perf_counter()
        corners, state = self._update_tracking(detection)
        tracking_ms = (time.perf_counter() - tracking_start) * 1000.0
        annotated, pose_ms, render_ms, state, corners = self._draw(
            frame, corners, state, detection
        )
        result = FrameResult(
            state=state,
            n_matches=detection.n_matches if detection else 0,
            n_inliers=detection.n_inliers if detection else 0,
            corners_raw=detection.quad if detection else None,
            corners_filtered=corners,
            detection_ms=detection_ms,
            tracking_ms=tracking_ms,
            pose_ms=pose_ms,
            render_ms=render_ms,
        )
        return annotated, result

    def _update_tracking(
        self, detection: Detection | None
    ) -> tuple[Quad | None, TrackState]:
        """Apply the tracking state machine."""
        if detection is not None:
            self._misses = 0
            return self._filter.predict_then_correct(
                detection.quad
            ), TrackState.TRACKING
        if self._filter.initialised and self._misses < self._tracking.max_coast_frames:
            predicted = self._filter.predict()
            if predicted is not None:
                self._misses += 1
                return predicted, TrackState.COASTING
        self._filter.reset()
        self._misses = 0
        return None, TrackState.SEARCHING

    def _draw(
        self,
        frame: Image,
        corners: Quad | None,
        state: TrackState,
        detection: Detection | None,
    ) -> tuple[Image, float, float, TrackState, Quad | None]:
        """Estimate pose and render, downgrading to SEARCHING on failure."""
        if corners is None:
            return frame.copy(), 0.0, 0.0, state, None
        if self._intrinsics is None:
            raise RuntimeError("intrinsics were not initialised")
        pose_start = time.perf_counter()
        try:
            homography = homography_from_corners(self._reference_corners, corners)
            pose = self._pose_estimator.estimate(homography, self._intrinsics)
            if self._compare and detection is not None:
                raw_homography = homography_from_corners(
                    self._reference_corners, detection.quad
                )
                self._pose_estimator.estimate(raw_homography, self._intrinsics)
        except ValueError as exc:
            LOGGER.debug("pose rejected: %s", exc)
            self._filter.reset()
            self._misses = 0
            return frame.copy(), 0.0, 0.0, TrackState.SEARCHING, None
        pose_ms = (time.perf_counter() - pose_start) * 1000.0
        render_start = time.perf_counter()
        annotated = self._renderer.draw(frame, corners, pose)
        render_ms = (time.perf_counter() - render_start) * 1000.0
        return annotated, pose_ms, render_ms, state, corners


class ARAppFactory:
    """Factory: the only place that names concrete pipeline classes."""

    def __init__(self, config: AppConfig) -> None:
        self._config = config

    def build_detector(self, reference: Image) -> OrbTargetDetector:
        """Build the ORB detector for a reference image."""
        return OrbTargetDetector(reference, self._config.matcher, self._config.tracking)

    def build(
        self,
        reference: Image,
        model: Mesh | None = None,
        use_filter: bool = True,
        compare: bool = False,
        intrinsics: CameraIntrinsics | None = None,
    ) -> ARPipeline:
        """Wire a complete pipeline from configuration and assets."""
        detector = self.build_detector(reference)
        corner_filter: CornerFilter = (
            KalmanCornerFilter(self._config.kalman)
            if use_filter
            else NullCornerFilter()
        )
        renderer = self._build_renderer(reference, model)
        return ARPipeline(
            detector=detector,
            corner_filter=corner_filter,
            pose_estimator=HomographyPoseEstimator(),
            renderer=renderer,
            reference_corners_quad=Quad(
                reference_corners(reference.shape[1], reference.shape[0])
            ),
            intrinsics=intrinsics,
            tracking=self._config.tracking,
            focal=self._config.focal,
            compare=compare,
        )

    def _build_renderer(self, reference: Image, model: Mesh | None) -> Renderer:
        """Build outline, mesh, or a composite renderer."""
        renderers: list[Renderer] = []
        if self._config.render.draw_outline:
            renderers.append(OutlineRenderer(self._config.render))
        if model is not None:
            renderers.append(
                MeshRenderer(
                    self._config.render,
                    (reference.shape[1], reference.shape[0]),
                    model,
                )
            )
        if not renderers:
            raise ValueError("no renderer enabled in RenderConfig")
        return renderers[0] if len(renderers) == 1 else CompositeRenderer(renderers)
