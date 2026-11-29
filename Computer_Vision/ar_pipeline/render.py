from __future__ import annotations

import logging
from collections.abc import Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

LOGGER = logging.getLogger(__name__)

from .types import FloatArray, Image, Mesh, Pose, Quad, RenderConfig, Renderer


class OutlineRenderer:
    """Strategy: draw the projected reference outline."""

    def __init__(self, config: RenderConfig) -> None:
        self._config = config

    def draw(self, frame: Image, corners: Quad, pose: Pose) -> Image:
        """Return a copy of the frame with the quad outline drawn."""
        output = frame.copy()
        polygon = corners.as_int().reshape(-1, 1, 2)
        cv2.polylines(
            output,
            [polygon],
            True,
            self._config.outline_color,
            self._config.outline_thickness,
            lineType=cv2.LINE_AA,
        )
        return output


class MeshRenderer:
    """Strategy: draw a triangulated mesh with painter's ordering."""

    def __init__(
        self,
        config: RenderConfig,
        reference_size: tuple[int, int],
        mesh: Mesh,
    ) -> None:
        self._config = config
        self._reference_width = float(reference_size[0])
        self._reference_height = float(reference_size[1])
        self._mesh = mesh

    def plane_vertices(self, mesh: Mesh) -> FloatArray:
        """Scale, rotate into the plane frame, and move to the card centre."""
        scaled = mesh.vertices * self._config.scale
        plane = scaled @ self._config.model_to_plane_array.T
        plane[:, 0] += self._reference_width / 2.0
        plane[:, 1] += self._reference_height / 2.0
        return plane

    def project(
        self, points_plane: FloatArray, pose: Pose
    ) -> tuple[FloatArray, FloatArray]:
        """Project plane points and return (pixels, camera depth)."""
        points = np.asarray(points_plane, dtype=np.float64)
        homogeneous = points @ pose.projection[:, :3].T + pose.projection[:, 3]
        depth = homogeneous[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            pixels = homogeneous[:, :2] / depth[:, None]
        return pixels, depth

    def draw(self, frame: Image, corners: Quad, pose: Pose) -> Image:
        """Draw visible triangles from far to near."""
        output = frame.copy()
        mesh = self._mesh
        pixels, depth = self.project(self.plane_vertices(mesh), pose)
        order = []
        for face_index, face in enumerate(mesh.faces):
            face_depth = float(np.mean(depth[list(face)]))
            if np.all(depth[list(face)] > 1e-6):
                order.append((face_depth, face_index))
        order.sort(reverse=True)
        for _, face_index in order:
            face = mesh.faces[face_index]
            polygon = np.round(pixels[list(face)]).astype(np.int32)
            colour = (
                mesh.colors[face_index]
                if mesh.colors is not None
                else self._config.default_color
            )
            cv2.fillConvexPoly(output, polygon, colour, lineType=cv2.LINE_8)
        return output


class CompositeRenderer:
    """Composite pattern: draw several renderers in order."""

    def __init__(self, renderers: Sequence[Renderer]) -> None:
        self._renderers = tuple(renderers)

    def draw(self, frame: Image, corners: Quad, pose: Pose) -> Image:
        """Apply each child renderer in sequence."""
        output = frame
        for renderer in self._renderers:
            output = renderer.draw(output, corners, pose)
        return output
