from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np

LOGGER = logging.getLogger(__name__)

from .types import Mesh


class ObjMeshLoader:
    """Plain loader: parse Wavefront OBJ vertices and faces without OpenGL."""

    def load(self, path: str | Path) -> Mesh:
        """Load and triangulate an OBJ file."""
        return self.loads(Path(path).read_text(encoding="utf-8"))

    def loads(self, text: str) -> Mesh:
        """Load and triangulate OBJ text."""
        vertices: list[list[float]] = []
        faces: list[tuple[int, int, int]] = []
        for line_number, raw_line in enumerate(text.splitlines(), start=1):
            line = raw_line.split("#", 1)[0].strip()
            if not line:
                continue
            parts = line.split()
            if parts[0] == "v":
                vertices.append(self._parse_vertex(parts, line_number))
            elif parts[0] == "f":
                faces.extend(self._parse_face(parts, len(vertices), line_number))
        if not vertices or not faces:
            raise ValueError("OBJ must contain at least one vertex and one face")
        return Mesh(np.asarray(vertices, dtype=np.float64), tuple(faces))

    def _parse_vertex(self, parts: Sequence[str], line_number: int) -> list[float]:
        """Parse one ``v x y z`` line."""
        if len(parts) < 4:
            raise ValueError(f"line {line_number}: vertex needs three coordinates")
        try:
            return [float(parts[1]), float(parts[2]), float(parts[3])]
        except ValueError as exc:
            raise ValueError(f"line {line_number}: invalid vertex coordinate") from exc

    def _parse_face(
        self, parts: Sequence[str], vertex_count: int, line_number: int
    ) -> list[tuple[int, int, int]]:
        """Parse one face and fan-triangulate it."""
        if len(parts) < 4:
            raise ValueError(f"line {line_number}: face needs at least three vertices")
        indices = [
            self._parse_index(token, vertex_count, line_number) for token in parts[1:]
        ]
        return [
            (indices[0], indices[index], indices[index + 1])
            for index in range(1, len(indices) - 1)
        ]

    def _parse_index(self, token: str, vertex_count: int, line_number: int) -> int:
        """Parse ``v``, ``v/vt``, ``v//vn`` or ``v/vt/vn`` and resolve negatives."""
        try:
            raw_index = int(token.split("/", 1)[0])
        except ValueError as exc:
            raise ValueError(f"line {line_number}: invalid face index") from exc
        if raw_index == 0:
            raise ValueError(f"line {line_number}: OBJ indices are one-based")
        index = raw_index - 1 if raw_index > 0 else vertex_count + raw_index
        if index < 0 or index >= vertex_count:
            raise ValueError(f"line {line_number}: face index out of range")
        return index


def cube_obj_text(size: float = 40.0) -> str:
    """Return OBJ text for an axis-aligned cube."""
    lines = [
        f"v {-size} {-size} {-size}",
        f"v {size} {-size} {-size}",
        f"v {size} {size} {-size}",
        f"v {-size} {size} {-size}",
        f"v {-size} {-size} {size}",
        f"v {size} {-size} {size}",
        f"v {size} {size} {size}",
        f"v {-size} {size} {size}",
        "f 1 2 3 4",
        "f 5 8 7 6",
        "f 1 5 6 2",
        "f 2 6 7 3",
        "f 3 7 8 4",
        "f 5 1 4 8",
    ]
    return "\n".join(lines) + "\n"


def pyramid_obj_text(size: float = 40.0) -> str:
    """Return OBJ text for an asymmetric pyramid."""
    lines = [
        f"v {-size} {-size} 0",
        f"v {size} {-size} 0",
        f"v {size} {size} 0",
        f"v {-size} {size} 0",
        f"v {size * 0.25} {size * 0.4} {size * 1.5}",
        "f 1 2 5",
        "f 2 3 5",
        "f 3 4 5",
        "f 4 1 5",
        "f 1 4 3",
        "f 1 3 2",
    ]
    return "\n".join(lines) + "\n"
