"""Load OBJ meshes for reference geometry and bounding box computation."""

import numpy as np
from pathlib import Path


def load_obj(filepath: str) -> tuple[np.ndarray, np.ndarray | None]:
    """Load vertices and faces from an OBJ file.

    Args:
        filepath: Path to the OBJ file.

    Returns:
        vertices: (N, 3) float64 array of vertex positions (Y-up).
        faces: (M, 3) int32 array of triangle face indices, or None if no faces.
    """
    vertices = []
    faces = []

    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue

            parts = line.split()
            if parts[0] == 'v' and len(parts) >= 4:
                vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif parts[0] == 'f':
                # Parse face indices (OBJ is 1-indexed, may have v/vt/vn format)
                face_verts = []
                for p in parts[1:]:
                    idx = int(p.split('/')[0]) - 1  # Convert to 0-indexed
                    face_verts.append(idx)
                # Triangulate if needed (fan triangulation)
                for i in range(1, len(face_verts) - 1):
                    faces.append([face_verts[0], face_verts[i], face_verts[i + 1]])

    if not vertices:
        raise ValueError(f"No vertices found in {filepath}")

    verts = np.array(vertices, dtype=np.float64)
    face_arr = np.array(faces, dtype=np.int32) if faces else None

    return verts, face_arr


def compute_bounding_box(vertices: np.ndarray,
                         padding: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Compute axis-aligned bounding box with optional padding.

    Args:
        vertices: (N, 3) vertex positions.
        padding: Fraction of bbox size to add as padding (0.1 = 10%).

    Returns:
        bbox_min: (3,) minimum corner.
        bbox_max: (3,) maximum corner.
    """
    bbox_min = vertices.min(axis=0)
    bbox_max = vertices.max(axis=0)

    extent = bbox_max - bbox_min
    pad = extent * padding
    bbox_min -= pad
    bbox_max += pad

    return bbox_min, bbox_max
