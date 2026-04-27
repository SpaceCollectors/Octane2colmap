"""Export cameras (and optional geometry) to USD ASCII (.usda) format.

Pure Python — no external dependencies. Writes text-based USDA files
that can be opened in Blender, Houdini, Maya, Omniverse, etc.
"""

import math
import numpy as np
from src.camera_loader import Camera


def _matrix_to_usd(mat: np.ndarray) -> str:
    """Convert a 4x4 numpy matrix to USD row-major tuple-of-tuples string.

    USD uses row-vector convention (post-multiply), which is the transpose
    of our column-vector (OpenGL-style) camera-to-world matrices.
    """
    m = mat.T  # transpose: column-major -> row-major for USD
    rows = []
    for r in range(4):
        vals = ", ".join(f"{m[r, c]:.8g}" for c in range(4))
        rows.append(f"({vals})")
    return "( " + ", ".join(rows) + " )"


def _indent(text: str, level: int) -> str:
    return "\n".join(("    " * level) + line for line in text.split("\n"))


def write_cameras_usda(
    filepath: str,
    cameras: list[Camera],
    render_width: int = 1024,
    render_height: int = 1024,
    extra_geometry: str = "",
    fps: float = 24.0,
):
    """Write cameras as a single animated camera to a .usda file.

    Each camera becomes one keyframe. The animation spans frames 1..N
    at the given fps.

    Args:
        filepath: Output .usda path.
        cameras: List of Camera objects (Y-up world matrices).
        render_width: Render width for computing horizontal aperture.
        render_height: Render height for computing vertical aperture.
        extra_geometry: Additional USD prim definitions to include (raw USDA text).
        fps: Frames per second for the animation timeline.
    """
    n = len(cameras)
    start_frame = 1
    end_frame = n

    lines = []
    lines.append('#usda 1.0')
    lines.append('(')
    lines.append('    defaultPrim = "World"')
    lines.append('    upAxis = "Y"')
    lines.append('    metersPerUnit = 1.0')
    lines.append(f'    startTimeCode = {start_frame}')
    lines.append(f'    endTimeCode = {end_frame}')
    lines.append(f'    timeCodesPerSecond = {fps}')
    lines.append(')')
    lines.append('')
    lines.append('def Xform "World"')
    lines.append('{')

    if extra_geometry:
        lines.append(_indent(extra_geometry, 1))
        lines.append('')

    cam0 = cameras[0]

    # Check if lens properties vary across cameras
    lens_varies = any(
        c.focal_length != cam0.focal_length or
        c.sensor_width != cam0.sensor_width or
        c.sensor_height != cam0.sensor_height
        for c in cameras
    )

    lines.append('    def Camera "Camera"')
    lines.append('    {')
    lines.append(f'        float2 clippingRange = ({cam0.near_clip}, {cam0.far_clip})')

    if lens_varies:
        # Animate focal length and aperture per frame
        lines.append('        float focalLength.timeSamples = {')
        for i, cam in enumerate(cameras):
            comma = "," if i < n - 1 else ""
            lines.append(f'            {start_frame + i}: {cam.focal_length}{comma}')
        lines.append('        }')

        lines.append('        float horizontalAperture.timeSamples = {')
        for i, cam in enumerate(cameras):
            comma = "," if i < n - 1 else ""
            lines.append(f'            {start_frame + i}: {cam.sensor_width}{comma}')
        lines.append('        }')

        lines.append('        float verticalAperture.timeSamples = {')
        for i, cam in enumerate(cameras):
            comma = "," if i < n - 1 else ""
            lines.append(f'            {start_frame + i}: {cam.sensor_height}{comma}')
        lines.append('        }')
    else:
        lines.append(f'        float focalLength = {cam0.focal_length}')
        lines.append(f'        float horizontalAperture = {cam0.sensor_width}')
        lines.append(f'        float verticalAperture = {cam0.sensor_height}')

    # Per-frame transform
    lines.append('        matrix4d xformOp:transform.timeSamples = {')
    for i, cam in enumerate(cameras):
        frame = start_frame + i
        xform_str = _matrix_to_usd(cam.world_matrix)
        comma = "," if i < n - 1 else ""
        lines.append(f'            {frame}: {xform_str}{comma}')
    lines.append('        }')

    lines.append('        uniform token[] xformOpOrder = ["xformOp:transform"]')
    lines.append('    }')
    lines.append('}')
    lines.append('')

    with open(filepath, 'w') as f:
        f.write("\n".join(lines))


def make_cube_usda(center: tuple = (0, 0, 0), size: float = 1.0) -> str:
    """Generate USDA snippet for a cube mesh centered at `center`."""
    cx, cy, cz = center
    s = size / 2.0

    # 8 vertices of an axis-aligned cube
    verts = [
        (cx - s, cy - s, cz - s),
        (cx + s, cy - s, cz - s),
        (cx + s, cy + s, cz - s),
        (cx - s, cy + s, cz - s),
        (cx - s, cy - s, cz + s),
        (cx + s, cy - s, cz + s),
        (cx + s, cy + s, cz + s),
        (cx - s, cy + s, cz + s),
    ]

    # 6 faces, each 4 verts (counter-clockwise from outside)
    faces = [
        (0, 3, 2, 1),  # -Z
        (4, 5, 6, 7),  # +Z
        (0, 1, 5, 4),  # -Y
        (2, 3, 7, 6),  # +Y
        (0, 4, 7, 3),  # -X
        (1, 2, 6, 5),  # +X
    ]

    verts_str = ", ".join(f"({v[0]}, {v[1]}, {v[2]})" for v in verts)
    face_counts = ", ".join("4" for _ in faces)
    face_indices = ", ".join(", ".join(str(i) for i in f) for f in faces)

    return (
        f'def Mesh "Cube"\n'
        f'{{\n'
        f'    point3f[] points = [{verts_str}]\n'
        f'    int[] faceVertexCounts = [{face_counts}]\n'
        f'    int[] faceVertexIndices = [{face_indices}]\n'
        f'}}'
    )


