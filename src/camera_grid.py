"""Generate camera arrays: cubic lattice (cubemap) and sphere."""

import math
import numpy as np
from src.camera_loader import Camera


# Cubemap face directions and up vectors (Y-up coordinate system)
# Each face: (name_suffix, forward_direction, up_direction)
CUBEMAP_FACES = [
    ("_pX", np.array([1, 0, 0]),  np.array([0, 1, 0])),   # Right
    ("_nX", np.array([-1, 0, 0]), np.array([0, 1, 0])),   # Left
    ("_pY", np.array([0, 1, 0]),  np.array([0, 0, -1])),  # Up
    ("_nY", np.array([0, -1, 0]), np.array([0, 0, 1])),   # Down
    ("_pZ", np.array([0, 0, 1]),  np.array([0, 1, 0])),   # Front
    ("_nZ", np.array([0, 0, -1]), np.array([0, 1, 0])),   # Back
]

# Cubemap cameras use 90 degree FOV
# For a 36mm sensor width, focal_length = sensor_width / (2 * tan(45°)) = 18mm
CUBEMAP_FOCAL_LENGTH = 18.0
CUBEMAP_SENSOR_SIZE = 36.0


def _look_at_matrix(position: np.ndarray, forward: np.ndarray,
                    up: np.ndarray) -> np.ndarray:
    """Build a 4x4 camera-to-world matrix from position, forward, and up vectors.

    Camera convention: -Z is forward (looking direction), Y is up, X is right.
    """
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, up)
    right = right / np.linalg.norm(right)
    up_corrected = np.cross(right, forward)

    # Camera-to-world: columns are right, up, -forward (camera looks along -Z)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, 0] = right
    mat[:3, 1] = up_corrected
    mat[:3, 2] = -forward  # Camera looks along -Z, so -Z = forward direction
    mat[:3, 3] = position

    return mat


def generate_camera_grid(
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    spacing: float = None,
    subdivisions: tuple[int, int, int] = None,
    sensor_width: float = CUBEMAP_SENSOR_SIZE,
    sensor_height: float = CUBEMAP_SENSOR_SIZE,
    focal_length: float = CUBEMAP_FOCAL_LENGTH,
) -> list[Camera]:
    """Generate a 3D cubic lattice of cubemap cameras (6 directions per node).

    Specify either spacing or subdivisions (X, Y, Z). If both are given,
    subdivisions takes priority.

    Args:
        bbox_min: (3,) minimum corner of the working volume (Y-up).
        bbox_max: (3,) maximum corner of the working volume (Y-up).
        spacing: Distance between grid points.
        subdivisions: (nx, ny, nz) number of divisions per axis.
        sensor_width: Sensor width in mm (default: 36mm for 90° FOV cubemap).
        sensor_height: Sensor height in mm (default: 36mm for square cubemap).
        focal_length: Focal length in mm (default: 18mm for 90° FOV with 36mm sensor).

    Returns:
        List of Camera objects (6 per grid node).
    """
    bbox_min = np.asarray(bbox_min, dtype=np.float64)
    bbox_max = np.asarray(bbox_max, dtype=np.float64)

    if subdivisions is not None:
        nx, ny, nz = subdivisions
        x_range = np.linspace(bbox_min[0], bbox_max[0], max(nx, 1))
        y_range = np.linspace(bbox_min[1], bbox_max[1], max(ny, 1))
        z_range = np.linspace(bbox_min[2], bbox_max[2], max(nz, 1))
    elif spacing is not None:
        x_range = np.arange(bbox_min[0], bbox_max[0] + spacing * 0.5, spacing)
        y_range = np.arange(bbox_min[1], bbox_max[1] + spacing * 0.5, spacing)
        z_range = np.arange(bbox_min[2], bbox_max[2] + spacing * 0.5, spacing)
    else:
        raise ValueError("Either spacing or subdivisions must be provided")

    cameras = []
    grid_idx = 0

    for x in x_range:
        for y in y_range:
            for z in z_range:
                position = np.array([x, y, z], dtype=np.float64)

                for suffix, forward, up in CUBEMAP_FACES:
                    name = f"grid_{grid_idx + 1:04d}{suffix}"
                    world_matrix = _look_at_matrix(position, forward, up)

                    cam = Camera(
                        name=name,
                        world_matrix=world_matrix,
                        focal_length=focal_length,
                        sensor_width=sensor_width,
                        sensor_height=sensor_height,
                    )
                    cameras.append(cam)

                grid_idx += 1

    return cameras


def generate_sphere_cameras(
    count: int,
    radius: float = 5.0,
    center: tuple = (0, 0, 0),
    focal_length: float = 35.0,
    sensor_width: float = 36.0,
    sensor_height: float = 24.0,
) -> list[Camera]:
    """Generate cameras on a sphere surface, all pointing at center.

    Uses Fibonacci sphere (golden spiral) for near-uniform distribution.

    Args:
        count: Number of cameras.
        radius: Sphere radius.
        center: (x, y, z) center point the cameras look at (Y-up).
        focal_length: Focal length in mm.
        sensor_width: Sensor width in mm.
        sensor_height: Sensor height in mm.

    Returns:
        List of Camera objects.
    """
    cx, cy, cz = center
    golden_ratio = (1.0 + math.sqrt(5.0)) / 2.0
    cameras = []

    for i in range(count):
        # Fibonacci sphere distribution
        theta = 2.0 * math.pi * i / golden_ratio  # azimuth
        phi = math.acos(1.0 - 2.0 * (i + 0.5) / count)  # polar (0=top, pi=bottom)

        # Spherical to cartesian (Y-up)
        x = cx + radius * math.sin(phi) * math.cos(theta)
        y = cy + radius * math.cos(phi)
        z = cz + radius * math.sin(phi) * math.sin(theta)

        position = np.array([x, y, z], dtype=np.float64)
        target = np.array([cx, cy, cz], dtype=np.float64)
        forward = target - position
        forward /= np.linalg.norm(forward)

        # For cameras near the poles, forward ~ (0,±1,0), so we pick a different up hint
        if abs(forward[1]) > 0.99:
            up_hint = np.array([0, 0, -1], dtype=np.float64)
        else:
            up_hint = np.array([0, 1, 0], dtype=np.float64)

        world_matrix = _look_at_matrix(position, forward, up_hint)

        cam = Camera(
            name=f"sphere_{i + 1:04d}",
            world_matrix=world_matrix,
            focal_length=focal_length,
            sensor_width=sensor_width,
            sensor_height=sensor_height,
        )
        cameras.append(cam)

    return cameras
