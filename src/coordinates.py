"""Coordinate system conversions between Y-up (Octane/Softimage) and COLMAP (OpenCV).

Octane/Softimage: Right-handed, Y-up, Z-towards viewer
  X = right, Y = up, Z = towards viewer (out of screen)

COLMAP/OpenCV: Right-handed, Y-down, Z-forward
  X = right, Y = down, Z = forward (into screen)

Transform: X_colmap = X_octane, Y_colmap = -Y_octane, Z_colmap = -Z_octane
"""

import numpy as np

# Transformation matrix from Y-up to COLMAP convention
# Flips Y and Z axes
YUP_TO_COLMAP = np.array([
    [1.0,  0.0,  0.0],
    [0.0, -1.0,  0.0],
    [0.0,  0.0, -1.0],
], dtype=np.float64)

COLMAP_TO_YUP = YUP_TO_COLMAP.T  # Same matrix (it's its own inverse)


def points_yup_to_colmap(points: np.ndarray) -> np.ndarray:
    """Convert point positions from Y-up to COLMAP convention.

    Args:
        points: (N, 3) array of XYZ positions in Y-up space.

    Returns:
        (N, 3) array in COLMAP space.
    """
    return points @ YUP_TO_COLMAP.T


def points_colmap_to_yup(points: np.ndarray) -> np.ndarray:
    """Convert point positions from COLMAP to Y-up convention."""
    return points @ COLMAP_TO_YUP.T


def camera_pose_yup_to_colmap(rotation_matrix: np.ndarray,
                                translation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert a camera pose from Y-up to COLMAP convention.

    In COLMAP, the camera extrinsics transform world points to camera space:
      p_cam = R * p_world + t

    Args:
        rotation_matrix: (3, 3) rotation matrix (world-to-camera) in Y-up space.
        translation: (3,) translation vector in Y-up space.

    Returns:
        (R_colmap, t_colmap) in COLMAP convention.
    """
    M = YUP_TO_COLMAP
    R_colmap = rotation_matrix @ M.T
    t_colmap = M @ translation
    return R_colmap, t_colmap


def world_matrix_to_colmap_extrinsics(world_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert a 4x4 camera world matrix (Y-up) to COLMAP extrinsics.

    The world matrix places the camera in world space.
    COLMAP needs the inverse: world-to-camera transform.

    Args:
        world_matrix: (4, 4) camera-to-world matrix in Y-up space.

    Returns:
        (R, t) where R is (3,3) rotation and t is (3,) translation,
        both in COLMAP convention.
    """
    # Invert to get world-to-camera
    cam_to_world = world_matrix[:3, :3]
    cam_position = world_matrix[:3, 3]

    # World-to-camera rotation and translation
    R_w2c = cam_to_world.T
    t_w2c = -R_w2c @ cam_position

    # Apply coordinate system change
    M = YUP_TO_COLMAP
    R_colmap = M @ R_w2c @ M.T
    t_colmap = M @ t_w2c

    return R_colmap.astype(np.float64), t_colmap.astype(np.float64)


def rotation_matrix_to_quaternion(R: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to quaternion (w, x, y, z).

    Uses the Shepperd method for numerical stability.
    """
    trace = np.trace(R)

    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s

    q = np.array([w, x, y, z], dtype=np.float64)
    return q / np.linalg.norm(q)


def quaternion_to_rotation_matrix(q: np.ndarray) -> np.ndarray:
    """Convert quaternion (w, x, y, z) to 3x3 rotation matrix."""
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - w*z),     2*(x*z + w*y)],
        [2*(x*y + w*z),     1 - 2*(x*x + z*z), 2*(y*z - w*x)],
        [2*(x*z - w*y),     2*(y*z + w*x),     1 - 2*(x*x + y*y)],
    ], dtype=np.float64)
