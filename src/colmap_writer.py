"""Write COLMAP text format dataset (cameras.txt, images.txt, points3D.txt)."""

import os
import numpy as np
from src.camera_loader import Camera
from src.coordinates import (
    points_yup_to_colmap,
    world_matrix_to_colmap_extrinsics,
    rotation_matrix_to_quaternion,
)


def write_colmap_dataset(
    output_dir: str,
    cameras: list[Camera],
    render_width: int,
    render_height: int,
    positions: np.ndarray | None = None,
    colors: np.ndarray | None = None,
    pixel_coords: np.ndarray | None = None,
    image_names: list[str] | None = None,
    camera_image_map: dict[int, int] | None = None,
):
    """Write a complete COLMAP text-format dataset.

    Args:
        output_dir: Root output directory. Creates sparse/0/ inside it.
        cameras: List of Camera objects (Y-up space).
        render_width: Render width in pixels.
        render_height: Render height in pixels.
        positions: (N, 3) point positions in Y-up space. None to skip points.
        colors: (N, 3) uint8 RGB colors. None to skip points.
        pixel_coords: (N, 2) pixel coordinates (row, col). None to skip tracks.
        image_names: List of image filenames corresponding to each camera.
        camera_image_map: Maps point index to camera index for track info.
    """
    sparse_dir = os.path.join(output_dir, "sparse", "0")
    os.makedirs(sparse_dir, exist_ok=True)

    # Also create images directory placeholder
    images_dir = os.path.join(output_dir, "images")
    os.makedirs(images_dir, exist_ok=True)

    _write_cameras_txt(sparse_dir, cameras, render_width, render_height)
    _write_images_txt(sparse_dir, cameras, render_width, render_height, image_names)

    if positions is not None and colors is not None:
        _write_points3d_txt(sparse_dir, positions, colors, pixel_coords, camera_image_map)
    else:
        # Write empty points file
        with open(os.path.join(sparse_dir, "points3D.txt"), 'w') as f:
            f.write("# 3D point list with one line of data per point:\n")
            f.write("#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
            f.write(f"# Number of points: 0\n")


def _write_cameras_txt(sparse_dir: str, cameras: list[Camera],
                       render_width: int, render_height: int):
    """Write cameras.txt with PINHOLE model."""
    filepath = os.path.join(sparse_dir, "cameras.txt")
    with open(filepath, 'w') as f:
        f.write("# Camera list with one line of data per camera:\n")
        f.write("#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        f.write(f"# Number of cameras: {len(cameras)}\n")

        for i, cam in enumerate(cameras):
            camera_id = i + 1
            fx, fy, cx, cy = cam.compute_intrinsics(render_width, render_height)
            # PINHOLE model: fx, fy, cx, cy
            f.write(f"{camera_id} PINHOLE {render_width} {render_height} "
                    f"{fx:.6f} {fy:.6f} {cx:.6f} {cy:.6f}\n")


def _write_images_txt(sparse_dir: str, cameras: list[Camera],
                      render_width: int, render_height: int,
                      image_names: list[str] | None = None):
    """Write images.txt with camera extrinsics."""
    filepath = os.path.join(sparse_dir, "images.txt")
    with open(filepath, 'w') as f:
        f.write("# Image list with two lines of data per image:\n")
        f.write("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        f.write("#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
        f.write(f"# Number of images: {len(cameras)}\n")

        for i, cam in enumerate(cameras):
            image_id = i + 1
            camera_id = i + 1

            # Convert Y-up world matrix to COLMAP extrinsics
            R, t = world_matrix_to_colmap_extrinsics(cam.world_matrix)
            q = rotation_matrix_to_quaternion(R)  # (w, x, y, z)

            if image_names and i < len(image_names):
                name = image_names[i]
            else:
                name = f"{cam.name}.png"

            f.write(f"{image_id} {q[0]:.8f} {q[1]:.8f} {q[2]:.8f} {q[3]:.8f} "
                    f"{t[0]:.8f} {t[1]:.8f} {t[2]:.8f} {camera_id} {name}\n")
            # Empty points2D line (no feature matches)
            f.write("\n")


def _write_points3d_txt(sparse_dir: str, positions: np.ndarray,
                        colors: np.ndarray, pixel_coords: np.ndarray | None = None,
                        camera_image_map: dict[int, int] | None = None):
    """Write points3D.txt with colored 3D points."""
    # Convert positions from Y-up to COLMAP space
    positions_colmap = points_yup_to_colmap(positions)

    filepath = os.path.join(sparse_dir, "points3D.txt")
    n_points = len(positions_colmap)

    with open(filepath, 'w') as f:
        f.write("# 3D point list with one line of data per point:\n")
        f.write("#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
        f.write(f"# Number of points: {n_points}\n")

        for i in range(n_points):
            point_id = i + 1
            x, y, z = positions_colmap[i]
            r, g, b = int(colors[i, 0]), int(colors[i, 1]), int(colors[i, 2])
            error = 0.0

            # Track info: which image and pixel this point came from
            track_str = ""
            if camera_image_map and i in camera_image_map:
                img_id = camera_image_map[i] + 1  # 1-indexed
                if pixel_coords is not None:
                    row, col = pixel_coords[i]
                    point2d_idx = row * 1000 + col  # Simplified index
                    track_str = f" {img_id} {point2d_idx}"

            f.write(f"{point_id} {x:.6f} {y:.6f} {z:.6f} {r} {g} {b} {error:.4f}{track_str}\n")

    print(f"Wrote {n_points} points to {filepath}")
