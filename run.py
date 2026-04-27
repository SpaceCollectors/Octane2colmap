"""CLI entry point for Octane2COLMAP pipeline."""

import argparse
import glob
import os
import sys
import numpy as np

from src.image_reader import extract_points
from src.camera_loader import load_cameras_json, save_cameras_json
from src.camera_grid import generate_camera_grid
from src.obj_loader import load_obj, compute_bounding_box
from src.colmap_writer import write_colmap_dataset


def cmd_export(args):
    """Export COLMAP dataset from renders + camera JSON."""
    print("=== Octane2COLMAP Export ===")

    # Load cameras
    cameras = load_cameras_json(args.cameras_json)
    print(f"Loaded {len(cameras)} cameras")

    # Load and merge point clouds from all render pairs
    all_positions = []
    all_colors = []
    all_pixel_coords = []
    camera_image_map = {}

    position_files = sorted(glob.glob(args.position_exr))
    beauty_files = sorted(glob.glob(args.beauty))

    if len(position_files) != len(beauty_files):
        print(f"Warning: {len(position_files)} position files vs {len(beauty_files)} beauty files")

    n_pairs = min(len(position_files), len(beauty_files))
    if n_pairs == 0:
        print("No render pairs found. Exporting cameras only.")

    image_names = []
    for i in range(n_pairs):
        print(f"  Reading pair {i+1}/{n_pairs}: {os.path.basename(position_files[i])}")
        positions, colors, pixel_coords = extract_points(
            position_files[i], beauty_files[i], subsample=args.subsample
        )
        # Map points to their source camera
        offset = len(all_positions[0]) if all_positions else 0
        for j in range(len(positions)):
            camera_image_map[offset + j] = i

        all_positions.append(positions)
        all_colors.append(colors)
        all_pixel_coords.append(pixel_coords)
        image_names.append(os.path.basename(beauty_files[i]))

    if all_positions:
        positions = np.concatenate(all_positions, axis=0)
        colors = np.concatenate(all_colors, axis=0)
        pixel_coords = np.concatenate(all_pixel_coords, axis=0)
        print(f"Total points: {len(positions)}")
    else:
        positions = None
        colors = None
        pixel_coords = None

    # Write COLMAP dataset
    write_colmap_dataset(
        output_dir=args.output_dir,
        cameras=cameras,
        render_width=args.render_width,
        render_height=args.render_height,
        positions=positions,
        colors=colors,
        pixel_coords=pixel_coords,
        image_names=image_names if image_names else None,
        camera_image_map=camera_image_map if camera_image_map else None,
    )

    print(f"COLMAP dataset written to {args.output_dir}")


def cmd_generate_grid(args):
    """Generate cubemap camera grid from OBJ bounding volume."""
    print("=== Camera Grid Generation ===")

    vertices, faces = load_obj(args.obj)
    print(f"Loaded OBJ: {len(vertices)} vertices")

    if args.bbox_min and args.bbox_max:
        bbox_min = np.array(args.bbox_min, dtype=np.float64)
        bbox_max = np.array(args.bbox_max, dtype=np.float64)
    else:
        bbox_min, bbox_max = compute_bounding_box(vertices, padding=args.padding)

    print(f"Working volume: {bbox_min} to {bbox_max}")

    cameras = generate_camera_grid(bbox_min, bbox_max, spacing=args.spacing)

    save_cameras_json(cameras, args.output)
    print(f"Saved {len(cameras)} cameras to {args.output}")


def main():
    parser = argparse.ArgumentParser(description="Octane2COLMAP - Create COLMAP datasets from Octane renders")
    subparsers = parser.add_subparsers(dest='command', help='Command to run')

    # Export command
    export_parser = subparsers.add_parser('export', help='Export COLMAP dataset')
    export_parser.add_argument('--position_exr', required=True,
                               help='Glob pattern for position pass EXR files')
    export_parser.add_argument('--beauty', required=True,
                               help='Glob pattern for beauty pass images')
    export_parser.add_argument('--cameras_json', required=True,
                               help='Path to cameras JSON file')
    export_parser.add_argument('--output_dir', required=True,
                               help='Output COLMAP dataset directory')
    export_parser.add_argument('--render_width', type=int, required=True,
                               help='Render width in pixels')
    export_parser.add_argument('--render_height', type=int, required=True,
                               help='Render height in pixels')
    export_parser.add_argument('--subsample', type=int, default=1,
                               help='Point subsampling factor (default: 1 = all)')

    # Grid generation command
    grid_parser = subparsers.add_parser('grid', help='Generate cubemap camera grid from OBJ')
    grid_parser.add_argument('--obj', required=True, help='Path to OBJ file')
    grid_parser.add_argument('--spacing', type=float, required=True,
                             help='Grid spacing between camera positions')
    grid_parser.add_argument('--output', default='cameras.json',
                             help='Output cameras JSON path')
    grid_parser.add_argument('--padding', type=float, default=0.1,
                             help='Bounding box padding fraction (default: 0.1)')
    grid_parser.add_argument('--bbox_min', type=float, nargs=3, default=None,
                             help='Custom volume min (X Y Z), overrides OBJ bbox')
    grid_parser.add_argument('--bbox_max', type=float, nargs=3, default=None,
                             help='Custom volume max (X Y Z), overrides OBJ bbox')

    args = parser.parse_args()

    if args.command == 'export':
        cmd_export(args)
    elif args.command == 'grid':
        cmd_generate_grid(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
