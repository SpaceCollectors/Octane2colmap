"""Blender script: Import cameras from JSON and export as Alembic (.abc).

Usage (command line):
    blender --background --python blender_import_cameras.py -- cameras.json output.abc

Usage (inside Blender):
    Modify the paths at the bottom and run from the Text Editor.

Reads Y-up camera JSON (from our app) and converts back to Blender's Z-up
before creating the camera objects and exporting to Alembic.
"""

import bpy
import json
import sys
import math
from mathutils import Matrix


# Y-up to Blender Z-up (inverse of export transform)
YUP_TO_BLENDER = Matrix((
    (1, 0, 0, 0),
    (0, 0, -1, 0),
    (0, 1, 0, 0),
    (0, 0, 0, 1),
))


def clear_scene():
    """Remove all objects from the scene."""
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)


def import_cameras(json_path: str, abc_path: str):
    clear_scene()

    with open(json_path, 'r') as f:
        data = json.load(f)

    for cam_data in data['cameras']:
        # Create camera data block
        cam = bpy.data.cameras.new(name=cam_data['name'])
        cam.lens = cam_data['focal_length']
        cam.sensor_width = cam_data.get('sensor_width', 36.0)
        cam.clip_start = cam_data.get('near_clip', 0.1)
        cam.clip_end = cam_data.get('far_clip', 1000.0)

        # Create camera object
        obj = bpy.data.objects.new(cam_data['name'], cam)
        bpy.context.scene.collection.objects.link(obj)

        # Set world matrix (convert from Y-up back to Blender Z-up)
        yup_matrix = Matrix(cam_data['world_matrix'])
        obj.matrix_world = YUP_TO_BLENDER @ yup_matrix

    # Select all cameras for export
    bpy.ops.object.select_all(action='SELECT')

    # Export Alembic
    bpy.ops.wm.alembic_export(
        filepath=abc_path,
        selected=True,
        start=bpy.context.scene.frame_start,
        end=bpy.context.scene.frame_end,
    )

    print(f"Imported {len(data['cameras'])} cameras and exported to {abc_path}")


if __name__ == '__main__':
    argv = sys.argv
    if '--' in argv:
        args = argv[argv.index('--') + 1:]
        if len(args) >= 2:
            json_path = args[0]
            abc_path = args[1]
        else:
            print("Usage: blender --background --python blender_import_cameras.py -- cameras.json output.abc")
            sys.exit(1)
    else:
        # Default paths for running inside Blender text editor
        json_path = 'cameras.json'
        abc_path = 'output.abc'

    import_cameras(json_path, abc_path)
