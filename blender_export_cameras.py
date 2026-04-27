"""Blender Addon: Octane2COLMAP Camera Exporter

Install via Edit > Preferences > Add-ons > Install... and select this file.
A panel appears in the 3D Viewport sidebar (N-panel) under the 'Octane2COLMAP' tab.

Exports selected cameras (or all cameras) to a JSON file in Y-up coordinates
for use with the Octane2COLMAP pipeline.
"""

bl_info = {
    "name": "Octane2COLMAP Camera Exporter",
    "author": "Octane2COLMAP",
    "version": (1, 0, 0),
    "blender": (3, 0, 0),
    "location": "3D Viewport > Sidebar > Octane2COLMAP",
    "description": "Export cameras to JSON (Y-up) for Octane2COLMAP pipeline",
    "category": "Import-Export",
}

import bpy
import json
from bpy.props import StringProperty, BoolProperty, EnumProperty
from bpy_extras.io_utils import ExportHelper
from mathutils import Matrix


# Blender Z-up to Y-up conversion
BLENDER_TO_YUP = Matrix((
    (1, 0, 0, 0),
    (0, 0, 1, 0),
    (0, -1, 0, 0),
    (0, 0, 0, 1),
))


def gather_cameras(context, selected_only):
    """Collect camera objects from the scene."""
    if selected_only:
        return [obj for obj in context.selected_objects if obj.type == 'CAMERA']
    else:
        return [obj for obj in bpy.data.objects if obj.type == 'CAMERA']


def camera_to_dict(obj):
    """Convert a Blender camera object to a JSON-serializable dict."""
    cam_data = obj.data

    world_mat = BLENDER_TO_YUP @ obj.matrix_world
    world_matrix_list = [list(row) for row in world_mat]

    sensor_width = cam_data.sensor_width
    if cam_data.sensor_fit == 'VERTICAL':
        sensor_height = cam_data.sensor_height
    else:
        render = bpy.context.scene.render
        aspect = render.resolution_y / render.resolution_x
        sensor_height = sensor_width * aspect

    return {
        'name': obj.name,
        'world_matrix': world_matrix_list,
        'focal_length': cam_data.lens,
        'sensor_width': sensor_width,
        'sensor_height': sensor_height,
        'near_clip': cam_data.clip_start,
        'far_clip': cam_data.clip_end,
    }


# ------------------------------------------------------------------ Operators

class O2C_OT_ExportCameras(bpy.types.Operator, ExportHelper):
    """Export cameras to JSON for Octane2COLMAP"""
    bl_idname = "octane2colmap.export_cameras"
    bl_label = "Export Cameras"
    bl_options = {'REGISTER'}

    filename_ext = ".json"
    filter_glob: StringProperty(default="*.json", options={'HIDDEN'})

    export_mode: EnumProperty(
        name="Export",
        items=[
            ('SELECTED', "Selected Cameras", "Export only selected camera objects"),
            ('ALL', "All Cameras", "Export every camera in the scene"),
        ],
        default='SELECTED',
    )

    def execute(self, context):
        cameras = gather_cameras(context, self.export_mode == 'SELECTED')

        if not cameras:
            self.report({'WARNING'}, "No cameras found to export.")
            return {'CANCELLED'}

        data = {'cameras': [camera_to_dict(obj) for obj in cameras]}

        with open(self.filepath, 'w') as f:
            json.dump(data, f, indent=2)

        self.report({'INFO'}, f"Exported {len(cameras)} cameras to {self.filepath}")
        return {'FINISHED'}


class O2C_OT_ExportAlembic(bpy.types.Operator, ExportHelper):
    """Export cameras as Alembic (.abc) for Octane rendering"""
    bl_idname = "octane2colmap.export_alembic"
    bl_label = "Export Cameras as Alembic"
    bl_options = {'REGISTER'}

    filename_ext = ".abc"
    filter_glob: StringProperty(default="*.abc", options={'HIDDEN'})

    export_mode: EnumProperty(
        name="Export",
        items=[
            ('SELECTED', "Selected Cameras", "Export only selected camera objects"),
            ('ALL', "All Cameras", "Export every camera in the scene"),
        ],
        default='SELECTED',
    )

    def execute(self, context):
        cameras = gather_cameras(context, self.export_mode == 'SELECTED')

        if not cameras:
            self.report({'WARNING'}, "No cameras found to export.")
            return {'CANCELLED'}

        # Select only the cameras we want to export
        bpy.ops.object.select_all(action='DESELECT')
        for obj in cameras:
            obj.select_set(True)

        bpy.ops.wm.alembic_export(
            filepath=self.filepath,
            selected=True,
            start=context.scene.frame_start,
            end=context.scene.frame_end,
        )

        self.report({'INFO'}, f"Exported {len(cameras)} cameras to {self.filepath}")
        return {'FINISHED'}


class O2C_OT_ImportCameras(bpy.types.Operator):
    """Import cameras from an Octane2COLMAP JSON file"""
    bl_idname = "octane2colmap.import_cameras"
    bl_label = "Import Cameras from JSON"
    bl_options = {'REGISTER', 'UNDO'}

    filepath: StringProperty(subtype='FILE_PATH')
    filter_glob: StringProperty(default="*.json", options={'HIDDEN'})

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        # Y-up back to Blender Z-up
        yup_to_blender = Matrix((
            (1, 0, 0, 0),
            (0, 0, -1, 0),
            (0, 1, 0, 0),
            (0, 0, 0, 1),
        ))

        with open(self.filepath, 'r') as f:
            data = json.load(f)

        count = 0
        for cam_data in data['cameras']:
            cam = bpy.data.cameras.new(name=cam_data['name'])
            cam.lens = cam_data['focal_length']
            cam.sensor_width = cam_data.get('sensor_width', 36.0)
            cam.clip_start = cam_data.get('near_clip', 0.1)
            cam.clip_end = cam_data.get('far_clip', 1000.0)

            obj = bpy.data.objects.new(cam_data['name'], cam)
            context.scene.collection.objects.link(obj)

            yup_matrix = Matrix(cam_data['world_matrix'])
            obj.matrix_world = yup_to_blender @ yup_matrix
            count += 1

        self.report({'INFO'}, f"Imported {count} cameras from {self.filepath}")
        return {'FINISHED'}


# ------------------------------------------------------------------ Panel

class O2C_PT_MainPanel(bpy.types.Panel):
    """Octane2COLMAP panel in the 3D viewport sidebar"""
    bl_label = "Octane2COLMAP"
    bl_idname = "O2C_PT_main"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Octane2COLMAP"

    def draw(self, context):
        layout = self.layout

        # Info: selected cameras count
        selected_cams = [o for o in context.selected_objects if o.type == 'CAMERA']
        all_cams = [o for o in bpy.data.objects if o.type == 'CAMERA']
        layout.label(text=f"Scene cameras: {len(all_cams)}")
        layout.label(text=f"Selected cameras: {len(selected_cams)}")

        layout.separator()

        # Export JSON
        col = layout.column(align=True)
        col.label(text="Export:")
        op = col.operator("octane2colmap.export_cameras", text="Export Selected to JSON", icon='EXPORT')
        op.export_mode = 'SELECTED'
        op = col.operator("octane2colmap.export_cameras", text="Export All to JSON", icon='EXPORT')
        op.export_mode = 'ALL'

        layout.separator()

        # Export Alembic
        col = layout.column(align=True)
        col.label(text="Alembic:")
        op = col.operator("octane2colmap.export_alembic", text="Export Selected to .abc", icon='EXPORT')
        op.export_mode = 'SELECTED'
        op = col.operator("octane2colmap.export_alembic", text="Export All to .abc", icon='EXPORT')
        op.export_mode = 'ALL'

        layout.separator()

        # Import
        col = layout.column(align=True)
        col.label(text="Import:")
        col.operator("octane2colmap.import_cameras", text="Import Cameras from JSON", icon='IMPORT')


# ------------------------------------------------------------------ Register

classes = (
    O2C_OT_ExportCameras,
    O2C_OT_ExportAlembic,
    O2C_OT_ImportCameras,
    O2C_PT_MainPanel,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()
