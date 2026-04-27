"""Interactive 3D viewer for previewing and tweaking camera arrays.

Uses Open3D's gui module for a proper viewport with Y-up orbit controls
and a settings panel with sliders for adjusting array parameters.
"""

import os
import sys
import subprocess
import threading
import numpy as np
import open3d as o3d
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering
from src.camera_loader import Camera
from src.camera_grid import (
    generate_camera_grid, generate_sphere_cameras,
    CUBEMAP_SENSOR_SIZE, CUBEMAP_FOCAL_LENGTH, _look_at_matrix,
)


def _tk_open_file(title="Open", filetypes=None):
    """Open a native file dialog via tkinter in a subprocess (avoids mainloop conflicts)."""
    ft = filetypes or [("All files", "*.*")]
    ft_str = repr(ft)
    code = (
        'import tkinter as tk; from tkinter import filedialog; '
        'r=tk.Tk(); r.withdraw(); r.attributes("-topmost",True); '
        f'p=filedialog.askopenfilename(title={repr(title)}, filetypes={ft_str}); '
        'print(p or ""); r.destroy()'
    )
    result = subprocess.run([sys.executable, "-c", code],
                            capture_output=True, text=True, timeout=120)
    return result.stdout.strip()


def _tk_save_file(title="Save", filetypes=None, default_ext=""):
    """Open a native save dialog via tkinter in a subprocess."""
    ft = filetypes or [("All files", "*.*")]
    ft_str = repr(ft)
    code = (
        'import tkinter as tk; from tkinter import filedialog; '
        'r=tk.Tk(); r.withdraw(); r.attributes("-topmost",True); '
        f'p=filedialog.asksaveasfilename(title={repr(title)}, filetypes={ft_str}, '
        f'defaultextension={repr(default_ext)}); '
        'print(p or ""); r.destroy()'
    )
    result = subprocess.run([sys.executable, "-c", code],
                            capture_output=True, text=True, timeout=120)
    return result.stdout.strip()


FACE_COLORS = {
    'pX': [1.0, 0.0, 0.0],
    'nX': [0.5, 0.0, 0.0],
    'pY': [0.0, 1.0, 0.0],
    'nY': [0.0, 0.5, 0.0],
    'pZ': [0.0, 0.0, 1.0],
    'nZ': [0.0, 0.0, 0.5],
}
DEFAULT_FRUSTUM_COLOR = [1.0, 0.5, 0.0]


def _get_frustum_color(camera_name: str) -> list[float]:
    for suffix, color in FACE_COLORS.items():
        if camera_name.endswith(suffix):
            return color
    return DEFAULT_FRUSTUM_COLOR


def create_frustum_lineset(camera: Camera, scale: float = 0.3,
                           aspect: float = 1.0) -> o3d.geometry.LineSet:
    half_w = scale * 0.5 * aspect
    half_h = scale * 0.5
    local_points = np.array([
        [0, 0, 0],
        [-half_w, -half_h, -scale],
        [half_w, -half_h, -scale],
        [half_w, half_h, -scale],
        [-half_w, half_h, -scale],
    ], dtype=np.float64)
    R = camera.world_matrix[:3, :3]
    t = camera.world_matrix[:3, 3]
    world_points = (R @ local_points.T).T + t
    lines = [[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [2, 3], [3, 4], [4, 1]]
    color = _get_frustum_color(camera.name)
    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(world_points)
    ls.lines = o3d.utility.Vector2iVector(lines)
    ls.colors = o3d.utility.Vector3dVector([color] * len(lines))
    return ls


def create_bbox_lineset(bbox_min, bbox_max) -> o3d.geometry.LineSet:
    x0, y0, z0 = bbox_min
    x1, y1, z1 = bbox_max
    points = [
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ]
    lines = [
        [0, 1], [1, 2], [2, 3], [3, 0],
        [4, 5], [5, 6], [6, 7], [7, 4],
        [0, 4], [1, 5], [2, 6], [3, 7],
    ]
    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(points)
    ls.lines = o3d.utility.Vector2iVector(lines)
    ls.colors = o3d.utility.Vector3dVector([[1, 1, 0]] * len(lines))
    return ls


def create_sphere_wireframe(center, radius, segments=32) -> o3d.geometry.LineSet:
    """Create wireframe circles for sphere preview (3 great circles)."""
    points = []
    lines = []

    for axis in range(3):
        start_idx = len(points)
        for i in range(segments):
            angle = 2.0 * np.pi * i / segments
            p = [0.0, 0.0, 0.0]
            a1 = (axis + 1) % 3
            a2 = (axis + 2) % 3
            p[a1] = center[a1] + radius * np.cos(angle)
            p[a2] = center[a2] + radius * np.sin(angle)
            p[axis] = center[axis]
            points.append(p)
            lines.append([start_idx + i, start_idx + (i + 1) % segments])

    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(points)
    ls.lines = o3d.utility.Vector2iVector(lines)
    ls.colors = o3d.utility.Vector3dVector([[0, 1, 1]] * len(lines))
    return ls


def create_point_cloud(positions: np.ndarray,
                       colors: np.ndarray) -> o3d.geometry.PointCloud:
    """Create an Open3D point cloud from positions and colors."""
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(positions.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(colors.astype(np.float64) / 255.0)
    return pcd


def create_mesh(vertices: np.ndarray,
                faces: np.ndarray | None) -> o3d.geometry.TriangleMesh | o3d.geometry.PointCloud:
    """Create an Open3D mesh or point cloud from OBJ data."""
    if faces is not None and len(faces) > 0:
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(vertices)
        mesh.triangles = o3d.utility.Vector3iVector(faces)
        mesh.compute_vertex_normals()
        mesh.paint_uniform_color([0.7, 0.7, 0.7])
        return mesh
    else:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(vertices)
        pcd.paint_uniform_color([0.7, 0.7, 0.7])
        return pcd


def create_axes(size: float = 1.0) -> o3d.geometry.TriangleMesh:
    """Create a coordinate axes visualization."""
    return o3d.geometry.TriangleMesh.create_coordinate_frame(size=size)


class CameraArrayViewer:
    """Interactive viewer for camera array setup."""

    PANEL_WIDTH = 340
    MODES = ["Sphere", "Lattice"]

    def __init__(self, obj_path: str = None):
        self.obj_path = obj_path
        self.obj_vertices = None
        self.obj_faces = None
        self.mesh_geometry = None

        # Array parameters
        self.mode = 0  # 0=Sphere, 1=Lattice
        self.center = np.array([0.0, 0.0, 0.0])
        # Sphere params
        self.sphere_radius = 5.0
        self.sphere_count = 32
        # Lattice params
        self.lattice_size = np.array([4.0, 4.0, 4.0])
        self.lattice_subdivs = [3, 3, 3]

        self.frustum_scale = 0.3
        self.cameras = []
        self._geo_names = []
        self._first_build = True

        if obj_path:
            self._load_obj(obj_path)

        self._build_gui()

    def _load_obj(self, path: str):
        """Load OBJ and auto-fit array parameters around it."""
        from src.obj_loader import load_obj, compute_bounding_box
        self.obj_path = path
        self.obj_vertices, self.obj_faces = load_obj(path)
        self.mesh_geometry = create_mesh(self.obj_vertices, self.obj_faces)

        bbox_min, bbox_max = compute_bounding_box(self.obj_vertices, padding=0.0)
        mesh_center = (bbox_min + bbox_max) / 2.0
        mesh_extent = np.linalg.norm(bbox_max - bbox_min)

        self.center = mesh_center
        self.sphere_radius = mesh_extent * 0.75
        self.lattice_size = (bbox_max - bbox_min) * 1.5
        self.frustum_scale = mesh_extent * 0.03

    def _build_gui(self):
        app = gui.Application.instance
        app.initialize()

        self.window = app.create_window("Camera Array Viewer", 1400, 900)

        # 3D scene
        self.scene = gui.SceneWidget()
        self.scene.scene = rendering.Open3DScene(self.window.renderer)
        self.scene.scene.set_background([0.15, 0.15, 0.15, 1.0])
        self.scene.scene.show_axes(True)
        self.scene.scene.show_ground_plane(True, rendering.Scene.GroundPlane.XZ)
        self.scene.set_view_controls(gui.SceneWidget.Controls.ROTATE_CAMERA)

        # Settings panel — scrollable so it works on smaller screens
        em = self.window.theme.font_size
        margin = gui.Margins(0.5 * em, 0.5 * em, 0.5 * em, 0.5 * em)
        panel = gui.ScrollableVert(int(0.3 * em), margin)

        # --- Load OBJ ---
        obj_row = gui.Horiz(int(0.3 * em))
        load_obj_btn = gui.Button("Load OBJ")
        load_obj_btn.set_on_clicked(self._on_browse_obj)
        obj_row.add_child(load_obj_btn)
        self.obj_label = gui.Label(os.path.basename(self.obj_path) if self.obj_path else "No mesh loaded")
        obj_row.add_child(self.obj_label)
        panel.add_child(obj_row)

        panel.add_fixed(em)

        # --- Mode selector ---
        panel.add_child(gui.Label("Array Mode"))
        self.mode_combo = gui.Combobox()
        for m in self.MODES:
            self.mode_combo.add_item(m)
        self.mode_combo.selected_index = self.mode
        self.mode_combo.set_on_selection_changed(self._on_mode_changed)
        panel.add_child(self.mode_combo)

        panel.add_fixed(em)

        # --- Center position ---
        panel.add_child(gui.Label("Center"))
        self.center_edit = gui.VectorEdit()
        self.center_edit.vector_value = o3d.utility.Vector3dVector(
            self.center.reshape(1, 3))[0]
        self.center_edit.set_on_value_changed(self._on_center_changed)
        panel.add_child(self.center_edit)

        panel.add_fixed(em)

        # --- Sphere settings ---
        self.sphere_panel = gui.CollapsableVert("Sphere Settings", 0.25 * em,
                                                gui.Margins(em, 0, 0, 0))
        self.sphere_panel.add_child(gui.Label("Radius"))
        self.radius_slider = gui.Slider(gui.Slider.DOUBLE)
        self.radius_slider.set_limits(0.5, 50.0)
        self.radius_slider.double_value = self.sphere_radius
        self.radius_slider.set_on_value_changed(self._on_sphere_param_changed)
        self.sphere_panel.add_child(self.radius_slider)

        self.sphere_panel.add_child(gui.Label("Camera Count"))
        self.count_slider = gui.Slider(gui.Slider.INT)
        self.count_slider.set_limits(4, 256)
        self.count_slider.int_value = self.sphere_count
        self.count_slider.set_on_value_changed(self._on_sphere_param_changed)
        self.sphere_panel.add_child(self.count_slider)

        panel.add_child(self.sphere_panel)

        # --- Lattice settings ---
        self.lattice_panel = gui.CollapsableVert("Lattice Settings", 0.25 * em,
                                                 gui.Margins(em, 0, 0, 0))

        self.lattice_panel.add_child(gui.Label("Size (X, Y, Z)"))
        self.size_edit = gui.VectorEdit()
        self.size_edit.vector_value = o3d.utility.Vector3dVector(
            self.lattice_size.reshape(1, 3))[0]
        self.size_edit.set_on_value_changed(self._on_lattice_param_changed)
        self.lattice_panel.add_child(self.size_edit)

        for i, axis in enumerate("XYZ"):
            self.lattice_panel.add_child(gui.Label(f"Subdivisions {axis}"))
            slider = gui.Slider(gui.Slider.INT)
            slider.set_limits(1, 16)
            slider.int_value = self.lattice_subdivs[i]
            slider.set_on_value_changed(self._on_lattice_param_changed)
            setattr(self, f"subdiv_{axis.lower()}_slider", slider)
            self.lattice_panel.add_child(slider)

        panel.add_child(self.lattice_panel)

        panel.add_fixed(em)

        # --- Frustum scale ---
        panel.add_child(gui.Label("Frustum Size"))
        self.frustum_slider = gui.Slider(gui.Slider.DOUBLE)
        self.frustum_slider.set_limits(0.05, 2.0)
        self.frustum_slider.double_value = self.frustum_scale
        self.frustum_slider.set_on_value_changed(self._on_frustum_scale_changed)
        panel.add_child(self.frustum_slider)

        panel.add_fixed(em)

        # --- Info label ---
        self.info_label = gui.Label("Cameras: 0")
        panel.add_child(self.info_label)

        panel.add_fixed(0.5 * em)

        # --- Export button ---
        export_btn = gui.Button("Export USD")
        export_btn.set_on_clicked(self._on_export)
        panel.add_child(export_btn)

        # --- Reset view button ---
        reset_btn = gui.Button("Reset View")
        reset_btn.set_on_clicked(self._on_reset_view)
        panel.add_child(reset_btn)

        # Layout
        self.window.set_on_layout(self._on_layout)
        self.window.add_child(self.scene)
        self.window.add_child(panel)
        self.panel = panel

        self._update_panel_visibility()
        self._rebuild_scene()

    def _on_layout(self, layout_context):
        r = self.window.content_rect
        panel_width = self.PANEL_WIDTH
        self.scene.frame = gui.Rect(r.x, r.y, r.width - panel_width, r.height)
        self.panel.frame = gui.Rect(r.x + r.width - panel_width, r.y,
                                    panel_width, r.height)

    def _update_panel_visibility(self):
        self.sphere_panel.visible = (self.mode == 0)
        self.lattice_panel.visible = (self.mode == 1)

    def _on_mode_changed(self, name, idx):
        self.mode = idx
        self._update_panel_visibility()
        self._rebuild_scene()

    def _on_center_changed(self, val):
        self.center = np.array([val.x, val.y, val.z])
        self._rebuild_scene()

    def _on_sphere_param_changed(self, val):
        self.sphere_radius = self.radius_slider.double_value
        self.sphere_count = self.count_slider.int_value
        self._rebuild_scene()

    def _on_lattice_param_changed(self, val):
        v = self.size_edit.vector_value
        self.lattice_size = np.array([v.x, v.y, v.z])
        self.lattice_subdivs = [
            self.subdiv_x_slider.int_value,
            self.subdiv_y_slider.int_value,
            self.subdiv_z_slider.int_value,
        ]
        self._rebuild_scene()

    def _on_frustum_scale_changed(self, val):
        self.frustum_scale = self.frustum_slider.double_value
        self._rebuild_scene()

    def _on_reset_view(self):
        self._fit_camera()

    def _on_browse_obj(self):
        def _worker():
            path = _tk_open_file("Select OBJ",
                                 [("OBJ files", "*.obj"), ("All files", "*.*")])
            if path:
                gui.Application.instance.post_to_main_thread(
                    self.window, lambda: self._on_obj_loaded(path))
        threading.Thread(target=_worker, daemon=True).start()

    def _on_obj_loaded(self, path):
        self._load_obj(path)
        self.obj_label.text = os.path.basename(path)
        # Sync widgets with auto-fitted values
        self.center_edit.vector_value = o3d.utility.Vector3dVector(
            self.center.reshape(1, 3))[0]
        self.radius_slider.double_value = self.sphere_radius
        self.size_edit.vector_value = o3d.utility.Vector3dVector(
            self.lattice_size.reshape(1, 3))[0]
        self.frustum_slider.double_value = self.frustum_scale
        self._first_build = True
        self._rebuild_scene()

    def _on_export(self):
        from src.usd_writer import write_cameras_usda
        if not self.cameras:
            return
        def _worker():
            mode_name = self.MODES[self.mode].lower()
            path = _tk_save_file("Export USD",
                                 [("USD ASCII", "*.usda"), ("All files", "*.*")],
                                 ".usda")
            if path:
                write_cameras_usda(path, self.cameras)
                gui.Application.instance.post_to_main_thread(
                    self.window,
                    lambda: setattr(self.info_label, 'text',
                                    f"Exported {len(self.cameras)} cams -> {os.path.basename(path)}"))
        threading.Thread(target=_worker, daemon=True).start()

    def _generate_cameras(self) -> list[Camera]:
        if self.mode == 0:
            return generate_sphere_cameras(
                count=self.sphere_count,
                radius=self.sphere_radius,
                center=tuple(self.center),
            )
        else:
            half = self.lattice_size / 2.0
            return generate_camera_grid(
                bbox_min=self.center - half,
                bbox_max=self.center + half,
                subdivisions=tuple(self.lattice_subdivs),
            )

    def _fit_camera(self):
        bounds = self.scene.scene.bounding_box
        center = bounds.get_center()
        extent = np.linalg.norm(bounds.get_extent())
        eye = center + np.array([0, extent * 0.4, extent * 0.8])
        self.scene.look_at(center, eye, [0, 1, 0])

    def _rebuild_scene(self):
        scene = self.scene.scene

        # Clear old geometry
        for name in self._geo_names:
            if scene.has_geometry(name):
                scene.remove_geometry(name)
        self._geo_names = []

        mat_line = rendering.MaterialRecord()
        mat_line.shader = "unlitLine"
        mat_line.line_width = 2.0

        mat_mesh = rendering.MaterialRecord()
        mat_mesh.shader = "defaultLit"
        mat_mesh.base_color = [0.7, 0.7, 0.7, 1.0]

        # Add user mesh if provided
        if self.mesh_geometry is not None:
            name = "user_mesh"
            scene.add_geometry(name, self.mesh_geometry, mat_mesh)
            self._geo_names.append(name)

        # Generate cameras
        self.cameras = self._generate_cameras()
        self.info_label.text = f"Cameras: {len(self.cameras)}"

        # Add volume indicator
        if self.mode == 0:
            wire = create_sphere_wireframe(self.center, self.sphere_radius)
            name = "sphere_wire"
            scene.add_geometry(name, wire, mat_line)
            self._geo_names.append(name)
        else:
            half = self.lattice_size / 2.0
            bbox = create_bbox_lineset(self.center - half, self.center + half)
            name = "bbox_wire"
            scene.add_geometry(name, bbox, mat_line)
            self._geo_names.append(name)

        # Add frustums
        for i, cam in enumerate(self.cameras):
            ls = create_frustum_lineset(cam, scale=self.frustum_scale)
            name = f"frustum_{i}"
            scene.add_geometry(name, ls, mat_line)
            self._geo_names.append(name)

        # Only fit camera on first build — preserve user's view otherwise
        if self._first_build:
            self._first_build = False
            self._fit_camera()

    def run(self):
        gui.Application.instance.run()


def show_camera_array_viewer(obj_path: str = None):
    """Launch the interactive camera array viewer."""
    viewer = CameraArrayViewer(obj_path=obj_path)
    viewer.run()
