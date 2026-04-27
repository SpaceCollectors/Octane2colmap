"""Octane2COLMAP — Unified GUI with integrated 3D viewport and control panels."""

import os
import sys
import subprocess
import threading
import math
import numpy as np
import open3d as o3d
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering

from src.viewer import (
    create_frustum_lineset,
    create_point_cloud,
    create_mesh,
    create_axes,
    create_bbox_lineset,
    create_sphere_wireframe,
)
from src.camera_loader import Camera, load_cameras_json, save_cameras_json
from src.camera_grid import generate_camera_grid, generate_sphere_cameras
from src.obj_loader import load_obj, compute_bounding_box
from src.colmap_writer import write_colmap_dataset


# ---------------------------------------------------------------------------
# File dialogs via tkinter subprocess
# ---------------------------------------------------------------------------

def _tk_open_file(title="Open", filetypes=None):
    ft = filetypes or [("All files", "*.*")]
    code = (
        'import tkinter as tk; from tkinter import filedialog; '
        'r=tk.Tk(); r.withdraw(); r.attributes("-topmost",True); '
        f'p=filedialog.askopenfilename(title={repr(title)}, filetypes={repr(ft)}); '
        'print(p or ""); r.destroy()'
    )
    result = subprocess.run([sys.executable, "-c", code],
                            capture_output=True, text=True, timeout=120)
    return result.stdout.strip()


def _tk_save_file(title="Save", filetypes=None, default_ext=""):
    ft = filetypes or [("All files", "*.*")]
    code = (
        'import tkinter as tk; from tkinter import filedialog; '
        'r=tk.Tk(); r.withdraw(); r.attributes("-topmost",True); '
        f'p=filedialog.asksaveasfilename(title={repr(title)}, filetypes={repr(ft)}, '
        f'defaultextension={repr(default_ext)}); '
        'print(p or ""); r.destroy()'
    )
    result = subprocess.run([sys.executable, "-c", code],
                            capture_output=True, text=True, timeout=120)
    return result.stdout.strip()


def _tk_open_dir(title="Select Folder"):
    code = (
        'import tkinter as tk; from tkinter import filedialog; '
        'r=tk.Tk(); r.withdraw(); r.attributes("-topmost",True); '
        f'p=filedialog.askdirectory(title={repr(title)}); print(p or ""); r.destroy()'
    )
    result = subprocess.run([sys.executable, "-c", code],
                            capture_output=True, text=True, timeout=120)
    return result.stdout.strip()


def _threaded_dialog(dialog_fn, callback, window):
    def _worker():
        path = dialog_fn()
        if path:
            gui.Application.instance.post_to_main_thread(window, lambda: callback(path))
    threading.Thread(target=_worker, daemon=True).start()


# ---------------------------------------------------------------------------
# Gizmo geometry builders
# ---------------------------------------------------------------------------

GIZMO_COLORS = {
    'x': [1.0, 0.2, 0.2],
    'y': [0.2, 1.0, 0.2],
    'z': [0.2, 0.2, 1.0],
}


def _make_axis_arrow(origin, direction, length, color, shaft_r=0.02, head_r=0.05, head_len=0.15):
    """Create a cylinder+cone arrow for one gizmo axis."""
    shaft_len = length * (1.0 - head_len)
    shaft = o3d.geometry.TriangleMesh.create_cylinder(radius=shaft_r * length,
                                                       height=shaft_len, resolution=8)
    shaft.translate([0, 0, shaft_len / 2])
    cone = o3d.geometry.TriangleMesh.create_cone(radius=head_r * length,
                                                  height=head_len * length, resolution=8)
    cone.translate([0, 0, shaft_len])
    arrow = shaft + cone
    arrow.compute_vertex_normals()
    arrow.paint_uniform_color(color)

    # Rotate from Z-axis to target direction
    d = np.array(direction, dtype=np.float64)
    d /= np.linalg.norm(d)
    z = np.array([0, 0, 1], dtype=np.float64)
    if np.allclose(d, z):
        R = np.eye(3)
    elif np.allclose(d, -z):
        R = np.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1]], dtype=np.float64)
    else:
        v = np.cross(z, d)
        s = np.linalg.norm(v)
        c = np.dot(z, d)
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R = np.eye(3) + vx + vx @ vx * (1 - c) / (s * s)

    arrow.rotate(R, center=[0, 0, 0])
    arrow.translate(origin)
    return arrow


def _make_scale_cube(origin, axis_dir, length, color, size=0.08):
    """Create a small cube at the end of an axis for scale handle."""
    cube = o3d.geometry.TriangleMesh.create_box(size * length, size * length, size * length)
    cube.translate(-np.array([size * length / 2] * 3))
    cube.paint_uniform_color(color)
    cube.compute_vertex_normals()
    pos = np.array(origin) + np.array(axis_dir) * length
    cube.translate(pos)
    return cube


def build_translate_gizmo(center, size):
    """Build 3 axis arrows for translation."""
    arrows = {}
    for axis, direction in [('x', [1, 0, 0]), ('y', [0, 1, 0]), ('z', [0, 0, 1])]:
        arrows[axis] = _make_axis_arrow(center, direction, size, GIZMO_COLORS[axis])
    return arrows


def build_scale_gizmo(center, size):
    """Build 3 axis lines with cube ends for scale."""
    parts = {}
    for axis, direction in [('x', [1, 0, 0]), ('y', [0, 1, 0]), ('z', [0, 0, 1])]:
        arrow = _make_axis_arrow(center, direction, size, GIZMO_COLORS[axis],
                                 shaft_r=0.01, head_r=0.0, head_len=0.0)
        cube = _make_scale_cube(center, direction, size, GIZMO_COLORS[axis])
        parts[axis] = arrow + cube
        parts[axis].compute_vertex_normals()
    return parts


def build_rotation_rings(center, size, segments=32):
    """Build 3 circle rings for rotation gizmo."""
    rings = {}
    for axis_idx, (axis, color) in enumerate(
        [('x', GIZMO_COLORS['x']), ('y', GIZMO_COLORS['y']), ('z', GIZMO_COLORS['z'])]
    ):
        points = []
        lines = []
        for i in range(segments):
            angle = 2.0 * math.pi * i / segments
            p = [0.0, 0.0, 0.0]
            a1 = (axis_idx + 1) % 3
            a2 = (axis_idx + 2) % 3
            p[a1] = center[a1] + size * math.cos(angle)
            p[a2] = center[a2] + size * math.sin(angle)
            p[axis_idx] = center[axis_idx]
            points.append(p)
            lines.append([i, (i + 1) % segments])
        ls = o3d.geometry.LineSet()
        ls.points = o3d.utility.Vector3dVector(points)
        ls.lines = o3d.utility.Vector2iVector(lines)
        ls.colors = o3d.utility.Vector3dVector([color] * len(lines))
        rings[axis] = ls
    return rings


# ---------------------------------------------------------------------------
# Raycasting helper
# ---------------------------------------------------------------------------

def build_raycast_scene(vertices, faces):
    """Build an Open3D tensor raycasting scene from mesh data."""
    rs = o3d.t.geometry.RaycastingScene()
    verts_t = o3d.core.Tensor(vertices.astype(np.float32), dtype=o3d.core.float32)
    faces_t = o3d.core.Tensor(faces.astype(np.uint32), dtype=o3d.core.uint32) if faces is not None else None
    if faces_t is not None:
        rs.add_triangles(verts_t, faces_t)
    return rs


def screen_to_ray_from_orbit(viewport, x, y):
    """Compute world-space ray from orbit camera params and screen coordinates."""
    frame = viewport.widget.frame
    w = frame.width
    h = frame.height
    local_x = x - frame.x
    local_y = y - frame.y

    # Normalized device coords (-1..1)
    ndc_x = (2.0 * local_x / w) - 1.0
    ndc_y = 1.0 - (2.0 * local_y / h)  # flip Y

    # Camera basis vectors
    el = viewport.elevation
    az = viewport.azimuth
    # Eye offset from target
    eye_dir = np.array([
        np.cos(el) * np.sin(az),
        np.sin(el),
        np.cos(el) * np.cos(az),
    ])
    forward = -eye_dir  # camera looks from eye toward target
    right = np.array([np.cos(az), 0, -np.sin(az)])
    up = np.cross(right, forward)
    up /= np.linalg.norm(up)

    # FOV-based ray (assuming 60 deg vertical FOV)
    fov_y = np.radians(60.0)
    aspect = w / max(h, 1)
    half_h = np.tan(fov_y / 2.0)
    half_w = half_h * aspect

    direction = forward + right * (ndc_x * half_w) + up * (ndc_y * half_h)
    direction /= np.linalg.norm(direction)

    eye = viewport.target + viewport.distance * eye_dir

    return eye, direction


# ---------------------------------------------------------------------------
# Y-Up Orbit Camera + Gizmo interaction
# ---------------------------------------------------------------------------

class ViewportController:
    """Handles orbit camera, raycasting placement, and gizmo interaction."""

    TOOL_ORBIT = 0
    TOOL_TRANSLATE = 1
    TOOL_SCALE = 2
    TOOL_ROTATE = 3

    def __init__(self, scene_widget, app):
        self.widget = scene_widget
        self.app = app

        # Orbit state
        self.target = np.array([0.0, 0.0, 0.0])
        self.distance = 15.0
        self.azimuth = np.radians(45.0)
        self.elevation = np.radians(25.0)

        # Mouse state
        self._last_x = 0
        self._last_y = 0
        self._dragging_orbit = False
        self._dragging_pan = False
        self._dragging_gizmo = False
        self._gizmo_axis = None  # 'x', 'y', or 'z'
        self._drag_start_pos = None

        # Active tool
        self.active_tool = self.TOOL_TRANSLATE

        # Raycasting
        self._raycast_scene = None

        self.widget.set_on_mouse(self._on_mouse)
        self.apply_orbit()

    def apply_orbit(self):
        el = np.clip(self.elevation, np.radians(-89), np.radians(89))
        self.elevation = el
        self.distance = max(0.1, self.distance)
        eye = self.target + self.distance * np.array([
            np.cos(el) * np.sin(self.azimuth),
            np.sin(el),
            np.cos(el) * np.cos(self.azimuth),
        ])
        self.widget.look_at(self.target.tolist(), eye.tolist(), [0, 1, 0])
        self._sync_axes_widget()

    def _sync_axes_widget(self):
        """Mirror main camera rotation to the axes overlay."""
        if not hasattr(self.app, 'axes_widget'):
            return
        el = self.elevation
        az = self.azimuth
        axes_dist = 3.5
        axes_eye = axes_dist * np.array([
            np.cos(el) * np.sin(az),
            np.sin(el),
            np.cos(el) * np.cos(az),
        ])
        self.app.axes_widget.look_at([0, 0, 0], axes_eye.tolist(), [0, 1, 0])

    def frame(self, center, extent):
        self.target = np.array(center, dtype=np.float64)
        self.distance = max(extent * 1.5, 0.1)
        self.apply_orbit()

    def set_raycast_mesh(self, vertices, faces):
        if vertices is not None and faces is not None:
            self._raycast_scene = build_raycast_scene(vertices, faces)
        else:
            self._raycast_scene = None

    def _raycast_hit(self, x, y):
        """Raycast against the mesh, return hit point or None."""
        if self._raycast_scene is None:
            return None
        try:
            origin, direction = screen_to_ray_from_orbit(self, x, y)
            if np.any(np.isnan(origin)) or np.any(np.isnan(direction)):
                return None
            rays = o3d.core.Tensor([[*origin, *direction]], dtype=o3d.core.float32)
            result = self._raycast_scene.cast_rays(rays)
            t_hit = result['t_hit'].numpy()[0]
            if np.isinf(t_hit) or t_hit <= 0:
                return None
            return origin + direction * t_hit
        except Exception:
            return None

    def _pick_gizmo_axis(self, x, y):
        """Check if mouse is near a gizmo axis. Returns 'x','y','z' or None."""
        origin, direction = screen_to_ray_from_orbit(self, x, y)
        center = self.app.array_center
        gizmo_size = self.app._gizmo_size()

        best_axis = None
        best_dist = gizmo_size * 0.15  # click threshold

        for axis_name, axis_dir in [('x', [1, 0, 0]), ('y', [0, 1, 0]), ('z', [0, 0, 1])]:
            axis_dir = np.array(axis_dir, dtype=np.float64)
            # Closest point between ray and axis line
            # Ray: P = origin + t * direction
            # Axis: Q = center + s * axis_dir, s in [0, gizmo_size]
            w0 = origin - center
            a = np.dot(direction, direction)
            b = np.dot(direction, axis_dir)
            c = np.dot(axis_dir, axis_dir)
            d = np.dot(direction, w0)
            e = np.dot(axis_dir, w0)
            denom = a * c - b * b
            if abs(denom) < 1e-10:
                continue
            t = (b * e - c * d) / denom
            s = (a * e - b * d) / denom
            if t < 0 or s < -0.1 * gizmo_size or s > gizmo_size * 1.2:
                continue
            p_ray = origin + t * direction
            p_axis = center + s * axis_dir
            dist = np.linalg.norm(p_ray - p_axis)
            if dist < best_dist:
                best_dist = dist
                best_axis = axis_name

        return best_axis

    def _on_mouse(self, event):
        CONSUMED = gui.SceneWidget.EventCallbackResult.CONSUMED
        IGNORED = gui.SceneWidget.EventCallbackResult.IGNORED

        if event.type == gui.MouseEvent.Type.BUTTON_DOWN:
            # Right-click: raycast place
            if event.is_button_down(gui.MouseButton.RIGHT):
                hit = self._raycast_hit(event.x, event.y)
                if hit is not None:
                    self.app.array_center = hit.copy()
                    self.app._sync_center_widget()
                    self.app._update_gizmo_and_volume()
                    return CONSUMED

            if event.is_button_down(gui.MouseButton.LEFT):
                # Check gizmo pick first
                axis = self._pick_gizmo_axis(event.x, event.y)
                if axis is not None:
                    self._dragging_gizmo = True
                    self._gizmo_axis = axis
                    self._last_x = event.x
                    self._last_y = event.y
                    self._drag_start_pos = self.app.array_center.copy()
                    return CONSUMED

                # Otherwise orbit
                self._dragging_orbit = True
                self._last_x = event.x
                self._last_y = event.y
                return CONSUMED

            if event.is_button_down(gui.MouseButton.MIDDLE):
                self._dragging_pan = True
                self._last_x = event.x
                self._last_y = event.y
                return CONSUMED

        elif event.type == gui.MouseEvent.Type.BUTTON_UP:
            was_gizmo = self._dragging_gizmo
            self._dragging_orbit = False
            self._dragging_pan = False
            self._dragging_gizmo = False
            self._gizmo_axis = None
            if was_gizmo:
                self.app._generate_array(fit_view=False)
            return CONSUMED

        elif event.type == gui.MouseEvent.Type.DRAG:
            dx = event.x - self._last_x
            dy = event.y - self._last_y
            self._last_x = event.x
            self._last_y = event.y

            if self._dragging_gizmo and self._gizmo_axis:
                self._handle_gizmo_drag(dx, dy)
                return CONSUMED

            if self._dragging_orbit:
                self.azimuth -= dx * 0.005
                self.elevation += dy * 0.005
                self.apply_orbit()
                return CONSUMED

            if self._dragging_pan:
                az = self.azimuth
                right = np.array([np.cos(az), 0, -np.sin(az)])
                up = np.array([0, 1, 0])
                pan_speed = self.distance * 0.002
                self.target -= right * dx * pan_speed
                self.target += up * dy * pan_speed
                self.apply_orbit()
                return CONSUMED

        elif event.type == gui.MouseEvent.Type.WHEEL:
            self.distance *= (1.0 - event.wheel_dy * 0.1)
            self.apply_orbit()
            self.app._update_gizmo_and_volume()
            return CONSUMED

        return IGNORED

    def _handle_gizmo_drag(self, dx, dy):
        """Move/scale/rotate array based on active tool and dragged axis."""
        axis_idx = {'x': 0, 'y': 1, 'z': 2}[self._gizmo_axis]
        axis_dir = np.zeros(3)
        axis_dir[axis_idx] = 1.0

        # Project axis direction to screen to determine drag sensitivity
        speed = self.distance * 0.003

        # Determine screen-space direction of the axis
        el = self.elevation
        az = self.azimuth
        cam_right = np.array([np.cos(az), 0, -np.sin(az)])
        cam_up = np.array([-np.sin(el) * np.sin(az), np.cos(el), -np.sin(el) * np.cos(az)])
        axis_screen_x = np.dot(axis_dir, cam_right)
        axis_screen_y = np.dot(axis_dir, cam_up)
        screen_len = math.sqrt(axis_screen_x ** 2 + axis_screen_y ** 2)
        if screen_len < 0.01:
            return

        # Project mouse delta onto axis screen direction
        drag_amount = (dx * axis_screen_x + dy * (-axis_screen_y)) / screen_len * speed

        tool = self.active_tool

        if tool == self.TOOL_TRANSLATE:
            self.app.array_center[axis_idx] += drag_amount
            self.app._sync_center_widget()
            self.app._update_gizmo_and_volume()

        elif tool == self.TOOL_SCALE:
            if self.app.array_mode == 0:
                self.app.sphere_radius = max(0.1, self.app.sphere_radius + drag_amount)
                self.app.radius_slider.double_value = self.app.sphere_radius
            else:
                self.app.lattice_size[axis_idx] = max(0.1, self.app.lattice_size[axis_idx] + drag_amount)
                self.app.size_edit.vector_value = o3d.utility.Vector3dVector(
                    self.app.lattice_size.reshape(1, 3))[0]
            self.app._update_gizmo_and_volume()

        elif tool == self.TOOL_ROTATE:
            # Rotation around the dragged axis
            angle = drag_amount * 0.5  # radians
            self.app.array_rotation[axis_idx] += angle
            self.app._update_gizmo_and_volume()


class Octane2ColmapApp:

    ARRAY_MODES = ["Sphere", "Lattice"]
    TOOL_NAMES = ["Translate (W)", "Scale (E)", "Rotate (R)"]

    def __init__(self):
        self.cameras: list[Camera] = []
        self.obj_vertices = None
        self.obj_faces = None
        self.bbox_min = None
        self.bbox_max = None

        # Camera array state — default 2m
        self.array_mode = 0
        self.array_center = np.array([0.0, 0.0, 0.0])
        self.array_rotation = np.array([0.0, 0.0, 0.0])  # euler XYZ radians
        self.sphere_radius = 2.0
        self.sphere_count = 32
        self.lattice_size = np.array([2.0, 2.0, 2.0])
        self.lattice_subdivs = [3, 3, 3]
        self.frustum_scale = 0.1

        gui.Application.instance.initialize()
        self.window = gui.Application.instance.create_window("Octane2COLMAP", 1400, 900)

        self._build_ui()
        self._setup_scene()

    def _gizmo_size(self):
        """Gizmo size based on camera distance so it looks consistent on screen."""
        if hasattr(self, 'viewport'):
            return self.viewport.distance * 0.08
        return 1.0

    def _build_ui(self):
        em = self.window.theme.font_size
        margin = gui.Margins(em * 0.5, em * 0.5, em * 0.5, em * 0.5)

        # --- 3D Scene Widget ---
        self.scene = gui.SceneWidget()
        self.scene.scene = rendering.Open3DScene(self.window.renderer)
        self.scene.scene.set_background([0.15, 0.15, 0.15, 1.0])
        self.scene.scene.show_axes(False)
        self.scene.scene.show_ground_plane(True, rendering.Scene.GroundPlane.XZ)

        # --- Axes overlay (bottom-left corner) ---
        self.axes_widget = gui.SceneWidget()
        self.axes_widget.scene = rendering.Open3DScene(self.window.renderer)
        self.axes_widget.scene.set_background([0.1, 0.1, 0.1, 1.0])
        self.axes_widget.scene.show_axes(False)
        axes_mesh = create_axes(size=1.0)
        mat_axes = rendering.MaterialRecord()
        mat_axes.shader = "defaultUnlit"
        self.axes_widget.scene.add_geometry("axes", axes_mesh, mat_axes)

        # --- Scrollable Control Panel ---
        panel = gui.ScrollableVert(int(em * 0.3), margin)

        # ===================== Files =====================
        files_panel = gui.CollapsableVert("Files", em * 0.3, gui.Margins(0, 0, 0, 0))

        obj_row = gui.Horiz(em * 0.3)
        obj_row.add_child(gui.Label("OBJ Mesh:"))
        self.obj_field = gui.TextEdit()
        obj_row.add_child(self.obj_field)
        obj_btn = gui.Button("Browse")
        obj_btn.set_on_clicked(self._browse_obj)
        obj_row.add_child(obj_btn)
        files_panel.add_child(obj_row)

        cam_row = gui.Horiz(em * 0.3)
        cam_row.add_child(gui.Label("Cameras JSON:"))
        self.cam_json_field = gui.TextEdit()
        cam_row.add_child(self.cam_json_field)
        cam_btn = gui.Button("Browse")
        cam_btn.set_on_clicked(self._browse_cam_json)
        cam_row.add_child(cam_btn)
        files_panel.add_child(cam_row)

        abc_row = gui.Horiz(em * 0.3)
        abc_row.add_child(gui.Label("Alembic (.abc):"))
        self.abc_field = gui.TextEdit()
        abc_row.add_child(self.abc_field)
        abc_btn = gui.Button("Browse")
        abc_btn.set_on_clicked(self._browse_abc)
        abc_row.add_child(abc_btn)
        files_panel.add_child(abc_row)

        exr_row = gui.Horiz(em * 0.3)
        exr_row.add_child(gui.Label("Position EXR:"))
        self.exr_field = gui.TextEdit()
        exr_row.add_child(self.exr_field)
        exr_btn = gui.Button("Browse")
        exr_btn.set_on_clicked(self._browse_exr)
        exr_row.add_child(exr_btn)
        files_panel.add_child(exr_row)

        beauty_row = gui.Horiz(em * 0.3)
        beauty_row.add_child(gui.Label("Beauty Pass:"))
        self.beauty_field = gui.TextEdit()
        beauty_row.add_child(self.beauty_field)
        beauty_btn = gui.Button("Browse")
        beauty_btn.set_on_clicked(self._browse_beauty)
        beauty_row.add_child(beauty_btn)
        files_panel.add_child(beauty_row)

        panel.add_child(files_panel)

        # ===================== Tools =====================
        tools_panel = gui.CollapsableVert("Tool", em * 0.3, gui.Margins(0, 0, 0, 0))
        tools_panel.add_child(gui.Label("W=Translate  E=Scale  R=Rotate"))
        tools_panel.add_child(gui.Label("Right-click mesh to place"))

        self.tool_combo = gui.Combobox()
        for t in self.TOOL_NAMES:
            self.tool_combo.add_item(t)
        self.tool_combo.selected_index = 0
        self.tool_combo.set_on_selection_changed(self._on_tool_changed)
        tools_panel.add_child(self.tool_combo)

        panel.add_child(tools_panel)

        # ===================== Camera Array =====================
        array_panel = gui.CollapsableVert("Camera Array", em * 0.3, gui.Margins(0, 0, 0, 0))

        array_panel.add_child(gui.Label("Array Mode"))
        self.mode_combo = gui.Combobox()
        for m in self.ARRAY_MODES:
            self.mode_combo.add_item(m)
        self.mode_combo.selected_index = self.array_mode
        self.mode_combo.set_on_selection_changed(self._on_array_mode_changed)
        array_panel.add_child(self.mode_combo)

        array_panel.add_child(gui.Label("Center"))
        self.center_edit = gui.VectorEdit()
        self.center_edit.vector_value = o3d.utility.Vector3dVector(
            self.array_center.reshape(1, 3))[0]
        self.center_edit.set_on_value_changed(self._on_array_param_changed)
        array_panel.add_child(self.center_edit)

        # Sphere
        self.sphere_panel = gui.CollapsableVert("Sphere", 0.25 * em, gui.Margins(em, 0, 0, 0))
        self.sphere_panel.add_child(gui.Label("Radius"))
        self.radius_slider = gui.Slider(gui.Slider.DOUBLE)
        self.radius_slider.set_limits(0.1, 50.0)
        self.radius_slider.double_value = self.sphere_radius
        self.radius_slider.set_on_value_changed(self._on_array_param_changed)
        self.sphere_panel.add_child(self.radius_slider)
        self.sphere_panel.add_child(gui.Label("Camera Count"))
        self.count_slider = gui.Slider(gui.Slider.INT)
        self.count_slider.set_limits(4, 256)
        self.count_slider.int_value = self.sphere_count
        self.count_slider.set_on_value_changed(self._on_array_param_changed)
        self.sphere_panel.add_child(self.count_slider)
        array_panel.add_child(self.sphere_panel)

        # Lattice
        self.lattice_panel = gui.CollapsableVert("Lattice (Cubemap)", 0.25 * em, gui.Margins(em, 0, 0, 0))
        self.lattice_panel.add_child(gui.Label("Size (X, Y, Z)"))
        self.size_edit = gui.VectorEdit()
        self.size_edit.vector_value = o3d.utility.Vector3dVector(
            self.lattice_size.reshape(1, 3))[0]
        self.size_edit.set_on_value_changed(self._on_array_param_changed)
        self.lattice_panel.add_child(self.size_edit)
        for i, axis in enumerate("XYZ"):
            self.lattice_panel.add_child(gui.Label(f"Subdivisions {axis}"))
            slider = gui.Slider(gui.Slider.INT)
            slider.set_limits(1, 16)
            slider.int_value = self.lattice_subdivs[i]
            slider.set_on_value_changed(self._on_array_param_changed)
            setattr(self, f"subdiv_{axis.lower()}_slider", slider)
            self.lattice_panel.add_child(slider)
        array_panel.add_child(self.lattice_panel)

        panel.add_child(array_panel)

        # ===================== Display =====================
        disp_panel = gui.CollapsableVert("Display", em * 0.3, gui.Margins(0, 0, 0, 0))
        frustum_row = gui.Horiz(em * 0.3)
        frustum_row.add_child(gui.Label("Frustum Scale:"))
        self.frustum_edit = gui.NumberEdit(gui.NumberEdit.DOUBLE)
        self.frustum_edit.double_value = self.frustum_scale
        self.frustum_edit.set_limits(0.01, 0.5)
        frustum_row.add_child(self.frustum_edit)
        disp_panel.add_child(frustum_row)
        sub_row = gui.Horiz(em * 0.3)
        sub_row.add_child(gui.Label("Subsample:"))
        self.subsample_edit = gui.NumberEdit(gui.NumberEdit.INT)
        self.subsample_edit.int_value = 4
        sub_row.add_child(self.subsample_edit)
        disp_panel.add_child(sub_row)
        panel.add_child(disp_panel)

        # ===================== Render Settings =====================
        render_panel = gui.CollapsableVert("Render Settings", em * 0.3, gui.Margins(0, 0, 0, 0))
        size_row = gui.Horiz(em * 0.3)
        size_row.add_child(gui.Label("Width:"))
        self.width_edit = gui.NumberEdit(gui.NumberEdit.INT)
        self.width_edit.int_value = 1024
        size_row.add_child(self.width_edit)
        size_row.add_child(gui.Label("Height:"))
        self.height_edit = gui.NumberEdit(gui.NumberEdit.INT)
        self.height_edit.int_value = 1024
        size_row.add_child(self.height_edit)
        render_panel.add_child(size_row)
        panel.add_child(render_panel)

        # ===================== Actions =====================
        actions_panel = gui.CollapsableVert("Actions", em * 0.3, gui.Margins(0, 0, 0, 0))

        row1 = gui.Horiz(em * 0.3)
        save_json_btn = gui.Button("Save JSON")
        save_json_btn.set_on_clicked(self._save_cameras_json)
        row1.add_child(save_json_btn)
        refresh_btn = gui.Button("Refresh View")
        refresh_btn.set_on_clicked(self._refresh_scene)
        row1.add_child(refresh_btn)
        actions_panel.add_child(row1)

        row2 = gui.Horiz(em * 0.3)
        export_usd_btn = gui.Button("Export USD")
        export_usd_btn.set_on_clicked(self._export_usd)
        row2.add_child(export_usd_btn)
        export_colmap_btn = gui.Button("Export COLMAP")
        export_colmap_btn.set_on_clicked(self._export_colmap)
        row2.add_child(export_colmap_btn)
        actions_panel.add_child(row2)

        reset_btn = gui.Button("Reset View")
        reset_btn.set_on_clicked(self._reset_view)
        actions_panel.add_child(reset_btn)

        panel.add_child(actions_panel)

        # ===================== Info / Log =====================
        self.info_label = gui.Label("Cameras: 0")
        panel.add_child(self.info_label)
        log_panel = gui.CollapsableVert("Log", em * 0.3, gui.Margins(0, 0, 0, 0))
        self.log_label = gui.Label("")
        self.log_lines = []
        log_panel.add_child(self.log_label)
        panel.add_child(log_panel)

        # Layout — panel on left
        self.window.set_on_layout(self._on_layout)
        self.window.add_child(self.scene)
        self.window.add_child(self.axes_widget)
        self.window.add_child(panel)
        self.panel = panel

        self._update_array_panel_visibility()

        # Keyboard shortcuts for tools
        self.scene.set_on_key(self._on_key)

    def _on_layout(self, layout_context):
        r = self.window.content_rect
        panel_width = min(380, int(r.width * 0.3))
        self.panel.frame = gui.Rect(r.x, r.y, panel_width, r.height)
        scene_x = r.x + panel_width
        scene_w = r.width - panel_width
        self.scene.frame = gui.Rect(scene_x, r.y, scene_w, r.height)
        # Axes overlay: 100x100 in bottom-left of viewport
        axes_size = 100
        self.axes_widget.frame = gui.Rect(scene_x + 4, r.y + r.height - axes_size - 4,
                                          axes_size, axes_size)

    def _setup_scene(self):
        bounds = o3d.geometry.AxisAlignedBoundingBox([-5, -5, -5], [5, 5, 5])
        self.scene.setup_camera(60, bounds, [0, 0, 0])
        # Set up axes overlay camera
        axes_bounds = o3d.geometry.AxisAlignedBoundingBox([-1.5, -1.5, -1.5], [1.5, 1.5, 1.5])
        self.axes_widget.setup_camera(60, axes_bounds, [0, 0, 0])
        self.viewport = ViewportController(self.scene, self)
        self.viewport.frame([0, 0, 0], 10.0)
        self._update_gizmo_and_volume()

    # ------------------------------------------------------------------ Log
    def log(self, msg: str):
        self.log_lines.append(msg)
        if len(self.log_lines) > 15:
            self.log_lines = self.log_lines[-15:]
        self.log_label.text = "\n".join(self.log_lines)

    # ------------------------------------------------------------------ Keyboard
    def _on_key(self, event):
        CONSUMED = gui.SceneWidget.EventCallbackResult.CONSUMED
        IGNORED = gui.SceneWidget.EventCallbackResult.IGNORED
        if event.type != gui.KeyEvent.Type.DOWN:
            return IGNORED
        if event.key == gui.KeyName.W:
            self.viewport.active_tool = ViewportController.TOOL_TRANSLATE
            self.tool_combo.selected_index = 0
            return CONSUMED
        elif event.key == gui.KeyName.E:
            self.viewport.active_tool = ViewportController.TOOL_SCALE
            self.tool_combo.selected_index = 1
            return CONSUMED
        elif event.key == gui.KeyName.R:
            self.viewport.active_tool = ViewportController.TOOL_ROTATE
            self.tool_combo.selected_index = 2
            return CONSUMED
        elif event.key == gui.KeyName.F:
            self._fit_view()
            return CONSUMED
        return IGNORED

    def _on_tool_changed(self, name, idx):
        self.viewport.active_tool = idx + 1  # +1 because TOOL_ORBIT=0

    # ------------------------------------------------------------------ Array panel
    def _update_array_panel_visibility(self):
        self.sphere_panel.visible = (self.array_mode == 0)
        self.lattice_panel.visible = (self.array_mode == 1)

    def _on_array_mode_changed(self, name, idx):
        self.array_mode = idx
        self._update_array_panel_visibility()
        self._generate_array(fit_view=False)

    def _on_array_param_changed(self, val):
        v = self.center_edit.vector_value
        self.array_center = np.array(v, dtype=np.float64).flatten()[:3]
        self.sphere_radius = self.radius_slider.double_value
        self.sphere_count = self.count_slider.int_value
        sv = self.size_edit.vector_value
        self.lattice_size = np.array(sv, dtype=np.float64).flatten()[:3]
        self.lattice_subdivs = [
            self.subdiv_x_slider.int_value,
            self.subdiv_y_slider.int_value,
            self.subdiv_z_slider.int_value,
        ]
        self._generate_array(fit_view=False)

    def _sync_center_widget(self):
        self.center_edit.vector_value = o3d.utility.Vector3dVector(
            self.array_center.reshape(1, 3))[0]

    def _generate_array(self, fit_view=True):
        if self.array_mode == 0:
            self.cameras = generate_sphere_cameras(
                count=self.sphere_count,
                radius=self.sphere_radius,
                center=tuple(self.array_center),
            )
        else:
            half = self.lattice_size / 2.0
            self.cameras = generate_camera_grid(
                bbox_min=self.array_center - half,
                bbox_max=self.array_center + half,
                subdivisions=tuple(self.lattice_subdivs),
            )
        self.log(f"Generated {len(self.cameras)} cameras")
        self._refresh_scene(fit_view=fit_view)

    def _auto_fit_array_to_obj(self):
        """Center the array on the mesh but keep radius/size at current values."""
        if self.obj_vertices is None:
            return
        bbox_min, bbox_max = compute_bounding_box(self.obj_vertices, padding=0.0)
        center = (bbox_min + bbox_max) / 2.0
        extent = np.linalg.norm(bbox_max - bbox_min)
        self.array_center = center
        self.frustum_scale = min(0.5, max(0.05, extent * 0.02))
        self._sync_center_widget()
        self.frustum_edit.double_value = self.frustum_scale

    # ------------------------------------------------------------------ Gizmo + Volume update (lightweight)
    def _update_gizmo_and_volume(self):
        """Update only the gizmo and volume wireframe, not the full scene."""
        scene = self.scene.scene
        mat_line = rendering.MaterialRecord()
        mat_line.shader = "unlitLine"
        mat_line.line_width = 2.0

        mat_gizmo = rendering.MaterialRecord()
        mat_gizmo.shader = "defaultUnlit"

        # Remove old gizmo + volume
        for name in ["array_volume", "gizmo_x", "gizmo_y", "gizmo_z"]:
            if scene.has_geometry(name):
                scene.remove_geometry(name)

        # Volume indicator
        if self.array_mode == 0:
            wire = create_sphere_wireframe(self.array_center, self.sphere_radius)
            scene.add_geometry("array_volume", wire, mat_line)
        else:
            half = self.lattice_size / 2.0
            vol = create_bbox_lineset(self.array_center - half, self.array_center + half)
            vol.colors = o3d.utility.Vector3dVector([[0, 1, 1]] * len(np.asarray(vol.lines)))
            scene.add_geometry("array_volume", vol, mat_line)

        # Gizmo
        gs = self._gizmo_size()
        tool = self.viewport.active_tool if hasattr(self, 'viewport') else ViewportController.TOOL_TRANSLATE

        if tool == ViewportController.TOOL_TRANSLATE:
            gizmo_parts = build_translate_gizmo(self.array_center, gs)
        elif tool == ViewportController.TOOL_SCALE:
            gizmo_parts = build_scale_gizmo(self.array_center, gs)
        elif tool == ViewportController.TOOL_ROTATE:
            gizmo_parts = build_rotation_rings(self.array_center, gs)
        else:
            gizmo_parts = build_translate_gizmo(self.array_center, gs)

        for axis, geom in gizmo_parts.items():
            mat = rendering.MaterialRecord()
            if isinstance(geom, o3d.geometry.LineSet):
                mat.shader = "unlitLine"
                mat.line_width = 3.0
            else:
                mat.shader = "defaultUnlit"
                mat.base_color = [*GIZMO_COLORS[axis], 1.0]
            scene.add_geometry(f"gizmo_{axis}", geom, mat)

    # ------------------------------------------------------------------ Browse
    def _browse_obj(self):
        _threaded_dialog(
            lambda: _tk_open_file("Select OBJ", [("OBJ files", "*.obj"), ("All", "*.*")]),
            self._do_load_obj, self.window)

    def _browse_cam_json(self):
        _threaded_dialog(
            lambda: _tk_open_file("Select Cameras JSON", [("JSON", "*.json"), ("All", "*.*")]),
            self._do_load_json, self.window)

    def _browse_abc(self):
        _threaded_dialog(
            lambda: _tk_open_file("Select Alembic", [("Alembic", "*.abc"), ("All", "*.*")]),
            self._do_load_abc, self.window)

    def _browse_exr(self):
        _threaded_dialog(
            lambda: _tk_open_file("Select Position EXR", [("EXR", "*.exr"), ("All", "*.*")]),
            self._do_load_exr, self.window)

    def _browse_beauty(self):
        _threaded_dialog(
            lambda: _tk_open_file("Select Beauty Pass",
                                  [("Images", "*.png;*.jpg;*.jpeg;*.exr"), ("All", "*.*")]),
            self._do_load_beauty, self.window)

    def _do_load_exr(self, path):
        self.exr_field.text_value = path
        self.log(f"Loaded EXR: {os.path.basename(path)}")
        self._try_load_point_cloud()

    def _do_load_beauty(self, path):
        self.beauty_field.text_value = path
        self.log(f"Loaded Beauty: {os.path.basename(path)}")
        self._try_load_point_cloud()

    def _try_load_point_cloud(self):
        """Load and display point cloud if both EXR and beauty are set."""
        exr_path = self.exr_field.text_value.strip()
        beauty_path = self.beauty_field.text_value.strip()
        if not exr_path or not beauty_path:
            return
        if not os.path.isfile(exr_path) or not os.path.isfile(beauty_path):
            return
        self.log("Loading point cloud...")
        from src.image_reader import extract_points
        positions, colors, _ = extract_points(
            exr_path, beauty_path, subsample=self.subsample_edit.int_value)
        self.log(f"  {len(positions)} points")

        scene = self.scene.scene
        if scene.has_geometry("point_cloud"):
            scene.remove_geometry("point_cloud")

        pcd = create_point_cloud(positions, colors)
        mat_pt = rendering.MaterialRecord()
        mat_pt.shader = "defaultUnlit"
        mat_pt.point_size = 3.0
        scene.add_geometry("point_cloud", pcd, mat_pt)

    # ------------------------------------------------------------------ Load
    def _do_load_obj(self, path):
        self.obj_field.text_value = path
        self.log(f"Loading OBJ: {os.path.basename(path)}")
        self.obj_vertices, self.obj_faces = load_obj(path)
        nv = len(self.obj_vertices)
        nf = len(self.obj_faces) if self.obj_faces is not None else 0
        self.log(f"  {nv} vertices, {nf} triangles")
        self.bbox_min, self.bbox_max = compute_bounding_box(self.obj_vertices, padding=0.1)
        self._auto_fit_array_to_obj()
        self.viewport.set_raycast_mesh(self.obj_vertices, self.obj_faces)
        self._refresh_scene()

    def _do_load_json(self, path):
        self.cam_json_field.text_value = path
        self.cameras = load_cameras_json(path)
        self.log(f"Loaded {len(self.cameras)} cameras from JSON")
        self._refresh_scene()

    def _do_load_abc(self, path):
        self.abc_field.text_value = path
        try:
            from src.alembic_reader import read_alembic_cameras
            self.cameras = read_alembic_cameras(path, source='auto')
            self.log(f"Loaded {len(self.cameras)} cameras from .abc")
        except Exception as e:
            self.log(f"Error reading .abc: {e}")
            return
        self._refresh_scene()

    # ------------------------------------------------------------------ Save / Export
    def _save_cameras_json(self):
        if not self.cameras:
            self.log("No cameras to save")
            return
        def _do(path):
            save_cameras_json(self.cameras, path)
            self.cam_json_field.text_value = path
            self.log(f"Saved {len(self.cameras)} cameras to {os.path.basename(path)}")
        _threaded_dialog(
            lambda: _tk_save_file("Save Cameras JSON", [("JSON", "*.json")], ".json"),
            _do, self.window)

    def _export_usd(self):
        if not self.cameras:
            self.log("No cameras to export")
            return
        def _do(path):
            from src.usd_writer import write_cameras_usda
            write_cameras_usda(path, self.cameras)
            self.log(f"Exported {len(self.cameras)} cameras to {os.path.basename(path)}")
        _threaded_dialog(
            lambda: _tk_save_file("Export USD", [("USD ASCII", "*.usda")], ".usda"),
            _do, self.window)

    def _export_colmap(self):
        if not self.cameras:
            self.log("No cameras to export")
            return
        def _do(path):
            self.log(f"Exporting COLMAP to {path}")
            positions = colors = pixel_coords = None
            exr_path = self.exr_field.text_value.strip()
            beauty_path = self.beauty_field.text_value.strip()
            if exr_path and beauty_path and os.path.isfile(exr_path) and os.path.isfile(beauty_path):
                from src.image_reader import extract_points
                positions, colors, pixel_coords = extract_points(
                    exr_path, beauty_path, subsample=self.subsample_edit.int_value)
            write_colmap_dataset(
                output_dir=path,
                cameras=self.cameras,
                render_width=self.width_edit.int_value,
                render_height=self.height_edit.int_value,
                positions=positions, colors=colors, pixel_coords=pixel_coords)
            self.log(f"COLMAP exported to {path}")
        _threaded_dialog(
            lambda: _tk_open_dir("Select COLMAP Output Directory"),
            _do, self.window)

    # ------------------------------------------------------------------ View
    def _compute_scene_bounds(self):
        all_pts = []
        if self.obj_vertices is not None:
            all_pts.append(self.obj_vertices)
        if self.cameras:
            all_pts.append(np.array([c.position for c in self.cameras]))
        if self.array_center is not None:
            if self.array_mode == 0:
                r = self.sphere_radius
                all_pts.append((self.array_center + r).reshape(1, 3))
                all_pts.append((self.array_center - r).reshape(1, 3))
            else:
                half = self.lattice_size / 2.0
                all_pts.append((self.array_center + half).reshape(1, 3))
                all_pts.append((self.array_center - half).reshape(1, 3))
        if not all_pts:
            return np.array([-5, -5, -5]), np.array([5, 5, 5])
        pts = np.vstack(all_pts)
        return pts.min(axis=0), pts.max(axis=0)

    def _fit_view(self):
        bmin, bmax = self._compute_scene_bounds()
        center = (bmin + bmax) / 2.0
        extent = np.linalg.norm(bmax - bmin)
        if extent < 0.01:
            extent = 10.0
        bounds = o3d.geometry.AxisAlignedBoundingBox(bmin.tolist(), bmax.tolist())
        self.scene.setup_camera(60, bounds, center.tolist())
        self.viewport.frame(center, extent)

    def _reset_view(self):
        self._fit_view()

    def _refresh_scene(self, fit_view=True):
        """Rebuild all geometries and update the 3D view."""
        scene = self.scene.scene
        try:
            scene.clear_geometry()
        except Exception:
            pass

        mat_line = rendering.MaterialRecord()
        mat_line.shader = "unlitLine"
        mat_line.line_width = 2.0

        # OBJ mesh
        if self.obj_vertices is not None:
            mesh_geom = create_mesh(self.obj_vertices, self.obj_faces)
            mat_mesh = rendering.MaterialRecord()
            mat_mesh.shader = "defaultLit"
            mat_mesh.base_color = [0.7, 0.7, 0.7, 1.0]
            scene.add_geometry("obj_mesh", mesh_geom, mat_mesh)

        # OBJ bounding box
        if self.bbox_min is not None and self.bbox_max is not None:
            bbox_ls = create_bbox_lineset(self.bbox_min, self.bbox_max)
            scene.add_geometry("bbox", bbox_ls, mat_line)

        # Camera frustums
        if self.cameras:
            frustum_scale = self.frustum_edit.double_value
            all_points, all_lines, all_colors = [], [], []
            offset = 0
            for cam in self.cameras:
                f = create_frustum_lineset(cam, scale=frustum_scale)
                pts = np.asarray(f.points)
                all_points.append(pts)
                all_lines.append(np.asarray(f.lines) + offset)
                all_colors.append(np.asarray(f.colors))
                offset += len(pts)
            if all_points:
                merged = o3d.geometry.LineSet()
                merged.points = o3d.utility.Vector3dVector(np.vstack(all_points))
                merged.lines = o3d.utility.Vector2iVector(np.vstack(all_lines))
                merged.colors = o3d.utility.Vector3dVector(np.vstack(all_colors))
                scene.add_geometry("frustums", merged, mat_line)

        # Point cloud
        exr_path = self.exr_field.text_value.strip()
        beauty_path = self.beauty_field.text_value.strip()
        if exr_path and beauty_path and os.path.isfile(exr_path) and os.path.isfile(beauty_path):
            from src.image_reader import extract_points
            self.log("Loading point cloud...")
            positions, colors, _ = extract_points(
                exr_path, beauty_path, subsample=self.subsample_edit.int_value)
            self.log(f"  {len(positions)} points")
            pcd = create_point_cloud(positions, colors)
            mat_pt = rendering.MaterialRecord()
            mat_pt.shader = "defaultUnlit"
            mat_pt.point_size = 3.0
            scene.add_geometry("point_cloud", pcd, mat_pt)

        # Gizmo + volume (re-add after clear)
        self._update_gizmo_and_volume()

        self.info_label.text = f"Cameras: {len(self.cameras)}"
        if fit_view:
            self._fit_view()
        self.log(f"Scene updated: {len(self.cameras)} cameras")

    def run(self):
        gui.Application.instance.run()


def main():
    app = Octane2ColmapApp()
    app.run()


if __name__ == '__main__':
    main()
