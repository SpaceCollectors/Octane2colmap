"""Generate test USD scenes for both camera array types."""

import numpy as np
from src.usd_writer import write_cameras_usda, make_cube_usda
from src.camera_grid import generate_sphere_cameras, generate_camera_grid

cube_geo = make_cube_usda(center=(0, 0, 0), size=1.0)

# --- Sphere array: 32 cameras on a sphere pointing inward ---
sphere_cams = generate_sphere_cameras(count=32, radius=5.0, center=(0, 0, 0))
write_cameras_usda("test_sphere.usda", sphere_cams, extra_geometry=cube_geo)
print(f"  -> test_sphere.usda  ({len(sphere_cams)} frames)\n")

# --- Cubic lattice: 3x3x3 grid, 6 cubemap faces per node ---
lattice_cams = generate_camera_grid(
    bbox_min=np.array([-2, -2, -2]),
    bbox_max=np.array([2, 2, 2]),
    subdivisions=(3, 3, 3),
)
write_cameras_usda("test_lattice.usda", lattice_cams, extra_geometry=cube_geo)
print(f"  -> test_lattice.usda ({len(lattice_cams)} frames)\n")
