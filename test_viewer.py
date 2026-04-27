"""Launch the camera array viewer. Optionally pass an OBJ file path.

Usage:
    python test_viewer.py
    python test_viewer.py path/to/model.obj
"""

import sys
from src.viewer import show_camera_array_viewer

obj_path = sys.argv[1] if len(sys.argv) > 1 else None
show_camera_array_viewer(obj_path=obj_path)
