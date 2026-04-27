"""Minimal Alembic (.abc) Ogawa-format reader for camera extraction.

Parses the Ogawa binary tree and navigates the Alembic object hierarchy
to extract camera transforms and properties.

Ogawa binary format:
  - Header: "Ogawa" magic (5 bytes) + frozen flag + version + root position
  - Groups: uint64 numChildren + uint64[numChildren] child pointers
  - Data:   uint64 size + raw bytes
  - Child pointer encoding:
      bit 63 = 0 → child is a GROUP at that file position
      bit 63 = 1 → child is DATA at (position & 0x7FFFFFFFFFFFFFFF)
      0x0000000000000000 = empty group
      0x8000000000000000 = empty data

Alembic archive layout (children of root Ogawa group):
  [0] DATA: library version
  [1] DATA: file version
  [2] GROUP: root object ("/")
  [3] DATA: archive metadata
  [4] DATA: time sampling
  [5] DATA: indexed metadata

Alembic object group layout:
  [0]    GROUP: compound properties for this object
  [1..N] GROUP: child object groups
  [last] DATA:  object header (name, child names, metadata refs)
"""

import struct
import numpy as np
from src.camera_loader import Camera


# --- Ogawa binary reader ---

DATA_BIT = 1 << 63
EMPTY_GROUP = 0x0000000000000000
EMPTY_DATA = 0x8000000000000000


class OgawaReader:
    """Low-level reader for Ogawa binary archives."""

    def __init__(self, filepath: str):
        with open(filepath, 'rb') as f:
            self.buf = f.read()
        self.size = len(self.buf)
        self.root_pos = self._read_header()

    def _read_header(self) -> int:
        if self.size < 24:
            raise ValueError("File too small to be Alembic")

        # Ogawa header: "Ogawa" (5 bytes) + frozen (1) + version (2) + root_pos (8)
        if self.buf[:5] == b'Ogawa':
            if self.buf[5] != 0xFF:
                raise ValueError("Non-frozen Ogawa archive")
            pos = struct.unpack_from('<Q', self.buf, 8)[0]
            if 0 < pos < self.size:
                return pos

        if self.buf[:4] == b'\x89HDF':
            raise ValueError(
                "HDF5-based Alembic file. Only Ogawa format is supported.\n"
                "Re-export with Ogawa backend (default in Blender/Houdini/Maya)."
            )

        raise ValueError("Not a valid Ogawa-format Alembic file")

    def group(self, pos: int) -> list[tuple[bool, int]]:
        """Read children of a group. Returns [(is_data, child_pos), ...].

        is_data=True means the child is a data block.
        is_data=False means the child is a sub-group.
        """
        if pos < 0 or pos + 8 > self.size:
            return []
        n = struct.unpack_from('<Q', self.buf, pos)[0]
        if n == 0 or n > 100_000 or pos + 8 + n * 8 > self.size:
            return []
        children = []
        for i in range(n):
            ptr = struct.unpack_from('<Q', self.buf, pos + 8 + i * 8)[0]
            if ptr == EMPTY_GROUP or ptr == EMPTY_DATA:
                children.append((ptr == EMPTY_DATA, 0))
            else:
                is_data = bool(ptr & DATA_BIT)
                child_pos = ptr & ~DATA_BIT
                children.append((is_data, child_pos))
        return children

    def data(self, pos: int) -> bytes:
        """Read a data block at the given position."""
        if pos <= 0 or pos + 8 > self.size:
            return b''
        sz = struct.unpack_from('<Q', self.buf, pos)[0]
        if sz == 0 or pos + 8 + sz > self.size:
            return b''
        return self.buf[pos + 8: pos + 8 + sz]


# --- Data extraction ---

def _find_name_in_header(og: OgawaReader, header_pos: int) -> str:
    """Extract object name from header data block.

    Header format: uint32-length-prefixed strings. The first readable
    string is typically the object name.
    """
    raw = og.data(header_pos)
    if len(raw) < 5:
        return ""
    # Read first uint32-length-prefixed string
    slen = struct.unpack_from('<I', raw, 0)[0]
    if 0 < slen < 200 and 4 + slen <= len(raw):
        try:
            return raw[4:4 + slen].decode('utf-8')
        except UnicodeDecodeError:
            pass
    return ""


def _try_parse_matrix(og: OgawaReader, data_pos: int) -> np.ndarray | None:
    """Try to parse a 4x4 matrix from a data block (with or without digest prefix)."""
    raw = og.data(data_pos)
    for prefix in (0, 16):
        payload = len(raw) - prefix
        if payload == 128:  # 16 * 8 bytes
            vals = struct.unpack_from('<16d', raw, prefix)
            mat = np.array(vals, dtype=np.float64).reshape(4, 4)
            if abs(mat[3, 3] - 1.0) < 1e-6:
                return mat
    return None


def _scan_for_all_matrices(og: OgawaReader, group_pos: int, depth: int = 0) -> list[np.ndarray]:
    """Recursively search for ALL 4x4 transform matrices in the group tree.

    For animated Xforms, multiple matrices are stored as separate samples
    in a sub-group (one data block per frame).

    Returns list of matrices in row-major Imath convention.
    """
    if depth > 8:
        return []
    children = og.group(group_pos)
    if not children:
        return []

    # Check if this group directly contains multiple matrix samples
    # (animated .vals property: each child is one frame)
    if len(children) > 2:
        matrices = []
        for is_data, pos in children:
            if not is_data or pos == 0:
                continue
            mat = _try_parse_matrix(og, pos)
            if mat is not None:
                matrices.append(mat)
        if len(matrices) > 1:
            return matrices

    # Check individual data children for a single matrix
    for is_data, pos in children:
        if is_data and pos > 0:
            mat = _try_parse_matrix(og, pos)
            if mat is not None:
                return [mat]

    # Recurse into sub-groups
    for is_data, pos in children:
        if not is_data and pos > 0:
            result = _scan_for_all_matrices(og, pos, depth + 1)
            if result:
                return result
    return []


def _scan_for_camera_params(og: OgawaReader, group_pos: int, depth: int = 0) -> dict | None:
    """Recursively search for camera parameters (16 doubles).

    AbcGeom Camera stores core params as 16 float64 values:
      [0] focalLength (mm)
      [1] horizontalAperture (cm)
      [2] horizontalFilmOffset (cm)
      [3] verticalAperture (cm)
      [4] verticalFilmOffset (cm)
      [5] lensSqueezeRatio
      [6-9] overscan, [10] fStop, [11] focusDistance
      [12-13] shutter, [14] nearClip, [15] farClip
    """
    if depth > 8:
        return None
    children = og.group(group_pos)
    if not children:
        return None

    for is_data, pos in children:
        if not is_data or pos == 0:
            continue
        raw = og.data(pos)
        for prefix in (0, 16):
            payload = len(raw) - prefix
            if payload == 128:
                vals = struct.unpack_from('<16d', raw, prefix)
                focal = vals[0]
                h_ap = vals[1]    # horizontalAperture (cm)
                v_ap = vals[3]    # verticalAperture (cm) — index 3, NOT 2
                squeeze = vals[5]
                # Validate: focal reasonable, apertures small positive (cm),
                # squeeze ratio ~1.0
                if (0.5 < focal < 2000 and 0.01 < h_ap < 100
                        and 0.01 < v_ap < 100 and 0.1 < squeeze < 10):
                    return {
                        'focal_length': focal,
                        'h_aperture_cm': h_ap,
                        'v_aperture_cm': v_ap,
                        'near_clip': vals[14] if vals[14] > 0 else 0.1,
                        'far_clip': vals[15] if vals[15] > 0 else 1000.0,
                    }

    for is_data, pos in children:
        if not is_data and pos > 0:
            result = _scan_for_camera_params(og, pos, depth + 1)
            if result is not None:
                return result
    return None


def _has_schema(og: OgawaReader, group_pos: int, schema_name: bytes) -> bool:
    """Check if any data block in this group's subtree contains the schema name."""
    children = og.group(group_pos)
    for is_data, pos in children:
        if is_data and pos > 0:
            raw = og.data(pos)
            if schema_name in raw:
                return True
    return False


# --- Main traversal ---

def _process_object(og: OgawaReader, obj_pos: int, parent_matrices: list[np.ndarray],
                    cameras: list[Camera], coord_convert: np.ndarray | None):
    """Process an Alembic object group and recurse into children.

    parent_matrices is a list of world matrices (one per time sample) from
    the parent hierarchy. For static parents, it's a single-element list.
    """
    children = og.group(obj_pos)
    n = len(children)
    if n < 2:
        return

    # Object layout:
    #   [0]     GROUP: compound properties
    #   [1..N-2] GROUP: child objects
    #   [N-1]   DATA: object header

    # Read header (last child, must be data)
    last_is_data, last_pos = children[n - 1]
    if not last_is_data or last_pos == 0:
        return

    name = _find_name_in_header(og, last_pos)

    # Compound properties are at child[0] (first child, must be a group)
    prop_pos = None
    first_is_data, first_pos = children[0]
    if not first_is_data and first_pos > 0:
        prop_pos = first_pos

    # Check if this object has an Xform compound property
    is_xform = prop_pos is not None and _has_schema(og, prop_pos, b'.xform')

    # Extract this object's local transform(s)
    local_matrices = [np.eye(4, dtype=np.float64)]
    if is_xform and prop_pos is not None:
        raw_matrices = _scan_for_all_matrices(og, prop_pos)
        if raw_matrices:
            # Alembic row-major (Imath) → column-major: transpose each
            local_matrices = [m.T for m in raw_matrices]

    # Compute world matrices by combining parent × local for each time sample.
    # If parent has N samples and local has M samples:
    #   - If N == M: multiply pairwise
    #   - If M == 1 (static local): broadcast local to all parent samples
    #   - If N == 1 (static parent): broadcast parent to all local samples
    n_parent = len(parent_matrices)
    n_local = len(local_matrices)

    if n_parent > 1 and n_local > 1 and n_parent == n_local:
        world_matrices = [parent_matrices[i] @ local_matrices[i]
                          for i in range(n_parent)]
    elif n_local > 1:
        # Animated local, static parent
        world_matrices = [parent_matrices[0] @ lm for lm in local_matrices]
    elif n_parent > 1:
        # Static local, animated parent
        world_matrices = [pm @ local_matrices[0] for pm in parent_matrices]
    else:
        world_matrices = [parent_matrices[0] @ local_matrices[0]]

    # Check child objects for CameraShape
    for i in range(1, n - 1):
        child_is_data, child_pos = children[i]
        if child_is_data or child_pos == 0:
            continue

        child_children = og.group(child_pos)
        if not child_children:
            continue

        # Check if this child has camera params in its compound properties
        child_prop_pos = None
        c_first_is_data, c_first_pos = child_children[0]
        if not c_first_is_data and c_first_pos > 0:
            child_prop_pos = c_first_pos

        if child_prop_pos is not None:
            params = _scan_for_camera_params(og, child_prop_pos)
            if params is None:
                continue  # Not a camera — skip

            focal = params['focal_length']
            sw = params['h_aperture_cm'] * 10  # cm → mm
            sh = params['v_aperture_cm'] * 10
            nc = params.get('near_clip', 0.1)
            fc = params.get('far_clip', 1000.0)

            # Create one Camera per time sample
            for frame_idx, wm in enumerate(world_matrices):
                if coord_convert is not None:
                    wm = coord_convert @ wm

                if len(world_matrices) > 1:
                    cam_name = f"{frame_idx:04d}"
                else:
                    cam_name = name or "Camera"

                cam = Camera(
                    name=cam_name,
                    world_matrix=wm.copy(),
                    focal_length=focal,
                    sensor_width=sw,
                    sensor_height=sh,
                    near_clip=nc,
                    far_clip=fc,
                )
                cameras.append(cam)

    # Recurse into child objects, passing ALL world matrices
    for i in range(1, n - 1):
        child_is_data, child_pos = children[i]
        if not child_is_data and child_pos > 0:
            _process_object(og, child_pos, world_matrices, cameras, coord_convert)


# Blender Z-up to Y-up conversion matrix
BLENDER_ZUP_TO_YUP = np.array([
    [1, 0, 0, 0],
    [0, 0, 1, 0],
    [0, -1, 0, 0],
    [0, 0, 0, 1],
], dtype=np.float64)


def read_alembic_cameras(filepath: str, source: str = 'auto') -> list[Camera]:
    """Extract cameras from an Alembic (.abc) file.

    Args:
        filepath: Path to the .abc file.
        source: Coordinate convention of the source file:
            'auto' - try to detect
            'blender' - Blender Z-up, apply conversion to Y-up
            'yup' - already Y-up (Maya, Houdini, Softimage)

    Returns:
        List of Camera objects in Y-up coordinates.
    """
    og = OgawaReader(filepath)

    # Archive root group
    archive_children = og.group(og.root_pos)
    if len(archive_children) < 3:
        raise ValueError("Invalid Alembic archive: too few children in root group")

    # Root object is at child index 2
    root_obj_is_data, root_obj_pos = archive_children[2]
    if root_obj_is_data:
        raise ValueError("Invalid Alembic archive: child[2] is data, expected group")

    # Detect source application
    detected_app = ""
    if len(archive_children) > 3:
        meta_is_data, meta_pos = archive_children[3]
        if meta_is_data and meta_pos > 0:
            meta = og.data(meta_pos)
            if b'Blender' in meta:
                detected_app = "blender"

    # Apply coordinate conversion only if explicitly requested
    # By default ('auto'), we keep native coordinates and let the viewer adapt
    coord_convert = None
    if source == 'blender' or (source == 'zup_to_yup'):
        coord_convert = BLENDER_ZUP_TO_YUP

    cameras: list[Camera] = []
    _process_object(og, root_obj_pos, [np.eye(4, dtype=np.float64)],
                    cameras, coord_convert)

    if not cameras:
        raise ValueError(
            f"No cameras found in {filepath}.\n"
            "Make sure the .abc file contains camera objects."
        )

    return cameras
