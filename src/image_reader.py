"""Read EXR position passes and beauty passes (PNG/JPG/EXR)."""

import numpy as np
from pathlib import Path

try:
    import OpenEXR
    import Imath
    HAS_OPENEXR = True
except ImportError:
    HAS_OPENEXR = False

from PIL import Image


def _require_openexr():
    if not HAS_OPENEXR:
        raise ImportError("OpenEXR and Imath are required. Install via: pip install OpenEXR Imath")


def read_exr_channels(filepath: str) -> dict[str, np.ndarray]:
    """Read all channels from an EXR file as float32 arrays."""
    _require_openexr()
    exr = OpenEXR.InputFile(filepath)
    header = exr.header()
    dw = header['dataWindow']
    width = dw.max.x - dw.min.x + 1
    height = dw.max.y - dw.min.y + 1

    channels = {}
    pt = Imath.PixelType(Imath.PixelType.FLOAT)
    for name in header['channels']:
        raw = exr.channel(name, pt)
        arr = np.frombuffer(raw, dtype=np.float32).reshape(height, width)
        channels[name] = arr

    exr.close()
    return channels


def read_position_exr(filepath: str) -> np.ndarray:
    """Read position pass EXR. Returns (H, W, 3) float32 array of XYZ world positions."""
    channels = read_exr_channels(filepath)

    # Try common channel naming conventions
    # Standard R/G/B
    if 'R' in channels and 'G' in channels and 'B' in channels:
        x, y, z = channels['R'], channels['G'], channels['B']
    # Named position AOV (e.g., P.X, P.Y, P.Z)
    elif 'P.R' in channels or 'P.X' in channels:
        x = channels.get('P.R', channels.get('P.X'))
        y = channels.get('P.G', channels.get('P.Y'))
        z = channels.get('P.B', channels.get('P.Z'))
    # ViewDirection or WorldPosition AOV
    else:
        # Try to find any triplet of channels
        ch_names = sorted(channels.keys())
        if len(ch_names) >= 3:
            x, y, z = channels[ch_names[0]], channels[ch_names[1]], channels[ch_names[2]]
        else:
            raise ValueError(f"Cannot find XYZ channels in {filepath}. Found: {list(channels.keys())}")

    return np.stack([x, y, z], axis=-1)


def read_beauty(filepath: str) -> np.ndarray:
    """Read beauty pass. Returns (H, W, 3) uint8 RGB array.

    Supports PNG, JPG, and EXR formats.
    """
    path = Path(filepath)
    ext = path.suffix.lower()

    if ext in ('.exr',):
        channels = read_exr_channels(filepath)
        if 'R' in channels and 'G' in channels and 'B' in channels:
            r, g, b = channels['R'], channels['G'], channels['B']
        else:
            ch_names = sorted(channels.keys())
            r, g, b = channels[ch_names[0]], channels[ch_names[1]], channels[ch_names[2]]
        # Tonemap: clamp to [0,1] and convert to uint8
        rgb = np.stack([r, g, b], axis=-1)
        rgb = np.clip(rgb, 0.0, 1.0)
        return (rgb * 255).astype(np.uint8)
    else:
        img = Image.open(filepath).convert('RGB')
        return np.array(img, dtype=np.uint8)


def extract_points(position_path: str, beauty_path: str,
                   subsample: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract 3D points with colors from position + beauty passes.

    Args:
        position_path: Path to position pass EXR.
        beauty_path: Path to beauty pass image.
        subsample: Take every Nth pixel (1 = all pixels).

    Returns:
        positions: (N, 3) float32 world positions (Y-up).
        colors: (N, 3) uint8 RGB colors.
        pixel_coords: (N, 2) int32 pixel coordinates (row, col).
    """
    positions = read_position_exr(position_path)
    colors = read_beauty(beauty_path)

    h_pos, w_pos = positions.shape[:2]
    h_col, w_col = colors.shape[:2]
    if (h_pos, w_pos) != (h_col, w_col):
        raise ValueError(
            f"Resolution mismatch: position pass is {w_pos}x{h_pos}, "
            f"beauty pass is {w_col}x{h_col}"
        )

    # Subsample
    if subsample > 1:
        positions = positions[::subsample, ::subsample]
        colors = colors[::subsample, ::subsample]

    h, w = positions.shape[:2]

    # Flatten
    pos_flat = positions.reshape(-1, 3)
    col_flat = colors.reshape(-1, 3)

    # Generate pixel coordinates
    rows, cols = np.mgrid[0:h, 0:w]
    if subsample > 1:
        rows = (rows * subsample)
        cols = (cols * subsample)
    pixel_coords = np.stack([rows.ravel(), cols.ravel()], axis=-1).astype(np.int32)

    # Filter invalid pixels (zero position, NaN, or Inf)
    valid = np.isfinite(pos_flat).all(axis=1)
    magnitude = np.linalg.norm(pos_flat, axis=1)
    valid &= magnitude > 1e-6  # filter out origin/zero positions

    pos_flat = pos_flat[valid]
    col_flat = col_flat[valid]
    pixel_coords = pixel_coords[valid]

    return pos_flat, col_flat, pixel_coords
