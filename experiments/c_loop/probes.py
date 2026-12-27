import numpy as np
import trimesh
from PIL import Image, ImageDraw
from scipy import ndimage


RESOLUTION_M = 0.00035
MAX_PIXELS = 4_000_000
MAX_DIMENSION = 4096


def _diameter(triangles, height):
    first = triangles.reshape(-1, 3)
    second = triangles[:, [1, 2, 0], :].reshape(-1, 3)
    delta = second[:, 2] - first[:, 2]
    crossing = (
        (delta != 0)
        & (np.minimum(first[:, 2], second[:, 2]) <= height)
        & (np.maximum(first[:, 2], second[:, 2]) >= height)
    )
    fraction = (height - first[crossing, 2]) / delta[crossing]
    points = first[crossing] + fraction[:, None] * (
        second[crossing] - first[crossing]
    )
    coplanar = first[np.abs(first[:, 2] - height) <= 1e-12]
    points = np.concatenate((points, coplanar))
    return float(np.ptp(points[:, :2], axis=0).max()) if len(points) else 0.0


def probe(body: trimesh.Trimesh, handle: trimesh.Trimesh):
    """Widths use maximum XY spans of body sections.
    Shoulder is d80/d95; reach is handle extension beyond body +X.
    Flags are integers; zero clearance/center means no measured opening.
    """
    result = {
        "watertight": 0,
        "positive_volume": 0,
        "volume_m3": 0.0,
        "height_mm": 0.0,
        "max_diameter_mm": 0.0,
        "aspect": 0.0,
        "taper": 0.0,
        "shoulder": 0.0,
        "grasp_width_mm": 0.0,
        "width_ok": 0,
        "peg_mm": 0.0,
        "peg_ok": 0,
        "peg_center_xz_m": [0.0, 0.0],
        "handle_reach_mm": 0.0,
        "raster_skipped": 0,
        "invalid_geometry": 0,
    }
    meshes = (body, handle)
    if any(
        len(mesh.vertices) == 0
        or len(mesh.faces) == 0
        or not np.isfinite(mesh.vertices).all()
        for mesh in meshes
    ):
        result.update(invalid_geometry=1, raster_skipped=1)
        return result

    volumes = [float(mesh.volume) for mesh in meshes]
    if not np.isfinite(volumes).all():
        result.update(invalid_geometry=1, raster_skipped=1)
        return result
    result["watertight"] = int(all(mesh.is_watertight for mesh in meshes))
    result["positive_volume"] = int(all(volume > 0 for volume in volumes))
    result["volume_m3"] = float(sum(volumes))

    lower, upper = np.asarray(body.bounds, dtype=float)
    height = float(upper[2] - lower[2])
    diameter = float(np.max(upper[:2] - lower[:2]))
    triangles = np.asarray(body.triangles)
    widths = [
        _diameter(triangles, lower[2] + fraction * height)
        for fraction in (0.2, 0.5, 0.8, 0.95)
    ]
    width20, width50, width80, width95 = widths
    result.update(
        height_mm=height * 1000,
        max_diameter_mm=diameter * 1000,
        aspect=height / diameter if diameter > 0 else 0.0,
        taper=width80 / width20 if width20 > 0 else 0.0,
        shoulder=width80 / width95 if width95 > 0 else 0.0,
        grasp_width_mm=width50 * 1000,
        width_ok=int(0 < width50 <= 0.105),
        handle_reach_mm=max(0.0, float(handle.bounds[1, 0] - upper[0])) * 1000,
    )

    projected = np.concatenate(
        [np.asarray(mesh.vertices)[:, [0, 2]] for mesh in meshes]
    )
    minimum = projected.min(axis=0)
    maximum = projected.max(axis=0)
    dimensions = np.ceil((maximum - minimum) / RESOLUTION_M) + 5
    if (
        not np.isfinite(dimensions).all()
        or np.max(dimensions) > MAX_DIMENSION
        or np.prod(dimensions) > MAX_PIXELS
    ):
        result["raster_skipped"] = 1
        return result

    columns, rows = map(int, dimensions)
    origin = minimum - 2 * RESOLUTION_M
    image = Image.new("1", (columns, rows), 0)
    drawing = ImageDraw.Draw(image)
    for mesh in meshes:
        projected_triangles = (
            np.asarray(mesh.triangles)[:, :, [0, 2]] - origin
        ) / RESOLUTION_M
        for triangle in projected_triangles:
            drawing.polygon([tuple(point) for point in triangle], fill=1)

    solid = np.asarray(image, dtype=bool)
    holes = ndimage.binary_fill_holes(solid) & ~solid
    if not holes.any():
        return result

    clearance = ndimage.distance_transform_edt(holes)
    centerline = float(lower[0] / 2 + upper[0] / 2)
    coordinates_x = origin[0] + np.arange(columns) * RESOLUTION_M
    clearance[:, coordinates_x <= centerline] = 0
    index = int(np.argmax(clearance))
    row, column = np.unravel_index(index, clearance.shape)
    distance = float(clearance[row, column])
    if distance <= 0:
        return result

    radius_mm = max(0.0, distance - 0.5) * RESOLUTION_M * 1000
    result.update(
        peg_mm=radius_mm,
        peg_ok=int(radius_mm >= 7.0),
        peg_center_xz_m=[
            float(origin[0] + column * RESOLUTION_M),
            float(origin[1] + row * RESOLUTION_M),
        ],
    )
    return result