"""Restrict a textured Scanner orbit to the display enclosed by the camera path."""

import numpy as np
from scipy import ndimage


def _orbit(extrinsics, rotation):
    if len(extrinsics) < 8:
        return None
    centers = -np.einsum("nij,ni->nj", extrinsics[:, :, :3], extrinsics[:, :, 3])
    cameras = (centers @ rotation.T)[:, [0, 2]]
    look = (extrinsics[:, 2, :3] @ rotation.T)[:, [0, 2]]
    length = np.linalg.norm(look, axis=1)
    if np.min(length) < .45:
        return None
    look = look / length[:, None]
    normal = np.column_stack((-look[:, 1], look[:, 0]))
    center, _, rank, _ = np.linalg.lstsq(normal, (normal * cameras).sum(axis=1), rcond=None)
    if rank < 2:
        return None
    relative = cameras - center
    distance = np.linalg.norm(relative, axis=1)
    if np.min(distance) < .35 or np.quantile(-(relative * look).sum(axis=1) / distance, .1) < .8:
        return None
    angle = np.arctan2(relative[:, 1], relative[:, 0])
    sorted_angle = np.sort(angle)
    gaps = np.diff(np.r_[sorted_angle, sorted_angle[0] + 2 * np.pi])
    travel = np.diff(np.unwrap(angle))
    if np.max(gaps) > np.deg2rad(85) or abs(travel.sum()) < .75 * abs(travel).sum():
        return None
    directions = np.stack((np.cos(np.arange(16)*np.pi/8), np.sin(np.arange(16)*np.pi/8)), axis=1)
    # Intersect support planes around the walk. Stay inside the camera path even
    # on its open end so an adjacent display cannot seed the bounds.
    path_support = (relative @ directions.T).max(axis=0)
    return center, directions, path_support, angle


def _connected_fixture_voxels(points, rotation, center, directions, limits, path, heights, cameras):
    """Grow from goods into adjacent unlabelled surfaces independently seen on the orbit."""
    low, high = heights
    margin = np.clip(.30 * np.median(limits), .38, .75)
    outer = np.minimum(limits + margin, path * .95)
    # Fixed physical cells merge sub-pixel camera/depth jitter. Bound the grid
    # for large islands by also limiting each horizontal dimension to 120 cells.
    cell = max(.05, (outer[0] + outer[8]) / 120, (outer[4] + outer[12]) / 120,
               (high - low) / 100)
    origin = np.array([-outer[8], low, -outer[12]]) - 2 * cell
    grid_shape = np.ceil((np.array([outer[0], high, outer[4]]) - origin) / cell).astype(int) + 3
    counts = np.zeros(grid_shape, dtype=np.uint16)
    core = np.zeros(grid_shape, dtype=bool)
    centers = []
    n, h, w = points.shape[:3]
    stride = max(1, int(np.ceil(max(h, w) / 230)))
    for frame in range(n):
        # One stationary burst must not establish multi-view support.
        if centers and np.min(np.linalg.norm(cameras[frame] - centers, axis=1)) < .14:
            continue
        centers.append(cameras[frame])
        xyz = (points[frame, ::stride, ::stride].reshape(-1, 3) @ rotation.T).copy()
        xyz[:, [0, 2]] -= center
        within_height = (xyz[:, 1] >= low) & (xyz[:, 1] <= high)
        xyz = xyz[within_height]
        projected = xyz[:, [0, 2]] @ directions.T
        inside = (projected <= outer).all(axis=1)
        ijk = np.floor((xyz[inside] - origin) / cell).astype(np.intp)
        occupied = np.zeros(grid_shape, dtype=bool)
        occupied[tuple(ijk.T)] = True
        counts += ndimage.binary_dilation(occupied)
        seed = (projected[inside] <= limits).all(axis=1)
        core[tuple(ijk[seed].T)] = True
    connected = ndimage.binary_propagation(core & (counts >= 2), mask=counts >= 2)
    # Recover silhouette and rack feet within one cell of the supported surface.
    return ndimage.binary_dilation(connected), origin, cell


def scanner_orbit_display_mask(points, regions, extrinsics, level_rotation, ground_height=None):
    """Return a visual crop only for an inward orbit with goods on all sides."""
    rotation = np.asarray(level_rotation)
    orbit = _orbit(extrinsics, rotation)
    if orbit is None:
        return None
    center, directions, path_support, angles = orbit
    n, h, w = regions.shape
    stride = max(1, int(np.ceil(max(h, w) / 120)))
    seeds = []
    groups = set()
    supported = []
    for frame in range(n):
        region = regions[frame, ::stride, ::stride]
        tagged = region >= 0
        if not tagged.any():
            continue
        samples = points[frame, ::stride, ::stride][tagged] @ rotation.T
        support = (samples[:, [0, 2]] - center) @ directions.T
        inside = (support <= .90 * path_support).all(axis=1)
        if inside.sum() < 12 or inside.mean() < .40:
            continue
        seeds.append(samples[inside])
        groups.update(np.unique(region[tagged][inside]).tolist())
        supported.append(frame)
    if len(supported) < max(6, .55*n) or len(groups) < 3:
        return None
    angles = np.sort(angles[supported])
    if np.max(np.diff(np.r_[angles, angles[0] + 2*np.pi])) > np.deg2rad(105):
        return None
    samples = np.concatenate(seeds)
    offsets = (samples[:, [0, 2]] - center) @ directions.T
    support = np.quantile(offsets, .995, axis=0)
    # The object must straddle the viewing target. Room scans commonly see
    # products along walls rather than in the interior of the orbit.
    if np.min(support) < .12 or np.min(support / path_support) < .08:
        return None
    padding = np.clip(.14 * np.median(support), .15, .35)
    support = np.minimum(support + padding, path_support * .95)
    low, high = np.quantile(samples[:, 1], [.005, .995])
    # Include a display plinth below its lowest goods and a margin above
    # partially masked tops. The scene's own ground filter controls floor points.
    lower = low - max(.55, .32*(high-low))
    upper = high + max(.22, .16*(high-low))
    cameras = -np.einsum("nij,ni->nj", extrinsics[:, :, :3], extrinsics[:, :, 3])
    # A tiled floor can link every island in the shop. Keep it out of the
    # connectivity graph; its own fitted ground filter still controls the base.
    growth_floor = low - .04 if ground_height is None else ground_height + .08
    fixture, origin, cell = _connected_fixture_voxels(
        points, rotation, center, directions, support, path_support,
        (growth_floor, upper), cameras,
    )
    # Evaluate opposing pairs of support planes a frame at a time, without an
    # N x H x W x 16 temporary tensor.
    keep = np.empty(regions.shape, dtype=bool)
    fixture_points = 0
    for i, frame in enumerate(points):
        leveled = frame @ rotation.T.astype(frame.dtype, copy=False)
        dx, dz = leveled[..., 0] - center[0], leveled[..., 2] - center[1]
        inside = (leveled[..., 1] >= lower) & (leveled[..., 1] <= upper)
        for j, (a, b) in enumerate(directions[:8]):
            projection = dx*a + dz*b
            inside &= (projection <= support[j]) & (projection >= -support[j+8])
        candidate = (~inside & (leveled[..., 1] >= lower) & (leveled[..., 1] <= upper)
                     & np.isfinite(dx) & np.isfinite(dz))
        coords = np.column_stack((dx[candidate], leveled[..., 1][candidate], dz[candidate]))
        ijk = np.floor((coords - origin) / cell).astype(np.intp)
        within = ((ijk >= 0) & (ijk < fixture.shape)).all(axis=1)
        covered = np.zeros(len(ijk), dtype=bool)
        covered[within] = fixture[tuple(ijk[within].T)]
        inside[candidate] = covered
        fixture_points += int(covered.sum())
        keep[i] = inside
    return keep, {
        "inward_camera_frames": n,
        "frames_with_interior_goods": len(supported),
        "interior_product_ids": len(groups),
        "connected_fixture_points": fixture_points,
        "height_limits_m": [float(lower), float(upper)],
        "horizontal_span_m": (support[:8] + support[8:]).round(3).tolist(),
    }
