"""Measure one selected product display on the Viewer's horizontal plane."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import shapely
from scipy import ndimage
from shapely.geometry import Polygon


_CELL_M = 0.01
_GAP_RADIUS_M = 0.02
_MAX_HOLE_M2 = 0.04
_DEPTH_TOLERANCE_M = 0.03
_MAX_GRID_CELLS = 4_000_000
_CHUNK_SIZE = 100_000

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class DisplayReference:
    image_id: int
    target: Box
    exclude: tuple[Box, ...]


DisplayTarget = tuple[DisplayReference, ...] | Literal["camera_loop"]


def _parse_box(box: object) -> Box:
    if (
        not isinstance(box, list)
        or len(box) != 4
        or any(type(value) not in (int, float) or not math.isfinite(value) for value in box)
    ):
        raise ValueError("Display boxes must be finite source-image [left, top, right, bottom]")
    left, top, right, bottom = map(float, box)
    if not (0 <= left < right and 0 <= top < bottom):
        raise ValueError("Display boxes must have positive width and height")
    return left, top, right, bottom


def load_display_target(path: Path) -> DisplayTarget:
    """Read source-image target bounds and explicit neighbor exclusions."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and "mode" in data:
        if data["mode"] != "camera_loop" or "views" in data:
            raise ValueError("Use mode=camera_loop for a whole display, or views for reference boxes")
        return "camera_loop"
    views = data.get("views") if isinstance(data, dict) else None
    if not isinstance(views, list) or not views:
        raise ValueError("Display target requires a nonempty views list")
    references = []
    image_ids = set()
    for view in views:
        image_id = view.get("image_id") if isinstance(view, dict) else None
        if type(image_id) is not int or image_id < 0 or image_id in image_ids:
            raise ValueError("Display target views require distinct nonnegative integer image_id values")
        exclusions = view.get("exclude", [])
        if not isinstance(exclusions, list):
            raise ValueError("Display target exclude must be a list of boxes")
        references.append(DisplayReference(
            image_id, _parse_box(view.get("target")), tuple(map(_parse_box, exclusions)),
        ))
        image_ids.add(image_id)
    return tuple(references)


def _in_box(pixel: np.ndarray, box: Box) -> np.ndarray:
    left, top, right, bottom = box
    return (
        (pixel[:, 0] >= left) & (pixel[:, 0] < right)
        & (pixel[:, 1] >= top) & (pixel[:, 1] < bottom)
    )


def _assign_candidates(
    cache: dict,
    products: np.ndarray,
    valid: np.ndarray,
    references: tuple[DisplayReference, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vote on the original 3D points, using only visible reference pixels."""
    grids = cache["points"]
    _, height, width, _ = grids.shape
    frame_size = height * width
    frames = {int(image_id): index for index, image_id in enumerate(cache["image_ids"])}
    flat_points = grids.reshape(-1, 3)
    positive = np.zeros(len(products), dtype=bool)
    negative = np.zeros_like(positive)
    could_belong = np.zeros_like(positive)

    for reference in references:
        if reference.image_id not in frames:
            raise ValueError(f"Display target image_id {reference.image_id} is absent from scene")
        frame = frames[reference.image_id]
        source_w, source_h = cache["source_image_sizes"][frame]
        if any(b[2] > source_w or b[3] > source_h for b in (reference.target, *reference.exclude)):
            raise ValueError(f"Display target boxes exceed source image {reference.image_id}")
        rotation, translation = cache["extrinsic"][frame, :, :3], cache["extrinsic"][frame, :, 3]
        intrinsic = cache["intrinsic"][frame]
        affine = cache["affine"][frame]
        source_from_grid = np.linalg.inv(affine[:, :2])
        start, stop = np.searchsorted(products, [frame * frame_size, (frame + 1) * frame_size])
        reference_product = np.zeros(frame_size, dtype=bool)
        reference_product[products[start:stop] - frame * frame_size] = True

        for offset in range(0, len(products), _CHUNK_SIZE):
            batch = products[offset:offset + _CHUNK_SIZE]
            camera = flat_points[batch] @ rotation.T + translation
            indices = np.flatnonzero(camera[:, 2] > 0)
            rays = camera[indices] @ intrinsic.T
            pixel = rays[:, :2] / rays[:, 2, None]
            in_grid = (
                (pixel[:, 0] >= -0.5) & (pixel[:, 0] < width - 0.5)
                & (pixel[:, 1] >= -0.5) & (pixel[:, 1] < height - 0.5)
            )
            pixel, indices = pixel[in_grid], indices[in_grid]
            source_pixel = (pixel - affine[:, 2]) @ source_from_grid.T
            in_source = _in_box(source_pixel, (0., 0., float(source_w), float(source_h)))
            inside = _in_box(source_pixel, reference.target)
            for exclusion in reference.exclude:
                inside &= ~_in_box(source_pixel, exclusion)
            could_belong[offset + indices[inside]] = True

            columns, rows = np.floor(pixel + 0.5).astype(np.intp).T
            reference_index = rows * width + columns
            grid_index = frame * frame_size + reference_index
            ref_depth = flat_points[grid_index] @ rotation[2] + translation[2]
            visible = (
                in_source & valid[grid_index] & (ref_depth > 0)
                & (np.abs(camera[indices, 2] - ref_depth) <= _DEPTH_TOLERANCE_M)
            )
            negative[offset + indices[visible & ~inside]] = True
            supported = visible & inside & reference_product[reference_index]
            positive[offset + indices[supported]] = True

    selected = positive & ~negative
    unknown = could_belong & ~selected & ~negative
    return selected, negative, unknown


def _outline(points_xz: np.ndarray, excluded_xz: np.ndarray) -> tuple[Polygon | None, str | None]:
    """Polygonize occupied cells and retain the main boundary for review if disconnected."""
    cells = np.floor(points_xz / _CELL_M + 1e-8)
    radius = math.ceil(_GAP_RADIUS_M / _CELL_M)
    pad = radius + 1
    low = cells.min(axis=0) - pad
    width, height = [int(x) for x in (cells.max(axis=0) - low + pad + 1)]
    if width * height > _MAX_GRID_CELLS:
        return None, "target_extent_too_large"
    columns, rows = (cells - low).astype(np.intp).T
    raw = np.zeros((height, width), dtype=bool)
    raw[rows, columns] = True

    excluded_cells = np.floor(excluded_xz / _CELL_M + 1e-8) - low
    in_grid = np.all((excluded_cells >= 0) & (excluded_cells < [width, height]), axis=1)
    excluded_cols, excluded_rows = excluded_cells[in_grid].astype(np.intp).T
    outside = np.zeros_like(raw)
    outside[excluded_rows, excluded_cols] = True
    # Distinct 3D surfaces may share a horizontal cell. Keep independently
    # supported target occupancy, and veto additions over neighbor-only cells.
    outside &= ~raw
    z, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    disk = x*x + z*z <= (_GAP_RADIUS_M / _CELL_M)**2
    occupied = (ndimage.binary_closing(raw, structure=disk) | raw) & ~outside
    components, count = ndimage.label(occupied)
    review_reason = None
    if count != 1:
        sizes = np.bincount(components.ravel(), weights=raw.ravel())
        occupied = components == sizes[1:].argmax() + 1
        review_reason = "target_outline_disconnected"

    filled = ndimage.binary_fill_holes(occupied, structure=np.ones((3, 3), dtype=bool))
    holes = filled & ~occupied
    _, hole_sizes = np.unique(ndimage.label(holes)[0], return_counts=True)
    if review_reason is None and (
        np.any(holes & outside) or np.any(hole_sizes[1:] * _CELL_M**2 > _MAX_HOLE_M2)
    ):
        return None, "target_outline_has_unresolved_holes"

    spans = []
    for row, bits in enumerate(filled):
        edges = np.flatnonzero(np.diff(np.r_[False, bits, False]))
        for start, end in edges.reshape(-1, 2):
            spans.append([low[0] + start, low[1] + row, low[0] + end, low[1] + row + 1])
    geometry = shapely.union_all(shapely.box(*(np.asarray(spans, dtype=float) * _CELL_M).T))
    if not isinstance(geometry, Polygon) or not geometry.is_valid or geometry.interiors:
        return None, "target_outline_invalid"
    rectangle = np.asarray(geometry.minimum_rotated_rectangle.exterior.coords)
    if np.linalg.norm(np.diff(rectangle, axis=0), axis=1).min() <= 2 * _DEPTH_TOLERANCE_M:
        return None, "insufficient_target_depth"
    tolerance = _CELL_M if review_reason else 0
    return geometry.simplify(tolerance, preserve_topology=True), review_reason


def _review(reason: str, outline: list | None = None) -> dict:
    return {
        "status": "needs_review", "area_m2": None, "reason": reason,
        "outline_xz": [] if outline is None else outline,
    }


def _estimate(polygon: Polygon) -> dict:
    corners = np.asarray(polygon.minimum_rotated_rectangle.exterior.coords)
    lengths = np.linalg.norm(np.diff(corners, axis=0), axis=1)
    return {
        "status": "estimated", "area_m2": float(polygon.area), "reason": None,
        "length_m": float(lengths.max()), "width_m": float(lengths.min()),
        "outline_xz": np.asarray(polygon.exterior.coords)[:-1].tolist(),
    }


def measure_display_footprint(
    cache: dict,
    *,
    products: np.ndarray,
    valid: np.ndarray,
    references: DisplayTarget,
    level_rotation: tuple[np.ndarray, bool],
    product_ids: np.ndarray | None = None,
) -> dict:
    """Use full-resolution product points, before the Viewer's display budget."""
    rotation, fitted = level_rotation
    if cache["coordinate_unit"] != "m" or not fitted:
        return _review("metric_horizontal_plane_unavailable")
    if references == "camera_loop":
        from src.orbit_display_footprint import fit_orbit_display

        if product_ids is None or product_ids.shape != products.shape:
            raise ValueError("A camera-loop footprint requires a global ID per product point")
        grids = cache["points"]
        poses = cache["extrinsic"]
        centers = -np.einsum("nji,nj->ni", poses[:, :, :3], poses[:, :, 3])
        horizontal = rotation[[0, 2]].T
        stride = max(1, math.ceil(max(grids.shape[1:3]) / 128))
        dense_grid = grids[:, ::stride, ::stride] @ rotation.T
        dense_grid[~valid.reshape(grids.shape[:3])[:, ::stride, ::stride]] = np.nan
        heights = np.quantile(grids.reshape(-1, 3)[products[::8]] @ rotation[1], [.10, .90]) if len(products) else None
        polygon, reason, evidence = fit_orbit_display(
            grids.reshape(-1, 3)[products] @ horizontal, product_ids,
            products // (grids.shape[1] * grids.shape[2]),
            centers @ horizontal, poses[:, 2, :3] @ horizontal,
            dense_grid=dense_grid, product_heights=heights,
        )
        if reason is not None:
            outline = np.asarray(polygon.exterior.coords)[:-1].tolist() if polygon is not None else None
            result = _review(reason, outline)
        else:
            result = _estimate(polygon)
        return {**result, **evidence}
    selected, excluded, unknown = _assign_candidates(cache, products, valid, references)
    if not selected.any():
        return _review("no_confirmed_target_points")
    grids = cache["points"]
    flat_points = grids.reshape(-1, 3)
    to_xz = rotation[[0, 2]].T
    target_xz = flat_points[products[selected]] @ to_xz
    excluded_xz = flat_points[products[excluded]] @ to_xz
    polygon, reason = _outline(target_xz, excluded_xz)
    if polygon is None:
        return _review(reason)
    coords = np.asarray(polygon.exterior.coords)[:-1].tolist()
    if reason is not None:
        return _review(reason, coords)

    _, height, width, _ = grids.shape
    frames = np.unique(products[selected] // (height * width))
    poses = cache["extrinsic"][frames]
    centers = -np.einsum("nji,nj->ni", poses[:, :, :3], poses[:, :, 3])
    if np.linalg.norm(centers - centers[0], axis=1).max() <= _DEPTH_TOLERANCE_M:
        return _review("insufficient_view_coverage", coords)
    if unknown.any():
        unknown_xz = flat_points[products[unknown]] @ to_xz
        supported = polygon.buffer(_DEPTH_TOLERANCE_M)
        if not shapely.intersects_xy(supported, *unknown_xz.T).all():
            return _review("unconfirmed_target_boundary", coords)
    return _estimate(polygon)
