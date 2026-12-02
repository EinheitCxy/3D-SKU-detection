"""Use image tracks and visible package faces to repair Viewer geometry."""

from dataclasses import dataclass
from pathlib import Path
import logging

import numpy as np

from src.surfel_export import grid_tangents
from utils.geometry_refinement import _bilinear_valid, refine_geometry
from utils.planar_crease import detect_planar_crease, stitch_planar_crease
from utils.refinement_correspondences import VideoTrackPair, extract_video_track_pairs
from src.shelf_row_planes import regularize_row_fronts
from src.surfel_face_overlap import align_observed_faces, select_face_owners
from src.surfel_texture_tracks import instance_track_pairs


logger = logging.getLogger(__name__)
_MAX_SOLVE_FRAMES = 16


@dataclass(frozen=True)
class RepairedSurfaces:
    points: np.ndarray
    extrinsic: np.ndarray
    geometry: tuple[np.ndarray, np.ndarray, np.ndarray]
    keep: np.ndarray
    report: dict


def _track_error(x, y, depth_a, depth_b, ka, kb, ea, eb):
    za, good_a, _ = _bilinear_valid(depth_a, x)
    zb, good_b, _ = _bilinear_valid(depth_b, y)
    valid = good_a & good_b
    if np.count_nonzero(valid) < 16:
        return None
    x, y, za, zb = x[valid], y[valid], za[valid], zb[valid]
    ca = (np.c_[x, np.ones(len(x))] @ np.linalg.inv(ka).T) * za[:, None]
    cb = (np.c_[y, np.ones(len(y))] @ np.linalg.inv(kb).T) * zb[:, None]
    pa = (ca - ea[:, 3]) @ ea[:, :3]
    pb = (cb - eb[:, 3]) @ eb[:, :3]
    a_in_b = pa @ eb[:, :3].T + eb[:, 3]
    b_in_a = pb @ ea[:, :3].T + ea[:, 3]
    if np.any(a_in_b[:, 2] <= 0) or np.any(b_in_a[:, 2] <= 0):
        return None
    uv_b = a_in_b @ kb.T
    uv_a = b_in_a @ ka.T
    errors = [
        np.median(np.linalg.norm(uv_b[:, :2] / uv_b[:, 2, None] - y, axis=1)),
        np.median(np.linalg.norm(uv_a[:, :2] / uv_a[:, 2, None] - x, axis=1)),
    ]
    return float(max(errors)), float(np.median(np.linalg.norm(pa - pb, axis=1)))


def _connected_windows(count: int, pairs: dict[int, VideoTrackPair]):
    """Solve within each shot. Large components use bounded, seam-checked windows."""
    first = 0
    for last in range(count):
        if last not in pairs or last - first + 1 == _MAX_SOLVE_FRAMES:
            if last - first >= 2:
                yield first, last
            first = last + 1


def _anchor_solution(depth, extrinsics, scales, reference, anchor):
    """Express the solve in the original coordinate system of one camera."""
    original = reference[anchor]
    refined = extrinsics[anchor]
    scale = float(scales[anchor])
    rotation = refined[:, :3].T @ original[:, :3]
    shift = refined[:, :3].T @ (scale * original[:, 3] - refined[:, 3])
    placed = extrinsics.copy()
    placed[:, :, 3] = (extrinsics[:, :, :3] @ shift + extrinsics[:, :, 3]) / scale
    placed[:, :, :3] = extrinsics[:, :, :3] @ rotation
    placed[anchor] = original
    return depth / scale, placed


def _seams_hold(lo, hi, depth, e, new_d, new_e, k, pairs):
    for left in (lo - 1, hi):
        if left not in pairs:
            continue
        right = left + 1
        pair = pairs[left]
        x, y = pair.anchor_source_xy, pair.anchor_target_xy
        before = _track_error(x, y, depth[left], depth[right], k[left], k[right], e[left], e[right])
        dl, el = (new_d[left - lo], new_e[left - lo]) if left >= lo else (depth[left], e[left])
        dr, er = (new_d[right - lo], new_e[right - lo]) if right <= hi else (depth[right], e[right])
        after = _track_error(x, y, dl, dr, k[left], k[right], el, er)
        if before is None or after is None:
            return False
        step = float(np.median(dl[dl > 0])) / float(k[left, 0, 0])
        if (
            after[0] > max(before[0] + 1.0, 1.10 * before[0])
            or after[1] > max(before[1] + step, 1.15 * before[1])
        ):
            return False
    return True


def _register(depth, k, extrinsics, pairs, image_ids):
    corrected_depth = depth.copy()
    corrected_extrinsics = extrinsics.copy()
    registered_pairs = set()
    segments = []
    for lo, hi in _connected_windows(len(depth), pairs):
        anchors = [pairs[i] for i in range(lo, hi)]
        counts = [len(pair.anchor_source_xy) for pair in anchors]
        left = np.repeat(np.arange(len(anchors)), counts)
        correspondence = {
            "frame_i": left,
            "frame_j": left + 1,
            "xy_i": np.concatenate([p.anchor_source_xy for p in anchors]),
            "xy_j": np.concatenate([p.anchor_target_xy for p in anchors]),
        }
        window = slice(lo, hi + 1)
        record = {"frames": image_ids[window].tolist(), "accepted": False}
        segments.append(record)
        try:
            d, e, metrics = refine_geometry(
                depth[window], k[window], extrinsics[window],
                correspondence, mode="pose-scale",
            )
        except ValueError as error:
            record["reasons"] = [str(error)]
            continue
        record["heldout"] = metrics["metrics"]["heldout"]
        if not metrics["accepted"]:
            record["reasons"] = metrics["rejection_reasons"]
            continue
        if lo == 0:
            anchor_choices = (0,)
        elif hi == len(depth) - 1:
            anchor_choices = (hi - lo,)
        else:
            anchor_choices = (0, hi - lo)
        for anchor in anchor_choices:
            placed_d, placed_e = _anchor_solution(
                d, e, metrics["correction"]["depth_scale"], extrinsics[window], anchor,
            )
            if not _seams_hold(lo, hi, corrected_depth, corrected_extrinsics, placed_d, placed_e, k, pairs):
                continue
            corrected_depth[window] = placed_d
            corrected_extrinsics[window] = placed_e
            registered_pairs.update(range(lo, hi))
            record.update(accepted=True, anchor=int(image_ids[lo + anchor]))
            break
        if not record["accepted"]:
            record["reasons"] = ["boundary_track_error"]
        logger.info("Viewer surface registration %s-%s: %s", image_ids[lo], image_ids[hi], record["accepted"])
    return corrected_depth, corrected_extrinsics, registered_pairs, segments


def repair_viewer_surfaces(
    cache: dict,
    depth: np.ndarray,
    k: np.ndarray,
    regions: np.ndarray,
    region_ids: list[str],
    frame_map: Path | None = None,
    *,
    up=None,
    refine_poses=False,
    source_images=None,
    native_geometry=None,
) -> RepairedSurfaces:
    """Repair only observed surfaces and retain the original point-grid slots."""
    image_ids = cache["image_ids"]
    original_e = cache["extrinsic"]
    d, e = depth, original_e
    video_pairs, segments, corrected = {}, [], set()
    anchor_limit = None
    if frame_map is not None and len(depth) > 1 and np.any((depth > 0) & (cache["confidence"] > 1)):
        video_pairs, diagnostics = extract_video_track_pairs(
            frame_map, image_ids, cache["source_image_sizes"], cache["affine"],
            depth, cache["confidence"], max_matches_per_pair=220,
        )
        anchor_limit = diagnostics["max_anchor_depth"]
        if refine_poses and video_pairs:
            d, e, registered_pairs, segments = _register(depth, k, original_e, video_pairs, image_ids)
            corrected = {frame for i in registered_pairs for frame in (i, i + 1)}
    pairs = instance_track_pairs(cache, regions, source_images, video_pairs)
    creases = []
    # The previous video repair also fits two visible faces of one package. It was
    # validated for model-estimated camera geometry; measured cameras stay fixed.
    for frame in sorted(corrected):
        rgb, labels = cache["images"][frame], regions[frame]
        groups, counts = np.unique(labels[labels >= 0], return_counts=True)
        for group in groups[counts >= 200]:
            region = labels == group
            try:
                crease = detect_planar_crease(d[frame], rgb, k[frame], region)
                fitted, metrics = stitch_planar_crease(d[frame], k[frame], region, crease)
            except ValueError:
                continue
            d[frame] = fitted
            creases.append({
                "global_id": region_ids[group], "frame": int(image_ids[frame]),
                "crease_xy": crease.tolist(), **metrics,
            })
    scanner_report = cache.get("scanner_depth_alignment")
    if scanner_report is None and cache.get("scanner_geometry") and len(d) > 1:
        from src.scanner_depth_fusion import refine_scanner_depth

        d, scanner_frames, scanner_report = refine_scanner_depth(cache["images"], d, k, e, image_ids)
        corrected.update(scanner_frames)
    d, row_frames, row_report = regularize_row_fronts(
        d, k, e, regions, region_ids, image_ids, up,
    )
    d, aligned_frames, observations = align_observed_faces(
        d, k, e, regions, region_ids, image_ids, cache["images"], pairs,
    )
    corrected.update(row_frames)
    corrected.update(aligned_frames)
    points = cache["points"]
    if corrected:
        points = points.copy()
        rows, columns = np.indices(d.shape[1:])
        pixels = np.stack((columns, rows, np.ones_like(rows)), axis=-1)
        for frame in sorted(corrected):
            valid = np.isfinite(d[frame]) & (d[frame] > 0)
            rays = pixels[valid] @ np.linalg.inv(k[frame]).T
            local = rays * d[frame][valid, None]
            points[frame][valid] = (local - e[frame, :, 3]) @ e[frame, :, :3]
    geometry = grid_tangents(points, e) if corrected or native_geometry is None else native_geometry
    keep, fusion = select_face_owners(
        points, geometry, k, e, regions, region_ids, image_ids, cache["images"],
        pairs, np.ones(depth.shape, dtype=bool),
    )
    sweep = None
    if cache.get("scanner_geometry"):
        from src.shelf_sweep_ownership import select_sweep_sources

        keep, sweep = select_sweep_sources(points, geometry[2], k, e, up, regions, keep)
    return RepairedSurfaces(points, e, geometry, keep, {
        "segments": segments,
        "track_breaks": [[int(image_ids[i]), int(image_ids[i + 1])]
                         for i in range(len(image_ids) - 1) if i not in pairs],
        "max_anchor_depth": anchor_limit,
        "creases": creases,
        "scanner_depth_alignment": scanner_report or [],
        "sweep_source_selection": sweep,
        "shelf_rows": row_report,
        "face_alignment": observations,
        "fusion": fusion,
    })
