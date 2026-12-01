"""Fit the horizontal outside edges of one rectilinear display filmed from all sides."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry import Polygon


@dataclass(frozen=True)
class _Observation:
    gid: int
    frame: int
    points: np.ndarray
    center: np.ndarray


def _camera_loop(centers):
    if len(centers) < 6 or not np.isfinite(centers).all():
        return None
    steps = np.linalg.norm(np.diff(centers, axis=0), axis=1)
    moving = steps[steps > 0.01]
    if len(moving) < 5:
        return None
    gap = np.linalg.norm(centers[0] - centers[-1])
    if gap > min(2.5 * np.quantile(moving, .65), .14 * steps.sum()):
        return None
    ring = Polygon(centers)
    # A short overlap at the start/end of an otherwise closed walk is common.
    parts = [p for p in shapely.get_parts(shapely.make_valid(ring)) if isinstance(p, Polygon)]
    if not parts:
        return None
    main = max(parts, key=lambda p: p.area)
    if main.area < .95 * sum(p.area for p in parts) or main.area < .012 * ring.length**2:
        return None
    return main


def _interior_observations(points, gids, frames, ring):
    # Bound each mask's influence independently of image resolution and distance.
    order = np.lexsort((frames, gids))
    splits = np.flatnonzero((np.diff(frames[order]) != 0) | (np.diff(gids[order]) != 0)) + 1
    observations = []
    shapely.prepare(ring)
    for indices in np.split(order, splits):
        if len(indices) < 12:
            continue
        samples = points[indices[np.linspace(0, len(indices) - 1, min(384, len(indices)), dtype=int)]]
        inside = shapely.contains_xy(ring, *samples.T)
        if inside.mean() < .70:
            continue
        samples = samples[inside]
        i = indices[0]
        observations.append(_Observation(int(gids[i]), int(frames[i]), samples, np.median(samples, axis=0)))
    return observations


def _dominant_axis(centers):
    # Equal weight per product. A distant small mask cannot set an extremum.
    angles = np.deg2rad(np.arange(0., 90., .5))
    axes = np.array([np.cos(angles), np.sin(angles)])
    across = np.array([-axes[1], axes[0]])
    lengths = np.diff(np.quantile(centers @ axes, [.02, .98], axis=0), axis=0)[0]
    widths = np.diff(np.quantile(centers @ across, [.02, .98], axis=0), axis=0)[0]
    i = np.argmin(lengths * widths)
    return axes[:, i] if lengths[i] >= widths[i] else across[:, i]


def _side_observations(observations, axis, product_centers, cameras, forward):
    normal = np.array([-axis[1], axis[0]])
    low, high = np.quantile(product_centers @ normal, [.12, .88])
    width = high - low
    middle = (low + high) / 2
    sides = []
    for sign, edge in ((-1, low), (1, high)):
        sides.append([
            obs for obs in observations
            if abs(obs.center @ normal - edge) <= .32 * width
            and sign * (cameras[obs.frame] @ normal - middle) > .45 * width
            and -sign * (forward[obs.frame] @ normal) >= .50
        ])
    return sides, width


def _side_slope(side, axis):
    if len({o.gid for o in side}) < 4 or len({o.frame for o in side}) < 2:
        return None
    xy = np.array([o.center for o in side])
    along, across = xy @ axis, xy @ np.array([-axis[1], axis[0]])
    spans = np.linspace(*np.quantile(along, [.03, .97]), 9)
    stations = []
    for lo, hi in zip(spans[:-1], spans[1:]):
        use = (along >= lo) & (along <= hi)
        if use.any():
            stations.append((np.median(along[use]), np.median(across[use])))
    if len(stations) < 5:
        return None
    # Compare separated stations so a seam between two boxes has little leverage.
    slopes = [(b[1]-a[1]) / (b[0]-a[0]) for i, a in enumerate(stations)
              for b in stations[i+1:] if b[0]-a[0] > .25 * np.ptp(spans)]
    return float(np.median(slopes)) if slopes else None


def _side_profile(side, sign, axis, normal, width):
    by_gid = {}
    typical = np.median([o.center @ normal for o in side])
    clouds = []
    for obs in side:
        st = obs.points @ np.column_stack((axis, normal))
        st = st[np.abs(st[:, 1] - typical) <= .32 * width]
        if len(st) < 8:
            continue
        by_gid.setdefault(obs.gid, []).append(st[:, 0])
        clouds.append(st)
    if len(by_gid) < 4:
        return None
    intervals = np.array([np.quantile(np.concatenate(group), [.02, .98]) for group in by_gid.values()])
    # Multiple distinct goods must support each tip; a solitary cart or stray mask cannot extend it.
    k = min(3, max(1, len(intervals) // 8))
    lo = np.median(np.sort(intervals[:, 0])[:k])
    hi = np.median(np.sort(intervals[:, 1])[-k:])
    if hi - lo < .12:
        return None
    st = np.concatenate(clouds)
    station_count = int(np.clip(np.ceil((hi - lo) / max(.18, .32 * width)), 5, 24))
    bins = np.linspace(lo, hi, station_count + 1)
    edges = []
    for left, right in zip(bins[:-1], bins[1:]):
        band = st[(st[:, 0] >= left) & (st[:, 0] <= right), 1]
        edges.append(np.quantile(band * sign, .90) * sign if len(band) >= 8 else np.nan)
    edges = np.array(edges)
    seen = np.isfinite(edges)
    if seen.mean() < .85 or np.any(~seen[:-1] & ~seen[1:]):
        return None
    if np.ptp(np.quantile(edges[seen], [.10, .90])) > max(.10, .18 * width):
        return None
    return lo, hi, float(np.median(edges[seen])), int(seen.sum()), len(edges)


def _cap_location(observations, axis, normal, cameras, forward, sign, tip, sides):
    """An independent transverse face may extend to the true short end."""
    low, high = sides
    width = high - low
    points, gids = [], set()
    for obs in observations:
        if (sign * (cameras[obs.frame] @ axis - tip) <= 0
                or -sign * (forward[obs.frame] @ axis) < .55
                or abs(obs.center @ axis - tip) > .45 * width):
            continue
        points.append(obs.points)
        gids.add(obs.gid)
    if len(gids) < 3:
        return None
    points = np.concatenate(points)
    s, t = points @ axis, points @ normal
    bins = np.linspace(low, high, 6)
    depths = []
    for a, b in zip(bins[:-1], bins[1:]):
        cut = s[(t >= a) & (t < b) & (np.abs(s - tip) < .45 * width)]
        depths.append(np.quantile(sign * cut, .90) * sign if len(cut) >= 12 else np.nan)
    depths = np.array(depths)
    seen = np.isfinite(depths)
    if seen.sum() < 4 or np.ptp(depths[seen]) > .22 * width:
        return None
    cap = float(np.median(depths[seen]))
    # An aisle between two displays can disappear inside a wide bin. Require a
    # continuous transverse face, allowing small spaces between adjacent packages.
    on_face = t[(np.abs(s - cap) <= .10 * width) & (t >= low) & (t <= high)]
    occupied = np.flatnonzero(np.histogram(on_face, bins=np.linspace(low, high, 25))[0] >= 4)
    if len(occupied) < 15 or np.max(np.diff(occupied)) > 2:
        return None
    return cap


def _dense_end(grid, heights, axis, normal, cameras, forward, sign, tips, sides):
    """Locate the end panel independently from where the product masks terminate."""
    middle = np.mean(sides)
    width = sides[1] - sides[0]
    estimates = [[], []]
    for frame, camera in enumerate(cameras):
        if -sign * (forward[frame] @ axis) < .45 or sign * (camera @ axis - np.mean(tips)) <= 0:
            continue
        image = grid[frame]
        du = image[1:-1, 2:] - image[1:-1, :-2]
        dv = image[2:, 1:-1] - image[:-2, 1:-1]
        normals = np.cross(du, dv)
        normal_length = np.linalg.norm(normals, axis=2)
        normals /= np.maximum(normal_length[..., None], 1e-12)
        p = image[1:-1, 1:-1]
        valid = ((p[..., 1] >= heights[0]) & (p[..., 1] <= heights[1])
                 & (np.abs(normals[..., [0, 2]] @ axis) >= .65)
                 & (np.linalg.norm(du, axis=2) < .22 * width)
                 & (np.linalg.norm(dv, axis=2) < .22 * width))
        st = p[valid][:, [0, 2]] @ np.column_stack((axis, normal))
        st = st[sign * (st[:, 0] - np.mean(tips)) > 0]
        edges = np.linspace(*sides, 9)
        strips = [st[(st[:, 1] >= a) & (st[:, 1] < b), 0] for a, b in zip(edges[:-1], edges[1:])]
        observed = np.array([np.median(strip) for strip in strips if len(strip) >= 5])
        if len(observed) >= 4 and np.ptp(np.quantile(observed, [.15, .85])) <= .30 * width:
            estimates[int(camera @ normal > middle)].append(np.median(observed))
    if not all(estimates):
        return None
    return [float(np.median(flank)) for flank in estimates]


def fit_orbit_display(points, gids, frames, cameras, forward, *, dense_grid=None, product_heights=None):
    """Return a supported rectangle or a reason to withhold metric measurement."""
    evidence = {"method": "camera_loop_product_envelope", "geometry_source": "corrected_metric_grid"}
    ring = _camera_loop(cameras)
    if ring is None:
        return None, "camera_loop_incomplete", evidence
    obs = _interior_observations(points, gids, frames, ring)
    by_gid = {}
    for o in obs:
        by_gid.setdefault(o.gid, []).append(o.center)
    evidence["interior_product_count"] = len(by_gid)
    if len(by_gid) < 8:
        return None, "insufficient_display_sides", evidence
    product_centers = np.array([np.median(group, axis=0) for group in by_gid.values()])
    forward = forward / np.maximum(np.linalg.norm(forward, axis=1, keepdims=True), 1e-12)
    axis = _dominant_axis(product_centers)
    sides, _ = _side_observations(obs, axis, product_centers, cameras, forward)
    slopes = [_side_slope(side, axis) for side in sides]
    if any(s is None for s in slopes) or abs(np.arctan(slopes[0]) - np.arctan(slopes[1])) > np.deg2rad(12):
        return None, "insufficient_display_sides", evidence
    axis = axis + np.median(slopes) * np.array([-axis[1], axis[0]])
    axis /= np.linalg.norm(axis)
    normal = np.array([-axis[1], axis[0]])
    sides, width = _side_observations(obs, axis, product_centers, cameras, forward)
    if min(map(len, sides)) == 0:
        return None, "insufficient_display_sides", evidence
    profiles = [_side_profile(side, sign, axis, normal, width) for side, sign in zip(sides, (-1, 1))]
    if any(p is None for p in profiles):
        return None, "display_sides_discontinuous", evidence
    a, b = profiles
    left, right = a[2], b[2]
    width = right - left
    evidence.update(side_product_counts=[len({o.gid for o in side}) for side in sides],
                    side_stations=[[p[3], p[4]] for p in profiles],
                    side_end_disagreement_m=[abs(a[0]-b[0]), abs(a[1]-b[1])])
    if width < .08 or max(evidence["side_end_disagreement_m"]) > .55 * width:
        return None, "display_ends_disagree", evidence
    tips = [(a[i] + b[i]) / 2 for i in (0, 1)]
    caps = [_cap_location(obs, axis, normal, cameras, forward, sign, tip, (left, right))
            for sign, tip in zip((-1, 1), tips)]
    evidence["observed_end_faces"] = [cap is not None for cap in caps]
    if all(cap is None for cap in caps):
        return None, "unconfirmed_display_ends", evidence
    start, end = [tip if cap is None else cap for cap, tip in zip(caps, tips)]
    if end <= start:
        return None, "display_ends_disagree", evidence
    corners = np.array([[start, left], [end, left], [end, right], [start, right]])
    polygon = Polygon(corners @ np.stack((axis, normal)))
    if not ring.covers(polygon):
        return None, "camera_loop_incomplete", evidence
    # Where only the side masks terminate, an independent end board seen from
    # both flanks distinguishes a real boundary from missing detections.
    evidence["end_panel_delta_m"] = []
    for i, sign in enumerate((-1, 1)):
        panels = None if dense_grid is None else _dense_end(
            dense_grid, product_heights, axis, normal, cameras, forward, sign, (start, end), (left, right),
        )
        delta = None if panels is None else np.mean(panels) - (start, end)[i]
        evidence["end_panel_delta_m"].append(None if delta is None else float(delta))
        if (delta is None and caps[i] is None) or (delta is not None and abs(delta) > max(.10, .22 * width)):
            return polygon, "unconfirmed_display_ends", evidence
    return polygon, None, evidence
