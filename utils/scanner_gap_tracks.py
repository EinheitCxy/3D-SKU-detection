"""Reconnect short gaps in detections using the Scanner camera, depth and image texture."""

from collections import Counter, defaultdict
import logging
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from .matching_box_roles import nested_box_roles

logger = logging.getLogger(__name__)


class TextureVote(NamedTuple):
    target: int
    hits: int
    tracked: int
    center: np.ndarray


def _seed(gray, box):
    size = box[2:] - box[:2]
    low = np.maximum(np.ceil(box[:2] + 0.11 * size).astype(int), 0)
    high = np.minimum(np.floor(box[2:] - 0.11 * size).astype(int), gray.shape[::-1])
    if np.min(high - low) < 5:
        return np.empty((0, 2), np.float32)
    x, y = low
    patch = gray[y:high[1], x:high[0]]
    corners = cv2.goodFeaturesToTrack(patch, maxCorners=36, qualityLevel=0.008, minDistance=2.5)
    return corners[:, 0] + low.astype(np.float32) if corners is not None else np.empty((0, 2), np.float32)


def _advance(gray, depth, intrinsic, inverse_k, pose, inverse_pose, i, j, xy):
    """Initialize flow with metric reprojection, then test the observed patch in both directions."""
    height, width = gray[i].shape
    x, y = np.rint(xy).astype(int).T
    z = depth[i, y.clip(0, height-1), x.clip(0, width-1)]
    xyz = (np.column_stack((xy, np.ones(len(xy)))) @ inverse_k[i].T) * z[:, None]
    relative = pose[j] @ inverse_pose[i]
    target_xyz = xyz @ relative[:3, :3].T + relative[:3, 3]
    pix = target_xyz @ intrinsic[j].T
    ahead = np.isfinite(pix).all(axis=1) & (z > 0) & (pix[:, 2] > .05)
    guess = np.zeros_like(xy)
    guess[ahead] = pix[ahead, :2] / pix[ahead, 2:]
    inside = ahead & ((guess >= 3) & (guess < [width-3, height-3])).all(axis=1)
    indices = np.flatnonzero(inside)
    if not len(indices):
        return indices, guess[:0]
    start = xy[indices]
    options = dict(winSize=(13, 13), maxLevel=1, flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
                   criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, .02))
    forward, ok, error = cv2.calcOpticalFlowPyrLK(gray[i], gray[j], start, guess[indices].copy(), **options)
    backward, ok_back, _ = cv2.calcOpticalFlowPyrLK(gray[j], gray[i], forward, start.copy(), **options)
    long_edge = max(width, height)
    valid = ok.ravel().astype(bool) & ok_back.ravel().astype(bool) & (error.ravel() < 24)
    valid &= np.linalg.norm(backward - start, axis=1) < max(.8, long_edge * .0011)
    valid &= np.linalg.norm(forward - guess[indices], axis=1) < max(3., long_edge * .017)
    valid &= ((forward >= 1) & (forward < [width-1, height-1])).all(axis=1)
    u, v = np.rint(forward).astype(int).T
    observed = depth[j, v.clip(0, height-1), u.clip(0, width-1)]
    # Both rays must terminate on the same visible surface. A nearer shelf lip
    # can carry trackable texture while hiding the bottle in the target view.
    valid &= (observed > 0) & (np.abs(observed - pix[indices, 2]) <= np.maximum(.07, .04 * observed))
    return indices[valid], forward[valid]


def _votes(source, target, starts, boxes, roles, scene, *, details=False):
    gray = scene[0]
    keys, seeds, counts = [], [], {}
    for gid in starts:
        points = _seed(gray[source], boxes[source][gid])
        if len(points) >= 6:
            keys.extend([gid] * len(points))
            seeds.append(points)
            counts[gid] = len(points)
    if not seeds or not boxes[target]:
        return {}
    origin = np.concatenate(seeds)
    keys, xy, step = np.array(keys), origin.copy(), 1 if source < target else -1
    for frame in range(source, target, step):
        keep, xy = _advance(*scene, frame, frame + step, xy)
        origin, keys = origin[keep], keys[keep]
        if not len(xy):
            return {}

    target_ids = np.array(list(boxes[target]))
    target_boxes = np.array(list(boxes[target].values()))
    winners = {}
    for gid in np.unique(keys):
        mask = keys == gid
        final = xy[mask]
        if len(final) < max(6, .45 * counts[gid]):
            continue
        hits = ((final[:, None] >= target_boxes[:, :2]) & (final[:, None] <= target_boxes[:, 2:])).all(axis=2)
        totals = hits.sum(axis=0)
        source_role = roles[source].get(gid)
        if source_role:
            conflict = "group" if source_role == "item" else "item"
            totals[[roles[target].get(x) == conflict for x in target_ids]] = 0
        best = int(np.argmax(totals))
        support = int(totals[best])
        runner = int(np.partition(totals, -2)[-2]) if len(totals) >= 2 else 0
        if support < max(6, .78 * len(final)) or support - runner < .25 * len(final):
            continue
        # Require texture distributed over the object, including both image axes.
        samples = origin[mask][hits[:, best]]
        size = boxes[source][gid][2:] - boxes[source][gid][:2]
        if (np.ptp(samples, axis=0) >= .20 * size).all():
            winner = int(target_ids[best])
            winners[int(gid)] = TextureVote(winner, support, len(final),
                                              np.median(final[hits[:, best]], axis=0)) if details else winner
    return winners


def _read_tracking_scene(cache, order=None):
    images = [cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) for rgb in cache["images"]]
    depth = cache["depth"][..., 0]
    intr, extr = cache["intrinsic"], cache["extrinsic"]
    if order is not None and list(order) != list(range(len(images))):
        images = [images[i] for i in order]
        depth, intr, extr = depth[order], intr[order], extr[order]
    if extr.shape[1] == 3:
        extr = np.concatenate((extr, np.tile([0, 0, 0, 1], (len(extr), 1, 1))), axis=1)
    return images, depth, intr, np.linalg.inv(intr), extr, np.linalg.inv(extr)


def gap_links(mapping, cache_path: Path):
    """Accept only mutually unique tracks ending and starting 2 or 3 frames apart."""
    if not mapping:
        return []
    with np.load(cache_path, allow_pickle=False) as cache:
        frame_for = {int(fid): i for i, fid in enumerate(cache["image_ids"])}
        boxes = [dict() for _ in frame_for]
        first, last = defaultdict(set), defaultdict(set)
        affine = cache["source_to_processed_affine"]
        for key, observations in mapping.items():
            if any(row.get("compound_detection") is True for row in observations):
                continue
            gid = int(key)
            seen = []
            for row in observations:
                i = frame_for[row["image_id"]]
                seen.append(i)
                xy = np.asarray(row["bbox"], dtype=float).reshape(2, 2)
                boxes[i][gid] = (xy @ affine[i, :, :2].T + affine[i, :, 2]).reshape(4)
            first[min(seen)].add(gid)
            last[max(seen)].add(gid)
        pairs = [(i, i+d) for i in sorted(last) for d in (2, 3) if first.get(i+d)]
        if not pairs:
            return []
        scene = _read_tracking_scene(cache)
    roles = [nested_box_roles([{"object_id": gid, "bbox": box} for gid, box in frame.items()]) for frame in boxes]
    candidates = []
    for i, j in pairs:
        forward = _votes(i, j, last[i], boxes, roles, scene)
        endpoints = first[j].intersection(forward.values())
        if endpoints:
            reverse = _votes(j, i, endpoints, boxes, roles, scene)
            candidates.extend((a, b) for a, b in forward.items() if reverse.get(b) == a)
    outgoing = Counter(a for a, _ in candidates)
    incoming = Counter(b for _, b in candidates)
    return [(str(a), str(b)) for a, b in candidates if outgoing[a] == incoming[b] == 1]


def reconnect_scanner_tracks(mapping, cache_path: Path):
    links = gap_links(mapping, cache_path)
    # End-to-start links always point strictly forwards, and each track can have
    # at most one predecessor and one successor. Co-occurring items stay distinct.
    successor = dict(links)
    roots = set(successor).difference(successor.values())
    for gid in roots:
        next_id = successor[gid]
        while next_id is not None:
            later = mapping.pop(next_id)
            for obs in later:
                obs["removed"] = True
            mapping[gid].extend(later)
            next_id = successor.get(next_id)
    logger.info("Reconnected %d short Scanner detection gaps", len(links))
    return mapping
