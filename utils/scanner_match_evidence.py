"""Use calibrated texture tracks to arbitrate competing Scanner detections."""

from collections import defaultdict
from itertools import combinations

import numpy as np

from .geometry_3d import apply_uniqueness_constraint
from .matching_box_roles import nested_box_roles
from .scanner_gap_tracks import _read_tracking_scene, _votes


def _separate_inputs(votes, boxes, target_boxes):
    """Find boxes hit in different parts by texture on two distinct source products."""
    incoming = defaultdict(list)
    for oid, vote in votes.items():
        incoming[vote.target].append((oid, vote.center))
    candidates = {}
    for target, observations in incoming.items():
        size = target_boxes[target][2:] - target_boxes[target][:2]
        distinct = set()
        for (left, a), (right, b) in combinations(observations, 2):
            l, r = boxes[left], boxes[right]
            overlap_size = np.maximum(0, np.minimum(l[2:], r[2:]) - np.maximum(l[:2], r[:2]))
            min_area = min(np.prod(l[2:]-l[:2]), np.prod(r[2:]-r[:2]))
            if np.prod(overlap_size) <= .2 * min_area and np.any(np.abs(a-b) >= .25 * size):
                distinct.update((left, right))
        if distinct:
            candidates[target] = distinct
    return candidates


def scanner_match_evidence(cache_path, scene_state, image_ids, frame_boxes):
    """Compute shared per-sequence votes once, including evidence around merged detections."""
    signature = tuple(tuple((b["object_id"], tuple(b["bbox"])) for b in rows) for rows in frame_boxes)
    previous = scene_state.get("scanner_match_evidence")
    if previous is not None and previous[0] == signature:
        return previous[1]
    boxes = [{b["object_id"]: np.asarray(b["bbox"]) for b in rows} for rows in frame_boxes]
    roles = [nested_box_roles(rows) for rows in frame_boxes]
    neighbors, reciprocal = {}, {}
    compound = [set() for _ in boxes]
    with np.load(cache_path, allow_pickle=False) as cache:
        if "images" in cache.files:
            order = {int(fid): i for i, fid in enumerate(cache["image_ids"])}
            scene = _read_tracking_scene(cache, [order[fid] for fid in image_ids])
            for j in range(1, len(boxes)):
                i = j - 1
                forward = _votes(i, j, boxes[i], boxes, roles, scene, details=True)
                backward = _votes(j, i, boxes[j], boxes, roles, scene, details=True)
                reciprocal[i] = {a: vote for a, vote in forward.items()
                                 if vote.target in backward and backward[vote.target].target == a}
                neighbors[i, j] = _separate_inputs(forward, boxes[i], boxes[j])
                neighbors[j, i] = _separate_inputs(backward, boxes[j], boxes[i])
            for mid in range(1, len(boxes)-1):
                i, j = mid-1, mid+1
                left, right = neighbors[i, mid], neighbors[j, mid]
                shared = left.keys() & right.keys()
                if not shared:
                    continue
                f = _votes(i, j, set().union(*(left[t] for t in shared)), boxes, roles, scene)
                r = _votes(j, i, set().union(*(right[t] for t in shared)), boxes, roles, scene)
                for t in shared:
                    if roles[mid].get(t) == "group":
                        continue
                    count = sum(f.get(a) in right[t] and r.get(f.get(a)) == a for a in left[t])
                    if count >= 2:
                        compound[mid].add(t)
    evidence = reciprocal, compound
    scene_state["scanner_match_evidence"] = signature, evidence
    return evidence


def _neighboring_boxes(a, b):
    low = np.maximum(a[:2], b[:2])
    high = np.minimum(a[2:], b[2:])
    scale = np.minimum(a[2:] - a[:2], b[2:] - b[:2])
    return bool((np.maximum(low-high, 0) < np.maximum(3, .40 * scale)).all()
                and (np.abs((a[:2]+a[2:]-b[:2]-b[2:]) * .5) <= 1.8 * scale).all())


def reconcile_scanner_candidates(candidates, votes, broad_sources, broad_targets, targets,
                                 *, assign=apply_uniqueness_constraint):
    """Reserve certified neighbor corrections and let unaffected 3D candidates keep competing."""
    pool = []
    for entry in candidates:
        if entry['ref_obj_id'] in broad_sources:
            continue
        valid = [option for option in entry.get('validated_candidates') or (entry,)
                 if option['target_bbox_info']['object_id'] not in broad_targets]
        if valid:
            pool.append({**entry, 'validated_candidates': valid})
    matches = assign(pool)
    if not votes:
        return matches
    video_matches = [m for m in matches if m.get('evidence') == 'rgb_track']
    video_sources = {m['ref_obj_id'] for m in video_matches}
    video_targets = {m['target_bbox_info']['object_id'] for m in video_matches}
    assigned = {m['ref_obj_id']: m['target_bbox_info']['object_id'] for m in matches}
    locked = {}
    for ref, current in assigned.items():
        vote = votes.get(ref)
        if (ref in video_sources or vote is None or vote.target == current
                or vote.target in broad_targets or vote.target in video_targets):
            continue
        if _neighboring_boxes(np.asarray(targets[current]['bbox']), np.asarray(targets[vote.target]['bbox'])):
            locked[ref] = vote
    if not locked:
        return matches
    released = {assigned[ref] for ref in locked}
    for ref, vote in votes.items():
        if ref not in assigned and ref not in broad_sources and vote.target in released:
            locked[ref] = vote
    taken = video_targets | {v.target for v in locked.values()}
    rest = []
    for entry in pool:
        options = [c for c in entry['validated_candidates'] if c['target_bbox_info']['object_id'] not in taken]
        if entry['ref_obj_id'] not in locked and entry['ref_obj_id'] not in video_sources and options:
            rest.append({**entry, 'validated_candidates': options})
    certified = [
        {'ref_obj_id': ref, 'target_bbox_info': targets[vote.target], 'points_in_bbox': vote.hits,
         'total_points': vote.tracked, 'match_ratio': vote.hits/vote.tracked, 'evidence': 'rgb_track'}
        for ref, vote in locked.items()
    ]
    return video_matches + certified + assign(rest)
