"""Attach a visible unlabeled Surfel to a product corroborated by two cameras."""

import cv2
import numpy as np


def _in_frustum(box, projection, width, height):
    """Conservative rejection when a box lies outside one clipping plane."""
    p = box @ projection[:, :3].T + projection[:, 3]
    x, y, z = p.T
    return not (np.all(z <= 0) or np.all(x < 0) or np.all(y < 0) or
                np.all(x > (width - 1) * z) or np.all(y > (height - 1) * z))


def _box_corners(points):
    lo, hi = points.min(axis=0), points.max(axis=0)
    return np.stack(np.meshgrid(*zip(lo, hi), indexing="ij"), axis=-1).reshape(8, 3)


def transfer_visible_surfel_labels(points, source_indices, instance_labels, *, regions,
                                   depth, intrinsics, extrinsics, valid_indices, original_labels):
    """Assign original observation slots; never invent observations or overwrite SAM labels.

    The dense region grid contains global-ID indices (-1 background, -2
    invalid, 0 and above products). Original labels contain one concrete
    observation slot per valid pixel. Both stay frozen while voting.
    """
    n, h, w = regions.shape
    source_indices = np.asarray(source_indices)
    targets = np.flatnonzero((instance_labels < 0) & (regions.ravel()[source_indices] == -1))
    report = dict(candidates=int(len(targets)), assigned=0, conflict=0, single_view=0)
    if n < 3 or not len(targets):
        return instance_labels, report
    if len(valid_indices) == regions.size:
        slots = original_labels.reshape(regions.shape)
    else:
        slots = np.full(regions.shape, -1, dtype=np.int32)
        slots.ravel()[valid_indices] = original_labels

    e = np.asarray(extrinsics, dtype=np.float32)[:, :3]
    centers = -np.einsum("nij,ni->nj", e[:, :, :3], e[:, :, 3])
    projections = np.asarray(intrinsics @ e, dtype=np.float32)
    xyz = np.asarray(points[targets], dtype=np.float32)
    source_frames = source_indices[targets] // (h * w)
    groups = []
    for source in np.unique(source_frames):
        indices = np.flatnonzero(source_frames == source)
        groups.append((source, indices, _box_corners(xyz[indices])))

    first_group = np.full(len(targets), -1, np.int32)
    first_view = np.full(len(targets), -1, np.int32)
    best_slot = np.full(len(targets), -1, np.int32)
    best_error = np.full(len(targets), np.inf, np.float32)
    corroborated = np.zeros(len(targets), dtype=bool)
    conflict = np.zeros(len(targets), dtype=bool)
    mask_kernel = np.ones((5, 5), np.uint8)
    depth_kernel = np.ones((3, 3), np.uint8)
    for donor, projection in enumerate(projections):
        labels = regions[donor]
        if not (labels >= 0).any():
            continue
        ids = labels.astype(np.float32)
        inside_mask = ((labels >= 0) & (cv2.erode(ids, mask_kernel) == cv2.dilate(ids, mask_kernel)))
        zgrid = np.ascontiguousarray(depth[donor], dtype=np.float32)
        # Reject a depth step at a bottle silhouette or a shelf rail.
        tolerance = 0.006 + 0.012 * zgrid
        depth_spread = cv2.dilate(zgrid, depth_kernel) - cv2.erode(zgrid, depth_kernel)
        reliable = inside_mask & np.isfinite(zgrid) & (zgrid > 0) & (depth_spread < 2 * tolerance)
        for source, indices, box in groups:
            if source == donor or not _in_frustum(box, projection, w, h):
                continue
            q = xyz[indices] @ projection[:, :3].T + projection[:, 3]
            z = q[:, 2]
            inside = (z > 0) & (q[:, 0] >= 2 * z) & (q[:, 0] < (w-3) * z)
            inside &= (q[:, 1] >= 2 * z) & (q[:, 1] < (h-3) * z)
            rows = indices[inside]
            if not len(rows):
                continue
            z = z[inside]
            x, y = np.rint(q[inside, :2] / z[:, None]).astype(np.intp).T
            error = abs(z - zgrid[y, x])
            good = reliable[y, x] & (error <= tolerance[y, x]) & (slots[donor, y, x] >= 0)
            # Both sides of a thin rail can have nearly identical metric depth.
            a = xyz[rows] - centers[source]
            b = xyz[rows] - centers[donor]
            dot = np.einsum("ij,ij->i", a, b)
            good &= dot > 0.45 * np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
            rows, x, y, z, error = rows[good], x[good], y[good], z[good], error[good]
            if not len(rows):
                continue
            vote = labels[y, x]
            fresh = first_view[rows] < 0
            first_group[rows[fresh]] = vote[fresh]
            first_view[rows[fresh]] = donor
            conflict[rows] |= first_group[rows] != vote
            baseline = np.linalg.norm(centers[donor] - centers[first_view[rows]], axis=1)
            corroborated[rows] |= (first_group[rows] == vote) & (baseline >= np.maximum(0.02, 0.015 * z))
            better = error < best_error[rows]
            best_slot[rows[better]] = slots[donor, y[better], x[better]]
            best_error[rows[better]] = error[better]

    apply = corroborated & ~conflict
    report.update(assigned=int(apply.sum()), conflict=int(conflict.sum()),
                  single_view=int(np.sum((first_view >= 0) & ~corroborated & ~conflict)))
    if not np.any(apply):
        return instance_labels, report
    transferred = instance_labels.copy()
    transferred[targets[apply]] = best_slot[apply]
    return transferred, report
