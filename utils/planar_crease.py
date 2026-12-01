"""Fit two observed package faces that share an image-space crease."""

import cv2
import numpy as np
from scipy.optimize import least_squares


def _fit_plane(points: np.ndarray, tolerance: float, rng: np.random.Generator):
    if len(points) < 40:
        raise ValueError("insufficient plane support")
    triples = points[rng.integers(len(points), size=(400, 3))]
    normals = np.cross(triples[:, 1] - triples[:, 0], triples[:, 2] - triples[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    good = lengths > tolerance ** 2
    if not good.any():
        raise ValueError("no non-degenerate plane")
    normals = normals[good] / lengths[good, None]
    offsets = -(normals * triples[good, 0]).sum(axis=1)
    votes = np.abs(points @ normals.T + offsets) <= tolerance
    support = points[votes[:, np.argmax(votes.sum(axis=0))]]
    if len(support) < 40:
        raise ValueError("insufficient plane consensus")
    center = support.mean(axis=0)
    normal = np.linalg.svd(support - center, full_matrices=False)[2][-1]
    return normal, -normal @ center


def detect_planar_crease(
    depth: np.ndarray, rgb: np.ndarray, intrinsic: np.ndarray, mask: np.ndarray,
) -> np.ndarray:
    """Locate a depth-supported package corner along a visible RGB edge."""
    interior = cv2.erode(
        mask.astype(np.uint8), np.ones((5, 5), np.uint8),
        borderType=cv2.BORDER_CONSTANT, borderValue=0,
    ).astype(bool)
    y, x = np.nonzero(interior & np.isfinite(depth) & (depth > 0))
    if len(x) < 200:
        raise ValueError("insufficient interior samples")
    pixels = np.column_stack((x, y, np.ones(len(x))))
    inv_k = np.linalg.inv(intrinsic)
    points = (pixels @ inv_k.T) * depth[y, x, None]
    tolerance = 0.0025 * float(np.median(points[:, 2]))
    rng = np.random.default_rng(42)
    sample = rng.choice(len(points), min(2500, len(points)), replace=False)

    normal, offset = _fit_plane(points[sample], tolerance, rng)
    first = np.abs(points @ normal + offset) <= tolerance
    other_normal, other_offset = _fit_plane(points[sample[~first[sample]]], tolerance, rng)
    second = ~first & (np.abs(points @ other_normal + other_offset) <= tolerance)
    if (
        min(first.mean(), second.mean()) < 0.10
        or (first | second).mean() < 0.85
        or abs(normal @ other_normal) > np.sqrt(0.5)
        or min(abs(offset), abs(other_offset)) <= tolerance
    ):
        raise ValueError("requires two distinct, well-supported planar faces")
    line = (-normal / offset + other_normal / other_offset) @ inv_k
    line_length = np.linalg.norm(line[:2])
    if line_length <= 1e-10:
        raise ValueError("the plane intersection does not form a visible line")
    line /= line_length
    signed = pixels @ line
    if abs((signed[first] > 0).mean() - (signed[second] > 0).mean()) < 0.80:
        raise ValueError("plane support does not straddle the crease")

    tangent = np.array([-line[1], line[0]])
    span = pixels[:, :2] @ tangent
    first_lo, first_hi = np.quantile(span[first], [0.1, 0.9])
    second_lo, second_hi = np.quantile(span[second], [0.1, 0.9])
    lo, hi = max(first_lo, second_lo), min(first_hi, second_hi)
    if hi - lo < max(8, 0.35 * np.ptp(span)):
        raise ValueError("insufficient shared crease length")
    coordinates = np.linspace(lo, hi, num=int(hi - lo) + 1)
    edge = coordinates[:, None] * tangent - line[2] * line[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (5, 5), 0.75)
    dx = cv2.Sobel(gray, cv2.CV_64F, 1, 0)
    dy = cv2.Sobel(gray, cv2.CV_64F, 0, 1)
    gradient = np.abs(dx * line[0] + dy * line[1])
    threshold = max(12.0, float(np.quantile(gradient[interior], 0.60)))
    height, width = mask.shape
    candidates = []
    for shift in np.linspace(-3.0, 3.0, 13):
        moved = edge + shift * line[:2]
        col, row = np.rint(moved).astype(np.intp).T
        if col.min() < 0 or col.max() >= width or row.min() < 0 or row.max() >= height:
            continue
        contrast = gradient[row, col]
        fraction = (interior[row, col] & (contrast >= threshold)).mean()
        if fraction >= 0.55:
            candidates.append((fraction, np.median(contrast), -abs(shift), moved[[0, -1]]))
    if not candidates:
        raise ValueError("RGB does not support a crease along the two faces")
    return max(candidates, key=lambda candidate: candidate[:3])[-1]


def stitch_planar_crease(
    depth: np.ndarray,
    intrinsic: np.ndarray,
    mask: np.ndarray,
    crease_xy: np.ndarray,
) -> tuple[np.ndarray, dict]:
    """Correct depth along the original rays inside a verified package mask.

    The two ray-plane equations share the caller's visible crease. No points
    are added outside the mask or at pixels with missing depth.
    """
    crease = np.asarray(crease_xy, dtype=np.float64)
    if crease.shape != (2, 2) or not np.isfinite(crease).all():
        raise ValueError("crease_xy must have two finite image endpoints")
    if depth.ndim != 2 or mask.shape != depth.shape or mask.dtype != np.bool_:
        raise ValueError("depth and boolean package mask must use the same image grid")
    line = np.cross(*np.c_[crease, np.ones(2)])
    length = np.linalg.norm(line[:2])
    if length < 8:
        raise ValueError("the visible crease must span at least eight image pixels")
    line /= length

    observed = mask & np.isfinite(depth) & (depth > 0)
    y, x = np.nonzero(observed)
    pixels = np.column_stack((x, y, np.ones(len(y))))
    rays = pixels @ np.linalg.inv(intrinsic).T
    offset_px = pixels @ line
    side = offset_px > 0
    interior = cv2.erode(
        observed.astype(np.uint8), np.ones((5, 5), np.uint8),
        borderType=cv2.BORDER_CONSTANT, borderValue=0,
    )[y, x].astype(bool)
    fit_domain = interior & (np.abs(offset_px) > 4)
    # Hold out entire patches on each side. Points at the crease and silhouette
    # often mix front/background depth and are excluded from the plane fit.
    holdout = ((x // 6 + 2 * (y // 6)) % 5 == 0) & fit_domain
    train = fit_domain & ~holdout
    for face in (side, ~side):
        if np.count_nonzero(train & face) < 40 or np.count_nonzero(holdout & face) < 20:
            raise ValueError("each face needs spatially distributed training and held-out depth")

    measured = depth[y, x].astype(np.float64)
    typical_depth = float(np.median(measured[train]))
    focal = float(np.sqrt(intrinsic[0, 0] * intrinsic[1, 1]))
    # Inverse depth is linear in the ray for a plane. Adding a signed image
    # line to only one plane gives an exact join at every ray on that line.
    design = np.column_stack((rays, np.maximum(offset_px, 0) / focal))
    inverse_z = typical_depth / measured
    start, _, rank, _ = np.linalg.lstsq(design[train], inverse_z[train], rcond=None)
    if rank < design.shape[1]:
        raise ValueError("the observed face samples do not constrain the crease")
    fit = least_squares(
        lambda p: design[train] @ p - inverse_z[train],
        start, loss="soft_l1", f_scale=0.003,
    )
    fitted_inverse = design @ fit.x
    if not fit.success or not np.isfinite(fitted_inverse).all() or np.any(fitted_inverse <= 0):
        raise ValueError("the visible crease does not define two positive-depth faces")

    first_normal = fit.x[:3]
    second_normal = first_normal + fit.x[3] * (line @ intrinsic) / focal
    cosine = np.dot(first_normal, second_normal) / (
        np.linalg.norm(first_normal) * np.linalg.norm(second_normal)
    )
    angle = float(np.rad2deg(np.arccos(np.clip(cosine, -1, 1))))
    if not 40 <= angle <= 140:
        raise ValueError("the two observed faces do not meet at a package corner")
    fitted = typical_depth / fitted_inverse
    residual = np.abs(fitted - measured)
    face_errors = [float(np.quantile(residual[holdout & face], 0.9)) for face in (~side, side)]
    if max(face_errors) > 0.01 * typical_depth:
        raise ValueError("the planar crease does not fit the held-out face samples")

    corrected = depth.copy()
    corrected[y, x] = fitted
    return corrected, {
        "observed_pixels": len(y),
        "heldout_pixels": int(holdout.sum()),
        "face_angle_deg": angle,
        "face_heldout_p90": face_errors,
        "median_depth_change": float(np.median(residual)),
    }
