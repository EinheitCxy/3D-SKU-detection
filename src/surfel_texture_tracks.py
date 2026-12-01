"""Match texture within corresponding product masks on adjacent Surfel views."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from utils.refinement_correspondences import VideoTrackPair, _mutual_ratio_matches
from utils.rgb_video_tracking import _video_to_processed


def _features(sift, rgb, labels, source, size, affine):
    if not np.any(labels >= 0):
        return {}
    if source is None:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        to_grid = np.eye(2, 3)
    else:
        with Image.open(Path(source)) as image:
            if image.size != tuple(size):
                raise ValueError("Surfel texture dimensions differ from reconstruction input")
            image.thumbnail((1008, 1008), Image.Resampling.LANCZOS)
            gray = np.asarray(image.convert("L"))
        to_grid = _video_to_processed(affine, size, gray)
    if min(gray.shape) < 12:
        return {}
    keys, descriptors = sift.detectAndCompute(gray, None)
    if descriptors is None:
        return {}
    xy = np.asarray([key.pt for key in keys]) @ to_grid[:, :2].T + to_grid[:, 2]
    x, y = np.rint(xy).astype(np.intp).T
    height, width = labels.shape
    inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    x, y = x[inside], y[inside]
    # Only use pixels whose immediate neighborhood belongs to the same product.
    categorical = labels.astype(np.float32)
    kernel = np.ones((3, 3), np.uint8)
    group = labels[y, x]
    stable = (group >= 0) & (group == cv2.erode(categorical, kernel)[y, x])
    stable &= group == cv2.dilate(categorical, kernel)[y, x]
    xy, descriptors, group = xy[inside][stable], descriptors[inside][stable], group[stable]
    return {g: (xy[group == g], descriptors[group == g]) for g in np.unique(group)}


def _face_matches(left, right):
    xs, ys = [], []
    for group in sorted(left.keys() & right.keys()):
        a, ad = left[group]
        b, bd = right[group]
        matches = _mutual_ratio_matches(ad, bd)
        if len(matches) < 8:
            continue
        x = a[[m.queryIdx for m in matches]]
        y = b[[m.trainIdx for m in matches]]
        # SIFT can emit several orientations at the same pixel. Count each location once.
        _, idx = np.unique(np.rint(x), axis=0, return_index=True)
        x, y = x[idx], y[idx]
        if len(x) < 8:
            continue
        _, inliers = cv2.findHomography(x, y, cv2.RANSAC, 1.0)
        if inliers is None or inliers.sum() < max(8, 0.5 * len(x)):
            continue
        ok = inliers.ravel().astype(bool)
        xs.append(x[ok])
        ys.append(y[ok])
    return xs, ys


def instance_track_pairs(cache, regions, source_images, video_pairs):
    """Keep video pose anchors independent of instance-guided feature matches."""
    pairs = dict(video_pairs)
    if len(regions) < 2:
        return pairs
    sift = cv2.SIFT_create(nfeatures=5000, contrastThreshold=0.023)
    previous = {}
    for j, labels in enumerate(regions):
        features = _features(
            sift, cache["images"][j], labels,
            None if source_images is None else source_images[j],
            cache["source_image_sizes"][j], cache["affine"][j],
        )
        i = j - 1
        xs, ys = _face_matches(previous, features)
        previous = features
        if not xs:
            continue
        video = video_pairs.get(i)
        if video is not None:
            xs.insert(0, video.source_xy)
            ys.insert(0, video.target_xy)
        x, y = np.concatenate(xs), np.concatenate(ys)
        _, idx = np.unique(np.rint(x), axis=0, return_index=True)
        empty = np.empty((0, 2))
        pairs[i] = VideoTrackPair(x[idx], y[idx],
                                 empty if video is None else video.anchor_source_xy,
                                 empty if video is None else video.anchor_target_xy)
    return pairs
