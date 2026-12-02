"""Recognize multi-item boxes from the layout of detections in one image."""

import numpy as np


def nested_box_contents(detections: list[dict]) -> dict[int, tuple[int, ...]]:
    """Identify an enclosing group and the separate items visible inside it.

    A single nested or duplicate prediction is ambiguous. Require two boxes
    that lie mostly inside the group and cover different physical locations.
    Relationships are measured within one image so camera zoom cancels out.
    """
    if len(detections) < 3:
        return {}

    boxes = np.asarray([d["bbox"] for d in detections], dtype=np.float64)
    sizes = np.maximum(boxes[:, 2:] - boxes[:, :2], 0.0)
    areas = sizes[:, 0] * sizes[:, 1]
    intersect_sizes = np.maximum(
        np.minimum(boxes[:, None, 2:], boxes[None, :, 2:])
        - np.maximum(boxes[:, None, :2], boxes[None, :, :2]),
        0.0,
    )
    intersections = intersect_sizes[:, :, 0] * intersect_sizes[:, :, 1]
    inside = (
        (areas[None, :] > 0)
        & (areas[None, :] <= 0.5 * areas[:, None])
        & (intersections >= 0.9 * areas[None, :])
    )
    separate = intersections <= 0.20 * np.minimum(areas[:, None], areas[None, :])
    contents = {}
    for parent in np.flatnonzero(inside.sum(axis=1) >= 2):
        children = np.flatnonzero(inside[parent])
        has_sibling = separate[np.ix_(children, children)].any(axis=1)
        if has_sibling.any():
            contents[detections[parent]["object_id"]] = tuple(
                detections[i]["object_id"] for i in children[has_sibling]
            )
    return contents


def nested_box_roles(detections: list[dict]) -> dict[int, str]:
    contents = nested_box_contents(detections)
    roles = {i: "item" for children in contents.values() for i in children}
    roles.update({i: "group" for i in contents})
    return roles
