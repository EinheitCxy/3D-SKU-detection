from utils.matching_box_roles import nested_box_roles


def boxes(*coords):
    return [{"object_id": i, "bbox": xyxy} for i, xyxy in enumerate(coords)]


def test_group_requires_distinct_contained_items_in_each_frame():
    xyxy = [(0, 0, 80, 40), (3, 3, 20, 30), (25, 3, 42, 30), (75, 12, 98, 35)]
    roles = {0: "group", 1: "item", 2: "item"}
    assert nested_box_roles(boxes(*xyxy)) == roles
    zoomed = [tuple(2.5 * x + 8 for x in box) for box in xyxy]
    assert nested_box_roles(boxes(*zoomed)) == roles
    assert nested_box_roles(boxes(xyxy[0], xyxy[1], (4, 4, 21, 31))) == {}
    assert nested_box_roles(boxes(xyxy[0], xyxy[1], xyxy[3])) == {}
