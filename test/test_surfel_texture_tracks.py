import cv2
import numpy as np
from PIL import Image

from src.surfel_texture_tracks import instance_track_pairs


def test_image_tracks_use_original_crop_coordinates_and_ignore_disconnected_products(tmp_path):
    rng = np.random.default_rng(17)
    rgb = rng.integers(0, 255, (300, 220, 3), dtype=np.uint8)
    translated = cv2.warpAffine(rgb, np.float32([[1, 0, 8], [0, 1, 4]]), (220, 300))
    paths = []
    for frame, image in enumerate((rgb, translated, translated)):
        path = tmp_path / f"{frame}.png"
        Image.fromarray(image).save(path)
        paths.append(path)
    # The reconstruction has both resized and cropped the original images.
    affine = np.array([[.5, 0, -6.25], [0, .5, -10.25]])
    shape = (3, 128, 94)
    cache = dict(images=np.zeros((*shape, 3), dtype=np.uint8),
                 source_image_sizes=np.tile([220, 300], (3, 1)), affine=np.tile(affine, (3, 1, 1)))
    regions = np.zeros(shape, dtype=np.int32)
    regions[2] = 1
    pairs = instance_track_pairs(cache, regions, paths, {})
    assert set(pairs) == {0}
    pair = pairs[0]
    assert len(pair.source_xy) > 20
    np.testing.assert_allclose(np.median(pair.target_xy - pair.source_xy, axis=0), [4., 2.], atol=.05)
    assert not len(pair.anchor_source_xy)
