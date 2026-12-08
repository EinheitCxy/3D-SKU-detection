"""Optional image-header identity for BSON lists that have lost their filenames."""

from __future__ import annotations

import io
import json
import logging

from PIL import Image

MARKER = "scanner_frame"
JPEG_PREFIX = MARKER + ":"
logger = logging.getLogger(__name__)


def read_frame_identity(encoded: bytes) -> dict | None:
    """Read our PNG text / JPEG ImageDescription without decoding image pixels."""
    if MARKER.encode("ascii") not in encoded:
        return None
    with Image.open(io.BytesIO(encoded)) as image:
        if image.format == "PNG":
            text = image.info.get(MARKER)
        elif image.format == "JPEG":
            text = image.getexif().get(270)  # TIFF ImageDescription in EXIF APP1.
            if not isinstance(text, str) or not text.startswith(JPEG_PREFIX):
                return None
            text = text[len(JPEG_PREFIX):]
        else:
            return None
    if text is None:
        return None
    identity = json.loads(text)
    if (not isinstance(identity, dict)
            or not isinstance(identity.get("scan_id"), str) or not identity["scan_id"]
            or type(identity.get("frame_id")) is not int or identity["frame_id"] < 0):
        raise ValueError("scanner_frame must contain scan_id and an integer frame_id in seconds")
    return identity


def align_frame_inputs(inputs):
    """Align only complete embedded identities; otherwise preserve every input list.

    SKU entries belong to the original RGB positions, never sensor-list positions.
    The returned mapping reuses the original encoded bytes and JSON objects.
    """
    media = ["images"]
    if {"depths", "confidences"} & inputs.keys():
        media += ["depths", "confidences"]
    identities = {
        field: [read_frame_identity(image) for image in inputs[field]] for field in media
    }
    if any(not records or any(record is None for record in records)
           for records in identities.values()):
        logger.info("Scanner frame metadata absent/incomplete: keeping incoming list order")
        return inputs

    scans = {record["scan_id"] for records in identities.values() for record in records}
    cameras = inputs.get("cameras")
    if len(scans) != 1 or (cameras is not None and cameras.get("scan_id") is not None
                          and cameras["scan_id"] not in scans):
        raise ValueError("scanner_frame scan_id differs between media or cameras")
    ids = (sorted(int(key) for key in cameras["frames"]) if cameras is not None
           else sorted(record["frame_id"] for record in identities["images"]))
    permutations = {}
    for field, records in identities.items():
        by_id = {record["frame_id"]: index for index, record in enumerate(records)}
        if len(by_id) != len(records):
            raise ValueError(f"scanner_frame duplicate frame_id in {field}")
        if set(by_id) != set(ids):
            raise ValueError(f"scanner_frame IDs in {field} do not match camera/RGB frame IDs")
        permutations[field] = [by_id[frame_id] for frame_id in ids]
    if len(inputs["skus"]) != len(inputs["images"]):
        raise ValueError("Embedded frame pairing requires one SKU entry per incoming image")
    aligned = dict(inputs)
    for field, permutation in permutations.items():
        aligned[field] = [inputs[field][index] for index in permutation]
    aligned["skus"] = [inputs["skus"][index] for index in permutations["images"]]
    logger.info("Scanner frame metadata applied: %d frames, RGB/SKU and sensors aligned", len(ids))
    return aligned
