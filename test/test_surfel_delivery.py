"""Lossless SFP1 binary boundary and original image/slot preservation."""
import json
from pathlib import Path
import struct
import zlib

import pytest

from src.surfel_delivery import export_scene_surfel, main


@pytest.fixture
def generation(tmp_path):
    root = tmp_path / "generation"
    (root / "thumbs").mkdir(parents=True)
    files = {
        "manifest.json": json.dumps({"schema_version": "3.0.0", "backend": "PromptDA"}).encode(),
        "objects.json": json.dumps({"7": {"point_ranges": [[1, 2]], "observations": [
            {"thumbnail": "thumbs/7_0.jpg"}, {"thumbnail": "thumbs/7_0.jpg"}]}},
            ensure_ascii=False).encode(),
        "surfel.json": json.dumps({"version": 3, "point_count": 2, "frames": [
            {"texture": "surfel-texture-0.jpg", "intrinsic": [[2, 0, 1], [0, 2, 1], [0, 0, 1]],
             "extrinsic": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]}]}).encode(),
        "sku_masterdata.json": '{"7":{"sku_name":"中文商品"}}'.encode(),
        "positions.f32.bin": struct.pack("<6f", 0, 0, 1, 1, 0, 1),
        "normals.i8.bin": bytes([0, 0, 127] * 2),
        "surfel-u.f16.bin": struct.pack("<6e", 1, 0, 0, 1, 0, 0),
        "surfel-v.f16.bin": struct.pack("<6e", 0, 1, 0, 0, 1, 0),
        "surfel-frame.u8.bin": bytes([0, 0]),
        "surfel-depth.f16.bin": struct.pack("<4e", 1, 1, 1, 1),
        "surfel-scale.f16.bin": struct.pack("<4e", 1, 1, 1, 1),
        "surfel-texture-0.jpg": b"original jpeg bytes\xff\xd9",
        "thumbs/7_0.jpg": b"original thumbnail bytes\xff\xd9",
    }
    for name, content in files.items():
        (root / name).write_bytes(content)
    (root / "colors.u8.bin").write_bytes(b"unused")
    (root / "thumbs/orphan.jpg").write_bytes(b"unreferenced")
    return root, files


def unpack(path):
    content = path.read_bytes()
    assert content[:4] == b"SFP1"
    size = struct.unpack_from("<I", content, 4)[0]
    header = json.loads(content[8:8 + size])
    payload = content[8 + size:]
    assert header["version"] == 1
    files = {}
    for entry in header["entries"]:
        raw = payload[entry["offset"]:entry["offset"] + entry["size"]]
        files[entry["name"]] = zlib.decompress(raw) if entry["codec"] == "deflate" else raw
        assert len(files[entry["name"]]) == entry["raw_size"]
    return header, files


def test_lossless_package_keeps_slot_camera_images_and_sku(generation, tmp_path):
    root, original = generation
    target = tmp_path / "scene.sfp"
    report = export_scene_surfel(root, target)
    header, decoded = unpack(target)
    assert decoded == original
    assert report["file_bytes"] == target.stat().st_size
    assert report["source_bytes"] == sum(map(len, original.values()))
    assert report["point_count"] == 2 and report["frame_count"] == 1
    assert report["entry_count"] == len(original)
    assert all(entry["codec"] == ("raw" if entry["name"].endswith(".jpg") else "deflate")
               for entry in header["entries"])
    assert json.loads(decoded["objects.json"])["7"]["point_ranges"] == [[1, 2]]


def test_v2_without_masterdata_needs_no_scale_sidecar(generation, tmp_path):
    root, original = generation
    metadata = json.loads(original["surfel.json"])
    metadata["version"] = 2
    (root / "surfel.json").write_text(json.dumps(metadata))
    (root / "surfel-scale.f16.bin").unlink()
    (root / "sku_masterdata.json").unlink()
    target = tmp_path / "v2.sfp"
    export_scene_surfel(root, target)
    _, decoded = unpack(target)
    assert "surfel-scale.f16.bin" not in decoded
    assert "sku_masterdata.json" not in decoded


def test_missing_asset_and_bad_source_path_leave_no_output(generation, tmp_path):
    root, original = generation
    (root / "normals.i8.bin").unlink()
    target = tmp_path / "missing.sfp"
    with pytest.raises(FileNotFoundError):
        export_scene_surfel(root, target)
    assert not target.exists()
    (root / "normals.i8.bin").write_bytes(original["normals.i8.bin"])
    metadata = json.loads(original["surfel.json"])
    metadata["frames"][0]["texture"] = "../outside.jpg"
    (root / "surfel.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="asset name"):
        export_scene_surfel(root, target)
    assert not target.exists()


def test_cli_preserves_existing_output(generation, tmp_path, capsys):
    root, _ = generation
    target = tmp_path / "scene.sfp"
    main([str(root), str(target)])
    assert json.loads(capsys.readouterr().out)["format"] == "surfel"
    original = target.read_bytes()
    with pytest.raises(FileExistsError):
        export_scene_surfel(root, target)
    assert target.read_bytes() == original


def test_close_failure_removes_only_new_partial_file(generation, tmp_path, monkeypatch):
    root, _ = generation
    target = tmp_path / "scene.sfp"
    original_open = Path.open

    class FailingClose:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            return self.stream

        def __exit__(self, *_):
            self.stream.close()
            raise OSError("simulated final flush failure")

    def open_file(path, *args, **kwargs):
        stream = original_open(path, *args, **kwargs)
        return FailingClose(stream) if path == target else stream

    monkeypatch.setattr(Path, "open", open_file)
    with pytest.raises(OSError, match="final flush"):
        export_scene_surfel(root, target)
    assert not target.exists()
