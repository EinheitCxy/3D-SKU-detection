"""Deliver a Viewer generation as one lossless, client-rendered Surfel file."""
from __future__ import annotations

import argparse
import json
from pathlib import Path, PurePosixPath
import struct
import zlib


_ARRAYS = (
    "positions.f32.bin", "normals.i8.bin", "surfel-u.f16.bin",
    "surfel-v.f16.bin", "surfel-frame.u8.bin", "surfel-depth.f16.bin",
)


def _asset(root: Path, name: str) -> Path:
    if not isinstance(name, str) or not name or "\\" in name:
        raise ValueError(f"Invalid Surfel asset name: {name!r}")
    relative = PurePosixPath(name)
    if relative.is_absolute() or any(part in ("", ".", "..") for part in name.split("/")):
        raise ValueError(f"Invalid Surfel asset name: {name!r}")
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Surfel asset outside generation: {name}")
    return path


def export_scene_surfel(source: Path, output: Path) -> dict:
    """Write SFP1 without baking meshes, re-encoding JPEGs, or reordering slots.

    ``source`` is the generation containing manifest.json and surfel.json.
    JSON/arrays use zlib level 1; original source/thumbnail JPEG bytes are stored
    directly. The file is intended for this project's Viewer, not GLTFLoader.
    """
    root = Path(source).resolve()
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    metadata = json.loads(_asset(root, "surfel.json").read_text(encoding="utf-8"))
    if metadata.get("version") not in (2, 3):
        raise ValueError("Expected Surfel version 2 or 3")
    objects = json.loads(_asset(root, "objects.json").read_text(encoding="utf-8"))
    names = ["manifest.json", "objects.json", "surfel.json", *_ARRAYS]
    if metadata["version"] == 3:
        names.append("surfel-scale.f16.bin")
    if (root / "sku_masterdata.json").is_file():
        names.append("sku_masterdata.json")
    names.extend(frame["texture"] for frame in metadata["frames"])
    names.extend(sorted({observation["thumbnail"] for obj in objects.values()
                         for observation in obj.get("observations", [])}))

    entries, parts = [], []
    offset = 0
    # Keep only compressed bytes between members, avoiding a second full raw
    # scene allocation. One asset may be referenced by several observations.
    for name in dict.fromkeys(names):
        raw = _asset(root, name).read_bytes()
        codec = "deflate" if name.endswith((".bin", ".json")) else "raw"
        data = zlib.compress(raw, level=1) if codec == "deflate" else raw
        entries.append(dict(name=name, offset=offset, size=len(data),
                            raw_size=len(raw), codec=codec))
        parts.append(data)
        offset += len(data)
    header = json.dumps(dict(version=1, entries=entries), ensure_ascii=False,
                        separators=(",", ":")).encode("utf-8")
    prefix = b"SFP1" + struct.pack("<I", len(header))
    output.parent.mkdir(parents=True, exist_ok=True)
    stream = output.open("xb")
    try:
        with stream:
            stream.write(prefix)
            stream.write(header)
            for part in parts:
                stream.write(part)
    except BaseException:
        output.unlink(missing_ok=True)
        raise
    return dict(format="surfel", version=1, output_path=str(output),
                file_bytes=output.stat().st_size,
                source_bytes=sum(entry["raw_size"] for entry in entries),
                point_count=metadata["point_count"], frame_count=len(metadata["frames"]),
                entry_count=len(entries))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("generation", type=Path, help="Published generation directory")
    parser.add_argument("output", type=Path, help="New .sfp file")
    args = parser.parse_args(argv)
    print(json.dumps(export_scene_surfel(args.generation, args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
