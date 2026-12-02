"""Serve the technical Demo, shared Viewer modules and allowlisted example assets."""
from __future__ import annotations

import argparse
import mimetypes
import re
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent
REPORTS = {
    "/evidence/report": REPO / "reports/surfel-client-compare-20261116/README.md",
    "/evidence/models": REPO / "scripts/3d/scanner/profiling_1008.md",
    "/evidence/matching": REPO / "docs/profiling_breakdown.md",
}
STATIC = {"/", "/index.html", "/main.js", "/style.css", "/viewer.html", "/viewer.js", "/viewer-embed.css", "/sample.json"}
LIDAR_SCENES = REPO / "Output/technical-demo-5180/lidar-scenes"
SURFACE_VIEWS = {"/surface-review/", "/surface-review/original", "/surface-review/repaired"}
SURFACE_ASSETS = {"/surface-review/scene.sfp", "/surface-review/original.sfp", "/surface-review/report.json"}


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, dist: Path, sample: Path, lidar_scenes: Path, **kwargs):
        self.dist = dist
        self.sample = sample
        self.lidar_scenes = lidar_scenes
        super().__init__(*args, directory=str(dist), **kwargs)

    def resource(self):
        path = urlsplit(self.path).path
        if path in SURFACE_VIEWS and (self.dist / "surface-review/scene.sfp").is_file():
            return self.dist / "viewer.html"
        if path in SURFACE_ASSETS:
            return self.dist / path[1:]
        if path in STATIC:
            return self.dist / ("index.html" if path == "/" else path[1:])
        if path in REPORTS:
            return REPORTS[path]
        if path == "/viewer-masterdata.json":
            return REPO / "modules/viewer_web/masterdata.json"
        if path == "/media/scan.webm":
            return self.dist / "scan-preview.webm"
        if path == "/sample/scene.sfp":
            return self.dist / "scene.sfp"
        if re.fullmatch(r"/lidar-scenes/(?:index\.json|[a-f0-9]{8}\.sfp)", path):
            return self.lidar_scenes / path.removeprefix("/lidar-scenes/")
        if re.fullmatch(r"/frames/frame-(?:[01][0-9]|2[0-8])\.jpg", path):
            return self.dist / path[1:]
        if re.fullmatch(r"/sample/(?:surfel-texture-\d+|thumbs/\d+_\d+)\.jpg", path):
            return self.sample / path.removeprefix("/sample/")
        return None

    def serve_resource(self, *, head=False):
        file = self.resource()
        if file is None or not file.is_file():
            self.send_error(404)
            return
        size = file.stat().st_size
        start, end = 0, size - 1
        requested_range = self.headers.get("Range") if file.suffix == ".webm" and not head else None
        if requested_range:
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", requested_range)
            if match and any(match.groups()):
                left, right = match.groups()
                start = int(left) if left else max(0, size - int(right))
                end = min(int(right), size - 1) if left and right else size - 1
            else:
                start = size
            if start >= size or end < start:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
        self.send_response(206 if requested_range else 200)
        content_type = "text/plain; charset=utf-8" if file.suffix == ".md" else mimetypes.guess_type(file.name)[0] or "application/octet-stream"
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(end - start + 1))
        if file.suffix == ".sfp":
            self.send_header("Access-Control-Allow-Origin", "*")
        if file.suffix == ".webm":
            self.send_header("Accept-Ranges", "bytes")
            if requested_range:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        if not head:
            try:
                with file.open("rb") as stream:
                    stream.seek(start)
                    remaining = end - start + 1
                    while remaining:
                        chunk = stream.read(min(remaining, 256 * 1024))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def do_GET(self):
        self.serve_resource()

    def do_HEAD(self):
        self.serve_resource(head=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5180)
    parser.add_argument("--dist", type=Path, default=ROOT / "dist", help="Built Demo directory")
    parser.add_argument("--lidar-scenes", type=Path, default=LIDAR_SCENES, help="Published LiDAR catalog and SFP files")
    args = parser.parse_args()
    dist = args.dist.resolve()
    if not all((dist / name).is_file() for name in ("index.html", "scene.sfp", ".sample-generation")):
        parser.error("run npm --prefix modules/technical_demo run build first")
    sample = Path((dist / ".sample-generation").read_text(encoding="utf-8").strip())
    if not (sample / "manifest.json").is_file():
        parser.error("the Demo Viewer generation is missing")
    server = ThreadingHTTPServer((args.host, args.port), partial(Handler, dist=dist, sample=sample, lidar_scenes=args.lidar_scenes.resolve()))
    print(f"Technical demo: http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
