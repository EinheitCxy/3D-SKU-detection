# Repository guidance

Use [AGENTS.md](AGENTS.md) for the repository's working rules and [README.md](README.md) for the product entrypoints. The [development guide](docs/development.md) describes environments, component ownership, and validation. [3D core](docs/3d_core.md) is the implementation contract.

Run Python through uv from the repository root. `main.py` orchestrates the shared pipeline. The Omnio service and its Docker build recipes live in [services/mapping](services/mapping/README.md). The [Web Viewer](modules/viewer_web/README.md) and [technical demo](modules/technical_demo/README.md) use their own Node projects. Model weights, local captures, and generated assets are local inputs or outputs.
