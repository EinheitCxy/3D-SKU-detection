"""Run the Scanner workflow from local directories and JSON paths."""

import argparse
import json
import os
from pathlib import Path

from . import DEFAULT_SCENE_FORMAT


def main():
    root = Path.cwd()
    if not (root / "main.py").is_file() or not (root / "config.yaml").is_file():
        raise RuntimeError("Run this entrypoint from the 3D_Recognization repository root")
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("images-dir", "depths-dir", "confidences-dir", "cameras-path", "skus-path", "output-dir"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path, default=Path(os.environ.get(
        "PROMPTDA_MODEL_PATH", root / "PromptDA/checkpoints/vitl/model.ckpt")))
    parser.add_argument("--promptda-repo", type=Path, default=Path(os.environ.get("PROMPTDA_REPO", root / "PromptDA")))
    parser.add_argument("--scene-format", choices=("surfel", "glb"), default=DEFAULT_SCENE_FORMAT)
    args = parser.parse_args()

    from .processor import process_local

    os.environ["PROMPTDA_MODEL_PATH"] = str(args.checkpoint.resolve())
    os.environ["PROMPTDA_REPO"] = str(args.promptda_repo.resolve())
    result = process_local(**{key: value for key, value in vars(args).items()
                              if key not in {"checkpoint", "promptda_repo"}})
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
