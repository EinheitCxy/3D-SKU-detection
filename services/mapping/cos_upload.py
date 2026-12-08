"""Stream the self-contained SFP scene to the configured project COS bucket."""

from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import quote

def upload_scene_surfel(scene_path: Path, task_id: str) -> str:
    from qcloud_cos import CosConfig, CosS3Client

    bucket = os.environ["COS_BUCKET"]
    region = os.environ["COS_REGION"]
    prefix = os.environ["COS_KEY_PREFIX"].strip("/")
    key = f"{prefix}/{task_id}/scene.sfp"
    client = CosS3Client(CosConfig(
        Region=region,
        SecretId=os.environ["COS_SECRET_ID"],
        SecretKey=os.environ["COS_SECRET_KEY"],
        Scheme="https",
        Timeout=120,
    ))
    with Path(scene_path).open("rb") as source:
        client.put_object(
            Bucket=bucket, Key=key, Body=source,
            ContentType="application/octet-stream",
            CacheControl="no-cache",
        )
    return f"https://{bucket}.cos.{region}.myqcloud.com/{quote(key, safe='/._-')}"
