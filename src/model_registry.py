"""
Versioned model bundles in S3: the single source of truth for production models.

A bundle is the model together with the encoders it was trained with. Bundles
are immutable: once published, a version is never overwritten.

    s3://<bucket>/models/v1/xgb_best_model.pkl
                           freq_encoder.pkl
                           target_encoder.pkl
                           metadata.json        (git commit, metrics, checksums)
    s3://<bucket>/models/v2/...
    s3://<bucket>/models/production.json        {"version": "v2"}  ← what the API serves

Usage (from the project root, with AWS credentials configured):

    python -m src.model_registry publish            # upload models/ as the next version
    python -m src.model_registry publish --promote  # ...and make it the production version
    python -m src.model_registry promote v1         # point production at v1 (rollback)
    python -m src.model_registry list               # show versions and which is live

After promoting, restart the API (e.g. aws ecs update-service --force-new-deployment)
so it loads the new version. Setting the MODEL_VERSION env var overrides the
pointer, which is handy for testing a specific version locally.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import boto3

S3_BUCKET = os.getenv("S3_BUCKET", "housing-regression-data-alice")
REGION = os.getenv("AWS_REGION", "eu-north-1")

MODELS_PREFIX = "models"
POINTER_KEY = f"{MODELS_PREFIX}/production.json"
METADATA_FILE = "metadata.json"

# role -> file name inside a bundle
BUNDLE_FILES = {
    "model": "xgb_best_model.pkl",
    "freq_encoder": "freq_encoder.pkl",
    "target_encoder": "target_encoder.pkl",
}


def _client():
    return boto3.client("s3", region_name=REGION)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _key_exists(s3, bucket: str, key: str) -> bool:
    try:
        s3.head_object(Bucket=bucket, Key=key)
        return True
    except s3.exceptions.ClientError as e:
        if e.response["Error"]["Code"] in ("404", "NoSuchKey", "NotFound"):
            return False
        raise


def _git_info() -> dict:
    def run(*args):
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
    try:
        return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


# ----------------------------
# Reading (used by the API)
# ----------------------------
def list_versions(s3=None, bucket: str = S3_BUCKET) -> list[str]:
    """Published versions, oldest first (only complete bundles, i.e. with metadata.json)."""
    s3 = s3 or _client()
    resp = s3.list_objects_v2(Bucket=bucket, Prefix=f"{MODELS_PREFIX}/v", Delimiter="/")
    nums = []
    for p in resp.get("CommonPrefixes", []):
        name = p["Prefix"].rstrip("/").rsplit("/", 1)[-1]  # "v3"
        if name[1:].isdigit() and _key_exists(s3, bucket, f"{p['Prefix']}{METADATA_FILE}"):
            nums.append(int(name[1:]))
    return [f"v{n}" for n in sorted(nums)]


def get_production_version(s3=None, bucket: str = S3_BUCKET) -> str:
    s3 = s3 or _client()
    try:
        body = s3.get_object(Bucket=bucket, Key=POINTER_KEY)["Body"].read()
    except s3.exceptions.NoSuchKey:
        raise RuntimeError(
            f"No production model set: s3://{bucket}/{POINTER_KEY} is missing. "
            "Run `python -m src.model_registry promote <version>`."
        ) from None
    return json.loads(body)["version"]


def resolve_version(s3=None, bucket: str = S3_BUCKET) -> str:
    """MODEL_VERSION env var if set, otherwise the production pointer in S3."""
    return os.getenv("MODEL_VERSION") or get_production_version(s3, bucket)


def download_bundle(version: str, s3=None, bucket: str = S3_BUCKET, cache_root: Path | str = "models") -> dict:
    """
    Download a bundle to <cache_root>/<version>/ and verify checksums.
    Versions are immutable, so files already in the cache are reused.
    Returns {"model": Path, "freq_encoder": Path, "target_encoder": Path, "metadata": dict}.
    """
    s3 = s3 or _client()
    local_dir = Path(cache_root) / version
    local_dir.mkdir(parents=True, exist_ok=True)

    def fetch(name: str) -> Path:
        path = local_dir / name
        if not path.exists():
            print(f"📥 Downloading {MODELS_PREFIX}/{version}/{name} from S3…")
            tmp = path.with_suffix(path.suffix + ".part")
            s3.download_file(bucket, f"{MODELS_PREFIX}/{version}/{name}", str(tmp))
            tmp.replace(path)
        return path

    metadata = json.loads(fetch(METADATA_FILE).read_text())
    paths = {role: fetch(name) for role, name in BUNDLE_FILES.items()}

    for role, path in paths.items():
        expected = metadata["files"][BUNDLE_FILES[role]]
        if _sha256(path) != expected:
            path.unlink()
            raise RuntimeError(f"Checksum mismatch for {path}; deleted it, retry to re-download.")

    return {**paths, "metadata": metadata}


# ----------------------------
# Writing (run by a person or CI)
# ----------------------------
def publish(
    models_dir: Path | str = "models",
    holdout_path: Path | str = "data/processed/feature_engineered_holdout.csv",
    promote: bool = False,
    s3=None,
    bucket: str = S3_BUCKET,
) -> str:
    """Upload the model + encoders in `models_dir` as the next version. Returns the version."""
    s3 = s3 or _client()
    models_dir = Path(models_dir)

    files = {name: models_dir / name for name in BUNDLE_FILES.values()}
    missing = [str(p) for p in files.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Bundle incomplete, missing: {missing}")

    existing = list_versions(s3, bucket)
    version = f"v{int(existing[-1][1:]) + 1}" if existing else "v1"
    prefix = f"{MODELS_PREFIX}/{version}/"
    if s3.list_objects_v2(Bucket=bucket, Prefix=prefix).get("KeyCount", 0):
        raise RuntimeError(f"s3://{bucket}/{prefix} already has files (an interrupted publish?). Clean it up first.")

    metrics = None
    if Path(holdout_path).exists():
        from src.training_pipeline.eval import evaluate_model  # heavy import, only needed here
        metrics = {"holdout": evaluate_model(model_path=files[BUNDLE_FILES["model"]], eval_path=holdout_path)}

    metadata = {
        "version": version,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": _git_info(),
        "files": {name: _sha256(p) for name, p in files.items()},
        "metrics": metrics,
    }

    for name, path in files.items():
        print(f"⬆️ Uploading {path} → s3://{bucket}/{prefix}{name}")
        s3.upload_file(str(path), bucket, prefix + name)
    # metadata.json goes last: its presence marks the bundle as complete
    s3.put_object(Bucket=bucket, Key=prefix + METADATA_FILE,
                  Body=json.dumps(metadata, indent=2).encode(), ContentType="application/json")
    print(f"✅ Published {version}")

    if promote:
        set_production_version(version, s3, bucket)
    return version


def set_production_version(version: str, s3=None, bucket: str = S3_BUCKET) -> None:
    s3 = s3 or _client()
    if not _key_exists(s3, bucket, f"{MODELS_PREFIX}/{version}/{METADATA_FILE}"):
        raise ValueError(f"{version} is not a published version (no {METADATA_FILE}).")
    s3.put_object(Bucket=bucket, Key=POINTER_KEY,
                  Body=json.dumps({"version": version}).encode(), ContentType="application/json")
    print(f"🚀 Production now points to {version}. Restart the API to load it.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Versioned model bundles in S3.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_pub = sub.add_parser("publish", help="Upload models/ as the next version")
    p_pub.add_argument("--models-dir", default="models")
    p_pub.add_argument("--promote", action="store_true", help="Also make it the production version")
    p_pro = sub.add_parser("promote", help="Point production at an existing version")
    p_pro.add_argument("version")
    sub.add_parser("list", help="List versions and show which is in production")
    args = parser.parse_args(argv)

    if args.cmd == "publish":
        publish(models_dir=args.models_dir, promote=args.promote)
    elif args.cmd == "promote":
        set_production_version(args.version)
    else:
        s3 = _client()
        try:
            live = get_production_version(s3)
        except RuntimeError:
            live = None
        for v in list_versions(s3):
            print(f"{v}{'  ← production' if v == live else ''}")


if __name__ == "__main__":
    main()
