import os
import json
import hashlib
import shutil
import subprocess
import urllib.request
import urllib.error

import pandas as pd

from pathlib import Path
from typing import Optional
from urllib.parse import unquote, urlparse


# ============================================================
# GLOBAL CONFIGURATION
# ============================================================

# Người dùng chỉ cần thay đổi biến này để đổi nơi lưu tất cả dữ liệu.
BASE_OUTPUT_DIR = (
    Path(os.getenv("VIDEO_OUTPUT_DIR", "train/videos")).expanduser().resolve()
)

# Download configuration
CHUNK_SIZE = 1024 * 1024  # 1 MB
USER_AGENT = "Mozilla/5.0"

# Frame extraction configuration
FRAME_FPS = 1
FRAME_WIDTH = 448
FRAME_QUALITY = 3

# HTTP timeout
HTTP_TIMEOUT = 60

# Manifest filename
MANIFEST_NAME = ".cache.json"


# ============================================================
# UTILITIES
# ============================================================


def get_filename_from_url(url: str, fallback: str = "video.mp4") -> str:
    parsed_path = urlparse(url).path
    name = unquote(Path(parsed_path).name)
    return name if name else fallback


def calculate_sha256(path: Path) -> str:
    sha256 = hashlib.sha256()

    with open(path, "rb") as f:
        while chunk := f.read(CHUNK_SIZE):
            sha256.update(chunk)

    return sha256.hexdigest()


def load_manifest(path: Path) -> dict:
    if not path.exists():
        return {}

    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


def save_manifest(path: Path, data: dict):
    temp_path = path.with_suffix(".tmp")

    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    os.replace(temp_path, path)


def get_remote_metadata(url: str) -> dict:
    """
    Fetch metadata without downloading the actual file.
    """
    req = urllib.request.Request(
        url,
        method="HEAD",
        headers={"User-Agent": USER_AGENT},
    )

    try:
        with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as response:
            return {
                "etag": response.headers.get("ETag"),
                "last_modified": response.headers.get("Last-Modified"),
                "content_length": response.headers.get("Content-Length"),
            }
    except (urllib.error.URLError, OSError):
        return {}


def remote_version_changed(old_metadata: dict, new_metadata: dict) -> bool:
    """
    Only compare metadata fields available on both sides.
    """
    for key in ("etag", "last_modified", "content_length"):
        old_value = old_metadata.get(key)
        new_value = new_metadata.get(key)

        if old_value and new_value and old_value != new_value:
            return True

    return False


# ============================================================
# DOWNLOAD
# ============================================================


def download_video(
    url: str,
    destination: Path,
    expected_size: Optional[int] = None,
) -> dict:
    temp_path = destination.with_name(destination.name + ".part")

    req = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT},
    )

    sha256 = hashlib.sha256()
    downloaded = 0

    try:
        with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as response:
            if response.status != 200:
                raise RuntimeError(f"Unexpected HTTP status: {response.status}")

            response_size = response.headers.get("Content-Length")

            if response_size is not None:
                response_size = int(response_size)

                if expected_size is not None and response_size != expected_size:
                    raise RuntimeError(
                        f"Remote size mismatch: expected {expected_size}, "
                        f"got {response_size}"
                    )

                expected_size = response_size

            with open(temp_path, "wb") as f:
                while chunk := response.read(CHUNK_SIZE):
                    f.write(chunk)
                    sha256.update(chunk)
                    downloaded += len(chunk)

        if expected_size is not None and downloaded != expected_size:
            raise RuntimeError(
                f"Incomplete download: expected {expected_size}, got {downloaded}"
            )

        # Commit only after successful download.
        os.replace(temp_path, destination)

        return {
            "size": downloaded,
            "sha256": sha256.hexdigest(),
        }

    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


# ============================================================
# CACHE VALIDATION
# ============================================================


def is_video_cached(
    video_path: Path,
    cache: dict,
    url: str,
    remote_metadata: dict,
) -> bool:
    if not video_path.is_file():
        return False

    if cache.get("url") != url:
        return False

    if not cache.get("downloaded"):
        return False

    # Check local file size.
    if video_path.stat().st_size != cache.get("size"):
        return False

    # Check local file integrity.
    actual_hash = calculate_sha256(video_path)

    if actual_hash != cache.get("sha256"):
        return False

    # Detect remote version changes when metadata is available.
    if remote_version_changed(
        cache.get("remote_metadata", {}),
        remote_metadata,
    ):
        return False

    return True


def are_frames_cached(
    frames_path: Path,
    cache: dict,
    video_hash: str,
) -> bool:
    if not cache.get("extracted"):
        return False

    if cache.get("extracted_from") != video_hash:
        return False

    if not frames_path.is_dir():
        return False

    frames = list(frames_path.glob("*.jpg"))

    expected_count = cache.get("frames_count", 0)

    if expected_count <= 0 or len(frames) != expected_count:
        return False

    return all(frame.stat().st_size > 0 for frame in frames)


# ============================================================
# FRAME EXTRACTION
# ============================================================


def extract_frames(
    video_path: Path,
    frames_path: Path,
) -> int:
    temp_frames = frames_path.with_name(frames_path.name + ".tmp")

    # Remove incomplete previous extraction.
    if temp_frames.exists():
        shutil.rmtree(temp_frames)

    temp_frames.mkdir(parents=True, exist_ok=True)

    frame_pattern = str(temp_frames / "%06d.jpg")

    cmd = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vf",
        f"fps={FRAME_FPS},scale={FRAME_WIDTH}:-2",
        "-start_number",
        "0",
        "-q:v",
        str(FRAME_QUALITY),
        frame_pattern,
    ]

    try:
        subprocess.run(cmd, check=True)

        frames = list(temp_frames.glob("*.jpg"))

        if not frames:
            raise RuntimeError("FFmpeg produced no frames.")

        # Replace previous frames only after successful extraction.
        if frames_path.exists():
            shutil.rmtree(frames_path)

        os.replace(temp_frames, frames_path)

        return len(frames)

    except Exception:
        shutil.rmtree(temp_frames, ignore_errors=True)
        raise


# ============================================================
# MAIN PIPELINE
# ============================================================


def download_and_extract_frames(
    video_url: str,
    output_dir: Optional[str | Path] = None,
    video_filename: Optional[str] = None,
):
    """
    Download video only when necessary.
    Extract frames only when necessary.
    Persist cache after every successful operation.
    """

    out_path = Path(output_dir) if output_dir is not None else BASE_OUTPUT_DIR

    out_path.mkdir(parents=True, exist_ok=True)

    frames_path = out_path / "frames"
    manifest_path = out_path / MANIFEST_NAME

    filename = video_filename or get_filename_from_url(video_url)
    filename = Path(filename).name

    video_path = out_path / filename

    cache = load_manifest(manifest_path)

    print(f"\nProcessing: {video_url}")

    # 1. Get remote metadata.
    remote_metadata = get_remote_metadata(video_url)

    # 2. Check video cache.
    if is_video_cached(
        video_path,
        cache,
        video_url,
        remote_metadata,
    ):
        print(f"[CACHE] Video valid: {video_path.name}")

    else:
        print("[DOWNLOAD] Downloading video...")

        try:
            result = download_video(
                video_url,
                video_path,
                expected_size=(
                    int(remote_metadata["content_length"])
                    if remote_metadata.get("content_length")
                    else None
                ),
            )

            cache = {
                "url": video_url,
                "size": result["size"],
                "sha256": result["sha256"],
                "downloaded": True,
                "remote_metadata": remote_metadata,
                "extracted": False,
            }

            save_manifest(manifest_path, cache)

            print(f"[DOWNLOAD] Completed: {result['size']} bytes")

        except Exception as e:
            print(f"[ERROR] Download failed: {e}")
            return False

    # 3. Verify frames cache.
    video_hash = cache["sha256"]

    if are_frames_cached(
        frames_path,
        cache,
        video_hash,
    ):
        print("[CACHE] Frames already extracted.")

        return True

    # 4. Extract frames.
    print("[EXTRACT] Extracting frames...")

    try:
        frame_count = extract_frames(
            video_path,
            frames_path,
        )

        cache["extracted"] = True
        cache["extracted_from"] = video_hash
        cache["frames_count"] = frame_count

        save_manifest(manifest_path, cache)

        print(f"[EXTRACT] Completed: {frame_count} frames")

        return True

    except FileNotFoundError:
        print("[ERROR] FFmpeg not found.")
        return False

    except Exception as e:
        print(f"[ERROR] Extraction failed: {e}")
        return False


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    videos = pd.read_json("train/train.json")

    print(f"Output directory: {BASE_OUTPUT_DIR}")

    BASE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    i = 0

    for _, row in videos.iterrows():
        video_url = row["video_url"]
        video_id = str(row["id"])

        output_dir = BASE_OUTPUT_DIR / video_id

        success = download_and_extract_frames(
            video_url=video_url,
            output_dir=output_dir,
        )

        i += 1
        print(f"[{'SUCCESS' if success else 'FAILED'}] Video ID: {video_id}")
        if i % 10 == 0:
            print(f"Processed {i} videos...")
