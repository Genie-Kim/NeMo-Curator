"""Resolve local images under an explicit root. Remote URLs pass through unchanged."""

import base64
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image

from ..models import Job

MIME = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}


@lru_cache(maxsize=4096)
def _inspect(path: Path, size: int, mtime: int) -> tuple[str, str]:
    # Keying on stat data avoids repeatedly decoding a file reused by many questions.
    with Image.open(path) as image:
        if image.format not in MIME or getattr(image, "is_animated", False):
            raise ValueError("Expected a single PNG, JPEG or WebP image")
        mime = MIME[image.format]
        image.load()
    return sha256(path.read_bytes()).hexdigest(), mime


def identify(root: Path, ref: str) -> tuple[str, str | None]:
    url = urlsplit(ref)
    if url.scheme:
        if url.scheme not in ("http", "https") or not url.hostname or url.username is not None:
            raise ValueError("Expected an HTTP(S) URL or a local image path")
        return sha256(ref.encode()).hexdigest(), None
    path = (root / ref).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Local image must be a regular file inside image_root")
    stat = path.stat()
    return _inspect(path, stat.st_size, stat.st_mtime_ns)


def load_images(root: Path, job: Job) -> tuple[str, ...]:
    images = []
    for ref, expected in zip(job.sample.images, job.image_ids, strict=True):
        actual, mime = identify(root, ref)
        if actual != expected:
            raise ValueError("Image changed after validation")
        if mime is None:
            images.append(ref)
        else:
            data = (root / ref).read_bytes()
            if sha256(data).hexdigest() != expected:
                raise ValueError("Image changed during read")
            images.append(f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}")
    return tuple(images)
