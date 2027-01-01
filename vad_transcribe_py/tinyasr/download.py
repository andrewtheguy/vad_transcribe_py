"""Download, check and cache tinyasr model files."""

import hashlib
import logging
import os
import sys
from pathlib import Path

import requests
from filelock import FileLock
from platformdirs import user_cache_dir
from tqdm import tqdm

from .models import (
    TINYASR_FILES,
    TINYASR_FILES_URL,
    TINYASR_MODEL_IDS,
    TINYASR_REVISION,
    TINYASR_VAD_FILE,
)

logger = logging.getLogger(__name__)

APP_NAME = "tinyasr"


def get_cache_dir() -> Path:
    """Where model files are kept: ``$TINYASR_CACHE``, or the user's cache folder."""
    env_var = f"{APP_NAME.upper()}_CACHE"
    return Path(os.environ.get(env_var, user_cache_dir(APP_NAME)))


def git_blob_sha1(path: Path) -> str:
    """The hash git gives a file with these contents: SHA-1 over a ``blob <size>`` header and the bytes."""
    digest = hashlib.sha1(b"blob %d\0" % path.stat().st_size, usedforsecurity=False)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(name: str, timeout: int = 30) -> Path:
    """Return the cached copy of upstream's model file ``name``, downloading it first if needed.

    A download is kept only if its size and git blob hash are those of the
    pinned upstream commit, so a cut-off or altered file never reaches the cache.
    """
    size, sha = TINYASR_FILES[name]
    # The commit is in the path: another commit's files are other files.
    dest = get_cache_dir() / TINYASR_REVISION / name
    dest.parent.mkdir(parents=True, exist_ok=True)

    with FileLock(str(dest) + ".lock"):
        if dest.exists():
            return dest

        url = f"{TINYASR_FILES_URL}/{name}"
        partial = dest.with_suffix(dest.suffix + ".partial")
        logger.info("Downloading %s", url)
        try:
            with requests.get(url, timeout=timeout, stream=True) as response:
                response.raise_for_status()
                with open(partial, "wb") as f, tqdm(
                    total=size, unit="B", unit_scale=True, desc=name, file=sys.stderr,
                    disable=not sys.stderr.isatty(),
                ) as bar:
                    for chunk in response.iter_content(chunk_size=65536):
                        f.write(chunk)
                        bar.update(len(chunk))
            got_size = partial.stat().st_size
            if got_size != size:
                raise OSError(f"{name}: downloaded {got_size} bytes, expected {size}")
            got_sha = git_blob_sha1(partial)
            if got_sha != sha:
                raise OSError(f"{name}: downloaded file has git hash {got_sha}, expected {sha}")
            partial.rename(dest)
        finally:
            partial.unlink(missing_ok=True)
    return dest


def model_files(model: str) -> tuple[Path, Path]:
    """The recognizer and VAD files for ``model``: a model ID, or a local ``.tzf`` / ``.tzf.gz`` file."""
    if model in TINYASR_MODEL_IDS:
        recognizer = download_file(f"{model}.tzf.gz")
    else:
        recognizer = Path(model)
        if not recognizer.is_file():
            raise ValueError(
                f"Unknown tinyasr model '{model}': not a model ID and not a file. "
                f"Model IDs: {', '.join(TINYASR_MODEL_IDS)}"
            )
    return recognizer, download_file(TINYASR_VAD_FILE)
