"""Multimodal data loading utilities -- cached ZIP + data.json readers.

Provides module-level cached functions for loading multimodal episode data:

- ``_load_data_json(path)`` -- LRU-cached data.json loader
- ``_load_zip_images(path)`` -- LRU-cached ZIP image loader
- ``_resolve_image(img_dict, ref_path)`` -- resolve image ref to PIL Image

These are imported by ``MultimodalVisionProcessor`` and
``MultimodalTextProcessor`` to load their respective data.
"""

from __future__ import annotations

import io
import json
import logging
import zipfile
from functools import lru_cache
from typing import Dict

from PIL import Image

logger = logging.getLogger(__name__)


@lru_cache(maxsize=32)
def _load_data_json(data_path: str) -> list:
    """Load and cache data.json (per-worker LRU cache)."""
    with open(data_path, "r") as f:
        return json.load(f)


@lru_cache(maxsize=16)
def _load_zip_images(zip_path: str) -> Dict[str, bytes]:
    """Load all images from a ZIP file into a memory dict (per-worker LRU cache)."""
    img_dict: Dict[str, bytes] = {}
    if not zip_path:
        return img_dict
    try:
        with open(zip_path, "rb") as f:
            zip_bytes = f.read()
        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zipf:
            memory_files = {}
            for file_name in zipf.namelist():
                if file_name.endswith("/"):
                    continue
                memory_files[file_name] = zipf.read(file_name)

        if "metadata.json" in memory_files:
            meta_data = json.loads(memory_files["metadata.json"])
            for img_info in meta_data.get("images", []):
                img_name = img_info["name"]
                img_orig_path = img_info["original_path"]
                img_bytes = memory_files.get(f"images/{img_name}")
                if img_bytes:
                    img_dict[img_orig_path] = img_bytes
        else:
            for fname, data in memory_files.items():
                if fname.startswith("images/"):
                    img_dict[fname] = data
    except Exception as e:
        logger.warning("Failed to load ZIP %s: %s", zip_path, e)
    return img_dict


def _resolve_image(img_dict: Dict[str, bytes], img_ref_path: str) -> Image.Image:
    """Resolve an image reference path to a PIL Image from the cached dict."""
    if img_ref_path in img_dict:
        return Image.open(io.BytesIO(img_dict[img_ref_path]))
    alt_key = "./" + "/".join(img_ref_path.split("/")[-2:])
    if alt_key in img_dict:
        return Image.open(io.BytesIO(img_dict[alt_key]))
    raise FileNotFoundError(f"Image not found in ZIP: {img_ref_path}")
