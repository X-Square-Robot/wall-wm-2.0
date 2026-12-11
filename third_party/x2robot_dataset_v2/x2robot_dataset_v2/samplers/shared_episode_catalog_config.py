"""Configuration and manifest helpers for shared episode catalogs.

The mmap catalog implementation lives in ``shared_episode_catalog.py``.  This
module keeps environment parsing, top-level manifest I/O, and source manifest
assembly out of the dataset factory so ``X2RobotDataset.from_config`` can stay
focused on component wiring.
"""

from __future__ import annotations

import gc
import json
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional

from x2robot_dataset_v2.log import logger


def _truthy(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on", "y"}


def shared_catalog_enabled(config: Any = None) -> bool:
    env = os.environ.get("X2ROBOT_SHARED_EPISODE_CATALOG")
    if env is not None:
        return _truthy(env)
    if isinstance(config, dict):
        raw = config.get("shared_episode_catalog")
        if isinstance(raw, dict):
            return bool(raw.get("enabled", False))
        return bool(raw)
    return False


def shared_catalog_options(config: Any = None) -> Dict[str, Any]:
    if isinstance(config, dict):
        raw = config.get("shared_episode_catalog")
        if isinstance(raw, dict):
            return dict(raw)
    return {}


@dataclass(frozen=True)
class SharedEpisodeCatalogConfig:
    """Resolved shared episode catalog options for one dataset build."""

    enabled: bool = False
    root_dir: Optional[str] = None
    namespace: Optional[str] = None
    manifest_path: Optional[str] = None
    open_manifest_only: bool = False
    manifest_wait_timeout_s: float = 1800.0

    @classmethod
    def from_dataset_cfg(cls, cfg: Dict[str, Any]) -> "SharedEpisodeCatalogConfig":
        enabled = shared_catalog_enabled(cfg)
        if not enabled:
            return cls()

        options = shared_catalog_options(cfg)
        manifest_path = (
            options.get("manifest_path")
            or os.environ.get("X2ROBOT_SHARED_EPISODE_CATALOG_MANIFEST")
        )
        if "open_manifest_only" in options:
            open_manifest_only = _truthy(options.get("open_manifest_only"))
        else:
            open_manifest_only = _truthy(
                os.environ.get("X2ROBOT_SHARED_EPISODE_CATALOG_OPEN_ONLY")
            )

        raw_timeout = (
            options.get("manifest_wait_timeout_s")
            or os.environ.get("X2ROBOT_SHARED_EPISODE_CATALOG_MANIFEST_TIMEOUT_S")
            or 1800
        )
        try:
            timeout_s = max(0.0, float(raw_timeout))
        except (TypeError, ValueError):
            timeout_s = 1800.0

        namespace = (
            options.get("namespace")
            or os.environ.get("X2ROBOT_SHARED_EPISODE_CATALOG_NAMESPACE")
        )
        return cls(
            enabled=True,
            root_dir=str(options["root_dir"]) if options.get("root_dir") else None,
            namespace=str(namespace) if namespace else None,
            manifest_path=str(manifest_path) if manifest_path else None,
            open_manifest_only=open_manifest_only,
            manifest_wait_timeout_s=timeout_s,
        )

    @property
    def should_export_catalogs(self) -> bool:
        return self.enabled and not self.open_manifest_only

    def default_manifest_path(self, config_path: Any, split: str) -> Optional[str]:
        """Deterministic manifest location under root_dir when none is set.

        Export used to silently skip manifest writing without an explicit
        manifest_path (write_manifest early-returned), leaving consumers no
        way to open the just-exported catalogs. Both the export and the
        open_manifest_only paths now fall back to
        ``<root_dir>/manifests/<sha1(namespace)>.json``.
        """
        if not self.root_dir:
            return None
        import hashlib

        namespace = self.namespace_for(config_path, split)
        digest = hashlib.sha1(namespace.encode("utf-8")).hexdigest()
        return os.path.join(self.root_dir, "manifests", f"{digest}.json")

    def namespace_for(self, config_path: Any, split: str) -> str:
        if self.namespace:
            # An explicit namespace is a logical dataset id shared by all
            # splits; the split suffix keeps train/val manifests (and their
            # default manifest paths) from colliding. Without it both splits
            # hash to the same manifests/<sha1>.json, the second export
            # overwrites the first, and the consume-side split guard then
            # rejects whichever split reads the survivor.
            return f"{self.namespace}:{split}"
        namespace_src = (
            os.path.abspath(config_path)
            if isinstance(config_path, str)
            else "dict-config"
        )
        return f"{namespace_src}:{split}"

    def load_manifest(
        self, *, split: str, config_path: Any = None, dataset_cfg: Any = None
    ) -> Dict[str, Any]:
        manifest_path = self.manifest_path or self.default_manifest_path(
            config_path, split
        )
        if not manifest_path:
            raise ValueError(
                "dataset.shared_episode_catalog.open_manifest_only requires "
                "dataset.shared_episode_catalog.manifest_path or "
                "X2ROBOT_SHARED_EPISODE_CATALOG_MANIFEST."
            )
        logger.info(
            "Opening shared episode catalog manifest: path=%s wait_timeout=%.1fs",
            manifest_path,
            self.manifest_wait_timeout_s,
        )
        manifest = _load_shared_catalog_manifest(
            manifest_path,
            split=split,
            timeout_s=self.manifest_wait_timeout_s,
        )
        check_manifest_export_sidecar(manifest_path, dataset_cfg)
        return manifest

    def write_manifest(
        self,
        *,
        split: str,
        namespace: str,
        sources: List[Dict[str, Any]],
        config_path: Any = None,
    ) -> None:
        manifest_path = self.manifest_path or self.default_manifest_path(
            config_path, split
        )
        if not manifest_path:
            return
        _write_shared_catalog_manifest(
            manifest_path,
            split=split,
            namespace=namespace,
            sources=sources,
        )
        logger.info("Shared episode catalog manifest written: %s", manifest_path)


def source_entries_by_name(manifest: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    entries: Dict[str, Dict[str, Any]] = {}
    for entry in manifest.get("sources", []):
        name = entry.get("name")
        if name:
            entries[str(name)] = entry
    return entries


def share_episode_catalogs(
    sources: Iterable[Any],
    *,
    namespace: str = "",
    root_dir: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Move source episode metadata into mmap-backed shared catalogs."""
    entries: List[Dict[str, Any]] = []
    for src in sources:
        manifest = src.share_episode_catalog(
            namespace=namespace,
            root_dir=root_dir,
        )
        if not manifest:
            continue
        entries.append(
            {
                "name": src.name,
                "source_type": src.source_type,
                "catalog_root": manifest.get("root"),
                "cache_key": manifest.get("cache_key"),
                "num_episodes": int(manifest.get("num_episodes", 0)),
                "total_frames": int(manifest.get("total_frames", 0)),
                "sparse_no_static_values": int(
                    manifest.get("sparse_no_static_values", 0)
                ),
            }
        )
        logger.info(
            "Shared episode catalog: source=%s root=%s episodes=%d "
            "frames=%d sparse_values=%d range_eps=%d sparse_eps=%d",
            src.name,
            manifest.get("root") or manifest.get("cache_key"),
            int(manifest.get("num_episodes", 0)),
            int(manifest.get("total_frames", 0)),
            int(manifest.get("sparse_no_static_values", 0)),
            int(manifest.get("range_no_static_episodes", 0)),
            int(manifest.get("sparse_no_static_episodes", 0)),
        )
    gc.collect()
    return entries


def _load_shared_catalog_manifest(
    path: str,
    *,
    split: str,
    timeout_s: float,
) -> Dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last_error: Optional[Exception] = None
    while True:
        try:
            with open(path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
            if manifest.get("version") != 1 or manifest.get("complete") is not True:
                raise ValueError(f"Shared catalog manifest is incomplete: {path}")
            manifest_split = manifest.get("split")
            if manifest_split is not None and manifest_split != split:
                raise ValueError(
                    f"Shared catalog manifest split mismatch: "
                    f"manifest={manifest_split!r}, requested={split!r}"
                )
            return manifest
        except FileNotFoundError as exc:
            last_error = exc
        except json.JSONDecodeError as exc:
            last_error = exc
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Timed out waiting for shared catalog manifest {path!r}"
            ) from last_error
        time.sleep(1.0)


def _write_shared_catalog_manifest(
    path: str,
    *,
    split: str,
    namespace: str,
    sources: List[Dict[str, Any]],
) -> None:
    out = {
        "version": 1,
        "complete": True,
        "created_at": time.time(),
        "split": split,
        "namespace": namespace,
        "sources": sources,
    }
    manifest_dir = os.path.dirname(os.path.abspath(path))
    if manifest_dir:
        os.makedirs(manifest_dir, exist_ok=True)
    tmp_path = f"{path}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, sort_keys=True)
    os.replace(tmp_path, path)


__all__ = [
    "SharedEpisodeCatalogConfig",
    "share_episode_catalogs",
    "shared_catalog_enabled",
    "shared_catalog_options",
    "source_entries_by_name",
]


# ---------------------------------------------------------------------------
# Export staleness: an exported catalog bakes per-episode facts that a recipe
# can change afterwards (the av_sync lag column, the action key mapping digest,
# the source lists, the exclude files). Nothing at open time recomputes them, so
# the exporter leaves a ``<manifest>.export.json`` sidecar with the sha256 of
# every input it read, and this check refuses to open a catalog whose inputs
# have moved on. ``X2ROBOT_SHARED_CATALOG_IGNORE_STALE=1`` downgrades it to a
# warning (never for a training run: the catalog would silently serve the old
# lags / keys).
# ---------------------------------------------------------------------------
def _sha256_of(path: str) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _config_digest(value: Any) -> str:
    import hashlib
    import json

    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()
    ).hexdigest()


def export_sidecar_path(manifest_path: str) -> str:
    return os.path.splitext(os.path.abspath(str(manifest_path)))[0] + ".export.json"


def export_inputs_of(dataset_cfg: Any) -> Dict[str, str]:
    """The files whose content an export bakes into the catalog, sha256 each,
    plus the config values that change per-episode keys -- the SAME function
    the exporter uses to write the sidecar and the opener to verify it."""
    if not hasattr(dataset_cfg, "get"):
        return {}
    inputs: Dict[str, str] = {}
    for p in dataset_cfg.get("sources_include") or []:
        if os.path.exists(p):
            inputs[str(p)] = _sha256_of(p)

    def walk(obj: Any, key: str):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k == key and isinstance(v, list):
                    yield from v
                else:
                    yield from walk(v, key)
        elif isinstance(obj, list):
            for v in obj:
                yield from walk(v, key)

    for p in walk(dataset_cfg.get("filters") or [], "dirty_episodes_files"):
        if os.path.exists(p):
            inputs[str(p)] = _sha256_of(p)
    av_sync = dataset_cfg.get("av_sync")
    if isinstance(av_sync, dict) and av_sync.get("enabled", True) and av_sync.get("table_path"):
        table = os.path.abspath(os.path.expanduser(str(av_sync["table_path"])))
        if os.path.exists(table):
            inputs[table] = _sha256_of(table)
        inputs["config:av_sync"] = _config_digest(av_sync)
    action = ((dataset_cfg.get("processors") or {}).get("action") or {}).get("params") or {}
    if action.get("action_key_mapping") is not None:
        inputs["config:action_key_mapping"] = _config_digest(action["action_key_mapping"])
    return inputs


def check_manifest_export_sidecar(manifest_path: str, dataset_cfg: Any) -> None:
    import json

    side = export_sidecar_path(manifest_path)
    if not os.path.exists(side) or dataset_cfg is None:
        return
    with open(side, encoding="utf-8") as f:
        recorded = (json.load(f) or {}).get("inputs_sha256") or {}
    current = export_inputs_of(dataset_cfg)
    stale = sorted(
        k for k in set(recorded) | set(current) if recorded.get(k) != current.get(k)
    )
    if not stale:
        return
    message = (
        f"Shared episode catalog {manifest_path!r} was exported from inputs that have since "
        f"changed: {stale}. The catalog bakes their consequences (av_sync lags, action key "
        "mapping, episode lists) into every episode, so it must be re-exported. Set "
        "X2ROBOT_SHARED_CATALOG_IGNORE_STALE=1 to open it anyway."
    )
    if os.environ.get("X2ROBOT_SHARED_CATALOG_IGNORE_STALE") == "1":
        logger.warning(message)
        return
    raise ValueError(message)
