"""DataSource -- a named data source with its own frame index and processor configuration."""

from __future__ import annotations

import gzip
import json
import os
from typing import Any, Dict, List, Optional, Set

from x2robot_dataset_v2.common.episode import Episode
from x2robot_dataset_v2.samplers.frame_index import X2RobotFrameIndex


# Keys a topic entry inherits, in order of precedence: dataset ``globals`` ->
# dataset-level keys -> the source -> the ``paths[]`` entry itself. The indexed
# reader (``DataSource.from_config``) and the streaming ``sources_include`` reader
# (streaming/config.py) both resolve topic entries through ``topic_configs`` so a
# list means the same thing on both paths.
TOPIC_INHERIT_KEYS = (
    "action_supervised", "caption_path", "caption_only",
    "cam_mapping", "action_key_mapping", "episode_type",
    "task_name", "source_type", "instruction",
    "multimodal_chunk_size", "end_effector_type",
)


def source_defaults(
    source_config: Dict[str, Any], data_config: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """The inherited defaults one source hands to its topic entries."""
    defaults: Dict[str, Any] = {}
    if data_config:
        globals_section = data_config.get("globals", {})
        for k in TOPIC_INHERIT_KEYS:
            if k in globals_section:
                defaults[k] = globals_section[k]
        for k in TOPIC_INHERIT_KEYS:
            if k in data_config:
                defaults[k] = data_config[k]
    for k in TOPIC_INHERIT_KEYS:
        if k in source_config:
            defaults[k] = source_config[k]
    return defaults


def topic_configs(
    source_config: Dict[str, Any], data_config: Optional[Dict[str, Any]] = None
) -> List[Dict[str, Any]]:
    """The source's topic entries with their inherited defaults applied.

    Only ``path`` (topic directory) entries; a source that lists episodes
    (``episodes`` / ``episodes_file``) has no topic entries and yields ``[]``.
    """
    defaults = source_defaults(source_config, data_config)
    return [
        {**defaults, **entry}
        for entry in source_config.get("paths", [])
        if _is_topic_entry(entry)
    ]


class DataSource:
    """One named data source with its own frame index and processor overrides.

    Per-source processors follow **local-priority** resolution::

        resolved = source-level if declared (including null) → else global → else None

    In YAML, a source can:

    - **Omit** a processor key → inherits the global default.
    - **Declare** a processor config → overrides global with a new instance.
    - **Anti-define** with ``null`` → explicitly disables, even if global exists.

    Processors are stored in a generic dict -- DataSource does not know or
    care about specific processor names.  Any short name key works
    (e.g. ``"action"``, ``"vision"``).

    Example::

        dataset:
          processors:
            action: { type: default, ... }           # global
          sources:
            - name: action_data
              paths: [...]
              # action not mentioned → inherits global

            - name: multimodal_data
              source_type: multimodal
              processors:
                action: null                         # anti-define → disabled
                text: { type: multimodal }           # local override
              paths: [...]
    """

    def __init__(
        self,
        name: str,
        frame_index: X2RobotFrameIndex,
        # Source classification
        source_type: str = "action",
        # Legacy fields kept for backward compat
        ratio: float = 1.0,
        task_weights: Optional[Dict[str, int]] = None,
        # Legacy: accept any processor as kwarg (e.g. text_processor=...)
        **kwargs: Any,
    ) -> None:
        self.name = name
        self.frame_index = frame_index
        # Source classification
        self.source_type = source_type
        # Legacy compat
        self.ratio = ratio
        self.task_weights = task_weights

        # Per-source processor storage.
        # _processors: {name: instance_or_None}  (only for declared processors)
        # _declared: set of names that were explicitly declared (including anti-define)
        self._processors: Dict[str, Any] = {}
        self._declared: Set[str] = set()

        # Accept any processor kwarg (e.g. action=..., vision=...)
        for key, val in kwargs.items():
            self.set_processor(key, val)

    # ------------------------------------------------------------------
    # Processor resolution (generic, no hardcoded names)
    # ------------------------------------------------------------------

    def set_processor(self, name: str, value: Any) -> None:
        """Declare a per-source processor.

        - ``value=None`` → anti-define (explicitly disabled, blocks global).
        - ``value=<instance>`` → local override.
        """
        self._processors[name] = value
        self._declared.add(name)

    def resolve_processor(self, name: str, global_fallback: Any = None) -> Any:
        """Resolve a processor by name with local-priority semantics.

        Returns:
            - source-level value if source **declared** the processor
              (including ``None`` for anti-define)
            - *global_fallback* if source did **not** declare the processor
        """
        if name in self._declared:
            return self._processors.get(name)
        return global_fallback

    def get_processor(self, name: str) -> Any:
        """Get the per-source processor (without global fallback). Returns None if undeclared."""
        return self._processors.get(name)

    def processor_disabled(self, name: str) -> bool:
        """True iff the source anti-defines *name* (``processors: {name: null}``).

        Such a source never runs that processor regardless of the global
        config, so samplers can treat e.g. ``action`` as absent up front.
        """
        return name in self._declared and self._processors.get(name) is None

    @property
    def total_frames(self) -> int:
        return self.frame_index.total_frames

    @property
    def num_episodes(self) -> int:
        return self.frame_index.num_episodes

    @property
    def is_multimodal(self) -> bool:
        return self.source_type == "multimodal"

    def share_episode_catalog(
        self,
        *,
        namespace: str = "",
        root_dir: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        return self.frame_index.share_episode_catalog(
            namespace=namespace,
            source_name=self.name,
            root_dir=root_dir,
        )

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @staticmethod
    def _warn_if_check_video_files_set(
        source_config: Dict[str, Any],
        data_config: Any,
    ) -> None:
        """Deprecation shim for the retired ``check_video_files`` flag.

        Camera mp4 existence is now enforced in one place -- ``RejectFilter``
        (``require_cams``, default on) -- so episode admission has a single
        owner. A config that still sets the old flag gets a build-time warning
        pointing at the reject filter instead of being silently ignored.
        """
        seen = "check_video_files" in source_config
        if not seen and isinstance(data_config, dict):
            seen = "check_video_files" in data_config or (
                "check_video_files" in (data_config.get("globals") or {})
            )
        if seen:
            from x2robot_dataset_v2.log import logger

            logger.warning(
                "check_video_files is retired and has no effect. Camera mp4 "
                "existence is now enforced by RejectFilter (type: reject, "
                "require_cams=True); add a reject filter to drop episodes with "
                "missing videos."
            )

    @classmethod
    def from_config(
        cls,
        name: str,
        source_config: Dict[str, Any],
        split: str = "train",
        data_config: Any = None,
        filter_chain: Any = None,
        episode_cache: Any = None,
    ) -> DataSource:
        """Build a DataSource from YAML config.

        Per-source processor building (``text_processor``, etc.) is done by
        ``X2RobotDataset.from_config``, not here.  This factory only builds
        the frame index and stores source-level metadata.

        Each entry under ``paths:`` is either:

        - **Topic entry** -- has a ``path`` key pointing at a topic directory.
          Episodes are discovered by scanning ``<path>/<ep>/<ep>.json``.
        - **Episode-list entry** -- has ``episodes:`` (inline list) or
          ``episodes_file:`` (path to a ``.json`` / ``.jsonl`` file). Each
          listed episode is a path (string) or a dict with ``path`` plus
          optional per-episode metadata. Entry-level ``split`` is accepted for
          compatibility/cache identity, but curated episode lists are returned
          only from the train split.

        v1 limitation: a single source's ``paths:`` must be uniformly topic
        entries or uniformly episode-list entries -- mixing raises
        ``ValueError``.
        """
        _INHERIT_KEYS = TOPIC_INHERIT_KEYS
        defaults = source_defaults(source_config, data_config)

        raw_entries = source_config.get("paths", [])
        topic_entries = [e for e in raw_entries if _is_topic_entry(e)]
        ep_list_entries = [e for e in raw_entries if _is_episode_list_entry(e)]

        if topic_entries and ep_list_entries:
            raise ValueError(
                f"Source {name!r}: mixing topic `path` entries with "
                f"`episodes` / `episodes_file` entries in a single source "
                f"is not supported in v1. Split them into separate sources."
            )

        unclassified = [
            e for e in raw_entries
            if not _is_topic_entry(e) and not _is_episode_list_entry(e)
        ]
        if unclassified:
            raise ValueError(
                f"Source {name!r}: entries in `paths` must contain one of "
                f"`path`, `episodes`, or `episodes_file`. Got: {unclassified!r}"
            )

        if ep_list_entries:
            frame_index = _build_frame_index_from_episode_list(
                name=name,
                entries=ep_list_entries,
                source_defaults=defaults,
                inherit_keys=_INHERIT_KEYS,
                split=split,
                data_config=data_config,
                filter_chain=filter_chain,
                episode_cache=episode_cache,
            )
        else:
            paths = topic_configs(source_config, data_config)
            frame_index = X2RobotFrameIndex.from_yaml(
                config_paths=paths,
                split=split,
                data_config=data_config,
                filter_chain=filter_chain,
                episode_cache=episode_cache,
            )

        source_type = source_config.get("source_type", "action")
        cls._warn_if_check_video_files_set(source_config, data_config)

        return cls(
            name=name,
            frame_index=frame_index,
            source_type=source_type,
            ratio=source_config.get("ratio", 1.0),
            task_weights=source_config.get("task_weights"),
        )

    @classmethod
    def from_shared_catalog(
        cls,
        name: str,
        source_config: Dict[str, Any],
        *,
        catalog_root: str,
    ) -> DataSource:
        """Build a DataSource from an existing mmap-backed episode catalog."""
        return cls(
            name=name,
            frame_index=X2RobotFrameIndex.from_shared_catalog(catalog_root),
            source_type=source_config.get("source_type", "action"),
            ratio=source_config.get("ratio", 1.0),
            task_weights=source_config.get("task_weights"),
        )

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def state_dict(self) -> dict:
        return {
            "name": self.name,
            "source_type": self.source_type,
            "ratio": self.ratio,
            "task_weights": self.task_weights,
            "frame_index": self.frame_index.state_dict(),
        }

    @classmethod
    def from_state_dict(cls, state: dict) -> DataSource:
        frame_index = X2RobotFrameIndex.from_state_dict(state["frame_index"])
        return cls(
            name=state["name"],
            frame_index=frame_index,
            source_type=state.get("source_type", "action"),
            ratio=state.get("ratio", 1.0),
            task_weights=state.get("task_weights"),
        )


# ======================================================================
# Module-level helpers for topic vs. episode-list dispatch
# ======================================================================


def _is_topic_entry(entry: Dict[str, Any]) -> bool:
    return (
        isinstance(entry, dict)
        and "path" in entry
        and "episodes" not in entry
        and "episodes_file" not in entry
    )


def _is_episode_list_entry(entry: Dict[str, Any]) -> bool:
    return isinstance(entry, dict) and (
        "episodes" in entry or "episodes_file" in entry
    )


def _load_episode_entries_from_file(file_path: str) -> List[Any]:
    """Load a list of episode entries from a ``.json`` or ``.jsonl`` file.

    ``.jsonl`` -- one JSON value per line (string path or dict). Blank
    lines and lines whose first non-whitespace character is ``#`` are
    skipped, so entries can be curated out without physical deletion.
    ``.json``  -- top-level must be a JSON array.
    """
    expanded = os.path.expanduser(file_path)
    # A `.gz` suffix is transparent (a million-episode list is ~25 MB gzipped,
    # ~250 MB plain -- the same rule RejectFilter's dirty_episodes_files use).
    opener = gzip.open if expanded.endswith(".gz") else open
    kind = expanded[:-3] if expanded.endswith(".gz") else expanded
    if kind.endswith(".jsonl"):
        with opener(expanded, "rt", encoding="utf-8") as f:
            return [
                json.loads(line)
                for line in f
                if line.strip() and not line.lstrip().startswith("#")
            ]
    if kind.endswith(".json"):
        with opener(expanded, "rt", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise ValueError(
                f"episodes_file {expanded!r}: expected a JSON array at "
                f"top level, got {type(data).__name__}"
            )
        return data
    raise ValueError(
        f"episodes_file must end in .json / .jsonl (optionally .gz), got {expanded!r}"
    )


def _build_frame_index_from_episode_list(
    name: str,
    entries: List[Dict[str, Any]],
    source_defaults: Dict[str, Any],
    inherit_keys: tuple,
    split: str,
    data_config: Any,
    filter_chain: Any,
    episode_cache: Any,
) -> X2RobotFrameIndex:
    """Iterate the source's episode-list entries and build one frame index.

    Each entry is independently processed via
    ``X2RobotFrameIndex.from_episode_list`` (so each entry can have its own
    ``split`` directive), then the resulting episodes are concatenated.
    """
    all_episodes: List[Episode] = []
    for entry in entries:
        # Entry-level metadata: source_defaults -> entry-level overrides.
        entry_defaults: Dict[str, Any] = {
            **source_defaults,
            **{k: entry[k] for k in inherit_keys if k in entry},
        }

        # Resolve the raw episode list (inline or from file).
        if "episodes" in entry:
            raw_eps: List[Any] = list(entry["episodes"])
        else:
            raw_eps = _load_episode_entries_from_file(entry["episodes_file"])

        # Merge entry_defaults into each per-episode dict.
        merged: List[Dict[str, Any]] = []
        for ep in raw_eps:
            if isinstance(ep, str):
                ep_dict: Dict[str, Any] = {"path": ep}
            elif isinstance(ep, dict):
                if "path" not in ep:
                    raise ValueError(
                        f"Source {name!r}: episode entry missing 'path': {ep!r}"
                    )
                ep_dict = ep
            else:
                raise ValueError(
                    f"Source {name!r}: episode entry must be str or dict, "
                    f"got {type(ep).__name__}: {ep!r}"
                )
            merged.append({**entry_defaults, **ep_dict})

        split_spec = entry.get("split", "both")
        partial_fi = X2RobotFrameIndex.from_episode_list(
            episode_entries=merged,
            split=split,
            data_config=data_config,
            filter_chain=filter_chain,
            episode_cache=episode_cache,
            split_spec=split_spec,
        )
        all_episodes.extend(partial_fi.episodes)

    return X2RobotFrameIndex(all_episodes)
