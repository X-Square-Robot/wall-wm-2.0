"""Shared, mmap-backed episode catalog for DataLoader worker processes.

The normal in-memory catalog stores ``List[Episode]`` objects. That is easy to
work with, but expensive under ``torch.utils.data.DataLoader(num_workers>0)``
because each worker process receives its own pickled dataset object graph.

This module stores the heavy catalog fields in files under ``/dev/shm`` (or a
configured directory) and reopens them read-only in workers. The pickled object
is only a small handle containing the catalog directory.
"""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, Optional, Sequence

import numpy as np

from x2robot_dataset_v2.common.episode import Episode

logger = logging.getLogger(__name__)


_MANIFEST_VERSION = 5
# v3: hq_caption joins the key and numeric columns (caption_sources fields
# are not recoverable from event_caption_source alone, so the tier stamp must
# survive the catalog round-trip). Numeric layout changed -> old manifests
# are rejected outright; their keys can no longer match anyway.
_CATALOG_KEY_VERSION = 4

_NUM_NUMERIC_COLS = 16
_COL_NUM_FRAMES = 0
_COL_ST_FRAME = 1
_COL_ED_FRAME = 2
_COL_LENGTH = 3
_COL_ITER_ST = 4
_COL_ITER_ED = 5
_COL_ST_INDEX = 6
_COL_ED_INDEX = 7
_COL_IS_TAKEOVER = 8
_COL_NSF_MODE = 9
_COL_NSF_OFFSET = 10
_COL_NSF_LEN = 11
_COL_NSF_START = 12
_COL_AV_SYNC_LAG = 13
_COL_HQ_CAPTION = 14  # tri-state: -1=unset(None), 0=LQ(False), 1=HQ(True)
_COL_CONTEXT_ST = 15  # Episode.context_st_frame; -1 = None (v5)

_NSF_NONE = 0
_NSF_RANGE = 1
_NSF_SPARSE = 2


def _catalog_base_dir(root_dir: Optional[str] = None) -> Path:
    if root_dir:
        return Path(root_dir)
    env_dir = os.environ.get("X2ROBOT_SHARED_EPISODE_CATALOG_DIR") or os.environ.get(
        "X2ROBOT_SHARED_EPISODE_CATALOG_ROOT"
    )
    if env_dir:
        return Path(env_dir)
    shm = Path("/dev/shm")
    if shm.is_dir() and os.access(shm, os.W_OK):
        return shm / "x2robot_dataset_v2" / "episode_catalogs"
    return Path(tempfile.gettempdir()) / "x2robot_dataset_v2" / "episode_catalogs"


def _update_text_digest(h: "hashlib._Hash", value: Any) -> None:
    _update_json_digest(h, value)


def _update_json_digest(h: "hashlib._Hash", value: Any) -> None:
    raw = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    h.update(raw.encode("utf-8", errors="surrogatepass"))


def _update_no_static_digest(
    h: "hashlib._Hash", values: Optional[Sequence[int]]
) -> int:
    if values is None:
        h.update(b"no_static:none")
        return -1

    length = len(values)
    h.update(b"no_static:")
    h.update(str(length).encode("ascii"))
    h.update(b":")
    if length == 0:
        h.update(b"empty")
        return 0

    if _is_range_sequence(values):
        h.update(b"range:")
        h.update(str(int(values[0])).encode("ascii"))
        h.update(b":")
        h.update(str(int(values[length - 1])).encode("ascii"))
        return length

    value_digest = hashlib.blake2b(digest_size=20)
    for value in values:
        value_digest.update(str(int(value)).encode("ascii"))
        value_digest.update(b",")
    h.update(b"sparse:")
    h.update(value_digest.digest())
    return length


def make_episode_catalog_key(
    episodes: Sequence[Episode],
    *,
    namespace: str = "",
    source_name: str = "",
) -> str:
    """Build a deterministic catalog key for one source.

    The key must cover every field persisted in the shared catalog. Otherwise
    a stale mmap catalog can silently carry old task labels, camera mappings, or
    instructions into a later dataset build with the same paths and frame counts.
    Consecutive ``no_static_frames`` ranges stay cheap by hashing only
    start/end/length; sparse lists are hashed by value because they are persisted
    by value in the catalog as well.
    """
    n = len(episodes)
    log_every = _progress_log_every(n)
    key_t0 = time.perf_counter()
    logger.info(
        "Shared episode catalog key build start: source=%s namespace=%s episodes=%d",
        source_name,
        namespace,
        n,
    )
    h = hashlib.blake2b(digest_size=20)
    h.update(str(_CATALOG_KEY_VERSION).encode("ascii"))
    h.update(b"\0")
    h.update(namespace.encode("utf-8"))
    h.update(b"\0")
    h.update(source_name.encode("utf-8"))
    h.update(b"\0")
    h.update(str(n).encode("ascii"))
    h.update(b"\0")
    total_frames = 0
    total_nsf = 0
    for idx, ep in enumerate(episodes):
        total_frames += int(ep.num_frames)
        total_nsf += _update_no_static_digest(h, ep.no_static_frames)
        h.update(b"\0")
        for value in (
            ep.path,
            ep.num_frames,
            ep.st_frame,
            ep.ed_frame,
            ep.length,
            ep.episode_type,
            ep.task_name,
            ep.source_type,
            ep.iter_st,
            ep.iter_ed,
            ep.img_path,
            ep.st_index,
            ep.ed_index,
            ep.is_takeover_data,
            ep.instruction,
            getattr(ep, "event_caption_source", None),
            getattr(ep, "event_bounds", None),
            getattr(ep, "end_effector_type", None),
            getattr(ep, "hq_caption", None),
            getattr(ep, "context_st_frame", None),
        ):
            _update_text_digest(h, value)
            h.update(b"\0")
        _update_json_digest(h, ep.cam_mapping or {})
        h.update(b"\0")
        _update_json_digest(h, ep.action_key_mapping)
        lag = int(ep.av_sync_lag)
        if lag:
            h.update(b"\0av_sync_lag\0")
            _update_text_digest(h, lag)
        h.update(b"\n")
        if (idx + 1) % log_every == 0 or idx + 1 == n:
            elapsed = time.perf_counter() - key_t0
            logger.info(
                "Shared episode catalog key build progress: source=%s "
                "episodes=%d/%d frames=%d no_static_digest_units=%d "
                "rate=%.0f eps/s elapsed=%s",
                source_name,
                idx + 1,
                n,
                int(total_frames),
                int(total_nsf),
                (idx + 1) / max(elapsed, 1e-9),
                _format_seconds(elapsed),
            )
    h.update(str(total_frames).encode("ascii"))
    h.update(b"\0")
    h.update(str(total_nsf).encode("ascii"))
    cache_key = h.hexdigest()
    logger.info(
        "Shared episode catalog key build done: source=%s episodes=%d frames=%d "
        "no_static_digest_units=%d cache_key=%s elapsed=%s",
        source_name,
        n,
        int(total_frames),
        int(total_nsf),
        cache_key,
        _format_seconds(time.perf_counter() - key_t0),
    )
    return cache_key


class _StringColumn:
    """Mmap-backed UTF-8 string column."""

    def __init__(
        self,
        root: Path,
        name: str,
        *,
        optional: bool = False,
    ) -> None:
        self.root = root
        self.name = name
        self.optional = optional
        self.offsets = np.load(root / f"{name}.offsets.npy", mmap_mode="r")
        present_path = root / f"{name}.present.npy"
        self.present = (
            np.load(present_path, mmap_mode="r")
            if optional and present_path.exists()
            else None
        )
        data_path = root / f"{name}.bin"
        if data_path.exists() and data_path.stat().st_size > 0:
            self.data = np.memmap(data_path, dtype=np.uint8, mode="r")
        else:
            self.data = None

    def get(self, idx: int) -> Optional[str]:
        if self.present is not None and not bool(self.present[idx]):
            return None
        start = int(self.offsets[idx])
        end = int(self.offsets[idx + 1])
        if end <= start:
            return ""
        if self.data is None:
            return ""
        return self.data[start:end].tobytes().decode("utf-8")


def _write_string_column(
    root: Path,
    name: str,
    episodes: Sequence[Episode],
    getter: Callable[[Episode], Any],
    *,
    optional: bool = False,
) -> int:
    n = len(episodes)
    log_every = _progress_log_every(n)
    t0 = time.perf_counter()
    logger.info(
        "Shared episode catalog string column build start: name=%s rows=%d", name, n
    )
    offsets = np.lib.format.open_memmap(
        root / f"{name}.offsets.npy",
        mode="w+",
        dtype=np.uint64,
        shape=(len(episodes) + 1,),
    )
    present = None
    if optional:
        present = np.lib.format.open_memmap(
            root / f"{name}.present.npy",
            mode="w+",
            dtype=np.bool_,
            shape=(len(episodes),),
        )
    data_path = root / f"{name}.bin"
    pos = 0
    offsets[0] = 0
    with open(data_path, "wb") as f:
        for i, ep in enumerate(episodes):
            value = getter(ep)
            is_present = value is not None
            if present is not None:
                present[i] = is_present
            if value is None:
                raw = b""
            elif isinstance(value, str):
                raw = value.encode("utf-8")
            else:
                raw = json.dumps(
                    value,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            if raw:
                f.write(raw)
                pos += len(raw)
            offsets[i + 1] = pos
            if (i + 1) % log_every == 0 or i + 1 == n:
                elapsed = time.perf_counter() - t0
                logger.info(
                    "Shared episode catalog string column progress: "
                    "name=%s rows=%d/%d bytes=%d elapsed=%s",
                    name,
                    i + 1,
                    n,
                    pos,
                    _format_seconds(elapsed),
                )
    offsets.flush()
    if present is not None:
        present.flush()
    logger.info(
        "Shared episode catalog string column build done: name=%s rows=%d "
        "bytes=%d elapsed=%s",
        name,
        n,
        pos,
        _format_seconds(time.perf_counter() - t0),
    )
    return pos


class FrameSequenceView:
    """A compact sequence facade for ``Episode.no_static_frames``."""

    __slots__ = ("_catalog", "_episode_idx")

    def __init__(self, catalog: "SharedEpisodeCatalog", episode_idx: int) -> None:
        self._catalog = catalog
        self._episode_idx = int(episode_idx)

    def __len__(self) -> int:
        return int(self._catalog.numeric[self._episode_idx, _COL_NSF_LEN])

    def __getitem__(self, item):
        if isinstance(item, slice):
            return [self[i] for i in range(*item.indices(len(self)))]
        idx = int(item)
        length = len(self)
        if idx < 0:
            idx += length
        if idx < 0 or idx >= length:
            raise IndexError(idx)
        numeric = self._catalog.numeric
        mode = int(numeric[self._episode_idx, _COL_NSF_MODE])
        if mode == _NSF_RANGE:
            return int(numeric[self._episode_idx, _COL_NSF_START]) + idx
        offset = int(numeric[self._episode_idx, _COL_NSF_OFFSET])
        return int(self._catalog.no_static_values[offset + idx])

    def __iter__(self) -> Iterator[int]:
        for i in range(len(self)):
            yield self[i]

    def __repr__(self) -> str:
        return f"FrameSequenceView(len={len(self)})"


class EpisodeView:
    """Lightweight episode facade backed by ``SharedEpisodeCatalog``."""

    __slots__ = ("_catalog", "_idx")

    def __init__(self, catalog: "SharedEpisodeCatalog", idx: int) -> None:
        self._catalog = catalog
        self._idx = int(idx)

    @property
    def path(self) -> str:
        return self._catalog.path.get(self._idx) or ""

    @property
    def num_frames(self) -> int:
        return int(self._catalog.numeric[self._idx, _COL_NUM_FRAMES])

    @property
    def st_frame(self) -> int:
        return int(self._catalog.numeric[self._idx, _COL_ST_FRAME])

    @property
    def ed_frame(self) -> int:
        return int(self._catalog.numeric[self._idx, _COL_ED_FRAME])

    @property
    def length(self) -> int:
        return int(self._catalog.numeric[self._idx, _COL_LENGTH])

    @property
    def episode_type(self) -> str:
        return self._catalog.episode_type.get(self._idx) or ""

    @property
    def task_name(self) -> str:
        return self._catalog.task_name.get(self._idx) or "others"

    @property
    def source_type(self) -> str:
        return self._catalog.source_type.get(self._idx) or "action"

    @property
    def cam_mapping(self) -> Dict[str, str]:
        return self._catalog.get_json(self._catalog.cam_mapping, self._idx) or {}

    @property
    def no_static_frames(self) -> Optional[FrameSequenceView]:
        mode = int(self._catalog.numeric[self._idx, _COL_NSF_MODE])
        if mode == _NSF_NONE:
            return None
        return FrameSequenceView(self._catalog, self._idx)

    @property
    def iter_st(self) -> int:
        return int(self._catalog.numeric[self._idx, _COL_ITER_ST])

    @property
    def iter_ed(self) -> Optional[int]:
        value = int(self._catalog.numeric[self._idx, _COL_ITER_ED])
        return None if value < 0 else value

    @property
    def img_path(self) -> Optional[str]:
        return self._catalog.img_path.get(self._idx)

    @property
    def st_index(self) -> Optional[int]:
        value = int(self._catalog.numeric[self._idx, _COL_ST_INDEX])
        return None if value < 0 else value

    @property
    def ed_index(self) -> Optional[int]:
        value = int(self._catalog.numeric[self._idx, _COL_ED_INDEX])
        return None if value < 0 else value

    @property
    def is_takeover_data(self) -> bool:
        return bool(self._catalog.numeric[self._idx, _COL_IS_TAKEOVER])

    @property
    def av_sync_lag(self) -> int:
        if self._catalog.numeric.shape[1] <= _COL_AV_SYNC_LAG:
            return 0
        return int(self._catalog.numeric[self._idx, _COL_AV_SYNC_LAG])

    @property
    def action_key_mapping(self) -> Optional[Dict[str, Any]]:
        return self._catalog.get_json(self._catalog.action_key_mapping, self._idx)

    @property
    def instruction(self) -> Optional[str]:
        return self._catalog.instruction.get(self._idx)

    @property
    def event_caption_source(self) -> Optional[str]:
        return self._catalog.event_caption_source.get(self._idx)

    @property
    def event_bounds(self):
        return self._catalog.get_json(self._catalog.event_bounds, self._idx)

    @property
    def end_effector_type(self) -> Optional[str]:
        return self._catalog.end_effector_type.get(self._idx)

    @property
    def scene_change_frames(self):
        # Build-time only (consumed by event_clip slicing before export).
        return None

    @property
    def hq_caption(self):
        # Persisted tri-state tier stamp. VGTextProcessor needs it at sample
        # time to pick the caption_sources / structured instruction_path tier;
        # inferring it from event_caption_source only works for the legacy
        # hardcoded HQ key names, not config-driven fields like
        # ``human_segment_caption_list``.
        value = int(self._catalog.numeric[self._idx, _COL_HQ_CAPTION])
        return None if value < 0 else bool(value)

    @property
    def context_st_frame(self):
        value = int(self._catalog.numeric[self._idx, _COL_CONTEXT_ST])
        return None if value < 0 else value

    @property
    def no_subtask_generation(self):
        # Build-time only (consumed by event_clip source selection).
        return None

    def to_dict(self) -> dict:
        return {
            "path": self.path,
            "num_frames": self.num_frames,
            "st_frame": self.st_frame,
            "ed_frame": self.ed_frame,
            "length": self.length,
            "episode_type": self.episode_type,
            "task_name": self.task_name,
            "source_type": self.source_type,
            "cam_mapping": self.cam_mapping,
            "no_static_frames": (
                None if self.no_static_frames is None else list(self.no_static_frames)
            ),
            "iter_st": self.iter_st,
            "iter_ed": self.iter_ed,
            "img_path": self.img_path,
            "st_index": self.st_index,
            "ed_index": self.ed_index,
            "is_takeover_data": self.is_takeover_data,
            "av_sync_lag": self.av_sync_lag,
            "action_key_mapping": self.action_key_mapping,
            "instruction": self.instruction,
            "event_caption_source": self.event_caption_source,
            "event_bounds": self.event_bounds,
            "end_effector_type": self.end_effector_type,
            "hq_caption": self.hq_caption,
            "context_st_frame": self.context_st_frame,
        }

    def __repr__(self) -> str:
        return (
            "EpisodeView("
            f"path={self.path!r}, num_frames={self.num_frames}, "
            f"episode_type={self.episode_type!r})"
        )


class SharedEpisodeCatalog:
    """Read-only mmap-backed episode catalog."""

    def __init__(self, root: str | os.PathLike[str]) -> None:
        self.root = Path(root)
        with open(self.root / "manifest.json", "r", encoding="utf-8") as f:
            self.manifest = json.load(f)
        self.numeric = np.load(self.root / "numeric.npy", mmap_mode="r")
        self.cum_frames = np.load(self.root / "cum_frames.npy", mmap_mode="r")
        self.no_static_values = np.load(
            self.root / "no_static_values.npy",
            mmap_mode="r",
        )
        self.path = _StringColumn(self.root, "path")
        self.task_name = _StringColumn(self.root, "task_name")
        self.source_type = _StringColumn(self.root, "source_type")
        self.episode_type = _StringColumn(self.root, "episode_type")
        self.img_path = _StringColumn(self.root, "img_path", optional=True)
        self.cam_mapping = _StringColumn(self.root, "cam_mapping")
        self.action_key_mapping = _StringColumn(
            self.root, "action_key_mapping", optional=True
        )
        self.instruction = _StringColumn(self.root, "instruction", optional=True)
        self.event_caption_source = _StringColumn(
            self.root, "event_caption_source", optional=True
        )
        self.event_bounds = _StringColumn(self.root, "event_bounds", optional=True)
        self.end_effector_type = _StringColumn(
            self.root, "end_effector_type", optional=True
        )
        self._json_cache: Dict[tuple[str, int], Any] = {}

    def __getstate__(self) -> dict:
        return {"root": str(self.root)}

    def __setstate__(self, state: dict) -> None:
        self.__init__(state["root"])

    @property
    def num_episodes(self) -> int:
        return int(self.manifest.get("num_episodes", 0))

    @property
    def total_frames(self) -> int:
        if len(self.cum_frames) == 0:
            return 0
        return int(self.cum_frames[-1])

    def get_json(self, column: _StringColumn, idx: int) -> Any:
        raw = column.get(idx)
        if raw is None:
            return None
        key = (column.name, idx)
        if key in self._json_cache:
            return self._json_cache[key]
        if raw == "":
            value = {}
        else:
            value = json.loads(raw)
        self._json_cache[key] = value
        return value

    def resolve_episode(self, idx: int) -> EpisodeView:
        return EpisodeView(self, idx)

    def iter_episodes(self) -> Iterator[EpisodeView]:
        for idx in range(self.num_episodes):
            yield self.resolve_episode(idx)

    @classmethod
    def build_or_open(
        cls,
        episodes: Sequence[Episode],
        *,
        cache_key: str,
        root_dir: Optional[str] = None,
    ) -> "SharedEpisodeCatalog":
        base = _catalog_base_dir(root_dir)
        base.mkdir(parents=True, exist_ok=True)
        root = base / cache_key
        lock_path = base / f"{cache_key}.lock"

        with open(lock_path, "w") as lock_file:
            _lock_exclusive(lock_file)
            if _complete_manifest(root):
                return cls(root)
            if root.exists():
                # rmtree fails transiently on shared storage while other
                # readers still hold the old root; retry before giving up.
                last_err: Optional[Exception] = None
                for attempt in range(5):
                    try:
                        shutil.rmtree(root)
                        last_err = None
                        break
                    except OSError as exc:
                        last_err = exc
                        time.sleep(0.5)
                if last_err is not None:
                    raise last_err
            root.mkdir(parents=True, exist_ok=True)
            _build_catalog(root, episodes, cache_key=cache_key)
            gc.collect()
            return cls(root)


def _lock_exclusive(lock_file) -> None:
    try:
        import fcntl

        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
    except Exception:
        # Best-effort fallback for non-POSIX platforms. Training runs are Linux.
        return


def _complete_manifest(root: Path) -> bool:
    manifest = root / "manifest.json"
    if not manifest.exists():
        return False
    try:
        with open(manifest, "r", encoding="utf-8") as f:
            data = json.load(f)
        return (
            # Numeric layout changed in v4 (hq_caption column); older
            # same-shape manifests (2, 3) are no longer loadable.
            data.get("version") == _MANIFEST_VERSION
            and data.get("complete") is True
            and (root / "numeric.npy").exists()
            and (root / "cum_frames.npy").exists()
            and (root / "no_static_values.npy").exists()
        )
    except Exception:
        return False


def _is_range_sequence(values: Sequence[int]) -> bool:
    length = len(values)
    if length == 0:
        return True
    start = int(values[0])
    end = int(values[length - 1])
    if end - start != length - 1:
        return False
    if length <= 64:
        for i, value in enumerate(values):
            if int(value) != start + i:
                return False
    # ``no_static_frames`` is produced by filters as sorted, unique frame
    # indices. For long all-frame episodes, scanning every value would make
    # catalog construction O(total_frames); first/last/len is sufficient under
    # that invariant and keeps it O(num_episodes).
    return True


def _progress_log_every(total: int) -> int:
    if total <= 0:
        return 1
    return max(1, min(250_000, total // 20 or 1))


def _format_seconds(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:d}h{minutes:02d}m{secs:02d}s"
    return f"{minutes:d}m{secs:02d}s"


def _build_catalog(
    root: Path,
    episodes: Sequence[Episode],
    *,
    cache_key: str,
) -> None:
    n = len(episodes)
    build_t0 = time.perf_counter()
    logger.info(
        "Shared episode catalog build start: root=%s episodes=%d cache_key=%s",
        root,
        n,
        cache_key,
    )
    numeric = np.lib.format.open_memmap(
        root / "numeric.npy",
        mode="w+",
        dtype=np.int64,
        shape=(n, _NUM_NUMERIC_COLS),
    )
    cum_frames = np.lib.format.open_memmap(
        root / "cum_frames.npy",
        mode="w+",
        dtype=np.int64,
        shape=(n,),
    )

    sparse_total = 0
    range_count = 0
    sparse_count = 0
    none_count = 0
    log_every = _progress_log_every(n)
    classify_t0 = time.perf_counter()
    for idx, ep in enumerate(episodes):
        nsf = ep.no_static_frames
        if nsf is None:
            none_count += 1
        elif _is_range_sequence(nsf):
            range_count += 1
        else:
            sparse_count += 1
            sparse_total += len(nsf)
        if (idx + 1) % log_every == 0 or idx + 1 == n:
            logger.info(
                "Shared episode catalog classify progress: rows=%d/%d "
                "range_eps=%d sparse_eps=%d sparse_values=%d elapsed=%s",
                idx + 1,
                n,
                range_count,
                sparse_count,
                sparse_total,
                _format_seconds(time.perf_counter() - classify_t0),
            )

    no_static_values = np.lib.format.open_memmap(
        root / "no_static_values.npy",
        mode="w+",
        dtype=np.uint32,
        shape=(sparse_total,),
    )

    frame_prefix = 0
    sparse_offset = 0
    numeric_t0 = time.perf_counter()
    for idx, ep in enumerate(episodes):
        nsf = ep.no_static_frames
        numeric[idx, _COL_NUM_FRAMES] = int(ep.num_frames)
        numeric[idx, _COL_ST_FRAME] = int(ep.st_frame)
        numeric[idx, _COL_ED_FRAME] = int(ep.ed_frame)
        numeric[idx, _COL_LENGTH] = int(ep.length)
        numeric[idx, _COL_ITER_ST] = int(ep.iter_st)
        numeric[idx, _COL_ITER_ED] = -1 if ep.iter_ed is None else int(ep.iter_ed)
        numeric[idx, _COL_ST_INDEX] = -1 if ep.st_index is None else int(ep.st_index)
        numeric[idx, _COL_ED_INDEX] = -1 if ep.ed_index is None else int(ep.ed_index)
        numeric[idx, _COL_IS_TAKEOVER] = int(bool(ep.is_takeover_data))
        numeric[idx, _COL_AV_SYNC_LAG] = int(ep.av_sync_lag)
        hq = getattr(ep, "hq_caption", None)
        numeric[idx, _COL_HQ_CAPTION] = -1 if hq is None else int(bool(hq))
        ctx = getattr(ep, "context_st_frame", None)
        numeric[idx, _COL_CONTEXT_ST] = -1 if ctx is None else int(ctx)

        if nsf is None:
            numeric[idx, _COL_NSF_MODE] = _NSF_NONE
            numeric[idx, _COL_NSF_OFFSET] = 0
            numeric[idx, _COL_NSF_LEN] = 0
            numeric[idx, _COL_NSF_START] = 0
        elif _is_range_sequence(nsf):
            numeric[idx, _COL_NSF_MODE] = _NSF_RANGE
            numeric[idx, _COL_NSF_OFFSET] = 0
            numeric[idx, _COL_NSF_LEN] = len(nsf)
            numeric[idx, _COL_NSF_START] = int(nsf[0]) if nsf else 0
        else:
            length = len(nsf)
            numeric[idx, _COL_NSF_MODE] = _NSF_SPARSE
            numeric[idx, _COL_NSF_OFFSET] = sparse_offset
            numeric[idx, _COL_NSF_LEN] = length
            numeric[idx, _COL_NSF_START] = 0
            if length:
                no_static_values[sparse_offset : sparse_offset + length] = np.asarray(
                    nsf,
                    dtype=np.uint32,
                )
                sparse_offset += length

        frame_prefix += int(ep.num_frames)
        cum_frames[idx] = frame_prefix
        if (idx + 1) % log_every == 0 or idx + 1 == n:
            logger.info(
                "Shared episode catalog numeric progress: rows=%d/%d "
                "frames=%d sparse_written=%d elapsed=%s",
                idx + 1,
                n,
                int(frame_prefix),
                int(sparse_offset),
                _format_seconds(time.perf_counter() - numeric_t0),
            )

    numeric.flush()
    cum_frames.flush()
    no_static_values.flush()

    bytes_written = {
        "path": _write_string_column(root, "path", episodes, lambda ep: ep.path),
        "task_name": _write_string_column(
            root, "task_name", episodes, lambda ep: ep.task_name
        ),
        "source_type": _write_string_column(
            root, "source_type", episodes, lambda ep: ep.source_type
        ),
        "episode_type": _write_string_column(
            root, "episode_type", episodes, lambda ep: ep.episode_type
        ),
        "img_path": _write_string_column(
            root, "img_path", episodes, lambda ep: ep.img_path, optional=True
        ),
        "cam_mapping": _write_string_column(
            root, "cam_mapping", episodes, lambda ep: ep.cam_mapping or {}
        ),
        "action_key_mapping": _write_string_column(
            root,
            "action_key_mapping",
            episodes,
            lambda ep: ep.action_key_mapping,
            optional=True,
        ),
        "instruction": _write_string_column(
            root,
            "instruction",
            episodes,
            lambda ep: ep.instruction,
            optional=True,
        ),
        "event_caption_source": _write_string_column(
            root,
            "event_caption_source",
            episodes,
            lambda ep: getattr(ep, "event_caption_source", None),
            optional=True,
        ),
        "event_bounds": _write_string_column(
            root,
            "event_bounds",
            episodes,
            lambda ep: getattr(ep, "event_bounds", None),
            optional=True,
        ),
        "end_effector_type": _write_string_column(
            root,
            "end_effector_type",
            episodes,
            lambda ep: getattr(ep, "end_effector_type", None),
            optional=True,
        ),
    }

    manifest = {
        "version": _MANIFEST_VERSION,
        "complete": True,
        "cache_key": cache_key,
        "root": str(root),
        "created_at": time.time(),
        "num_episodes": n,
        "total_frames": int(frame_prefix),
        "none_no_static_episodes": int(none_count),
        "range_no_static_episodes": int(range_count),
        "sparse_no_static_episodes": int(sparse_count),
        "sparse_no_static_values": int(sparse_total),
        "string_bytes": bytes_written,
    }
    tmp_manifest = root / "manifest.json.tmp"
    with open(tmp_manifest, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, sort_keys=True)
    os.replace(tmp_manifest, root / "manifest.json")
    logger.info(
        "Shared episode catalog build done: root=%s episodes=%d frames=%d "
        "sparse_values=%d elapsed=%s",
        root,
        n,
        int(frame_prefix),
        int(sparse_total),
        _format_seconds(time.perf_counter() - build_t0),
    )


__all__ = [
    "EpisodeView",
    "FrameSequenceView",
    "SharedEpisodeCatalog",
    "make_episode_catalog_key",
]
