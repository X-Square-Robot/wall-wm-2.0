"""Buffer backends: the four storage operations of the streaming dataloader.

The managed buffer is an area of fast storage whose *content* we control:

- ``ensure``   — bring episodes into the buffer (swap in)
- ``drop``     — remove episodes from the buffer (swap out)
- ``resident`` — how much of each episode is currently in the buffer
- ``open``     — POSIX-style read for the sampling path

Backend implementations:

``JuiceFSBackend``
    The production backend.  The buffer is the JuiceFS distributed cache
    group; ensure/drop/resident map to the SDK's ``warmup`` /
    ``warmup(evict=True)`` / ``warmup(check=True)`` — all three primitives
    were verified against the deployed cache service.

    Perf note baked into the API: ``warmup``'s ``threads`` only parallelises
    WITHIN one call — looping episodes serially measured 108 MB/s vs 740+
    MB/s for batched ingestion.  ``ensure``/``drop`` therefore fan calls out
    over a thread pool; do not "simplify" this into a sequential loop.

``PosixBackend``
    Plan-B backend (a unified fast filesystem) and the workhorse of the unit
    tests: ensure=copy, drop=delete, resident=stat, open=open.

``DirectBackend``
    No-SDK fallback for an already mounted filesystem: ensure/check/open use
    the authoritative mount directly, while drop only changes the
    scheduler's logical state and never deletes source data.

Both raise nothing for per-path failures — they return per-path results.
A failed drop only delays an eviction; a failed ensure is retried by the
ingest loop.  Neither is worth crashing the scheduler for.
``resident`` distinguishes "absent" (0.0) from "the check itself failed"
(sentinel ``-1.0``) so a broken control path cannot masquerade as an empty
buffer and stampede the ingest loop.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
import threading
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import BinaryIO, Dict, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# JuiceFS SDK access (scheduler process only).
#
# The SDK is used for one thing: ``warmup()`` from rank0's scheduler to fill
# the cache group. Data is never read through it -- training containers have
# no IB netdev and the wheel is built without ibverbs, so an SDK read is a
# plain TCP read of the same cache group FUSE already serves, and the client
# is not fork-safe (DataLoader workers deadlock). Workers read FUSE.
# ---------------------------------------------------------------------------

# FUSE mount root -> SDK hyphenated volume roots. Only the first segment is
# renamed; the rest of the path (which legitimately has underscores) is kept.
_MOUNT_ROOT = os.environ.get("JFS_FUSE_ROOT", "").rstrip("/")
# Deployment-specific aliases are supplied as JSON, e.g. {"local": "remote"}.
# Generic underscore-to-hyphen translation remains the default.
_VOLUME_MAP = json.loads(os.environ.get("JFS_VOLUME_MAP", "{}"))
if not isinstance(_VOLUME_MAP, dict) or not all(
        isinstance(key, str) and isinstance(value, str)
        for key, value in _VOLUME_MAP.items()):
    raise ValueError("JFS_VOLUME_MAP must be a JSON object of string aliases")


def to_sdk_path(fuse_path: str) -> str:
    """Translate configured mount paths; preserve SDK paths unchanged."""
    p = str(fuse_path)
    if not _MOUNT_ROOT or not p.startswith(_MOUNT_ROOT + "/"):
        return p
    seg, sep, tail = p[len(_MOUNT_ROOT) + 1:].partition("/")
    vol = _VOLUME_MAP.get(seg, seg.replace("_", "-"))
    return "/" + vol + (("/" + tail) if sep else "")


_clients: dict = {}          # pid -> juicefs.Client: one per process, never across a fork
_clients_lock = threading.Lock()


def _build_client():
    token = os.environ.get("JFS_TOKEN", "")
    if not token:
        raise RuntimeError("JFS_TOKEN not set (export it at runtime; never commit it)")
    cache_group = os.environ.get("JFS_CACHE_GROUP", "").strip()
    if not cache_group:
        raise RuntimeError("Set JFS_CACHE_GROUP to the deployment's cache group")
    for name in ("JFS_VOLUME", "JFS_CONSOLE_URL"):
        if not os.environ.get(name, "").strip():
            raise RuntimeError(f"Set {name} for the configured JuiceFS backend")

    sdk_path = os.environ.get("JFS_SDK_PATH", "")
    if sdk_path:
        raise RuntimeError("JFS_SDK_PATH is unsupported; install a compatible storage client")
    from juicefs import Client  # deferred: not installed on CI

    kw = dict(
        token=token,
        conf_dir=os.environ.get("JFS_CONF_DIR", "~/.juicefs"),
        console_url=os.environ["JFS_CONSOLE_URL"],
        no_sharing=os.environ.get("JFS_NO_SHARING", "1") not in ("0", "", "false", "False"),
        buffer_size=os.environ.get("JFS_BUFFER_SIZE", "512M"),
        max_downloads=int(os.environ.get("JFS_MAX_DOWNLOADS", "32")),
    )
    kw["cache_group"] = cache_group
    volume = os.environ["JFS_VOLUME"]
    logger.info("JuiceFS SDK client: volume=%s cache_group=%r pid=%d",
                volume, cache_group, os.getpid())
    return Client(volume, **kw)


def get_client():
    """Per-process SDK client built from ``JFS_*`` env (token stays out of config)."""
    pid = os.getpid()
    if pid not in _clients:
        with _clients_lock:
            if pid not in _clients:
                _clients[pid] = _build_client()
    return _clients[pid]

__all__ = ["OpResult", "BufferBackend", "JuiceFSBackend", "PosixBackend",
           "DirectBackend"]


@dataclass(frozen=True)
class OpResult:
    ok: bool
    detail: str = ""


def _run_pool(paths: Sequence[str], fn, pool: ThreadPoolExecutor
              ) -> Dict[str, OpResult]:
    """Fan ``fn(path)`` out over the backend's persistent pool; exceptions
    become OpResults.  ``fn`` may itself return an OpResult (e.g. parsed from
    an SDK response); a plain return counts as success."""

    def _one(p: str) -> Tuple[str, OpResult]:
        try:
            r = fn(p)
            return p, (r if isinstance(r, OpResult) else OpResult(True))
        except Exception as exc:  # per-path failure is data, not a crash
            logger.warning("backend op failed for %s: %r", p, exc)
            return p, OpResult(False, repr(exc))

    if not paths:
        return {}
    return dict(pool.map(_one, paths))


def _map_pool(paths: Sequence[str], fn, pool: ThreadPoolExecutor,
              sentinel: float = -1.0, label: str = "check") -> Dict[str, float]:
    """Like _run_pool but for float-valued checks: an exception maps to the
    ``sentinel`` (NOT 0.0 — callers must be able to tell "absent" apart from
    "check failed").  ``label`` names the op in warnings."""

    def _one(p: str) -> Tuple[str, float]:
        try:
            return p, float(fn(p))
        except Exception as exc:
            logger.warning("%s failed for %s: %r", label, p, exc)
            return p, sentinel

    if not paths:
        return {}
    return dict(pool.map(_one, paths))


class BufferBackend(ABC):
    """The four buffer operations (backend abstraction)."""

    @abstractmethod
    def ensure(self, paths: Sequence[str]) -> Dict[str, OpResult]:
        """Bring episodes (directories) into the buffer.  Idempotent.

        Contract: an episode with NO files (missing or empty directory) is an
        ensure *failure* on every backend — such an episode can never serve a
        sample, and treating it as success would let it reach RESIDENT and
        loop."""

    @abstractmethod
    def drop(self, paths: Sequence[str]) -> Dict[str, OpResult]:
        """Remove episodes from the buffer.  Missing paths are not an error."""

    @abstractmethod
    def resident(self, paths: Sequence[str]) -> Dict[str, float]:
        """Residency fraction per path: 1.0 fully in buffer, 0.0 absent,
        ``-1.0`` = the check itself failed (do NOT treat as absent)."""

    @abstractmethod
    def open(self, path: str) -> BinaryIO:
        """Open a file inside an (ensured) episode for reading."""

    def close(self) -> None:
        """Release backend resources (thread pools).  Idempotent."""

    @abstractmethod
    def stat_bytes(self, paths: Sequence[str]) -> Dict[str, int]:
        """Total bytes of each episode at the SOURCE (pre-flight sizing for
        the oversize check and the byte reservation under the global cap).  ``-1`` = the
        stat itself failed (same sentinel philosophy as resident); ``0`` = no
        payload bytes, which per the ensure contract is never admissible."""


# ----------------------------------------------------------------------
# JuiceFS cache-group backend
# ----------------------------------------------------------------------


class JuiceFSBackend(BufferBackend):
    """Managed JuiceFS cache group.

    Parameters
    ----------
    client:
        A juicefs ``Client``-like object; only ``warmup(path, ...)`` is
        used — data reads never go through the SDK (see ``open``).  Injected
        so unit tests can cover all
        backend logic with a fake; production constructs the real SDK client
        (see ``from_params``).
    control_prefix / read_prefix:
        The same episode has different path spellings per access route
        (e.g. SDK volume ``/remote-volume/...`` vs training-node FUSE mount
        ``/mnt/storage/...``).  Two conventions are supported:

        * prefixes given  -> manifest paths are in *control* (SDK volume)
          spelling; SDK ops use them as-is, ``open`` rewrites control->read.
        * prefixes empty  -> manifest paths use the configured FUSE mount;
          SDK ops translate them via ``to_sdk_path`` and ``open`` reads them
          unchanged. Rank0 warms the shared cache group and every rank reads
          through the mount.
    evict_on_drop:
        ``False`` (default) makes ``drop`` a no-op success: the cache group
        is shared by every tenant on the cluster and its LRU owns eviction;
        a per-job scheduler evicting shared blocks would hurt other jobs.
        ``True`` restores ``warmup(evict=True)`` (private cache groups).
    """

    def __init__(
        self,
        client,
        *,
        control_prefix: str = "",
        read_prefix: str = "",
        warmup_threads: int = 8,
        concurrency: int = 32,
        evict_on_drop: bool = False,
    ) -> None:
        if bool(control_prefix) != bool(read_prefix):
            raise ValueError("control_prefix and read_prefix must be given together")
        self._client = client
        self._control_prefix = control_prefix.rstrip("/")
        self._read_prefix = read_prefix.rstrip("/")
        self._evict_on_drop = bool(evict_on_drop)
        self._warmup_threads = int(warmup_threads)
        self._concurrency = int(concurrency)
        # persistent pool, created lazily per-pid (fork safety, see _get_pool)
        self._pool: Optional[ThreadPoolExecutor] = None
        self._pool_pid = -1
        self._closed = False

    def _get_pool(self) -> ThreadPoolExecutor:
        if self._closed:
            raise RuntimeError("backend used after close()")
        if (self._pool is not None
                and getattr(self._pool, "_shutdown", False)):
            # A third-party cleanup hook in the host process (suspect: the
            # training stack sweeping global executors) may shut down our
            # executor; rebuild as after a fork and warn, don't bury the cause
            logger.warning("backend pool found shutdown by foreign code — "
                           "rebuilding after an external pool shutdown")
            self._pool = None
        if self._pool is None or self._pool_pid != os.getpid():
            # fork safety: an executor inherited across fork carries dead
            # parent threads and a stale idle counter -- pool.map in the
            # child would enqueue work nobody consumes and hang silently.
            # PyTorch DataLoader forks by default, so the pool is rebuilt
            # lazily per-pid instead of created in __init__.
            self._pool = ThreadPoolExecutor(max_workers=self._concurrency)
            self._pool_pid = os.getpid()
        return self._pool

    def close(self) -> None:
        self._closed = True
        if self._pool is not None and self._pool_pid == os.getpid():
            self._pool.shutdown(wait=True)
        self._pool = None

    @classmethod
    def from_params(cls, volume: str, sdk_params: Dict, **kw):
        """Build a client from explicitly supplied connection parameters."""
        from juicefs import Client  # deferred: not installed on CI

        return cls(Client(volume, **sdk_params), **kw)

    # -- path spelling ------------------------------------------------

    def _sdk_path(self, path: str) -> str:
        """Spelling handed to the SDK (warmup / check / evict)."""
        if self._control_prefix:
            return path                     # manifest already in SDK spelling
        # Manifest paths are FUSE spellings; the SDK addresses the same data
        # under hyphenated volume roots, so warmup fills the cache group FUSE reads.
        return to_sdk_path(path)

    def _to_read_path(self, path: str) -> str:
        """FUSE spelling handed to ``open``."""
        if not self._control_prefix:
            return path                     # FUSE manifest, FUSE read: as-is
        if not path.startswith(self._control_prefix + "/"):
            raise ValueError(
                f"path {path!r} outside control prefix {self._control_prefix!r}")
        return self._read_prefix + path[len(self._control_prefix):]

    # -- four ops ------------------------------------------------------

    @staticmethod
    def _parse_warmup(resp, *, missing_ok: bool) -> OpResult:
        """The real SDK's warmup does NOT raise for missing paths or partial
        fills — it reports Count/Bytes/Fail/FailBytes (verified against the live service:
        a nonexistent path "succeeds" with zero counts, and a fill degraded
        by peer timeouts left residency at 0.956 while returning normally).
        So success must be judged from the response, not from no-exception."""
        if not isinstance(resp, dict):
            return OpResult(True)  # older SDK builds return None; trust no-raise
        total = int(resp.get("Bytes", 0) or 0)
        fail = int(resp.get("FailBytes", 0) or 0) or int(resp.get("Fail", 0) or 0)
        # judged by BYTES, aligned with resident's denominator: files that
        # exist but are all zero-byte used to pass ensure while resident
        # stayed 0.0 forever -> infinite re-ensure
        if total <= 0:
            return (OpResult(True) if missing_ok
                    else OpResult(False,
                                  f"nothing to warm (missing/empty/zero-byte): {resp}"))
        if fail:
            return OpResult(False, f"partial fill, retry needed: {resp}")
        return OpResult(True)

    def ensure(self, paths: Sequence[str]) -> Dict[str, OpResult]:
        # Fan-out over calls: threads= only parallelises within one call
        # (measured 7x difference — see module docstring).
        return _run_pool(
            paths,
            lambda p: self._parse_warmup(
                self._client.warmup(
                    self._sdk_path(p), threads=self._warmup_threads),
                missing_ok=False),
            self._get_pool(),
        )

    def drop(self, paths: Sequence[str]) -> Dict[str, OpResult]:
        if not self._evict_on_drop:
            # shared cache group: never evict other tenants' blocks. The
            # scheduler's byte accounting still turns the episode over; the
            # cache group's own LRU decides when the blocks actually go.
            return {p: OpResult(True, "evict disabled (shared cache group)")
                    for p in paths}
        # missing_ok: dropping something absent is idempotent success
        return _run_pool(
            paths,
            lambda p: self._parse_warmup(
                self._client.warmup(self._sdk_path(p), evict=True),
                missing_ok=True),
            self._get_pool(),
        )

    def resident(self, paths: Sequence[str]) -> Dict[str, float]:
        def _one(p: str) -> float:
            r = self._client.warmup(self._sdk_path(p), check=True)
            total = float(r.get("Bytes", 0) or 0)
            fail = float(r.get("FailBytes", 0) or 0)
            return (1.0 - fail / total) if total > 0 else 0.0

        return _map_pool(paths, _one, self._get_pool(), label="resident check")

    def stat_bytes(self, paths: Sequence[str]) -> Dict[str, int]:
        def _one(p: str) -> int:
            r = self._client.warmup(
                self._sdk_path(p), check=True)       # metadata-only
            return int(r.get("Bytes", 0) or 0)      # missing -> 0 (permanent)

        out = _map_pool(paths, _one, self._get_pool(), sentinel=-1.0,
                        label="stat_bytes")
        return {p: int(v) for p, v in out.items()}

    def open(self, path: str) -> BinaryIO:
        # Always FUSE: the SDK client is not fork-safe (a read in a worker
        # deadlocks), and with no IB in the container an SDK read is plain
        # TCP against the same cache group anyway
        return open(self._to_read_path(path), "rb")


# ----------------------------------------------------------------------
# Plain-filesystem backend (plan B + unit-test workhorse)
# ----------------------------------------------------------------------


class PosixBackend(BufferBackend):
    """Buffer = a directory on a fast POSIX filesystem.

    Manifest paths live under ``src_root`` (the authoritative store);
    ensure copies an episode's files under ``buf_root`` mirroring the
    relative layout; open reads from the buffer only (sampling must not
    silently fall back to slow storage — a miss is a bug we want to see).
    """

    def __init__(self, src_root: str, buf_root: str, *, concurrency: int = 16):
        self._src = os.path.abspath(src_root)
        self._buf = os.path.abspath(buf_root)
        self._concurrency = int(concurrency)
        os.makedirs(self._buf, exist_ok=True)
        self._pool: Optional[ThreadPoolExecutor] = None
        self._pool_pid = -1
        self._closed = False

    def _get_pool(self) -> ThreadPoolExecutor:
        if self._closed:
            raise RuntimeError("backend used after close()")
        if (self._pool is not None
                and getattr(self._pool, "_shutdown", False)):
            # same as JuiceFSBackend._get_pool
            logger.warning("backend pool found shutdown by foreign code — "
                           "rebuilding after an external pool shutdown")
            self._pool = None
        if self._pool is None or self._pool_pid != os.getpid():
            # fork safety, see JuiceFSBackend._get_pool
            self._pool = ThreadPoolExecutor(max_workers=self._concurrency)
            self._pool_pid = os.getpid()
        return self._pool

    def close(self) -> None:
        self._closed = True
        if self._pool is not None and self._pool_pid == os.getpid():
            self._pool.shutdown(wait=True)
        self._pool = None

    def _rel(self, path: str) -> str:
        ap = os.path.abspath(path)
        if not (ap + os.sep).startswith(self._src + os.sep):
            raise ValueError(f"path {path!r} outside src_root {self._src!r}")
        rel = os.path.relpath(ap, self._src)
        if rel in (".", ""):
            # src_root itself would make ensure copy the WHOLE store and
            # drop rmtree the whole buffer
            raise ValueError("path must be strictly inside src_root")
        return rel

    @staticmethod
    def _fresh(src: str, dst: str) -> bool:
        """Up-to-date = same size AND dst at least as new as src.  Size alone
        misses same-size content changes."""
        try:
            ss, ds = os.stat(src), os.stat(dst)
        except FileNotFoundError:
            return False
        return ds.st_size == ss.st_size and ds.st_mtime >= ss.st_mtime

    @staticmethod
    def _copy_atomic(src: str, dst: str) -> None:
        """Copy via unique temp file + os.replace so readers never observe a
        half-written file and a killed copy leaves no corrupt dst.

        src is stat'd BEFORE reading and the temp gets that pre-copy mtime:
        copy2 would re-stat AFTER copying, so a same-size
        rewrite of src during the copy would stamp the stale dst with the
        NEW mtime and _fresh would judge it up to date forever.  With the
        pre-copy stamp, any concurrent modification leaves src newer than
        dst and the next ensure re-copies."""
        pre = os.stat(src)
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(dst),
                                   prefix=os.path.basename(dst) + ".tmp-")
        os.close(fd)
        try:
            shutil.copyfile(src, tmp)
            shutil.copymode(src, tmp)   # mkstemp is 0600; keep copy2's mode
            os.utime(tmp, ns=(pre.st_atime_ns, pre.st_mtime_ns))
            os.replace(tmp, dst)
        except BaseException:
            try:
                os.remove(tmp)
            finally:
                raise

    def _bufpath(self, path: str) -> str:
        return os.path.join(self._buf, self._rel(path))

    def _ensure_one(self, path: str) -> None:
        src, dst = os.path.join(self._src, self._rel(path)), self._bufpath(path)
        n_bytes = 0
        was_dir = os.path.isdir(src)
        if was_dir:
            for root, _dirs, files in os.walk(src):
                rel = os.path.relpath(root, src)
                droot = os.path.join(dst, rel) if rel != "." else dst
                for f in files:
                    s = os.path.join(root, f)
                    sz = os.path.getsize(s)
                    if sz <= 0:
                        continue          # zero-byte files carry no payload
                    n_bytes += sz
                    # lazy dir creation: an ensure that fails (e.g. empty
                    # episode) must leave zero debris in the buffer
                    os.makedirs(droot, exist_ok=True)
                    d = os.path.join(droot, f)
                    if not self._fresh(s, d):
                        self._copy_atomic(s, d)
        elif os.path.isfile(src):
            n_bytes = os.path.getsize(src)
            if n_bytes > 0:
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                if not self._fresh(src, dst):
                    self._copy_atomic(src, dst)
        else:
            raise FileNotFoundError(src)
        if n_bytes <= 0 and was_dir:
            # reuse the branch-time isdir: if src is deleted mid-walk, a fresh
            # isdir would be False and an empty ensure would slip through as
            # ok=True.  Byte-based, aligned with
            # resident's denominator (zero-byte backlog fix).
            raise ValueError(
                f"no payload bytes under episode path (empty/zero-byte): {src}")
        if n_bytes <= 0:
            raise ValueError(f"zero-byte episode file: {src}")

    def ensure(self, paths: Sequence[str]) -> Dict[str, OpResult]:
        return _run_pool(paths, self._ensure_one, self._get_pool())

    def drop(self, paths: Sequence[str]) -> Dict[str, OpResult]:
        def _drop(p: str) -> None:
            dst = self._bufpath(p)
            if os.path.isdir(dst):
                shutil.rmtree(dst)
            elif os.path.exists(dst):
                os.remove(dst)
            # missing: fine — drop is idempotent

        return _run_pool(paths, _drop, self._get_pool())

    def resident(self, paths: Sequence[str]) -> Dict[str, float]:
        def _one(p: str) -> float:
            src = os.path.join(self._src, self._rel(p))
            dst = self._bufpath(p)
            if os.path.isfile(src):
                return 1.0 if self._fresh(src, dst) else 0.0
            if not os.path.isdir(src):
                raise FileNotFoundError(src)   # manifest error -> sentinel
            total = have = 0
            for root, _d, files in os.walk(src):
                rel = os.path.relpath(root, src)
                for f in files:
                    s = os.path.join(root, f)
                    d = os.path.join(dst, rel, f) if rel != "." \
                        else os.path.join(dst, f)
                    sz = os.path.getsize(s)
                    total += sz
                    if self._fresh(s, d):
                        have += sz
            return have / total if total else 0.0

        return _map_pool(paths, _one, self._get_pool(), label="resident check")

    def stat_bytes(self, paths: Sequence[str]) -> Dict[str, int]:
        def _one(p: str) -> int:
            src = os.path.join(self._src, self._rel(p))
            if os.path.isfile(src):
                return os.path.getsize(src)
            if not os.path.isdir(src):
                # missing is a DEFINITIVE answer -> 0 = permanent, matching
                # the JuiceFS backend; -1 stays "stat itself failed"
                return 0
            return sum(os.path.getsize(os.path.join(r, f))
                       for r, _d, fs in os.walk(src) for f in fs)

        out = _map_pool(paths, _one, self._get_pool(), sentinel=-1.0,
                        label="stat_bytes")
        return {p: int(v) for p, v in out.items()}

    def open(self, path: str) -> BinaryIO:
        return open(self._bufpath(path), "rb")


class DirectBackend(PosixBackend):
    """Read episodes directly from an existing filesystem mount.

    This is the no-SDK counterpart of ``JuiceFSBackend``: the scheduler keeps
    its logical residency/accounting, but no files are copied or deleted.
    ``src_root == buf_root`` is intentional and confined to this class.  It
    is never safe for the regular copying/deleting ``PosixBackend``.
    """

    def __init__(self, src_root: str, *, concurrency: int = 16):
        super().__init__(src_root, src_root, concurrency=concurrency)

    def _ensure_one(self, path: str) -> None:
        src = self._bufpath(path)  # also validates strict containment
        if os.path.isfile(src):
            if os.path.getsize(src) <= 0:
                raise ValueError(f"zero-byte episode file: {src}")
            return
        if not os.path.isdir(src):
            raise FileNotFoundError(src)
        for root, _dirs, files in os.walk(src):
            for name in files:
                if os.path.getsize(os.path.join(root, name)) > 0:
                    return
        raise ValueError(f"no payload bytes under episode path: {src}")

    def drop(self, paths: Sequence[str]) -> Dict[str, OpResult]:
        # The source mount is shared, authoritative storage, never a private
        # buffer.  Scheduler eviction therefore only drops logical residency.
        return {p: OpResult(True, "direct backend: source left untouched")
                for p in paths}
