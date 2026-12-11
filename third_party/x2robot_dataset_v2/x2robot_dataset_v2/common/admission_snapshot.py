"""Read-only, bounded-cache lookup of an immutable offline QC snapshot."""
import hashlib
import os
from functools import lru_cache
from pathlib import Path
import sqlite3
import threading
from collections import OrderedDict


@lru_cache(maxsize=8)
def verified(path, digest):
    p = Path(path).resolve()
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    if h.hexdigest() != digest:
        raise ValueError(f"Admission snapshot checksum mismatch: {p}")
    return p


_connections = threading.local()


def connection(path, digest, pid):
    # Probe workers share a process but not a SQLite connection. A thread ID
    # in a global LRU is insufficient: IDs can be reused after thread exit.
    # Also discard inherited connections when a dataloader worker forks.
    current_pid = os.getpid()
    if getattr(_connections, 'pid', None) != current_pid:
        for db in getattr(_connections, 'cache', {}).values():
            db.close()
        _connections.pid = current_pid
        _connections.cache = OrderedDict()
    cache = _connections.cache
    key = (path, digest, pid)
    if key in cache:
        cache.move_to_end(key)
        return cache[key]
    p = verified(path, digest)
    db = sqlite3.connect(p.as_uri() + "?mode=ro&immutable=1", uri=True)
    cache[key] = db
    if len(cache) > 8:
        _, oldest = cache.popitem(last=False)
        oldest.close()
    return db


@lru_cache(maxsize=65536)
def in_scope(path, digest, root, episode_path, pid):
    try:
        topic = "${DATA_ROOT}/" + str(Path(episode_path).parent.relative_to(root))
    except ValueError:
        return False
    return connection(path,digest,pid).execute('SELECT 1 FROM topics WHERE path=?',
                                               (topic,)).fetchone() is not None


@lru_cache(maxsize=65536)
def admitted(path, digest, root, episode_path, is_real_robot, pid=None):
    db = connection(path, digest, os.getpid() if pid is None else pid)
    ep = Path(episode_path)
    try:
        topic = "${DATA_ROOT}/" + str(ep.parent.relative_to(root))
    except ValueError:
        return not is_real_robot
    scope = db.execute("SELECT status FROM topics WHERE path=?", (topic,)).fetchone()
    if scope is None:
        # Real-robot topics absent from the snapshot fail closed. Topics in
        # scope are checked regardless of the alias's action/video-only flag.
        return not is_real_robot
    return db.execute("SELECT 1 FROM episodes WHERE topic=? AND name=?",
                      (topic, ep.name)).fetchone() is not None
