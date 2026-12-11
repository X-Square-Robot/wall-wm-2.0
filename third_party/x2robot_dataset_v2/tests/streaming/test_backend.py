"""Contract tests for BufferBackend implementations.

The same behavioural contract runs against:
- PosixBackend on tmp dirs (always), and
- JuiceFSBackend wired to a FakeJuiceFSClient (always) — this covers the
  backend's own logic (pooling, per-path results, path spelling, check
  parsing) without the SDK.

A live-cluster integration test for the real SDK is marked ``integration`` and
skipped unless X2_JFS_INTEGRATION=1 (run manually with deployment credentials).
"""
import os

import pytest

from x2robot_dataset_v2.streaming.backend import (
    DirectBackend,
    JuiceFSBackend,
    OpResult,
    PosixBackend,
    to_sdk_path,
)


# ----------------------------------------------------------------------
# Fake JuiceFS client: dict-backed object store + cache set
# ----------------------------------------------------------------------

class FakeJuiceFSClient:
    """Mimics the four SDK behaviours the backend uses.

    Files are ``{path: bytes}``; the "cache group" is a set of cached paths.
    warmup(path) caches every file under path; evict removes; check reports
    Bytes/FailBytes exactly like the real SDK does.
    """

    def __init__(self, files):
        self.files = dict(files)
        self.cached = set()
        self.calls = []          # (op, path) log for assertions
        self.fail_on = set()     # paths whose ops raise (peer-timeout sim)
        self.partial_on = set()  # files whose fill silently fails (FailBytes)
        self.check_threads = set()   # thread idents that served check calls
        self.check_delay = 0.0

    def _under(self, path):
        p = path.rstrip("/")
        return [f for f in self.files if f == p or f.startswith(p + "/")]

    def warmup(self, path, threads=10, evict=False, check=False):
        if path in self.fail_on:
            raise TimeoutError(f"peer i/o timeout for {path}")
        if check:
            import threading, time
            self.check_threads.add(threading.get_ident())
            if self.check_delay:
                time.sleep(self.check_delay)
            fs = self._under(path)
            total = sum(len(self.files[f]) for f in fs)
            fail = sum(len(self.files[f]) for f in fs if f not in self.cached)
            return {"Count": len(fs), "Bytes": total, "FailBytes": fail}
        self.calls.append(("evict" if evict else "warmup", path))
        fs = self._under(path)
        # real SDK behaviour (verified live): missing path does NOT raise,
        # it reports zero counts; partial fills report FailBytes > 0
        failed = 0
        for f in fs:
            if not evict and f in self.partial_on:
                failed += len(self.files[f])
                continue
            (self.cached.discard if evict else self.cached.add)(f)
        total = sum(len(self.files[f]) for f in fs)
        return {"Count": len(fs), "Bytes": total,
                "Fail": 1 if failed else 0, "FailBytes": failed}


EP1 = "/store/robot/10000/ep_a"
EP2 = "/store/robot/10000/ep_b"
FILES = {
    f"{EP1}/leftImg.mp4": b"left-bytes" * 100,
    f"{EP1}/action.npy": b"npy" * 10,
    f"{EP2}/leftImg.mp4": b"other" * 200,
}


def _materialize(tmp_path):
    src = tmp_path / "src"
    for p, data in FILES.items():
        f = src / p.lstrip("/")
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(data)
    return src


def make_posix(tmp_path):
    src = _materialize(tmp_path)
    root = str(src / "store")
    remap = lambda p: str(src / p.lstrip("/"))
    return PosixBackend(root, str(tmp_path / "buf")), remap


def test_direct_backend_reads_in_place_and_never_deletes_source(tmp_path):
    src = _materialize(tmp_path)
    be = DirectBackend(str(src / "store"))
    episode = str(src / EP1.lstrip("/"))
    try:
        assert be.ensure([episode])[episode].ok
        assert be.resident([episode])[episode] == 1.0
        assert be.stat_bytes([episode])[episode] > 0
        with be.open(f"{episode}/leftImg.mp4") as f:
            assert f.read() == FILES[f"{EP1}/leftImg.mp4"]
        assert be.drop([episode])[episode].ok
        assert os.path.isfile(f"{episode}/leftImg.mp4")
    finally:
        be.close()


def make_jfs(tmp_path):
    # manifest in SDK (control) spelling — the fake caches by it — while
    # open() rewrites to the read prefix where the bytes really live (FUSE)
    src = _materialize(tmp_path)
    client = FakeJuiceFSClient(FILES)
    # contract test = private cache group: drop must really evict
    be = JuiceFSBackend(client, evict_on_drop=True, control_prefix="/store",
                        read_prefix=str(src / "store"))
    return be, (lambda p: p)


@pytest.fixture(params=["posix", "jfs"])
def backend_and_map(request, tmp_path):
    return (make_posix if request.param == "posix" else make_jfs)(tmp_path)


# ----------------------------------------------------------------------
# The contract
# ----------------------------------------------------------------------

class TestContract:
    def test_ensure_then_resident_then_drop(self, backend_and_map):
        be, m = backend_and_map
        assert be.resident([m(EP1)])[m(EP1)] == 0.0
        res = be.ensure([m(EP1)])
        assert res[m(EP1)].ok
        assert be.resident([m(EP1)])[m(EP1)] == 1.0
        assert be.resident([m(EP2)])[m(EP2)] == 0.0   # untouched episode
        assert be.drop([m(EP1)])[m(EP1)].ok
        assert be.resident([m(EP1)])[m(EP1)] == 0.0

    def test_open_roundtrip(self, backend_and_map):
        be, m = backend_and_map
        be.ensure([m(EP1)])
        with be.open(m(f"{EP1}/leftImg.mp4")) as f:
            assert f.read() == FILES[f"{EP1}/leftImg.mp4"]

    def test_ensure_idempotent(self, backend_and_map):
        be, m = backend_and_map
        assert be.ensure([m(EP1)])[m(EP1)].ok
        assert be.ensure([m(EP1)])[m(EP1)].ok
        assert be.resident([m(EP1)])[m(EP1)] == 1.0

    def test_drop_missing_is_ok(self, backend_and_map):
        be, m = backend_and_map
        assert be.drop([m(EP1)])[m(EP1)].ok        # never ensured: idempotent

    def test_ensure_nonexistent_reports_not_raises(self, backend_and_map):
        be, m = backend_and_map
        bad = m("/store/robot/10000/no_such_ep")
        res = be.ensure([bad, m(EP1)])
        assert not res[bad].ok and res[bad].detail
        assert res[m(EP1)].ok                       # one bad path does not fail the others

    def test_empty_batch(self, backend_and_map):
        be, _ = backend_and_map
        assert be.ensure([]) == {} and be.drop([]) == {}


# ----------------------------------------------------------------------
# Backend-specific behaviours
# ----------------------------------------------------------------------

class TestPosixSpecific:
    def test_partial_residency(self, tmp_path):
        be, m = make_posix(tmp_path)
        be.ensure([m(EP1)])
        # delete one buffered file -> fraction strictly between 0 and 1
        buf_ep = be._bufpath(m(EP1))
        os.remove(os.path.join(buf_ep, "action.npy"))
        frac = be.resident([m(EP1)])[m(EP1)]
        assert 0.0 < frac < 1.0

    def test_path_outside_root_rejected(self, tmp_path):
        be, _ = make_posix(tmp_path)
        with pytest.raises(ValueError, match="outside src_root"):
            be.open("/etc/passwd")

    def test_open_before_ensure_is_a_miss(self, tmp_path):
        be, m = make_posix(tmp_path)
        with pytest.raises(FileNotFoundError):
            be.open(m(f"{EP1}/leftImg.mp4"))       # no silent slow-path fallback


class TestJuiceFSSpecific:
    def test_per_path_failure_isolated(self, tmp_path):
        client = FakeJuiceFSClient(FILES)
        client.fail_on.add(EP1)                    # simulated peer timeout
        be = JuiceFSBackend(client)
        res = be.ensure([EP1, EP2])
        assert not res[EP1].ok and "Timeout" in res[EP1].detail
        assert res[EP2].ok

    def test_resident_parses_check_semantics(self):
        client = FakeJuiceFSClient(FILES)
        be = JuiceFSBackend(client)
        be.ensure([EP1])
        client.cached.discard(f"{EP1}/action.npy")  # partially evicted by LRU
        frac = be.resident([EP1])[EP1]
        assert 0.0 < frac < 1.0

    def test_mount_path_spelling(self):
        client = FakeJuiceFSClient(
            {"/mnt/vol/robot/10000/ep_a/leftImg.mp4": b"x"})
        be = JuiceFSBackend(client,
                            control_prefix="/sdk-volume",
                            read_prefix="/mnt/vol")
        # control spelling in, read spelling out
        assert (be._to_read_path("/sdk-volume/robot/10000/ep_a/leftImg.mp4")
                == "/mnt/vol/robot/10000/ep_a/leftImg.mp4")
        with pytest.raises(ValueError, match="outside control prefix"):
            be._to_read_path("/elsewhere/file")

    @pytest.mark.parametrize("mount_root,segment", [
        ("/mount/data", "test_volume"),
        ("/mount/other", "test-volume"),
    ])
    def test_mount_without_prefixes_is_fuse_manifest(self, monkeypatch, mount_root, segment):
        """No prefixes = manifest in FUSE spelling: open as-is, SDK side via to_sdk_path."""
        monkeypatch.setattr("x2robot_dataset_v2.streaming.backend._MOUNT_ROOT", mount_root)
        monkeypatch.setattr("x2robot_dataset_v2.streaming.backend._VOLUME_MAP", {})
        be = JuiceFSBackend(FakeJuiceFSClient({}))
        fuse = f"{mount_root}/{segment}/robot/10000/ep_a"
        assert be._to_read_path(fuse) == fuse
        assert be._sdk_path(fuse) == "/test-volume/robot/10000/ep_a"
        assert be._sdk_path("/store/robot/ep") == "/store/robot/ep"  # non-mount passthrough
        with pytest.raises(ValueError, match="given together"):
            JuiceFSBackend(FakeJuiceFSClient({}),
                           control_prefix="/sdk-volume")

    def test_drop_is_noop_on_shared_cache_group(self):
        client = FakeJuiceFSClient(dict(FILES))
        be = JuiceFSBackend(client)                     # evict_on_drop=False
        be.ensure([EP1])
        assert be.drop([EP1])[EP1].ok
        assert be.resident([EP1])[EP1] == 1.0           # nothing evicted
        be2 = JuiceFSBackend(client, evict_on_drop=True)
        assert be2.drop([EP1])[EP1].ok
        assert be2.resident([EP1])[EP1] == 0.0

    def test_mount_translation_preserves_sdk_paths(self, monkeypatch):
        monkeypatch.setattr(
            "x2robot_dataset_v2.streaming.backend._MOUNT_ROOT", "")
        assert to_sdk_path("/sdk-volume/episode") == "/sdk-volume/episode"
        assert to_sdk_path("/store/robot/episode") == "/store/robot/episode"
        monkeypatch.setattr(
            "x2robot_dataset_v2.streaming.backend._MOUNT_ROOT", "/mount/data")
        assert to_sdk_path("/mount/data/test_volume/episode") == "/test-volume/episode"
        assert to_sdk_path("/elsewhere/example") == "/elsewhere/example"

    def test_configured_volume_alias_preserves_other_translation(self, monkeypatch):
        monkeypatch.setattr(
            "x2robot_dataset_v2.streaming.backend._MOUNT_ROOT", "/mount/data")
        monkeypatch.setattr(
            "x2robot_dataset_v2.streaming.backend._VOLUME_MAP",
            {"local_volume": "different-sdk-name"})
        assert to_sdk_path("/mount/data/local_volume/ep") == "/different-sdk-name/ep"
        assert to_sdk_path("/mount/data/other_volume/ep") == "/other-volume/ep"

    @pytest.mark.parametrize("value", ['{"local": 1}', '["local"]', '{"local": null}'])
    def test_volume_alias_map_rejects_non_string_values(self, value, monkeypatch):
        import importlib
        import x2robot_dataset_v2.streaming.backend as backend
        monkeypatch.setenv("JFS_VOLUME_MAP", value)
        with pytest.raises(ValueError, match="JSON object of string aliases"):
            importlib.reload(backend)
        monkeypatch.delenv("JFS_VOLUME_MAP")
        importlib.reload(backend)

    @pytest.mark.parametrize("cache_group", [None, "", "   "])
    def test_cache_group_is_required_before_sdk_import(
        self, monkeypatch, cache_group
    ):
        from x2robot_dataset_v2.streaming.backend import _build_client

        monkeypatch.setenv("JFS_TOKEN", "unit-test-placeholder")
        if cache_group is None:
            monkeypatch.delenv("JFS_CACHE_GROUP", raising=False)
        else:
            monkeypatch.setenv("JFS_CACHE_GROUP", cache_group)

        with pytest.raises(RuntimeError, match="JFS_CACHE_GROUP"):
            _build_client()

    def test_missing_path_reported_via_counts(self):
        """The real SDK does not raise for a missing path, it returns zero
        counts — ensure must report failure from that, drop counts as
        idempotent success (verified service behaviour)."""
        be = JuiceFSBackend(FakeJuiceFSClient(FILES))
        bad = "/store/robot/10000/no_such_ep"
        assert not be.ensure([bad])[bad].ok
        assert "missing/empty" in be.ensure([bad])[bad].detail
        assert be.drop([bad])[bad].ok

    def test_partial_fill_reported(self):
        """A peer timeout leaves some blocks unfilled (residency 0.956
        after re-ensure): warmup returns normally with FailBytes>0, which
        must count as failure so ingest retries."""
        client = FakeJuiceFSClient(FILES)
        client.partial_on.add(f"{EP1}/action.npy")
        be = JuiceFSBackend(client)
        r = be.ensure([EP1])
        assert not r[EP1].ok and "partial fill" in r[EP1].detail
        assert 0.0 < be.resident([EP1])[EP1] < 1.0

    def test_ensure_fans_out_calls(self):
        client = FakeJuiceFSClient(FILES)
        JuiceFSBackend(client).ensure([EP1, EP2])
        assert {c[1] for c in client.calls} == {EP1, EP2}


# ----------------------------------------------------------------------
# Live-cluster verification (manual; deployment credentials required)
# ----------------------------------------------------------------------

@pytest.mark.skipif(os.environ.get("X2_JFS_INTEGRATION") != "1",
                    reason="live JuiceFS integration test; set X2_JFS_INTEGRATION=1")
def test_live_juicefs_roundtrip():
    """ensure -> resident==1.0 -> drop -> resident==0.0 on a small real
    episode.  Connection params come from the environment."""
    be = JuiceFSBackend.from_params(
        os.environ["JFS_VOLUME"],
        dict(token=os.environ["X2_JFS_TOKEN"],
             conf_dir=os.environ.get("JFS_CONF_DIR", "~/.juicefs"),
             console_url=os.environ["JFS_CONSOLE_URL"],
             max_downloads=800, buffer_size="8192M", cache_dir="memory",
             cache_group=os.environ["JFS_CACHE_GROUP"], no_sharing=True),
    )
    ep = os.environ["X2_JFS_TEST_EPISODE"]
    assert be.ensure([ep])[ep].ok
    assert be.resident([ep])[ep] == 1.0
    assert be.drop([ep])[ep].ok
    assert be.resident([ep])[ep] == 0.0


# ----------------------------------------------------------------------
# Regression tests for review fixes
# ----------------------------------------------------------------------

class TestReviewFixes:
    def test_src_root_itself_rejected(self, tmp_path):
        """path == src_root gives rel == '.', which once made ensure copy the
        whole store / drop wipe the whole buffer mirror — must be rejected."""
        be, _ = make_posix(tmp_path)
        root = be._src
        res = be.ensure([root])
        assert not res[root].ok and "strictly inside" in res[root].detail
        res = be.drop([root])
        assert not res[root].ok and "strictly inside" in res[root].detail
        with pytest.raises(ValueError, match="strictly inside"):
            be.open(root)
        assert be.resident([root])[root] == -1.0    # sentinel, not 0.0

    def test_stale_same_size_source_refreshed(self, tmp_path):
        be, m = make_posix(tmp_path)
        be.ensure([m(EP1)])
        src_file = os.path.join(be._src, "robot/10000/ep_a/leftImg.mp4")
        new = b"LEFT-BYTES" * 100                    # same size, different content
        assert len(new) == len(FILES[f"{EP1}/leftImg.mp4"])
        with open(src_file, "wb") as f:
            f.write(new)
        os.utime(src_file, (os.path.getmtime(src_file) + 10,) * 2)
        assert be.resident([m(EP1)])[m(EP1)] < 1.0   # judged stale by mtime
        be.ensure([m(EP1)])
        with be.open(m(f"{EP1}/leftImg.mp4")) as f:
            assert f.read() == new                   # refreshed to the new content

    def test_interrupted_copy_leaves_no_corrupt_dst(self, tmp_path, monkeypatch):
        """The real atomicity test: when the copy fails
        midway, dst must not exist (rather than a half file), no tmp is left
        behind, and the failure is reported."""
        import shutil as _sh
        be, m = make_posix(tmp_path)
        real = _sh.copyfile
        def boom(src, dst, **kw):
            real(src, dst, **kw)      # data already written to tmp
            raise IOError("simulated kill mid-copy")
        monkeypatch.setattr("x2robot_dataset_v2.streaming.backend.shutil.copyfile", boom)
        res = be.ensure([m(EP1)])
        assert not res[m(EP1)].ok
        dst = os.path.join(be._bufpath(m(EP1)), "leftImg.mp4")
        assert not os.path.exists(dst)          # no half-written file exposed to readers
        debris = [f for r, _d, fs in os.walk(be._buf) for f in fs if ".tmp-" in f]
        assert debris == []
        monkeypatch.undo()
        assert be.ensure([m(EP1)])[m(EP1)].ok   # a retry recovers

    def test_concurrent_same_size_rewrite_not_masked(self, tmp_path, monkeypatch):
        """Timestamp race regression: src rewritten at the
        same size during the copy -> dst must be judged stale (dst mtime =
        pre-copy time < src's new mtime)."""
        import shutil as _sh
        be, m = make_posix(tmp_path)
        src_file = os.path.join(be._src, "robot/10000/ep_a/leftImg.mp4")
        real = _sh.copyfile
        def rewrite_during_copy(src, dst, **kw):
            real(src, dst, **kw)
            if src == src_file:       # copied, before the timestamp: src rewritten at the same size
                with open(src_file, "wb") as f:
                    f.write(b"REWRITTEN!" * 100)
                os.utime(src_file, (os.path.getmtime(src_file) + 5,) * 2)
        monkeypatch.setattr("x2robot_dataset_v2.streaming.backend.shutil.copyfile",
                            rewrite_during_copy)
        be.ensure([m(EP1)])
        monkeypatch.undo()
        assert be.resident([m(EP1)])[m(EP1)] < 1.0   # old content recognised as stale
        be.ensure([m(EP1)])
        with be.open(m(f"{EP1}/leftImg.mp4")) as f:
            assert f.read() == b"REWRITTEN!" * 100

    def test_resident_failure_sentinel_not_zero(self):
        client = FakeJuiceFSClient(FILES)
        be = JuiceFSBackend(client)
        be.ensure([EP1])
        client.fail_on.add(EP1)                      # check channel broken
        assert be.resident([EP1])[EP1] == -1.0       # must not pose as "not cached"
        client.fail_on.discard(EP1)
        assert be.resident([EP1])[EP1] == 1.0        # channel back; the data was there all along

    def test_resident_batch_actually_parallel(self):
        client = FakeJuiceFSClient(FILES)
        client.check_delay = 0.01                    # force overlap
        be = JuiceFSBackend(client, concurrency=8)
        out = be.resident([EP1, EP2] * 8)
        assert out[EP1] == 0.0 and out[EP2] == 0.0
        assert len(client.check_threads) > 1         # really ran multi-threaded

    def test_close_idempotent_and_guarded(self, tmp_path):  # suggestion
        be, m = make_posix(tmp_path)
        be.ensure([m(EP1)])
        be.close()
        be.close()
        with pytest.raises(RuntimeError, match="after close"):
            be.ensure([m(EP1)])

    def test_pool_rebuilt_on_pid_change(self, tmp_path):  # fork safety
        be, m = make_posix(tmp_path)
        be.ensure([m(EP1)])
        old = be._pool
        be._pool_pid = -999                          # simulate a forked child
        assert be.ensure([m(EP2)])[m(EP2)].ok        # no hang
        assert be._pool is not old                   # pool rebuilt


class TestReviewRound2:
    def test_mode_bits_preserved(self, tmp_path):  # mode bits
        """mkstemp temp files are 0600; without restoring the mode a sampling
        process under another uid gets EACCES reading the buffer, and a
        same-user unit test cannot see it — verified explicitly."""
        be, m = make_posix(tmp_path)
        src_file = os.path.join(be._src, "robot/10000/ep_a/leftImg.mp4")
        os.chmod(src_file, 0o640)
        be.ensure([m(EP1)])
        dst = os.path.join(be._bufpath(m(EP1)), "leftImg.mp4")
        assert oct(os.stat(dst).st_mode & 0o777) == oct(0o640)

    def test_empty_episode_dir_fails_on_both(self, tmp_path):  # contract
        """Contract: an episode without files = ensure failure (both
        backends), otherwise it turns RESIDENT and never yields a sample."""
        be, m = make_posix(tmp_path)
        empty = os.path.join(be._src, "robot/10000/ep_empty")
        os.makedirs(empty)
        res = be.ensure([empty])
        assert not res[empty].ok and "empty" in res[empty].detail
        assert not os.path.exists(be._bufpath(empty))   # zero residue on failure
        jbe = JuiceFSBackend(FakeJuiceFSClient(FILES))
        bad = "/store/robot/10000/ep_empty"
        r = jbe.ensure([bad])
        assert not r[bad].ok and "missing/empty" in r[bad].detail


class TestStatBytesAndZeroByte:
    def test_stat_bytes_contract(self, backend_and_map):
        be, m = backend_and_map
        expect = sum(len(v) for k, v in FILES.items() if k.startswith(EP1))
        assert be.stat_bytes([m(EP1)])[m(EP1)] == expect
        bad = m("/store/robot/10000/no_such_ep")
        # missing is a definitive answer -> both backends return 0
        # (permanent), no longer mapped to a -1 transient that burns
        # max_retries rounds
        assert be.stat_bytes([bad])[bad] == 0

    def test_zero_byte_episode_rejected(self, tmp_path):  # backlog fix
        """All-zero-byte files once passed ensure while resident stayed 0.0
        forever -> endless re-ensure.  Judged by bytes, ensure fails outright."""
        be, m = make_posix(tmp_path)
        zep = os.path.join(be._src, "robot/10000/ep_zero")
        os.makedirs(zep)
        open(os.path.join(zep, "leftImg.mp4"), "wb").close()   # 0 bytes
        res = be.ensure([zep])
        assert not res[zep].ok and "zero-byte" in res[zep].detail
        # jfs, same rule: Count>0 but Bytes=0 -> failure
        client = FakeJuiceFSClient({"/store/x/ep_z/a.mp4": b""})
        jbe = JuiceFSBackend(client)
        r = jbe.ensure(["/store/x/ep_z"])
        assert not r["/store/x/ep_z"].ok
