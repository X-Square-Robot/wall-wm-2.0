import hashlib
import sqlite3
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from x2robot_dataset_v2.common.admission_snapshot import connection, in_scope
from x2robot_dataset_v2.common.admission_snapshot import admitted


def test_scope_alias_and_missing_topics(tmp_path):
    p=tmp_path/'admission.sqlite'
    db=sqlite3.connect(p)
    db.executescript('CREATE TABLE topics(path TEXT PRIMARY KEY,status TEXT);'
                     'CREATE TABLE episodes(topic TEXT,name TEXT);')
    db.execute('INSERT INTO topics VALUES (?,?)', ('${DATA_ROOT}/robot/topic','reviewed'))
    db.execute('INSERT INTO episodes VALUES (?,?)', ('${DATA_ROOT}/robot/topic','good'))
    db.commit(); db.close()
    sha=hashlib.sha256(p.read_bytes()).hexdigest()
    assert admitted(str(p),sha,'/data','/data/robot/topic/good',True)
    assert not admitted(str(p),sha,'/data','/data/robot/topic/bad',True)
    assert not admitted(str(p),sha,'/data','/data/robot/topic/bad',False)
    assert not admitted(str(p),sha,'/data','/data/robot/new/good',True)
    assert admitted(str(p),sha,'/data','/data/opendata/topic/good',False)


def test_main_thread_preflight_then_parallel_probes(tmp_path):
    p = tmp_path / 'parallel.sqlite'
    with sqlite3.connect(p) as db:
        db.executescript('CREATE TABLE topics(path TEXT PRIMARY KEY,status TEXT);'
                         'CREATE TABLE episodes(topic TEXT,name TEXT);')
        db.execute('INSERT INTO topics VALUES (?,?)',
                   ('${DATA_ROOT}/robot/topic', 'reviewed'))
        db.executemany('INSERT INTO episodes VALUES (?,?)',
                       [('${DATA_ROOT}/robot/topic', f'good{i}') for i in range(8)])
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    main = connection(str(p), sha, os.getpid())
    barrier = threading.Barrier(8)

    def probe(i):
        barrier.wait(timeout=10)
        own = connection(str(p), sha, os.getpid())
        assert own is not main
        assert connection(str(p), sha, os.getpid()) is own
        ep = f'/data/robot/topic/good{i}'
        assert in_scope(str(p), sha, '/data', ep, os.getpid())
        assert admitted(str(p), sha, '/data', ep, True)
        assert not admitted(str(p), sha, '/data', f'/data/robot/topic/bad{i}', False)
        return id(own)

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert len(set(pool.map(probe, range(8)))) == 8
    assert main.execute('SELECT count(*) FROM episodes').fetchone() == (8,)
