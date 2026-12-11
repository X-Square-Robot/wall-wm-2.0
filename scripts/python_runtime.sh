#!/usr/bin/env bash
# Match the interpreter's C++ runtime before torch and SQLite are imported.
runtime_python="$(command -v "${PYTHON:?PYTHON must be set}")"
runtime_prefix="$(cd "$(dirname "${runtime_python}")/.." && pwd)"
runtime_cxx="${runtime_prefix}/lib/libstdc++.so.6"
if [[ -f "${runtime_cxx}" ]]; then
    export LD_PRELOAD="${runtime_cxx}${LD_PRELOAD:+:${LD_PRELOAD}}"
fi
"${PYTHON}" - <<'PY'
import torch
import sqlite3
with sqlite3.connect(':memory:') as db:
    assert db.execute('select 1').fetchone() == (1,)
PY
unset runtime_python runtime_prefix runtime_cxx
