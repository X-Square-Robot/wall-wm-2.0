"""Regression for single-node public training launcher rendezvous."""
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_single_node_launcher_uses_loopback_static_rendezvous(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text("debug: {}\n")
    env = os.environ.copy()
    env.update({
        "DRY_RUN": "1",
        "PYTHON": sys.executable,
        "NPROC_PER_NODE": "8",
        "NNODES": "1",
        "WALLX_EXPECT_WORLD_SIZE": "8",
        # The parent environment may carry a non-resolvable rendezvous host.
        "MASTER_ADDR": "unresolvable.example.invalid",
        "MASTER_PORT": "29999",
    })
    result = subprocess.run(
        ["bash", str(ROOT / "scripts" / "train.sh"), str(config)],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    command = result.stdout
    assert "--standalone" not in command
    assert "--rdzv_backend=static" in command
    assert "--master_addr=127.0.0.1" in command
    assert "--master_port=29999" in command
    assert "--nnodes=1" in command
    assert "--node_rank=0" in command


def test_all_single_node_launchers_use_loopback_static_rendezvous():
    for relative in ("scripts/train.sh", "scripts/vga/train_prepared_mot.sh"):
        text = (ROOT / relative).read_text()
        assert "--standalone" not in text, relative
        assert "--master_addr=127.0.0.1" in text, relative
        assert "--rdzv_backend=static" in text, relative
