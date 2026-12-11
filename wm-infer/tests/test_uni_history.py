import numpy as np
import pytest
import torch

from wm_infer.cli import read_arrays
from wm_infer.models.uni.data import history_arrays, load_history


@pytest.mark.parametrize("sampling", ["sparse", "anchor_recent"])
def test_h5_history_mapping_matches_npz(tmp_path, sampling):
    settings = {"num_history_frames": 5, "history_sampling": sampling}
    path = tmp_path / "history.npz"
    np.savez(
        path,
        history_frames=np.arange(15, dtype=np.uint8).reshape(5, 1, 1, 3),
        history_valid=np.ones(5, dtype=bool),
        history_temporal_ids=np.arange(0, 40, 8),
        history_episode_positions=np.arange(0, 160, 32),
        history_current_episode_position=160,
    )
    history = read_arrays(path)
    expected = load_history(path, settings, (1, 1))
    torch.testing.assert_close(history_arrays(history, settings, (1, 1)), expected, rtol=0, atol=0)

    for value, error in (([160], "scalar current position"), (160.5, "finite integers")):
        with pytest.raises(ValueError, match=error):
            history_arrays(dict(history, history_current_episode_position=value), settings, (1, 1))
