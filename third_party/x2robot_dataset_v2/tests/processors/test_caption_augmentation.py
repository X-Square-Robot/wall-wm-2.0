"""F2: list-valued caption augmentation in resolve_distribute_caption.

A segment's caption value can be a list of paraphrases (text augmentation,
e.g. ``action_caption_list``). resolve_distribute_caption draws one uniformly
at random using the per-sample epoch-mixed rng, so the pick re-rolls per
epoch and is reproducible within an (epoch, sample). str/dict paths are
unchanged.
"""
import random

from x2robot_dataset_v2.common.caption_utils import resolve_distribute_caption


def test_list_uniform_deterministic_per_rng():
    lst = ["rephrase A", "rephrase B", "rephrase C"]
    a = resolve_distribute_caption(lst, rng=random.Random(42))
    b = resolve_distribute_caption(lst, rng=random.Random(42))
    assert a == b and a in lst


def test_list_covers_all_paraphrases():
    lst = ["A", "B", "C"]
    picks = {resolve_distribute_caption(lst, rng=random.Random(i)) for i in range(50)}
    assert picks == set(lst)


def test_list_filters_empty_and_na():
    got = {resolve_distribute_caption(["N/A", "", "only", "n/a"], rng=random.Random(i))
           for i in range(20)}
    assert got == {"only"}


def test_list_all_invalid_returns_empty():
    assert resolve_distribute_caption(["", "N/A"], rng=random.Random(1)) == ""
    assert resolve_distribute_caption([], rng=random.Random(1)) == ""


def test_str_and_dict_paths_unchanged():
    # str
    assert resolve_distribute_caption("plain caption") == "plain caption"
    assert resolve_distribute_caption("N/A") == ""
    assert resolve_distribute_caption(None) == ""
    # dict: fixed-priority fallback (plm_caption first)
    d = {"plm_caption": "A", "plm_action": "B", "gpt_action_brief": "N/A"}
    assert resolve_distribute_caption(d) == "A"
    # dict: weighted field pick still works
    picked = resolve_distribute_caption(
        d, {"plm_caption": 0.5, "plm_action": 0.5}, rng=random.Random(7)
    )
    assert picked in {"A", "B"}
