"""x2robot_utils — pure-python utilities shared by wall-x and x2robot_dataset.

Public surface:
- :mod:`x2robot_utils.geometry`     — rotation / pose math (numpy + numba)
- :mod:`x2robot_utils.grounding`    — point / bbox coordinate remap (regex)
- :mod:`x2robot_utils.text_templates` — multimodal text / processor helpers
- :mod:`x2robot_utils.constants`    — camera / robot / dataset / action-key /
  action-stats maps (split into submodules)

Constants are organized in submodules under :mod:`x2robot_utils.constants`:

- ``camera``       — view name, file basename, RoPE physical id, slot keys
- ``robot``        — embodiment name, capture fps, X2 type code, name aliases
- ``dataset``      — action / multimodal dataset catalogues + name normalizer
- ``action_keys``  — model-side → raw-side field name mapping + dof defaults
- ``action_stats`` — per-dof normalization stats (min / max / quantiles)

Importing ``from x2robot_utils.constants import <name>`` always works
regardless of which submodule houses ``<name>`` — the constants package
``__init__`` re-exports every public name.

Dependencies are deliberately light (numpy, numba, torch, transformers)
so both consumer repos can pin to it without dragging in heavy training
or dataset frameworks.
"""

__version__ = "0.2.0"

__all__ = ["__version__"]
