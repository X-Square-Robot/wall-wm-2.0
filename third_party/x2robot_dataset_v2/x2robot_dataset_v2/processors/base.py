"""Processor -- unified base class for all processors in the pipeline.

Every processor (Text, Vision, Action, Epilogue, Grounding, Metadata …)
inherits from this base.  It provides:

- **output_keys**: the *exact* set of keys this processor will produce,
  determined at ``__init__`` time based on configuration.
- **REQUIRED_INPUT_KEYS**: the set of keys that must be available from
  upstream processors for this processor to function.
- **validate_inputs(available_keys)**: check that all required inputs are
  present; raises ``ValueError`` on mismatch.
- **__call__(data)**: unified pipeline interface -- takes the flowing data
  dict, adds/modifies keys, returns the updated dict.

The ``X2RobotDataset.from_config`` factory uses these declarations to
chain-validate the entire pipeline at init time -- long before the first
sample is loaded.

Pipeline usage::

    data = load_raw_data(...)
    for proc in pipeline:
        data = proc(data)
"""

from __future__ import annotations

from abc import ABC
from typing import Any, Dict, FrozenSet


class Processor(ABC):
    """Unified base class for all pipeline processors.

    Subclasses must:
    1. Set ``REQUIRED_INPUT_KEYS`` (class-level or in ``__init__``).
    2. Set ``self._output_keys`` in ``__init__`` based on actual config.
    3. Implement ``__call__(data)`` for the pipeline interface.
    """

    #: Keys that must be present in the input for this processor to work.
    #: Subclasses may override at class level or set in ``__init__``.
    REQUIRED_INPUT_KEYS: FrozenSet[str] = frozenset()

    def __init__(self) -> None:
        self._output_keys: FrozenSet[str] = frozenset()

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Pipeline interface: process the flowing data dict.

        Subclasses override this to extract what they need from *data*,
        run their processing logic, and write results back into *data*.

        Parameters
        ----------
        data :
            Flowing data dict containing both context keys (``_episode``,
            ``_is_train``, etc.) and accumulated results from upstream
            processors.

        Returns
        -------
        dict
            The same *data* dict, updated in-place with new keys.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement __call__. "
            "Override __call__(self, data) for pipeline usage."
        )

    @property
    def output_keys(self) -> FrozenSet[str]:
        """The exact set of keys this processor will produce."""
        return self._output_keys

    def validate_inputs(self, available_keys: FrozenSet[str]) -> None:
        """Assert that all required input keys are available.

        Parameters
        ----------
        available_keys :
            Keys produced by upstream processors + dataset base keys.

        Raises
        ------
        ValueError
            If any key from ``REQUIRED_INPUT_KEYS`` is missing.
        """
        missing = self.REQUIRED_INPUT_KEYS - available_keys
        if missing:
            raise ValueError(
                f"{self.__class__.__name__} requires keys {sorted(missing)}, "
                f"but upstream only provides {sorted(available_keys)}"
            )
