"""Backward-compatibility shim.

``ReportFilter`` was renamed to :class:`RejectFilter` because *Reject*
describes the actual behavior (reject entire episodes) more accurately.
This module re-exports the deprecated subclass alias defined in
:mod:`x2robot_dataset_v2.filters.__init__` so legacy imports still work::

    from x2robot_dataset_v2.filters.report_filter import ReportFilter

The alias emits a one-shot ``FutureWarning`` on construction. Set
``X2_SUPPRESS_RENAME_WARNINGS=1`` to silence.
"""

# Re-export the subclass from the package __init__ (NOT the bare
# RejectFilter from reject_filter.py) so that the deprecation warning
# fires when users construct ``ReportFilter()`` via this legacy path.
from . import ReportFilter  # noqa: F401

__all__ = ["ReportFilter"]
