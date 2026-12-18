"""Record runs and keep their results: :class:`RunRecord` and :class:`Study`.

A :class:`RunRecord` says what produced a run: seed, code version, package
versions, host and the bank. A :class:`Study` is a folder that keeps every
evaluated parameter set with its outputs, so a long fit can resume after a
crash and be loaded back as one ``DataFrame``. ``Study`` needs the ``store``
extra (pyarrow).
"""

from .record import RunRecord
from .study import Study

__all__ = ["RunRecord", "Study"]
