"""Maps between sampled values and the unit cube.

Optimizers such as CMA-ES, pymoo or Bayesian optimizers usually work on a box
``[0, 1]^d``. :func:`to_unit` and :func:`from_unit` map a bank's sampled-value
arrays (see :mod:`jscip.bank` for the layout) to and from that box:

* ``scale="linear"``: ``u = (x - low) / (high - low)``
* ``scale="log"``:    ``u = (log10 x - log10 low) / (log10 high - log10 low)``

``low`` and ``high`` are the bank's :attr:`~jscip.ParameterBank.lower_bounds`
and :attr:`~jscip.ParameterBank.upper_bounds`, so every sampled dimension
needs finite bounds. The map is a box map, not the prior's CDF; use
:meth:`~jscip.ParameterBank.design` to map points through the prior.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from .parameters import IndependentVectorParameter

if TYPE_CHECKING:
    from .bank import ParameterBank


def dim_info(
    bank: ParameterBank,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per sampled dimension: lower bound, upper bound, log mask, integer mask."""
    low, high = bank.lower_bounds, bank.upper_bounds
    log_mask: list[bool] = []
    int_mask: list[bool] = []
    for _, p in bank._sampled_params():
        k = p.size if isinstance(p, IndependentVectorParameter) else 1
        log_mask.extend([p.scale == "log"] * k)
        int_mask.extend([p.param_type in ("int", "bool")] * k)
    return low, high, np.array(log_mask, dtype=bool), np.array(int_mask, dtype=bool)


def _finite_box(
    bank: ParameterBank,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    low, high, log_mask, int_mask = dim_info(bank)
    # A log dimension also needs a positive lower bound (log10(0) = -inf).
    bad = ~(np.isfinite(low) & np.isfinite(high)) | (log_mask & ~(low > 0))
    if bad.any():
        names = [n for n, b in zip(bank.dim_names, bad, strict=True) if b]
        raise ValueError(
            f"to_unit/from_unit need finite bounds (positive for scale='log'); "
            f"give a range to {names}."
        )
    t_low = np.where(log_mask, np.log10(np.where(log_mask, low, 1.0)), low)
    t_high = np.where(log_mask, np.log10(np.where(log_mask, high, 1.0)), high)
    return t_low, t_high, log_mask, int_mask


def to_unit(bank: ParameterBank, x: Any) -> np.ndarray:
    """Map sampled values (shape ``(dim,)`` or ``(n, dim)``) to [0, 1]."""
    arr = bank.to_array(x)
    t_low, t_high, log_mask, _ = _finite_box(bank)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(log_mask, np.log10(np.where(log_mask, arr, 1.0)), arr)
        width = t_high - t_low
        u = np.where(width > 0, (t - t_low) / np.where(width > 0, width, 1.0), 0.5)
    return np.asarray(u, dtype=float)


def from_unit(bank: ParameterBank, u: Any) -> np.ndarray:
    """Map points in [0, 1] (shape ``(dim,)`` or ``(n, dim)``) to values.

    Int and bool dimensions are rounded to the nearest whole number.
    """
    u = np.asarray(u, dtype=float)
    if u.ndim not in (1, 2) or u.shape[-1] != bank.dim:
        raise ValueError(f"Array has shape {u.shape}; expected width {bank.dim}.")
    t_low, t_high, log_mask, int_mask = _finite_box(bank)
    t = t_low + u * (t_high - t_low)
    x = np.where(log_mask, 10.0 ** np.where(log_mask, t, 0.0), t)
    # Clip to the box: 10 ** log10(high) can miss high by a rounding step, and
    # u outside [0, 1] would extrapolate past the bounds.
    low, high, _, _ = dim_info(bank)
    x = np.clip(x, low, high)
    x = np.where(int_mask, np.round(x), x)
    return np.asarray(x, dtype=float)
