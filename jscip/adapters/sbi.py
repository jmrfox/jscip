"""Use a :class:`~jscip.ParameterBank` with the ``sbi`` package.

`sbi <https://sbi.readthedocs.io>`_ does simulation-based inference with neural
networks in PyTorch. It needs a prior (a ``torch.distributions.Distribution``)
and a simulator that maps a tensor of parameters to a tensor of outputs:

* :func:`to_sbi_prior` turns the bank's priors, ranges and constraints into
  that distribution.
* :func:`make_simulator` lets a simulator that takes a ``ParameterSet`` or a
  ``DataFrame``, derived parameters included, be called with a tensor.
* :func:`samples_to_dataframe` turns posterior samples back into full
  parameter sets.

All three take ``space``, and all three need the same one:

* ``"raw"``: ``theta`` holds the sampled values themselves.
* ``"unit"``: ``theta`` holds :meth:`~jscip.ParameterBank.to_unit` coordinates
  in ``[0, 1]``, which are logarithmic for ``scale="log"`` parameters. Prefer it
  when parameters span decades or differ by many orders of magnitude.

Columns of ``theta`` follow :attr:`~jscip.ParameterBank.dim_names`.

Importing this module needs PyTorch: ``pip install jscip[sbi]``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

try:
    import torch
    from torch.distributions import Distribution, biject_to, constraints, transforms
except ImportError as e:
    raise ImportError(
        "jscip.adapters.sbi needs PyTorch and sbi. Install them with "
        "`pip install jscip[sbi]`."
    ) from e

if TYPE_CHECKING:
    import pandas as pd

    from ..bank import ParameterBank

__all__ = ["BankPrior", "make_simulator", "samples_to_dataframe", "to_sbi_prior"]

Space = Literal["raw", "unit"]


def _bounds(bank: ParameterBank, space: Space) -> tuple[np.ndarray, np.ndarray]:
    """Float64 bounds of ``theta`` in ``space``; also validates the arguments."""
    if space not in ("raw", "unit"):
        raise ValueError(f"space must be 'raw' or 'unit', got {space!r}.")
    if bank.dim == 0:
        raise ValueError("The bank has no sampled parameters.")
    if space == "raw":
        return bank.lower_bounds, bank.upper_bounds
    # Raises, naming the parameters, if a dimension has no finite range.
    bank.from_unit(np.zeros(bank.dim))
    return np.zeros(bank.dim), np.ones(bank.dim)


def _to_rows(theta: Any, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """``theta`` as a float64 array of shape ``(n, dim)``.

    A value equal to a bound rounded to float32 becomes the bound, so a bound
    that was rounded outwards still counts as inside.
    """
    x: np.ndarray = torch.as_tensor(theta).detach().cpu().double().numpy()
    if x.ndim == 0 or x.shape[-1] != low.size:
        raise ValueError(f"theta has shape {x.shape}; expected width {low.size}.")
    x = x.reshape(x.size // low.size, low.size)
    for bound in (low, high):
        x = np.where(x == bound.astype(np.float32), bound, x)
    return x


class _BankSupport(constraints.Constraint):
    """Where a :class:`BankPrior` has a nonzero density.

    ``sbi`` drops posterior samples that fail :meth:`check`, so it covers the
    bank's constraints as well as the bounds. MCMC works in an unbounded space
    that ``biject_to`` builds from the bounds alone; there the prior's
    ``log_prob`` enforces the constraints.
    """

    event_dim = 1
    is_discrete = False

    def __init__(self, prior: BankPrior) -> None:
        self._prior = prior
        super().__init__()
        if not any(np.isfinite(b).any() for b in (prior._low, prior._high)):
            # sbi looks here to see that the space needs no bijection.
            self.base_constraint = constraints.real

    def check(self, value: Any) -> Any:
        return torch.isfinite(self._prior.log_prob(value))

    def bijection(self) -> Any:
        """Map from unconstrained space to the box, one dimension at a time."""
        prior = self._prior
        parts = []
        for low, high in zip(prior._low_t, prior._high_t, strict=True):
            has_low, has_high = bool(low.isfinite()), bool(high.isfinite())
            c: Any
            if has_low and has_high:
                c = constraints.interval(low, high)
            elif has_low:
                c = constraints.greater_than(low)
            elif has_high:
                c = constraints.less_than(high)
            else:
                c = constraints.real
            parts.append(biject_to(c))
        cat = transforms.CatTransform(parts, dim=-1, lengths=[1] * len(parts))
        return transforms.IndependentTransform(cat, 1)


biject_to.register(_BankSupport, _BankSupport.bijection)


class BankPrior(Distribution):
    """A bank's prior as a ``torch`` distribution; see :func:`to_sbi_prior`."""

    arg_constraints: dict[str, Any] = {}

    def __init__(
        self,
        bank: ParameterBank,
        *,
        space: Space = "raw",
        dtype: Any = torch.float32,
        device: Any = "cpu",
    ) -> None:
        if not dtype.is_floating_point:
            raise ValueError(f"dtype must be a floating-point type, got {dtype}.")
        self._low, self._high = _bounds(bank, space)
        self.bank = bank.copy()
        self.bank.array_mode = True
        self.space = space
        self.dtype = dtype
        self._ints = self.bank.integer_mask
        self._log_jacobian = self._unit_jacobian() if space == "unit" else None
        self._set_bounds(device)
        super().__init__(
            batch_shape=torch.Size(),
            event_shape=torch.Size([bank.dim]),
            validate_args=False,
        )

    def _set_bounds(self, device: Any) -> None:
        """Bounds in ``dtype``, rounded inwards so that they are in range."""
        self.device = torch.device(device)
        out = []
        for bound, towards in ((self._low, np.inf), (self._high, -np.inf)):
            exact = torch.as_tensor(bound, dtype=torch.float64)
            t = exact.to(self.dtype)
            past = t < exact if towards > 0 else t > exact
            t = torch.where(past, torch.nextafter(t, torch.full_like(t, towards)), t)
            out.append(t.to(self.device))
        self._low_t, self._high_t = out

    def _unit_jacobian(self) -> tuple[np.ndarray, np.ndarray]:
        """``(a, b)`` with ``log |dx/du| = a + b * u`` per dimension.

        Linear: ``x = low + u * width``. Log: ``x = low * exp(u * width)`` with
        ``width = log(high / low)``, so ``log |dx/du|`` is ``log x + log width``.
        """
        low, high = self.bank.lower_bounds, self.bank.upper_bounds
        log = self.bank.log_scale_mask
        log_low = np.log(np.where(log, low, 1.0))
        log_high = np.log(np.where(log, high, 1.0))
        slope = log_high - log_low
        width = np.where(log, slope, high - low)
        # A range of one value has no width: leave that dimension out.
        return log_low + np.log(np.where(width > 0, width, 1.0)), slope

    def _draw(self, n: int, rng: np.random.Generator) -> Any:
        x = self.bank.sample(n, rng=rng)
        if self.space == "unit":
            x = self.bank.to_unit(x)
        theta = torch.as_tensor(x, dtype=self.dtype, device=self.device)
        return torch.minimum(torch.maximum(theta, self._low_t), self._high_t)

    def sample(self, sample_shape: Any = torch.Size()) -> Any:  # noqa: B008
        """Draw from the prior, subject to the bank's constraints.

        Draws follow ``torch.manual_seed``.

        Args:
            sample_shape: Shape of the batch; the result has shape
                ``sample_shape + (dim,)``.

        Raises:
            jscip.ConstraintSamplingError: If the constraints reject too many
                draws.
        """
        shape = torch.Size(sample_shape)
        rng = np.random.default_rng(int(torch.randint(2**63 - 1, ())))
        theta = self._draw(shape.numel(), rng)
        # Rounding to dtype can push a draw across a constraint: replace those.
        for _ in range(self.bank.max_attempts):
            bad = torch.isneginf(self.log_prob(theta))
            if not bad.any():
                return theta.reshape(shape + self.event_shape)
            theta[bad] = self._draw(int(bad.sum()), rng)
        raise RuntimeError(
            f"Prior samples leave the bank's ranges or constraints once rounded "
            f"to {self.dtype}. Use space='unit', or loosen them."
        )

    def log_prob(self, value: Any) -> Any:
        """Log prior density of ``value``, with respect to ``theta``.

        It is ``-inf`` outside the bounds and where a constraint fails. The
        constrained density is not renormalized.

        Args:
            value: Tensor of shape ``(..., dim)``.

        Returns:
            Tensor of shape ``(...)``.
        """
        value = torch.as_tensor(value)
        theta = _to_rows(value, self._low, self._high)
        lp = np.full(len(theta), -np.inf)
        inside = np.all((theta >= self._low) & (theta <= self._high), axis=1)
        if inside.any():
            theta = theta[inside]
            x = self.bank.from_unit(theta) if self.space == "unit" else theta
            x = np.where(self._ints, np.round(x), x)
            lp[inside] = self.bank.log_prob(x)
            if self._log_jacobian is not None:
                offset, slope = self._log_jacobian
                lp[inside] += np.sum(offset + slope * theta, axis=1)
        out = torch.as_tensor(lp, dtype=self.dtype, device=value.device)
        return out.reshape(value.shape[:-1])

    @property
    def support(self) -> Any:
        """The bounds and constraints, as a ``torch`` constraint."""
        return _BankSupport(self)

    def to(self, device: Any) -> BankPrior:
        """Put samples on ``device``. The bank itself always runs on the CPU."""
        self._set_bounds(device)
        return self


def to_sbi_prior(
    bank: ParameterBank,
    *,
    space: Space = "raw",
    dtype: Any = torch.float32,
    device: Any = "cpu",
) -> BankPrior:
    """The bank's prior as a ``torch`` distribution that ``sbi`` accepts.

    Samples and densities follow each parameter's distribution, truncated to its
    range. With constraints, ``sample`` rejects infeasible draws, and
    ``log_prob`` and ``support`` treat infeasible points as outside the prior.
    The constrained density is **not** renormalized: it is too low by a constant,
    the log of the feasible fraction. That does not affect posterior samples, but
    it does affect an absolute evidence or a comparison between banks.

    Densities are computed in float64. Samples are then rounded to ``dtype``
    without leaving the bank's range.

    Int and bool parameters are sampled as whole numbers. ``sbi`` treats every
    parameter as continuous, so other values are rounded to the nearest whole
    number instead of getting a density of zero.

    The prior keeps a copy of the bank: later changes to ``bank`` do not reach
    it.

    Args:
        bank: The parameters. At least one must be sampled.
        space: ``"raw"`` for the parameters' own values, or ``"unit"`` for
            :meth:`~jscip.ParameterBank.to_unit` coordinates, whose ``log_prob``
            includes the Jacobian of the map. ``"unit"`` needs a finite range on
            every sampled parameter.
        dtype: Floating-point type of samples and densities. ``sbi`` works in
            float32 and casts anything else to it.
        device: Where samples are put.

    Example:
        ```python
        prior = to_sbi_prior(bank, space="unit")
        simulator = make_simulator(bank, run_neuron, space="unit")
        theta = prior.sample((1000,))
        x = simulator(theta)
        posterior = NPE(prior).append_simulations(theta, x)...
        ```
    """
    return BankPrior(bank, space=space, dtype=dtype, device=device)


def _raw_values(bank: ParameterBank, theta: Any, space: Space) -> np.ndarray:
    """``theta`` as the bank's sampled values, shape ``(n, dim)``."""
    low, high = _bounds(bank, space)
    rows = _to_rows(theta, low, high)
    bad = ~np.all((rows >= low) & (rows <= high), axis=0)
    if bad.any():
        names = [n for n, b in zip(bank.dim_names, bad, strict=True) if b]
        raise ValueError(
            f"theta is outside the bounds of {names} for space={space!r}. Use the "
            "same space for the prior, the simulator and the samples."
        )
    return bank.from_unit(rows) if space == "unit" else rows


def make_simulator(
    bank: ParameterBank,
    fn: Callable[[Any], Any],
    *,
    space: Space = "raw",
    batched: bool = False,
) -> Callable[[Any], Any]:
    """Wrap a jscip-style simulator so that it takes a tensor of parameters.

    ``fn`` gets full parameter sets: sampled values, fixed values, and derived
    parameters computed from them. Like the prior, the simulator keeps a copy of
    the bank.

    Args:
        bank: The parameters, as passed to :func:`to_sbi_prior`.
        fn: With ``batched=False``, called once per parameter set with a
            ``ParameterSet``; returns a number or an array of one fixed shape.
            With ``batched=True``, called once with a ``DataFrame`` of n sets;
            returns n numbers or an array whose first axis has length n.
        space: The space of ``theta``; must match the prior's.
        batched: Whether ``fn`` takes a ``DataFrame``.

    Returns:
        A function from ``theta``, of shape ``(n, dim)``, to a float32 tensor of
        shape ``(n, ...)``, with at least two axes. For a single ``theta`` of
        shape ``(dim,)``, the result has no batch axis. It raises ``ValueError``
        for a ``theta`` outside the bank's bounds. NaN outputs pass through, for
        ``sbi`` to exclude.
    """
    _bounds(bank, space)  # fail now rather than in a worker
    bank = bank.copy()

    def simulator(theta: Any) -> Any:
        theta = torch.as_tensor(theta)
        values = _raw_values(bank, theta, space)
        if batched:
            x = np.asarray(fn(bank.array_to_dataframe(values)), dtype=np.float32)
            n_out = len(x) if x.ndim else 1
            if n_out != len(values):
                raise ValueError(
                    f"The simulator returned {n_out} outputs for {len(values)} "
                    "parameter sets."
                )
        else:
            x = np.stack(
                [
                    np.asarray(fn(bank.array_to_instance(v)), dtype=np.float32)
                    for v in values
                ]
            )
        out = torch.as_tensor(x, device=theta.device)
        out = out.reshape(len(values), -1) if out.ndim < 2 else out
        return out[0] if theta.ndim == 1 else out

    return simulator


def samples_to_dataframe(
    bank: ParameterBank, theta: Any, *, space: Space = "raw"
) -> pd.DataFrame:
    """Turn posterior samples into a ``DataFrame`` of full parameter sets.

    Fixed and derived parameters are filled in, and int and bool parameters are
    rounded to whole numbers.

    Args:
        bank: The parameters, as passed to :func:`to_sbi_prior`.
        theta: Samples of shape ``(n, dim)`` or ``(dim,)``.
        space: The space of ``theta``; must match the prior's.

    Raises:
        ValueError: If a sample is outside the bank's bounds.
    """
    return bank.array_to_dataframe(_raw_values(bank, theta, space))
