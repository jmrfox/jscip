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

Importing this module needs PyTorch and the ``sbi`` extra.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from .._install import install_hint

try:
    import torch
    from torch.distributions import Distribution, biject_to, constraints, transforms
except ImportError as e:
    raise ImportError(
        "jscip.adapters.sbi needs PyTorch and sbi. Install them with: "
        + install_hint("sbi")
    ) from e

from ..parameters import IndependentScalarParameter, IndependentVectorParameter

if TYPE_CHECKING:
    import pandas as pd

    from ..bank import ParameterBank

__all__ = ["BankPrior", "make_simulator", "samples_to_dataframe", "to_sbi_prior"]

Space = Literal["raw", "unit"]


class _ThetaMap:
    """Converts between ``theta`` and a bank's sampled values, in one space.

    ``x = t`` or, for log-scale dimensions in unit space, ``x = exp(t)``, where
    ``t = t_low + theta * width``. In raw space ``t`` is ``theta``.

    Samplers move through continuous values, so each whole number k of an int or
    bool dimension owns the cell from k - 0.5 to k + 0.5. The bounds therefore
    reach half a step past the range, which keeps the end values as likely as
    their prior says.
    """

    def __init__(self, bank: ParameterBank, space: Space) -> None:
        if space not in ("raw", "unit"):
            raise ValueError(f"space must be 'raw' or 'unit', got {space!r}.")
        if bank.dim == 0:
            raise ValueError("The bank has no sampled parameters.")
        self.bank = bank.copy()
        self.bank.array_mode = True
        self.space = space
        self.ints = bank.integer_mask
        self.x_low, self.x_high = bank.lower_bounds, bank.upper_bounds
        half = np.where(self.ints, 0.5, 0.0)
        low, high = self.x_low - half, self.x_high + half
        if space == "raw":
            self.low, self.high = low, high
            self.log = np.zeros(bank.dim, dtype=bool)
            self.t_low, self.width = np.zeros(bank.dim), np.ones(bank.dim)
            return
        # Raises, naming the parameters, if a dimension has no finite range.
        bank.from_unit(np.zeros(bank.dim))
        self.low, self.high = np.zeros(bank.dim), np.ones(bank.dim)
        self.log = bank.log_scale_mask
        self.t_low = np.where(self.log, np.log(np.where(self.log, low, 1.0)), low)
        t_high = np.where(self.log, np.log(np.where(self.log, high, 1.0)), high)
        self.width = t_high - self.t_low

    def rows(self, theta: Any) -> np.ndarray:
        """``theta`` as a float64 array of shape ``(n, dim)``.

        A value equal to a bound rounded to float32 becomes the bound, so a bound
        that was rounded outwards still counts as inside.
        """
        dim = self.low.size
        x: np.ndarray = torch.as_tensor(theta).detach().cpu().double().numpy()
        if x.ndim == 0 or x.shape[-1] != dim:
            raise ValueError(f"theta has shape {x.shape}; expected width {dim}.")
        x = x.reshape(x.size // dim, dim)
        for bound in (self.low, self.high):
            x = np.where(x == bound.astype(np.float32), bound, x)
        return x

    def to_theta(self, x: np.ndarray) -> np.ndarray:
        """Sampled values to ``theta``."""
        if self.space == "raw":
            return x
        cells = (x - self.t_low) / self.width
        return np.where(self.ints, cells, self.bank.to_unit(x))

    def to_values(self, rows: np.ndarray) -> np.ndarray:
        """``theta`` inside the bounds to sampled values, rounding whole numbers."""
        x = rows
        if self.space == "unit":
            x = np.where(
                self.ints, self.t_low + rows * self.width, self.bank.from_unit(rows)
            )
        whole = np.clip(np.round(x), self.x_low, self.x_high)
        return np.where(self.ints, whole, x)

    def checked_values(self, theta: Any) -> np.ndarray:
        """Like :meth:`to_values`, for any tensor; raises outside the bounds."""
        rows = self.rows(theta)
        bad = ~np.all((rows >= self.low) & (rows <= self.high), axis=0)
        if bad.any():
            names = [n for n, b in zip(self.bank.dim_names, bad, strict=True) if b]
            raise ValueError(
                f"theta is outside the bounds of {names} for space={self.space!r}. "
                "Use the same space for the prior, the simulator and the samples."
            )
        return self.to_values(rows)

    def log_density(self, rows: np.ndarray) -> np.ndarray:
        """Log prior density with respect to ``theta``, inside the bounds."""
        # log |dx/dtheta| is log(width), plus log(x) = t for log dimensions.
        t = self.t_low + rows * self.width
        log_jacobian = np.sum(np.log(self.width) + np.where(self.log, t, 0.0), axis=1)
        return np.asarray(self.bank.log_prob(self.to_values(rows)) + log_jacobian)

    def gradient_density(self, theta: Any) -> Any:
        """:meth:`log_density` up to a constant, in differentiable ``torch``."""
        log = torch.as_tensor(self.log)
        t = torch.as_tensor(self.t_low) + theta * torch.as_tensor(self.width)
        log_x = torch.where(log, t, 0.0)
        x = torch.where(log, log_x.exp(), t)
        total = log_x.sum(dim=1)
        start = 0
        for name in self.bank.sampled:
            p = self.bank[name]
            size = p.size if isinstance(p, IndependentVectorParameter) else 1
            column = x[:, start : start + size]
            start += size
            if isinstance(p, IndependentVectorParameter):
                total = total + _vector_log_density(p, column)
            elif isinstance(p, IndependentScalarParameter) and p.param_type == "float":
                total = total + _scalar_log_density(name, p, column[:, 0])
            # Int and bool dimensions are flat within each cell.
        return total


def _vector_log_density(p: IndependentVectorParameter, x: Any) -> Any:
    """Log density of each row of ``x``, up to a constant."""
    if p.distribution == "mvnormal":
        d = x - torch.as_tensor(p.mean, dtype=torch.float64)
        precision = torch.linalg.inv(torch.as_tensor(p.cov, dtype=torch.float64))
        return -0.5 * ((d @ precision) * d).sum(dim=1)
    return -x.log().sum(dim=1) if p.scale == "log" else torch.zeros(len(x))


def _scalar_log_density(name: str, p: IndependentScalarParameter, x: Any) -> Any:
    """Log density of ``x``, up to a constant such as the truncation's."""
    assert p.prior is not None
    dist = p.prior.dist
    family = getattr(getattr(dist, "dist", None), "name", None)
    if family not in _DIFFERENTIABLE:
        raise NotImplementedError(
            f"The prior of {name!r} ({family or dist!r}) has no gradient in "
            "jscip.adapters.sbi, so variational inference and gradient-based MCMC "
            f"cannot use it. Use one of {sorted(_DIFFERENTIABLE)}, or a method "
            "that needs no gradient, such as slice MCMC."
        )
    shapes, loc, scale = dist.dist._parse_args(*dist.args, **dist.kwds)
    y = (x - float(loc)) / float(scale)
    return _DIFFERENTIABLE[family](y, *(float(a) for a in shapes))


def _power(y: Any, exponent: float) -> Any:
    """``exponent * log(y)``, without the NaN gradient at y = 0 for exponent 0."""
    return exponent * y.log() if exponent else torch.zeros_like(y)


#: Log densities, up to a constant, of standardized scipy distributions.
_DIFFERENTIABLE: dict[str, Callable[..., Any]] = {
    "uniform": lambda y: torch.zeros_like(y),
    "loguniform": lambda y, a, b: -y.log(),
    "reciprocal": lambda y, a, b: -y.log(),
    "norm": lambda y: -0.5 * y**2,
    "lognorm": lambda y, s: -y.log() - 0.5 * (y.log() / s) ** 2,
    "expon": lambda y: -y,
    "gamma": lambda y, a: _power(y, a - 1) - y,
    "beta": lambda y, a, b: _power(y, a - 1) + _power(1 - y, b - 1),
}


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
        with torch.no_grad():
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
        self._map = _ThetaMap(bank, space)
        self._low, self._high = self._map.low, self._map.high
        self.bank = self._map.bank
        self.space = space
        self.dtype = dtype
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

    def _draw(self, n: int, rng: np.random.Generator) -> Any:
        x = self._map.to_theta(self.bank.sample(n, rng=rng))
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

        The result is differentiable in ``value`` for every prior kind that
        :mod:`jscip.distributions` names, except ``"scipy"`` kinds and frozen
        distributions of other families. The gradient is zero outside the support
        and along int and bool dimensions.

        Args:
            value: Tensor of shape ``(..., dim)``.

        Returns:
            Tensor of shape ``(...)``.

        Raises:
            NotImplementedError: If ``value`` requires a gradient that a prior
                does not have.
        """
        value = torch.as_tensor(value)
        rows = self._map.rows(value)
        lp = np.full(len(rows), -np.inf)
        inside = np.all((rows >= self._low) & (rows <= self._high), axis=1)
        if inside.any():
            lp[inside] = self._map.log_density(rows[inside])
        out = torch.as_tensor(lp)
        if value.requires_grad and torch.is_grad_enabled():
            # The bank gives the value; torch adds zero, with the right gradient.
            finite = torch.isfinite(out)
            theta = value.cpu().double().reshape(rows.shape)[finite]
            density = self._map.gradient_density(theta)
            out[finite] = out[finite] + (density - density.detach())
        out = out.to(dtype=self.dtype, device=value.device)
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
    parameter as continuous, so other values count as the nearest whole number.
    The bounds reach half a step past the range, so that the end values get their
    full probability. In ``"unit"`` space such a dimension is therefore split into
    equal cells, unlike in :meth:`~jscip.ParameterBank.to_unit`.

    ``log_prob`` has a gradient, as variational inference and gradient-based MCMC
    need, for uniform, log-uniform, normal, lognormal, exponential, gamma, beta and
    multivariate normal priors. Other priors raise ``NotImplementedError`` when a
    gradient is needed. Score-based and flow-matching NPE with several iid
    observations also need it, but ``sbi`` catches that error and silently uses a
    prior score of zero, so use a supported prior with them.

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
    theta_map = _ThetaMap(bank, space)
    bank = theta_map.bank

    def simulator(theta: Any) -> Any:
        theta = torch.as_tensor(theta)
        values = theta_map.checked_values(theta)
        if len(values) == 0:
            raise ValueError("theta holds no parameter sets to simulate.")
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
    return bank.array_to_dataframe(_ThetaMap(bank, space).checked_values(theta))
