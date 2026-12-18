"""Small neuron models shared by the examples.

Plain NumPy functions in SI units (volts, siemens, farads, amperes, seconds),
so no simulator is needed. Arguments can be numbers or whole columns of a
DataFrame, which simulates every row at once.

This file prints nothing; the other examples import it.
"""

import numpy as np


def step_response(t, R_in, tau_m, V_rest, I_step):
    """Voltage of a passive cell; the current step starts at ``t = 0``."""
    return V_rest + I_step * R_in * (1 - np.exp(-np.maximum(t, 0.0) / tau_m))


def lif_rate(current, g_L, C_m, E_L, V_th, t_ref):
    """Firing rate (Hz) of a leaky integrate-and-fire neuron.

    The cell resets to its leak reversal ``E_L`` after each spike. It is
    silent when the current cannot bring it to the threshold ``V_th``.
    """
    v_inf = E_L + current / g_L  # where the voltage would settle
    with np.errstate(divide="ignore", invalid="ignore"):
        interval = t_ref + C_m / g_L * np.log((v_inf - E_L) / (v_inf - V_th))
        return np.where(v_inf > V_th, 1 / interval, 0.0)


def hh_rate(g_Na, g_K, g_L, E_L, C_m, I_stim, duration=0.2, dt=5e-5):
    """Firing rate (Hz) of a Hodgkin-Huxley patch, one value per input row.

    Conductances are in S/cm2, ``C_m`` in F/cm2 and ``I_stim`` in A/cm2.
    Exponential Euler steps stay stable for every parameter set.
    """
    g_Na, g_K, g_L, E_L, C_m, I_stim = (
        np.atleast_1d(np.asarray(x, dtype=float))
        for x in (g_Na, g_K, g_L, E_L, C_m, I_stim)
    )
    v = np.full(np.broadcast(g_Na, g_K, g_L, E_L, C_m, I_stim).shape, -0.065)
    m, h, n = np.full_like(v, 0.05), np.full_like(v, 0.6), np.full_like(v, 0.32)
    spikes = np.zeros_like(v)
    for _ in range(round(duration / dt)):
        mv = 1e3 * v  # the rate equations are written in mV and 1/ms
        xm, xn = (mv + 40) / 10 + 1e-9, (mv + 55) / 10 + 1e-9
        m = _gate(m, xm / -np.expm1(-xm), 4 * np.exp(-(mv + 65) / 18), dt)
        h = _gate(
            h, 0.07 * np.exp(-(mv + 65) / 20), 1 / (1 + np.exp(-(mv + 35) / 10)), dt
        )
        n = _gate(n, 0.1 * xn / -np.expm1(-xn), 0.125 * np.exp(-(mv + 65) / 80), dt)
        na, k = g_Na * m**3 * h, g_K * n**4
        total = na + k + g_L
        v_inf = (na * 0.050 - k * 0.077 + g_L * E_L + I_stim) / total
        v_new = v_inf + (v - v_inf) * np.exp(-total / C_m * dt)
        spikes += (v < 0) & (v_new >= 0)
        v = v_new
    return spikes / duration


def _gate(x, opening, closing, dt):
    """One exact step of a gate with these opening and closing rates (1/ms)."""
    rate = opening + closing
    target = opening / rate
    return target + (x - target) * np.exp(-rate * dt * 1e3)
