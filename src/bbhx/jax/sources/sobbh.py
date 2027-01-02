"""JAX source of stellar-mass black hole binaries: the post-Newtonian amplitude and phase.

:class:`JaxSOBBHSource` has the formulas of ``SOBBHTDIonTheFly::sobbh_amplitude`` and ``sobbh_phase``
(``bbhx/cutils/sobbh_tdi_on_the_fly.cu``). The series themselves are those of
:mod:`lisatools.sources.sobbh.waveform`.

Parameter layout matches the C++ class header
(``bbhx/cutils/sobbh_tdi_on_the_fly.hh``):

    params[0]  = m1            (solar masses)
    params[1]  = m2            (solar masses)
    params[2]  = s1            (dimensionless spin, primary)
    params[3]  = s2            (dimensionless spin, secondary)
    params[4]  = distance      (parsecs)
    params[5]  = f_low         (Hz, GW frequency at t_ref)
    params[6]  = phi_c         (rad, orbital phase at t_ref)
    params[7]  = inc           (rad, inclination)
    params[8]  = psi           (rad, polarization)
    params[9]  = lam           (rad, longitude in the frame of the orbits)
    params[10] = beta          (rad, latitude in the frame of the orbits)
"""
from __future__ import annotations

from typing import Tuple

import jax.numpy as jnp

from lisatools.jax.response.base import JaxAmpPhaseSource
from lisatools.sources.sobbh.waveform import MTsun, c, pc, phase, tau_to_x, time_to_merger


class JaxSOBBHSource(JaxAmpPhaseSource):
    """Inspiral of two black holes with aligned spins, to order 3.5 in the post-Newtonian series.

    Plugin for the response and the likelihood of ``lisatools.jax``
    (:class:`lisatools.jax.response.base.JaxAmpPhaseSource`), and the source of the backend
    ``bbhx_jax``. After the merger amplitude and phase are zero.

    The phase is that of ten million radians of inspiral, so its rounding error is about 1e-9 rad. Two
    codes agree to that, and not to the last digit.

    Args:
        t_ref: Reference time [s], at which ``f_low`` and ``phi_c`` are the frequency and the phase.
            Same as ``SOBBHTDIonTheFly::t_ref`` in C++.

    Example:
        .. code-block:: python

            import jax.numpy as jnp
            from bbhx.jax.sources import JaxSOBBHSource
            from lisatools.jax import configure_jax

            configure_jax()          # 64-bit numbers
            src = JaxSOBBHSource(t_ref=0.0)
            # m1, m2, s1, s2, distance [pc], f_low [Hz], phi_c, inc, psi, lam, beta
            params = jnp.array([30.0, 25.0, 0.1, 0.2, 5e8, 0.012, 0.3, 0.8, 0.5, 1.0, 0.3])
            amp = src.amplitude(jnp.linspace(0.0, 1e6, 100), params)
    """

    n_params: int = 11
    param_names: Tuple[str, ...] = (
        "m1", "m2", "s1", "s2",
        "distance", "f_low", "phi_c",
        "inc", "psi", "lam", "beta",
    )
    # Sky-angle indices for SOBBH (shifted by +2 vs UCB).
    inc_index: int = 7
    psi_index: int = 8
    lam_index: int = 9
    beta_index: int = 10
    f0_index: int = 5

    def __init__(self, t_ref: float):
        self.t_ref = float(t_ref)

    def _inspiral(self, t, params):
        """What amplitude, phase and frequency need.

        Returns:
            tuple: The total mass [s], ``(sigma, delta, eta, s)`` of the series, its parameter ``x`` at
            ``t`` and at ``t_ref``, and whether ``t`` is before the merger.
        """
        m1, m2, s1, s2 = params[0] * MTsun, params[1] * MTsun, params[2], params[3]
        M = m1 + m2
        eta = (m1 * m2) / (M * M)
        mass_and_spin = ((m2 * s2 - m1 * s1) / M, (m1 - m2) / M, eta, (m1 * m1 * s1 + m2 * m2 * s2) / (M * M))
        v0 = (jnp.pi * M * params[5]) ** (1.0 / 3.0)
        tc = time_to_merger(v0 * v0, *mass_and_spin) * M
        left = tc - (t - self.t_ref)
        before = left > 0.0
        x = tau_to_x(eta * jnp.where(before, left, tc) / (5.0 * M), *mass_and_spin)
        return M, mass_and_spin, x, tau_to_x(eta * tc / (5.0 * M), *mass_and_spin), before

    def amplitude(self, t: jnp.ndarray, params: jnp.ndarray) -> jnp.ndarray:
        """Amplitude ``2 M eta x / distance`` at the time(s) ``t`` [s]; zero after the merger."""
        M, (_, _, eta, _), x, _, before = self._inspiral(t, params)
        return jnp.where(before, 2.0 * M * eta * x / (params[4] * pc / c), 0.0)

    def phase(self, t: jnp.ndarray, params: jnp.ndarray) -> jnp.ndarray:
        """GW phase [rad] at the time(s) ``t`` [s]: twice the orbital phase, which is ``phi_c`` at ``t_ref``, plus pi."""
        _, mass_and_spin, x, x_ref, before = self._inspiral(t, params)
        orbital = params[6] - phase(x, *mass_and_spin) + phase(x_ref, *mass_and_spin)
        return jnp.where(before, 2.0 * orbital + jnp.pi, 0.0)

    def f(self, t: jnp.ndarray, params: jnp.ndarray) -> jnp.ndarray:
        """GW frequency [Hz] at the time(s) ``t`` [s]; zero after the merger.

        It is ``f_low`` at ``t_ref``. The C++ function ``sobbh_f`` returns twice as much; no kernel uses it.
        """
        M, _, x, _, before = self._inspiral(t, params)
        return jnp.where(before, x * jnp.sqrt(x) / (jnp.pi * M), 0.0)
