# Tests for bbhx.mbhtdionfly (time-domain MBH TDI on the fly)

# Copyright (C) 2026 Michael L. Katz
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

import unittest

import numpy as np

from bbhx.mbhtdionfly import MBHTDIonFly

try:
    from phentax.waveform import IMRPhenomTHM

    phentax_available = True
except (ImportError, ModuleNotFoundError):
    phentax_available = False


class MBHTDIonFlyConstructionTest(unittest.TestCase):
    def test_construction_and_backend(self):
        # construction does not touch the waveform generator, so a
        # placeholder is fine here
        gen = MBHTDIonFly(None, None, None, 2.5, 1.0e6, 0.0, force_backend="cpu")
        self.assertEqual(gen.backend.name, "bbhx_cpu")
        self.assertEqual(gen.response_backend, "cpu")
        self.assertAlmostEqual(gen.sampling_frequency, 1 / 2.5)


@unittest.skipUnless(phentax_available, "phentax not installed (pip install 'bbhx[phentax]')")
class MBHTDIonFlyWaveformTest(unittest.TestCase):
    def test_time_domain_tdi(self):
        from lisaconstants import ASTRONOMICAL_YEAR
        from lisatools.detector import EqualArmlengthOrbits
        from lisatools.response.tdiconfig import TDIConfig

        Tobs = ASTRONOMICAL_YEAR / 12
        dt = 2.5
        tol = 1e-12

        wave_gen = IMRPhenomTHM(
            higher_modes=[21, 33, 44],
            include_negative_modes=True,
            t_low_fit=True,
            coarse_grain=True,
            atol=tol,
            rtol=tol,
            T=Tobs,
        )

        gen = MBHTDIonFly(
            wave_gen,
            EqualArmlengthOrbits(force_backend="cpu"),
            TDIConfig("2nd generation"),
            dt,
            Tobs,
            0.0,
            force_backend="cpu",
        )

        params = dict(
            m1=2.0e6,
            m2=8.0e5,
            s1z=0.3,
            s2z=0.1,
            distance=3.0e4,
            phi_ref=1.2,
            inclination=0.7,
            ra=1.0,
            dec=0.3,
            psi=0.5,
        )
        t_merge = 2.0e6

        upsample_t_arr = np.arange(int(Tobs / dt)) * dt
        tdi = gen(**params, t_merge=t_merge, upsample_t_arr=upsample_t_arr, combine=True)

        self.assertEqual(tdi.shape, (3, len(upsample_t_arr)))
        self.assertTrue(np.all(np.isfinite(tdi)))
        # signal must be non-trivial in every TDI channel
        for i in range(3):
            self.assertGreater(np.count_nonzero(tdi[i]), 0)

        # per-mode (uncombined) output stacks the modes on the leading axis
        tdi_modes = gen(**params, t_merge=t_merge, upsample_t_arr=upsample_t_arr, combine=False)
        self.assertEqual(tdi_modes.shape[1:], (3, len(upsample_t_arr)))
        np.testing.assert_allclose(
            np.asarray(tdi_modes.sum(axis=0)), np.asarray(tdi), rtol=1e-13, atol=0.0
        )


class ChirpModes:
    """Stands in for the mode generator: smooth chirps on a grid whose length depends on the binary."""

    num_modes = 2

    def compute_strain_components_amp_phase(
        self, m1, m2, s1z, s2z, distance, phi_ref, inclination, psi, delta_t, t_min, t_ref
    ):
        m1, m2, distance, phi_ref, inc, t_min = (
            np.atleast_1d(np.asarray(v, dtype=float))
            for v in (m1, m2, distance, phi_ref, inclination, t_min)
        )
        counts = 1200 + (m1 / 1e4).astype(int)
        times = np.zeros((len(m1), counts.max()))
        mask = np.arange(counts.max()) < counts[:, None]
        amp, phase = np.zeros((2, len(m1), 2, counts.max()))
        for w, n in enumerate(counts):
            t = times[w, :n] = np.linspace(t_min[w], 600.0, n)
            f0 = 1e-3 * 2e6 / (m1[w] + m2[w])
            for k in range(2):
                ramp = 1 / (1 + np.exp((t - 100.0) / 60.0))
                amp[w, k, :n] = 1e-17 / distance[w] * (1 + np.cos(inc[w]) ** 2) / (k + 1) * ramp
                phase[w, k, :n] = (k + 1) * (2 * np.pi * (f0 * t + 2e-10 * t**2) + phi_ref[w])
        return times, mask, amp, phase


class MBHTDIonFlyBatchTest(unittest.TestCase):
    def test_batch_equals_one_at_a_time(self):
        from lisatools.detector import EqualArmlengthOrbits
        from lisatools.response.tdiconfig import TDIConfig

        Tobs, dt = 2 * 86400.0, 5.0
        orbits = EqualArmlengthOrbits(force_backend="cpu")
        orbits.configure(linear_interp_setup=True)
        gen = MBHTDIonFly(
            ChirpModes(), orbits, TDIConfig("2nd generation"), dt, Tobs, 0.0, force_backend="cpu"
        )
        # m1, m2, s1z, s2z, distance, phi_ref, inclination, ra, dec, psi, t_merge: the members
        # differ in every angle, in mass (so in the number of nodes) and in merger time
        members = np.array(
            [
                [2.0e6, 8.0e5, 0.3, 0.1, 3.0e4, 1.2, 0.7, 2.1, 0.4, 0.9, 0.8 * Tobs],
                [1.2e6, 9.0e5, -0.2, 0.5, 2.0e4, 0.2, 2.0, 5.0, -0.8, 0.1, 0.7 * Tobs],
                [3.0e6, 1.0e6, 0.0, 0.0, 4.0e4, 3.0, 1.2, 0.4, 1.0, 2.5, 0.6 * Tobs],
            ]
        )
        t_arr = np.arange(0.0, Tobs, dt)
        for combine in (True, False):
            together = gen.call_batch(*members.T, upsample_t_arr=t_arr, combine=combine)
            self.assertEqual(together.shape, (3,) + (() if combine else (2,)) + (3, len(t_arr)))
            for row, got in zip(members, together):
                want = np.asarray(gen(*row, upsample_t_arr=t_arr, combine=combine))
                self.assertGreater(np.abs(want).max(), 0.0)
                # The splines of a batch are longer than those of a single binary, which shows
                # in the last few points only, at a few 1e-9 of the signal.
                np.testing.assert_allclose(
                    got, want.reshape(got.shape), rtol=0, atol=2e-8 * np.abs(want).max()
                )


if __name__ == "__main__":
    unittest.main()
